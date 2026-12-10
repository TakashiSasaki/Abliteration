"""Extend phase0 debug instrumentation for all-layer final-token captures."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'examples/debug/debug.cpp';s=p.read_text()
old='''    bool match = std::strcmp(t->name, "ffn_out-19") == 0 ||'''
new='''    bool match = (std::getenv("QSTUDY_ALL_FFN") && std::strncmp(t->name, "ffn_out-", 8) == 0) ||
                 std::strcmp(t->name, "ffn_out-19") == 0 ||'''
assert s.count(old)==1;s=s.replace(old,new)
old='''    std::vector<unsigned char> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());'''
new='''    const bool last_only = std::getenv("QSTUDY_ALL_FFN") && std::strncmp(t->name, "ffn_out-", 8) == 0;
    if (last_only) GGML_ASSERT(t->type == GGML_TYPE_F32 && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == sizeof(float));
    size_t offset = last_only ? (t->ne[1] - 1) * t->nb[1] : 0;
    size_t size = last_only ? t->ne[0] * sizeof(float) : ggml_nbytes(t);
    std::vector<unsigned char> data(size);
    ggml_backend_tensor_get(t, data.data(), offset, data.size());'''
assert s.count(old)==1;s=s.replace(old,new)
old='common_tokenize(ctx, params.prompt, add_bos)';assert s.count(old)>=2
s=s.replace(old,'common_tokenize(ctx, params.prompt, add_bos, std::getenv("QSTUDY_PARSE_SPECIAL") != nullptr)');p.write_text(s)
