"""Instrument pinned llama-debug to save selected evaluated tensors as raw bytes."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'examples/debug/debug.cpp'; s=p.read_text(); s=s.replace('#include "llama.h"','#include "llama.h"\n#include "ggml-backend.h"\n#include <cstring>')
needle='int main(int argc, char ** argv) {'
instrument='''static bool study_cb(struct ggml_tensor * t, bool ask, void *) {
    const char * dir = std::getenv("QSTUDY_TENSOR_DIR");
    if (!dir) return false;
    bool match = (std::getenv("QSTUDY_ALL_ROUTING") &&
                  (std::strncmp(t->name, "ffn_moe_topk-", 13) == 0 ||
                   std::strncmp(t->name, "ffn_moe_weights_norm-", 21) == 0)) ||
                 (std::getenv("QSTUDY_ALL_FFN") && std::strncmp(t->name, "ffn_out-", 8) == 0) ||
                 std::strcmp(t->name, "ffn_out-19") == 0 ||
                 std::strcmp(t->name, "ffn_moe_topk-19") == 0 ||
                 std::strcmp(t->name, "ffn_moe_weights-19") == 0 ||
                 std::strcmp(t->name, "ffn_moe_weights_norm-19") == 0 ||
                 std::strcmp(t->name, "qstudy_expert_masked_weights-19") == 0 ||
                 std::strcmp(t->name, "qstudy_ffn_before-19") == 0 ||
                 std::strcmp(t->name, "qstudy_ffn_after-19") == 0;
    if (ask) return match;
    if (!match) return true;
    std::filesystem::create_directories(dir);
    std::vector<unsigned char> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    std::string base = std::string(dir) + "/" + t->name;
    std::ofstream raw(base + ".bin", std::ios::binary);
    raw.write(reinterpret_cast<const char *>(data.data()), data.size());
    std::ofstream meta(base + ".txt");
    meta << "type=" << ggml_type_name(t->type) << " bytes=" << data.size();
    for (int i=0;i<4;i++) meta << " ne" << i << "=" << t->ne[i] << " nb" << i << "=" << t->nb[i];
    meta << "\\n";
    return true;
}

'''
assert s.count(needle)==1;s=s.replace(needle,instrument+needle)
old='''    if (!params.save_logits) {
        cb_data.emplace(params, params.tensor_filter);
    }
'''
new=old+'''    if (std::getenv("QSTUDY_TENSOR_DIR")) {
        params.cb_eval = study_cb;
        params.cb_eval_user_data = nullptr;
        params.warmup = false;
    }
'''
assert s.count(old)==1;s=s.replace(old,new)
# Debug defaults to ordinary text tokenization. Explicit opt-in is needed for
# chat templates containing Qwen special tokens. Verify against /tokenize.
s=s.replace("common_tokenize(ctx, params.prompt, add_bos)", "common_tokenize(ctx, params.prompt, add_bos, std::getenv(\"QSTUDY_PARSE_SPECIAL\") != nullptr)")
p.write_text(s)
