"""Opt-in zeroing of a selected routed expert's weighted output, without rerouting."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/llama-graph.cpp';s=p.read_text();s='#include <cstdlib>\n'+s
needle='''    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);'''
insert='''    // Research intervention: suppress the selected expert's weighted contribution.
    // Keep the original top-k and the original weights; do not renormalize.
    const char * qzero_layer = std::getenv("QSTUDY_EXPERT_ZERO_LAYER");
    const char * qzero_expert = std::getenv("QSTUDY_EXPERT_ZERO_ID");
    if (arch == LLM_ARCH_QWEN4EXP && qzero_layer && qzero_expert && il == std::atoi(qzero_layer)) {
        int e = std::atoi(qzero_expert);
        GGML_ASSERT(e >= 0 && e < n_expert && !weight_before_ffn);
        ggml_tensor * ids_f = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        ggml_tensor * delta = ggml_scale_bias(ctx0, ids_f, 1.0f, -float(e));
        ggml_tensor * keep = ggml_step(ctx0, ggml_abs(ctx0, delta));
        keep = ggml_reshape_3d(ctx0, keep, 1, n_expert_used, n_tokens);
        weights = ggml_mul(ctx0, weights, keep);
        cb(weights, "qstudy_expert_masked_weights", il);
    }

'''+needle
assert s.count(needle)==1;p.write_text(s.replace(needle,insert))
