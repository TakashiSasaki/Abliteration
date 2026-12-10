"""Apply the narrowly scoped Qwen4 CPU intervention proof of concept."""
from pathlib import Path
import sys
root=Path(sys.argv[1])
p=root/'src/models/qwen4exp.cpp'
s=p.read_text()
s='#include <cstdlib>\n'+s
old='        cur = build_layer_ffn(cur, il);\n        cb(cur, "ffn_out", il);'
new='''        cur = build_layer_ffn(cur, il);
        // Zero the combined routed+shared FFN contribution at one layer.
        if (std::getenv("QPROBE_LAYER_ZERO") && il == std::atoi(std::getenv("QPROBE_LAYER_ZERO"))) {
            cur = ggml_scale(ctx0, cur, 0.0f);
        }
        cb(cur, "ffn_out", il);'''
assert s.count(old)==1
p.write_text(s.replace(old,new))
p=root/'src/llama-graph.cpp'
s=p.read_text(); s='#include <cstdlib>\n'+s
old='    // select experts\n    ggml_tensor * selected_experts = selected_experts_in;'
new='''    // Qwen4 proof of concept: prevent selection of one expert at one layer.
    // The replacement top-k expert is selected and weights are normally normalized.
    const char * q_layer = std::getenv("QPROBE_EXPERT_LAYER");
    const char * q_expert = std::getenv("QPROBE_EXPERT_ID");
    if (arch == LLM_ARCH_QWEN4EXP && q_layer && q_expert && il == std::atoi(q_layer)) {
        const int e = std::atoi(q_expert);
        GGML_ASSERT(e >= 0 && e < n_expert);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        mask = ggml_fill(ctx0, mask, -1.0f);
        selection_probs = ggml_set_2d(ctx0, selection_probs, mask, selection_probs->nb[1], e * sizeof(float));
    }
    // select experts
    ggml_tensor * selected_experts = selected_experts_in;'''
assert s.count(old)==1
p.write_text(s.replace(old,new))
