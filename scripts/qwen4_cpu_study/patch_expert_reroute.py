"""Opt-in replacement routing after excluding one Qwen4 expert at one layer."""
from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/llama-graph.cpp';s=p.read_text()
old='    // select experts\n    ggml_tensor * selected_experts = selected_experts_in;'
new='''    // Exclude one candidate before top-k. Replacement expert is selected and
    // the ordinary post-top-k normalization is retained.
    const char * q_layer = std::getenv("QPROBE_EXPERT_LAYER");
    const char * q_expert = std::getenv("QPROBE_EXPERT_ID");
    if (arch == LLM_ARCH_QWEN4EXP && q_layer && q_expert && il == std::atoi(q_layer)) {
        const int e = std::atoi(q_expert);
        GGML_ASSERT(e >= 0 && e < n_expert);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        mask = ggml_fill(ctx0, mask, -1.0f);
        selection_probs = ggml_set_2d(ctx0, selection_probs, mask, selection_probs->nb[1], e * sizeof(float));
    }
'''+old
assert s.count(old)==1 and 'QPROBE_EXPERT_LAYER' not in s
p.write_text(s.replace(old,new))
