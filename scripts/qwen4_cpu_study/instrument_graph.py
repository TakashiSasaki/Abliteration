from pathlib import Path
import sys
p=Path(sys.argv[1])/'src/models/qwen4exp.cpp';s=p.read_text();old='''        if (std::getenv("QPROBE_LAYER_ZERO") && il == std::atoi(std::getenv("QPROBE_LAYER_ZERO"))) {
            cur = ggml_scale(ctx0, cur, 0.0f);
        }''';new='''        if (std::getenv("QPROBE_LAYER_ZERO") && il == std::atoi(std::getenv("QPROBE_LAYER_ZERO"))) {
            cb(cur, "qstudy_ffn_before", il);
            cur = ggml_scale(ctx0, cur, 0.0f);
            cb(cur, "qstudy_ffn_after", il);
        }''';assert s.count(old)==1;p.write_text(s.replace(old,new))
