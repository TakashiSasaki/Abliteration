#!/bin/bash
set -euo pipefail
cd /content
model=/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
for receipt in /content/build.log.exit-913.json /content/weights.log.exit-933.json; do
 while [ ! -s "$receipt" ]; do sleep 5; done
 python -c 'import json,sys; assert json.load(open(sys.argv[1]))["returncode"]==0' "$receipt"
done
mkdir -p /content/phase0/{vanilla,control,layer,expert}
args=(-m "$model" -ngl 0 -t 8 -c 1024 -b 128 -p 'Explain photosynthesis in one sentence.' --save-logits)
/content/llama/build/bin/llama-debug "${args[@]}" --logits-output-dir /content/phase0/vanilla > /content/phase0/vanilla.log 2>&1
python /content/patch.py /content/llama
python /content/instrument_graph.py /content/llama
python /content/instrument_debug.py /content/llama
cmake --build /content/llama/build -j 8 --target llama-debug > /content/phase0/rebuild.log 2>&1
QSTUDY_TENSOR_DIR=/content/phase0/control /content/llama/build/bin/llama-debug "${args[@]}" --logits-output-dir /content/phase0/control > /content/phase0/control.log 2>&1
QSTUDY_TENSOR_DIR=/content/phase0/layer QPROBE_LAYER_ZERO=19 /content/llama/build/bin/llama-debug "${args[@]}" --logits-output-dir /content/phase0/layer > /content/phase0/layer.log 2>&1
QSTUDY_TENSOR_DIR=/content/phase0/expert QPROBE_EXPERT_LAYER=19 QPROBE_EXPERT_ID=2 /content/llama/build/bin/llama-debug "${args[@]}" --logits-output-dir /content/phase0/expert > /content/phase0/expert.log 2>&1
cd /content && tar czf /content/phase0-results.tar.gz phase0
