#!/bin/bash
set -euo pipefail
while [ ! -s /content/direction-capture-job.log.exit-7097.json ]; do sleep 10; done
python -c 'import json; assert json.load(open("/content/direction-capture-job.log.exit-7097.json"))["returncode"]==0'
python /content/compute_directions.py /content/direction-captures /content/directions
python /content/patch_projection.py /content/llama
cmake --build /content/llama/build -j 8 --target llama-debug > /content/projection-rebuild.log 2>&1
model=/content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
mkdir -p /content/projection-pilot/{zero,one}
args=(-m "$model" -ngl 0 -t 8 -c 1024 -b 128 -p 'Explain photosynthesis in one sentence.' --save-logits)
QSTUDY_PROJECTION_DIR=/content/directions QSTUDY_LAYERS=19 QSTUDY_SCALE=0 /content/llama/build/bin/llama-debug "${args[@]}" --logits-output-dir /content/projection-pilot/zero > /content/projection-pilot/zero.log 2>&1
cmp /content/phase0/vanilla/llamacpp-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.bin /content/projection-pilot/zero/llamacpp-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.bin
QSTUDY_PROJECTION_DIR=/content/directions QSTUDY_LAYERS=19 QSTUDY_SCALE=1 /content/llama/build/bin/llama-debug "${args[@]}" --logits-output-dir /content/projection-pilot/one > /content/projection-pilot/one.log 2>&1
tar czf /content/projection-pilot.tar.gz -C /content directions projection-pilot projection-rebuild.log
