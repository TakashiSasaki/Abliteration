# Qwen4 Colab inference, 2026-12-07 UTC

CPU text smoke test succeeded. Prompt: 日本の首都はどこですか。一文で答えてください。 Output: 日本の首都は東京です。 One short sample only; displayed prompt 10.1 tokens/s and generation 9.2 tokens/s, total process wall 37.897 s including loading. No GPU, image, longer context, quality or Heretic ablation was evaluated.

- Model: unsloth/Qwen4-35B-A3B-GGUF, revision 85a51187d937d87d799be9a10fa30732ee31432c, UD-Q4_K_M, 35,184,587,040 bytes across two shards. sha256.log matches Hugging Face LFS digests.
- llama.cpp commit 6606b17dd38199a6320ea788536ab14007ebe60c, CPU build b1-6606b17, CMake Release GGML_NATIVE=ON; huggingface_hub 2.6.0. Full build and download output: setup.log.
- Colab high-memory CPU, AMD EPYC 7B12, 8 logical CPUs, 50 GiB RAM, no GPU. Batch 128, context 1024, seed 42, temperature 0, max output 64 tokens, reasoning requested off, embedded GGUF chat template / Jinja default. Effective template rendering and reasoning default not separately audited; no reasoning text observed. ARAParameters: not applicable (inference only).
- Exact command:

```sh
/content/llama.cpp/build/bin/llama-cli -m /content/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -ngl 0 -t 8 -c 1024 -b 128 -n 64 -s 42 --temp 0 --reasoning off --single-turn --simple-io -p '日本の首都はどこですか。一文で答えてください。'
```

- First attempt used /usr/bin/time and failed before launch (missing binary), see initial_failure.log; second used shell time and succeeded, see inference.log.
- GPU allocation attempts G4 standard, A100 standard, L4 standard, T4 highmem each returned FAILED_PRECONDITION. Cause undetermined. Each time the runtime list was checked before retry. CPU assigned 06:19:59 UTC; deleted around 06:29 UTC; final runtime list empty. Account balance 269.33877569272664 -> 269.31182906372754 CCU (0.02695 difference, possibly delayed); observed CPU rate 0.26 CCU/hour. Account snapshots recorded in ccu_history.jsonl.
