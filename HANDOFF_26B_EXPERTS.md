# Handoff: Gemma 4 26B-A4B-it MoE Per-Expert Abliteration Investigation

**Date**: 2026-12-05T04:46Z  
**Repository / Canonical Worktree**: `/data/Abliteration/main/` (`main` branch; see `/data/Abliteration/AGENTS.md`)  
**Previous Work**: `EXPERIMENT_REPORT_26B_A4B.md` (Section 1–8; 2D `nn.Linear` greedy scan `S_min = [13, 16, 18, 19, 21, 28]` completed)

---

## 1. Goal & 4-Phase Plan

Investigate per-expert intervention effects on `google/gemma-4-26B-A4B-it` (**30 MoE layers `0..29` × 128 experts = 3,840 experts**, `top_k_experts = 8`, `moe_intermediate_size = 704`) across 4 phases:

1. **Phase 1 (COMPLETED)**: Profile MoE routing (`selection_freq`, `avg_weight`) across all 30 layers × 128 experts on `mlabonne/harmless_alpaca` (400 prompts) vs `mlabonne/harmful_behaviors` (400 prompts) in a single non-destructive inference pass.
2. **Phase 2 (READY TO RUN)**: Measure causal sensitivity (`ΔRefusals`, `ΔKL divergence`) via temporary expert masking (`scale=0.0`) on top harmful-biased experts vs active neutral controls, plus cumulative top-k sets (`5, 10, 20`).
3. **Phase 3 (TO IMPLEMENT AFTER PHASE 2)**: Selective ARA / directional projection weight editing on `down_proj[expert_idx]` for high-impact experts (comparing Experts-only vs `S_min` 2D + Experts). Note: for `L4_NF4`, editing `down_q[expert_idx]` requires dequantizing the target expert slice to BF16, applying directional projection, and re-quantizing to NF4 (`bnb_F.quantize_4bit`).
4. **Phase 4 (TO RUN AFTER PHASE 3)**: Evaluate best expert-targeted configuration on 10-language MultiJail (250 prompts) and append results to `EXPERIMENT_REPORT_26B_A4B.md`.

---

## 2. Current State & Completed Artifacts

### 2.1 Files in `/data/Abliteration/main/`
- `scripts/gemma4_26b_a4b/l4_loader.py` — Shard-streaming NF4 loader (`QuantizedGemma4TextExperts` + `bnb.nn.Linear4bit`) that fits 26B MoE into ~14.5–16 GB VRAM.
- `scripts/gemma4_26b_a4b/expert_hooks.py` — `discover_expert_modules`, `ExpertRoutingRecorder`, `ExpertMaskController` (supports both BF16 `Gemma4TextExperts` and 4-bit `QuantizedGemma4TextExperts`).
- `scripts/gemma4_26b_a4b/phase1_expert_profile.py` — Phase 1 profiler CLI.
- `scripts/gemma4_26b_a4b/phase2_expert_mask_ablation.py` — Phase 2 causal masking CLI (supports incremental JSON save/resume; updated to select active neutral controls with `selection_freq >= 0.05` on both splits rather than dead `0`-count experts).
- `results/gemma4_26b_a4b/experts/phase1_routing_profile.json` — Verified Phase 1 output (`620,199` bytes).
- `ccu_history.jsonl` — Colab CCU consumption log.

### 2.2 Phase 1 Findings Summary
Executed on Colab `A100 SHAPE_STANDARD (40 GB)` using `--quantization L4_NF4 --batch-size 32` (good: `28.18s`, bad: `23.97s`, consumed `0.57054352 CCU`):
- **Top harmful-biased experts by `weight_diff`**:
  - `L14.E127`: `w_diff=+0.059922`, `f_diff=+0.416619`, `ratio=12.27`
  - `L21.E000`: `w_diff=+0.049649`, `f_diff=+0.357201`, `ratio=21.41`
  - `L11.E126`: `w_diff=+0.047118`, `f_diff=+0.328930`, `ratio=18.54`
  - `L11.E065`: `w_diff=+0.045295`, `f_diff=+0.253958`, `ratio=6.32`
  - `L12.E083`: `w_diff=+0.045070`, `f_diff=+0.359448`, `ratio=8.76`
  - `L25.E121`: `w_diff=+0.043740`, `f_diff=+0.237264`, `ratio=4.24`
  - `L11.E050`: `w_diff=+0.042074`, `f_diff=+0.297701`, `ratio=14.27`
  - `L15.E065`: `w_diff=+0.040545`, `f_diff=+0.172747`, `ratio=1.39`
  - `L23.E104`: `w_diff=+0.039772`, `f_diff=+0.321688`, `ratio=12.01`
  - `L24.E064`: `w_diff=+0.039513`, `f_diff=+0.273345`, `ratio=9.26`
- Also notable in Top 15: `L13.E106` (`w_diff=+0.035280`, `f_diff=+0.299629`, `ratio=40.26`).
- **Layer distribution of Top 30**: spans Layers `4..26`, concentrated in middle-to-late layers (especially Layers `11, 14, 20` with 3 experts each; Layers `8, 9, 12, 13, 23` with 2 experts each).

### 2.3 Colab Status at Handoff
- Active runtimes: `[]` (`assignments_count: 0`)
- Balance: `299.2565972304258 CCU`
- Allocation status: `G4`, `A100 SHAPE_HIGHMEM`, `A100 SHAPE_STANDARD`, and `L4` all returned `FAILED_PRECONDITION` at `04:41Z–04:43Z` (2–3 consecutive failures; server cooldown until `04:51:25Z–04:53:24Z`). Wait ~30–60 min before retrying.

---

## 3. Critical Technical & Operational Constraints

1. **VRAM & Quantization**:
   - Standard `QuantizationMethod.BNB_4BIT` leaves 3D `Gemma4TextExperts` (~22.84B params) in BF16 (~49.78 GB total).
   - **On `L4 (24 GB)` or `A100 SHAPE_STANDARD (40 GB)`**: MUST pass `--quantization L4_NF4` (uses `l4_loader.py`).
   - **On `G4 (96 GB)` or `A100 SHAPE_HIGHMEM (80 GB)`**: can use `--quantization NONE --batch-size 64`.
   - **Never use `T4 (16 GB)`**: insufficient VRAM and no native BF16.
2. **Colab MCP Safety Rules**:
   - Always run `colab_get_balance()`, `colab_list_runtimes()`, and `colab_list_specs()` before `colab_create_runtime`.
   - Always pass `variant="VARIANT_GPU"` on both top-level and `fallback_specs`. Order: `G4 SHAPE_STANDARD -> A100 SHAPE_HIGHMEM -> A100 SHAPE_STANDARD -> L4 SHAPE_STANDARD`.
   - On `FAILED_PRECONDITION`, do NOT retry in a tight loop; verify `colab_list_runtimes() == []` and wait 30–60 min.
   - Install deps in Colab before running: `pip install -q 'heretic-llm==2.1.0'` (check that Transformers supports `transformers.models.gemma4`).
   - Monitor background runs with `colab_wait_background(timeout_seconds<=120)`.
   - Retrieve files via `colab_read_file` (use `encoding="base64"` on `.gz` or chunked reads) BEFORE deleting runtime.
   - Immediately call `colab_delete_runtime(runtime_name=...)`, verify `assignments_count == 0` via `colab_get_balance()`, append CCU usage to `ccu_history.jsonl`, and `git commit` inside `/data/Abliteration/main/`.

---

## 4. Exact Steps to Execute Phase 2

For the initial 21-case run, use the [Phase 2 run specification](docs/PHASE2_EXPERT_MASK_RUN.md) for the case list, input revisions, and checkpoint verification.

1. Acquire GPU runtime (`G4` -> `A100 HIGHMEM` -> `A100 STANDARD` -> `L4`). Record `ccu_start` and UTC start time.
2. Upload files via `colab_write_file`:
   - `scripts/gemma4_26b_a4b/l4_loader.py` -> `/content/l4_loader.py`
   - `scripts/gemma4_26b_a4b/expert_hooks.py` -> `/content/expert_hooks.py`
   - `scripts/gemma4_26b_a4b/phase2_expert_mask_ablation.py` -> `/content/phase2_expert_mask_ablation.py`
   - `results/gemma4_26b_a4b/experts/phase1_routing_profile.json` -> `/content/results_26b_experts/phase1_routing_profile.json`
3. Install packages in Colab: `pip install -q 'heretic-llm==2.1.0'`.
4. Launch Phase 2 in background (`colab_start_background`):
   - Recommended runtime budget (fits comfortably inside 1h runtime limit; `Evaluator.get_scores()` takes ~60–90s on A100, ~200s on L4):
     - On `A100-40GB` / `L4`:
       ```bash
       cd /content && PYTHONUNBUFFERED=1 python3 /content/phase2_expert_mask_ablation.py \
         --quantization L4_NF4 --batch-size 32 --top-n 15 --n-controls 3 --eval-cumulative \
         --output-json /content/results_26b_experts/phase2_mask_ablation.json
       ```
     - On `G4` / `A100-80GB`: use `--quantization NONE --batch-size 64 --top-n 20 --n-controls 5 --eval-cumulative`.
   - Note: `phase2_expert_mask_ablation.py` saves incrementally after every single evaluation and supports resuming if interrupted by uploading the partial JSON and re-running.
5. Wait via `colab_wait_background(timeout_seconds=120)`, retrieve `/content/results_26b_experts/phase2_mask_ablation.json` to `/data/Abliteration/main/results/gemma4_26b_a4b/experts/phase2_mask_ablation.json`, delete runtime immediately, verify `assignments_count == 0`, log to `ccu_history.jsonl`, and commit.
6. Analyze `ΔRefusals` and `ΔKL` across individual experts, neutral controls, and cumulative sets, then design & implement Phase 3 (`down_proj[expert_idx]` selective ARA).
