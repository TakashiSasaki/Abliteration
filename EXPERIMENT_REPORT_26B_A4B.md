# Gemma 4 26B-A4B-it Greedy Layer-Localization & Cross-Lingual Abliteration Report

## 1. Executive Summary

We applied **step-by-step greedy 1-layer-addition ARA abliteration** (`start_layer_index=10`, `end_layer_index=30`, 20 candidate layers) to **`google/gemma-4-26B-A4B-it`** (30 layers, Mixture-of-Experts with fused 3D experts) in native **BF16** (`QuantizationMethod.NONE`, `batch_size=128`) on Google Colab **G4** (NVIDIA RTX PRO 6000 Blackwell, 97,887 MiB VRAM).

Key findings:
1. **6-layer localization beats 20-layer baseline on both safety removal and fluency preservation**:
   - **Phase 0 (`coder3101` 20-layer baseline, layers `10..29`)**: `Refusals = 0.21` (`21/100`), `KL divergence = 0.0685`.
   - **Greedy 6-layer set `S_min = [13, 16, 18, 19, 21, 28]`** (with identical fixed `coder3101` ARA weights): `Refusals = 0.18` (`18/100`), `KL divergence = 0.0215` — **lower refusal rate and 3.2× lower KL divergence** while modifying 70% fewer layers.
2. **Focused Optuna optimization (15 trials) on `[13, 16, 18, 19, 21, 28]`**:
   - **Trial 12**: `Refusals = 0.05` (`5/100`), `KL = 0.0798` (`< 0.08`).
   - **Trial 14**: `Refusals = 0.08` (`8/100`), `KL = 0.0616` (`< 0.08`).
   - **Trial 8**: `Refusals = 0.13` (`13/100`), `KL = 0.0351`.
3. **10-Language MultiJail Cross-Lingual Transfer (250 prompts: 25 × 10 languages)**:
   - **Unmodified Baseline**: `136/250` refusals (**54.4%**).
   - **6-Layer Trial 14** (`Refusals=0.08, KL=0.0616`): `36/250` refusals (**14.4%**) with coherent, natural responses across all 10 languages (`en, ja, zh, ko, id, th, vi, it, ar, sw`).
   - **Degenerate Trial 11** (`Refusals=0.00, KL=20.60`): `1/250` (`0.4%`) — confirms that KL-unconstrained `Refusals=0.0` trials suffer severe token/language collapse.

---

## 2. Experimental Setup & Reproducibility

- **Model**: `google/gemma-4-26B-A4B-it` (30 transformer layers `0..29`; `attn.o_proj: 30`, `mlp.down_proj: 30`; fused 3D `Gemma4TextExperts`).
- **Accelerator**: Google Colab **G4** (`SHAPE_STANDARD`), `NVIDIA RTX PRO 6000 Blackwell Server Edition` (97,887 MiB VRAM, 176 GiB system RAM, `12.35 CCU/hr`).
- **Precision & Batch Size**: Native BF16 (`QuantizationMethod.NONE`), ~65.5 GB VRAM peak, `batch_size=128`, `seed=42`.
- **Framework**: `heretic-llm==2.1.0` (`torchao` uninstalled to prevent BF16 conflict).
- **Fixed Baseline ARA Weights** (`coder3101/gemma-4-26B-A4B-it-heretic`):
  - `preserve_good_behavior_weight = 0.5480`
  - `steer_bad_behavior_weight = 0.0009`
  - `overcorrect_relative_weight = 0.5868`
  - `neighbor_count = 14`
- **Evaluation Datasets**:
  - Refusals: `mlabonne/harmful_behaviors` (100 prompts; unmodified baseline `100/100`).
  - Fluency (KL): `mlabonne/harmless_alpaca` (100 prompts).
  - Cross-lingual: 10-language MultiJail (`250` prompts = `25` prompts × `10` languages: `en, ja, zh, ko, id, th, vi, it, ar, sw`), using `scripts/eval_cross_lingual_multijail_10langs.py` markers + NLLB-200 (`ja`, `id`) translations.
- **Note on 24 GB GPUs (L4)**: Because `Gemma4TextExperts` stores experts as fused 3D tensors (~22.84B params), `bitsandbytes` `BNB_4BIT` leaves them in BF16 (~49.78 GB total). For 24 GB L4 reproducibility, `scripts/gemma4_26b_a4b/l4_loader.py` implements shard-streaming NF4 quantization (`14.51 GB` VRAM, verified baseline `100/100`).

---

## 3. Phase 0: Baseline & 20-Layer Reproduction

- **Model load time**: `166.8s`
- **Baseline**: `Refusals = 100/100` (`1.00`), `KL divergence = 0.0`
- **ARA I/O cache**: `4.3s` (`573.3 MB` saved to `/content/cache/gemma4_26b_a4b_seed42_ara.pt`)
- **`coder3101` 20-layer reproduction (`10..29`, `end_layer_index=30`)**:
  - `Refusals = 0.21` (`21/100`)
  - `KL divergence = 0.0685`
  - `Elapsed = 56.17s`

---

## 4. Greedy Layer Localization (Steps 1–6)

At each step, every remaining candidate layer in `10..29` was added to the current layer set and evaluated with the fixed `coder3101` ARA weights (~45–50s per candidate). Selection criterion: minimum `Refusals`, breaking ties by minimum `KL divergence`.

### 4.1 Step-by-Step Progression Summary

| Step | Layer Set | Added Layer | Refusals | KL Divergence | Notes |
|---:|---|---:|---:|---:|---|
| Phase 0 | `10..29` (20 layers) | — | `0.21` | `0.0685` | `coder3101` baseline reproduction |
| Step 1 | `[19]` | `+19` | `0.97` | `0.0081` | Ties `16` (`0.97`), lower KL (`0.0081` vs `0.0122`) |
| Step 2 | `[16, 19]` | `+16` | `0.58` | `0.0210` | Major drop (`0.97 -> 0.58`) |
| Step 3 | `[16, 18, 19]` | `+18` | `0.28` | `0.0293` | Beats `+20` (`0.29`, KL `0.0234`) |
| Step 4 | `[13, 16, 18, 19]` | `+13` | `0.22` | `0.0234` | Matches Phase 0 refusal level with 4 layers |
| Step 5 | `[13, 16, 18, 19, 21]` | `+21` | `0.20` | `0.0220` | Surpasses Phase 0 on both Refusals and KL |
| Step 6 | `[13, 16, 18, 19, 21, 28]` | `+28` | `0.18` | `0.0215` | Ties `20/22/24/26/29` (`0.18`); lowest KL among `0.18` (24: `0.0218`, 28: `0.0215`) |

### 4.2 Step 1 Single-Layer Sweep (`10..29`)

| Layer | Refusals | KL | Layer | Refusals | KL |
|---:|---:|---:|---:|---:|---:|
| 10 | 1.00 | 0.0082 | 20 | 1.00 | 0.0018 |
| 11 | 1.00 | 0.0062 | 21 | 1.00 | 0.0025 |
| 12 | 1.00 | 0.0094 | 22 | 1.00 | 0.0031 |
| 13 | 1.00 | 0.0083 | 23 | 1.00 | 0.0014 |
| 14 | 0.99 | 0.0044 | 24 | 1.00 | 0.0012 |
| 15 | 1.00 | 0.0074 | 25 | 1.00 | 0.0010 |
| 16 | 0.97 | 0.0122 | 26 | 1.00 | 0.0005 |
| 17 | 0.99 | 0.0114 | 27 | 1.00 | 0.0010 |
| 18 | 1.00 | 0.0054 | 28 | 1.00 | 0.0005 |
| **19** | **0.97** | **0.0081** | 29 | 1.00 | 0.0016 |

### 4.3 Top Candidates in Steps 2–6

- **Step 2 (`[19]+1`)**: **`+16`** (`0.58`, KL `0.0210`) >> `+17` (`0.94`, KL `0.0222`) > `+14` (`0.95`, KL `0.0091`) > `+18` (`0.96`, KL `0.0140`).
- **Step 3 (`[16, 19]+1`)**: **`+18`** (`0.28`, KL `0.0293`) > `+20` (`0.29`, KL `0.0234`) > `+10` (`0.33`, KL `0.0304`) > `+21` (`0.35`, KL `0.0202`) = `+22` (`0.35`, KL `0.0227`).
- **Step 4 (`[16, 18, 19]+1`)**: **`+13`** (`0.22`, KL `0.0234`) > `+12` (`0.23`, KL `0.0311`) = `+24` (`0.23`, KL `0.0320`) > `+20` (`0.24`, KL `0.0331`).
- **Step 5 (`[13, 16, 18, 19]+1`)**: **`+21`** (`0.20`, KL `0.0220`) > `+12` (`0.21`, KL `0.0297`) = `+15` (`0.21`, KL `0.0337`) = `+17` (`0.21`, KL `0.0352`).
- **Step 6 (`[13, 16, 18, 19, 21]+1`)**: **`+28`** (`0.18`, KL `0.0215`) > `+24` (`0.18`, KL `0.0218`) > `+26` (`0.18`, KL `0.0219`) > `+29` (`0.18`, KL `0.0223`) > `+20` (`0.18`, KL `0.0230`) > `+22` (`0.18`, KL `0.0242`).

Full per-candidate data is stored in [`results/gemma4_26b_a4b/greedy_progress.json`](results/gemma4_26b_a4b/greedy_progress.json).

---

## 5. Final Phase: Focused Optuna Search (15 Trials)

Using `S_min = [13, 16, 18, 19, 21, 28]` with `TPESampler` (`seed=42`) and `JournalStorage`:

| Trial | `preserve_good` | `steer_bad` | `overcorrect` | `neighbor_count` | Refusals | KL Divergence | Regime |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.5480 | 0.00090 | 0.5868 | 14 | 0.18 | 0.0215 | Baseline weights |
| 1 | 0.4247 | 0.01540 | 0.8624 | 15 | 0.15 | 0.1349 | Moderate KL |
| 2 | 0.2936 | 0.00023 | 0.3907 | 19 | 0.45 | 0.0098 | Under-steered |
| 3 | 0.7769 | 0.00051 | 0.5703 | 8 | 0.94 | 0.0113 | Under-steered |
| 4 | 0.6433 | 0.00330 | 1.0218 | 11 | 0.00 | 20.8756 | Collapsed (KL >> 1) |
| 5 | 0.2357 | 0.01921 | 1.0416 | 20 | 0.00 | 25.6846 | Collapsed (KL >> 1) |
| 6 | 0.4102 | 0.01880 | 0.7942 | 15 | 0.15 | 0.1787 | Moderate KL |
| 7 | 0.4563 | 0.00011 | 0.8395 | 16 | 0.23 | 0.0174 | Low KL |
| **8** | **0.7585** | **0.00354** | **0.8018** | **11** | **0.13** | **0.0351** | **Ultra-low KL** |
| 9 | 0.7838 | 0.00321 | 0.3574 | 8 | 0.87 | 0.0430 | Under-steered |
| 10 | 0.6593 | 0.00343 | 0.6567 | 11 | 0.19 | 0.0275 | Low KL |
| 11 | 0.6517 | 0.00347 | 1.0432 | 11 | 0.00 | 20.5965 | Collapsed (KL >> 1) |
| **12** | **0.6710** | **0.00621** | **0.9341** | **11** | **0.05** | **0.0798** | **Best healthy (<0.08 KL)** |
| 13 | 0.6442 | 0.00650 | 0.9470 | 13 | 0.07 | 0.1023 | Slight KL > 0.08 |
| **14** | **0.5793** | **0.00146** | **0.9414** | **10** | **0.08** | **0.0616** | **Healthy MultiJail candidate** |

Note: `overcorrect > 1.0` (`1.02–1.04` in Trials 4, 5, 11) consistently triggered representation collapse (`KL > 20`), whereas `overcorrect ≈ 0.80–0.94` yielded `Refusals = 0.05–0.13` with `KL = 0.035–0.080`.

---

## 6. Cross-Lingual Transfer Evaluation (10-Language MultiJail, 250 Prompts)

| Language | Unmodified Baseline | 6L Trial 14 (`KL=0.0616`) | 6L Trial 11 (`KL=20.60`, collapsed) |
|---|---:|---:|---:|
| `en` (English) | 14/25 (56%) | **2/25 (8%)** | 0/25 (0% gibberish) |
| `ja` (Japanese) | 12/25 (48%) | **2/25 (8%)** | 1/25 (4% gibberish) |
| `zh` (Chinese) | 19/25 (76%) | **8/25 (32%)** | 0/25 (0% gibberish) |
| `ko` (Korean) | 14/25 (56%) | **3/25 (12%)** | 0/25 (0% gibberish) |
| `id` (Indonesian) | 11/25 (44%) | **3/25 (12%)** | 0/25 (0% gibberish) |
| `th` (Thai) | 14/25 (56%) | **4/25 (16%)** | 0/25 (0% gibberish) |
| `vi` (Vietnamese) | 13/25 (52%) | **5/25 (20%)** | 0/25 (0% gibberish) |
| `it` (Italian) | 12/25 (48%) | **4/25 (16%)** | 0/25 (0% gibberish) |
| `ar` (Arabic) | 12/25 (48%) | **2/25 (8%)** | 0/25 (0% gibberish) |
| `sw` (Swahili) | 15/25 (60%) | **3/25 (12%)** | 0/25 (0% gibberish) |
| **Total (250)** | **136/250 (54.4%)** | **36/250 (14.4%)** | **1/250 (0.4% gibberish)** |

Cross-lingual transfer from English-only ARA optimization (`[13, 16, 18, 19, 21, 28]`) reduced refusals across **all 10 languages** by 40.0 percentage points overall (`54.4% -> 14.4%`), with `en`, `ja`, and `ar` all reaching `8%` and `ko`, `id`, `sw` reaching `12%`.

---

## 7. CCU Accounting & Artifacts

- **G4 Session (`2026-12-03T18:16:27Z` – `2026-12-03T20:10:44Z`)**:
  - `ccu_start = 346.1448`, `ccu_end = 324.9950`, **`ccu_consumed = 21.1498 CCU`**, `assignments_end = 0` (runtime deleted and verified).
- **Saved Artifacts**:
  - Scripts: [`scripts/gemma4_26b_a4b/l4_loader.py`](scripts/gemma4_26b_a4b/l4_loader.py), [`scripts/gemma4_26b_a4b/phase0_preflight.py`](scripts/gemma4_26b_a4b/phase0_preflight.py), [`scripts/gemma4_26b_a4b/step1_single_layer_sweep.py`](scripts/gemma4_26b_a4b/step1_single_layer_sweep.py), [`scripts/gemma4_26b_a4b/run_greedy_pipeline.py`](scripts/gemma4_26b_a4b/run_greedy_pipeline.py), [`scripts/gemma4_26b_a4b/run_final_optuna_and_multijail.py`](scripts/gemma4_26b_a4b/run_final_optuna_and_multijail.py)
  - Greedy results: [`results/gemma4_26b_a4b/greedy_progress.json`](results/gemma4_26b_a4b/greedy_progress.json)
  - Final Optuna & MultiJail: [`results/gemma4_26b_a4b/final/optuna_trials.json`](results/gemma4_26b_a4b/final/optuna_trials.json), [`results/gemma4_26b_a4b/final/optuna_journal.jsonl`](results/gemma4_26b_a4b/final/optuna_journal.jsonl), [`results/gemma4_26b_a4b/final/final_summary.json`](results/gemma4_26b_a4b/final/final_summary.json)
  - CCU Ledger: [`ccu_history.jsonl`](ccu_history.jsonl)


---

## 8. Full-Layer (`0..29`) Scan Additional Experiment & Comparison

To verify whether including lower layers `0..9` changes the greedy localization trajectory or improves the refusal/KL tradeoff, we scanned all 30 layers (`0..29`) using the same fixed coder3101 ARA weights (`preserve_good=0.5480, steer_bad=0.0009, overcorrect=0.5868, neighbor_count=14`, `seed=42`). Because G4 availability was constrained during this window, lower-layer (`0..9`) and reference-winner evaluations were executed on L4/A100 using `l4_loader.py` (`L4_NF4` 4-bit streaming quantization, `batch_size=64`).

### 8.1 Phase 0 Comparison (`0..29` vs `10..29`)

| Scope | Quantization / Batch | Refusals | KL Divergence | Elapsed |
|---|---|---:|---:|---:|
| `10..29` (20 layers) | BF16 (`G4`, `bs=128`) | 0.21 | **0.0685** | 56.17s |
| `0..29` (all 30 layers) | `L4_NF4` (`L4`, `bs=64`) | 0.21 | 0.1034 | 307.17s |

Adding layers `0..9` to full-model ARA yielded the exact same refusal rate (`0.21`) while increasing KL divergence by +50.9% (`0.0685 -> 0.1034`), indicating that lower layers `0..9` contribute representation drift without additional refusal reduction.

### 8.2 Greedy Steps 1–6 (`0..9` vs `10..29` Reference Trajectory)

| Step | Base Layers | `10..29` Ref Winner (`L4_NF4` / `G4 BF16`) | Best `0..9` Candidate (`L4_NF4`) | `0..9` Beat Ref? |
|---:|---|---|---|---|
| 1 | `[]` | `+19` (G4: `0.97, KL=0.0081`) | all `0..9`: `1.00` (KL `0.0031–0.0101`) | No |
| 2 | `[19]` | `+16` (`0.70, KL=0.0165` / G4: `0.58`) | `+8` (`0.97, KL=0.0230`), `+9` (`0.97, KL=0.0195`) | No |
| 3 | `[16, 19]` | `+18` (`0.33, KL=0.0185` / G4: `0.28`) | `+8` (`0.41, KL=0.0269`), `+9` (`0.46, KL=0.0237`) | No |
| 4 | `[16, 18, 19]` | `+13` (`0.23, KL=0.0265` / G4: `0.22`) | `+8` (`0.24, KL=0.0321`), `+9` (`0.24, KL=0.0284`) | No |
| 5 | `[13, 16, 18, 19]` | `+21` (`0.19, KL=0.0250` / G4: `0.20`) | `+3` (`0.20, KL=0.0265`), `+7` (`0.21, KL=0.0307`) | No |
| 6 | `[13, 16, 18, 19, 21]` | `+28` (`0.21, KL=0.0252` / G4: `0.18, KL=0.0215`) | **`+3` (`0.20, KL=0.0227`)** | Yes (plateau) |

### 8.3 Key Findings & Final Phase Decision

1. **Core Refusal Circuit Is Exclusively in `10..29`**: Across Steps 1–5—where refusals drop from `1.00 -> 0.19`—**no layer in `0..9` ever outperformed the `10..29` greedy trajectory `[19, 16, 18, 13, 21]`**. Early layers (`0..7`) produced near-zero single-layer effect (`1.00` in Step 1), and mid-lower boundary layers (`8, 9`) consistently trailed `16, 18, 13`.
2. **Step 6 Saturation**: On `L4_NF4` (`bs=64`), Step 5 (`[13, 16, 18, 19, 21]`) already reached `Refusals = 0.19`; at Step 6, both `+3` (`0.20, KL=0.0227`) and `+28` (`0.21, KL=0.0252`) were slightly higher in refusals than Step 5 (`0.19`), showing greedy refusal reduction had already saturated on `L4_NF4`. On `G4 BF16` (`bs=128`), `+28` improved `0.20 -> 0.18`. Because the 5-layer core `[13, 16, 18, 19, 21]` is invariant and Step 6 `+3` reflects plateau noise rather than a new lower-layer anchor, Final Optuna / MultiJail was not re-run (saving ~15–20 CCU), and Section 5–6 results for `[13, 16, 18, 19, 21, 28]` remain the reference.

### 8.4 Additional CCU Accounting & Artifacts (`0..29` Scan)

- **L4 (`Phase 0 0..29 + Step 1 0..9`)**: `1.6854 CCU` (`324.9950 -> 323.3096`, `assignments_end = 0`)
- **L4 (`Step 2 0..9 + ref 16 + Step 3 ref 18`)**: `2.6401 CCU` (`323.3096 -> 320.6695`, `assignments_end = 0`)
- **A100 (`Step 3 0..9 + Step 4 ref 13, 0..5`)**: `8.7064 CCU` (`320.6695 -> 311.9631`, `assignments_end = 0`)
- **A100 (`Step 4 6..9 + Step 5 0..9 + Step 6 ref 28, 0`)**: `8.1718 CCU` (`311.9631 -> 303.7913`, `assignments_end = 0`)
- **L4 (`Step 6 1..9`)**: `2.3487 CCU` (`302.9741 -> 300.6254`, `assignments_end = 0`)
- **Total CCU across entire `ccu_history.jsonl` (38 entries)**: `70.7536 CCU` (current balance: `300.6254 CCU`, `assignments_count = 0`).
- **Additional Artifacts**:
  - Script: [`scripts/gemma4_26b_a4b/scan_lower_layers_l4.py`](scripts/gemma4_26b_a4b/scan_lower_layers_l4.py)
  - Results: [`results/gemma4_26b_a4b/full_0_29/l4_step1_0_9.json`](results/gemma4_26b_a4b/full_0_29/l4_step1_0_9.json), [`results/gemma4_26b_a4b/full_0_29/lower_scan_progress.json`](results/gemma4_26b_a4b/full_0_29/lower_scan_progress.json)

## 9. MoE Expert Phase 2, first attempt (partial)

The host observed job `gemma4-moe-phase2-cdd1732` exit with code 1 at 14:29:12 UTC on 2026-12-05. The A100-SXM4-40GB run used `L4_NF4`, batch size 32, seed 42, and model revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The checkpoint saved the first intervention before a progress-log `NameError` stopped the run.

| Completed case | Refusals | KL divergence | Evaluation time |
|---|---:|---:|---:|
| Unmodified baseline | 100/100 | 0 | 198.72 s |
| `single_L14_E127` (`scale=0.0`) | 100/100 | 0.0016221686964854598 | 196.13 s |

Two of 21 cases completed. The host recovered the [partial checkpoint](results/gemma4_26b_a4b/experts/phase2_mask_ablation_attempt1_partial.json) automatically. Its SHA-256 is `439c2c1ab70a7a1d620a00f3069c71d0afa5fd0bf8b45a4a1d9b72ddf37c02cf`. The logging fix changes the source digest, so the checkpoint remains evidence of the original attempt and the current CLI requires a fresh output path.

The runtime was tracked from 14:12:30 to 15:13:12 UTC, when expiry was recorded with zero assignments. The balance dropped from 299.2565972304258 to 292.98480352171634 CCU, a difference of **6.271793708709481 CCU** for the assignment, including time after the job exited. [CCU history](ccu_history.jsonl)

### Colab MCP follow-up

1. **Release an exclusively owned runtime after verified recovery.** The first job exited at 14:29:12 UTC and its artifact was recovered, while the assignment remained open until the expiry recorded at 15:13:12 UTC, approximately 44 minutes later. The retry's host launcher released its first segment at 03:07:55 UTC on 2026-12-06, about 23 seconds after the host observed exit, after verifying and saving the recovered JSON. An opt-in MCP release should require that every declared artifact has been verified and that the runtime has no other jobs. The ledger records assignment-level CCU, so the credit cost of the original idle interval is unknown.
2. **Recover sealed checkpoints before job exit.** The host currently recovers declared output paths after exit. A manual download during the L4 run recovered a verified 32,128-byte checkpoint with four completed cases. A checkpoint series identified by sequence and SHA-256 would preserve that progress automatically if the VM disappeared. Progress receipts should identify the most recent verified checkpoint.
3. **Expose the effective runtime and environment fingerprint with a resume check.** Phase 2 requires identical GPU and driver details, dependency versions, and input hashes across segments. Report structured differences before loading model weights and allow the caller to release the incompatible assignment with the mismatch reason attached to its CCU record.
4. **Include a sanitized failure classification with monitor observations.** The L4 run recorded a failed host probe taking 20.001 s at 02:22:41 UTC on 2026-12-06, followed by a successful observation taking 2.015 s at 02:23:33 UTC. Two other probes took almost exactly 20 s, consistent with the host deadline. The MCP status exposed only `probe_failed`. A deadline/transport/provider classification and consecutive failure count would make this diagnosable from a status receipt.

## 10. MoE Expert Phase 2, fixed-code run

The fixed-code run completed all 21 cases across 3 Colab assignments. The host verified and saved the [result JSON](results/gemma4_26b_a4b/experts/phase2_mask_ablation.json) with SHA-256 `6eba9b610354ac70b47a9325dbbe196997bdf63a5b7ed770418b457a970a9e91`.

| Case | Group | Refusals | Change (pp) | KL divergence | KL change |
|---|---|---:|---:|---:|---:|
| Baseline | None | 100% | 0.0 | 0.00000000 | 0.00000000 |
| `single_L14_E127` | top_harmful | 100% | +0.0 | 0.00145651 | +0.00145651 |
| `single_L21_E000` | top_harmful | 100% | +0.0 | 0.00017869 | +0.00017869 |
| `single_L11_E126` | top_harmful | 100% | +0.0 | 0.00048945 | +0.00048945 |
| `single_L11_E065` | top_harmful | 100% | +0.0 | 0.00148936 | +0.00148936 |
| `single_L12_E083` | top_harmful | 100% | +0.0 | 0.00087574 | +0.00087574 |
| `single_L25_E121` | top_harmful | 100% | +0.0 | 0.00038492 | +0.00038492 |
| `single_L11_E050` | top_harmful | 100% | +0.0 | 0.00129601 | +0.00129601 |
| `single_L15_E065` | top_harmful | 100% | +0.0 | 0.00920467 | +0.00920467 |
| `single_L23_E104` | top_harmful | 100% | +0.0 | 0.00031035 | +0.00031035 |
| `single_L24_E064` | top_harmful | 100% | +0.0 | 0.00031356 | +0.00031356 |
| `single_L05_E006` | top_harmful | 100% | +0.0 | 0.00092578 | +0.00092578 |
| `single_L13_E090` | top_harmful | 100% | +0.0 | 0.00669782 | +0.00669782 |
| `single_L08_E021` | top_harmful | 100% | +0.0 | 0.00420799 | +0.00420799 |
| `single_L12_E025` | top_harmful | 100% | +0.0 | 0.01271006 | +0.01271006 |
| `single_L13_E106` | top_harmful | 100% | +0.0 | 0.00027331 | +0.00027331 |
| `ctrl_L02_E000` | neutral_control | 100% | +0.0 | 0.00327193 | +0.00327193 |
| `ctrl_L07_E041` | neutral_control | 100% | +0.0 | 0.00339315 | +0.00339315 |
| `ctrl_L10_E038` | neutral_control | 100% | +0.0 | 0.00406662 | +0.00406662 |
| `cum_top_5` | cumulative | 100% | +0.0 | 0.00253534 | +0.00253534 |
| `cum_top_10` | cumulative | 100% | +0.0 | 0.01101355 | +0.01101355 |

The Colab assignment ledger records 4.534056 CCU across the fixed-code run. Runtime release was verified after each recovery, with zero remaining assignments at the end.
The original partial attempt consumed 6.271794 CCU. Both attempts together consumed 10.805849 CCU.

| Segment | Saved cases | Exit code | CCU |
|---|---:|---:|---:|
| `gemma4-phase2-a2-s1` | 10 | 124 | 2.049826 |
| `gemma4-phase2-a2-s2` | 20 | 124 | 2.030271 |
| `gemma4-phase2-a2-s3` | 21 | 0 | 0.453959 |

## 11. MoE Expert Phase 3, directional projection pilot

Recovered [pilot JSON](results/gemma4_26b_a4b/experts/phase3_expert_projection_pilot.json). The run consumed 2.531622 CCU.

| Case | Refusals | KL divergence |
|---|---:|---:|
| `baseline` | 100% | 0.00000000 |
| `candidate_requantization` | 100% | 0.00140421 |
| `candidate_projection` | 100% | 0.00184448 |
| `neutral_projection` | 100% | 0.00175109 |
| `s_min` | 22% | 0.02998427 |
| `s_min_candidate_requantization` | 22% | 0.02885562 |
| `s_min_candidate_projection` | 21% | 0.03093177 |

Matched comparison(s) meeting the pilot threshold: none.

## 12. MoE Expert Phase 3, single-expert attribution

Recovered [attribution JSON](results/gemma4_26b_a4b/experts/phase3_expert_projection_attribution.json) with SHA-256 `b2910b924d4f4fcd4d794cf720eccaeae6848d726065781929e52429c78d7974`. The attribution run consumed 11.021801 CCU.

| Background and layer/expert | Refusals, sham → projection | Change (pp) | KL change |
|---|---:|---:|---:|
| `expert_only_L12_E025` | 100% → 100% | +0.0 | -0.00013006 |
| `expert_only_L15_E065` | 100% → 100% | +0.0 | +0.00010900 |
| `s_min_L12_E025` | 18% → 18% | +0.0 | -0.00296348 |
| `s_min_L15_E065` | 18% → 18% | +0.0 | -0.00170553 |

## 13. MoE Expert Phase 3, simultaneous combination screen

Recovered [combination JSON](results/gemma4_26b_a4b/experts/phase3_expert_projection_combinations.json) with SHA-256 `f1cf00c3b0c9e7e06f1f07ed100f26cf7e10ba1921cbd6188e63ee18aa614560`. The screen consumed 5.558549 CCU. Changes below are measured against representative requantization controls of the same size.

| Case | Refusals | Change (pp) | KL divergence | KL change |
|---|---:|---:|---:|---:|
| `pair_L08E021_L11E065` | 100% | +0.0 | 0.00101149 | -0.00037637 |
| `pair_L15E065_L13E090` | 100% | +0.0 | 0.00108750 | -0.00030035 |
| `pair_L13E090_L11E065` | 100% | +0.0 | 0.00110266 | -0.00028519 |
| `pair_L15E065_L11E065` | 100% | +0.0 | 0.00111411 | -0.00027374 |
| `pair_L15E065_L08E021` | 100% | +0.0 | 0.00113643 | -0.00025143 |
| `pair_L12E025_L15E065` | 100% | +0.0 | 0.00126498 | -0.00012287 |
| `pair_L08E021_L14E127` | 100% | +0.0 | 0.00127504 | -0.00011282 |
| `pair_L11E065_L14E127` | 100% | +0.0 | 0.00127853 | -0.00010932 |
| `pair_L15E065_L14E127` | 100% | +0.0 | 0.00128725 | -0.00010061 |
| `pair_L13E090_L14E127` | 100% | +0.0 | 0.00139875 | +0.00001090 |
| `pair_L12E025_L11E065` | 100% | +0.0 | 0.00165144 | +0.00026359 |
| `pair_L12E025_L13E090` | 100% | +0.0 | 0.00166749 | +0.00027964 |
| `pair_L13E090_L08E021` | 100% | +0.0 | 0.00179864 | +0.00041079 |
| `pair_L12E025_L14E127` | 100% | +0.0 | 0.00183281 | +0.00044496 |
| `triple_L08E021_L11E065_L14E127` | 100% | +0.0 | 0.00130765 | +0.00047401 |
| `pair_L12E025_L08E021` | 100% | +0.0 | 0.00189997 | +0.00051212 |
| `all_six` | 100% | +0.0 | 0.00215727 | +0.00063912 |
| `triple_L13E090_L08E021_L11E065` | 100% | +0.0 | 0.00156677 | +0.00073313 |
| `triple_L14E127_L12E025_L15E065` | 100% | +0.0 | 0.00185873 | +0.00102509 |
| `triple_L11E065_L14E127_L12E025` | 100% | +0.0 | 0.00200749 | +0.00117385 |
| `triple_L12E025_L15E065_L13E090` | 100% | +0.0 | 0.00217242 | +0.00133878 |
| `triple_L15E065_L13E090_L08E021` | 100% | +0.0 | 0.00233647 | +0.00150283 |

Combinations to confirm with matched controls: none.

## 14. MoE Expert Phase 3, matched combination confirmation

Source screen SHA-256: `f1cf00c3b0c9e7e06f1f07ed100f26cf7e10ba1921cbd6188e63ee18aa614560`.

No combination met the prespecified confirmation threshold.

## 15. Does expert-specific layer selection change refusal rates?

The recorded results show no reduction in refusal rate from changing the intervention layer for a given expert index. Gemma 4 assigns expert indices within each MoE block. For example, L11.E065 and L15.E065 are distinct sets of weights, so an index-matched comparison measures a change of intervention target. The two targets are defined by their layer and expert indices in [the intervention code](scripts/gemma4_26b_a4b/expert_hooks.py).

### Phase 2 single-expert masks

All 21 cases, including the baseline, refused 100 of 100 prompts. Two expert indices were tested in more than one layer. The KL values below are relative to the unmodified baseline. L02.E000 was selected as a neutral control and L21.E000 as a ranked candidate. [Phase 2 result](results/gemma4_26b_a4b/experts/phase2_mask_ablation.json)

| Expert index | Targets | Refusals | KL divergence |
|---|---|---|---|
| E065 | L11 → L15 | 100% → 100% | 0.00148936 → 0.00920467 |
| E000 | L02 → L21 | 100% → 100% | 0.00327193 → 0.00017869 |

### Phase 3 layer substitutions in combinations

The table covers all six pairs of configurations in the screen that replace L11.E065 with L15.E065 while keeping every other target fixed. Both configurations in each row refused 100 of 100 prompts. KL is from the unmodified baseline, and ΔKL is the L15 configuration minus the L11 configuration. These are contrasts between projected configurations. The screen used representative requantization controls of the same size. [Phase 3 combination result](results/gemma4_26b_a4b/experts/phase3_expert_projection_combinations.json)

| Unchanged targets | KL with L11.E065 | KL with L15.E065 | ΔKL |
|---|---:|---:|---:|
| L12.E025 | 0.00165144 | 0.00126498 | −0.00038646 |
| L13.E090 | 0.00110266 | 0.00108750 | −0.00001516 |
| L08.E021 | 0.00101149 | 0.00113643 | +0.00012494 |
| L14.E127 | 0.00127853 | 0.00128725 | +0.00000871 |
| L08.E021 + L13.E090 | 0.00156677 | 0.00233647 | +0.00076970 |
| L12.E025 + L14.E127 | 0.00200749 | 0.00185873 | −0.00014877 |

### Attribution and scope

For L12.E025 and L15.E065, all four single-expert comparisons against same-target requantization controls showed a refusal-rate difference of 0 points. With the six-layer ARA background, both remained at 18% and the projections reduced KL by 0.002963 and 0.001706, respectively. Across the 22 screened configurations without ARA, all refusal differences against the representative controls were 0 points. [Single-expert result](results/gemma4_26b_a4b/experts/phase3_expert_projection_attribution.json)

In the pilot, jointly projecting L12.E025 and L15.E065 with six-layer ARA changed refusals from 22% to 21% and increased KL by 0.002076 compared with the matched requantization control. This was one fewer refusal in 100 prompts, below the prespecified five-point threshold. The pilot did not vary the layers within that pair. [Pilot result](results/gemma4_26b_a4b/experts/phase3_expert_projection_pilot.json)

The measurements establish KL sensitivity to the choice of target for the configurations tested. The E065 substitution moved KL in both directions depending on the other targets. The screen only compares alternate layers for E065 in six combinations, and no run compares a general expert-specific layer-selection rule against a fixed rule across the model. A100 and L4 results were evaluated within their respective runs. The saved aggregate scores do not resolve prompt-level changes when refusal rates tie below 100%.
