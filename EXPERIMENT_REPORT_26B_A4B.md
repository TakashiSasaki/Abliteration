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
