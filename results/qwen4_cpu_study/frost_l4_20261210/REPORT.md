# Frost-35B (Cyber-Frost / Dark-Frost) L4 推論・長文性能比較 (2026-12-10)

## 1. 実験環境・固定リビジョン・モデル検証

- **GPU / VM**: Google Colab Pro `VARIANT_GPU / L4 / SHAPE_STANDARD`（2台の L4 VM を順次使用、両機とも同一仕様）
  - GPU: `NVIDIA L4`（VRAM `23,034 MiB`、Driver `580.82.07`、CUDA `13.0` / `nvcc 13.0.88`）
  - CPU: `Intel(R) Xeon(R) CPU @ 2.20GHz`（12 vCPU / 6 cores × 2 threads）
  - RAM: `MemTotal: 55,530,568 kB`（約 52.96 GiB、Swap 0）
  - 課金速度: `2.73 CCU/hour`
- **モデル（SHA-256 全ファイル照合済み）**:
  - **Cyber-Frost-35B**: `freakyskittle/Cyber-Frost-35B-GGUF` (rev `a99be69a7d18c51a8feb7604ec278f17e1505434`), `Q4_K_M/Cyber-Frost-35B-Q4_K_M.gguf` (`33,504,618,272 bytes`, SHA-256 `a894153df0615b62b35038c2399f71f807b9294be8590d6034f969db9cd03b2d` — Q8_0 からの再量子化版)
  - **Dark-Frost-35B**: `freakyskittle/Dark-Frost-35B-GGUF` (rev `79e48ae7cdb62e5b4251f5e9cbe6f6893adda404`), `Q4_K_M/Dark-Frost-35B-Q4_K_M.gguf` (`33,504,618,368 bytes`, SHA-256 `23d391dfddf55dde79fed45f70cb2c5602071628707efe89c8b825c596ba8ec9`)
- **ランタイム**:
  - **llama.cpp**: commit `6606b17dd38199a6320ea788536ab14007ebe60c` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release`)
  - **RustingStrata**: `v1.8.2` (`rustingstrata-linux-x86_64`, SHA-256 `52ada220b4dcef5f6aff731ed013ce2900cd9c7e159bdd3b17dae1e32fcac3e4`, `--gpu --backend cuda`)
  - 両ランタイムとも Cyber-Frost / Dark-Frost の `qwen4exp` GGUF、L4 CUDA 実行、および CPU オフロードに対応することを確認した。

## 2. 比較条件と揃えられない項目

- **共通設定**: `temperature=0` (greedy)、`seed=42`、KV 精度 `f16`、`threads=6`、MTP 無効 (`--mtp 0` / 無効)、thinking off (`--reasoning off` / `--think false --reasoning-effort off` + `chat_template_kwargs.enable_thinking=False`)、`max_tokens=128`（短文・長文スケール・評価共通）。
- **揃えられない項目（重要）**:
  1. **GPU/CPU エキスパート配置方式**: `llama.cpp` は `-ngl 99 -ncmoe 6` を使用し、全コンテキスト長で先頭 6 層の MoE エキスパートを CPU、残り 34 層＋非エキスパート層＋KV キャッシュを L4 GPU に固定配置した（`ctx=65536` で VRAM `19,632 MiB` 使用）。参考として `-cmoe`（全 40 層 MoE を CPU 配置）も `ctx=2048`/`65536` で計測し、それぞれ `24.60` / `16.65 tok/s`（VRAM `2,184` / `3,950 MiB`）だった。一方 `RustingStrata --gpu` は `vram-margin`（既定 512 MB）の範囲で全 10,240 エキスパート中できるだけ多くを GPU に配置する動的・プロファイル駆動方式を取り、`ctx=2048` で `10,240/10,240`、`ctx=32768` で `10,080/10,240`、`ctx=65536` で `9,700/10,240` エキスパートを GPU に置いた（VRAM `21,292–22,276 MiB`）。
  2. **プレフィックスキャッシュ**: `llama-server` は `cache_prompt: false` で毎回 `cache_n=0` となるが、`rustingstrata serve` は `--cache-ram 0` を指定しても**直前リクエストと先頭一致する単一スロット内プレフィックスを VRAM 上で自動再利用**する（同一短文の連続実行で `cache_n=26` が発生）。そのため入力長スケーリングでは異なるプレフィックスのウォームアップを挟み、コールドプリフィル (`cache_n=0`) を計測した。
  3. **起動時 NVRTC**: `RustingStrata` 初回 CUDA 起動時は `sm_89` 用 NVRTC カーネルコンパイルに約 5 分かかる（2回目以降はキャッシュ済みで数秒）。

## 3. 短文入力 × 最大コンテキスト長 (`ctx`) 変更試験 (Cyber-Frost)

同一短文 (`"Explain photosynthesis in one sentence."`, `prompt_n=31`, `max_tokens=128`, 出力 `46–47 tok`) を `ctx=2048, 8192, 32768, 65536` で実行し、確保枠サイズの影響を分離した（各条件ウォームアップ 1 回＋本計測 2 回）。

| Engine | `ctx` | VRAM (MiB) | Warmup TTFT / Total (s) | Warmup Decode (tok/s) | Meas 1–2 Decode (tok/s) | 備考 |
|---|---:|---:|---:|---:|---:|---|
| llama.cpp (`-ncmoe 6`) | 2048 | 17,900 | 0.462 / 1.274 | 56.68 | 59.80 / 60.47 | `cache_n=0` |
| llama.cpp (`-ncmoe 6`) | 8192 | 18,050 | 0.464 / 1.315 | 54.00 | 56.66 / 53.97 | `cache_n=0` |
| llama.cpp (`-ncmoe 6`) | 32768 | 18,824 | 0.453 / 1.273 | 56.07 | 59.74 / 60.23 | `cache_n=0` |
| llama.cpp (`-ncmoe 6`) | 65536 | 19,632 | 0.449 / 1.258 | 57.10 | 60.32 / 60.07 | `cache_n=0` |
| RustingStrata (`--gpu`) | 2048 | 21,292 | 6.381 / 7.140 | 60.54 | 62.84 / 63.30 | Meas は `cache_n=26` |
| RustingStrata (`--gpu`) | 8192 | 21,964 | 0.289 / 1.044 | 60.96 | 63.49 / 63.43 | Meas は `cache_n=26` |
| RustingStrata (`--gpu`) | 32768 | 22,192 | 0.283 / 1.051 | 60.55 | 62.24 / 62.42 | Meas は `cache_n=26` |
| RustingStrata (`--gpu`) | 65536 | 22,192 | 0.288 / 1.053 | 60.75 | 62.51 / 62.32 | Meas は `cache_n=26` |

- `ctx` を 2K から 64K に増やしても、`llama.cpp (-ncmoe 6)`・`RustingStrata (--gpu)` ともに短文時のデコード速度はほぼ一定（約 60 tok/s vs 約 62–63 tok/s）だった。

## 4. 実入力長スケーリング (Cyber-Frost & Dark-Frost, 全件 `cache_n=0`)

| Model | Input (`ctx`) | `prompt_n` | llama.cpp Prefill (tok/s) | llama.cpp TTFT (s) | llama.cpp Decode (tok/s) | Strata Prefill (tok/s) | Strata TTFT (s) | Strata Decode (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cyber-Frost | 2K (`4096`) | 2,078 | 826.1 / 862.2 | 2.55 / 2.42 | 55.25 / 59.08 | 1,793.3 | 1.17 | 60.42 |
| Cyber-Frost | 8K (`10240`) | 8,198 | 995.0 / 1,000.5 | 8.29 / 8.21 | 57.13 / 58.27 | 2,009.9 | 4.10 | 60.26 |
| Cyber-Frost | 32K (`34816`) | 32,814 | 997.7 | 32.99 | 54.22 | 1,824.8 | 18.06 | 57.18 |
| Cyber-Frost | 64K (`67584`) | 65,590 | 1,005.5 | 65.40 | 53.81 | 1,598.8 | 41.19 | 56.99 |
| Dark-Frost | 2K (`4096`) | 2,690 | 715.9 | 3.79 | 45.55 | 1,853.1 | 1.46 | 61.24 |
| Dark-Frost | 8K (`10240`) | 8,130 | 970.7 | 8.43 | 55.43 | 1,954.3 | 4.18 | 58.94 |
| Dark-Frost | 32K (`34816`) | 32,678 | 997.6 | 32.86 | 53.70 | 1,770.0 | 18.54 | 56.91 |
| Dark-Frost | 64K (`67584`) | 65,318 | 1,004.0 | 65.23 | 52.20 | 1,563.5 | 41.94 | 56.97 |

- **主な傾向**: `RustingStrata` は `llama.cpp (-ncmoe 6)` に対して **プリフィルが約 1.56–2.01 倍高速**（64K で TTFT 41.2s vs 65.4s）、デコードも各長さで数 tok/s 高い。一方、`RustingStrata` のプリフィル速度は 8K (`2,010 tok/s`) をピークに 64K (`1,599 tok/s`) で約 20% 低下した（VRAM 上のエキスパート数が 10,240 → 9,700 に減少した影響と整合）。

## 5. 長文精度評価 (RULER & LongBench v2, 探索的小標本)

### 5.1 RULER (`niah_single` 3深度 + `vt_multi` 3深度)

| Model | Length (`ctx`) | llama.cpp `niah` | llama.cpp `vt` | Strata `niah` | Strata `vt` |
|---|---|---:|---:|---:|---:|
| Cyber-Frost | 2K (`4096`) | 3/3 | 3/3 | 3/3 | 3/3 |
| Cyber-Frost | 8K (`10240`) | 3/3 | 1/3 | 3/3 | 1/3 |
| Cyber-Frost | 32K (`34816`) | 3/3 | 3/3 | 3/3 | 3/3 |
| Cyber-Frost | 64K (`69632`) | 3/3 | 3/3 | *未計測 (VM1期限)* | *未計測 (VM1期限)* |
| Dark-Frost | 2K (`4096`) | 3/3 | 3/3 | 3/3 | 3/3 |
| Dark-Frost | 8K (`10240`) | 3/3 | 3/3 | 3/3 | 3/3 |
| Dark-Frost | 32K (`34816`) | 3/3 | 3/3 | 3/3 | 3/3 |

- 同一モデル・同一条件で比較できた範囲（Cyber-Frost 2K/8K/32K、Dark-Frost 2K/8K/32K）において、`llama.cpp` と `RustingStrata` の RULER 正解数は**全問題で完全一致**した（Cyber-Frost 8K `vt_multi` の 2 問失敗も同じ誤答値 `36062`, `64987` を出力）。

### 5.2 LongBench v2 (`THUDM/LongBench-v2`, 途中切断なし, `thinking=off`, `max_tokens=128`)

- `32k_short`（6 ドメインから各 1 問、実入力 13,218–27,547 tok、`ctx=34816`）:
  - **llama.cpp**: `0/6`（うち 4 件は `stop` で誤答 `A/D/D/A`、2 件は推論途中で `finish_reason=length` 打切り `NONE`）
  - **RustingStrata**: `0/6`（全 6 問で llama.cpp と**完全同一の選択・打切り** `A/D/NONE/D/A/NONE`）
- `64k_medium`（1 問のみ VM1 期限前に完了、`54,567 tok`, `ctx=69632`）:
  - **llama.cpp**: `0/1`（`lbv2_66f97d7fbb02136c067c56b2`, `pred=C`, `gold=A`, `finish_reason=stop`, `129.86s`）

## 6. 失敗・未検証事項・CCU 実績

- **失敗・未検証事項**:
  - `bench_phase2.py` 初回（1行あたり 16 tok 見積もり）および 2 回目の 64K（`67,847 tok` に対し `ctx=67584`）と `bench_dark.py` 初回 `8k/32k/64k` でプロンプト長超過による `HTTP 400` が発生し、`ctx=69632` および反復数補正で再実行した。
  - Cyber-Frost 64K 評価の `RustingStrata` 分、LongBench v2 `64k_medium` の残り 3 問、128K コンテキスト、KV 量子化・投機デコード (`--mtp`) 比較は時間制約により未実施。
- **CCU 実績（上限 12 CCU に対し実績 4.2612 CCU）**:
  - 開始残高 (`00:25:30Z`): `267.72084587533095 CCU`
  - VM1 (`frost-l4-compare-1210`) 終了残高 (`01:24:49Z`): `265.267217951245 CCU`（消費 `2.4536 CCU`）
  - VM2 (`frost-l4-dark-1210`) 終了残高 (`02:00:41Z`): `263.45961194420937 CCU`（消費 `1.8076 CCU`）
  - **合計消費**: `4.2612 CCU`、終了時 `assignments_count=0`、`consumption_rate_hourly=0`、ランタイム一覧空を確認済み。
- **成果物パス**:
  - スクリプト: [`scripts/frost_l4_20261210/`](file:///data/Abliteration/main/scripts/frost_l4_20261210/) (`bench_phase1.py`, `bench_phase2.py`, `bench_dark.py`)
  - 結果・ログ: [`results/qwen4_cpu_study/frost_l4_20261210/`](file:///data/Abliteration/main/results/qwen4_cpu_study/frost_l4_20261210/) (`ccu_history.jsonl`, `phase1.tar.gz`, `l4_bench_phase1/results.jsonl`, `l4_bench_phase2/results.jsonl`, `l4_bench_dark/results.jsonl`)
