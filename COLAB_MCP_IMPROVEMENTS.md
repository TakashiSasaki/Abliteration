# Colab MCP Improvement Analysis (from the Gemma-4-26B-A4B MoE expert session)

Date: 2026-12-05 · Author: agy · Target repo for fixes: `/data/colab-mcp/main/` (bare: `/data/colab-mcp/.bare/`; service `colab-mcp-http.service`, skill `google-colab`)

> Scope: only things **observed in this session** are listed as facts. Proposals are marked *(proposal)*. No Colab MCP code was changed here.

## 1. Observed facts (evidence)

| # | Observation | Evidence |
|---|---|---|
| F1 | GPU allocation was the dominant bottleneck. Attempts at ~01:09Z, 02:22Z, 03:01Z, 03:09Z, 04:11Z, 04:27Z, 04:40Z: only the 04:11Z attempt succeeded (G4 and A100 HIGHMEM failed, **A100 SHAPE_STANDARD allocated**); all others failed on G4/A100/L4. | session tool outputs |
| F2 | Failure error only names the *last* spec: `Precondition check failed. [spec: VARIANT_GPU/L4/SHAPE_STANDARD] Check colab_list_runtimes before retrying...`. Per-spec `attempted_specs` appears only on success. Cause (capacity vs quota vs cooldown) is not distinguishable. | error text vs. success payload with `attempted_specs` |
| F3 | A failed multi-spec create took ~2.8 min (04:40:43 → 04:43:27); a success with 2 prior failures took ~82 s. The call blocks the agent turn. | timestamps |
| F4 | `colab_get_balance.recent_allocation_failures` exposes per-spec `consecutive_failures` and `cooldown_until`; cooldown grew from ~5 min (1 failure) to ~10 min (2–3 failures). This is the only structured failure signal and is easy to miss. | balance outputs 03:09, 04:43 |
| F5 | `colab_list_specs` returns only `eligible: true/false`; it says nothing about current availability. | list_specs output |
| F6 | `colab_create_runtime` needs `variant="VARIANT_GPU"` on the top level **and** in each `fallback_specs` item; default is `VARIANT_CPU` (invalid argument for GPU accelerators). | earlier session record |
| F7 | Runtime lifetime is ~1 h: `remaining_seconds: 3599`, `expire_time = create + 1h`. Earlier in the project, results were lost when a runtime expired before retrieval. | create output |
| F8 | Fresh runtimes lack `heretic` and `bitsandbytes` (`transformers 5.24.0` present). `pip install -q heretic-llm bitsandbytes` took ~41 s every runtime. | execute_code outputs |
| F9 | Per run, model load (HF download + NF4 shard streaming) dominated wall time: Phase 1 launched 04:14:15, finished before 04:20:35, while the profiling itself was only 28 s + 24 s. Model weights are re-downloaded every fresh runtime. | job log |
| F10 | `colab_read_file` file retrieval: skill says use `max_bytes=8000` chunks for files >10 KB. The Phase 1 JSON was 620,199 B (≈78 chunks). Workaround that worked: gzip on the VM (→119,672 B), one `encoding="base64"` read with `max_bytes=262144`; result was auto-saved to a `.system_generated/steps/<n>/output.txt` file; decode on host. | steps 1695 |
| F11 | `colab_read_file` receipt `sha256` is the hash of the **returned chunk**, not of the whole remote file (first chunk's receipt hash ≠ whole-file hash; the gz read's receipt hash matched the gz bytes). There is no whole-file hash to verify a multi-chunk download against. | failed then fixed verification |
| F12 | `colab_wait_background` log_tail includes raw `\r` tqdm progress lines (dataset "Generating split" bars) that waste context. | wait outputs 04:20 |
| F13 | `colab_write_file(local_path=...)` worked very well (sha256 verified, 1 call per file, atomic). `colab_start_background` + `colab_wait_background(<=120 s)` + `job_id` worked as designed and `colab_delete_runtime` returned tracked job states. | outputs |
| F14 | CCU: Phase 1 on A100-40GB, ~8.7 min wall → 0.5705 CCU (300.6254 → 300.0549), i.e. roughly 3.9 CCU/h by simple division (derived, not an official rate). | ccu_history.jsonl |
| F15 | Long waits for capacity are expensive if held in an LLM session (token-hygiene rule: cache TTL expiry). I used `schedule` + manual retries; each retry cost 3 tool calls (balance/list/specs) + create + 2 verification calls. | session |

## 2. Proposed improvements (prioritized)

### P0 — Reliability / data safety
1. **`colab_download_file` (or `local_path` on `colab_read_file`)** *(proposal)*: stream remote file → host path with ranged requests, **whole-file SHA-256** (computed on VM, returned in receipt, verified on host), resume support, no base64 in LLM context. Removes F10/F11 workarounds. Also add `whole_file_sha256` and `total_size` to every `colab_read_file` receipt.
2. **Pre-expiry safety net** *(proposal)*: a `colab_sync_artifacts(target, remote_globs, local_dir)` tool plus an optional `auto_sync` option on `colab_create_runtime` / `colab_start_background` that pulls given paths to `~/.local/state/colab-mcp/artifacts/<runtime>/` when the job exits or when `remaining_seconds < N`. Include `remaining_seconds` in every `colab_wait_background` result so agents can see it. (F7)

### P1 — Allocation UX
3. **Structured failure details on create** *(proposal)*: return `attempted_specs[]` with `provider_code`, `local_cooldown`/`quota`/`capacity` classification **in the error path too** (F2), plus `next_retry_not_before` (derive from `recent_allocation_failures`).
4. **Server-side wait-for-capacity** *(proposal)*: `colab_create_runtime(wait_for_capacity_seconds=…, backoff=…)` or a separate job-style API (`colab_request_runtime` → request id, `colab_check_request`) that polls with exponential backoff, honors cooldowns, and returns when allocated — so the LLM session does not hold polling (F3, F15). Must never create >1 runtime and must respect the existing cooldown guard.
5. **Allocation history/probability hint** *(proposal)*: keep a local rolling record (per spec, per hour-of-day) of success/failure in `~/.local/state/colab-mcp/` and surface a `likely_available` hint in `colab_list_specs` (F1, F5). Mark clearly as heuristic.
6. **Single-call preflight** *(proposal)*: `colab_preflight()` returning balance, assignments, active runtimes, spec eligibility and cooldowns in one call (replaces the mandatory 3-call check; F15).

### P2 — Efficiency
7. **Bootstrap/environment spec** *(proposal)*: `colab_create_runtime(setup={pip:[…], env:{…}, files:[…]})` or a reusable named "profile" (e.g. `abliteration-heretic`) so the 41 s `pip install` and file uploads (F8, F13) happen server-side right after allocation.
8. **Model/weights cache** *(proposal)*: optional HF cache pre-warm via a mounted Drive/GCS cache dir keyed by model id to cut the ~5 min per-run load (F9). Needs a design decision (Drive quota, token scope; see `google-drive` skill).
9. **Log tail sanitizer**: collapse `\r` progress updates (keep last frame) in `colab_wait_background` / `colab_check_background` `log_tail`; optionally `tail_lines` filter regex (F12).
10. **Doc fix in the `google-colab` skill**: replace the blanket "`max_bytes=8000` chunks for >10 KB" guidance with: prefer gzip + single base64 read (≤4 MiB) until item 1 exists; note that receipt sha256 is per-chunk (F10, F11). Also add `A100 SHAPE_STANDARD (40 GB) ⇒ L4_NF4 required for gemma-4-26B` note and the observed 1 h lifetime.

## 3. Suggested implementation order & acceptance checks
1. Items 1 + 10 (low risk, immediate value). Test: round-trip a 700 KB JSON and a 50 MB binary; compare whole-file sha256; kill mid-download and resume.
2. Items 3 + 6. Test: force FAILED_PRECONDITION (use currently exhausted pool or a mocked provider) and assert per-spec detail + `next_retry_not_before`.
3. Item 4 (design review first; ensure no duplicate-runtime risk, respects cooldowns, cancellable).
4. Items 2, 7, 9, then 5 and 8.
Verification for all: unit tests in `/data/colab-mcp/main/`, build per `/data/AGENTS.md` and workspace-layout rules (SemVer `+local.<sha>` stamping for custom builds, root-only runtime deploy, `systemctl --user restart colab-mcp-http.service` only after confirming no active runtimes/background jobs).

## 4. Constraints for the implementing agent
- Never spend CCU just to test: use fakes/mocks; if a live check is unavoidable use the cheapest spec for <2 min and delete it, verify `assignments_count == 0`, and log to `/data/Abliteration/main/ccu_history.jsonl`.
- Do not change production service config/secrets; do not log tokens (connection info is already redacted in outputs).
- Follow the skill/Mnemosyne rule: methods go to the `google-colab` skill, facts to Mnemosyne.
- Related project handoff: `/data/Abliteration/main/HANDOFF_26B_EXPERTS.md` (Phase 2 awaiting GPU capacity).
