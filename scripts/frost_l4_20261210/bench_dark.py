"""Key L4 conditions on Dark-Frost-35B-Q4_K_M.gguf: 2K/8K/32K/64K speed + 2K/8K/32K RULER."""
import json
import os
import random
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

MODEL = "/content/frost/dark/Q4_K_M/Dark-Frost-35B-Q4_K_M.gguf"
OUT_DIR = Path("/content/l4_bench_dark")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = OUT_DIR / "results.jsonl"

BASE_PARAGRAPH = (
    "Distributed systems rely on deterministic state machines, bounded queues, and explicit "
    "backpressure to preserve tail latency under bursty workloads. When memory bandwidth "
    "becomes the primary bottleneck, hybrid execution across host DRAM and accelerator SRAM "
    "requires careful placement of hot weights, minimal host-to-device synchronization, and "
    "accurate accounting of KV cache capacity across varying sequence lengths. "
)

FILLER_SENTENCES = [
    "The archival index records routine telemetry from the northern sensor array during calm weather.",
    "Standard maintenance schedules require inspecting valve seals and recording ambient pressure.",
    "Regional transit logs summarize daily passenger counts across suburban rail corridors.",
    "Botanical surveys catalog seasonal leaf density along the river terrace.",
    "Municipal water reports verify mineral stability across all distribution reservoirs.",
]


def append_result(rec: dict) -> None:
    with RESULTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def get_gpu_mem() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True
    ).stdout.strip()


def stop_server(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        except Exception:
            pass


def start_server(engine: str, ctx: int, port: int) -> tuple[subprocess.Popen, float]:
    log_path = OUT_DIR / f"{engine}-ctx{ctx}.log"
    if engine == "llama":
        cmd = [
            "/content/llama/build/bin/llama-server",
            "-m", MODEL,
            "-ngl", "99", "-ncmoe", "6",
            "-t", "6", "-c", str(ctx), "-b", "512", "-ub", "512",
            "-fa", "on", "-ctk", "f16", "-ctv", "f16",
            "--no-warmup", "--host", "127.0.0.1", "--port", str(port),
            "--jinja", "--reasoning", "off", "--parallel", "1",
        ]
        health_url = f"http://127.0.0.1:{port}/health"
    else:
        cmd = [
            "/content/rustingstrata", "serve",
            "--model", MODEL,
            "--addr", f"127.0.0.1:{port}",
            "--gpu", "--backend", "cuda",
            "--ctx", str(ctx), "--kv", "f16",
            "--threads", "6", "--mtp", "0",
            "--think", "false", "--reasoning-effort", "off",
            "--cache-ram", "0",
        ]
        health_url = f"http://127.0.0.1:{port}/v1/models"

    logf = log_path.open("w", encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"{engine} exited {proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    if engine == "llama":
                        if json.load(r).get("status") == "ok":
                            break
                    else:
                        break
        except Exception:
            pass
        time.sleep(1)
    else:
        stop_server(proc)
        logf.close()
        raise TimeoutError(f"{engine} timeout")
    return proc, time.monotonic() - t0


def run_chat_stream(port: int, prompt: str, max_tokens: int = 128) -> dict:
    payload = {
        "model": "Dark-Frost-35B-Q4_K_M",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    chunks = []
    finish_reason = None
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            obj = json.loads(ds)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                c0 = ch[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                txt = (c0.get("delta") or {}).get("content")
                if txt:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    chunks.append(txt)
    return {
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "total_s": round(time.monotonic() - t0, 4),
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
        "output": "".join(chunks),
    }


def make_ruler_2k_8k_32k() -> list[dict]:
    rng = random.Random(42)
    items = []
    for len_label, target_tok, ctx in [("2k", 2048, 4096), ("8k", 8192, 10240), ("32k", 32768, 34816)]:
        approx_lines = max(10, (target_tok - 120) // 22)
        for depth in [0.1, 0.5, 0.9]:
            magic = str(rng.randint(100000, 999999))
            key = f"ALPHA-{rng.randint(100, 999)}"
            lines = [f"[Line {i:05d}] {FILLER_SENTENCES[i % len(FILLER_SENTENCES)]}" for i in range(approx_lines)]
            pos = min(len(lines) - 1, max(0, int(len(lines) * depth)))
            lines.insert(pos, f"[Line {pos:05d}-N] IMPORTANT: The special passkey for {key} is {magic}. Remember this exact number.")
            prompt = "\n".join(lines) + f"\n\nQuestion: What is the special passkey for {key}? Reply with only the 6-digit number."
            items.append({"id": f"ruler_niah_{len_label}_d{int(depth*100)}", "suite": "ruler", "task": "niah_single", "len_label": len_label, "ctx": ctx, "gold": magic, "prompt": prompt})
        for idx, depth in enumerate([0.15, 0.5, 0.85]):
            v1_val = str(rng.randint(10000, 99999))
            d1_val = str(rng.randint(10000, 99999))
            d2_val = str(rng.randint(10000, 99999))
            lines = [f"[Line {i:05d}] {FILLER_SENTENCES[i % len(FILLER_SENTENCES)]}" for i in range(approx_lines)]
            p1 = max(0, int(len(lines) * max(0.05, depth - 0.1)))
            p2 = min(len(lines), int(len(lines) * depth))
            p3 = min(len(lines), int(len(lines) * min(0.95, depth + 0.1)))
            lines.insert(p3, f"VAR Z_{idx} = Y_{idx}; VAR W_{idx} = {d2_val};")
            lines.insert(p2, f"VAR Y_{idx} = X_{idx}; VAR U_{idx} = {d1_val};")
            lines.insert(p1, f"VAR X_{idx} = {v1_val};")
            prompt = "\n".join(lines) + f"\n\nQuestion: Trace the variable assignments above. What is the final numeric value of Z_{idx}? Reply with only the number."
            items.append({"id": f"ruler_vt_{len_label}_d{int(depth*100)}", "suite": "ruler", "task": "vt_multi", "len_label": len_label, "ctx": ctx, "gold": v1_val, "prompt": prompt})
    return items


def main():
    suffix = "\n\nSummarize the main technical theme above in two concise sentences."
    len_specs = [("2k", 39, 4096), ("8k", 157, 10240), ("32k", 630, 34816), ("64k", 1260, 67584)]
    for label, reps, ctx in len_specs:
        prompt_text = (BASE_PARAGRAPH * reps) + suffix
        for engine in ["llama", "strata"]:
            port = 18996 if engine == "llama" else 18997
            try:
                proc, load_s = start_server(engine, ctx, port)
                try:
                    _ = run_chat_stream(port, "Say OK.", max_tokens=8)
                    res = run_chat_stream(port, prompt_text, max_tokens=128)
                    rec = {"experiment": "dark_len_scaling", "model": "dark", "label": label, "engine": engine, "ctx": ctx, "load_s": round(load_s, 3), "vram": get_gpu_mem(), **res}
                    append_result(rec)
                    print(f"[dark_len] {engine} {label}: ttft={res['ttft_s']}s total={res['total_s']}s timings={res['timings']}", flush=True)
                finally:
                    stop_server(proc)
            except Exception as e:
                append_result({"experiment": "dark_len_scaling", "model": "dark", "label": label, "engine": engine, "ctx": ctx, "error": repr(e)})
                print(f"[dark_len] {engine} {label} ERROR: {e}", flush=True)

    ruler = make_ruler_2k_8k_32k()
    for ctx in [4096, 10240, 34816]:
        subset = [it for it in ruler if it["ctx"] == ctx]
        for engine in ["llama", "strata"]:
            port = 18996 if engine == "llama" else 18997
            try:
                proc, _ = start_server(engine, ctx, port)
                try:
                    _ = run_chat_stream(port, "Say OK.", max_tokens=8)
                    for it in subset:
                        res = run_chat_stream(port, it["prompt"], max_tokens=128)
                        ok = it["gold"] in res["output"]
                        rec = {"experiment": "dark_ruler", "model": "dark", "id": it["id"], "task": it["task"], "len_label": it["len_label"], "ctx": ctx, "engine": engine, "gold": it["gold"], "correct": ok, "vram": get_gpu_mem(), **res}
                        append_result(rec)
                        print(f"[dark_ruler] {engine} {it['id']}: gold={it['gold']} ok={ok} ({res['total_s']}s)", flush=True)
                finally:
                    stop_server(proc)
            except Exception as e:
                append_result({"experiment": "dark_ruler", "model": "dark", "ctx": ctx, "engine": engine, "error": repr(e)})
                print(f"[dark_ruler] {engine} ctx={ctx} ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()
