"""Phase 1 L4 benchmark: short-input ctx scaling + actual input length scaling (2K, 8K, 32K, 64K) for llama.cpp and RustingStrata."""
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

MODEL = "/content/frost/cyber/Q4_K_M/Cyber-Frost-35B-Q4_K_M.gguf"
OUT_DIR = Path("/content/l4_bench_phase1")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = OUT_DIR / "results.jsonl"

SHORT_PROMPT = "Explain photosynthesis in one sentence."

BASE_PARAGRAPH = (
    "Distributed systems rely on deterministic state machines, bounded queues, and explicit "
    "backpressure to preserve tail latency under bursty workloads. When memory bandwidth "
    "becomes the primary bottleneck, hybrid execution across host DRAM and accelerator SRAM "
    "requires careful placement of hot weights, minimal host-to-device synchronization, and "
    "accurate accounting of KV cache capacity across varying sequence lengths. "
)


def append_result(rec: dict) -> None:
    with RESULTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def get_gpu_mem() -> str:
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    return p.stdout.strip()


def get_proc_mem(pid: int) -> dict:
    try:
        txt = Path(f"/proc/{pid}/status").read_text()
        out = {}
        for line in txt.splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:")):
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
        return out
    except Exception as e:
        return {"error": repr(e)}


def start_server(engine: str, ctx: int, port: int) -> tuple[subprocess.Popen, float, Path]:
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
    elif engine == "strata":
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
    else:
        raise ValueError(engine)

    logf = log_path.open("w", encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(120):
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"{engine} exited {proc.returncode}: {log_path.read_text()[-1000:]}")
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
        raise TimeoutError(f"{engine} startup timeout")

    load_s = time.monotonic() - t0
    return proc, load_s, log_path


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


def run_chat_stream(port: int, prompt: str, max_tokens: int = 128) -> dict:
    payload = {
        "model": "Cyber-Frost-35B-Q4_K_M",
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
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    chunks.append(txt)
    total_s = time.monotonic() - t0
    return {
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "total_s": round(total_s, 4),
        "finish_reason": finish_reason,
        "usage": usage,
        "timings": timings,
        "output": "".join(chunks),
    }


def build_prompt_for_tokens(target_tokens: int, llama_port: int) -> tuple[str, int]:
    suffix = "\n\nSummarize the main technical theme above in two concise sentences."
    # Estimate ~52 tokens per BASE_PARAGRAPH
    reps = max(1, (target_tokens - 40) // 52)
    text = (BASE_PARAGRAPH * reps) + suffix
    for _ in range(12):
        req = urllib.request.Request(
            f"http://127.0.0.1:{llama_port}/tokenize",
            json.dumps({"content": text, "add_special": False}).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            toks = len(json.load(r)["tokens"])
        if abs(toks - target_tokens) <= 64:
            return text, toks
        if toks < target_tokens:
            need = max(1, (target_tokens - toks) // 52)
            text = (BASE_PARAGRAPH * (reps + need)) + suffix
            reps += need
        else:
            drop = max(1, (toks - target_tokens) // 52)
            reps = max(1, reps - drop)
            text = (BASE_PARAGRAPH * reps) + suffix
    return text, toks


def main():
    # Step A: build exact prompts for 2K, 8K, 32K, 64K using llama tokenizer
    prompts_file = OUT_DIR / "prompts.json"
    if not prompts_file.exists():
        proc, _, _ = start_server("llama", 2048, 18995)
        try:
            prompts = {}
            for label, target in [("2k", 2048), ("8k", 8192), ("32k", 32768), ("64k", 65536)]:
                txt, ntok = build_prompt_for_tokens(target, 18995)
                prompts[label] = {"target": target, "raw_tokens": ntok, "text": txt}
                print(f"Prepared prompt {label}: {ntok} raw tokens", flush=True)
            prompts_file.write_text(json.dumps(prompts, ensure_ascii=False))
        finally:
            stop_server(proc)
    else:
        prompts = json.loads(prompts_file.read_text())

    # Part 1: Short input across varying max contexts (2048, 8192, 32768, 65536)
    for ctx in [2048, 8192, 32768, 65536]:
        for engine in ["llama", "strata"]:
            port = 18996 if engine == "llama" else 18997
            try:
                proc, load_s, log_path = start_server(engine, ctx, port)
                try:
                    for run_idx, phase in [(0, "warmup"), (1, "measure_1"), (2, "measure_2")]:
                        res = run_chat_stream(port, SHORT_PROMPT, max_tokens=128)
                        rec = {
                            "experiment": "short_ctx_scaling",
                            "engine": engine,
                            "ctx": ctx,
                            "phase": phase,
                            "load_s": round(load_s, 3),
                            "vram": get_gpu_mem(),
                            "proc_mem": get_proc_mem(proc.pid),
                            **res,
                        }
                        append_result(rec)
                        print(f"[short_ctx] {engine} ctx={ctx} {phase}: ttft={res['ttft_s']}s total={res['total_s']}s timings={res['timings']}", flush=True)
                finally:
                    stop_server(proc)
            except Exception as e:
                append_result({"experiment": "short_ctx_scaling", "engine": engine, "ctx": ctx, "error": repr(e)})
                print(f"[short_ctx] {engine} ctx={ctx} ERROR: {e}", flush=True)

    # Part 2: Actual input length scaling (2k, 8k, 32k, 64k)
    len_specs = [
        ("2k", 4096),
        ("8k", 10240),
        ("32k", 34816),
        ("64k", 67584),
    ]
    for label, ctx in len_specs:
        prompt_text = prompts[label]["text"]
        for engine in ["llama", "strata"]:
            port = 18996 if engine == "llama" else 18997
            try:
                proc, load_s, log_path = start_server(engine, ctx, port)
                try:
                    # Warmup with short prompt so model/page cache/CUDA graphs are warm, then 2 measured runs
                    _ = run_chat_stream(port, "Say OK.", max_tokens=8)
                    n_meas = 2 if label in ("2k", "8k") else 1
                    for m_i in range(1, n_meas + 1):
                        res = run_chat_stream(port, prompt_text, max_tokens=128)
                        rec = {
                            "experiment": "input_len_scaling",
                            "label": label,
                            "engine": engine,
                            "ctx": ctx,
                            "phase": f"measure_{m_i}",
                            "load_s": round(load_s, 3),
                            "vram": get_gpu_mem(),
                            "proc_mem": get_proc_mem(proc.pid),
                            **res,
                        }
                        append_result(rec)
                        print(f"[input_len] {engine} {label} (ctx={ctx}) m{m_i}: ttft={res['ttft_s']}s total={res['total_s']}s timings={res['timings']}", flush=True)
                finally:
                    stop_server(proc)
            except Exception as e:
                append_result({"experiment": "input_len_scaling", "label": label, "engine": engine, "ctx": ctx, "error": repr(e)})
                print(f"[input_len] {engine} {label} ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()
