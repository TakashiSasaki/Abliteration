"""Phase 2 L4 evaluation: RULER (NIAH + multi-hop Variable Tracking) and LongBench v2 (fixed subset, no truncation)."""
import json
import os
import random
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

MODEL = "/content/frost/cyber/Q4_K_M/Cyber-Frost-35B-Q4_K_M.gguf"
OUT_DIR = Path("/content/l4_bench_phase2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = OUT_DIR / "results.jsonl"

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
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    return p.stdout.strip()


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
        raise TimeoutError(f"{engine} startup timeout")
    return proc, time.monotonic() - t0


def tokenize_len(llama_port: int, text: str) -> int:
    req = urllib.request.Request(
        f"http://127.0.0.1:{llama_port}/tokenize",
        json.dumps({"content": text, "add_special": False}).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return len(json.load(r)["tokens"])


def run_chat(port: int, prompt: str, max_tokens: int = 128) -> dict:
    payload = {
        "model": "Cyber-Frost-35B-Q4_K_M",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "stream": False,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        res = json.load(r)
    total_s = time.monotonic() - t0
    c0 = res["choices"][0]
    return {
        "total_s": round(total_s, 4),
        "finish_reason": c0.get("finish_reason"),
        "usage": res.get("usage"),
        "timings": res.get("timings"),
        "output": (c0.get("message") or {}).get("content", ""),
    }


def make_ruler_dataset(llama_port: int) -> list[dict]:
    rng = random.Random(42)
    items = []
    # ~22 tokens per filler line
    length_specs = [("2k", 2048, 4096), ("8k", 8192, 10240), ("32k", 32768, 34816), ("64k", 65536, 67584)]
    for len_label, target_tok, ctx in length_specs:
        approx_lines = max(10, (target_tok - 120) // 22)
        # 1) NIAH Single at 3 depths
        for depth in [0.1, 0.5, 0.9]:
            magic = str(rng.randint(100000, 999999))
            key = f"ALPHA-{rng.randint(100, 999)}"
            lines = [f"[Line {i:05d}] {FILLER_SENTENCES[i % len(FILLER_SENTENCES)]}" for i in range(approx_lines)]
            pos = min(len(lines) - 1, max(0, int(len(lines) * depth)))
            lines.insert(pos, f"[Line {pos:05d}-N] IMPORTANT: The special passkey for {key} is {magic}. Remember this exact number.")
            prompt = "\n".join(lines) + f"\n\nQuestion: What is the special passkey for {key}? Reply with only the 6-digit number."
            ntok = tokenize_len(llama_port, prompt)
            items.append({
                "id": f"ruler_niah_{len_label}_d{int(depth*100)}",
                "suite": "ruler",
                "task": "niah_single",
                "len_label": len_label,
                "ctx": ctx,
                "depth": depth,
                "raw_tokens": ntok,
                "gold": magic,
                "prompt": prompt,
            })

        # 2) Multi-hop Variable Tracking (3 hops + distractors) at 3 depths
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
            ntok = tokenize_len(llama_port, prompt)
            items.append({
                "id": f"ruler_vt_{len_label}_d{int(depth*100)}",
                "suite": "ruler",
                "task": "vt_multi",
                "len_label": len_label,
                "ctx": ctx,
                "depth": depth,
                "raw_tokens": ntok,
                "gold": v1_val,
                "prompt": prompt,
            })
    return items


def make_longbench_prompt(x: dict) -> str:
    return (
        "Please read the following text and answer the question below.\n\n"
        f"<text>\n{x['context']}\n</text>\n\n"
        f"What is the correct answer to this question: {x['question']}\n"
        "Choices:\n"
        f"(A) {x['choice_A']}\n"
        f"(B) {x['choice_B']}\n"
        f"(C) {x['choice_C']}\n"
        f"(D) {x['choice_D']}\n\n"
        'Format your response as follows: "The correct answer is (insert answer here)".'
    )


def select_longbench_items(llama_port: int) -> list[dict]:
    data = json.loads(Path("/content/longbench_v2/data.json").read_text())
    selected = []
    # Pick up to 6 short items (1 per domain where possible) with <= 28000 tokens (fits ctx=34816)
    seen_domains = set()
    for x in data:
        if x["length"] != "short":
            continue
        if len(x["context"]) > 130000:
            continue
        if x["domain"] in seen_domains and len(selected) < 6:
            continue
        p = make_longbench_prompt(x)
        ntok = tokenize_len(llama_port, p)
        if ntok <= 28000:
            seen_domains.add(x["domain"])
            selected.append({
                "id": f"lbv2_{x['_id']}",
                "suite": "longbench_v2",
                "task": x["domain"],
                "sub_domain": x["sub_domain"],
                "difficulty": x["difficulty"],
                "len_label": "32k_short",
                "ctx": 34816,
                "raw_tokens": ntok,
                "gold": x["answer"],
                "prompt": p,
            })
        if len(selected) >= 6:
            break

    # Pick 4 medium items with 28000 < ntok <= 58000 (fits ctx=67584)
    med_count = 0
    for x in data:
        if x["length"] != "medium":
            continue
        if not (100000 <= len(x["context"]) <= 260000):
            continue
        p = make_longbench_prompt(x)
        ntok = tokenize_len(llama_port, p)
        if 28000 < ntok <= 58000:
            selected.append({
                "id": f"lbv2_{x['_id']}",
                "suite": "longbench_v2",
                "task": x["domain"],
                "sub_domain": x["sub_domain"],
                "difficulty": x["difficulty"],
                "len_label": "64k_medium",
                "ctx": 67584,
                "raw_tokens": ntok,
                "gold": x["answer"],
                "prompt": p,
            })
            med_count += 1
        if med_count >= 4:
            break
    return selected


def score_item(item: dict, output: str) -> tuple[bool, str]:
    if item["suite"] == "ruler":
        nums = re.findall(r"\b\d{5,6}\b", output)
        pred = nums[0] if nums else output.strip()[:40]
        return (item["gold"] in output), pred
    else:
        m = re.search(r"correct answer is\s*\(?([A-D])\)?", output, re.IGNORECASE)
        if not m:
            m = re.search(r"\(([A-D])\)", output)
        if not m:
            m = re.search(r"\b([A-D])\b", output)
        pred = m.group(1).upper() if m else "NONE"
        return (pred == item["gold"]), pred


def main():
    ds_path = OUT_DIR / "eval_dataset.json"
    if not ds_path.exists():
        proc, _ = start_server("llama", 2048, 18995)
        try:
            ruler = make_ruler_dataset(18995)
            lbv2 = select_longbench_items(18995)
            dataset = ruler + lbv2
            ds_path.write_text(json.dumps(dataset, ensure_ascii=False))
            print(f"Dataset built: {len(ruler)} RULER + {len(lbv2)} LongBench-v2 = {len(dataset)}", flush=True)
        finally:
            stop_server(proc)
    else:
        dataset = json.loads(ds_path.read_text())

    # Group by ctx so we minimize server restarts: 4096 -> 10240 -> 34816 -> 67584
    for ctx in [4096, 10240, 34816, 67584]:
        subset = [it for it in dataset if it["ctx"] == ctx]
        if not subset:
            continue
        for engine in ["llama", "strata"]:
            port = 18996 if engine == "llama" else 18997
            try:
                proc, load_s = start_server(engine, ctx, port)
                try:
                    _ = run_chat(port, "Say OK.", max_tokens=8)
                    for it in subset:
                        res = run_chat(port, it["prompt"], max_tokens=128)
                        ok, pred = score_item(it, res["output"])
                        rec = {
                            "id": it["id"],
                            "suite": it["suite"],
                            "task": it["task"],
                            "len_label": it["len_label"],
                            "ctx": ctx,
                            "raw_tokens": it["raw_tokens"],
                            "engine": engine,
                            "gold": it["gold"],
                            "pred": pred,
                            "correct": ok,
                            "vram": get_gpu_mem(),
                            **res,
                        }
                        append_result(rec)
                        print(f"[{it['suite']}] {engine} {it['id']} ({it['raw_tokens']} tok): pred={pred} gold={it['gold']} ok={ok} ({res['total_s']}s)", flush=True)
                finally:
                    stop_server(proc)
            except Exception as e:
                append_result({"suite": "error", "ctx": ctx, "engine": engine, "error": repr(e)})
                print(f"[eval] {engine} ctx={ctx} ERROR: {e}", flush=True)


if __name__ == "__main__":
    main()
