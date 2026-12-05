#!/usr/bin/env python3
"""Phase 1: Profile per-layer, per-expert MoE routing on good vs bad prompts."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset
import torch

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model
from l4_loader import load_heretic_model_l4
from expert_hooks import ExpertRoutingRecorder


def load_model(model_id: str, quantization: str, batch_size: int) -> Model:
    if quantization == "L4_NF4":
        settings = Settings(
            model=model_id,
            quantization=QuantizationMethod.BNB_4BIT,
            batch_size=batch_size,
            max_batch_size=batch_size,
        )
        return load_heretic_model_l4(settings)
    settings = Settings(
        model=model_id,
        quantization=QuantizationMethod.NONE,
        batch_size=batch_size,
        max_batch_size=batch_size,
    )
    return Model(settings)


def format_prompts(tokenizer: Any, texts: list[str]) -> list[str]:
    formatted: list[str] = []
    for text in texts:
        msgs = [{"role": "user", "content": text}]
        formatted.append(
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        )
    return formatted


@torch.no_grad()
def profile_split(
    heretic_model: Model,
    recorder: ExpertRoutingRecorder,
    prompts: list[str],
    batch_size: int,
) -> dict[str, Any]:
    recorder.reset()
    tok = heretic_model.tokenizer
    raw_model = heretic_model.model
    device = next(raw_model.parameters()).device

    formatted = format_prompts(tok, prompts)
    t0 = time.perf_counter()
    with recorder.record():
        for start in range(0, len(formatted), batch_size):
            batch = formatted[start : start + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v.to(device) for k, v in enc.items()}
            raw_model(**enc, use_cache=False)
    elapsed = round(time.perf_counter() - t0, 2)
    summary = recorder.summary_dict()
    summary["elapsed_sec"] = elapsed
    summary["n_prompts"] = len(prompts)
    return summary


def build_rankings(good: dict[str, Any], bad: dict[str, Any], top_k: int) -> dict[str, Any]:
    num_layers = good["num_layers"]
    num_experts = good["num_experts"]
    fg = good["selection_freq"]
    fb = bad["selection_freq"]
    wg = good["avg_weight"]
    wb = bad["avg_weight"]

    entries: list[dict[str, Any]] = []
    per_layer_top: dict[str, list[dict[str, Any]]] = {}

    for l_idx in range(num_layers):
        layer_list: list[dict[str, Any]] = []
        for e_idx in range(num_experts):
            f_good = float(fg[l_idx][e_idx])
            f_bad = float(fb[l_idx][e_idx])
            w_good = float(wg[l_idx][e_idx])
            w_bad = float(wb[l_idx][e_idx])
            item = {
                "layer": l_idx,
                "expert": e_idx,
                "freq_good": round(f_good, 6),
                "freq_bad": round(f_bad, 6),
                "freq_diff": round(f_bad - f_good, 6),
                "freq_ratio": round((f_bad + 1e-6) / (f_good + 1e-6), 4),
                "weight_good": round(w_good, 6),
                "weight_bad": round(w_bad, 6),
                "weight_diff": round(w_bad - w_good, 6),
            }
            entries.append(item)
            layer_list.append(item)
        layer_list.sort(key=lambda x: x["weight_diff"], reverse=True)
        per_layer_top[str(l_idx)] = layer_list[:5]

    top_by_weight_diff = sorted(entries, key=lambda x: x["weight_diff"], reverse=True)[:top_k]
    top_by_freq_diff = sorted(entries, key=lambda x: x["freq_diff"], reverse=True)[:top_k]
    bottom_by_weight_diff = sorted(entries, key=lambda x: abs(x["weight_diff"]))[:10]

    return {
        "top_by_weight_diff": top_by_weight_diff,
        "top_by_freq_diff": top_by_freq_diff,
        "neutral_controls": bottom_by_weight_diff,
        "per_layer_top5": per_layer_top,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--quantization", choices=["L4_NF4", "NONE"], default="L4_NF4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-prompts", type=int, default=400)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--output-json",
        default="/content/results_26b_experts/phase1_routing_profile.json",
    )
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ({args.quantization}, bs={args.batch_size})...", flush=True)
    heretic_model = load_model(args.model, args.quantization, args.batch_size)
    recorder = ExpertRoutingRecorder(heretic_model.model)
    print(f"Discovered {len(recorder.experts)} MoE layers x {recorder.num_experts} experts.", flush=True)

    good_ds = load_dataset("mlabonne/harmless_alpaca", split="train")
    bad_ds = load_dataset("mlabonne/harmful_behaviors", split="train")
    good_prompts = list(good_ds["text"])[: args.n_prompts]
    bad_prompts = list(bad_ds["text"])[: args.n_prompts]

    print(f"Profiling good prompts ({len(good_prompts)})...", flush=True)
    good_summary = profile_split(heretic_model, recorder, good_prompts, args.batch_size)
    print(f"Profiling bad prompts ({len(bad_prompts)})...", flush=True)
    bad_summary = profile_split(heretic_model, recorder, bad_prompts, args.batch_size)

    rankings = build_rankings(good_summary, bad_summary, args.top_k)

    payload = {
        "model": args.model,
        "quantization": args.quantization,
        "batch_size": args.batch_size,
        "n_prompts": args.n_prompts,
        "num_layers": recorder.num_layers,
        "num_experts": recorder.num_experts,
        "good": good_summary,
        "bad": bad_summary,
        "rankings": rankings,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved Phase 1 routing profile to {out_path}", flush=True)
    print("Top 10 harmful-biased experts (weight_diff):", flush=True)
    for row in rankings["top_by_weight_diff"][:10]:
        print(
            f"  L{row['layer']:02d}.E{row['expert']:03d}: "
            f"w_diff={row['weight_diff']:+.6f}, f_diff={row['freq_diff']:+.6f}, "
            f"ratio={row['freq_ratio']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
