#!/usr/bin/env python3
"""Step 1: Single-layer ARA intervention sweep across layers 10..29 on google/gemma-4-26B-A4B-it.

Uses the L4 NF4 streaming loader (l4_loader.py) and disk-cached ARA module I/O
from Phase 0, applying coder3101's published 26B-A4B ARA weights to one layer at a time.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from peft import PeftModel
import torch

from heretic.config import QuantizationMethod, Settings
from heretic.evaluator import Evaluator
from heretic.modifiers.ara import ARA, Parameters as ARAParameters, Settings as ARASettings
from heretic.plugin import Context
from l4_loader import load_heretic_model_l4


CODER3101_26B_WEIGHTS = {
    "preserve_good_behavior_weight": 0.5480,
    "steer_bad_behavior_weight": 0.0009,
    "overcorrect_relative_weight": 0.5868,
    "neighbor_count": 14,
}


def load_ara_cache(modifier: ARA, cache_path: Path) -> None:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    modifier.good_module_io = payload["good_module_io"]
    modifier.bad_module_io = payload["bad_module_io"]
    print(f"Loaded ARA cache from {cache_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--start-layer", type=int, default=10)
    parser.add_argument("--end-layer", type=int, default=30, help="Exclusive upper bound (30 => up to layer 29)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-path", default="/content/cache/gemma4_26b_a4b_bnb4bit_seed42_ara.pt")
    parser.add_argument("--output-json", default="/content/results_26b/step1_single_layer.json")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing = {}
    if out_path.exists():
        for rec in json.loads(out_path.read_text(encoding="utf-8")):
            existing[rec["layer"]] = rec

    settings = Settings(
        model=args.model,
        quantization=QuantizationMethod.BNB_4BIT,
        batch_size=args.batch_size,
        seed=42,
    )
    model = load_heretic_model_l4(settings)
    ctx = Context(settings=settings, model=model)
    evaluator = Evaluator(settings, model)
    modifier = ARA(heretic_settings=settings, settings=ARASettings())

    cache_path = Path(args.cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"ARA cache not found at {cache_path}; run phase0_preflight.py first")
    load_ara_cache(modifier, cache_path)

    if not isinstance(model.model, PeftModel):
        model.apply_lora(modifier.settings.lora_rank)

    results = list(existing.values())
    first_modify = True

    for layer_idx in range(args.start_layer, args.end_layer):
        if layer_idx in existing:
            print(f"[Layer {layer_idx:2d}] Already evaluated, skipping.", flush=True)
            continue

        t0 = time.perf_counter()
        params = ARAParameters(
            start_layer_index=layer_idx,
            end_layer_index=layer_idx + 1,
            **CODER3101_26B_WEIGHTS,
        )
        if not first_modify:
            modifier.reset_model(ctx)
        first_modify = False

        modifier.modify_model(ctx, params)
        score_pairs = evaluator.get_scores()
        scores = {name: float(score.value) for name, score in score_pairs}
        elapsed = round(time.perf_counter() - t0, 2)

        rec = {
            "layer": layer_idx,
            "params": params.to_dict(),
            "scores": scores,
            "elapsed_sec": elapsed,
        }
        results.append(rec)
        results.sort(key=lambda r: r["layer"])
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[Layer {layer_idx:2d}] ({elapsed}s) Refusals={scores.get('Refusals')} KL={scores.get('KL divergence'):.4f}",
            flush=True,
        )

    print("Step 1 single-layer sweep completed!", flush=True)


if __name__ == "__main__":
    main()
