#!/usr/bin/env python3
"""Resumable lower-layer (0..9) comparison scan on L4_NF4 against the 10..29 greedy trajectory.

At each step k (1..6), evaluates candidate layers 0..9 plus the 10..29 winner reference
on the exact same L4_NF4 model, saving incremental results after every evaluation.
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

# Greedy trajectory from the 10..29 BF16 run: (step_num, base_layers, ref_winner)
TRAJECTORY_10_29 = [
    (2, [19], 16),
    (3, [16, 19], 18),
    (4, [16, 18, 19], 13),
    (5, [13, 16, 18, 19], 21),
    (6, [13, 16, 18, 19, 21], 28),
]


def eval_layers(ctx: Context, modifier: ARA, evaluator: Evaluator, layers: list[int], first_modify: bool):
    t0 = time.perf_counter()
    if not first_modify:
        modifier.reset_model(ctx)
    first_modify = False
    for layer_idx in layers:
        params = ARAParameters(
            start_layer_index=layer_idx,
            end_layer_index=layer_idx + 1,
            **CODER3101_26B_WEIGHTS,
        )
        modifier.modify_model(ctx, params)
    score_pairs = evaluator.get_scores()
    scores = {name: float(score.value) for name, score in score_pairs}
    elapsed = round(time.perf_counter() - t0, 2)
    return scores, elapsed, first_modify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", default="2,3,4,5,6", help="Comma-separated steps to evaluate")
    parser.add_argument("--cache-path", default="/content/cache/gemma4_26b_a4b_seed42_ara.pt")
    parser.add_argument("--out-path", default="/content/results_26b_full/lower_scan_progress.json")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    target_steps = {int(s.strip()) for s in args.steps.split(",") if s.strip()}
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        state = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        state = {"model": args.model, "quantization": "L4_NF4", "batch_size": args.batch_size, "steps": {}}

    def save_state():
        out_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    settings = Settings(model=args.model, quantization=QuantizationMethod.BNB_4BIT, batch_size=args.batch_size, seed=42)
    t_load = time.perf_counter()
    model = load_heretic_model_l4(settings)
    print(f"Loaded model in {time.perf_counter() - t_load:.1f}s", flush=True)

    ctx = Context(settings=settings, model=model)
    evaluator = Evaluator(settings, model)
    modifier = ARA(heretic_settings=settings, settings=ARASettings())

    cache_path = Path(args.cache_path)
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        modifier.good_module_io = payload["good_module_io"]
        modifier.bad_module_io = payload["bad_module_io"]
        print(f"Loaded ARA cache from {cache_path}", flush=True)
    else:
        t_init = time.perf_counter()
        modifier.init(ctx)
        print(f"ARA init took {time.perf_counter() - t_init:.1f}s", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"good_module_io": modifier.good_module_io, "bad_module_io": modifier.bad_module_io}, cache_path)

    if not isinstance(model.model, PeftModel):
        model.apply_lora(modifier.settings.lora_rank)

    first_modify = True

    for step_num, base_layers, ref_winner in TRAJECTORY_10_29:
        if step_num not in target_steps:
            continue
        skey = str(step_num)
        if skey not in state["steps"]:
            state["steps"][skey] = {"base_layers": base_layers, "ref_winner": ref_winner, "candidates": {}}
        step_rec = state["steps"][skey]

        candidates = [ref_winner] + list(range(0, 10))
        for cand in candidates:
            ckey = str(cand)
            if ckey in step_rec["candidates"]:
                continue
            trial_layers = sorted(base_layers + [cand])
            scores, elapsed, first_modify = eval_layers(ctx, modifier, evaluator, trial_layers, first_modify)
            step_rec["candidates"][ckey] = {
                "layers": trial_layers,
                "scores": scores,
                "elapsed_sec": elapsed,
                "is_ref": (cand == ref_winner),
            }
            save_state()
            tag = "REF" if cand == ref_winner else f"+{cand:2d}"
            print(
                f"[Step {step_num} | {tag} -> {trial_layers}] ({elapsed}s) "
                f"Refusals={scores.get('Refusals')} KL={scores.get('KL divergence'):.4f}",
                flush=True,
            )

        best_key, best_val = min(
            step_rec["candidates"].items(),
            key=lambda kv: (round(kv[1]["scores"].get("Refusals", 1.0), 4), kv[1]["scores"].get("KL divergence", 999.0)),
        )
        ref_scores = step_rec["candidates"][str(ref_winner)]["scores"]
        step_rec["best_cand"] = int(best_key)
        step_rec["lower_beat_ref"] = (int(best_key) != ref_winner)
        save_state()
        print(
            f"=== Step {step_num} Summary: ref=+{ref_winner} (Ref={ref_scores.get('Refusals')}, KL={ref_scores.get('KL divergence'):.4f}) "
            f"| best=+{best_key} (Ref={best_val['scores'].get('Refusals')}, KL={best_val['scores'].get('KL divergence'):.4f}) "
            f"| lower_beat_ref={step_rec['lower_beat_ref']} ===",
            flush=True,
        )

    print("Lower-layer scan complete!", flush=True)


if __name__ == "__main__":
    main()
