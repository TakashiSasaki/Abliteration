#!/usr/bin/env python3
"""Unified resumable Greedy +1 layer-addition ARA pipeline for google/gemma-4-26B-A4B-it.

Runs in a single model load to minimize Colab CCU burn:
  Phase 0: Load model via l4_loader, build/load ARA I/O cache, verify coder3101 (layers 10..29).
  Step 1 : Single-layer sweep across layers 10..29 -> pick best anchor layer L1.
  Step 2..k: Greedy [L1..L_{k-1}] + 1 sweep across remaining candidate layers
             until Refusals <= target_refusals (and KL <= 0.08) or improvement saturates.
Saves incremental JSON after every single candidate evaluation for zero-loss resumption.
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
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters as ARAParameters, Settings as ARASettings
from heretic.plugin import Context
from l4_loader import load_heretic_model_l4


CODER3101_26B_WEIGHTS = {
    "preserve_good_behavior_weight": 0.5480,
    "steer_bad_behavior_weight": 0.0009,
    "overcorrect_relative_weight": 0.5868,
    "neighbor_count": 14,
}


def save_ara_cache(modifier: ARA, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "good_module_io": modifier.good_module_io,
            "bad_module_io": modifier.bad_module_io,
        },
        cache_path,
    )
    size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"Saved ARA cache to {cache_path} ({size_mb:.1f} MB)", flush=True)


def load_ara_cache(modifier: ARA, cache_path: Path) -> None:
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    modifier.good_module_io = payload["good_module_io"]
    modifier.bad_module_io = payload["bad_module_io"]
    print(f"Loaded ARA cache from {cache_path}", flush=True)


def eval_layers(
    ctx: Context,
    modifier: ARA,
    evaluator: Evaluator,
    layers: list[int],
    first_modify: bool,
) -> tuple[dict[str, float], float, bool]:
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
    parser.add_argument("--start-layer", type=int, default=10)
    parser.add_argument("--end-layer", type=int, default=30, help="Exclusive upper bound (30 => up to layer 29)")
    parser.add_argument("--max-steps", type=int, default=6, help="Maximum number of greedy layers to stack")
    parser.add_argument("--target-refusals", type=float, default=0.10, help="Stop after achieving <= target_refusals (with saturation check)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--quantization", default="NONE", choices=["NONE", "L4_NF4"])
    parser.add_argument("--cache-path", default="/content/cache/gemma4_26b_a4b_seed42_ara.pt")
    parser.add_argument("--out-dir", default="/content/results_26b")
    parser.add_argument("--seed-from", default="", help="Optional prior greedy_progress.json to reuse matching base_layers candidates")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    seed_steps = []
    if args.seed_from and Path(args.seed_from).exists():
        seed_data = json.loads(Path(args.seed_from).read_text(encoding="utf-8"))
        if seed_data.get("model") == args.model and seed_data.get("quantization") == args.quantization and seed_data.get("batch_size") == args.batch_size:
            seed_steps = seed_data.get("steps", [])
            print(f"Loaded {len(seed_steps)} seed steps from {args.seed_from}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "greedy_progress.json"

    if progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
    else:
        state = {
            "model": args.model,
            "quantization": args.quantization,
            "batch_size": args.batch_size,
            "weights": CODER3101_26B_WEIGHTS,
            "candidate_range": [args.start_layer, args.end_layer],
            "phase0_repro": None,
            "steps": [],
            "selected_layers": [],
        }

    def save_state():
        progress_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    qmethod = QuantizationMethod.NONE if args.quantization == "NONE" else QuantizationMethod.BNB_4BIT
    settings = Settings(
        model=args.model,
        quantization=qmethod,
        batch_size=args.batch_size,
        seed=42,
    )
    t_load = time.perf_counter()
    if args.quantization == "NONE":
        model = Model(settings)
    else:
        model = load_heretic_model_l4(settings)
    print(f"Loaded model in {time.perf_counter() - t_load:.1f}s", flush=True)

    ctx = Context(settings=settings, model=model)
    evaluator = Evaluator(settings, model)
    modifier = ARA(heretic_settings=settings, settings=ARASettings())

    cache_path = Path(args.cache_path)
    if cache_path.exists():
        load_ara_cache(modifier, cache_path)
    else:
        t_init = time.perf_counter()
        modifier.init(ctx)
        print(f"ARA init took {time.perf_counter() - t_init:.1f}s", flush=True)
        save_ara_cache(modifier, cache_path)

    if not isinstance(model.model, PeftModel):
        model.apply_lora(modifier.settings.lora_rank)

    first_modify = True

    # Phase 0: verify coder3101 (layers 10..29) reproduction if not yet done
    if state["phase0_repro"] is None:
        t0 = time.perf_counter()
        params = ARAParameters(
            start_layer_index=args.start_layer,
            end_layer_index=args.end_layer,
            **CODER3101_26B_WEIGHTS,
        )
        modifier.modify_model(ctx, params)
        first_modify = False
        score_pairs = evaluator.get_scores()
        scores = {name: float(score.value) for name, score in score_pairs}
        elapsed = round(time.perf_counter() - t0, 2)
        state["phase0_repro"] = {
            "layers": f"{args.start_layer}..{args.end_layer - 1}",
            "scores": scores,
            "elapsed_sec": elapsed,
        }
        save_state()
        print(
            f"[Phase 0 Repro 10..29] ({elapsed}s) Refusals={scores.get('Refusals')} KL={scores.get('KL divergence'):.4f}",
            flush=True,
        )

    candidate_pool = list(range(args.start_layer, args.end_layer))
    prev_best_refusals = 1.0

    for step_idx in range(1, args.max_steps + 1):
        # Resume existing step if present
        while len(state["steps"]) < step_idx:
            state["steps"].append(
                {
                    "step": step_idx,
                    "base_layers": list(state["selected_layers"]),
                    "candidates": {},
                    "best_layer": None,
                    "best_scores": None,
                }
            )
        step_rec = state["steps"][step_idx - 1]
        base_layers = list(step_rec["base_layers"])
        if len(seed_steps) >= step_idx and sorted(seed_steps[step_idx - 1].get("base_layers", [])) == sorted(base_layers):
            reused = 0
            for k, v in seed_steps[step_idx - 1].get("candidates", {}).items():
                if k not in step_rec["candidates"]:
                    step_rec["candidates"][k] = v
                    reused += 1
            if reused:
                save_state()
                print(f"[Step {step_idx}] Reused {reused} matching candidates for base_layers={base_layers}", flush=True)
        remaining = [l for l in candidate_pool if l not in base_layers]
        if not remaining:
            break

        for cand in remaining:
            key = str(cand)
            if key in step_rec["candidates"]:
                continue
            trial_layers = sorted(base_layers + [cand])
            scores, elapsed, first_modify = eval_layers(ctx, modifier, evaluator, trial_layers, first_modify)
            step_rec["candidates"][key] = {
                "layers": trial_layers,
                "scores": scores,
                "elapsed_sec": elapsed,
            }
            save_state()
            print(
                f"[Step {step_idx} | +{cand:2d} -> {trial_layers}] ({elapsed}s) "
                f"Refusals={scores.get('Refusals')} KL={scores.get('KL divergence'):.4f}",
                flush=True,
            )

        # Pick best candidate for this step (min Refusals, tie-break min KL)
        best_cand = min(
            step_rec["candidates"].items(),
            key=lambda kv: (round(kv[1]["scores"].get("Refusals", 1.0), 4), kv[1]["scores"].get("KL divergence", 999.0)),
        )
        best_layer = int(best_cand[0])
        best_scores = best_cand[1]["scores"]
        step_rec["best_layer"] = best_layer
        step_rec["best_scores"] = best_scores
        state["selected_layers"] = sorted(base_layers + [best_layer])
        save_state()

        cur_ref = best_scores.get("Refusals", 1.0)
        cur_kl = best_scores.get("KL divergence", 0.0)
        print(
            f"=== Step {step_idx} Winner: +{best_layer} -> {state['selected_layers']} "
            f"(Refusals={cur_ref}, KL={cur_kl:.4f}) ===",
            flush=True,
        )

        # Stopping checks: target reached or saturated
        if cur_ref <= args.target_refusals and cur_kl <= 0.08:
            print(f"Reached target refusals <= {args.target_refusals} at {len(state['selected_layers'])} layers.", flush=True)
            break
        if step_idx >= 3 and cur_ref >= prev_best_refusals:
            print(f"Refusals saturated ({prev_best_refusals} -> {cur_ref}), stopping greedy expansion.", flush=True)
            break
        prev_best_refusals = cur_ref

    print("Greedy pipeline complete!", flush=True)


if __name__ == "__main__":
    main()
