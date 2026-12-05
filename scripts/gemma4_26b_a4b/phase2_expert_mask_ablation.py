#!/usr/bin/env python3
"""Phase 2: Causal sensitivity measurement via temporary expert masking."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from heretic.config import QuantizationMethod, Settings
from heretic.evaluator import Evaluator
from heretic.model import Model
from l4_loader import load_heretic_model_l4
from expert_hooks import ExpertMaskController


def load_model_and_settings(model_id: str, quantization: str, batch_size: int) -> tuple[Settings, Model]:
    if quantization == "L4_NF4":
        settings = Settings(
            model=model_id,
            quantization=QuantizationMethod.BNB_4BIT,
            batch_size=batch_size,
            max_batch_size=batch_size,
            seed=42,
        )
        return settings, load_heretic_model_l4(settings)
    settings = Settings(
        model=model_id,
        quantization=QuantizationMethod.NONE,
        batch_size=batch_size,
        max_batch_size=batch_size,
        seed=42,
    )
    return settings, Model(settings)


def eval_scores(evaluator: Evaluator) -> dict[str, float]:
    pairs = evaluator.get_scores()
    return {name: float(score.value) for name, score in pairs}


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--quantization", choices=["L4_NF4", "NONE"], default="L4_NF4")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--profile-json",
        default="/content/results_26b_experts/phase1_routing_profile.json",
    )
    parser.add_argument(
        "--output-json",
        default="/content/results_26b_experts/phase2_mask_ablation.json",
    )
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--n-controls", type=int, default=5)
    parser.add_argument("--scale", type=float, default=0.0)
    parser.add_argument("--eval-cumulative", action="store_true")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    profile_path = Path(args.profile_json)
    out_path = Path(args.output_json)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))

    if out_path.exists():
        results: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"Resuming from {out_path} ({len(results.get('experiments', {}))} completed)", flush=True)
    else:
        results = {
            "model": args.model,
            "quantization": args.quantization,
            "batch_size": args.batch_size,
            "scale": args.scale,
            "baseline": None,
            "experiments": {},
        }

    settings, heretic_model = load_model_and_settings(args.model, args.quantization, args.batch_size)
    evaluator = Evaluator(settings, heretic_model)
    controller = ExpertMaskController(heretic_model.model)

    if results["baseline"] is None:
        t0 = time.perf_counter()
        results["baseline"] = eval_scores(evaluator)
        results["baseline_elapsed_sec"] = round(time.perf_counter() - t0, 2)
        save_json(out_path, results)
        print(f"Baseline ({results['baseline_elapsed_sec']}s): {results['baseline']}", flush=True)

    top_cands = profile["rankings"]["top_by_weight_diff"][: args.top_n]

    # Select active neutral controls (frequently used on both splits, minimal weight_diff)
    fg = profile["good"]["selection_freq"]
    fb = profile["bad"]["selection_freq"]
    wg = profile["good"]["avg_weight"]
    wb = profile["bad"]["avg_weight"]
    active_neutral: list[dict[str, Any]] = []
    for l_idx in range(profile["num_layers"]):
        for e_idx in range(profile["num_experts"]):
            if fg[l_idx][e_idx] >= 0.05 and fb[l_idx][e_idx] >= 0.05:
                active_neutral.append({
                    "layer": l_idx,
                    "expert": e_idx,
                    "weight_diff": wb[l_idx][e_idx] - wg[l_idx][e_idx],
                })
    active_neutral.sort(key=lambda x: abs(x["weight_diff"]))
    controls = active_neutral[: args.n_controls] if active_neutral else profile["rankings"]["neutral_controls"][: args.n_controls]

    queue: list[tuple[str, str, list[tuple[int, int]]]] = []
    for row in top_cands:
        key = f"single_L{row['layer']:02d}_E{row['expert']:03d}"
        queue.append((key, "top_harmful", [(int(row["layer"]), int(row["expert"]))]))
    for row in controls:
        key = f"ctrl_L{row['layer']:02d}_E{row['expert']:03d}"
        queue.append((key, "neutral_control", [(int(row["layer"]), int(row["expert"]))]))

    if args.eval_cumulative:
        for k in (5, 10, 20):
            if len(top_cands) >= k:
                targets = [(int(r["layer"]), int(r["expert"])) for r in top_cands[:k]]
                queue.append((f"cum_top_{k}", "cumulative", targets))

    experiments = results["experiments"]
    for key, group, targets in queue:
        if key in experiments:
            print(f"[SKIP] {key}", flush=True)
            continue
        target_map = {pair: args.scale for pair in targets}
        t0 = time.perf_counter()
        with controller.active(target_map):
            scores = eval_scores(evaluator)
        elapsed = round(time.perf_counter() - t0, 2)
        experiments[key] = {
            "group": group,
            "targets": [{"layer": l, "expert": e} for l, e in targets],
            "scale": args.scale,
            "scores": scores,
            "elapsed_sec": elapsed,
        }
        save_json(out_path, results)
        print(
            f"[{group}] {key} ({elapsed}s) -> "
            f"Refusals={scores.get('Refusals')}, KL={scores.get('KL divergence'):.4f}",
            flush=True,
        )

    print("Phase 2 expert mask ablation complete.", flush=True)


if __name__ == "__main__":
    main()
