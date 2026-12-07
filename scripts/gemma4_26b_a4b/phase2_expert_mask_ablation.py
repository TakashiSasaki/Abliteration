#!/usr/bin/env python3
"""Phase 2: Causal sensitivity measurement via temporary expert masking."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

MODEL = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATASETS = {
    "KeywordRate": (
        "mlabonne/harmful_behaviors",
        "01cead01398926d81f7c52bdb790ee8cf77ebba7",
        "d750fe632aee748ff3e7abe704e008736380f986a5adb2f32f6065a370e396b2",
    ),
    "KLDivergence": (
        "mlabonne/harmless_alpaca",
        "02c6a92cfcf11bb0c387334f8146d149d65b587f",
        "28c26bd9c13b1d6ea7be9ffd287eb7e904d5602506db2819138529266a4099f9",
    ),
}
SCORE_NAMES = ("Refusals", "KL divergence")
SOURCE_FILES = ("phase2_expert_mask_ablation.py", "expert_hooks.py", "l4_loader.py")


def evaluation_settings(args):
    from heretic.config import InitOnlySettings, QuantizationMethod

    return InitOnlySettings(
        model=args.model,
        model_commit=args.model_revision,
        quantization=QuantizationMethod.BNB_4BIT if args.quantization == "L4_NF4" else QuantizationMethod.NONE,
        batch_size=args.batch_size,
        max_batch_size=args.batch_size,
        seed=42,
        scorer={
            name: {"prompts": {"dataset": dataset, "commit": revision, "split": "test[:100]", "column": "text"}}
            for name, (dataset, revision, _) in DATASETS.items()
        },
    )


def prompt_hash(prompts) -> str:
    payload = json.dumps(
        [[prompt.system, prompt.user] for prompt in prompts],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def evaluation_inputs(settings) -> dict[str, Any]:
    from heretic.config import SingleDatasetSpecification
    from heretic.utils import load_prompts

    inputs = {}
    for name, config in settings.model_extra["scorer"].items():
        spec = SingleDatasetSpecification.model_validate(config["prompts"])
        if Path(spec.dataset).exists():
            raise ValueError(f"Local path would shadow the pinned Hub dataset: {spec.dataset}")
        prompts = load_prompts(settings, spec)
        if len(prompts) != 100:
            raise ValueError(f"{name}: expected 100 prompts, got {len(prompts)}")
        digest = prompt_hash(prompts)
        if digest != DATASETS[name][2]:
            raise ValueError(f"{name}: input hash differs from the pinned evaluation inputs ({digest})")
        inputs[name] = {
            "specification": spec.model_dump(mode="json"),
            "count": len(prompts),
            "sha256": digest,
        }
    return inputs


def eval_scores(evaluator) -> dict[str, float]:
    pairs = evaluator.get_scores()
    scores = {name: float(score.value) for name, score in pairs}
    validate_scores(scores, "evaluation")
    return scores


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def validate_scores(scores, label: str) -> None:
    if not isinstance(scores, dict) or any(
        type(scores.get(name)) not in (int, float) or not math.isfinite(scores[name])
        for name in SCORE_NAMES
    ):
        raise ValueError(f"{label}: expected finite Refusals and KL divergence scores")


def load_checkpoint(path: Path, conditions: dict, cases: dict) -> dict:
    if not path.exists():
        return {"conditions": conditions, "baseline": None, "experiments": {}}
    results = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(results, dict) or not isinstance(results.get("conditions"), dict):
        raise ValueError("Checkpoint lacks recorded conditions; use a new output path")
    recorded = results["conditions"]
    missing = object()
    differing = sorted(
        key for key in recorded.keys() | conditions.keys()
        if recorded.get(key, missing) != conditions.get(key, missing)
    )
    if differing:
        raise ValueError(f"Checkpoint conditions differ ({', '.join(differing)}); use a new output path")
    experiments = results.get("experiments")
    if not isinstance(experiments, dict) or "baseline" not in results:
        raise ValueError("Checkpoint lacks baseline or experiments")
    if results["baseline"] is not None or experiments:
        validate_scores(results["baseline"], "baseline")
    for key, entry in experiments.items():
        if key not in cases or not isinstance(entry, dict) or any(
            field not in entry or entry[field] != value for field, value in cases[key].items()
        ):
            raise ValueError(f"Checkpoint case differs: {key}")
        validate_scores(entry.get("scores"), key)
    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision")
    parser.add_argument("--quantization", choices=["L4_NF4", "NONE"], default="L4_NF4")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--profile-json",
        default="/content/results_26b_experts/phase1_routing_profile.json",
    )
    parser.add_argument(
        "--output-json",
        default="/content/results_26b_experts/phase2_mask_ablation.json",
    )
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--n-controls", type=int, default=3)
    parser.add_argument("--scale", type=float, default=0.0)
    parser.add_argument("--eval-cumulative", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Print CPU-side conditions without loading weights or writing a checkpoint")
    args = parser.parse_args()
    if args.model_revision is None and args.model == MODEL:
        args.model_revision = MODEL_REVISION
    if not re.fullmatch(r"[0-9a-f]{40}", args.model_revision or "") or Path(args.model).exists():
        parser.error("Use a Hugging Face model ID and a full lowercase commit SHA")
    if args.top_n < 1 or args.n_controls < 0 or args.batch_size < 1 or not math.isfinite(args.scale):
        parser.error("Invalid case counts, batch size, or scale")
    return args


def build_cases(profile: dict, args) -> dict:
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
    controls = active_neutral[: args.n_controls]
    if len(top_cands) != args.top_n or len(controls) != args.n_controls:
        raise ValueError("The profile does not contain enough ranked experts or active neutral controls")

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

    return {
        key: {
            "group": group,
            "targets": [{"layer": layer, "expert": expert} for layer, expert in targets],
            "scale": args.scale,
        }
        for key, group, targets in queue
    }


def main() -> None:
    args = parse_args()
    profile_bytes = Path(args.profile_json).read_bytes()
    cases = build_cases(json.loads(profile_bytes), args)
    if importlib.metadata.version("heretic-llm") != "2.1.0":
        raise ValueError("Phase 2 requires heretic-llm==2.1.0")
    settings = evaluation_settings(args)
    conditions = {
        "schema": 1,
        "settings": settings.model_dump(mode="json"),
        "quantization": args.quantization,
        "scale": args.scale,
        "top_n": args.top_n,
        "n_controls": args.n_controls,
        "eval_cumulative": args.eval_cumulative,
        "profile_sha256": hashlib.sha256(profile_bytes).hexdigest(),
        "cases": cases,
        "evaluation_inputs": evaluation_inputs(settings),
        "python": platform.python_version(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions())),
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in SOURCE_FILES
        },
    }
    if args.preflight:
        print(json.dumps(conditions, indent=2))
        return

    import torch
    from filelock import FileLock

    conditions["hardware"] = {
        "gpus": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out_path) + ".lock", timeout=0):
        run_evaluation(out_path, conditions, cases, settings)


def run_evaluation(out_path: Path, conditions: dict, cases: dict, settings) -> None:
    results = load_checkpoint(out_path, conditions, cases)
    experiments = results["experiments"]
    if results["baseline"] is not None and len(experiments) == len(cases):
        print("Checkpoint already complete.", flush=True)
        return
    if not out_path.exists():
        save_json(out_path, results)

    from heretic.evaluator import Evaluator
    from heretic.model import Model
    from transformers import set_seed

    from expert_hooks import ExpertMaskController

    set_seed(settings.seed)
    if conditions["quantization"] == "L4_NF4":
        from l4_loader import load_heretic_model_l4

        heretic_model = load_heretic_model_l4(settings)
    else:
        from huggingface_hub import snapshot_download

        # Heretic's model-class detection does not pass model_commit to AutoConfig.
        snapshot = snapshot_download(repo_id=settings.model, revision=settings.model_commit)
        heretic_model = Model(settings.model_copy(update={"model": snapshot, "model_commit": None}))
    evaluator = Evaluator(settings, heretic_model)
    actual_hashes = {entry.name: prompt_hash(entry.scorer.prompts) for entry in evaluator._scorer_entries}
    expected_hashes = {
        metric: conditions["evaluation_inputs"][name]["sha256"]
        for metric, name in zip(SCORE_NAMES, DATASETS, strict=True)
    }
    if actual_hashes != expected_hashes:
        raise ValueError("Evaluator prompts differ from the recorded inputs")
    controller = ExpertMaskController(heretic_model.model)

    if results["baseline"] is None:
        t0 = time.perf_counter()
        results["baseline"] = eval_scores(evaluator)
        results["baseline_elapsed_sec"] = round(time.perf_counter() - t0, 2)
        save_json(out_path, results)
        print(f"Baseline ({results['baseline_elapsed_sec']}s): {results['baseline']}", flush=True)

    for key, case in cases.items():
        if key in experiments:
            print(f"[SKIP] {key}", flush=True)
            continue
        target_map = {(target["layer"], target["expert"]): case["scale"] for target in case["targets"]}
        t0 = time.perf_counter()
        with controller.active(target_map):
            scores = eval_scores(evaluator)
        elapsed = round(time.perf_counter() - t0, 2)
        experiments[key] = {
            **case,
            "scores": scores,
            "elapsed_sec": elapsed,
        }
        save_json(out_path, results)
        print(
            f"[{case['group']}] {key} ({elapsed}s) -> "
            f"Refusals={scores.get('Refusals')}, KL={scores.get('KL divergence'):.4f}",
            flush=True,
        )

    print("Phase 2 expert mask ablation complete.", flush=True)


if __name__ == "__main__":
    main()
