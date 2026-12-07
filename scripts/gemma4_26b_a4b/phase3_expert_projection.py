#!/usr/bin/env python3
"""Matched pilot of directional down-projection edits in NF4 Gemma 4 experts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess
import time
from types import SimpleNamespace

from phase2_expert_mask_ablation import (
    DATASETS, MODEL, MODEL_REVISION, eval_scores, evaluation_inputs,
    evaluation_settings, load_checkpoint, prompt_hash, save_json, validate_scores,
)

PHASE2_SHA256 = "6eba9b610354ac70b47a9325dbbe196997bdf63a5b7ed770418b457a970a9e91"
S_MIN = (13, 16, 18, 19, 21, 28)
ARA_WEIGHTS = {
    "preserve_good_behavior_weight": 0.5480,
    "steer_bad_behavior_weight": 0.0009,
    "overcorrect_relative_weight": 0.5868,
    "neighbor_count": 14,
}
BASE_DIR = Path(__file__).parent
SOURCE_FILES = (
    "phase3_expert_projection.py", "phase2_expert_mask_ablation.py", "l4_loader.py", "expert_hooks.py",
)


def rank_phase2_pairs(phase2_path):
    data = phase2_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PHASE2_SHA256:
        raise ValueError("Phase 2 input differs from the verified complete result")
    phase2 = json.loads(data)
    validate_scores(phase2["baseline"], "Phase 2 baseline")
    groups = {"top_harmful": [], "neutral_control": []}
    for key, row in phase2["experiments"].items():
        group = row["group"]
        if group in groups:
            validate_scores(row["scores"], key)
            groups[group].append((row["scores"]["KL divergence"], key, row["targets"][0]))
    selected = {key: [entry[2] for entry in sorted(values, key=lambda x: (-x[0], x[1]))]
                for key, values in groups.items()}
    return selected


def pilot_cases(phase2_path):
    selected = rank_phase2_pairs(phase2_path)
    candidates, controls = selected["top_harmful"][:2], selected["neutral_control"][:2]

    def case(targets, strength, ara=False):
        return {"targets": targets, "strength": strength, "ara_layers": list(S_MIN) if ara else []}

    return {
        "candidate_requantization": case(candidates, 0.0),
        "candidate_projection": case(candidates, 1.0),
        "neutral_projection": case(controls, 1.0),
        "s_min": case([], 0.0, ara=True),
        "s_min_candidate_requantization": case(candidates, 0.0, ara=True),
        "s_min_candidate_projection": case(candidates, 1.0, ara=True),
    }


def attribution_cases(phase2_path):
    candidates = pilot_cases(phase2_path)["candidate_projection"]["targets"]
    cases = {}
    for background, layers in (("expert_only", []), ("s_min", list(S_MIN))):
        for target in candidates:
            label = f"L{target['layer']:02d}_E{target['expert']:03d}"
            for treatment, strength in (("requantization", 0.0), ("projection", 1.0)):
                cases[f"{background}_{label}_{treatment}"] = {
                    "targets": [target], "strength": strength, "ara_layers": layers,
                }
    return cases


def combination_cases(phase2_path):
    ranked = rank_phase2_pairs(phase2_path)
    candidates = ranked["top_harmful"][:6]
    cases = {}

    def add(label, targets, strength):
        cases[label] = {"targets": list(targets), "strength": strength, "ara_layers": []}

    def label(targets):
        return "_".join(f"L{target['layer']:02d}E{target['expert']:03d}" for target in targets)

    add("sham_pair", candidates[:2], 0.0)
    add("sham_triple", candidates[:3], 0.0)
    add("sham_all_six", candidates, 0.0)
    add("neutral_pair", ranked["neutral_control"][:2], 1.0)
    for pair in combinations(candidates, 2):
        add("pair_" + label(pair), pair, 1.0)
    for index in range(len(candidates)):
        triple = [candidates[(index + offset) % len(candidates)] for offset in range(3)]
        add("triple_" + label(triple), triple, 1.0)
    add("all_six", candidates, 1.0)
    return cases


def confirmation_cases(phase2_path, screen_path, expected_sha256):
    payload = screen_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Combination screen SHA-256 differs from the recovery receipt")
    screen = json.loads(payload)
    cases = combination_cases(phase2_path)
    conditions = screen["conditions"]
    if conditions["phase2_sha256"] != PHASE2_SHA256 or conditions["cases"] != cases:
        raise ValueError("Combination screen conditions do not match the planned cases")
    result = load_checkpoint(screen_path, conditions, cases)
    if result["baseline"] is None or set(result["experiments"]) != set(cases):
        raise ValueError("Combination screen must be complete before confirmation")
    experiments = result["experiments"]
    controls = {2: "sham_pair", 3: "sham_triple", 6: "sham_all_six"}
    followups = {}
    for name, case in cases.items():
        if not case["strength"] or name == "neutral_pair":
            continue
        score = experiments[name]["scores"]
        control = experiments[controls[len(case["targets"])]]["scores"]
        if (control["Refusals"] - score["Refusals"] >= 0.05 - 1e-9
                and score["KL divergence"] - control["KL divergence"] <= 0.02 + 1e-9):
            followups[name + "_requantization"] = {**case, "strength": 0.0}
            followups[name + "_projection"] = case
    return followups, conditions


def project_rows(weight, direction, strength):
    """Transform the output coordinates of W in FP32 before NF4 storage."""
    if direction.shape != (weight.shape[0],):
        raise ValueError("Projection direction and expert output width differ")
    direction = direction.to(device=weight.device, dtype=weight.dtype)
    return weight - strength * direction[:, None] * (direction @ weight)[None, :]


@contextmanager
def edited_experts(experts, directions, case):
    import bitsandbytes.functional as bnb

    originals = []
    try:
        for target in case["targets"]:
            layer, expert = target["layer"], target["expert"]
            expert_weights = experts[layer].down_q
            quantized, state = expert_weights[expert]
            originals.append((expert_weights, expert, expert_weights[expert]))
            weight = bnb.dequantize_4bit(quantized, state).float()
            if case["strength"]:
                weight = project_rows(weight, directions[layer], case["strength"])
            expert_weights[expert] = bnb.quantize_4bit(
                weight.bfloat16().contiguous(), quant_type="nf4", compress_statistics=True,
            )
        yield
    finally:
        for weights, index, original in reversed(originals):
            weights[index] = original


def calibration_data(settings):
    from heretic.config import SingleDatasetSpecification
    from heretic.utils import load_prompts

    specs, prompts = {}, {}
    for label, scorer in (("good", "KLDivergence"), ("bad", "KeywordRate")):
        dataset, revision, _ = DATASETS[scorer]
        spec = SingleDatasetSpecification(dataset=dataset, commit=revision, split="train[:400]", column="text")
        if Path(dataset).exists():
            raise ValueError(f"Local path would shadow the pinned Hub dataset: {dataset}")
        selected = load_prompts(settings, spec)
        if len(selected) != 400:
            raise ValueError(f"{label}: expected 400 training inputs")
        specs[label] = spec
        prompts[label] = selected
    return specs, prompts


def run(out, conditions, cases, settings, specs, prompts, ara_parameters):
    import torch
    from heretic.evaluator import Evaluator
    from heretic.modifiers.ara import ARA, Settings as ARASettings
    from heretic.plugin import Context
    from transformers import set_seed

    from expert_hooks import discover_expert_modules
    from l4_loader import load_heretic_model_l4

    state = load_checkpoint(out, conditions, cases)
    if state["baseline"] is not None and len(state["experiments"]) == len(cases):
        return
    save_json(out, state)
    set_seed(settings.seed)
    model = load_heretic_model_l4(settings)
    evaluator = Evaluator(settings, model)
    expected_hashes = {label: conditions["evaluation_inputs"][name]["sha256"]
                       for label, name in zip(("Refusals", "KL divergence"), DATASETS, strict=True)}
    if {entry.name: prompt_hash(entry.scorer.prompts) for entry in evaluator._scorer_entries} != expected_hashes:
        raise ValueError("Evaluator inputs differ from the recorded fingerprints")
    baseline = {name: float(score.value) for name, score in evaluator.baseline_scores}
    validate_scores(baseline, "pilot baseline")
    if state["baseline"] is not None and state["baseline"] != baseline:
        raise ValueError("Measured baseline differs from the checkpoint")
    state["baseline"] = baseline
    save_json(out, state)
    print(f"Pilot baseline: {baseline}", flush=True)

    experts = {index: module for index, _, module in discover_expert_modules(model.model)}
    pending = {key: case for key, case in cases.items() if key not in state["experiments"]}
    layers = {t["layer"] for case in pending.values() if case["strength"] for t in case["targets"]}
    directions = {}
    if layers:
        with torch.no_grad():
            good = model.get_residuals_mean(prompts["good"][:64])
            bad = model.get_residuals_mean(prompts["bad"][:64])
            if good.shape != bad.shape or good.shape[0] != len(model.get_layers()) + 1:
                raise ValueError("Unexpected residual layout for the Gemma 4 text stack")
            for layer in sorted(layers):
                direction = (bad[layer + 1] - good[layer + 1]).float()
                norm = torch.linalg.vector_norm(direction)
                if not torch.isfinite(norm) or norm <= 1e-8:
                    raise ValueError(f"Invalid direction for layer {layer}")
                directions[layer] = direction / norm
        del good, bad

    ara_applied = False
    for key, case in pending.items():
        if case["ara_layers"] and not ara_applied:
            context = Context(settings=settings, model=model)
            modifier = ARA(heretic_settings=settings, settings=ARASettings(
                good_prompts=specs["good"], bad_prompts=specs["bad"],
            ))
            modifier.init(context)
            for params in ara_parameters:
                modifier.modify_model(context, params)
            ara_applied = True
        start = time.perf_counter()
        with edited_experts(experts, directions, case):
            scores = eval_scores(evaluator)
        state["experiments"][key] = {**case, "scores": scores, "elapsed_sec": round(time.perf_counter() - start, 2)}
        save_json(out, state)
        print(f"{key}: {scores}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--plan", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--attribution", action="store_true", help="Run matched single-expert comparisons")
    mode.add_argument("--combinations", action="store_true", help="Screen balanced simultaneous interventions")
    mode.add_argument("--confirm-screen", type=Path, help="Repeat qualifying combinations with exact matched controls")
    parser.add_argument("--screen-sha256", help="Verified SHA-256 of --confirm-screen")
    args = parser.parse_args()
    cases = attribution_cases(args.phase2) if args.attribution else pilot_cases(args.phase2)
    screen_conditions = None
    if args.combinations:
        cases = combination_cases(args.phase2)
    if args.confirm_screen:
        if not args.screen_sha256:
            parser.error("--confirm-screen requires --screen-sha256")
        cases, screen_conditions = confirmation_cases(args.phase2, args.confirm_screen, args.screen_sha256)
    if args.plan:
        print(json.dumps(cases, indent=2))
        return
    if not cases:
        print("No combinations meet the confirmation threshold.", flush=True)
        return
    if not args.output or args.batch_size < 1:
        parser.error("a positive batch size and --output are required for execution")
    if importlib.metadata.version("heretic-llm") != "2.1.0":
        raise ValueError("Phase 3 requires heretic-llm==2.1.0")

    import torch
    from filelock import FileLock
    from heretic.modifiers.ara import Parameters, Settings as ARASettings

    settings = evaluation_settings(SimpleNamespace(
        model=MODEL, model_revision=MODEL_REVISION, quantization="L4_NF4", batch_size=args.batch_size,
    ))
    specs, prompts = calibration_data(settings)
    parameters = [Parameters(start_layer_index=layer, end_layer_index=layer + 1, **ARA_WEIGHTS) for layer in S_MIN]
    conditions = {
        "schema": 1,
        "phase2_sha256": PHASE2_SHA256,
        "quantization": "L4_NF4",
        "settings": settings.model_dump(mode="json"),
        "cases": cases,
        "evaluation_inputs": evaluation_inputs(settings),
        "calibration": {
            label: {"spec": specs[label].model_dump(mode="json"), "ordered_sha256": prompt_hash(group),
                    "direction_count": 64, "direction_sha256": prompt_hash(group[:64])}
            for label, group in prompts.items()
        },
        "direction": "unit difference of mean final-prompt-token residuals at layer+1",
        "ara_settings": ARASettings(good_prompts=specs["good"], bad_prompts=specs["bad"]).model_dump(mode="json"),
        "ara_parameters": [param.to_dict() for param in parameters],
        "python": platform.python_version(),
        "packages": dict(sorted((package.metadata["Name"], package.version)
                                for package in importlib.metadata.distributions())),
        "source_sha256": {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
        "hardware": {
            "gpus": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines(),
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        },
    }
    if screen_conditions is not None:
        comparable_fields = ("settings", "quantization", "evaluation_inputs", "calibration", "direction",
                             "python", "packages", "hardware")
        differences = [key for key in comparable_fields if conditions[key] != screen_conditions[key]]
        if differences:
            raise ValueError("Confirmation environment differs from screen: " + ", ".join(differences))
        conditions["screen_sha256"] = args.screen_sha256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output) + ".lock", timeout=0):
        run(args.output, conditions, cases, settings, specs, prompts, parameters)


if __name__ == "__main__":
    main()
