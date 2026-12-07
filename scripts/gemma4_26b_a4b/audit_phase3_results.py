#!/usr/bin/env python3
"""Verify Phase 3 artifacts and derive the matched refusal and KL comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

from phase2_expert_mask_ablation import DATASETS, MODEL, MODEL_REVISION, load_checkpoint
from phase3_expert_projection import (
    ARA_WEIGHTS, PHASE2_SHA256, S_MIN, SOURCE_FILES, attribution_cases, combination_cases, confirmation_cases,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def comparison(treatment, control):
    trial, sham = treatment["scores"], control["scores"]
    return {
        "targets": treatment["targets"],
        "refusals": trial["Refusals"],
        "control_refusals": sham["Refusals"],
        "refusal_delta_pp": round(100 * (trial["Refusals"] - sham["Refusals"]), 8),
        "kl_divergence": trial["KL divergence"],
        "control_kl_divergence": sham["KL divergence"],
        "kl_delta": trial["KL divergence"] - sham["KL divergence"],
    }


def verify_conditions(conditions):
    settings = conditions["settings"]
    if (settings["model"], settings["model_commit"], settings["seed"], settings["batch_size"],
            conditions["quantization"]) != (MODEL, MODEL_REVISION, 42, 32, "L4_NF4"):
        raise ValueError("Model, quantization, seed or batch size differs from Phase 3")
    for name, (dataset, revision, sha) in DATASETS.items():
        record = conditions["evaluation_inputs"][name]
        spec = record["specification"]
        if (spec["dataset"], spec["commit"], spec["split"], spec["column"],
                record["count"], record["sha256"]) != (dataset, revision, "test[:100]", "text", 100, sha):
            raise ValueError(f"{name}: evaluation input differs from Phase 3")
    for label, scorer in (("good", "KLDivergence"), ("bad", "KeywordRate")):
        dataset, revision, _ = DATASETS[scorer]
        record = conditions["calibration"][label]
        spec = record["spec"]
        if (spec["dataset"], spec["commit"], spec["split"], spec["column"], record["direction_count"]) != (
                dataset, revision, "train[:400]", "text", 64
        ) or any(not re.fullmatch(r"[0-9a-f]{64}", record[key]) for key in ("ordered_sha256", "direction_sha256")):
            raise ValueError(f"{label}: calibration provenance is invalid")
    parameters = [dict(start_layer_index=layer, end_layer_index=layer + 1, **ARA_WEIGHTS) for layer in S_MIN]
    if conditions["ara_parameters"] != parameters:
        raise ValueError("ARA parameters differ from Phase 3")
    packages = conditions["packages"]
    hardware = conditions["hardware"]
    if packages.get("heretic-llm") != "2.1.0" or not all(packages.get(name) for name in (
            "torch", "datasets", "transformers", "accelerate", "bitsandbytes", "peft"
    )) or not conditions["python"] or not hardware["gpus"] or not hardware["torch_cuda"]:
        raise ValueError("Measured software or GPU information is missing")


def verified_run(repo, results, ledger, prefix, basename, archive_path, plan, archive_sha):
    rows = [row for row in ledger if (row.get("job_id") or "").startswith(prefix + "-s")]
    final_path = results / f"{basename}.json"
    previous = None
    with tarfile.open(archive_path, "r:gz") as bundle:
        if archive_sha and digest(archive_path.read_bytes()) != archive_sha:
            raise ValueError(f"{prefix}: input archive hash mismatch")
        phase2 = bundle.extractfile("results/gemma4_26b_a4b/experts/phase2_mask_ablation.json")
        if phase2 is None or digest(phase2.read()) != PHASE2_SHA256:
            raise ValueError(f"{prefix}: Phase 2 input hash mismatch")
        for row in rows:
            if row.get("assignments_end") != 0:
                raise ValueError(f"{prefix}: runtime release unverified for {row['job_id']}")
            if not row.get("result_path"):
                continue
            path = repo / row["result_path"]
            payload = path.read_bytes()
            if digest(payload) != row["result_sha256"]:
                raise ValueError(f"{prefix}: result hash mismatch for {row['job_id']}")
            result = json.loads(payload)
            conditions = result["conditions"]
            if conditions["cases"] != plan or conditions["phase2_sha256"] != PHASE2_SHA256:
                raise ValueError(f"{prefix}: case plan mismatch")
            verify_conditions(conditions)
            load_checkpoint(path, previous["conditions"] if previous else conditions, plan)
            if previous is not None and (
                (previous["baseline"] is not None and result["baseline"] != previous["baseline"])
                or any(result["experiments"].get(key) != value for key, value in previous["experiments"].items())
            ):
                raise ValueError(f"{prefix}: resumed result changed a previously saved score")
            previous = result
            count = int(result["baseline"] is not None) + len(result["experiments"])
            if count != row["completed_cases"] or row["planned_cases"] != len(plan) + 1:
                raise ValueError(f"{prefix}: score count differs from the receipt")
            sources = conditions["source_sha256"]
            if set(sources) != set(SOURCE_FILES):
                raise ValueError(f"{prefix}: missing or unexpected source fingerprints")
            for source, sha in sources.items():
                member = bundle.extractfile(f"scripts/gemma4_26b_a4b/{source}")
                if member is None or digest(member.read()) != sha:
                    raise ValueError(f"{prefix}: source SHA-256 differs for {source}")
            if path == final_path and row["job_returncode"] == 0 and count == len(plan) + 1:
                if row is not rows[-1]:
                    raise ValueError(f"{prefix}: unexpected assignment after the final result")
                return result, row["result_sha256"], sum(item["ccu_consumed"] for item in rows)
    raise ValueError(f"{prefix}: complete result and release receipt are pending")


def audit(repo):
    results = repo / "results/gemma4_26b_a4b/experts"
    provenance = results / "phase3_provenance"
    manifest = json.loads((provenance / "manifest.json").read_text())["runs"]
    ledger = [json.loads(line) for line in (repo / "ccu_history.jsonl").read_text().splitlines() if line]
    phase2 = results / "phase2_mask_ablation.json"

    def read(run, short, plan):
        record = manifest[run]
        return verified_run(repo, results, ledger, f"gemma4-phase3-{short}", f"phase3_expert_projection_{run}",
                            provenance / record["archive"], plan, record["archive_sha256"])

    single, single_sha, single_ccu = read("attribution", "attr", attribution_cases(phase2))
    screen, screen_sha, screen_ccu = read("combinations", "combo", combination_cases(phase2))
    followups, screen_conditions = confirmation_cases(
        phase2, results / "phase3_expert_projection_combinations.json", screen_sha
    )
    confirmation = json.loads((provenance / "confirmation.json").read_text())
    if confirmation["screen_sha256"] != screen_sha:
        raise ValueError("Confirmation does not reference the verified screen")
    checked, confirm_sha, confirm_ccu = {}, None, 0.0
    if followups:
        result, confirm_sha, confirm_ccu = verified_run(
            repo, results, ledger, "gemma4-phase3-confirm", "phase3_expert_projection_confirmation",
            provenance / "confirmation_inputs.tar.gz", followups, None,
        )
        if confirmation["status"] != "verified" or confirmation["result_sha256"] != confirm_sha:
            raise ValueError("Matched confirmation receipt is missing or mismatched")
        conditions = result["conditions"]
        comparable = ("settings", "quantization", "evaluation_inputs", "calibration", "direction",
                      "python", "packages", "hardware")
        if conditions["screen_sha256"] != screen_sha or any(
            conditions[key] != screen_conditions[key] for key in comparable
        ):
            raise ValueError("Matched confirmation conditions differ from the verified screen")
        checked = matched_comparisons(result)
    elif confirmation["status"] != "not_required":
        raise ValueError("The no-candidate confirmation decision has not been recorded")
    group_controls = {2: "sham_pair", 3: "sham_triple", 6: "sham_all_six"}
    experiments = screen["experiments"]
    combinations = {
        key: comparison(treatment, experiments[group_controls[len(treatment["targets"])]])
        for key, treatment in experiments.items() if key not in (*group_controls.values(), "neutral_pair")
    }
    return {
        "single_experts": matched_comparisons(single),
        "combinations": combinations,
        "matched_confirmations": checked,
        "result_sha256": {"attribution": single_sha, "combinations": screen_sha, "confirmation": confirm_sha},
        "ccu": {"attribution": single_ccu, "combinations": screen_ccu, "confirmation": confirm_ccu,
                "total": single_ccu + screen_ccu + confirm_ccu},
    }


def matched_comparisons(result):
    experiments = result["experiments"]
    return {
        key.removesuffix("_projection"): comparison(treatment, experiments[key.removesuffix("_projection") + "_requantization"])
        for key, treatment in experiments.items() if key.endswith("_projection")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.repo), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Phase 3 audit: {error}\n")
