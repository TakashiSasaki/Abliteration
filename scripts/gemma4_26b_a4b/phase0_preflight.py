#!/usr/bin/env python3
"""Phase 0 Preflight for google/gemma-4-26B-A4B-it on Colab L4 (BNB_4BIT).

1. Load model in BNB_4BIT and measure VRAM/RAM footprint.
2. Inspect target modules detected by Heretic ARA (check MoE / 3D expert handling).
3. Evaluate unmodified baseline (Refusals / KL).
4. Run ARA.init(ctx) and save module I/O cache to disk for subsequent sweeps.
5. Apply coder3101/gemma-4-26B-A4B-it-heretic published ARA parameters (layers 10..29)
   and evaluate reproduction score.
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


CODER3101_26B_PARAMS = {
    "start_layer_index": 10,
    "end_layer_index": 30,
    "preserve_good_behavior_weight": 0.5480,
    "steer_bad_behavior_weight": 0.0009,
    "overcorrect_relative_weight": 0.5868,
    "neighbor_count": 14,
}


def save_ara_cache(modifier: ARA, cache_path: Path) -> float:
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
    return round(size_mb, 2)


def gpu_mem_stats() -> dict:
    if not torch.cuda.is_available():
        return {}
    free_b, total_b = torch.cuda.mem_get_info()
    return {
        "device": torch.cuda.get_device_name(0),
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
        "free_gb": round(free_b / 1e9, 2),
        "total_gb": round(total_b / 1e9, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cache-path", default="/content/cache/gemma4_26b_a4b_bnb4bit_seed42_ara.pt")
    parser.add_argument("--output-json", default="/content/results_26b/phase0_preflight.json")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    settings = Settings(
        model=args.model,
        quantization=QuantizationMethod.BNB_4BIT,
        batch_size=args.batch_size,
        seed=42,
    )
    t_load = time.perf_counter()
    model = load_heretic_model_l4(settings)
    load_sec = round(time.perf_counter() - t_load, 2)
    mem_after_load = gpu_mem_stats()
    print(f"Model loaded in {load_sec}s: {mem_after_load}", flush=True)

    ctx = Context(settings=settings, model=model)
    modifier = ARA(heretic_settings=settings, settings=ARASettings())

    # Inspect target modules / layers
    layers = model.get_layers()
    num_layers = len(layers)
    sample_layer_modules = []
    heretic_layer_modules = {}
    if num_layers > 0:
        idx = min(15, num_layers - 1)
        for name, mod in layers[idx].named_modules():
            if name:
                sample_layer_modules.append(f"{name}: {type(mod).__name__}")
        for comp, mods in model.get_layer_modules(idx).items():
            heretic_layer_modules[comp] = [type(m).__name__ for m in mods]

    evaluator = Evaluator(settings, model)

    baseline_scores = {}
    if not args.skip_baseline:
        t_base = time.perf_counter()
        base_pairs = evaluator.get_scores()
        baseline_scores = {name: float(score.value) for name, score in base_pairs}
        print(f"Baseline ({time.perf_counter()-t_base:.1f}s): {baseline_scores}", flush=True)

    cache_path = Path(args.cache_path)
    cache_mb = None
    init_sec = 0.0
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        modifier.good_module_io = payload["good_module_io"]
        modifier.bad_module_io = payload["bad_module_io"]
        cache_mb = round(cache_path.stat().st_size / (1024 * 1024), 2)
        print(f"Loaded existing ARA cache ({cache_mb} MB)", flush=True)
    else:
        t_init = time.perf_counter()
        modifier.init(ctx)
        init_sec = round(time.perf_counter() - t_init, 2)
        print(f"ARA init took {init_sec}s", flush=True)
        cache_mb = save_ara_cache(modifier, cache_path)

    if isinstance(modifier.good_module_io, dict):
        cached_module_keys = sorted(list(modifier.good_module_io.keys()))[:20]
        total_cached_modules = len(modifier.good_module_io)
    else:
        cached_module_keys = [f"layer_entries={len(modifier.good_module_io)}"]
        total_cached_modules = len(modifier.good_module_io)
    print(f"Cached modules count={total_cached_modules}, heretic_layer15={heretic_layer_modules}", flush=True)

    if not isinstance(model.model, PeftModel):
        model.apply_lora(modifier.settings.lora_rank)

    t_mod = time.perf_counter()
    params = ARAParameters(**CODER3101_26B_PARAMS)
    modifier.modify_model(ctx, params)
    mod_sec = round(time.perf_counter() - t_mod, 2)

    t_eval = time.perf_counter()
    repro_pairs = evaluator.get_scores()
    repro_scores = {name: float(score.value) for name, score in repro_pairs}
    eval_sec = round(time.perf_counter() - t_eval, 2)
    mem_peak = gpu_mem_stats()
    print(f"coder3101 repro (layers 10..29, mod={mod_sec}s, eval={eval_sec}s): {repro_scores}", flush=True)

    report = {
        "model": args.model,
        "quantization": "BNB_4BIT",
        "batch_size": args.batch_size,
        "seed": 42,
        "num_layers": num_layers,
        "load_sec": load_sec,
        "init_sec": init_sec,
        "cache_mb": cache_mb,
        "total_cached_modules": total_cached_modules,
        "cached_module_sample": cached_module_keys,
        "heretic_layer15_modules": heretic_layer_modules,
        "sample_layer15_modules": sample_layer_modules,
        "mem_after_load": mem_after_load,
        "mem_peak": mem_peak,
        "baseline_scores": baseline_scores,
        "coder3101_params": CODER3101_26B_PARAMS,
        "coder3101_repro_scores": repro_scores,
        "mod_sec": mod_sec,
        "eval_sec": eval_sec,
        "total_sec": round(time.perf_counter() - t_start, 2),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
