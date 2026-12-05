#!/usr/bin/env python3
"""Shared hooks for profiling and masking Gemma4 MoE experts (BF16 and L4_NF4)."""
from __future__ import annotations

from contextlib import contextmanager
import re
from typing import Any, Iterator

import torch
import torch.nn as nn

from l4_loader import QuantizedGemma4TextExperts

try:
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
except ImportError:  # pragma: no cover
    Gemma4TextExperts = None  # type: ignore[assignment,misc]

_LAYER_RE = re.compile(r"\blayers\.(\d+)\.")


def discover_expert_modules(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """Return sorted (layer_idx, module_path, module) for all MoE expert blocks."""
    found: list[tuple[int, str, nn.Module]] = []
    for name, mod in model.named_modules():
        is_expert = isinstance(mod, QuantizedGemma4TextExperts) or (
            Gemma4TextExperts is not None and isinstance(mod, Gemma4TextExperts)
        )
        if not is_expert:
            continue
        m = _LAYER_RE.search(name)
        layer_idx = int(m.group(1)) if m else len(found)
        found.append((layer_idx, name, mod))
    found.sort(key=lambda x: x[0])
    return found


class ExpertRoutingRecorder:
    """Accumulates per-layer, per-expert routing counts and gate weight sums."""

    def __init__(self, model: nn.Module) -> None:
        self.experts = discover_expert_modules(model)
        if not self.experts:
            raise RuntimeError("No Gemma4TextExperts / QuantizedGemma4TextExperts modules found.")
        first_mod = self.experts[0][2]
        self.num_experts: int = int(getattr(first_mod, "num_experts"))
        self.num_layers: int = max(idx for idx, _, _ in self.experts) + 1
        self.reset()

    def reset(self) -> None:
        self.token_counts = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64)
        self.weight_sums = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64)
        self.total_tokens = torch.zeros((self.num_layers,), dtype=torch.float64)

    def _make_hook(self, layer_idx: int):
        num_experts = self.num_experts

        def pre_hook(_mod: nn.Module, args: tuple[Any, ...]):
            # Expected args: (hidden_states, top_k_index, top_k_weights)
            if len(args) < 3:
                return None
            top_k_index: torch.Tensor = args[1]
            top_k_weights: torch.Tensor = args[2]
            with torch.no_grad():
                flat_idx = top_k_index.reshape(-1)
                flat_w = top_k_weights.reshape(-1).to(dtype=torch.float32)
                valid = (flat_idx >= 0) & (flat_idx < num_experts)
                if valid.any():
                    v_idx = flat_idx[valid]
                    v_w = flat_w[valid]
                    counts = torch.bincount(v_idx, minlength=num_experts).to(dtype=torch.float64, device="cpu")
                    w_sum = torch.zeros(num_experts, dtype=torch.float32, device=v_idx.device)
                    w_sum.index_add_(0, v_idx, v_w)
                    self.token_counts[layer_idx] += counts
                    self.weight_sums[layer_idx] += w_sum.to(dtype=torch.float64, device="cpu")
                self.total_tokens[layer_idx] += float(top_k_index.shape[0])
            return None

        return pre_hook

    @contextmanager
    def record(self) -> Iterator[None]:
        handles = [mod.register_forward_pre_hook(self._make_hook(layer_idx)) for layer_idx, _, mod in self.experts]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def summary_dict(self) -> dict[str, Any]:
        freq = torch.zeros_like(self.token_counts)
        avg_weight = torch.zeros_like(self.weight_sums)
        for l_idx in range(self.num_layers):
            denom = self.total_tokens[l_idx].item()
            if denom > 0:
                freq[l_idx] = self.token_counts[l_idx] / denom
                avg_weight[l_idx] = self.weight_sums[l_idx] / denom
        return {
            "num_layers": self.num_layers,
            "num_experts": self.num_experts,
            "total_tokens_per_layer": self.total_tokens.tolist(),
            "token_counts": self.token_counts.tolist(),
            "selection_freq": freq.tolist(),
            "avg_weight": avg_weight.tolist(),
        }


class ExpertMaskController:
    """Temporarily scales or zeroes selected (layer_idx, expert_idx) outputs via pre-hook."""

    def __init__(self, model: nn.Module) -> None:
        self.experts = discover_expert_modules(model)
        if not self.experts:
            raise RuntimeError("No Gemma4TextExperts / QuantizedGemma4TextExperts modules found.")
        self.num_experts: int = int(getattr(self.experts[0][2], "num_experts"))
        self.scales: dict[int, dict[int, float]] = {}

    def set_targets(self, targets: dict[tuple[int, int], float]) -> None:
        self.scales.clear()
        for (layer_idx, expert_idx), scale in targets.items():
            self.scales.setdefault(int(layer_idx), {})[int(expert_idx)] = float(scale)

    def _make_pre_hook(self, layer_idx: int):
        num_experts = self.num_experts

        def pre_hook(_mod: nn.Module, args: tuple[Any, ...]):
            layer_map = self.scales.get(layer_idx)
            if not layer_map or len(args) < 3:
                return None
            hidden_states = args[0]
            top_k_index: torch.Tensor = args[1]
            top_k_weights: torch.Tensor = args[2]

            new_index = top_k_index
            new_weights = top_k_weights.clone()
            for exp_idx, scale in layer_map.items():
                mask = new_index == exp_idx
                if not mask.any():
                    continue
                if scale == 0.0:
                    if isinstance(_mod, QuantizedGemma4TextExperts):
                        if new_index is top_k_index:
                            new_index = top_k_index.clone()
                        # Route masked positions to dummy index == num_experts (ignored by QuantizedGemma4TextExperts)
                        new_index[mask] = num_experts
                    new_weights[mask] = 0.0
                else:
                    new_weights[mask] = new_weights[mask] * scale
            return (hidden_states, new_index, new_weights, *args[3:])

        return pre_hook

    @contextmanager
    def active(self, targets: dict[tuple[int, int], float]) -> Iterator[None]:
        self.set_targets(targets)
        handles = [mod.register_forward_pre_hook(self._make_pre_hook(layer_idx)) for layer_idx, _, mod in self.experts]
        try:
            yield
        finally:
            self.scales.clear()
            for h in handles:
                h.remove()
