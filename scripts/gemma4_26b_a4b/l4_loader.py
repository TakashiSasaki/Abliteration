#!/usr/bin/env python3
"""Memory-safe L4 (24 GB VRAM) loader for google/gemma-4-26B-A4B-it.

Streams safetensors shards tensor-by-tensor (keeping CPU RAM peak < 5 GB),
quantizes standard nn.Linear layers to bitsandbytes 4-bit NF4, and quantizes
3D fused Gemma4TextExperts parameters per-expert to NF4 using bnb.matmul_4bit
so the full 26B MoE model fits in ~16 GB VRAM on a single L4 GPU.
"""
from __future__ import annotations

import gc
import json
from typing import Any, cast

from accelerate import init_empty_weights
import bitsandbytes as bnb
import bitsandbytes.functional as bnb_F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
from transformers.activations import ACT2FN
from transformers.models.gemma4 import modeling_gemma4

from heretic.config import QuantizationMethod, Settings
from heretic.model import Model, chat_template_supports_system_role, check_model_resident


class QuantizedGemma4TextExperts(nn.Module):
    """Drop-in NF4 4-bit replacement for Gemma4TextExperts."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: nn.Module):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.gate_up_q: list[tuple[torch.Tensor, Any] | None] = [None] * num_experts
        self.down_q: list[tuple[torch.Tensor, Any] | None] = [None] * num_experts

    def load_3d_param(self, param_name: str, tensor_cpu: torch.Tensor, device: str = "cuda:0") -> None:
        target = self.gate_up_q if param_name == "gate_up_proj" else self.down_q
        for idx in range(self.num_experts):
            w = tensor_cpu[idx].to(device=device, dtype=torch.bfloat16).contiguous()
            qw, qstate = bnb_F.quantize_4bit(w, quant_type="nf4", compress_statistics=True)
            target[idx] = (qw, qstate)
            del w

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t[0].item())
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx].to(torch.bfloat16)

            gu_qw, gu_qs = self.gate_up_q[expert_idx]
            gate_up = bnb.matmul_4bit(current_state, gu_qw.t(), quant_state=gu_qs)
            gate, up = gate_up.chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up

            dn_qw, dn_qs = self.down_q[expert_idx]
            current_hidden_states = bnb.matmul_4bit(current_hidden_states, dn_qw.t(), quant_state=dn_qs)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states


def _replace_experts_and_linears(model: nn.Module) -> None:
    for name, child in list(model.named_children()):
        if isinstance(child, modeling_gemma4.Gemma4TextExperts):
            q_exp = QuantizedGemma4TextExperts(
                num_experts=child.num_experts,
                hidden_dim=child.hidden_dim,
                intermediate_dim=child.intermediate_dim,
                act_fn=child.act_fn,
            )
            setattr(model, name, q_exp)
        elif isinstance(child, nn.Linear) and name != "lm_head":
            has_bias = child.bias is not None
            lin4 = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=has_bias,
                compute_dtype=torch.bfloat16,
                compress_statistics=True,
                quant_type="nf4",
            )
            setattr(model, name, lin4)
        else:
            _replace_experts_and_linears(child)


def _set_nested_attr(root: nn.Module, path: str, value: torch.Tensor) -> None:
    parts = path.split(".")
    curr: Any = root
    for p in parts[:-1]:
        curr = getattr(curr, p)
    attr = parts[-1]
    if isinstance(curr, QuantizedGemma4TextExperts):
        curr.load_3d_param(attr, value, device="cuda:0")
    elif isinstance(curr, bnb.nn.Linear4bit) and attr == "weight":
        w4 = bnb.nn.Params4bit(
            value.to(dtype=torch.bfloat16),
            requires_grad=False,
            quant_type="nf4",
            compress_statistics=True,
        ).to("cuda:0")
        curr.weight = w4
    elif isinstance(curr, bnb.nn.Linear4bit) and attr == "bias":
        curr.bias = nn.Parameter(value.to(device="cuda:0", dtype=torch.bfloat16), requires_grad=False)
    else:
        existing = getattr(curr, attr, None)
        t_gpu = value.to(device="cuda:0", dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
        if isinstance(existing, nn.Parameter):
            setattr(curr, attr, nn.Parameter(t_gpu, requires_grad=False))
        else:
            curr.register_buffer(attr, t_gpu)


def load_heretic_model_l4(settings: Settings) -> Model:
    """Load google/gemma-4-26B-A4B-it into a Heretic Model instance on L4 (24 GB VRAM)."""
    model_id = settings.model
    revision_kwargs = {"revision": settings.model_commit} if settings.model_commit else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **revision_kwargs)
    processor = AutoProcessor.from_pretrained(model_id, **revision_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    supports_system_role = chat_template_supports_system_role(tokenizer)

    cfg = AutoConfig.from_pretrained(model_id, **revision_kwargs)
    with init_empty_weights():
        raw_model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)

    _replace_experts_and_linears(raw_model)

    idx_path = hf_hub_download(model_id, "model.safetensors.index.json", **revision_kwargs)
    weight_map: dict[str, str] = json.loads(open(idx_path, encoding="utf-8").read())["weight_map"]
    shards = sorted(set(weight_map.values()))

    for shard_name in shards:
        shard_path = hf_hub_download(model_id, shard_name, **revision_kwargs)
        print(f"Streaming shard {shard_name} into 4-bit NF4 on cuda:0...", flush=True)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                _set_nested_attr(raw_model, key, t)
                del t
        gc.collect()
        torch.cuda.empty_cache()

    # Handle any remaining meta buffers (e.g. non-persistent rotary inv_freq, lm_head tie)
    raw_model.tie_weights()
    for name, buf in list(raw_model.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            parent: Any = raw_model
            for p in parts[:-2]:
                parent = getattr(parent, p)
            mod_name = parts[-2]
            curr = getattr(parent, mod_name)
            if "rotary_emb" in name and hasattr(curr, "config"):
                reinit = type(curr)(curr.config, device="cuda:0")
                setattr(parent, mod_name, reinit)
            else:
                curr.register_buffer(parts[-1], torch.zeros(buf.shape, dtype=buf.dtype, device="cuda:0"), persistent=False)
    raw_model.eval()

    heretic_model = Model.__new__(Model)
    heretic_model.settings = settings
    heretic_model.revision_kwargs = revision_kwargs
    heretic_model.tokenizer = tokenizer
    heretic_model.processor = processor
    heretic_model.supports_system_role = supports_system_role
    heretic_model.model = raw_model
    heretic_model.dtype = torch.bfloat16
    heretic_model.max_memory = None
    heretic_model.trusted_models = set()
    heretic_model.needs_reload = False

    check_model_resident(heretic_model.model)
    return heretic_model
