# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-load `ModelMemorySpec` / `MemoryPlan` dataclasses and HF/module manifest builders."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
import torch
import torch.nn as nn
from ..core.grouping_policy import (
    ArchProfile, collect_module_maps, get_arch_profile, is_1d_norm_module,
    is_embedding_module, is_moe_grouped_tensor, is_norm_param_name,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE
_DTYPE_BYTES: dict[str, int] = {
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp32": 4,
    "float32": 4,
    "torch.bfloat16": 2,
    "torch.float16": 2,
    "torch.float32": 4,
}
@dataclass(frozen=True)
class TensorMemoryEntry:
    """Normalized parameter metadata used by the pure-CPU byte ledger."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    role: str
    is_moe_3d: bool = False
    layer_idx: int | None = None
    requires_grad: bool = True


@dataclass(frozen=True)
class ModelMemorySpec:
    """Explicit architecture-agnostic tensor manifest for zero-load memory planning."""

    entries: tuple[TensorMemoryEntry, ...]
    num_layers: int = 0
    hidden_size: int = 0
    vocab_size: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    label: str = "custom"


@dataclass(frozen=True)
class MemoryPlan:
    """Exact static byte ledger separated from estimated dynamic peak activation/scratch."""

    label: str
    optimizer: str
    mode: str
    emb_state_mode: str
    static_weight_bytes: int
    static_optimizer_state_bytes: int
    static_persistent_bytes: int
    estimated_dynamic_peak_bytes: int
    estimated_total_peak_bytes: int
    usable_vram_bytes: int | None
    usable_host_bytes: int | None
    recommended_tier: str
    recommended_kwargs: dict[str, Any] = field(default_factory=dict)
    shortfall_bytes: int = 0
    reason: str = ""
    breakdown: dict[str, int] = field(default_factory=dict)
    transient_q_cache_bytes: int = 0
    theoretical_alloc_gib: float = 0.0
    safe_reserved_upper_bound_gib: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def _dtype_itemsize(dtype: str | torch.dtype) -> int:
    key = str(dtype).strip().lower()
    if key in _DTYPE_BYTES:
        return _DTYPE_BYTES[key]
    if isinstance(dtype, torch.dtype):
        return int(torch.empty((), dtype=dtype).element_size())
    raise ValueError(f"Unsupported dtype={dtype!r} in memory planner.")
def _infer_layer_idx(name: str) -> int | None:
    parts = name.split(".")
    for i, tok in enumerate(parts[:-1]):
        if tok in ("layers", "blocks", "h", "layer") and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _classify_module_param(
    name: str,
    p: nn.Parameter,
    mod: nn.Module | None,
    prof: ArchProfile,
) -> tuple[str, bool]:
    if is_moe_grouped_tensor(name, p, mod, block_size=ADAMW4BIT_BLOCK_SIZE, profile=prof):
        return "moe_3d", True
    if mod is not None and is_embedding_module(mod, name, prof):
        return "emb", False
    low = name.lower()
    if p.ndim == 2 and ("lm_head" in low or "embed" in low or "wte" in low):
        return "emb", False
    if p.ndim < 2 or is_norm_param_name(low, prof):
        return "fp32_island", False
    if mod is not None and is_1d_norm_module(mod, prof):
        return "fp32_island", False
    if p.ndim >= 2:
        return "trunk_2d", False
    return "fp32_island", False


def _entry_from_param(
    name: str,
    p: nn.Parameter,
    mod: nn.Module | None,
    prof: ArchProfile,
) -> TensorMemoryEntry:
    role, is_moe = _classify_module_param(name, p, mod, prof)
    return TensorMemoryEntry(
        name=name,
        shape=tuple(int(d) for d in p.shape),
        dtype=str(p.dtype),
        role=role,
        is_moe_3d=is_moe,
        layer_idx=_infer_layer_idx(name),
        requires_grad=bool(p.requires_grad),
    )


def _build_spec_from_entries(entries: list[TensorMemoryEntry], label: str) -> ModelMemorySpec:
    layers = {e.layer_idx for e in entries if e.layer_idx is not None}
    embs = [e.shape for e in entries if e.role == "emb" and len(e.shape) == 2]
    exps = [e.shape[0] for e in entries if e.is_moe_3d and e.shape]
    return ModelMemorySpec(
        entries=tuple(entries),
        num_layers=len(layers),
        hidden_size=max((s[1] for s in embs), default=0),
        vocab_size=max((s[0] for s in embs), default=0),
        num_experts=max(exps, default=0),
        label=label,
    )


def spec_from_module(model: nn.Module, *, profile: str = "default") -> ModelMemorySpec:
    """Build a zero-load `ModelMemorySpec` from an `nn.Module` (including `meta` device)."""
    prof = get_arch_profile(profile)
    p_mod, _, _ = collect_module_maps(model, prof)
    seen: set[int] = set()
    entries: list[TensorMemoryEntry] = []
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) not in seen:
            seen.add(id(p))
            entries.append(_entry_from_param(name, p, p_mod.get(id(p)), prof))
    return _build_spec_from_entries(entries, type(model).__name__)


def _cfg_get(cfg: Mapping[str, Any] | Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(cfg, Mapping) and k in cfg and cfg[k] is not None:
            return cfg[k]
        val = getattr(cfg, k, None)
        if val is not None:
            return val
    return default


def _hf_layer_entries(i: int, dims: dict[str, Any]) -> list[TensorMemoryEntry]:
    h, dt, pfx = dims["h"], dims["dt"], f"model.layers.{i}"
    q_dim, kv_d = dims["q_dim"], dims["kv_d"]
    out = [
        TensorMemoryEntry(f"{pfx}.self_attn.q_proj.weight", (q_dim, h), dt, "trunk_2d", layer_idx=i),
        TensorMemoryEntry(f"{pfx}.self_attn.k_proj.weight", (kv_d, h), dt, "trunk_2d", layer_idx=i),
        TensorMemoryEntry(f"{pfx}.self_attn.v_proj.weight", (kv_d, h), dt, "trunk_2d", layer_idx=i),
        TensorMemoryEntry(f"{pfx}.self_attn.o_proj.weight", (h, q_dim), dt, "trunk_2d", layer_idx=i),
        TensorMemoryEntry(f"{pfx}.input_layernorm.weight", (h,), "float32", "fp32_island", layer_idx=i),
        TensorMemoryEntry(f"{pfx}.post_attention_layernorm.weight", (h,), "float32", "fp32_island", layer_idx=i),
    ]
    n_exp = dims["n_exp"]
    if n_exp > 0:
        mi = dims["moe_i"]
        out.extend([
            TensorMemoryEntry(f"{pfx}.mlp.gate.weight", (n_exp, h), "float32", "fp32_island", layer_idx=i),
            TensorMemoryEntry(f"{pfx}.mlp.experts.gate_up_proj", (n_exp, 2 * mi, h), dt, "moe_3d", is_moe_3d=True, layer_idx=i),
            TensorMemoryEntry(f"{pfx}.mlp.experts.down_proj", (n_exp, h, mi), dt, "moe_3d", is_moe_3d=True, layer_idx=i),
        ])
    else:
        inter = dims["inter"]
        out.extend([
            TensorMemoryEntry(f"{pfx}.mlp.gate_proj.weight", (inter, h), dt, "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"{pfx}.mlp.up_proj.weight", (inter, h), dt, "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"{pfx}.mlp.down_proj.weight", (h, inter), dt, "trunk_2d", layer_idx=i),
        ])
    return out


def _promote_emb_entries(spec: ModelMemorySpec) -> ModelMemorySpec:
    entries = tuple(
        TensorMemoryEntry(
            e.name, e.shape, "float32", e.role, e.is_moe_3d, e.layer_idx, e.requires_grad
        )
        if (e.role == "emb" and any(t in e.dtype.lower() for t in ("bf", "fp", "float", "half")))
        else e
        for e in spec.entries
    )
    return ModelMemorySpec(
        entries=entries,
        num_layers=spec.num_layers,
        hidden_size=spec.hidden_size,
        vocab_size=spec.vocab_size,
        num_experts=spec.num_experts,
        num_experts_per_tok=spec.num_experts_per_tok,
        label=spec.label,
    )


def spec_from_hf_config(
    cfg: Mapping[str, Any] | Any, *, promote_embeddings: bool = True
) -> ModelMemorySpec:
    """Build a zero-load `ModelMemorySpec` from an HF `PretrainedConfig` or config dict."""
    h = int(_cfg_get(cfg, "hidden_size", "n_embd", "d_model", default=0))
    nl = int(_cfg_get(cfg, "num_hidden_layers", "n_layer", "num_layers", default=0))
    v = int(_cfg_get(cfg, "vocab_size", default=0))
    if h <= 0 or nl <= 0 or v <= 0:
        raise ValueError("HF config requires positive hidden_size, num_hidden_layers, and vocab_size.")
    nh = int(_cfg_get(cfg, "num_attention_heads", "n_head", default=1))
    hd = max(1, h // max(1, nh))
    inter = int(_cfg_get(cfg, "intermediate_size", "n_inner", default=4 * h))
    dims: dict[str, Any] = {
        "h": h, "q_dim": nh * hd, "kv_d": int(_cfg_get(cfg, "num_key_value_heads", default=nh)) * hd,
        "inter": inter, "moe_i": int(_cfg_get(cfg, "moe_intermediate_size", default=inter)),
        "n_exp": int(_cfg_get(cfg, "num_experts", "num_local_experts", "n_routed_experts", default=0)),
        "dt": str(_cfg_get(cfg, "torch_dtype", "dtype", default="bfloat16")),
    }
    dims["emb_dt"] = (
        "float32"
        if (promote_embeddings and any(t in dims["dt"].lower() for t in ("bf", "fp", "float", "half")))
        else dims["dt"]
    )
    items = [TensorMemoryEntry("model.embed_tokens.weight", (v, h), dims["emb_dt"], "emb")]
    if not bool(_cfg_get(cfg, "tie_word_embeddings", default=False)):
        items.append(TensorMemoryEntry("lm_head.weight", (v, h), dims["emb_dt"], "emb"))
    for i in range(nl):
        items.extend(_hf_layer_entries(i, dims))
    items.append(TensorMemoryEntry("model.norm.weight", (h,), "float32", "fp32_island"))
    return ModelMemorySpec(
        entries=tuple(items), num_layers=nl, hidden_size=h, vocab_size=v, num_experts=dims["n_exp"],
        num_experts_per_tok=int(_cfg_get(cfg, "num_experts_per_tok", default=0)),
        label=str(_cfg_get(cfg, "model_type", default="hf_config")),
    )


def _normalize_spec(
    model_or_spec: nn.Module | ModelMemorySpec | Mapping[str, Any] | Any,
    profile: str,
    *,
    promote_embeddings: bool | None = None,
) -> ModelMemorySpec:
    if isinstance(model_or_spec, ModelMemorySpec):
        return _promote_emb_entries(model_or_spec) if promote_embeddings else model_or_spec
    if isinstance(model_or_spec, nn.Module):
        sp = spec_from_module(model_or_spec, profile=profile)
        return _promote_emb_entries(sp) if promote_embeddings else sp
    eff_pe = True if promote_embeddings is None else bool(promote_embeddings)
    return spec_from_hf_config(model_or_spec, promote_embeddings=eff_pe)
