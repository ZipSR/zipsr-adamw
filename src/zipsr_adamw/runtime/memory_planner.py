# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU zero-load static memory planner with 0-byte persistent-state accounting (`U3`).

Never imports `zipsr_adamw.integrations.*` (6-layer AST DAG); dispatches optimizer accounting
by canonical name strings and pure closed-form integer formulas.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from ..core.grouping_policy import (
    ArchProfile,
    collect_module_maps,
    get_arch_profile,
    is_1d_norm_module,
    is_embedding_module,
    is_moe_grouped_tensor,
    is_moe_router_2d_param,
    is_moe_router_param_name,
    is_norm_param_name,
    is_ssm_fp32_param_name,
    normalize_emb_state_mode,
)
from ..core.step_moe_cpu import moe_expert_state_geometry
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _is_conv_param_name,
    _name_matches_exempt_cautious,
    _name_matches_patterns,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL
from .host_dma import HostMemoryBudget

_MATRIX_OPT_EXTRA_EXCLUDED: tuple[str, ...] = (
    "lora_a", "lora_b", "lora", "a_log", "d_skip", "dt_bias", "router", "shared_expert_gate",
    "lm_head", "embed_out", "emb", "embed", "embedding", "embeddings", "tok_emb", "pos_emb",
)

_GIB = float(1024**3)
_DEFAULT_MUON_ORTHO_BUCKET_BYTES: int = 128 * 1024 * 1024  # mirrors integrations/muon_ortho.DEFAULT_MAX_BUCKET_BYTES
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


def _norm_opt_name(optimizer: str) -> str:
    key = str(optimizer or "zipsr_adamw").strip().lower()
    if key in ("zipsr_adamw", "adamw", "zipsr"):
        return "zipsr_adamw"
    if key in ("muon", "zipsr_muon", "muon_with_zipsr_aux"):
        return "muon"
    if key in ("dion", "zipsr_dion", "zipsr_dion_with_aux"):
        return "dion"
    raise ValueError(f"Unsupported optimizer={optimizer!r}; expected zipsr_adamw|muon|dion.")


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


def _entry_adamw_state_bytes(
    ent: TensorMemoryEntry,
    *,
    mode: str,
    emb_state_mode: str,
    min_numel: int,
    w_itemsize: int,
    expert_chunked_3d: bool,
) -> tuple[int, str]:
    n = math.prod(ent.shape) if ent.shape else 0
    if n == 0 or not ent.requires_grad:
        return 0, "frozen"
    is_bf16 = w_itemsize == 2 and "bf" in ent.dtype.lower() or (w_itemsize == 2 and "bfloat" in ent.dtype.lower())
    has_kahan = mode == "bf16_int8_kahan" and is_bf16
    if ent.role == "emb" and emb_state_mode == "row_v_int8_m" and len(ent.shape) >= 2:
        v_dim = ent.shape[0]
        d_dim = n // v_dim
        return 4 * v_dim + n + 4 * v_dim * _ceil_div(d_dim, ADAMW4BIT_BLOCK_SIZE), "emb_rowv"
    if ent.role == "emb" and emb_state_mode == "fp32":
        return 8 * n + (n if has_kahan else 0), "fp32_state"
    if ent.role == "fp32_island" or len(ent.shape) < 2 or n < min_numel:
        return 8 * n + (n if has_kahan else 0), "fp32_state"
    if expert_chunked_3d and ent.is_moe_3d and len(ent.shape) in (3, 4):
        e_cnt, n_e, b_e = moe_expert_state_geometry(ent.shape)
        if n_e >= ADAMW4BIT_BLOCK_SIZE:
            base = 136 * e_cnt * b_e + 8 * e_cnt + 4 * e_cnt + 4
            return base + (e_cnt * n_e if has_kahan else 0), "moe_3d"
    if n % ADAMW4BIT_BLOCK_SIZE != 0:
        return 8 * n + (n if has_kahan else 0), "fp32_state"
    n_blk = n // ADAMW4BIT_BLOCK_SIZE
    return 136 * n_blk + (n if has_kahan else 0), "trunk_4bit"


def _is_matrix_opt_excluded(ent: TensorMemoryEntry) -> bool:
    if len(ent.shape) != 2:
        return True
    low = ent.name.lower()
    if is_ssm_fp32_param_name(low) or is_moe_router_param_name(low):
        return True
    if _is_conv_param_name(low, torch.empty(ent.shape, device="meta")):
        return True
    if is_moe_router_2d_param(low, torch.empty(ent.shape, device="meta")):
        return True
    if _name_matches_exempt_cautious(low, DEFAULT_EXEMPT_CAUTIOUS_PATTERNS):
        return True
    return _name_matches_patterns(low, _MATRIX_OPT_EXTRA_EXCLUDED)


def _entry_opt_state_bytes(
    ent: TensorMemoryEntry,
    *,
    optimizer: str,
    mode: str,
    emb_state_mode: str,
    min_numel: int,
    w_itemsize: int,
    expert_chunked_3d: bool,
    muon_momentum_mode: str,
    muon_scale_dtype: str,
    use_normuon: bool,
    normuon_dtype: str,
    dion_rank: int | None,
    dion_rank_fraction: float,
) -> tuple[int, str]:
    n = math.prod(ent.shape) if ent.shape else 0
    if n == 0 or not ent.requires_grad:
        return 0, "frozen"
    if optimizer == "muon" and ent.role == "trunk_2d" and not _is_matrix_opt_excluded(ent):
        rows, cols = ent.shape[0], ent.shape[1]
        if muon_momentum_mode == "int8_block128":
            sc_b = 1 if muon_scale_dtype == "e8m0" else 4
            base = rows * cols + rows * _ceil_div(cols, ADAMW4BIT_BLOCK_SIZE) * sc_b
        else:
            base = 4 * rows * cols
        nv_b = rows * (4 if normuon_dtype == "float32" else 2) if use_normuon else 0
        return base + nv_b, "muon_2d"
    if optimizer == "dion" and ent.role == "trunk_2d" and not _is_matrix_opt_excluded(ent):
        rows, cols = ent.shape[0], ent.shape[1]
        r_eff = min(int(dion_rank), rows, cols) if dion_rank is not None else max(1, min(rows, cols, round(min(rows, cols) * float(dion_rank_fraction))))
        e8_b = rows * _ceil_div(cols, ADAMW4BIT_BLOCK_SIZE)
        return 2 * rows * r_eff + 2 * cols * r_eff + rows * cols + e8_b, "dion_2d"
    return _entry_adamw_state_bytes(
        ent, mode=mode, emb_state_mode=emb_state_mode, min_numel=min_numel,
        w_itemsize=w_itemsize, expert_chunked_3d=expert_chunked_3d,
    )


def _compute_static_ledger(
    spec: ModelMemorySpec,
    *,
    optimizer: str,
    mode: str,
    emb_state_mode: str,
    min_numel: int,
    expert_chunked_3d: bool,
    muon_momentum_mode: str,
    muon_scale_dtype: str,
    use_normuon: bool,
    normuon_dtype: str,
    dion_rank: int | None,
    dion_rank_fraction: float,
) -> tuple[int, int, dict[str, int], list[tuple[TensorMemoryEntry, int, int]]]:
    w_total = 0
    s_total = 0
    bd: dict[str, int] = {}
    per_entry: list[tuple[TensorMemoryEntry, int, int]] = []
    for ent in spec.entries:
        n = math.prod(ent.shape) if ent.shape else 0
        wi = _dtype_itemsize(ent.dtype)
        wb = n * wi
        sb, bucket = _entry_opt_state_bytes(
            ent, optimizer=optimizer, mode=mode, emb_state_mode=emb_state_mode, min_numel=min_numel,
            w_itemsize=wi, expert_chunked_3d=expert_chunked_3d,
            muon_momentum_mode=muon_momentum_mode, muon_scale_dtype=muon_scale_dtype,
            use_normuon=use_normuon, normuon_dtype=normuon_dtype, dion_rank=dion_rank, dion_rank_fraction=dion_rank_fraction,
        )
        w_total += wb
        s_total += sb
        bd[bucket] = bd.get(bucket, 0) + sb
        bd["weights"] = bd.get("weights", 0) + wb
        per_entry.append((ent, wb, sb))
    return w_total, s_total, bd, per_entry


def _estimate_dynamic_bytes(
    spec: ModelMemorySpec,
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    *,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    step_in_backward: bool,
    chunk_tokens: int = 512,
    vocab_tile: int = 4096,
) -> int:
    grad_b = max((wb for ent, wb, _ in per_entry if ent.requires_grad), default=0) if step_in_backward else sum(wb for ent, wb, _ in per_entry if ent.requires_grad)
    toks = max(1, int(batch_size) * int(seq_len))
    h = max(1, spec.hidden_size)
    nl = max(1, spec.num_layers)
    act_mult = 2 if gradient_checkpointing else 10
    act_b = toks * h * nl * act_mult * 2
    ce_tile_b = min(toks, int(chunk_tokens)) * min(max(1, spec.vocab_size), int(vocab_tile)) * 8 if spec.vocab_size > 0 else 0
    return int(grad_b + act_b + ce_tile_b)


def _group_moe_layer_bytes(
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
) -> tuple[dict[int, tuple[int, int]], int]:
    moe_layers: dict[int, tuple[int, int]] = {}
    non_moe_b = 0
    for ent, wb, sb in per_entry:
        if ent.is_moe_3d and ent.shape:
            li = ent.layer_idx if ent.layer_idx is not None else -1
            ec, tb = moe_layers.get(li, (max(1, ent.shape[0]), 0))
            moe_layers[li] = (max(ec, ent.shape[0]), tb + wb + sb)
        else:
            non_moe_b += wb + sb
    return moe_layers, non_moe_b


def _solve_moe_hot_slots(
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    usable_vram: int,
    usable_host: int | None,
    dyn_b: int,
) -> tuple[bool, int, int]:
    moe_layers, non_moe_b = _group_moe_layer_bytes(per_entry)
    if not moe_layers:
        return False, 0, 0
    host_all_moe = sum(tb for _, tb in moe_layers.values())
    if usable_host is not None and host_all_moe > usable_host:
        return False, 0, host_all_moe
    max_slot_b = max(int(math.ceil(tb / float(ec))) for ec, tb in moe_layers.values())
    base_req = non_moe_b + dyn_b + 2 * max_slot_b
    if base_req > usable_vram:
        return False, 0, host_all_moe
    per_slot = sum(tb / float(ec) for ec, tb in moe_layers.values())
    k_hot = min(max(ec for ec, _ in moe_layers.values()), int((usable_vram - base_req) // max(1.0, per_slot)))
    return True, max(0, k_hot), host_all_moe


def _try_layer_pager_tier(
    spec: ModelMemorySpec,
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    usable_vram: int,
    dyn_lean: int,
) -> tuple[str, dict[str, Any], int, str]:
    layer_b = [0] * max(1, spec.num_layers)
    non_layer_b = 0
    for ent, wb, sb in per_entry:
        if ent.layer_idx is not None and 0 <= ent.layer_idx < len(layer_b):
            layer_b[ent.layer_idx] += wb + sb
        else:
            non_layer_b += wb + sb
    base_lp = non_layer_b + dyn_lean + 2 * max(layer_b, default=0)
    if spec.num_layers > 0 and base_lp <= usable_vram:
        avg_lb = max(1, sum(layer_b) // max(1, len(layer_b)))
        res_cnt = min(spec.num_layers - 1, max(0, (usable_vram - base_lp) // avg_lb))
        return "layer_pager", {"resident_layer_count": int(res_cnt), "gradient_checkpointing": True, "step_in_backward": True, "activation_offload": True}, 0, f"fits_layer_pager(resident_layers={res_cnt})"
    return "infeasible", {}, max(1, base_lp - usable_vram), "OOM_HOST_OR_VRAM_FAIL_CLOSED"


def _select_tier(
    spec: ModelMemorySpec,
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    *,
    static_w: int,
    static_s: int,
    static_s_rowv: int,
    usable_vram: int | None,
    usable_host: int | None,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    step_in_backward: bool,
) -> tuple[str, dict[str, Any], int, str]:
    if usable_vram is None:
        return "resident", {}, 0, "unbounded_vram"
    dyn_res = _estimate_dynamic_bytes(spec, per_entry, batch_size=batch_size, seq_len=seq_len, gradient_checkpointing=gradient_checkpointing, step_in_backward=step_in_backward)
    if static_w + static_s + dyn_res <= usable_vram:
        return "resident", {}, 0, "fits_resident"
    if spec.vocab_size >= 32768 and static_w + static_s_rowv + dyn_res <= usable_vram:
        return "resident_emb_rowv", {"emb_state_mode": "row_v_int8_m"}, 0, "fits_with_emb_rowv"
    dyn_lean = _estimate_dynamic_bytes(spec, per_entry, batch_size=batch_size, seq_len=seq_len, gradient_checkpointing=True, step_in_backward=True)
    ok_moe, k_hot, host_moe = _solve_moe_hot_slots(per_entry, usable_vram, usable_host, dyn_lean)
    if ok_moe:
        return "moe_expert_pager", {"hot_expert_slots_per_layer": k_hot, "gradient_checkpointing": True, "step_in_backward": True}, 0, f"fits_moe_expert_pager(k_hot={k_hot},host_moe={host_moe})"
    if usable_host is not None and (static_w + static_s) > usable_host:
        return "infeasible", {}, max(1, (static_w + static_s + dyn_lean) - usable_vram), "OOM_HOST_OR_VRAM_FAIL_CLOSED"
    return _try_layer_pager_tier(spec, per_entry, usable_vram, dyn_lean)


def _resolve_host_limit(host_ram_budget_gb: float | None, check_host_ram: bool) -> int | None:
    if host_ram_budget_gb is not None:
        return max(0, int(float(host_ram_budget_gb) * _GIB * 0.80))
    if check_host_ram:
        return HostMemoryBudget().hard_limit_bytes
    return None


def _estimate_muon_ortho_transient_bytes(
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    *,
    optimizer: str,
    max_ortho_bucket_bytes: int,
) -> int:
    if optimizer != "muon":
        return 0
    total_2d_bf16 = sum(
        2 * math.prod(ent.shape)
        for ent, _wb, _sb in per_entry
        if ent.requires_grad and ent.role == "trunk_2d" and not _is_matrix_opt_excluded(ent)
    )
    return int(min(total_2d_bf16, max(0, int(max_ortho_bucket_bytes))))


def _assemble_plan(spec: ModelMemorySpec, cfg: dict[str, Any]) -> MemoryPlan:
    sw, ss, bd, pe = _compute_static_ledger(spec, emb_state_mode=cfg["emb"], **cfg["lkw"])
    ss_rv = _compute_static_ledger(spec, emb_state_mode="row_v_int8_m", **cfg["lkw"])[1]
    muon_ortho_b = _estimate_muon_ortho_transient_bytes(
        pe, optimizer=cfg["lkw"]["optimizer"], max_ortho_bucket_bytes=cfg["ortho_bucket"],
    )
    if cfg["lkw"]["optimizer"] == "muon":
        bd["muon_ortho_transient"] = muon_ortho_b
    dyn_b = _estimate_dynamic_bytes(spec, pe, **cfg["dyn"]) + muon_ortho_b
    tier_t = _select_tier(
        spec, pe, static_w=sw, static_s=ss, static_s_rowv=ss_rv,
        usable_vram=cfg["vram"], usable_host=cfg["host"], **cfg["dyn"],
    )
    return MemoryPlan(
        label=spec.label, optimizer=cfg["lkw"]["optimizer"], mode=cfg["lkw"]["mode"], emb_state_mode=cfg["emb"],
        static_weight_bytes=int(sw), static_optimizer_state_bytes=int(ss),
        static_persistent_bytes=int(sw + ss), estimated_dynamic_peak_bytes=int(dyn_b),
        estimated_total_peak_bytes=int(sw + ss + dyn_b), usable_vram_bytes=cfg["vram"],
        usable_host_bytes=cfg["host"], recommended_tier=tier_t[0], recommended_kwargs=tier_t[1],
        shortfall_bytes=int(tier_t[2]), reason=tier_t[3], breakdown=bd, transient_q_cache_bytes=0,
    )


def plan_memory(
    model_or_spec: nn.Module | ModelMemorySpec | Mapping[str, Any] | Any,
    *,
    optimizer: str = "zipsr_adamw",
    mode: str = "bf16_sr_noeco",
    emb_state_mode: str = "4bit",
    vram_budget_gb: float | None = None,
    host_ram_budget_gb: float | None = None,
    vram_reserve_fraction: float = 0.12,
    batch_size: int = 1,
    seq_len: int = 512,
    gradient_checkpointing: bool = False,
    step_in_backward: bool = False,
    min_numel: int = ADAMW4BIT_MIN_NUMEL,
    expert_chunked_3d: bool = False,
    muon_momentum_mode: str = "int8_block128",
    muon_scale_dtype: str = "e8m0",
    use_normuon: bool = False,
    normuon_dtype: str = "float32",
    dion_rank: int | None = None,
    dion_rank_fraction: float = 0.25,
    max_ortho_bucket_bytes: int = _DEFAULT_MUON_ORTHO_BUCKET_BYTES,
    profile: str = "default",
    check_host_ram: bool = False,
    promote_embeddings: bool | None = None,
) -> MemoryPlan:
    """Compute exact 0-byte persistent static memory ledger and deterministic execution tier."""
    eff_emb, _ = normalize_emb_state_mode(emb_state_mode)
    spec = _normalize_spec(model_or_spec, profile=profile, promote_embeddings=promote_embeddings)
    lkw: dict[str, Any] = {
        "optimizer": _norm_opt_name(optimizer), "mode": mode, "min_numel": int(min_numel),
        "expert_chunked_3d": bool(expert_chunked_3d),
        "muon_momentum_mode": muon_momentum_mode, "muon_scale_dtype": muon_scale_dtype,
        "use_normuon": bool(use_normuon), "normuon_dtype": normuon_dtype,
        "dion_rank": dion_rank, "dion_rank_fraction": float(dion_rank_fraction),
    }
    u_vram = None if vram_budget_gb is None else max(0, int(float(vram_budget_gb) * _GIB * (1.0 - float(vram_reserve_fraction))))
    u_host = _resolve_host_limit(host_ram_budget_gb, check_host_ram)
    dyn_cfg = {"batch_size": batch_size, "seq_len": seq_len, "gradient_checkpointing": gradient_checkpointing, "step_in_backward": step_in_backward}
    return _assemble_plan(spec, {"emb": eff_emb, "lkw": lkw, "vram": u_vram, "host": u_host, "dyn": dyn_cfg, "ortho_bucket": int(max_ortho_bucket_bytes)})


__all__ = ["MemoryPlan", "ModelMemorySpec", "TensorMemoryEntry", "plan_memory", "spec_from_hf_config", "spec_from_module"]
