# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU zero-load static memory planner with 0-byte persistent-state accounting (`U3`)."""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal
import torch
import torch.nn as nn
from ..core.grouping_policy import (
    is_modality_fp32_param_name, is_moe_router_2d_param, is_moe_router_param_name,
    is_norm_param_name, is_ssm_fp32_param_name, normalize_emb_state_mode,
)
from ..core.step_moe_cpu import moe_expert_state_geometry
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, _is_conv_param_name,
    _name_matches_exempt_cautious, _name_matches_patterns,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL
from .host_dma import HostMemoryBudget
from .memory_bounds import (
    DEFAULT_MUON_ORTHO_BUCKET_BYTES,
    DEFAULT_VRAM_RESERVE_FRACTION,
    GIB as _GIB,
    MIN_SAFETY_HEADROOM_FRACTION,
    AutoACOffDecision,
    compute_memory_bounds,
    estimate_dynamic_bytes_raw,
    resolve_max_ortho_bucket_bytes,
    solve_auto_ac_off_ladder,
)
MUON_ORTHO_PEAK_MULTIPLIER: float = 4.25
from .memory_spec import (
    MemoryPlan, ModelMemorySpec, TensorMemoryEntry, _ceil_div, _dtype_itemsize,
    _normalize_spec, spec_from_hf_config, spec_from_module,
)
_MATRIX_OPT_EXTRA_EXCLUDED: tuple[str, ...] = (
    "lora_a", "lora_b", "lora", "a_log", "d_skip", "dt_bias", "router", "shared_expert_gate",
    "lm_head", "embed_out", "emb", "embed", "embedding", "embeddings", "tok_emb", "pos_emb",
)
def _norm_opt_name(optimizer: str) -> str:
    key = str(optimizer or "zipsr_adamw").strip().lower()
    if key in ("zipsr_adamw", "adamw", "zipsr"):
        return "zipsr_adamw"
    if key in ("muon", "zipsr_muon", "muon_with_zipsr_aux"):
        return "muon"
    if key in ("dion", "zipsr_dion", "zipsr_dion_with_aux"):
        return "dion"
    raise ValueError(f"Unsupported optimizer={optimizer!r}; expected zipsr_adamw|muon|dion.")
def _is_promoted_fp32_island(ent: TensorMemoryEntry, low: str) -> bool:
    if (
        is_norm_param_name(low)
        or "norm" in low
        or is_ssm_fp32_param_name(low)
        or is_moe_router_param_name(low)
        or is_modality_fp32_param_name(low)
    ):
        return True
    return len(ent.shape) >= 2 and is_moe_router_2d_param(low, torch.empty(ent.shape, device="meta"))


def _is_lm_head_name(low: str) -> bool:
    return "lm_head" in low or "embed_out" in low


def _is_bf16_cast_eligible(ent: TensorMemoryEntry, low: str) -> bool:
    if not ent.requires_grad or len(ent.shape) < 2:
        return False
    if ent.role not in ("trunk_2d", "moe_3d") and not (ent.role == "emb" and _is_lm_head_name(low)):
        return False
    if _name_matches_patterns(low, ("lora_a", "lora_b")) or _is_promoted_fp32_island(ent, low):
        return False
    if _is_conv_param_name(low, torch.empty(ent.shape, device="meta")) and math.prod(ent.shape) < 65536:
        return False
    return True


def _effective_weight_dtype(
    ent: TensorMemoryEntry,
    *,
    mode: str,
    cast_2d_to_bf16: bool,
    promote_dtypes: bool | None,
    promote_embeddings: bool | None,
) -> tuple[int, str]:
    raw_dt = ent.dtype
    raw_sz = _dtype_itemsize(raw_dt)
    low_dt = raw_dt.lower()
    if not any(tok in low_dt for tok in ("bf", "fp", "float", "half")):
        return raw_sz, raw_dt
    low = ent.name.lower()
    want_promote = bool(promote_dtypes) if promote_dtypes is not None else bool(promote_embeddings)
    if want_promote:
        if ent.role == "emb" and not _is_lm_head_name(low) and promote_embeddings is not False:
            return 4, "float32"
        if _is_promoted_fp32_island(ent, low):
            return 4, "float32"
    if mode != "fp32_master" and cast_2d_to_bf16 and raw_sz == 4 and _is_bf16_cast_eligible(ent, low):
        return 2, "bfloat16"
    return raw_sz, raw_dt


def _entry_adamw_state_bytes(
    ent: TensorMemoryEntry,
    *,
    mode: str,
    emb_state_mode: str,
    min_numel: int,
    w_itemsize: int,
    eff_dtype: str,
    expert_chunked_3d: bool,
) -> tuple[int, str]:
    n = math.prod(ent.shape) if ent.shape else 0
    if n == 0 or not ent.requires_grad:
        return 0, "frozen"
    has_kahan = mode == "bf16_int8_kahan" and w_itemsize == 2 and ("bf" in eff_dtype.lower() or "bfloat" in eff_dtype.lower())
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
    eff_dtype: str,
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
        r_eff = min(int(dion_rank), rows, cols) if dion_rank is not None else max(1, min(rows, cols, int(math.ceil(min(rows, cols) * float(dion_rank_fraction)))))
        e8_b = rows * _ceil_div(cols, ADAMW4BIT_BLOCK_SIZE)
        return 2 * rows * r_eff + 2 * cols * r_eff + rows * cols + e8_b, "dion_2d"
    return _entry_adamw_state_bytes(
        ent, mode=mode, emb_state_mode=emb_state_mode, min_numel=min_numel,
        w_itemsize=w_itemsize, eff_dtype=eff_dtype, expert_chunked_3d=expert_chunked_3d,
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
    cast_2d_to_bf16: bool = False,
    promote_dtypes: bool | None = None,
    promote_embeddings: bool | None = None,
) -> tuple[int, int, dict[str, int], list[tuple[TensorMemoryEntry, int, int]]]:
    w_total = 0
    s_total = 0
    bd: dict[str, int] = {}
    per_entry: list[tuple[TensorMemoryEntry, int, int]] = []
    for ent in spec.entries:
        dt_info = _effective_weight_dtype(
            ent, mode=mode, cast_2d_to_bf16=cast_2d_to_bf16,
            promote_dtypes=promote_dtypes, promote_embeddings=promote_embeddings,
        )
        wb = (math.prod(ent.shape) if ent.shape else 0) * dt_info[0]
        sb, bucket = _entry_opt_state_bytes(
            ent, optimizer=optimizer, mode=mode, emb_state_mode=emb_state_mode, min_numel=min_numel,
            w_itemsize=dt_info[0], eff_dtype=dt_info[1], expert_chunked_3d=expert_chunked_3d,
            muon_momentum_mode=muon_momentum_mode, muon_scale_dtype=muon_scale_dtype,
            use_normuon=use_normuon, normuon_dtype=normuon_dtype, dion_rank=dion_rank, dion_rank_fraction=dion_rank_fraction,
        )
        w_total += wb
        s_total += sb
        bd[bucket] = bd.get(bucket, 0) + sb
        bd["weights"] = bd.get("weights", 0) + wb
        per_entry.append((ent, wb, sb))
    return w_total, s_total, bd, per_entry

def _clamp_budget_bytes(budget_gb: float, total_memory_bytes: int | float) -> float:
    phys_gib = float(total_memory_bytes) / _GIB
    return min(float(budget_gb), phys_gib) if phys_gib > 0.0 else float(budget_gb)

def _probe_module_physical_vram_bytes(model_or_spec: Any) -> int | None:
    if not isinstance(model_or_spec, nn.Module):
        return None
    dev = next((t.device for t in (*model_or_spec.parameters(), *model_or_spec.buffers()) if t.device.type in ("cuda", "xpu")), None)
    if dev is None:
        return None
    props = getattr(torch.xpu if dev.type == "xpu" else torch.cuda, "get_device_properties", None)
    if not callable(props):
        return None
    try:
        tot = int(props(dev).total_memory)
        return tot if tot > 0 else None
    except Exception:
        return None

def _cap_budget_to_physical_vram(model_or_spec: Any, budget_gb: float | None) -> float | None:
    if budget_gb is None:
        return None
    phys_b = _probe_module_physical_vram_bytes(model_or_spec)
    return _clamp_budget_bytes(float(budget_gb), phys_b) if phys_b is not None else float(budget_gb)

def _sharded_bytes(n_bytes: int, dp_world_size: int) -> int:
    dp_w = max(1, int(dp_world_size))
    return int(n_bytes) if dp_w == 1 else _ceil_div(int(n_bytes), dp_w)


def _single_layer_param_bytes(per_entry: Sequence[tuple[TensorMemoryEntry, int, int]]) -> int:
    layer_b: dict[int, int] = {}
    for ent, wb, _sb in per_entry:
        if ent.layer_idx is not None:
            layer_b[ent.layer_idx] = layer_b.get(ent.layer_idx, 0) + int(wb)
    return max(layer_b.values(), default=0)


def _estimate_dynamic_bytes(
    spec: ModelMemorySpec,
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    *,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    step_in_backward: bool,
    grad_accum: int = 1,
    ac_mode: str | None = None,
    dp_world_size: int = 1,
    single_layer_param_bytes: int = 0,
) -> int:
    grad_b = max((wb for ent, wb, _ in per_entry if ent.requires_grad), default=0) if (step_in_backward and int(grad_accum) == 1) else sum(wb for ent, wb, _ in per_entry if ent.requires_grad)
    dp_w = max(1, int(dp_world_size))
    grad_s = _sharded_bytes(grad_b, dp_w)
    return estimate_dynamic_bytes_raw(
        spec.hidden_size, spec.num_layers, spec.vocab_size, grad_s,
        batch_size=batch_size, seq_len=seq_len, gradient_checkpointing=gradient_checkpointing,
        q_dim=spec.q_dim, kv_dim=spec.kv_dim, intermediate_size=spec.intermediate_size,
        ac_mode=ac_mode, dp_world_size=dp_w, single_layer_param_bytes=single_layer_param_bytes,
    )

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

def _layer_pager_footprint(
    spec: ModelMemorySpec,
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    persist_grads: bool,
) -> tuple[int, int, int]:
    n_l = max(1, spec.num_layers)
    stage_b, res_b, non_layer_b = [0] * n_l, [0] * n_l, 0
    for ent, wb, sb in per_entry:
        res_entry_b = ((2 * wb if ent.requires_grad else wb) + sb) if persist_grads else (wb + sb)
        if ent.layer_idx is not None and 0 <= ent.layer_idx < n_l:
            stage_b[ent.layer_idx] += wb + sb
            res_b[ent.layer_idx] += res_entry_b
        else:
            non_layer_b += res_entry_b
    return non_layer_b, max(stage_b, default=0), max(1, sum(res_b) // n_l)

def _try_layer_pager_tier(
    spec: ModelMemorySpec,
    per_entry: Sequence[tuple[TensorMemoryEntry, int, int]],
    usable_vram: int,
    dyn_lean: int,
    *,
    step_in_backward: bool = True,
    grad_accum: int = 1,
) -> tuple[str, dict[str, Any], int, str]:
    persist_grads = (int(grad_accum) > 1) or (not bool(step_in_backward))
    non_layer_b, max_stage_b, avg_lb = _layer_pager_footprint(spec, per_entry, persist_grads)
    base_lp = non_layer_b + dyn_lean + 2 * max_stage_b
    if spec.num_layers > 0 and base_lp <= usable_vram:
        res_cnt = min(spec.num_layers - 1, max(0, (usable_vram - base_lp) // avg_lb))
        return "layer_pager", {"resident_layer_count": int(res_cnt), "gradient_checkpointing": True, "step_in_backward": (not persist_grads), "activation_offload": True}, 0, f"fits_layer_pager(resident_layers={res_cnt})"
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
    grad_accum: int = 1,
    extra_dyn_bytes: int = 0,
) -> tuple[str, dict[str, Any], int, str]:
    if usable_vram is None:
        return "resident", {}, 0, "unbounded_vram"
    extra_b = max(0, int(extra_dyn_bytes))
    dyn_res = _estimate_dynamic_bytes(spec, per_entry, batch_size=batch_size, seq_len=seq_len, gradient_checkpointing=gradient_checkpointing, step_in_backward=step_in_backward, grad_accum=grad_accum) + extra_b
    if compute_memory_bounds(static_w + static_s, dyn_res).safe_reserved_upper_bound_bytes <= usable_vram:
        return "resident", {}, 0, "fits_resident"
    if spec.vocab_size >= 32768 and compute_memory_bounds(static_w + static_s_rowv, dyn_res).safe_reserved_upper_bound_bytes <= usable_vram:
        return "resident_emb_rowv", {"emb_state_mode": "row_v_int8_m"}, 0, "fits_with_emb_rowv"
    dyn_lean = _estimate_dynamic_bytes(spec, per_entry, batch_size=batch_size, seq_len=seq_len, gradient_checkpointing=True, step_in_backward=True, grad_accum=1) + extra_b
    ok_moe, k_hot, host_moe = _solve_moe_hot_slots(per_entry, usable_vram, usable_host, dyn_lean)
    if ok_moe:
        return "moe_expert_pager", {"hot_expert_slots_per_layer": k_hot, "gradient_checkpointing": True, "step_in_backward": True}, 0, f"fits_moe_expert_pager(k_hot={k_hot},host_moe={host_moe})"
    if usable_host is not None and (static_w + static_s) > usable_host:
        return "infeasible", {}, max(1, (static_w + static_s + dyn_lean) - usable_vram), "OOM_HOST_OR_VRAM_FAIL_CLOSED"
    return _try_layer_pager_tier(spec, per_entry, usable_vram, dyn_lean, step_in_backward=step_in_backward, grad_accum=grad_accum)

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
    bd: dict[str, int] | None = None,
) -> int:
    if optimizer != "muon":
        return 0
    mats = [
        2 * math.prod(ent.shape)
        for ent, _wb, _sb in per_entry
        if ent.requires_grad and ent.role == "trunk_2d" and not _is_matrix_opt_excluded(ent)
    ]
    tot = sum(mats)
    b_nom = int(min(tot, max(0, int(max_ortho_bucket_bytes))))
    if bd is not None:
        bd["muon_ortho_transient"] = b_nom
    eff_ortho_b = int(min(tot, max(max(mats, default=0), b_nom)))
    return int(MUON_ORTHO_PEAK_MULTIPLIER * eff_ortho_b)

def _resolve_plan_ortho_bucket(
    spec: ModelMemorySpec,
    pe: Sequence[tuple[TensorMemoryEntry, int, int]],
    sw: int,
    ss: int,
    cfg: dict[str, Any],
) -> int:
    req: Any = cfg["ortho_bucket_req"]
    free_b = cfg.get("free_vram_b")
    if cfg["lkw"]["optimizer"] != "muon" or not (isinstance(req, str) and req.strip().lower() == "auto"):
        return resolve_max_ortho_bucket_bytes(req, total_vram_bytes=cfg["total_vram_b"], free_vram_bytes=free_b)
    # Deduct the full 128 MiB baseline conservative safe_reserved_upper_bound_bytes
    # while preserving MUON_ORTHO_PEAK_MULTIPLIER (4.25x).
    base_ns5 = _estimate_muon_ortho_transient_bytes(
        pe, optimizer="muon", max_ortho_bucket_bytes=DEFAULT_MUON_ORTHO_BUCKET_BYTES, bd=None,
    )
    base_dyn = _estimate_dynamic_bytes(spec, pe, **cfg["dyn"]) + base_ns5
    base_safe_b = compute_memory_bounds(sw + ss, base_dyn).safe_reserved_upper_bound_bytes
    return resolve_max_ortho_bucket_bytes(
        "auto", total_vram_bytes=cfg["total_vram_b"], free_vram_bytes=free_b, static_estimate_bytes=base_safe_b,
    )


def _solve_plan_ac_decision(
    spec: ModelMemorySpec, pe: Sequence[tuple[TensorMemoryEntry, int, int]],
    sw_s: int, ss_s: int, ns5_b: int, cfg: dict[str, Any],
) -> AutoACOffDecision:
    dyn_cfg = cfg["dyn"]
    def _dyn_for(policy: str) -> int:
        return _estimate_dynamic_bytes(
            spec, pe, batch_size=dyn_cfg["batch_size"], seq_len=dyn_cfg["seq_len"],
            gradient_checkpointing=(policy != "full_ac_off"),
            step_in_backward=dyn_cfg["step_in_backward"], grad_accum=dyn_cfg["grad_accum"],
            ac_mode=policy, dp_world_size=dyn_cfg["dp_world_size"],
            single_layer_param_bytes=dyn_cfg["single_layer_param_bytes"],
        ) + ns5_b
    return solve_auto_ac_off_ladder(
        sw_s + ss_s, total_vram_bytes=cfg["total_vram_b"],
        usable_vram_bytes=cfg["vram"], dyn_by_policy_fn=_dyn_for,
    )


def _finalize_plan_obj(
    spec: ModelMemorySpec, cfg: dict[str, Any], sharded: tuple[int, int, int],
    bd: dict[str, int], dyn_b: int, ac_dec: AutoACOffDecision, tier_t: tuple[str, dict[str, Any], int, str],
) -> MemoryPlan:
    sw_s, ss_s = sharded[0], sharded[1]
    bounds = compute_memory_bounds(sw_s + ss_s, dyn_b)
    rec_kw = dict(tier_t[1])
    if cfg["auto_ac_off"]:
        rec_kw.update({"ac_policy": ac_dec.policy, "gradient_checkpointing": ac_dec.gradient_checkpointing, "selective_ac_fraction": ac_dec.selective_ac_fraction, "activation_offload": ac_dec.activation_offload})
    ac_pol = ac_dec.policy if cfg["auto_ac_off"] else ("full_ac" if cfg["dyn"]["gradient_checkpointing"] else "full_ac_off")
    return MemoryPlan(
        label=spec.label, optimizer=cfg["lkw"]["optimizer"], mode=cfg["lkw"]["mode"], emb_state_mode=cfg["emb"],
        static_weight_bytes=int(sw_s), static_optimizer_state_bytes=int(ss_s),
        static_persistent_bytes=int(sw_s + ss_s), estimated_dynamic_peak_bytes=int(dyn_b),
        estimated_total_peak_bytes=int(sw_s + ss_s + dyn_b), usable_vram_bytes=cfg["vram"],
        usable_host_bytes=cfg["host"], recommended_tier=tier_t[0], recommended_kwargs=rec_kw,
        shortfall_bytes=int(tier_t[2]), reason=tier_t[3], breakdown=bd, transient_q_cache_bytes=0,
        theoretical_alloc_gib=bounds.theoretical_alloc_gib, safe_reserved_upper_bound_gib=bounds.safe_reserved_upper_bound_gib,
        dp_world_size=int(cfg["dp_world_size"]), ac_policy=ac_pol,
        ac_off_headroom_bytes=int(ac_dec.ac_off_headroom_bytes), ac_off_headroom_fraction=float(ac_dec.ac_off_headroom_fraction),
    )


def _assemble_plan(spec: ModelMemorySpec, cfg: dict[str, Any]) -> MemoryPlan:
    sw, ss, bd, pe = _compute_static_ledger(spec, emb_state_mode=cfg["emb"], **cfg["lkw"])
    sh = (_sharded_bytes(sw, cfg["dp_world_size"]), _sharded_bytes(ss, cfg["dp_world_size"]), _sharded_bytes(_compute_static_ledger(spec, emb_state_mode="row_v_int8_m", **cfg["lkw"])[1], cfg["dp_world_size"]))
    cfg["dyn"]["single_layer_param_bytes"] = _single_layer_param_bytes(pe) if int(cfg["dp_world_size"]) > 1 else 0
    ns5_b = _estimate_muon_ortho_transient_bytes(pe, optimizer=cfg["lkw"]["optimizer"], max_ortho_bucket_bytes=_resolve_plan_ortho_bucket(spec, pe, sh[0], sh[1], cfg), bd=bd)
    ac_dec = _solve_plan_ac_decision(spec, pe, sh[0], sh[1], ns5_b, cfg)
    eff_dyn_cfg = {**cfg["dyn"], "gradient_checkpointing": ac_dec.gradient_checkpointing} if cfg["auto_ac_off"] else cfg["dyn"]
    dyn_b = ac_dec.estimated_dynamic_bytes if (cfg["auto_ac_off"] and ac_dec.policy != "layer_pager") else (_estimate_dynamic_bytes(spec, pe, **eff_dyn_cfg) + ns5_b)
    return _finalize_plan_obj(spec, cfg, sh, bd, dyn_b, ac_dec, _select_tier(
        spec, pe, static_w=sh[0], static_s=sh[1], static_s_rowv=sh[2],
        usable_vram=cfg["vram"], usable_host=cfg["host"], extra_dyn_bytes=ns5_b,
        batch_size=eff_dyn_cfg["batch_size"], seq_len=eff_dyn_cfg["seq_len"],
        gradient_checkpointing=eff_dyn_cfg["gradient_checkpointing"],
        step_in_backward=eff_dyn_cfg["step_in_backward"], grad_accum=eff_dyn_cfg["grad_accum"],
    ))

def plan_memory(
    model_or_spec: nn.Module | ModelMemorySpec | Mapping[str, Any] | Any,
    *,
    optimizer: str = "zipsr_adamw", mode: str = "bf16_sr_noeco", emb_state_mode: str = "4bit",
    vram_budget_gb: float | None = None, host_ram_budget_gb: float | None = None,
    vram_reserve_fraction: float = DEFAULT_VRAM_RESERVE_FRACTION,
    batch_size: int = 1, seq_len: int = 512, gradient_checkpointing: bool = False,
    step_in_backward: bool = False, grad_accum: int = 1, min_numel: int = ADAMW4BIT_MIN_NUMEL,
    expert_chunked_3d: bool = False, muon_momentum_mode: str = "fp32", muon_scale_dtype: str = "e8m0",
    use_normuon: bool = False, normuon_dtype: str = "float32", dion_rank: int | None = None,
    dion_rank_fraction: float = 0.125, max_ortho_bucket_bytes: int | Literal["auto"] = "auto",
    free_vram_bytes: int | float | None = None,
    profile: str = "default", check_host_ram: bool = False, promote_embeddings: bool | None = None,
    cast_2d_to_bf16: bool = False, promote_dtypes: bool | None = None,
    dp_world_size: int = 1, auto_ac_off: bool = False,
) -> MemoryPlan:
    """Compute exact 0-byte persistent static memory ledger and deterministic execution tier."""
    dp_w = int(dp_world_size)
    if dp_w < 1:
        raise ValueError(f"dp_world_size must be >= 1, got {dp_world_size}.")
    if auto_ac_off and float(vram_reserve_fraction) < MIN_SAFETY_HEADROOM_FRACTION:
        raise ValueError(f"auto_ac_off requires vram_reserve_fraction >= {MIN_SAFETY_HEADROOM_FRACTION}, got {vram_reserve_fraction}.")
    eff_emb, _ = normalize_emb_state_mode(emb_state_mode)
    spec = _normalize_spec(model_or_spec, profile=profile, promote_embeddings=promote_embeddings)
    lkw: dict[str, Any] = {
        "optimizer": _norm_opt_name(optimizer), "mode": mode, "min_numel": int(min_numel),
        "expert_chunked_3d": bool(expert_chunked_3d), "muon_momentum_mode": muon_momentum_mode,
        "muon_scale_dtype": muon_scale_dtype, "use_normuon": bool(use_normuon), "normuon_dtype": normuon_dtype,
        "dion_rank": dion_rank, "dion_rank_fraction": float(dion_rank_fraction),
        "cast_2d_to_bf16": bool(cast_2d_to_bf16), "promote_dtypes": promote_dtypes, "promote_embeddings": promote_embeddings,
    }
    eff_budget_gb = _cap_budget_to_physical_vram(model_or_spec, vram_budget_gb)
    eff_vram_b = _probe_module_physical_vram_bytes(model_or_spec) if eff_budget_gb is None else int(eff_budget_gb * _GIB)
    u_vram = None if eff_budget_gb is None else max(0, int(eff_budget_gb * _GIB * (1.0 - float(vram_reserve_fraction))))
    dyn_cfg = {"batch_size": batch_size, "seq_len": seq_len, "gradient_checkpointing": gradient_checkpointing, "step_in_backward": step_in_backward, "grad_accum": max(1, int(grad_accum)), "dp_world_size": dp_w, "single_layer_param_bytes": 0}
    return _assemble_plan(spec, {"emb": eff_emb, "lkw": lkw, "vram": u_vram, "total_vram_b": eff_vram_b, "free_vram_b": free_vram_bytes, "host": _resolve_host_limit(host_ram_budget_gb, check_host_ram), "dyn": dyn_cfg, "ortho_bucket_req": max_ortho_bucket_bytes, "dp_world_size": dp_w, "auto_ac_off": bool(auto_ac_off)})

__all__ = ["MUON_ORTHO_PEAK_MULTIPLIER", "MemoryPlan", "ModelMemorySpec", "TensorMemoryEntry", "plan_memory", "spec_from_hf_config", "spec_from_module"]
