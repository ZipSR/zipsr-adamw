# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Opt-in Dion D2 BF16 zero-copy subspace ASM helper (strictly 4 state keys, +0 B state)."""

from __future__ import annotations

import math
from typing import Any

import torch

from .dion_ops import (
    DION_EXACT_STATE_KEYS,
    _step_factors_and_q,
    _update_residual_chunked,
    compute_dion_trunk_bytes_per_param,
    resolve_dion_rank,
    validate_dion_block_offset,
    validate_gamma_perp,
)
from .muon_int8_triton import MUON_INT8_BLOCK_SIZE, launch_muon_bf16_sr_writeback

_MIN_NORM: float = 1e-8


def _check_pos_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real float (non-bool), got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {val!r}.")
    return fval


def validate_dion_asm_config(
    *,
    theta_sub: Any,
    lr_peak: Any,
    decay_power: float = 0.0,
    t_pivot: int = 1,
) -> dict[str, float | int]:
    """Validate opt-in Dion D2 subspace ASM parameters with strict fail-closed guards."""
    th = _check_pos_finite(theta_sub, "theta_sub")
    if th >= 1.0:
        raise ValueError(f"theta_sub must satisfy 0.0 < theta_sub < 1.0, got {th!r}.")
    lp = _check_pos_finite(lr_peak, "lr_peak")
    if isinstance(decay_power, bool) or not isinstance(decay_power, (int, float)):
        raise ValueError(f"decay_power must be a real float in [0, 1], got {decay_power!r}.")
    dp = float(decay_power)
    if not math.isfinite(dp) or dp < 0.0 or dp > 1.0:
        raise ValueError(f"decay_power must lie in [0, 1], got {dp!r}.")
    if isinstance(t_pivot, bool) or not isinstance(t_pivot, int) or t_pivot < 1:
        raise ValueError(f"t_pivot must be an int >= 1, got {t_pivot!r}.")
    return {"theta_sub": th, "lr_peak": lp, "decay_power": dp, "t_pivot": int(t_pivot)}


def compute_dion_d2_subspace_norms_bf16(
    p_loc: torch.Tensor,
    p_cur: torch.Tensor,
    r_cur: torch.Tensor,
    q_cur: torch.Tensor,
    *,
    is_tall: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(||P^T W||_F, ||Q||_F)` in native BF16 without full `w_f32` copies or `.item()`."""
    w_bf16 = p_loc.detach() if p_loc.dtype == torch.bfloat16 else p_loc.detach().to(torch.bfloat16)
    if is_tall:
        proj = p_cur.detach().to(torch.bfloat16).t() @ w_bf16
    else:
        proj = w_bf16 @ r_cur.detach().to(torch.bfloat16)
    sub_norm = torch.sqrt(torch.clamp(proj.to(torch.float32).square().sum(), min=0.0))
    u_norm = torch.sqrt(torch.clamp(q_cur.detach().to(torch.float32).square().sum(), min=0.0))
    return sub_norm, u_norm


def compute_dion_d2_eff_lr_vec_device(
    sub_norms: torch.Tensor,
    u_norms: torch.Tensor,
    lrs: list[float] | torch.Tensor,
    *,
    theta_sub: float,
    lr_peak: float,
    step_num: int = 1,
    decay_power: float = 0.0,
    t_pivot: int = 1,
    shape_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized device-side Dion D2 `eff_lr` computation (zero per-layer `.item()` syncs)."""
    dev = sub_norms.device
    lr_vec = lrs.to(device=dev, dtype=torch.float32) if isinstance(lrs, torch.Tensor) else torch.tensor([float(x) for x in lrs], dtype=torch.float32, device=dev)
    fallback_lr = lr_vec if shape_scales is None else (lr_vec * shape_scales.to(device=dev, dtype=torch.float32))
    decay_mult = max(1.0, float(step_num) / float(t_pivot)) ** (-float(decay_power)) if decay_power > 0.0 else 1.0
    theta_vec = float(theta_sub) * decay_mult * torch.where(lr_vec == 0.0, torch.zeros_like(lr_vec), lr_vec / float(lr_peak))
    sub_f, u_f = sub_norms.to(torch.float32), u_norms.to(torch.float32)
    safe_u = torch.clamp(u_f, min=_MIN_NORM)
    return torch.where(
        (~torch.isfinite(u_f)) | (u_f <= _MIN_NORM),
        torch.zeros_like(lr_vec),
        torch.where((~torch.isfinite(sub_f)) | (sub_f <= _MIN_NORM), fallback_lr, theta_vec * (sub_f / safe_u)),
    )


def _prepare_dion_d2_item(
    item: dict[str, Any],
    *,
    step_num: int,
    gamma_perp: float,
    colnorm_eps: float,
    use_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    validate_gamma_perp(gamma_perp)
    p_loc = item["p_loc"]
    state = item["state"]
    if tuple(sorted(state.keys())) != DION_EXACT_STATE_KEYS:
        raise ValueError(f"Dion D2 requires strictly 4 state keys {list(DION_EXACT_STATE_KEYS)}.")
    validate_dion_block_offset(p_loc, int(item.get("global_elem_offset", 0)), block_size=MUON_INT8_BLOCK_SIZE)
    g_f32 = item["g_loc"].detach().to(dtype=torch.float32)
    p_cur, r_cur, q_cur, is_tall = _step_factors_and_q(
        g_f32, state, rank=int(item["rank"]), step_num=step_num,
        seed=int(item["seed"]), momentum=float(item["momentum"]), colnorm_eps=colnorm_eps,
    )
    _update_residual_chunked(
        g_f32, state, p_cur, r_cur, mu=float(item["momentum"]),
        is_first=(int(step_num) == 1), use_triton=use_triton,
    )
    sub_n, u_n = compute_dion_d2_subspace_norms_bf16(p_loc, p_cur, r_cur, q_cur, is_tall=is_tall)
    return p_cur, r_cur, q_cur, sub_n, u_n, is_tall


def step_dion_d2_subspace_batch(
    items: list[dict[str, Any]],
    *,
    theta_sub: float,
    lr_peak: float,
    step_num: int,
    philox_rounds: int,
    colnorm_eps: float,
    gamma_perp: float = 1.0,
    use_triton: bool = True,
    decay_power: float = 0.0,
    t_pivot: int = 1,
) -> torch.Tensor:
    """Run opt-in Dion D2 BF16 subspace ASM batch with zero `.item()` syncs and +0 B state."""
    validate_gamma_perp(gamma_perp)
    cfg = validate_dion_asm_config(theta_sub=theta_sub, lr_peak=lr_peak, decay_power=decay_power, t_pivot=t_pivot)
    if not items:
        return torch.empty((0,), dtype=torch.float32)
    staged = [
        _prepare_dion_d2_item(it, step_num=step_num, gamma_perp=gamma_perp, colnorm_eps=colnorm_eps, use_triton=use_triton)
        for it in items
    ]
    eff_vec = compute_dion_d2_eff_lr_vec_device(
        torch.stack([s[3] for s in staged]),
        torch.stack([s[4] for s in staged]),
        [float(it["lr"]) for it in items],
        theta_sub=float(cfg["theta_sub"]),
        lr_peak=float(cfg["lr_peak"]),
        step_num=int(step_num),
        decay_power=float(cfg["decay_power"]),
        t_pivot=int(cfg["t_pivot"]),
        shape_scales=torch.tensor(
            [math.sqrt(float(it["p_loc"].shape[0]) / float(it["p_loc"].shape[1])) for it in items],
            dtype=torch.float32,
            device=staged[0][3].device,
        ),
    )
    for idx, (it, stg) in enumerate(zip(items, staged, strict=True)):
        upd = (stg[0] @ stg[2].t()) if stg[5] else (stg[2] @ stg[1].t())
        launch_muon_bf16_sr_writeback(
            it["p_loc"], upd.to(dtype=it["p_loc"].dtype).contiguous(),
            lr=float(it["lr"]), eff_lr=0.0, weight_decay=float(it["weight_decay"]),
            base_seed=int(it["seed"]), step_counter=int(step_num),
            philox_rounds=int(philox_rounds), use_triton=use_triton,
            w_sq_sum_slot=idx, eff_lr_buf=eff_vec,
        )
        it["state"]["P_prev"].copy_(stg[0].to(dtype=torch.bfloat16))
        it["state"]["R_prev"].copy_(stg[1].to(dtype=torch.bfloat16))
    return eff_vec


def verify_bessel_inequality(
    p_loc: torch.Tensor,
    p_cur: torch.Tensor,
    r_cur: torch.Tensor,
    *,
    is_tall: bool,
    tol: float = 1e-2,
) -> tuple[float, float, bool]:
    """Check `||P^T W||_F <= ||W||_F` (or `||W R||_F <= ||W||_F`) within BF16 rounding tol."""
    sub_n, _ = compute_dion_d2_subspace_norms_bf16(p_loc, p_cur, r_cur, p_cur, is_tall=is_tall)
    w_norm = float(torch.linalg.vector_norm(p_loc.detach().to(torch.float32)).item())
    s_val = float(sub_n.item())
    return s_val, w_norm, s_val <= w_norm * (1.0 + float(tol))


def _validate_dion_shape_and_ratio(
    shape: tuple[int, int],
    rank_ratio: float,
) -> tuple[int, int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError(f"shape must be a 2-tuple (rows, cols), got {shape!r}.")
    rows_raw, cols_raw = shape[0], shape[1]
    if (
        isinstance(rows_raw, bool)
        or isinstance(cols_raw, bool)
        or not isinstance(rows_raw, int)
        or not isinstance(cols_raw, int)
    ):
        raise ValueError(f"shape dimensions must be non-bool ints, got {shape!r}.")
    rows, cols = int(rows_raw), int(cols_raw)
    if rows < 1 or cols < 1:
        raise ValueError(f"shape dimensions must be >= 1, got {(rows, cols)!r}.")
    rank = resolve_dion_rank(rows, cols, rank=None, rank_fraction=rank_ratio)
    return rows, cols, rank


def estimate_dion_bytes_per_param(
    shape: tuple[int, int],
    rank_ratio: float = 0.125,
    *,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> float:
    """Return closed-form total bytes per parameter (BF16 weight + low-rank factors + INT8 UE8M0 residual)."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be a positive non-bool int, got {block_size!r}.")
    rows, cols, rank = _validate_dion_shape_and_ratio(shape, rank_ratio)
    ledger = compute_dion_trunk_bytes_per_param(rows, cols, rank, block_size=block_size)
    return float(ledger["total_bytes_per_param"])


def estimate_dion_comm_ratio(
    shape: tuple[int, int],
    rank_ratio: float = 0.125,
    *,
    include_gram: bool = False,
    factor_bytes: int = 4,
    weight_bytes: int = 2,
) -> float:
    """Return conservative low-rank factor sync bytes divided by full-matrix weight AllGather bytes."""
    if isinstance(factor_bytes, bool) or not isinstance(factor_bytes, int) or factor_bytes < 1:
        raise ValueError(f"factor_bytes must be a positive non-bool int, got {factor_bytes!r}.")
    if isinstance(weight_bytes, bool) or not isinstance(weight_bytes, int) or weight_bytes < 1:
        raise ValueError(f"weight_bytes must be a positive non-bool int, got {weight_bytes!r}.")
    rows, cols, rank = _validate_dion_shape_and_ratio(shape, rank_ratio)
    sync_bytes = int(factor_bytes) * (rows + cols) * rank
    if include_gram:
        sync_bytes += int(factor_bytes) * rank * rank
    ag_bytes = int(weight_bytes) * rows * cols
    return float(sync_bytes) / float(ag_bytes)


__all__ = [
    "compute_dion_d2_eff_lr_vec_device",
    "compute_dion_d2_subspace_norms_bf16",
    "estimate_dion_bytes_per_param",
    "estimate_dion_comm_ratio",
    "step_dion_d2_subspace_batch",
    "validate_dion_asm_config",
    "verify_bessel_inequality",
]
