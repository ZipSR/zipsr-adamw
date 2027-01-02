# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Grouped-3D MoE state allocation, geometry, and per-expert writeback/quant helpers."""

from __future__ import annotations
import math
from typing import Any
import torch
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    FP32_MAX,
    GUARDED_ABSMAX_EPS,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    bf16_half_ulp_f32,
    dequantize_table_block128,
    dyn4_sr_prob_and_quant_nodiv,
    fp32_to_bf16_sr_u16,
    pack_kahan_i8_rtn,
    pack_uint4,
    philox4x32,
    quantize_m_rtn_codes,
    quantize_m_sr_codes,
)
from .primitives import to_signed_i64, unwrap_local

_EXPERT_SEED_MIX_U64: int = 0x9E3779B97F4A7C15


def _sc():
    from . import step_cpu as _s

    return _s


def view_moe_experts_2d(tensor: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Strict zero-copy view of a 3D `[E, O, I]` or 4D `[E, 2, F, D]` MoE tensor as `[E, expert_numel]`."""
    if tensor.ndim < 3:
        raise ValueError(
            f"Grouped MoE tensor must have ndim >= 3 (e.g. [E, O, I] or [E, 2, F, D]), got {tuple(tensor.shape)}"
        )
    num_experts = int(tensor.shape[0])
    expert_numel = int(tensor.numel() // max(1, num_experts))
    try:
        v = tensor.view(num_experts, expert_numel)
    except RuntimeError as exc:
        raise ValueError(
            f"MoE parameter with shape={tuple(tensor.shape)} and stride={tuple(tensor.stride())} "
            "is not viewable as a zero-copy 2D [E, expert_numel] tensor; make parameter contiguous "
            "before constructing ZipSRAdamW."
        ) from exc
    return v, num_experts, expert_numel


def moe_expert_state_geometry(shape: tuple[int, ...] | torch.Size) -> tuple[int, int, int]:
    """Return `(num_experts, expert_numel, blocks_per_expert)` for a 3D/4D MoE weight shape."""
    if len(shape) < 3:
        raise ValueError(f"Expected ndim >= 3 MoE shape, got {tuple(shape)}")
    num_experts = int(shape[0])
    expert_numel = 1
    for dim in shape[1:]:
        expert_numel *= int(dim)
    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    return num_experts, expert_numel, blocks_per_expert


def derive_expert_seed(base_seed_u64: int, expert_id: int) -> int:
    """Deterministic per-expert 64-bit Philox key matching the Triton kernel bit-for-bit."""
    mask = 0xFFFFFFFFFFFFFFFF
    return ((int(base_seed_u64) & mask) ^ ((int(expert_id) * _EXPERT_SEED_MIX_U64) & mask)) & mask


def detect_active_expert_mask(grad: torch.Tensor) -> torch.Tensor:
    """Zero-host-sync per-expert active mask `[E]` (`uint8`), catching non-zero, Inf, and NaN grads."""
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, _e, _ne = view_moe_experts_2d(g_src)
    if g_2d.shape[1] == 0:
        return torch.zeros(g_2d.shape[0], dtype=torch.uint8, device=grad.device)
    return ((g_2d != 0).any(dim=1) | torch.isnan(g_2d).any(dim=1)).to(dtype=torch.uint8)


def init_moe3d_expert_state(
    param: torch.Tensor,
    *,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Allocate per-expert block-128 isolated 4-bit state tensors for a 3D/4D MoE parameter."""
    num_experts, expert_numel, blocks_per_expert = moe_expert_state_geometry(param.shape)
    dev = param.device if device is None else device
    st: dict[str, Any] = {
        "m_q": torch.full(
            (num_experts, blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
            0x77,
            dtype=torch.uint8,
            device=dev,
        ),
        "m_scale": torch.full(
            (num_experts, blocks_per_expert), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev
        ),
        "v_q": torch.zeros(
            (num_experts, blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
            dtype=torch.uint8,
            device=dev,
        ),
        "v_scale": torch.full(
            (num_experts, blocks_per_expert), GUARDED_ABSMAX_EPS, dtype=torch.float32, device=dev
        ),
        "expert_steps": torch.zeros(num_experts, dtype=torch.int64, device=dev),
        "expert_log_decay_acc": torch.zeros(num_experts, dtype=torch.float32, device=dev),
        "log_decay_acc": torch.zeros((), dtype=torch.float32, device=dev),
        "step": 0,
    }
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and param.dtype == torch.bfloat16:
        st["kahan_i8"] = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
    return st


def _deq_expert_mv(
    m_q: torch.Tensor,
    m_sc: torch.Tensor,
    v_q: torch.Tensor,
    v_sc: torch.Tensor,
    nf4_tbl: torch.Tensor,
    dyn4_tbl: torch.Tensor,
    padded_numel: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bs = ADAMW4BIT_BLOCK_SIZE
    return (
        dequantize_table_block128(m_q.reshape(-1), m_sc, nf4_tbl, padded_numel, block_size=bs),
        dequantize_table_block128(v_q.reshape(-1), v_sc, dyn4_tbl, padded_numel, block_size=bs),
    )


def _moe3d_kahan_wb(
    w_raw: torch.Tensor,
    w_pad: torch.Tensor,
    upd: torch.Tensor,
    m_new: torch.Tensor,
    kahan_row: torch.Tensor | None,
    *,
    expert_numel: int,
    pad_len: int,
    out_dtype: torch.dtype,
    lr_f: Any,
    decay_f: Any,
    weight_decay: float,
    nz_lr_t: torch.Tensor | None,
    catchup_f: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    assert kahan_row is not None
    is_cap = isinstance(lr_f, torch.Tensor)
    if not is_cap and float(lr_f) == 0.0 and weight_decay == 0.0:
        return w_raw.to(dtype=out_dtype).clone(), m_new, None
    w_eff = w_pad + (torch.nn.functional.pad(kahan_row.to(dtype=torch.float32), (0, pad_len)) * (1.0 / 127.0)) * bf16_half_ulp_f32(w_pad)
    wd_e = (w_eff * catchup_f) * decay_f
    w_id = torch.where(nz_lr_t, wd_e - lr_f * upd, wd_e) if (is_cap and nz_lr_t is not None) else ((wd_e - lr_f * upd) if float(lr_f) != 0.0 else wd_e)
    w_bf = w_id.to(dtype=torch.bfloat16)
    kn = pack_kahan_i8_rtn(w_id - w_bf.to(dtype=torch.float32), bf16_half_ulp_f32(w_bf.to(dtype=torch.float32)))[:expert_numel]
    wo = torch.where((lr_f == 0.0) & (decay_f == 1.0) & (catchup_f == 1.0), w_raw.to(dtype=out_dtype), w_bf[:expert_numel].to(dtype=out_dtype)) if is_cap else w_bf[:expert_numel].to(dtype=out_dtype)
    return wo, m_new, kn


def _moe3d_kahan_or_eco_wb(
    w_raw: torch.Tensor, w_pad: torch.Tensor, upd: torch.Tensor, m_new: torch.Tensor,
    g_pad: torch.Tensor, den: torch.Tensor, kahan_row: torch.Tensor | None,
    valid_1d: torch.Tensor, *, expert_numel: int, pad_len: int, out_dtype: torch.dtype,
    lr_f: Any, decay_f: Any, bc1: Any, weight_decay: float, eco_ef_gain: float,
    eco_ef_cap: float, weight_mode: int, nz_lr_t: torch.Tensor | None, catchup_f: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
        return _moe3d_kahan_wb(
            w_raw, w_pad, upd, m_new, kahan_row, expert_numel=expert_numel, pad_len=pad_len,
            out_dtype=out_dtype, lr_f=lr_f, decay_f=decay_f, weight_decay=weight_decay,
            nz_lr_t=nz_lr_t, catchup_f=catchup_f,
        )
    is_cap = isinstance(lr_f, torch.Tensor)
    w_dec = (w_pad * catchup_f) * decay_f
    w_id = torch.where(nz_lr_t, w_dec - lr_f * upd, w_dec) if (is_cap and nz_lr_t is not None) else ((w_dec - lr_f * upd) if float(lr_f) != 0.0 else w_dec)
    w_bf = w_id.to(dtype=torch.bfloat16)
    wo = w_bf[:expert_numel].to(dtype=out_dtype)
    if not is_cap and float(lr_f) == 0.0:
        return wo, m_new, None
    inv_lr = (1.0 / torch.clamp(lr_f, min=1e-8)) if is_cap else (1.0 / max(float(lr_f), 1e-8))
    fb = eco_ef_gain * (w_bf.to(dtype=torch.float32) - w_id) * den * bc1 * inv_lr
    fb = torch.where(nz_lr_t, fb, torch.zeros_like(fb)) if (is_cap and nz_lr_t is not None) else fb
    cap = torch.maximum(m_new.abs(), g_pad.abs()) * eco_ef_cap
    return wo, (m_new + torch.clamp(fb, min=-cap, max=cap)) * valid_1d, None


def moe3d_writeback_expert(
    w_raw: torch.Tensor, w_pad: torch.Tensor, upd: torch.Tensor, m_new: torch.Tensor,
    g_pad: torch.Tensor, den: torch.Tensor, kahan_row: torch.Tensor | None,
    valid_1d: torch.Tensor, r0: torch.Tensor, *, expert_numel: int, pad_len: int,
    out_dtype: torch.dtype, lr_f: Any, decay_f: Any, bc1: Any, weight_decay: float,
    eco_ef_gain: float, eco_ef_cap: float, weight_mode: int,
    nz_lr_t: torch.Tensor | None, catchup_f: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute per-expert MoE weight writeback and optional Kahan residual update."""
    is_cap = isinstance(lr_f, torch.Tensor)
    if weight_mode in (WEIGHT_MODE_FP32_MASTER, WEIGHT_MODE_BF16_SR_NOECO):
        w_dec = (w_pad * catchup_f) * decay_f
        w_id = torch.where(nz_lr_t, w_dec - lr_f * upd, w_dec) if (is_cap and nz_lr_t is not None) else ((w_dec - lr_f * upd) if float(lr_f) != 0.0 else w_dec)
        if weight_mode == WEIGHT_MODE_FP32_MASTER:
            return w_id[:expert_numel].to(dtype=out_dtype), m_new, None
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
        return fp32_to_bf16_sr_u16(w_id, r16)[:expert_numel].to(dtype=out_dtype), m_new, None
    return _moe3d_kahan_or_eco_wb(
        w_raw, w_pad, upd, m_new, g_pad, den, kahan_row, valid_1d,
        expert_numel=expert_numel, pad_len=pad_len, out_dtype=out_dtype,
        lr_f=lr_f, decay_f=decay_f, bc1=bc1, weight_decay=weight_decay,
        eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, weight_mode=weight_mode,
        nz_lr_t=nz_lr_t, catchup_f=catchup_f,
    )


def moe3d_quantize_mv(
    m_store: torch.Tensor, v_new: torch.Tensor, sqrt_v_bc2: torch.Tensor, inv_den: torch.Tensor,
    valid_1d: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor, r3: torch.Tensor, *,
    blocks_per_expert: int, inv_sqrt_bc2: Any, eps: float, m_stochastic: bool, m_codebook: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and nibble-pack one expert's `(m, v)` tensors with padding masked cleanly."""
    m_2d = m_store.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
    v_2d = v_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
    m_sc = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    v_sc = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    ss_bc2 = (torch.sqrt(v_sc) * inv_sqrt_bc2).view(blocks_per_expert, 1)
    if m_stochastic:
        um = torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1).reshape(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE).to(dtype=torch.float32) * 1.52587890625e-05
        q_m = quantize_m_sr_codes(m_2d, (1.0 / m_sc).view(blocks_per_expert, 1), um, m_codebook)
    else:
        q_m = quantize_m_rtn_codes(m_2d, (1.0 / m_sc).view(blocks_per_expert, 1), m_codebook)
    uv = torch.stack(((r1 >> 8) & 0xFFFFFF, (r2 >> 8) & 0xFFFFFF), dim=1).reshape(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE).to(dtype=torch.float32) * 5.960464477539063e-08
    q_v, _ = dyn4_sr_prob_and_quant_nodiv(
        v_2d, sqrt_v_bc2.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE), inv_den.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE),
        (1.0 / v_sc).view(blocks_per_expert, 1), ss_bc2, 1.0 / torch.clamp(ss_bc2, min=1e-30), eps, uv, v_sc=v_sc.view(blocks_per_expert, 1),
    )
    if str(m_codebook) == "dyn_signed":
        q_v = torch.where((q_m != 7) & (q_v == 0) & (v_2d > 0.0), torch.ones_like(q_v), q_v)
    return (
        pack_uint4(torch.where(valid_1d > 0, q_m.reshape(-1), torch.full_like(valid_1d, 7, dtype=torch.uint8))).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
        pack_uint4(torch.where(valid_1d > 0, q_v.reshape(-1), torch.zeros_like(valid_1d, dtype=torch.uint8))).view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE // 2),
        m_sc, v_sc,
    )


def _build_bf16sr_rand(
    items: list[dict[str, Any]],
    sizes: list[int],
    dev: torch.device,
    step_next: int,
    philox_rounds: int,
) -> torch.Tensor:
    pair_sizes = [(n + 1) // 2 for n in sizes]
    seeds = torch.cat(
        [
            torch.full((pn,), int(to_signed_i64(it["base_seed"])), device=dev, dtype=torch.int64)
            for it, pn in zip(items, pair_sizes, strict=True)
        ],
        dim=0,
    )
    offs = torch.cat([torch.arange(pn, device=dev, dtype=torch.int64) for pn in pair_sizes], dim=0)
    r0 = philox4x32(seeds, offs, step_counter=step_next, n_rounds=philox_rounds)[0]
    r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
    if all((n % 2) == 0 for n in sizes):
        return r16[: sum(sizes)]
    parts: list[torch.Tensor] = []
    rp = 0
    for n, pn in zip(sizes, pair_sizes, strict=True):
        parts.append(r16[rp : rp + n])
        rp += pn * 2
    return torch.cat(parts, dim=0)


def _flush_fp32_bf16sr(
    ps: list[torch.Tensor],
    w_f32s: list[torch.Tensor],
    items: list[dict[str, Any]],
    step_next: int,
    philox_rounds: int,
) -> None:
    sizes = [int(w.numel()) for w in w_f32s]
    r_use = _build_bf16sr_rand(items, sizes, ps[0].device, step_next, philox_rounds)
    w_out = fp32_to_bf16_sr_u16(torch.cat(w_f32s, dim=0), r_use).to(dtype=ps[0].dtype)
    pos = 0
    for p, n in zip(ps, sizes, strict=True):
        p.copy_(w_out[pos : pos + n].view_as(p))
        pos += n


def _foreach_step_writeback(
    f: dict[str, Any],
    ps: list[torch.Tensor],
    ms: list[torch.Tensor],
    denoms: list[torch.Tensor],
    items: list[dict[str, Any]],
    philox_rounds: int,
) -> None:
    step_size = f["lr_f"] / max(1.0 - (f["b1"] ** f["step_next"]), 1e-30)
    if int(f.get("eff_mode", WEIGHT_MODE_FP32_MASTER)) == WEIGHT_MODE_FP32_MASTER:
        if f["wd"] != 0.0 and f["lr_f"] != 0.0:
            torch._foreach_mul_(ps, 1.0 - f["lr_f"] * f["wd"])
        if f["lr_f"] != 0.0:
            torch._foreach_addcdiv_(ps, ms, denoms, value=-step_size)
        return
    w_f32s = [p.reshape(-1).to(dtype=torch.float32) for p in ps]
    if f["wd"] != 0.0 and f["lr_f"] != 0.0:
        torch._foreach_mul_(w_f32s, 1.0 - f["lr_f"] * f["wd"])
    if f["lr_f"] != 0.0:
        torch._foreach_addcdiv_(
            w_f32s,
            [m.reshape(-1) for m in ms],
            [d.reshape(-1) for d in denoms],
            value=-step_size,
        )
    _flush_fp32_bf16sr(ps, w_f32s, items, f["step_next"], philox_rounds)


def flush_fp32_foreach_bucket(items: list[dict[str, Any]], *, philox_rounds: int) -> None:
    """Vectorize FP32-state non-cautious updates (FP32 and batched BF16-SR) via `torch._foreach_*`."""
    f = items[0]
    ps = [it["p_local"] for it in items]
    gs = [
        it["g_local"] if it["g_local"].dtype is torch.float32 else it["g_local"].to(dtype=torch.float32)
        for it in items
    ]
    ms = [unwrap_local(it["st"]["exp_avg"]) for it in items]
    vs = [unwrap_local(it["st"]["exp_avg_sq"]) for it in items]
    torch._foreach_mul_(ms, f["b1"])
    torch._foreach_add_(ms, gs, alpha=1.0 - f["b1"])
    torch._foreach_mul_(vs, f["b2"])
    torch._foreach_addcmul_(vs, gs, gs, value=1.0 - f["b2"])
    denoms = torch._foreach_sqrt(vs)
    torch._foreach_mul_(denoms, 1.0 / math.sqrt(max(1.0 - (f["b2"] ** f["step_next"]), 1e-30)))
    torch._foreach_add_(denoms, f["eps"])
    _foreach_step_writeback(f, ps, ms, list(denoms), items, philox_rounds)
