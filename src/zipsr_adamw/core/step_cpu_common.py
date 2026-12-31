# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Shared LR/step-counter advance, cautious mask, and writeback helpers for CPU/eager step."""

from __future__ import annotations
import math
import warnings
from typing import Any
import torch
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    FP32_MAX,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    bf16_half_ulp_f32,
    fp32_to_bf16_sr_u16,
    pack_kahan_i8_rtn,
    philox4x32,
)
from .primitives import is_xla_device, unwrap_local

_WARNED_INVALID_CPU_LR: bool = False


def _warn_invalid_cpu_lr_once(lr_val: float) -> None:
    global _WARNED_INVALID_CPU_LR
    if not _WARNED_INVALID_CPU_LR:
        _WARNED_INVALID_CPU_LR = True
        warnings.warn(
            f"Skipping optimizer step due to invalid non-finite or out-of-range lr={lr_val!r}.",
            RuntimeWarning,
            stacklevel=3,
        )


def is_zero_lr(lr: float | torch.Tensor) -> bool:
    """Return True if `lr` is known zero on CPU without forcing GPU synchronization."""
    if isinstance(lr, torch.Tensor):
        return float(lr.item()) == 0.0 if lr.device.type == "cpu" else False
    return float(lr) == 0.0


def apply_cautious_block128(
    upd: torch.Tensor,
    m_new: torch.Tensor,
    g: torch.Tensor,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    cautious_max_scale: float | None = None,
) -> torch.Tensor:
    """Apply block-128 cautious sign-agreement masking with density rescaling (tail-safe)."""
    n_el = upd.numel()
    if n_el == 0:
        return upd
    rem, n_blk = n_el % block_size, (n_el + block_size - 1) // block_size
    pad = (block_size - rem) if rem else 0
    _blk = lambda t: (torch.cat([t, t.new_zeros(pad)]) if pad else t).view(n_blk, block_size)  # noqa: E731
    cm = ((_blk(m_new) * _blk(g)) > 0.0).to(dtype=torch.float32)
    lens = cm.new_full((n_blk, 1), float(block_size))
    if rem:
        lens[-1, 0] = float(rem)
    scale = lens / torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
    if cautious_max_scale is not None:
        scale = torch.clamp(scale, max=float(cautious_max_scale))
    return (_blk(upd) * cm * scale).reshape(-1)[:n_el]


def _valid_lr_scale_mask(lr_base: float | torch.Tensor, lr_sc: torch.Tensor) -> torch.Tensor:
    lr_prod = lr_base * lr_sc
    base_ok: bool | torch.Tensor = (
        (torch.isfinite(lr_base) & (lr_base >= 0.0) & (lr_base < FP32_MAX))
        if isinstance(lr_base, torch.Tensor)
        else (math.isfinite(lr_base) and 0.0 <= lr_base < FP32_MAX)
    )
    return (
        base_ok
        & torch.isfinite(lr_sc)
        & (lr_sc > 0.0)
        & (lr_sc < FP32_MAX)
        & torch.isfinite(lr_prod)
        & (lr_prod >= 0.0)
        & (lr_prod < FP32_MAX)
    )


def _resolve_tensor_step(
    lr: float | torch.Tensor,
    lr_sc_dev: torch.Tensor | None,
    st: dict[str, Any],
    b1: float,
    b2: float,
    dev: torch.device,
) -> tuple[Any, ...]:
    lr_base: float | torch.Tensor = (
        lr.to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else float(lr)
    )
    valid_lr: torch.Tensor | None = None
    if lr_sc_dev is not None:
        valid_lr = _valid_lr_scale_mask(lr_base, lr_sc_dev)
        lr_f: float | torch.Tensor = torch.where(
            valid_lr, lr_base * lr_sc_dev, torch.zeros_like(lr_sc_dev)
        )
    elif isinstance(lr_base, torch.Tensor):
        valid_lr = torch.isfinite(lr_base) & (lr_base >= 0.0) & (lr_base < FP32_MAX)
        lr_f = torch.where(valid_lr, lr_base, torch.zeros_like(lr_base))
    else:
        lr_f = lr_base
    step_t = st["step"]
    if not isinstance(step_t, torch.Tensor):
        step_t = torch.tensor(int(step_t), dtype=torch.int64, device=dev)
        st["step"] = step_t
    elif step_t.dtype != torch.int64 or step_t.device != dev or step_t.ndim != 0:
        step_t = step_t.to(device=dev, dtype=torch.int64).reshape(())
        st["step"] = step_t
    step_t.add_(valid_lr.to(dtype=torch.int64) if valid_lr is not None else 1)
    step_f = step_t.to(dtype=torch.float32)
    bc1_t, bc2_t = 1.0 - (b1**step_f), 1.0 - (b2**step_f)
    return (
        True,
        lr_f,
        valid_lr,
        bc1_t,
        bc2_t,
        1.0 / torch.clamp(bc1_t, min=1e-30),
        torch.rsqrt(torch.clamp(bc2_t, min=1e-30)),
        False,
        step_t,
    )


def resolve_cpu_step_schedule(
    lr: float | torch.Tensor,
    lr_scale: torch.Tensor | None,
    st: dict[str, Any],
    *,
    b1: float,
    b2: float,
    dev: torch.device,
    capturable: bool,
) -> tuple[Any, ...] | None:
    """Validate LR/scale and advance step counter for eager or tensor-step execution."""
    lr_sc_dev = (
        lr_scale.to(device=dev, dtype=torch.float32).reshape(()) if lr_scale is not None else None
    )
    if capturable or (lr_sc_dev is not None) or is_xla_device(dev):
        if (
            lr_sc_dev is None
            and not isinstance(lr, torch.Tensor)
            and not (math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX)
        ):
            _warn_invalid_cpu_lr_once(float(lr))
            return None
        return _resolve_tensor_step(lr, lr_sc_dev, st, b1, b2, dev)
    lr_f = float(lr.item()) if isinstance(lr, torch.Tensor) else float(lr)
    if not (math.isfinite(lr_f) and 0.0 <= lr_f < FP32_MAX):
        _warn_invalid_cpu_lr_once(lr_f)
        return None
    prev_step = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    step_next = prev_step + 1
    st["step"] = step_next
    bc1, bc2 = 1.0 - (b1**step_next), 1.0 - (b2**step_next)
    return (
        False,
        lr_f,
        None,
        bc1,
        bc2,
        1.0 / max(bc1, 1e-30),
        1.0 / math.sqrt(max(bc2, 1e-30)),
        prev_step == 0,
        step_next,
    )


def _ideal_step(w_base: torch.Tensor, upd: torch.Tensor, lr_f: Any, decay: Any) -> torch.Tensor:
    w_dec = w_base * decay
    return (
        torch.where(lr_f != 0.0, w_dec - lr_f * upd, w_dec)
        if isinstance(lr_f, torch.Tensor)
        else ((w_dec - lr_f * upd) if float(lr_f) != 0.0 else w_dec)
    )


def _apply_kahan_wb(
    w_flat: torch.Tensor,
    upd: torch.Tensor,
    st: dict[str, Any],
    out_dt: torch.dtype,
    lr_f: Any,
    decay: Any,
    valid_lr: torch.Tensor | None,
) -> torch.Tensor:
    k_buf = st.get("kahan_i8")
    if k_buf is None:
        k_buf = torch.zeros(w_flat.numel(), dtype=torch.int8, device=w_flat.device)
        st["kahan_i8"] = k_buf
    k_flat = unwrap_local(k_buf).reshape(-1)
    if not isinstance(lr_f, torch.Tensor) and float(lr_f) == 0.0 and float(decay) == 1.0:
        return w_flat.to(dtype=out_dt)
    w_ideal = _ideal_step(
        w_flat + (k_flat.to(dtype=torch.float32) * (1.0 / 127.0)) * bf16_half_ulp_f32(w_flat),
        upd,
        lr_f,
        decay,
    )
    w_bf16 = w_ideal.to(dtype=torch.bfloat16)
    k_new = pack_kahan_i8_rtn(
        w_ideal - w_bf16.to(dtype=torch.float32), bf16_half_ulp_f32(w_bf16.to(dtype=torch.float32))
    )
    if isinstance(lr_f, torch.Tensor):
        eff_k = (
            (~((lr_f == 0.0) & (decay == 1.0)))
            if valid_lr is None
            else (valid_lr & (~((lr_f == 0.0) & (decay == 1.0))))
        )
        k_flat.copy_(torch.where(eff_k, k_new, k_flat))
        return torch.where(eff_k, w_bf16.to(dtype=out_dt), w_flat.to(dtype=out_dt))
    k_flat.copy_(torch.where(valid_lr, k_new, k_flat) if valid_lr is not None else k_new)
    return w_bf16.to(dtype=out_dt)


def _apply_eco_wb(
    w_flat: torch.Tensor,
    upd: torch.Tensor,
    m_new: torch.Tensor,
    g_flat: torch.Tensor,
    den: torch.Tensor,
    out_dt: torch.dtype,
    lr_f: Any,
    bc1: Any,
    decay: Any,
    eco_gain: float,
    eco_cap: float,
    valid_lr: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    w_ideal = _ideal_step(w_flat, upd, lr_f, decay)
    w_bf16 = w_ideal.to(dtype=torch.bfloat16)
    is_t = isinstance(lr_f, torch.Tensor)
    inv_lr = (1.0 / torch.clamp(lr_f, min=1e-8)) if is_t else (1.0 / max(float(lr_f), 1e-8))
    fb = eco_gain * (w_bf16.to(dtype=torch.float32) - w_ideal) * den * bc1 * inv_lr
    fb = (
        torch.where(lr_f != 0.0, fb, torch.zeros_like(fb))
        if is_t
        else (torch.zeros_like(fb) if float(lr_f) == 0.0 else fb)
    )
    cap = torch.maximum(m_new.abs(), g_flat.abs()) * eco_cap
    m_eco = m_new + torch.clamp(fb, min=-cap, max=cap)
    m_st = (
        torch.where(valid_lr, m_eco, m_new)
        if valid_lr is not None
        else (
            torch.where(lr_f != 0.0, m_eco, m_new)
            if is_t
            else (m_eco if float(lr_f) != 0.0 else m_new)
        )
    )
    return w_bf16.to(dtype=out_dt), m_st


def compute_writeback_flat(
    w_flat: torch.Tensor,
    upd: torch.Tensor,
    m_new: torch.Tensor,
    g_flat: torch.Tensor,
    den: torch.Tensor,
    st: dict[str, Any],
    *,
    out_dt: torch.dtype,
    lr_f: Any,
    bc1: Any,
    decay: Any,
    eff_mode: int,
    r0: torch.Tensor | None,
    base_seed: int,
    step_counter: Any,
    philox_rounds: int,
    eco_gain: float,
    eco_cap: float,
    valid_lr: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(w_out_flat, m_store)` for FP32 master / BF16-SR / Kahan / ECO modes."""
    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        return _ideal_step(w_flat, upd, lr_f, decay).to(dtype=out_dt), m_new
    if eff_mode == WEIGHT_MODE_BF16_SR_NOECO:
        w_ideal = _ideal_step(w_flat, upd, lr_f, decay)
        if r0 is None:
            n_el = w_ideal.numel()
            po = torch.arange(
                (n_el + 1) // 2,
                device=w_ideal.device,
                dtype=(torch.int32 if is_xla_device(w_ideal.device) else torch.int64),
            )
            r0 = philox4x32(base_seed, po, step_counter=step_counter, n_rounds=philox_rounds)[0]
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        else:
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
        return fp32_to_bf16_sr_u16(w_ideal, r16).to(dtype=out_dt), m_new
    if eff_mode == WEIGHT_MODE_BF16_INT8_KAHAN:
        return _apply_kahan_wb(w_flat, upd, st, out_dt, lr_f, decay, valid_lr), m_new
    return _apply_eco_wb(
        w_flat, upd, m_new, g_flat, den, out_dt, lr_f, bc1, decay, eco_gain, eco_cap, valid_lr
    )
