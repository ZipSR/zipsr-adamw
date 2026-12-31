# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Clean-room MXFP4 TetraBack MidSTE (1/4.5) activation-only quantizer (`arXiv:2612.45839`).

Strictly restricted to forward activation MXFP4 quantization (`group_size=32`, `UE8M0`,
`surrogate_divisor=4.5`; no `NVFP4`). Do NOT apply this module to weights: Appendix E
of the paper showed weight-side TetraBack regresses loss (`1.9304 -> 1.9315`).
Zero core/kernel edits, zero persistent state (`0 B`), zero `_zipsr_*` attribute writes.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
import torch.nn as nn

MXFP4_GROUP_SIZE: int = 32
MXFP4_E2M1_MAX: float = 6.0
MXFP4_MIDSTE_DIVISOR: float = 4.5
MXFP4_UE8M0_MIN_EXP: int = -126
MXFP4_UE8M0_MAX_EXP: int = 127


@dataclass(frozen=True)
class TetraBackConfig:
    """Configuration for clean-room MXFP4 TetraBack activation quantization."""

    enabled: bool = False
    group_size: int = MXFP4_GROUP_SIZE
    surrogate_divisor: float = MXFP4_MIDSTE_DIVISOR
    tie_mode: Literal["first", "split"] = "first"
    eps_zero: float = 1e-12

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be a bool, got {type(self.enabled).__name__}.")
        if int(self.group_size) != MXFP4_GROUP_SIZE or isinstance(self.group_size, bool):
            raise ValueError(f"TBACK-ANCHOR-04: MXFP4 requires group_size=={MXFP4_GROUP_SIZE}, got {self.group_size!r}.")
        div = float(self.surrogate_divisor)
        if not math.isfinite(div) or div <= 0.0:
            raise ValueError(f"surrogate_divisor must be finite and > 0, got {self.surrogate_divisor!r}.")
        if self.tie_mode not in ("first", "split"):
            raise ValueError(f"tie_mode must be 'first' or 'split', got {self.tie_mode!r}.")
        eps = float(self.eps_zero)
        if not math.isfinite(eps) or eps < 0.0:
            raise ValueError(f"eps_zero must be finite and >= 0, got {self.eps_zero!r}.")


def _pow2_ceil_ue8m0(m_g: torch.Tensor, eps_zero: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(s_g, s_pos, active)` with `UE8M0` exponent clamped away from `0x00`/`0xFF`."""
    finite = torch.isfinite(m_g)
    active = finite & (m_g > eps_zero)
    safe_m = torch.where(finite, m_g, torch.zeros_like(m_g))
    raw_s = torch.clamp(safe_m / MXFP4_E2M1_MAX, min=2.0 ** MXFP4_UE8M0_MIN_EXP)
    mant, exp_raw = torch.frexp(raw_s)
    ceil_exp = torch.where(mant > 0.5, exp_raw, exp_raw - 1)
    biased = torch.clamp(ceil_exp + 127, 1, 254).to(dtype=torch.int32)
    s_pos = torch.ldexp(torch.ones_like(m_g), biased - 127)
    s_g = torch.where(active, s_pos, torch.zeros_like(m_g))
    return s_g, s_pos, active


def _e2m1_round_even_mag(u: torch.Tensor) -> torch.Tensor:
    """Deterministic round-to-nearest-even magnitude quantization onto `{0,0.5,1,1.5,2,3,4,6}`."""
    q = torch.zeros_like(u)
    q = torch.where(u > 0.25, torch.full_like(u, 0.5), q)
    q = torch.where(u >= 0.75, torch.full_like(u, 1.0), q)
    q = torch.where(u > 1.25, torch.full_like(u, 1.5), q)
    q = torch.where(u >= 1.75, torch.full_like(u, 2.0), q)
    q = torch.where(u > 2.5, torch.full_like(u, 3.0), q)
    q = torch.where(u >= 3.5, torch.full_like(u, 4.0), q)
    return torch.where(u > 5.0, torch.full_like(u, 6.0), q)


def _tie_weight_mask(abs_x: torch.Tensor, m_g: torch.Tensor, tie_mode: str) -> torch.Tensor:
    if tie_mode == "first":
        idx = abs_x.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(abs_x).scatter_(-1, idx, 1.0)
    is_max = (abs_x == m_g).to(dtype=abs_x.dtype)
    return is_max / is_max.sum(dim=-1, keepdim=True).clamp_min(1.0)


def _tetraback_grad(
    saved: tuple[torch.Tensor, ...], g_out: torch.Tensor, div: float, tie_mode: str,
) -> torch.Tensor:
    g_w = g_out.to(dtype=saved[0].dtype).reshape(-1, MXFP4_GROUP_SIZE)
    valid = torch.isfinite(saved[3]) & saved[6] & (saved[4] > 0.0)
    diff = torch.where(valid, saved[1] - saved[0], torch.zeros_like(saved[0]))
    dot_g = (g_w * diff).sum(dim=-1, keepdim=True)
    denom = torch.where(valid, div * saved[5], torch.ones_like(saved[5]))
    coeff = torch.where(valid, dot_g / denom, torch.zeros_like(dot_g))
    corr = _tie_weight_mask(saved[2], saved[3], tie_mode) * torch.sign(saved[0]) * coeff
    return torch.where(valid, g_w + corr, g_w)


def _normalize_valid_mask(x: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor | None:
    if valid_mask is None:
        return None
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}.")
    try:
        return valid_mask.to(device=x.device).expand_as(x)
    except RuntimeError as exc:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} is not broadcastable to {tuple(x.shape)}."
        ) from exc


class _MXFP4TetraBackFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        surrogate_divisor: float,
        tie_mode: str,
        eps_zero: float,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xg = x.detach().to(dtype=(torch.float64 if x.dtype == torch.float64 else torch.float32)).reshape(-1, MXFP4_GROUP_SIZE)
        m_blk = valid_mask.reshape(-1, MXFP4_GROUP_SIZE) if valid_mask is not None else None
        if m_blk is not None:
            xg = torch.where(m_blk, xg, torch.zeros_like(xg))
        abs_x = xg.abs()
        m_g = abs_x.amax(dim=-1, keepdim=True)
        s_g, s_pos, active = _pow2_ceil_ue8m0(m_g, eps_zero)
        x_hat = torch.where(active, torch.sign(xg) * _e2m1_round_even_mag(abs_x / s_pos) * s_pos, torch.zeros_like(xg))
        x_hat = torch.where(~torch.isfinite(m_g), xg, x_hat)
        if m_blk is not None:
            x_hat = torch.where(m_blk, x_hat, torch.zeros_like(x_hat))
            ctx.save_for_backward(xg, x_hat, abs_x, m_g, s_g, s_pos, active, m_blk)
        else:
            ctx.save_for_backward(xg, x_hat, abs_x, m_g, s_g, s_pos, active)
        ctx.meta = (float(surrogate_divisor), tie_mode, x.dtype, x.shape, m_blk is not None)
        return x_hat.reshape(x.shape).to(dtype=x.dtype)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        div, tie_mode, orig_dt, orig_shape, has_mask = ctx.meta
        saved = ctx.saved_tensors
        g_in = grad_outputs[0]
        if has_mask:
            m_blk = saved[7]
            g_in = torch.where(m_blk.reshape(orig_shape), g_in, torch.zeros_like(g_in))
        gx = _tetraback_grad(saved[:7], g_in, div, tie_mode)
        if has_mask:
            gx = torch.where(saved[7], gx, torch.zeros_like(gx))
        return gx.reshape(orig_shape).to(dtype=orig_dt), None, None, None, None


def mxfp4_tetraback_quantize(
    x: torch.Tensor, cfg: TetraBackConfig, *, valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Quantize activations with MXFP4 (`group=32`, `UE8M0`) + TetraBack MidSTE backward."""
    if not isinstance(cfg, TetraBackConfig):
        raise TypeError(f"cfg must be a TetraBackConfig, got {type(cfg).__name__}.")
    if not cfg.enabled:
        return x
    if x.ndim < 1 or (x.shape[-1] % cfg.group_size) != 0:
        raise ValueError(
            f"TBACK-ANCHOR-01: last dim must be divisible by {cfg.group_size}, got shape {tuple(x.shape)}."
        )
    if x.numel() == 0:
        return x
    norm_mask = _normalize_valid_mask(x, valid_mask)
    return _MXFP4TetraBackFn.apply(
        x, float(cfg.surrogate_divisor), cfg.tie_mode, float(cfg.eps_zero), norm_mask
    )


def attach_tetraback_activation_hooks(
    model: nn.Module,
    cfg: TetraBackConfig,
    *,
    module_predicate: Callable[[str, nn.Module], bool] | None = None,
) -> list[Any]:
    """Attach removable `forward_pre_hook`s for activation-only MXFP4 TetraBack (never weights)."""
    if not isinstance(cfg, TetraBackConfig):
        raise TypeError(f"cfg must be a TetraBackConfig, got {type(cfg).__name__}.")
    if not cfg.enabled:
        return []
    pred = (lambda _n, m: isinstance(m, nn.Linear)) if module_predicate is None else module_predicate

    def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return None
        return (mxfp4_tetraback_quantize(inputs[0], cfg), *inputs[1:])

    return [mod.register_forward_pre_hook(_pre_hook) for name, mod in model.named_modules() if pred(name, mod)]


__all__ = [
    "MXFP4_E2M1_MAX",
    "MXFP4_GROUP_SIZE",
    "MXFP4_MIDSTE_DIVISOR",
    "MXFP4_UE8M0_MAX_EXP",
    "MXFP4_UE8M0_MIN_EXP",
    "TetraBackConfig",
    "attach_tetraback_activation_hooks",
    "mxfp4_tetraback_quantize",
]
