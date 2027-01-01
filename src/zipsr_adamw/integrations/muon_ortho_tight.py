# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Schatten-4 tight pre-scaling, symmetric SYRK wiring, and 4-step ping-pong buffer reuse.

NO `[:n]` slicing of 5-step Remez tables (`WBF-PERF-04b`).
- `schatten4_prenorm_and_gram0` avoids materializing a full FP32 `m32` clone on normal-scale inputs.
- `pe_loop_reuse_gram0` uses strictly non-aliased `(buf_x, buf_tmp)` and `(buf_g, buf_b)` slots with
  `torch.baddbmm(buf_x, buf_b, buf_x, beta=ak, alpha=1.0, out=buf_tmp)` and symmetric `syrk_gram`.
- `pe_loop_tight_gram0` retains strict `3k` `torch.bmm` parity for direct legacy callers.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch

from .muon_syrk_triton import should_use_triton_syrk, syrk_gram

# Independently refitted Schatten-4 Remez tables copied from `zipsr-mlx` `core/constants.py:228-235`.
# Only step counts passing the ||O^T O - I||_2 <= 0.25 gate are registered:
#   ("smooth_knee_8bit_1p02", 4): worst=0.207176 (PASS)
#   ("smooth_knee_8bit_1p02", 3): worst=1.297456 (REJECTED - omitted fail-closed)
POLAR_EXPRESS_COEFFS_BY_STEPS: dict[tuple[str, int], tuple[tuple[float, float, float], ...]] = {
    ("smooth_knee_8bit_1p02", 4): (
        (4.15417607648586, -11.754520463747907, 8.365951000278892),
        (4.134576219218343, -11.616435848972795, 8.36578486693424),
        (3.883542744279056, -9.731746157241062, 6.759449771364237),
        (3.360317015355637, -5.486462731234994, 3.1935975884284513),
    ),
}


def resolve_polar_express_coeffs_strict(
    variant: str,
    steps: int,
    full_table: Mapping[str, tuple[tuple[float, float, float], ...]],
) -> tuple[tuple[float, float, float], ...]:
    """Return validated Remez table without ever slicing 5-step tables (`WBF-PERF-04b`)."""
    if variant not in full_table:
        raise ValueError(f"Unsupported polar_express_variant={variant!r}")
    n = int(steps)
    if n == 5:
        return full_table[variant]
    key = (variant, n)
    if key in POLAR_EXPRESS_COEFFS_BY_STEPS:
        return POLAR_EXPRESS_COEFFS_BY_STEPS[key]
    raise ValueError(
        f"No Schatten-4 refitted Polar Express coefficients registered for "
        f"variant={variant!r}, steps={n}; slicing 5-step Remez tables is forbidden."
    )


def _assert_non_aliasing(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return
    a0 = a.storage_offset() * a.element_size()
    b0 = b.storage_offset() * b.element_size()
    if a0 < b0 + b.numel() * b.element_size() and b0 < a0 + a.numel() * a.element_size():
        raise ValueError(f"{label}: ping-pong buffers must not alias.")


def streaming_frobenius_norm(mats: torch.Tensor) -> torch.Tensor:
    """Compute `[B, 1, 1]` FP32 Frobenius norm without full `m32` clone or host `.item()` sync."""
    return torch.linalg.vector_norm(mats, ord=2, dim=(-2, -1), keepdim=True, dtype=torch.float32)


def _safe_inv_norm(norm: torch.Tensor, mult: float = 1.0) -> torch.Tensor:
    nz = norm > 0.0
    denom = torch.where(nz, norm * float(mult), torch.ones_like(norm))
    return torch.where(nz, 1.0 / denom, torch.zeros_like(norm))


def schatten4_prenorm_and_gram0_with_alpha(
    mats: torch.Tensor,
    w_dt: torch.dtype,
    *,
    is_pe: bool,
    buf_x: torch.Tensor | None = None,
    buf_g: torch.Tensor | None = None,
    syrk_mode: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-invariant Frobenius + Schatten-4 pre-norm returning `(x0, gram0, alpha_tot_f32)`.

    Uses a strict zero-guard (no additive absolute epsilon) so multiplying `mats` by any
    exact power of two in `[2^-16, 2^+16]` yields bit-identical `x0` and exact `alpha_tot`.
    """
    inv_frob = _safe_inv_norm(streaming_frobenius_norm(mats))
    if buf_x is not None:
        if mats.dtype == w_dt:
            buf_x.copy_(mats)
            x_pre = buf_x.mul_(inv_frob.to(dtype=w_dt))
        else:
            buf_x.copy_((mats.to(dtype=torch.float32) * inv_frob).to(dtype=w_dt))
            x_pre = buf_x
        gram_pre = syrk_gram(x_pre, tall=False, mode=syrk_mode, out=buf_g)
        alpha_s4 = _safe_inv_norm(streaming_frobenius_norm(gram_pre).sqrt(), 1.01 if is_pe else 1.0)
        x0 = x_pre.mul_(alpha_s4.to(dtype=w_dt))
    else:
        x_pre_f32 = mats.to(dtype=torch.float32) * inv_frob
        gram_pre = syrk_gram(x_pre_f32.to(dtype=w_dt), tall=False, mode=syrk_mode, out=buf_g)
        alpha_s4 = _safe_inv_norm(streaming_frobenius_norm(gram_pre).sqrt(), 1.01 if is_pe else 1.0)
        x0 = (x_pre_f32 * alpha_s4).to(dtype=w_dt)
    gram0 = gram_pre.mul_((alpha_s4 * alpha_s4).to(dtype=w_dt)) if buf_g is not None else (gram_pre.to(torch.float32) * (alpha_s4 * alpha_s4)).to(dtype=w_dt)
    return x0, gram0, inv_frob * alpha_s4


def schatten4_prenorm_and_gram0(
    mats: torch.Tensor,
    w_dt: torch.dtype,
    *,
    is_pe: bool,
    buf_x: torch.Tensor | None = None,
    buf_g: torch.Tensor | None = None,
    syrk_mode: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming Frobenius pre-scale (zero full `m32` clone) + Schatten-4 symmetric `gram0`."""
    eps_pre = 1e-6 if is_pe else 1e-7
    inv_frob = (1.0 / (streaming_frobenius_norm(mats) + eps_pre)).to(dtype=w_dt)
    if buf_x is not None:
        buf_x.copy_(mats)
        x_pre = buf_x.mul_(inv_frob)
    else:
        x_pre = mats.to(dtype=w_dt) * inv_frob
    gram_pre = syrk_gram(x_pre, tall=False, mode=syrk_mode, out=buf_g)
    alpha = 1.0 / (streaming_frobenius_norm(gram_pre).sqrt() * (1.01 if is_pe else 1.0) + eps_pre)
    x0 = x_pre.mul_(alpha.to(dtype=w_dt)) if buf_x is not None else (x_pre.to(torch.float32) * alpha).to(dtype=w_dt)
    gram0 = gram_pre.mul_((alpha * alpha).to(dtype=w_dt)) if buf_g is not None else (gram_pre.to(torch.float32) * (alpha * alpha)).to(dtype=w_dt)
    return x0, gram0


def pe_loop_tight_gram0(
    x: torch.Tensor,
    gram0: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
) -> torch.Tensor:
    """Legacy-contract Polar Express reusing `gram0` on step 0 (strictly `3k` `torch.bmm` calls)."""
    for idx, (ak, bk, ck) in enumerate(coeffs):
        gram = gram0 if idx == 0 else torch.bmm(x, x.transpose(1, 2))
        b_mat = (bk * gram.to(torch.float32) + ck * torch.bmm(gram, gram).to(torch.float32)).to(dtype=w_dt)  # fmt: skip
        x = (ak * x.to(torch.float32) + torch.bmm(b_mat, x).to(torch.float32)).to(dtype=w_dt)
    return x


def _alloc_pe_reuse_slots(
    cur_x: torch.Tensor,
    gram0: torch.Tensor | None,
    w_dt: torch.dtype,
    buf_tmp: torch.Tensor | None,
    buf_g: torch.Tensor | None,
    buf_b: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_shape = (int(cur_x.shape[0]), int(cur_x.shape[1]), int(cur_x.shape[1]))
    cur_tmp = torch.empty_like(cur_x) if buf_tmp is None else buf_tmp
    g_slot = gram0 if (gram0 is not None and buf_g is None and gram0.dtype == w_dt) else (torch.empty(g_shape, dtype=w_dt, device=cur_x.device) if buf_g is None else buf_g)
    b_slot = torch.empty(g_shape, dtype=w_dt, device=cur_x.device) if buf_b is None else buf_b
    _assert_non_aliasing(cur_x, cur_tmp, "pe_loop_reuse_gram0(buf_x, buf_tmp)")
    _assert_non_aliasing(g_slot, b_slot, "pe_loop_reuse_gram0(buf_g, buf_b)")
    return cur_tmp, g_slot, b_slot


def _combine_gram_poly_inplace(b_slot: torch.Tensor, cur_g: torch.Tensor, bk: float, ck: float) -> None:
    """In-place `b_slot = bk * cur_g + ck * b_slot` with row-chunked FP32 for BF16 (`<= 0.125*r*B`)."""
    if b_slot.dtype == torch.float32:
        b_slot.mul_(ck).add_(cur_g, alpha=bk)
        return
    s_dim = int(b_slot.shape[1])
    chunk = max(16, s_dim // 32)
    for r0 in range(0, s_dim, chunk):
        r1 = min(s_dim, r0 + chunk)
        acc = cur_g[:, r0:r1, :].to(torch.float32)
        acc.mul_(bk).add_(b_slot[:, r0:r1, :].to(torch.float32), alpha=ck)
        b_slot[:, r0:r1, :].copy_(acc.to(dtype=b_slot.dtype))


def pe_loop_reuse_gram0(
    x: torch.Tensor,
    gram0: torch.Tensor | None,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
    *,
    buf_tmp: torch.Tensor | None = None,
    buf_g: torch.Tensor | None = None,
    buf_b: torch.Tensor | None = None,
    syrk_mode: str | None = None,
) -> torch.Tensor:
    """4-step buffer-reuse Polar Express (`buf_x`/`buf_tmp` ping-pong + `buf_g`/`buf_b` + SYRK)."""
    cur_x = x if (x.dtype == w_dt and x.is_contiguous()) else x.to(dtype=w_dt).contiguous()
    cur_tmp, g_slot, b_slot = _alloc_pe_reuse_slots(cur_x, gram0, w_dt, buf_tmp, buf_g, buf_b)
    for idx, (ak, bk, ck) in enumerate(coeffs):
        cur_g = gram0 if (idx == 0 and gram0 is not None) else syrk_gram(cur_x, tall=False, mode=syrk_mode, out=g_slot)
        syrk_gram(cur_g, tall=False, mode=syrk_mode, out=b_slot)
        _combine_gram_poly_inplace(b_slot, cur_g, bk, ck)
        torch.baddbmm(cur_x, b_slot, cur_x, beta=ak, alpha=1.0, out=cur_tmp)
        cur_x, cur_tmp = cur_tmp, cur_x
    return cur_x


def _add_diag_f32_inplace(mat: torch.Tensor, add_vals: torch.Tensor | float) -> None:
    """In-place diagonal shift in FP32 (`O(B * S)` 1D vector, zero `[B, S, S]` FP32 clone)."""
    diag = mat.diagonal(dim1=1, dim2=2)
    diag.copy_((diag.to(torch.float32) + add_vals).to(dtype=mat.dtype))


def _gram_poly_b_slot(
    g_slot: torch.Tensor, b_slot: torch.Tensor, bk: float, ck: float, syrk_mode: str | None
) -> None:
    if not should_use_triton_syrk(g_slot, tall=False, mode=syrk_mode):
        torch.baddbmm(g_slot, g_slot, g_slot, beta=bk, alpha=ck, out=b_slot)
        return
    syrk_gram(g_slot, tall=False, mode=syrk_mode, out=b_slot)
    _combine_gram_poly_inplace(b_slot, g_slot, bk, ck)


def _accum_l_gram_inplace(
    g_slot: torch.Tensor, cur_l: torch.Tensor, b_slot: torch.Tensor, syrk_mode: str | None
) -> None:
    if not should_use_triton_syrk(cur_l, tall=False, mode=syrk_mode):
        torch.baddbmm(g_slot, cur_l, cur_l.transpose(1, 2), beta=1.0, alpha=1.0, out=g_slot)
        return
    syrk_gram(cur_l, tall=False, mode=syrk_mode, out=b_slot)
    g_slot.add_(b_slot)


def _damped_pe_step0(
    cur_x: torch.Tensor,
    cur_tmp: torch.Tensor,
    gram0: torch.Tensor | None,
    g_slot: torch.Tensor,
    b_slot: torch.Tensor,
    inv_z2: torch.Tensor,
    lam_z: torch.Tensor,
    c0: tuple[float, float, float],
    w_dt: torch.dtype,
    syrk_mode: str | None,
    need_l: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if gram0 is not None:
        if g_slot is not gram0:
            g_slot.copy_(gram0.to(dtype=w_dt))
        g_slot.mul_(inv_z2.to(dtype=w_dt))
    else:
        syrk_gram(cur_x, tall=False, mode=syrk_mode, out=g_slot)
    _add_diag_f32_inplace(g_slot, (lam_z * lam_z).squeeze(-1))
    _gram_poly_b_slot(g_slot, b_slot, c0[1], c0[2], syrk_mode)
    torch.baddbmm(cur_x, b_slot, cur_x, beta=c0[0], alpha=1.0, out=cur_tmp)
    if not need_l:
        return cur_tmp, cur_x, None
    cur_l = b_slot.clone()
    _add_diag_f32_inplace(cur_l, c0[0])
    cur_l.mul_(lam_z.to(dtype=w_dt))
    return cur_tmp, cur_x, cur_l


def damped_pe_loop_reuse_gram0(
    x0: torch.Tensor,
    gram0: torch.Tensor | None,
    lam_tilde: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
    *,
    buf_tmp: torch.Tensor | None = None,
    buf_g: torch.Tensor | None = None,
    buf_b: torch.Tensor | None = None,
    syrk_mode: str | None = None,
) -> torch.Tensor:
    """Zero-FP32-clone ping-pong augmented Polar Express reusing `gram0` on step 0."""
    inv_z = torch.rsqrt(1.0 + lam_tilde.square())
    cur_x = ((x0 if x0.dtype == w_dt else x0.to(dtype=w_dt)) * inv_z.to(dtype=w_dt)).contiguous()
    cur_tmp, g_slot, b_slot = _alloc_pe_reuse_slots(cur_x, gram0, w_dt, buf_tmp, buf_g, buf_b)
    cur_x, cur_tmp, cur_l = _damped_pe_step0(
        cur_x, cur_tmp, gram0, g_slot, b_slot, inv_z * inv_z, lam_tilde * inv_z,
        coeffs[0], w_dt, syrk_mode, len(coeffs) > 1,
    )
    if cur_l is None:
        return cur_x
    cur_l_tmp = torch.empty_like(cur_l) if len(coeffs) > 2 else None
    for idx in range(1, len(coeffs)):
        c = coeffs[idx]
        syrk_gram(cur_x, tall=False, mode=syrk_mode, out=g_slot)
        _accum_l_gram_inplace(g_slot, cur_l, b_slot, syrk_mode)
        _gram_poly_b_slot(g_slot, b_slot, c[1], c[2], syrk_mode)
        torch.baddbmm(cur_x, b_slot, cur_x, beta=c[0], alpha=1.0, out=cur_tmp)
        cur_x, cur_tmp = cur_tmp, cur_x
        if idx < len(coeffs) - 1 and cur_l_tmp is not None:
            torch.baddbmm(cur_l, b_slot, cur_l, beta=c[0], alpha=1.0, out=cur_l_tmp)
            cur_l, cur_l_tmp = cur_l_tmp, cur_l
    return cur_x


def validate_ortho_steps_contract(
    ortho_method: str,
    variant: str,
    steps: int,
    full_table: Mapping[str, tuple[tuple[float, float, float], ...]],
) -> int:
    """Fail-fast validator for `(ortho_method, variant, steps)` usable from `__init__`."""
    if isinstance(steps, bool) or not isinstance(steps, int) or int(steps) < 1:
        raise ValueError(f"ns_steps/ortho_steps must be a positive int, got {steps!r}")
    n = int(steps)
    if ortho_method == "polar_express":
        resolve_polar_express_coeffs_strict(variant, n, full_table)
    elif ortho_method != "ns5":
        raise ValueError(f"Unsupported ortho_method={ortho_method!r}")
    return n


__all__ = [
    "POLAR_EXPRESS_COEFFS_BY_STEPS",
    "damped_pe_loop_reuse_gram0",
    "pe_loop_reuse_gram0",
    "pe_loop_tight_gram0",
    "resolve_polar_express_coeffs_strict",
    "schatten4_prenorm_and_gram0",
    "schatten4_prenorm_and_gram0_with_alpha",
    "streaming_frobenius_norm",
    "validate_ortho_steps_contract",
]
