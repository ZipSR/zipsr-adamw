# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Bi-NorMuon / clamped Muon^2-F curvature whitening and spectral-damped 4-bit Polar Express."""
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import torch

from ..core.primitives import is_xla_device, unwrap_local as _unwrap_local
from .muon_asm import reduce_packed_bi_normuon_col_means, reduce_packed_norm_sq_scalars
from .muon_int8_helpers import decode_e8m0_to_f32, encode_f32_to_e8m0
from .muon_ortho import (
    POLAR_EXPRESS_COEFFS,
    _dt_to_full,
    _full_to_local,
    _record_rms,
    apply_bi_normuon_post_ortho_local,
    validate_ortho_dtype,
    wrap_normuon_v_col_dtensor,
    wrap_normuon_v_dtensor,
)
from .muon_ortho_tight import (
    damped_pe_loop_reuse_gram0,
    pe_loop_reuse_gram0,
    resolve_polar_express_coeffs_strict,
    schatten4_prenorm_and_gram0_with_alpha,
)
from .muon_state import _wrap_row_state_dtensor
from .muon_syrk_triton import syrk_gram

MUON_4BIT_BLOCK_SIZE: int = 128
MUON_4BIT_QMAX: float = 7.0
MUON_DAMPED_DEFAULT_C_LAMBDA: float = 1.5
MUON2F_REL_VAR_FLOOR_DEFAULT: float = 0.01
MUON2F_MAX_GAIN_DEFAULT: float = 4.0
VALID_NORMUON_MODES: tuple[str, ...] = ("none", "row", "bi_post", "bi_pre")
VALID_DAMPED_SOLVERS: tuple[str, ...] = ("xaug_bf16", "gram_fp32")
VALID_4BIT_SCALE_DTYPES: tuple[str, ...] = ("e8m0", "fp32")


def _check_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite float (non-bool), got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return fval


def validate_normuon_mode_config(
    mode: str,
    *,
    ortho_precond: str = "none",
    rel_floor: float = MUON2F_REL_VAR_FLOOR_DEFAULT,
    max_gain: float = MUON2F_MAX_GAIN_DEFAULT,
) -> tuple[str, float, float]:
    """Validate bidirectional curvature whitening mode and fail-closed `aurora_diag` mutex."""
    m = str(mode)
    if m not in VALID_NORMUON_MODES:
        raise ValueError(f"Unsupported normuon_mode={mode!r}; expected one of {VALID_NORMUON_MODES}.")
    rf = _check_finite_float(rel_floor, "rel_floor")
    mg = _check_finite_float(max_gain, "max_gain")
    if rf < MUON2F_REL_VAR_FLOOR_DEFAULT or rf > 1.0:
        raise ValueError(f"rel_floor must be in [{MUON2F_REL_VAR_FLOOR_DEFAULT}, 1.0], got {rf!r}.")
    if mg < 1.0 or mg > MUON2F_MAX_GAIN_DEFAULT:
        raise ValueError(f"max_gain must be in [1.0, {MUON2F_MAX_GAIN_DEFAULT}], got {mg!r}.")
    if m == "bi_pre" and str(ortho_precond) == "aurora_diag":
        raise ValueError("normuon_mode='bi_pre' (clamped Muon^2-F) is mutually exclusive with ortho_precond='aurora_diag'.")
    return m, rf, mg


def validate_damped_4bit_config(
    *,
    scale_dtype: str = "e8m0",
    c_lambda: float = MUON_DAMPED_DEFAULT_C_LAMBDA,
    damped_solver: str = "xaug_bf16",
    ortho_method: str = "polar_express",
) -> tuple[str, float, str]:
    """Validate 4-bit block-128 momentum & spectral-damped Polar Express config (forbids BF16 Gram)."""
    sd = str(scale_dtype)
    if sd not in VALID_4BIT_SCALE_DTYPES:
        raise ValueError(f"Unsupported 4-bit scale_dtype={scale_dtype!r}; expected one of {VALID_4BIT_SCALE_DTYPES}.")
    cl = _check_finite_float(c_lambda, "c_lambda")
    if cl < 0.0:
        raise ValueError(f"c_lambda must be >= 0.0, got {cl!r}.")
    sv = str(damped_solver)
    if sv not in VALID_DAMPED_SOLVERS:
        raise ValueError(
            f"Unsupported damped_solver={damped_solver!r}; expected one of {VALID_DAMPED_SOLVERS} "
            "(unwhitened BF16 Gram iteration collapses precision and is forbidden)."
        )
    if str(ortho_method) != "polar_express":
        raise ValueError(f"Damped 4-bit Muon requires ortho_method='polar_express', got {ortho_method!r}.")
    return sd, cl, sv


def compute_bi_normuon_extra_bytes_per_param(
    rows: int, cols: int, *, v_dtype: torch.dtype = torch.float32
) -> float:
    """Exact extra persistent bytes/2D-param for bidirectional row + column EMA vectors."""
    r, c = max(1, int(rows)), max(1, int(cols))
    item_b = 4 if v_dtype == torch.float32 else 2
    return float(item_b * (r + c)) / float(r * c)


def compute_bi_normuon_col_allreduce_bytes(shapes: Sequence[tuple[int, int]]) -> int:
    """Exact packed FP32 column-variance `SUM AllReduce` payload bytes under `FSDP2 Shard(0)`."""
    return 4 * sum(max(0, int(cols)) for _rows, cols in shapes)


def compute_muon_4bit_bytes_per_param(
    rows: int,
    cols: int,
    *,
    scale_dtype: str = "e8m0",
    weight_bytes_per_param: float = 2.0,
    block_size: int = MUON_4BIT_BLOCK_SIZE,
) -> float:
    """Exact 2D persistent bytes/param for packed 4-bit block-128 momentum plus weight storage."""
    if scale_dtype not in VALID_4BIT_SCALE_DTYPES:
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}; expected one of {VALID_4BIT_SCALE_DTYPES}.")
    r, c = max(1, int(rows)), max(1, int(cols))
    packed_bytes = r * ((c + 1) // 2)
    n_blk = (c + int(block_size) - 1) // int(block_size)
    scale_bytes = r * n_blk * (1 if scale_dtype == "e8m0" else 4)
    return float(weight_bytes_per_param) + float(packed_bytes + scale_bytes) / float(r * c)


def apply_clamped_muon2f_pre_ortho(
    mat: torch.Tensor,
    v_row_prev: torch.Tensor | None,
    v_col_prev: torch.Tensor | None,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
    rel_floor: float = MUON2F_REL_VAR_FLOOR_DEFAULT,
    max_gain: float = MUON2F_MAX_GAIN_DEFAULT,
    v_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamped pre-ortho row/col EMA whitening (`rel_floor >= 0.01 * mean(v)`, `gain <= 4.0`)."""
    validate_normuon_mode_config("bi_pre", rel_floor=rel_floor, max_gain=max_gain)
    m32 = mat.to(dtype=torch.float32)
    vr_m = m32.square().mean(dim=-1, keepdim=True)
    vc_m = m32.square().mean(dim=-2, keepdim=True)
    vr = (1.0 - float(beta2)) * vr_m if v_row_prev is None else (float(beta2) * v_row_prev.to(device=m32.device, dtype=torch.float32) + (1.0 - float(beta2)) * vr_m)  # fmt: skip
    vc = (1.0 - float(beta2)) * vc_m if v_col_prev is None else (float(beta2) * v_col_prev.to(device=m32.device, dtype=torch.float32) + (1.0 - float(beta2)) * vc_m)  # fmt: skip
    v_bar = torch.clamp(vr.mean(), min=float(eps))
    g_r = torch.clamp(torch.sqrt(v_bar / (vr + float(rel_floor) * v_bar)), min=1.0 / float(max_gain), max=float(max_gain))
    g_c = torch.clamp(torch.sqrt(v_bar / (vc + float(rel_floor) * v_bar)), min=1.0 / float(max_gain), max=float(max_gain))
    return (m32 * g_r * g_c).to(dtype=mat.dtype), vr.to(dtype=v_dtype), vc.to(dtype=v_dtype)


def _pack_signed_i4_nibbles(q_i8: torch.Tensor) -> torch.Tensor:
    rows, cols = int(q_i8.shape[0]), int(q_i8.shape[1])
    u4 = torch.clamp(q_i8.to(torch.int16) + 7, 0, 14).to(torch.uint8)
    if cols % 2 != 0:
        u4 = torch.nn.functional.pad(u4, (0, 1), value=7)
    pairs = u4.view(rows, -1, 2)
    return (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).contiguous()


def _unpack_signed_i4_nibbles(packed_u8: torch.Tensor, cols: int) -> torch.Tensor:
    rows = int(packed_u8.shape[0])
    lo = (packed_u8 & 0x0F).to(torch.int16) - 7
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 7
    return torch.stack((lo, hi), dim=-1).reshape(rows, -1)[:, :cols].to(torch.float32)


def _compute_4bit_block_scales(
    amax: torch.Tensor, scale_dtype: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_zero = amax == 0.0
    if scale_dtype == "e8m0":
        e8_u8, s_eff = encode_f32_to_e8m0(torch.where(is_zero, torch.ones_like(amax), amax))
        return is_zero, torch.where(is_zero, torch.zeros_like(e8_u8), e8_u8), torch.where(is_zero, torch.ones_like(s_eff), s_eff / MUON_4BIT_QMAX)
    return is_zero, torch.where(is_zero, torch.zeros_like(amax), amax), torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / MUON_4BIT_QMAX, min=1e-38))


def quantize_muon_4bit_block128(
    m_f32: torch.Tensor,
    *,
    scale_dtype: str = "e8m0",
    block_size: int = MUON_4BIT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D FP32 momentum into packed signed 4-bit nibbles `[-7, 7]` + block-128 scale."""
    if m_f32.ndim != 2:
        raise ValueError(f"quantize_muon_4bit_block128 expects 2D tensor, got {tuple(m_f32.shape)}")
    if scale_dtype not in VALID_4BIT_SCALE_DTYPES:
        raise ValueError(f"Unsupported scale_dtype={scale_dtype!r}; expected one of {VALID_4BIT_SCALE_DTYPES}.")
    rows, cols = int(m_f32.shape[0]), int(m_f32.shape[1])
    n_blk = (cols + int(block_size) - 1) // int(block_size)
    pad = n_blk * int(block_size) - cols
    m_blk = (torch.nn.functional.pad(m_f32.to(torch.float32), (0, pad)) if pad else m_f32.to(torch.float32)).view(rows, n_blk, int(block_size))  # fmt: skip
    is_zero, s_store, step = _compute_4bit_block_scales(m_blk.abs().amax(dim=-1), scale_dtype)
    q_blk = torch.where(
        is_zero.unsqueeze(-1),
        torch.zeros_like(m_blk),
        torch.clamp(torch.round(m_blk / step.unsqueeze(-1)), -MUON_4BIT_QMAX, MUON_4BIT_QMAX),
    )
    return _pack_signed_i4_nibbles(q_blk.reshape(rows, n_blk * int(block_size))[:, :cols].to(torch.int8)), s_store.contiguous()


def dequantize_muon_4bit_block128(
    m_q_u8: torch.Tensor,
    m_scale: torch.Tensor,
    cols: int,
    *,
    scale_dtype: str = "e8m0",
    block_size: int = MUON_4BIT_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize packed 4-bit block-128 momentum `(m_q_u8, m_scale)` back to FP32 `[rows, cols]`."""
    rows, bs = int(m_q_u8.shape[0]), int(block_size)
    n_blk = int(m_scale.shape[1])
    pad = n_blk * bs - int(cols)
    q_f32 = _unpack_signed_i4_nibbles(m_q_u8, int(cols))
    q_pad = torch.nn.functional.pad(q_f32, (0, pad)) if pad else q_f32
    if scale_dtype == "e8m0" or m_scale.dtype == torch.uint8:
        s_f32 = torch.where(m_scale == 0, torch.zeros_like(m_scale, dtype=torch.float32), decode_e8m0_to_f32(m_scale))
    else:
        s_f32 = m_scale.to(dtype=torch.float32)
    step = s_f32 / MUON_4BIT_QMAX
    return (q_pad.view(rows, n_blk, bs) * step.view(rows, n_blk, 1)).reshape(rows, n_blk * bs)[:, :cols].contiguous()


def estimate_mp_noise_radius_from_scales(
    m_scale: torch.Tensor,
    rows: int,
    cols: int,
    *,
    scale_dtype: str = "e8m0",
    qmax: float = MUON_4BIT_QMAX,
) -> torch.Tensor:
    """Analytical Marchenko-Pastur noise radius `sqrt(mean((s_b / qmax)^2) / 12) * (sqrt(m) + sqrt(n))`."""
    if scale_dtype == "e8m0" or m_scale.dtype == torch.uint8:
        s_f32 = torch.where(m_scale == 0, torch.zeros_like(m_scale, dtype=torch.float32), decode_e8m0_to_f32(m_scale))
    else:
        s_f32 = m_scale.to(dtype=torch.float32)
    sigma_q = torch.sqrt(torch.clamp((s_f32 / float(qmax)).square().mean() / 12.0, min=0.0))
    return sigma_q * (math.sqrt(float(max(1, int(rows)))) + math.sqrt(float(max(1, int(cols)))))


def muon_4bit_momentum_prepare(
    g: torch.Tensor,
    m_q_u8: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    is_first: bool = False,
    scale_dtype: str = "e8m0",
    block_size: int = MUON_4BIT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update packed 4-bit block-128 momentum in-place and return `(upd_bf16, sigma_mp_f32)`."""
    rows, cols = int(g.shape[0]), int(g.shape[1])
    g_f32, b = g.detach().to(torch.float32), float(beta)
    m_prev = torch.zeros_like(g_f32) if is_first else dequantize_muon_4bit_block128(m_q_u8, m_scale, cols, scale_dtype=scale_dtype, block_size=block_size)  # fmt: skip
    m_new = b * m_prev + (1.0 - b) * g_f32
    mq_n, ms_n = quantize_muon_4bit_block128(m_new, scale_dtype=scale_dtype, block_size=block_size)
    m_q_u8.copy_(mq_n.to(device=m_q_u8.device))
    m_scale.copy_(ms_n.to(device=m_scale.device, dtype=m_scale.dtype))
    sigma_mp = estimate_mp_noise_radius_from_scales(ms_n, rows, cols, scale_dtype=scale_dtype)
    upd = (1.0 - b) * g_f32 + b * m_new if nesterov else m_new
    out_bf16.copy_(upd.to(device=out_bf16.device, dtype=out_bf16.dtype))
    return out_bf16, sigma_mp


def _damped_pe_gram_fp32(
    x0: torch.Tensor,
    lam_tilde: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
    *,
    syrk_mode: str | None = None,
) -> torch.Tensor:
    """Single-SYRK FP32 Gram polynomial recurrence `T_5 @ X_0` (saves FLOPs on rectangular MLPs)."""
    b_sz, s_dim = int(x0.shape[0]), int(x0.shape[1])
    inv_z = torch.rsqrt(1.0 + lam_tilde.square())
    eye = torch.eye(s_dim, dtype=torch.float32, device=x0.device).unsqueeze(0).expand(b_sz, s_dim, s_dim)
    h_k = syrk_gram(x0, tall=False, mode=syrk_mode).to(torch.float32) * (inv_z * inv_z) + (lam_tilde * inv_z).square() * eye
    t_acc = eye.clone()
    for c in coeffs:
        p_k = c[0] * eye + c[1] * h_k + c[2] * torch.bmm(h_k, h_k)
        t_acc = torch.bmm(p_k, t_acc)
        h_k = torch.bmm(torch.bmm(p_k, h_k), p_k)
    return torch.bmm(t_acc, x0.to(torch.float32) * inv_z).to(dtype=w_dt)


def _normalize_lambda_batch(
    val: float | torch.Tensor, b_sz: int, dev: torch.device
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        if t.numel() == 1:
            t = t.expand(b_sz)
        if t.numel() != b_sz:
            raise ValueError(f"Expected damping batch length {b_sz} or 1, got {t.numel()}.")
        return t.view(b_sz, 1, 1)
    return torch.full((b_sz, 1, 1), _check_finite_float(val, "damping"), dtype=torch.float32, device=dev)


def _resolve_damped_lambda_tilde(
    alpha_tot: torch.Tensor,
    raw_lambda: float | torch.Tensor | None,
    damping_tilde: float | torch.Tensor | None,
    c_lambda: float,
) -> torch.Tensor:
    b_sz = int(alpha_tot.shape[0])
    if damping_tilde is not None:
        return torch.clamp(_normalize_lambda_batch(damping_tilde, b_sz, alpha_tot.device), min=0.0)
    if raw_lambda is not None:
        return torch.clamp(alpha_tot * c_lambda * _normalize_lambda_batch(raw_lambda, b_sz, alpha_tot.device), min=0.0)
    return torch.zeros((b_sz, 1, 1), dtype=torch.float32, device=alpha_tot.device)


def _dispatch_damped_pe_solver(
    work: torch.Tensor,
    raw_lambda: float | torch.Tensor | None,
    damping_tilde: float | torch.Tensor | None,
    cl: float,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
    sv: str,
    syrk_mode: str | None,
) -> torch.Tensor:
    buf_g = torch.empty((int(work.shape[0]), int(work.shape[1]), int(work.shape[1])), dtype=w_dt, device=work.device)
    x0, g0, alpha_tot = schatten4_prenorm_and_gram0_with_alpha(
        work, w_dt, is_pe=True, buf_x=torch.empty(work.shape, dtype=w_dt, device=work.device), buf_g=buf_g, syrk_mode=syrk_mode,
    )
    if sv == "xaug_bf16" and raw_lambda is None and damping_tilde is None:
        return pe_loop_reuse_gram0(x0, g0, coeffs, w_dt, buf_g=buf_g, syrk_mode=syrk_mode)
    lam = _resolve_damped_lambda_tilde(alpha_tot, raw_lambda, damping_tilde, cl)
    if sv == "xaug_bf16":
        return damped_pe_loop_reuse_gram0(x0, g0, lam, coeffs, w_dt, buf_g=buf_g, syrk_mode=syrk_mode)
    return _damped_pe_gram_fp32(x0, lam, coeffs, w_dt, syrk_mode=syrk_mode)


def damped_polar_express_3d(
    mats: torch.Tensor,
    *,
    raw_lambda: float | torch.Tensor | None = None,
    damping_tilde: float | torch.Tensor | None = None,
    c_lambda: float = 1.0,
    variant: str = "paper_v5_1p01_unbuffered_last",
    steps: int = 5,
    work_dtype: torch.dtype | str = torch.bfloat16,
    solver: str = "xaug_bf16",
    syrk_mode: str | None = None,
) -> torch.Tensor:
    """Scale-decoupled spectral-damped Polar Express (`xaug_bf16` or `gram_fp32`, forbids BF16 Gram)."""
    if mats.ndim != 3 or mats.dtype == torch.float16:
        raise ValueError(f"Expected 3D non-float16 tensor, got {tuple(mats.shape)} {mats.dtype}")
    _, cl, sv = validate_damped_4bit_config(c_lambda=c_lambda, damped_solver=solver)
    w_dt = validate_ortho_dtype(work_dtype)
    coeffs = resolve_polar_express_coeffs_strict(variant, int(steps), POLAR_EXPRESS_COEFFS)
    work = mats.transpose(1, 2) if int(mats.shape[1]) > int(mats.shape[2]) else mats
    y = _dispatch_damped_pe_solver(work, raw_lambda, damping_tilde, cl, coeffs, w_dt, sv, syrk_mode)
    return (y.transpose(1, 2) if int(mats.shape[1]) > int(mats.shape[2]) else y).to(dtype=mats.dtype).contiguous()


def damped_polar_express_2d(
    mat: torch.Tensor,
    *,
    raw_lambda: float | torch.Tensor | None = None,
    damping_tilde: float | torch.Tensor | None = None,
    c_lambda: float = 1.0,
    variant: str = "paper_v5_1p01_unbuffered_last",
    steps: int = 5,
    work_dtype: torch.dtype | str = torch.bfloat16,
    solver: str = "xaug_bf16",
    syrk_mode: str | None = None,
) -> torch.Tensor:
    """2D wrapper for `damped_polar_express_3d`."""
    if mat.ndim != 2:
        raise ValueError(f"damped_polar_express_2d expects 2D tensor, got {tuple(mat.shape)}")
    return damped_polar_express_3d(
        mat.unsqueeze(0), raw_lambda=raw_lambda, damping_tilde=damping_tilde, c_lambda=c_lambda,
        variant=variant, steps=steps, work_dtype=work_dtype, solver=solver, syrk_mode=syrk_mode,
    ).squeeze(0)


def _alloc_4bit_state(opt: Any, p: torch.Tensor, g_loc: torch.Tensor, scale_dtype: str) -> dict[str, Any]:
    rows, cols = int(g_loc.shape[0]), int(g_loc.shape[1])
    packed_cols = (cols + 1) // 2
    n_blk = (cols + MUON_4BIT_BLOCK_SIZE - 1) // MUON_4BIT_BLOCK_SIZE
    s_dt = torch.uint8 if scale_dtype == "e8m0" else torch.float32
    st = {
        "step": 0,
        "m_q_4b": _wrap_row_state_dtensor(torch.full((rows, packed_cols), 0x77, dtype=torch.uint8, device=g_loc.device), p, is_scale=False),
        "m_scale_4b": _wrap_row_state_dtensor(torch.zeros((rows, n_blk), dtype=s_dt, device=g_loc.device), p, is_scale=True),
    }
    opt.muon_state[p] = st
    return st


def _bi_normuon_tilde_entry(
    o_loc: torch.Tensor, st: dict[str, Any], vc_m: torch.Tensor, b2: float, rel_floor: float, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    o32 = o_loc.to(torch.float32)
    vr_m = o32.square().mean(dim=-1, keepdim=True)
    vr_p, vc_p = st.get("normuon_v"), st.get("normuon_v_col")
    vr = (1.0 - b2) * vr_m if vr_p is None else (b2 * _unwrap_local(vr_p).to(device=o32.device, dtype=torch.float32) + (1.0 - b2) * vr_m)
    vc = (1.0 - b2) * vc_m if vc_p is None else (b2 * _unwrap_local(vc_p).to(device=o32.device, dtype=torch.float32) + (1.0 - b2) * vc_m)
    floor = torch.clamp(rel_floor * vc.mean(), min=eps)
    o_t = o32 * torch.clamp(vr, min=floor).rsqrt().sqrt() * torch.clamp(vc, min=floor).rsqrt().sqrt()
    return o_t, vr, vc, o32.square().sum(), o_t.square().sum()


def _finalize_bi_normuon_entry(
    opt: Any,
    entry: Any,
    tilde_pack: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    g_orig_i: torch.Tensor,
    g_tilde_i: torch.Tensor,
    v_dt: torch.dtype,
) -> Any:
    p, o_dt, eps = entry[2], entry[4].dtype, float(opt.normuon_eps)
    o_t, vr, vc = tilde_pack[0], tilde_pack[1], tilde_pack[2]
    scale = torch.sqrt(torch.clamp(g_orig_i, min=0.0)) / (torch.sqrt(torch.clamp(g_tilde_i, min=0.0)) + eps)
    opt.muon_state[p]["normuon_v"] = wrap_normuon_v_dtensor(vr.to(dtype=v_dt), p)
    opt.muon_state[p]["normuon_v_col"] = wrap_normuon_v_col_dtensor(vc.to(dtype=v_dt), p)
    return (*entry[:4], (o_t * scale).to(dtype=o_dt), *entry[5:])


class MuonDamped4BitState:
    """Encapsulated R1 (Bi-NorMuon / clamped Muon^2-F) and R2 (4-bit damped PE) state controller."""

    def __init__(self, *, use_normuon: bool = False) -> None:
        self.normuon_mode: str = "row" if use_normuon else "none"
        self.rel_floor: float = MUON2F_REL_VAR_FLOOR_DEFAULT
        self.max_gain: float = MUON2F_MAX_GAIN_DEFAULT
        self.normuon_beta2_override: float | None = None
        self.normuon_dtype_override: torch.dtype | None = None
        self.damped_4bit_enabled: bool = False
        self.scale_dtype_4bit: str = "e8m0"
        self.c_lambda: float = MUON_DAMPED_DEFAULT_C_LAMBDA
        self.damped_solver: str = "xaug_bf16"
        self._step_sigma_mp: dict[int, torch.Tensor] = {}

    def configure_normuon(
        self, opt: Any, mode: str = "bi_post", *, beta2: float | None = None,
        rel_floor: float = MUON2F_REL_VAR_FLOOR_DEFAULT,
        max_gain: float = MUON2F_MAX_GAIN_DEFAULT, dtype: str | None = None,
    ) -> None:
        m, rf, mg = validate_normuon_mode_config(mode, ortho_precond=opt.ortho_precond, rel_floor=rel_floor, max_gain=max_gain)
        if beta2 is not None:
            b2 = _check_finite_float(beta2, "beta2")
            if not (0.0 <= b2 < 1.0):
                raise ValueError(f"beta2 must be in [0, 1), got {b2!r}.")
            self.normuon_beta2_override = b2
        if dtype is not None:
            if dtype not in ("float32", "bfloat16"):
                raise ValueError(f"Unsupported normuon dtype={dtype!r}; expected 'float32' or 'bfloat16'.")
            self.normuon_dtype_override = torch.float32 if dtype == "float32" else torch.bfloat16
        self.normuon_mode, self.rel_floor, self.max_gain = m, rf, mg
        opt.use_normuon = m == "row"

    def configure_damped_4bit(
        self, opt: Any, enabled: bool = True, *, scale_dtype: str = "e8m0",
        c_lambda: float = MUON_DAMPED_DEFAULT_C_LAMBDA, damped_solver: str = "xaug_bf16",
        allow_experimental_4bit_ema: bool = False,
    ) -> None:
        if not bool(enabled):
            self.damped_4bit_enabled = False
            return
        sd, cl, sv = validate_damped_4bit_config(scale_dtype=scale_dtype, c_lambda=c_lambda, damped_solver=damped_solver, ortho_method=opt.ortho_method)
        if not isinstance(allow_experimental_4bit_ema, bool):
            raise TypeError(f"allow_experimental_4bit_ema must be a bool, got {type(allow_experimental_4bit_ema).__name__}.")
        if not allow_experimental_4bit_ema:
            raise ValueError("4-bit Muon momentum EMA is fail-closed by default (0/256 phase-transition failure audit); pass allow_experimental_4bit_ema=True to opt in.")
        warnings.warn("4-bit Muon momentum EMA is experimental (0/256 phase-transition failure audit).", UserWarning, stacklevel=2)
        self.damped_4bit_enabled, self.scale_dtype_4bit, self.c_lambda, self.damped_solver = True, sd, cl, sv

    def begin_step(self) -> None:
        self._step_sigma_mp.clear()

    def uses_custom_prepare(self) -> bool:
        return self.damped_4bit_enabled or self.normuon_mode == "bi_pre"

    def prepare_entry(
        self, opt: Any, p: torch.Tensor, g_loc: torch.Tensor, mom: float, nesterov: bool,
        *, out_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        if self.damped_4bit_enabled:
            upd_in, step_num = self._prepare_4bit_momentum(opt, p, g_loc, mom, nesterov, out_buf=out_buf)
        elif opt.muon_momentum_mode == "int8_block128":
            upd_in, step_num = opt._prepare_int8_momentum(p, g_loc, mom, nesterov, out_buf=out_buf)
        else:
            upd_in, step_num = opt._prepare_fp32_momentum(p, g_loc, mom, nesterov)
        if self.normuon_mode == "bi_pre":
            st = opt.muon_state.setdefault(p, {})
            b2 = opt.normuon_beta2 if self.normuon_beta2_override is None else self.normuon_beta2_override
            v_dt = opt.normuon_dtype if self.normuon_dtype_override is None else self.normuon_dtype_override
            upd_in, vr, vc = apply_clamped_muon2f_pre_ortho(
                upd_in, st.get("muon2f_v_row"), st.get("muon2f_v_col"),
                beta2=b2, eps=opt.normuon_eps, rel_floor=self.rel_floor, max_gain=self.max_gain, v_dtype=v_dt,
            )
            st["muon2f_v_row"], st["muon2f_v_col"] = wrap_normuon_v_dtensor(vr, p), wrap_normuon_v_col_dtensor(vc, p)
        return upd_in, step_num

    def _prepare_4bit_momentum(
        self, opt: Any, p: torch.Tensor, g_loc: torch.Tensor, mom: float, nesterov: bool,
        *, out_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        st = opt.muon_state.get(p)
        if st is None or "m_q_4b" not in st:
            st = _alloc_4bit_state(opt, p, g_loc, self.scale_dtype_4bit)
        if is_xla_device(g_loc.device):
            is_first = not bool(st.get("_xla_inited", False))
            st["_xla_inited"], step_num = True, (1 if is_first else 2)
        else:
            step_num = int(st.get("step", 0)) + 1
            st["step"], is_first = step_num, (step_num == 1)
        upd_in = torch.empty(g_loc.shape, dtype=torch.bfloat16, device=g_loc.device) if out_buf is None else out_buf
        upd_in, sigma_mp = muon_4bit_momentum_prepare(
            g_loc, _unwrap_local(st["m_q_4b"]), _unwrap_local(st["m_scale_4b"]), upd_in,
            beta=mom, nesterov=nesterov, is_first=is_first, scale_dtype=self.scale_dtype_4bit,
        )
        self._step_sigma_mp[id(p)] = sigma_mp
        return upd_in, step_num

    def run_damped_ortho(
        self, opt: Any, entries: list[Any], rms_out: dict[int, float] | None
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor | None]] | None:
        if not self.damped_4bit_enabled:
            return None
        steps = int(entries[0][0].get("ns_steps", 5))
        out: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        for e in entries:
            p, upd = e[2], e[4]
            sharded = hasattr(p, "device_mesh") and hasattr(p, "placements") and any(type(pl).__name__ == "Shard" for pl in p.placements)
            o_full = damped_polar_express_2d(
                _dt_to_full(upd, p) if sharded else upd,
                raw_lambda=self._step_sigma_mp.get(id(p), 0.0), c_lambda=self.c_lambda,
                variant=opt.polar_express_variant, steps=steps, work_dtype=opt.ortho_work_dtype, solver=self.damped_solver,
            )
            _record_rms(p, o_full, rms_out, None)
            out[id(p)] = (_full_to_local(o_full, p) if sharded else o_full.contiguous(), None)
        return out

    def apply_post_ortho(self, opt: Any, out_entries: list[Any]) -> list[Any]:
        if self.normuon_mode != "bi_post" or not out_entries:
            return out_entries
        b2 = opt.normuon_beta2 if self.normuon_beta2_override is None else self.normuon_beta2_override
        v_dt = opt.normuon_dtype if self.normuon_dtype_override is None else self.normuon_dtype_override
        params = [e[2] for e in out_entries]
        packs = [
            _bi_normuon_tilde_entry(e[4], opt.muon_state.setdefault(e[2], {}), vc_m, b2, self.rel_floor, float(opt.normuon_eps))
            for e, vc_m in zip(out_entries, reduce_packed_bi_normuon_col_means(params, [e[4] for e in out_entries]), strict=True)
        ]
        g_orig, g_tilde = reduce_packed_norm_sq_scalars([t[3] for t in packs], [t[4] for t in packs], params)
        return [_finalize_bi_normuon_entry(opt, out_entries[i], packs[i], g_orig[i], g_tilde[i], v_dt) for i in range(len(out_entries))]

    def build_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        if self.normuon_mode in ("bi_post", "bi_pre"):
            meta["normuon_mode"] = self.normuon_mode
        if self.damped_4bit_enabled:
            meta["damped_4bit_enabled"] = True
            meta["damped_4bit_scale_dtype"] = self.scale_dtype_4bit
            meta["damped_4bit_solver"] = self.damped_solver
        return meta

    def validate_meta(self, meta: dict[str, Any]) -> None:
        cur = self.build_meta()
        for key in ("normuon_mode", "damped_4bit_enabled", "damped_4bit_scale_dtype", "damped_4bit_solver"):
            if (key in cur or key in meta) and cur.get(key) != meta.get(key):
                raise ValueError(f"Checkpoint zipsr_muon_meta mismatch on {key!r}: checkpoint={meta.get(key)!r} vs optimizer={cur.get(key)!r}")


__all__ = [
    "MUON2F_MAX_GAIN_DEFAULT", "MUON2F_REL_VAR_FLOOR_DEFAULT", "MUON_4BIT_BLOCK_SIZE",
    "MUON_4BIT_QMAX", "MUON_DAMPED_DEFAULT_C_LAMBDA", "MuonDamped4BitState",
    "VALID_4BIT_SCALE_DTYPES", "VALID_DAMPED_SOLVERS", "VALID_NORMUON_MODES",
    "apply_bi_normuon_post_ortho_local", "apply_clamped_muon2f_pre_ortho",
    "compute_bi_normuon_col_allreduce_bytes", "compute_bi_normuon_extra_bytes_per_param",
    "compute_muon_4bit_bytes_per_param", "damped_polar_express_2d", "damped_polar_express_3d",
    "dequantize_muon_4bit_block128", "estimate_mp_noise_radius_from_scales",
    "muon_4bit_momentum_prepare", "quantize_muon_4bit_block128",
    "validate_damped_4bit_config", "validate_normuon_mode_config",
]
