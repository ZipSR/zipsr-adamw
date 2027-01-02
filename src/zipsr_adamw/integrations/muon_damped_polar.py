# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Clamped Muon^2-F (`bi_pre`) curvature whitening and spectral-damped Polar Express."""
from __future__ import annotations

import math
from typing import Any

import torch

from ..core.primitives import unwrap_local as _unwrap_local
from .muon_ortho import (
    POLAR_EXPRESS_COEFFS,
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
from .muon_syrk_triton import syrk_gram

MUON_DAMPED_DEFAULT_C_LAMBDA: float = 1.5
MUON2F_REL_VAR_FLOOR_DEFAULT: float = 0.01
MUON2F_MAX_GAIN_DEFAULT: float = 4.0
VALID_NORMUON_MODES: tuple[str, ...] = ("none", "row", "bi_pre")
VALID_DAMPED_SOLVERS: tuple[str, ...] = ("xaug_bf16", "gram_fp32")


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


def validate_damped_polar_config(
    *,
    c_lambda: float = MUON_DAMPED_DEFAULT_C_LAMBDA,
    damped_solver: str = "xaug_bf16",
    ortho_method: str = "polar_express",
) -> tuple[float, str]:
    """Validate spectral-damped Polar Express config (forbids unwhitened BF16 Gram)."""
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
        raise ValueError(f"Damped Polar Express requires ortho_method='polar_express', got {ortho_method!r}.")
    return cl, sv


def compute_bi_normuon_extra_bytes_per_param(
    rows: int, cols: int, *, v_dtype: torch.dtype = torch.float32
) -> float:
    """Exact extra persistent bytes/2D-param for bidirectional row + column EMA vectors."""
    r, c = max(1, int(rows)), max(1, int(cols))
    item_b = 4 if v_dtype == torch.float32 else 2
    return float(item_b * (r + c)) / float(r * c)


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


def _damped_pe_gram_fp32(
    x0: torch.Tensor,
    lam_tilde: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
    *,
    syrk_mode: str | None = None,
) -> torch.Tensor:
    """Single-SYRK FP32 Gram polynomial recurrence `T_5 @ X_0`."""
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


def _normalize_lambda_batch(val: float | torch.Tensor, b_sz: int, dev: torch.device) -> torch.Tensor:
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
    cl, sv = validate_damped_polar_config(c_lambda=c_lambda, damped_solver=solver)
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


class MuonBiPreState:
    """Encapsulated clamped Muon^2-F (`bi_pre`) pre-orthogonal whitening state controller."""

    def __init__(self, *, use_normuon: bool = False) -> None:
        self.normuon_mode: str = "row" if use_normuon else "none"
        self.rel_floor: float = MUON2F_REL_VAR_FLOOR_DEFAULT
        self.max_gain: float = MUON2F_MAX_GAIN_DEFAULT
        self.normuon_beta2_override: float | None = None
        self.normuon_dtype_override: torch.dtype | None = None

    def configure_normuon(
        self, opt: Any, mode: str = "bi_pre", *, beta2: float | None = None,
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

    def uses_custom_prepare(self) -> bool:
        return self.normuon_mode == "bi_pre"

    def prepare_entry(
        self, opt: Any, p: torch.Tensor, g_loc: torch.Tensor, mom: float, nesterov: bool,
        *, out_buf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        if opt.muon_momentum_mode == "int8_block128":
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

    def build_meta(self) -> dict[str, Any]:
        return {"normuon_mode": self.normuon_mode} if self.normuon_mode == "bi_pre" else {}

    def validate_meta(self, meta: dict[str, Any]) -> None:
        cur = self.build_meta()
        for key in ("normuon_mode", "damped_4bit_enabled", "damped_4bit_scale_dtype", "damped_4bit_solver"):
            if (key in cur or key in meta) and cur.get(key) != meta.get(key):
                raise ValueError(f"Checkpoint zipsr_muon_meta mismatch on {key!r}: checkpoint={meta.get(key)!r} vs optimizer={cur.get(key)!r}")


__all__ = [
    "MUON2F_MAX_GAIN_DEFAULT", "MUON2F_REL_VAR_FLOOR_DEFAULT",
    "MUON_DAMPED_DEFAULT_C_LAMBDA", "MuonBiPreState",
    "VALID_DAMPED_SOLVERS", "VALID_NORMUON_MODES",
    "apply_clamped_muon2f_pre_ortho",
    "compute_bi_normuon_extra_bytes_per_param",
    "damped_polar_express_2d", "damped_polar_express_3d",
    "validate_damped_polar_config", "validate_normuon_mode_config",
]
