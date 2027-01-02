# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Clamped Muon^2-F (`bi_pre`) pre-orthogonal curvature whitening."""
from __future__ import annotations

import math
from typing import Any

import torch

from .muon_ortho import wrap_normuon_v_col_dtensor, wrap_normuon_v_dtensor

MUON2F_REL_VAR_FLOOR_DEFAULT: float = 0.01
MUON2F_MAX_GAIN_DEFAULT: float = 4.0
VALID_NORMUON_MODES: tuple[str, ...] = ("none", "row", "bi_pre")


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
    "MuonBiPreState", "VALID_NORMUON_MODES",
    "apply_clamped_muon2f_pre_ortho",
    "compute_bi_normuon_extra_bytes_per_param",
    "validate_normuon_mode_config",
]
