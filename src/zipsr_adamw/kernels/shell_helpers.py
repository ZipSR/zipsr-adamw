# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Shared IEEE-exact scalar Triton helpers used by addressing shells and `emb_rowv`."""

from __future__ import annotations

from typing import Any

import torch

from .backend import _triton_jit, tl
from .triton_adamw.quant_helpers import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_FP8_MXFP8,
    EPILOGUE_MONITOR,
    EPILOGUE_NONE,
    EPILOGUE_TARGET_EMA,
)

_VALID_EPILOGUES: frozenset[int] = frozenset(
    {
        EPILOGUE_NONE,
        EPILOGUE_FP8_MXFP8,
        EPILOGUE_TARGET_EMA,
        EPILOGUE_MONITOR,
        EPILOGUE_DIRTY_XOR_DELTA,
    }
)


def check_epilogue_supported(epilogue: int) -> None:
    """Validate `epilogue` constant (`0..4`)."""
    if int(epilogue) not in _VALID_EPILOGUES:
        raise ValueError(
            f"Unsupported EPILOGUE={int(epilogue)}; expected one of {sorted(_VALID_EPILOGUES)}."
        )


@_triton_jit
def _compute_bias_correction_rt(step_f, b1_f, b2_f):
    n_st = step_f.to(tl.int64)
    b1_pow, b1_cur, rem1 = tl.full((), 1.0, dtype=tl.float32), b1_f, n_st
    b2_pow, b2_cur, rem2 = tl.full((), 1.0, dtype=tl.float32), b2_f, n_st
    for _bi in tl.static_range(32):
        b1_pow = tl.where((rem1 & 1) != 0, b1_pow * b1_cur, b1_pow)
        b2_pow = tl.where((rem2 & 1) != 0, b2_pow * b2_cur, b2_pow)
        b1_cur = b1_cur * b1_cur
        b2_cur = b2_cur * b2_cur
        rem1 = rem1 >> 1
        rem2 = rem2 >> 1
    b1_pow = tl.where(b1_f > 0.0, b1_pow, 0.0)
    b2_pow = tl.where(b2_f > 0.0, b2_pow, 0.0)
    bc1_f = tl.maximum(1.0 - b1_pow, 1e-30)
    inv_sbc2_f = tl.div_rn(1.0, tl.sqrt_rn(tl.maximum(1.0 - b2_pow, 1e-30)))
    return bc1_f, tl.div_rn(1.0, bc1_f), inv_sbc2_f


@_triton_jit
def _validate_lr_and_scale(
    lr, lr_ptr, lr_scale_ptr, HAS_LR_PTR: tl.constexpr, HAS_LR_SCALE: tl.constexpr
):
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    ls_f = (
        tl.load(lr_scale_ptr).to(tl.float32) if HAS_LR_SCALE else tl.full((), 1.0, dtype=tl.float32)
    )
    ls_ok = ((ls_f == ls_f) & (ls_f > 0.0) & (ls_f < flt_max_f)) if HAS_LR_SCALE else True
    lr_f = tl.load(lr_ptr).to(tl.float32) if HAS_LR_PTR else lr.to(tl.float32)
    eff_lr_f = lr_f * ls_f
    do_step = (
        ls_ok
        & (lr_f == lr_f)
        & (lr_f >= 0.0)
        & (tl.abs(lr_f) < flt_max_f)
        & (eff_lr_f == eff_lr_f)
        & (eff_lr_f >= 0.0)
        & (tl.abs(eff_lr_f) < flt_max_f)
    )
    return do_step, eff_lr_f


@_triton_jit
def _flush_monitor_epilogue(
    monitor_row_ptr, monitor_cnt_ptr, mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum
):
    if mon_valid_sum > 0.0:
        tl.atomic_add(monitor_row_ptr + 0, tl.div_rn(mon_sub_sum, mon_valid_sum))
        tl.atomic_add(monitor_cnt_ptr + 0, 1.0)
        tl.atomic_add(monitor_row_ptr + 1, tl.div_rn(mon_caut_sum, mon_valid_sum))
        tl.atomic_add(monitor_cnt_ptr + 1, 1.0)
        tl.atomic_add(monitor_row_ptr + 8, tl.div_rn(mon_flip_sum, mon_valid_sum))
        tl.atomic_add(monitor_cnt_ptr + 8, 1.0)
        tl.atomic_add(monitor_row_ptr + 11, tl.div_rn(mon_rho_sum, mon_valid_sum))
        tl.atomic_add(monitor_cnt_ptr + 11, 1.0)


_HAS_TRITON_OP = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")


def _wrap_launch(kernel_fn: Any) -> Any:
    return torch.library.wrap_triton(kernel_fn) if _HAS_TRITON_OP else kernel_fn


def _build_extra_launch_kw(
    num_warps: int, num_stages: int, maxnreg: int, waves_per_eu: int, launch_pdl: bool = False
) -> dict[str, Any]:
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    if launch_pdl:
        extra_kw["launch_pdl"] = True
    return extra_kw
