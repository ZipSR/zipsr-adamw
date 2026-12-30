# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Shared IEEE-exact scalar Triton helpers used by addressing shells and `emb_rowv`."""

from __future__ import annotations

from typing import Any

import torch

from .backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, tl
from .nv_noftz_math import nv_div_rn, nv_sqrt_rn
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
def _resolve_one_m_betas(b1_f, b2_f, one_m_beta1, one_m_beta2):
    z0 = tl.zeros((), dtype=tl.float32)
    om1_a, om2_a = z0 + one_m_beta1, z0 + one_m_beta2
    return (
        tl.where(om1_a >= 0.0, om1_a, 1.0 - b1_f).to(tl.float32),
        tl.where(om2_a >= 0.0, om2_a, 1.0 - b2_f).to(tl.float32),
    )


@_triton_jit
def _compute_bias_correction_rt(step_f, b1_f, b2_f, NV_NOFTZ_PTX: tl.constexpr = False):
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
    inv_sbc2_f = nv_div_rn(1.0, nv_sqrt_rn(tl.maximum(1.0 - b2_pow, 1e-30), NV_NOFTZ_PTX), NV_NOFTZ_PTX)
    return bc1_f, nv_div_rn(1.0, bc1_f, NV_NOFTZ_PTX), inv_sbc2_f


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
    monitor_row_ptr, monitor_cnt_ptr, mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum,
    NV_NOFTZ_PTX: tl.constexpr = False,
):
    if mon_valid_sum > 0.0:
        tl.atomic_add(monitor_row_ptr + 0, nv_div_rn(mon_sub_sum, mon_valid_sum, NV_NOFTZ_PTX))
        tl.atomic_add(monitor_cnt_ptr + 0, 1.0)
        tl.atomic_add(monitor_row_ptr + 1, nv_div_rn(mon_caut_sum, mon_valid_sum, NV_NOFTZ_PTX))
        tl.atomic_add(monitor_cnt_ptr + 1, 1.0)
        tl.atomic_add(monitor_row_ptr + 8, nv_div_rn(mon_flip_sum, mon_valid_sum, NV_NOFTZ_PTX))
        tl.atomic_add(monitor_cnt_ptr + 8, 1.0)
        tl.atomic_add(monitor_row_ptr + 11, nv_div_rn(mon_rho_sum, mon_valid_sum, NV_NOFTZ_PTX))
        tl.atomic_add(monitor_cnt_ptr + 11, 1.0)


_HAS_TRITON_OP = hasattr(torch.library, "triton_op") and hasattr(torch.library, "wrap_triton")
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")


def _wrap_launch(kernel_fn: Any) -> Any:
    return torch.library.wrap_triton(kernel_fn) if _HAS_TRITON_OP else kernel_fn


def _build_extra_launch_kw(
    num_warps: int, num_stages: int, maxnreg: int, waves_per_eu: int, launch_pdl: bool = False,
    enable_reflect_ftz: bool | None = None,
) -> dict[str, Any]:
    extra_kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if maxnreg > 0:
        extra_kw["maxnreg"] = maxnreg
    if waves_per_eu > 0:
        extra_kw["waves_per_eu"] = waves_per_eu
    if launch_pdl:
        extra_kw["launch_pdl"] = True
    if enable_reflect_ftz is not None:
        extra_kw["enable_reflect_ftz"] = enable_reflect_ftz
    return extra_kw


def _register_triton_or_custom_op(specs: list[tuple[str, Any, tuple[str, ...], Any]]) -> str:
    ns = getattr(torch.ops, "zipsr_adamw", None)
    if all(hasattr(ns, name.split("::", 1)[1]) for name, _, _, _ in specs):
        return "triton_op" if (_HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE) else "custom_op"
    if _HAS_TRITON_OP and TRITON_ZIPSR_AVAILABLE:
        try:
            for name, fn, mutates, _fake in specs:
                torch.library.triton_op(name, fn, mutates_args=mutates)
            return "triton_op"
        except Exception:
            pass
    if _HAS_CUSTOM_OP:
        try:
            for name, fn, mutates, fake in specs:
                op = torch.library.custom_op(name, fn, mutates_args=mutates)
                op.register_fake(fake)
            return "custom_op"
        except Exception:
            pass
    return "eager"


_SINGLE_MUT = ("p", "m_q", "m_scale", "v_q", "v_scale", "kahan")
_MOE_MUT = ("p_2d", "m_q", "m_scale", "v_q", "v_scale", "kahan_arg", "monitor_row", "monitor_cnt")


def register_default_shell_ops(
    step_single_impl: Any, step_single_captured_impl: Any, step_moe3d_captured_impl: Any
) -> tuple[str, str]:
    """Register `step_single`, `step_single_captured`, and `step_moe3d_captured` ops."""
    single_mode = _register_triton_or_custom_op(
        [
            ("zipsr_adamw::step_single", step_single_impl, _SINGLE_MUT, lambda p, g, m_q, m_scale, v_q, v_scale, kahan, lr_scale_t, packed_tbl, sqrt_pair_u64, lr, step_counter, beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program, is_first_step, weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds, has_lr_scale, num_warps, num_stages, maxnreg, lut_cache_mod=".ca", waves_per_eu=-1, m_codebook=0, cautious_max_scale=0.0, tile_rows=1: None),
            ("zipsr_adamw::step_single_captured", step_single_captured_impl, _SINGLE_MUT, lambda p, g, m_q, m_scale, v_q, v_scale, kahan, lr_scale_t, packed_tbl, sqrt_pair_u64, lr_t, step_t, beta1, beta2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed, blocks_per_program, weight_mode, use_cautious, m_stochastic, use_l1_lut, philox_rounds, has_lr_scale, num_warps, num_stages, maxnreg, lut_cache_mod=".ca", waves_per_eu=-1, m_codebook=0, cautious_max_scale=0.0, tile_rows=1: None),
        ]
    )  # fmt: skip
    moe_mode = _register_triton_or_custom_op(
        [
            ("zipsr_adamw::step_moe3d_captured", step_moe3d_captured_impl, _MOE_MUT, lambda p_2d, g_2d, m_q, m_scale, v_q, v_scale, kahan_arg, active_mask, expert_steps, id_map_arg, lr_scale_t, lr_t, packed_tbl, sqrt_pair_u64, monitor_row, monitor_cnt, expert_numel, blocks_per_expert, beta1, beta2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed_i64, blocks_per_program, weight_mode, use_cautious, m_stochastic, use_l1_lut, has_active_mask, has_lr_scale, has_monitor, philox_rounds, lut_cache_mod, num_warps, num_stages, maxnreg=-1, waves_per_eu=-1, m_codebook=0, cautious_max_scale=0.0: None),
        ]
    )  # fmt: skip
    return single_mode, moe_mode
