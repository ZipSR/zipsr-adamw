# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Shared IEEE-exact scalar Triton helpers used by addressing shells and `emb_rowv`."""

from __future__ import annotations

from typing import Any

import torch

from .backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, tl
from .nv_noftz_math import nv_add_rn, nv_div_rn, nv_sqrt_rn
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


@_triton_jit
def _canonical_tree_sum_128(x, NV_NOFTZ_PTX: tl.constexpr = False):
    """6-level width-invariant binary tree sum over 128 non-negative FP32 values."""
    a, b = tl.split(tl.reshape(x, (64, 2)))
    s = nv_add_rn(a, b, NV_NOFTZ_PTX)
    a, b = tl.split(tl.reshape(s, (32, 2)))
    s = nv_add_rn(a, b, NV_NOFTZ_PTX)
    a, b = tl.split(tl.reshape(s, (16, 2)))
    s = nv_add_rn(a, b, NV_NOFTZ_PTX)
    a, b = tl.split(tl.reshape(s, (8, 2)))
    s = nv_add_rn(a, b, NV_NOFTZ_PTX)
    a, b = tl.split(tl.reshape(s, (4, 2)))
    s = nv_add_rn(a, b, NV_NOFTZ_PTX)
    a, b = tl.split(tl.reshape(s, (2, 2)))
    s = nv_add_rn(a, b, NV_NOFTZ_PTX)
    return tl.sum(s, axis=0)


@_triton_jit
def _carry_stack_push(
    b, c_sum, t0, t1, t2, t3, t4, t5, t6, t7, t8, NV_NOFTZ_PTX: tl.constexpr = False,
):
    """Push one block sum into the 9-register binary carry-stack balanced tree."""
    bi = b & 255
    b0 = (bi & 1) == 0
    t0, c_sum = tl.where(b0, c_sum, 0.0), tl.where(b0, 0.0, nv_add_rn(t0, c_sum, NV_NOFTZ_PTX))
    a1, b1 = (bi & 1) != 0, ((bi & 1) != 0) & ((bi & 2) == 0)
    t1, c_sum = tl.where(b1, c_sum, tl.where(a1, 0.0, t1)), tl.where(b1, 0.0, tl.where(a1, nv_add_rn(t1, c_sum, NV_NOFTZ_PTX), c_sum))
    a2, b2 = (bi & 3) == 3, ((bi & 3) == 3) & ((bi & 4) == 0)
    t2, c_sum = tl.where(b2, c_sum, tl.where(a2, 0.0, t2)), tl.where(b2, 0.0, tl.where(a2, nv_add_rn(t2, c_sum, NV_NOFTZ_PTX), c_sum))
    a3, b3 = (bi & 7) == 7, ((bi & 7) == 7) & ((bi & 8) == 0)
    t3, c_sum = tl.where(b3, c_sum, tl.where(a3, 0.0, t3)), tl.where(b3, 0.0, tl.where(a3, nv_add_rn(t3, c_sum, NV_NOFTZ_PTX), c_sum))
    a4, b4 = (bi & 15) == 15, ((bi & 15) == 15) & ((bi & 16) == 0)
    t4, c_sum = tl.where(b4, c_sum, tl.where(a4, 0.0, t4)), tl.where(b4, 0.0, tl.where(a4, nv_add_rn(t4, c_sum, NV_NOFTZ_PTX), c_sum))
    a5, b5 = (bi & 31) == 31, ((bi & 31) == 31) & ((bi & 32) == 0)
    t5, c_sum = tl.where(b5, c_sum, tl.where(a5, 0.0, t5)), tl.where(b5, 0.0, tl.where(a5, nv_add_rn(t5, c_sum, NV_NOFTZ_PTX), c_sum))
    a6, b6 = (bi & 63) == 63, ((bi & 63) == 63) & ((bi & 64) == 0)
    t6, c_sum = tl.where(b6, c_sum, tl.where(a6, 0.0, t6)), tl.where(b6, 0.0, tl.where(a6, nv_add_rn(t6, c_sum, NV_NOFTZ_PTX), c_sum))
    a7, b7 = (bi & 127) == 127, ((bi & 127) == 127) & ((bi & 128) == 0)
    t7, c_sum = tl.where(b7, c_sum, tl.where(a7, 0.0, t7)), tl.where(b7, 0.0, tl.where(a7, nv_add_rn(t7, c_sum, NV_NOFTZ_PTX), c_sum))
    t8 = tl.where(bi == 255, nv_add_rn(t8, c_sum, NV_NOFTZ_PTX), t8)
    return t0, t1, t2, t3, t4, t5, t6, t7, t8


def can_use_widevec_step(
    widevec_block_elems: int, n_blk: int, bpp: int, epilogue: int,
    tensors_256: tuple[torch.Tensor, ...], tensors_32: tuple[torch.Tensor, ...],
    *, is_moe3d: bool = False, has_dirty_bitmap: bool = False, has_elem_offsets: bool = False,
    device: torch.device | str | None = None,
) -> bool:
    """Return True iff wide-vector 1D coalesced kernel alignment and mode guards all hold."""
    w = int(widevec_block_elems)
    if w not in (1024, 2048, 4096) or int(epilogue) not in (0, 3):
        return False
    eff_dev = torch.device(device) if device is not None else (tensors_256[0].device if tensors_256 else None)
    if eff_dev is not None and eff_dev.type == "cuda" and getattr(torch.version, "hip", None) is None and w > 2048:
        return False
    if is_moe3d or has_dirty_bitmap or has_elem_offsets:
        return False
    n_micro = w // 128
    if int(n_blk) < n_micro or int(bpp) < n_micro or (int(bpp) % n_micro) != 0:
        return False
    return all((t.data_ptr() % 256) == 0 for t in tensors_256) and all((t.data_ptr() % 32) == 0 for t in tensors_32)


def _build_extra_launch_kw(
    num_warps: int, num_stages: int, maxnreg: int, waves_per_eu: int, launch_pdl: bool = False,
    enable_reflect_ftz: bool | None = None, enable_fp_fusion: bool | None = None,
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
    if enable_fp_fusion is not None:
        extra_kw["enable_fp_fusion"] = enable_fp_fusion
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
