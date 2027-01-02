# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Three addressing shells (`Single`, `MultiTensor`, `MoE3D` + `MXFP8Dual`) over the single core.
All shells call `step_device._zipsr_adamw_block_step_device` with `tl.constexpr EPILOGUE`.
`EPILOGUE_DIRTY_XOR_DELTA = 4` supports `Single` & `MultiTensor` (BF16 modes 1/2/3, `m_codebook="nf4"`); `MoE3D` is fail-closed.
"""
from __future__ import annotations

import torch

from ..quant import ADAMW4BIT_BLOCK_SIZE
from .backend import _triton_jit, needs_nv_noftz_ptx, should_disable_fp_fusion, should_disable_reflect_ftz, tl, triton  # fmt: skip
from .nv_noftz_math import nv_div_rn
from .rocm_launch import iter_rocm_cta_chunks
from .shell_helpers import (
    _build_extra_launch_kw, _compute_bias_correction_rt, _flush_monitor_epilogue,
    _register_triton_or_custom_op, _resolve_one_m_betas, _validate_lr_and_scale,
    _wrap_launch, check_epilogue_supported, register_default_shell_ops,
)
from .triton_adamw.block_step import _zipsr_adamw_block_step_device
from .triton_adamw.quant_helpers import (
    EPILOGUE_DIRTY_XOR_DELTA as EPILOGUE_DIRTY_XOR_DELTA, EPILOGUE_FP8_MXFP8 as EPILOGUE_FP8_MXFP8,
    EPILOGUE_MONITOR as EPILOGUE_MONITOR, EPILOGUE_NONE as EPILOGUE_NONE,
    EPILOGUE_TARGET_EMA as EPILOGUE_TARGET_EMA, _f32_to_e8m0_rceil_triton, _swizzle_32_4_4_idx,
)
from .triton_adamw.tile2d_step import _zipsr_adamw_tile2d_step_device
from .triton_adamw.widevec_step import _zipsr_adamw_widevec_step_device


@_triton_jit
def zipsr_single_shell_kernel(
    p_ptr, g_ptr, m_q_ptr, m_scale_ptr, v_q_ptr, v_scale_ptr, kahan_ptr, packed_tbl_ptr,
    sqrt_pair_u64_ptr, n_elements, lr, lr_ptr, step_ptr, lr_scale_ptr, step_counter,
    beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay, eco_ef_gain, eco_ef_cap,
    base_seed, fp8_row_data_ptr=None, fp8_row_scale_ptr=None, amax_out_ptr=None, n_cols=1,
    tgt_ptr=None, tgt_kahan_ptr=None, tau=0.0, tau_ptr=None, monitor_row_ptr=None,
    monitor_cnt_ptr=None, BLOCKS_PER_PROGRAM: tl.constexpr = 8, IS_FIRST_STEP: tl.constexpr = False,
    WEIGHT_MODE: tl.constexpr = 1, USE_CAUTIOUS: tl.constexpr = True,
    M_STOCHASTIC: tl.constexpr = False, USE_L1_LUT: tl.constexpr = True,
    PHILOX_ROUNDS: tl.constexpr = 7, CAPTURED_TENSORS: tl.constexpr = False,
    HAS_LR_PTR: tl.constexpr = False, HAS_LR_SCALE: tl.constexpr = False,
    CAPTURED_STEP: tl.constexpr = False, LUT_CACHE_MOD: tl.constexpr = None,
    EPILOGUE: tl.constexpr = 0, FP8_SUBMODE: tl.constexpr = 0, SCALE_IS_INV: tl.constexpr = False,
    HAS_AMAX_OUT: tl.constexpr = False, TARGET_MODE: tl.constexpr = 0,
    M_CODEBOOK: tl.constexpr = 0, delta_desc_ptr=None,
    DELTA_MODE: tl.constexpr = 0, SWIZZLE_32_4_4: tl.constexpr = False,
    CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0, TILE_ROWS: tl.constexpr = 1,
    IN_PLACE_DONATED: tl.constexpr = True, SKIP_ZERO_DIRTY_STORE: tl.constexpr = False,
    HAS_DIRTY_BITMAP: tl.constexpr = False, dirty_bitmap_ptr=None,
    HAS_GLOBAL_BLOCK_OFFSET: tl.constexpr = False, global_block_offset=0,
    HAS_CTA_OFFSET: tl.constexpr = False, cta_offset=0, NV_NOFTZ_PTX: tl.constexpr = False, one_m_beta1=-1.0, one_m_beta2=-1.0, WIDE_BLOCK_ELEMS: tl.constexpr = 0,
):  # fmt: skip
    """1D/2D contiguous addressing shell supporting `EPILOGUE` in `{0..4}` and `TILE_ROWS` in `{1, 4, 8}`."""
    tl.static_assert((TILE_ROWS is None or TILE_ROWS == 1) or (EPILOGUE == 0 or EPILOGUE == 3), "TILE_ROWS > 1 supports EPILOGUE in {0, 3} only")  # fmt: skip
    tl.static_assert((TILE_ROWS is None or TILE_ROWS == 1) or (BLOCKS_PER_PROGRAM % TILE_ROWS == 0), "BLOCKS_PER_PROGRAM must be divisible by TILE_ROWS")  # fmt: skip
    do_step, eff_lr_f = _validate_lr_and_scale(lr, lr_ptr, lr_scale_ptr, HAS_LR_PTR, HAS_LR_SCALE)
    if not do_step:
        return
    b1_f, b2_f = beta1.to(tl.float32), beta2.to(tl.float32)
    one_m_b1, one_m_b2 = _resolve_one_m_betas(b1_f, b2_f, one_m_beta1, one_m_beta2)
    use_cap_step = CAPTURED_TENSORS or CAPTURED_STEP
    if use_cap_step:
        step_i64 = tl.load(step_ptr).to(tl.int64)
        step_f = step_i64.to(tl.float32)
        bc1_f, inv_bc1_f, inv_sbc2_f = _compute_bias_correction_rt(step_f, b1_f, b2_f, NV_NOFTZ_PTX)
        is_first_rt, step_u64 = step_i64 <= 1, step_i64.to(tl.uint64)
    else:
        inv_bc1_f, bc1_f, inv_sbc2_f, is_first_rt = inv_bc1.to(tl.float32), bc1.to(tl.float32), inv_sqrt_bc2.to(tl.float32), IS_FIRST_STEP  # fmt: skip
        step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)
    if EPILOGUE == 2:
        tau_f = tl.load(tau_ptr).to(tl.float32) if CAPTURED_TENSORS else tau.to(tl.float32)
        valid_tau, one_m_tau_f = (tau_f >= 0.0) & (tau_f <= 1.0) & ((tau_f.to(tl.int32, bitcast=True) & 0x7FFFFFFF) <= 0x7F800000), 1.0 - tau_f  # fmt: skip
    else:
        tau_f, valid_tau, one_m_tau_f = tl.full((), 0.0, dtype=tl.float32), False, tl.full((), 1.0, dtype=tl.float32)  # fmt: skip
    nonzero_lr, eps_f, decay_f = eff_lr_f != 0.0, eps.to(tl.float32), 1.0 - eff_lr_f * weight_decay.to(tl.float32)  # fmt: skip
    eco_gain_f, eco_cap_f, inv_lr_f = eco_ef_gain.to(tl.float32), eco_ef_cap.to(tl.float32), nv_div_rn(1.0, tl.maximum(eff_lr_f, 1e-8), NV_NOFTZ_PTX)  # fmt: skip
    pid_64 = tl.zeros((), dtype=tl.int64) + tl.program_id(axis=0)
    if HAS_CTA_OFFSET:
        pid_64 = pid_64 + cta_offset
    blk0_64 = pid_64 * BLOCKS_PER_PROGRAM
    if HAS_GLOBAL_BLOCK_OFFSET:
        g_blk_off_64 = tl.zeros((), dtype=tl.int64) + global_block_offset
    else:
        g_blk_off_64 = tl.zeros((), dtype=tl.int64)
    n_blk_64 = (tl.zeros((), dtype=tl.int64) + n_elements) // 128
    n_cols_64 = (tl.zeros((), dtype=tl.int64) + n_cols) if (EPILOGUE == 1 and (FP8_SUBMODE == 1 or (SWIZZLE_32_4_4 and (FP8_SUBMODE == 0 or FP8_SUBMODE == 3)))) else tl.full((), 1, dtype=tl.int64)  # fmt: skip
    offs_128, offs_64 = tl.arange(0, 128), tl.arange(0, 64)
    c2_scalar, c3_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32), ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)  # fmt: skip
    seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64)
    if EPILOGUE == 1 and FP8_SUBMODE == 2:
        t_sc = tl.load(fp8_row_scale_ptr).to(tl.float32)
        t_mul = nv_div_rn(1.0, tl.maximum(t_sc, 1e-30), NV_NOFTZ_PTX) if SCALE_IS_INV else t_sc
    else:
        t_mul = tl.full((), 1.0, dtype=tl.float32)
    cta_amax = tl.full((), 0.0, dtype=tl.float32)
    mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    if WIDE_BLOCK_ELEMS > 0:
        for w_iter in range(BLOCKS_PER_PROGRAM // (WIDE_BLOCK_ELEMS // 128)):
            wb_base = blk0_64 + w_iter * (WIDE_BLOCK_ELEMS // 128)
            m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_widevec_step_device(
                p_ptr, g_ptr, m_q_ptr, v_q_ptr, m_scale_ptr, v_scale_ptr, kahan_ptr,
                packed_tbl_ptr, sqrt_pair_u64_ptr, wb_base, n_blk_64, eff_lr_f, b1_f,
                one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f,
                eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt, seed_u64,
                c2_scalar, c3_scalar, BLOCK_ELEMS=WIDE_BLOCK_ELEMS, WEIGHT_MODE=WEIGHT_MODE,
                USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC, USE_L1_LUT=USE_L1_LUT,
                PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD, EPILOGUE=EPILOGUE,
                IS_FIRST_STATIC=IS_FIRST_STEP, CAPTURED_TENSORS=use_cap_step, M_CODEBOOK=M_CODEBOOK,
                CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE, NV_NOFTZ_PTX=NV_NOFTZ_PTX,
            )
            if EPILOGUE == 3:
                mon_sub_sum, mon_caut_sum = mon_sub_sum + m_sub, mon_caut_sum + m_caut
                mon_flip_sum, mon_valid_sum, mon_rho_sum = mon_flip_sum + m_flip, mon_valid_sum + m_val, mon_rho_sum + m_rho  # fmt: skip
    elif TILE_ROWS is not None and TILE_ROWS > 1:
        tl.static_assert(not HAS_GLOBAL_BLOCK_OFFSET, "TILE_ROWS > 1 unsupported with HAS_GLOBAL_BLOCK_OFFSET")  # fmt: skip
        tl.static_assert(not HAS_DIRTY_BITMAP, "TILE_ROWS > 1 unsupported with HAS_DIRTY_BITMAP")  # fmt: skip
        tl.static_assert(not SKIP_ZERO_DIRTY_STORE, "TILE_ROWS > 1 unsupported with SKIP_ZERO_DIRTY_STORE")  # fmt: skip
        tl.static_assert(IN_PLACE_DONATED, "TILE_ROWS > 1 requires IN_PLACE_DONATED")  # fmt: skip
        row_offs = tl.arange(0, TILE_ROWS).to(tl.int64)
        for t_iter in range(BLOCKS_PER_PROGRAM // TILE_ROWS):
            row_ids = blk0_64 + t_iter * TILE_ROWS + row_offs
            m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_tile2d_step_device(
                p_ptr, g_ptr, m_q_ptr, v_q_ptr, m_scale_ptr, v_scale_ptr, kahan_ptr,
                packed_tbl_ptr, sqrt_pair_u64_ptr, row_ids, n_blk_64, eff_lr_f, b1_f,
                one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f,
                eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt, seed_u64,
                c2_scalar, c3_scalar, offs_128, offs_64, TILE_ROWS=TILE_ROWS,
                WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC,
                USE_L1_LUT=USE_L1_LUT, PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD,
                EPILOGUE=EPILOGUE, IS_FIRST_STATIC=IS_FIRST_STEP, CAPTURED_TENSORS=use_cap_step,
                M_CODEBOOK=M_CODEBOOK, CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE, NV_NOFTZ_PTX=NV_NOFTZ_PTX,
            )  # fmt: skip
            if EPILOGUE == 3:
                mon_sub_sum, mon_caut_sum = mon_sub_sum + m_sub, mon_caut_sum + m_caut
                mon_flip_sum, mon_valid_sum, mon_rho_sum = mon_flip_sum + m_flip, mon_valid_sum + m_val, mon_rho_sum + m_rho  # fmt: skip
    else:
        dummy_mask, dummy_vf = offs_128 >= 0, tl.full([128], 1.0, dtype=tl.float32)
        for b_iter in tl.static_range(BLOCKS_PER_PROGRAM):
            blk_id_64 = blk0_64 + b_iter
            if blk_id_64 < n_blk_64:
                elem_base, byte_base = blk_id_64 * 128, blk_id_64 * 64
                rng_byte_base = (blk_id_64 + g_blk_off_64) * 64
                cta_amax, m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_block_step_device(
                    p_ptr + elem_base, g_ptr + elem_base, m_q_ptr + byte_base, v_q_ptr + byte_base,
                    m_scale_ptr + blk_id_64, v_scale_ptr + blk_id_64, kahan_ptr + elem_base,
                    packed_tbl_ptr, sqrt_pair_u64_ptr, elem_base, rng_byte_base, blk_id_64,
                    eff_lr_f, b1_f, one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f,
                    eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt,
                    seed_u64, c2_scalar, c3_scalar, offs_128, offs_64, dummy_mask, dummy_vf,
                    fp8_row_data_ptr, fp8_row_scale_ptr, amax_out_ptr, n_cols_64, t_mul, cta_amax,
                    tgt_ptr + elem_base if EPILOGUE == 2 else p_ptr,
                    tgt_kahan_ptr + elem_base if (EPILOGUE == 2 and TARGET_MODE == 1) else kahan_ptr,
                    tau_f, one_m_tau_f, valid_tau,
                    WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC,
                    USE_L1_LUT=(False if EPILOGUE == 4 else USE_L1_LUT), PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD,
                    HAS_MASK=False, EPILOGUE=EPILOGUE, FP8_SUBMODE=FP8_SUBMODE,
                    SCALE_IS_INV=SCALE_IS_INV, HAS_AMAX_OUT=HAS_AMAX_OUT, TARGET_MODE=TARGET_MODE,
                    IS_FIRST_STATIC=IS_FIRST_STEP, CAPTURED_TENSORS=use_cap_step,
                    ALWAYS_RT_FIRST=False, M_CODEBOOK=M_CODEBOOK,
                    DELTA_MODE=DELTA_MODE,
                    SWIZZLE_32_4_4=SWIZZLE_32_4_4, CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE,
                    IN_PLACE_DONATED=IN_PLACE_DONATED,
                    SKIP_ZERO_DIRTY_STORE=SKIP_ZERO_DIRTY_STORE,
                    HAS_DIRTY_BITMAP=HAS_DIRTY_BITMAP, dirty_bitmap_ptr=dirty_bitmap_ptr,
                    USE_DELTA_DESC=(EPILOGUE == 4), delta_desc_ptr=delta_desc_ptr, NV_NOFTZ_PTX=NV_NOFTZ_PTX,
                )  # fmt: skip
                if EPILOGUE == 3:
                    mon_sub_sum, mon_caut_sum = mon_sub_sum + m_sub, mon_caut_sum + m_caut
                    mon_flip_sum, mon_valid_sum, mon_rho_sum = mon_flip_sum + m_flip, mon_valid_sum + m_val, mon_rho_sum + m_rho  # fmt: skip
    if (EPILOGUE == 1 and FP8_SUBMODE == 2) and HAS_AMAX_OUT:
        tl.atomic_max(amax_out_ptr, cta_amax.to(tl.int32, bitcast=True))
    if EPILOGUE == 3:
        _flush_monitor_epilogue(monitor_row_ptr, monitor_cnt_ptr, mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum, NV_NOFTZ_PTX)  # fmt: skip
@_triton_jit
def _zipsr_mt_cap_prep_kernel(
    step_ptrs_ptr, n_tensors, lr_ptr, lr_val, beta1, beta2, cap_scalars_ptr,
    LR_FROM_PTR: tl.constexpr = True, BLOCK: tl.constexpr = 128,
    delta_counters_ptr=None, RESET_DELTA_COUNTERS: tl.constexpr = False, NV_NOFTZ_PTX: tl.constexpr = False,
):  # fmt: skip
    """1-CTA prep kernel: validate lr, compute bias-correction, reset counters, advance `step_ptrs`."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    lr_f = tl.load(lr_ptr).to(tl.float32) if LR_FROM_PTR else lr_val.to(tl.float32)
    valid = ((lr_f.to(tl.int32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000) & (lr_f >= 0.0) & (tl.abs(lr_f) < flt_max_f)
    s0_i64 = tl.load(step_ptrs_ptr)
    s_next = (tl.load(s0_i64.to(tl.pointer_type(tl.int64))).to(tl.int64) + 1).to(tl.float32)
    bc1_f, inv_bc1_f, inv_sbc2_f = _compute_bias_correction_rt(s_next, beta1.to(tl.float32), beta2.to(tl.float32), NV_NOFTZ_PTX)  # fmt: skip
    tl.store(cap_scalars_ptr + 0, tl.where(valid, lr_f, -1.0))
    tl.store(cap_scalars_ptr + 1, s_next)
    tl.store(cap_scalars_ptr + 2, inv_bc1_f)
    tl.store(cap_scalars_ptr + 3, bc1_f)
    tl.store(cap_scalars_ptr + 4, inv_sbc2_f)
    offs0 = tl.arange(0, BLOCK)
    if RESET_DELTA_COUNTERS:
        z_i32 = tl.zeros([BLOCK], dtype=tl.int32)
        n_cnt = n_tensors * 2
        for base in range(0, n_cnt, BLOCK):
            c_idx = base + offs0
            tl.store(delta_counters_ptr + c_idx, z_i32, mask=c_idx < n_cnt)
    if not valid:
        return
    for base in range(0, n_tensors, BLOCK):
        idx = base + offs0
        m = idx < n_tensors
        ptrs = tl.load(step_ptrs_ptr + idx, mask=m, other=s0_i64).to(tl.pointer_type(tl.int64))
        tl.store(ptrs, tl.load(ptrs, mask=m, other=0).to(tl.int64) + 1, mask=m)
@_triton_jit
def zipsr_multitensor_shell_kernel(
    p_ptrs_ptr, g_ptrs_ptr, mq_ptrs_ptr, ms_ptrs_ptr, vq_ptrs_ptr, vs_ptrs_ptr,
    kahan_ptrs_ptr, cta_starts_ptr, n_blks_ptr, seeds_ptr, wds_ptr, packed_tbl_ptr,
    sqrt_pair_u64_ptr, n_tensors, lr, step_counter, beta1, beta2, inv_bc1, bc1,
    inv_sqrt_bc2, eps, eco_ef_gain, eco_ef_cap, monitor_row_ptr=None, monitor_cnt_ptr=None,
    cap_scalars_ptr=None, BLOCKS_PER_PROGRAM: tl.constexpr = 8, LOG2_T: tl.constexpr = 4,
    P_IS_BF16: tl.constexpr = True, G_IS_BF16: tl.constexpr = True,
    IS_FIRST_STEP: tl.constexpr = False, WEIGHT_MODE: tl.constexpr = 1,
    USE_CAUTIOUS: tl.constexpr = True, M_STOCHASTIC: tl.constexpr = False,
    USE_L1_LUT: tl.constexpr = True, PHILOX_ROUNDS: tl.constexpr = 7,
    LUT_CACHE_MOD: tl.constexpr = None, EPILOGUE: tl.constexpr = 0, M_CODEBOOK: tl.constexpr = 0,
    CAPTURED_SCALARS: tl.constexpr = False, UNIFORM_CTAS_PER_TENSOR: tl.constexpr = 0,
    delta_idx_slab_ptr=None, delta_val_slab_ptr=None, delta_cursors_ptr=None,
    delta_ovfs_ptr=None, delta_slab_offs_ptr=None, delta_caps_ptr=None,
    DELTA_MODE: tl.constexpr = 0, CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0,
    TILE_ROWS: tl.constexpr = 1, IN_PLACE_DONATED: tl.constexpr = True,
    SKIP_ZERO_DIRTY_STORE: tl.constexpr = False, HAS_DIRTY_BITMAP: tl.constexpr = False,
    dirty_bitmap_ptrs_ptr=None, HAS_CTA_OFFSET: tl.constexpr = False, cta_offset=0, NV_NOFTZ_PTX: tl.constexpr = False, one_m_beta1=-1.0, one_m_beta2=-1.0,
    HAS_ELEM_OFFSETS: tl.constexpr = False, elem_offsets_ptr=None, HAS_GRAD_SCALE: tl.constexpr = False, inv_grad_scale=1.0, WIDE_BLOCK_ELEMS: tl.constexpr = 0,
):  # fmt: skip
    """Pointer-table multi-tensor addressing shell over the single device core (supports `EPILOGUE=4`, `TILE_ROWS`, `HAS_ELEM_OFFSETS`)."""
    tl.static_assert(not (HAS_ELEM_OFFSETS and (TILE_ROWS is not None and TILE_ROWS > 1)), "HAS_ELEM_OFFSETS requires TILE_ROWS == 1")  # fmt: skip
    tl.static_assert((TILE_ROWS is None or TILE_ROWS == 1) or (EPILOGUE == 0 or EPILOGUE == 3), "TILE_ROWS > 1 supports EPILOGUE in {0, 3} only")  # fmt: skip
    tl.static_assert((TILE_ROWS is None or TILE_ROWS == 1) or (BLOCKS_PER_PROGRAM % TILE_ROWS == 0), "BLOCKS_PER_PROGRAM must be divisible by TILE_ROWS")  # fmt: skip
    tl.static_assert(
        not (EPILOGUE == 4 and ((WEIGHT_MODE == 0 or not P_IS_BF16) or M_CODEBOOK != 0)),
        "EPILOGUE=4 in multitensor shell requires BF16 param, weight_mode in {1,2,3}, m_codebook='nf4'",
    )
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if CAPTURED_SCALARS:
        lr_f, step_f = tl.load(cap_scalars_ptr + 0).to(tl.float32), tl.load(cap_scalars_ptr + 1).to(tl.float32)  # fmt: skip
        inv_bc1_f, bc1_f = tl.load(cap_scalars_ptr + 2).to(tl.float32), tl.load(cap_scalars_ptr + 3).to(tl.float32)  # fmt: skip
        inv_sbc2_f = tl.load(cap_scalars_ptr + 4).to(tl.float32)
        is_first_rt, step_u64 = step_f <= 1.5, step_f.to(tl.uint64)
    else:
        lr_f, inv_bc1_f, bc1_f, inv_sbc2_f = lr.to(tl.float32), inv_bc1.to(tl.float32), bc1.to(tl.float32), inv_sqrt_bc2.to(tl.float32)  # fmt: skip
        is_first_rt = IS_FIRST_STEP
        step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)
    if not (((lr_f.to(tl.int32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000) & (lr_f >= 0.0) & (tl.abs(lr_f) < flt_max_f)):
        return
    pid = tl.program_id(axis=0).to(tl.int64)
    if HAS_CTA_OFFSET:
        pid = pid + cta_offset
    if UNIFORM_CTAS_PER_TENSOR:
        t_idx = pid // UNIFORM_CTAS_PER_TENSOR
        cta_start = t_idx * UNIFORM_CTAS_PER_TENSOR
    else:
        t_lo, t_hi = tl.zeros((), dtype=tl.int64), tl.zeros((), dtype=tl.int64) + n_tensors
        for _ in tl.static_range(LOG2_T):
            t_mid = (t_lo + t_hi) >> 1
            go_r = pid >= tl.load(cta_starts_ptr + t_mid).to(tl.int64)
            t_lo, t_hi = tl.where(go_r, t_mid, t_lo), tl.where(go_r, t_hi, t_mid)
        t_idx, cta_start = t_lo, tl.load(cta_starts_ptr + t_lo).to(tl.int64)
    n_blk_64 = tl.load(n_blks_ptr + t_idx).to(tl.int64)
    blk0_64 = (pid - cta_start) * BLOCKS_PER_PROGRAM
    p_ptr = tl.load(p_ptrs_ptr + t_idx).to(tl.pointer_type(tl.bfloat16 if P_IS_BF16 else tl.float32))  # fmt: skip
    g_ptr = tl.load(g_ptrs_ptr + t_idx).to(tl.pointer_type(tl.bfloat16 if G_IS_BF16 else tl.float32))  # fmt: skip
    m_q_ptr = tl.load(mq_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint8))
    m_scale_ptr = tl.load(ms_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
    v_q_ptr = tl.load(vq_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint8))
    v_scale_ptr = tl.load(vs_ptrs_ptr + t_idx).to(tl.pointer_type(tl.float32))
    kahan_ptr = tl.load(kahan_ptrs_ptr + t_idx).to(tl.pointer_type(tl.int8))
    seed_u64 = tl.load(seeds_ptr + t_idx).to(tl.int64).to(tl.uint64)
    weight_decay = tl.load(wds_ptr + t_idx)
    b1_f, b2_f = beta1.to(tl.float32), beta2.to(tl.float32)
    one_m_b1, one_m_b2 = _resolve_one_m_betas(b1_f, b2_f, one_m_beta1, one_m_beta2)
    nonzero_lr, eps_f = lr_f != 0.0, eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f, eco_cap_f = eco_ef_gain.to(tl.float32), eco_ef_cap.to(tl.float32)
    inv_lr_f = nv_div_rn(1.0, tl.maximum(lr_f, 1e-8), NV_NOFTZ_PTX)
    c2_scalar, c3_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32), ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)  # fmt: skip
    offs_128, offs_64 = tl.arange(0, 128), tl.arange(0, 64)
    mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    if WIDE_BLOCK_ELEMS > 0:
        for w_iter in range(BLOCKS_PER_PROGRAM // (WIDE_BLOCK_ELEMS // 128)):
            m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_widevec_step_device(
                p_ptr, g_ptr, m_q_ptr, v_q_ptr, m_scale_ptr, v_scale_ptr, kahan_ptr,
                packed_tbl_ptr, sqrt_pair_u64_ptr, blk0_64 + w_iter * (WIDE_BLOCK_ELEMS // 128), n_blk_64,
                lr_f, b1_f, one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f,
                eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt, seed_u64, c2_scalar, c3_scalar,
                BLOCK_ELEMS=WIDE_BLOCK_ELEMS, WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS,
                M_STOCHASTIC=M_STOCHASTIC, USE_L1_LUT=USE_L1_LUT, PHILOX_ROUNDS=PHILOX_ROUNDS,
                LUT_CACHE_MOD=LUT_CACHE_MOD, EPILOGUE=EPILOGUE, IS_FIRST_STATIC=IS_FIRST_STEP,
                CAPTURED_TENSORS=CAPTURED_SCALARS, M_CODEBOOK=M_CODEBOOK, CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE,
                NV_NOFTZ_PTX=NV_NOFTZ_PTX, HAS_GRAD_SCALE=HAS_GRAD_SCALE, inv_grad_scale=inv_grad_scale,
            )
            if EPILOGUE == 3:
                mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum = mon_sub_sum + m_sub, mon_caut_sum + m_caut, mon_flip_sum + m_flip, mon_valid_sum + m_val, mon_rho_sum + m_rho  # fmt: skip
    elif TILE_ROWS is not None and TILE_ROWS > 1:
        row_offs = tl.arange(0, TILE_ROWS).to(tl.int64)
        for t_iter in range(BLOCKS_PER_PROGRAM // TILE_ROWS):
            row_ids = blk0_64 + t_iter * TILE_ROWS + row_offs
            m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_tile2d_step_device(
                p_ptr, g_ptr, m_q_ptr, v_q_ptr, m_scale_ptr, v_scale_ptr, kahan_ptr,
                packed_tbl_ptr, sqrt_pair_u64_ptr, row_ids, n_blk_64, lr_f, b1_f,
                one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f,
                eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt, seed_u64,
                c2_scalar, c3_scalar, offs_128, offs_64, TILE_ROWS=TILE_ROWS,
                WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC,
                USE_L1_LUT=USE_L1_LUT, PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD,
                EPILOGUE=EPILOGUE, IS_FIRST_STATIC=IS_FIRST_STEP, CAPTURED_TENSORS=CAPTURED_SCALARS,
                M_CODEBOOK=M_CODEBOOK, CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE, NV_NOFTZ_PTX=NV_NOFTZ_PTX, HAS_GRAD_SCALE=HAS_GRAD_SCALE, inv_grad_scale=inv_grad_scale,
            )  # fmt: skip
            if EPILOGUE == 3:
                mon_sub_sum, mon_caut_sum = mon_sub_sum + m_sub, mon_caut_sum + m_caut
                mon_flip_sum, mon_valid_sum, mon_rho_sum = mon_flip_sum + m_flip, mon_valid_sum + m_val, mon_rho_sum + m_rho  # fmt: skip
    else:
        dummy_mask, dummy_vf = offs_128 >= 0, tl.full([128], 1.0, dtype=tl.float32)
        dummy_zero, dummy_one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
        for b_iter in range(BLOCKS_PER_PROGRAM):
            blk_id_64 = blk0_64 + b_iter
            if blk_id_64 < n_blk_64:
                # Recompute uniform EPILOGUE=4 slab pointers inside branch to avoid SGPR spills on RDNA3.
                if EPILOGUE == 4:
                    d_off = tl.load(delta_slab_offs_ptr + t_idx).to(tl.int64)
                    d_idx_ptr, d_val_ptr = delta_idx_slab_ptr + d_off, delta_val_slab_ptr + d_off
                    d_cur_ptr, d_ovf_ptr = delta_cursors_ptr + t_idx, delta_ovfs_ptr + t_idx
                    d_max_e = tl.load(delta_caps_ptr + t_idx).to(tl.int64)
                else:
                    d_idx_ptr, d_val_ptr, d_cur_ptr, d_ovf_ptr, d_max_e = p_ptr, p_ptr, p_ptr, p_ptr, 0
                bm_ptr = tl.load(dirty_bitmap_ptrs_ptr + t_idx).to(tl.pointer_type(tl.uint32)) if HAS_DIRTY_BITMAP else m_scale_ptr.to(tl.pointer_type(tl.uint32))
                elem_base, byte_base = blk_id_64 * 128, blk_id_64 * 64
                rng_byte_base = byte_base
                if HAS_ELEM_OFFSETS:
                    rng_byte_base = (blk_id_64 + (tl.load(elem_offsets_ptr + t_idx).to(tl.int64) // 128)) * 64
                _amax, m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_block_step_device(
                    p_ptr + elem_base, g_ptr + elem_base, m_q_ptr + byte_base, v_q_ptr + byte_base,
                    m_scale_ptr + blk_id_64, v_scale_ptr + blk_id_64, kahan_ptr + elem_base,
                    packed_tbl_ptr, sqrt_pair_u64_ptr, elem_base, rng_byte_base, blk_id_64,
                    lr_f, b1_f, one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f,
                    eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt,
                    seed_u64, c2_scalar, c3_scalar, offs_128, offs_64, dummy_mask, dummy_vf,
                    p_ptr, m_scale_ptr, m_scale_ptr, n_blk_64, dummy_one, dummy_zero, p_ptr,
                    kahan_ptr, dummy_zero, dummy_one, False,
                    WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC,
                    USE_L1_LUT=USE_L1_LUT, PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD,
                    HAS_MASK=False, EPILOGUE=EPILOGUE, IS_FIRST_STATIC=IS_FIRST_STEP,
                    CAPTURED_TENSORS=CAPTURED_SCALARS, ALWAYS_RT_FIRST=False, M_CODEBOOK=M_CODEBOOK,
                    delta_idx_ptr=d_idx_ptr, delta_val_ptr=d_val_ptr, delta_cursor_ptr=d_cur_ptr,
                    delta_ovf_ptr=d_ovf_ptr, delta_max_entries=d_max_e, DELTA_MODE=DELTA_MODE,
                    CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE, IN_PLACE_DONATED=IN_PLACE_DONATED,
                    SKIP_ZERO_DIRTY_STORE=SKIP_ZERO_DIRTY_STORE,
                    HAS_DIRTY_BITMAP=HAS_DIRTY_BITMAP, dirty_bitmap_ptr=bm_ptr, NV_NOFTZ_PTX=NV_NOFTZ_PTX, HAS_GRAD_SCALE=HAS_GRAD_SCALE, inv_grad_scale=inv_grad_scale,
                )  # fmt: skip
                if EPILOGUE == 3:
                    mon_sub_sum, mon_caut_sum = mon_sub_sum + m_sub, mon_caut_sum + m_caut
                    mon_flip_sum, mon_valid_sum, mon_rho_sum = mon_flip_sum + m_flip, mon_valid_sum + m_val, mon_rho_sum + m_rho  # fmt: skip
    if EPILOGUE == 3:
        _flush_monitor_epilogue(monitor_row_ptr, monitor_cnt_ptr, mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum, NV_NOFTZ_PTX)  # fmt: skip
@_triton_jit
def zipsr_moe3d_shell_kernel(
    p_ptr, g_ptr, m_q_ptr, m_scale_ptr, v_q_ptr, v_scale_ptr, kahan_ptr,
    active_expert_mask_ptr, expert_steps_ptr, expert_id_map_ptr, lr_scale_ptr,
    expert_numel, blocks_per_expert, lr, beta1, beta2, eps, weight_decay, eco_ef_gain,
    eco_ef_cap, base_seed_u64, packed_tbl_ptr, sqrt_pair_u64_ptr,
    BLOCKS_PER_PROGRAM: tl.constexpr, WEIGHT_MODE: tl.constexpr, USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr, HAS_ACTIVE_MASK: tl.constexpr,
    HAS_EXPERT_ID_MAP: tl.constexpr, HAS_LR_SCALE: tl.constexpr,
    SPARSE_PG_INDEXING: tl.constexpr, PHILOX_ROUNDS: tl.constexpr, LUT_CACHE_MOD: tl.constexpr,
    lr_ptr=None, monitor_row_ptr=None, monitor_cnt_ptr=None,
    CAPTURED_TENSORS: tl.constexpr = False, EPILOGUE: tl.constexpr = 0,
    M_CODEBOOK: tl.constexpr = 0, CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0, NV_NOFTZ_PTX: tl.constexpr = False, one_m_beta1=-1.0, one_m_beta2=-1.0,
):  # fmt: skip
    """2D-grid `(E, cdiv(B_e, BPP))` grouped-expert MoE3D/4D shell with `Lazy-Step`."""
    tl.static_assert(EPILOGUE != 4, "EPILOGUE=4 unsupported in moe3d shell")
    e_id = tl.program_id(axis=0).to(tl.int64)
    if HAS_ACTIVE_MASK:
        if tl.load(active_expert_mask_ptr + e_id) == 0:
            return
    do_step, lr_f = _validate_lr_and_scale(lr, lr_ptr, lr_scale_ptr, CAPTURED_TENSORS, HAS_LR_SCALE)
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    if not do_step:
        return
    if not (((lr_f.to(tl.int32, bitcast=True) & 0x7FFFFFFF) < 0x7F800000) & (tl.abs(lr_f) < flt_max_f) & (lr_f >= 0.0)):
        return
    t_e_i64 = tl.load(expert_steps_ptr + e_id)
    if t_e_i64 <= 0:
        return
    b1_f, b2_f = beta1.to(tl.float32), beta2.to(tl.float32)
    one_m_b1, one_m_b2 = _resolve_one_m_betas(b1_f, b2_f, one_m_beta1, one_m_beta2)
    bc1_f, inv_bc1_f, inv_sbc2_f = _compute_bias_correction_rt(t_e_i64.to(tl.float32), b1_f, b2_f, NV_NOFTZ_PTX)
    nonzero_lr, eps_f = lr_f != 0.0, eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f, eco_cap_f = eco_ef_gain.to(tl.float32), eco_ef_cap.to(tl.float32)
    inv_lr_f = nv_div_rn(1.0, tl.maximum(lr_f, 1e-8), NV_NOFTZ_PTX)
    orig_e_id = tl.load(expert_id_map_ptr + e_id).to(tl.int64) if HAS_EXPERT_ID_MAP else e_id
    pg_e_id = orig_e_id if (SPARSE_PG_INDEXING and HAS_EXPERT_ID_MAP) else e_id
    expert_seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed_u64).to(tl.uint64) ^ (orig_e_id.to(tl.uint64) * 0x9E3779B97F4A7C15)
    step_u64 = t_e_i64.to(tl.uint64)
    c2_scalar, c3_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32), ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)  # fmt: skip
    e_numel, b_per_e = tl.zeros((), dtype=tl.int64) + expert_numel, tl.zeros((), dtype=tl.int64) + blocks_per_expert
    p_e_ptr, g_e_ptr = p_ptr + pg_e_id * e_numel, g_ptr + pg_e_id * e_numel
    mq_e_ptr, vq_e_ptr = m_q_ptr + e_id * b_per_e * 64, v_q_ptr + e_id * b_per_e * 64
    ms_e_ptr, vs_e_ptr = m_scale_ptr + e_id * b_per_e, v_scale_ptr + e_id * b_per_e
    k_e_ptr = kahan_ptr + e_id * e_numel
    blk0 = tl.program_id(axis=1).to(tl.int64) * BLOCKS_PER_PROGRAM
    offs_128, offs_64 = tl.arange(0, 128), tl.arange(0, 64)
    dummy_zero, dummy_one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    for b_iter in range(BLOCKS_PER_PROGRAM):
        blk_id_64 = blk0 + b_iter
        if blk_id_64 < b_per_e:
            elem_base, byte_base = blk_id_64 * 128, blk_id_64 * 64
            mask_128 = (elem_base + offs_128.to(tl.int64)) < e_numel
            _amax, m_sub, m_caut, m_flip, m_val, m_rho = _zipsr_adamw_block_step_device(
                p_e_ptr + elem_base, g_e_ptr + elem_base, mq_e_ptr + byte_base,
                vq_e_ptr + byte_base, ms_e_ptr + blk_id_64, vs_e_ptr + blk_id_64,
                k_e_ptr + elem_base, packed_tbl_ptr, sqrt_pair_u64_ptr, elem_base, byte_base,
                blk_id_64, lr_f, b1_f, one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f,
                eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, t_e_i64 == 1,
                expert_seed_u64, c2_scalar, c3_scalar, offs_128, offs_64, mask_128,
                mask_128.to(tl.float32), p_e_ptr, ms_e_ptr, ms_e_ptr, e_numel, dummy_one,
                dummy_zero, p_e_ptr, k_e_ptr, dummy_zero, dummy_one, False,
                WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC,
                USE_L1_LUT=USE_L1_LUT, PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD,
                HAS_MASK=True, EPILOGUE=EPILOGUE, IS_FIRST_STATIC=False,
                CAPTURED_TENSORS=False, ALWAYS_RT_FIRST=True, M_CODEBOOK=M_CODEBOOK,
                CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE, NV_NOFTZ_PTX=NV_NOFTZ_PTX,
            )  # fmt: skip
            if EPILOGUE == 3:
                mon_sub_sum += m_sub
                mon_caut_sum += m_caut
                mon_flip_sum += m_flip
                mon_valid_sum += m_val
                mon_rho_sum += m_rho
    if EPILOGUE == 3:
        _flush_monitor_epilogue(monitor_row_ptr, monitor_cnt_ptr, mon_sub_sum, mon_caut_sum, mon_flip_sum, mon_valid_sum, mon_rho_sum, NV_NOFTZ_PTX)  # fmt: skip
@_triton_jit
def zipsr_mxfp8_dual_shell_kernel(
    p_ptr, g_ptr, m_q_ptr, m_scale_ptr, v_q_ptr, v_scale_ptr, kahan_ptr,
    row_data_ptr, row_scale_ptr, col_data_ptr, col_scale_ptr, packed_tbl_ptr,
    sqrt_pair_u64_ptr, n_rows, n_cols, lr, step_counter, beta1, beta2, inv_bc1, bc1,
    inv_sqrt_bc2, eps, weight_decay, eco_ef_gain, eco_ef_cap, base_seed,
    IS_FIRST_STEP: tl.constexpr, WEIGHT_MODE: tl.constexpr, USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr, PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr, lr_scale_ptr=None, HAS_LR_SCALE: tl.constexpr = False,
    step_ptr=None, CAPTURED_STEP: tl.constexpr = False, COL_TRANSPOSED: tl.constexpr = True,
    SWIZZLE_32_4_4: tl.constexpr = False, CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0, NV_NOFTZ_PTX: tl.constexpr = False, one_m_beta1=-1.0, one_m_beta2=-1.0,
):  # fmt: skip
    """2D `[32, 128]` dual rowwise & colwise (transposed or non-transposed) MXFP8 shell over the single device core."""
    do_step, lr_f = _validate_lr_and_scale(lr, lr_scale_ptr, lr_scale_ptr, False, HAS_LR_SCALE)
    if not do_step:
        return
    pid_r, pid_c = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    r0, c0 = pid_r * 32, pid_c * 128
    n_rows_64, n_cols_64 = tl.zeros((), dtype=tl.int64) + n_rows, tl.zeros((), dtype=tl.int64) + n_cols  # fmt: skip
    n_blk_per_row = n_cols_64 // 128
    b1_f, b2_f = beta1.to(tl.float32), beta2.to(tl.float32)
    one_m_b1, one_m_b2 = _resolve_one_m_betas(b1_f, b2_f, one_m_beta1, one_m_beta2)
    if CAPTURED_STEP:
        step_i64 = tl.load(step_ptr).to(tl.int64)
        bc1_f, inv_bc1_f, inv_sbc2_f = _compute_bias_correction_rt(step_i64.to(tl.float32), b1_f, b2_f, NV_NOFTZ_PTX)
        step_u64, is_first_rt = step_i64.to(tl.uint64), step_i64 <= 1
    else:
        inv_bc1_f, bc1_f, inv_sbc2_f = inv_bc1.to(tl.float32), bc1.to(tl.float32), inv_sqrt_bc2.to(tl.float32)  # fmt: skip
        step_u64, is_first_rt = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64), IS_FIRST_STEP  # fmt: skip
    nonzero_lr, eps_f = lr_f != 0.0, eps.to(tl.float32)
    decay_f = 1.0 - lr_f * weight_decay.to(tl.float32)
    eco_gain_f, eco_cap_f = eco_ef_gain.to(tl.float32), eco_ef_cap.to(tl.float32)
    inv_lr_f = nv_div_rn(1.0, tl.maximum(lr_f, 1e-8), NV_NOFTZ_PTX)
    offs_32, offs_128, offs_64 = tl.arange(0, 32), tl.arange(0, 128), tl.arange(0, 64)
    c2_scalar, c3_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32), ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)  # fmt: skip
    seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64)
    dummy_mask, dummy_vf = offs_128 >= 0, tl.full([128], 1.0, dtype=tl.float32)
    dummy_zero, dummy_one = tl.full((), 0.0, dtype=tl.float32), tl.full((), 1.0, dtype=tl.float32)
    for ri in range(32):
        row = r0 + ri
        blk_id_64, elem_base = row * n_blk_per_row + pid_c, row * n_cols_64 + c0
        byte_base = blk_id_64 * 64
        _zipsr_adamw_block_step_device(
            p_ptr + elem_base, g_ptr + elem_base, m_q_ptr + byte_base, v_q_ptr + byte_base,
            m_scale_ptr + blk_id_64, v_scale_ptr + blk_id_64, kahan_ptr + elem_base,
            packed_tbl_ptr, sqrt_pair_u64_ptr, elem_base, byte_base, blk_id_64,
            lr_f, b1_f, one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f,
            eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt,
            seed_u64, c2_scalar, c3_scalar, offs_128, offs_64, dummy_mask, dummy_vf,
            row_data_ptr, row_scale_ptr, m_scale_ptr, n_cols_64, dummy_one, dummy_zero,
            p_ptr, kahan_ptr, dummy_zero, dummy_one, False,
            WEIGHT_MODE=WEIGHT_MODE, USE_CAUTIOUS=USE_CAUTIOUS, M_STOCHASTIC=M_STOCHASTIC,
            USE_L1_LUT=USE_L1_LUT, PHILOX_ROUNDS=PHILOX_ROUNDS, LUT_CACHE_MOD=LUT_CACHE_MOD,
            HAS_MASK=False, EPILOGUE=1, FP8_SUBMODE=3, IS_FIRST_STATIC=IS_FIRST_STEP,
            CAPTURED_TENSORS=CAPTURED_STEP, ALWAYS_RT_FIRST=False, SWIZZLE_32_4_4=SWIZZLE_32_4_4,
            CAUTIOUS_MAX_SCALE=CAUTIOUS_MAX_SCALE, NV_NOFTZ_PTX=NV_NOFTZ_PTX,
        )  # fmt: skip
    tl.debug_barrier()
    tile_r, tile_c = r0 + offs_32, c0 + offs_128
    w_t = tl.trans(tl.load(p_ptr + tile_r[:, None] * n_cols_64 + tile_c[None, :]).to(tl.float32))
    e8m0_c, rcp_c = _f32_to_e8m0_rceil_triton(tl.max(tl.abs(w_t), axis=1), NV_NOFTZ_PTX)
    q_c = tl.minimum(tl.maximum(w_t * rcp_c[:, None], -448.0), 448.0).to(tl.float8e4nv)
    if COL_TRANSPOSED:
        tl.store(col_data_ptr + tile_c[:, None] * n_rows_64 + tile_r[None, :], q_c)
    else:
        tl.store(col_data_ptr + tile_r[:, None] * n_cols_64 + tile_c[None, :], tl.trans(q_c))
    if SWIZZLE_32_4_4:
        tl.store(col_scale_ptr + _swizzle_32_4_4_idx(tile_c, pid_r, ((n_rows_64 // 32) + 3) // 4), e8m0_c)  # fmt: skip
    elif COL_TRANSPOSED:
        tl.store(col_scale_ptr + tile_c * (n_rows_64 // 32) + pid_r, e8m0_c)
    else:
        tl.store(col_scale_ptr + pid_r * n_cols_64 + tile_c, e8m0_c)
def _step_single_impl(
    p: torch.Tensor, g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor,
    v_q: torch.Tensor, v_scale: torch.Tensor, kahan: torch.Tensor, lr_scale_t: torch.Tensor,
    packed_tbl: torch.Tensor, sqrt_pair_u64: torch.Tensor, lr: float, step_counter: int,
    beta1: float, beta2: float, inv_bc1: float, bc1: float, inv_sqrt_bc2: float, eps: float,
    weight_decay: float, eco_ef_gain: float, eco_ef_cap: float, base_seed: int,
    blocks_per_program: int, is_first_step: bool, weight_mode: int, use_cautious: bool,
    m_stochastic: bool, use_l1_lut: bool, philox_rounds: int, has_lr_scale: bool,
    num_warps: int, num_stages: int, maxnreg: int,
    lut_cache_mod: str = ".ca", waves_per_eu: int = -1, m_codebook: int = 0,
    cautious_max_scale: float = 0.0, tile_rows: int = 1,
) -> None:  # fmt: skip
    n_elements = p.numel()
    extra_kw = _build_extra_launch_kw(num_warps, num_stages, maxnreg, waves_per_eu, enable_reflect_ftz=(False if should_disable_reflect_ftz(p.device) else None), enable_fp_fusion=(False if should_disable_fp_fusion(p.device) else None))
    for c_off, c_ctas in iter_rocm_cta_chunks(p.device, triton.cdiv(n_elements // ADAMW4BIT_BLOCK_SIZE, blocks_per_program), num_warps):  # fmt: skip
        _wrap_launch(zipsr_single_shell_kernel)[(c_ctas,)](
            p, g, m_q, m_scale, v_q, v_scale, kahan, packed_tbl, sqrt_pair_u64, n_elements, lr, p, p,
            lr_scale_t, step_counter, beta1, beta2, inv_bc1, bc1, inv_sqrt_bc2, eps, weight_decay,
            eco_ef_gain, eco_ef_cap, base_seed, fp8_row_data_ptr=p, fp8_row_scale_ptr=m_scale,
            amax_out_ptr=m_scale, n_cols=1, tgt_ptr=p, tgt_kahan_ptr=kahan, tau=0.0, tau_ptr=m_scale,
            monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale, BLOCKS_PER_PROGRAM=blocks_per_program,
            IS_FIRST_STEP=is_first_step, WEIGHT_MODE=weight_mode, USE_CAUTIOUS=use_cautious,
            M_STOCHASTIC=m_stochastic, USE_L1_LUT=use_l1_lut, PHILOX_ROUNDS=philox_rounds,
            CAPTURED_TENSORS=False, HAS_LR_SCALE=has_lr_scale, LUT_CACHE_MOD=lut_cache_mod,
            EPILOGUE=EPILOGUE_NONE, M_CODEBOOK=m_codebook, CAUTIOUS_MAX_SCALE=cautious_max_scale,
            TILE_ROWS=tile_rows, HAS_CTA_OFFSET=(c_off > 0), cta_offset=c_off, NV_NOFTZ_PTX=needs_nv_noftz_ptx(p.device), one_m_beta1=1.0 - float(beta1), one_m_beta2=1.0 - float(beta2), **extra_kw,
        )  # fmt: skip
def _step_single_captured_impl(
    p: torch.Tensor, g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor,
    v_q: torch.Tensor, v_scale: torch.Tensor, kahan: torch.Tensor, lr_scale_t: torch.Tensor,
    packed_tbl: torch.Tensor, sqrt_pair_u64: torch.Tensor, lr_t: torch.Tensor,
    step_t: torch.Tensor, beta1: float, beta2: float, eps: float, weight_decay: float,
    eco_ef_gain: float, eco_ef_cap: float, base_seed: int, blocks_per_program: int,
    weight_mode: int, use_cautious: bool, m_stochastic: bool, use_l1_lut: bool,
    philox_rounds: int, has_lr_scale: bool, num_warps: int, num_stages: int, maxnreg: int,
    lut_cache_mod: str = ".ca", waves_per_eu: int = -1, m_codebook: int = 0,
    cautious_max_scale: float = 0.0, tile_rows: int = 1,
) -> None:  # fmt: skip
    """Device-resident capturable op reading `lr_t`, `step_t`, and optional `lr_scale_t` on-device."""
    n_elements = p.numel()
    extra_kw = _build_extra_launch_kw(num_warps, num_stages, maxnreg, waves_per_eu, enable_reflect_ftz=(False if should_disable_reflect_ftz(p.device) else None), enable_fp_fusion=(False if should_disable_fp_fusion(p.device) else None))
    for c_off, c_ctas in iter_rocm_cta_chunks(p.device, triton.cdiv(n_elements // ADAMW4BIT_BLOCK_SIZE, blocks_per_program), num_warps):  # fmt: skip
        _wrap_launch(zipsr_single_shell_kernel)[(c_ctas,)](
            p, g, m_q, m_scale, v_q, v_scale, kahan, packed_tbl, sqrt_pair_u64, n_elements, 0.0, lr_t,
            step_t, lr_scale_t, 0, beta1, beta2, 1.0, 1.0, 1.0, eps, weight_decay, eco_ef_gain,
            eco_ef_cap, base_seed, fp8_row_data_ptr=p, fp8_row_scale_ptr=m_scale, amax_out_ptr=m_scale,
            n_cols=1, tgt_ptr=p, tgt_kahan_ptr=kahan, tau=0.0, tau_ptr=m_scale,
            monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale, BLOCKS_PER_PROGRAM=blocks_per_program,
            IS_FIRST_STEP=False, WEIGHT_MODE=weight_mode, USE_CAUTIOUS=use_cautious,
            M_STOCHASTIC=m_stochastic, USE_L1_LUT=use_l1_lut, PHILOX_ROUNDS=philox_rounds,
            CAPTURED_TENSORS=True, HAS_LR_PTR=True, HAS_LR_SCALE=has_lr_scale,
            LUT_CACHE_MOD=lut_cache_mod, EPILOGUE=EPILOGUE_NONE, M_CODEBOOK=m_codebook,
            CAUTIOUS_MAX_SCALE=cautious_max_scale, TILE_ROWS=tile_rows,
            HAS_CTA_OFFSET=(c_off > 0), cta_offset=c_off, NV_NOFTZ_PTX=needs_nv_noftz_ptx(p.device), one_m_beta1=1.0 - float(beta1), one_m_beta2=1.0 - float(beta2), **extra_kw,
        )  # fmt: skip
def _step_moe3d_captured_impl(
    p_2d: torch.Tensor, g_2d: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor,
    v_q: torch.Tensor, v_scale: torch.Tensor, kahan_arg: torch.Tensor,
    active_mask: torch.Tensor, expert_steps: torch.Tensor, id_map_arg: torch.Tensor,
    lr_scale_t: torch.Tensor, lr_t: torch.Tensor, packed_tbl: torch.Tensor,
    sqrt_pair_u64: torch.Tensor, monitor_row: torch.Tensor, monitor_cnt: torch.Tensor,
    expert_numel: int, blocks_per_expert: int, beta1: float, beta2: float, eps: float,
    weight_decay: float, eco_ef_gain: float, eco_ef_cap: float, base_seed_i64: int,
    blocks_per_program: int, weight_mode: int, use_cautious: bool, m_stochastic: bool,
    use_l1_lut: bool, has_active_mask: bool, has_lr_scale: bool, has_monitor: bool,
    philox_rounds: int, lut_cache_mod: str, num_warps: int, num_stages: int,
    maxnreg: int = -1, waves_per_eu: int = -1, m_codebook: int = 0,
    cautious_max_scale: float = 0.0,
) -> None:  # fmt: skip
    """Device-resident static-grid MoE3D launch compatible with `torch.compile` and CUDAGraph."""
    grid = (p_2d.shape[0], triton.cdiv(blocks_per_expert, blocks_per_program))
    _wrap_launch(zipsr_moe3d_shell_kernel)[grid](
        p_2d, g_2d, m_q, m_scale, v_q, v_scale, kahan_arg, active_mask, expert_steps, id_map_arg,
        lr_scale_t, expert_numel, blocks_per_expert, 0.0, beta1, beta2, eps, weight_decay,
        eco_ef_gain, eco_ef_cap, base_seed_i64, packed_tbl, sqrt_pair_u64,
        BLOCKS_PER_PROGRAM=blocks_per_program, WEIGHT_MODE=weight_mode, USE_CAUTIOUS=use_cautious,
        M_STOCHASTIC=m_stochastic, USE_L1_LUT=use_l1_lut, HAS_ACTIVE_MASK=has_active_mask,
        HAS_EXPERT_ID_MAP=False, HAS_LR_SCALE=has_lr_scale, SPARSE_PG_INDEXING=False,
        PHILOX_ROUNDS=philox_rounds, LUT_CACHE_MOD=lut_cache_mod, lr_ptr=lr_t,
        monitor_row_ptr=monitor_row, monitor_cnt_ptr=monitor_cnt, CAPTURED_TENSORS=True,
        EPILOGUE=(EPILOGUE_MONITOR if has_monitor else EPILOGUE_NONE), M_CODEBOOK=m_codebook,
        CAUTIOUS_MAX_SCALE=cautious_max_scale, NV_NOFTZ_PTX=needs_nv_noftz_ptx(p_2d.device), one_m_beta1=1.0 - float(beta1), one_m_beta2=1.0 - float(beta2),
        **_build_extra_launch_kw(num_warps, num_stages, maxnreg, waves_per_eu, enable_reflect_ftz=(False if should_disable_reflect_ftz(p_2d.device) else None), enable_fp_fusion=(False if should_disable_fp_fusion(p_2d.device) else None)),
    )  # fmt: skip
_TRITON_OP_MODE, _MOE3D_CUSTOM_OP_MODE = register_default_shell_ops(
    _step_single_impl, _step_single_captured_impl, _step_moe3d_captured_impl
)
__all__ = [
    "_MOE3D_CUSTOM_OP_MODE",
    "_TRITON_OP_MODE",
    "_register_triton_or_custom_op",
    "_step_moe3d_captured_impl",
    "_step_single_captured_impl",
    "_step_single_impl",
    "_zipsr_mt_cap_prep_kernel",
    "check_epilogue_supported",
    "zipsr_moe3d_shell_kernel",
    "zipsr_multitensor_shell_kernel",
    "zipsr_mxfp8_dual_shell_kernel",
    "zipsr_single_shell_kernel",
]
