# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Canonical single-block `@triton.jit` 4-bit ZipSR-AdamW core step."""
from __future__ import annotations

from ..backend import _triton_jit, tl
from ..nv_noftz_math import nv_add_rn, nv_div_rn, nv_mul_rn, nv_sqrt_rn
from .quant_helpers import (
    _bf16_half_ulp_f32,
    _dequant_dyn4_reg,
    _dequant_dynsigned_reg,
    _dequant_nf4_reg,
    _emit_target_ema_block,
    _f32_to_e8m0_rceil_triton,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
    _quant_dynsigned_rtn_reg_mul,
    _quant_dynsigned_sr_l1_mul,
    _quant_dynsigned_sr_reg_mul,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
    _swizzle_32_4_4_idx,
)

@_triton_jit
def _compute_monitor_block(
    w,
    eff_lr_f,
    upd,
    cm,
    mask_128,
    valid_f,
    USE_CAUTIOUS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr,
):
    _mon_hu = _bf16_half_ulp_f32(w)
    _abs_dw = tl.abs(eff_lr_f * upd)
    _safe_ulp = tl.where(_mon_hu > 0.0, 2.0 * _mon_hu, 1.0)
    _sub_raw = (_abs_dw < _mon_hu).to(tl.float32)
    _mon_sub = _sub_raw * valid_f if HAS_MASK else _sub_raw
    _rho_m = ((_mon_hu > 0.0) & mask_128) if HAS_MASK else (_mon_hu > 0.0)
    _rho_cap = tl.minimum(nv_div_rn(_abs_dw, _safe_ulp, NV_NOFTZ_PTX), 1.0e6)
    mon_rho = tl.sum(tl.where(_rho_m, _rho_cap, 0.0), axis=0)
    mon_valid = tl.sum(valid_f, axis=0) if HAS_MASK else 128.0
    mon_caut = tl.sum(cm, axis=0) if USE_CAUTIOUS else mon_valid
    return tl.sum(_mon_sub, axis=0), mon_caut, mon_valid, mon_rho


@_triton_jit
def _emit_delta_epilogue(
    _w_old_bits,
    _w_new_bits,
    _dm,
    _bc,
    elem_base,
    offs_128,
    delta_idx_ptr,
    delta_val_ptr,
    delta_cursor_ptr,
    delta_ovf_ptr,
    delta_max_entries,
    delta_desc_ptr,
    DELTA_MODE: tl.constexpr,
    USE_DELTA_DESC: tl.constexpr,
):
    if _bc > 0:
        if USE_DELTA_DESC:
            _d_idx_ptr = tl.load(delta_desc_ptr + 0).to(tl.pointer_type(tl.int32))
            _d_val_ptr = tl.load(delta_desc_ptr + 1).to(tl.pointer_type(tl.uint16))
            _d_cur_ptr = tl.load(delta_desc_ptr + 2).to(tl.pointer_type(tl.int32))
            _d_ovf_ptr = tl.load(delta_desc_ptr + 3).to(tl.pointer_type(tl.int32))
            _d_max_e = tl.load(delta_desc_ptr + 4).to(tl.int64)
        else:
            _d_idx_ptr = delta_idx_ptr
            _d_val_ptr = delta_val_ptr
            _d_cur_ptr = delta_cursor_ptr
            _d_ovf_ptr = delta_ovf_ptr
            _d_max_e = delta_max_entries
        _bd64 = tl.atomic_add(_d_cur_ptr, _bc).to(tl.int64)
        _elem_ok = (elem_base + 127) <= 0x7FFFFFFF
        _in_bounds = (_bd64 >= 0) & (_bd64 + _bc.to(tl.int64) <= _d_max_e)
        if _elem_ok & _in_bounds:
            _lp64 = tl.maximum(tl.cumsum(_dm.to(tl.int32), axis=0) - 1, 0).to(tl.int64)
            _emit = (_w_old_bits ^ _w_new_bits) if DELTA_MODE == 1 else _w_new_bits
            _g_idx = (elem_base + offs_128.to(tl.int64)).to(tl.int32)
            tl.store(_d_idx_ptr + _bd64 + _lp64, _g_idx, mask=_dm)
            tl.store(_d_val_ptr + _bd64 + _lp64, _emit.to(tl.uint16), mask=_dm)
        else:
            tl.atomic_or(_d_ovf_ptr, 1)


@_triton_jit
def _emit_fp8_epilogue(
    w_post_f32,
    elem_base,
    blk_id_64,
    offs_128,
    fp8_row_data_ptr,
    fp8_row_scale_ptr,
    amax_out_ptr,
    n_cols_64,
    t_mul,
    cta_amax_in,
    FP8_SUBMODE: tl.constexpr,
    SCALE_IS_INV: tl.constexpr,
    HAS_AMAX_OUT: tl.constexpr,
    SWIZZLE_32_4_4: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr,
):
    if FP8_SUBMODE == 0 or FP8_SUBMODE == 3:
        offs_4 = tl.arange(0, 4)
        w_4x32 = tl.reshape(w_post_f32, (4, 32))
        e8m0_4, rcp_4 = _f32_to_e8m0_rceil_triton(
            tl.max(tl.abs(w_4x32), axis=1),
            NV_NOFTZ_PTX,
        )
        q_4x32 = tl.minimum(tl.maximum(w_4x32 * rcp_4[:, None], -448.0), 448.0).to(
            tl.float8e4nv
        )
        tl.store(fp8_row_data_ptr + elem_base + offs_128, tl.reshape(q_4x32, (128,)))
        if SWIZZLE_32_4_4:
            ncb_64 = ((n_cols_64 // 32) + 3) // 4
            c_64 = ((elem_base % n_cols_64) // 32) + offs_4.to(tl.int64)
            s_idx = _swizzle_32_4_4_idx(elem_base // n_cols_64, c_64, ncb_64)
            tl.store(fp8_row_scale_ptr + s_idx, e8m0_4)
        else:
            tl.store(fp8_row_scale_ptr + blk_id_64 * 4 + offs_4, e8m0_4)
        return cta_amax_in
    if FP8_SUBMODE == 1:
        row_id = elem_base // n_cols_64
        r_sc = tl.load(fp8_row_scale_ptr + row_id).to(tl.float32)
        r_mul = (
            nv_div_rn(1.0, tl.maximum(r_sc, 1e-30), NV_NOFTZ_PTX)
            if SCALE_IS_INV
            else r_sc
        )
        q_128 = tl.minimum(tl.maximum(w_post_f32 * r_mul, -448.0), 448.0).to(
            tl.float8e4nv
        )
        tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
        if HAS_AMAX_OUT:
            blk_amax = tl.max(tl.abs(w_post_f32), axis=0)
            tl.atomic_max(amax_out_ptr + row_id, blk_amax.to(tl.int32, bitcast=True))
        return cta_amax_in
    q_128 = tl.minimum(tl.maximum(w_post_f32 * t_mul, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
    if HAS_AMAX_OUT:
        return tl.maximum(cta_amax_in, tl.max(tl.abs(w_post_f32), axis=0))
    return cta_amax_in


@_triton_jit
def _emit_tgt_ema_rng(
    tgt_blk,
    tk_blk,
    offs_128,
    w_post_f32,
    r_word,
    tau_f,
    one_m_tau_f,
    TARGET_MODE: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr,
):
    u_word = r_word.to(tl.uint32, bitcast=True)
    r16 = tl.reshape(tl.join(u_word & 0xFFFF, (u_word >> 16) & 0xFFFF), (128,))
    _emit_target_ema_block(
        tgt_blk,
        tk_blk,
        offs_128,
        w_post_f32,
        r16,
        tau_f,
        one_m_tau_f,
        TARGET_MODE=TARGET_MODE,
        NV_NOFTZ_PTX=NV_NOFTZ_PTX,
    )


@_triton_jit
def _store_p_and_dirty_bitmap(
    p_blk,
    w_new_out,
    offs_128,
    mask_128,
    blk_id_64,
    _any_dirty,
    delta_desc_ptr,
    dirty_bitmap_ptr,
    SKIP_STORE: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_DIRTY_BITMAP: tl.constexpr,
    USE_DELTA_DESC: tl.constexpr,
):
    if (not SKIP_STORE) or _any_dirty:
        if HAS_MASK:
            tl.store(p_blk + offs_128, w_new_out, mask=mask_128)
        else:
            tl.store(p_blk + offs_128, w_new_out)
    if HAS_DIRTY_BITMAP and _any_dirty:
        _bm_ptr = (
            tl.load(delta_desc_ptr + 5).to(tl.pointer_type(tl.uint32))
            if USE_DELTA_DESC
            else dirty_bitmap_ptr
        )
        _bit = tl.full((), 1, dtype=tl.uint32) << (blk_id_64 & 31).to(tl.uint32)
        tl.atomic_or(_bm_ptr + (blk_id_64 >> 5), _bit)


@_triton_jit
def _zipsr_adamw_block_step_device(
    p_blk, g_blk, mq_blk, vq_blk, ms_elem_ptr, vs_elem_ptr, k_blk, packed_tbl_ptr,
    sqrt_pair_u64_ptr, elem_base, byte_base, blk_id_64, eff_lr_f, b1_f, one_m_b1, b2_f,
    one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f,
    nonzero_lr, is_first_rt, seed_u64, c2_scalar, c3_scalar, offs_128, offs_64, mask_128,
    valid_f, fp8_row_data_ptr, fp8_row_scale_ptr, amax_out_ptr, n_cols_64, t_mul, cta_amax_in,
    tgt_blk, tk_blk, tau_f, one_m_tau_f, valid_tau, WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr, M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr, LUT_CACHE_MOD: tl.constexpr, HAS_MASK: tl.constexpr = False,
    EPILOGUE: tl.constexpr = 0, FP8_SUBMODE: tl.constexpr = 0, SCALE_IS_INV: tl.constexpr = False,
    HAS_AMAX_OUT: tl.constexpr = False, TARGET_MODE: tl.constexpr = 0,
    IS_FIRST_STATIC: tl.constexpr = False, CAPTURED_TENSORS: tl.constexpr = False,
    ALWAYS_RT_FIRST: tl.constexpr = False, M_CODEBOOK: tl.constexpr = 0,
    delta_idx_ptr=None, delta_val_ptr=None, delta_cursor_ptr=None, delta_ovf_ptr=None,
    delta_max_entries=0, DELTA_MODE: tl.constexpr = 0, SWIZZLE_32_4_4: tl.constexpr = False,
    CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0, IN_PLACE_DONATED: tl.constexpr = True,
    SKIP_ZERO_DIRTY_STORE: tl.constexpr = False, HAS_DIRTY_BITMAP: tl.constexpr = False,
    dirty_bitmap_ptr=None, USE_DELTA_DESC: tl.constexpr = False, delta_desc_ptr=None,
    NV_NOFTZ_PTX: tl.constexpr = False, HAS_GRAD_SCALE: tl.constexpr = False,
    inv_grad_scale=1.0,
):  # fmt: skip
    """Single canonical block-128 ZipSR-AdamW step core with composable `tl.constexpr EPILOGUE`."""
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    tgt_seed_xor: tl.constexpr = 0x517CC1B727220A95
    tl.static_assert(not (EPILOGUE == 4 and WEIGHT_MODE == 0), "EPILOGUE=4 forbids FP32_MASTER")
    tl.static_assert(not (SKIP_ZERO_DIRTY_STORE and not IN_PLACE_DONATED), "SKIP_ZERO_DIRTY_STORE requires IN_PLACE_DONATED=True")
    w = tl.load(p_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32) if HAS_MASK else tl.load(p_blk + offs_128).to(tl.float32)
    g = tl.load(g_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32) if HAS_MASK else tl.load(g_blk + offs_128).to(tl.float32)
    if HAS_GRAD_SCALE:
        g = g * inv_grad_scale.to(tl.float32)
    if (IS_FIRST_STATIC and not CAPTURED_TENSORS) and not ALWAYS_RT_FIRST:
        m_prev, v_prev = tl.zeros([128], dtype=tl.float32), tl.zeros([128], dtype=tl.float32)
    elif ALWAYS_RT_FIRST and is_first_rt:
        m_prev, v_prev = tl.zeros([128], dtype=tl.float32), tl.zeros([128], dtype=tl.float32)
    else:
        ms_prev, vs_prev = tl.load(ms_elem_ptr).to(tl.float32), tl.load(vs_elem_ptr).to(tl.float32)
        mb_prev, vb_prev = tl.load(mq_blk + offs_64), tl.load(vq_blk + offs_64)
        mc_128 = tl.reshape(tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)), (128,))
        vc_128 = tl.reshape(tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)), (128,))
        if USE_L1_LUT:
            m_dec = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
            v_dec = tl.load(packed_tbl_ptr + (vc_128 + 16), cache_modifier=LUT_CACHE_MOD) * vs_prev
        else:
            m_dec = (_dequant_dynsigned_reg(mc_128) if M_CODEBOOK == 1 else _dequant_nf4_reg(mc_128)) * ms_prev
            v_dec = _dequant_dyn4_reg(vc_128) * vs_prev
        z_128 = tl.zeros([128], dtype=tl.float32)
        m_prev = tl.where(is_first_rt, z_128, m_dec) if (CAPTURED_TENSORS and not ALWAYS_RT_FIRST) else m_dec
        v_prev = tl.where(is_first_rt, z_128, v_dec) if (CAPTURED_TENSORS and not ALWAYS_RT_FIRST) else v_dec
    m_new = (b1_f * m_prev + one_m_b1 * g) * valid_f if HAS_MASK else (b1_f * m_prev + one_m_b1 * g)
    v_pos = tl.maximum(b2_f * v_prev + one_m_b2 * (g * g), 0.0)
    if HAS_MASK:
        v_pos = v_pos * valid_f
    sqrt_v_bc2 = nv_mul_rn(nv_sqrt_rn(v_pos, NV_NOFTZ_PTX), inv_sbc2_f, NV_NOFTZ_PTX)
    den = nv_add_rn(sqrt_v_bc2, eps_f, NV_NOFTZ_PTX)
    inv_den = nv_div_rn(1.0, den, NV_NOFTZ_PTX)
    upd = (m_new * inv_bc1_f) * inv_den
    if USE_CAUTIOUS:
        cm = ((m_new * g) > 0.0).to(tl.float32) * valid_f if HAS_MASK else tl.where((m_new * g) > 0.0, 1.0, 0.0)
        act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
        c_scale = nv_div_rn(tl.maximum(tl.sum(valid_f, axis=0), 1.0) if HAS_MASK else 128.0, act_c, NV_NOFTZ_PTX)
        if CAUTIOUS_MAX_SCALE > 0.0:
            c_scale = tl.minimum(c_scale, CAUTIOUS_MAX_SCALE)
        upd = upd * cm * c_scale
    else:
        cm = valid_f
    if EPILOGUE == 3:
        mon_sub_add, mon_caut_add, mon_valid_add, mon_rho_add = _compute_monitor_block(
            w, eff_lr_f, upd, cm, mask_128, valid_f, USE_CAUTIOUS=USE_CAUTIOUS, HAS_MASK=HAS_MASK, NV_NOFTZ_PTX=NV_NOFTZ_PTX
        )
    else:
        mon_sub_add, mon_caut_add, mon_valid_add, mon_rho_add = 0.0, 0.0, 0.0, 0.0
    c0_vec = (byte_base & 0xFFFFFFFF).to(tl.uint32) + offs_64.to(tl.uint32)
    c1_scalar = ((byte_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    r0, r1, r2, r3 = _philox4x32_scalar_hi(seed_u64, c0_vec, c1_scalar, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS)
    u0, u1, u2 = r0.to(tl.uint32, bitcast=True), r1.to(tl.uint32, bitcast=True), r2.to(tl.uint32, bitcast=True)
    skip_p_store_enabled: tl.constexpr = IN_PLACE_DONATED and SKIP_ZERO_DIRTY_STORE
    if WEIGHT_MODE == 0:
        w_ideal = tl.where(nonzero_lr, (w * decay_f) - eff_lr_f * upd, w * decay_f)
        w_new_out = w_ideal.to(p_blk.dtype.element_ty)
        w_post_f32, m_store = w_new_out.to(tl.float32), m_new
    elif WEIGHT_MODE == 1:
        w_ideal = tl.where(nonzero_lr, (w * decay_f) - eff_lr_f * upd, w * decay_f)
        w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,)))
        w_new_out, w_post_f32, m_store = w_new.to(p_blk.dtype.element_ty), w_new.to(tl.float32), m_new
    elif WEIGHT_MODE == 2:
        k_prev_i8 = tl.load(k_blk + offs_128, mask=mask_128, other=0) if HAS_MASK else tl.load(k_blk + offs_128)
        w_eff = w + (k_prev_i8.to(tl.float32) * 0.007874015718698502) * _bf16_half_ulp_f32(w)
        w_ideal = tl.where(nonzero_lr, (w_eff * decay_f) - eff_lr_f * upd, w_eff * decay_f)
        w_new = w_ideal.to(tl.bfloat16)
        k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new.to(tl.float32), _bf16_half_ulp_f32(w_new.to(tl.float32)), NV_NOFTZ_PTX)
        skip_kahan = (eff_lr_f == 0.0) & (decay_f == 1.0)
        w_store, k_store = tl.where(skip_kahan, w.to(tl.bfloat16), w_new), tl.where(skip_kahan, k_prev_i8, k_new)
        # BG-W1-07: Kahan residual k_blk MUST always write back even when p_blk is clean.
        if HAS_MASK:
            tl.store(k_blk + offs_128, k_store, mask=mask_128)
        else:
            tl.store(k_blk + offs_128, k_store)
        w_new_out, w_post_f32, m_store = w_store.to(p_blk.dtype.element_ty), w_store.to(tl.float32), m_new
    else:
        w_ideal = tl.where(nonzero_lr, (w * decay_f) - eff_lr_f * upd, w * decay_f)
        w_new = w_ideal.to(tl.bfloat16)
        w_new_out, w_post_f32 = w_new.to(p_blk.dtype.element_ty), w_new.to(tl.float32)
        fb = tl.where(nonzero_lr, eco_gain_f * (w_post_f32 - w_ideal) * den * bc1_f * inv_lr_f, 0.0)
        cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
        m_store = (m_new + tl.minimum(tl.maximum(fb, -cap), cap)) * (valid_f if HAS_MASK else 1.0)
    if (skip_p_store_enabled or HAS_DIRTY_BITMAP) or (EPILOGUE == 3 or EPILOGUE == 4):
        _w_old_bits = w.to(tl.uint32, bitcast=True) if WEIGHT_MODE == 0 else w.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        _w_new_bits = w_post_f32.to(tl.uint32, bitcast=True) if WEIGHT_MODE == 0 else w_post_f32.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        _dirty_b = (_w_old_bits ^ _w_new_bits) != 0
        _dm = (_dirty_b & mask_128) if HAS_MASK else _dirty_b
        _bc = tl.sum(_dm.to(tl.int32), axis=0)
        _any_dirty = _bc != 0
    else:
        _w_old_bits, _w_new_bits, _dirty_b, _dm = offs_128, offs_128, offs_128 < 0, offs_128 < 0
        _bc, _any_dirty = tl.full((), 0, dtype=tl.int32), True
    _store_p_and_dirty_bitmap(p_blk, w_new_out, offs_128, mask_128, blk_id_64, _any_dirty, delta_desc_ptr, dirty_bitmap_ptr, SKIP_STORE=skip_p_store_enabled, HAS_MASK=HAS_MASK, HAS_DIRTY_BITMAP=HAS_DIRTY_BITMAP, USE_DELTA_DESC=USE_DELTA_DESC)
    mon_flip_add = tl.sum(_dirty_b.to(tl.float32) * valid_f if HAS_MASK else _dirty_b.to(tl.float32), axis=0) if EPILOGUE == 3 else 0.0
    if EPILOGUE == 4:
        _emit_delta_epilogue(_w_old_bits, _w_new_bits, _dm, _bc, elem_base, offs_128, delta_idx_ptr, delta_val_ptr, delta_cursor_ptr, delta_ovf_ptr, delta_max_entries, delta_desc_ptr, DELTA_MODE=DELTA_MODE, USE_DELTA_DESC=USE_DELTA_DESC)
    cta_amax_out = _emit_fp8_epilogue(w_post_f32, elem_base, blk_id_64, offs_128, fp8_row_data_ptr, fp8_row_scale_ptr, amax_out_ptr, n_cols_64, t_mul, cta_amax_in, FP8_SUBMODE=FP8_SUBMODE, SCALE_IS_INV=SCALE_IS_INV, HAS_AMAX_OUT=HAS_AMAX_OUT, SWIZZLE_32_4_4=SWIZZLE_32_4_4, NV_NOFTZ_PTX=NV_NOFTZ_PTX) if EPILOGUE == 1 else cta_amax_in
    if EPILOGUE == 2 and (not M_STOCHASTIC and valid_tau):
        _emit_tgt_ema_rng(tgt_blk, tk_blk, offs_128, w_post_f32, r3, tau_f, one_m_tau_f, TARGET_MODE=TARGET_MODE, NV_NOFTZ_PTX=NV_NOFTZ_PTX)
    m_sc_new, v_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f), tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
    inv_m_sc, inv_v_sc = nv_div_rn(1.0, m_sc_new, NV_NOFTZ_PTX), nv_div_rn(1.0, v_sc_new, NV_NOFTZ_PTX)
    scale_sqrt_bc2 = nv_sqrt_rn(v_sc_new, NV_NOFTZ_PTX) * inv_sbc2_f
    inv_scale_sqrt_bc2 = nv_div_rn(1.0, tl.maximum(scale_sqrt_bc2, 1e-30), NV_NOFTZ_PTX)
    if M_STOCHASTIC:
        u3 = r3.to(tl.uint32, bitcast=True)
        um_128 = tl.reshape(tl.join((u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05, ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05), (128,))
        if M_CODEBOOK == 1:
            q_m = _quant_dynsigned_sr_l1_mul(m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD, NV_NOFTZ_PTX=NV_NOFTZ_PTX) if USE_L1_LUT else _quant_dynsigned_sr_reg_mul(m_store, inv_m_sc, um_128, NV_NOFTZ_PTX)
        else:
            q_m = _quant_nf4_sr_l1_mul(m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD, NV_NOFTZ_PTX=NV_NOFTZ_PTX) if USE_L1_LUT else _quant_nf4_sr_reg_mul(m_store, inv_m_sc, um_128, NV_NOFTZ_PTX)
    else:
        q_m = _quant_dynsigned_rtn_reg_mul(m_store, inv_m_sc) if M_CODEBOOK == 1 else _quant_nf4_rtn_reg_mul(m_store, inv_m_sc)
    uv_128 = tl.reshape(tl.join((u1 >> 8).to(tl.float32) * 5.960464477539063e-08, (u2 >> 8).to(tl.float32) * 5.960464477539063e-08), (128,))
    q_v = _quant_zipsr_dyn4_l1_nodiv(v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc_new, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps_f, uv_128, packed_tbl_ptr, sqrt_pair_u64_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD) if USE_L1_LUT else _quant_zipsr_dyn4_reg_nodiv(v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc_new, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps_f, uv_128)
    if M_CODEBOOK == 1:
        q_v = tl.where((q_m != 7) & (q_v == 0) & (v_pos > 0.0), tl.full([128], 1, dtype=tl.uint8), q_v)
    if HAS_MASK:
        q_m, q_v = tl.where(mask_128, q_m, tl.full([128], 7, dtype=tl.uint8)), tl.where(mask_128, q_v, tl.zeros([128], dtype=tl.uint8))
    qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
    qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
    tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
    tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
    tl.store(ms_elem_ptr, m_sc_new)
    tl.store(vs_elem_ptr, v_sc_new)
    if EPILOGUE == 2 and (M_STOCHASTIC and valid_tau):
        rt0 = _philox4x32_scalar_hi(seed_u64 ^ tl.full((), tgt_seed_xor, dtype=tl.uint64), c0_vec, c1_scalar ^ tl.full((), 1, dtype=tl.uint32), c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS)[0]
        _emit_tgt_ema_rng(tgt_blk, tk_blk, offs_128, w_post_f32, rt0, tau_f, one_m_tau_f, TARGET_MODE=TARGET_MODE, NV_NOFTZ_PTX=NV_NOFTZ_PTX)
    return cta_amax_out, mon_sub_add, mon_caut_add, mon_flip_add, mon_valid_add, mon_rho_add
__all__ = ["_zipsr_adamw_block_step_device"]
