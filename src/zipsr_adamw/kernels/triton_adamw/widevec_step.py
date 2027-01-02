# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Continuous 1D-coalesced wide-vector Triton core (`BLOCK_ELEMS in {1024, 2048, 4096}`)."""
from __future__ import annotations

from ..backend import _triton_jit, tl
from ..nv_noftz_math import nv_add_rn, nv_div_rn, nv_mul_rn, nv_sqrt_rn, nv_sub_rn
from .quant_helpers import (
    _bf16_half_ulp_f32, _dequant_dyn4_reg, _dequant_dynsigned_reg, _dequant_nf4_reg,
    _fp32_to_bf16_sr_u16_triton, _pack_kahan_i8_rtn_triton, _quant_dynsigned_rtn_reg_mul,
    _quant_dynsigned_sr_l1_mul, _quant_dynsigned_sr_reg_mul, _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul, _quant_nf4_sr_reg_mul, _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
)
from .tile2d_step import _philox4x32_2d

@_triton_jit
def _write_weight_widevec(
    p_ptr, kahan_ptr, w, g, m_new, upd, den, u0, e_o, m_e,
    eff_lr_f, decay_f, bc1_f, inv_lr_f, nonzero_lr, eco_gain_f, eco_cap_f,
    BLOCK_ELEMS: tl.constexpr, N_MICRO: tl.constexpr, WEIGHT_MODE: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr = False,
):
    m_store = m_new
    if WEIGHT_MODE == 2:
        kp = tl.reshape(tl.load(kahan_ptr + e_o, mask=m_e, other=0), (N_MICRO, 128))
        k_term = (kp.to(tl.float32) * 0.007874015718698502) * _bf16_half_ulp_f32(w)
        w_base = nv_add_rn(w, k_term, NV_NOFTZ_PTX)
    else:
        kp = w.to(tl.int8)
        w_base = w
    w_dec = nv_mul_rn(w_base, decay_f, NV_NOFTZ_PTX)
    wi = tl.where(
        nonzero_lr,
        nv_sub_rn(w_dec, nv_mul_rn(eff_lr_f, upd, NV_NOFTZ_PTX), NV_NOFTZ_PTX),
        w_dec,
    )
    if WEIGHT_MODE == 0:
        w_out = wi.to(p_ptr.dtype.element_ty)
        tl.store(p_ptr + e_o, tl.reshape(w_out, (BLOCK_ELEMS,)), mask=m_e)
        return w_out.to(tl.float32), m_store
    if WEIGHT_MODE == 1:
        r16 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (N_MICRO, 128))
        wn = _fp32_to_bf16_sr_u16_triton(wi, r16)
        tl.store(p_ptr + e_o, tl.reshape(wn.to(p_ptr.dtype.element_ty), (BLOCK_ELEMS,)), mask=m_e)
        return wn.to(tl.float32), m_store
    wn = wi.to(tl.bfloat16)
    wn_f = wn.to(tl.float32)
    if WEIGHT_MODE == 2:
        kn = _pack_kahan_i8_rtn_triton(wi - wn_f, _bf16_half_ulp_f32(wn_f), NV_NOFTZ_PTX)
        sk = (eff_lr_f == 0.0) & (decay_f == 1.0)
        ws = tl.where(sk, w.to(tl.bfloat16), wn)
        ks = tl.where(sk, kp, kn)
        tl.store(p_ptr + e_o, tl.reshape(ws.to(p_ptr.dtype.element_ty), (BLOCK_ELEMS,)), mask=m_e)
        tl.store(kahan_ptr + e_o, tl.reshape(ks, (BLOCK_ELEMS,)), mask=m_e)
        return ws.to(tl.float32), m_store
    tl.store(p_ptr + e_o, tl.reshape(wn.to(p_ptr.dtype.element_ty), (BLOCK_ELEMS,)), mask=m_e)
    fb = tl.where(nonzero_lr, eco_gain_f * (wn_f - wi) * den * bc1_f * inv_lr_f, 0.0)
    cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
    m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)
    return wn_f, m_store

@_triton_jit
def _wv_quant_store_and_mon(
    mq_ptr, vq_ptr, ms_ptr, vs_ptr, packed_tbl_ptr, sqrt_pair_u64_ptr,
    b_o, s_o, m_b, m_s, w, w_post, m_store, v_pos, sqrt_v, inv_den, upd, cm,
    eff_lr_f, eps_f, inv_sbc2_f, u1, u2, r3,
    N_MICRO: tl.constexpr, HALF_ELEMS: tl.constexpr, WEIGHT_MODE: tl.constexpr,
    USE_CAUTIOUS: tl.constexpr, M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr, EPILOGUE: tl.constexpr, M_CODEBOOK: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr,
):
    m_sc = tl.minimum(
        tl.maximum(tl.max(tl.abs(m_store), axis=1, keep_dims=True), 1e-12),
        3.4028234663852886e38,
    )
    v_sc = tl.minimum(
        tl.maximum(tl.max(v_pos, axis=1, keep_dims=True), 1e-12),
        3.4028234663852886e38,
    )
    inv_ms = nv_div_rn(1.0, m_sc, NV_NOFTZ_PTX)
    inv_vs = nv_div_rn(1.0, v_sc, NV_NOFTZ_PTX)
    ss = nv_mul_rn(nv_sqrt_rn(v_sc, NV_NOFTZ_PTX), inv_sbc2_f, NV_NOFTZ_PTX)
    inv_ss = nv_div_rn(1.0, tl.maximum(ss, 1e-30), NV_NOFTZ_PTX)
    if M_STOCHASTIC:
        u3 = r3.to(tl.uint32, bitcast=True)
        um_lo = (u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05
        um_hi = ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05
        um = tl.reshape(tl.join(um_lo, um_hi), (N_MICRO, 128))
        if M_CODEBOOK == 1:
            q_m = (
                _quant_dynsigned_sr_l1_mul(m_store, inv_ms, um, packed_tbl_ptr, LUT_CACHE_MOD, NV_NOFTZ_PTX)
                if USE_L1_LUT
                else _quant_dynsigned_sr_reg_mul(m_store, inv_ms, um, NV_NOFTZ_PTX)
            )
        else:
            q_m = (
                _quant_nf4_sr_l1_mul(m_store, inv_ms, um, packed_tbl_ptr, LUT_CACHE_MOD, NV_NOFTZ_PTX)
                if USE_L1_LUT
                else _quant_nf4_sr_reg_mul(m_store, inv_ms, um, NV_NOFTZ_PTX)
            )
    else:
        q_m = (
            _quant_dynsigned_rtn_reg_mul(m_store, inv_ms)
            if M_CODEBOOK == 1
            else _quant_nf4_rtn_reg_mul(m_store, inv_ms)
        )
    uv_lo = (u1 >> 8).to(tl.float32) * 5.960464477539063e-08
    uv_hi = (u2 >> 8).to(tl.float32) * 5.960464477539063e-08
    uv = tl.reshape(tl.join(uv_lo, uv_hi), (N_MICRO, 128))
    if USE_L1_LUT:
        q_v = _quant_zipsr_dyn4_l1_nodiv(
            v_pos, sqrt_v, inv_den, inv_vs, v_sc, ss, inv_ss, eps_f, uv,
            packed_tbl_ptr, sqrt_pair_u64_ptr, LUT_CACHE_MOD,
        )
    else:
        q_v = _quant_zipsr_dyn4_reg_nodiv(
            v_pos, sqrt_v, inv_den, inv_vs, v_sc, ss, inv_ss, eps_f, uv,
        )
    if M_CODEBOOK == 1:
        one_u8 = tl.full([N_MICRO, 128], 1, dtype=tl.uint8)
        q_v = tl.where((q_m != 7) & (q_v == 0) & (v_pos > 0.0), one_u8, q_v)
    qe_m, qo_m = tl.split(tl.reshape(q_m, (N_MICRO, 64, 2)))
    qe_v, qo_v = tl.split(tl.reshape(q_v, (N_MICRO, 64, 2)))
    tl.store(mq_ptr + b_o, tl.reshape((qe_m | (qo_m << 4)).to(tl.uint8), (HALF_ELEMS,)), mask=m_b)
    tl.store(vq_ptr + b_o, tl.reshape((qe_v | (qo_v << 4)).to(tl.uint8), (HALF_ELEMS,)), mask=m_b)
    tl.store(ms_ptr + s_o, tl.reshape(m_sc, (N_MICRO,)), mask=m_s)
    tl.store(vs_ptr + s_o, tl.reshape(v_sc, (N_MICRO,)), mask=m_s)
    if EPILOGUE != 3:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    hu = _bf16_half_ulp_f32(w)
    adw = tl.abs(eff_lr_f * upd)
    sulp = tl.where(hu > 0.0, 2.0 * hu, 1.0)
    wb_o = w.to(tl.uint32, bitcast=True) if WEIGHT_MODE == 0 else w.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    wb_n = w_post.to(tl.uint32, bitcast=True) if WEIGHT_MODE == 0 else w_post.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    rf = m_s.to(tl.float32)
    m_sub = tl.sum(tl.sum((adw < hu).to(tl.float32), axis=1) * rf, axis=0)
    rho_r = tl.where(hu > 0.0, tl.minimum(nv_div_rn(adw, sulp, NV_NOFTZ_PTX), 1.0e6), 0.0)
    m_rho = tl.sum(tl.sum(rho_r, axis=1) * rf, axis=0)
    caut_r = tl.sum(cm, axis=1) if USE_CAUTIOUS else tl.full([N_MICRO], 128.0, dtype=tl.float32)
    m_caut = tl.sum(caut_r * rf, axis=0)
    m_flip = tl.sum(tl.sum(((wb_o ^ wb_n) != 0).to(tl.float32), axis=1) * rf, axis=0)
    return m_sub, m_caut, m_flip, tl.sum(rf * 128.0, axis=0), m_rho

@_triton_jit
def _zipsr_adamw_widevec_step_device(
    p_ptr, g_ptr, mq_ptr, vq_ptr, ms_ptr, vs_ptr, kahan_ptr,
    packed_tbl_ptr, sqrt_pair_u64_ptr, blk_base, n_blk_64,
    eff_lr_f, b1_f, one_m_b1, b2_f, one_m_b2, inv_bc1_f, bc1_f, inv_sbc2_f,
    eps_f, decay_f, eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt,
    seed_u64, c2_scalar, c3_scalar, BLOCK_ELEMS: tl.constexpr,
    WEIGHT_MODE: tl.constexpr, USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr, LUT_CACHE_MOD: tl.constexpr,
    EPILOGUE: tl.constexpr = 0, IS_FIRST_STATIC: tl.constexpr = False,
    CAPTURED_TENSORS: tl.constexpr = False, M_CODEBOOK: tl.constexpr = 0,
    CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0, NV_NOFTZ_PTX: tl.constexpr = False,
    HAS_GRAD_SCALE: tl.constexpr = False, inv_grad_scale=1.0,
):
    """1D 256B-aligned coalesced loads reshaped zero-copy to `(N_MICRO, 128)` (no SLM, 0-ULP)."""
    N_MICRO: tl.constexpr = BLOCK_ELEMS // 128
    HALF_ELEMS: tl.constexpr = BLOCK_ELEMS // 2
    valid_be = ((BLOCK_ELEMS == 1024) or (BLOCK_ELEMS == 2048)) or (BLOCK_ELEMS == 4096)
    tl.static_assert(valid_be, "widevec BLOCK_ELEMS must be 1024, 2048, or 4096")
    tl.static_assert((EPILOGUE == 0) or (EPILOGUE == 3), "widevec supports EPILOGUE in {0, 3}")
    elem_base = tl.multiple_of(blk_base * 128, BLOCK_ELEMS)
    byte_base = tl.multiple_of(blk_base * 64, HALF_ELEMS)
    offs_e = tl.max_contiguous(tl.arange(0, BLOCK_ELEMS).to(tl.int64), BLOCK_ELEMS)
    offs_b = tl.max_contiguous(tl.arange(0, HALF_ELEMS).to(tl.int64), HALF_ELEMS)
    offs_s = tl.max_contiguous(tl.arange(0, N_MICRO).to(tl.int64), N_MICRO)
    offs_64 = tl.arange(0, 64).to(tl.int64)
    e_o, b_o, s_o = elem_base + offs_e, byte_base + offs_b, blk_base + offs_s
    m_e, m_b, m_s = e_o < (n_blk_64 * 128), b_o < (n_blk_64 * 64), s_o < n_blk_64
    w = tl.reshape(tl.load(p_ptr + e_o, mask=m_e, other=0.0).to(tl.float32), (N_MICRO, 128))
    g = tl.reshape(tl.load(g_ptr + e_o, mask=m_e, other=0.0).to(tl.float32), (N_MICRO, 128))
    if HAS_GRAD_SCALE:
        g = g * inv_grad_scale.to(tl.float32)
    if IS_FIRST_STATIC and not CAPTURED_TENSORS:
        mp = tl.zeros([N_MICRO, 128], dtype=tl.float32)
        vp = tl.zeros([N_MICRO, 128], dtype=tl.float32)
    else:
        ms = tl.reshape(tl.load(ms_ptr + s_o, mask=m_s, other=0.0).to(tl.float32), (N_MICRO, 1))
        vs = tl.reshape(tl.load(vs_ptr + s_o, mask=m_s, other=0.0).to(tl.float32), (N_MICRO, 1))
        mb2 = tl.reshape(tl.load(mq_ptr + b_o, mask=m_b, other=0), (N_MICRO, 64))
        vb2 = tl.reshape(tl.load(vq_ptr + b_o, mask=m_b, other=0), (N_MICRO, 64))
        mc = tl.reshape(tl.join((mb2 & 15).to(tl.int32), ((mb2 >> 4) & 15).to(tl.int32)), (N_MICRO, 128))
        vc = tl.reshape(tl.join((vb2 & 15).to(tl.int32), ((vb2 >> 4) & 15).to(tl.int32)), (N_MICRO, 128))
        if USE_L1_LUT:
            md = tl.load(packed_tbl_ptr + mc, cache_modifier=LUT_CACHE_MOD) * ms
            vd = tl.load(packed_tbl_ptr + (vc + 16), cache_modifier=LUT_CACHE_MOD) * vs
        else:
            md = (_dequant_dynsigned_reg(mc) if M_CODEBOOK == 1 else _dequant_nf4_reg(mc)) * ms
            vd = _dequant_dyn4_reg(vc) * vs
        zr = tl.zeros([N_MICRO, 128], dtype=tl.float32)
        mp = tl.where(is_first_rt, zr, md) if CAPTURED_TENSORS else md
        vp = tl.where(is_first_rt, zr, vd) if CAPTURED_TENSORS else vd
    m_new = nv_add_rn(nv_mul_rn(b1_f, mp, NV_NOFTZ_PTX), nv_mul_rn(one_m_b1, g, NV_NOFTZ_PTX), NV_NOFTZ_PTX)
    g2 = nv_mul_rn(g, g, NV_NOFTZ_PTX)
    v_pos = tl.maximum(
        nv_add_rn(nv_mul_rn(b2_f, vp, NV_NOFTZ_PTX), nv_mul_rn(one_m_b2, g2, NV_NOFTZ_PTX), NV_NOFTZ_PTX),
        0.0,
    )
    sqrt_v = nv_mul_rn(nv_sqrt_rn(v_pos, NV_NOFTZ_PTX), inv_sbc2_f, NV_NOFTZ_PTX)
    den = nv_add_rn(sqrt_v, eps_f, NV_NOFTZ_PTX)
    inv_den = nv_div_rn(1.0, den, NV_NOFTZ_PTX)
    upd = nv_mul_rn(nv_mul_rn(m_new, inv_bc1_f, NV_NOFTZ_PTX), inv_den, NV_NOFTZ_PTX)
    cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
    if USE_CAUTIOUS:
        cs = nv_div_rn(128.0, tl.maximum(tl.sum(cm, axis=1, keep_dims=True), 1.0), NV_NOFTZ_PTX)
        cs = tl.minimum(cs, CAUTIOUS_MAX_SCALE) if CAUTIOUS_MAX_SCALE > 0.0 else cs
        upd = upd * cm * cs
    row_bb = (s_o * 64)[:, None]
    c0 = (row_bb & 0xFFFFFFFF).to(tl.uint32) + offs_64[None, :].to(tl.uint32)
    c1 = ((row_bb >> 32) & 0xFFFFFFFF).to(tl.uint32)
    r0, r1, r2, r3 = _philox4x32_2d(seed_u64, c0, c1, c2_scalar, c3_scalar, PHILOX_ROUNDS, N_MICRO)
    w_post, m_store = _write_weight_widevec(
        p_ptr, kahan_ptr, w, g, m_new, upd, den, r0.to(tl.uint32, bitcast=True), e_o, m_e,
        eff_lr_f, decay_f, bc1_f, inv_lr_f, nonzero_lr, eco_gain_f, eco_cap_f,
        BLOCK_ELEMS, N_MICRO, WEIGHT_MODE, NV_NOFTZ_PTX,
    )
    return _wv_quant_store_and_mon(
        mq_ptr, vq_ptr, ms_ptr, vs_ptr, packed_tbl_ptr, sqrt_pair_u64_ptr,
        b_o, s_o, m_b, m_s, w, w_post, m_store, v_pos, sqrt_v, inv_den, upd, cm,
        eff_lr_f, eps_f, inv_sbc2_f, r1.to(tl.uint32, bitcast=True),
        r2.to(tl.uint32, bitcast=True), r3, N_MICRO, HALF_ELEMS, WEIGHT_MODE,
        USE_CAUTIOUS, M_STOCHASTIC, USE_L1_LUT, LUT_CACHE_MOD, EPILOGUE, M_CODEBOOK,
        NV_NOFTZ_PTX,
    )

__all__ = ["_zipsr_adamw_widevec_step_device"]
