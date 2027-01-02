# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""2D `[TILE_ROWS, 128]` Triton tile core for Hopper/Blackwell (`W2-1`, 1 warp per block).
Bit-exact with `step_device._zipsr_adamw_block_step_device` for `EPILOGUE in {0, 3}`.
"""
from __future__ import annotations

from ..backend import _triton_jit, tl
from ..nv_noftz_math import nv_add_rn, nv_div_rn, nv_mul_rn, nv_sqrt_rn
from .quant_helpers import (
    _bf16_half_ulp_f32,
    _dequant_dyn4_reg,
    _dequant_dynsigned_reg,
    _dequant_nf4_reg,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _quant_dynsigned_rtn_reg_mul,
    _quant_dynsigned_sr_l1_mul,
    _quant_dynsigned_sr_reg_mul,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
)


@_triton_jit
def _philox4x32_2d(
    seed_u64, c0, c1, c2_s, c3_s,
    N_ROUNDS: tl.constexpr, TILE_ROWS: tl.constexpr,
):
    M0: tl.constexpr = 0xD2511F53
    M1: tl.constexpr = 0xCD9E8D57
    k0 = (seed_u64 & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    m0 = tl.full([TILE_ROWS, 64], M0, dtype=tl.uint32)
    m1 = tl.full([TILE_ROWS, 64], M1, dtype=tl.uint32)
    hi0, lo0 = tl.umulhi(c0, m0), c0 * m0
    p1 = c2_s.to(tl.uint64) * 0x00000000CD9E8D57
    z = tl.zeros([TILE_ROWS, 64], dtype=tl.uint32)
    ctr0 = ((p1 >> 32).to(tl.uint32) ^ c1 ^ k0) + z
    ctr1 = (p1 & 0xFFFFFFFF).to(tl.uint32) + z
    ctr2, ctr3 = hi0 ^ c3_s ^ k1, lo0
    for _r in tl.static_range(1, N_ROUNDS):
        k0 = k0 + 0x9E3779B9
        k1 = k1 + 0xBB67AE85
        h0, l0 = tl.umulhi(ctr0, m0), ctr0 * m0
        h1, l1 = tl.umulhi(ctr2, m1), ctr2 * m1
        ctr0, ctr1, ctr2, ctr3 = h1 ^ ctr1 ^ k0, l1, h0 ^ ctr3 ^ k1, l0
    return ctr0, ctr1, ctr2, ctr3
@_triton_jit
def _write_weight_2d(
    p_ptr, kahan_ptr, w, g, m_new, upd, den, u0, e_o, m128,
    eff_lr_f, decay_f, bc1_f, inv_lr_f, eco_gain_f, eco_cap_f, nonzero_lr,
    WEIGHT_MODE: tl.constexpr, TILE_ROWS: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr = False,
):
    m_store = m_new
    if WEIGHT_MODE == 0:
        w_dec = w * decay_f
        w_out = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        w_out = w_out.to(p_ptr.dtype.element_ty)
        tl.store(p_ptr + e_o, w_out, mask=m128)
        w_post = w_out.to(tl.float32)
    elif WEIGHT_MODE == 1:
        w_dec = w * decay_f
        wi = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        r16 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (TILE_ROWS, 128))
        wn = _fp32_to_bf16_sr_u16_triton(wi, r16)
        tl.store(p_ptr + e_o, wn.to(p_ptr.dtype.element_ty), mask=m128)
        w_post = wn.to(tl.float32)
    elif WEIGHT_MODE == 2:
        kp = tl.load(kahan_ptr + e_o, mask=m128, other=0)
        hu_w = _bf16_half_ulp_f32(w)
        w_eff = w + (kp.to(tl.float32) * 0.007874015718698502) * hu_w
        w_dec = w_eff * decay_f
        wi = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        wn = wi.to(tl.bfloat16)
        wn_f = wn.to(tl.float32)
        kn = _pack_kahan_i8_rtn_triton(wi - wn_f, _bf16_half_ulp_f32(wn_f), NV_NOFTZ_PTX)
        sk = (eff_lr_f == 0.0) & (decay_f == 1.0)
        ws = tl.where(sk, w.to(tl.bfloat16), wn)
        ks = tl.where(sk, kp, kn)
        tl.store(p_ptr + e_o, ws.to(p_ptr.dtype.element_ty), mask=m128)
        tl.store(kahan_ptr + e_o, ks, mask=m128)
        w_post = ws.to(tl.float32)
    else:
        w_dec = w * decay_f
        wi = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        wn = wi.to(tl.bfloat16)
        tl.store(p_ptr + e_o, wn.to(p_ptr.dtype.element_ty), mask=m128)
        w_post = wn.to(tl.float32)
        fb = tl.where(nonzero_lr, eco_gain_f * (w_post - wi) * den * bc1_f * inv_lr_f, 0.0)
        cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
        m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)
    return w_post, m_store
@_triton_jit
def _zipsr_adamw_tile2d_step_device(
    p_ptr, g_ptr, mq_ptr, vq_ptr, ms_ptr, vs_ptr, kahan_ptr,
    packed_tbl_ptr, sqrt_pair_u64_ptr, row_ids, n_blk_64,
    eff_lr_f, b1_f, one_m_b1, b2_f, one_m_b2,
    inv_bc1_f, bc1_f, inv_sbc2_f, eps_f, decay_f,
    eco_gain_f, eco_cap_f, inv_lr_f, nonzero_lr, is_first_rt,
    seed_u64, c2_scalar, c3_scalar, offs_128, offs_64,
    TILE_ROWS: tl.constexpr, WEIGHT_MODE: tl.constexpr, USE_CAUTIOUS: tl.constexpr,
    M_STOCHASTIC: tl.constexpr, USE_L1_LUT: tl.constexpr, PHILOX_ROUNDS: tl.constexpr,
    LUT_CACHE_MOD: tl.constexpr, EPILOGUE: tl.constexpr = 0,
    IS_FIRST_STATIC: tl.constexpr = False, CAPTURED_TENSORS: tl.constexpr = False,
    M_CODEBOOK: tl.constexpr = 0, CAUTIOUS_MAX_SCALE: tl.constexpr = 0.0,
    NV_NOFTZ_PTX: tl.constexpr = False, HAS_GRAD_SCALE: tl.constexpr = False,
    inv_grad_scale=1.0,
):
    """Process `TILE_ROWS` independent 128-elem blocks in parallel (1 warp per block; PVC A2: 4/8)."""
    tl.static_assert(EPILOGUE == 0 or EPILOGUE == 3, "tile2d supports EPILOGUE in {0, 3}")
    tl.static_assert(((TILE_ROWS == 1) or (TILE_ROWS == 4)) or (TILE_ROWS == 8), "tile2d supports TILE_ROWS in {1, 4, 8}")
    row_mask = row_ids < n_blk_64
    rm = row_mask[:, None]
    e_b, b_b = (row_ids * 128)[:, None], (row_ids * 64)[:, None]
    e_o, b_o = e_b + offs_128[None, :], b_b + offs_64[None, :]
    m128, m64 = rm & (offs_128[None, :] >= 0), rm & (offs_64[None, :] >= 0)
    w = tl.load(p_ptr + e_o, mask=m128, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + e_o, mask=m128, other=0.0).to(tl.float32)
    if HAS_GRAD_SCALE:
        g = g * inv_grad_scale.to(tl.float32)
    if IS_FIRST_STATIC and not CAPTURED_TENSORS:
        mp = tl.zeros([TILE_ROWS, 128], dtype=tl.float32)
        vp = tl.zeros([TILE_ROWS, 128], dtype=tl.float32)
    else:
        ms = tl.load(ms_ptr + row_ids[:, None], mask=rm, other=0.0).to(tl.float32)
        vs = tl.load(vs_ptr + row_ids[:, None], mask=rm, other=0.0).to(tl.float32)
        mb = tl.load(mq_ptr + b_o, mask=m64, other=0)
        vb = tl.load(vq_ptr + b_o, mask=m64, other=0)
        mc = tl.reshape(
            tl.join((mb & 15).to(tl.int32), ((mb >> 4) & 15).to(tl.int32)),
            (TILE_ROWS, 128),
        )
        vc = tl.reshape(
            tl.join((vb & 15).to(tl.int32), ((vb >> 4) & 15).to(tl.int32)),
            (TILE_ROWS, 128),
        )
        if USE_L1_LUT:
            md = tl.load(packed_tbl_ptr + mc, cache_modifier=LUT_CACHE_MOD) * ms
            vd = tl.load(packed_tbl_ptr + (vc + 16), cache_modifier=LUT_CACHE_MOD) * vs
        else:
            m_reg = _dequant_dynsigned_reg(mc) if M_CODEBOOK == 1 else _dequant_nf4_reg(mc)
            md = m_reg * ms
            vd = _dequant_dyn4_reg(vc) * vs
        zr = tl.zeros([TILE_ROWS, 128], dtype=tl.float32)
        mp = tl.where(is_first_rt, zr, md) if CAPTURED_TENSORS else md
        vp = tl.where(is_first_rt, zr, vd) if CAPTURED_TENSORS else vd
    m_new = b1_f * mp + one_m_b1 * g
    v_pos = tl.maximum(b2_f * vp + one_m_b2 * (g * g), 0.0)
    sqrt_v = nv_mul_rn(nv_sqrt_rn(v_pos, NV_NOFTZ_PTX), inv_sbc2_f, NV_NOFTZ_PTX)
    den = nv_add_rn(sqrt_v, eps_f, NV_NOFTZ_PTX)
    inv_den = nv_div_rn(1.0, den, NV_NOFTZ_PTX)
    upd = (m_new * inv_bc1_f) * inv_den
    if USE_CAUTIOUS:
        cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
        cs = nv_div_rn(128.0, tl.maximum(tl.sum(cm, axis=1, keep_dims=True), 1.0), NV_NOFTZ_PTX)
        if CAUTIOUS_MAX_SCALE > 0.0:
            cs = tl.minimum(cs, CAUTIOUS_MAX_SCALE)
        upd = upd * cm * cs
    c0 = (b_b & 0xFFFFFFFF).to(tl.uint32) + offs_64[None, :].to(tl.uint32)
    c1 = ((b_b >> 32) & 0xFFFFFFFF).to(tl.uint32)
    r0, r1, r2, r3 = _philox4x32_2d(
        seed_u64, c0, c1, c2_scalar, c3_scalar, PHILOX_ROUNDS, TILE_ROWS
    )
    u0 = r0.to(tl.uint32, bitcast=True)
    u1, u2 = r1.to(tl.uint32, bitcast=True), r2.to(tl.uint32, bitcast=True)
    w_post, m_store = _write_weight_2d(
        p_ptr, kahan_ptr, w, g, m_new, upd, den, u0, e_o, m128,
        eff_lr_f, decay_f, bc1_f, inv_lr_f, eco_gain_f, eco_cap_f, nonzero_lr,
        WEIGHT_MODE, TILE_ROWS, NV_NOFTZ_PTX,
    )
    m_abs_max = tl.max(tl.abs(m_store), axis=1, keep_dims=True)
    v_abs_max = tl.max(v_pos, axis=1, keep_dims=True)
    m_sc = tl.minimum(tl.maximum(m_abs_max, 1e-12), 3.4028234663852886e38)
    v_sc = tl.minimum(tl.maximum(v_abs_max, 1e-12), 3.4028234663852886e38)
    inv_ms = nv_div_rn(1.0, m_sc, NV_NOFTZ_PTX)
    inv_vs = nv_div_rn(1.0, v_sc, NV_NOFTZ_PTX)
    ss = nv_sqrt_rn(v_sc, NV_NOFTZ_PTX) * inv_sbc2_f
    inv_ss = nv_div_rn(1.0, tl.maximum(ss, 1e-30), NV_NOFTZ_PTX)
    if M_STOCHASTIC:
        u3 = r3.to(tl.uint32, bitcast=True)
        um_lo, um_hi = (u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05, ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05  # fmt: skip
        um = tl.reshape(tl.join(um_lo, um_hi), (TILE_ROWS, 128))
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
    uv_lo, uv_hi = (u1 >> 8).to(tl.float32) * 5.960464477539063e-08, (u2 >> 8).to(tl.float32) * 5.960464477539063e-08  # fmt: skip
    uv = tl.reshape(tl.join(uv_lo, uv_hi), (TILE_ROWS, 128))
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
        one_u8 = tl.full([TILE_ROWS, 128], 1, dtype=tl.uint8)
        q_v = tl.where((q_m != 7) & (q_v == 0) & (v_pos > 0.0), one_u8, q_v)
    qe_m, qo_m = tl.split(tl.reshape(q_m, (TILE_ROWS, 64, 2)))
    qe_v, qo_v = tl.split(tl.reshape(q_v, (TILE_ROWS, 64, 2)))
    tl.store(mq_ptr + b_o, (qe_m | (qo_m << 4)).to(tl.uint8), mask=m64)
    tl.store(vq_ptr + b_o, (qe_v | (qo_v << 4)).to(tl.uint8), mask=m64)
    tl.store(ms_ptr + row_ids[:, None], m_sc, mask=rm)
    tl.store(vs_ptr + row_ids[:, None], v_sc, mask=rm)
    m_sub, m_caut, m_flip, m_val, m_rho = 0.0, 0.0, 0.0, 0.0, 0.0
    if EPILOGUE == 3:
        hu = _bf16_half_ulp_f32(w)
        adw = tl.abs(eff_lr_f * upd)
        sulp = tl.where(hu > 0.0, 2.0 * hu, 1.0)
        wb_o = (
            w.to(tl.uint32, bitcast=True)
            if WEIGHT_MODE == 0
            else w.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        )
        wb_n = (
            w_post.to(tl.uint32, bitcast=True)
            if WEIGHT_MODE == 0
            else w_post.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        )
        rf = row_mask.to(tl.float32)
        m_sub = tl.sum(tl.sum((adw < hu).to(tl.float32), axis=1) * rf, axis=0)
        rho_r = tl.where(hu > 0.0, tl.minimum(nv_div_rn(adw, sulp, NV_NOFTZ_PTX), 1.0e6), 0.0)
        m_rho = tl.sum(tl.sum(rho_r, axis=1) * rf, axis=0)
        caut_r = tl.sum(cm, axis=1) if USE_CAUTIOUS else tl.full([TILE_ROWS], 128.0, dtype=tl.float32)
        m_caut = tl.sum(caut_r * rf, axis=0)
        m_flip = tl.sum(tl.sum(((wb_o ^ wb_n) != 0).to(tl.float32), axis=1) * rf, axis=0)
        m_val = tl.sum(rf * 128.0, axis=0)
    return m_sub, m_caut, m_flip, m_val, m_rho
__all__ = ["_philox4x32_2d", "_zipsr_adamw_tile2d_step_device"]
