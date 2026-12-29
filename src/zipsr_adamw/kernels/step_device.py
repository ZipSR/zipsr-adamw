# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Single canonical Triton `@triton.jit` block-128 ZipSR-AdamW device core (`R1`).
Every addressing shell (`Single`, `MultiTensor`, `MoE3D`, and `MXFP8Dual`) invokes
`_zipsr_adamw_block_step_device` with compile-time `EPILOGUE: tl.constexpr`:
  - `EPILOGUE_NONE = 0`
  - `EPILOGUE_FP8_MXFP8 = 1`
  - `EPILOGUE_TARGET_EMA = 2`
  - `EPILOGUE_MONITOR = 3`
  - `EPILOGUE_DIRTY_XOR_DELTA = 4` (supported in `Single` and `MultiTensor` shells; `MoE3D` fail-closed)
"""
from __future__ import annotations

from .backend import _triton_jit, tl


@_triton_jit
def _philox4x32_scalar_hi(
    seed_u64,
    c0_vec,
    c1_scalar,
    c2_scalar,
    c3_scalar,
    N_ROUNDS: tl.constexpr,
    VEC_LEN: tl.constexpr = 64,
):
    """Bit-exact Random123 Philox-4x32 keeping `(c1, c2, c3)` as SGPR scalars in round 0."""
    M0: tl.constexpr = 0xD2511F53
    M1: tl.constexpr = 0xCD9E8D57
    W0: tl.constexpr = 0x9E3779B9
    W1: tl.constexpr = 0xBB67AE85
    M0_U64: tl.constexpr = 0x00000000D2511F53
    M1_U64: tl.constexpr = 0x00000000CD9E8D57
    k0 = (seed_u64 & 0xFFFFFFFF).to(tl.uint32)
    k1 = ((seed_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    m0_vec = tl.full([VEC_LEN], M0, dtype=tl.uint32)
    m1_vec = tl.full([VEC_LEN], M1, dtype=tl.uint32)
    hi0 = tl.umulhi(c0_vec, m0_vec)
    lo0 = c0_vec * m0_vec
    p1_s = c2_scalar.to(tl.uint64) * M1_U64
    hi1_s = (p1_s >> 32).to(tl.uint32)
    lo1_s = (p1_s & 0xFFFFFFFF).to(tl.uint32)
    z_vec = tl.zeros([VEC_LEN], dtype=tl.uint32)
    ctr0 = (hi1_s ^ c1_scalar ^ k0) + z_vec
    ctr1 = lo1_s + z_vec
    ctr2 = hi0 ^ c3_scalar ^ k1
    ctr3 = lo0
    for _r in tl.static_range(1, N_ROUNDS):
        _ = M0_U64
        k0 = k0 + W0
        k1 = k1 + W1
        h0 = tl.umulhi(ctr0, m0_vec)
        l0 = ctr0 * m0_vec
        h1 = tl.umulhi(ctr2, m1_vec)
        l1 = ctr2 * m1_vec
        ctr0 = h1 ^ ctr1 ^ k0
        ctr1 = l1
        ctr2 = h0 ^ ctr3 ^ k1
        ctr3 = l0
    return ctr0, ctr1, ctr2, ctr3
@_triton_jit
def _bf16_half_ulp_f32(w_bf16_f32):
    u = w_bf16_f32.to(tl.int32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    is_valid = (exp_bits > 8) & (exp_bits < 255)
    safe_e = tl.where(is_valid, exp_bits - 8, 0)
    hu = (safe_e << 23).to(tl.float32, bitcast=True)
    return tl.where(is_valid, hu, 0.0)
@_triton_jit
def _fp32_to_bf16_sr_u16_triton(x_f32, r16_u32):
    u = x_f32.to(tl.uint32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    is_special = exp_bits == 255
    mag_bits = u & 0x7FFFFFFF
    can_add = (~is_special) & (mag_bits < 0x7F7F0000)
    u_added = tl.where(can_add, u + r16_u32, u)
    is_nan = is_special & ((u & 0x007FFFFF) != 0)
    u_sel = tl.where(is_nan, tl.full((), 0x7FC00000, dtype=tl.uint32), tl.where(is_special, u, u_added))  # fmt: skip
    return (u_sel >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
@_triton_jit
def _pack_kahan_i8_rtn_triton(res_f32, half_ulp):
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, tl.div_rn(res_f32, safe_hu) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    q_int = tl.minimum(tl.maximum(tl.floor(q_raw + 0.5), -127.0), 127.0)
    return q_int.to(tl.int8)
@_triton_jit
def _dequant_lut16_reg(
    c,
    L0: tl.constexpr, L1: tl.constexpr, L2: tl.constexpr, L3: tl.constexpr,
    L4: tl.constexpr, L5: tl.constexpr, L6: tl.constexpr, L7: tl.constexpr,
    L8: tl.constexpr, L9: tl.constexpr, L10: tl.constexpr, L11: tl.constexpr,
    L12: tl.constexpr, L13: tl.constexpr, L14: tl.constexpr, L15: tl.constexpr,
):  # fmt: skip
    b0, b1, b2, b3 = (c & 1) != 0, (c & 2) != 0, (c & 4) != 0, (c & 8) != 0
    v03 = tl.where(b1, tl.where(b0, L3, L2), tl.where(b0, L1, L0))
    v47 = tl.where(b1, tl.where(b0, L7, L6), tl.where(b0, L5, L4))
    v8b = tl.where(b1, tl.where(b0, L11, L10), tl.where(b0, L9, L8))
    vcf = tl.where(b1, tl.where(b0, L15, L14), tl.where(b0, L13, L12))
    return tl.where(b3, tl.where(b2, vcf, v8b), tl.where(b2, v47, v03))
@_triton_jit
def _dequant_nf4_reg(c):
    return _dequant_lut16_reg(
        c, -1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0,
    )  # fmt: skip
@_triton_jit
def _dequant_dynsigned_reg(c):
    # Cleanroom 16-entry signed dynamic-exponent midpoint LUT (arXiv:1511.04561 / arXiv:2309.01507).
    return _dequant_lut16_reg(
        c, -0.8875, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0,
        0.0055, 0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0,
    )  # fmt: skip
@_triton_jit
def _dequant_dyn4_reg(c):
    return _dequant_lut16_reg(
        c, 0.0, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625,
        0.26875, 0.38125, 0.49375, 0.60625, 0.71875, 0.83125, 0.94375, 1.0,
    )  # fmt: skip
@_triton_jit
def _dequant_sqrt_dyn4_reg(c):
    return _dequant_lut16_reg(
        c, 0.0, 0.0570087730884552, 0.08803408592939377, 0.14577379822731018,
        0.20916500687599182, 0.25739073753356934, 0.29790937900543213, 0.3952847123146057,
        0.5184110403060913, 0.617454469203949, 0.7026734948158264, 0.7786205410957336,
        0.8477912545204163, 0.9117291569709778, 0.9714679718017578, 1.0,
    )  # fmt: skip
@_triton_jit
def _dequant_inv_dsqrt_dyn4_reg(lo):
    return _dequant_lut16_reg(
        lo, 17.541160583496094, 32.231746673583984, 17.319103240966797, 15.775057792663574,
        20.73580551147461, 24.680015563964844, 10.269540786743164, 8.121739387512207,
        10.096580505371094, 11.734468460083008, 13.167058944702148, 14.456997871398926,
        15.640190124511719, 16.739519119262695, 35.04833221435547, 35.04833221435547,
    )  # fmt: skip
@_triton_jit
def _bucket15_tree(
    y,
    T0: tl.constexpr, T1: tl.constexpr, T2: tl.constexpr, T3: tl.constexpr, T4: tl.constexpr,
    T5: tl.constexpr, T6: tl.constexpr, T7: tl.constexpr, T8: tl.constexpr, T9: tl.constexpr,
    T10: tl.constexpr, T11: tl.constexpr, T12: tl.constexpr, T13: tl.constexpr, T14: tl.constexpr,
    STRICT_GT: tl.constexpr,
):  # fmt: skip
    g3 = (y > T7) if STRICT_GT else (y >= T7)
    g2 = (y > tl.where(g3, T11, T3)) if STRICT_GT else (y >= tl.where(g3, T11, T3))
    t1 = tl.where(g3, tl.where(g2, T13, T9), tl.where(g2, T5, T1))
    g1 = (y > t1) if STRICT_GT else (y >= t1)
    t0_lo = tl.where(g2, tl.where(g1, T6, T4), tl.where(g1, T2, T0))
    t0_hi = tl.where(g2, tl.where(g1, T14, T12), tl.where(g1, T10, T8))
    t0 = tl.where(g3, t0_hi, t0_lo)
    g0 = (y > t0) if STRICT_GT else (y >= t0)
    return (
        (g3.to(tl.int32) << 3) | (g2.to(tl.int32) << 2) | (g1.to(tl.int32) << 1) | g0.to(tl.int32)
    )
@_triton_jit
def _quant_nf4_rtn_reg_mul(val, inv_s):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    return _bucket15_tree(
        y, -0.8480963706970215, -0.6106329560279846, -0.459995299577713, -0.33967944979667664,
        -0.23460739850997925, -0.13791170716285706, -0.045524999499320984, 0.03979014977812767,
        0.120255246758461, 0.2035212516784668, 0.2920137643814087, 0.3893125057220459,
        0.5016633868217468, 0.6427868604660034, 0.8614783883094788, STRICT_GT=False,
    ).to(tl.uint8)  # fmt: skip
@_triton_jit
def _quant_dynsigned_rtn_reg_mul(val, inv_s):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    return _bucket15_tree(
        y, -0.775, -0.55, -0.325, -0.145, -0.055, -0.019, -0.00275, 0.00275,
        0.019, 0.055, 0.145, 0.325, 0.55, 0.775, 0.94375, STRICT_GT=False,
    ).to(tl.uint8)  # fmt: skip
@_triton_jit
def _quant_sr_finish(y, lo, lo_val, hi_val, u_rand):
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum(tl.div_rn(y - lo_val, span), 0.0), 1.0)
    return tl.where(u_rand < prob_hi, lo + 1, lo).to(tl.uint8) & 0x0F
@_triton_jit
def _quant_nf4_sr_reg_mul(val, inv_s, u_rand):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803,
        0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(y, lo, _dequant_nf4_reg(lo), _dequant_nf4_reg(lo + 1), u_rand)
@_triton_jit
def _quant_nf4_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803,
        0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo,
        tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + lo + 1, cache_modifier=LUT_CACHE_MOD),
        u_rand,
    )  # fmt: skip
@_triton_jit
def _quant_dynsigned_sr_reg_mul(val, inv_s, u_rand):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0, 0.0055,
        0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo, _dequant_dynsigned_reg(lo), _dequant_dynsigned_reg(lo + 1), u_rand
    )
@_triton_jit
def _quant_dynsigned_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0, 0.0055,
        0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo,
        tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + lo + 1, cache_modifier=LUT_CACHE_MOD),
        u_rand,
    )  # fmt: skip
@_triton_jit
def _dyn4_finish(
    v_pos, v_bar, sqrt_v_bc2, inv_den, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
    lo, lo_lvl, hi_lvl, sqrt_lo, sqrt_hi, inv_dsqrt,
):  # fmt: skip
    d_l_raw, d_r_raw = sqrt_lo * scale_sqrt_bc2, sqrt_hi * scale_sqrt_bc2
    d_l, d_r = d_l_raw + eps, d_r_raw + eps
    prob_left_raw = (inv_den * d_l) * ((d_r_raw - sqrt_v_bc2) * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = tl.where(valid, tl.minimum(tl.maximum(prob_left_raw, 0.0), 1.0), 1.0)
    at_lo = (v_bar <= lo_lvl) | ((v_sc > 0.0) & (v_pos <= lo_lvl * v_sc))
    at_hi = (v_bar >= hi_lvl) | ((v_sc > 0.0) & (v_pos >= hi_lvl * v_sc))
    prob_left = tl.where(valid & at_lo, 1.0, prob_left)
    prob_left = tl.where(at_hi, 0.0, prob_left)
    return tl.where(u_rand < prob_left, lo, lo + 1).to(tl.uint8) & 0x0F
@_triton_jit
def _quant_zipsr_dyn4_reg_nodiv(
    v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
):  # fmt: skip
    """Zero-div Dyn4 preconditioner-space SR with `d_r > d_l` and zero extra endpoint trees."""
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    lo = _bucket15_tree(
        v_bar, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625, 0.26875,
        0.38125, 0.49375, 0.60625, 0.71875, 0.83125, 0.94375, 1.0, STRICT_GT=True,
    )  # fmt: skip
    hi = lo + 1
    return _dyn4_finish(
        v_pos, v_bar, sqrt_v_bc2, inv_den, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
        lo, _dequant_dyn4_reg(lo), _dequant_dyn4_reg(hi),
        _dequant_sqrt_dyn4_reg(lo), _dequant_sqrt_dyn4_reg(hi), _dequant_inv_dsqrt_dyn4_reg(lo),
    )  # fmt: skip
@_triton_jit
def _quant_zipsr_dyn4_l1_nodiv(
    v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
    packed_tbl_ptr, sqrt_pair_u64_ptr, LUT_CACHE_MOD: tl.constexpr,
):  # fmt: skip
    """L1-cached zero-div Dyn4 SR with exact `lo_lvl`/`hi_lvl` guards and `d_r > d_l`."""
    v_bar = tl.minimum(tl.maximum(v_pos * inv_v_sc, 0.0), 1.0)
    lo = _bucket15_tree(
        v_bar, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625, 0.26875,
        0.38125, 0.49375, 0.60625, 0.71875, 0.83125, 0.94375, 1.0, STRICT_GT=True,
    )  # fmt: skip
    pair_u64 = tl.load(sqrt_pair_u64_ptr + lo, cache_modifier=LUT_CACHE_MOD)
    return _dyn4_finish(
        v_pos, v_bar, sqrt_v_bc2, inv_den, v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
        lo,
        tl.load(packed_tbl_ptr + 16 + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + 17 + lo, cache_modifier=LUT_CACHE_MOD),
        (pair_u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        ((pair_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        tl.load(packed_tbl_ptr + 48 + lo, cache_modifier=LUT_CACHE_MOD),
    )  # fmt: skip
EPILOGUE_NONE: int = 0
EPILOGUE_FP8_MXFP8: int = 1
EPILOGUE_TARGET_EMA: int = 2
EPILOGUE_MONITOR: int = 3
EPILOGUE_DIRTY_XOR_DELTA: int = 4  # Supported in Single & MultiTensor shells; MoE3D fail-closed.
FP8_SUBMODE_MXFP8_ROWWISE: int = 0
FP8_SUBMODE_FP8_ROWWISE: int = 1
FP8_SUBMODE_FP8_TENSORWISE: int = 2
FP8_SUBMODE_MXFP8_DUAL_ROW: int = 3
@_triton_jit
def _f32_to_e8m0_rceil_triton(amax):
    """Exact bit-level round-up UE8M0 conversion matching `f32_to_e8m0_rceil_ref`."""
    is_special_zero = (amax != amax) | (amax <= 0.0)
    is_pos_inf = amax == float("inf")
    ratio = tl.where(is_special_zero | is_pos_inf, 1.0, tl.div_rn(amax, 448.0))
    u = ratio.to(tl.uint32, bitcast=True)
    exp_bits = (u >> 23) & 0xFF
    mant = u & 0x7FFFFF
    normal_e = exp_bits.to(tl.int32) + tl.where(mant != 0, 1, 0)
    sub_e = tl.where(u > 0x00400000, 1, 0)
    raw_e = tl.where(exp_bits == 0, sub_e, normal_e)
    raw_e = tl.minimum(tl.maximum(raw_e, 0), 254)
    raw_e = tl.where(is_pos_inf, 254, raw_e)
    raw_e = tl.where(is_special_zero, 127, raw_e)
    rcp_bits = tl.where(raw_e == 254, 0x00400000, (254 - raw_e) << 23).to(tl.uint32)
    rcp_f32 = rcp_bits.to(tl.float32, bitcast=True)
    return raw_e.to(tl.uint8), rcp_f32
@_triton_jit
def _swizzle_32_4_4_idx(row, col, ncb):
    r64, c64, n64 = row.to(tl.int64), col.to(tl.int64), ncb.to(tl.int64)
    r128 = r64 % 128
    return (((r64 // 128) * n64 + (c64 // 4)) * 32 + (r128 % 32)) * 16 + ((r128 // 32) * 4 + (c64 % 4))  # fmt: skip
@_triton_jit
def _pack_kahan_i8_sr_triton(res_f32, half_ulp, r16_u32):
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, tl.div_rn(res_f32, safe_hu) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    u_f = r16_u32.to(tl.float32) * 1.52587890625e-05
    q_fl = tl.floor(q_raw)
    q_sr = tl.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl)
    return tl.minimum(tl.maximum(q_sr, -127.0), 127.0).to(tl.int8)
@_triton_jit
def _emit_target_ema_block(
    tgt_blk,
    tk_blk,
    offs_128,
    w_post_f32,
    r16_tgt,
    tau_f,
    one_m_tau_f,
    TARGET_MODE: tl.constexpr,
):
    t_prev = tl.load(tgt_blk + offs_128).to(tl.float32)
    if TARGET_MODE == 1:
        tk_prev = tl.load(tk_blk + offs_128).to(tl.float32)
        t_eff = t_prev + (tk_prev * 0.007874015718698502) * _bf16_half_ulp_f32(t_prev)
        t_ideal = tau_f * t_eff + one_m_tau_f * w_post_f32
        t_new = t_ideal.to(tl.bfloat16)
        t_new_f32 = t_new.to(tl.float32)
        tk_new = _pack_kahan_i8_sr_triton(
            t_ideal - t_new_f32, _bf16_half_ulp_f32(t_new_f32), r16_tgt
        )
        tl.store(tgt_blk + offs_128, t_new.to(tgt_blk.dtype.element_ty))
        tl.store(tk_blk + offs_128, tk_new)
    else:
        t_ideal = tau_f * t_prev + one_m_tau_f * w_post_f32
        t_new = _fp32_to_bf16_sr_u16_triton(t_ideal, r16_tgt)
        tl.store(tgt_blk + offs_128, t_new.to(tgt_blk.dtype.element_ty))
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
):  # fmt: skip
    """Single canonical block-128 ZipSR-AdamW step core with composable `tl.constexpr EPILOGUE`.
    Returns `(cta_amax_out, mon_sub_ulp_add, mon_caut_add, mon_flip_add, mon_valid_add, mon_rho_add)`.
    """
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    tgt_seed_xor: tl.constexpr = 0x517CC1B727220A95
    tl.static_assert(not (EPILOGUE == 4 and WEIGHT_MODE == 0), "EPILOGUE=4 forbids FP32_MASTER")
    tl.static_assert(
        not (SKIP_ZERO_DIRTY_STORE and not IN_PLACE_DONATED),
        "SKIP_ZERO_DIRTY_STORE requires IN_PLACE_DONATED=True",
    )
    if HAS_MASK:
        w = tl.load(p_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32)
        g = tl.load(g_blk + offs_128, mask=mask_128, other=0.0).to(tl.float32)
    else:
        w = tl.load(p_blk + offs_128).to(tl.float32)
        g = tl.load(g_blk + offs_128).to(tl.float32)
    if IS_FIRST_STATIC and not CAPTURED_TENSORS and not ALWAYS_RT_FIRST:
        m_prev = tl.zeros([128], dtype=tl.float32)
        v_prev = tl.zeros([128], dtype=tl.float32)
    elif ALWAYS_RT_FIRST:
        if is_first_rt:
            m_prev = tl.zeros([128], dtype=tl.float32)
            v_prev = tl.zeros([128], dtype=tl.float32)
        else:
            ms_prev = tl.load(ms_elem_ptr).to(tl.float32)
            vs_prev = tl.load(vs_elem_ptr).to(tl.float32)
            mb_prev = tl.load(mq_blk + offs_64)
            vb_prev = tl.load(vq_blk + offs_64)
            mc_128 = tl.reshape(
                tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
                (128,),
            )
            vc_128 = tl.reshape(
                tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
                (128,),
            )
            if USE_L1_LUT:
                m_prev = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
                v_prev = (
                    tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
                )
            else:
                m_prev = (
                    _dequant_dynsigned_reg(mc_128) if M_CODEBOOK == 1 else _dequant_nf4_reg(mc_128)
                ) * ms_prev
                v_prev = _dequant_dyn4_reg(vc_128) * vs_prev
    else:
        ms_prev = tl.load(ms_elem_ptr).to(tl.float32)
        vs_prev = tl.load(vs_elem_ptr).to(tl.float32)
        mb_prev = tl.load(mq_blk + offs_64)
        vb_prev = tl.load(vq_blk + offs_64)
        mc_128 = tl.reshape(
            tl.join((mb_prev & 0x0F).to(tl.int32), ((mb_prev >> 4) & 0x0F).to(tl.int32)),
            (128,),
        )
        vc_128 = tl.reshape(
            tl.join((vb_prev & 0x0F).to(tl.int32), ((vb_prev >> 4) & 0x0F).to(tl.int32)),
            (128,),
        )
        if USE_L1_LUT:
            m_dec = tl.load(packed_tbl_ptr + mc_128, cache_modifier=LUT_CACHE_MOD) * ms_prev
            v_dec = tl.load(packed_tbl_ptr + 16 + vc_128, cache_modifier=LUT_CACHE_MOD) * vs_prev
        else:
            m_dec = (
                _dequant_dynsigned_reg(mc_128) if M_CODEBOOK == 1 else _dequant_nf4_reg(mc_128)
            ) * ms_prev
            v_dec = _dequant_dyn4_reg(vc_128) * vs_prev
        if CAPTURED_TENSORS:
            z_128 = tl.zeros([128], dtype=tl.float32)
            m_prev = tl.where(is_first_rt, z_128, m_dec)
            v_prev = tl.where(is_first_rt, z_128, v_dec)
        else:
            m_prev = m_dec
            v_prev = v_dec
    if HAS_MASK:
        m_new = (b1_f * m_prev + one_m_b1 * g) * valid_f
        v_pos = tl.maximum(b2_f * v_prev + one_m_b2 * (g * g), 0.0) * valid_f
    else:
        m_new = b1_f * m_prev + one_m_b1 * g
        v_new = b2_f * v_prev + one_m_b2 * (g * g)
        v_pos = tl.maximum(v_new, 0.0)
    sqrt_v_bc2 = tl.sqrt_rn(v_pos) * inv_sbc2_f
    den = sqrt_v_bc2 + eps_f
    inv_den = tl.div_rn(1.0, den)
    upd = (m_new * inv_bc1_f) * inv_den
    if USE_CAUTIOUS:
        if HAS_MASK:
            cm = ((m_new * g) > 0.0).to(tl.float32) * valid_f
            act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
            valid_cnt = tl.maximum(tl.sum(valid_f, axis=0), 1.0)
            c_scale = tl.div_rn(valid_cnt, act_c)
        else:
            cm = tl.where((m_new * g) > 0.0, 1.0, 0.0)
            act_c = tl.maximum(tl.sum(cm, axis=0), 1.0)
            c_scale = tl.div_rn(128.0, act_c)
        if CAUTIOUS_MAX_SCALE > 0.0:
            c_scale = tl.minimum(c_scale, CAUTIOUS_MAX_SCALE)
        upd = upd * cm * c_scale
    mon_sub_add = 0.0
    mon_caut_add = 0.0
    mon_valid_add = 0.0
    mon_rho_add = 0.0
    if EPILOGUE == 3:
        _mon_hu = _bf16_half_ulp_f32(w)
        _abs_dw = tl.abs(eff_lr_f * upd)
        _safe_ulp = tl.where(_mon_hu > 0.0, 2.0 * _mon_hu, 1.0)
        if HAS_MASK:
            _mon_sub = ((_abs_dw < _mon_hu).to(tl.float32)) * valid_f
            mon_sub_add = tl.sum(_mon_sub, axis=0)
            _rho_v = tl.where((_mon_hu > 0.0) & mask_128, tl.minimum(tl.div_rn(_abs_dw, _safe_ulp), 1.0e6), 0.0)  # fmt: skip
            mon_rho_add = tl.sum(_rho_v, axis=0)
            if USE_CAUTIOUS:
                mon_caut_add = tl.sum(cm, axis=0)
            else:
                mon_caut_add = tl.sum(valid_f, axis=0)
            mon_valid_add = tl.sum(valid_f, axis=0)
        else:
            _mon_sub = (_abs_dw < _mon_hu).to(tl.float32)
            mon_sub_add = tl.sum(_mon_sub, axis=0)
            _rho_v = tl.where(_mon_hu > 0.0, tl.minimum(tl.div_rn(_abs_dw, _safe_ulp), 1.0e6), 0.0)
            mon_rho_add = tl.sum(_rho_v, axis=0)
            if USE_CAUTIOUS:
                mon_caut_add = tl.sum(cm, axis=0)
            else:
                mon_caut_add = 128.0
            mon_valid_add = 128.0
    c0_vec = (byte_base & 0xFFFFFFFF).to(tl.uint32) + offs_64.to(tl.uint32)
    c1_scalar = ((byte_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    r0, r1, r2, r3 = _philox4x32_scalar_hi(
        seed_u64, c0_vec, c1_scalar, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
    )
    u0 = r0.to(tl.uint32, bitcast=True)
    u1 = r1.to(tl.uint32, bitcast=True)
    u2 = r2.to(tl.uint32, bitcast=True)
    skip_p_store_enabled: tl.constexpr = IN_PLACE_DONATED and SKIP_ZERO_DIRTY_STORE
    if WEIGHT_MODE == 0:
        w_dec = w * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        w_new_out = w_ideal.to(p_blk.dtype.element_ty)
        w_post_f32 = w_new_out.to(tl.float32)
        m_store = m_new
    elif WEIGHT_MODE == 1:
        w_dec = w * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        r16_128 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (128,))
        w_new = _fp32_to_bf16_sr_u16_triton(w_ideal, r16_128)
        w_new_out = w_new.to(p_blk.dtype.element_ty)
        w_post_f32 = w_new.to(tl.float32)
        m_store = m_new
    elif WEIGHT_MODE == 2:
        if HAS_MASK:
            k_prev_i8 = tl.load(k_blk + offs_128, mask=mask_128, other=0)
        else:
            k_prev_i8 = tl.load(k_blk + offs_128)
        k_prev = k_prev_i8.to(tl.float32)
        w_eff = w + (k_prev * 0.007874015718698502) * _bf16_half_ulp_f32(w)
        w_dec = w_eff * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        w_new = w_ideal.to(tl.bfloat16)
        w_new_f32 = w_new.to(tl.float32)
        k_new = _pack_kahan_i8_rtn_triton(w_ideal - w_new_f32, _bf16_half_ulp_f32(w_new_f32))
        skip_kahan = (eff_lr_f == 0.0) & (decay_f == 1.0)
        w_store = tl.where(skip_kahan, w.to(tl.bfloat16), w_new)
        k_store = tl.where(skip_kahan, k_prev_i8, k_new)
        w_new_out = w_store.to(p_blk.dtype.element_ty)
        w_post_f32 = w_store.to(tl.float32)
        # BG-W1-07: Kahan residual k_blk MUST always write back even when p_blk is clean.
        if HAS_MASK:
            tl.store(k_blk + offs_128, k_store, mask=mask_128)
        else:
            tl.store(k_blk + offs_128, k_store)
        m_store = m_new
    else:
        w_dec = w * decay_f
        w_ideal = tl.where(nonzero_lr, w_dec - eff_lr_f * upd, w_dec)
        w_new = w_ideal.to(tl.bfloat16)
        w_new_out = w_new.to(p_blk.dtype.element_ty)
        w_post_f32 = w_new.to(tl.float32)
        fb_raw = eco_gain_f * (w_post_f32 - w_ideal) * den * bc1_f * inv_lr_f
        fb = tl.where(nonzero_lr, fb_raw, 0.0)
        cap = tl.maximum(tl.abs(m_new), tl.abs(g)) * eco_cap_f
        if HAS_MASK:
            m_store = (m_new + tl.minimum(tl.maximum(fb, -cap), cap)) * valid_f
        else:
            m_store = m_new + tl.minimum(tl.maximum(fb, -cap), cap)
    if skip_p_store_enabled or HAS_DIRTY_BITMAP or EPILOGUE == 3 or EPILOGUE == 4:
        if WEIGHT_MODE == 0:
            _w_old_bits = w.to(tl.uint32, bitcast=True)
            _w_new_bits = w_post_f32.to(tl.uint32, bitcast=True)
        else:
            _w_old_bits = w.to(tl.bfloat16).to(tl.uint16, bitcast=True)
            _w_new_bits = w_post_f32.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        _dirty_b = (_w_old_bits ^ _w_new_bits) != 0
        _dm = (_dirty_b & mask_128) if HAS_MASK else _dirty_b
        _bc = tl.sum(_dm.to(tl.int32), axis=0)
        _any_dirty = _bc != 0
    else:
        _dirty_b = offs_128 < 0
        _dm = _dirty_b
        _bc = tl.full((), 0, dtype=tl.int32)
        _any_dirty = True
    if (not skip_p_store_enabled) or _any_dirty:
        if HAS_MASK:
            tl.store(p_blk + offs_128, w_new_out, mask=mask_128)
        else:
            tl.store(p_blk + offs_128, w_new_out)
    if HAS_DIRTY_BITMAP and _any_dirty:
        _bm_word_idx = blk_id_64 >> 5
        _bm_bit_mask = tl.full((), 1, dtype=tl.uint32) << (blk_id_64 & 31).to(tl.uint32)
        _bm_ptr = tl.load(delta_desc_ptr + 5).to(tl.pointer_type(tl.uint32)) if USE_DELTA_DESC else dirty_bitmap_ptr  # fmt: skip
        tl.atomic_or(_bm_ptr + _bm_word_idx, _bm_bit_mask)
    mon_flip_add = 0.0
    if EPILOGUE == 3:
        _mon_flip = _dirty_b.to(tl.float32) * valid_f if HAS_MASK else _dirty_b.to(tl.float32)
        mon_flip_add = tl.sum(_mon_flip, axis=0)
    elif EPILOGUE == 4:
        if _bc > 0:
            if USE_DELTA_DESC:
                _d_idx_ptr = tl.load(delta_desc_ptr + 0).to(tl.pointer_type(tl.int32))
                _d_val_ptr = tl.load(delta_desc_ptr + 1).to(tl.pointer_type(tl.uint16))
                _d_cur_ptr = tl.load(delta_desc_ptr + 2).to(tl.pointer_type(tl.int32))
                _d_ovf_ptr = tl.load(delta_desc_ptr + 3).to(tl.pointer_type(tl.int32))
                _d_max_e = tl.load(delta_desc_ptr + 4).to(tl.int64)
            else:
                _d_idx_ptr, _d_val_ptr = delta_idx_ptr, delta_val_ptr
                _d_cur_ptr, _d_ovf_ptr = delta_cursor_ptr, delta_ovf_ptr
                _d_max_e = delta_max_entries
            _bd64 = tl.atomic_add(_d_cur_ptr, _bc).to(tl.int64)
            _elem_ok = (elem_base + 127) <= 0x7FFFFFFF
            if _elem_ok & (_bd64 >= 0) & (_bd64 + _bc.to(tl.int64) <= _d_max_e):
                _lp64 = tl.maximum(tl.cumsum(_dm.to(tl.int32), axis=0) - 1, 0).to(tl.int64)
                _emit = (_w_old_bits ^ _w_new_bits) if DELTA_MODE == 1 else _w_new_bits
                tl.store(_d_idx_ptr + _bd64 + _lp64, (elem_base + offs_128.to(tl.int64)).to(tl.int32), mask=_dm)  # fmt: skip
                tl.store(_d_val_ptr + _bd64 + _lp64, _emit.to(tl.uint16), mask=_dm)
            else:
                tl.atomic_or(_d_ovf_ptr, 1)
    cta_amax_out = cta_amax_in
    if EPILOGUE == 1:
        if FP8_SUBMODE == 0 or FP8_SUBMODE == 3:
            offs_4 = tl.arange(0, 4)
            w_4x32 = tl.reshape(w_post_f32, (4, 32))
            amax_4 = tl.max(tl.abs(w_4x32), axis=1)
            e8m0_4, rcp_4 = _f32_to_e8m0_rceil_triton(amax_4)
            q_4x32 = tl.minimum(tl.maximum(w_4x32 * rcp_4[:, None], -448.0), 448.0).to(
                tl.float8e4nv
            )
            tl.store(fp8_row_data_ptr + elem_base + offs_128, tl.reshape(q_4x32, (128,)))
            if SWIZZLE_32_4_4:
                ks_64 = n_cols_64 // 32
                ncb_64 = (ks_64 + 3) // 4
                c_64 = ((elem_base % n_cols_64) // 32) + offs_4.to(tl.int64)
                tl.store(
                    fp8_row_scale_ptr + _swizzle_32_4_4_idx(elem_base // n_cols_64, c_64, ncb_64),
                    e8m0_4,
                )
            else:
                tl.store(fp8_row_scale_ptr + blk_id_64 * 4 + offs_4, e8m0_4)
        elif FP8_SUBMODE == 1:
            row_id = elem_base // n_cols_64
            r_sc = tl.load(fp8_row_scale_ptr + row_id).to(tl.float32)
            r_mul = tl.div_rn(1.0, tl.maximum(r_sc, 1e-30)) if SCALE_IS_INV else r_sc
            q_128 = tl.minimum(tl.maximum(w_post_f32 * r_mul, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
            if HAS_AMAX_OUT:
                blk_amax = tl.max(tl.abs(w_post_f32), axis=0)
                tl.atomic_max(amax_out_ptr + row_id, blk_amax.to(tl.int32, bitcast=True))
        else:
            q_128 = tl.minimum(tl.maximum(w_post_f32 * t_mul, -448.0), 448.0).to(tl.float8e4nv)
            tl.store(fp8_row_data_ptr + elem_base + offs_128, q_128)
            if HAS_AMAX_OUT:
                cta_amax_out = tl.maximum(cta_amax_in, tl.max(tl.abs(w_post_f32), axis=0))
    if EPILOGUE == 2 and not M_STOCHASTIC:
        u3_ema = r3.to(tl.uint32, bitcast=True)
        if valid_tau:
            r16_tgt = tl.reshape(tl.join(u3_ema & 0xFFFF, (u3_ema >> 16) & 0xFFFF), (128,))
            _emit_target_ema_block(
                tgt_blk,
                tk_blk,
                offs_128,
                w_post_f32,
                r16_tgt,
                tau_f,
                one_m_tau_f,
                TARGET_MODE=TARGET_MODE,
            )
    m_sc_new = tl.minimum(tl.maximum(tl.max(tl.abs(m_store), axis=0), 1e-12), flt_max_f)
    v_sc_new = tl.minimum(tl.maximum(tl.max(v_pos, axis=0), 1e-12), flt_max_f)
    inv_m_sc = tl.div_rn(1.0, m_sc_new)
    inv_v_sc = tl.div_rn(1.0, v_sc_new)
    scale_sqrt_bc2 = tl.sqrt_rn(v_sc_new) * inv_sbc2_f
    inv_scale_sqrt_bc2 = tl.div_rn(1.0, tl.maximum(scale_sqrt_bc2, 1e-30))
    if M_STOCHASTIC:
        u3 = r3.to(tl.uint32, bitcast=True)
        um_128 = tl.reshape(
            tl.join(
                (u3 & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
                ((u3 >> 16) & 0xFFFF).to(tl.float32) * 1.52587890625e-05,
            ),
            (128,),
        )
        if M_CODEBOOK == 1:
            if USE_L1_LUT:
                q_m = _quant_dynsigned_sr_l1_mul(
                    m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD
                )
            else:
                q_m = _quant_dynsigned_sr_reg_mul(m_store, inv_m_sc, um_128)
        elif USE_L1_LUT:
            q_m = _quant_nf4_sr_l1_mul(
                m_store, inv_m_sc, um_128, packed_tbl_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD
            )
        else:
            q_m = _quant_nf4_sr_reg_mul(m_store, inv_m_sc, um_128)
    else:
        if M_CODEBOOK == 1:
            q_m = _quant_dynsigned_rtn_reg_mul(m_store, inv_m_sc)
        else:
            q_m = _quant_nf4_rtn_reg_mul(m_store, inv_m_sc)
    uv_128 = tl.reshape(tl.join((u1 >> 8).to(tl.float32) * 5.960464477539063e-08, (u2 >> 8).to(tl.float32) * 5.960464477539063e-08), (128,))  # fmt: skip
    if USE_L1_LUT:
        q_v = _quant_zipsr_dyn4_l1_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc_new, scale_sqrt_bc2, inv_scale_sqrt_bc2,
            eps_f, uv_128, packed_tbl_ptr, sqrt_pair_u64_ptr, LUT_CACHE_MOD=LUT_CACHE_MOD,
        )  # fmt: skip
    else:
        q_v = _quant_zipsr_dyn4_reg_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_sc_new, scale_sqrt_bc2, inv_scale_sqrt_bc2,
            eps_f, uv_128,
        )  # fmt: skip
    if M_CODEBOOK == 1:
        q_v = tl.where((q_m != 7) & (q_v == 0) & (v_pos > 0.0), tl.full([128], 1, dtype=tl.uint8), q_v)  # fmt: skip
    if HAS_MASK:
        q_m = tl.where(mask_128, q_m, tl.full([128], 7, dtype=tl.uint8))
        q_v = tl.where(mask_128, q_v, tl.zeros([128], dtype=tl.uint8))
    qe_m, qo_m = tl.split(tl.reshape(q_m, (64, 2)))
    qe_v, qo_v = tl.split(tl.reshape(q_v, (64, 2)))
    tl.store(mq_blk + offs_64, (qe_m | (qo_m << 4)).to(tl.uint8))
    tl.store(vq_blk + offs_64, (qe_v | (qo_v << 4)).to(tl.uint8))
    tl.store(ms_elem_ptr, m_sc_new)
    tl.store(vs_elem_ptr, v_sc_new)
    if EPILOGUE == 2 and M_STOCHASTIC:
        if valid_tau:
            tgt_seed = seed_u64 ^ tl.full((), tgt_seed_xor, dtype=tl.uint64)
            c1_tgt = c1_scalar ^ tl.full((), 1, dtype=tl.uint32)
            rt0, _rt1, _rt2, _rt3 = _philox4x32_scalar_hi(
                tgt_seed, c0_vec, c1_tgt, c2_scalar, c3_scalar, N_ROUNDS=PHILOX_ROUNDS
            )
            ut0 = rt0.to(tl.uint32, bitcast=True)
            r16_tgt = tl.reshape(tl.join(ut0 & 0xFFFF, (ut0 >> 16) & 0xFFFF), (128,))
            _emit_target_ema_block(
                tgt_blk,
                tk_blk,
                offs_128,
                w_post_f32,
                r16_tgt,
                tau_f,
                one_m_tau_f,
                TARGET_MODE=TARGET_MODE,
            )
    return cta_amax_out, mon_sub_add, mon_caut_add, mon_flip_add, mon_valid_add, mon_rho_add
__all__ = [
    "EPILOGUE_DIRTY_XOR_DELTA",
    "EPILOGUE_FP8_MXFP8",
    "EPILOGUE_MONITOR",
    "EPILOGUE_NONE",
    "EPILOGUE_TARGET_EMA",
    "FP8_SUBMODE_FP8_ROWWISE",
    "FP8_SUBMODE_FP8_TENSORWISE",
    "FP8_SUBMODE_MXFP8_DUAL_ROW",
    "FP8_SUBMODE_MXFP8_ROWWISE",
    "_bf16_half_ulp_f32",
    "_bucket15_tree",
    "_dequant_dyn4_reg",
    "_dequant_dynsigned_reg",
    "_dequant_inv_dsqrt_dyn4_reg",
    "_dequant_lut16_reg",
    "_dequant_nf4_reg",
    "_dequant_sqrt_dyn4_reg",
    "_dyn4_finish",
    "_f32_to_e8m0_rceil_triton",
    "_fp32_to_bf16_sr_u16_triton",
    "_pack_kahan_i8_rtn_triton",
    "_pack_kahan_i8_sr_triton",
    "_philox4x32_scalar_hi",
    "_quant_dynsigned_rtn_reg_mul",
    "_quant_dynsigned_sr_l1_mul",
    "_quant_dynsigned_sr_reg_mul",
    "_quant_nf4_rtn_reg_mul",
    "_quant_nf4_sr_l1_mul",
    "_quant_nf4_sr_reg_mul",
    "_quant_sr_finish",
    "_quant_zipsr_dyn4_l1_nodiv",
    "_quant_zipsr_dyn4_reg_nodiv",
    "_zipsr_adamw_block_step_device",
]
