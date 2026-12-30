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

from ..backend import _triton_jit, tl
from ..nv_noftz_math import nv_div_rn, nv_floor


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
def _pack_kahan_i8_rtn_triton(res_f32, half_ulp, NV_NOFTZ_PTX: tl.constexpr = False):
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, nv_div_rn(res_f32, safe_hu, NV_NOFTZ_PTX) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    q_int = tl.minimum(tl.maximum(nv_floor(q_raw + 0.5, NV_NOFTZ_PTX), -127.0), 127.0)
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
def _quant_sr_finish(y, lo, lo_val, hi_val, u_rand, NV_NOFTZ_PTX: tl.constexpr = False):
    span = tl.maximum(hi_val - lo_val, 1e-30)
    prob_hi = tl.minimum(tl.maximum(nv_div_rn(y - lo_val, span, NV_NOFTZ_PTX), 0.0), 1.0)
    return tl.where(u_rand < prob_hi, lo + 1, lo).to(tl.uint8) & 0x0F
@_triton_jit
def _quant_nf4_sr_reg_mul(val, inv_s, u_rand, NV_NOFTZ_PTX: tl.constexpr = False):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803,
        0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(y, lo, _dequant_nf4_reg(lo), _dequant_nf4_reg(lo + 1), u_rand, NV_NOFTZ_PTX)
@_triton_jit
def _quant_nf4_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr, NV_NOFTZ_PTX: tl.constexpr = False):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803,
        0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo,
        tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + (lo + 1), cache_modifier=LUT_CACHE_MOD),
        u_rand,
        NV_NOFTZ_PTX,
    )  # fmt: skip
@_triton_jit
def _quant_dynsigned_sr_reg_mul(val, inv_s, u_rand, NV_NOFTZ_PTX: tl.constexpr = False):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0, 0.0055,
        0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo, _dequant_dynsigned_reg(lo), _dequant_dynsigned_reg(lo + 1), u_rand, NV_NOFTZ_PTX
    )
@_triton_jit
def _quant_dynsigned_sr_l1_mul(val, inv_s, u_rand, packed_tbl_ptr, LUT_CACHE_MOD: tl.constexpr, NV_NOFTZ_PTX: tl.constexpr = False):
    y = tl.minimum(tl.maximum(val * inv_s, -1.0), 1.0)
    lo = _bucket15_tree(
        y, -0.6625, -0.4375, -0.2125, -0.0775, -0.0325, -0.0055, 0.0, 0.0055,
        0.0325, 0.0775, 0.2125, 0.4375, 0.6625, 0.8875, 1.0, STRICT_GT=True,
    )  # fmt: skip
    return _quant_sr_finish(
        y, lo,
        tl.load(packed_tbl_ptr + lo, cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + (lo + 1), cache_modifier=LUT_CACHE_MOD),
        u_rand,
        NV_NOFTZ_PTX,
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
        tl.load(packed_tbl_ptr + (lo + 16), cache_modifier=LUT_CACHE_MOD),
        tl.load(packed_tbl_ptr + (lo + 17), cache_modifier=LUT_CACHE_MOD),
        (pair_u64 & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        ((pair_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True),
        tl.load(packed_tbl_ptr + (lo + 48), cache_modifier=LUT_CACHE_MOD),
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
def _f32_to_e8m0_rceil_triton(amax, NV_NOFTZ_PTX: tl.constexpr = False):
    """Exact bit-level round-up UE8M0 conversion matching `f32_to_e8m0_rceil_ref`."""
    is_special_zero = (amax != amax) | (amax <= 0.0)
    is_pos_inf = amax == float("inf")
    ratio = tl.where(is_special_zero | is_pos_inf, 1.0, nv_div_rn(amax, 448.0, NV_NOFTZ_PTX))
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
def _pack_kahan_i8_sr_triton(res_f32, half_ulp, r16_u32, NV_NOFTZ_PTX: tl.constexpr = False):
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = tl.where(valid, half_ulp, 1.0)
    q_raw = tl.where(valid, nv_div_rn(res_f32, safe_hu, NV_NOFTZ_PTX) * 127.0, 0.0)
    q_raw = tl.minimum(tl.maximum(q_raw, -127.0), 127.0)
    u_f = r16_u32.to(tl.float32) * 1.52587890625e-05
    q_fl = nv_floor(q_raw, NV_NOFTZ_PTX)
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
    NV_NOFTZ_PTX: tl.constexpr = False,
):
    t_prev = tl.load(tgt_blk + offs_128).to(tl.float32)
    if TARGET_MODE == 1:
        tk_prev = tl.load(tk_blk + offs_128).to(tl.float32)
        t_eff = t_prev + (tk_prev * 0.007874015718698502) * _bf16_half_ulp_f32(t_prev)
        t_ideal = tau_f * t_eff + one_m_tau_f * w_post_f32
        t_new = t_ideal.to(tl.bfloat16)
        t_new_f32 = t_new.to(tl.float32)
        tk_new = _pack_kahan_i8_sr_triton(
            t_ideal - t_new_f32, _bf16_half_ulp_f32(t_new_f32), r16_tgt, NV_NOFTZ_PTX
        )
        tl.store(tgt_blk + offs_128, t_new.to(tgt_blk.dtype.element_ty))
        tl.store(tk_blk + offs_128, tk_new)
    else:
        t_ideal = tau_f * t_prev + one_m_tau_f * w_post_f32
        t_new = _fp32_to_bf16_sr_u16_triton(t_ideal, r16_tgt)
        tl.store(tgt_blk + offs_128, t_new.to(tgt_blk.dtype.element_ty))
