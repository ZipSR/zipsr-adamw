# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Block-128 NF4 / preconditioner-space Dyn4 quantization and 64-bit Philox PRNG."""
from __future__ import annotations
import math
from typing import Any
import torch
def is_xla_device(device: Any) -> bool:
    """Return True when `device` targets PyTorch/XLA (zero `torch_xla` import)."""
    dt = getattr(device, "type", None)
    return (dt == "xla") if isinstance(dt, str) else (torch.device(device).type == "xla")
from .core.quant_codecs import (
    ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS, DYN_SIGNED_LEVELS_TUPLE,
    DYN_SIGNED_MIDS_TUPLE, FP32_MAX, GUARDED_ABSMAX_EPS, M_CODEBOOKS as M_CODEBOOKS,
    NF4_LEVELS_TUPLE, _PHILOX_M0, _PHILOX_M1, _PHILOX_W0, _PHILOX_W1,
    _U32_MASK, _bf16_half_ulp_f32_xla as _bf16_half_ulp_f32_xla, _fp32_to_bf16_sr_u16_xla as _fp32_to_bf16_sr_u16_xla,
    _mul_hi_lo_u32, _mul_hi_lo_u32_i32 as _mul_hi_lo_u32_i32, _philox4x32_i32, _philox_init_i32 as _philox_init_i32,
    _to_i32_scalar as _to_i32_scalar, _xla_bf16_ulp as _xla_bf16_ulp, bf16_half_ulp_f32 as bf16_half_ulp_f32,
    dequantize_table_block128 as dequantize_table_block128, fp32_to_bf16_sr_u16 as fp32_to_bf16_sr_u16, m_codebook_id as m_codebook_id,
    m_codebook_levels as m_codebook_levels, make_codebook_tensor, pack_kahan_i8_rtn as pack_kahan_i8_rtn, pack_uint4,
    validate_m_codebook, validate_m_codebook_meta as validate_m_codebook_meta,
)
ADAMW4BIT_MIN_NUMEL: int = 4096
CHUNK_ELEMS: int = 524288
DYN4_LEVELS_TUPLE: tuple[float, ...] = (
    0.0,
    0.00325,
    0.00775,
    0.02125,
    0.04375,
    0.06625,
    0.08875,
    0.15625,
    0.26875,
    0.38125,
    0.49375,
    0.60625,
    0.71875,
    0.83125,
    0.94375,
    1.0,
)
def _float32_val(x: float) -> float:
    return torch.tensor(x, dtype=torch.float32).item()
SQRT_DYN4_LEVELS_TUPLE: tuple[float, ...] = tuple(
    _float32_val(math.sqrt(x)) for x in DYN4_LEVELS_TUPLE
)
INV_DSQRT_DYN4_TUPLE: tuple[float, ...] = tuple(
    _float32_val(1.0 / (SQRT_DYN4_LEVELS_TUPLE[i + 1] - SQRT_DYN4_LEVELS_TUPLE[i]))
    for i in range(15)
) + (0.0,)
NF4_MIDPOINTS_TUPLE: tuple[float, ...] = tuple(
    _float32_val(0.5 * (NF4_LEVELS_TUPLE[i] + NF4_LEVELS_TUPLE[i + 1])) for i in range(15)
)
def philox4x32(
    seed: int | torch.Tensor,
    offsets: torch.Tensor,
    *,
    step_counter: int | torch.Tensor = 0,
    n_rounds: int = DEFAULT_PHILOX_ROUNDS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 64-bit-key, 64-bit-offset Philox-4x32 counter-based PRNG.
    - Uses the full 64-bit `seed` (scalar `int` or per-element `int64` Tensor) across `(k0, k1)`.
    - Preserves full 64-bit `offsets` across `(ctr0, ctr1)`.
    - Mixes `step_counter` (int or 0-D device Tensor, zero `.item()` sync) into `(ctr2, ctr3)`
      so `capturable=True` replays advance RNG streams on-device without reusing draws.
    """
    if n_rounds <= 0:
        raise ValueError(f"n_rounds must be positive, got {n_rounds}")
    if is_xla_device(offsets.device):
        return _philox4x32_i32(seed, offsets, step_counter=step_counter, n_rounds=n_rounds)
    offs_i64 = offsets.to(dtype=torch.int64)
    ctr0 = offs_i64 & _U32_MASK
    ctr1 = (offs_i64 >> 32) & _U32_MASK
    if isinstance(step_counter, torch.Tensor):
        st_i64 = step_counter.to(device=offsets.device, dtype=torch.int64).reshape(())
        ctr2 = torch.full_like(ctr0, 0).add_(st_i64 & _U32_MASK)
        ctr3 = torch.full_like(ctr0, 0).add_((st_i64 >> 32) & _U32_MASK)
    else:
        st_int = int(step_counter)
        ctr2 = torch.full_like(ctr0, st_int & _U32_MASK)
        ctr3 = torch.full_like(ctr0, (st_int >> 32) & _U32_MASK)
    k0: int | torch.Tensor
    k1: int | torch.Tensor
    if isinstance(seed, torch.Tensor):
        s_i64 = seed.to(device=offsets.device, dtype=torch.int64)
        k0 = s_i64 & _U32_MASK
        k1 = (s_i64 >> 32) & _U32_MASK
    else:
        k0 = int(seed) & _U32_MASK
        k1 = (int(seed) >> 32) & _U32_MASK
    for r in range(n_rounds):
        hi0, lo0 = _mul_hi_lo_u32(ctr0, _PHILOX_M0)
        hi1, lo1 = _mul_hi_lo_u32(ctr2, _PHILOX_M1)
        ctr0 = (hi1 ^ ctr1 ^ k0) & _U32_MASK
        ctr1 = lo1
        ctr2 = (hi0 ^ ctr3 ^ k1) & _U32_MASK
        ctr3 = lo0
        if r + 1 < n_rounds:
            k0 = (k0 + _PHILOX_W0) & _U32_MASK
            k1 = (k1 + _PHILOX_W1) & _U32_MASK
    return ctr0, ctr1, ctr2, ctr3
def quantize_nf4_rtn_codes(x_f32: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    """Exact balanced-threshold NF4 RTN quantization matching the Triton register tree."""
    y = torch.clamp(x_f32 * inv_scale, -1.0, 1.0)
    m = NF4_MIDPOINTS_TUPLE
    ge3 = y >= m[7]
    t2 = torch.where(ge3, m[11], m[3])
    ge2 = y >= t2
    t1_lo = torch.where(ge2, m[5], m[1])
    t1_hi = torch.where(ge2, m[13], m[9])
    t1 = torch.where(ge3, t1_hi, t1_lo)
    ge1 = y >= t1
    t0_0 = torch.where(ge1, m[2], m[0])
    t0_1 = torch.where(ge1, m[6], m[4])
    t0_2 = torch.where(ge1, m[10], m[8])
    t0_3 = torch.where(ge1, m[14], m[12])
    t0_lo = torch.where(ge2, t0_1, t0_0)
    t0_hi = torch.where(ge2, t0_3, t0_2)
    t0 = torch.where(ge3, t0_hi, t0_lo)
    ge0 = y >= t0
    return (
        (ge3.to(torch.uint8) << 3)
        | (ge2.to(torch.uint8) << 2)
        | (ge1.to(torch.uint8) << 1)
        | ge0.to(torch.uint8)
    )
def _bracket_lo_15(val: torch.Tensor, levels: tuple[float, ...]) -> torch.Tensor:
    """Find `lo in [0..14]` such that `val > levels[k]` matches the 4-step strict tree."""
    gt3 = val > levels[8]
    t2 = torch.where(gt3, levels[12], levels[4])
    gt2 = val > t2
    t1_lo = torch.where(gt2, levels[6], levels[2])
    t1_hi = torch.where(gt2, levels[14], levels[10])
    t1 = torch.where(gt3, t1_hi, t1_lo)
    gt1 = val > t1
    t0_0 = torch.where(gt1, levels[3], levels[1])
    t0_1 = torch.where(gt1, levels[7], levels[5])
    t0_2 = torch.where(gt1, levels[11], levels[9])
    t0_3 = torch.where(gt1, levels[15], levels[13])
    t0_lo = torch.where(gt2, t0_1, t0_0)
    t0_hi = torch.where(gt2, t0_3, t0_2)
    t0 = torch.where(gt3, t0_hi, t0_lo)
    gt0 = val > t0
    return (
        (gt3.to(torch.int64) << 3)
        | (gt2.to(torch.int64) << 2)
        | (gt1.to(torch.int64) << 1)
        | gt0.to(torch.int64)
    )
def quantize_nf4_sr_codes(
    x_f32: torch.Tensor, inv_scale: torch.Tensor, u_rand: torch.Tensor
) -> torch.Tensor:
    """NF4 stochastic rounding matching Triton register-tree/L1-LUT math under shared Philox streams (up to FP32 rounding tolerance)."""
    y = torch.clamp(x_f32 * inv_scale, -1.0, 1.0)
    lo = _bracket_lo_15(y, NF4_LEVELS_TUPLE)
    hi = lo + 1
    nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, x_f32.device)
    lo_val = nf4_tbl[lo]
    hi_val = nf4_tbl[hi]
    span = torch.clamp(hi_val - lo_val, min=1e-30)
    prob_hi = torch.clamp((y - lo_val) / span, 0.0, 1.0)
    chosen = torch.where(u_rand < prob_hi, hi, lo)
    return (chosen.to(torch.uint8)) & 0x0F
def dyn4_sr_prob_and_quant_nodiv(
    v_pos: torch.Tensor,
    sqrt_v_bc2: torch.Tensor,
    inv_den: torch.Tensor,
    inv_v_sc: torch.Tensor,
    scale_sqrt_bc2: torch.Tensor,
    inv_scale_sqrt_bc2: torch.Tensor,
    eps: float,
    u_rand: torch.Tensor,
    *,
    v_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Canonical zero-elementwise-division Dyn4 preconditioner-space SR probability and code.
    Includes:
      - `d_r > d_l` guard for `eps`-dominated brackets (returns `prob_left = 1.0`).
      - Exact endpoint guard `v_bar >= hi_lvl` (or exact `v_pos == hi_lvl * v_scale` tie)
        returning `prob_left = 0.0`, eliminating spurious ~1e-6 downward flips (`P2-02`).
      - Optional exact `v_sc` avoids FP32 `1.0 / (1.0 / v_sc)` 1-ULP roundoff (e.g., at `v_sc=1e3`).
    """
    v_f32 = v_pos.to(dtype=torch.float32)
    inv_v_f32 = inv_v_sc.to(dtype=torch.float32)
    s_f32 = scale_sqrt_bc2.to(dtype=torch.float32)
    inv_s_f32 = inv_scale_sqrt_bc2.to(dtype=torch.float32)
    sqrt_v_f32 = sqrt_v_bc2.to(dtype=torch.float32)
    inv_den_f32 = inv_den.to(dtype=torch.float32)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=v_f32.device)
    v_bar = torch.clamp(v_f32 * inv_v_f32, 0.0, 1.0)
    lo = _bracket_lo_15(v_bar, DYN4_LEVELS_TUPLE)
    hi = lo + 1
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, v_f32.device)
    sqrt_tbl = make_codebook_tensor(SQRT_DYN4_LEVELS_TUPLE, v_f32.device)
    inv_dsqrt_tbl = make_codebook_tensor(INV_DSQRT_DYN4_TUPLE, v_f32.device)
    lo_lvl = dyn4_tbl[lo]
    hi_lvl = dyn4_tbl[hi]
    sqrt_lo = sqrt_tbl[lo]
    sqrt_hi = sqrt_tbl[hi]
    inv_dsqrt = inv_dsqrt_tbl[lo]
    d_l = sqrt_lo * s_f32 + eps_t
    d_r = sqrt_hi * s_f32 + eps_t
    diff_r = sqrt_hi * s_f32 - sqrt_v_f32
    prob_raw = (inv_den_f32 * d_l) * (diff_r * inv_dsqrt) * inv_s_f32
    valid = (s_f32 > 1e-30) & (d_r > d_l)
    prob_left = torch.where(valid, torch.clamp(prob_raw, 0.0, 1.0), torch.ones_like(prob_raw))
    # Eliminate 1-ULP downward and upward flips on exact Dyn4 codebook levels.
    safe_v_sc = (
        v_sc.to(dtype=torch.float32)
        if v_sc is not None
        else torch.where(inv_v_f32 > 0.0, 1.0 / inv_v_f32, torch.zeros_like(inv_v_f32))
    )
    at_lo = (v_bar <= lo_lvl) | ((safe_v_sc > 0.0) & (v_f32 <= lo_lvl * safe_v_sc))
    at_hi = (v_bar >= hi_lvl) | ((safe_v_sc > 0.0) & (v_f32 >= hi_lvl * safe_v_sc))
    prob_left = torch.where(valid & at_lo, torch.ones_like(prob_left), prob_left)
    prob_left = torch.where(at_hi, torch.zeros_like(prob_left), prob_left)
    chosen = torch.where(u_rand.to(dtype=torch.float32) < prob_left, lo, hi)
    return (chosen.to(torch.uint8)) & 0x0F, prob_left
def dyn4_sr_prob_and_quant_lut_ref(
    v_pos: torch.Tensor,
    v_scale: torch.Tensor,
    inv_sqrt_bc2: float,
    eps: float,
    u_rand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aligned LUT-style Dyn4 SR reference using identical FP32 bracket/scale/guard semantics."""
    v_f32 = v_pos.to(dtype=torch.float32)
    safe_s = torch.clamp(v_scale.to(dtype=torch.float32), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_v_sc = 1.0 / safe_s
    inv_sbc2_t = torch.tensor(inv_sqrt_bc2, dtype=torch.float32, device=v_f32.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=v_f32.device)
    sqrt_v_bc2 = torch.sqrt(torch.clamp(v_f32, min=0.0)) * inv_sbc2_t
    inv_den = 1.0 / (sqrt_v_bc2 + eps_t)
    scale_sqrt_bc2 = torch.sqrt(safe_s) * inv_sbc2_t
    inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)
    return dyn4_sr_prob_and_quant_nodiv(
        v_f32,
        sqrt_v_bc2,
        inv_den,
        inv_v_sc,
        scale_sqrt_bc2,
        inv_scale_sqrt_bc2,
        eps,
        u_rand,
        v_sc=safe_s,
    )
def dyn4_sr_prob_and_quant_l1_nodiv_cpu(
    v_pos: torch.Tensor,
    v_scale: torch.Tensor,
    inv_sqrt_bc2: float,
    eps: float,
    u_rand: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU mirror of the Triton v3 L1-cached 256 B packed table Dyn4 SR path."""
    packed_tbl, sqrt_pair_u64 = build_l1_tables(v_pos.device)
    v_f32 = v_pos.to(dtype=torch.float32)
    safe_s = torch.clamp(v_scale.to(dtype=torch.float32), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_v_sc = 1.0 / safe_s
    inv_sbc2_t = torch.tensor(inv_sqrt_bc2, dtype=torch.float32, device=v_f32.device)
    eps_t = torch.tensor(eps, dtype=torch.float32, device=v_f32.device)
    sqrt_v_bc2 = torch.sqrt(torch.clamp(v_f32, min=0.0)) * inv_sbc2_t
    inv_den = 1.0 / (sqrt_v_bc2 + eps_t)
    scale_sqrt_bc2 = torch.sqrt(safe_s) * inv_sbc2_t
    inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)
    v_bar = torch.clamp(v_f32 * inv_v_sc, 0.0, 1.0)
    lo = _bracket_lo_15(v_bar, DYN4_LEVELS_TUPLE)
    hi = lo + 1
    lo_lvl = packed_tbl[16 + lo]
    hi_lvl = packed_tbl[16 + hi]
    pair_u64 = sqrt_pair_u64[lo]
    sqrt_lo = (pair_u64 & 0xFFFFFFFF).to(dtype=torch.int32).view(torch.float32)
    sqrt_hi = ((pair_u64 >> 32) & 0xFFFFFFFF).to(dtype=torch.int32).view(torch.float32)
    inv_dsqrt = packed_tbl[48 + lo]
    d_l = sqrt_lo * scale_sqrt_bc2 + eps_t
    d_r = sqrt_hi * scale_sqrt_bc2 + eps_t
    diff_r = sqrt_hi * scale_sqrt_bc2 - sqrt_v_bc2
    prob_raw = (inv_den * d_l) * (diff_r * inv_dsqrt) * inv_scale_sqrt_bc2
    valid = (scale_sqrt_bc2 > 1e-30) & (d_r > d_l)
    prob_left = torch.where(valid, torch.clamp(prob_raw, 0.0, 1.0), torch.ones_like(prob_raw))
    at_lo = (v_bar <= lo_lvl) | (v_f32 <= lo_lvl * safe_s)
    at_hi = (v_bar >= hi_lvl) | (v_f32 >= hi_lvl * safe_s)
    prob_left = torch.where(valid & at_lo, torch.ones_like(prob_left), prob_left)
    prob_left = torch.where(at_hi, torch.zeros_like(prob_left), prob_left)
    chosen = torch.where(u_rand.to(dtype=torch.float32) < prob_left, lo, hi)
    return (chosen.to(torch.uint8)) & 0x0F, prob_left
def build_l1_tables(device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build cache-aligned `(packed_f32_tbl, sqrt_pair_u64_tbl)` on `device`."""
    packed = torch.zeros(64, dtype=torch.float32, device=device)
    packed[0:16] = make_codebook_tensor(NF4_LEVELS_TUPLE, device)
    packed[16:32] = make_codebook_tensor(DYN4_LEVELS_TUPLE, device)
    sqrt_t = make_codebook_tensor(SQRT_DYN4_LEVELS_TUPLE, device)
    packed[32:48] = sqrt_t
    packed[48:64] = make_codebook_tensor(INV_DSQRT_DYN4_TUPLE, device)
    sqrt_bits = sqrt_t.view(torch.int32).to(dtype=torch.int64) & _U32_MASK
    pairs = torch.zeros(16, dtype=torch.int64, device=device)
    pairs[:15] = sqrt_bits[:15] | (sqrt_bits[1:16] << 32)
    pairs[15] = sqrt_bits[15] | (sqrt_bits[15] << 32)
    return packed, pairs
_NF4_QUANT_CHUNK_BLOCKS: int = 8192
def _quantize_nf4_blocks_f32(
    flat_chunk: torch.Tensor,
    u_chunk: torch.Tensor | None,
    n_b: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    pad = n_b * block_size - int(flat_chunk.numel())
    blk = (torch.nn.functional.pad(flat_chunk, (0, pad)) if pad else flat_chunk).view(n_b, block_size)
    scale = torch.clamp(blk.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    inv_s = (1.0 / scale).view(n_b, 1)
    if u_chunk is None:
        return pack_uint4(quantize_nf4_rtn_codes(blk, inv_s)), scale
    up = torch.nn.functional.pad(u_chunk, (0, pad)) if pad else u_chunk
    return pack_uint4(quantize_nf4_sr_codes(blk, inv_s, up.view(n_b, block_size))), scale
def _quantize_nf4_chunked(
    flat: torch.Tensor,
    u_rand: torch.Tensor | None,
    numel: int,
    n_blk: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    packed_out = torch.empty((n_blk * (block_size // 2),), dtype=torch.uint8, device=flat.device)
    scale_out = torch.empty((n_blk,), dtype=torch.float32, device=flat.device)
    for b0 in range(0, n_blk, _NF4_QUANT_CHUNK_BLOCKS):
        b1 = min(n_blk, b0 + _NF4_QUANT_CHUNK_BLOCKS)
        res = _quantize_nf4_blocks_f32(
            flat[b0 * block_size : min(numel, b1 * block_size)].to(dtype=torch.float32),
            None if u_rand is None else u_rand.reshape(-1)[b0 * block_size : min(numel, b1 * block_size)].to(device=flat.device, dtype=torch.float32),
            b1 - b0,
            block_size,
        )
        packed_out[b0 * (block_size // 2) : b1 * (block_size // 2)].copy_(res[0])
        scale_out[b0:b1].copy_(res[1])
    return packed_out, scale_out
def quantize_nf4_block128(
    x: torch.Tensor,
    *,
    u_rand: torch.Tensor | None = None,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor into block-128 nibble-packed NF4 + FP32 absmax scale (clamped to FLT_MAX)."""
    flat = x.reshape(-1)
    numel = int(flat.numel())
    n_blk = (numel + block_size - 1) // block_size
    if n_blk > _NF4_QUANT_CHUNK_BLOCKS and block_size % 2 == 0:
        return _quantize_nf4_chunked(flat, u_rand, numel, n_blk, block_size)
    u_f = None if u_rand is None else u_rand.reshape(-1).to(device=x.device, dtype=torch.float32)
    pk, sc = _quantize_nf4_blocks_f32(flat.to(dtype=torch.float32), u_f, n_blk, block_size)
    return pk, sc.contiguous()
WEIGHT_MODE_FP32_MASTER: int = 0
WEIGHT_MODE_BF16_SR_NOECO: int = 1
WEIGHT_MODE_BF16_INT8_KAHAN: int = 2
WEIGHT_MODE_BF16_RTN_ECO050: int = 3
def quantize_m_rtn_codes(
    x: torch.Tensor, inv_s: torch.Tensor, m_codebook: str = "nf4"
) -> torch.Tensor:
    if validate_m_codebook(m_codebook) == "nf4":
        return quantize_nf4_rtn_codes(x, inv_s)
    y = torch.clamp(x.to(dtype=torch.float32) * inv_s, min=-1.0, max=1.0)
    mids = make_codebook_tensor(DYN_SIGNED_MIDS_TUPLE, x.device)
    return torch.bucketize(y, mids, right=True).to(dtype=torch.uint8)
def quantize_m_sr_codes(
    x: torch.Tensor, inv_s: torch.Tensor, u_rand: torch.Tensor, m_codebook: str = "nf4"
) -> torch.Tensor:
    if validate_m_codebook(m_codebook) == "nf4":
        return quantize_nf4_sr_codes(x, inv_s, u_rand)
    y = torch.clamp(x.to(dtype=torch.float32) * inv_s, min=-1.0, max=1.0)
    tbl = make_codebook_tensor(DYN_SIGNED_LEVELS_TUPLE, x.device)
    lo = torch.clamp(torch.bucketize(y, tbl[1:15], right=False), min=0, max=14)
    lo_val = tbl[lo]
    hi_val = tbl[lo + 1]
    span = torch.clamp(hi_val - lo_val, min=1e-30)
    prob_hi = torch.clamp((y - lo_val) / span, min=0.0, max=1.0)
    return torch.where(u_rand < prob_hi, lo + 1, lo).to(dtype=torch.uint8) & 0x0F
