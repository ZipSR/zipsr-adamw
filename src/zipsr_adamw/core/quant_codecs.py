# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-PyTorch Philox helpers, BF16 SR, Kahan INT8 packing, and m-codebook metadata."""
from __future__ import annotations
from typing import Any
import torch
def is_xla_device(device: Any) -> bool:
    dt = getattr(device, "type", None)
    return (dt == "xla") if isinstance(dt, str) else (torch.device(device).type == "xla")
ADAMW4BIT_BLOCK_SIZE: int = 128
GUARDED_ABSMAX_EPS: float = 1e-12
FP32_MAX: float = 3.4028234663852886e38
DEFAULT_PHILOX_ROUNDS: int = 7
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_U32_MASK = 0xFFFFFFFF
def _to_i32_scalar(val: int) -> int:
    u = int(val) & _U32_MASK
    return u - 0x100000000 if u >= 0x80000000 else u
def _mul_hi_lo_u32_i32(a: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact unsigned 32x32->64 multiply via overflow-free 16x15-bit int32 limbs."""
    a_lo, a_hi = a & 0xFFFF, (a >> 16) & 0xFFFF
    p0, p1 = a_lo * (b & 0x7FFF), a_lo * ((b >> 15) & 0x7FFF)
    q0, q1 = a_hi * (b & 0x7FFF), a_hi * ((b >> 15) & 0x7FFF)
    b_top = (b >> 30) & 3
    t = (p0 & 0xFFFF) + ((p1 & 1) << 15)
    lo = t & 0xFFFF
    t = (t >> 16) + (p0 >> 16) + ((p1 >> 1) & 0xFFFF) + (((a_lo * b_top) & 3) << 14) + (q0 & 0xFFFF) + ((q1 & 1) << 15)  # fmt: skip
    lo = lo | ((t & 0xFFFF) << 16)
    t = (t >> 16) + (p1 >> 17) + ((a_lo * b_top) >> 2) + (q0 >> 16) + ((q1 >> 1) & 0xFFFF) + (((a_hi * b_top) & 3) << 14)  # fmt: skip
    return (t & 0xFFFF) | (((t >> 16) + (q1 >> 17) + ((a_hi * b_top) >> 2)) << 16), lo
def _philox_init_i32(
    seed: int | torch.Tensor, offsets: torch.Tensor, step_counter: int | torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = offsets.device
    ctr0, ctr1 = offsets.to(dtype=torch.int32), torch.zeros_like(offsets, dtype=torch.int32)
    if isinstance(step_counter, torch.Tensor):
        ctr2, ctr3 = ctr1 + step_counter.to(device=dev, dtype=torch.int32).reshape(()), ctr1
    else:
        st_i = int(step_counter)
        ctr2, ctr3 = torch.full_like(ctr0, _to_i32_scalar(st_i)), torch.full_like(ctr0, _to_i32_scalar(st_i >> 32))  # fmt: skip
    if isinstance(seed, torch.Tensor):
        k0 = seed.to(device=dev, dtype=torch.int32)
        return ctr0, ctr1, ctr2, ctr3, k0, torch.zeros_like(k0)
    s_i = int(seed)
    return ctr0, ctr1, ctr2, ctr3, torch.full((), _to_i32_scalar(s_i), dtype=torch.int32, device=dev), torch.full((), _to_i32_scalar(s_i >> 32), dtype=torch.int32, device=dev)  # fmt: skip
def _philox4x32_i32(
    seed: int | torch.Tensor, offsets: torch.Tensor, *,
    step_counter: int | torch.Tensor = 0, n_rounds: int = DEFAULT_PHILOX_ROUNDS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """Pure int32 Philox-4x32 immune to XLA_USE_32BIT_LONG=1 truncation."""
    ctr0, ctr1, ctr2, ctr3, k0, k1 = _philox_init_i32(seed, offsets, step_counter)
    for r in range(n_rounds):
        m0, m1 = _mul_hi_lo_u32_i32(ctr0, _PHILOX_M0), _mul_hi_lo_u32_i32(ctr2, _PHILOX_M1)
        ctr0, ctr1, ctr2, ctr3 = m1[0] ^ ctr1 ^ k0, m1[1], m0[0] ^ ctr3 ^ k1, m0[1]
        if r + 1 < n_rounds:
            k0, k1 = k0 + _to_i32_scalar(_PHILOX_W0), k1 + _to_i32_scalar(_PHILOX_W1)
    return ctr0, ctr1, ctr2, ctr3
def _mul_hi_lo_u32(a: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unsigned 32-bit `(hi, lo)` of `a * b` using exact `int64` arithmetic."""
    prod = (a & _U32_MASK) * b
    lo = prod & _U32_MASK
    hi = (prod >> 32) & _U32_MASK
    return hi, lo
def make_codebook_tensor(values: tuple[float, ...], device: torch.device | str) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device)
def pack_uint4(q: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in `[0..15]` two per byte (low nibble = even index, high nibble = odd)."""
    flat = q.reshape(-1).to(dtype=torch.uint8)
    if flat.numel() % 2 != 0:
        raise ValueError(f"pack_uint4 requires even number of elements, got {flat.numel()}")
    even = flat[0::2] & 0x0F
    odd = flat[1::2] & 0x0F
    return (even | (odd << 4)).contiguous()
def dequantize_table_block128(
    packed: torch.Tensor,
    scale: torch.Tensor,
    codebook: torch.Tensor,
    numel: int,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize nibble-packed block-scaled 4-bit tensor to flat FP32."""
    flat = packed.reshape(-1).to(dtype=torch.uint8)
    unpacked = torch.empty(flat.numel() * 2, dtype=torch.uint8, device=flat.device)
    unpacked[0::2] = flat & 0x0F
    unpacked[1::2] = (flat >> 4) & 0x0F
    codes = unpacked[:numel].to(dtype=torch.long)
    vals = codebook.to(device=packed.device, dtype=torch.float32)[codes]
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    if pad:
        vals = torch.nn.functional.pad(vals, (0, pad))
    vals_2d = vals.view(n_blk, block_size) * scale.to(
        device=packed.device, dtype=torch.float32
    ).view(n_blk, 1)
    return vals_2d.reshape(-1)[:numel]
def _bf16_half_ulp_f32_xla(w_bf16_f32: torch.Tensor) -> torch.Tensor:
    """Pure-arithmetic XLA-native `0.5 * ULP_bf16(w)` with zero `view(dtype)` fallback."""
    ax = w_bf16_f32.to(dtype=torch.float32).abs()
    valid = torch.isfinite(ax) & (ax >= 3.0092655381016415e-36)
    safe = torch.where(valid, ax, torch.ones_like(ax))
    e = torch.floor(torch.log2(safe))
    e = torch.where(torch.pow(2.0, e) > safe, e - 1.0, e)
    e = torch.where(torch.pow(2.0, e + 1.0) <= safe, e + 1.0, e)
    return torch.where(valid, torch.pow(2.0, e - 8.0), torch.zeros_like(ax))
def bf16_half_ulp_f32(w_bf16_f32: torch.Tensor) -> torch.Tensor:
    """Exact `0.5 * ULP_bf16(w) = 2^(exp - 8)` for normal BF16 values (`0.0` for zero/tiny)."""
    if is_xla_device(w_bf16_f32.device):
        return _bf16_half_ulp_f32_xla(w_bf16_f32)
    bits = w_bf16_f32.to(dtype=torch.float32).contiguous().view(torch.int32)
    exp_bits = (bits >> 23) & 0xFF
    is_valid = (exp_bits > 8) & (exp_bits < 255)
    safe_e = torch.where(is_valid, exp_bits - 8, torch.zeros_like(exp_bits))
    hu = (safe_e << 23).to(dtype=torch.int32).view(torch.float32)
    return torch.where(is_valid, hu, torch.zeros_like(hu))
def _xla_bf16_ulp(ax: torch.Tensor) -> torch.Tensor:
    is_norm = torch.isfinite(ax) & (ax >= 1.1754943508222875e-38)
    safe = torch.where(is_norm, ax, torch.ones_like(ax))
    e = torch.floor(torch.log2(safe))
    e = torch.where(torch.pow(2.0, e) > safe, e - 1.0, e)
    e = torch.where(torch.pow(2.0, e + 1.0) <= safe, e + 1.0, e)
    return torch.where(is_norm, torch.pow(2.0, e - 7.0), torch.full_like(ax, 9.183549615799121e-41))
def _fp32_to_bf16_sr_u16_xla(x_f32: torch.Tensor, r16_int: torch.Tensor) -> torch.Tensor:
    """Pure-arithmetic XLA-native IEEE-754 FP32 -> BF16 SR (zero `view(dtype)`, zero `int64`)."""
    x = x_f32.to(dtype=torch.float32)
    ax = x.abs()
    ulp = _xla_bf16_ulp(ax)
    ax_rtn = ax.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    ax_trunc = torch.where(ax >= 3.3895313892515355e38, torch.full_like(ax, 3.3895313892515355e38), torch.where(ax_rtn > ax, ax_rtn - ulp, ax_rtn))  # fmt: skip
    r16 = (r16_int.reshape(x.shape).to(device=x.device, dtype=torch.int32) & 0xFFFF).to(torch.float32)  # fmt: skip
    carry = ((ax - ax_trunc) + r16 * (ulp * (1.0 / 65536.0)) >= ulp) & (ax < 3.3895313892515355e38)
    mag = torch.where(carry, ax_trunc + ulp, ax_trunc)
    neg = (x < 0.0) | ((x == 0.0) & (torch.atan2(x, -torch.ones_like(x)) < 0.0))
    return torch.where(torch.isfinite(x), torch.where(neg, -mag, mag).to(dtype=torch.bfloat16), x.to(dtype=torch.bfloat16))  # fmt: skip
def fp32_to_bf16_sr_u16(x_f32: torch.Tensor, r16_int: torch.Tensor) -> torch.Tensor:
    """IEEE-754 FP32 -> BF16 unbiased stochastic rounding using integer noise in `[0, 65535]`."""
    if is_xla_device(x_f32.device):
        return _fp32_to_bf16_sr_u16_xla(x_f32, r16_int)
    x = x_f32.to(dtype=torch.float32).contiguous()
    bits_i64 = x.view(torch.int32).to(dtype=torch.int64) & _U32_MASK
    exp_bits = (bits_i64 >> 23) & 0xFF
    is_special = exp_bits == 255
    mag_bits = bits_i64 & 0x7FFFFFFF
    can_add = (~is_special) & (mag_bits < 0x7F7F0000)
    noise = r16_int.reshape(x.shape).to(device=x.device, dtype=torch.int64) & 0xFFFF
    added = torch.where(can_add, bits_i64 + noise, bits_i64)
    is_nan = is_special & ((bits_i64 & 0x007FFFFF) != 0)
    out_u16 = torch.where(
        is_nan,
        torch.full_like(bits_i64, 0x7FC0),
        torch.where(is_special, bits_i64, added) >> 16,
    )
    return out_u16.to(dtype=torch.int16).view(torch.bfloat16)
def pack_kahan_i8_rtn(res_f32: torch.Tensor, half_ulp: torch.Tensor) -> torch.Tensor:
    """Quantize sub-ULP residual in `[-half_ulp, +half_ulp]` to signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = torch.where(valid, half_ulp, torch.ones_like(half_ulp))
    q_raw = torch.where(valid, (res_f32 / safe_hu) * 127.0, torch.zeros_like(res_f32))
    q_raw = torch.clamp(q_raw, -127.0, 127.0)
    q_int = torch.clamp(torch.floor(q_raw + 0.5), -127.0, 127.0)
    return q_int.to(dtype=torch.int8)
M_CODEBOOKS: tuple[str, ...] = ("nf4", "dyn_signed")
DYN_SIGNED_LEVELS_TUPLE: tuple[float, ...] = (
    -0.8875,
    -0.6625,
    -0.4375,
    -0.2125,
    -0.0775,
    -0.0325,
    -0.0055,
    0.0,
    0.0055,
    0.0325,
    0.0775,
    0.2125,
    0.4375,
    0.6625,
    0.8875,
    1.0,
)
DYN_SIGNED_MIDS_TUPLE: tuple[float, ...] = tuple(
    0.5 * (DYN_SIGNED_LEVELS_TUPLE[i] + DYN_SIGNED_LEVELS_TUPLE[i + 1]) for i in range(15)
)
def validate_m_codebook(m_codebook: str, *, m_nf4_sr: bool = False) -> str:
    cb = str(m_codebook)
    if cb not in M_CODEBOOKS:
        raise ValueError(f"Unsupported m_codebook={m_codebook!r}; expected one of {M_CODEBOOKS}")
    if cb == "dyn_signed" and m_nf4_sr:
        raise ValueError("m_codebook='dyn_signed' rejects m_nf4_sr=True (asymmetric -0.8875).")
    return cb
def m_codebook_id(m_codebook: str) -> int:
    return 1 if validate_m_codebook(m_codebook) == "dyn_signed" else 0
def m_codebook_levels(m_codebook: str) -> tuple[float, ...]:
    return DYN_SIGNED_LEVELS_TUPLE if validate_m_codebook(m_codebook) == "dyn_signed" else NF4_LEVELS_TUPLE
def validate_m_codebook_meta(meta: dict[str, Any], expected: dict[str, Any]) -> None:
    cm = str(meta.get("m_codebook", "nf4"))
    em = str(expected.get("m_codebook", "nf4"))
    if cm != em:
        raise ValueError(
            f"Checkpoint zipsr_meta mismatch on 'm_codebook': checkpoint={cm!r} vs optimizer={em!r}"
        )
NF4_LEVELS_TUPLE: tuple[float, ...] = (
    -1.0,
    -0.6961928,
    -0.5250731,
    -0.3949175,
    -0.2844414,
    -0.1847734,
    -0.09105,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.3379152,
    0.4407098,
    0.562617,
    0.7229568,
    1.0,
)
