# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""E8M0 scale codecs, Muon epilogue validators, and CPU reference helpers."""

from __future__ import annotations
import torch
from ..core.primitives import DELTA_MODE_SIGNED_ULP_MOD16, is_xla_device
from ..kernels.epilogue_delta_ema import (
    DELTA_MODE_MONO_TRIT_1ULP,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
)

MUON_INT8_BLOCK_SIZE: int = 128
_I32_MAX: int = (1 << 31) - 1
_VALID_SCALE_DTYPES: tuple[str, ...] = ("fp32", "e8m0")
_VALID_MUON_EPILOGUES: frozenset[int] = frozenset({0, 4})
_VALID_MUON_DELTA_MODES: frozenset[int] = frozenset(
    {
        DELTA_MODE_OVERWRITE_U16,
        DELTA_MODE_XOR_U16,
        DELTA_MODE_MONO_TRIT_1ULP,
        DELTA_MODE_SIGNED_ULP_MOD16,
    }
)


def _validate_scale_dtype(scale_dtype: str) -> str:
    if scale_dtype not in _VALID_SCALE_DTYPES:
        raise ValueError(
            f"Unsupported muon_scale_dtype={scale_dtype!r}; expected one of {_VALID_SCALE_DTYPES}"
        )
    return scale_dtype


def decode_e8m0_to_f32(e8m0_u8: torch.Tensor) -> torch.Tensor:
    """Decode unsigned E8M0 exponent bytes (`s = 2^(byte - 127)`) to FP32."""
    exp = e8m0_u8.to(dtype=torch.int32) - 127
    if is_xla_device(e8m0_u8.device):
        return torch.pow(2.0, exp.to(dtype=torch.float32))
    return torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)


_F32_MIN_NORMAL: float = 1.1754943508222875e-38  # 2^-126 (e8m0 = 1)
_E8M0_MIN_SCALE: float = 5.877471754111438e-39  # 2^-127 (e8m0 = 0)


def _encode_f32_to_e8m0_xla(s_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    is_special = (~torch.isfinite(s_f32)) | (s_f32 <= 0.0)
    is_pos_inf = torch.isposinf(s_f32)
    safe = torch.where(is_special, torch.ones_like(s_f32), s_f32)
    e = torch.ceil(torch.log2(torch.clamp(safe, min=_F32_MIN_NORMAL)))
    e = torch.where(torch.pow(2.0, e - 1.0) >= safe, e - 1.0, e)
    e = torch.where(torch.pow(2.0, e) < safe, e + 1.0, e)
    raw_e = torch.clamp(
        torch.where(safe <= _E8M0_MIN_SCALE, torch.zeros_like(e), e + 127.0).to(torch.int32),
        min=0,
        max=254,
    )
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, 254), raw_e)
    exp_biased = torch.where(is_special & (~is_pos_inf), torch.zeros_like(raw_e), raw_e).to(
        dtype=torch.uint8
    )
    return exp_biased, decode_e8m0_to_f32(exp_biased)


def encode_f32_to_e8m0(scale_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode positive FP32 scales to exact bit-level IEEE-754 RCEIL E8M0 bytes (`uint8`)."""
    s_f32 = scale_f32.to(dtype=torch.float32)
    if is_xla_device(s_f32.device):
        return _encode_f32_to_e8m0_xla(s_f32)
    is_special = (~torch.isfinite(s_f32)) | (s_f32 <= 0.0)
    is_pos_inf = torch.isposinf(s_f32)
    u = torch.where(is_special, torch.ones_like(s_f32), s_f32).view(torch.int32)
    exp_bits = (u >> 23) & 0xFF
    raw_e = torch.where(
        exp_bits == 0,
        (u > 0x00400000).to(torch.int32),
        exp_bits + ((u & 0x7FFFFF) != 0).to(torch.int32),
    )
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, 254), torch.clamp(raw_e, min=0, max=254))
    exp_biased = torch.where(is_special & (~is_pos_inf), torch.zeros_like(raw_e), raw_e).to(
        torch.uint8
    )
    return exp_biased, decode_e8m0_to_f32(exp_biased)


def _check_delta_buf(
    nm: str,
    buf: torch.Tensor,
    dev: torch.device,
    exp_dt: torch.dtype,
    dm: int,
    min_ne: int,
    exact_ne: int | None = None,
) -> None:
    if buf.device != dev:
        raise ValueError(f"delta_buffers.{nm} device mismatch: {buf.device} vs {dev}.")
    if not buf.is_contiguous():
        raise ValueError(f"delta_buffers.{nm} must be contiguous.")
    if buf.dtype != exp_dt:
        raise TypeError(
            f"delta_buffers.{nm} requires dtype {exp_dt} for delta_mode={dm}, got {buf.dtype}."
        )
    if exact_ne is not None and buf.numel() != exact_ne:
        raise ValueError(f"delta_buffers.{nm} numel must be {exact_ne}, got {buf.numel()}.")
    if buf.numel() < min_ne:
        raise ValueError(f"delta_buffers.{nm} too small: numel={buf.numel()}, need >= {min_ne}.")


def _validate_delta_buffers(
    delta_buffers: DeltaBuffers | None, p: torch.Tensor, dm: int, block_size: int
) -> None:
    if delta_buffers is None:
        raise ValueError("delta_buffers is required when epilogue=4.")
    if p.dtype != torch.bfloat16:
        raise TypeError(f"Muon epilogue=4 requires bfloat16 param, got {p.dtype}.")
    cap = int(delta_buffers.max_entries)
    if cap < 0 or cap > _I32_MAX:
        raise ValueError(f"delta_buffers.max_entries={cap} outside [0, {_I32_MAX}].")
    if dm != DELTA_MODE_MONO_TRIT_1ULP and p.numel() > _I32_MAX:
        raise ValueError(
            f"delta_mode={dm} emits int32 flat indices; numel={p.numel()} exceeds {_I32_MAX}."
        )
    idx_dt = torch.int64 if dm == DELTA_MODE_MONO_TRIT_1ULP else torch.int32
    _check_delta_buf("idx_i32", delta_buffers.idx_i32, p.device, idx_dt, dm, cap)
    _check_delta_buf("val_u16", delta_buffers.val_u16, p.device, torch.uint16, dm, cap)
    _check_delta_buf("cursor_i32", delta_buffers.cursor_i32, p.device, torch.int32, dm, 1, 1)
    _check_delta_buf("overflow_i32", delta_buffers.overflow_i32, p.device, torch.int32, dm, 1, 1)
    if dm == DELTA_MODE_MONO_TRIT_1ULP:
        if block_size > 128:
            raise ValueError(
                f"DELTA_MODE_MONO_TRIT_1ULP requires block_size <= 128, got {block_size}."
            )
        if delta_buffers.cnt_b_u8 is None:
            raise ValueError("DELTA_MODE_MONO_TRIT_1ULP requires delta_buffers.cnt_b_u8.")
        n_blk = (p.numel() + block_size - 1) // block_size
        _check_delta_buf("cnt_b_u8", delta_buffers.cnt_b_u8, p.device, torch.uint8, dm, n_blk * 8)


def _validate_muon_epilogue(
    epilogue: int,
    delta_mode: int,
    delta_buffers: DeltaBuffers | None,
    p: torch.Tensor,
    ortho: torch.Tensor,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> tuple[int, int]:
    """Validate Muon writeback shape/device and `epilogue=4` delta buffer contracts."""
    if p.shape != ortho.shape:
        raise ValueError(f"Shape mismatch: p={tuple(p.shape)}, ortho={tuple(ortho.shape)}")
    if p.device != ortho.device:
        raise ValueError(f"Device mismatch: p={p.device} vs ortho={ortho.device}")
    ep, dm = int(epilogue), int(delta_mode)
    if ep not in _VALID_MUON_EPILOGUES:
        raise ValueError(
            f"Unsupported Muon epilogue={ep}; expected {sorted(_VALID_MUON_EPILOGUES)}."
        )
    if dm not in _VALID_MUON_DELTA_MODES:
        raise ValueError(
            f"Unsupported Muon delta_mode={dm}; expected {sorted(_VALID_MUON_DELTA_MODES)}."
        )
    if ep == 4:
        if is_xla_device(p.device):
            raise RuntimeError(
                "Muon epilogue=4 sparse delta emission is unsupported on XLA devices."
            )
        _validate_delta_buffers(delta_buffers, p, dm, block_size)
    return ep, dm


def _validate_prepare_tensors(
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    scale_dtype: str,
    block_size: int,
) -> tuple[int, int, int]:
    _validate_scale_dtype(scale_dtype)
    if g.ndim != 2 or m_q.ndim != 2 or m_scale.ndim != 2 or out_bf16.ndim != 2:
        raise ValueError("muon_int8_prepare expects 2D tensors (g, m_q, m_scale, out_bf16).")
    rows, cols = g.shape
    n_blk = (cols + block_size - 1) // block_size
    if (
        m_q.shape != (rows, cols)
        or out_bf16.shape != (rows, cols)
        or m_scale.shape != (rows, n_blk)
    ):
        raise ValueError(
            f"muon_int8_prepare shape mismatch: g={tuple(g.shape)} m_q={tuple(m_q.shape)} m_scale={tuple(m_scale.shape)} out_bf16={tuple(out_bf16.shape)}"
        )
    return rows, cols, n_blk


def _dequant_muon_prev(
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    dev: torch.device,
    rows: int,
    cols: int,
    n_blk: int,
    bs: int,
    pad: int,
    scale_dtype: str,
) -> torch.Tensor:
    s_prev = (
        decode_e8m0_to_f32(m_scale).to(device=dev)
        if scale_dtype == "e8m0"
        else m_scale.to(device=dev, dtype=torch.float32)
    )
    mq_f = m_q.to(dtype=torch.float32)
    mq_p = torch.nn.functional.pad(mq_f, (0, pad)) if pad else mq_f
    return (mq_p.view(rows, n_blk, bs) * s_prev.view(rows, n_blk, 1)).reshape(rows, n_blk * bs)[
        :, :cols
    ]


def _store_muon_int8_blocks(
    m_new: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    n_blk: int,
    bs: int,
    pad: int,
    scale_dtype: str,
) -> None:
    rows, cols = m_new.shape
    if pad:
        mask_r = torch.arange(n_blk * bs, device=m_new.device) < cols
        m_blk = (torch.nn.functional.pad(m_new, (0, pad)) * mask_r.view(1, -1)).view(
            rows, n_blk, bs
        )
    else:
        m_blk = m_new.view(rows, n_blk, bs)
    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0
    if scale_dtype == "e8m0":
        e8_u8, s_eff = encode_f32_to_e8m0(torch.where(is_zero, torch.ones_like(amax), amax / 127.0))
        m_scale.copy_(
            torch.where(is_zero, torch.full_like(e8_u8, 127), e8_u8).to(
                device=m_scale.device, dtype=m_scale.dtype
            )
        )
        s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
    else:
        s_eff = torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30))
        m_scale.copy_(s_eff.to(device=m_scale.device, dtype=m_scale.dtype))
    q_blk = torch.clamp(
        torch.round(torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)), -127.0, 127.0
    ).to(torch.int8)
    m_q.copy_(q_blk.reshape(rows, n_blk * bs)[:, :cols].to(device=m_q.device))


def assert_fp32_ulp_close(actual: torch.Tensor, expected: torch.Tensor, *, max_ulp: int = 1) -> int:
    """Assert two FP32 tensors match within `max_ulp` IEEE-754 ULPs; return max observed ULP diff."""
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}")
    if actual.dtype != torch.float32 or expected.dtype != torch.float32:
        raise TypeError("assert_fp32_ulp_close requires float32 tensors.")
    if actual.numel() == 0:
        return 0
    a = actual.detach().cpu().contiguous().view(torch.int32).to(torch.int64)
    b = expected.detach().cpu().contiguous().view(torch.int32).to(torch.int64)
    a_ord = torch.where(a < 0, -a - 0x80000000, a)
    b_ord = torch.where(b < 0, -b - 0x80000000, b)
    diff = int((a_ord - b_ord).abs().max().item())
    if diff > int(max_ulp):
        raise AssertionError(f"FP32 ULP mismatch: max_ulp_diff={diff} > allowed max_ulp={int(max_ulp)}")
    return diff


def _muon_int8_prepare_ref(
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    is_first: bool = False,
    scale_dtype: str = "fp32",
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-PyTorch reference for row-wise block-128 INT8 RTN Muon momentum prepare.

    Contract vs Triton kernel: `m_q` and `e8m0` scales are bit-exact; `fp32` `m_scale`
    agrees within `<= 1 ULP` (division vs reciprocal-multiply rounding on GPU).
    """
    rows, cols, n_blk = _validate_prepare_tensors(
        g, m_q, m_scale, out_bf16, scale_dtype, block_size
    )
    g_f32, b, pad = g.detach().to(torch.float32), float(beta), n_blk * block_size - cols
    m_prev = (
        torch.zeros((rows, cols), dtype=torch.float32, device=g.device)
        if is_first
        else _dequant_muon_prev(
            m_q, m_scale, g.device, rows, cols, n_blk, block_size, pad, scale_dtype
        )
    )
    m_new = b * m_prev + (1.0 - b) * g_f32
    _store_muon_int8_blocks(m_new, m_q, m_scale, n_blk, block_size, pad, scale_dtype)
    out_bf16.copy_(
        ((1.0 - b) * g_f32 + b * m_new if nesterov else m_new).to(
            device=out_bf16.device, dtype=torch.bfloat16
        )
    )
    return out_bf16


def _reserve_delta_range(delta_buffers: DeltaBuffers, n_new: int) -> int | None:
    if n_new == 0:
        return None
    base = int(delta_buffers.cursor_i32.item())
    if base < 0 or (base + n_new) > _I32_MAX:
        delta_buffers.overflow_i32.fill_(1)
        return None
    delta_buffers.cursor_i32.fill_(base + n_new)
    if (base + n_new) > int(delta_buffers.max_entries):
        delta_buffers.overflow_i32.fill_(1)
        return None
    return base


def _pack_mono_trit_block(
    blk_id: int,
    o_blk: list[int],
    n_blk: list[int],
    e_base: int,
    idx_out: list[int],
    val_out: list[int],
) -> list[int]:
    counts = [0] * 8
    for ov, nv in zip(o_blk, n_blk, strict=True):
        bk = min(max(((ov >> 7) & 0xFF) - e_base, 0), 7)
        rank = counts[bk]
        counts[bk] = rank + 1
        if ov == nv:
            continue
        du = ((nv ^ 0x8000) if (nv & 0x8000) == 0 else (nv ^ 0xFFFF)) - (
            (ov ^ 0x8000) if (ov & 0x8000) == 0 else (ov ^ 0xFFFF)
        )
        esc = 1 if abs(du) >= 16 else 0
        idx_out.append((blk_id << 11) | (esc << 7) | (bk << 8) | rank)
        val_out.append(nv if esc else ((du + 16) & 0xFFFF))
    return counts
