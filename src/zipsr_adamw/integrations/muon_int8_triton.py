# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Row-wise block-128 INT8 Muon momentum prepare & Philox-7 BF16 SR writeback kernels.
Guardrails:
  - `NEG-MM-01`: Strictly NO 4-bit Muon momentum anywhere in this module.
  - `MuonQ` (`2605.11396v2` Appendix E): INT8 momentum uses **deterministic RTN**;
    Philox-4x32-7 stochastic rounding is applied **strictly to BF16 weights**.
  - `Shard(0)` invariance: row-wise `[R, cdiv(C, 128)]` scales eliminate cross-row bleeding
    so FSDP2 `Shard(0)` and DCP `2->1` / `2->4` resharding work natively via `DTensor`.
"""
from __future__ import annotations

from collections.abc import Callable

import torch

from ..core.primitives import (
    DELTA_MODE_SIGNED_ULP_MOD16,
    bf16_to_mono_u16,
    is_xla_device,
    to_signed_i64,
)
from ..kernels.backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, needs_nv_noftz_ptx, tl, triton, triton_launch_kwargs
from ..kernels.nv_noftz_math import nv_div_rn, nv_floor
from ..kernels.shells import _register_triton_or_custom_op
from .muon_graph_ops import (
    build_wb_delta_kwargs as _build_wb_delta_kwargs,
    compute_muon_trunk_bytes_per_param,  # noqa: F401
    launch_prepare_triton_kernel,
    launch_wb_triton_kernel,
    resolve_w_sq_target as _resolve_w_sq_target,
)
from ..kernels.epilogue_delta_ema import (
    DELTA_MODE_MONO_TRIT_1ULP,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
)
from ..kernels.triton_v3 import _fp32_to_bf16_sr_u16_triton, _philox4x32_scalar_hi
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32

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
        raise ValueError(f"Unsupported muon_scale_dtype={scale_dtype!r}; expected one of {_VALID_SCALE_DTYPES}")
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
    raw_e = torch.clamp(torch.where(safe <= _E8M0_MIN_SCALE, torch.zeros_like(e), e + 127.0).to(torch.int32), min=0, max=254)
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, 254), raw_e)
    exp_biased = torch.where(is_special & (~is_pos_inf), torch.zeros_like(raw_e), raw_e).to(dtype=torch.uint8)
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
    raw_e = torch.where(exp_bits == 0, (u > 0x00400000).to(torch.int32), exp_bits + ((u & 0x7FFFFF) != 0).to(torch.int32))
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, 254), torch.clamp(raw_e, min=0, max=254))
    exp_biased = torch.where(is_special & (~is_pos_inf), torch.zeros_like(raw_e), raw_e).to(torch.uint8)
    return exp_biased, decode_e8m0_to_f32(exp_biased)
_MUON_PREPARE_REF_FN: Callable[..., torch.Tensor] | None = None
_MUON_WRITEBACK_REF_FN: Callable[..., torch.Tensor] | None = None
def register_muon_cpu_refs(
    prepare_fn: Callable[..., torch.Tensor],
    writeback_fn: Callable[..., torch.Tensor],
) -> None:
    """Register CPU reference callbacks (kept for caller compatibility)."""
    global _MUON_PREPARE_REF_FN, _MUON_WRITEBACK_REF_FN
    _MUON_PREPARE_REF_FN = prepare_fn
    _MUON_WRITEBACK_REF_FN = writeback_fn
def _check_delta_buf(nm: str, buf: torch.Tensor, dev: torch.device, exp_dt: torch.dtype, dm: int, min_ne: int, exact_ne: int | None = None) -> None:
    if buf.device != dev:
        raise ValueError(f"delta_buffers.{nm} device mismatch: {buf.device} vs {dev}.")
    if not buf.is_contiguous():
        raise ValueError(f"delta_buffers.{nm} must be contiguous.")
    if buf.dtype != exp_dt:
        raise TypeError(f"delta_buffers.{nm} requires dtype {exp_dt} for delta_mode={dm}, got {buf.dtype}.")
    if exact_ne is not None and buf.numel() != exact_ne:
        raise ValueError(f"delta_buffers.{nm} numel must be {exact_ne}, got {buf.numel()}.")
    if buf.numel() < min_ne:
        raise ValueError(f"delta_buffers.{nm} too small: numel={buf.numel()}, need >= {min_ne}.")
def _validate_delta_buffers(delta_buffers: DeltaBuffers | None, p: torch.Tensor, dm: int, block_size: int) -> None:
    if delta_buffers is None:
        raise ValueError("delta_buffers is required when epilogue=4.")
    if p.dtype != torch.bfloat16:
        raise TypeError(f"Muon epilogue=4 requires bfloat16 param, got {p.dtype}.")
    cap = int(delta_buffers.max_entries)
    if cap < 0 or cap > _I32_MAX:
        raise ValueError(f"delta_buffers.max_entries={cap} outside [0, {_I32_MAX}].")
    if dm != DELTA_MODE_MONO_TRIT_1ULP and p.numel() > _I32_MAX:
        raise ValueError(f"delta_mode={dm} emits int32 flat indices; numel={p.numel()} exceeds {_I32_MAX}.")
    idx_dt = torch.int64 if dm == DELTA_MODE_MONO_TRIT_1ULP else torch.int32
    _check_delta_buf("idx_i32", delta_buffers.idx_i32, p.device, idx_dt, dm, cap)
    _check_delta_buf("val_u16", delta_buffers.val_u16, p.device, torch.uint16, dm, cap)
    _check_delta_buf("cursor_i32", delta_buffers.cursor_i32, p.device, torch.int32, dm, 1, 1)
    _check_delta_buf("overflow_i32", delta_buffers.overflow_i32, p.device, torch.int32, dm, 1, 1)
    if dm == DELTA_MODE_MONO_TRIT_1ULP:
        if block_size > 128:
            raise ValueError(f"DELTA_MODE_MONO_TRIT_1ULP requires block_size <= 128, got {block_size}.")
        if delta_buffers.cnt_b_u8 is None:
            raise ValueError("DELTA_MODE_MONO_TRIT_1ULP requires delta_buffers.cnt_b_u8.")
        n_blk = (p.numel() + block_size - 1) // block_size
        _check_delta_buf("cnt_b_u8", delta_buffers.cnt_b_u8, p.device, torch.uint8, dm, n_blk * 8)
def _validate_muon_epilogue(epilogue: int, delta_mode: int, delta_buffers: DeltaBuffers | None, p: torch.Tensor, ortho: torch.Tensor, block_size: int = MUON_INT8_BLOCK_SIZE) -> tuple[int, int]:
    """Validate Muon writeback shape/device and `epilogue=4` delta buffer contracts."""
    if p.shape != ortho.shape:
        raise ValueError(f"Shape mismatch: p={tuple(p.shape)}, ortho={tuple(ortho.shape)}")
    if p.device != ortho.device:
        raise ValueError(f"Device mismatch: p={p.device} vs ortho={ortho.device}")
    ep, dm = int(epilogue), int(delta_mode)
    if ep not in _VALID_MUON_EPILOGUES:
        raise ValueError(f"Unsupported Muon epilogue={ep}; expected {sorted(_VALID_MUON_EPILOGUES)}.")
    if dm not in _VALID_MUON_DELTA_MODES:
        raise ValueError(f"Unsupported Muon delta_mode={dm}; expected {sorted(_VALID_MUON_DELTA_MODES)}.")
    if ep == 4:
        if is_xla_device(p.device):
            raise RuntimeError("Muon epilogue=4 sparse delta emission is unsupported on XLA devices.")
        _validate_delta_buffers(delta_buffers, p, dm, block_size)
    return ep, dm
@_triton_jit
def _muon_int8_momentum_prepare_kernel(
    g_ptr,
    mq_ptr,
    ms_ptr,
    out_ptr,
    rows,
    cols,
    n_blk,
    beta,
    one_m_beta,
    IS_FIRST: tl.constexpr,
    NESTEROV: tl.constexpr,
    IS_E8M0: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NV_NOFTZ_PTX: tl.constexpr = False,
):
    r = tl.program_id(0).to(tl.int64)
    bc = tl.program_id(1).to(tl.int64)
    cols_64 = tl.zeros((), dtype=tl.int64) + cols
    n_blk_64 = tl.zeros((), dtype=tl.int64) + n_blk
    rows_64 = tl.zeros((), dtype=tl.int64) + rows
    c_offs = bc * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    mask = (r < rows_64) & (c_offs < cols_64)
    base_idx = r * cols_64 + c_offs
    s_idx = r * n_blk_64 + bc
    g_val = tl.load(g_ptr + base_idx, mask=mask, other=0.0).to(tl.float32)
    if IS_FIRST:
        m_prev = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        mq_prev = tl.load(mq_ptr + base_idx, mask=mask, other=0).to(tl.float32)
        if IS_E8M0:
            exp_u8 = tl.load(ms_ptr + s_idx, mask=(r < rows_64) & (bc < n_blk_64), other=127).to(
                tl.int32
            )
            s_prev = tl.where(
                exp_u8 == 0,
                1.0,
                (tl.minimum(tl.maximum(exp_u8, 1), 254).to(tl.uint32) << 23).to(
                    tl.float32, bitcast=True
                ),
            )
            # Guard 2^-127 (subnormal) against CUDA ex2.approx.ftz.f32 / ROCm FTZ flush using normal 2^-126.
            m_prev = tl.where(
                exp_u8 == 0, (mq_prev * 1.1754943508222875e-38) * 0.5, mq_prev * s_prev
            )
        else:
            s_prev = tl.load(ms_ptr + s_idx, mask=(r < rows_64) & (bc < n_blk_64), other=1.0).to(
                tl.float32
            )
            m_prev = mq_prev * s_prev
    m_new = beta * m_prev + one_m_beta * g_val
    abs_m = tl.where(mask, tl.abs(m_new), 0.0)
    amax = tl.max(abs_m, axis=0)
    is_zero = amax == 0.0
    if IS_E8M0:
        is_ftz_zero = amax <= (127.0 * 5.877471754111438e-39)
        raw_s = nv_div_rn(amax, 127.0, NV_NOFTZ_PTX)
        safe_s = tl.where(is_zero | is_ftz_zero, 1.0, raw_s)
        u_s = safe_s.to(tl.uint32, bitcast=True)
        exp_bits = (u_s >> 23) & 0xFF
        mant = u_s & 0x7FFFFF
        normal_e = exp_bits.to(tl.int32) + tl.where(mant != 0, 1, 0)
        sub_e = tl.where(u_s > 0x00400000, 1, 0)
        raw_e = tl.where(exp_bits == 0, sub_e, normal_e)
        raw_e = tl.minimum(tl.maximum(raw_e, 0), 254)
        exp_b = tl.where(is_ftz_zero, 0, raw_e)
        exp_i = tl.where(is_zero, 127, exp_b)
        s_safe = tl.where(
            is_zero | (exp_i == 0),
            1.0,
            (tl.minimum(tl.maximum(exp_i, 1), 254).to(tl.uint32) << 23).to(
                tl.float32, bitcast=True
            ),
        )
        tl.store(ms_ptr + s_idx, exp_i.to(tl.uint8), mask=(r < rows_64) & (bc < n_blk_64))
        # Avoid dividing by subnormal 2^-127 under FTZ: multiply by normal 2^127 (0x7f000000).
        raw_scaled = tl.where(exp_i == 0, m_new * 1.7014118346046923e38, nv_div_rn(m_new, s_safe, NV_NOFTZ_PTX))
    else:
        s_eff = tl.where(is_zero, 1.0, tl.maximum(nv_div_rn(amax, 127.0, NV_NOFTZ_PTX), 1e-30))
        tl.store(ms_ptr + s_idx, s_eff.to(tl.float32), mask=(r < rows_64) & (bc < n_blk_64))
        raw_scaled = nv_div_rn(m_new, s_eff, NV_NOFTZ_PTX)
    scaled = tl.minimum(tl.maximum(raw_scaled, -127.0), 127.0)
    # Cross-backend pure-Triton IEEE-754 ties-to-even rint (avoids absent tl.math.rint & CUDA-only libdevice.rint).
    f_val = nv_floor(scaled, NV_NOFTZ_PTX)
    diff = scaled - f_val
    is_odd = (f_val.to(tl.int32) & 1) != 0
    r_val = tl.where((diff > 0.5) | ((diff == 0.5) & is_odd), f_val + 1.0, f_val)
    q_new = tl.minimum(tl.maximum(r_val, -127.0), 127.0).to(tl.int8)
    tl.store(mq_ptr + base_idx, q_new, mask=mask)
    upd_in = (one_m_beta * g_val + beta * m_new) if NESTEROV else m_new
    tl.store(out_ptr + base_idx, upd_in.to(tl.bfloat16), mask=mask)
@_triton_jit
def _muon_bf16_sr_writeback_kernel(
    p_ptr,
    o_ptr,
    numel,
    decay,
    eff_lr,
    seed_u64,
    step_lo,
    step_hi,
    delta_idx_ptr=None,
    delta_val_ptr=None,
    delta_cursor_ptr=None,
    delta_ovf_ptr=None,
    delta_max_entries=0,
    delta_cnt_b_ptr=None,
    delta_e_base=120,
    w_sq_sum_ptr=None,
    w_sq_sum_slot=0,
    eff_lr_ptr=None,
    N_ROUNDS: tl.constexpr = 7,
    BLOCK: tl.constexpr = 256,
    EPILOGUE: tl.constexpr = 0,
    DELTA_MODE: tl.constexpr = 0,
    USE_CWD: tl.constexpr = False,
    HAS_W_SQ_SUM: tl.constexpr = False,
    DETERMINISTIC_NORM: tl.constexpr = False,
    HAS_EFF_LR_PTR: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < (tl.zeros((), dtype=tl.int64) + numel)
    # Single raw BF16 load kept in registers for zero-W_old HBM read delta emission.
    p_raw = tl.load(p_ptr + offs, mask=mask, other=0.0)
    p_f32 = p_raw.to(tl.float32)
    o_f32 = tl.load(o_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dec_f = tl.full((), decay, dtype=tl.float32)
    lr_f = tl.load(eff_lr_ptr + w_sq_sum_slot).to(tl.float32) if HAS_EFF_LR_PTR else tl.full((), eff_lr, dtype=tl.float32)
    # IEEE-754 SG-1: strict > 0.0 (no fast-math sign folding; +0.0/-0.0 do not decay).
    eff_decay = (
        tl.where((p_f32 * o_f32) > 0.0, dec_f, tl.full((), 1.0, dtype=tl.float32))
        if USE_CWD
        else dec_f
    )
    upd = tl.where(lr_f == 0.0, tl.zeros([BLOCK], dtype=tl.float32), lr_f * o_f32)
    w_ideal = p_f32 * eff_decay - upd
    c0_u32 = (offs & 0xFFFFFFFF).to(tl.uint32)
    c1_s = ((tile_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    seed_val = tl.full((), seed_u64, dtype=tl.int64).to(tl.uint64)
    c2_s = tl.full((), step_lo, dtype=tl.uint32)
    c3_s = tl.full((), step_hi, dtype=tl.uint32)
    ctr0, _c1, _c2, _c3 = _philox4x32_scalar_hi(
        seed_val,
        c0_u32,
        c1_s,
        c2_s,
        c3_s,
        N_ROUNDS=N_ROUNDS,
        VEC_LEN=BLOCK,
    )
    r16 = ctr0 & 0xFFFF
    w_bf16 = _fp32_to_bf16_sr_u16_triton(w_ideal, r16)
    tl.store(p_ptr + offs, w_bf16, mask=mask)
    if HAS_W_SQ_SUM:
        w_new_f32 = tl.where(mask, w_bf16.to(tl.float32), 0.0)
        blk_sq = tl.sum(w_new_f32 * w_new_f32, axis=0)
        if DETERMINISTIC_NORM:
            tl.store(w_sq_sum_ptr + pid, blk_sq)
        else:
            tl.atomic_add(w_sq_sum_ptr + w_sq_sum_slot, blk_sq)
    if EPILOGUE == 4:
        _w_old_bits = p_raw.to(tl.uint16, bitcast=True)
        _w_new_bits = w_bf16.to(tl.uint16, bitcast=True)
        _dm = ((_w_old_bits ^ _w_new_bits) != 0) & mask
        _di = _dm.to(tl.int32)
        _bc = tl.sum(_di, axis=0)
        if DELTA_MODE == 2:
            _eo = (_w_old_bits.to(tl.int32) >> 7) & 0xFF
            _bklrk = tl.zeros([BLOCK], dtype=tl.int32)
            for _k in tl.static_range(8):
                _bm = tl.minimum(tl.maximum(_eo - delta_e_base, 0), 7) == _k
                _ik = (_bm & mask).to(tl.int32)
                tl.store(delta_cnt_b_ptr + pid * 8 + _k, tl.sum(_ik, axis=0).to(tl.uint8))
                _bklrk = tl.where(_ik != 0, (_k << 8) | (tl.cumsum(_ik, axis=0) - 1), _bklrk)
        if _bc > 0:
            _bd = tl.atomic_add(delta_cursor_ptr, _bc)
            _max_e = tl.zeros((), dtype=tl.int64) + delta_max_entries
            if (_bd.to(tl.int64) >= 0) & (_bd.to(tl.int64) + _bc.to(tl.int64) <= _max_e):
                _lp = tl.maximum(tl.cumsum(_di, axis=0) - 1, 0)
                _out_off = _bd.to(tl.int64) + _lp.to(tl.int64)
                if DELTA_MODE == 2:
                    # ZDR1 absolute-on-escape payload (w_new_bits when |du| >= 16); use mode 3 for Z/65536Z invertible deltas.
                    _ou = _w_old_bits.to(tl.uint32)
                    _nu = _w_new_bits.to(tl.uint32)
                    _mo = tl.where((_ou & 0x8000) == 0, _ou ^ 0x8000, _ou ^ 0xFFFF).to(tl.int32)
                    _mn = tl.where((_nu & 0x8000) == 0, _nu ^ 0x8000, _nu ^ 0xFFFF).to(tl.int32)
                    _du = _mn - _mo
                    _esc = (tl.abs(_du) >= 16).to(tl.int64)
                    _idx = (pid << 11) | (_esc << 7) | _bklrk.to(tl.int64)
                    _emit = tl.where(_esc != 0, _w_new_bits, (_du + 16).to(tl.uint16))
                    tl.store(delta_idx_ptr + _out_off, _idx, mask=_dm)
                elif DELTA_MODE == 3:
                    # Abelian Z/65536Z invertible signed ULP delta matching zdr2_abelian_codec.py.
                    _ou = _w_old_bits.to(tl.uint32)
                    _nu = _w_new_bits.to(tl.uint32)
                    _mo = tl.where((_ou & 0x8000) == 0, _ou ^ 0x8000, _ou ^ 0xFFFF).to(tl.int32)
                    _mn = tl.where((_nu & 0x8000) == 0, _nu ^ 0x8000, _nu ^ 0xFFFF).to(tl.int32)
                    _emit = ((_mn - _mo) & 0xFFFF).to(tl.uint16)
                    tl.store(delta_idx_ptr + _out_off, offs.to(tl.int32), mask=_dm)
                elif DELTA_MODE == 1:
                    _emit = _w_old_bits ^ _w_new_bits
                    tl.store(delta_idx_ptr + _out_off, offs.to(tl.int32), mask=_dm)
                else:
                    _emit = _w_new_bits
                    tl.store(delta_idx_ptr + _out_off, offs.to(tl.int32), mask=_dm)
                tl.store(delta_val_ptr + _out_off, _emit.to(tl.uint16), mask=_dm)
            else:
                tl.atomic_or(delta_ovf_ptr, 1)
def _validate_prepare_tensors(g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor, out_bf16: torch.Tensor, scale_dtype: str, block_size: int) -> tuple[int, int, int]:
    _validate_scale_dtype(scale_dtype)
    if g.ndim != 2 or m_q.ndim != 2 or m_scale.ndim != 2 or out_bf16.ndim != 2:
        raise ValueError("muon_int8_prepare expects 2D tensors (g, m_q, m_scale, out_bf16).")
    rows, cols = g.shape
    n_blk = (cols + block_size - 1) // block_size
    if m_q.shape != (rows, cols) or out_bf16.shape != (rows, cols) or m_scale.shape != (rows, n_blk):
        raise ValueError(f"muon_int8_prepare shape mismatch: g={tuple(g.shape)} m_q={tuple(m_q.shape)} m_scale={tuple(m_scale.shape)} out_bf16={tuple(out_bf16.shape)}")
    return rows, cols, n_blk
def _muon_prepare_triton_op_impl(
    g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor, out_bf16: torch.Tensor,
    beta: float, nesterov: bool, is_first: bool, is_e8m0: bool,
) -> None:
    launch_prepare_triton_kernel(
        _muon_int8_momentum_prepare_kernel, g, m_q, m_scale, out_bf16,
        beta, nesterov, is_first, is_e8m0, MUON_INT8_BLOCK_SIZE,
        nv_noftz_ptx=needs_nv_noftz_ptx(g.device),
    )


def _muon_wb_triton_op_impl(
    p: torch.Tensor, ortho: torch.Tensor, eff_decay: float, eff_lr: float,
    base_seed: int, step_lo: int, step_hi: int, philox_rounds: int, use_cwd: bool,
) -> None:
    launch_wb_triton_kernel(
        _muon_bf16_sr_writeback_kernel, p, ortho, eff_decay, eff_lr,
        base_seed, step_lo, step_hi, philox_rounds, use_cwd,
    )


_MUON_OP_MODE: str = _register_triton_or_custom_op([
    ("zipsr_adamw::muon_int8_prepare", _muon_prepare_triton_op_impl, ("m_q", "m_scale", "out_bf16"), lambda g, m_q, m_scale, out_bf16, beta, nesterov, is_first, is_e8m0: None),
    ("zipsr_adamw::muon_bf16_sr_writeback", _muon_wb_triton_op_impl, ("p",), lambda p, ortho, eff_decay, eff_lr, base_seed, step_lo, step_hi, philox_rounds, use_cwd: None),
])


def launch_muon_int8_prepare(g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor, out_bf16: torch.Tensor, *, beta: float, nesterov: bool = True, is_first: bool = False, scale_dtype: str = "fp32", use_triton: bool = True) -> torch.Tensor:
    """Launch fused Triton INT8 Muon momentum prepare on GPU, or exact CPU reference fallback."""
    rows, cols, _n_blk = _validate_prepare_tensors(g, m_q, m_scale, out_bf16, scale_dtype, MUON_INT8_BLOCK_SIZE)
    if not (m_q.device == g.device and m_scale.device == g.device and out_bf16.device == g.device):
        raise ValueError("muon_int8_prepare requires all tensors on the same device.")
    exp_ms_dt = torch.uint8 if scale_dtype == "e8m0" else torch.float32
    if m_q.dtype != torch.int8:
        raise TypeError(f"muon_int8_prepare requires m_q dtype int8, got {m_q.dtype}.")
    if m_scale.dtype != exp_ms_dt:
        raise TypeError(f"muon_int8_prepare requires m_scale dtype {exp_ms_dt} for scale_dtype={scale_dtype!r}, got {m_scale.dtype}.")
    if out_bf16.dtype != torch.bfloat16:
        raise TypeError(f"muon_int8_prepare requires out_bf16 dtype bfloat16, got {out_bf16.dtype}.")
    if rows == 0 or cols == 0:
        return out_bf16
    if use_triton and TRITON_ZIPSR_AVAILABLE and g.device.type in ("cuda", "xpu") and all(t.is_contiguous() for t in (g, m_q, m_scale, out_bf16)):
        if _MUON_OP_MODE in ("triton_op", "custom_op") and hasattr(torch.ops.zipsr_adamw, "muon_int8_prepare"):
            torch.ops.zipsr_adamw.muon_int8_prepare(
                g, m_q, m_scale, out_bf16, float(beta), bool(nesterov), bool(is_first), scale_dtype == "e8m0"
            )
        else:
            _muon_prepare_triton_op_impl(g, m_q, m_scale, out_bf16, float(beta), bool(nesterov), bool(is_first), scale_dtype == "e8m0")
        return out_bf16
    if _MUON_PREPARE_REF_FN is None:
        raise RuntimeError("Muon CPU ref not registered; import zipsr_adamw.integrations.muon first.")
    return _MUON_PREPARE_REF_FN(g, m_q, m_scale, out_bf16, beta=beta, nesterov=nesterov, is_first=is_first, scale_dtype=scale_dtype)
def _launch_muon_wb_triton(
    p: torch.Tensor, ortho: torch.Tensor, eff_decay: float, eff_lr: float,
    base_seed: int, step_counter: int | torch.Tensor, philox_rounds: int,
    ep: int, dm: int, delta_buffers: DeltaBuffers | None, use_cwd: bool,
    w_sq_sum_buf: torch.Tensor | None, w_sq_sum_slot: int,
    eff_lr_buf: torch.Tensor | None, deterministic_norm: bool | None,
    w_sq_scratch: torch.Tensor | None,
) -> torch.Tensor:
    numel = p.numel()
    if numel == 0:
        return p
    block = MUON_INT8_BLOCK_SIZE if (ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP) else 256
    n_blocks = triton.cdiv(numel, block)
    st_u64 = int(step_counter) & 0xFFFFFFFFFFFFFFFF
    if ep == 0 and w_sq_sum_buf is None and eff_lr_buf is None and not isinstance(step_counter, torch.Tensor):
        if _MUON_OP_MODE in ("triton_op", "custom_op") and hasattr(torch.ops.zipsr_adamw, "muon_bf16_sr_writeback"):
            torch.ops.zipsr_adamw.muon_bf16_sr_writeback(
                p, ortho, float(eff_decay), float(eff_lr), to_signed_i64(int(base_seed)),
                st_u64 & 0xFFFFFFFF, (st_u64 >> 32) & 0xFFFFFFFF, int(philox_rounds), bool(use_cwd),
            )
            return p
    has_wsq, det_norm, scratch, wsq_ptr = _resolve_w_sq_target(n_blocks, p.device, w_sq_sum_buf, deterministic_norm, w_sq_scratch)
    _muon_bf16_sr_writeback_kernel[(n_blocks,)](
        p, ortho, numel, eff_decay, float(eff_lr), to_signed_i64(int(base_seed)),
        st_u64 & 0xFFFFFFFF, (st_u64 >> 32) & 0xFFFFFFFF, **_build_wb_delta_kwargs(ep, delta_buffers),
        w_sq_sum_ptr=wsq_ptr, w_sq_sum_slot=int(w_sq_sum_slot), eff_lr_ptr=eff_lr_buf,
        N_ROUNDS=int(philox_rounds), BLOCK=block, EPILOGUE=ep, DELTA_MODE=dm,
        USE_CWD=bool(use_cwd), HAS_W_SQ_SUM=has_wsq, DETERMINISTIC_NORM=det_norm,
        HAS_EFF_LR_PTR=(eff_lr_buf is not None),
        **triton_launch_kwargs(p.device, kernel_fn=_muon_bf16_sr_writeback_kernel),
    )  # fmt: skip
    if det_norm and scratch is not None and w_sq_sum_buf is not None:
        w_sq_sum_buf[int(w_sq_sum_slot)] = scratch.sum(dtype=torch.float32)
    return p


def launch_muon_bf16_sr_writeback(
    p: torch.Tensor,
    ortho: torch.Tensor,
    *,
    lr: float,
    eff_lr: float,
    weight_decay: float,
    base_seed: int,
    step_counter: int | torch.Tensor,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_triton: bool = True,
    epilogue: int = 0,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    delta_buffers: DeltaBuffers | None = None,
    use_cwd: bool = False,
    decay_override: float | None = None,
    w_sq_sum_buf: torch.Tensor | None = None,
    w_sq_sum_slot: int = 0,
    eff_lr_buf: torch.Tensor | None = None,
    deterministic_norm: bool | None = None,
    w_sq_scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused Triton Philox-7 BF16 SR writeback on GPU, or registered CPU fallback."""
    ep, dm = _validate_muon_epilogue(epilogue, delta_mode, delta_buffers, p, ortho)
    eff_decay = (1.0 - float(lr) * float(weight_decay)) if decay_override is None else float(decay_override)  # fmt: skip
    if eff_lr_buf is None and float(eff_lr) == 0.0 and eff_decay == 1.0 and not (ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP):  # fmt: skip
        return p
    if use_triton and TRITON_ZIPSR_AVAILABLE and p.device.type in ("cuda", "xpu") and p.dtype == torch.bfloat16 and p.is_contiguous() and ortho.is_contiguous():  # fmt: skip
        return _launch_muon_wb_triton(
            p, ortho, eff_decay, eff_lr, base_seed, step_counter, philox_rounds,
            ep, dm, delta_buffers, use_cwd, w_sq_sum_buf, w_sq_sum_slot,
            eff_lr_buf, deterministic_norm, w_sq_scratch,
        )
    if _MUON_WRITEBACK_REF_FN is None:
        raise RuntimeError("Muon CPU ref not registered; import zipsr_adamw.integrations.muon first.")  # fmt: skip
    return _MUON_WRITEBACK_REF_FN(
        p, ortho, lr=lr, eff_lr=eff_lr, weight_decay=weight_decay, base_seed=base_seed,
        step_counter=step_counter, philox_rounds=philox_rounds, epilogue=ep, delta_mode=dm,
        delta_buffers=delta_buffers, use_cwd=bool(use_cwd), decay_override=decay_override,
        w_sq_sum_buf=w_sq_sum_buf, w_sq_sum_slot=int(w_sq_sum_slot), eff_lr_buf=eff_lr_buf,
    )  # fmt: skip
def _dequant_muon_prev(m_q: torch.Tensor, m_scale: torch.Tensor, dev: torch.device, rows: int, cols: int, n_blk: int, bs: int, pad: int, scale_dtype: str) -> torch.Tensor:
    s_prev = decode_e8m0_to_f32(m_scale).to(device=dev) if scale_dtype == "e8m0" else m_scale.to(device=dev, dtype=torch.float32)
    mq_f = m_q.to(dtype=torch.float32)
    mq_p = torch.nn.functional.pad(mq_f, (0, pad)) if pad else mq_f
    return (mq_p.view(rows, n_blk, bs) * s_prev.view(rows, n_blk, 1)).reshape(rows, n_blk * bs)[:, :cols]
def _store_muon_int8_blocks(m_new: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor, n_blk: int, bs: int, pad: int, scale_dtype: str) -> None:
    rows, cols = m_new.shape
    if pad:
        mask_r = torch.arange(n_blk * bs, device=m_new.device) < cols
        m_blk = (torch.nn.functional.pad(m_new, (0, pad)) * mask_r.view(1, -1)).view(rows, n_blk, bs)
    else:
        m_blk = m_new.view(rows, n_blk, bs)
    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0
    if scale_dtype == "e8m0":
        e8_u8, s_eff = encode_f32_to_e8m0(torch.where(is_zero, torch.ones_like(amax), amax / 127.0))
        m_scale.copy_(torch.where(is_zero, torch.full_like(e8_u8, 127), e8_u8).to(device=m_scale.device, dtype=m_scale.dtype))
        s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
    else:
        s_eff = torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30))
        m_scale.copy_(s_eff.to(device=m_scale.device, dtype=m_scale.dtype))
    q_blk = torch.clamp(torch.round(torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)), -127.0, 127.0).to(torch.int8)
    m_q.copy_(q_blk.reshape(rows, n_blk * bs)[:, :cols].to(device=m_q.device))
def _muon_int8_prepare_ref(g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor, out_bf16: torch.Tensor, *, beta: float, nesterov: bool = True, is_first: bool = False, scale_dtype: str = "fp32", block_size: int = MUON_INT8_BLOCK_SIZE) -> torch.Tensor:
    """Pure-PyTorch bit-exact reference for row-wise block-128 INT8 RTN Muon momentum prepare."""
    rows, cols, n_blk = _validate_prepare_tensors(g, m_q, m_scale, out_bf16, scale_dtype, block_size)
    g_f32, b, pad = g.detach().to(torch.float32), float(beta), n_blk * block_size - cols
    m_prev = torch.zeros((rows, cols), dtype=torch.float32, device=g.device) if is_first else _dequant_muon_prev(m_q, m_scale, g.device, rows, cols, n_blk, block_size, pad, scale_dtype)
    m_new = b * m_prev + (1.0 - b) * g_f32
    _store_muon_int8_blocks(m_new, m_q, m_scale, n_blk, block_size, pad, scale_dtype)
    out_bf16.copy_(((1.0 - b) * g_f32 + b * m_new if nesterov else m_new).to(device=out_bf16.device, dtype=torch.bfloat16))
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
def _pack_mono_trit_block(blk_id: int, o_blk: list[int], n_blk: list[int], e_base: int, idx_out: list[int], val_out: list[int]) -> list[int]:
    counts = [0] * 8
    for ov, nv in zip(o_blk, n_blk, strict=True):
        bk = min(max(((ov >> 7) & 0xFF) - e_base, 0), 7)
        rank = counts[bk]
        counts[bk] = rank + 1
        if ov == nv:
            continue
        du = ((nv ^ 0x8000) if (nv & 0x8000) == 0 else (nv ^ 0xFFFF)) - ((ov ^ 0x8000) if (ov & 0x8000) == 0 else (ov ^ 0xFFFF))
        esc = 1 if abs(du) >= 16 else 0
        idx_out.append((blk_id << 11) | (esc << 7) | (bk << 8) | rank)
        val_out.append(nv if esc else ((du + 16) & 0xFFFF))
    return counts
def _emit_mono_trit_ref(old_i32: torch.Tensor, new_i32: torch.Tensor, db: DeltaBuffers, block_size: int) -> None:
    assert db.cnt_b_u8 is not None
    old_l, new_l, n_el = old_i32.tolist(), new_i32.tolist(), int(old_i32.numel())
    idx_l: list[int] = []
    val_l: list[int] = []
    for blk_id in range((n_el + block_size - 1) // block_size):
        s, e = blk_id * block_size, min((blk_id + 1) * block_size, n_el)
        cnts = _pack_mono_trit_block(blk_id, old_l[s:e], new_l[s:e], int(db.e_base), idx_l, val_l)
        db.cnt_b_u8[blk_id * 8 : blk_id * 8 + 8] = torch.tensor(cnts, dtype=torch.uint8, device=db.cnt_b_u8.device)
    base = _reserve_delta_range(db, len(idx_l))
    if base is not None:
        dev = db.idx_i32.device
        db.idx_i32[base : base + len(idx_l)].copy_(torch.tensor(idx_l, dtype=torch.int64, device=dev))
        db.val_u16[base : base + len(val_l)].copy_(torch.tensor(val_l, dtype=torch.uint16, device=dev))
def _emit_muon_delta_ref(old_u16: torch.Tensor, new_u16: torch.Tensor, delta_buffers: DeltaBuffers, *, delta_mode: int, block_size: int = MUON_INT8_BLOCK_SIZE) -> None:
    """Bit-exact CPU reference for in-register Muon `EPILOGUE=4` delta modes 0/1/2/3."""
    if int(old_u16.numel()) == 0:
        return
    old_i32, new_i32 = old_u16.to(torch.int32), new_u16.to(torch.int32)
    if delta_mode == DELTA_MODE_MONO_TRIT_1ULP:
        _emit_mono_trit_ref(old_i32, new_i32, delta_buffers, block_size)
        return
    dirty_idx = torch.nonzero(old_i32 != new_i32, as_tuple=False).flatten().to(torch.int32)
    base = _reserve_delta_range(delta_buffers, int(dirty_idx.numel()))
    if base is None:
        return
    d_l = dirty_idx.to(torch.int64)
    o_sel, n_sel = old_i32.index_select(0, d_l), new_i32.index_select(0, d_l)
    if delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
        emit_u16 = ((bf16_to_mono_u16(n_sel.to(torch.uint16)) - bf16_to_mono_u16(o_sel.to(torch.uint16))) & 0xFFFF).to(torch.uint16)
    else:
        emit_u16 = (o_sel ^ n_sel).to(torch.uint16) if delta_mode == DELTA_MODE_XOR_U16 else n_sel.to(torch.uint16)
    end = base + int(dirty_idx.numel())
    delta_buffers.idx_i32[base:end].copy_(dirty_idx.to(delta_buffers.idx_i32.device))
    delta_buffers.val_u16[base:end].copy_(emit_u16.to(delta_buffers.val_u16.device))
def _apply_bf16_sr_writeback(p: torch.Tensor, w_ideal: torch.Tensor, old_u16: torch.Tensor | None, base_seed: int, step_counter: int | torch.Tensor, philox_rounds: int, ep: int, dm: int, db: DeltaBuffers | None, block_size: int) -> None:
    offsets = torch.arange(p.numel(), dtype=(torch.int32 if is_xla_device(p.device) else torch.int64), device=p.device)
    sc_arg = step_counter if isinstance(step_counter, torch.Tensor) else int(step_counter)
    ctr0 = philox4x32(int(base_seed), offsets, step_counter=sc_arg, n_rounds=int(philox_rounds))[0]
    w_out = fp32_to_bf16_sr_u16(w_ideal.reshape(-1), ctr0 & 0xFFFF).view(p.shape)
    p.copy_(w_out)
    if ep == 4 and old_u16 is not None:
        assert db is not None
        _emit_muon_delta_ref(old_u16, w_out.detach().reshape(-1).view(torch.uint16), db, delta_mode=dm, block_size=block_size)
def _muon_bf16_sr_writeback_ref(p: torch.Tensor, ortho: torch.Tensor, *, lr: float, eff_lr: float, weight_decay: float, base_seed: int, step_counter: int | torch.Tensor, philox_rounds: int = DEFAULT_PHILOX_ROUNDS, epilogue: int = 0, delta_mode: int = DELTA_MODE_OVERWRITE_U16, delta_buffers: DeltaBuffers | None = None, block_size: int = MUON_INT8_BLOCK_SIZE, use_cwd: bool = False, decay_override: float | None = None, w_sq_sum_buf: torch.Tensor | None = None, w_sq_sum_slot: int = 0, eff_lr_buf: torch.Tensor | None = None) -> torch.Tensor:
    """Pure-PyTorch reference for decoupled WD / SG-1 CWD + Philox-4x32-7 BF16 SR writeback."""
    ep, dm = _validate_muon_epilogue(epilogue, delta_mode, delta_buffers, p, ortho, block_size=block_size)
    old_u16 = p.detach().reshape(-1).view(torch.uint16).clone() if (ep == 4 and p.dtype == torch.bfloat16) else None
    raw_dec = (1.0 - float(lr) * float(weight_decay)) if decay_override is None else float(decay_override)
    if eff_lr_buf is None and float(eff_lr) == 0.0 and raw_dec == 1.0:
        if ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP and old_u16 is not None:
            assert delta_buffers is not None
            _emit_muon_delta_ref(old_u16, old_u16, delta_buffers, delta_mode=dm, block_size=block_size)
        return p
    p_f32, o_f32 = p.detach().to(torch.float32), ortho.detach().to(device=p.device, dtype=torch.float32)
    dec_t = torch.tensor(raw_dec, dtype=torch.float32, device=p.device)
    if use_cwd:
        dec_t = torch.where((p_f32 * o_f32) > 0.0, dec_t, torch.ones_like(p_f32))
    if eff_lr_buf is not None:
        lr_t = eff_lr_buf[int(w_sq_sum_slot)].to(device=p.device, dtype=torch.float32)
        w_ideal = p_f32 * dec_t - torch.where(lr_t == 0.0, torch.zeros_like(o_f32), lr_t * o_f32)
    else:
        w_ideal = p_f32 * dec_t - (torch.zeros_like(o_f32) if float(eff_lr) == 0.0 else float(eff_lr) * o_f32)
    if p.dtype == torch.bfloat16:
        _apply_bf16_sr_writeback(p, w_ideal, old_u16, base_seed, step_counter, philox_rounds, ep, dm, delta_buffers, block_size)
    else:
        p.copy_(w_ideal.to(dtype=p.dtype))
    if w_sq_sum_buf is not None:
        w_sq_sum_buf[int(w_sq_sum_slot)] = p.detach().to(torch.float32).square().sum()
    return p
register_muon_cpu_refs(_muon_int8_prepare_ref, _muon_bf16_sr_writeback_ref)
