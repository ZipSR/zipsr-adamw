# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Triton GPU kernels for in-place dirty-block BF16 -> MXFP8 / NVFP4 requantization.
Implements exact CUTLASS / FlashInfer / SGLang 128x4 5D-Swizzle physical byte offsets
and DeepGEMM MN-major packed uint32 single-byte patching directly on GPU buffers
without reallocating underlying tensor storage (preserving CUDA Graph data_ptr).
"""
from __future__ import annotations
import importlib
from typing import Any
import torch
from ..kernels.backend import cuda_noftz_launch_kw, needs_nv_noftz_ptx
from ..kernels.nv_noftz_math import nv_div_rn
triton: Any
tl: Any
try:
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _TRITON_AVAILABLE = False
LAYOUT_ROW_MAJOR = 0
LAYOUT_FLASHINFER_5D = 1
LAYOUT_DEEPGEMM_MN_U32 = 2
def _triton_xpu_probe_ok() -> bool:
    return bool(_TRITON_AVAILABLE and hasattr(torch, "xpu") and torch.xpu.is_available())
def _check_scale_buf_capacity(buf: torch.Tensor, min_bytes: int, *, require_contig: bool) -> None:
    if require_contig and not buf.is_contiguous():
        raise ValueError("target_scale_buf must be contiguous for this MXFP8/NVFP4 layout")
    avail = int(buf.untyped_storage().nbytes()) - int(buf.storage_offset()) * int(
        buf.element_size()
    )
    if avail < min_bytes:
        raise ValueError(f"target_scale_buf capacity {avail} B < required {min_bytes} B")
def triton_dirty_requant_available(device: torch.device | str | None = None) -> bool:
    """Return True when Triton is importable and CUDA/ROCm or XPU is active."""
    if not _TRITON_AVAILABLE:
        return False
    has_xpu = _triton_xpu_probe_ok()
    if device is None:
        return bool(torch.cuda.is_available() or has_xpu)
    dev_t = torch.device(device).type
    if dev_t == "cuda":
        return bool(torch.cuda.is_available())
    return has_xpu if dev_t == "xpu" else False
def resolve_fp8_requant_cap(
    device: torch.device | str,
    target_dtype: torch.dtype | None,
    fmt: str,
) -> tuple[bool, str, float, bool]:
    """Fail-closed FP8/NVFP4 Triton capability resolver (`(ok, tl_type, fp8_max, is_fnuz)`)."""
    if fmt not in ("mxfp8", "nvfp4"):
        return (False, "", 0.0, False)
    dev = torch.device(device)
    fn_dt = getattr(torch, "float8_e4m3fn", None)
    fnuz_dt = getattr(torch, "float8_e4m3fnuz", None)
    if dev.type == "xpu":
        ok_dt = (fmt == "nvfp4") or (target_dtype is None or target_dtype == fn_dt)
        return (ok_dt, "float8e4nv", 448.0, False) if ok_dt else (False, "", 0.0, False)
    if dev.type != "cuda":
        return (False, "", 0.0, False)
    if getattr(torch.version, "hip", None) is not None:
        try:
            arch = (
                str(getattr(torch.cuda.get_device_properties(dev), "gcnArchName", "") or "")
                .lower()
                .split(":")[0]
            )
        except Exception:
            return (False, "", 0.0, False)
        if arch.startswith("gfx95"):
            ok_dt = (fmt == "nvfp4") or (
                fmt == "mxfp8" and (target_dtype is None or target_dtype == fn_dt)
            )
            return (ok_dt, "float8e4nv", 448.0, False) if ok_dt else (False, "", 0.0, False)
        if arch.startswith("gfx94"):
            if fmt == "mxfp8" and fnuz_dt is not None and target_dtype == fnuz_dt:
                return (True, "float8e4b8", 240.0, True)
            return (False, "", 0.0, False)
        return (False, "", 0.0, False)
    try:
        cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev)[:2])
    except Exception:
        return (False, "", 0.0, False)
    if cap < (8, 9):
        return (False, "", 0.0, False)
    ok_dt = (fmt == "nvfp4") or (fmt == "mxfp8" and (target_dtype is None or target_dtype == fn_dt))
    return (ok_dt, "float8e4nv", 448.0, False) if ok_dt else (False, "", 0.0, False)
if _TRITON_AVAILABLE:
    @triton.jit
    def _swizzle_128x4_phys_offset(b_id, r_id, k_id, nrb, ncb):
        rb = r_id // 128
        rem_r = r_id % 128
        quad_r = rem_r // 32
        sub_r = r_id % 32
        kb = k_id // 4
        sub_k = k_id % 4
        tile_id = rb * ncb + kb
        in_tile = sub_r * 16 + quad_r * 4 + sub_k
        return b_id * (nrb * ncb * 512) + tile_id * 512 + in_tile
    @triton.jit
    def _dirty_requant_mxfp8_kernel(
        w_ptr,
        dirty_ids_ptr,
        q_ptr,
        s_u8_ptr,
        n_dirty,
        m_rows,
        k_s,
        nrb,
        ncb,
        b_stride_s,
        kq_stride_s,
        LAYOUT_ID: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FP8_IS_FNUZ: tl.constexpr = False,
        BLOCKS_PER_CTA: tl.constexpr = 8,
        NV_NOFTZ_PTX: tl.constexpr = False,
    ):
        n_dirty = tl.zeros((), dtype=tl.int64) + n_dirty
        m_rows = tl.zeros((), dtype=tl.int64) + m_rows
        k_s = tl.zeros((), dtype=tl.int64) + k_s
        nrb = tl.zeros((), dtype=tl.int64) + nrb
        ncb = tl.zeros((), dtype=tl.int64) + ncb
        b_stride_s = tl.zeros((), dtype=tl.int64) + b_stride_s
        kq_stride_s = tl.zeros((), dtype=tl.int64) + kq_stride_s
        row_idx = tl.program_id(0).to(tl.int64) * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA).to(tl.int64)
        id_mask = row_idx < n_dirty
        blk_id = tl.load(dirty_ids_ptr + row_idx, mask=id_mask, other=0).to(tl.int64)
        k_id = blk_id % k_s
        row_all = blk_id // k_s
        r_id = row_all % m_rows
        b_id = row_all // m_rows
        offs = tl.arange(0, BLOCK_K).to(tl.int64)
        elem_base = blk_id[:, None] * BLOCK_K + offs[None, :]
        vals = tl.load(w_ptr + elem_base, mask=id_mask[:, None], other=0.0).to(tl.float32)
        fp8_max: tl.constexpr = 240.0 if FP8_IS_FNUZ else 448.0
        amax = tl.max(tl.abs(vals), axis=1)
        is_zero = amax == 0.0
        raw_s = nv_div_rn(amax, fp8_max, NV_NOFTZ_PTX)
        is_sub = raw_s <= 5.877471754111438e-39
        s_norm = tl.maximum(raw_s, 1.1754943508222875e-38)
        bits = s_norm.to(tl.int32, bitcast=True)
        exp_i = tl.minimum(tl.maximum((bits + 0x7FFFFF) >> 23, 0), 254)
        exp_i = tl.where(is_zero | is_sub, 0, exp_i)
        norm_safe = tl.minimum(tl.maximum(exp_i, 1), 253)
        inv_norm = ((254 - norm_safe) << 23).to(tl.int32).to(tl.float32, bitcast=True)
        inv_s = tl.where(exp_i == 254, 5.877471754111438e-39, inv_norm)
        inv_s = tl.where(is_sub & (~is_zero), 1.7014118346046923e38, inv_s)
        inv_s = tl.where(is_zero, 0.0, inv_s)
        q_f32 = tl.minimum(tl.maximum(vals * inv_s[:, None], -fp8_max), fp8_max)
        if FP8_IS_FNUZ:
            tl.store(q_ptr + elem_base, q_f32.to(tl.float8e4b8), mask=id_mask[:, None])
        else:
            tl.store(q_ptr + elem_base, q_f32.to(tl.float8e4nv), mask=id_mask[:, None])
        if LAYOUT_ID == 0:
            s_off = blk_id
        elif LAYOUT_ID == 1:
            s_off = _swizzle_128x4_phys_offset(b_id, r_id, k_id, nrb, ncb)
        else:
            k_quad = k_id // 4
            sub_k = k_id % 4
            word_off = b_id * b_stride_s + k_quad * kq_stride_s + r_id
            s_off = word_off * 4 + sub_k
        exp_u8 = exp_i.to(tl.uint8)
        old_u8 = tl.load(s_u8_ptr + s_off, mask=id_mask, other=0)
        tl.store(s_u8_ptr + s_off, exp_u8, mask=id_mask & (exp_u8 != old_u8))
    @triton.jit
    def _quant_e2m1_codes(x):
        x_f32 = x.to(tl.float32)
        sign = tl.where(x_f32.to(tl.int32, bitcast=True) < 0, 8, 0)
        ax = tl.minimum(tl.abs(x_f32), 6.0)
        mag = tl.where(ax > 0.25, 1, 0)
        mag = tl.where(ax >= 0.75, 2, mag)
        mag = tl.where(ax > 1.25, 3, mag)
        mag = tl.where(ax >= 1.75, 4, mag)
        mag = tl.where(ax > 2.5, 5, mag)
        mag = tl.where(ax >= 3.5, 6, mag)
        mag = tl.where(ax > 5.0, 7, mag)
        return (sign | mag).to(tl.uint8)
    @triton.jit
    def _dirty_requant_nvfp4_kernel(
        w_ptr,
        dirty_ids_ptr,
        q_u8_ptr,
        s_u8_ptr,
        weight_scale_2,
        n_dirty,
        m_rows,
        k_s,
        nrb,
        ncb,
        LAYOUT_ID: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr = 16,
        NV_NOFTZ_PTX: tl.constexpr = False,
    ):
        n_dirty = tl.zeros((), dtype=tl.int64) + n_dirty
        m_rows = tl.zeros((), dtype=tl.int64) + m_rows
        k_s = tl.zeros((), dtype=tl.int64) + k_s
        nrb = tl.zeros((), dtype=tl.int64) + nrb
        ncb = tl.zeros((), dtype=tl.int64) + ncb
        row_idx = tl.program_id(0).to(tl.int64) * BLOCKS_PER_CTA + tl.arange(0, BLOCKS_PER_CTA).to(tl.int64)
        id_mask = row_idx < n_dirty
        blk_id = tl.load(dirty_ids_ptr + row_idx, mask=id_mask, other=0).to(tl.int64)
        k_id = blk_id % k_s
        row_all = blk_id // k_s
        r_id = row_all % m_rows
        b_id = row_all // m_rows
        p_offs = tl.arange(0, BLOCK_PAIRS).to(tl.int64)
        base_16 = blk_id[:, None] * 16 + p_offs[None, :] * 2
        lo_vals = tl.load(w_ptr + base_16, mask=id_mask[:, None], other=0.0).to(tl.float32)
        hi_vals = tl.load(w_ptr + base_16 + 1, mask=id_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(lo_vals), axis=1), tl.max(tl.abs(hi_vals), axis=1))
        s_blk_f32 = tl.minimum(tl.maximum(nv_div_rn(nv_div_rn(amax, 6.0, NV_NOFTZ_PTX), weight_scale_2, NV_NOFTZ_PTX), 0.0), 448.0)
        s_blk_fp8 = s_blk_f32.to(tl.float8e4nv)
        denom = s_blk_fp8.to(tl.float32) * weight_scale_2
        inv_denom = tl.where(denom > 0.0, nv_div_rn(1.0, tl.maximum(denom, 1e-30), NV_NOFTZ_PTX), 0.0)
        c_lo = _quant_e2m1_codes(lo_vals * inv_denom[:, None])
        c_hi = _quant_e2m1_codes(hi_vals * inv_denom[:, None])
        packed = (c_lo | (c_hi << 4)).to(tl.uint8)
        tl.store(
            q_u8_ptr + blk_id[:, None] * BLOCK_PAIRS + p_offs[None, :],
            packed,
            mask=id_mask[:, None],
        )
        s_off = blk_id if LAYOUT_ID == 0 else _swizzle_128x4_phys_offset(b_id, r_id, k_id, nrb, ncb)
        new_s_u8 = s_blk_fp8.to(tl.uint8, bitcast=True)
        old_s_u8 = tl.load(s_u8_ptr + s_off, mask=id_mask, other=0)
        tl.store(s_u8_ptr + s_off, new_s_u8, mask=id_mask & (new_s_u8 != old_s_u8))
def _byte_storage_view(buf: torch.Tensor) -> torch.Tensor:
    untyped = buf.untyped_storage()
    off_bytes = int(buf.storage_offset()) * int(buf.element_size())
    nbytes = int(untyped.nbytes()) - off_bytes
    return torch.empty((), dtype=torch.uint8, device=buf.device).set_(
        untyped, off_bytes, (nbytes,), (1,)
    )
def _mxfp8_layout_strides(
    buf: torch.Tensor, layout_id: int, m_rows: int, k_s: int
) -> tuple[int, int, int]:
    if layout_id == LAYOUT_DEEPGEMM_MN_U32:
        t3 = buf.unsqueeze(0) if buf.ndim == 2 else buf
        return 0, (int(t3.stride(0)) if buf.ndim == 3 else 0), int(t3.stride(2))
    if layout_id == LAYOUT_ROW_MAJOR:
        return m_rows * k_s, 0, 0
    return ((m_rows + 127) // 128) * ((k_s + 3) // 4) * 512, 0, 0
def launch_dirty_requant_mxfp8_triton(
    w_bf16: torch.Tensor,
    dirty_block_ids: torch.Tensor,
    target_q_fp8: torch.Tensor,
    target_scale_buf: torch.Tensor,
    *,
    layout_id: int,
    m_rows: int,
    k_s: int,
    blocks_per_cta: int = 8,
) -> None:
    """Launch in-place MXFP8 dirty-block Triton kernel preserving all buffer data_ptr()s."""
    if not triton_dirty_requant_available(w_bf16.device):
        raise RuntimeError("Triton GPU backend is unavailable for dirty MXFP8 requantization")
    cap = resolve_fp8_requant_cap(w_bf16.device, target_q_fp8.dtype, "mxfp8")
    if not cap[0]:
        raise RuntimeError(
            f"Dirty MXFP8 Triton kernel rejected for device={w_bf16.device}, dtype={target_q_fp8.dtype}"
        )
    if blocks_per_cta not in (1, 8, 16):
        raise ValueError(f"blocks_per_cta must be 1, 8, or 16, got {blocks_per_cta}")
    n_dirty = int(dirty_block_ids.numel())
    if n_dirty == 0:
        return
    min_b, b_stride, kq_stride = _mxfp8_layout_strides(target_scale_buf, layout_id, m_rows, k_s)
    _check_scale_buf_capacity(
        target_scale_buf, min_b, require_contig=(layout_id != LAYOUT_DEEPGEMM_MN_U32)
    )
    _dirty_requant_mxfp8_kernel[(triton.cdiv(n_dirty, blocks_per_cta),)](
        w_bf16.contiguous().view(-1),
        dirty_block_ids.contiguous(),
        target_q_fp8.view(-1),
        _byte_storage_view(target_scale_buf),
        n_dirty,
        m_rows,
        k_s,
        (m_rows + 127) // 128,
        (k_s + 3) // 4,
        b_stride,
        kq_stride,
        LAYOUT_ID=layout_id,
        BLOCK_K=32,
        FP8_IS_FNUZ=cap[3],
        BLOCKS_PER_CTA=blocks_per_cta,
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(w_bf16.device),
        num_warps=1 if blocks_per_cta == 1 else (2 if blocks_per_cta == 8 else 4),
        **cuda_noftz_launch_kw(w_bf16.device),
    )
def launch_dirty_requant_nvfp4_triton(
    w_bf16: torch.Tensor,
    dirty_block_ids: torch.Tensor,
    target_q_u8: torch.Tensor,
    target_scale_swizzled: torch.Tensor,
    *,
    weight_scale_2: float,
    layout_id: int,
    m_rows: int,
    k_s: int,
    blocks_per_cta: int = 16,
) -> None:
    """Launch in-place NVFP4 dirty-block Triton kernel preserving all buffer data_ptr()s."""
    if not triton_dirty_requant_available(w_bf16.device):
        raise RuntimeError("Triton GPU backend is unavailable for dirty NVFP4 requantization")
    ok, _tl_dt, _fp8_max, _is_fnuz = resolve_fp8_requant_cap(w_bf16.device, None, "nvfp4")
    if not ok:
        raise RuntimeError(f"Dirty NVFP4 Triton kernel rejected for device={w_bf16.device}")
    if blocks_per_cta not in (1, 8, 16):
        raise ValueError(f"blocks_per_cta must be 1, 8, or 16, got {blocks_per_cta}")
    n_dirty = int(dirty_block_ids.numel())
    if n_dirty == 0:
        return
    nrb = (m_rows + 127) // 128
    ncb = (k_s + 3) // 4
    _check_scale_buf_capacity(
        target_scale_swizzled,
        m_rows * k_s if layout_id == LAYOUT_ROW_MAJOR else nrb * ncb * 512,
        require_contig=True,
    )
    s_u8 = _byte_storage_view(target_scale_swizzled)
    nw = 2 if blocks_per_cta == 16 else 1
    _dirty_requant_nvfp4_kernel[(triton.cdiv(n_dirty, blocks_per_cta),)](
        w_bf16.contiguous().view(-1),
        dirty_block_ids.contiguous(),
        target_q_u8.view(-1),
        s_u8,
        float(weight_scale_2),
        n_dirty,
        m_rows,
        k_s,
        nrb,
        ncb,
        LAYOUT_ID=layout_id,
        BLOCK_PAIRS=8,
        BLOCKS_PER_CTA=blocks_per_cta,
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(w_bf16.device),
        num_warps=nw,
        **cuda_noftz_launch_kw(w_bf16.device),
    )
