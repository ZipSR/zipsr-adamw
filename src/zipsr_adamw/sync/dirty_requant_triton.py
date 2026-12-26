# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Triton GPU kernels for in-place dirty-block BF16 -> MXFP8 / NVFP4 requantization.

Implements exact CUTLASS / FlashInfer / SGLang 128x4 5D-Swizzle physical byte offsets
and DeepGEMM MN-major packed uint32 single-byte patching directly on GPU buffers
without reallocating underlying tensor storage (preserving CUDA Graph data_ptr).
"""

from __future__ import annotations

import importlib
from typing import Any

import torch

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


def triton_dirty_requant_available() -> bool:
    """Return True when Triton is importable and CUDA/ROCm is active."""
    return bool(_TRITON_AVAILABLE and torch.cuda.is_available())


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
    ):
        pid = tl.program_id(0)
        if pid >= n_dirty:
            return
        blk_id = tl.load(dirty_ids_ptr + pid).to(tl.int64)
        k_id = blk_id % k_s
        row_all = blk_id // k_s
        r_id = row_all % m_rows
        b_id = row_all // m_rows

        offs = tl.arange(0, BLOCK_K)
        elem_base = blk_id * BLOCK_K + offs
        vals = tl.load(w_ptr + elem_base).to(tl.float32)

        amax = tl.max(tl.abs(vals), axis=0)
        is_zero = amax == 0.0
        raw_s = amax / 448.0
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

        q_f32 = tl.minimum(tl.maximum(vals * inv_s, -448.0), 448.0)
        tl.store(q_ptr + elem_base, q_f32.to(tl.float8e4nv))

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
        old_u8 = tl.load(s_u8_ptr + s_off)
        if exp_u8 != old_u8:
            tl.store(s_u8_ptr + s_off, exp_u8)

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
    ):
        pid = tl.program_id(0)
        if pid >= n_dirty:
            return
        blk_id = tl.load(dirty_ids_ptr + pid).to(tl.int64)
        k_id = blk_id % k_s
        row_all = blk_id // k_s
        r_id = row_all % m_rows
        b_id = row_all // m_rows

        p_offs = tl.arange(0, BLOCK_PAIRS)
        lo_vals = tl.load(w_ptr + blk_id * 16 + p_offs * 2).to(tl.float32)
        hi_vals = tl.load(w_ptr + blk_id * 16 + p_offs * 2 + 1).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(lo_vals), axis=0), tl.max(tl.abs(hi_vals), axis=0))
        s_blk_f32 = tl.minimum(tl.maximum((amax / 6.0) / weight_scale_2, 0.0), 448.0)
        s_blk_fp8 = s_blk_f32.to(tl.float8e4nv)
        denom = s_blk_fp8.to(tl.float32) * weight_scale_2
        inv_denom = tl.where(denom > 0.0, 1.0 / tl.maximum(denom, 1e-30), 0.0)

        c_lo = _quant_e2m1_codes(lo_vals * inv_denom)
        c_hi = _quant_e2m1_codes(hi_vals * inv_denom)
        packed = (c_lo | (c_hi << 4)).to(tl.uint8)
        tl.store(q_u8_ptr + blk_id * BLOCK_PAIRS + p_offs, packed)

        s_off = blk_id if LAYOUT_ID == 0 else _swizzle_128x4_phys_offset(b_id, r_id, k_id, nrb, ncb)
        new_s_u8 = s_blk_fp8.to(tl.uint8, bitcast=True)
        old_s_u8 = tl.load(s_u8_ptr + s_off)
        if new_s_u8 != old_s_u8:
            tl.store(s_u8_ptr + s_off, new_s_u8)


def _byte_storage_view(buf: torch.Tensor) -> torch.Tensor:
    untyped = buf.untyped_storage()
    off_bytes = int(buf.storage_offset()) * int(buf.element_size())
    nbytes = int(untyped.nbytes()) - off_bytes
    return torch.empty((), dtype=torch.uint8, device=buf.device).set_(
        untyped, off_bytes, (nbytes,), (1,)
    )


def launch_dirty_requant_mxfp8_triton(
    w_bf16: torch.Tensor,
    dirty_block_ids: torch.Tensor,
    target_q_fp8: torch.Tensor,
    target_scale_buf: torch.Tensor,
    *,
    layout_id: int,
    m_rows: int,
    k_s: int,
) -> None:
    """Launch in-place MXFP8 dirty-block Triton kernel preserving all buffer data_ptr()s."""
    if not triton_dirty_requant_available():
        raise RuntimeError("Triton GPU backend is unavailable for dirty MXFP8 requantization")
    n_dirty = int(dirty_block_ids.numel())
    if n_dirty == 0:
        return
    nrb = (m_rows + 127) // 128
    ncb = (k_s + 3) // 4
    b_stride, kq_stride = 0, 0
    if layout_id == LAYOUT_DEEPGEMM_MN_U32:
        v3 = target_scale_buf.unsqueeze(0) if target_scale_buf.ndim == 2 else target_scale_buf
        b_stride = int(v3.stride(0)) if target_scale_buf.ndim == 3 else 0
        kq_stride = int(v3.stride(2))
    s_u8 = _byte_storage_view(target_scale_buf)
    _dirty_requant_mxfp8_kernel[(n_dirty,)](
        w_bf16.contiguous().view(-1),
        dirty_block_ids.contiguous(),
        target_q_fp8.view(-1),
        s_u8,
        n_dirty,
        m_rows,
        k_s,
        nrb,
        ncb,
        b_stride,
        kq_stride,
        LAYOUT_ID=layout_id,
        BLOCK_K=32,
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
) -> None:
    """Launch in-place NVFP4 dirty-block Triton kernel preserving all buffer data_ptr()s."""
    if not triton_dirty_requant_available():
        raise RuntimeError("Triton GPU backend is unavailable for dirty NVFP4 requantization")
    n_dirty = int(dirty_block_ids.numel())
    if n_dirty == 0:
        return
    nrb = (m_rows + 127) // 128
    ncb = (k_s + 3) // 4
    s_u8 = _byte_storage_view(target_scale_swizzled)
    _dirty_requant_nvfp4_kernel[(n_dirty,)](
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
    )
