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
"""Layer-1 GPU sparse signed-ULP delta coalescing (`gpu_coalesce_signed_ulp_u16`).

Implements portable CUDA/ROCm radix-sort + fused Triton uint32 segment reduction
and `+1/-1` cancellation telemetry (zero uint16 overflow past 65535 hot-index
updates), with fail-closed bit-exact CPU fallback when inputs are non-CUDA,
exceed 64M entries, or Triton is unavailable.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

import torch

_LOG = logging.getLogger(__name__)
_MAX_GPU_ENTRIES: int = 64_000_000
_MOD16_MASK: int = 0xFFFF
_TRITON_BLOCK: int = 1024
_LAST_FALLBACK_REASON: str | None = None

triton: Any
tl: Any
try:
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _HAS_TRITON = False

CoalesceTuple = tuple[torch.Tensor, torch.Tensor, int, int, int, int]


def triton_signed_coalesce_available() -> bool:
    """Return True when Triton is importable and a CUDA/ROCm device is active."""
    return bool(_HAS_TRITON and torch.cuda.is_available())


def get_last_fallback_reason() -> str | None:
    """Return the fallback reason recorded by the most recent coalesce call."""
    return _LAST_FALLBACK_REASON


def _set_fallback_reason(reason: str | None) -> None:
    global _LAST_FALLBACK_REASON
    _LAST_FALLBACK_REASON = reason


def _empty_coalesce_result(dev: torch.device) -> CoalesceTuple:
    return (
        torch.empty((0,), dtype=torch.int32, device=dev),
        torch.empty((0,), dtype=torch.uint16, device=dev),
        0,
        0,
        0,
        0,
    )


def _cpu_unit_telemetry(
    n_u: int,
    inv: torch.Tensor,
    du64: torch.Tensor,
    nz: torch.Tensor,
) -> tuple[int, int, int]:
    is_p1 = du64 == 1
    is_m1 = du64 == _MOD16_MASK
    unit_entries = int((is_p1 | is_m1).sum().item())
    c_p1 = torch.zeros(n_u, dtype=torch.int64).scatter_add_(0, inv, is_p1.to(torch.int64))
    c_m1 = torch.zeros(n_u, dtype=torch.int64).scatter_add_(0, inv, is_m1.to(torch.int64))
    c_other = torch.zeros(n_u, dtype=torch.int64).scatter_add_(
        0, inv, (~(is_p1 | is_m1)).to(torch.int64)
    )
    exact_p1m1 = int(((~nz) & (c_other == 0) & (c_p1 > 0) & (c_m1 > 0)).sum().item())
    unit_pairs = int(torch.minimum(c_p1, c_m1).sum().item())
    return exact_p1m1, unit_entries, unit_pairs


def _cpu_ref_coalesce(
    all_idx_i32: torch.Tensor,
    all_du_u16: torch.Tensor,
) -> CoalesceTuple:
    """Exact bit-for-bit reference matching branch_table._coalesce_single_tensor."""
    dev = all_idx_i32.device
    if int(all_idx_i32.numel()) == 0:
        return _empty_coalesce_result(dev)
    idx64 = all_idx_i32.detach().to(device="cpu", dtype=torch.int64)
    if int(idx64.min().item()) < 0:
        raise ValueError("Negative index in signed delta patch.")
    du64 = all_du_u16.detach().to(device="cpu", dtype=torch.uint16).to(torch.int64)
    uniq_idx, inv = torch.unique(idx64, sorted=True, return_inverse=True)
    n_u = int(uniq_idx.numel())
    net = torch.zeros(n_u, dtype=torch.int64).scatter_add_(0, inv, du64) & _MOD16_MASK
    nz = net != 0
    stats = _cpu_unit_telemetry(n_u, inv, du64, nz)
    return (
        uniq_idx[nz].to(device=dev, dtype=torch.int32).contiguous(),
        net[nz].to(device=dev, dtype=torch.uint16).contiguous(),
        n_u,
        stats[0],
        stats[1],
        stats[2],
    )


def _validate_coalesce_inputs(all_idx_i32: torch.Tensor, all_du_u16: torch.Tensor) -> None:
    if all_idx_i32.ndim != 1 or all_du_u16.ndim != 1:
        raise ValueError("all_idx_i32 and all_du_u16 must be 1D tensors.")
    if int(all_idx_i32.numel()) != int(all_du_u16.numel()):
        raise ValueError(
            f"Length mismatch: idx={int(all_idx_i32.numel())} vs du={int(all_du_u16.numel())}."
        )
    if all_idx_i32.dtype != torch.int32:
        raise ValueError(f"Expected int32 indices, got {all_idx_i32.dtype}.")
    if all_du_u16.dtype != torch.uint16:
        raise ValueError(f"Expected uint16 deltas, got {all_du_u16.dtype}.")
    if all_idx_i32.device != all_du_u16.device:
        raise ValueError(f"Device mismatch: {all_idx_i32.device} vs {all_du_u16.device}.")


if _HAS_TRITON:

    @triton.jit
    def _seg_head_and_singleton_kernel(
        s_idx_ptr,
        head_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        cur = tl.load(s_idx_ptr + offs, mask=m, other=-1)
        prev_offs = tl.maximum(offs - 1, 0)
        prev = tl.load(s_idx_ptr + prev_offs, mask=m, other=-1)
        is_head = (offs == 0) | (cur != prev)
        tl.store(head_ptr + offs, is_head.to(tl.int32), mask=m)

    @triton.jit
    def _scatter_u32_fast_kernel(
        s_idx_ptr,
        perm_ptr,
        all_du_ptr,
        seg_id_ptr,
        head_ptr,
        uniq_idx_ptr,
        sum_du_ptr,
        c_p1_ptr,
        c_m1_ptr,
        c_oth_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        """Fused gather + fast-path direct store (singletons) + uint32 atomic_add (runs)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        sid = tl.load(seg_id_ptr + offs, mask=m, other=0)
        is_h = tl.load(head_ptr + offs, mask=m, other=0) != 0
        next_offs = tl.minimum(offs + 1, n - 1)
        next_is_h = (offs == (n - 1)) | (tl.load(head_ptr + next_offs, mask=m, other=1) != 0)
        is_single = m & is_h & next_is_h
        is_multi = m & (~is_single)

        idx_val = tl.load(s_idx_ptr + offs, mask=m & is_h, other=0)
        tl.store(uniq_idx_ptr + sid, idx_val, mask=m & is_h)

        p = tl.load(perm_ptr + offs, mask=m, other=0)
        du = tl.load(all_du_ptr + p, mask=m, other=0).to(tl.uint32)
        p1 = (du == 1).to(tl.uint32)
        m1 = (du == 65535).to(tl.uint32)
        oth = ((du != 1) & (du != 65535)).to(tl.uint32)

        tl.store(sum_du_ptr + sid, du, mask=is_single)
        tl.store(c_p1_ptr + sid, p1, mask=is_single)
        tl.store(c_m1_ptr + sid, m1, mask=is_single)
        tl.store(c_oth_ptr + sid, oth, mask=is_single)

        tl.atomic_add(sum_du_ptr + sid, du, mask=is_multi)
        tl.atomic_add(c_p1_ptr + sid, p1, mask=is_multi)
        tl.atomic_add(c_m1_ptr + sid, m1, mask=is_multi)
        tl.atomic_add(c_oth_ptr + sid, oth, mask=is_multi)

    @triton.jit
    def _finalize_telemetry_kernel(
        sum_du_ptr,
        c_p1_ptr,
        c_m1_ptr,
        c_oth_ptr,
        net_u16_ptr,
        keep_ptr,
        totals_i64_ptr,
        n_u,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_u
        sdu = tl.load(sum_du_ptr + offs, mask=m, other=0)
        cp1 = tl.load(c_p1_ptr + offs, mask=m, other=0)
        cm1 = tl.load(c_m1_ptr + offs, mask=m, other=0)
        coth = tl.load(c_oth_ptr + offs, mask=m, other=0)

        net = sdu & 0xFFFF
        nz = net != 0
        tl.store(net_u16_ptr + offs, net.to(tl.uint16), mask=m)
        tl.store(keep_ptr + offs, nz.to(tl.int8), mask=m)

        pure_zero = m & (~nz) & (coth == 0) & (cp1 > 0) & (cm1 > 0)
        u_ent = tl.where(m, (cp1 + cm1).to(tl.int64), 0)
        u_pair = tl.where(m, tl.minimum(cp1, cm1).to(tl.int64), 0)
        e_p1m1 = tl.where(pure_zero, tl.full([BLOCK], 1, tl.int64), 0)

        s_ep = tl.sum(e_p1m1, axis=0)
        s_ue = tl.sum(u_ent, axis=0)
        s_up = tl.sum(u_pair, axis=0)
        tl.atomic_add(totals_i64_ptr + 0, s_ep)
        tl.atomic_add(totals_i64_ptr + 1, s_ue)
        tl.atomic_add(totals_i64_ptr + 2, s_up)

    @triton.jit
    def _reduce_runs_coalesced_int_kernel(
        s_idx_ptr,
        perm_ptr,
        all_du_ptr,
        seg_id_ptr,
        head_ptr,
        uniq_idx_ptr,
        sum_du_ptr,
        c_p1_ptr,
        c_m1_ptr,
        c_oth_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        """Hot-index safe variant: reduces per-block via uint32 to prevent atomic storms."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        sid = tl.load(seg_id_ptr + offs, mask=m, other=0)
        is_h = tl.load(head_ptr + offs, mask=m, other=0) != 0
        next_offs = tl.minimum(offs + 1, n - 1)
        next_is_h = (offs == (n - 1)) | (tl.load(head_ptr + next_offs, mask=m, other=1) != 0)
        is_single = m & is_h & next_is_h

        idx_val = tl.load(s_idx_ptr + offs, mask=m & is_h, other=0)
        tl.store(uniq_idx_ptr + sid, idx_val, mask=m & is_h)

        p = tl.load(perm_ptr + offs, mask=m, other=0)
        du = tl.load(all_du_ptr + p, mask=m, other=0).to(tl.uint32)
        p1 = (du == 1).to(tl.uint32)
        m1 = (du == 65535).to(tl.uint32)
        oth = ((du != 1) & (du != 65535)).to(tl.uint32)

        tl.store(sum_du_ptr + sid, du, mask=is_single)
        tl.store(c_p1_ptr + sid, p1, mask=is_single)
        tl.store(c_m1_ptr + sid, m1, mask=is_single)
        tl.store(c_oth_ptr + sid, oth, mask=is_single)

        sid_first = tl.load(seg_id_ptr + pid * BLOCK, mask=(pid * BLOCK) < n, other=0)
        valid_cnt = tl.sum(m.to(tl.int32), axis=0)
        all_same = (tl.sum((m & (sid == sid_first)).to(tl.int32), axis=0) == valid_cnt) & (
            valid_cnt > 1
        )
        if all_same:
            tl.atomic_add(sum_du_ptr + sid_first, tl.sum(tl.where(m, du, 0), axis=0))
            tl.atomic_add(c_p1_ptr + sid_first, tl.sum(tl.where(m, p1, 0), axis=0))
            tl.atomic_add(c_m1_ptr + sid_first, tl.sum(tl.where(m, m1, 0), axis=0))
            tl.atomic_add(c_oth_ptr + sid_first, tl.sum(tl.where(m, oth, 0), axis=0))
        else:
            is_multi = m & (~is_single)
            tl.atomic_add(sum_du_ptr + sid, du, mask=is_multi)
            tl.atomic_add(c_p1_ptr + sid, p1, mask=is_multi)
            tl.atomic_add(c_m1_ptr + sid, m1, mask=is_multi)
            tl.atomic_add(c_oth_ptr + sid, oth, mask=is_multi)


def _gpu_sort_and_segment(
    idx_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Radix-sort int32 indices and compute segment IDs via Triton head scan."""
    s_idx, perm = torch.sort(idx_c)
    if int(s_idx[0].item()) < 0:
        raise ValueError("Negative index in signed delta patch.")
    n = int(idx_c.numel())
    grid_n = (n + _TRITON_BLOCK - 1) // _TRITON_BLOCK
    head = torch.empty((n,), dtype=torch.int32, device=idx_c.device)
    _seg_head_and_singleton_kernel[(grid_n,)](s_idx, head, n, BLOCK=_TRITON_BLOCK, num_warps=4)
    seg_id = torch.cumsum(head, dim=0, dtype=torch.int32)
    n_u = int(seg_id[-1].item())
    seg_id.sub_(1)
    return s_idx, perm, head, seg_id, n_u, grid_n


def _alloc_reduce_buffers(
    n_u: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty((n_u,), dtype=torch.int32, device=dev),
        torch.zeros((n_u,), dtype=torch.uint32, device=dev),
        torch.zeros((n_u,), dtype=torch.uint32, device=dev),
        torch.zeros((n_u,), dtype=torch.uint32, device=dev),
        torch.zeros((n_u,), dtype=torch.uint32, device=dev),
    )


def _gpu_reduce_segments(
    sorted_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int],
    du_c: torch.Tensor,
    *,
    hot_index_safe: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused gather, singleton direct store, and uint32 segment accumulation."""
    bufs = _alloc_reduce_buffers(sorted_state[4], du_c.device)
    kernel = _reduce_runs_coalesced_int_kernel if hot_index_safe else _scatter_u32_fast_kernel
    kernel[(sorted_state[5],)](
        sorted_state[0],
        sorted_state[1],
        du_c,
        sorted_state[3],
        sorted_state[2],
        bufs[0],
        bufs[1],
        bufs[2],
        bufs[3],
        bufs[4],
        int(du_c.numel()),
        BLOCK=_TRITON_BLOCK,
        num_warps=4,
    )
    return bufs


def _gpu_finalize_and_compact(
    reduced: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_u: int,
) -> CoalesceTuple:
    """Apply mod-65536 reduction, compact surviving entries, and return scalar telemetry."""
    dev = reduced[0].device
    net_u16 = torch.empty((n_u,), dtype=torch.uint16, device=dev)
    keep_i8 = torch.empty((n_u,), dtype=torch.int8, device=dev)
    totals = torch.zeros((3,), dtype=torch.int64, device=dev)
    grid_u = (n_u + _TRITON_BLOCK - 1) // _TRITON_BLOCK
    _finalize_telemetry_kernel[(grid_u,)](
        reduced[1],
        reduced[2],
        reduced[3],
        reduced[4],
        net_u16,
        keep_i8,
        totals,
        n_u,
        BLOCK=_TRITON_BLOCK,
        num_warps=4,
    )
    keep_mask = keep_i8.bool()
    t_cpu = totals.tolist()
    return (
        reduced[0][keep_mask].contiguous(),
        net_u16.view(torch.int16)[keep_mask].view(torch.uint16).contiguous(),
        n_u,
        int(t_cpu[0]),
        int(t_cpu[1]),
        int(t_cpu[2]),
    )


def gpu_coalesce_signed_ulp_u16(
    all_idx_i32: torch.Tensor,
    all_du_u16: torch.Tensor,
    *,
    hot_index_safe: bool = True,
) -> CoalesceTuple:
    """GPU sparse signed-ULP mod-65536 coalescing with exact uint32 4-tuple telemetry."""
    _set_fallback_reason(None)
    _validate_coalesce_inputs(all_idx_i32, all_du_u16)
    n = int(all_idx_i32.numel())
    if n == 0:
        return _empty_coalesce_result(all_idx_i32.device)
    if not all_idx_i32.is_cuda:
        _set_fallback_reason("non_cuda_tensor")
        return _cpu_ref_coalesce(all_idx_i32, all_du_u16)
    if n > _MAX_GPU_ENTRIES:
        reason = f"n_exceeds_max_gpu_entries_{_MAX_GPU_ENTRIES}"
        _set_fallback_reason(reason)
        _LOG.warning("Falling back to CPU coalesce: %s", reason)
        return _cpu_ref_coalesce(all_idx_i32, all_du_u16)
    if not _HAS_TRITON:
        _set_fallback_reason("triton_unavailable")
        return _cpu_ref_coalesce(all_idx_i32, all_du_u16)

    sorted_state = _gpu_sort_and_segment(all_idx_i32.contiguous())
    reduced = _gpu_reduce_segments(
        sorted_state, all_du_u16.contiguous(), hot_index_safe=hot_index_safe
    )
    return _gpu_finalize_and_compact(reduced, sorted_state[4])


def _coalesce_index_bucket(
    idx_c: torch.Tensor,
    du_c: torch.Tensor,
    lo: int,
    hi: int,
) -> CoalesceTuple | None:
    mask = (idx_c >= lo) & (idx_c < hi)
    if not bool(mask.any().item()):
        return None
    return gpu_coalesce_signed_ulp_u16(idx_c[mask], du_c.view(torch.int16)[mask].view(torch.uint16))


def _stream_index_buckets(
    idx_c: torch.Tensor,
    du_c: torch.Tensor,
    mx: int,
    n_b: int,
) -> CoalesceTuple:
    step = max(1, (mx + n_b) // n_b)
    parts: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
    totals = [0, 0, 0, 0]
    for b in range(n_b):
        hi = (b + 1) * step if b < n_b - 1 else mx + 1
        res = _coalesce_index_bucket(idx_c, du_c, b * step, hi)
        if res is None:
            continue
        parts[0].append(res[0])
        parts[1].append(res[1])
        totals = [totals[k] + int(res[2 + k]) for k in range(4)]
    if not parts[0]:
        return _empty_coalesce_result(idx_c.device)
    return (
        torch.cat(parts[0], dim=0),
        torch.cat(parts[1], dim=0),
        totals[0],
        totals[1],
        totals[2],
        totals[3],
    )


def gpu_coalesce_chunked_streaming(
    all_idx_i32: torch.Tensor,
    all_du_u16: torch.Tensor,
    *,
    chunk_size: int = 16_000_000,
) -> CoalesceTuple:
    """Partition disjoint index ranges into bounded-memory streaming chunks."""
    _validate_coalesce_inputs(all_idx_i32, all_du_u16)
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if int(all_idx_i32.numel()) == 0:
        return _empty_coalesce_result(all_idx_i32.device)
    idx_c = all_idx_i32.contiguous()
    if int(idx_c.min().item()) < 0:
        raise ValueError("Negative index in signed delta patch.")
    n_b = max(1, (int(idx_c.numel()) + int(chunk_size) - 1) // int(chunk_size))
    return _stream_index_buckets(idx_c, all_du_u16.contiguous(), int(idx_c.max().item()), n_b)


__all__ = [
    "CoalesceTuple",
    "get_last_fallback_reason",
    "gpu_coalesce_chunked_streaming",
    "gpu_coalesce_signed_ulp_u16",
    "triton_signed_coalesce_available",
]
