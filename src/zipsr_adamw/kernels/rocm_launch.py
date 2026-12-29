# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""ROCm HSA AQL 1D grid chunk planner keeping `gridDimX * blockDimX <= 2^31 - 1`."""
from __future__ import annotations

from collections.abc import Iterator

import torch

ROCM_MAX_GRID_THREADS: int = (1 << 31) - 1
ROCM_MAX_CTAS_PER_LAUNCH: int = 8_388_608


def max_ctas_per_rocm_launch(num_warps: int, warp_size: int = 64) -> int:
    """Cap CTAs per HIP dispatch so `gridDimX * blockDimX <= 2^31 - 1` (HSA uint32 limit)."""
    block_threads = max(1, int(num_warps)) * max(1, int(warp_size))
    return max(1, min(ROCM_MAX_CTAS_PER_LAUNCH, ROCM_MAX_GRID_THREADS // block_threads))


def plan_cta_launch_chunks(
    total_ctas: int, *, is_hip: bool, num_warps: int, warp_size: int = 64
) -> list[tuple[int, int]]:
    """Split a 1D CTA grid into `(cta_offset, chunk_ctas)` batches safe for ROCm HSA AQL."""
    tot = int(total_ctas)
    if tot <= 0 or not is_hip:
        return [(0, max(0, tot))]
    cap = max_ctas_per_rocm_launch(num_warps, warp_size=warp_size)
    if tot <= cap:
        return [(0, tot)]
    return [(off, min(cap, tot - off)) for off in range(0, tot, cap)]


def iter_rocm_cta_chunks(
    device: torch.device, total_ctas: int, num_warps: int, warp_size: int = 64
) -> Iterator[tuple[int, int]]:
    """Yield `(cta_offset, chunk_ctas)` batches for `device` (single chunk on non-HIP)."""
    is_hip = device.type == "cuda" and getattr(torch.version, "hip", None) is not None
    yield from plan_cta_launch_chunks(
        total_ctas, is_hip=is_hip, num_warps=num_warps, warp_size=warp_size
    )


__all__ = [
    "ROCM_MAX_CTAS_PER_LAUNCH",
    "ROCM_MAX_GRID_THREADS",
    "iter_rocm_cta_chunks",
    "max_ctas_per_rocm_launch",
    "plan_cta_launch_chunks",
]
