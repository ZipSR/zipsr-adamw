# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""FSDP2 global-block-offset validation and inline ZDR2 dirty-bitmap writeback helpers."""

from __future__ import annotations

import torch


def validate_fsdp2_global_offset_layout(
    local_tensor: torch.Tensor, global_elem_offset: int, *, block_size: int = 128
) -> int:
    """Validate FSDP2 alignment/contiguity and return `global_elem_offset // block_size`."""
    off, bs = int(global_elem_offset), int(block_size)
    if bs <= 0 or off < 0 or (off % bs) != 0:
        raise ValueError(f"global_elem_offset={off} must be >= 0 and divisible by {bs}.")
    if (int(local_tensor.numel()) % bs) != 0:
        raise ValueError(f"local_tensor numel={int(local_tensor.numel())} must be divisible by {bs}.")
    if not local_tensor.is_contiguous():
        raise ValueError("FSDP2 local shard tensor must be contiguous.")
    return off // bs


def write_p_with_dirty_bitmap(
    p_local: torch.Tensor,
    w_cand: torch.Tensor,
    n_blk: int,
    block_size: int,
    *,
    in_place_donated: bool,
    skip_zero_dirty_store: bool,
    dirty_bitmap: torch.Tensor | None,
) -> None:
    """In-place conditional block writeback + cumulative uint32 dirty-block bitmap OR."""
    if not (in_place_donated and skip_zero_dirty_store) and dirty_bitmap is None:
        p_local.copy_(w_cand)
        return
    raw_dt = torch.int32 if p_local.element_size() == 4 else torch.int16
    blk_dirty = (
        p_local.reshape(-1).view(raw_dt).view(n_blk, block_size)
        != w_cand.reshape(-1).view(raw_dt).view(n_blk, block_size)
    ).any(dim=1)
    if in_place_donated and skip_zero_dirty_store:
        if bool(blk_dirty.any().item()):
            p_local.reshape(n_blk, block_size)[blk_dirty] = w_cand.reshape(n_blk, block_size)[
                blk_dirty
            ]
    else:
        p_local.copy_(w_cand)
    if dirty_bitmap is None:
        return
    if dirty_bitmap.dtype != torch.uint32:
        raise TypeError(f"dirty_bitmap must be uint32, got {dirty_bitmap.dtype}.")
    n_words = (n_blk + 31) // 32
    if dirty_bitmap.numel() < n_words:
        raise ValueError(f"dirty_bitmap numel={dirty_bitmap.numel()} < required {n_words}.")
    d_cpu = blk_dirty.detach().to(device="cpu", dtype=torch.int64)
    if (pad_w := n_words * 32 - n_blk) > 0:
        d_cpu = torch.cat([d_cpu, torch.zeros(pad_w, dtype=torch.int64)])
    words = (d_cpu.view(n_words, 32) << torch.arange(32, dtype=torch.int64)).sum(dim=1)
    dirty_bitmap.reshape(-1)[:n_words].bitwise_or_(
        words.to(dtype=torch.uint32, device=dirty_bitmap.device)
    )
