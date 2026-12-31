# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Conservative VRAM upper-bound estimator and adaptive Muon bucket sizing (`L3 runtime`)."""
from __future__ import annotations
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
import torch

GIB: float = float(1024**3)
MIB: int = 1024 * 1024
FRAGMENTATION_FACTOR: float = 1.12
AUTOGRAD_REF_OVERHEAD_FRACTION: float = 0.05
COMM_BUCKET_STATIC_FRACTION: float = 0.04
COMM_BUCKET_CAP_BYTES: int = 2 * 1024**3
DRIVER_PAD_ALLOC_FRACTION: float = 0.04
DRIVER_PAD_FLOOR_BYTES: int = 1536 * MIB
DRIVER_PAD_CAP_BYTES: int = 4 * 1024**3
DEFAULT_MUON_ORTHO_BUCKET_BYTES: int = 128 * MIB
MAX_AUTO_MUON_ORTHO_BUCKET_BYTES: int = 1024 * MIB
MUON_AUTO_VRAM_THRESHOLD_BYTES: int = 24 * 1024**3
MUON_AUTO_VRAM_FRACTION: float = 0.08
MUON_AUTO_HEADROOM_TIER1_BYTES: int = 16 * 1024**3
MUON_AUTO_HEADROOM_TIER2_BYTES: int = 32 * 1024**3
MUON_AUTO_HEADROOM_TIER3_BYTES: int = 64 * 1024**3


@dataclass(frozen=True)
class MemoryBounds:
    """Dual-accounting theoretical lower bound and conservative reserved upper bound."""

    theoretical_alloc_bytes: int
    safe_reserved_upper_bound_bytes: int
    fragmentation_pad_bytes: int
    comm_bucket_bytes: int
    autograd_overhead_bytes: int
    driver_context_pad_bytes: int

    @property
    def theoretical_alloc_gib(self) -> float:
        return float(self.theoretical_alloc_bytes) / GIB

    @property
    def safe_reserved_upper_bound_gib(self) -> float:
        return float(self.safe_reserved_upper_bound_bytes) / GIB


def _validate_nonneg_bytes(val: int | float | None, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a non-negative number, not bool.")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return int(fval)


def _resolve_headroom_bucket_bytes(headroom: int) -> int:
    if headroom < MUON_AUTO_HEADROOM_TIER1_BYTES:
        return DEFAULT_MUON_ORTHO_BUCKET_BYTES
    if headroom < MUON_AUTO_HEADROOM_TIER2_BYTES:
        return 256 * MIB
    if headroom < MUON_AUTO_HEADROOM_TIER3_BYTES:
        return 512 * MIB
    scaled = int(MUON_AUTO_VRAM_FRACTION * float(headroom))
    aligned = (scaled // DEFAULT_MUON_ORTHO_BUCKET_BYTES) * DEFAULT_MUON_ORTHO_BUCKET_BYTES
    return min(MAX_AUTO_MUON_ORTHO_BUCKET_BYTES, max(512 * MIB, aligned))


def resolve_max_ortho_bucket_bytes(
    bucket_bytes: int | Literal["auto"] = "auto",
    total_vram_bytes: int | float | None = None,
    *,
    free_vram_bytes: int | float | None = None,
    static_estimate_bytes: int | float | None = None,
) -> int:
    """Resolve headroom-aware `ZipSRMuon` ortho bucket (`"auto"` up to `1 GiB`; explicit `int` opt-in)."""
    if isinstance(bucket_bytes, str):
        if bucket_bytes.strip().lower() != "auto":
            raise ValueError(f"Unsupported max_ortho_bucket_bytes={bucket_bytes!r}; expected positive int or 'auto'.")
        total_b = _validate_nonneg_bytes(total_vram_bytes, "total_vram_bytes")
        free_b = _validate_nonneg_bytes(free_vram_bytes, "free_vram_bytes")
        static_b = _validate_nonneg_bytes(static_estimate_bytes, "static_estimate_bytes")
        if free_b is not None:
            return _resolve_headroom_bucket_bytes(free_b)
        if total_b is not None and static_b is not None:
            return _resolve_headroom_bucket_bytes(max(0, total_b - static_b))
        return DEFAULT_MUON_ORTHO_BUCKET_BYTES
    if isinstance(bucket_bytes, bool):
        raise TypeError("max_ortho_bucket_bytes must be a positive int or 'auto', not bool.")
    val = int(bucket_bytes)
    if val <= 0:
        raise ValueError(f"max_ortho_bucket_bytes must be > 0, got {val}.")
    return val


def probe_groups_total_vram_bytes(groups: Sequence[Any]) -> int | None:
    """Best-effort query of physical VRAM bytes from the first CUDA/XPU parameter in `groups`."""
    for grp in groups:
        params = grp.get("params", ()) if isinstance(grp, dict) else ()
        for p in params:
            dev = getattr(p, "device", None)
            if dev is None or dev.type not in ("cuda", "xpu"):
                continue
            props_fn = getattr(torch.xpu if dev.type == "xpu" else torch.cuda, "get_device_properties", None)
            if not callable(props_fn):
                continue
            try:
                return int(props_fn(dev).total_memory)
            except Exception:
                continue
    return None


def compute_memory_bounds(
    static_bytes: int,
    dynamic_bytes: int,
    *,
    fragmentation_factor: float = FRAGMENTATION_FACTOR,
    include_comm_buckets: bool = True,
    include_driver_pad: bool = True,
) -> MemoryBounds:
    """Compute theoretical allocated bytes and conservative reserved/driver upper bound (`0` underestimation)."""
    st, dyn = max(0, int(static_bytes)), max(0, int(dynamic_bytes))
    frag = max(FRAGMENTATION_FACTOR, float(fragmentation_factor))
    autograd_b = int(math.ceil(float(dyn) * AUTOGRAD_REF_OVERHEAD_FRACTION))
    theoretical_b = st + dyn
    alloc_with_ag = theoretical_b + autograd_b
    frag_pad_b = int(math.ceil(float(alloc_with_ag) * (frag - 1.0)))
    comm_b = min(COMM_BUCKET_CAP_BYTES, int(math.ceil(float(st) * COMM_BUCKET_STATIC_FRACTION))) if include_comm_buckets else 0
    drv_b = min(DRIVER_PAD_CAP_BYTES, max(DRIVER_PAD_FLOOR_BYTES, int(math.ceil(float(alloc_with_ag) * DRIVER_PAD_ALLOC_FRACTION)))) if (include_driver_pad and theoretical_b > 0) else 0
    return MemoryBounds(
        theoretical_alloc_bytes=theoretical_b,
        safe_reserved_upper_bound_bytes=alloc_with_ag + frag_pad_b + comm_b + drv_b,
        fragmentation_pad_bytes=frag_pad_b,
        comm_bucket_bytes=comm_b,
        autograd_overhead_bytes=autograd_b,
        driver_context_pad_bytes=drv_b,
    )


def estimate_dynamic_bytes_raw(
    hidden_size: int, num_layers: int, vocab_size: int, grad_bytes: int, *,
    batch_size: int, seq_len: int, gradient_checkpointing: bool,
    chunk_tokens: int = 512, vocab_tile: int = 4096,
) -> int:
    """Estimate dynamic grad + activation + chunked-CE scratch bytes."""
    toks = max(1, int(batch_size) * int(seq_len))
    act_mult = 2 if gradient_checkpointing else 10
    act_b = toks * max(1, int(hidden_size)) * max(1, int(num_layers)) * act_mult * 2
    ce_tile_b = min(toks, int(chunk_tokens)) * min(max(1, int(vocab_size)), int(vocab_tile)) * 8 if vocab_size > 0 else 0
    return int(max(0, grad_bytes) + act_b + ce_tile_b)


__all__ = [
    "AUTOGRAD_REF_OVERHEAD_FRACTION", "COMM_BUCKET_CAP_BYTES", "COMM_BUCKET_STATIC_FRACTION",
    "DEFAULT_MUON_ORTHO_BUCKET_BYTES", "DRIVER_PAD_ALLOC_FRACTION", "DRIVER_PAD_CAP_BYTES",
    "DRIVER_PAD_FLOOR_BYTES", "FRAGMENTATION_FACTOR", "GIB", "MAX_AUTO_MUON_ORTHO_BUCKET_BYTES",
    "MUON_AUTO_VRAM_FRACTION", "MUON_AUTO_VRAM_THRESHOLD_BYTES", "MemoryBounds",
    "compute_memory_bounds", "estimate_dynamic_bytes_raw", "probe_groups_total_vram_bytes",
    "resolve_max_ortho_bucket_bytes",
]
