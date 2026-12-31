# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure Layer-2 linear `1x32` `vec32` Split-MXFP8 carry-flip delta protocol (`WBF-P4-1..4`)."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

VEC32_GROUP_SIZE: int = 32
VEC32_BYTES_PER_PARAM: float = 33.0 / 32.0
MXFP8_E8M0_NAN: int = 0xFF
_SUPPORTED_FP8_TAG = "e4m3fn"
_FORBIDDEN_FP8_TAG = "e4m3fnuz"


class ByteScatterTransport(Protocol):
    """Minimal byte-scatter transport protocol for linear quantized weight reload."""

    def scatter_bytes(
        self,
        name: str,
        indices: torch.Tensor,
        values: torch.Tensor,
        *,
        is_scale: bool,
    ) -> None: ...


@dataclass(frozen=True)
class SplitMXFP8CarryDelta:
    """Linear `1x32` `vec32` sparse carry-flip payload (`1.03125 B/p` dense baseline)."""

    name: str
    shape: tuple[int, int]
    data_indices: torch.Tensor
    data_values: torch.Tensor
    scale_indices: torch.Tensor
    scale_values: torch.Tensor
    total_data_numel: int
    total_scale_numel: int
    layout: str = "linear_vec32"
    is_preswizzled: bool = False
    fp8_dtype_tag: str = _SUPPORTED_FP8_TAG
    host_snapshot_bytes: int = 0

    def __post_init__(self) -> None:
        if int(self.host_snapshot_bytes) != 0:
            raise ValueError(f"SplitMXFP8CarryDelta requires host_snapshot_bytes == 0, got {self.host_snapshot_bytes}.")

    def payload_bytes(self) -> int:
        return int(
            self.data_indices.numel() * 8
            + self.data_values.numel()
            + self.scale_indices.numel() * 8
            + self.scale_values.numel()
        )

    def dense_vec32_bytes(self) -> int:
        return int(self.total_data_numel + self.total_scale_numel)

    def telemetry_summary(self) -> dict[str, int]:
        return {
            "host_snapshot_bytes": int(self.host_snapshot_bytes),
            "payload_bytes": self.payload_bytes(),
            "dense_vec32_bytes": self.dense_vec32_bytes(),
        }


def validate_fp8_dtype_tag(tag: str) -> str:
    """Block `CDNA3 gfx942` `e4m3fnuz` mixing with IEEE `float8_e4m3fn`."""
    norm = str(tag).strip().lower()
    if _FORBIDDEN_FP8_TAG in norm:
        raise ValueError(
            f"Refusing {tag!r}: CDNA3 e4m3fnuz cannot be mixed with IEEE float8_e4m3fn Split-MXFP8 deltas."
        )
    if norm not in (_SUPPORTED_FP8_TAG, "float8_e4m3fn", "torch.float8_e4m3fn"):
        raise ValueError(f"Unsupported FP8 dtype tag {tag!r}; expected 'e4m3fn'.")
    return _SUPPORTED_FP8_TAG


def _as_linear_u8_data(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim != 2:
        raise ValueError(f"Linear Split-MXFP8 data must be 2D [N, K], got shape {tuple(tensor.shape)}.")
    if tensor.dtype == torch.float8_e4m3fnuz:
        raise ValueError("Refusing float8_e4m3fnuz tensor; IEEE float8_e4m3fn required.")
    if tensor.dtype == torch.float8_e4m3fn:
        return tensor.contiguous().view(torch.uint8)
    if tensor.dtype == torch.uint8:
        return tensor.contiguous()
    raise ValueError(f"Expected float8_e4m3fn or uint8 data tensor, got {tensor.dtype}.")


def validate_linear_vec32_pair(
    e4m3_data: torch.Tensor,
    ue8m0_scale: torch.Tensor,
    *,
    is_preswizzled: bool = False,
    fp8_dtype_tag: str = _SUPPORTED_FP8_TAG,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Validate strictly linear `[N, K]` data and `[N, K//32]` `UE8M0` scale (no `0xFF`, no swizzle)."""
    validate_fp8_dtype_tag(fp8_dtype_tag)
    if is_preswizzled:
        raise ValueError("Pre-swizzled MXFP8 layout rejected; linear 1x32 vec32 layout required.")
    data_u8 = _as_linear_u8_data(e4m3_data)
    rows, cols = int(data_u8.shape[0]), int(data_u8.shape[1])
    if cols % VEC32_GROUP_SIZE != 0:
        raise ValueError(f"Linear vec32 requires K % {VEC32_GROUP_SIZE} == 0, got K={cols}.")
    if ue8m0_scale.ndim != 2 or tuple(int(d) for d in ue8m0_scale.shape) != (rows, cols // VEC32_GROUP_SIZE):
        raise ValueError(
            f"Expected linear UE8M0 scale shape {(rows, cols // VEC32_GROUP_SIZE)}, "
            f"got {tuple(int(d) for d in ue8m0_scale.shape)} (pre-swizzled scales rejected)."
        )
    if ue8m0_scale.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 UE8M0 scales, got {ue8m0_scale.dtype}.")
    scale_u8 = ue8m0_scale.contiguous()
    if bool((scale_u8 == MXFP8_E8M0_NAN).any()):
        raise ValueError("Rejected linear vec32 payload containing reserved UE8M0 NaN byte (0xFF).")
    return data_u8, scale_u8, (rows, cols)


def _pack_sparse_from_mask(buf_u8: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat_buf = buf_u8.reshape(-1)
    flat_mask = mask.reshape(-1).to(dtype=torch.bool)
    if flat_mask.numel() != flat_buf.numel():
        raise ValueError(f"Mask numel {flat_mask.numel()} != buffer numel {flat_buf.numel()}.")
    idx = torch.nonzero(flat_mask, as_tuple=False).reshape(-1).to(dtype=torch.int64)
    vals = flat_buf.index_select(0, idx).contiguous()
    return idx, vals


class SplitMXFP8CarryDeltaExtractor:
    """Emit linear `1x32` `vec32` carry-flip deltas from masks (zero snapshot) or tensor pairs."""

    def __init__(self, *, fp8_dtype_tag: str = _SUPPORTED_FP8_TAG) -> None:
        self.fp8_dtype_tag = validate_fp8_dtype_tag(fp8_dtype_tag)
        self.host_snapshot_bytes: int = 0

    def emit_from_masks(
        self,
        name: str,
        e4m3_data: torch.Tensor,
        ue8m0_scale: torch.Tensor,
        data_dirty_mask: torch.Tensor,
        scale_dirty_mask: torch.Tensor,
        *,
        is_preswizzled: bool = False,
    ) -> SplitMXFP8CarryDelta:
        """Emit delta directly from in-kernel carry-flip masks without storing prior snapshots."""
        data_u8, scale_u8, shape = validate_linear_vec32_pair(
            e4m3_data, ue8m0_scale, is_preswizzled=is_preswizzled, fp8_dtype_tag=self.fp8_dtype_tag
        )
        d_idx, d_val = _pack_sparse_from_mask(data_u8, data_dirty_mask)
        s_idx, s_val = _pack_sparse_from_mask(scale_u8, scale_dirty_mask)
        return SplitMXFP8CarryDelta(
            name=str(name),
            shape=shape,
            data_indices=d_idx,
            data_values=d_val,
            scale_indices=s_idx,
            scale_values=s_val,
            total_data_numel=int(data_u8.numel()),
            total_scale_numel=int(scale_u8.numel()),
            fp8_dtype_tag=self.fp8_dtype_tag,
        )

    def extract_diff(
        self,
        name: str,
        prev_e4m3: torch.Tensor,
        prev_ue8m0: torch.Tensor,
        new_e4m3: torch.Tensor,
        new_ue8m0: torch.Tensor,
    ) -> SplitMXFP8CarryDelta:
        """Compute carry-flip delta between two validated linear `vec32` states (CPU/test helper)."""
        p_d, p_s, p_sh = validate_linear_vec32_pair(prev_e4m3, prev_ue8m0, fp8_dtype_tag=self.fp8_dtype_tag)
        n_d, n_s, n_sh = validate_linear_vec32_pair(new_e4m3, new_ue8m0, fp8_dtype_tag=self.fp8_dtype_tag)
        if p_sh != n_sh:
            raise ValueError(f"Shape mismatch in extract_diff: {p_sh} vs {n_sh}.")
        return self.emit_from_masks(name, n_d, n_s, n_d != p_d, n_s != p_s)


def _dispatch_mxfp8_sync_hooks(
    hooks: Sequence[Callable[[int, dict[str, torch.Tensor]], None]] | None,
    weight_version: int | None,
    name: str,
    dst_e4m3: torch.Tensor,
    dst_ue8m0: torch.Tensor,
) -> None:
    if not hooks:
        return
    ver = 0 if weight_version is None else int(weight_version)
    synced = {name: dst_e4m3, f"{name}.scale": dst_ue8m0}
    for hook in hooks:
        hook(ver, synced)


def apply_split_mxfp8_carry_delta(
    dst_e4m3_u8: torch.Tensor,
    dst_ue8m0_u8: torch.Tensor,
    delta: SplitMXFP8CarryDelta,
    *,
    weight_version: int | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, dict[str, torch.Tensor]], None]] | None = None,
) -> None:
    """Apply a sparse linear `vec32` carry-flip delta in-place with strict bounds/NaN checks."""
    if delta.is_preswizzled or delta.layout != "linear_vec32":
        raise ValueError("Rejected non-linear or pre-swizzled SplitMXFP8CarryDelta.")
    validate_fp8_dtype_tag(delta.fp8_dtype_tag)
    d_u8, s_u8, shape = validate_linear_vec32_pair(dst_e4m3_u8, dst_ue8m0_u8, fp8_dtype_tag=delta.fp8_dtype_tag)
    if shape != delta.shape:
        raise ValueError(f"Target shape {shape} does not match delta shape {delta.shape}.")
    if bool((delta.scale_values == MXFP8_E8M0_NAN).any()):
        raise ValueError("Rejected delta containing reserved UE8M0 NaN byte (0xFF).")
    if delta.data_indices.numel() > 0:
        d_u8.reshape(-1).index_copy_(0, delta.data_indices.to(device=d_u8.device), delta.data_values.to(device=d_u8.device))
    if delta.scale_indices.numel() > 0:
        s_u8.reshape(-1).index_copy_(0, delta.scale_indices.to(device=s_u8.device), delta.scale_values.to(device=s_u8.device))
    if dst_e4m3_u8.data_ptr() != d_u8.data_ptr():
        dst_e4m3_u8.copy_(d_u8.view(dst_e4m3_u8.dtype))
    if dst_ue8m0_u8.data_ptr() != s_u8.data_ptr():
        dst_ue8m0_u8.copy_(s_u8)
    _dispatch_mxfp8_sync_hooks(post_inplace_sync_hooks, weight_version, delta.name, dst_e4m3_u8, dst_ue8m0_u8)


def transmit_carry_delta(delta: SplitMXFP8CarryDelta, transport: ByteScatterTransport) -> None:
    """Send sparse data and scale byte updates through any `ByteScatterTransport`."""
    if delta.data_indices.numel() > 0:
        transport.scatter_bytes(delta.name, delta.data_indices, delta.data_values, is_scale=False)
    if delta.scale_indices.numel() > 0:
        transport.scatter_bytes(delta.name, delta.scale_indices, delta.scale_values, is_scale=True)


__all__ = [
    "ByteScatterTransport",
    "MXFP8_E8M0_NAN",
    "SplitMXFP8CarryDelta",
    "SplitMXFP8CarryDeltaExtractor",
    "VEC32_BYTES_PER_PARAM",
    "VEC32_GROUP_SIZE",
    "apply_split_mxfp8_carry_delta",
    "transmit_carry_delta",
    "validate_fp8_dtype_tag",
    "validate_linear_vec32_pair",
]
