# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""High-level `SplitMXFP8Tensor` delta adapters for vLLM & SGLang (`WBF-P4-1..4`)."""
from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import torch

from ..sync.split_mxfp8_delta import (
    VEC32_GROUP_SIZE,
    ByteScatterTransport,
    SplitMXFP8CarryDelta,
    SplitMXFP8CarryDeltaExtractor,
    transmit_carry_delta,
    validate_fp8_dtype_tag,
    validate_linear_vec32_pair,
)
from .split_mxfp8 import SplitMXFP8Tensor


def split_mxfp8_to_linear_vec32(
    tensor: SplitMXFP8Tensor,
    *,
    fp8_dtype_tag: str = "e4m3fn",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract linear `[N, K]` `uint8` E4M3 and `[N, K//32]` `uint8` `UE8M0` (no swizzle)."""
    validate_fp8_dtype_tag(fp8_dtype_tag)
    rows, cols = tensor.orig_shape
    if cols % VEC32_GROUP_SIZE != 0:
        raise ValueError(f"Linear vec32 export requires K % {VEC32_GROUP_SIZE} == 0, got K={cols}.")
    data_u8 = tensor.e4m3_data[:rows, :cols].contiguous().view(torch.uint8)
    # Expand isotropic 32x32 shared tile scale to linear [N, K // 32] without 128x4 swizzle.
    scale_2d = tensor.shared_ue8m0.repeat_interleave(tensor.tile_dim, dim=0)
    scale_lin = scale_2d[:rows, : cols // VEC32_GROUP_SIZE].contiguous()
    return validate_linear_vec32_pair(data_u8, scale_lin, fp8_dtype_tag=fp8_dtype_tag)[:2]


def emit_split_mxfp8_delta_from_masks(
    name: str,
    tensor: SplitMXFP8Tensor,
    data_dirty_mask: torch.Tensor,
    scale_dirty_mask: torch.Tensor,
    *,
    fp8_dtype_tag: str = "e4m3fn",
) -> SplitMXFP8CarryDelta:
    """Convert `SplitMXFP8Tensor` to linear `vec32` and emit carry-flip sparse delta."""
    data_u8, scale_u8 = split_mxfp8_to_linear_vec32(tensor, fp8_dtype_tag=fp8_dtype_tag)
    extractor = SplitMXFP8CarryDeltaExtractor(fp8_dtype_tag=fp8_dtype_tag)
    return extractor.emit_from_masks(name, data_u8, scale_u8, data_dirty_mask, scale_dirty_mask)


def _accepts_weight_version(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    for param in params:
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "weight_version" and param.kind != inspect.Parameter.POSITIONAL_ONLY:
            return True
    return False


class VLLMSplitMXFP8DeltaAdapter:
    """Push linear `vec32` carry-flip deltas to a vLLM duck engine and invoke `finish_weight_update()`."""

    def __init__(
        self,
        engine: Any,
        transport: ByteScatterTransport,
        *,
        arch_hint: str = "",
        fp8_dtype_tag: str = "e4m3fn",
    ) -> None:
        if "gfx942" in str(arch_hint).lower() and "fnuz" in str(fp8_dtype_tag).lower():
            raise ValueError("CDNA3 gfx942 e4m3fnuz cannot be routed via IEEE e4m3fn delta adapter.")
        self.fp8_dtype_tag = validate_fp8_dtype_tag(fp8_dtype_tag)
        finish_fn = getattr(engine, "finish_weight_update", None)
        if not callable(finish_fn):
            raise ValueError("vLLM engine must expose callable finish_weight_update() for safe delta sync.")
        self.engine = engine
        self.transport = transport
        self.sync_count: int = 0
        self.last_weight_version: int = -1
        self.ignored_stale_versions: int = 0

    @staticmethod
    def _invoke_finish(engine: Any, weight_version: int | None) -> None:
        if weight_version is not None and _accepts_weight_version(engine.finish_weight_update):
            engine.finish_weight_update(weight_version=int(weight_version))
        else:
            engine.finish_weight_update()

    def _finish_engine_with_retry(
        self, weight_version: int | None, max_retries: int, backoff_s: float
    ) -> None:
        import time

        retries = max(0, int(max_retries))
        for attempt in range(retries + 1):
            try:
                self._invoke_finish(self.engine, weight_version)
                return
            except Exception:
                if attempt >= retries:
                    raise
                if backoff_s > 0.0:
                    time.sleep(float(backoff_s) * (2**attempt))

    def sync_deltas(
        self,
        deltas: Sequence[SplitMXFP8CarryDelta],
        *,
        weight_version: int | None = None,
        max_retries: int = 2,
        backoff_s: float = 0.0,
    ) -> int:
        """Scatter sparse carry-flip deltas with monotonic `weight_version` idempotency and retry."""
        if weight_version is not None:
            if isinstance(weight_version, bool) or int(weight_version) < 0:
                raise ValueError(f"weight_version must be a non-negative int, got {weight_version!r}.")
            if int(weight_version) <= self.last_weight_version:
                self.ignored_stale_versions += 1
                return self.sync_count
        for delta in deltas:
            transmit_carry_delta(delta, self.transport)
        self._finish_engine_with_retry(weight_version, max_retries, backoff_s)
        if weight_version is not None:
            self.last_weight_version = int(weight_version)
        self.sync_count += 1
        return self.sync_count


class SGLangSplitMXFP8Guard:
    """Fail-closed / full-reload fallback guard for SGLang quantized rollout engines."""

    def __init__(self, *, allow_fallback: bool = True) -> None:
        self.allow_fallback = bool(allow_fallback)

    def check_sync_route(
        self,
        *,
        online_quant: bool = False,
        eplb_enabled: bool = False,
        aiter_enabled: bool = False,
        fp8_dtype_tag: str = "e4m3fn",
        is_preswizzled: bool = False,
    ) -> tuple[str, str]:
        """Return `('sparse_delta', 'ok')` or `('full_reload', reason)` (or raise if strict)."""
        reason: str | None = None
        if "e4m3fnuz" in str(fp8_dtype_tag).lower():
            reason = "cdna3_e4m3fnuz_mismatch"
        elif is_preswizzled:
            reason = "preswizzled_layout_unsupported"
        elif online_quant:
            reason = "online_quant_repack_active"
        elif eplb_enabled:
            reason = "eplb_slot_permutation_active"
        elif aiter_enabled:
            reason = "aiter_layout_active"

        if reason is None:
            return "sparse_delta", "ok"
        if not self.allow_fallback:
            raise ValueError(f"SGLang sparse Split-MXFP8 delta rejected: {reason}.")
        return "full_reload", reason


__all__ = [
    "SGLangSplitMXFP8Guard",
    "VLLMSplitMXFP8DeltaAdapter",
    "emit_split_mxfp8_delta_from_masks",
    "split_mxfp8_to_linear_vec32",
]
