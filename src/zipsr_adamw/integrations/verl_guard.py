# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Thin veRL `F-PT-06` guard and zero-copy `SplitMXFP8CarryDeltaExtractor` bridge (`<= 120 L`)."""
from __future__ import annotations

import os
from collections.abc import Mapping

import torch

from ..sync.safetensors_stream import compute_canonical_weights_sha256
from ..sync.split_mxfp8_delta import SplitMXFP8CarryDelta, SplitMXFP8CarryDeltaExtractor


def validate_verl_vllm_sync(
    *,
    offload_group_size: int = 0,
    env: Mapping[str, str] | None = None,
) -> None:
    """Enforce `offload_group_size == 0` and `VLLM_RELOAD_MODE=direct` against `F-PT-06`."""
    if isinstance(offload_group_size, bool) or int(offload_group_size) != 0:
        raise ValueError(
            f"F-PT-06: veRL ZipSR weight sync requires offload_group_size == 0, got {offload_group_size!r}."
        )
    src_env = os.environ if env is None else env
    mode = str(src_env.get("VLLM_RELOAD_MODE", "direct")).strip().lower()
    if mode != "direct":
        raise ValueError(f"F-PT-06: veRL ZipSR requires VLLM_RELOAD_MODE='direct', got {mode!r}.")


def verify_verl_weights_sha256(
    train_weights: Mapping[str, torch.Tensor],
    rollout_weights: Mapping[str, torch.Tensor],
) -> str:
    """Fail-closed verify canonical `weights_sha256` across veRL actor and rollout weights."""
    exp_sha = compute_canonical_weights_sha256(train_weights)
    act_sha = compute_canonical_weights_sha256(rollout_weights)
    if exp_sha != act_sha:
        raise RuntimeError(f"veRL weights_sha256 mismatch: expected {exp_sha[:16]}, got {act_sha[:16]}.")
    return exp_sha


def extract_verl_split_mxfp8_delta(
    name: str,
    data_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    data_dirty_mask: torch.Tensor,
    scale_dirty_mask: torch.Tensor,
    *,
    fp8_dtype_tag: str = "e4m3fn",
    offload_group_size: int = 0,
    env: Mapping[str, str] | None = None,
) -> SplitMXFP8CarryDelta:
    """Zero-copy `SplitMXFP8CarryDeltaExtractor` entry guarded by `F-PT-06` checks."""
    validate_verl_vllm_sync(offload_group_size=offload_group_size, env=env)
    extractor = SplitMXFP8CarryDeltaExtractor(fp8_dtype_tag=fp8_dtype_tag)
    return extractor.emit_from_masks(name, data_u8, scale_u8, data_dirty_mask, scale_dirty_mask)


__all__ = [
    "extract_verl_split_mxfp8_delta",
    "validate_verl_vllm_sync",
    "verify_verl_weights_sha256",
]
