# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Thin OpenRLHF `F-PT-06` guard (`<= 120 L`, zero framework imports, `WBF-POL-01`)."""
from __future__ import annotations

import inspect
import os
from collections.abc import Mapping
from typing import Any

import torch

from ..sync.safetensors_stream import compute_canonical_weights_sha256


def validate_openrlhf_vllm_sync(
    *,
    offload_group_size: int = 0,
    env: Mapping[str, str] | None = None,
    engine: Any | None = None,
) -> None:
    """Enforce `offload_group_size == 0` and `VLLM_RELOAD_MODE=direct` against `F-PT-06`."""
    if isinstance(offload_group_size, bool) or int(offload_group_size) != 0:
        raise ValueError(
            f"F-PT-06: OpenRLHF ZipSR weight sync requires offload_group_size == 0, got {offload_group_size!r}."
        )
    src_env = os.environ if env is None else env
    mode = str(src_env.get("VLLM_RELOAD_MODE", "direct")).strip().lower()
    if mode != "direct":
        raise ValueError(
            f"F-PT-06: OpenRLHF ZipSR requires VLLM_RELOAD_MODE='direct', got {mode!r}."
        )
    if engine is not None and not callable(getattr(engine, "finish_weight_update", None)):
        raise ValueError("OpenRLHF engine must expose callable finish_weight_update().")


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


def finalize_openrlhf_weight_sync(
    engine: Any,
    train_weights: Mapping[str, torch.Tensor],
    rollout_weights: Mapping[str, torch.Tensor],
    *,
    weight_version: int | None = None,
    offload_group_size: int = 0,
    env: Mapping[str, str] | None = None,
) -> str:
    """Invoke `finish_weight_update()` and fail-closed verify canonical `weights_sha256`."""
    validate_openrlhf_vllm_sync(offload_group_size=offload_group_size, env=env, engine=engine)
    if weight_version is not None and _accepts_weight_version(engine.finish_weight_update):
        engine.finish_weight_update(weight_version=int(weight_version))
    else:
        engine.finish_weight_update()
    exp_sha = compute_canonical_weights_sha256(train_weights)
    act_sha = compute_canonical_weights_sha256(rollout_weights)
    if exp_sha != act_sha:
        raise RuntimeError(f"OpenRLHF weights_sha256 mismatch: expected {exp_sha[:16]}, got {act_sha[:16]}.")
    return exp_sha


__all__ = ["finalize_openrlhf_weight_sync", "validate_openrlhf_vllm_sync"]
