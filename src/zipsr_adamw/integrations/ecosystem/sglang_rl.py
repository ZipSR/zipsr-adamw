# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`slime v0.4.0` & `AReaL v2.1.2` x `sglang v1.0.1` immutable session & weight-sync guards."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from ...optim import ZipSRAdamW
from ...runtime.builder import build_zipsr_adamw
from ...sync.bridges import (
    DerivedPackedWeightCache,
    SGLangImmutableVersionSession,
    notify_post_inplace_sync,
)
from ..miles.config_and_guards import estimate_miles_kv_cache_savings
from ..rlvr import open_sglang_rollout_version_session

SLIME_TARGET_VERSION: str = "0.4.0"
AREAL_TARGET_VERSION: str = "2.1.2"
SGLANG_TARGET_VERSION: str = "1.0.1"


def open_immutable_sglang_request_guard(
    branch_tag: str,
    head_ver: int,
    *,
    layout_sig_u64: int = 0,
    flexkv_enabled: bool = False,
    flexkv_namespace_isolated: bool = False,
) -> SGLangImmutableVersionSession:
    """Open an immutable per-request SGLang session preventing mid-request UAF (`sglang#49361`)."""
    return open_sglang_rollout_version_session(
        branch_tag,
        head_ver,
        layout_sig_u64=layout_sig_u64,
        flexkv_enabled=flexkv_enabled,
        flexkv_namespace_isolated=flexkv_namespace_isolated,
    )


def build_sglang_generate_request_fields(
    session: SGLangImmutableVersionSession,
    *,
    branch_tag: str,
    head_ver: int,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach immutable `cache_salt`/`extra_key` onto a SGLang `GenerateReqInput` payload."""
    session.assert_version(branch_tag, head_ver)
    out: dict[str, Any] = dict(extra_fields or ())
    for key in ("cache_salt", "extra_key"):
        existing = out.get(key)
        if existing is not None and str(existing) != session.cache_salt:
            raise RuntimeError(
                f"Cannot override immutable {key!r}: pinned {session.cache_salt!r}, got {existing!r}."
            )
    out["cache_salt"] = session.cache_salt
    out["extra_key"] = session.cache_salt
    return out


def should_flush_slime_cache(
    flush_cache_interval: int,
    weight_version: int,
    initial_weight_version: int = 0,
) -> bool:
    """Mirror `slime/utils/weight_sync.py::should_flush_cache` with fail-closed validation."""
    if isinstance(flush_cache_interval, bool) or not isinstance(flush_cache_interval, int) or flush_cache_interval <= 0:
        raise ValueError(f"flush_cache_interval must be a positive int, got {flush_cache_interval!r}.")
    if isinstance(weight_version, bool) or not isinstance(weight_version, int):
        raise ValueError(f"weight_version must be an int, got {weight_version!r}.")
    if isinstance(initial_weight_version, bool) or not isinstance(initial_weight_version, int):
        raise ValueError(f"initial_weight_version must be an int, got {initial_weight_version!r}.")
    if weight_version < initial_weight_version:
        raise ValueError(
            f"weight_version ({weight_version}) cannot precede initial_weight_version ({initial_weight_version})."
        )
    return ((weight_version - initial_weight_version) % flush_cache_interval) == 0


def sync_slime_weights_from_tensor(
    engine: Any,
    named_tensors: Sequence[tuple[str, torch.Tensor]],
    *,
    weight_version: int,
    flush_cache_interval: int = 1,
    initial_weight_version: int = 0,
    load_format: str | None = None,
    derived_cache: DerivedPackedWeightCache | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> dict[str, Any]:
    """Push `slime` tensor updates into SGLang, honor `should_flush_cache`, and refresh packed caches."""
    update_fn = getattr(engine, "update_weights_from_tensor", None)
    if not callable(update_fn):
        raise ValueError("SGLang engine must expose callable update_weights_from_tensor().")
    do_flush = should_flush_slime_cache(flush_cache_interval, weight_version, initial_weight_version)
    if do_flush:
        flush_fn = getattr(engine, "flush_cache", None)
        if callable(flush_fn):
            flush_fn()
    pairs = [(str(name), tensor) for name, tensor in named_tensors]
    if load_format is None:
        update_fn(pairs)
    else:
        update_fn(pairs, load_format=load_format)
    synced_map = dict(pairs)
    hooks: list[Callable[[int, Mapping[str, torch.Tensor]], None]] = list(post_inplace_sync_hooks or ())
    if derived_cache is not None:
        hooks.insert(0, derived_cache.on_inplace_sync)
    notify_post_inplace_sync(hooks, int(weight_version), synced_map)
    return {
        "weight_version": int(weight_version),
        "flushed_cache": do_flush,
        "synced_tensors": len(synced_map),
        "derived_cache_repacks": derived_cache.repack_count if derived_cache is not None else 0,
    }


def _extract_areal_hparams(ft_spec: Any, lr: float | None, weight_decay: float | None) -> tuple[float, float]:
    eff_lr = lr
    if eff_lr is None and ft_spec is not None:
        raw_lr = getattr(ft_spec, "lr", getattr(ft_spec, "initial_lr", None))
        if raw_lr is not None:
            eff_lr = float(raw_lr)
    eff_wd = weight_decay
    if eff_wd is None and ft_spec is not None:
        raw_wd = getattr(ft_spec, "weight_decay", None)
        if raw_wd is not None:
            eff_wd = float(raw_wd)
    return (1e-5 if eff_lr is None else float(eff_lr)), (0.01 if eff_wd is None else float(eff_wd))


def build_areal_fsdp_zipsr_optimizer(
    model: nn.Module,
    ft_spec: Any = None,
    *,
    mode: str = "bf16_sr_noeco",
    lr: float | None = None,
    weight_decay: float | None = None,
    **kwargs: Any,
) -> ZipSRAdamW:
    """Drop-in replacement for `AReaL` `FSDPEngine._create_optimizer(self, ft_spec)`."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
    eff_lr, eff_wd = _extract_areal_hparams(ft_spec, lr, weight_decay)
    extra = dict(kwargs)
    extra.setdefault("create_step_controller", False)
    return build_zipsr_adamw(model, mode=mode, lr=eff_lr, weight_decay=eff_wd, **extra).optimizer


def dispatch_areal_weight_update(
    engine: Any,
    meta: Any,
    *,
    weight_version: int | None = None,
    derived_cache: DerivedPackedWeightCache | None = None,
    synced_weights: Mapping[str, torch.Tensor] | None = None,
) -> str:
    """Route `AReaL` `FSDPEngine.update_weights(meta)` and refresh derived packed caches."""
    raw_type = getattr(meta, "type", meta.get("type") if isinstance(meta, Mapping) else None)
    route = str(raw_type or "").strip().lower()
    if route in ("xccl", "nccl", "distributed"):
        fn = getattr(engine, "update_weights_from_distributed", None)
        if not callable(fn):
            raise ValueError("AReaL engine missing callable update_weights_from_distributed(meta).")
        fn(meta)
        kind = "distributed"
    elif route == "disk":
        fn = getattr(engine, "_update_weights_from_disk", getattr(engine, "update_weights_from_disk", None))
        if not callable(fn):
            raise ValueError("AReaL engine missing callable _update_weights_from_disk(meta).")
        fn(meta)
        kind = "disk"
    else:
        raise ValueError(f"Unsupported AReaL WeightUpdateMeta.type={raw_type!r}; expected distributed/xccl/nccl/disk.")
    if derived_cache is not None:
        notify_post_inplace_sync([derived_cache.on_inplace_sync], weight_version, synced_weights or {})
    return kind


def estimate_colocated_kv_cache_headroom(params_per_gpu_billions: float) -> dict[str, Any]:
    """Return theoretical co-located KV headroom locked to `ESTIMATE_PENDING_SILICON`."""
    return estimate_miles_kv_cache_savings(params_per_gpu_billions)


__all__ = [
    "AREAL_TARGET_VERSION",
    "SGLANG_TARGET_VERSION",
    "SLIME_TARGET_VERSION",
    "build_areal_fsdp_zipsr_optimizer",
    "build_sglang_generate_request_fields",
    "dispatch_areal_weight_update",
    "estimate_colocated_kv_cache_headroom",
    "open_immutable_sglang_request_guard",
    "should_flush_slime_cache",
    "sync_slime_weights_from_tensor",
]
