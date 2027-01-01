# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`vime v0.4.0` & `SkyRL skyrl-v0.5.0` x `vllm v0.36.0` Split-MXFP8 & KV-salt bridge."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn

from ...optim import ZipSRAdamW
from ...runtime.builder import build_zipsr_adamw
from ...sync.branch_table import format_vllm_cache_salt
from ...sync.bridges import (
    DeviceBlake3ChecksumProvider,
    FullTensorSHA256ChecksumProvider,
    WeightChecksumProvider,
    resolve_weight_checksum_provider,
    verify_weights_checksum,
)
from ...sync.split_mxfp8_delta import (
    ByteScatterTransport,
    SplitMXFP8CarryDeltaExtractor,
    validate_fp8_dtype_tag,
)
from ..split_mxfp8 import SplitMXFP8Tensor
from ..split_mxfp8_bridge import VLLMSplitMXFP8DeltaAdapter, emit_split_mxfp8_delta_from_masks

VIME_TARGET_VERSION: str = "0.4.0"
SKYRL_TARGET_VERSION: str = "skyrl-v0.5.0"
VLLM_TARGET_VERSION: str = "0.36.0"
SKYRL_TRAIN_OPTIMIZER_MODULE: str = "skyrl.backends.skyrl_train.distributed.megatron.optimizer"
_QUANT_PRECISIONS: frozenset[str] = frozenset({"fp8", "mxfp8", "split_mxfp8"})


def _find_engine_blake3_fn(engine: Any) -> Callable[[Mapping[str, torch.Tensor]], bytes | bytearray | str] | None:
    if engine is None:
        return None
    for attr in ("compute_weights_blake3_256", "blake3_256_weights"):
        fn = getattr(engine, attr, None)
        if callable(fn):
            return fn
    return None


def resolve_vllm_checksum_provider(
    engine: Any = None,
    *,
    hash_algorithm: Literal["sha256", "blake3"] = "sha256",
    blake3_fn: Callable[[Mapping[str, torch.Tensor]], bytes | bytearray | str] | None = None,
    provider: WeightChecksumProvider | None = None,
) -> WeightChecksumProvider:
    """Resolve full-tensor checksum provider (`vllm#76838`, default `'sha256'`, opt-in `'blake3'`)."""
    if provider is not None:
        return resolve_weight_checksum_provider(engine, provider=provider)
    alg = str(hash_algorithm).strip().lower()
    if alg == "sha256":
        return FullTensorSHA256ChecksumProvider()
    if alg == "blake3":
        fn = blake3_fn if blake3_fn is not None else _find_engine_blake3_fn(engine)
        if fn is not None:
            return DeviceBlake3ChecksumProvider(fn)
        raise ValueError(
            "hash_algorithm='blake3' requires blake3_fn or engine.compute_weights_blake3_256; "
            "refusing silent downgrade or sampled checksum."
        )
    raise ValueError(f"Unsupported hash_algorithm={hash_algorithm!r}; expected 'sha256' or 'blake3'.")


def validate_vime_topology_constraints(
    *,
    pipeline_parallel_size: int = 1,
    eplb_enabled: bool = False,
    colocated: bool = False,
    mxfp8_bridge_enabled: bool = True,
    weight_precision: str = "split_mxfp8",
    fp8_dtype_tag: str = "e4m3fn",
) -> None:
    """Fail-closed enforcement of `vime v0.4.0` upstream limits and IEEE `e4m3fn` isolation."""
    prec = str(weight_precision).strip().lower()
    if prec in _QUANT_PRECISIONS or "fnuz" in str(fp8_dtype_tag).lower():
        validate_fp8_dtype_tag(fp8_dtype_tag)
    if isinstance(pipeline_parallel_size, bool) or int(pipeline_parallel_size) != 1:
        raise ValueError(
            f"vime v0.4.0 sparse delta sync requires pipeline_parallel_size == 1, got {pipeline_parallel_size!r}."
        )
    if eplb_enabled:
        raise ValueError("vime v0.4.0 sparse delta sync forbids eplb_enabled=True.")
    if colocated:
        raise ValueError("vime v0.4.0 sparse delta sync supports non-colocated deployments only (colocated=False).")
    if prec in _QUANT_PRECISIONS and not mxfp8_bridge_enabled:
        raise ValueError(
            "vime v0.4.0 does not natively support FP8/MXFP8 delta sync; "
            "enable VimeSplitMXFP8DeltaBridge (mxfp8_bridge_enabled=True)."
        )


class VimeSplitMXFP8DeltaBridge:
    """Augment `vime v0.4.0` with linear `1x32 vec32` Split-MXFP8 deltas, `#73201` salt, and `#76838` checks."""

    def __init__(
        self,
        engine: Any,
        transport: ByteScatterTransport,
        *,
        branch_tag: str = "main",
        layout_sig_u64: int = 0,
        fp8_dtype_tag: str = "e4m3fn",
        hash_algorithm: Literal["sha256", "blake3"] = "sha256",
        blake3_fn: Callable[[Mapping[str, torch.Tensor]], bytes | bytearray | str] | None = None,
        checksum_provider: WeightChecksumProvider | None = None,
        pipeline_parallel_size: int = 1,
        eplb_enabled: bool = False,
        colocated: bool = False,
        post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
    ) -> None:
        validate_vime_topology_constraints(
            pipeline_parallel_size=pipeline_parallel_size,
            eplb_enabled=eplb_enabled,
            colocated=colocated,
            mxfp8_bridge_enabled=True,
            weight_precision="split_mxfp8",
            fp8_dtype_tag=fp8_dtype_tag,
        )
        prov = resolve_vllm_checksum_provider(
            engine,
            hash_algorithm=hash_algorithm,
            blake3_fn=blake3_fn,
            provider=checksum_provider,
        )
        self.engine = engine
        self.extractor = SplitMXFP8CarryDeltaExtractor(fp8_dtype_tag=fp8_dtype_tag)
        self.adapter = VLLMSplitMXFP8DeltaAdapter(
            engine,
            transport,
            fp8_dtype_tag=fp8_dtype_tag,
            branch_tag=branch_tag,
            layout_sig_u64=layout_sig_u64,
            checksum_provider=prov,
            post_inplace_sync_hooks=post_inplace_sync_hooks,
        )
        self.host_snapshot_bytes: int = 0

    def cache_salt_for_version(self, weight_version: int) -> str:
        """Encode `(branch_tag, weight_version, layout_sig_u64)` into vLLM `cache_salt` (`#73201`)."""
        return format_vllm_cache_salt(
            self.adapter.branch_tag, int(weight_version), self.adapter.layout_sig_u64
        )

    def emit_and_sync(
        self,
        name: str,
        tensor: SplitMXFP8Tensor,
        data_dirty_mask: torch.Tensor,
        scale_dirty_mask: torch.Tensor,
        *,
        weight_version: int,
        train_weights: Mapping[str, torch.Tensor] | None = None,
        rollout_weights: Mapping[str, torch.Tensor] | None = None,
        use_cache_salt: bool = True,
    ) -> dict[str, Any]:
        """Emit linear `vec32` carry-flip delta, sync via vLLM adapter, verify checksum, and guard prefix KV."""
        delta = emit_split_mxfp8_delta_from_masks(
            name, tensor, data_dirty_mask, scale_dirty_mask, fp8_dtype_tag=self.adapter.fp8_dtype_tag
        )
        self.adapter.sync_deltas([delta], weight_version=weight_version, synced_weights=rollout_weights)
        digests: tuple[str, str] | None = None
        if train_weights is not None and rollout_weights is not None:
            digests = verify_weights_checksum(
                train_weights,
                rollout_weights,
                provider=self.adapter.checksum_provider,
                engine=self.engine,
            )
        prefix_reset = False
        if not use_cache_salt:
            reset_fn = getattr(self.engine, "reset_prefix_cache", None)
            if callable(reset_fn):
                reset_fn(reset_running_requests=True)
                prefix_reset = True
        return {
            "weight_version": int(weight_version),
            "cache_salt": self.cache_salt_for_version(weight_version),
            "checksum_algorithm": self.adapter.checksum_provider.algorithm,
            "verified_digest": digests[0] if digests is not None else None,
            "host_snapshot_bytes": 0,
            "payload_bytes": delta.payload_bytes(),
            "reset_prefix_cache_called": prefix_reset,
        }


def build_skyrl_train_zipsr_optimizer(
    model: nn.Module,
    *,
    lr: float = 1e-5,
    weight_decay: float = 0.01,
    offload_to_disk: bool = False,
    skyrl_module_path: str = SKYRL_TRAIN_OPTIMIZER_MODULE,
    **kwargs: Any,
) -> ZipSRAdamW:
    """Build pure-VRAM `ZipSRAdamW` anchored to `SkyRL skyrl-v0.5.0` `skyrl.backends.skyrl_train.*`."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
    mod_norm = str(skyrl_module_path).strip()
    if "skyrl-train" in mod_norm or not mod_norm.startswith("skyrl.backends.skyrl_train"):
        raise ValueError(
            f"Unsupported SkyRL module path {skyrl_module_path!r}; legacy 'skyrl-train/' was removed in "
            f"{SKYRL_TARGET_VERSION}, use '{SKYRL_TRAIN_OPTIMIZER_MODULE}'."
        )
    if offload_to_disk:
        raise ValueError("offload_to_disk=True conflicts with pure-VRAM 3.0625 B/p ZipSRAdamW.")
    extra = dict(kwargs)
    extra.setdefault("create_step_controller", False)
    return build_zipsr_adamw(model, lr=float(lr), weight_decay=float(weight_decay), **extra).optimizer


__all__ = [
    "SKYRL_TARGET_VERSION",
    "SKYRL_TRAIN_OPTIMIZER_MODULE",
    "VIME_TARGET_VERSION",
    "VLLM_TARGET_VERSION",
    "VimeSplitMXFP8DeltaBridge",
    "build_skyrl_train_zipsr_optimizer",
    "resolve_vllm_checksum_provider",
    "validate_vime_topology_constraints",
]
