# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lazy PEP 562 exports for optional `Miles` + `SGLang` RL integration (zero eager deps)."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AnchorFullSyncRequired", "MILES_NATIVE_BPP", "MilesBF16SparseDelta", "MilesDeltaBridge",
    "MilesDeltaTransportCallback", "MilesZipSRConfig", "MilesZipSRPlugin",
    "apply_bf16_sparse_delta_inplace", "apply_split_mxfp8_delta_inplace",
    "assert_colocate_state_device_homogeneous", "build_miles_delta_protocol",
    "build_miles_zipsr_config", "estimate_miles_kv_cache_savings", "is_r3_router_param",
    "pack_bf16_delta_from_buffers", "pack_bf16_delta_or_dense_fallback",
    "pack_split_mxfp8_delta", "probe_sglang_capabilities", "validate_sync_epoch_and_digest",
]

_MAP: dict[str, tuple[str, ...]] = {
    ".config_and_guards": (
        "MILES_NATIVE_BPP", "MilesZipSRConfig", "assert_colocate_state_device_homogeneous",
        "build_miles_zipsr_config", "estimate_miles_kv_cache_savings",
        "probe_sglang_capabilities", "validate_sync_epoch_and_digest",
    ),
    ".optimizer_plugin": ("MilesZipSRPlugin", "is_r3_router_param"),
    ".rdma_delta_bridge": (
        "AnchorFullSyncRequired", "MilesBF16SparseDelta", "MilesDeltaBridge",
        "MilesDeltaTransportCallback", "apply_bf16_sparse_delta_inplace",
        "apply_split_mxfp8_delta_inplace", "build_miles_delta_protocol",
        "pack_bf16_delta_from_buffers", "pack_bf16_delta_or_dense_fallback", "pack_split_mxfp8_delta",
    ),
}


def __getattr__(name: str) -> Any:
    for mod_name, symbols in _MAP.items():
        if name in symbols:
            val = getattr(importlib.import_module(mod_name, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
