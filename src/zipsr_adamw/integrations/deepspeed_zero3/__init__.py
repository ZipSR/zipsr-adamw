# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lazy exports for zero-fork `DeepSpeed ZeRO-3` integration (zero eager `import deepspeed`)."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "MIN_DEEPSPEED_VERSION", "ZipSRDeepSpeedOptimizer", "ZipSRDeepSpeedZero3Bridge",
    "apply_openrlhf_zipsr_ds_policy", "assert_zero_copy_alias", "build_zipsr_ds_config",
    "classify_zero3_param", "export_zero3_bf16_safetensors", "make_zipsr_ds_optimizer",
    "reshard_4bit_state", "reshard_4bit_state_direct", "route_axolotl_zipsr_ds",
    "route_llamafactory_zipsr_ds", "validate_deepspeed_version",
    "validate_muon_dion_zero3_route", "validate_rocm_no_jit", "validate_zero3_ds_config",
]

_MAP: dict[str, tuple[str, ...]] = {
    ".version_guards": (
        "MIN_DEEPSPEED_VERSION", "assert_zero_copy_alias", "validate_deepspeed_version",
        "validate_rocm_no_jit", "validate_zero3_ds_config",
    ),
    ".partition_bridge": ("ZipSRDeepSpeedZero3Bridge", "classify_zero3_param"),
    ".optimizer_wrapper": (
        "ZipSRDeepSpeedOptimizer", "apply_openrlhf_zipsr_ds_policy", "build_zipsr_ds_config",
        "make_zipsr_ds_optimizer", "route_axolotl_zipsr_ds", "route_llamafactory_zipsr_ds",
    ),
    ".ckpt_reshard": (
        "export_zero3_bf16_safetensors", "reshard_4bit_state",
        "reshard_4bit_state_direct", "validate_muon_dion_zero3_route",
    ),
}


def __getattr__(name: str) -> Any:
    for mod_name, symbols in _MAP.items():
        if name in symbols:
            val = getattr(importlib.import_module(mod_name, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
