# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core internals for `ZipSRAdamW`."""
from __future__ import annotations
import importlib
from typing import Any
_EXPORTS: dict[str, str] = {
    "ArchProfile": ".grouping_policy", "GroupingPolicy": ".grouping_policy",
    "get_arch_profile": ".grouping_policy", "list_arch_profiles": ".grouping_policy",
    "register_arch_profile": ".grouping_policy", "ParamStepStats": ".runtime_hooks",
    "RuntimeAttachmentRegistry": ".runtime_hooks", "StagedParamTags": ".runtime_hooks",
    "StepContext": ".runtime_hooks", "StepControllerProtocol": ".runtime_hooks",
    "ZipSRPlugin": ".runtime_hooks", "SUPPORTED_MODES": ".schema",
    "ZIPSR_STATE_SCHEMA_VERSION": ".schema", "build_state_meta": ".schema",
    "deserialize_load_state_dict": ".schema", "migrate_v1_state_dict": ".schema",
    "serialize_state_dict": ".schema", "validate_group_hparams": ".schema",
    "validate_state_meta": ".schema", "apply_cautious_block128": ".step_cpu",
    "flush_fp32_foreach_bucket": ".step_cpu", "is_zero_lr": ".step_cpu",
    "step_fp32_state_param": ".step_cpu", "step_quant_cpu_or_eager": ".step_cpu",
    "writeback_bf16_policy": ".step_cpu",
}
__all__ = [
    "ArchProfile", "GroupingPolicy", "ParamStepStats", "RuntimeAttachmentRegistry",
    "SUPPORTED_MODES", "StagedParamTags", "StepContext", "StepControllerProtocol",
    "ZIPSR_STATE_SCHEMA_VERSION", "ZipSRPlugin", "apply_cautious_block128",
    "build_state_meta", "deserialize_load_state_dict", "flush_fp32_foreach_bucket",
    "get_arch_profile", "is_zero_lr", "list_arch_profiles", "migrate_v1_state_dict",
    "register_arch_profile", "serialize_state_dict", "step_fp32_state_param",
    "step_quant_cpu_or_eager", "validate_group_hparams", "validate_state_meta",
    "writeback_bf16_policy",
]
def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    val = getattr(importlib.import_module(mod_name, __name__), name)
    globals()[name] = val
    return val
def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
