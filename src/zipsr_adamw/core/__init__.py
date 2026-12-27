# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core internals for `ZipSRAdamW`."""
from __future__ import annotations
from .grouping_policy import (
    ArchProfile,
    GroupingPolicy,
    get_arch_profile,
    list_arch_profiles,
    register_arch_profile,
)
from .runtime_hooks import (
    ParamStepStats,
    RuntimeAttachmentRegistry,
    StagedParamTags,
    StepContext,
    StepControllerProtocol,
    ZipSRPlugin,
)
from .schema import (
    SUPPORTED_MODES,
    ZIPSR_STATE_SCHEMA_VERSION,
    build_state_meta,
    deserialize_load_state_dict,
    migrate_v1_state_dict,
    serialize_state_dict,
    validate_group_hparams,
    validate_state_meta,
)
from .step_cpu import (
    apply_cautious_block128,
    flush_fp32_foreach_bucket,
    is_zero_lr,
    step_fp32_state_param,
    step_quant_cpu_or_eager,
    writeback_bf16_policy,
)
__all__ = [
    "ArchProfile",
    "GroupingPolicy",
    "ParamStepStats",
    "RuntimeAttachmentRegistry",
    "SUPPORTED_MODES",
    "StagedParamTags",
    "StepContext",
    "StepControllerProtocol",
    "ZIPSR_STATE_SCHEMA_VERSION",
    "ZipSRPlugin",
    "apply_cautious_block128",
    "build_state_meta",
    "deserialize_load_state_dict",
    "flush_fp32_foreach_bucket",
    "get_arch_profile",
    "is_zero_lr",
    "list_arch_profiles",
    "migrate_v1_state_dict",
    "register_arch_profile",
    "serialize_state_dict",
    "step_fp32_state_param",
    "step_quant_cpu_or_eager",
    "validate_group_hparams",
    "validate_state_meta",
    "writeback_bf16_policy",
]
