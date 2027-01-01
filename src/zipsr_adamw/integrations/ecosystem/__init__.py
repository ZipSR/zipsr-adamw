# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lazy PEP 562 exports for Track A RL/surgery & Track B cloud ecosystem adapters."""
from __future__ import annotations
import importlib
from typing import Any
__all__ = [
    "LAMBDA_CANONICAL_LAUNCH_URL", "LASTKV_UPSTREAM_KNOWN_BUGS", "LASTKV_ZERO_WD_PATTERNS",
    "PRIME_RL_TARGET_VERSION", "PrimeRLModelExpressDeltaAdapter", "SKYRL_TRAIN_OPTIMIZER_MODULE",
    "STATUS_SILICON_VERIFIED", "STATUS_UPSTREAM_DRAFTED", "VimeSplitMXFP8DeltaBridge",
    "assert_lastkv_zero_weight_decay", "build_areal_fsdp_zipsr_optimizer",
    "build_lastkv_zipsr_param_overrides", "build_lastkv_zipsr_surgery_bundle",
    "build_nemo_automodel_optimizer_factory", "build_prime_rl_broadcast_config",
    "build_prime_rl_zipsr_optimizer", "build_sglang_generate_request_fields",
    "build_skyrl_train_zipsr_optimizer", "dispatch_areal_weight_update",
    "estimate_colocated_kv_cache_headroom", "open_immutable_sglang_request_guard",
    "parse_cloud_template_header", "resolve_vllm_checksum_provider", "should_flush_slime_cache",
    "step_prime_rl_delta_epilogue", "sync_nemo_rl_via_ipc_zmq", "sync_slime_weights_from_tensor",
    "validate_cloud_template_truthfulness", "validate_lambda_launch_contract",
    "validate_modal_template_ast", "validate_nemo_automodel_guards",
    "validate_skypilot_yaml_contract", "validate_vime_topology_constraints",
]
_MAP: dict[str, tuple[str, ...]] = {
    ".prime_rl": ("PRIME_RL_TARGET_VERSION", "PrimeRLModelExpressDeltaAdapter", "build_prime_rl_broadcast_config", "build_prime_rl_zipsr_optimizer", "step_prime_rl_delta_epilogue"),
    ".sglang_rl": ("build_areal_fsdp_zipsr_optimizer", "build_sglang_generate_request_fields", "dispatch_areal_weight_update", "estimate_colocated_kv_cache_headroom", "open_immutable_sglang_request_guard", "should_flush_slime_cache", "sync_slime_weights_from_tensor"),
    ".vime_skyrl": ("SKYRL_TRAIN_OPTIMIZER_MODULE", "VimeSplitMXFP8DeltaBridge", "build_skyrl_train_zipsr_optimizer", "resolve_vllm_checksum_provider", "validate_vime_topology_constraints"),
    ".nemo_rl": ("build_nemo_automodel_optimizer_factory", "sync_nemo_rl_via_ipc_zmq", "validate_nemo_automodel_guards"),
    ".lastkv": ("LASTKV_UPSTREAM_KNOWN_BUGS", "LASTKV_ZERO_WD_PATTERNS", "assert_lastkv_zero_weight_decay", "build_lastkv_zipsr_param_overrides", "build_lastkv_zipsr_surgery_bundle"),
    ".cloud_contracts": ("LAMBDA_CANONICAL_LAUNCH_URL", "STATUS_SILICON_VERIFIED", "STATUS_UPSTREAM_DRAFTED", "parse_cloud_template_header", "validate_cloud_template_truthfulness", "validate_lambda_launch_contract", "validate_modal_template_ast", "validate_skypilot_yaml_contract"),
}
def __getattr__(name: str) -> Any:
    for mod_name, symbols in _MAP.items():
        if name in symbols:
            val = getattr(importlib.import_module(mod_name, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
