# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Framework integration adapters (lazy PEP 562; zero staging refs)."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AccelerateZipSRBridge", "FP8EpilogueHandle", "FP8EpilogueTarget", "FlattenedTensorMetadata", "GroupedExpert3DAdapter", "LeRobotHostEMA",
    "MuonWithZipSRAux", "SUPPORTED_FP8_EPILOGUE_MODES", "SUPPORTED_TARGET_EMA_MODES", "TargetEMAEpilogueHandle", "TargetEMAEpilogueTarget",
    "ZipSRFlattenedTensorBucket", "ZipSRLeRobotOptimizer", "ZipSROptimizerFactory", "ZipSRTRLConfig", "ZipSRTailSwitchCallback",
    "ZipSRTrainerMixin", "ZipSRVerlAdamW", "ZipSRWeightSync", "ZipSRMuon", "ZipSRAxolotlPlugin",
    "attach_target_encoder_ema_epilogue", "attach_torchao_fp8_epilogue", "attach_zipsr_fullft", "build_grouped_mm_view", "build_lerobot_zipsr_bundle", "build_llamafactory_zipsr_optimizer", "build_verl_tier0_config",
    "compute_chunked_ce_loss", "default_moe_weight_mapper", "make_precomputed_fp8_weight_cls", "make_zipsr_factory",
    "make_zipsr_grpo_trainer_cls", "make_zipsr_sft_trainer_cls", "newton_schulz_5", "quantize_mxfp8_ue8m0_dual_ref", "quantize_mxfp8_ue8m0_rowwise_ref",
    "register_lerobot_zipsr_optimizer", "register_llamafactory_v1_plugin", "resolve_base_and_lm_head", "split_muon_and_zipsr_param_groups", "sr_cast_fp32_to_bf16", "step_grouped_moe3d_polar_masked", "tag_lerobot_policy_for_zipsr",
    "tag_verl_model_for_zipsr", "unfreeze_lerobot_stage", "verl_chunked_logps_entropy",
]  # fmt: skip
_MAP = {
    ".lerobot": frozenset({"LeRobotHostEMA", "ZipSRLeRobotOptimizer", "build_lerobot_zipsr_bundle", "register_lerobot_zipsr_optimizer", "tag_lerobot_policy_for_zipsr", "unfreeze_lerobot_stage"}),
    ".moe_grouped": frozenset({"GroupedExpert3DAdapter", "build_grouped_mm_view", "step_grouped_moe3d_polar_masked"}),
    ".muon": frozenset({"MuonWithZipSRAux", "ZipSRMuon", "newton_schulz_5", "split_muon_and_zipsr_param_groups"}),
    ".rlvr": frozenset({"ZipSRTRLConfig", "ZipSRVerlAdamW", "build_verl_tier0_config", "make_zipsr_grpo_trainer_cls", "make_zipsr_sft_trainer_cls", "tag_verl_model_for_zipsr", "verl_chunked_logps_entropy"}),
    ".trainers": frozenset({"AccelerateZipSRBridge", "ZipSRAxolotlPlugin", "ZipSROptimizerFactory", "ZipSRTailSwitchCallback", "ZipSRTrainerMixin", "attach_zipsr_fullft", "build_llamafactory_zipsr_optimizer", "compute_chunked_ce_loss", "make_zipsr_factory", "register_llamafactory_v1_plugin", "resolve_base_and_lm_head"}),
    "..runtime.epilogue_plugins": frozenset({"FP8EpilogueHandle", "FP8EpilogueTarget", "TargetEMAEpilogueHandle", "TargetEMAEpilogueTarget", "attach_target_encoder_ema_epilogue", "attach_torchao_fp8_epilogue", "make_precomputed_fp8_weight_cls"}),
    "..kernels.epilogue_fp8": frozenset({"SUPPORTED_FP8_EPILOGUE_MODES", "quantize_mxfp8_ue8m0_dual_ref", "quantize_mxfp8_ue8m0_rowwise_ref"}),
    "..kernels.epilogue_delta_ema": frozenset({"SUPPORTED_TARGET_EMA_MODES"}),
    "..sync.bridges": frozenset({"FlattenedTensorMetadata", "ZipSRFlattenedTensorBucket", "default_moe_weight_mapper", "sr_cast_fp32_to_bf16"}),
    "..sync.rlvr": frozenset({"ZipSRWeightSync"}),
}  # fmt: skip
def __getattr__(name: str) -> Any:
    for mod, names in _MAP.items():
        if name in names:
            val = getattr(importlib.import_module(mod, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
