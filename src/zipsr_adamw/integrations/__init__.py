# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Framework integration adapters (lazy PEP 562; zero staging refs)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AccelerateZipSRBridge", "FP8EpilogueHandle", "FP8EpilogueTarget", "FlattenedTensorMetadata", "LeRobotHostEMA",
    "MuonWithZipSRAux", "SUPPORTED_FP8_EPILOGUE_MODES", "SUPPORTED_TARGET_EMA_MODES", "TargetEMAEpilogueHandle", "TargetEMAEpilogueTarget",
    "ZipSRFlattenedTensorBucket", "ZipSRLeRobotOptimizer", "ZipSROptimizerFactory", "ZipSRTRLConfig", "ZipSRTailSwitchCallback",
    "ZipSRTitanConfig", "ZipSRTitanOptimizer", "ZipSRTrainerMixin", "ZipSRVerlAdamW", "ZipSRWeightSync", "ZipSRMuon",
    "attach_target_encoder_ema_epilogue", "attach_te_fp8_epilogue", "attach_torchao_fp8_epilogue", "build_lerobot_zipsr_bundle", "build_verl_tier0_config",
    "compute_chunked_ce_loss", "default_moe_weight_mapper", "invalidate_te_fp8_targets", "make_precomputed_fp8_weight_cls", "make_zipsr_factory",
    "make_zipsr_grpo_trainer_cls", "make_zipsr_sft_trainer_cls", "newton_schulz_5", "quantize_mxfp8_ue8m0_dual_ref", "quantize_mxfp8_ue8m0_rowwise_ref",
    "register_lerobot_zipsr_optimizer", "resolve_base_and_lm_head", "split_muon_and_zipsr_param_groups", "sr_cast_fp32_to_bf16", "tag_lerobot_policy_for_zipsr",
    "tag_verl_model_for_zipsr", "unfreeze_lerobot_stage", "verl_chunked_logps_entropy",
]  # fmt: skip

_MAP = {
    ".lerobot": frozenset({"LeRobotHostEMA", "ZipSRLeRobotOptimizer", "build_lerobot_zipsr_bundle", "register_lerobot_zipsr_optimizer", "tag_lerobot_policy_for_zipsr", "unfreeze_lerobot_stage"}),
    ".muon": frozenset({"MuonWithZipSRAux", "ZipSRMuon", "newton_schulz_5", "split_muon_and_zipsr_param_groups"}),
    ".rlvr": frozenset({"ZipSRTRLConfig", "ZipSRVerlAdamW", "build_verl_tier0_config", "make_zipsr_grpo_trainer_cls", "make_zipsr_sft_trainer_cls", "tag_verl_model_for_zipsr", "verl_chunked_logps_entropy"}),
    ".trainers": frozenset({"AccelerateZipSRBridge", "ZipSROptimizerFactory", "ZipSRTailSwitchCallback", "ZipSRTitanConfig", "ZipSRTitanOptimizer", "ZipSRTrainerMixin", "compute_chunked_ce_loss", "make_zipsr_factory", "resolve_base_and_lm_head"}),
    "..runtime.fp8_cache": frozenset({"FP8EpilogueHandle", "FP8EpilogueTarget", "attach_torchao_fp8_epilogue", "make_precomputed_fp8_weight_cls"}),
    "..runtime.fp8_te": frozenset({"attach_te_fp8_epilogue", "invalidate_te_fp8_targets"}),
    "..runtime.target_ema": frozenset({"TargetEMAEpilogueHandle", "TargetEMAEpilogueTarget", "attach_target_encoder_ema_epilogue"}),
    "..kernels.epilogue_fp8": frozenset({"SUPPORTED_FP8_EPILOGUE_MODES", "quantize_mxfp8_ue8m0_dual_ref", "quantize_mxfp8_ue8m0_rowwise_ref"}),
    "..kernels.epilogue_delta_ema": frozenset({"SUPPORTED_TARGET_EMA_MODES"}),
    "..sync.bucket": frozenset({"FlattenedTensorMetadata", "ZipSRFlattenedTensorBucket"}),
    "..sync.bridges": frozenset({"default_moe_weight_mapper", "sr_cast_fp32_to_bf16"}),
    "..sync.rlvr": frozenset({"ZipSRWeightSync"}),
}  # fmt: skip


def __getattr__(name: str) -> Any:
    for mod, names in _MAP.items():
        if name in names:
            val = getattr(importlib.import_module(mod, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
