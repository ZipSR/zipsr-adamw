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
"""Runtime orchestration, builder, presets, DMA, FP8 caches, and EMA."""

from __future__ import annotations

from .builder import ZipSRBundle, build_zipsr_adamw, unfreeze_module_for_zipsr
from .fp8_cache import FP8EpilogueTarget, attach_te_fp8_epilogue, attach_torchao_fp8_epilogue
from .grad_guard import NonFiniteGradGuard
from .grad_pipeline import GradPipeline
from .host_dma import AsyncDMAEngine, HostMemoryBudget, PinnedSlabArena
from .presets import PRESET_CONFIGS, build_zipsr_preset
from .rlvr_sync import ZipSRWeightSync, default_moe_weight_mapper, sr_cast_fp32_to_bf16
from .target_ema import TargetEMAEpilogueHandle, attach_target_encoder_ema_epilogue
from .tensor_bucket import FlattenedTensorMetadata, ZipSRFlattenedTensorBucket

__all__ = [
    "AsyncDMAEngine",
    "FP8EpilogueTarget",
    "FlattenedTensorMetadata",
    "GradPipeline",
    "HostMemoryBudget",
    "NonFiniteGradGuard",
    "PRESET_CONFIGS",
    "PinnedSlabArena",
    "TargetEMAEpilogueHandle",
    "ZipSRBundle",
    "ZipSRFlattenedTensorBucket",
    "ZipSRWeightSync",
    "attach_target_encoder_ema_epilogue",
    "attach_te_fp8_epilogue",
    "attach_torchao_fp8_epilogue",
    "build_zipsr_adamw",
    "build_zipsr_preset",
    "default_moe_weight_mapper",
    "sr_cast_fp32_to_bf16",
    "unfreeze_module_for_zipsr",
]
