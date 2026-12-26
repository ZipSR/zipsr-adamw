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
"""Runtime orchestration, builder, presets, DMA, FP8 caches, and EMA (lazy PEP 562)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AsyncDMAEngine", "FP8EpilogueTarget", "GradPipeline", "HostMemoryBudget",
    "NonFiniteGradGuard", "PRESET_CONFIGS", "PinnedSlabArena", "TargetEMAEpilogueHandle",
    "ZipSRBundle", "attach_target_encoder_ema_epilogue", "attach_te_fp8_epilogue",
    "attach_torchao_fp8_epilogue", "build_zipsr_adamw", "build_zipsr_preset",
    "unfreeze_module_for_zipsr", "attach_nonfinite_grad_guard",
]  # fmt: skip

_MAP = {
    ".builder": frozenset({"ZipSRBundle", "build_zipsr_adamw", "unfreeze_module_for_zipsr"}),
    ".fp8_cache": frozenset({"FP8EpilogueTarget", "attach_torchao_fp8_epilogue"}),
    ".fp8_te": frozenset({"attach_te_fp8_epilogue", "invalidate_te_fp8_targets"}),
    ".grad_pipeline": frozenset({"GradPipeline", "NonFiniteGradGuard", "attach_nonfinite_grad_guard"}),
    ".host_dma": frozenset({"AsyncDMAEngine", "HostMemoryBudget", "PinnedSlabArena"}),
    ".presets": frozenset({"PRESET_CONFIGS", "build_zipsr_preset"}),
    ".target_ema": frozenset({"TargetEMAEpilogueHandle", "attach_target_encoder_ema_epilogue"}),
}  # fmt: skip


def __getattr__(name: str) -> Any:
    for mod, names in _MAP.items():
        if name in names:
            val = getattr(importlib.import_module(mod, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + __all__)
