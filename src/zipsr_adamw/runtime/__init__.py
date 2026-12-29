# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Runtime orchestration, builder, presets, DMA, FP8 caches, and EMA (lazy PEP 562)."""
from __future__ import annotations
import importlib
from typing import Any
__all__ = [
    "AsyncDMAEngine", "FP8EpilogueTarget", "GradPipeline", "HostMemoryBudget", "MemoryPlan",
    "ModelMemorySpec", "NonFiniteGradGuard", "PRESET_CONFIGS", "PinnedSlabArena",
    "TargetEMAEpilogueHandle", "TensorMemoryEntry", "ZipSRBundle",
    "attach_target_encoder_ema_epilogue", "attach_torchao_fp8_epilogue", "build_zipsr_adamw",
    "build_zipsr_preset", "plan_memory", "unfreeze_module_for_zipsr", "attach_nonfinite_grad_guard",
]  # fmt: skip
_MAP = {
    ".builder": frozenset({"ZipSRBundle", "build_zipsr_adamw", "unfreeze_module_for_zipsr"}),
    ".epilogue_plugins": frozenset({"FP8EpilogueTarget", "TargetEMAEpilogueHandle", "attach_target_encoder_ema_epilogue", "attach_torchao_fp8_epilogue"}),
    ".grad_pipeline": frozenset({"GradPipeline", "NonFiniteGradGuard", "attach_nonfinite_grad_guard"}),
    ".host_dma": frozenset({"HostMemoryBudget"}),
    ".host_dma_arena": frozenset({"AsyncDMAEngine", "PinnedSlabArena"}),
    ".memory_planner": frozenset({"MemoryPlan", "ModelMemorySpec", "TensorMemoryEntry", "plan_memory"}),
    ".presets": frozenset({"PRESET_CONFIGS", "build_zipsr_preset"}),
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
