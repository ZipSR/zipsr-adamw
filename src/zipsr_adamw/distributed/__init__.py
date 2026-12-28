# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Distributed controllers, sharding, async DCP, and host paging (lazy PEP 562)."""
from __future__ import annotations
import importlib
from typing import Any
__all__ = [
    "ColdMmapExpertStore", "DDPTransientFP32GradController", "ExpertBackingStore",
    "FSDP2StepInBackwardController", "LayerPagedZipSR", "LocalStepsZDR2Wrapper",
    "MoeExpertPager", "PinnedHostExpertStore", "SlotFence",
    "ZeroSyncInBackwardClipper", "build_zipsr_mp_policy_kwargs", "clip_grad_norm_4d_mesh",
    "estimate_megatrain_vs_zipsr_host_ram", "validate_or_rescale_ema_norm_for_world_size",
]  # fmt: skip
_MAP = {
    ".mesh_ddp": frozenset({"DDPTransientFP32GradController", "LocalStepsZDR2Wrapper", "build_zipsr_mp_policy_kwargs", "clip_grad_norm_4d_mesh"}),
    ".fsdp2_controller": frozenset({"FSDP2StepInBackwardController", "ZeroSyncInBackwardClipper", "validate_or_rescale_ema_norm_for_world_size"}),
    ".layer_pager": frozenset({"LayerPagedZipSR", "estimate_megatrain_vs_zipsr_host_ram"}),
    ".moe_expert_pager": frozenset({"ColdMmapExpertStore", "ExpertBackingStore", "MoeExpertPager", "PinnedHostExpertStore", "SlotFence"}),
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
