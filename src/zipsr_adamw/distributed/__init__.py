# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Distributed controllers, sharding, async DCP, and host paging (lazy PEP 562)."""
from __future__ import annotations
import importlib
from typing import Any
__all__ = [
    "ColdMmapExpertStore", "DDPTransientFP32GradController", "ElasticBundleMeta",
    "ExpertBackingStore", "FSDP2StepInBackwardController", "HSDPReplicaHashGuard",
    "HSDPResyncReport", "LayerPagedZipSR", "LocalStepsZDR2Wrapper",
    "MoeExpertPager", "PinnedHostExpertStore", "SlotFence",
    "ZeroSyncInBackwardClipper", "block128_row_step", "build_zipsr_mp_policy_kwargs",
    "clip_grad_norm_4d_mesh", "compute_block128_dim0_chunks",
    "compute_philox_block_counters", "compute_tensor_bit_hash_u64",
    "estimate_megatrain_vs_zipsr_host_ram", "make_block128_dcp_planners",
    "ordered_l2_clip_grad_norm", "pack_elastic_dcp_bundle",
    "reshard_elastic_dcp_bundles", "reshard_state4bit_dim0",
    "validate_chunk_alignment", "validate_or_rescale_ema_norm_for_world_size",
]  # fmt: skip
_MAP = {
    ".mesh_ddp": frozenset({"DDPTransientFP32GradController", "LocalStepsZDR2Wrapper", "build_zipsr_mp_policy_kwargs", "clip_grad_norm_4d_mesh"}),
    ".fsdp2_controller": frozenset({"FSDP2StepInBackwardController", "ZeroSyncInBackwardClipper", "validate_or_rescale_ema_norm_for_world_size"}),
    ".layer_pager": frozenset({"LayerPagedZipSR", "estimate_megatrain_vs_zipsr_host_ram"}),
    ".moe_expert_pager": frozenset({"ColdMmapExpertStore", "ExpertBackingStore", "MoeExpertPager", "PinnedHostExpertStore", "SlotFence"}),
    ".dcp_block128": frozenset({"ElasticBundleMeta", "block128_row_step", "compute_block128_dim0_chunks", "compute_philox_block_counters", "make_block128_dcp_planners", "ordered_l2_clip_grad_norm", "pack_elastic_dcp_bundle", "reshard_elastic_dcp_bundles", "reshard_state4bit_dim0", "validate_chunk_alignment"}),
    ".hsdp_resync": frozenset({"HSDPReplicaHashGuard", "HSDPResyncReport", "compute_tensor_bit_hash_u64"}),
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
