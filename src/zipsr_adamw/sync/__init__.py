# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Single canonical checkpoint-delta, bucket, ring, and RLVR weight-sync package."""
from __future__ import annotations
import importlib
from typing import Any
__all__ = [
    "ExpertSlotSyncGuard", "FlattenedTensorMetadata", "SignedCoalesceTelemetry", "SliceGuardTable",
    "SparseTensorDelta", "VersionedDeltaRing", "WeightBranchTable", "ZipSRFlattenedTensorBucket",
    "ZipSRSparseWeightPatch", "ZipSRWeightSync", "apply_delta", "apply_vllm_sparse_patch",
    "apply_xor_delta_inplace", "apply_zipsr_delta", "build_vllm_sparse_weight_patches",
    "coalesce_signed_deltas_with_telemetry", "default_moe_weight_mapper", "export_delta",
    "export_zipsr_delta", "merge_delta", "sglang_zipsr_sparse_weight_loader", "sr_cast_fp32_to_bf16",
    "swap_zipsr_delta", "validate_expert_slot_sync_header", "validate_sparse_delta_layout",
]  # fmt: skip
_MAP = {
    ".delta_artifact": frozenset({"apply_delta", "apply_zipsr_delta", "export_delta", "export_zipsr_delta", "merge_delta", "swap_zipsr_delta"}),
    ".delta_math": frozenset({"SparseTensorDelta", "ZipSRSparseWeightPatch", "apply_xor_delta_inplace", "validate_sparse_delta_layout"}),
    ".expert_slot_guard": frozenset({"ExpertSlotSyncGuard", "validate_expert_slot_sync_header"}),
    ".ring": frozenset({"SliceGuardTable", "VersionedDeltaRing"}),
    ".bridges": frozenset({"FlattenedTensorMetadata", "ZipSRFlattenedTensorBucket", "apply_vllm_sparse_patch", "build_vllm_sparse_weight_patches", "default_moe_weight_mapper", "sglang_zipsr_sparse_weight_loader", "sr_cast_fp32_to_bf16"}),
    ".rlvr": frozenset({"ZipSRWeightSync"}),
    ".branch_table": frozenset({"SignedCoalesceTelemetry", "WeightBranchTable", "coalesce_signed_deltas_with_telemetry"}),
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
