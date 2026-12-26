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
"""Single canonical checkpoint-delta, bucket, ring, and RLVR weight-sync package."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "FlattenedTensorMetadata", "SignedCoalesceTelemetry", "SliceGuardTable", "SparseTensorDelta",
    "VersionedDeltaRing", "WeightBranchTable", "ZipSRFlattenedTensorBucket", "ZipSRSparseWeightPatch",
    "ZipSRWeightSync", "apply_delta", "apply_vllm_sparse_patch", "apply_xor_delta_inplace",
    "build_vllm_sparse_weight_patches", "coalesce_signed_deltas_with_telemetry",
    "default_moe_weight_mapper", "export_delta", "merge_delta", "randomized_svd_lowrank",
    "sglang_zipsr_sparse_weight_loader", "sr_cast_fp32_to_bf16", "validate_sparse_delta_layout",
]  # fmt: skip

_MAP = {
    ".bucket": frozenset({"FlattenedTensorMetadata", "ZipSRFlattenedTensorBucket"}),
    ".checkpoint_delta": frozenset({"apply_delta", "export_delta", "merge_delta"}),
    ".delta_svd": frozenset({"randomized_svd_lowrank"}),
    ".delta_math": frozenset({"SparseTensorDelta", "ZipSRSparseWeightPatch", "apply_xor_delta_inplace", "validate_sparse_delta_layout"}),
    ".ring": frozenset({"SliceGuardTable", "VersionedDeltaRing"}),
    ".bridges": frozenset({"apply_vllm_sparse_patch", "build_vllm_sparse_weight_patches", "default_moe_weight_mapper", "sglang_zipsr_sparse_weight_loader", "sr_cast_fp32_to_bf16"}),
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
