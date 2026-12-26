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
"""Distributed controllers, sharding, async DCP, and paging (lazy PEP 562 namespace)."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AsyncZipSRCheckpointAdapter", "CPUOffloadZipSR", "DDPTransientFP32GradController",
    "DualPagedMoEHandle", "ExpertLRUCache", "ExpertPagedZipSR",
    "FSDP2StepInBackwardController", "HSDPReplicaHashPatrol", "LayerPagedZipSR",
    "ZeroSyncInBackwardClipper", "ZipSRFDPStorageReader", "ZipSRFDPStorageWriter",
    "ZipSRIOUringFDPStorageReader", "ZipSRIOUringFDPStorageWriter", "attach_dual_paged_moe_hooks",
    "build_zipsr_mp_policy_kwargs", "clip_grad_norm_4d_mesh", "compute_tensor_fnv64_xor_ref",
    "estimate_checkpoint_compression_vs_fp32", "estimate_megatrain_vs_zipsr_host_ram",
    "estimate_moe_host_ram_bytes", "validate_or_rescale_ema_norm_for_world_size",
]  # fmt: skip

_MAP = {
    ".async_dcp": frozenset({"AsyncZipSRCheckpointAdapter", "estimate_checkpoint_compression_vs_fp32"}),
    ".cpu_offload": frozenset({"CPUOffloadZipSR"}),
    ".dcp_fdp_writer": frozenset({"ZipSRFDPStorageReader", "ZipSRFDPStorageWriter", "ZipSRIOUringFDPStorageReader", "ZipSRIOUringFDPStorageWriter"}),
    ".ddp_controller": frozenset({"DDPTransientFP32GradController"}),
    ".expert_pager": frozenset({"ExpertPagedZipSR", "estimate_moe_host_ram_bytes"}),
    ".fsdp2_controller": frozenset({"FSDP2StepInBackwardController", "ZeroSyncInBackwardClipper", "validate_or_rescale_ema_norm_for_world_size"}),
    ".layer_pager": frozenset({"LayerPagedZipSR", "estimate_megatrain_vs_zipsr_host_ram"}),
    ".mesh4d": frozenset({"build_zipsr_mp_policy_kwargs", "clip_grad_norm_4d_mesh"}),
    ".moe_weight_hooks": frozenset({"DualPagedMoEHandle", "ExpertLRUCache", "attach_dual_paged_moe_hooks"}),
    ".replica_patrol": frozenset({"HSDPReplicaHashPatrol", "compute_tensor_fnv64_xor_ref"}),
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
