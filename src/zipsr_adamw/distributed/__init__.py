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
"""Distributed controllers, sharding, async DCP, and paging."""

from __future__ import annotations

from .async_dcp import AsyncZipSRCheckpointAdapter, estimate_checkpoint_compression_vs_fp32
from .cpu_offload import CPUOffloadZipSR
from .dcp_fdp_writer import ZipSRFDPStorageReader, ZipSRFDPStorageWriter, ZipSRIOUringFDPStorageReader, ZipSRIOUringFDPStorageWriter
from .ddp_controller import DDPTransientFP32GradController
from .expert_pager import ExpertPagedZipSR, estimate_moe_host_ram_bytes
from .fsdp2_controller import FSDP2StepInBackwardController, ZeroSyncInBackwardClipper, validate_or_rescale_ema_norm_for_world_size
from .layer_pager import LayerPagedZipSR, estimate_megatrain_vs_zipsr_host_ram
from .mesh4d import build_zipsr_mp_policy_kwargs, clip_grad_norm_4d_mesh
from .moe_weight_hooks import DualPagedMoEHandle, ExpertLRUCache, attach_dual_paged_moe_hooks
from .replica_patrol import HSDPReplicaHashPatrol, compute_tensor_fnv64_xor_ref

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
