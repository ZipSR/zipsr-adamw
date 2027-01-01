# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Thin Layer-3 FSDP2 Split-MXFP8 shard wrapper (`GUARD-MODA-DAG-01`, `<= 220 L`).

Placed strictly in `integrations/` (Layer 3), NEVER `distributed/` (Layer 2), to preserve
the unidirectional dependency DAG (`A2O-E02 = 0`, `Δcore = 0`). Local shard persistence is
`1.500977 B/2D-p`; wire `AllGather` carries `E4M3 + UE8M0` only (`1.000977 B/2D-p`,
`s4_bytes_on_wire == 0`, controlled 2D `-49.95%` / 14B-70B mixed `-27.7%..-30.4%`).
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Literal

import torch

from .deepspeed_zero3.split_mxfp8_gather import (
    SplitMXFP8AllGatherRegistry,
    SplitMXFP8Shard,
    dequantize_e4m3_ue8m0,
    is_split_mxfp8_eligible,
)
from .masterless_2p5bp import QUALIFICATION_STATUS, enforce_masterless_2p5bp_workload_guard
from .split_mxfp8 import (
    MXFP8_S4_SCALE_DEFAULT,
    SplitMXFP8Tensor,
    dequantize_split_mxfp8,
    quantize_split_mxfp8,
)


class FSDP2SplitMXFP8Layer:
    """Masterless FSDP2 2D shard storing only `(e4m3_u8, ue8m0_u8, s4_packed_u8)` locally."""

    def __init__(
        self,
        name: str,
        local_weight: torch.Tensor,
        *,
        full_shape: tuple[int, int],
        world_size: int,
        rank: int,
        base_seed: int = 0,
        registry: SplitMXFP8AllGatherRegistry | None = None,
        ds_id: int | None = None,
        num_layers: int | None = None,
        sensitivity_policy: str = "legacy",
        bf16_floor_names: Collection[str] | None = None,
        s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
        forward_materialize: Literal["w_rec", "e4m3"] = "w_rec",
    ) -> None:
        if not is_split_mxfp8_eligible(
            name, full_shape, world_size, num_layers=num_layers,
            sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
        ):
            raise ValueError(f"FSDP2 Split-MXFP8 rejected ineligible layer {name!r} shape={full_shape} W={world_size}.")
        self.name = str(name)
        self.full_shape = (int(full_shape[0]), int(full_shape[1]))
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.base_seed = int(base_seed)
        self.s4_scale = float(s4_scale)
        self.qualification_status: str = QUALIFICATION_STATUS
        self.forward_materialize: str = str(forward_materialize).strip().lower()
        r_loc = self.full_shape[0] // self.world_size
        self.local_shape = (r_loc, self.full_shape[1])
        self.global_elem_offset = self.rank * r_loc * self.full_shape[1]
        self.step_count = 0
        self.wire_bytes_sent = 0
        self.s4_bytes_on_wire = 0
        q = quantize_split_mxfp8(
            local_weight.reshape(self.local_shape), base_seed=self.base_seed,
            step_counter=0, global_elem_offset=self.global_elem_offset, s4_scale=self.s4_scale,
        )
        self.shard = SplitMXFP8Shard(
            q.e4m3_data.view(torch.uint8).contiguous(), q.shared_ue8m0.contiguous(),
            q.s4_residual.contiguous(), self.local_shape, self.full_shape, self.world_size, self.rank,
        )
        if registry is not None and ds_id is not None:
            registry.shards[int(ds_id)] = self.shard
            registry.param_names[int(ds_id)] = self.name

    def persistent_bytes_per_param(self) -> float:
        return float(self.shard.persistent_bytes()) / float(self.local_shape[0] * self.local_shape[1])

    def wire_bytes_per_param(self) -> float:
        return float(self.shard.wire_bytes()) / float(self.local_shape[0] * self.local_shape[1])

    def wire_payload_bytes(self) -> bytes:
        return bytes(self.shard.e4m3_u8.reshape(-1).cpu().tolist()) + bytes(self.shard.ue8m0_u8.reshape(-1).cpu().tolist())

    def all_gather_forward_weight(
        self, peer_shards: Sequence[SplitMXFP8Shard] | None = None, *, out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Assemble full `W_fwd` from `E4M3 + UE8M0` only (`s4` never leaves local shard)."""
        if self.world_size == 1:
            return dequantize_e4m3_ue8m0(self.shard.e4m3_u8, self.shard.ue8m0_u8, out_dtype=out_dtype)
        if peer_shards is None or len(peer_shards) != self.world_size:
            raise ValueError(f"Expected {self.world_size} peer shards for FSDP2 AllGather.")
        n_e4 = int(self.shard.e4m3_u8.numel())
        n_ue = int(self.shard.ue8m0_u8.numel())
        flat = torch.empty(self.world_size * (n_e4 + n_ue), dtype=torch.uint8, device=self.shard.e4m3_u8.device)
        ranks = flat.view(self.world_size, -1)
        for r, s in enumerate(peer_shards):
            ranks[r, :n_e4].copy_(s.e4m3_u8.reshape(-1))
            ranks[r, n_e4 : n_e4 + n_ue].copy_(s.ue8m0_u8.reshape(-1))
        self.wire_bytes_sent += n_e4 + n_ue
        e4 = ranks[:, :n_e4].reshape(self.full_shape)
        ue = ranks[:, n_e4 : n_e4 + n_ue].reshape(self.full_shape[0] // 32, self.full_shape[1] // 32)
        return dequantize_e4m3_ue8m0(e4, ue, out_dtype=out_dtype)

    def dequantize_local_with_s4(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        smx = SplitMXFP8Tensor(
            self.shard.e4m3_u8.view(torch.float8_e4m3fn), self.shard.ue8m0_u8,
            self.shard.s4_packed_u8, self.local_shape, self.local_shape, s4_scale=self.s4_scale,
        )
        return dequantize_split_mxfp8(smx, dtype=dtype)

    def step_local_shard(
        self, grad_shard: torch.Tensor, update_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        """Apply masterless shard update and re-quantize with exact `global_elem_offset`."""
        w_f32 = self.dequantize_local_with_s4(dtype=torch.float32)
        w_next = update_fn(w_f32, grad_shard.reshape(self.local_shape).to(dtype=torch.float32))
        self.step_count += 1
        q = quantize_split_mxfp8(
            w_next, base_seed=self.base_seed, step_counter=self.step_count,
            global_elem_offset=self.global_elem_offset, s4_scale=self.s4_scale,
        )
        self.shard = SplitMXFP8Shard(
            q.e4m3_data.view(torch.uint8).contiguous(), q.shared_ue8m0.contiguous(),
            q.s4_residual.contiguous(), self.local_shape, self.full_shape, self.world_size, self.rank,
        )


def pack_fsdp2_split_mxfp8_model(
    named_2d_weights: Sequence[tuple[str, torch.Tensor]], *, world_size: int, rank: int,
    base_seed: int = 0, num_layers: int | None = None,
    workload: Literal["sft_rlvr", "pretrain"] = "sft_rlvr",
    allow_experimental_pretrain: bool = False,
    forward_materialize: Literal["w_rec", "e4m3"] = "w_rec",
    sensitivity_policy: str = "legacy",
    bf16_floor_names: Collection[str] | None = None,
    bf16_floor_meta: Mapping[str, Any] | None = None,
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
) -> tuple[dict[str, FSDP2SplitMXFP8Layer], SplitMXFP8AllGatherRegistry]:
    """Wrap eligible 2D layers under `pretrain` `e4m3` fail-closed guard (`w_rec` allowed directly)."""
    enforce_masterless_2p5bp_workload_guard(
        workload=workload,
        allow_experimental_pretrain=allow_experimental_pretrain,
        forward_materialize=forward_materialize,
        entrypoint="pack_fsdp2_split_mxfp8_model",
    )
    reg = SplitMXFP8AllGatherRegistry()
    reg.bf16_floor_meta = dict(bf16_floor_meta) if bf16_floor_meta is not None else None
    wrapped: dict[str, FSDP2SplitMXFP8Layer] = {}
    for idx, (name, w_full) in enumerate(named_2d_weights):
        fsh = (int(w_full.shape[0]), int(w_full.shape[1]))
        if not is_split_mxfp8_eligible(
            name, fsh, world_size, num_layers=num_layers,
            sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
        ):
            continue
        r_loc = fsh[0] // world_size
        w_loc = w_full[rank * r_loc : (rank + 1) * r_loc]
        wrapped[name] = FSDP2SplitMXFP8Layer(
            name, w_loc, full_shape=fsh, world_size=world_size, rank=rank,
            base_seed=base_seed + idx, registry=reg, ds_id=idx, num_layers=num_layers,
            sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
            s4_scale=s4_scale, forward_materialize=forward_materialize,
        )
    return wrapped, reg


def verify_fsdp2_zero3_parity(fsdp_layer: FSDP2SplitMXFP8Layer, zero3_shard: SplitMXFP8Shard) -> bool:
    """Return True iff FSDP2 and ZeRO-3 shards match `0-bit` on `(e4m3, ue8m0, s4)`."""
    a, b = fsdp_layer.shard, zero3_shard
    return (
        torch.equal(a.e4m3_u8, b.e4m3_u8)
        and torch.equal(a.ue8m0_u8, b.ue8m0_u8)
        and torch.equal(a.s4_packed_u8, b.s4_packed_u8)
    )


def fsdp2_layer_summary(layer: FSDP2SplitMXFP8Layer) -> dict[str, Any]:
    return {
        "name": layer.name, "local_shape": layer.local_shape,
        "persistent_bpp": layer.persistent_bytes_per_param(),
        "wire_bpp": layer.wire_bytes_per_param(),
        "s4_bytes_on_wire": layer.s4_bytes_on_wire,
        "qualification_status": layer.qualification_status,
    }


__all__ = [
    "FSDP2SplitMXFP8Layer", "fsdp2_layer_summary",
    "pack_fsdp2_split_mxfp8_model", "verify_fsdp2_zero3_parity",
]
