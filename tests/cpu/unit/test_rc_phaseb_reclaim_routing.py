# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock pure-CPU contracts for v0.3.1 RC seams (`NOTE-MODA-WAVE2-01`, `is_triton_device`)."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3.optimizer_wrapper import ZipSRDeepSpeedOptimizer
from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import ZipSRDeepSpeedZero3Bridge
from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_gather import SplitMXFP8AllGatherRegistry
from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_reclaim import PhaseBReclaimController

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _StatusEnum:
    NOT_AVAILABLE, INFLIGHT, AVAILABLE = 0, 1, 2


class _Zero3Param:
    def __init__(self, ds_id: int, full_shape: tuple[int, ...], local_data: torch.Tensor) -> None:
        self.ds_id = int(ds_id)
        self.ds_shape = tuple(int(d) for d in full_shape)
        self.ds_numel = int(torch.Size(self.ds_shape).numel())
        self.shape = self.ds_shape
        self.dtype = local_data.dtype
        self.device = local_data.device
        self.ds_tensor = local_data.clone()
        self.data = local_data.clone()
        self.ds_status = _StatusEnum.NOT_AVAILABLE
        self.all_gather_coalesced: Callable[..., Any] = lambda params, safe_mode=False, quantize=False: None

    def numel(self) -> int:
        return self.ds_numel


class _MultiHandle:
    def __init__(self, handles: Any) -> None:
        self.handles = list(handles)

    def wait(self, handle_dependency: bool = True) -> None:
        for h in self.handles:
            h.wait(handle_dependency=handle_dependency)


class _AgHandle:
    def wait(self) -> None:
        return None


class _Zero3OptHarness:
    def __init__(self, groups: list[list[_Zero3Param]], *, world_size: int, rank: int) -> None:
        self.fp16_groups = groups
        self.fp16_partitioned_groups_flat = [torch.cat([p.ds_tensor.reshape(-1) for p in g]) for g in groups]
        self.fp32_partitioned_groups_flat = list(self.fp16_partitioned_groups_flat)
        self.averaged_gradients: dict[int, list[torch.Tensor | None]] = {}
        self.aliased_fp32_sub_groups: set[int] = set()
        self.dp_world_size = int(world_size)
        self.dp_rank = int(rank)
        self.deepspeed_version = "0.20.4"
        self.opt_callback: Callable[[], Any] | None = None
        self.orig_prep_calls: list[int] = []
        self.orig_reas_calls: list[int] = []

    def _prepare_sub_group(self, sub_group_id: int) -> None:
        self.orig_prep_calls.append(int(sub_group_id))

    def _reassign_or_swap_out_partitioned_parameters(self, sub_group_id: int) -> None:
        self.orig_reas_calls.append(int(sub_group_id))

    def _optimizer_step(self, sub_group_id: int) -> None:
        if self.opt_callback is not None:
            self.opt_callback()


def _build_reclaim_rank(
    w_smx_loc: torch.Tensor, w_sen_loc: torch.Tensor, *, world_size: int, rank: int,
) -> tuple[_Zero3OptHarness, SplitMXFP8AllGatherRegistry, PhaseBReclaimController, ZipSRDeepSpeedOptimizer, _Zero3Param]:
    p_smx = _Zero3Param(10, (128, 64), w_smx_loc)
    p_sen = _Zero3Param(11, (128, 64), w_sen_loc)
    named = [("layers.2.self_attn.q_proj.weight", p_smx), ("layers.0.self_attn.q_proj.weight", p_sen)]
    harness = _Zero3OptHarness([[p_smx], [p_sen]], world_size=world_size, rank=rank)
    bridge = ZipSRDeepSpeedZero3Bridge(global_seed=42, min_numel=4096, allow_bf16_grads=False)
    bridge.attach(harness, named_params=named)
    reg = SplitMXFP8AllGatherRegistry()
    reg.install(None, harness, named_params=named, status_enum=_StatusEnum, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, deepspeed_version="0.20.4", num_layers=8)
    reclaim = PhaseBReclaimController()
    rep = reclaim.reclaim_flat_buffers(harness, reg, deepspeed_version="0.20.4", status_enum=_StatusEnum)
    assert rep["phase_active"] == "phase_b" and p_smx.ds_tensor.numel() == 0
    opt = ZipSRDeepSpeedOptimizer(bridge=bridge, lr=1e-2, weight_decay=1e-2, use_triton=False)
    opt.attach_split_mxfp8_reclaim(reg, reclaim)
    harness.opt_callback = opt.step
    return harness, reg, reclaim, opt, p_smx


def test_seam1_partition_bridge_uses_is_triton_device() -> None:
    pb_txt = (_REPO_ROOT / "src" / "zipsr_adamw" / "integrations" / "deepspeed_zero3" / "partition_bridge.py").read_text(encoding="utf-8")
    assert 'p_ds.device.type == "cuda"' not in pb_txt
    assert "is_triton_device(p_ds.device)" in pb_txt
    assert "is_triton_device(p_view.device)" in pb_txt


def test_seam2_phase_b_reclaimed_subgroup_routing_and_w1_w4_zero_ulp() -> None:
    torch.manual_seed(42)
    w_smx = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    w_sen = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    g_steps = [torch.randn(128, 64, dtype=torch.float32) * 0.05 for _ in range(2)]
    g_sen = torch.randn(128, 64, dtype=torch.float32) * 0.02

    r1 = _build_reclaim_rank(w_smx.clone(), w_sen.clone(), world_size=1, rank=0)
    r4 = [_build_reclaim_rank(w_smx[rk * 32 : (rk + 1) * 32].clone(), w_sen[rk * 32 : (rk + 1) * 32].clone(), world_size=4, rank=rk) for rk in range(4)]
    init_e4 = r1[1].shards[10].e4m3_u8.clone()

    for g_full in g_steps:
        r1[0].averaged_gradients[0] = [g_full.clone()]
        r1[0]._prepare_sub_group(0)
        r1[0]._optimizer_step(0)
        r1[0]._reassign_or_swap_out_partitioned_parameters(0)
        for rk, tup in enumerate(r4):
            tup[0].averaged_gradients[0] = [g_full[rk * 32 : (rk + 1) * 32].clone()]
            tup[0]._prepare_sub_group(0)
            tup[0]._optimizer_step(0)
            tup[0]._reassign_or_swap_out_partitioned_parameters(0)

    # Pure smx_2d subgroup bypassed ZipSRDeepSpeedZero3Bridge._step_one_param completely.
    assert "layers.2.self_attn.q_proj.weight" not in r1[3].bridge.states
    assert r1[3]._smx_steps_routed == 2 and r1[2].captured_grads == {}
    assert not torch.equal(init_e4, r1[1].shards[10].e4m3_u8)

    # Exact W1 == W4 0-bit parity on (e4m3_u8, ue8m0_u8, s4_packed_u8).
    assert torch.equal(r1[1].shards[10].e4m3_u8, torch.cat([t[1].shards[10].e4m3_u8 for t in r4], dim=0))
    assert torch.equal(r1[1].shards[10].ue8m0_u8, torch.cat([t[1].shards[10].ue8m0_u8 for t in r4], dim=0))
    assert torch.equal(r1[1].shards[10].s4_packed_u8, torch.cat([t[1].shards[10].s4_packed_u8 for t in r4], dim=0))

    # Sensitive subgroup still routes through ZipSRDeepSpeedZero3Bridge.
    r1[0].averaged_gradients[1] = [g_sen.clone()]
    r1[0]._prepare_sub_group(1)
    r1[0]._optimizer_step(1)
    assert "layers.0.self_attn.q_proj.weight" in r1[3].bridge.states
    assert r1[0].orig_prep_calls == [1]

    # Missing captured_grads fails closed.
    with pytest.raises(RuntimeError, match="SMX-PHASEB"):
        r1[2].step_reclaimed_subgroup(0, r1[1], update_fn=lambda w, g: w - g)
    r1[2].restore()
    for tup in r4:
        tup[2].restore()
