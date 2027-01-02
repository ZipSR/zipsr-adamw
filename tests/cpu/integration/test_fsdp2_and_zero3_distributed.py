# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_deepspeed_zero3_gloo_4rank, test_fsdp2_assembly_and_zero3_gas32)."""
from __future__ import annotations

# --- consolidated from test_deepspeed_zero3_gloo_4rank.py ---
import os
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from zipsr_adamw.integrations.deepspeed_zero3 import ZipSRDeepSpeedOptimizer


def _gloo_zero3_worker(rank: int, init_file: str, out_dir: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=4,
    )
    try:
        full_p = torch.load(Path(out_dir) / "init_p.pt", map_location="cpu", weights_only=True)
        full_g = torch.load(Path(out_dir) / "init_g.pt", map_location="cpu", weights_only=True)
        part_n = full_p.numel() // 4
        lo = rank * part_n
        hi = lo + part_n
        p_loc = full_p[lo:hi].clone()
        g_loc = full_g[lo:hi].clone()
        opt = ZipSRDeepSpeedOptimizer(lr=1e-2, weight_decay=0.01, global_seed=19, use_cautious=False)
        off = opt.step_shard(
            p_loc,
            g_loc,
            param_name="layers.0.mlp.weight",
            rank=rank,
            partition_numel=part_n,
            valid_numel=part_n,
            process_group=dist.group.WORLD,
        )
        assert off == lo
        gathered = [torch.empty_like(p_loc) for _ in range(4)]
        dist.all_gather(gathered, p_loc)
        if rank == 0:
            torch.save(torch.cat(gathered, dim=0), Path(out_dir) / "w4_p.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_zero3_4rank_gloo_0ulp_parity_vs_single_rank() -> None:
    torch.manual_seed(0)
    total_numel = 4 * 512
    init_p = torch.randn(total_numel, dtype=torch.bfloat16) * 0.25
    init_g = torch.randn(total_numel, dtype=torch.float32) * 0.05

    ref_p = init_p.clone()
    ref_opt = ZipSRDeepSpeedOptimizer(lr=1e-2, weight_decay=0.01, global_seed=19, use_cautious=False)
    ref_off = ref_opt.step_shard(
        ref_p,
        init_g.clone(),
        param_name="layers.0.mlp.weight",
        rank=0,
        partition_numel=total_numel,
        valid_numel=total_numel,
    )
    assert ref_off == 0

    with tempfile.TemporaryDirectory() as td:
        init_file = str(Path(td) / "gloo_init")
        torch.save(init_p, Path(td) / "init_p.pt")
        torch.save(init_g, Path(td) / "init_g.pt")
        mp.spawn(_gloo_zero3_worker, args=(init_file, td), nprocs=4, join=True)
        w4_p = torch.load(Path(td) / "w4_p.pt", map_location="cpu", weights_only=True)
        assert torch.equal(w4_p, ref_p), (
            f"Expected 0-bit parity between W=4 gloo and W=1; max diff={(w4_p.float() - ref_p.float()).abs().max().item()}"
        )

# --- consolidated from test_fsdp2_assembly_and_zero3_gas32.py ---
import warnings

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.distributed.fsdp2_controller import (
    FSDP2StepInBackwardController,
    check_not_graph_capturing,
)
from zipsr_adamw.integrations.auto_config import ACFallbackController, auto_zipsr
from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
    build_zipsr_ds_config,
    classify_zero3_param,
    validate_zero3_ds_config,
)
from zipsr_adamw.integrations.deepspeed_zero3.version_guards import (
    validate_communication_data_type_guard,
)
from zipsr_adamw.integrations.torchtitan_adapter import (
    ZipSRTorchTitanConfig,
    ZipSRTorchTitanContainer,
)

SEED_BASE = 4201


class _ShardedNet(nn.Module):
    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, dim)
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim, bias=False)
        self.sync_flags: list[bool] = []
        self.post_events: list[object] = []

    def set_requires_gradient_sync(self, flag: bool) -> None:
        self.sync_flags.append(bool(flag))

    def set_post_optim_event(self, ev: object) -> None:
        self.post_events.append(ev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(x))


class _Zero3ParamWrap(nn.Parameter):
    def __new__(cls, full_shape: tuple[int, ...], shard: torch.Tensor) -> _Zero3ParamWrap:
        obj = super().__new__(cls, shard, requires_grad=True)
        obj.ds_shape = tuple(int(d) for d in full_shape)
        obj.ds_numel = int(torch.Size(obj.ds_shape).numel())
        obj.ds_tensor = shard
        return obj


class _Zero3EngineHost:
    def __init__(
        self,
        params: list[tuple[str, _Zero3ParamWrap]],
        grads: list[torch.Tensor],
        *,
        gas: int = 32,
    ) -> None:
        self.fp16_groups = [[p for _, p in params]]
        self.param_names = {p: n for n, p in params}
        flat = torch.cat([p.ds_tensor.reshape(-1) for _, p in params if p.ds_tensor.dtype == torch.bfloat16])
        self.fp16_partitioned_groups_flat = [flat]
        self.fp32_partitioned_groups_flat = [flat]
        self.averaged_gradients = {0: grads}
        self.combined_scale = 1.0
        self.dp_rank = 0
        self.dp_world_size = 1
        self.dp_process_group = None
        self.gradient_accumulation_steps = int(gas)
        self.deepspeed_version = "0.20.4"
        self.step_cb = None

    def _prepare_sub_group(self, sg: int) -> None:
        return None

    def _optimizer_step(self, sg: int) -> None:
        if callable(self.step_cb):
            self.step_cb()


def test_fsdp2_one_click_assembly_graph_guard_and_oom_fallback() -> None:
    """Positive/Negative: `auto_zipsr(fsdp2=True, auto_ac_off=True)` + graph reject + OOM ladder."""
    torch.manual_seed(SEED_BASE)
    model = _ShardedNet(dim=64)
    plan = auto_zipsr(
        model,
        backend="cpu",
        vram_budget_gb=16.0,
        fsdp2=True,
        auto_ac_off=True,
        dp_world_size=4,
        dry_run=True,
    )
    assert plan.fsdp2 is True and plan.auto_ac_off is True and plan.dp_world_size == 4
    assert plan.ac_policy == "full_ac_off"

    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        check_not_graph_capturing(is_capturing=True)

    with pytest.raises(RuntimeError, match="CUDA Graph capture"):
        auto_zipsr(
            model,
            backend="cpu",
            vram_budget_gb=16.0,
            fsdp2=True,
            auto_ac_off=True,
            dp_world_size=4,
            use_triton=False,
            is_capturing=True,
        )

    with pytest.raises(ValueError, match="both fsdp2=True and deepspeed_zero3=True"):
        auto_zipsr(model, backend="cpu", fsdp2=True, deepspeed_zero3=True)

    handle = auto_zipsr(
        model,
        backend="cpu",
        vram_budget_gb=16.0,
        fsdp2=True,
        auto_ac_off=True,
        dp_world_size=4,
        use_triton=False,
    )
    try:
        assert handle.tier == "fsdp2"
        assert isinstance(handle.controller, FSDP2StepInBackwardController)
        assert isinstance(handle.ac_fallback, ACFallbackController)
        assert handle.optimizer.state_format == "subclass"

        seen_policies: list[str] = []
        attempts = [0]

        def _oom_twice_then_ok(policy: str) -> int:
            seen_policies.append(policy)
            attempts[0] += 1
            x = torch.randn(2, 64)
            loss = model(x).square().mean()
            loss.backward()
            if attempts[0] <= 2:
                raise torch.OutOfMemoryError("synthetic OOM")
            handle.optimizer.step()
            handle.optimizer.zero_grad(set_to_none=True)
            return int(handle.optimizer._global_step)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            step_after = handle.run_step_with_ac_fallback(_oom_twice_then_ok, model=model)
        assert seen_policies == ["full_ac_off", "selective_ac_50", "full_ac"]
        assert step_after == 1
        assert handle.ac_fallback.oom_events == 2
        assert handle.ac_fallback.fallback_history == ["full_ac_off", "selective_ac_50", "full_ac"]
    finally:
        handle.close()


def test_torchtitan_auto_ac_off_and_oom_fallback() -> None:
    """Positive: TorchTitan container builds AC plan and preserves exact step count across OOM."""
    torch.manual_seed(SEED_BASE + 1)
    part = nn.Sequential(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16))
    cfg = ZipSRTorchTitanConfig(
        lr=1e-3,
        use_triton=False,
        auto_ac_off=True,
        dp_world_size=2,
        vram_budget_gb=16.0,
    )
    cont = ZipSRTorchTitanContainer([part], cfg)
    assert cont.memory_plan is not None and cont.memory_plan.dp_world_size == 2
    tries = [0]

    def _step(policy: str) -> int:
        tries[0] += 1
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        part(x).float().square().mean().backward()
        if tries[0] == 1:
            raise torch.OutOfMemoryError("synthetic titan OOM")
        cont.step()
        cont.zero_grad()
        return cont.max_recorded_step()

    step_num = cont.run_step_with_oom_fallback(_step)
    assert step_num == 1
    assert cont.ac_fallback.current_policy == "selective_ac_50"


def test_zero3_gas32_comm_dtype_swamping_guard_and_transient_fp32_accum() -> None:
    """Positive/Negative: `#8913` BF16 RS blocked at GAS>=32, transient FP32 accum matches ref & frees."""
    torch.manual_seed(SEED_BASE + 2)
    cfg32 = build_zipsr_ds_config(gradient_accumulation_steps=32, grad_accum_dtype="fp32")
    assert cfg32["communication_data_type"] == "fp32"
    cfg16 = build_zipsr_ds_config(gradient_accumulation_steps=16, grad_accum_dtype="bf16")
    assert cfg16["communication_data_type"] == "fp32"

    # Negative: DeepSpeed #8913 config (GAS=32, communication_data_type="bf16") fails closed.
    bad_cfg = {**cfg32, "communication_data_type": "bf16"}
    with pytest.raises(ValueError, match="#8913"):
        validate_zero3_ds_config(bad_cfg)
    assert validate_communication_data_type_guard(bad_cfg, ack_bf16_grad_swamping=True) == "bf16"

    # Negative: runtime observed BF16 reduce-scatter grad at GAS=32 fails closed.
    p_w = _Zero3ParamWrap((64, 64), torch.randn(4096, dtype=torch.bfloat16) * 0.1)
    g_bf16 = torch.randn(4096, dtype=torch.bfloat16) * 0.01
    host_bf = _Zero3EngineHost([("layers.0.proj.weight", p_w)], [g_bf16], gas=32)
    br_bf = ZipSRDeepSpeedZero3Bridge(
        global_seed=SEED_BASE, allow_bf16_grads=True, gradient_accumulation_steps=32,
    )
    br_bf.attach(host_bf, [("layers.0.proj.weight", p_w)])
    with pytest.raises(ValueError, match="#8913"):
        host_bf._prepare_sub_group(0)
    assert br_bf.last_reduce_scatter_grad_dtype == "bf16"

    # Positive: 1D LayerNorm / RMSNorm locked to FP32 island; non-FP32 fails when enforced.
    assert classify_zero3_param("layers.0.input_layernorm.weight", (64,), 64, 4, param_dtype=torch.float32, enforce_fp32_norm_weights=True) == "fp32_island"
    assert classify_zero3_param("layers.0.rms_norm.weight", (64,), 64, 4, param_dtype=torch.float32, enforce_fp32_norm_weights=True) == "fp32_island"
    with pytest.raises(ValueError, match="GINV-13"):
        classify_zero3_param("layers.0.input_layernorm.weight", (64,), 64, 4, param_dtype=torch.bfloat16, enforce_fp32_norm_weights=True)

    # Positive: 32 micro-step transient FP32 accumulator matches FP64 reference (< 1e-4) and frees to 0 B.
    p_w2 = _Zero3ParamWrap((64, 64), torch.randn(4096, dtype=torch.bfloat16) * 0.1)
    p_n2 = _Zero3ParamWrap((64,), torch.ones(64, dtype=torch.float32))
    host_ok = _Zero3EngineHost(
        [("layers.0.proj.weight", p_w2), ("layers.0.input_layernorm.weight", p_n2)],
        [torch.zeros(4096, dtype=torch.float32), torch.zeros(64, dtype=torch.float32)],
        gas=32,
    )
    br_ok = ZipSRDeepSpeedZero3Bridge(
        global_seed=SEED_BASE, min_numel=4096, gradient_accumulation_steps=32, enforce_fp32_norm_weights=True,
    )
    br_ok.attach(host_ok, [("layers.0.proj.weight", p_w2), ("layers.0.input_layernorm.weight", p_n2)])
    opt_ok = ZipSRDeepSpeedOptimizer(bridge=br_ok, lr=1e-3, use_triton=False)
    host_ok.step_cb = opt_ok.step

    ref_sum_n = torch.zeros(64, dtype=torch.float64)
    for _ in range(32):
        g_w = torch.full((4096,), 1e-4, dtype=torch.bfloat16)
        g_n = torch.full((64,), 1e-5, dtype=torch.float32)
        ref_sum_n += g_n.to(torch.float64)
        br_ok.accumulate_microstep_grad(0, [g_w, g_n])
    assert br_ok.transient_grad_bytes() == (4096 + 64) * 4
    consumed = br_ok._consume_subgroup_grads(0)
    assert consumed[1] is not None
    assert float((consumed[1] - (ref_sum_n / 32.0).to(torch.float32)).abs().max().item()) < 1e-4
    host_ok._optimizer_step(0)
    assert br_ok.transient_grad_bytes() == 0
    assert br_ok.last_reduce_scatter_grad_dtype == "fp32"


def test_fsdp2_root_shard_mixed_dtype_guard_and_uniform_defaults() -> None:
    """Negative/Positive: root fully_shard rejects mixed-dtype models & disables promote_* by default."""
    mixed = nn.Sequential(nn.Linear(32, 32, bias=False))
    mixed[0].weight.data = mixed[0].weight.data.to(torch.bfloat16)
    mixed.add_module("norm", nn.LayerNorm(32))  # float32
    with pytest.raises(ValueError, match="uniform floating-point parameter dtypes"):
        auto_zipsr(mixed, backend="cpu", fsdp2=True, fully_shard_fn=lambda _m: None)

    uniform = nn.Sequential(nn.Embedding(32, 16), nn.Linear(16, 16, bias=False), nn.LayerNorm(16)).to(torch.bfloat16)
    seen_shard: list[bool] = []
    def _attach_fsdp2_attrs(m: nn.Module) -> None:
        seen_shard.append(True)
        m.__dict__["set_requires_gradient_sync"] = lambda _v: None
        m.__dict__["set_post_optim_event"] = lambda _e: None

    handle = auto_zipsr(
        uniform,
        backend="cpu",
        fsdp2=True,
        use_triton=False,
        fully_shard_fn=_attach_fsdp2_attrs,
    )
    assert seen_shard == [True]
    assert all(p.dtype == torch.bfloat16 for p in uniform.parameters())
    assert handle.tier == "fsdp2"
