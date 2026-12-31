# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Semantic CPU tests for lazy slots, controller, anchor, monitor, and MoE (`CORE-05..07,09,12..14,KERNELS-06`)."""
from __future__ import annotations

import copy
from array import array

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import HostAnchorW0, ZipSRAdamW, ZipSRMonitor
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.core import step_moe_cpu
from zipsr_adamw.core.moe_lazy_decay import (
    LazyDecaySchedule,
    LazySlotTracker,
    apply_lazy_wd_to_row,
    step_sparse_slot_table_adamw,
)
from zipsr_adamw.core.step_moe_cpu import init_moe3d_expert_state, step_moe3d_cpu_ref
from zipsr_adamw.quant import WEIGHT_MODE_BF16_SR_NOECO

SEED_BASE = 4201


def _make_slot_entry(num_slots: int = 4, row_dim: int = 16, policy: str = "momentum_decay_only") -> dict[str, object]:
    return {
        "schedule": LazyDecaySchedule(keep_lrs=(policy == "inertial_coast")),
        "tracker": LazySlotTracker(num_slots),
        "m_state": torch.zeros((num_slots, row_dim), dtype=torch.float32),
        "v_state": torch.zeros((num_slots, row_dim), dtype=torch.float32),
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-8,
        "policy": policy,
        "cold_wd_policy": "lazy_exact",
    }


def test_sparse_slot_dedup_and_bounds_before_schedule_advance() -> None:
    p_dup = torch.ones(4, 16, dtype=torch.float32)
    e_dup = _make_slot_entry()
    p_ref = torch.ones(4, 16, dtype=torch.float32)
    e_ref = _make_slot_entry()

    selected_lens: list[int] = []
    orig_index_select = torch.Tensor.index_select

    def _recording_index_select(self: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
        selected_lens.append(int(index.numel()))
        return orig_index_select(self, dim, index)

    torch.Tensor.index_select = _recording_index_select  # type: ignore[method-assign]
    try:
        step_sparse_slot_table_adamw(p_dup, torch.tensor([1, 1]), torch.full((2, 16), 0.5), e_dup, lr=1e-2, wd=0.01)
    finally:
        torch.Tensor.index_select = orig_index_select  # type: ignore[method-assign]
    assert selected_lens == [1]
    step_sparse_slot_table_adamw(p_ref, torch.tensor([1]), torch.full((1, 16), 1.0), e_ref, lr=1e-2, wd=0.01)
    assert torch.equal(p_dup, p_ref)
    assert torch.equal(e_dup["m_state"], e_ref["m_state"])  # type: ignore[arg-type]

    sched_before = e_ref["schedule"].step  # type: ignore[attr-defined]
    p_before = p_ref.clone()
    for bad_id in (-1, 4):
        with pytest.raises(IndexError):
            step_sparse_slot_table_adamw(p_ref, torch.tensor([bad_id]), torch.ones(1, 16), e_ref, lr=1e-2, wd=0.01)
        assert e_ref["schedule"].step == sched_before  # type: ignore[attr-defined]
        assert torch.equal(p_ref, p_before)


def test_lazy_decay_schedule_compact_storage_and_coast_parity() -> None:
    sched_m = LazyDecaySchedule()
    assert isinstance(sched_m.cum_log_wd, array) and sched_m.cum_log_wd.typecode == "d"
    for i in range(50):
        sched_m.advance(1e-3 * (0.99**i), 0.05)
    assert sched_m._lrs == []
    with pytest.raises(RuntimeError, match="keep_lrs"):
        sched_m.coast_coeff(1, 10, 0.9, 0.999)

    sched_c = LazyDecaySchedule(keep_lrs=True)
    lrs: list[float] = [0.0]
    cum: list[float] = [0.0]
    import math
    for i in range(1, 120):
        lr_i = 1e-3 * (0.995**i)
        sched_c.advance(lr_i, 0.02)
        lrs.append(lr_i)
        cum.append(cum[-1] + math.log1p(-lr_i * 0.02))
    r = 0.9 / math.sqrt(0.999)
    w_max = int(math.ceil(math.log(1e-6) / math.log(r)))
    s, t_prev = 10, 115
    ref = sum(lrs[tau] * (r ** (tau - s)) * math.exp(cum[t_prev] - cum[tau]) for tau in range(s + 1, min(t_prev, s + w_max) + 1))
    assert abs(sched_c.coast_coeff(s, t_prev, 0.9, 0.999) - ref) < 1e-12


def test_controller_preserves_native_fp32_grad_and_fp32_clip_coef() -> None:
    model = nn.Sequential(nn.Linear(16, 16, bias=False))
    p = model[0].weight
    opt = ZipSRAdamW([p], lr=1e-3, use_triton=False, warn_untagged_params=False)
    ctrl = ZipsrEmb32StepController(model, opt, grad_accum=8, use_transient_fp32_grad=True, scale_grads_by_inv_ga=True)
    p.grad = torch.ones_like(p)
    ctrl.accumulate_from_native_grads(clear_native_grads=False)
    ctrl.accumulate_from_native_grads(clear_native_grads=False)
    assert torch.all(p.grad == 1.0)
    assert torch.allclose(ctrl.get_transient_grad(p), torch.full_like(p, 0.25))  # type: ignore[arg-type]

    torch.manual_seed(SEED_BASE)
    model_bf = nn.Sequential(nn.Linear(64, 64, bias=False).to(torch.bfloat16))
    p_bf = model_bf[0].weight
    opt_bf = ZipSRAdamW([p_bf], lr=1e-3, use_triton=False, warn_untagged_params=False)
    ctrl_bf = ZipsrEmb32StepController(model_bf, opt_bf, grad_accum=1, use_transient_fp32_grad=False, max_grad_norm=1.0, per_param_clip_norm=1.0)
    g0 = torch.full_like(p_bf, 1.887733 / 64.0)
    p_bf.grad = g0.clone()
    ctrl_bf.clip_grads()
    post_norm = float(torch.linalg.vector_norm(p_bf.grad.float()))
    assert post_norm <= 1.01
    # Legacy BF16-truncated coef over-shoots more than FP32 coef scaling.
    coef_bf16 = torch.clamp(1.0 / (torch.linalg.vector_norm(g0.float()) + 1e-6), max=1.0).to(torch.bfloat16)
    legacy_norm = float(torch.linalg.vector_norm((g0 * coef_bf16).float()))
    assert abs(post_norm - 1.0) <= abs(legacy_norm - 1.0)


def test_anchor_transactional_load_and_attach_preserves_plugin() -> None:
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False))
    opt = ZipSRAdamW(model.parameters(), lr=1e-3, use_triton=False, warn_untagged_params=False)
    anchor = HostAnchorW0(model, storage_dtype="bf16", anchor_decay=0.1, pull_every=1)
    sd = anchor.state_dict()
    orig_w0 = anchor.get_w0_cpu("0.weight").clone()

    bad_missing = copy.deepcopy(sd)
    del bad_missing["bf16_anchors"]["1.weight"]
    with pytest.raises(ValueError, match="missing anchor keys"):
        anchor.load_state_dict(bad_missing)
    assert torch.equal(anchor.get_w0_cpu("0.weight"), orig_w0)

    bad_shape = copy.deepcopy(sd)
    bad_shape["bf16_anchors"]["0.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="numel mismatch"):
        anchor.load_state_dict(bad_shape)
    assert torch.equal(anchor.get_w0_cpu("0.weight"), orig_w0)

    opt.register_plugin(anchor)
    assert "host_anchor_w0" in opt._plugins
    anchor.attach(opt)
    assert "host_anchor_w0" in opt._plugins
    anchor.detach()


def test_monitor_load_rejects_mismatched_ring_capacity() -> None:
    mon = ZipSRMonitor(device="cpu", ring_capacity=8)
    sd = mon.state_dict()
    sd["ring"] = torch.zeros((1, mon.ring.shape[1]), dtype=torch.float32)
    with pytest.raises(ValueError, match="ring shape mismatch"):
        mon.load_state_dict(sd)
    mon.load_state_dict(mon.state_dict())


def test_step_moe3d_cpu_ref_calls_philox_once_per_expert() -> None:
    p = torch.ones(2, 1, 128, dtype=torch.bfloat16)
    p0 = p.clone()
    g = torch.randn(2, 1, 128, generator=torch.Generator().manual_seed(SEED_BASE), dtype=torch.bfloat16)
    st = init_moe3d_expert_state(p)
    orig_philox = step_moe_cpu.philox4x32
    calls = 0

    def _counting_philox(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return orig_philox(*args, **kwargs)  # type: ignore[arg-type]

    step_moe_cpu.philox4x32 = _counting_philox  # type: ignore[assignment]
    try:
        step_moe3d_cpu_ref(p, g, st, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=SEED_BASE, weight_mode=WEIGHT_MODE_BF16_SR_NOECO, use_cautious=True, m_stochastic=False, lazy_expert_step=False, active_expert_mask=torch.tensor([1, 0], dtype=torch.uint8), expert_id_map=None, lr_scale=None, sparse_pg_indexing=False, philox_rounds=7)
    finally:
        step_moe_cpu.philox4x32 = orig_philox
    assert calls == 1
    assert torch.equal(p[1], p0[1])
    assert torch.isfinite(p).all()


def test_apply_lazy_wd_to_row_bf16_sr_unbiased() -> None:
    w_sr = torch.ones(1024, dtype=torch.bfloat16)
    factor = 0.998801
    apply_lazy_wd_to_row(w_sr, factor, None, sr_seed=SEED_BASE, step_counter=3)
    mean_sr = float(w_sr.float().mean())
    assert mean_sr < 1.0
    assert abs(mean_sr - factor) < 0.002
    # Contrast: bare RTN drops 100% of decay at factor=0.998801.
    rtn_mean = float((torch.ones(1024, dtype=torch.bfloat16).float() * factor).to(torch.bfloat16).float().mean())
    assert rtn_mean == 1.0
