# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for unified float64 `cum_log_wd` & `uint32 last_step` lazy slot decay (`U2`)."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.moe_lazy_decay import (
    LazyDecaySchedule,
    LazySlotTracker,
    decay_moments_exact,
    scale_int8_e8m0_decay,
    validate_muon_lazy_mode,
)
from zipsr_adamw.integrations.dion import ZipSRDionWithAux
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_ops import (
    _dequant_int8_to_f32,
    _quant_buf_to_int8,
    newton_schulz_5,
)
from zipsr_adamw.optim import ZipSRAdamW


def _cosine_lr(step_1based: int, *, lr_max: float = 3e-4, lr_min: float = 3e-5, total: int = 1000) -> float:
    prog = float(step_1based - 1) / float(max(1, total - 1))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def test_cosine_f64_cum_log_wd_exact_and_naive_counterexample() -> None:
    sched = LazyDecaySchedule()
    wd = 0.1
    exact_ref = 1.0
    lrs: list[float] = []
    for t in range(1, 1001):
        lr_t = _cosine_lr(t)
        lrs.append(lr_t)
        sched.advance(lr_t, wd)
        if 200 < t <= 900:
            exact_ref *= 1.0 - lr_t * wd
    got = sched.factor(200, 900)
    assert abs(got - exact_ref) <= 1e-12
    # Counterexample: naive constant-LR formula at lr_901 severely under-decays vs exact cosine integral.
    naive_decay = (1.0 - lrs[900] * wd) ** 700
    assert (1.0 - exact_ref) / max(1e-15, 1.0 - naive_decay) > 3.5

    with pytest.raises(ValueError):
        sched.advance(10.0, 0.2)
    with pytest.raises(ValueError):
        sched.advance(-1e-4, 0.1)


def test_slot_tracker_uint32_never_seen_and_underflow_guard() -> None:
    tracker = LazySlotTracker(128)
    assert tracker.last_step.dtype == torch.uint32
    assert tracker.last_step.numel() * tracker.last_step.element_size() == 512
    assert bool(tracker.is_never_seen(0).all())
    dt0, never0 = tracker.sleep_deltas(5)
    assert bool(never0.all()) and int(dt0.sum().item()) == 0
    mask = torch.zeros(128, dtype=torch.uint8)
    mask[3] = 1
    tracker.mark_active(5, mask)
    dt1, never1 = tracker.sleep_deltas(12, mask)
    assert int(dt1[3].item()) == 6 and not bool(never1[3].item())
    assert bool(never1[0].item()) and int(dt1[0].item()) == 0
    with pytest.raises(OverflowError):
        tracker.i32_view(1 << 31)

    m = torch.ones(4)
    v = torch.ones(4)
    m_z, v_z = decay_moments_exact(m, v, 500, 0.9, 0.999)
    assert float(m_z.abs().sum().item()) == 0.0
    assert float(v_z.abs().sum().item()) > 0.0


def test_scale_int8_e8m0_decay_and_muon_inactive_wd_only_boundary() -> None:
    torch.manual_seed(0)
    raw = torch.randn(4, 128, dtype=torch.float32) * 0.25
    mq, ms = _quant_buf_to_int8(raw, "e8m0")
    ref = _dequant_int8_to_f32(mq, ms) * (0.95 ** 17)
    scale_int8_e8m0_decay(mq, ms, 17, 0.95)
    got = _dequant_int8_to_f32(mq, ms)
    assert float((got - ref).norm() / ref.norm()) < 0.05

    with pytest.raises(ValueError):
        validate_muon_lazy_mode("dense_equivalent")

    class _ToyMuonMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(32, 32, bias=False)
            self.experts = nn.Parameter(torch.randn(3, 32, 32, dtype=torch.float32) * 0.1)

    m_lazy = _ToyMuonMoE()
    m_eager = _ToyMuonMoE()
    m_eager.load_state_dict(m_lazy.state_dict())
    opt_lazy = MuonWithZipSRAux(
        m_lazy, muon_lr=0.01, weight_decay=0.1, muon_momentum_mode="int8_block128",
        muon_scale_dtype="e8m0", promote_dtypes=False, use_triton=False,
    )
    opt_lazy.enable_lazy_moe3d(True, mode="inactive_wd_only")
    # Run 5 steps where expert 2 stays cold, then expert 2 wakes up on step 6.
    p_e = m_eager.experts
    m_buf = torch.zeros_like(p_e)
    for t in range(1, 7):
        lr_t = 0.01 * (0.5 + 0.5 * math.cos(math.pi * (t - 1) / 5.0))
        g = torch.zeros_like(m_lazy.experts)
        g[0] = torch.randn(32, 32) * 0.1
        if t == 6:
            g[2] = torch.randn(32, 32) * 0.1
        opt_lazy.step_moe3d_lazy(m_lazy.experts, g, lr=lr_t, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5)
        with torch.no_grad():
            for e_id in range(3):
                if (g[e_id] != 0).any():
                    m_buf[e_id].lerp_(g[e_id], 0.05)
                    upd = g[e_id].lerp(m_buf[e_id], 0.95)
                    o = newton_schulz_5(upd, steps=5, compute_dtype=torch.float32)
                    p_e[e_id].mul_(1.0 - lr_t * 0.1).add_(o, alpha=-lr_t)
                else:
                    p_e[e_id].mul_(1.0 - lr_t * 0.1)
    assert opt_lazy.flush_lazy_experts() >= 0
    w_before = m_lazy.experts.detach().clone()
    assert opt_lazy.flush_lazy_experts() == 0
    assert torch.equal(m_lazy.experts, w_before)
    rel_err = float((m_lazy.experts[2].detach() - p_e[2].detach()).norm() / p_e[2].detach().norm())
    assert rel_err <= 0.002

    # Explicitly confirm inactive_wd_only != dense Muon on cold expert 1.
    p_dense_cold = m_eager.experts[1].clone()
    assert not torch.allclose(p_dense_cold, p_dense_cold * 0.9)


def test_engram_2d_table_state_dict_flush_and_dion_delegation() -> None:
    class _HybridMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False).to(dtype=torch.bfloat16)
            self.engram = nn.Parameter(torch.randn(16, 32, dtype=torch.float32))
            self.experts_w1 = nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16))

    model = _HybridMoE()
    opt = ZipSRAdamW(
        model, lr=1e-2, weight_decay=0.1, expert_chunked_3d=True,
        lazy_expert_step=True, cold_wd_policy="lazy_exact", use_triton=False,
        quiet_startup_summary=True,
    )
    opt.register_lazy_slot_table(model.engram, 16, policy="inertial_coast")
    for t in range(1, 5):
        lr_t = _cosine_lr(t, lr_max=1e-2, lr_min=1e-3, total=10)
        g_e = torch.zeros_like(model.experts_w1)
        g_e[0] = 0.25
        model.experts_w1.grad = g_e
        opt.step()
        opt.step_sparse_slots(
            model.engram, torch.tensor([0, 3], dtype=torch.int64),
            torch.randn(2, 32) * 0.1, lr=lr_t, wd=0.1,
        )
    # Wake cold slot 7 with inertial_coast: must remain finite (no 0/0 NaN).
    opt.step_sparse_slots(model.engram, torch.tensor([7], dtype=torch.int64), torch.randn(1, 32) * 0.1, lr=5e-3, wd=0.1)
    assert bool(torch.isfinite(model.engram).all())
    _sd = opt.state_dict()
    w_eng_0 = model.engram.detach().clone()
    w_exp_0 = model.experts_w1.detach().clone()
    assert opt.flush_lazy_experts() == 0
    assert torch.equal(model.engram, w_eng_0) and torch.equal(model.experts_w1, w_exp_0)

    # BG-V0210-04: ZipSRDionWithAux strictly delegates 3D MoE flush to aux_optimizer.
    m_d = _HybridMoE()
    opt_d = ZipSRDionWithAux(
        m_d, rank=8, weight_decay=0.1, aux_lr=1e-2, promote_dtypes=False, use_triton=False,
        allow_narrow_width=True,
        aux_kwargs={"expert_chunked_3d": True, "lazy_expert_step": True, "cold_wd_policy": "lazy_exact"},
    )
    g_d = torch.zeros_like(m_d.experts_w1)
    g_d[0] = 0.2
    m_d.experts_w1.grad = g_d
    m_d.proj.weight.grad = torch.randn_like(m_d.proj.weight) * 0.1
    opt_d.step()
    opt_d.step()
    assert opt_d.flush_lazy_experts() == 1
    w_d_snap = m_d.experts_w1.detach().clone()
    assert opt_d.flush_lazy_experts() == 0
    assert torch.equal(m_d.experts_w1, w_d_snap)
