# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative unit tests for reversible WarmTail hysteresis, Philox-7 SR folding, and monitor col 11."""
from __future__ import annotations

import math

import pytest
import torch

from zipsr_adamw.core.warm_tail import (
    DEFAULT_DEESCALATION_COOLDOWN_STEPS,
    DEFAULT_DEESCALATION_SNR_THRESHOLD,
    MIN_COOLDOWN_STREAK,
    MIN_ESCALATION_STREAK,
    WarmTailConfig,
    WarmTailEscalationLatch,
    fold_and_release_kahan_slot,
    fold_kahan_i8_philox_sr,
)
from zipsr_adamw.monitor import ZipSRMonitor
from zipsr_adamw.quant import bf16_half_ulp_f32

SEED_BASE = 4201


def test_reversible_warm_tail_cyclic_wsd_three_cycles_and_rate_limit() -> None:
    """Positive: 3 full Cyclic WSD escalate->cooldown->deescalate cycles with zero chatter and 500-step rate limit."""
    cfg = WarmTailConfig(
        min_consecutive_steps=MIN_ESCALATION_STREAK,
        ulp_snr_threshold=0.5,
        reversible=True,
        deescalation_snr_threshold=DEFAULT_DEESCALATION_SNR_THRESHOLD,
        min_cooldown_steps=MIN_COOLDOWN_STREAK,
        min_steps_between_deescalations=DEFAULT_DEESCALATION_COOLDOWN_STEPS,
    )
    latch = WarmTailEscalationLatch(cfg)
    assert cfg.effective_deescalation_threshold == pytest.approx(1.25)

    step = 0
    for cycle in range(3):
        # High SNR warm phase: stays in base.
        for _ in range(10):
            step += 1
            d = latch.observe(2.0, step=step)
            assert d.state == "base" and not d.escalated and not d.just_escalated

        # Deadband oscillation between 0.5 and 1.25 must never trigger escalation from base.
        for snr in (0.55, 0.9, 1.1, 0.75):
            step += 1
            assert latch.observe(snr, step=step).state == "base"

        # Decay phase: 16 consecutive steps < 0.5 trigger escalation.
        for _ in range(MIN_ESCALATION_STREAK - 1):
            step += 1
            assert not latch.observe(0.25, step=step).escalated
        step += 1
        d_esc = latch.observe(0.25, step=step)
        assert d_esc.state == "escalated" and d_esc.escalated and d_esc.just_escalated
        assert d_esc.allocate_residual_now is True and d_esc.fold_residual_now is False

        # Deadband oscillation while escalated must stay escalated (zero chatter).
        for snr in (0.6, 1.0, 1.24, 0.8):
            step += 1
            d_mid = latch.observe(snr, step=step)
            assert d_mid.state == "escalated" and d_mid.escalated and not d_mid.just_deescalated

        # Ensure spacing >= 500 steps from any prior de-escalation before final cooldown step.
        while (step + MIN_COOLDOWN_STREAK) - latch.last_deescalation_step < DEFAULT_DEESCALATION_COOLDOWN_STEPS:
            step += 1
            assert latch.observe(0.4, step=step).state == "escalated"

        # Re-warmup phase: 63 steps >= 1.25 remain in cooldown_deescalating; 64th de-escalates to base.
        for _ in range(MIN_COOLDOWN_STREAK - 1):
            step += 1
            d_cool = latch.observe(1.5, step=step)
            assert d_cool.state == "cooldown_deescalating" and d_cool.escalated and not d_cool.just_deescalated
        step += 1
        d_de = latch.observe(1.5, step=step)
        assert d_de.state == "base" and not d_de.escalated and d_de.just_deescalated
        assert d_de.fold_residual_now is True and d_de.release_residual_now is True
        assert d_de.zero_prealloc_slot_now is False
        assert latch.deescalation_count == cycle + 1

    assert latch.transition_count == 6
    assert latch.deescalation_count == 3

    # Rate-limit guard: immediately escalating again and running 64 high steps within < 500 steps must NOT de-escalate.
    for _ in range(MIN_ESCALATION_STREAK):
        step += 1
        latch.observe(0.1, step=step)
    assert latch.state == "escalated"
    for _ in range(MIN_COOLDOWN_STREAK):
        step += 1
        d_rl = latch.observe(2.5, step=step)
        assert d_rl.state == "cooldown_deescalating" and not d_rl.just_deescalated
    assert latch.deescalation_count == 3


def test_reversible_warm_tail_consensus_min_max_and_negative_config_guards() -> None:
    """Paired positive/negative: MIN consensus blocks premature de-escalation; invalid hysteresis config raises ValueError."""
    # Negative config guards.
    with pytest.raises(ValueError, match="2.0"):
        WarmTailConfig(ulp_snr_threshold=0.5, deescalation_snr_threshold=0.99, reversible=True)
    with pytest.raises(ValueError, match="min_cooldown_steps"):
        WarmTailConfig(min_cooldown_steps=32, reversible=True)
    with pytest.raises(ValueError, match="min_steps_between_deescalations"):
        WarmTailConfig(min_steps_between_deescalations=100, reversible=True)
    with pytest.raises(ValueError, match="min_effective_grad_norm"):
        WarmTailConfig(min_effective_grad_norm=-0.1)

    # Positive MIN consensus: even if local rank sees high SNR (2.0), a straggler peer at 0.8 keeps escalated.
    latch = WarmTailEscalationLatch(
        WarmTailConfig(reversible=True, min_effective_grad_norm=1e-3, capturable=True, graph_policy="invalidate_once")
    )
    # Effective grad norm below floor freezes transitions.
    for _ in range(MIN_ESCALATION_STREAK + 4):
        assert latch.observe(0.1, effective_grad_norm=1e-5).state == "base"

    for _ in range(MIN_ESCALATION_STREAK):
        d = latch.observe(0.2, effective_grad_norm=0.5)
    assert d.state == "escalated" and d.graph_invalidate_on_escalation is True

    for _ in range(MIN_COOLDOWN_STREAK + 10):
        d_blk = latch.observe(2.0, reduce_min_fn=lambda v: min(v, 0.8), effective_grad_norm=0.5)
        assert d_blk.state == "escalated" and d_blk.global_ulp_snr == pytest.approx(0.8)

    # Once all peers agree >= 1.25 for 64 steps, de-escalation fires with single graph invalidation.
    for _ in range(MIN_COOLDOWN_STREAK - 1):
        assert latch.observe(2.0, reduce_min_fn=lambda v: min(v, 1.5), effective_grad_norm=0.5).state == "cooldown_deescalating"
    d_done = latch.observe(2.0, reduce_min_fn=lambda v: min(v, 1.5), effective_grad_norm=0.5)
    assert d_done.state == "base" and d_done.just_deescalated and d_done.graph_invalidate_on_deescalation is True

    # Negative: anomaly fuse permanently locks circuit_broken.
    assert latch.check_anomaly_fuse(loss_delta_nats=0.005) is True
    assert latch.state == "circuit_broken"
    assert latch.observe(0.0, effective_grad_norm=1.0).escalated is False


def test_philox7_sr_kahan_fold_unbiased_mean_and_slot_release_policies() -> None:
    """Positive/Negative: Philox-7 SR fold bias < 1e-4 (vs RTN wiping sub-half-ULP); prealloc vs non-capturable release."""
    n = 200_000
    w_base = torch.ones((n,), dtype=torch.bfloat16)
    k_val = 64  # ~0.252 ULP: strictly below 0.5 ULP so bare RTN rounds 100% back to 1.0!
    k_i8 = torch.full((n,), k_val, dtype=torch.int8)
    half_ulp = float(bf16_half_ulp_f32(torch.tensor(1.0)).item())
    expected_mean = 1.0 + (k_val / 127.0) * half_ulp

    # Negative control: bare RTN wipes sub-half-ULP residual completely.
    rtn_folded = (w_base.float() + (k_i8.float() / 127.0) * half_ulp).to(dtype=torch.bfloat16)
    assert float(rtn_folded.float().mean().item()) == pytest.approx(1.0, abs=1e-7)
    assert abs(float(rtn_folded.float().mean().item()) - expected_mean) > 1e-3

    # Positive: Philox-7 SR fold achieves unbiased expectation with mean error < 1e-4.
    sr_folded = fold_kahan_i8_philox_sr(w_base, k_i8, seed=SEED_BASE, step_counter=7, global_elem_offset=128)
    assert sr_folded.dtype == torch.bfloat16 and sr_folded.shape == w_base.shape
    sr_mean = float(sr_folded.float().mean().item())
    assert abs(sr_mean - expected_mean) < 1e-4, f"Philox-7 SR fold mean={sr_mean} vs expected={expected_mean}"

    # 3D MoE compatibility with per-expert expert_steps.
    w_moe = torch.ones((4, 32, 32), dtype=torch.bfloat16)
    k_moe = torch.full((4, 1024), 48, dtype=torch.int8)
    st_moe: dict[str, object] = {"kahan_i8": k_moe, "expert_steps": torch.tensor([1, 2, 3, 4], dtype=torch.int64)}
    reclaimed = fold_and_release_kahan_slot(
        w_moe, st_moe, seed=SEED_BASE + 1, step_counter=10, capturable=False, graph_policy="prealloc"
    )
    assert reclaimed == 4 * 1024
    assert st_moe["kahan_i8"] is None

    # Capturable prealloc policy preserves tensor identity/data_ptr and zeros slot in-place.
    w_cap = torch.ones((128,), dtype=torch.bfloat16)
    k_cap = torch.full((128,), 50, dtype=torch.int8)
    ptr_before = int(k_cap.data_ptr())
    st_cap: dict[str, object] = {"kahan_i8": k_cap}
    rec_cap = fold_and_release_kahan_slot(
        w_cap, st_cap, seed=SEED_BASE + 2, step_counter=11, capturable=True, graph_policy="prealloc"
    )
    assert rec_cap == 0
    assert st_cap["kahan_i8"] is k_cap and int(k_cap.data_ptr()) == ptr_before
    assert int(k_cap.abs().sum().item()) == 0

    # Negative: wrong weight dtype or mismatched kahan_i8 numel fails closed.
    with pytest.raises(ValueError, match="bfloat16"):
        fold_kahan_i8_philox_sr(torch.ones((16,), dtype=torch.float32), torch.zeros((16,), dtype=torch.int8))
    with pytest.raises(ValueError, match="numel"):
        fold_kahan_i8_philox_sr(torch.ones((16,), dtype=torch.bfloat16), torch.zeros((8,), dtype=torch.int8))


def test_monitor_col11_update_ulp_snr_rho_coarse_window_feeds_warm_tail() -> None:
    """Positive: ZipSRMonitor col 11 accumulates on device with flush_every=32 and drives WarmTail."""
    mon = ZipSRMonitor(device="cpu", ring_capacity=64, flush_every=32)
    latch = WarmTailEscalationLatch(WarmTailConfig(reversible=True))

    assert mon.latest_update_ulp_snr() is None
    for s in range(1, 32):
        mon.begin_step(s)
        mon.record_update_ulp_snr(torch.tensor(0.35), step=s)
        assert mon.maybe_flush(s) == []
    # 32nd step triggers coarse flush with zero per-step .item() during steps 1..31.
    mon.begin_step(32)
    mon.record_step_stats_from_tensors(step=32, update_ulp_snr_rho=torch.tensor(0.35))
    rows = mon.maybe_flush(32)
    assert len(rows) == 32
    assert math.isclose(rows[-1]["zipsr/update_ulp_snr_rho"], 0.35, rel_tol=1e-5)
    latest = mon.latest_update_ulp_snr()
    assert latest is not None and math.isclose(latest, 0.35, rel_tol=1e-5)

    # Feeding flushed coarse-window SNR rows drives escalation cleanly.
    last_dec = None
    for r in rows[:MIN_ESCALATION_STREAK]:
        last_dec = latch.observe(r["zipsr/update_ulp_snr_rho"])
    assert last_dec is not None and last_dec.state == "escalated" and last_dec.just_escalated


def test_switch_mode_folds_kahan_i8_via_philox_sr_noncap_and_cap_prealloc() -> None:
    """Integration: switch_mode('bf16_sr_noeco') folds non-zero kahan_i8 via Philox-7 SR."""
    from zipsr_adamw import ZipSRAdamW

    torch.manual_seed(SEED_BASE + 17)
    # Non-capturable: folds residual into BF16 weight and removes kahan_i8 state key.
    p = torch.nn.Parameter(torch.ones((128, 128), dtype=torch.bfloat16))
    opt = ZipSRAdamW([p], lr=1e-2, mode="bf16_int8_kahan", use_triton=False, warn_untagged_params=False, global_seed=SEED_BASE)
    p.grad = torch.randn_like(p) * 1e-3
    opt.step()
    w_before = p.detach().clone()
    opt.state[p]["kahan_i8"].fill_(64)
    res_off = opt.switch_mode("bf16_sr_noeco")
    assert res_off["kahan_freed"] == 1
    assert "kahan_i8" not in opt.state[p]
    assert not torch.equal(p.detach(), w_before), "kahan_i8 residual was silently dropped!"
    assert float((p.detach().float() - w_before.float()).mean().item()) > 0.0

    # Capturable prealloc: folds residual, zeroes tensor in-place, preserves data_ptr & key.
    p_cap = torch.nn.Parameter(torch.ones((128, 128), dtype=torch.bfloat16))
    opt_cap = ZipSRAdamW(
        [p_cap], lr=1e-2, mode="bf16_int8_kahan", capturable=True, use_triton=False, warn_untagged_params=False, global_seed=SEED_BASE
    )
    p_cap.grad = torch.randn_like(p_cap) * 1e-3
    opt_cap.step()
    k_cap = opt_cap.state[p_cap]["kahan_i8"]
    ptr_before = int(k_cap.data_ptr())
    w_cap_before = p_cap.detach().clone()
    k_cap.fill_(64)
    res_cap = opt_cap.switch_mode("bf16_sr_noeco")
    assert res_cap["kahan_freed"] == 0
    assert opt_cap.state[p_cap]["kahan_i8"] is k_cap
    assert int(k_cap.data_ptr()) == ptr_before
    assert int(k_cap.abs().sum().item()) == 0
    assert not torch.equal(p_cap.detach(), w_cap_before)


def test_reduce_global_ulp_snr_backend_device_selection() -> None:
    """Unit: pure backend-to-device mapping picks CUDA/XPU for NCCL/XCCL and CPU for Gloo."""
    from zipsr_adamw.core import warm_tail as wt_mod

    assert wt_mod._resolve_reduce_device_for_backend("nccl", cuda_available=True, cuda_device=1) == torch.device("cuda", 1)
    assert wt_mod._resolve_reduce_device_for_backend("nccl", cuda_available=False, cuda_device=0) == torch.device("cpu")
    assert wt_mod._resolve_reduce_device_for_backend("xccl", cuda_available=False, xpu_available=True, xpu_device=0) == torch.device("xpu", 0)
    assert wt_mod._resolve_reduce_device_for_backend("gloo", cuda_available=True, cuda_device=0, xpu_available=True) == torch.device("cpu")
