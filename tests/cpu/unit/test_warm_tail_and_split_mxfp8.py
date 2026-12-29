# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for Layer-0 warm-tail escalation latch and isotropic 32x32 Split-MXFP8."""
from __future__ import annotations

import pytest
import torch

from zipsr_adamw.core.warm_tail import (
    BANNED_TAIL_MODES,
    WarmTailConfig,
    WarmTailEscalationLatch,
    apply_kahan_residual_step,
    validate_no_banned_tail_mode,
)
from zipsr_adamw.integrations.split_mxfp8 import (
    MXFP8_E8M0_NAN,
    SplitMXFP8Tensor,
    dequantize_split_mxfp8,
    derive_vec32_swizzled_scales,
    probe_mxfp8_hardware_route,
    quantize_split_mxfp8,
)


def test_warm_tail_banned_modes_and_config_guards() -> None:
    for banned in sorted(BANNED_TAIL_MODES):
        with pytest.raises(ValueError, match="permanently disabled"):
            validate_no_banned_tail_mode(banned)
    with pytest.raises(ValueError, match="min_consecutive_steps must be >= 16"):
        WarmTailConfig(min_consecutive_steps=8)
    with pytest.raises(ValueError, match="graph_policy"):
        WarmTailConfig(graph_policy="dynamic_alloc")


def test_warm_tail_monotonic_latch_graph_policies_and_consensus() -> None:
    # Prealloc policy: never allocates dynamically inside graph replay.
    latch_pre = WarmTailEscalationLatch(
        WarmTailConfig(min_consecutive_steps=16, ulp_snr_threshold=0.5, capturable=True, graph_policy="prealloc")
    )
    for _ in range(15):
        d = latch_pre.observe(0.2)
        assert not d.escalated and not d.just_escalated
    # One step above threshold resets the streak.
    assert not latch_pre.observe(0.8).escalated
    assert latch_pre.consecutive_below == 0
    for _ in range(15):
        assert not latch_pre.observe(0.2).escalated
    # 16th consecutive low step triggers one-way escalation.
    d_trig = latch_pre.observe(0.2)
    assert d_trig.escalated and d_trig.just_escalated
    assert d_trig.allocate_residual_now is False and d_trig.use_prealloc_slot is True
    assert d_trig.graph_invalidate_on_escalation is False
    # Never flaps back even if SNR recovers.
    d_after = latch_pre.observe(10.0)
    assert d_after.escalated and not d_after.just_escalated and latch_pre.transition_count == 1

    # invalidate_once policy emits invalidation strictly once at transition boundary.
    latch_inv = WarmTailEscalationLatch(
        WarmTailConfig(min_consecutive_steps=16, capturable=True, graph_policy="invalidate_once")
    )
    for _ in range(15):
        assert not latch_inv.observe(0.1).graph_invalidate_on_escalation
    assert latch_inv.observe(0.1).graph_invalidate_on_escalation is True
    assert latch_inv.observe(0.1).graph_invalidate_on_escalation is False

    # FSDP2/HSDP MAX consensus blocks split-brain escalation when peer reports higher SNR.
    latch_sync = WarmTailEscalationLatch(WarmTailConfig(min_consecutive_steps=16, ulp_snr_threshold=0.5))
    for _ in range(20):
        d = latch_sync.observe(0.1, reduce_max_fn=lambda local_v: max(local_v, 0.9))
        assert not d.escalated and d.global_ulp_snr == pytest.approx(0.9)

    # Anomaly fuse trips cleanly on > 0.003 nats spike or non-finite values.
    assert latch_pre.check_anomaly_fuse(loss_delta_nats=0.001) is False
    assert latch_pre.check_anomaly_fuse(loss_delta_nats=0.004) is True
    assert latch_pre.state == "circuit_broken" and latch_pre.observe(0.0).escalated is False


def test_kahan_residual_preserves_sub_ulp_updates() -> None:
    w_naive = torch.ones((64,), dtype=torch.bfloat16)
    w_kahan = torch.ones((64,), dtype=torch.bfloat16)
    res = torch.zeros((64,), dtype=torch.float32)
    step = torch.full((64,), 1e-3, dtype=torch.float32)
    for _ in range(100):
        w_naive.copy_((w_naive.float() + step).to(torch.bfloat16))
        apply_kahan_residual_step(w_kahan, res, step)
    target = 1.0 + 100 * 1e-3
    assert float((w_naive.float() - target).abs().mean().item()) > 0.05
    assert float((w_kahan.float() + res - target).abs().mean().item()) < 1e-5


def test_split_mxfp8_hardware_routing_fail_closed() -> None:
    r100 = probe_mxfp8_hardware_route(10, 0)
    assert (
        r100.backend == "tcgen05_tmem"
        and r100.allow_tcgen05 is True
        and r100.allow_tmem is True
        and r100.allow_sm10x_grouped_mxfp8 is True
    )
    r103 = probe_mxfp8_hardware_route(10, 3)
    assert (
        r103.backend == "tcgen05_tmem"
        and r103.allow_tcgen05 is True
        and r103.allow_tmem is True
        and r103.allow_sm10x_grouped_mxfp8 is True
    )
    r120 = probe_mxfp8_hardware_route(12, 0)
    assert (
        r120.backend == "mma_sync_mxf8f6f4"
        and r120.allow_tcgen05 is False
        and r120.allow_tmem is False
        and r120.allow_sm10x_grouped_mxfp8 is False
    )
    for maj, minr in ((9, 0), (8, 9), (8, 0), (7, 5)):
        with pytest.raises(RuntimeError, match="requires sm_10x or sm_12x"):
            probe_mxfp8_hardware_route(maj, minr)


def test_split_mxfp8_quant_dequant_swizzle_and_nan_rejection() -> None:
    gen = torch.Generator().manual_seed(31415)
    w = torch.randn((128, 128), generator=gen, dtype=torch.float32)
    q = quantize_split_mxfp8(w, base_seed=42, step_counter=1)
    assert q.fp8_weight_shadow_bytes() == 0
    # 1.0 (e4m3) + 0.5 (s4) + 1/1024 (ue8m0) = 1.5009765625 B/p.
    assert q.bytes_per_param() == pytest.approx(1.5009765625)
    assert int((q.e4m3_data.view(torch.uint8) == 0x7F).sum().item()) == 0
    assert int((q.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0

    w_rec = dequantize_split_mxfp8(q)
    w_e4_only = dequantize_split_mxfp8(
        SplitMXFP8Tensor(q.e4m3_data, q.shared_ue8m0, torch.full_like(q.s4_residual, 0x88), q.orig_shape, q.padded_shape)
    )
    err_split = float((w_rec - w).norm().item() / w.norm().item())
    err_e4 = float((w_e4_only - w).norm().item() / w.norm().item())
    assert err_split < err_e4 * 0.5
    assert err_split < 0.01

    # Unaligned shape checks 128-row tail zero-padding & bidirectional fwd/bwd VEC32 metadata views.
    w_u = torch.randn((100, 70), generator=gen, dtype=torch.float32)
    q_u = quantize_split_mxfp8(w_u, base_seed=9, step_counter=2)
    swz_fwd, meta_fwd = derive_vec32_swizzled_scales(q_u, direction="fwd")
    swz_bwd, meta_bwd = derive_vec32_swizzled_scales(q_u, direction="bwd")
    assert swz_fwd.shape[0] % 128 == 0 and swz_fwd.shape[1] % 4 == 0
    assert swz_bwd.shape[0] % 128 == 0 and swz_bwd.shape[1] % 4 == 0
    assert meta_fwd["fp8_weight_shadow_bytes"] == 0 and meta_bwd["fp8_weight_shadow_bytes"] == 0
    assert meta_fwd["vec32_meta_pct"] == pytest.approx(3.125)

    # E8M0 == 0xFF NaN rejection on both dequant and swizzle derivation.
    bad_ue = q_u.shared_ue8m0.clone()
    bad_ue[0, 0] = MXFP8_E8M0_NAN
    q_bad = SplitMXFP8Tensor(q_u.e4m3_data, bad_ue, q_u.s4_residual, q_u.orig_shape, q_u.padded_shape)
    with pytest.raises(ValueError, match="0xFF"):
        dequantize_split_mxfp8(q_bad)
    with pytest.raises(ValueError, match="0xFF"):
        derive_vec32_swizzled_scales(q_bad, direction="fwd")
