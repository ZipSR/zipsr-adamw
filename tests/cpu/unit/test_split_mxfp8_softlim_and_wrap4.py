# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU unit tests for Split-MXFP8 s4_14 sync, knee_c1 soft limiter, and s2_wrap4 E4M5."""
from __future__ import annotations
import pytest
import torch
from zipsr_adamw.integrations.split_mxfp8 import MXFP8_E8M0_NAN, apply_split_mxfp8_writeback, dequantize_split_mxfp8, quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_s2 import (
    BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4,
    RESIDUAL_TRAFFIC_REDUCTION_VS_S4_PCT,
    S2_ELEMS_PER_U32,
    S2_ELEMS_PER_U8,
    SOFTLIM_DEFAULT_K,
    SUB2BP_QUALIFICATION_STATUS,
    SplitMXFP8S2Tensor,
    apply_split_mxfp8_s2_writeback,
    apply_writeback_soft_limiter,
    dequantize_split_mxfp8_s2_wrap4,
    pack_s2_u32,
    pack_s2_u8,
    quantize_split_mxfp8_s2_wrap4,
    softlim_knee_c1,
    unpack_s2_u32,
    unpack_s2_u8,
    validate_s2_residual_spec,
)
SEED = 42
def test_s4_14_eliminates_small_step_deadzone_vs_legacy_16() -> None:
    """Steady small-drift projection ratio recovers near 1.0 under s4_14 vs collapsed s4_16."""
    torch.manual_seed(SEED)
    w0 = torch.randn(64, 64, dtype=torch.float32) * 0.2 + 0.5
    step_dir = torch.full_like(w0, 3e-4)
    def _run_drift(scale: float) -> float:
        q = quantize_split_mxfp8(w0, base_seed=SEED, step_counter=0, s4_scale=scale)
        for st in range(1, 201):
            w_cur = dequantize_split_mxfp8(q, dtype=torch.float32) + step_dir
            q = quantize_split_mxfp8(w_cur, base_seed=SEED, step_counter=st, s4_scale=scale)
        dw = dequantize_split_mxfp8(q, dtype=torch.float32) - w0
        target = step_dir * 200.0
        return float((dw * target).sum().item() / (target * target).sum().item())
    proj_14 = _run_drift(14.0)
    proj_16 = _run_drift(16.0)
    assert 0.85 <= proj_14 <= 1.15
    assert proj_16 < 0.55
    assert proj_14 > proj_16 * 1.8
def test_softlim_knee_c1_core_identity_guards_and_spike_suppression() -> None:
    """knee_c1(3.5) preserves core bit-exact, suppresses 500x spikes, and rejects bad sigma."""
    torch.manual_seed(SEED)
    assert SOFTLIM_DEFAULT_K == 3.5
    sigma = 0.003
    # Exact core identity for |u| <= (k - 1) * sigma = 2.5 * sigma.
    core = torch.linspace(-2.5 * sigma, 2.5 * sigma, 1001, dtype=torch.float32)
    out_knee = softlim_knee_c1(core, sigma=sigma, k=3.5)
    assert torch.equal(out_knee, core)
    # Odd symmetry, C1 continuity at |u|=2.5*sigma, strict tail bound under 500x spike.
    spikes = torch.tensor([-500.0 * sigma, -10.0 * sigma, 2.5 * sigma, 10.0 * sigma, 500.0 * sigma])
    limited = softlim_knee_c1(spikes, sigma=torch.tensor(sigma), k=3.5)
    assert torch.allclose(limited[:1], -limited[-1:], atol=1e-7)
    assert torch.allclose(limited[1:2], -limited[3:4], atol=1e-7)
    assert float(limited.abs().max().item()) <= 3.5 * sigma + 1e-7
    eps = 1e-2 * sigma
    tau0 = 2.5 * sigma
    slope_left = float((softlim_knee_c1(torch.tensor(tau0), sigma=sigma) - softlim_knee_c1(torch.tensor(tau0 - eps), sigma=sigma)).item() / eps)
    slope_right = float((softlim_knee_c1(torch.tensor(tau0 + eps), sigma=sigma) - softlim_knee_c1(torch.tensor(tau0), sigma=sigma)).item() / eps)
    assert abs(slope_left - 1.0) < 1e-4
    assert abs(slope_right - 1.0) < 1e-3
    # Dispatch modes + split_mxfp8 writeback hook (+0 B/p).
    assert torch.equal(apply_writeback_soft_limiter(spikes, sigma=None, mode="none"), spikes)
    w_init = torch.randn(64, 64, dtype=torch.float32) * 0.2
    smx_0 = quantize_split_mxfp8(w_init, base_seed=SEED)
    dw_spike = torch.randn_like(w_init) * sigma
    dw_spike[0, 0] = 500.0 * sigma
    smx_1 = apply_split_mxfp8_writeback(smx_0, dw_spike, sigma=sigma, softlim_mode="knee_c1", k=3.5, base_seed=SEED, step_counter=1)
    assert smx_1.bytes_per_param() == pytest.approx(smx_0.bytes_per_param(), abs=0.0)
    assert smx_1.s4_scale == 14.0
    # Fail-closed validation (forbid sigma=None / block-local vector / invalid k or mode).
    with pytest.raises(ValueError, match="layer-global scalar"):
        softlim_knee_c1(core, sigma=None)
    with pytest.raises(ValueError, match="numel == 1"):
        softlim_knee_c1(core, sigma=torch.ones(32))
    with pytest.raises(ValueError, match="finite and > 0"):
        softlim_knee_c1(core, sigma=0.0)
    with pytest.raises(ValueError, match="finite and > 0"):
        softlim_knee_c1(core, sigma=float("nan"))
    with pytest.raises(ValueError, match="finite and > 0"):
        softlim_knee_c1(core, sigma=torch.tensor(-1.0))
    with pytest.raises(ValueError, match="k > 1.0"):
        softlim_knee_c1(core, sigma=sigma, k=1.0)
    with pytest.raises(ValueError, match="Unsupported softlim mode"):
        apply_writeback_soft_limiter(core, sigma=sigma, mode="hard")
    # VEC32 Monte Carlo: 500x tail spikes inflate UE8M0 upshift; knee_c1 suppresses it.
    n_blocks = 20_000
    w_blk = torch.randn(n_blocks, 32, dtype=torch.float32)
    w_blk = w_blk / w_blk.square().mean(dim=-1, keepdim=True).sqrt()
    u_raw = torch.randn_like(w_blk) * 0.003
    spike_mask = torch.rand_like(u_raw) < 0.0005
    u_raw = torch.where(spike_mask, u_raw + torch.sign(torch.randn_like(u_raw)) * (500.0 * 0.003), u_raw)
    u_lim = softlim_knee_c1(u_raw, sigma=0.003, k=3.5)
    def _upshift_rate(delta: torch.Tensor) -> tuple[float, float]:
        e_before = torch.ceil(torch.log2(w_blk.abs().amax(dim=-1).clamp_min(1e-12) / 448.0))
        e_after = torch.ceil(torch.log2((w_blk + delta).abs().amax(dim=-1).clamp_min(1e-12) / 448.0))
        diff = e_after - e_before
        return float((diff >= 1).float().mean().item()), float((diff >= 2).float().mean().item())
    raw_ge1, _ = _upshift_rate(u_raw)
    lim_ge1, _ = _upshift_rate(u_lim)
    assert raw_ge1 > lim_ge1
    assert lim_ge1 <= 0.001
    # Large-step (0.05) 500x spike: unclipped triggers >=+2 cascade, knee_c1 eliminates it.
    u_big = torch.randn_like(w_blk) * 0.05
    u_big = torch.where(spike_mask, u_big + torch.sign(torch.randn_like(u_big)) * (500.0 * 0.05), u_big)
    _, raw_ge2 = _upshift_rate(u_big)
    _, lim_ge2 = _upshift_rate(softlim_knee_c1(u_big, sigma=0.05, k=3.5))
    assert raw_ge2 > 0.005
    assert lim_ge2 == 0.0
def test_s2_wrap4_packing_bytes_unbiased_and_s3_rejection() -> None:
    """s2_wrap4 packs 4/u8 & 16/u32 at 1.2509765625 B/p, unbiased carry wrap, rejects s3."""
    torch.manual_seed(SEED)
    assert S2_ELEMS_PER_U8 == 4
    assert S2_ELEMS_PER_U32 == 16
    assert BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4 == pytest.approx(1.2509765625, abs=0.0)
    assert RESIDUAL_TRAFFIC_REDUCTION_VS_S4_PCT == -50.0
    assert SUB2BP_QUALIFICATION_STATUS == "EXPERIMENTAL_SUB2BP_SFT_RLVR"
    # Bit-exact 4/u8 and 16/u32 packing roundtrip (zero cross-word split).
    codes = torch.randint(-2, 2, (163,), dtype=torch.int8)
    packed_u8 = pack_s2_u8(codes)
    assert packed_u8.dtype == torch.uint8 and packed_u8.numel() == (163 + 3) // 4
    assert torch.equal(unpack_s2_u8(packed_u8, 163), codes.to(dtype=torch.float32))
    packed_u32 = pack_s2_u32(codes)
    assert packed_u32.dtype == torch.uint32 and packed_u32.numel() == (163 + 15) // 16
    assert torch.equal(unpack_s2_u32(packed_u32, 163), codes.to(dtype=torch.float32))
    # Verify exact zero-cross-word 2-bit lane positions inside each 32-bit word via int64 view.
    words_i64 = packed_u32.view(torch.int32).to(dtype=torch.int64) & 0xFFFFFFFF
    for idx in range(163):
        lane = (int(words_i64[idx // 16].item()) >> ((idx % 16) * 2)) & 0x3
        assert lane - 2 == int(codes[idx].item())
    with pytest.raises(ValueError, match="uint32 or int32"):
        unpack_s2_u32(packed_u8, 16)
    # Exact byte accounting and -50% residual traffic vs s4.
    w = torch.randn(128, 128, dtype=torch.float32) * 0.25
    q_s2 = quantize_split_mxfp8_s2_wrap4(w, base_seed=SEED, step_counter=1)
    q_s4 = quantize_split_mxfp8(w, base_seed=SEED, step_counter=1)
    assert isinstance(q_s2, SplitMXFP8S2Tensor)
    assert q_s2.fp8_weight_shadow_bytes() == 0
    assert q_s2.bytes_per_param() == pytest.approx(1.2509765625, abs=0.0)
    assert q_s2.s2_residual.numel() * 2 == q_s4.s4_residual.numel()
    assert q_s2.s2_residual_u32().dtype == torch.uint32
    assert q_s2.s2_residual_u32().numel() == (128 * 128) // 16
    assert int((q_s2.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_s2.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0
    # Binade-boundary & extreme finite safety (UE8M0 <= 0xFE, E4M3 != 0x7F/0xFF).
    extreme = torch.full((32, 32), 3.4e38, dtype=torch.float32)
    q_ext = quantize_split_mxfp8_s2_wrap4(extreme, base_seed=SEED, step_counter=0)
    assert int((q_ext.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_ext.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0
    edge = torch.full((32, 32), 1.9375, dtype=torch.float32)
    edge[0, :4] = torch.tensor([-2.0, 0.0, 448.0, -448.0])
    q_edge = quantize_split_mxfp8_s2_wrap4(edge, base_seed=SEED, step_counter=0)
    assert int((q_edge.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_edge.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0
    assert bool(torch.isfinite(dequantize_split_mxfp8_s2_wrap4(q_edge)).all().item())
    # Multi-step unbiasedness across binade boundary (1.875 -> 2.0) and normal tiles.
    probe_vals = torch.full((32, 32), 1.91, dtype=torch.float32)
    probe_vals[0, 0] = 2.0  # anchor tile scale at 2^0 so 1.91 sits right below 2.0 binade
    probe_vals[0, 1] = -1.91
    acc = torch.zeros_like(probe_vals)
    n_mc = 256
    for st in range(n_mc):
        acc += dequantize_split_mxfp8_s2_wrap4(
            quantize_split_mxfp8_s2_wrap4(probe_vals, base_seed=SEED, step_counter=st)
        )
    mean_rec = acc / float(n_mc)
    assert float((mean_rec - probe_vals).abs().max().item()) < 0.015
    # Unaligned shape roundtrip + writeback integration + NaN rejection.
    w_u = torch.randn(100, 70, dtype=torch.float32) * 0.1
    q_u = quantize_split_mxfp8_s2_wrap4(w_u, base_seed=SEED, step_counter=3)
    w_u_rec = dequantize_split_mxfp8_s2_wrap4(q_u)
    assert w_u_rec.shape == (100, 70) and bool(torch.isfinite(w_u_rec).all().item())
    q_u_wb = apply_split_mxfp8_s2_writeback(
        q_u, torch.randn_like(w_u) * 0.002, sigma=0.002, softlim_mode="knee_c1", base_seed=SEED, step_counter=4
    )
    assert q_u_wb.orig_shape == (100, 70)
    bad_ue = q_u.shared_ue8m0.clone()
    bad_ue[0, 0] = MXFP8_E8M0_NAN
    with pytest.raises(ValueError, match="0xFF"):
        dequantize_split_mxfp8_s2_wrap4(
            SplitMXFP8S2Tensor(q_u.e4m3_data, bad_ue, q_u.s2_residual, q_u.orig_shape, q_u.padded_shape)
        )
    # Explicit rejection of s3 / 3-bit residual & invalid inputs.
    for bad_mode in ("s3", "s3_8_wrap", "s3_6"):
        with pytest.raises(ValueError, match="s3"):
            validate_s2_residual_spec(bad_mode)
        with pytest.raises(ValueError, match="s3"):
            quantize_split_mxfp8_s2_wrap4(w, residual_mode=bad_mode)
    with pytest.raises(ValueError, match="s3"):
        quantize_split_mxfp8_s2_wrap4(w, residual_bits=3)
    with pytest.raises(ValueError, match="residual_bits"):
        validate_s2_residual_spec("s2_wrap4", 4)
    with pytest.raises(ValueError, match="residual_mode"):
        validate_s2_residual_spec("s2_sym3", 2)
    with pytest.raises(ValueError, match="2D tensor"):
        quantize_split_mxfp8_s2_wrap4(torch.zeros(16))
    with pytest.raises(ValueError, match="finite weights"):
        quantize_split_mxfp8_s2_wrap4(torch.full((32, 32), float("nan")))
    with pytest.raises(ValueError, match="global_elem_offset"):
        quantize_split_mxfp8_s2_wrap4(w, global_elem_offset=-1)
