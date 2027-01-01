# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for Split-MXFP8 448.0 UE8M0 clamp, 3-tier floor, RHT, and causal valid_mask."""
from __future__ import annotations

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_gather import (
    CrestFactorFloorProbe,
    MAX_BF16_FLOOR_DELTA_BPP,
    MAX_BF16_FLOOR_PARAM_FRACTION,
    SplitMXFP8AllGatherRegistry,
    export_split_mxfp8_ckpt,
    is_split_mxfp8_eligible,
    select_three_tier_bf16_floor,
)
from zipsr_adamw.integrations.mxfp4_tetraback import TetraBackConfig, mxfp4_tetraback_quantize
from zipsr_adamw.integrations.split_mxfp8 import (
    MXFP8_E4M3_LEGACY_SAFE_MAX,
    MXFP8_E4M3_SAFE_MAX,
    MXFP8_E8M0_MAX_FINITE,
    MXFP8_E8M0_NAN,
    MXFP8_S4_SCALE_DEFAULT,
    MXFP8_S4_SCALE_LEGACY,
    MXFP8_S4_SCALE_UNBIASED,
    _compute_tile_ue8m0,
    apply_contraction_rht,
    dequantize_split_mxfp8,
    inverse_contraction_rht,
    quantize_split_mxfp8,
    split_mxfp8_linear_forward,
)
from zipsr_adamw.kernels.epilogue_fp8 import quantize_mxfp8_ue8m0_rowwise_ref

SEED_BASE = 4201


def test_mxfp8_448_sweep_ue8m0_clamp_small_weight_rmse_and_s4_ab() -> None:
    """Positive: 448.0 cuts small-weight RMSE vs 440.0 with 0 NaN and clamps extreme UE8M0 <= 0xFE."""
    torch.manual_seed(SEED_BASE)
    assert MXFP8_E4M3_SAFE_MAX == 448.0
    assert MXFP8_E4M3_LEGACY_SAFE_MAX == 440.0

    # 50k+ sweep across 5 orders of magnitude + extreme finite float32 max.
    exps = torch.linspace(-20.0, 20.0, 50_176, dtype=torch.float32)
    w_sw = (torch.sign(torch.randn_like(exps)) * torch.pow(2.0, exps)).reshape(49, 1024)
    q_sw = quantize_split_mxfp8(w_sw, base_seed=SEED_BASE, step_counter=1)
    assert int((q_sw.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_sw.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0

    # [GUARD-W2-FIX-04]: extreme finite input near float32 max MUST clamp UE8M0 <= 0xFE (254).
    extreme = torch.full((32, 32), 3.4e38, dtype=torch.float32)
    exp_u8, eff = _compute_tile_ue8m0(extreme.unsqueeze(0).unsqueeze(0), max_finite=448.0)
    assert int(exp_u8.item()) <= MXFP8_E8M0_MAX_FINITE
    assert int(exp_u8.item()) != MXFP8_E8M0_NAN
    assert bool(torch.isfinite(eff).all().item())
    q_ext = quantize_split_mxfp8(extreme, base_seed=SEED_BASE)
    assert int((q_ext.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_ext.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0

    # Small-weight RMSE improvement on a 32x32 block with a 444.0 outlier.
    tile = torch.randn(32, 32, dtype=torch.float32) * 0.008
    tile[0, 0] = 444.0
    q440 = quantize_split_mxfp8(tile, max_finite=440.0, base_seed=SEED_BASE)
    q448 = quantize_split_mxfp8(tile, max_finite=448.0, base_seed=SEED_BASE)
    e440 = (q440.e4m3_data.to(torch.float32) * torch.ldexp(torch.ones((1, 1)), q440.shared_ue8m0.int() - 127)).reshape(-1)[1:]
    e448 = (q448.e4m3_data.to(torch.float32) * torch.ldexp(torch.ones((1, 1)), q448.shared_ue8m0.int() - 127)).reshape(-1)[1:]
    ref_small = tile.reshape(-1)[1:]
    rmse_440 = float((e440 - ref_small).square().mean().sqrt().item())
    rmse_448 = float((e448 - ref_small).square().mean().sqrt().item())
    assert rmse_448 < rmse_440

    # Unbiased default s4 scale (14.0) with legacy 16.0 compatibility; invalid scale fails closed.
    w_ab = torch.randn(64, 64, dtype=torch.float32) * 0.1
    q_default = quantize_split_mxfp8(w_ab, base_seed=SEED_BASE)
    q14 = quantize_split_mxfp8(w_ab, s4_scale=MXFP8_S4_SCALE_UNBIASED, base_seed=SEED_BASE)
    q16 = quantize_split_mxfp8(w_ab, s4_scale=MXFP8_S4_SCALE_LEGACY, base_seed=SEED_BASE)
    assert MXFP8_S4_SCALE_DEFAULT == 14.0
    assert MXFP8_S4_SCALE_UNBIASED == 14.0
    assert MXFP8_S4_SCALE_LEGACY == 16.0
    assert q_default.s4_scale == 14.0 and q14.s4_scale == 14.0 and q16.s4_scale == 16.0
    assert torch.isfinite(dequantize_split_mxfp8(q14)).all()
    assert torch.isfinite(dequantize_split_mxfp8(q16)).all()
    with pytest.raises(ValueError, match="s4_scale"):
        quantize_split_mxfp8(w_ab, s4_scale=12.0)


def test_causal_valid_mask_zero_bit_non_leakage() -> None:
    """Positive + Negative: future/pad 1e4 outliers cause 0-bit leakage when `valid_mask` is set."""
    torch.manual_seed(SEED_BASE + 1)
    # 1. epilogue_fp8 rowwise MXFP8 reference.
    x_clean = torch.randn(2, 64, dtype=torch.float32) * 0.2
    x_dirty = x_clean.clone()
    x_dirty[:, 24:32] = 1e4  # invalid tail inside the SAME 32-element block [0:32]
    mask = torch.ones((2, 64), dtype=torch.bool)
    mask[:, 24:32] = False

    q_a, s_a = quantize_mxfp8_ue8m0_rowwise_ref(x_clean, valid_mask=mask)
    q_b, s_b = quantize_mxfp8_ue8m0_rowwise_ref(x_dirty, valid_mask=mask)
    assert torch.equal(q_a[:, :24].view(torch.uint8), q_b[:, :24].view(torch.uint8))
    assert torch.equal(s_a, s_b)
    # Non-vacuous control: without valid_mask, the same outlier DOES corrupt block scale s[:, 0].
    _q_u, s_u = quantize_mxfp8_ue8m0_rowwise_ref(x_dirty)
    assert not torch.equal(s_a[:, 0], s_u[:, 0])
    with pytest.raises(TypeError, match="bool"):
        quantize_mxfp8_ue8m0_rowwise_ref(x_clean, valid_mask=mask.to(torch.int64))

    # 2. mxfp4_tetraback activation quantizer.
    cfg = TetraBackConfig(enabled=True)
    xa = x_clean.clone().requires_grad_(True)
    xb = x_dirty.clone().requires_grad_(True)
    ya = mxfp4_tetraback_quantize(xa, cfg, valid_mask=mask)
    yb = mxfp4_tetraback_quantize(xb, cfg, valid_mask=mask)
    assert torch.equal(ya.detach()[:, :24], yb.detach()[:, :24])
    assert torch.equal(yb.detach()[:, 24:32], torch.zeros(2, 8))
    g_out = torch.randn_like(x_clean)
    ya.backward(g_out)
    yb.backward(g_out)
    assert xa.grad is not None and xb.grad is not None
    assert torch.equal(xa.grad[:, :24], xb.grad[:, :24])
    assert torch.equal(xb.grad[:, 24:32], torch.zeros(2, 8))


def test_three_tier_bf16_floor_budget_and_crest_probe_and_ckpt_meta() -> None:
    """Positive: 3-tier selector obeys <= 10% (<= +0.05 B/p) and exports `zipsr_meta`."""
    torch.manual_seed(SEED_BASE + 2)
    named_shapes: list[tuple[str, tuple[int, ...]]] = []
    num_layers = 16
    for i in range(num_layers):
        named_shapes.append((f"layers.{i}.input_layernorm.weight", (128,)))
        named_shapes.append((f"layers.{i}.self_attn.q_proj.weight", (128, 128)))
        named_shapes.append((f"layers.{i}.self_attn.k_proj.weight", (128, 128)))
        named_shapes.append((f"layers.{i}.self_attn.o_proj.weight", (128, 128)))
        named_shapes.append((f"layers.{i}.mlp.gate_proj.weight", (256, 128)))
        named_shapes.append((f"layers.{i}.mlp.down_proj.weight", (128, 256)))

    probe = CrestFactorFloorProbe(probe_steps=50)
    for step in range(50):
        for name, sh in named_shapes:
            if len(sh) == 2:
                t = torch.randn(sh) * 0.1
                if name == "layers.7.mlp.gate_proj.weight":
                    t[0, 0] = 20.0
                probe.observe(name, t)
        done = probe.step_complete()
        assert done == (step == 49)

    sel = probe.finalize_and_freeze(named_shapes, num_layers=num_layers)
    assert probe.frozen is True
    assert sel.bf16_floor_fraction <= MAX_BF16_FLOOR_PARAM_FRACTION + 1e-12
    assert sel.delta_persist_bpp <= MAX_BF16_FLOOR_DELTA_BPP + 1e-12
    assert "layers.0.input_layernorm.weight" in sel.tier1_names
    assert "layers.0.self_attn.o_proj.weight" in sel.tier2_names
    assert "layers.15.self_attn.o_proj.weight" in sel.tier2_names
    assert "layers.7.self_attn.o_proj.weight" not in sel.tier2_names
    assert "layers.7.mlp.gate_proj.weight" in sel.tier3_names
    assert is_split_mxfp8_eligible(
        "layers.7.self_attn.o_proj.weight", (128, 128), 4,
        num_layers=num_layers, sensitivity_policy="tiered_a2", bf16_floor_names=sel.bf16_floor_names,
    )
    assert not is_split_mxfp8_eligible(
        "layers.7.self_attn.o_proj.weight", (128, 128), 4,
        num_layers=num_layers, sensitivity_policy="legacy",
    )

    # Fallback check: legacy default still rejects global o_proj / down_proj.
    reg = SplitMXFP8AllGatherRegistry()
    reg.bf16_floor_meta = sel.to_zipsr_meta()
    ckpt = export_split_mxfp8_ckpt(reg)
    assert ckpt["zipsr_meta"]["policy"] == "tiered_a2"

    # Confirm explicit select_three_tier_bf16_floor respects empty crest scores.
    sel_empty = select_three_tier_bf16_floor(named_shapes, num_layers=num_layers)
    assert sel_empty.tier3_names == ()


def test_transient_contraction_rht_orthogonality_and_canonical_storage() -> None:
    """Positive/Negative: RHT round-trip `< 1e-5` and never mutates stored canonical weights."""
    torch.manual_seed(SEED_BASE + 3)
    x = torch.randn(4, 64, dtype=torch.float32)
    w = torch.randn(64, 64, dtype=torch.float32) * 0.2
    smx = quantize_split_mxfp8(w, base_seed=SEED_BASE)
    e4_before = smx.e4m3_data.clone()
    s4_before = smx.s4_residual.clone()

    for bs in (0, 32, 64):
        xr = apply_contraction_rht(x, rht_block_size=bs, seed=SEED_BASE, step_counter=1)
        x_rec = inverse_contraction_rht(xr, rht_block_size=bs, seed=SEED_BASE, step_counter=1)
        assert float((x_rec - x).abs().max().item()) < 1e-5

    y0 = split_mxfp8_linear_forward(x, smx, rht_block_size=0)
    y32 = split_mxfp8_linear_forward(x, smx, rht_block_size=32, rht_seed=SEED_BASE, step_counter=1)
    y64 = split_mxfp8_linear_forward(x, smx, rht_block_size=64, rht_seed=SEED_BASE, step_counter=1)
    assert float((y32 - y0).abs().max().item()) < 1e-4
    assert float((y64 - y0).abs().max().item()) < 1e-4
    assert torch.equal(smx.e4m3_data, e4_before)
    assert torch.equal(smx.s4_residual, s4_before)
    assert smx.bytes_per_param() == pytest.approx(1.5009765625)

    with pytest.raises(ValueError, match="rht_block_size"):
        apply_contraction_rht(x, rht_block_size=16)
