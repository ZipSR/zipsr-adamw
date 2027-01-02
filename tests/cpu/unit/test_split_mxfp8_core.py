# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_split_mxfp8_bounds_and_causal_mask, test_split_mxfp8_delta_bridge, test_split_mxfp8_wrec_materialization, test_warm_tail_and_split_mxfp8)."""
from __future__ import annotations

# --- consolidated from test_split_mxfp8_bounds_and_causal_mask.py ---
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

# --- consolidated from test_split_mxfp8_delta_bridge.py ---
import ast

import pytest
import torch

from tests.conftest import SRC_ROOT
from zipsr_adamw.integrations.split_mxfp8 import quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_bridge import (
    SGLangSplitMXFP8Guard,
    VLLMSplitMXFP8DeltaAdapter,
    emit_split_mxfp8_delta_from_masks,
    split_mxfp8_to_linear_vec32,
)
from zipsr_adamw.sync.split_mxfp8_delta import (
    VEC32_BYTES_PER_PARAM,
    SplitMXFP8CarryDeltaExtractor,
    apply_split_mxfp8_carry_delta,
)


class _LinearQuantRolloutEngine:
    """In-memory rollout engine implementing `ByteScatterTransport` + `finish_weight_update()`."""

    def __init__(self) -> None:
        self.data_bufs: dict[str, torch.Tensor] = {}
        self.scale_bufs: dict[str, torch.Tensor] = {}
        self.finish_calls: int = 0

    def register_weight(self, name: str, data_u8: torch.Tensor, scale_u8: torch.Tensor) -> None:
        self.data_bufs[name] = data_u8.clone()
        self.scale_bufs[name] = scale_u8.clone()

    def scatter_bytes(
        self, name: str, indices: torch.Tensor, values: torch.Tensor, *, is_scale: bool
    ) -> None:
        target = self.scale_bufs[name] if is_scale else self.data_bufs[name]
        target.reshape(-1).index_copy_(0, indices, values)

    def finish_weight_update(self) -> None:
        self.finish_calls += 1


class _IncompleteEngine:
    pass


def test_sync_split_mxfp8_delta_layer_isolation_and_0bit_parity() -> None:
    src = (SRC_ROOT / "sync" / "split_mxfp8_delta.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "integrations" not in node.module
            assert "host_dma" not in node.module
            assert "runtime" not in node.module

    assert VEC32_BYTES_PER_PARAM == pytest.approx(1.03125)
    torch.manual_seed(0)
    w0 = torch.randn(64, 64, dtype=torch.float32) * 0.25
    q0 = quantize_split_mxfp8(w0, base_seed=3, step_counter=1)
    d0, s0 = split_mxfp8_to_linear_vec32(q0)
    assert tuple(d0.shape) == (64, 64) and tuple(s0.shape) == (64, 2)

    w1 = w0.clone()
    w1[0, 0] = w0[0, 0] * 0.5
    q1 = quantize_split_mxfp8(w1, base_seed=3, step_counter=2)
    d1, s1 = split_mxfp8_to_linear_vec32(q1)

    engine = _LinearQuantRolloutEngine()
    engine.register_weight("layers.0.w", d0, s0)
    extractor = SplitMXFP8CarryDeltaExtractor()
    delta = extractor.extract_diff("layers.0.w", d0, s0, d1, s1)
    assert delta.dense_vec32_bytes() == 64 * 64 + 64 * 2
    assert delta.data_indices.numel() >= 1
    assert delta.payload_bytes() < delta.dense_vec32_bytes()

    adapter = VLLMSplitMXFP8DeltaAdapter(engine, engine)
    assert adapter.sync_deltas([delta]) == 1
    assert engine.finish_calls == 1
    assert torch.equal(engine.data_bufs["layers.0.w"], d1)
    assert torch.equal(engine.scale_bufs["layers.0.w"], s1)

    # Direct mask emission (zero snapshot) + in-place apply must also match 0-bit.
    d2_buf, s2_buf = d0.clone(), s0.clone()
    mask_delta = emit_split_mxfp8_delta_from_masks("layers.0.w", q1, d1 != d0, s1 != s0)
    apply_split_mxfp8_carry_delta(d2_buf, s2_buf, mask_delta)
    assert torch.equal(d2_buf, d1) and torch.equal(s2_buf, s1)


def test_split_mxfp8_delta_negative_guards_and_sglang_fallback() -> None:
    d_ok = torch.zeros(32, 32, dtype=torch.uint8)
    s_ok = torch.full((32, 1), 127, dtype=torch.uint8)
    extractor = SplitMXFP8CarryDeltaExtractor()

    with pytest.raises(ValueError, match="Pre-swizzled"):
        extractor.emit_from_masks("w", d_ok, s_ok, d_ok.bool(), s_ok.bool(), is_preswizzled=True)
    with pytest.raises(ValueError, match="pre-swizzled"):
        extractor.emit_from_masks("w", d_ok, torch.full((128, 4), 127, dtype=torch.uint8), d_ok.bool(), torch.zeros(128, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="0xFF"):
        extractor.emit_from_masks("w", d_ok, torch.full((32, 1), 0xFF, dtype=torch.uint8), d_ok.bool(), s_ok.bool())
    with pytest.raises(ValueError, match="e4m3fnuz"):
        SplitMXFP8CarryDeltaExtractor(fp8_dtype_tag="e4m3fnuz")
    with pytest.raises(ValueError, match="finish_weight_update"):
        VLLMSplitMXFP8DeltaAdapter(_IncompleteEngine(), _LinearQuantRolloutEngine())

    guard_fb = SGLangSplitMXFP8Guard(allow_fallback=True)
    assert guard_fb.check_sync_route() == ("sparse_delta", "ok")
    assert guard_fb.check_sync_route(online_quant=True)[0] == "full_reload"
    assert guard_fb.check_sync_route(eplb_enabled=True)[0] == "full_reload"
    assert guard_fb.check_sync_route(fp8_dtype_tag="e4m3fnuz")[0] == "full_reload"

    guard_strict = SGLangSplitMXFP8Guard(allow_fallback=False)
    with pytest.raises(ValueError, match="cdna3_e4m3fnuz_mismatch"):
        guard_strict.check_sync_route(fp8_dtype_tag="e4m3fnuz")

# --- consolidated from test_split_mxfp8_wrec_materialization.py ---
import pytest
import torch

from zipsr_adamw.integrations.split_mxfp8 import (
    MXFP8_E8M0_NAN,
    SUPPORTED_FORWARD_MATERIALIZE_MODES,
    SplitMXFP8Tensor,
    apply_split_mxfp8_writeback,
    dequantize_split_mxfp8,
    materialize_split_mxfp8_forward_weight,
    quantize_split_mxfp8,
)
from zipsr_adamw.integrations.split_mxfp8_s2 import (
    SplitMXFP8S2Tensor,
    apply_split_mxfp8_s2_writeback,
    dequantize_split_mxfp8_s2_wrap4,
    materialize_split_mxfp8_s2_forward_weight,
    quantize_split_mxfp8_s2_wrap4,
)

SEED = 42


@pytest.mark.parametrize("shape", [(64, 64), (50, 37)])
@pytest.mark.parametrize("s4_scale", [14.0, 16.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_materialize_wrec_matches_dequantize_and_differs_from_e4m3(
    shape: tuple[int, int],
    s4_scale: float,
    dtype: torch.dtype,
) -> None:
    """mode='w_rec' is 0-bit identical to dequantize_split_mxfp8 and strictly refines mode='e4m3'."""
    assert SUPPORTED_FORWARD_MATERIALIZE_MODES == ("w_rec", "e4m3")
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    w_src = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25
    smx = quantize_split_mxfp8(w_src, base_seed=SEED, step_counter=3, s4_scale=s4_scale)
    assert smx.fp8_weight_shadow_bytes() == 0

    w_rec = materialize_split_mxfp8_forward_weight(smx, mode="w_rec", dtype=dtype)
    w_e4 = materialize_split_mxfp8_forward_weight(smx, mode="e4m3", dtype=dtype)
    ref = dequantize_split_mxfp8(smx, dtype=dtype)

    view_dt = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert w_rec.shape == shape and w_rec.dtype == dtype
    assert w_e4.shape == shape and w_e4.dtype == dtype
    assert torch.equal(w_rec.view(view_dt), ref.view(view_dt))
    assert not torch.equal(w_rec.view(view_dt), w_e4.view(view_dt))

    mse_rec = float((w_rec.to(torch.float32) - w_src).square().mean().item())
    mse_e4 = float((w_e4.to(torch.float32) - w_src).square().mean().item())
    assert mse_rec < mse_e4 * 0.25
    assert smx.fp8_weight_shadow_bytes() == 0


def test_materialize_inplace_out_preserves_data_ptr_for_s4_and_s2() -> None:
    """In-place out= materialization keeps identical data_ptr() and adds 0 persistent bytes."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
    w_src = torch.randn((64, 96), generator=gen, dtype=torch.float32) * 0.2
    smx = quantize_split_mxfp8(w_src, base_seed=SEED, step_counter=1)
    bpp_before = smx.bytes_per_param()

    out_buf = torch.empty((64, 96), dtype=torch.bfloat16)
    orig_ptr = out_buf.data_ptr()

    ret_e4 = materialize_split_mxfp8_forward_weight(smx, mode="e4m3", dtype=torch.bfloat16, out=out_buf)
    assert ret_e4 is out_buf
    assert ret_e4.data_ptr() == orig_ptr
    fresh_e4 = materialize_split_mxfp8_forward_weight(smx, mode="e4m3", dtype=torch.bfloat16)
    assert torch.equal(out_buf.view(torch.int16), fresh_e4.view(torch.int16))

    ret_wr = materialize_split_mxfp8_forward_weight(smx, mode="w_rec", dtype=torch.bfloat16, out=out_buf)
    assert ret_wr is out_buf
    assert ret_wr.data_ptr() == orig_ptr
    ref_wr = dequantize_split_mxfp8(smx, dtype=torch.bfloat16)
    assert torch.equal(out_buf.view(torch.int16), ref_wr.view(torch.int16))
    assert not torch.equal(out_buf.view(torch.int16), fresh_e4.view(torch.int16))
    assert smx.bytes_per_param() == pytest.approx(bpp_before, abs=0.0)
    assert smx.fp8_weight_shadow_bytes() == 0

    # Same zero-byte in-place contract for 10-bit s2_wrap4 storage.
    s2 = quantize_split_mxfp8_s2_wrap4(w_src, base_seed=SEED, step_counter=1)
    assert s2.fp8_weight_shadow_bytes() == 0
    s2_buf = torch.empty((64, 96), dtype=torch.bfloat16)
    s2_ptr = s2_buf.data_ptr()
    ret_s2_e4 = materialize_split_mxfp8_s2_forward_weight(s2, mode="e4m3", dtype=torch.bfloat16, out=s2_buf)
    assert ret_s2_e4 is s2_buf and ret_s2_e4.data_ptr() == s2_ptr
    snap_s2_e4 = s2_buf.clone()
    ret_s2_wr = materialize_split_mxfp8_s2_forward_weight(s2, mode="w_rec", dtype=torch.bfloat16, out=s2_buf)
    assert ret_s2_wr is s2_buf and ret_s2_wr.data_ptr() == s2_ptr
    ref_s2_wr = dequantize_split_mxfp8_s2_wrap4(s2, dtype=torch.bfloat16)
    assert torch.equal(s2_buf.view(torch.int16), ref_s2_wr.view(torch.int16))
    assert not torch.equal(s2_buf.view(torch.int16), snap_s2_e4.view(torch.int16))


def test_materialize_fail_closed_validation() -> None:
    """Reject 0xFF UE8M0, 0x7F/0xFF E4M3 NaN, invalid mode, and mismatched out shape/dtype/device."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 2)
    w_src = torch.randn((32, 64), generator=gen, dtype=torch.float32) * 0.2
    smx = quantize_split_mxfp8(w_src, base_seed=SEED, step_counter=0)
    s2 = quantize_split_mxfp8_s2_wrap4(w_src, base_seed=SEED, step_counter=0)

    # Reserved UE8M0 0xFF NaN rejected on both modes.
    bad_ue = smx.shared_ue8m0.clone()
    bad_ue[0, 0] = MXFP8_E8M0_NAN
    smx_bad_ue = SplitMXFP8Tensor(
        smx.e4m3_data, bad_ue, smx.s4_residual, smx.orig_shape, smx.padded_shape, smx.tile_dim, smx.s4_scale
    )
    for mode in ("w_rec", "e4m3"):
        with pytest.raises(ValueError, match="0xFF"):
            materialize_split_mxfp8_forward_weight(smx_bad_ue, mode=mode)

    # Reserved E4M3 0x7F and 0xFF NaN bytes rejected on both modes.
    for nan_byte in (0x7F, 0xFF):
        bad_e4_u8 = smx.e4m3_data.view(torch.uint8).clone()
        bad_e4_u8[0, 0] = nan_byte
        smx_bad_e4 = SplitMXFP8Tensor(
            bad_e4_u8.view(torch.float8_e4m3fn),
            smx.shared_ue8m0,
            smx.s4_residual,
            smx.orig_shape,
            smx.padded_shape,
            smx.tile_dim,
            smx.s4_scale,
        )
        for mode in ("w_rec", "e4m3"):
            with pytest.raises(ValueError, match="E4M3 NaN"):
                materialize_split_mxfp8_forward_weight(smx_bad_e4, mode=mode)

    # Invalid mode rejected on both s4 and s2.
    with pytest.raises(ValueError, match="Unsupported forward materialization mode"):
        materialize_split_mxfp8_forward_weight(smx, mode="bf16")
    with pytest.raises(ValueError, match="Unsupported forward materialization mode"):
        materialize_split_mxfp8_s2_forward_weight(s2, mode="fp8")

    # Bad out shape, dtype, and device rejected fail-closed.
    with pytest.raises(ValueError, match="out tensor shape"):
        materialize_split_mxfp8_forward_weight(smx, out=torch.empty((32, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out tensor dtype"):
        materialize_split_mxfp8_forward_weight(
            smx, dtype=torch.bfloat16, out=torch.empty((32, 64), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="out tensor device"):
        materialize_split_mxfp8_forward_weight(
            smx, dtype=torch.bfloat16, out=torch.empty((32, 64), dtype=torch.bfloat16, device="meta")
        )

    # S2 bad E8M0 also fails closed in e4m3 mode.
    bad_s2_ue = s2.shared_ue8m0.clone()
    bad_s2_ue[0, 0] = MXFP8_E8M0_NAN
    s2_bad_ue = SplitMXFP8S2Tensor(s2.e4m3_data, bad_s2_ue, s2.s2_residual, s2.orig_shape, s2.padded_shape)
    with pytest.raises(ValueError, match="0xFF"):
        materialize_split_mxfp8_s2_forward_weight(s2_bad_ue, mode="e4m3")


def test_writeback_use_wrec_wfwd_switch_matches_materialization() -> None:
    """use_wrec_wfwd=True/False in-place writeback matches mode='w_rec'/'e4m3' for s4 and s2."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 3)
    w0 = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.25
    dw = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.002

    # Split-MXFP8 s4_14 writeback path.
    smx0 = quantize_split_mxfp8(w0, base_seed=SEED, step_counter=0)
    smx_plain = apply_split_mxfp8_writeback(
        smx0, dw, sigma=0.002, softlim_mode="knee_c1", base_seed=SEED, step_counter=1
    )
    buf_e4 = torch.empty((64, 64), dtype=torch.bfloat16)
    buf_wr = torch.empty((64, 64), dtype=torch.bfloat16)
    ptr_e4, ptr_wr = buf_e4.data_ptr(), buf_wr.data_ptr()

    smx_e4 = apply_split_mxfp8_writeback(
        smx0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=buf_e4,
        use_wrec_wfwd=False,
    )
    smx_wr = apply_split_mxfp8_writeback(
        smx0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=buf_wr,
        use_wrec_wfwd=True,
    )
    assert buf_e4.data_ptr() == ptr_e4 and buf_wr.data_ptr() == ptr_wr
    assert torch.equal(smx_e4.e4m3_data.view(torch.uint8), smx_plain.e4m3_data.view(torch.uint8))
    assert torch.equal(smx_wr.e4m3_data.view(torch.uint8), smx_plain.e4m3_data.view(torch.uint8))
    assert torch.equal(smx_wr.s4_residual, smx_plain.s4_residual)
    assert smx_wr.bytes_per_param() == pytest.approx(smx0.bytes_per_param(), abs=0.0)

    ref_e4 = materialize_split_mxfp8_forward_weight(smx_plain, mode="e4m3", dtype=torch.bfloat16)
    ref_wr = materialize_split_mxfp8_forward_weight(smx_plain, mode="w_rec", dtype=torch.bfloat16)
    assert torch.equal(buf_e4.view(torch.int16), ref_e4.view(torch.int16))
    assert torch.equal(buf_wr.view(torch.int16), ref_wr.view(torch.int16))
    assert not torch.equal(buf_wr.view(torch.int16), buf_e4.view(torch.int16))

    # Split-MXFP8 s2_wrap4 writeback path.
    s2_0 = quantize_split_mxfp8_s2_wrap4(w0, base_seed=SEED, step_counter=0)
    s2_plain = apply_split_mxfp8_s2_writeback(
        s2_0, dw, sigma=0.002, softlim_mode="knee_c1", base_seed=SEED, step_counter=1
    )
    s2_buf_e4 = torch.empty((64, 64), dtype=torch.bfloat16)
    s2_buf_wr = torch.empty((64, 64), dtype=torch.bfloat16)
    s2_ptr_e4, s2_ptr_wr = s2_buf_e4.data_ptr(), s2_buf_wr.data_ptr()

    s2_e4 = apply_split_mxfp8_s2_writeback(
        s2_0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=s2_buf_e4,
        use_wrec_wfwd=False,
    )
    s2_wr = apply_split_mxfp8_s2_writeback(
        s2_0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=s2_buf_wr,
        use_wrec_wfwd=True,
    )
    assert s2_buf_e4.data_ptr() == s2_ptr_e4 and s2_buf_wr.data_ptr() == s2_ptr_wr
    assert torch.equal(s2_e4.s2_residual, s2_plain.s2_residual)
    assert torch.equal(s2_wr.s2_residual, s2_plain.s2_residual)
    assert s2_wr.bytes_per_param() == pytest.approx(s2_0.bytes_per_param(), abs=0.0)

    ref_s2_e4 = materialize_split_mxfp8_s2_forward_weight(s2_plain, mode="e4m3", dtype=torch.bfloat16)
    ref_s2_wr = materialize_split_mxfp8_s2_forward_weight(s2_plain, mode="w_rec", dtype=torch.bfloat16)
    assert torch.equal(s2_buf_e4.view(torch.int16), ref_s2_e4.view(torch.int16))
    assert torch.equal(s2_buf_wr.view(torch.int16), ref_s2_wr.view(torch.int16))
    assert not torch.equal(s2_buf_wr.view(torch.int16), s2_buf_e4.view(torch.int16))

# --- consolidated from test_warm_tail_and_split_mxfp8.py ---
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
