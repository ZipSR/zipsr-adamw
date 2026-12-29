# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU contracts for `PLUS-4b` linear `vec32` Split-MXFP8 carry-flip delta bridge."""
from __future__ import annotations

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
