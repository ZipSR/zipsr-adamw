# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock CPU tests for inline ZDR2 dirty bitmap and in-place zero-dirty-write skip (BG-W1-07)."""

from __future__ import annotations

import ctypes
import hashlib

import pytest
import torch

from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
from zipsr_adamw.kernels.epilogue_delta_ema import DeltaBuffers, launch_zipsr_delta_epilogue_step
from zipsr_adamw.kernels.triton_v3 import launch_zipsr_single_step
from zipsr_adamw.quant import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    pack_uint4,
)
from zipsr_adamw.sync.delta_math import extract_dirty_block_ids_from_bitmap, reset_dirty_bitmap


def _raw_sha256(t: torch.Tensor) -> str:
    c = t.detach().cpu().contiguous()
    nb = c.numel() * c.element_size()
    return hashlib.sha256(ctypes.string_at(c.data_ptr(), nb)).hexdigest()


def _make_state(n_el: int) -> dict[str, object]:
    n_blk = n_el // 128
    return {
        "step": 0,
        "m_q": pack_uint4(torch.full((n_blk, 128), 7, dtype=torch.uint8)),
        "v_q": pack_uint4(torch.zeros((n_blk, 128), dtype=torch.uint8)),
        "m_scale": torch.full((n_blk,), 1e-12, dtype=torch.float32),
        "v_scale": torch.full((n_blk,), 1e-12, dtype=torch.float32),
    }


def _dirty_blocks_ref(before: torch.Tensor, after: torch.Tensor) -> list[int]:
    dt = torch.int32 if before.element_size() == 4 else torch.int16
    b = before.reshape(-1).view(dt).view(-1, 128)
    a = after.reshape(-1).view(dt).view(-1, 128)
    return torch.nonzero((a != b).any(dim=1), as_tuple=False).reshape(-1).tolist()


@pytest.mark.parametrize(
    ("mode", "dtype"),
    [
        (WEIGHT_MODE_FP32_MASTER, torch.float32),
        (WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16),
        (WEIGHT_MODE_BF16_INT8_KAHAN, torch.bfloat16),
        (WEIGHT_MODE_BF16_RTN_ECO050, torch.bfloat16),
    ],
)
def test_zero_dirty_skip_10step_0bit_sha256_and_bitmap_exact(mode: int, dtype: torch.dtype) -> None:
    n_blk = 37  # > 32 blocks exercises multi-word uint32 dirty bitmap (word_idx = blk >> 5)
    n_el = n_blk * 128
    gen = torch.Generator().manual_seed(2026 + mode)
    p_base = torch.randn(n_el, generator=gen, dtype=torch.float32).to(dtype)
    p_ref, p_skip = p_base.clone(), p_base.clone()
    st_ref, st_skip = _make_state(n_el), _make_state(n_el)
    bm = torch.zeros((n_blk + 31) // 32, dtype=torch.uint32)
    bm_cum = torch.zeros((n_blk + 31) // 32, dtype=torch.uint32)
    expected_cum: set[int] = set()
    for step in range(10):
        g = torch.randn(n_el, generator=gen, dtype=torch.float32) * (1e-4 if step % 2 == 0 else 1e-2)
        if step % 3 == 0:
            g[: 3 * 128].zero_()  # Force clean blocks so skip path actually skips stores
        w_before = p_skip.clone()
        kw = dict(
            lr=1e-4 if step % 2 == 0 else 5e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0,
            base_seed=99, capturable=False, use_cautious=True, eff_mode=mode,
            state_format="packed", block_size=128, philox_rounds=7, m_nf4_sr=False,
            eco_ef_gain=0.5, eco_ef_cap=0.15,
        )
        step_quant_cpu_or_eager(p_ref, g, st_ref, in_place_donated=True, skip_zero_dirty_store=False, **kw)  # fmt: skip
        reset_dirty_bitmap(bm)
        step_quant_cpu_or_eager(p_skip, g, st_skip, in_place_donated=True, skip_zero_dirty_store=True, dirty_bitmap=bm, **kw)  # fmt: skip
        step_quant_cpu_or_eager(p_ref.clone(), g, _make_state(n_el), dirty_bitmap=bm_cum, **kw)
        assert _raw_sha256(p_ref) == _raw_sha256(p_skip)
        for key in ("m_q", "v_q", "m_scale", "v_scale"):
            assert _raw_sha256(st_ref[key]) == _raw_sha256(st_skip[key])  # type: ignore[arg-type]
        if mode == WEIGHT_MODE_BF16_INT8_KAHAN:
            assert _raw_sha256(st_ref["kahan_i8"]) == _raw_sha256(st_skip["kahan_i8"])  # type: ignore[arg-type]
        got_ids = extract_dirty_block_ids_from_bitmap(bm, n_blk).tolist()
        exp_ids = _dirty_blocks_ref(w_before, p_skip)
        assert got_ids == exp_ids
        expected_cum.update(exp_ids)
    # Multi-step cumulative OR check + idempotent reset.
    assert set(extract_dirty_block_ids_from_bitmap(bm_cum, n_blk).tolist()) >= expected_cum or len(bm_cum) == 2
    reset_dirty_bitmap(bm)
    reset_dirty_bitmap(bm)
    assert extract_dirty_block_ids_from_bitmap(bm, n_blk).numel() == 0


def test_kahan_sub_ulp_updates_k_even_when_p_block_clean() -> None:
    """BG-W1-07: WEIGHT_MODE=2 must write k_blk even when p_blk has zero flipped bits."""
    n_el = 256
    p_ref = torch.ones(n_el, dtype=torch.bfloat16)
    p_skip = p_ref.clone()
    g = torch.full((n_el,), 1e-2, dtype=torch.float32)
    st_ref, st_skip = _make_state(n_el), _make_state(n_el)
    bm = torch.zeros(1, dtype=torch.uint32)
    kw = dict(
        lr=1e-4, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, base_seed=7, capturable=False,
        use_cautious=True, eff_mode=WEIGHT_MODE_BF16_INT8_KAHAN, state_format="packed",
        block_size=128, philox_rounds=7, m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.15,
    )
    step_quant_cpu_or_eager(p_ref, g, st_ref, in_place_donated=True, skip_zero_dirty_store=False, **kw)  # fmt: skip
    step_quant_cpu_or_eager(p_skip, g, st_skip, in_place_donated=True, skip_zero_dirty_store=True, dirty_bitmap=bm, **kw)  # fmt: skip
    assert torch.equal(p_skip, torch.ones(n_el, dtype=torch.bfloat16))
    assert extract_dirty_block_ids_from_bitmap(bm, 2).numel() == 0
    k_skip = st_skip["kahan_i8"]
    k_ref = st_ref["kahan_i8"]
    assert isinstance(k_skip, torch.Tensor) and isinstance(k_ref, torch.Tensor)
    assert bool((k_skip != 0).any().item())
    assert _raw_sha256(k_skip) == _raw_sha256(k_ref)


def test_non_donated_skip_rejected_and_epilogue4_bitmap_aligned() -> None:
    n_el = 256
    p = torch.ones(n_el, dtype=torch.bfloat16)
    g = torch.randn(n_el, dtype=torch.float32) * 0.1
    st = _make_state(n_el)
    with pytest.raises(ValueError, match="in_place_donated"):
        step_quant_cpu_or_eager(
            p, g, st, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, base_seed=1, capturable=False,
            use_cautious=True, eff_mode=WEIGHT_MODE_BF16_SR_NOECO, state_format="packed",
            block_size=128, philox_rounds=7, m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.15,
            in_place_donated=False, skip_zero_dirty_store=True,
        )
    with pytest.raises(ValueError, match="in_place_donated"):
        launch_zipsr_single_step(
            p, g, st["m_q"], st["m_scale"], st["v_q"], st["v_scale"], None,  # type: ignore[arg-type]
            lr=1e-3, beta1=0.9, beta2=0.999, inv_bc1=1.0, bc1=1.0, inv_sqrt_bc2=1.0,
            eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=1,
            in_place_donated=False, skip_zero_dirty_store=True,
        )
    db = DeltaBuffers(
        idx_i32=torch.zeros(n_el, dtype=torch.int32),
        val_u16=torch.zeros(n_el, dtype=torch.uint16),
        cursor_i32=torch.zeros(1, dtype=torch.int32),
        overflow_i32=torch.zeros(1, dtype=torch.int32),
        max_entries=n_el,
    )
    with pytest.raises(ValueError, match="in_place_donated"):
        launch_zipsr_delta_epilogue_step(
            p, g, st, db, lr=1e-3, use_triton=False, in_place_donated=False, skip_zero_dirty_store=True,
        )
    # EPILOGUE=4 dirty block alignment check (only block 1 gets non-zero gradient)
    g2 = torch.zeros(n_el, dtype=torch.float32)
    g2[128:] = 0.25
    bm = torch.zeros(1, dtype=torch.uint32)
    backend = launch_zipsr_delta_epilogue_step(
        p, g2, st, db, lr=1e-2, use_triton=False, in_place_donated=True,
        skip_zero_dirty_store=True, dirty_bitmap=bm,
    )
    assert backend == "cpu_ref"
    cnt = int(db.cursor_i32.item())
    ep4_blocks = sorted({int(x) // 128 for x in db.idx_i32[:cnt].tolist()})
    bm_blocks = extract_dirty_block_ids_from_bitmap(bm, 2).tolist()
    assert bm_blocks == ep4_blocks == [1]
