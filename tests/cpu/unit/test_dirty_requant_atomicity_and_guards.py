# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative regression tests for REQ-01 (atomicity/fencing) and REQ-02 (explicit ver/slot)."""
from __future__ import annotations

import pytest
import torch

import zipsr_adamw.sync.dirty_requant as dq_mod
from zipsr_adamw.sync.delta_math import SLICE_GUARD_FENCED, SLICE_GUARD_OPEN
from zipsr_adamw.sync.dirty_requant import (
    AnchorFullSyncRequired,
    dirty_requant_mxfp8_inplace_,
    dirty_requant_nvfp4_inplace_,
    init_nvfp4_hysteresis_state,
    quantize_mxfp8_full_ref,
    quantize_nvfp4_full_ref,
    swizzle_128x4_5d_tensor,
)
from zipsr_adamw.sync.ring import SliceGuardTable

_SEED_BASE = 4201


def _register_slice(table: SliceGuardTable, key: str, q_buf: torch.Tensor, *, slot_id: int = 0, epoch: int = 1, ver: int = 0) -> None:
    table.register_slice(
        key,
        layer_name="layer0",
        logical_expert_id=0,
        physical_slot_id=slot_id,
        slice_offset=0,
        slice_numel=int(q_buf.numel()),
        epoch_token=epoch,
        data_ptr=int(q_buf.data_ptr()),
        slice_ver=ver,
    )


def test_req01_mxfp8_upfront_validation_prevents_torn_write() -> None:
    """Negative control: malformed scale buffers fail before mutating q or slice_ver."""
    gen = torch.Generator().manual_seed(_SEED_BASE)
    w = torch.randn((128, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    q_buf, s_buf = quantize_mxfp8_full_ref(w)
    q_snap = q_buf.view(torch.uint8).clone()
    table = SliceGuardTable()
    _register_slice(table, "layer0.e0", q_buf, slot_id=0, epoch=1, ver=0)

    w_mod = w.clone()
    w_mod[0, 0] = 3.0
    bad_scale = torch.zeros((10,), dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale"):
        dirty_requant_mxfp8_inplace_(
            w_mod, torch.tensor([0], dtype=torch.int64), q_buf, bad_scale,
            layout_kind="flashinfer_128x4_5d",
            slice_guard_table=table, slice_key="layer0.e0", expected_epoch=1,
            expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=0,
        )
    assert torch.equal(q_buf.view(torch.uint8), q_snap)
    assert table.get_slice_ver("layer0.e0") == 0
    guard = table.get_guard("layer0.e0")
    assert guard is not None and guard.state == SLICE_GUARD_OPEN

    # Positive control: valid swizzled scale succeeds and advances slice_ver 0 -> 1.
    s_swz = swizzle_128x4_5d_tensor(s_buf)
    dirty_requant_mxfp8_inplace_(
        w_mod, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
        layout_kind="flashinfer_128x4_5d",
        slice_guard_table=table, slice_key="layer0.e0", expected_epoch=1,
        expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=0,
    )
    assert table.get_slice_ver("layer0.e0") == 1
    q_ref, s_ref = quantize_mxfp8_full_ref(w_mod)
    assert torch.equal(q_buf.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_swz, swizzle_128x4_5d_tensor(s_ref))


def test_req01_mid_write_exception_fences_slice_guard() -> None:
    """Negative control: mid-write exception fences guard and rejects subsequent deltas."""
    gen = torch.Generator().manual_seed(_SEED_BASE + 1)
    w = torch.randn((128, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    q_buf, s_buf = quantize_mxfp8_full_ref(w)
    s_swz = swizzle_128x4_5d_tensor(s_buf)
    table = SliceGuardTable()
    _register_slice(table, "layer0.e1", q_buf, slot_id=1, epoch=3, ver=0)

    def _boom(*args: object, **kwargs: object) -> tuple[int, int]:
        raise RuntimeError("injected_scale_write_failure")

    orig_patch = dq_mod._patch_mxfp8_scales_
    dq_mod._patch_mxfp8_scales_ = _boom
    w_mod = w.clone()
    w_mod[0, 0] = 2.0
    try:
        with pytest.raises(RuntimeError, match="injected_scale_write_failure"):
            dirty_requant_mxfp8_inplace_(
                w_mod, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
                layout_kind="flashinfer_128x4_5d",
                slice_guard_table=table, slice_key="layer0.e1", expected_epoch=3,
                expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=1,
            )
    finally:
        dq_mod._patch_mxfp8_scales_ = orig_patch

    guard = table.get_guard("layer0.e1")
    assert guard is not None and guard.state == SLICE_GUARD_FENCED
    assert guard.epoch_token == 4
    assert table.get_slice_ver("layer0.e1") == 0

    with pytest.raises(AnchorFullSyncRequired, match="slice_fenced"):
        dirty_requant_mxfp8_inplace_(
            w_mod, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
            layout_kind="flashinfer_128x4_5d",
            slice_guard_table=table, slice_key="layer0.e1", expected_epoch=4,
            expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=1,
        )
    # After authoritative resync release_guard, next apply succeeds.
    table.release_guard("layer0.e1", epoch_token=4, physical_slot_id=1, data_ptr=int(q_buf.data_ptr()), slice_ver=0)
    dirty_requant_mxfp8_inplace_(
        w_mod, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
        layout_kind="flashinfer_128x4_5d",
        slice_guard_table=table, slice_key="layer0.e1", expected_epoch=4,
        expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=1,
    )
    assert table.get_slice_ver("layer0.e1") == 1


def test_req01_nvfp4_upfront_validation_prevents_torn_write() -> None:
    """Negative control: NVFP4 bad scale buffer leaves q and slice_ver untouched."""
    gen = torch.Generator().manual_seed(_SEED_BASE + 2)
    w = (torch.randn((128, 128), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    state = init_nvfp4_hysteresis_state(w, headroom_factor=1.08)
    q_buf, s_buf = quantize_nvfp4_full_ref(w, state.weight_scale_2)
    q_snap = q_buf.clone()
    table = SliceGuardTable()
    _register_slice(table, "layer0.nv", q_buf, slot_id=2, epoch=2, ver=0)

    w_mod = w.clone()
    w_mod[0, 0] = 0.25
    with pytest.raises(ValueError, match="scale"):
        dirty_requant_nvfp4_inplace_(
            w_mod, torch.tensor([0], dtype=torch.int64), q_buf, torch.zeros((7,), dtype=torch.uint8), state,
            layout_kind="row_major",
            slice_guard_table=table, slice_key="layer0.nv", expected_epoch=2,
            expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=2,
        )
    assert torch.equal(q_buf, q_snap)
    assert table.get_slice_ver("layer0.nv") == 0

    # Positive control: contiguous NVFP4 row_major update succeeds.
    dirty_requant_nvfp4_inplace_(
        w_mod, torch.tensor([0], dtype=torch.int64), q_buf, s_buf.view(torch.uint8), state,
        layout_kind="row_major",
        slice_guard_table=table, slice_key="layer0.nv", expected_epoch=2,
        expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=2,
    )
    assert table.get_slice_ver("layer0.nv") == 1


def test_req02_explicit_version_and_slot_enforced_fail_closed() -> None:
    """REQ-02: missing/None, skipped version, and wrong slot all raise AnchorFullSyncRequired."""
    gen = torch.Generator().manual_seed(_SEED_BASE + 3)
    w0 = torch.randn((128, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    q_buf, s_buf = quantize_mxfp8_full_ref(w0)
    s_swz = swizzle_128x4_5d_tensor(s_buf)
    q_snap, s_snap = q_buf.view(torch.uint8).clone(), s_swz.clone()
    table = SliceGuardTable()
    _register_slice(table, "layer0.e2", q_buf, slot_id=5, epoch=10, ver=0)

    w1 = w0.clone()
    w1[0, 0] = 1.5
    # Missing any required caller-supplied guard field must fail closed.
    for kw in (
        dict(expected_from_ver=None, target_to_ver=1, expected_physical_slot_id=5),
        dict(expected_from_ver=0, target_to_ver=None, expected_physical_slot_id=5),
        dict(expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=None),
    ):
        with pytest.raises(AnchorFullSyncRequired, match="slice_guard_incomplete_args"):
            dirty_requant_mxfp8_inplace_(
                w1, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
                layout_kind="flashinfer_128x4_5d",
                slice_guard_table=table, slice_key="layer0.e2", expected_epoch=10, **kw,
            )

    # Skipped step-1 delta (from_ver=1 when table is at 0) must raise AnchorFullSyncRequired.
    with pytest.raises(AnchorFullSyncRequired, match="non_contiguous_slice_ver"):
        dirty_requant_mxfp8_inplace_(
            w1, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
            layout_kind="flashinfer_128x4_5d",
            slice_guard_table=table, slice_key="layer0.e2", expected_epoch=10,
            expected_from_ver=1, target_to_ver=2, expected_physical_slot_id=5,
        )

    # Wrong physical slot must raise AnchorFullSyncRequired.
    with pytest.raises(AnchorFullSyncRequired, match="physical_slot_drift"):
        dirty_requant_mxfp8_inplace_(
            w1, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
            layout_kind="flashinfer_128x4_5d",
            slice_guard_table=table, slice_key="layer0.e2", expected_epoch=10,
            expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=9,
        )
    assert torch.equal(q_buf.view(torch.uint8), q_snap) and torch.equal(s_swz, s_snap)
    assert table.get_slice_ver("layer0.e2") == 0

    # Contiguous versions (0->1->2) with matching slot produce exact full-requant parity.
    dirty_requant_mxfp8_inplace_(
        w1, torch.tensor([0], dtype=torch.int64), q_buf, s_swz,
        layout_kind="flashinfer_128x4_5d",
        slice_guard_table=table, slice_key="layer0.e2", expected_epoch=10,
        expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=5,
    )
    w2 = w1.clone()
    w2[1, 32] = -2.5
    dirty_requant_mxfp8_inplace_(
        w2, torch.tensor([32 + 128], dtype=torch.int64), q_buf, s_swz,
        layout_kind="flashinfer_128x4_5d",
        slice_guard_table=table, slice_key="layer0.e2", expected_epoch=10,
        expected_from_ver=1, target_to_ver=2, expected_physical_slot_id=5,
    )
    assert table.get_slice_ver("layer0.e2") == 2
    q_ref, s_ref = quantize_mxfp8_full_ref(w2)
    assert torch.equal(q_buf.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_swz, swizzle_128x4_5d_tensor(s_ref))
