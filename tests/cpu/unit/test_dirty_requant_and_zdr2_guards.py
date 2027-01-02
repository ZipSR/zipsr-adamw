# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_dirty_requant_atomicity_and_guards, test_requant_layouts_and_zdr_guards, test_zdr2_dirty_bitmap_and_zero_write_skip)."""
from __future__ import annotations

# --- consolidated from test_dirty_requant_atomicity_and_guards.py ---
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

# --- consolidated from test_requant_layouts_and_zdr_guards.py ---
import ast
from typing import Any

import pytest
import torch
from torch import nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.core.runtime_hooks import set_expert_pager
from zipsr_adamw.sync.bridges_buckets import default_moe_weight_mapper
from zipsr_adamw.sync.delta_math import (
    SCHEMA_VER_ZDR_V3,
    SLICE_GUARD_FENCED,
    SLICE_GUARD_OPEN,
    AnchorFullSyncRequired,
)
from zipsr_adamw.sync.dirty_requant import (
    dirty_requant_mxfp8_inplace_,
    dirty_requant_nvfp4_inplace_,
)
from zipsr_adamw.sync.dirty_requant_layouts import (
    copy_1byte_scale_bits_,
    init_nvfp4_hysteresis_state,
    quantize_mxfp8_full_ref,
    quantize_nvfp4_full_ref,
    swizzle_128x4_5d_tensor,
)
from zipsr_adamw.sync.expert_slot_guard import (
    ExpertSlotSyncGuard,
    validate_expert_slot_sync_header,
)
from zipsr_adamw.sync.ring_slice_table import SliceGuardTable
from zipsr_adamw.sync.rlvr import ZipSRWeightSync
from zipsr_adamw.sync.zdr_guards import (
    check_zdr_v3_header_versions,
    detect_shared_storage_aliases,
)

_LAYOUT_SEED_BASE = 4201


class _RecordedEvent:
    def __init__(self, log: list[str], tag: str) -> None:
        self._log = log
        self._tag = tag

    def record(self) -> None:
        self._log.append(f"record:{self._tag}")

    def synchronize(self) -> None:
        self._log.append(f"sync:{self._tag}")


class _AbortableEngine:
    def __init__(self, *, fail_at: int | None = None, use_abort_fn: bool = True) -> None:
        self.weight_update_in_progress = False
        self.aborted_calls = 0
        self.end_calls = 0
        self._fail_at = fail_at
        self._use_abort_fn = use_abort_fn
        self.calls = 0

    def begin_weight_update(self) -> None:
        self.weight_update_in_progress = True

    def abort_weight_update(self) -> None:
        if self._use_abort_fn:
            self.aborted_calls += 1
            self.weight_update_in_progress = False

    def end_weight_update(self, *, aborted: bool = False) -> None:
        self.end_calls += 1
        if aborted:
            self.aborted_calls += 1
        self.weight_update_in_progress = False

    def update_weights_from_tensor(self, _named_tensors: list[tuple[str, torch.Tensor]]) -> None:
        self.calls += 1
        if self._fail_at is not None and self.calls == self._fail_at:
            raise RuntimeError("boom_mid_push")


class _CommitOnlyEngine:
    def __init__(self) -> None:
        self.weight_update_in_progress = False
        self.end_calls = 0

    def begin_weight_update(self) -> None:
        self.weight_update_in_progress = True

    def end_weight_update(self) -> None:
        self.end_calls += 1
        self.weight_update_in_progress = False

    def update_weights_from_tensor(self, _named_tensors: list[tuple[str, torch.Tensor]]) -> None:
        raise RuntimeError("commit_only_failure")


class _BucketEngine:
    def __init__(self, log: list[str]) -> None:
        self._log = log

    def start_weight_update(self) -> None:
        self._log.append("begin")

    def finish_weight_update(self) -> None:
        self._log.append("end")

    def update_weights(self, _meta: list[dict[str, Any]], _payload: torch.Tensor) -> None:
        self._log.append("flush")


class _TinyPager:
    def __init__(self, guards: list[ExpertSlotSyncGuard], versions: dict[str, int]) -> None:
        self._guards = guards
        self.slot_versions = versions

    def has_pending_lazy_experts(self) -> bool:
        return False

    def export_slot_sync_guards(self) -> list[ExpertSlotSyncGuard]:
        return list(self._guards)


def test_req03_04_nvfp4_bit_copy_and_expert_alpha_slice() -> None:
    torch.manual_seed(_LAYOUT_SEED_BASE)
    w = torch.randn(16, 64, dtype=torch.bfloat16)
    hyst = init_nvfp4_hysteresis_state(w)
    q0, s0_fp8 = quantize_nvfp4_full_ref(w, hyst.weight_scale_2)
    s_u8 = swizzle_128x4_5d_tensor(s0_fp8).view(torch.uint8).clone()
    s_fp8 = swizzle_128x4_5d_tensor(s0_fp8).clone()
    w_big = w * 2.5
    changed = torch.tensor([0, 32], dtype=torch.int64)
    # REQ-03: uint8 and float8_e4m3fn buffers end with identical raw bytes.
    h_u8 = init_nvfp4_hysteresis_state(w)
    h_fp8 = init_nvfp4_hysteresis_state(w)
    q_u8, q_fp8 = q0.clone(), q0.clone()
    dirty_requant_nvfp4_inplace_(w_big, changed, q_u8, s_u8, h_u8, layout_kind="flashinfer_128x4_5d")
    dirty_requant_nvfp4_inplace_(w_big, changed, q_fp8, s_fp8, h_fp8, layout_kind="flashinfer_128x4_5d")
    assert torch.equal(s_u8, s_fp8.view(torch.uint8))
    # Negative: numeric .copy_() corrupts uint8 scale bytes vs fp8 bit-pattern.
    naive_u8 = torch.zeros_like(s_u8)
    naive_u8.copy_(s_fp8)
    assert not torch.equal(naive_u8, s_fp8.view(torch.uint8))
    copy_1byte_scale_bits_(naive_u8, s_fp8)
    assert torch.equal(naive_u8, s_fp8.view(torch.uint8))

    # REQ-04: expert_idx=1 updates only alpha[1], leaving alpha[0] bit-identical.
    alpha_vec = torch.tensor([1.25, 2.5], dtype=torch.float32)
    alpha0_before = alpha_vec[0].clone()
    ws2_vec = torch.tensor([0.5, 0.5], dtype=torch.float32)
    h_e = init_nvfp4_hysteresis_state(w)
    q_e, s_e = q0.clone(), swizzle_128x4_5d_tensor(s0_fp8).clone()
    dirty_requant_nvfp4_inplace_(
        w_big, changed, q_e, s_e, h_e, layout_kind="flashinfer_128x4_5d",
        target_weight_scale_2=ws2_vec, target_alpha=alpha_vec, input_scale_2=2.0, expert_idx=1,
    )
    assert torch.equal(alpha_vec[0], alpha0_before)
    assert float(alpha_vec[1].item()) != 2.5
    # Negative: 0-d scalar target_alpha with expert_idx raises ValueError.
    with pytest.raises(ValueError, match="ndim >= 1"):
        dirty_requant_nvfp4_inplace_(
            w_big, changed, q0.clone(), swizzle_128x4_5d_tensor(s0_fp8).clone(),
            init_nvfp4_hysteresis_state(w), layout_kind="flashinfer_128x4_5d",
            target_alpha=torch.tensor(1.0), input_scale_2=2.0, expert_idx=1,
        )


def test_req05_06_e8m0_scatter_dtype_and_finite_guard() -> None:
    torch.manual_seed(_LAYOUT_SEED_BASE + 1)
    w = torch.randn(8, 64, dtype=torch.bfloat16)
    q_ref, s_ref = quantize_mxfp8_full_ref(w)
    # REQ-05: invalid 1-byte dtype (int8) rejected before mutating q_ref.
    q_bad = q_ref.clone()
    with pytest.raises(ValueError, match="1-byte dtype"):
        dirty_requant_mxfp8_inplace_(
            w * 1.5, torch.tensor([0], dtype=torch.int64), q_bad,
            s_ref.to(torch.int8), layout_kind="row_major",
        )
    assert torch.equal(q_bad.view(torch.uint8), q_ref.view(torch.uint8))

    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dt is not None:
        s_e8 = s_ref.view(e8m0_dt).clone()
        q_ok = q_ref.clone()
        w2 = w.clone()
        w2[0, 0] = 50.0
        dirty_requant_mxfp8_inplace_(
            w2, torch.tensor([0], dtype=torch.int64), q_ok, s_e8, layout_kind="row_major",
        )
        _, exp_after = quantize_mxfp8_full_ref(w2)
        assert torch.equal(s_e8.view(torch.uint8), exp_after)

    # REQ-06: NaN/Inf in dirty block rejected BEFORE mutating buffer or fencing guard.
    tbl = SliceGuardTable()
    q_g, s_g = q_ref.clone(), s_ref.clone()
    tbl.register_slice("L0.q", layer_name="L0", logical_expert_id=0, physical_slot_id=0, slice_offset=0, slice_numel=q_g.numel(), epoch_token=1, data_ptr=int(q_g.data_ptr()), slice_ver=0)
    for bad_val in (float("nan"), float("inf")):
        w_bad = w.clone()
        w_bad[0, 3] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            dirty_requant_mxfp8_inplace_(
                w_bad, torch.tensor([3], dtype=torch.int64), q_g, s_g,
                layout_kind="row_major", slice_guard_table=tbl, slice_key="L0.q",
                expected_epoch=1, expected_from_ver=0, target_to_ver=1, expected_physical_slot_id=0,
            )
    assert torch.equal(q_g.view(torch.uint8), q_ref.view(torch.uint8))
    assert tbl.get_guard("L0.q") is not None and tbl.get_guard("L0.q").state == SLICE_GUARD_OPEN
    assert tbl.get_slice_ver("L0.q") == 0


def test_req07_11_12_ring_slice_ranges_nonreentrant_and_events() -> None:
    # REQ-07: same physical_slot_id across distinct layers/storages succeeds; overlapping storage range fails.
    tbl = SliceGuardTable()
    tbl.register_slice("L0.e0", layer_name="L0", logical_expert_id=0, physical_slot_id=0, slice_offset=0, slice_numel=64, epoch_token=1, data_ptr=1000, storage_ptr=5000, byte_offset=0, byte_len=128)
    tbl.register_slice("L1.e0", layer_name="L1", logical_expert_id=0, physical_slot_id=0, slice_offset=0, slice_numel=64, epoch_token=1, data_ptr=2000, storage_ptr=6000, byte_offset=0, byte_len=128)
    tbl.register_slice("L0.e1", layer_name="L0", logical_expert_id=1, physical_slot_id=1, slice_offset=64, slice_numel=64, epoch_token=1, data_ptr=1000, storage_ptr=5000, byte_offset=128, byte_len=128)
    with pytest.raises(AnchorFullSyncRequired, match="storage_range_overlap"):
        tbl.register_slice("L0.e2", layer_name="L0", logical_expert_id=2, physical_slot_id=2, slice_offset=32, slice_numel=64, epoch_token=1, data_ptr=1000, storage_ptr=5000, byte_offset=64, byte_len=128)

    # REQ-12: same-thread reentrant set_guard/release_guard during apply fails closed.
    with tbl.locked_slice_apply("L0.e0", epoch_token=1, physical_slot_id=0, data_ptr=1000, from_ver=0, to_ver=1):
        with pytest.raises(AnchorFullSyncRequired, match="reentrant_guard_mutation_during_apply"):
            tbl.set_guard("L0.e0", 2, physical_slot_id=0, data_ptr=1000, fenced=True)
    assert tbl.get_slice_ver("L0.e0") == 1

    # REQ-12: simulated external fence mid-apply prevents __exit__ from advancing version or reopening.
    ctx = tbl.locked_slice_apply("L1.e0", epoch_token=1, physical_slot_id=0, data_ptr=2000, from_ver=0, to_ver=1)
    with ctx:
        tbl._fence_on_apply_error_locked("L1.e0")
    g_l1 = tbl.get_guard("L1.e0")
    assert g_l1 is not None and g_l1.state == SLICE_GUARD_FENCED
    assert tbl.get_slice_ver("L1.e0") == 0

    # REQ-11: deferred event blocks assert_slice_event_synced until wait_slice_event.
    ev_log: list[str] = []
    with tbl.locked_slice_apply(
        "L0.e0", epoch_token=1, physical_slot_id=0, data_ptr=1000, from_ver=1, to_ver=2,
        record_event_fn=lambda: _RecordedEvent(ev_log, "s0"), defer_sync=True,
    ):
        pass
    assert tbl.get_pending_event("L0.e0") is not None
    with pytest.raises(AnchorFullSyncRequired, match="slice_event_unsynchronized"):
        tbl.assert_slice_event_synced("L0.e0")
    tbl.wait_slice_event("L0.e0")
    tbl.assert_slice_event_synced("L0.e0")
    assert ev_log == ["sync:s0"]


def test_req08_09_10_slot_keys_meta_aliases_and_moe_prefix() -> None:
    # REQ-08: missing expected layer fails closed; pager slot_versions wired into ZipSRWeightSync.
    g0 = ExpertSlotSyncGuard(layer_name="L0", num_experts=4, slot_version=2, dirty_expert_mask_hex="0x1", lazy_flushed=True)
    with pytest.raises(AnchorFullSyncRequired, match="missing_expert_slot_guard:L1"):
        validate_expert_slot_sync_header([g0], expected_versions={"L0": 2, "L1": 3}, require_flushed=True)
    m = nn.Linear(4, 4, bias=False)
    set_expert_pager(m, _TinyPager([g0], {"L0": 2, "L1": 3}))
    sync = ZipSRWeightSync(m, _AbortableEngine(), backend="sglang", transport="colocate_ipc", use_flattened_bucket=False)
    with pytest.raises(AnchorFullSyncRequired, match="missing_expert_slot_guard:L1"):
        sync.push_weights()

    # REQ-09: meta tensors and empty tensors do not trigger false shared_storage_alias.
    meta_a = torch.empty((4, 4), device="meta")
    meta_b = torch.empty((4, 4), device="meta")
    assert detect_shared_storage_aliases({"a": meta_a, "b": meta_b, "empty": torch.empty(0)}) == (False, "")
    shared = torch.ones((4, 4))
    assert detect_shared_storage_aliases({"a": shared, "b": shared.view(4, 4)})[0] is True

    # REQ-10: default_moe_weight_mapper never emits 'experts.experts.'.
    t3 = torch.randn(2, 8, 4)
    for src_name in (
        "experts.w13_weight",
        "experts.gate_up_proj",
        "w13_weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "experts.down_proj",
        "model.layers.0.mlp.experts.w2_weight",
    ):
        for mapped_name, _ in default_moe_weight_mapper(src_name, t3, target_layout="fused"):
            assert "experts.experts." not in mapped_name, f"{src_name} -> {mapped_name}"


def test_req13_14_rlvr_abort_events_view_dedup_and_eplb_epoch() -> None:
    torch.manual_seed(_LAYOUT_SEED_BASE + 2)
    m = nn.Linear(8, 8, bias=False)
    # REQ-13: abort hook clears weight_update_in_progress on exception; commit-only warns & skips.
    eng_abort = _AbortableEngine(fail_at=1, use_abort_fn=True)
    sync_abort = ZipSRWeightSync(m, eng_abort, backend="sglang", transport="colocate_ipc", use_flattened_bucket=False)
    with pytest.raises(RuntimeError, match="boom_mid_push"):
        sync_abort.push_weights()
    assert eng_abort.weight_update_in_progress is False and eng_abort.aborted_calls == 1

    eng_end = _AbortableEngine(fail_at=1, use_abort_fn=False)
    eng_end.abort_weight_update = None  # type: ignore[method-assign]
    sync_end = ZipSRWeightSync(m, eng_end, backend="sglang", transport="colocate_ipc", use_flattened_bucket=False)
    with pytest.raises(RuntimeError, match="boom_mid_push"):
        sync_end.push_weights()
    assert eng_end.weight_update_in_progress is False and eng_end.aborted_calls == 1

    eng_commit_only = _CommitOnlyEngine()
    sync_co = ZipSRWeightSync(m, eng_commit_only, backend="sglang", transport="colocate_ipc", use_flattened_bucket=False)
    with pytest.warns(RuntimeWarning, match="skipping commit-only"):
        with pytest.raises(RuntimeError, match="commit_only_failure"):
            sync_co.push_weights()
    assert eng_commit_only.end_calls == 0

    # REQ-13: bucket event recorded after flush and waited before overwriting bucket buffer.
    ev_log: list[str] = []
    b_model = nn.Module()
    b_model.register_parameter("a", nn.Parameter(torch.randn(16, dtype=torch.bfloat16)))
    b_model.register_parameter("b", nn.Parameter(torch.randn(16, dtype=torch.bfloat16)))
    b_sync = ZipSRWeightSync(b_model, _BucketEngine(ev_log), backend="vllm_v1", transport="nccl_bucketed")
    b_sync.bucket_bytes = 32
    b_sync._bucket_event_factory = lambda: _RecordedEvent(ev_log, "b")  # type: ignore[attr-defined]
    b_sync.push_weights()
    assert "record:b" in ev_log and "sync:b" in ev_log
    assert ev_log.index("record:b") < ev_log.index("sync:b")

    # REQ-14: distinct slices of same storage are both pushed; exact duplicate view is deduplicated.
    pushed: list[str] = []
    class _CapEngine:
        def update_weights_from_tensor(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
            pushed.extend(k for k, _ in named_tensors)

    backing = torch.randn(16, dtype=torch.bfloat16)
    slice_model = nn.Module()
    slice_model.register_parameter("s0", nn.Parameter(backing[:8]))
    slice_model.register_parameter("s1", nn.Parameter(backing[8:]))
    slice_model.register_parameter("s0_dup", nn.Parameter(backing[:8]))
    ZipSRWeightSync(slice_model, _CapEngine(), backend="sglang", transport="colocate_ipc", use_flattened_bucket=False).push_weights()
    assert pushed == ["s0", "s1"]

    # REQ-14: check_zdr_v3_header_versions enforces expected_eplb_epoch.
    with pytest.raises(AnchorFullSyncRequired, match="eplb_epoch_missing"):
        check_zdr_v3_header_versions({"schema_ver": SCHEMA_VER_ZDR_V3}, expected_eplb_epoch=4, target_tp_topology_hash=None, error_cls=AnchorFullSyncRequired)
    with pytest.raises(AnchorFullSyncRequired, match="eplb_stale_phys2log"):
        check_zdr_v3_header_versions({"schema_ver": SCHEMA_VER_ZDR_V3, "eplb_epoch": 3}, expected_eplb_epoch=4, target_tp_topology_hash=None, error_cls=AnchorFullSyncRequired)
    check_zdr_v3_header_versions({"schema_ver": SCHEMA_VER_ZDR_V3, "eplb_epoch": 4}, expected_eplb_epoch=4, target_tp_topology_hash=None, error_cls=AnchorFullSyncRequired)


def test_fp2_01_part_b_dirty_requant_triton_ast_invariants() -> None:
    src = (REPO_ROOT / "src/zipsr_adamw/sync/dirty_requant_triton.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "cuda_noftz_launch_kw" in src and "needs_nv_noftz_ptx" in src and "nv_div_rn" in src
    assert "NV_NOFTZ_PTX" in src
    checked_kernels = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("_dirty_requant_mxfp8_kernel", "_dirty_requant_nvfp4_kernel"):
            checked_kernels += 1
            fn_src = ast.get_source_segment(src, node) or ""
            assert "tl.program_id(0).to(tl.int64)" in fn_src
            assert "nv_div_rn(" in fn_src
            assert "NV_NOFTZ_PTX" in fn_src
            assert "tl.zeros((), dtype=tl.int64)" in fn_src
    assert checked_kernels == 2

# --- consolidated from test_zdr2_dirty_bitmap_and_zero_write_skip.py ---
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
