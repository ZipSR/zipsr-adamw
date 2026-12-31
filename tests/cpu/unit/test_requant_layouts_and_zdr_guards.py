# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired pos/neg unit tests for REQ-03..14 and [F-P2-01] part B (Batch-3)."""
from __future__ import annotations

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

_SEED_BASE = 4201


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
    torch.manual_seed(_SEED_BASE)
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
    torch.manual_seed(_SEED_BASE + 1)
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
    torch.manual_seed(_SEED_BASE + 2)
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
