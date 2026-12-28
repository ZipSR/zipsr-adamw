# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract tests for ExpertSlotSyncGuard, RLVR sync gating, Sleek pin, and README attribution."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.runtime_hooks import clear_expert_pager, set_expert_pager
from zipsr_adamw.sync import (
    ExpertSlotSyncGuard,
    ZipSRWeightSync,
    validate_expert_slot_sync_header,
)
from zipsr_adamw.sync.delta_math import AnchorFullSyncRequired

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _ColocateModelSink:
    def __init__(self, received: list[tuple[str, torch.Tensor]]) -> None:
        self._received = received

    def load_weights(self, items: list[tuple[str, torch.Tensor]]) -> None:
        for name, t in items:
            self._received.append((name, t.detach().clone()))


class _ColocateEngine:
    def __init__(self, offload_group_size: int = 0) -> None:
        self.received: list[tuple[str, torch.Tensor]] = []
        self.model = _ColocateModelSink(self.received)
        self.offload_group_size = offload_group_size


class _PagerHarness:
    def __init__(self, model: nn.Module, guards: list[ExpertSlotSyncGuard], pending: bool = False) -> None:
        self.host_weights = {p: p.detach().clone() for p in model.parameters()}
        self._guards = guards
        self._pending = pending

    def has_pending_lazy_experts(self) -> bool:
        return self._pending

    def export_slot_sync_guards(self) -> list[ExpertSlotSyncGuard]:
        return list(self._guards)


def test_ologan_sleek_pins_and_readme_attribution() -> None:
    targets = [
        (_REPO_ROOT / "README.md", 1),
        (_REPO_ROOT / "llms.txt", 2),
        (_REPO_ROOT / "docs" / "llms.txt", 2),
        (_REPO_ROOT / "docs" / "related_work.md", 1),
        (_REPO_ROOT / "docs" / "architecture.md", 1),
        (_REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "plugin_api.py", 2),
    ]
    for path, min_hits in targets:
        txt = path.read_text(encoding="utf-8")
        assert "ologan-sleek>=0.2.1" not in txt, f"stale 0.2.1 pin in {path}"
        assert txt.count("ologan-sleek>=0.2.3") >= min_hits, f"missing 0.2.3 pin in {path}"
    readme = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for marker in (
        "ologan/sleek-experiments",
        "external replications",
        "Cautious-2D confounder",
        "HostPolyakEMA",
        "jundot/omlx",
        "NVIDIA-NeMo/Automodel",
        "microsoft/dion",
        "https://ologan.com/blog/zipsr-part-1-adamw-scaling/",
        "https://ologan.com/blog/zipsr-part-2-muon/",
        "https://ologan.com/blog/zipsr-part-3-dion/",
        "ecbf7f6e",
    ):
        assert marker in readme, f"missing attribution marker {marker!r}"
    assert "[PENDING_PUBLIC_RECEIPT: ZipSR-Muon / ZipSR-Dion]" not in readme


def test_validate_expert_slot_sync_header_happy_and_fail_closed() -> None:
    g0 = ExpertSlotSyncGuard(
        layer_name="layers.0.experts",
        num_experts=8,
        slot_version=3,
        dirty_expert_mask_hex="0x15",
        lazy_flushed=True,
        backing_store_kind="pinned_host",
    )
    res = validate_expert_slot_sync_header([g0], expected_versions={"layers.0.experts": 3})
    assert res["count"] == 1
    assert res["slot_versions"] == {"layers.0.experts": 3}
    assert res["dirty_expert_masks"] == {"layers.0.experts": "0x15"}
    assert len(res["expert_slot_table_hash"]) == 16

    with pytest.raises(ValueError, match="flush_lazy_experts"):
        validate_expert_slot_sync_header(
            [ExpertSlotSyncGuard("layers.0.experts", 8, 3, "0x1", lazy_flushed=False)]
        )
    with pytest.raises(AnchorFullSyncRequired, match="expert_slot_version_mismatch"):
        validate_expert_slot_sync_header([g0], expected_versions={"layers.0.experts": 4})
    with pytest.raises(AnchorFullSyncRequired, match="expert_slot_version_mismatch"):
        validate_expert_slot_sync_header(
            [ExpertSlotSyncGuard("layers.0.experts", 8, -1, "0x1", lazy_flushed=True)]
        )
    with pytest.raises(ValueError, match="bits >= num_experts"):
        validate_expert_slot_sync_header(
            [ExpertSlotSyncGuard("layers.0.experts", 4, 1, "0x10", lazy_flushed=True)]
        )
    with pytest.raises(ValueError, match="Invalid dirty_expert_mask_hex"):
        validate_expert_slot_sync_header(
            [ExpertSlotSyncGuard("layers.0.experts", 4, 1, "not_hex", lazy_flushed=True)]
        )
    with pytest.raises(ValueError, match="Duplicate ExpertSlotSyncGuard"):
        validate_expert_slot_sync_header([g0, g0])


def test_weight_sync_expert_pager_guard_and_static_buffer_pool() -> None:
    model = nn.Sequential(nn.Linear(8, 8, bias=False).to(dtype=torch.bfloat16))
    eng = _ColocateEngine()
    ws = ZipSRWeightSync(model, eng, backend="vllm_v1", transport="colocate_ipc", use_flattened_bucket=False)
    g_ok = ExpertSlotSyncGuard("layers.0.experts", 4, 2, "0x3", lazy_flushed=True)
    g_bad = ExpertSlotSyncGuard("layers.0.experts", 4, 2, "0x3", lazy_flushed=False)

    pager_pending = _PagerHarness(model, [g_ok], pending=True)
    set_expert_pager(model, pager_pending)
    try:
        with pytest.raises(RuntimeError, match="flush_lazy_experts"):
            ws.push_weights()
    finally:
        clear_expert_pager(model, expected=pager_pending)

    pager_unflushed = _PagerHarness(model, [g_bad], pending=False)
    set_expert_pager(model, pager_unflushed)
    try:
        with pytest.raises(ValueError, match="flush_lazy_experts"):
            ws.push_weights()
    finally:
        clear_expert_pager(model, expected=pager_unflushed)

    pager_ok = _PagerHarness(model, [g_ok], pending=False)
    set_expert_pager(model, pager_ok)
    try:
        tel = ws.push_weights()
        ess = tel["layout_signature"]["expert_slot_sync"]
        assert ess["slot_versions"] == {"layers.0.experts": 2}
        assert ess["dirty_expert_masks"] == {"layers.0.experts": "0x3"}
        assert eng.received
    finally:
        clear_expert_pager(model, expected=pager_ok)

    bad_eng = _ColocateEngine(offload_group_size=2)
    with pytest.raises(RuntimeError, match="StaticBufferPool"):
        ws_bad = ZipSRWeightSync(model, bad_eng, backend="vllm_v1", transport="colocate_ipc", use_flattened_bucket=False)
        ws_bad.push_weights()
