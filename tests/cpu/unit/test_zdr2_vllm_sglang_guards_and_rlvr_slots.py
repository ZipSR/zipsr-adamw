# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Negative-control unit tests for zdr2 vLLM/SGLang hardening and RLVR monitor slots."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.monitor import (
    MONITOR_METRIC_KEYS,
    RLVR_MONITOR_SLOT_ALIASES,
    CallbackSink,
    ZipSRMonitor,
    compute_canary_logit_hash,
)
from zipsr_adamw.sync.bridges import build_vllm_sparse_patch_payload
from zipsr_adamw.sync.delta_math import (
    DELTA_MODE_OVERWRITE_U16,
    SCHEMA_VER_ZDR_V3,
    SLICE_GUARD_OPEN,
    AnchorFullSyncRequired,
    SparseTensorDelta,
    _fnv1a64_hex,
    assert_vllm_static_buffer_pool_safe,
    check_sparse_plannable,
    detect_shared_storage_aliases,
    detect_vllm_static_buffer_pool_offload,
    validate_sparse_delta_layout,
)


def _dummy_patch(name: str) -> SparseTensorDelta:
    idx = torch.tensor([0, 1], dtype=torch.int32)
    vals = torch.tensor([0x3F80, 0x4000], dtype=torch.int16).view(torch.uint16)
    return SparseTensorDelta(name, idx, vals, DELTA_MODE_OVERWRITE_U16)


def test_neg_vllm_77865_78118_cpu_storage_and_map_rejected() -> None:
    """Negative control 1: reject stale _cpu_storage / _param_to_cpu_storage offload."""
    class _CpuStorageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
            self.w._cpu_storage = torch.zeros(8, dtype=torch.bfloat16)  # type: ignore[attr-defined]

    m = _CpuStorageModel()
    hit, detail = detect_vllm_static_buffer_pool_offload(model=m)
    assert hit is True and "_cpu_storage" in detail
    with pytest.raises(RuntimeError, match="_cpu_storage"):
        assert_vllm_static_buffer_pool_safe(model=m)
    ok, reason = check_sparse_plannable(model=m)
    assert ok is False and "_cpu_storage" in reason

    @dataclass
    class _Offloader:
        _param_to_cpu_storage: dict[str, Any]

    @dataclass
    class _Eng:
        offloader: _Offloader

    eng = _Eng(offloader=_Offloader(_param_to_cpu_storage={"w": object()}))
    ok2, reason2 = check_sparse_plannable(engine=eng)
    assert ok2 is False and "_param_to_cpu_storage" in reason2
    with pytest.raises(AnchorFullSyncRequired, match="_param_to_cpu_storage"):
        build_vllm_sparse_patch_payload([_dummy_patch("w")], engine=eng)


def test_neg_vllm_77967_partial_stacked_shard_rejected() -> None:
    """Negative control 2: reject incomplete fused stacked shards (gate_up_proj / qkv_proj)."""
    p_gate = _dummy_patch("layer0.mlp.gate_proj.weight")
    with pytest.raises(AnchorFullSyncRequired, match="partial_stacked_shard"):
        build_vllm_sparse_patch_payload(
            [p_gate],
            stacked_shard_groups={"layer0.gate_up_proj": ("layer0.mlp.gate_proj.weight", "layer0.mlp.up_proj.weight")},
        )
    with pytest.raises(AnchorFullSyncRequired, match="partial_stacked_shard"):
        build_vllm_sparse_patch_payload(
            [_dummy_patch("layer0.attn.qkv_proj.weight")],
            loaded_shard_counts={"layer0.attn.qkv_proj.weight": 2},
            expected_shard_counts={"layer0.attn.qkv_proj.weight": 3},
        )
    # Complete shard pair succeeds.
    payload = build_vllm_sparse_patch_payload(
        [p_gate, _dummy_patch("layer0.mlp.up_proj.weight")],
        stacked_shard_groups={"layer0.gate_up_proj": ("layer0.mlp.gate_proj.weight", "layer0.mlp.up_proj.weight")},
    )
    assert set(payload.keys()) == {"layer0.mlp.gate_proj.weight", "layer0.mlp.up_proj.weight"}


def test_neg_vllm_78586_eplb_stale_phys2log_and_aiter_mega_moe_rejected() -> None:
    """Negative control 3: block aiter_mega_moe and stale EPLB phys2log epochs."""
    ok_be, rsn_be = check_sparse_plannable("aiter_mega_moe", is_moe=True)
    assert ok_be is False and "repacked_moe_backend" in rsn_be

    @dataclass
    class _StaleEplbModel:
        eplb_stale_phys2log: bool = False
        phys2log_version: int = 1
        target_phys2log_version: int = 2

    ok_e1, rsn_e1 = check_sparse_plannable("TRITON", is_moe=True, model=_StaleEplbModel(eplb_stale_phys2log=True))
    assert ok_e1 is False and "eplb_stale_phys2log" in rsn_e1
    ok_e2, rsn_e2 = check_sparse_plannable("TRITON", is_moe=True, model=_StaleEplbModel())
    assert ok_e2 is False and "eplb_stale_phys2log:1!=2" in rsn_e2

    guard = {
        "slice_key": "l0.e0",
        "layer_name": "layers.0.moe",
        "logical_expert_id": 0,
        "physical_slot_id": 0,
        "slice_offset": 0,
        "slice_numel": 128,
        "epoch_token": 5,
        "phys2log_epoch": 4,
        "data_ptr": 1234,
        "state": SLICE_GUARD_OPEN,
    }
    digest = _fnv1a64_hex([f"{guard['slice_key']}:{guard['layer_name']}:{guard['logical_expert_id']}:{guard['physical_slot_id']}:{guard['slice_offset']}:{guard['slice_numel']}:{guard['epoch_token']}:{guard['data_ptr']}:{guard['state']}"])
    hdr = {
        "schema_ver": SCHEMA_VER_ZDR_V3,
        "layer_set_hash": _fnv1a64_hex(["layers.0.moe"]),
        "moe_backend": "TRITON",
        "w13_layout_tag": "canonical_gate_up",
        "slice_guards": [guard],
        "slice_table_hash": digest,
        "target_version": 7,
        "draft_model_version": 7,
    }
    with pytest.raises(AnchorFullSyncRequired, match="eplb_stale_phys2log"):
        validate_sparse_delta_layout(hdr, target_moe_backend="TRITON", target_layer_names=["layers.0.moe"])
    guard["phys2log_epoch"] = 5
    with pytest.raises(AnchorFullSyncRequired, match="eplb_stale_phys2log"):
        validate_sparse_delta_layout(hdr, target_moe_backend="TRITON", target_layer_names=["layers.0.moe"], expected_eplb_epoch=6)
    assert validate_sparse_delta_layout(hdr, target_moe_backend="TRITON", target_layer_names=["layers.0.moe"], expected_eplb_epoch=5)


def test_neg_vllm_78628_shared_storage_alias_rejected() -> None:
    """Negative control 4: reject distinct parameters aliasing the same untyped_storage."""
    shared = torch.zeros(16, dtype=torch.bfloat16)
    alias_view = shared.view(16)
    bad_bad, bad_detail = detect_shared_storage_aliases({"embed.weight": shared, "lm_head.weight": alias_view})
    assert bad_bad is True and "shared_storage_alias" in bad_detail

    class _AliasedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            p = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
            self.embed = p
            self.lm_head = p

    ok, reason = check_sparse_plannable(model=_AliasedModel(), use_load_plan=True)
    assert ok is False and "shared_storage_alias" in reason
    with pytest.raises(AnchorFullSyncRequired, match="shared_storage_alias"):
        build_vllm_sparse_patch_payload(
            [_dummy_patch("embed.weight")],
            base_weights={"embed.weight": shared, "lm_head.weight": alias_view},
            use_load_plan=True,
        )


def test_spec_draft_lock_tp_hash_and_rlvr_monitor_slots() -> None:
    @dataclass
    class _SpecEng:
        speculative_config: dict[str, Any]
        _atomic_draft_version_lock: bool = False

    ok_spec, rsn_spec = check_sparse_plannable(engine=_SpecEng(speculative_config={"method": "mtp"}))
    assert ok_spec is False and "no_atomic_draft_lock" in rsn_spec
    assert check_sparse_plannable(engine=_SpecEng(speculative_config={"method": "mtp"}, _atomic_draft_version_lock=True))[0] is True

    hdr_mismatch = {
        "schema_ver": SCHEMA_VER_ZDR_V3,
        "layer_set_hash": _fnv1a64_hex(["w"]),
        "moe_backend": "TRITON",
        "w13_layout_tag": "canonical_gate_up",
        "slice_guards": [],
        "target_version": 10,
        "draft_model_version": 9,
        "tp_topology_hash": "tp2",
    }
    with pytest.raises(AnchorFullSyncRequired, match="spec_draft_version_mismatch"):
        validate_sparse_delta_layout(hdr_mismatch, target_moe_backend="TRITON", target_layer_names=["w"])
    with pytest.raises(AnchorFullSyncRequired, match="tp_topology_changed"):
        validate_sparse_delta_layout(
            {**hdr_mismatch, "draft_model_version": 10},
            target_moe_backend="TRITON",
            target_layer_names=["w"],
            target_tp_topology_hash="tp4",
        )

    # RLVR telemetry aliases bind to reserved_slot_12..15 with +0 B ring overhead.
    assert MONITOR_METRIC_KEYS[12] == "zipsr/reserved_slot_12"
    assert set(RLVR_MONITOR_SLOT_ALIASES.values()) == {f"zipsr/reserved_slot_{i}" for i in range(12, 16)}
    rows: list[tuple[int, dict[str, float]]] = []
    mon = ZipSRMonitor(device="cpu", ring_capacity=256, sinks=[CallbackSink(lambda r, step: rows.append((step, r)))])
    assert mon.ring_nbytes() == 16384
    mon.begin_step(1)
    mon.record_metrics(
        rlvr_policy_entropy=1.25,
        rlvr_ref_kl=0.04,
        metrics={"zipsr/rlvr_spec_accept_rate": 0.75, "sync_canary_logit_hash_drift": 1.0},
    )
    mon.drain()
    assert len(rows) == 1
    row = rows[0][1]
    assert row["zipsr/reserved_slot_12"] == pytest.approx(1.25)
    assert row["zipsr/reserved_slot_13"] == pytest.approx(0.04)
    assert row["zipsr/reserved_slot_14"] == pytest.approx(0.75)
    assert row["zipsr/reserved_slot_15"] == pytest.approx(1.0)

    logits = torch.randn(4, 16, dtype=torch.bfloat16)
    h0 = compute_canary_logit_hash(logits)
    logits_flip = logits.clone()
    bits = logits_flip.view(torch.int16)
    bits[0, 0] = bits[0, 0] ^ 1
    assert compute_canary_logit_hash(logits_flip) != h0
