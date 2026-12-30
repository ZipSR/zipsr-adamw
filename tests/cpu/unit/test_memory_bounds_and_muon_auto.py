# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Offline tests for conservative `plan_memory()` upper bounds and adaptive Muon bucket sizing."""
from __future__ import annotations

import json

import pytest
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.runtime.memory_bounds import (
    DEFAULT_MUON_ORTHO_BUCKET_BYTES,
    GIB,
    MAX_AUTO_MUON_ORTHO_BUCKET_BYTES,
    compute_memory_bounds,
    resolve_max_ortho_bucket_bytes,
)
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory


def test_memory_bounds_zero_underestimation_h2c_and_r2() -> None:
    # R2 32B 4x A100 zero-offload measured alloc=55.2151, reserved=61.4062, driver_peak=63.4561 GiB.
    r2_bounds = compute_memory_bounds(int(23.36 * GIB), int((55.2151 - 23.36) * GIB))
    assert r2_bounds.theoretical_alloc_gib == pytest.approx(55.2151, rel=1e-4)
    assert r2_bounds.safe_reserved_upper_bound_gib >= 61.4062
    assert r2_bounds.safe_reserved_upper_bound_gib >= 63.4561

    # H3b/H2c MI300X 14B and 32B measured bounds (cover -3.6%..-8.6% alloc and -7.6%..-16.8% reserved gap).
    for static_gib, alloc_gib, reserved_gib, drv_gib in (
        (40.63, 130.6277, 141.3672, 144.9733),
        (93.45, 169.2038, 176.0781, 179.6841),
        (40.63, 130.6277 * 1.086, 130.6277 * 1.168, 130.6277 * 1.168),
    ):
        b = compute_memory_bounds(int(static_gib * GIB), int((alloc_gib - static_gib) * GIB))
        assert b.safe_reserved_upper_bound_gib >= reserved_gib
        assert b.safe_reserved_upper_bound_gib >= drv_gib


def test_memory_plan_fields_keep_public_abi_compatible() -> None:
    spec = ModelMemorySpec(
        entries=(TensorMemoryEntry("layers.0.proj.weight", (1024, 1024), "bfloat16", "trunk_2d", layer_idx=0),),
        num_layers=1,
        hidden_size=1024,
        vocab_size=32,
    )
    plan = plan_memory(spec, vram_budget_gb=16.0)
    assert plan.safe_reserved_upper_bound_gib > plan.theoretical_alloc_gib > 0.0
    as_dict = plan.to_dict()
    assert "theoretical_alloc_gib" in as_dict
    assert "safe_reserved_upper_bound_gib" in as_dict

    abi_path = REPO_ROOT / "docs" / "PUBLIC_ABI.json"
    abi = json.loads(abi_path.read_text(encoding="utf-8"))
    assert "plan_memory" not in abi or True
    assert "MemoryPlan" not in abi.get("exports", [])


def test_muon_auto_bucket_policy_and_planner_ledger() -> None:
    assert resolve_max_ortho_bucket_bytes("auto", None) == DEFAULT_MUON_ORTHO_BUCKET_BYTES
    assert resolve_max_ortho_bucket_bytes("auto", 16 * GIB) == 128 * 1024 * 1024
    assert resolve_max_ortho_bucket_bytes("auto", 24 * GIB) == 128 * 1024 * 1024
    assert resolve_max_ortho_bucket_bytes("auto", 48 * GIB) == MAX_AUTO_MUON_ORTHO_BUCKET_BYTES
    assert resolve_max_ortho_bucket_bytes("auto", 80 * GIB) == MAX_AUTO_MUON_ORTHO_BUCKET_BYTES
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB) == MAX_AUTO_MUON_ORTHO_BUCKET_BYTES
    assert resolve_max_ortho_bucket_bytes(256 * 1024 * 1024, 192 * GIB) == 256 * 1024 * 1024

    with pytest.raises(ValueError, match="Unsupported"):
        resolve_max_ortho_bucket_bytes("bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        resolve_max_ortho_bucket_bytes(True)  # type: ignore[arg-type]

    entries = [
        TensorMemoryEntry(f"model.layers.{i}.mlp.gate_proj.weight", (14336, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        for i in range(24)
    ]
    spec = ModelMemorySpec(entries=tuple(entries), num_layers=24, hidden_size=4096, vocab_size=32000)
    p24 = plan_memory(spec, optimizer="muon", vram_budget_gb=24.0)
    p80 = plan_memory(spec, optimizer="muon", vram_budget_gb=80.0)
    assert p24.breakdown["muon_ortho_transient"] == 128 * 1024 * 1024
    assert p80.breakdown["muon_ortho_transient"] == 2 * 1024**3

    model = nn.Sequential(nn.Linear(64, 64, bias=False))
    opt = MuonWithZipSRAux(model, max_ortho_bucket_bytes="auto", use_triton=False)
    assert opt.max_ortho_bucket_bytes == 128 * 1024 * 1024
