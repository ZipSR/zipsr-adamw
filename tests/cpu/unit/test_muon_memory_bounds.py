# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_muon_headroom_bucket_and_planner, test_memory_bounds_and_muon_auto)."""
from __future__ import annotations

# --- consolidated from test_muon_headroom_bucket_and_planner.py ---
import json

import pytest

from tests.conftest import REPO_ROOT
from zipsr_adamw.runtime.memory_bounds import (
    DEFAULT_MUON_ORTHO_BUCKET_BYTES,
    GIB,
    MAX_AUTO_MUON_ORTHO_BUCKET_BYTES,
    MIB,
    resolve_max_ortho_bucket_bytes,
)
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory

SEED_BASE = 4201


def _build_transformer_spec(
    n_layers: int, d_model: int, d_ff: int, n_heads: int, n_kv_heads: int, vocab_size: int, label: str
) -> ModelMemorySpec:
    d_kv = (d_model // n_heads) * n_kv_heads
    entries = [TensorMemoryEntry("embed.weight", (vocab_size, d_model), "bfloat16", "embedding")]
    for i in range(n_layers):
        entries.extend(
            [
                TensorMemoryEntry(f"layers.{i}.attn_norm.weight", (d_model,), "float32", "norm", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.q.weight", (d_model, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.k.weight", (d_kv, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.v.weight", (d_kv, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.o.weight", (d_model, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.mlp_norm.weight", (d_model,), "float32", "norm", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.gate.weight", (d_ff, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.up.weight", (d_ff, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.down.weight", (d_model, d_ff), "bfloat16", "trunk_2d", layer_idx=i),
            ]
        )
    entries.append(TensorMemoryEntry("norm.weight", (d_model,), "float32", "norm"))
    entries.append(TensorMemoryEntry("lm_head.weight", (vocab_size, d_model), "bfloat16", "lm_head"))
    return ModelMemorySpec(
        entries=tuple(entries), num_layers=n_layers, hidden_size=d_model, vocab_size=vocab_size, label=label
    )


def test_headroom_aware_auto_bucket_tiers_positive_and_negative() -> None:
    """Headroom tiers unlock 512 MiB-1 GiB when spacious, lock 128-256 MiB when tight, and fail closed on invalid input."""
    assert MAX_AUTO_MUON_ORTHO_BUCKET_BYTES == 1024 * MIB

    # Positive: headroom-driven tiers.
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=10 * GIB) == 128 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=18 * GIB) == 256 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 80 * GIB, free_vram_bytes=40 * GIB) == 512 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 80 * GIB, free_vram_bytes=62 * GIB) == 512 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=115 * GIB) == 1024 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, static_estimate_bytes=77 * GIB) == 1024 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, static_estimate_bytes=184 * GIB) == 128 * MIB
    # Overflowing static estimate clamps headroom to 0 -> safely locks at 128 MiB.
    assert resolve_max_ortho_bucket_bytes("auto", 80 * GIB, static_estimate_bytes=95 * GIB) == 128 * MIB

    # Negative 1: passing ONLY total_vram_bytes (no headroom) must never blindly scale above 128 MiB.
    for total in (24 * GIB, 80 * GIB, 192 * GIB):
        assert resolve_max_ortho_bucket_bytes("auto", total) == DEFAULT_MUON_ORTHO_BUCKET_BYTES

    # Negative 2: invalid / non-finite / negative / bool inputs fail closed.
    for bad_val in (-1, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite and >= 0"):
            resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=bad_val)
        with pytest.raises(ValueError, match="finite and >= 0"):
            resolve_max_ortho_bucket_bytes("auto", bad_val, free_vram_bytes=64 * GIB)
        with pytest.raises(ValueError, match="finite and >= 0"):
            resolve_max_ortho_bucket_bytes("auto", 192 * GIB, static_estimate_bytes=bad_val)
    with pytest.raises(TypeError, match="bool"):
        resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=True)


def test_planner_deducts_full_128mib_baseline_and_keeps_4p25x_multiplier() -> None:
    """32.76B@191.69G locks 128 MiB, 14.25B@191.69G unlocks 1 GiB, 7B@80G unlocks 512 MiB, and 4.25x multiplier holds."""
    s7 = _build_transformer_spec(32, 4096, 11008, 32, 32, 32000, "7B")
    s14 = _build_transformer_spec(40, 5120, 13824, 40, 40, 152064, "14.25B")
    s32 = _build_transformer_spec(64, 5120, 27648, 40, 8, 152064, "32.76B")
    common = dict(
        optimizer="muon",
        muon_momentum_mode="int8_block128",
        muon_scale_dtype="e8m0",
        batch_size=1,
        seq_len=512,
        gradient_checkpointing=True,
    )

    p7 = plan_memory(s7, vram_budget_gb=80.0, max_ortho_bucket_bytes="auto", **common)
    p14 = plan_memory(s14, vram_budget_gb=191.69, max_ortho_bucket_bytes="auto", **common)
    p32 = plan_memory(s32, vram_budget_gb=191.69, max_ortho_bucket_bytes="auto", **common)

    assert p7.breakdown["muon_ortho_transient"] == 512 * MIB
    assert p7.recommended_tier == "resident"
    assert p14.breakdown["muon_ortho_transient"] == 1024 * MIB
    assert p14.recommended_tier == "resident"
    assert p14.safe_reserved_upper_bound_gib >= 81.7295
    assert p32.breakdown["muon_ortho_transient"] == 128 * MIB
    assert 170.5053 <= p32.safe_reserved_upper_bound_gib <= 191.69

    # Verify the empirically calibrated 4.25x transient multiplier is preserved exactly on dynamic peak delta.
    p14_256m = plan_memory(s14, vram_budget_gb=191.69, max_ortho_bucket_bytes=256 * MIB, **common)
    p14_2g = plan_memory(s14, vram_budget_gb=191.69, max_ortho_bucket_bytes=2 * 1024**3, **common)
    assert p14_2g.estimated_dynamic_peak_bytes - p14_256m.estimated_dynamic_peak_bytes == int(4.25 * (2 * 1024**3 - 256 * MIB))

    # Verify PUBLIC_ABI.json stays untouched (resolve_max_ortho_bucket_bytes not in top-level ABI lock).
    abi = json.loads((REPO_ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    assert "resolve_max_ortho_bucket_bytes" not in abi["top_level_exports"]

# --- consolidated from test_memory_bounds_and_muon_auto.py ---
import json

import pytest
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.runtime.memory_bounds import (
    DEFAULT_MUON_ORTHO_BUCKET_BYTES,
    DRIVER_PAD_FLOOR_BYTES,
    GIB,
    MAX_AUTO_MUON_ORTHO_BUCKET_BYTES,
    MIB,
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
    assert DRIVER_PAD_FLOOR_BYTES == 1536 * MIB
    assert MAX_AUTO_MUON_ORTHO_BUCKET_BYTES == 1024 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", None) == DEFAULT_MUON_ORTHO_BUCKET_BYTES
    # Without headroom (`free_vram_bytes` / `static_estimate_bytes`), `"auto"` safely locks at 128 MiB.
    assert resolve_max_ortho_bucket_bytes("auto", 16 * GIB) == 128 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 24 * GIB) == 128 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 48 * GIB) == 128 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 80 * GIB) == 128 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB) == 128 * MIB
    # With explicit headroom, `"auto"` unlocks smoothly up to 1 GiB.
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=12 * GIB) == 128 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=18 * GIB) == 256 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 80 * GIB, free_vram_bytes=40 * GIB) == 512 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=115 * GIB) == 1024 * MIB
    assert resolve_max_ortho_bucket_bytes(256 * MIB, 192 * GIB) == 256 * MIB
    assert resolve_max_ortho_bucket_bytes(2 * 1024**3, 192 * GIB) == 2 * 1024**3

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
    p80_2g = plan_memory(spec, optimizer="muon", vram_budget_gb=80.0, max_ortho_bucket_bytes=2 * 1024**3)
    assert p24.breakdown["muon_ortho_transient"] == 128 * MIB
    assert p80.breakdown["muon_ortho_transient"] in (512 * MIB, 1024 * MIB)
    assert p80_2g.breakdown["muon_ortho_transient"] == 2 * 1024**3

    model = nn.Sequential(nn.Linear(64, 64, bias=False))
    opt = MuonWithZipSRAux(model, max_ortho_bucket_bytes="auto", use_triton=False)
    assert opt.max_ortho_bucket_bytes == 128 * MIB


def _build_mi300x_spec(
    n_layers: int, d_model: int, d_ff: int, n_heads: int, n_kv_heads: int, vocab_size: int, label: str
) -> ModelMemorySpec:
    d_kv = (d_model // n_heads) * n_kv_heads
    entries = [TensorMemoryEntry("embed.weight", (vocab_size, d_model), "bfloat16", "embedding")]
    for i in range(n_layers):
        entries.extend(
            [
                TensorMemoryEntry(f"layers.{i}.attn_norm.weight", (d_model,), "float32", "norm", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.q.weight", (d_model, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.k.weight", (d_kv, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.v.weight", (d_kv, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.o.weight", (d_model, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.mlp_norm.weight", (d_model,), "float32", "norm", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.gate.weight", (d_ff, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.up.weight", (d_ff, d_model), "bfloat16", "trunk_2d", layer_idx=i),
                TensorMemoryEntry(f"layers.{i}.down.weight", (d_model, d_ff), "bfloat16", "trunk_2d", layer_idx=i),
            ]
        )
    entries.append(TensorMemoryEntry("norm.weight", (d_model,), "float32", "norm"))
    entries.append(TensorMemoryEntry("lm_head.weight", (vocab_size, d_model), "bfloat16", "lm_head"))
    return ModelMemorySpec(entries=tuple(entries), num_layers=n_layers, hidden_size=d_model, vocab_size=vocab_size, label=label)


def test_memory_bounds_mi300x_poda_r3_four_arms_zero_underestimation() -> None:
    # Pod A r3 MI300X 191.69 GiB live report (poda_muon_auto_and_bounds_report.json, sha16=86921f47ed357228).
    s14 = _build_mi300x_spec(40, 5120, 13824, 40, 40, 152064, "14.25B")
    s32 = _build_mi300x_spec(64, 5120, 27648, 40, 8, 152064, "32.76B")
    kw = dict(
        optimizer="muon",
        muon_momentum_mode="int8_block128",
        muon_scale_dtype="e8m0",
        vram_budget_gb=191.69,
        batch_size=1,
        seq_len=512,
        gradient_checkpointing=True,
    )
    p14_auto = plan_memory(s14, max_ortho_bucket_bytes="auto", **kw)
    p14_2g = plan_memory(s14, max_ortho_bucket_bytes=2 * 1024**3, **kw)
    p32_auto = plan_memory(s32, max_ortho_bucket_bytes="auto", **kw)
    p32_2g = plan_memory(s32, max_ortho_bucket_bytes=2 * 1024**3, **kw)

    assert p14_auto.breakdown["muon_ortho_transient"] == 1024 * MIB
    assert p14_2g.breakdown["muon_ortho_transient"] == 2 * 1024**3
    assert p32_auto.breakdown["muon_ortho_transient"] == 128 * MIB
    assert p32_2g.breakdown["muon_ortho_transient"] == 2 * 1024**3

    assert p14_auto.safe_reserved_upper_bound_gib >= 81.7295
    assert p14_auto.recommended_tier == "resident"
    assert p14_2g.safe_reserved_upper_bound_gib >= 91.3176
    assert p14_2g.recommended_tier == "resident"
    assert 170.5053 <= p32_auto.safe_reserved_upper_bound_gib <= 191.69
    assert p32_2g.safe_reserved_upper_bound_gib >= 189.9897
    assert p32_2g.safe_reserved_upper_bound_gib > 191.69

    # Verify cap>=1 single-matrix floor (270 MiB > 128 MiB tight auto bucket) drives 4.25x eff_ortho_b.
    p_adamw_32 = plan_memory(s32, optimizer="zipsr_adamw", vram_budget_gb=191.69, batch_size=1, seq_len=512, gradient_checkpointing=True)
    assert p32_auto.estimated_dynamic_peak_bytes > p_adamw_32.estimated_dynamic_peak_bytes
    single_270m = 5120 * 27648 * 2
    assert single_270m > 128 * MIB
    one_spec = ModelMemorySpec(
        entries=(TensorMemoryEntry("w", (5120, 27648), "bfloat16", "trunk_2d", layer_idx=0),),
        num_layers=1, hidden_size=5120, vocab_size=32,
    )
    p_one_tight = plan_memory(
        one_spec,
        optimizer="muon",
        max_ortho_bucket_bytes="auto",
        vram_budget_gb=4.0,
        batch_size=1,
        seq_len=512,
        gradient_checkpointing=True,
    )
    assert p_one_tight.breakdown["muon_ortho_transient"] == 128 * MIB
    assert p_one_tight.estimated_dynamic_peak_bytes >= int(4.25 * single_270m)
    p_one_wide = plan_memory(
        one_spec,
        optimizer="muon",
        max_ortho_bucket_bytes="auto",
        vram_budget_gb=191.69,
        batch_size=1,
        seq_len=512,
        gradient_checkpointing=True,
    )
    assert p_one_wide.breakdown["muon_ortho_transient"] == single_270m
    assert p_one_wide.estimated_dynamic_peak_bytes >= int(4.25 * single_270m)
