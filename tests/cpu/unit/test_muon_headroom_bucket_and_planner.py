# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative regression tests for headroom-aware Muon auto-bucketing and planner baseline deduction."""
from __future__ import annotations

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
