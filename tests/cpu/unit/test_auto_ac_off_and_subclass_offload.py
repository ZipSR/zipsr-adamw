# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for fixed-intercept `Auto-AC-Off` ladder and tensor-subclass offload guards."""
from __future__ import annotations

import warnings

import pytest
import torch

from zipsr_adamw.runtime.activation_offload import (
    _pack_activation,
    _should_skip_offload,
    get_activation_offload_skip_stats,
    reset_activation_offload_skip_stats,
)
from zipsr_adamw.runtime.memory_bounds import (
    GIB,
    MIB,
    MIN_SAFETY_HEADROOM_FRACTION,
    resolve_max_ortho_bucket_bytes,
)
from zipsr_adamw.runtime.memory_planner import (
    MUON_ORTHO_PEAK_MULTIPLIER,
    plan_memory,
)

SEED_BASE = 4201
_POLICY_RANK = {
    "full_ac_off": 0,
    "selective_ac_50": 1,
    "full_ac": 2,
    "activation_offload": 3,
    "layer_pager": 4,
}


class _TaggedActivationSubclass(torch.Tensor):
    """Minimal real `torch.Tensor` subclass mirroring DTensor / FP8 / MXTensor subclasses."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _TaggedActivationSubclass:
        return torch.Tensor._make_subclass(cls, data, require_grad=data.requires_grad)


def _model_cfg(hidden: int, layers: int, heads: int, kv_heads: int, inter: int, vocab: int) -> dict[str, object]:
    return {
        "model_type": "llama",
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "intermediate_size": inter,
        "vocab_size": vocab,
        "torch_dtype": "bfloat16",
    }


def test_auto_ac_off_monotonic_across_scales_and_dp_world_sizes() -> None:
    """Positive: `1B/7B/14B/32B x dp={1,2,4,8}` ladder is monotonic and preserves >= 10% headroom."""
    cfgs = [
        _model_cfg(2048, 16, 16, 4, 5632, 32000),   # ~1B
        _model_cfg(4096, 32, 32, 8, 11008, 32000),  # ~7B
        _model_cfg(5120, 40, 40, 8, 13824, 152064), # ~14B
        _model_cfg(5120, 64, 40, 8, 27648, 152064), # ~32B
    ]
    for cfg in cfgs:
        prev_rank = 99
        for dp_w in (1, 2, 4, 8):
            plan = plan_memory(
                cfg,
                mode="bf16_sr_noeco",
                vram_budget_gb=48.0,
                vram_reserve_fraction=0.12,
                batch_size=1,
                seq_len=1024,
                dp_world_size=dp_w,
                auto_ac_off=True,
            )
            cur_rank = _POLICY_RANK[plan.ac_policy]
            assert cur_rank <= prev_rank, f"non-monotonic ladder at dp={dp_w}: {plan.ac_policy}"
            prev_rank = cur_rank
            assert plan.dp_world_size == dp_w
            assert plan.recommended_kwargs["ac_policy"] == plan.ac_policy
            if plan.ac_policy != "layer_pager":
                margin = (48.0 - plan.safe_reserved_upper_bound_gib) / 48.0
                assert margin >= MIN_SAFETY_HEADROOM_FRACTION - 1e-6


def test_gqa_swiglu_awareness_and_calibrated_4p25x_multiplier_and_guard_signature() -> None:
    """Positive/Negative: GQA/SwiGLU shape changes dynamic bytes, multiplier calibrated to 4.25x, kwargs kept."""
    gqa = _model_cfg(4096, 16, 32, 4, 11008, 32000)
    mha = _model_cfg(4096, 16, 32, 32, 16384, 32000)
    p_gqa = plan_memory(gqa, vram_budget_gb=80.0, batch_size=2, seq_len=1024, auto_ac_off=False)
    p_mha = plan_memory(mha, vram_budget_gb=80.0, batch_size=2, seq_len=1024, auto_ac_off=False)
    assert p_mha.estimated_dynamic_peak_bytes > p_gqa.estimated_dynamic_peak_bytes
    assert p_mha.ac_off_headroom_bytes < p_gqa.ac_off_headroom_bytes

    # W2-Batch-5 calibration (Ruling #87): worst-case copy square 4.1250x + 0.125x margin = 4.25x.
    assert MUON_ORTHO_PEAK_MULTIPLIER == 4.25
    p_256 = plan_memory(gqa, optimizer="muon", vram_budget_gb=192.0, max_ortho_bucket_bytes=256 * MIB)
    p_512 = plan_memory(gqa, optimizer="muon", vram_budget_gb=192.0, max_ortho_bucket_bytes=512 * MIB)
    assert p_512.estimated_dynamic_peak_bytes - p_256.estimated_dynamic_peak_bytes == int(4.25 * (256 * MIB))

    # [GUARD-W2-FIX-03]: Wave 1B Batch-6 resolve_max_ortho_bucket_bytes kwargs remain exact.
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, free_vram_bytes=115 * GIB) == 1024 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", 192 * GIB, static_estimate_bytes=77 * GIB) == 1024 * MIB

    # Negative: reserve fraction < 0.10 or dp_world_size < 1 fail closed.
    with pytest.raises(ValueError, match="vram_reserve_fraction"):
        plan_memory(gqa, vram_budget_gb=48.0, vram_reserve_fraction=0.05, auto_ac_off=True)
    with pytest.raises(ValueError, match="dp_world_size"):
        plan_memory(gqa, vram_budget_gb=48.0, dp_world_size=0, auto_ac_off=True)


def test_activation_offload_skips_subclass_compile_and_graph_capture() -> None:
    """Negative + Positive: subclass/compile/capture skip with counters & one-shot warnings."""
    torch.manual_seed(SEED_BASE)
    reset_activation_offload_skip_stats(reset_warnings=True)
    plain = torch.randn(256, dtype=torch.float32)
    sub = _TaggedActivationSubclass(torch.randn(256, dtype=torch.float32))
    local_stats: dict[str, int] = {}

    assert _should_skip_offload(plain, 64, set(), stats=local_stats) is False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _should_skip_offload(sub, 64, set(), stats=local_stats) is True
        assert _should_skip_offload(sub, 64, set(), stats=local_stats) is True
        assert _should_skip_offload(plain, 64, set(), stats=local_stats, is_compiling=True) is True
        assert _should_skip_offload(plain, 64, set(), stats=local_stats, is_capturing=True) is True
        packed = _pack_activation(sub, 64, False, set(), {}, stats=local_stats)
    assert packed is sub

    msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert len(msgs) == 3  # exactly one-shot per guard reason
    assert local_stats == {"tensor_subclass": 3, "torch_compile": 1, "cuda_graph_capture": 1}
    assert get_activation_offload_skip_stats() == local_stats
    reset_activation_offload_skip_stats(reset_warnings=True)
