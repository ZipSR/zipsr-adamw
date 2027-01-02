# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_auto_zipsr_and_telemetry_callbacks, test_auto_ac_off_and_subclass_offload)."""
from __future__ import annotations

# --- consolidated from test_auto_zipsr_and_telemetry_callbacks.py ---
import ast
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tests.conftest import SRC_ROOT
from zipsr_adamw.integrations.auto_config import AutoZipSRPlan, auto_zipsr
from zipsr_adamw.integrations.telemetry_callbacks import (
    DuckLogSink,
    JsonlSink,
    TensorBoardSink,
    ZipSRTelemetryCallback,
)


class _StrictSwanLabDuck:
    """Rejects unexpected `commit=` kwarg like SwanLab v0.10.7."""

    def __init__(self) -> None:
        self.logged: list[tuple[dict[str, float], int]] = []
        self.finished: int = 0

    def log(self, data: dict[str, float], step: int | None = None) -> None:
        assert step is not None
        self.logged.append((dict(data), int(step)))

    def finish(self) -> None:
        self.finished += 1


class _WriterDuck:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []
        self.flushed: int = 0
        self.closed: int = 0

    def add_scalar(self, tag: str, value: float, global_step: int) -> None:
        self.scalars.append((tag, float(value), int(global_step)))

    def flush(self) -> None:
        self.flushed += 1

    def close(self) -> None:
        self.closed += 1


class _FailingSink:
    def __init__(self) -> None:
        self.dropped_rows: int = 0

    def emit(self, row: dict[str, float], step: int) -> None:
        raise RuntimeError(f"boom at {step}")


class _StateDuck:
    def __init__(self, global_step: int) -> None:
        self.global_step = global_step


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 64)
        self.norm = nn.LayerNorm(64)
        self.fc = nn.Linear(64, 64, bias=False)
        self.lm_head = nn.Linear(64, 32, bias=False)


def test_auto_zipsr_dry_run_protects_islands_and_builds_real_bundle() -> None:
    model = _TinyModel()
    before_fc = model.fc.weight.detach().clone()
    plan = auto_zipsr(model, preset="balanced", vram_budget_gb=12.0, backend="cpu", dry_run=True)
    assert isinstance(plan, AutoZipSRPlan)
    assert plan.recommended_tier == "resident"
    assert plan.use_triton is False
    assert "embed.weight" in plan.protected_params
    assert "norm.weight" in plan.protected_params
    assert "lm_head.weight" in plan.protected_params
    assert torch.equal(model.fc.weight, before_fc)
    assert json.loads(json.dumps(plan.to_dict()))["preset"] == "balanced"

    bundle = auto_zipsr(model, preset="masterless_bf16", vram_budget_gb=12.0, backend="cpu")
    assert bundle.optimizer is not None


def test_duck_tb_jsonl_sinks_and_symlink_negative(tmp_path: Path) -> None:
    swan = _StrictSwanLabDuck()
    duck = DuckLogSink(swan, prefix="m/", owns_handle=False)
    duck.emit({"step": 1.0, "a": 0.5, "bad": float("nan")}, step=5)
    duck.close()
    assert swan.logged == [({"m/a": 0.5}, 5)]
    assert swan.finished == 0

    duck_owned = DuckLogSink(swan, owns_handle=True)
    duck_owned.close()
    assert swan.finished == 1

    writer = _WriterDuck()
    tb = TensorBoardSink(writer, prefix="tb/", owns_handle=False)
    tb.emit({"ok": 1.25, "nan": float("nan"), "inf": float("inf")}, step=7)
    tb.close()
    assert writer.scalars == [("tb/ok", 1.25, 7)]
    assert writer.flushed == 1
    assert writer.closed == 0

    out_jsonl = tmp_path / "metrics.jsonl"
    jsink = JsonlSink(out_jsonl)
    jsink.emit({"x": 2.0, "y": math.inf}, step=9)
    jsink.close()
    parsed = json.loads(out_jsonl.read_text(encoding="utf-8").strip())
    assert parsed == {"step": 9, "x": 2.0, "y": None}

    sym_path = tmp_path / "sym.jsonl"
    sym_path.symlink_to(out_jsonl)
    with pytest.raises(ValueError, match="symlink"):
        JsonlSink(sym_path)


def test_telemetry_callback_hot_path_zero_item_and_fault_isolation(tmp_path: Path) -> None:
    src_path = SRC_ROOT / "integrations" / "telemetry_callbacks.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "step_end":
            attrs = {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}
            assert "item" not in attrs and "tolist" not in attrs and "cpu" not in attrs

    fallback = JsonlSink(tmp_path / "fallback.jsonl")
    bad = _FailingSink()
    swan = _StrictSwanLabDuck()
    cb = ZipSRTelemetryCallback(
        [bad, DuckLogSink(swan)],
        device="cpu",
        flush_every=50,
        w_rms_every=100,
        fallback_sink=fallback,
    )
    model = _TinyModel()
    assert cb.step_end(1, model=model) == []
    with pytest.warns(RuntimeWarning, match="_FailingSink"):
        cb.on_step_end(None, _StateDuck(100), None, model=model)
    assert bad.dropped_rows == 1
    assert len(swan.logged) == 1
    assert "zipsr/w_rms" in swan.logged[0][0]
    assert swan.logged[0][0]["zipsr/alg1_latch_state"] == 0.0
    cb.on_train_end(None, _StateDuck(100), None, model=model)
    fallback.close()
    assert len((tmp_path / "fallback.jsonl").read_text(encoding="utf-8").splitlines()) >= 1

# --- consolidated from test_auto_ac_off_and_subclass_offload.py ---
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

    # W2-Batch-5 calibration: worst-case copy square 4.1250x + 0.125x margin = 4.25x.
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
