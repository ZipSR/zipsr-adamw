# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU tests for `auto_zipsr()` and zero-sync `ZipSRTelemetryCallback` duck sinks."""
from __future__ import annotations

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
