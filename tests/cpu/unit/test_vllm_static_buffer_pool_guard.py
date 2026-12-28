# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock unit tests for vLLM StaticBufferPool offload fail-closed guards (BG-W1-01)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.sync.bridges import apply_vllm_sparse_patch
from zipsr_adamw.sync.delta_math import (
    assert_vllm_static_buffer_pool_safe,
    check_sparse_plannable,
    detect_vllm_static_buffer_pool_offload,
)
from zipsr_adamw.sync.rlvr import ZipSRWeightSync


class StaticBufferPool:
    """Minimal duck-typed vLLM prefetch pool carrier."""


@dataclass
class _OffloadConfig:
    offload_group_size: int


@dataclass
class _VllmConfig:
    offload_config: _OffloadConfig


@dataclass
class _ModelRunner:
    model: nn.Module | None = None
    offloader: Any | None = None


@dataclass
class _RolloutEngine:
    vllm_config: _VllmConfig | None = None
    model_runner: _ModelRunner | None = None


class _TinyRolloutModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False).to(torch.bfloat16)

    def load_weights(self, named_tensors: Any) -> None:
        return None


def _make_offload_engine(group_size: int) -> _RolloutEngine:
    return _RolloutEngine(
        vllm_config=_VllmConfig(offload_config=_OffloadConfig(offload_group_size=group_size)),
        model_runner=_ModelRunner(model=_TinyRolloutModel()),
    )


def test_detect_and_reject_offload_group_size_all_three_entrypoints() -> None:
    bad_eng = _make_offload_engine(2)
    model = _TinyRolloutModel()
    hit, detail = detect_vllm_static_buffer_pool_offload(bad_eng, model)
    assert hit is True
    assert "offload_group_size=2" in detail

    # 1. assert helper includes all four mandatory error elements
    with pytest.raises(RuntimeError) as exc_info:
        assert_vllm_static_buffer_pool_safe(bad_eng, model, context="test_ctx")
    msg = str(exc_info.value)
    assert "offload_group_size=2" in msg
    assert "--cpu-offload-gb" in msg
    assert "weights_sha256" in msg
    assert "StaticBufferPool" in msg

    # 2. ZipSRWeightSync.__init__ rejects even when strict_engine=False
    with pytest.raises(RuntimeError, match="offload_group_size=2"):
        ZipSRWeightSync(model, bad_eng, backend="vllm_v1", strict_engine=False)

    # 3. Runtime swap onto unsafe engine still rejected in push_weights / _send_colocate_vllm / _flush_bucket
    ok_eng = _make_offload_engine(0)
    sync = ZipSRWeightSync(model, ok_eng, backend="vllm_v1", strict_engine=False)
    sync.engine = bad_eng
    with pytest.raises(RuntimeError, match="--cpu-offload-gb"):
        sync.push_weights()
    with pytest.raises(RuntimeError, match="--cpu-offload-gb"):
        sync._send_colocate_vllm(bad_eng, [])
    with pytest.raises(RuntimeError, match="--cpu-offload-gb"):
        sync._flush_bucket(torch.zeros(4, dtype=torch.bfloat16), 4, [])

    # 4. check_sparse_plannable rejects offload_group_size > 0 and StaticBufferPool
    ok_p, reason_p = check_sparse_plannable(engine=bad_eng, model=model)
    assert ok_p is False and "vllm_static_buffer_pool_offload" in reason_p
    pool_eng = _RolloutEngine(model_runner=_ModelRunner(offloader=StaticBufferPool()))
    ok_pool, reason_pool = check_sparse_plannable(engine=pool_eng)
    assert ok_pool is False and "StaticBufferPool" in reason_pool

    # 5. apply_vllm_sparse_patch rejects unsafe engine
    w = torch.zeros(8, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="--cpu-offload-gb"):
        apply_vllm_sparse_patch({"w": w}, {}, engine=bad_eng)


def test_cpu_offload_gb_safe_mode_allowed_and_zero_cpu_storage_writes() -> None:
    safe_eng = _make_offload_engine(0)
    model = _TinyRolloutModel()
    hit, detail = detect_vllm_static_buffer_pool_offload(safe_eng, model)
    assert hit is False and detail == ""
    ok_p, reason_p = check_sparse_plannable(engine=safe_eng, model=model)
    assert ok_p is True and reason_p == "ok"
    sync = ZipSRWeightSync(model, safe_eng, backend="vllm_v1", strict_engine=False)
    assert sync.backend == "vllm_v1"
    w = torch.zeros(8, dtype=torch.bfloat16)
    assert apply_vllm_sparse_patch({"w": w}, {}, engine=safe_eng) == 0

    # Static AST audit: zero writes to _cpu_storage and no integrations/rlvr_sync.py duplicate
    repo = Path(__file__).resolve().parents[3]
    assert not (repo / "src" / "zipsr_adamw" / "integrations" / "rlvr_sync.py").exists()
    for rel in ("sync/rlvr.py", "sync/bridges.py", "sync/delta_math.py"):
        src = (repo / "src" / "zipsr_adamw" / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "_cpu_storage":
                assert not isinstance(node.ctx, ast.Store), f"Forbidden _cpu_storage write in {rel}"
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "setattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "_cpu_storage"
            ):
                raise AssertionError(f"Forbidden setattr _cpu_storage in {rel}")
