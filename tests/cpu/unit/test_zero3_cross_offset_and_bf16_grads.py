# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for cross-offset MT dispatch & `WBF-Z3-03` `allow_bf16_grads` opt-in."""
from __future__ import annotations

import ast
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
    make_zipsr_ds_optimizer,
)
from zipsr_adamw.integrations.deepspeed_zero3.mt_bucket import (
    group_zero3_mt_buckets,
    scale_grad_fp32,
)
from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import (
    _alloc_4bit_state,
    capture_fp32_grad_view,
    step_zero3_partition,
)
from zipsr_adamw.kernels.dispatch_mt import build_or_get_mt_bucket

_SHELLS_PATH = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "shells.py"


def _make_sharded_param(ds_tensor: torch.Tensor, ds_numel: int) -> torch.nn.Parameter:
    p = torch.nn.Parameter(ds_tensor, requires_grad=False)
    p.ds_tensor = ds_tensor  # type: ignore[attr-defined]
    p.ds_shape = (2, ds_numel // 2)  # type: ignore[attr-defined]
    p.ds_numel = ds_numel  # type: ignore[attr-defined]
    return p


class _SubgroupStateHarness:
    def __init__(self, params: list[torch.nn.Parameter], grads: list[torch.Tensor], *, scale: float = 1.0) -> None:
        self.fp16_groups = [params]
        self.fp16_partitioned_groups_flat = [torch.empty(0)]
        self.fp32_partitioned_groups_flat = [torch.empty(0)]
        self.averaged_gradients: dict[int, list[torch.Tensor]] = {0: grads}
        self.grad_partitions_flat_buffers: dict[torch.dtype, torch.Tensor] = {grads[0].dtype: grads[0]}
        self.combined_scale = scale
        self.dp_rank = 1
        self.dp_world_size = 2

    def _prepare_sub_group(self, sub_group_id: int) -> None:
        return None

    def _optimizer_step(self, sub_group_id: int) -> None:
        return None


def test_shells_has_elem_offsets_ast_dce_standalone() -> None:
    tree = ast.parse(_SHELLS_PATH.read_text(encoding="utf-8"), filename=str(_SHELLS_PATH))
    bad: list[int] = []
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        if isinstance(node.test, ast.BoolOp) and any(
            isinstance(v, ast.Name) and v.id == "HAS_ELEM_OFFSETS" for v in node.test.values
        ):
            bad.append(node.lineno)
        elif isinstance(node.test, ast.Name) and node.test.id == "HAS_ELEM_OFFSETS":
            found = True
    assert not bad, f"HAS_ELEM_OFFSETS must be standalone ast.If for Triton 3.3.0 DCE: {bad}"
    assert found, "Expected standalone `if HAS_ELEM_OFFSETS:` in shells.py"


def test_dispatch_mt_static_sig_includes_elem_offset() -> None:
    torch.manual_seed(7)
    p = torch.randn(2, 128, dtype=torch.bfloat16)
    g = torch.randn(2, 128, dtype=torch.float32)
    st = _alloc_4bit_state(256, torch.device("cpu"), torch.bfloat16)
    cache: OrderedDict[Any, Any] = OrderedDict()

    def _mk(off: int) -> list[dict[str, Any]]:
        return [{
            "p_local": p, "g_local": g, "m_q": st["m_q"], "m_scale": st["m_scale"],
            "v_q": st["v_q"], "v_scale": st["v_scale"], "kahan": None,
            "n_blk": 2, "seed_i64": 17, "wd": 0.01, "elem_offset": off,
        }]

    b0, new0 = build_or_get_mt_bucket(cache, 8, ("k",), _mk(0), blocks_per_program=8)
    assert new0 and not b0["has_elem_offsets"] and b0["entries"][0]["elem_offset"] == 0
    b1, new1 = build_or_get_mt_bucket(cache, 8, ("k",), _mk(256), blocks_per_program=8)
    assert new1 and b1["has_elem_offsets"] and b1["elem_offsets"].tolist() == [256]
    assert b1["entries"][0]["elem_offset"] == 256
    _b2, new2 = build_or_get_mt_bucket(cache, 8, ("k",), _mk(256), blocks_per_program=8)
    assert not new2


def test_allow_bf16_grads_strict_bool_and_mismatch_guards() -> None:
    with pytest.raises(TypeError, match="bool"):
        ZipSRDeepSpeedZero3Bridge(allow_bf16_grads=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        ZipSRDeepSpeedOptimizer(allow_bf16_grads=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        make_zipsr_ds_optimizer(torch.nn.Linear(4, 4), allow_bf16_grads="yes")  # type: ignore[arg-type]

    br_true = ZipSRDeepSpeedZero3Bridge(allow_bf16_grads=True)
    opt_inherit = ZipSRDeepSpeedOptimizer(bridge=br_true)
    assert opt_inherit.allow_bf16_grads is True
    with pytest.raises(ValueError, match="mismatch"):
        ZipSRDeepSpeedOptimizer(bridge=br_true, allow_bf16_grads=False)


def test_wbf_z3_03_bf16_grad_default_reject_optin_accept_and_fp16_reject() -> None:
    torch.manual_seed(31)
    n = 4096
    base = torch.randn(n, dtype=torch.bfloat16) * 0.1
    p0 = _make_sharded_param(base.clone(), n * 2)
    g_bf16 = torch.randn(n, dtype=torch.bfloat16) * 0.05
    g_fp16 = torch.randn(n, dtype=torch.float16) * 0.05

    # 1. Default allow_bf16_grads=False rejects BF16.
    eng_def = _SubgroupStateHarness([p0], [g_bf16])
    br_def = ZipSRDeepSpeedZero3Bridge(global_seed=5, min_numel=4096)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_def.capture_pre_prepare_grads(eng_def, 0)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_def._capture_subgroup_param_grads(eng_def, 0)

    # 2. Explicit opt-in allow_bf16_grads=True accepts BF16 at scale=1.0 and scale=2.0.
    for sc in (1.0, 2.0):
        p_a = _make_sharded_param(base.clone(), n * 2)
        eng_ok = _SubgroupStateHarness([p_a], [g_bf16.clone()], scale=sc)
        br_ok = ZipSRDeepSpeedZero3Bridge(global_seed=5, min_numel=4096, allow_bf16_grads=True)
        br_ok.attach(eng_ok, named_params=[("layer.0.w", p_a)])
        v = br_ok.capture_pre_prepare_grads(eng_ok, 0)
        assert v.dtype == torch.bfloat16
        opt = ZipSRDeepSpeedOptimizer(bridge=br_ok, lr=1e-3, weight_decay=0.01)
        eng_ok._prepare_sub_group(0)
        br_ok._active_sg = 0
        br_ok._active_combined_scale = sc
        opt.step()
        assert br_ok.bf16_grad_steps == 1 and "torch.bfloat16" in br_ok.grad_dtype_observed

        p_ref = base.clone()
        st_ref = _alloc_4bit_state(n, torch.device("cpu"), torch.bfloat16)
        step_zero3_partition(
            p_ref, scale_grad_fp32(g_bf16, n, sc), st_ref, param_name="layer.0.w",
            rank=1, partition_numel=n, valid_numel=n, global_seed=5, step_int=1, lr=1e-3, wd=0.01,
        )
        assert torch.equal(p_a.ds_tensor, p_ref)  # type: ignore[attr-defined]

    # 3. Even with allow_bf16_grads=True, FP16 is strictly rejected on both capture entries.
    eng_f16 = _SubgroupStateHarness([p0], [g_fp16])
    br_optin = ZipSRDeepSpeedZero3Bridge(global_seed=5, min_numel=4096, allow_bf16_grads=True)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        capture_fp32_grad_view(eng_f16, 0, preserve_fp32=False)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_optin._capture_subgroup_param_grads(eng_f16, 0)


def test_group_zero3_mt_buckets_homogeneous_key() -> None:
    p_bf = torch.zeros(1, 128, dtype=torch.bfloat16)
    g_bf = torch.zeros(1, 128, dtype=torch.bfloat16)
    g_fp = torch.zeros(1, 128, dtype=torch.float32)
    cands = [
        {"p_local": p_bf, "g_local": g_bf, "step_int": 1},
        {"p_local": p_bf, "g_local": g_bf, "step_int": 1},
        {"p_local": p_bf, "g_local": g_fp, "step_int": 1},
        {"p_local": p_bf, "g_local": g_bf, "step_int": 2},
    ]
    grouped = group_zero3_mt_buckets(cands)
    assert len(grouped) == 3 and sorted(len(v) for v in grouped.values()) == [1, 1, 2]
