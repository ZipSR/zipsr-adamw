# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Anti-stub real-object integration contracts for ZeRO-3, Engram, TorchTitan, and TRL (`OPT-4`)."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
)
from zipsr_adamw.integrations.engram.dual_engram import DualEngramTable
from zipsr_adamw.integrations.engram.dual_hooks import (
    DualEndEngramGate,
    EngramStepState,
    attach_dual_engram_hooks,
    engram_step_context,
)
from zipsr_adamw.integrations.engram.hash_slots import (
    build_nfkc_vocab_map,
    compute_engram_slots,
    dedup_engram_slots,
)
from zipsr_adamw.integrations.torchtitan_adapter import (
    ZipSRTorchTitanConfig,
    ZipSRTorchTitanContainer,
)
from zipsr_adamw.integrations.trainer_setup import make_trl_zipsr_optimizer

_THIS_FILE = Path(__file__).resolve()
_FORBIDDEN_STUBS = frozenset({"MagicMock", "AsyncMock", "Mock", "SimpleNamespace"})


def test_ast_no_stub_imports_in_this_contract() -> None:
    tree = ast.parse(_THIS_FILE.read_text(encoding="utf-8"), filename=str(_THIS_FILE))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _FORBIDDEN_STUBS:
                    hits.append(f"{alias.name}:{node.lineno}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_STUBS:
            hits.append(f"{node.func.id}():{node.lineno}")
    assert not hits, f"Forbidden stub construct(s) in integration contract test: {hits}"


def test_ast_four_integrations_have_real_contract_coverage() -> None:
    tests_root = _THIS_FILE.parents[1]
    py_files = list((tests_root / "unit").glob("*.py")) + list((tests_root / "contracts").glob("*.py"))
    targets = ("deepspeed_zero3", "engram", "torchtitan_adapter", "make_trl_zipsr_optimizer", "miles")
    covered: dict[str, int] = {t: 0 for t in targets}
    for pf in py_files:
        txt = pf.read_text(encoding="utf-8")
        for t in targets:
            if t in txt:
                covered[t] += 1
    assert all(v >= 1 for v in covered.values()), f"Missing integration contract tests: {covered}"


def test_real_zero3_integration_contract_and_negative_controls() -> None:
    class _Z3Host:
        def __init__(self, param: torch.nn.Parameter, grad: torch.Tensor) -> None:
            self.fp16_groups = [[param]]
            self.fp16_partitioned_groups_flat = [torch.empty(0)]
            self.fp32_partitioned_groups_flat = [torch.empty(0)]
            self.averaged_gradients = {0: [grad]}
            self.grad_partitions_flat_buffers = {grad.dtype: grad}
            self.combined_scale = 1.0
            self.dp_rank, self.dp_world_size = 0, 2

        def _prepare_sub_group(self, sub_group_id: int) -> None:
            return None

        def _optimizer_step(self, sub_group_id: int) -> None:
            return None

    torch.manual_seed(11)
    unattached = ZipSRDeepSpeedOptimizer(lr=1e-3)
    with pytest.raises(RuntimeError, match="attach"):
        unattached.step()

    shard = torch.randn(4096, dtype=torch.bfloat16) * 0.1
    before = shard.clone()
    p = nn.Parameter(shard, requires_grad=False)
    p.ds_tensor, p.ds_shape, p.ds_numel = shard, (2, 4096), 8192  # type: ignore[attr-defined]
    g_bf = torch.randn(4096, dtype=torch.bfloat16) * 0.05
    host = _Z3Host(p, g_bf)
    br_def = ZipSRDeepSpeedZero3Bridge(min_numel=4096)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_def.capture_pre_prepare_grads(host, 0)

    br = ZipSRDeepSpeedZero3Bridge(global_seed=3, min_numel=4096, allow_bf16_grads=True)
    br.attach(host, named_params=[("layers.0.proj.weight", p)])
    opt = ZipSRDeepSpeedOptimizer(bridge=br, lr=1e-2, weight_decay=0.01)
    host._prepare_sub_group(0)
    br._active_sg = 0
    opt.step()
    assert not torch.equal(shard, before) and bool(torch.isfinite(shard.float()).all().item())


def test_real_engram_integration_contract_and_negative_controls() -> None:
    class _Layer(nn.Module):
        def __init__(self, hidden: int, as_tuple: bool) -> None:
            super().__init__()
            self.lin = nn.Linear(hidden, hidden, bias=False)
            self.as_tuple = as_tuple

        def forward(self, x: torch.Tensor) -> Any:
            y = self.lin(x)
            return (y, 0) if self.as_tuple else y

    class _LoopModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Layer(16, True), _Layer(16, False)])

    with pytest.raises(ValueError, match="beta1 == 0.0"):
        DualEngramTable(16, 8, optim_mode="lazy_row_v_nomom", beta1=0.9)

    torch.manual_seed(17)
    nfkc = build_nfkc_vocab_map(["a", "b", "c", "d"], pad_to=16)
    seeds = torch.randint(-(1 << 60), (1 << 60), (8, 4), dtype=torch.int64)
    slots, valid = compute_engram_slots(torch.tensor([0, 1, 2, 3]), nfkc_map=nfkc, head_seeds=seeds)
    uniq, inv = dedup_engram_slots(slots, valid)
    tbl = DualEngramTable(int(uniq.max().item()) + 16, 8, slab_bytes=4096)
    tbl.table.copy_(torch.randn_like(tbl.table) * 0.2)
    model = _LoopModel()
    g_in, g_out = DualEndEngramGate(16, 64, dtype=torch.float32), DualEndEngramGate(16, 64, dtype=torch.float32)
    with torch.no_grad():
        g_in.gate_w.fill_(0.5)
        g_out.gate_w.fill_(0.5)
    handles = attach_dual_engram_hooks(model, g_in, g_out, in_layer_idx=0, out_layer_idx=1)
    try:
        pref = tbl.issue_prefetch(uniq)
        pref.requires_grad_(True)
        tbl._pending_gpu = pref
        x = torch.randn(4, 16, requires_grad=True)
        with engram_step_context(EngramStepState(engram_table=tbl, inverse_map=inv)):
            y = ckpt.checkpoint(lambda inp: model.layers[1](model.layers[0](inp)[0]), x, use_reentrant=False)
            y.sum().backward()
        assert pref.grad is not None and float(pref.grad.abs().sum().item()) > 0.0
        before = tbl.table[uniq].clone()
        tbl.step_sparse_rows(uniq, pref.grad.float(), lr=0.05, wd=0.01, global_seed=7)
        assert not torch.equal(tbl.table[uniq], before)
    finally:
        for h in handles:
            h.remove()


def test_real_torchtitan_and_trl_integration_contracts() -> None:
    torch.manual_seed(23)
    m_tt = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="DTensor"):
        ZipSRTorchTitanContainer([m_tt], ZipSRTorchTitanConfig(expect_dtensor=True, use_triton=False))
    container = ZipSRTorchTitanContainer([m_tt], ZipSRTorchTitanConfig(lr=1e-2, use_triton=False))
    w0 = m_tt[0].weight.detach().clone()
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    (m_tt(x).float().square().mean()).backward()
    container.step()
    container.zero_grad()
    assert not torch.equal(m_tt[0].weight.detach(), w0)

    m_trl = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="fp16"):
        make_trl_zipsr_optimizer(m_trl, lr=1e-2, fp16=True, use_triton=False)
    opt_trl, _sch = make_trl_zipsr_optimizer(m_trl, lr=1e-2, use_triton=False)
    w1 = m_trl[0].weight.detach().clone()
    (m_trl(x).float().square().mean()).backward()
    opt_trl.step()
    opt_trl.zero_grad()
    assert not torch.equal(m_trl[0].weight.detach(), w1)


def test_real_miles_integration_contract() -> None:
    from zipsr_adamw.integrations.miles import (
        MilesDeltaBridge,
        MilesZipSRPlugin,
        apply_bf16_sparse_delta_inplace,
        build_miles_zipsr_config,
    )

    class _DirectLoop:
        def __init__(self, dst: torch.Tensor) -> None:
            self.dst = dst

        def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None:
            del epoch, name
            apply_bf16_sparse_delta_inplace(self.dst, packet)

        def commit_epoch(self, epoch: int, manifest_sha256: str) -> None:
            del epoch, manifest_sha256

    with pytest.raises(ValueError, match="TOP_INCOMPATIBLE"):
        build_miles_zipsr_config(precision="split_mxfp8", true_on_policy=True)
    cfg = build_miles_zipsr_config(backend="megatron", precision="bf16", lr=2e-2, use_triton=False)
    m = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    dst = m[0].weight.detach().clone()
    m[0].weight.main_grad = torch.randn_like(m[0].weight, dtype=torch.float32) * 0.1  # type: ignore[attr-defined]
    opt = MilesZipSRPlugin(cfg).build_optimizer("megatron", m, cfg, named_params=[("l0.w", m[0].weight)])
    opt.step_with_ready_grads()
    br = MilesDeltaBridge(_DirectLoop(dst))
    br.begin_weight_update(1)
    assert br.send_bf16_from_buffers("l0.w", tuple(dst.shape), opt.delta_buffers["l0.w"]) > 0
    br.end_weight_update(train_weights={"l0.w": m[0].weight.detach()}, infer_weights={"l0.w": dst})
    assert torch.equal(m[0].weight.detach(), dst)
