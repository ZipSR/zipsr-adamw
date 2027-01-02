# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit and AST contract tests for graph-safe ops, TE v3 main_grad, grouped MoE, and Megatron."""
from __future__ import annotations
import ast
from pathlib import Path
import pytest
import torch
import torch.nn as nn
from zipsr_adamw.integrations import GroupedExpert3DAdapter, MuonWithZipSRAux, build_grouped_mm_view, step_grouped_moe3d_polar_masked
from zipsr_adamw.integrations.muon_int8_triton import _MUON_OP_MODE
from zipsr_adamw.integrations.muon_ops import resolve_rms_matched_eff_lr_device
REPO_ROOT = Path(__file__).resolve().parents[3]
def _forbidden_sync_calls(path: Path, fn_names: set[str]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in fn_names:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("item", "tolist", "nonzero"):
                        hits.append(f"{path.name}:{node.name}:{sub.func.attr}@{sub.lineno}")
    return hits
def test_hot_path_zero_host_sync_ast_and_op_registration() -> None:
    hits = _forbidden_sync_calls(
        REPO_ROOT / "src/zipsr_adamw/integrations/muon_int8_triton.py",
        {"_muon_prepare_triton_op_impl", "_muon_wb_triton_op_impl", "launch_muon_int8_prepare", "launch_muon_bf16_sr_writeback"},
    )
    hits += _forbidden_sync_calls(
        REPO_ROOT / "src/zipsr_adamw/integrations/moe_grouped.py",
        {"build_static_active_mask", "_safe_batched_polar_step", "step_grouped_moe3d_polar_masked"},
    )
    hits += _forbidden_sync_calls(
        REPO_ROOT / "src/zipsr_adamw/integrations/muon_graph_ops.py",
        {"launch_prepare_triton_kernel", "launch_wb_triton_kernel", "resolve_rms_matched_eff_lr_device", "step_muon_moe3d_capturable_masked"},
    )
    assert hits == [], f"Unexpected host-sync calls in hot paths: {hits}"
    assert _MUON_OP_MODE in ("triton_op", "custom_op")
    assert hasattr(torch.ops.zipsr_adamw, "muon_int8_prepare")
    assert hasattr(torch.ops.zipsr_adamw, "muon_bf16_sr_writeback")
def test_grouped_expert_3d_adapter_256_experts_and_zero_guard() -> None:
    gen = torch.Generator().manual_seed(1701)
    # 256 experts compact [E, R, C] layout.
    w3d = torch.randn((256, 8, 16), generator=gen, dtype=torch.bfloat16)
    g3d = torch.zeros_like(w3d)
    active = torch.zeros((256,), dtype=torch.uint8)
    for eid in (0, 17, 127, 255):
        g3d[eid] = torch.randn((8, 16), generator=gen, dtype=torch.bfloat16)
        active[eid] = 1
    m3d = torch.zeros((256, 8, 16), dtype=torch.float32)
    adapter = GroupedExpert3DAdapter(w3d)
    assert adapter.num_experts == 256
    assert adapter.expert_slice(17).data_ptr() == w3d[17].data_ptr()
    meta = build_grouped_mm_view(adapter, torch.arange(256, dtype=torch.int32))
    assert meta["num_experts"] == 256
    w_before = w3d.clone()
    m_before = m3d.clone()
    out_mask = step_grouped_moe3d_polar_masked(
        w3d, g3d, m3d, active, lr_t=torch.tensor(1e-2), wd_t=torch.tensor(0.1), ns_steps=5
    )
    assert torch.equal(out_mask, active)
    assert torch.isfinite(w3d).all() and torch.isfinite(m3d).all()
    for eid in (0, 17, 127, 255):
        assert not torch.equal(w3d[eid], w_before[eid])
    inactive_idx = [i for i in range(256) if i not in (0, 17, 127, 255)]
    assert torch.equal(w3d[inactive_idx], w_before[inactive_idx])
    assert torch.equal(m3d[inactive_idx], m_before[inactive_idx])
    # Roundtrip packing from legacy 2D parameter list.
    params = [nn.Parameter(torch.randn((4, 8), generator=gen)) for _ in range(4)]
    ad2, packed = GroupedExpert3DAdapter.from_grouped_param_list(params)
    packed.mul_(2.0)
    ad2.sync_back_to_param_list(params)
    assert torch.equal(params[3], packed[3])
def test_muon_use_main_grad_passthrough_and_zero_grad() -> None:
    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h = nn.Linear(16, 16, bias=False)
            self.emb = nn.Embedding(8, 16)
    m = _Toy()
    with pytest.raises(TypeError, match="use_main_grad must be a bool"):
        MuonWithZipSRAux(m, aux_kwargs={"use_main_grad": "yes"})
    opt = MuonWithZipSRAux(m, muon_lr=1e-2, aux_lr=1e-3, aux_kwargs={"use_main_grad": True}, use_triton=False)
    assert opt.use_main_grad is True
    for p in m.parameters():
        p.grad = None
        p.main_grad = torch.ones_like(p) * 0.1  # type: ignore[attr-defined]
    w_before = m.h.weight.detach().clone()
    opt.step()
    assert not torch.equal(m.h.weight.detach(), w_before)
    opt.zero_grad()
    assert float(m.h.weight.main_grad.abs().max().item()) == 0.0  # type: ignore[attr-defined]
def test_resolve_rms_matched_eff_lr_device_positive() -> None:
    eff_t = resolve_rms_matched_eff_lr_device(0.02, 8, 6, torch.tensor(0.5))
    assert eff_t.item() > 0.0
