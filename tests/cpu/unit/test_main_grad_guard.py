# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock pure-CPU tests for TE v3 `p.main_grad` guards, opt-in routing, and 2D block32 seam."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.integrations.dion import ZipSRDionWithAux
from zipsr_adamw.integrations.megatron_bridge import (
    is_te_module_fp8_bind_allowed,
    validate_te_v3_main_grad_alignment,
)
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.runtime.grad_pipeline import NonFiniteGradGuard

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeTEModule(nn.Module):
    def __init__(self, rows: int = 32, cols: int = 128, *, is_fsdp2: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self.is_fsdp2 = is_fsdp2


class _MixedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.te_weight = nn.Parameter(torch.randn(4, 128, dtype=torch.float32))
        self.std_weight = nn.Parameter(torch.randn(4, 128, dtype=torch.float32))


def test_tc_mg_01_default_raises_on_main_grad_without_grad() -> None:
    torch.manual_seed(0)
    p = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    before = p.detach().clone()
    opt = ZipSRAdamW([p], lr=1e-3, use_triton=False)
    p.grad = None
    p.main_grad = torch.ones_like(p)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="p.main_grad"):
        opt.step()
    assert torch.equal(p.detach(), before)


def test_tc_mg_02_default_preserves_te2_bridge_compatibility() -> None:
    torch.manual_seed(1)
    p_ref = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    p_te2 = nn.Parameter(p_ref.detach().clone())
    g = torch.randn_like(p_ref)
    opt_ref = ZipSRAdamW([p_ref], lr=1e-2, use_triton=False)
    opt_te2 = ZipSRAdamW([p_te2], lr=1e-2, use_triton=False)
    p_ref.grad = g.clone()
    p_te2.grad = g.clone()
    p_te2.main_grad = torch.full_like(p_te2, 999.0)  # type: ignore[attr-defined]
    opt_ref.step()
    opt_te2.step()
    assert torch.equal(p_ref.detach(), p_te2.detach())


@pytest.mark.parametrize("use_single_param", [False, True])
def test_tc_mg_03_opt_in_mixed_params_bit_exact(use_single_param: bool) -> None:
    torch.manual_seed(2)
    m_ref = _MixedModel()
    m_mg = _MixedModel()
    m_mg.load_state_dict(m_ref.state_dict())
    g_te = torch.randn_like(m_ref.te_weight)
    g_std = torch.randn_like(m_ref.std_weight)

    opt_ref = ZipSRAdamW(m_ref.parameters(), lr=1e-2, use_triton=False, mode="bf16_sr_noeco")
    opt_mg = ZipSRAdamW(
        m_mg.parameters(), lr=1e-2, use_triton=False, mode="bf16_sr_noeco", use_main_grad=True
    )

    m_ref.te_weight.grad = g_te.clone()
    m_ref.std_weight.grad = g_std.clone()
    m_mg.te_weight.grad = None
    m_mg.te_weight.main_grad = g_te.clone()  # type: ignore[attr-defined]
    m_mg.std_weight.grad = g_std.clone()

    if use_single_param:
        grp_ref = opt_ref.param_groups[0]
        grp_mg = opt_mg.param_groups[0]
        with torch.no_grad():
            opt_ref._step_one_param(m_ref.te_weight, grp_ref, 0, 0)
            opt_ref._step_one_param(m_ref.std_weight, grp_ref, 1, 1)
            opt_mg._step_one_param(m_mg.te_weight, grp_mg, 0, 0)
            opt_mg._step_one_param(m_mg.std_weight, grp_mg, 1, 1)
    else:
        opt_ref.step()
        opt_mg.step()

    assert torch.equal(m_ref.te_weight.detach(), m_mg.te_weight.detach())
    assert torch.equal(m_ref.std_weight.detach(), m_mg.std_weight.detach())


def test_tc_mg_04_rejects_dual_distinct_buffers_allows_alias() -> None:
    torch.manual_seed(3)
    p = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    opt = ZipSRAdamW([p], lr=1e-3, use_triton=False, use_main_grad=True)
    p.grad = torch.ones_like(p)
    p.main_grad = torch.ones_like(p)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="distinct p.main_grad"):
        opt.step()

    shared = torch.ones_like(p)
    p.grad = shared
    p.main_grad = shared  # type: ignore[attr-defined]
    opt.step()


def test_tc_mg_05_rejects_non_bool_init_and_invalid_main_grad_tensors() -> None:
    p = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    for bad in ("yes", None, 1):
        with pytest.raises(TypeError, match="bool"):
            ZipSRAdamW([p], lr=1e-3, use_triton=False, use_main_grad=bad)  # type: ignore[arg-type]

    opt = ZipSRAdamW([p], lr=1e-3, use_triton=False, use_main_grad=True)
    p.grad = None
    p.main_grad = "not_a_tensor"  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="torch.Tensor"):
        opt.step()

    bad_tensors = (
        torch.ones(2, 64, dtype=torch.float32),
        torch.ones(2, 128, dtype=torch.int32),
        torch.sparse_coo_tensor(torch.tensor([[0], [0]]), torch.tensor([1.0]), (2, 128)),
        torch.ones(2, 128, dtype=torch.complex64),
    )
    for bad_t in bad_tensors:
        p.main_grad = bad_t  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="p.main_grad"):
            opt.step()


def test_tc_mg_06_zero_grad_preserves_main_grad_data_ptr() -> None:
    p_mg = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    p_mg.main_grad = torch.ones_like(p_mg)  # type: ignore[attr-defined]
    p_mg.grad = torch.ones_like(p_mg)
    p_mg.grad_added_to_main_grad = True  # type: ignore[attr-defined]
    orig_ptr = p_mg.main_grad.data_ptr()  # type: ignore[attr-defined]

    opt_mg = ZipSRAdamW([p_mg], lr=1e-3, use_triton=False, use_main_grad=True)
    opt_mg.zero_grad(set_to_none=True)
    assert p_mg.main_grad is not None  # type: ignore[attr-defined]
    assert p_mg.main_grad.data_ptr() == orig_ptr  # type: ignore[attr-defined]
    assert p_mg.main_grad.abs().sum().item() == 0.0  # type: ignore[attr-defined]
    assert p_mg.grad_added_to_main_grad is False  # type: ignore[attr-defined]
    assert p_mg.grad is None

    p_def = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    p_def.main_grad = torch.ones_like(p_def)  # type: ignore[attr-defined]
    opt_def = ZipSRAdamW([p_def], lr=1e-3, use_triton=False, use_main_grad=False)
    opt_def.zero_grad(set_to_none=True)
    assert p_def.main_grad.abs().sum().item() == float(p_def.numel())  # type: ignore[attr-defined]


def test_tc_mg_07_muon_and_dion_fail_closed_including_warmup_zero_lr() -> None:
    class _TwoDimModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = nn.Linear(128, 128, bias=False)

    m_muon = _TwoDimModel()
    opt_muon = MuonWithZipSRAux(
        m_muon,
        muon_lr=0.0,
        aux_lr=0.0,
        weight_decay=0.0,
        use_triton=False,
    )
    m_muon.block.weight.grad = None
    m_muon.block.weight.main_grad = torch.ones_like(m_muon.block.weight)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="p.main_grad"):
        opt_muon.step()

    m_dion = _TwoDimModel()
    opt_dion = ZipSRDionWithAux(
        m_dion,
        dion_lr=0.02,
        aux_lr=3e-4,
        weight_decay=0.0,
        use_triton=False,
        allow_narrow_width=True,
    )
    m_dion.block.weight.grad = None
    m_dion.block.weight.main_grad = torch.ones_like(m_dion.block.weight)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="p.main_grad"):
        opt_dion.step()


def test_tc_mg_08_te_v3_megatron_bridge_guards_remain_fail_closed() -> None:
    assert not (REPO_ROOT / "src" / "zipsr_adamw" / "extras").exists()
    assert is_te_module_fp8_bind_allowed(_FakeTEModule(is_fsdp2=False)) is True
    assert is_te_module_fp8_bind_allowed(_FakeTEModule(is_fsdp2=True)) is False

    aligned = torch.empty(64, dtype=torch.float32)
    validate_te_v3_main_grad_alignment(aligned)
    # Build a deterministically misaligned storage view for the negative control.
    buf = torch.empty(68, dtype=torch.uint8)
    offset = (16 - (buf.data_ptr() % 16)) % 16 + 1
    misaligned = buf[offset : offset + 32]
    with pytest.raises(ValueError, match="alignment"):
        validate_te_v3_main_grad_alignment(misaligned, align_bytes=16)


def test_g_te3_02_nonfinite_grad_guard_catches_nan_in_main_grad() -> None:
    torch.manual_seed(4)
    p = nn.Parameter(torch.randn(2, 128, dtype=torch.float32))
    before = p.detach().clone()
    opt = ZipSRAdamW([p], lr=1e-2, use_triton=False, use_main_grad=True)
    guard = NonFiniteGradGuard(zero_poisoned_grads=True)
    opt.register_plugin(guard)
    poison = torch.ones_like(p)
    poison[0, 0] = float("nan")
    p.grad = None
    p.main_grad = poison  # type: ignore[attr-defined]
    orig_ptr = p.main_grad.data_ptr()  # type: ignore[attr-defined]

    opt.step()
    assert guard.skipped_steps == 1
    assert torch.equal(p.detach(), before)
    assert p.main_grad is not None  # type: ignore[attr-defined]
    assert p.main_grad.data_ptr() == orig_ptr  # type: ignore[attr-defined]
    assert p.main_grad.abs().sum().item() == 0.0  # type: ignore[attr-defined]


def test_g_te3_03_controller_mutex_fail_closed() -> None:
    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(128, 4, bias=False)

    model = _Toy()
    opt_sib = ZipSRAdamW(model.parameters(), lr=1e-3, use_triton=False, use_main_grad=True)
    with pytest.raises(ValueError, match="step_in_backward=True"):
        ZipsrEmb32StepController(model, opt_sib, grad_accum=2, step_in_backward=True)

    opt_tr = ZipSRAdamW(model.parameters(), lr=1e-3, use_triton=False, use_main_grad=True)
    with pytest.raises(ValueError, match="use_transient_fp32_grad=True"):
        ZipsrEmb32StepController(model, opt_tr, grad_accum=2, use_transient_fp32_grad=True)
