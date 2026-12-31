# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Offline FP64 finite-diff & contract tests for MXFP4 TetraBack (`TBACK-ANCHOR-01..04`)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.mxfp4_tetraback import (
    TetraBackConfig,
    _e2m1_round_even_mag,
    _pow2_ceil_ue8m0,
    attach_tetraback_activation_hooks,
    mxfp4_tetraback_quantize,
)


def _surrogate_loss(
    x: torch.Tensor, g_out: torch.Tensor, q0: torch.Tensor, u0: torch.Tensor,
) -> torch.Tensor:
    xg = x.reshape(-1, 32)
    s_tilde = xg.abs().amax(dim=-1, keepdim=True) / 4.5
    # Continuous MidSTE proxy: y = S_tilde(M_g) * (q0 + (x / S_tilde(M_g) - u0)) = x + S_tilde * (q0 - u0).
    y = s_tilde * (q0 + (xg / s_tilde - u0))
    return (g_out.reshape(-1, 32) * y).sum()


def test_tetraback_fp64_central_finite_diff_exact_anchor() -> None:
    torch.manual_seed(42)
    cfg = TetraBackConfig(enabled=True, tie_mode="first")
    # Build 4 groups placed exactly at midpoint M_g = 4.5 * S_g (so S_tilde(M_g) == S_g).
    x = (torch.randn(4, 32, dtype=torch.float64) * 1.2)
    s_fixed = torch.tensor([[0.5], [1.0], [2.0], [4.0]], dtype=torch.float64)
    for r in range(4):
        x[r] = torch.clamp(x[r], -3.0 * s_fixed[r, 0].item(), 3.0 * s_fixed[r, 0].item())
        x[r, (r * 7 + 3) % 32] = (1.0 if r % 2 == 0 else -1.0) * 4.5 * s_fixed[r, 0].item()
    g_out = torch.randn(4, 32, dtype=torch.float64)

    x_leaf = x.clone().requires_grad_(True)
    y = mxfp4_tetraback_quantize(x_leaf, cfg)
    y.backward(g_out)
    assert x_leaf.grad is not None
    grad_an = x_leaf.grad.detach()

    # Check forward UE8M0 scale matches s_fixed exactly and E2M1 codes are round-even.
    s_g, s_pos, active = _pow2_ceil_ue8m0(x.abs().amax(dim=-1, keepdim=True), cfg.eps_zero)
    assert torch.all(active) and torch.equal(s_g, s_fixed)
    q0 = torch.sign(x) * _e2m1_round_even_mag(x.abs() / s_pos)
    x_hat = q0 * s_pos
    assert torch.equal(y.detach(), x_hat)

    # Central finite difference against continuous MidSTE proxy S_tilde(M_g) = M_g / 4.5.
    u0 = x / s_pos
    eps = 1e-6
    grad_fd = torch.empty_like(x)
    for r in range(4):
        for c in range(32):
            xp = x.clone()
            xm = x.clone()
            xp[r, c] += eps
            xm[r, c] -= eps
            grad_fd[r, c] = (_surrogate_loss(xp, g_out, q0, u0) - _surrogate_loss(xm, g_out, q0, u0)) / (2.0 * eps)

    max_abs = float((grad_an - grad_fd).abs().max().item())
    rel = float(((grad_an - grad_fd).abs() / grad_fd.abs().clamp_min(1e-6)).max().item())
    assert max_abs < 1e-7
    assert rel < 1e-3

    # Verify sparse correction lands strictly on j* with exact sign(X[j*]) * dot_g / (4.5 * S_g).
    diff = grad_an - g_out
    for r in range(4):
        j_star = int(x[r].abs().argmax().item())
        for c in range(32):
            if c != j_star:
                assert float(diff[r, c].item()) == 0.0
        dot_g = float((g_out[r] * (x_hat[r] - x[r])).sum().item())
        expected_c = float(torch.sign(x[r, j_star]).item()) * dot_g / (4.5 * float(s_g[r, 0].item()))
        assert abs(float(diff[r, j_star].item()) - expected_c) < 1e-12


def test_tetraback_zero_group_ties_and_disabled_passthrough() -> None:
    torch.manual_seed(42)
    # 1. Zero group M_g == 0 produces zero NaN/Inf and exact g_out passthrough.
    x_zero = torch.zeros(2, 32, dtype=torch.float32, requires_grad=True)
    g_zero = torch.randn(2, 32, dtype=torch.float32)
    cfg_first = TetraBackConfig(enabled=True, tie_mode="first")
    y_zero = mxfp4_tetraback_quantize(x_zero, cfg_first)
    assert torch.equal(y_zero.detach(), torch.zeros_like(x_zero))
    y_zero.backward(g_zero)
    assert x_zero.grad is not None and torch.isfinite(x_zero.grad).all()
    assert torch.equal(x_zero.grad, g_zero)

    # 2. Sub-eps_zero group also masks correction cleanly.
    x_tiny = torch.full((1, 32), 1e-15, dtype=torch.float32, requires_grad=True)
    g_tiny = torch.randn(1, 32, dtype=torch.float32)
    mxfp4_tetraback_quantize(x_tiny, cfg_first).backward(g_tiny)
    assert x_tiny.grad is not None and torch.equal(x_tiny.grad, g_tiny)

    # 3. Dual-max tie (|X_0| == |X_5| == M_g) under "first" vs "split".
    base = torch.randn(1, 32, dtype=torch.float64) * 0.5
    base[0, 0] = 4.5
    base[0, 5] = -4.5
    g_tie = torch.randn(1, 32, dtype=torch.float64)
    x_f = base.clone().requires_grad_(True)
    mxfp4_tetraback_quantize(x_f, TetraBackConfig(enabled=True, tie_mode="first")).backward(g_tie)
    x_s = base.clone().requires_grad_(True)
    mxfp4_tetraback_quantize(x_s, TetraBackConfig(enabled=True, tie_mode="split")).backward(g_tie)
    assert x_f.grad is not None and x_s.grad is not None
    df = x_f.grad - g_tie
    ds = x_s.grad - g_tie
    assert float(df[0, 0].item()) != 0.0 and float(df[0, 5].item()) == 0.0
    assert abs(float(ds[0, 0].item()) - 0.5 * float(df[0, 0].item())) < 1e-12
    assert abs(float(ds[0, 5].item()) + 0.5 * float(df[0, 0].item())) < 1e-12
    for c in range(32):
        if c not in (0, 5):
            assert float(df[0, c].item()) == 0.0 and float(ds[0, c].item()) == 0.0

    # 4. enabled=False is 0-bit identity passthrough (same tensor object).
    x_off = torch.randn(2, 33, dtype=torch.bfloat16)
    cfg_off = TetraBackConfig(enabled=False)
    assert mxfp4_tetraback_quantize(x_off, cfg_off) is x_off


def test_tetraback_validation_zero_state_and_hooks_contract() -> None:
    # C % 32 != 0 fails closed.
    with pytest.raises(ValueError, match="divisible by 32"):
        mxfp4_tetraback_quantize(torch.randn(2, 30), TetraBackConfig(enabled=True))
    with pytest.raises(ValueError, match="group_size==32"):
        TetraBackConfig(enabled=True, group_size=16)
    with pytest.raises(ValueError, match="tie_mode"):
        TetraBackConfig(enabled=True, tie_mode="last")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="surrogate_divisor"):
        TetraBackConfig(enabled=True, surrogate_divisor=0.0)
    with pytest.raises(TypeError, match="bool"):
        TetraBackConfig(enabled=1)  # type: ignore[arg-type]

    # Hooks: 0 B persistent state, zero `_zipsr_*` attribute writes, clean removal.
    model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.GELU(), nn.Linear(64, 32, bias=False))
    before_state = set(model.state_dict().keys())
    before_attrs = {k for m in model.modules() for k in m.__dict__ if k.startswith("_zipsr_")}
    assert attach_tetraback_activation_hooks(model, TetraBackConfig(enabled=False)) == []

    handles = attach_tetraback_activation_hooks(model, TetraBackConfig(enabled=True))
    assert len(handles) == 2
    x = torch.randn(4, 64, requires_grad=True)
    loss = model(x).pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert set(model.state_dict().keys()) == before_state
    assert {k for m in model.modules() for k in m.__dict__ if k.startswith("_zipsr_")} == before_attrs
    for h in handles:
        h.remove()
    # After removal, output is exact FP32 nn.Sequential reference.
    ref_x = x.detach().clone()
    out_removed = model(ref_x)
    out_manual = model[2](model[1](model[0](ref_x)))
    assert torch.equal(out_removed, out_manual)


def test_tetraback_e2m1_round_even_and_ue8m0_no_ff() -> None:
    # Check exact tie-to-even boundaries for E2M1 positive magnitudes.
    u = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 9.0], dtype=torch.float32)
    exp = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0], dtype=torch.float32)
    assert torch.equal(_e2m1_round_even_mag(u), exp)
    # Huge finite input clamps UE8M0 safely below 0xFF (max exp=127 -> byte 254).
    s_g, _sp, active = _pow2_ceil_ue8m0(torch.tensor([[1e40]], dtype=torch.float64), 1e-12)
    assert bool(active.item()) and torch.isfinite(s_g).all() and float(s_g.item()) == 2.0 ** 127
    s_f32, _sp32, act32 = _pow2_ceil_ue8m0(torch.tensor([[1e38]], dtype=torch.float32), 1e-12)
    assert bool(act32.item()) and torch.isfinite(s_f32).all() and float(s_f32.item()) == 2.0 ** 124


@pytest.mark.parametrize("tie_mode", ["first", "split"])
def test_tetraback_nan_and_inf_passthrough_and_grad_isolation(tie_mode: str) -> None:
    torch.manual_seed(42)
    cfg = TetraBackConfig(enabled=True, tie_mode=tie_mode)  # type: ignore[arg-type]
    base = torch.randn(4, 32, dtype=torch.float32)
    fin_ref_x = base[0:1].clone().requires_grad_(True)
    fin_ref_y = mxfp4_tetraback_quantize(fin_ref_x, cfg)

    x_data = base.clone()
    x_data[1, 3] = float("nan")
    x_data[2, 5] = float("inf")
    x_data[3, 7] = float("-inf")
    g_out = torch.randn(4, 32, dtype=torch.float32)

    fin_ref_y.backward(g_out[0:1])
    x_leaf = x_data.clone().requires_grad_(True)
    y = mxfp4_tetraback_quantize(x_leaf, cfg)

    # Finite group matches standalone execution bit-for-bit.
    assert torch.equal(y[0:1].detach(), fin_ref_y.detach())
    # Non-finite groups pass through raw values without turning NaN->0.0 or +/-Inf->+/-6.0.
    assert torch.isnan(y[1, 3]) and torch.equal(y[1, :3], x_data[1, :3]) and torch.equal(y[1, 4:], x_data[1, 4:])
    assert float(y[2, 5].item()) == float("inf") and torch.equal(y[2, :5], x_data[2, :5])
    assert float(y[3, 7].item()) == float("-inf") and torch.equal(y[3, :7], x_data[3, :7])

    y.backward(g_out)
    assert x_leaf.grad is not None and fin_ref_x.grad is not None
    assert torch.equal(x_leaf.grad[0:1], fin_ref_x.grad)
    assert torch.isfinite(x_leaf.grad[1:]).all()
    assert torch.equal(x_leaf.grad[1:], g_out[1:])
