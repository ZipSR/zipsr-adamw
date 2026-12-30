# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for `OPT-2` ASM critical `theta-WD` clamp and `OPT-3a` Schatten-4 Polar Express."""
from __future__ import annotations

import math
import warnings

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_asm import (
    build_asm_meta,
    resolve_asm_eff_lr_scalar,
    step_lazy_moe3d_asm_expert,
    validate_asm_config,
    validate_asm_meta,
)
from zipsr_adamw.integrations.muon_ortho import batched_polar_express_3d
from zipsr_adamw.integrations.muon_ortho_tight import (
    POLAR_EXPRESS_COEFFS_BY_STEPS,
    pe_loop_tight_gram0,
    schatten4_prenorm_and_gram0,
)
from zipsr_adamw.core.moe_lazy_decay import LazyDecaySchedule


class _TinyAsmNet(nn.Module):
    def __init__(self, d: int = 32, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, d, dtype=dtype) * 0.2)


def test_opt2_clamp_config_guards_and_legacy_meta_compat() -> None:
    for bad_kw in (
        {"asm_critical_clamp": 1},
        {"asm_critical_safety": True},
        {"asm_critical_safety": 0.0},
        {"asm_critical_safety": 1.0},
        {"asm_critical_safety": float("nan")},
        {"asm_zero_wd_policy": "silent"},
    ):
        with pytest.raises(ValueError):
            validate_asm_config(mode="asm_const", theta_peak=0.01, lr_peak=0.02, **bad_kw)

    cfg = validate_asm_config(mode="asm_const", theta_peak=0.04, lr_peak=0.02, asm_critical_clamp=True, asm_critical_safety=0.85)
    assert cfg is not None
    # Legacy checkpoint meta lacking the two new keys MUST pass validation (WBF-PERF-03c).
    legacy_meta = {
        "muon_adjust_lr_mode": "asm_const",
        "asm_theta_peak": 0.04,
        "asm_decay_power": 0.0,
        "asm_t_pivot": 1,
        "asm_lr_peak": 0.02,
    }
    validate_asm_meta(cfg, legacy_meta)
    full_meta = build_asm_meta(cfg)
    assert full_meta["asm_critical_clamp"] is True and full_meta["asm_critical_safety"] == 0.85
    bad_meta = dict(full_meta, asm_critical_safety=0.90)
    with pytest.raises(ValueError, match="asm_critical_safety"):
        validate_asm_meta(cfg, bad_meta)


def test_opt2_supercritical_m4_stabilized_and_zero_wd_policy() -> None:
    torch.manual_seed(13)
    # m = theta^2 / (2 * wd * lr) = 0.04^2 / (2 * 0.01 * 0.02) = 4.0 > 1.0!
    cfg_on = validate_asm_config(mode="asm_const", theta_peak=0.04, lr_peak=0.02, asm_critical_clamp=True, asm_critical_safety=0.85)
    cfg_off = validate_asm_config(mode="asm_const", theta_peak=0.04, lr_peak=0.02, asm_critical_clamp=False)
    assert cfg_on is not None and cfg_off is not None
    eff_on = resolve_asm_eff_lr_scalar(cfg_on, 0.02, 1, 32, 32, 1.0, 1.0, wd=0.01)
    eff_off = resolve_asm_eff_lr_scalar(cfg_off, 0.02, 1, 32, 32, 1.0, 1.0, wd=0.01)
    assert math.isclose(eff_on, 0.85 * math.sqrt(2.0 * 0.01 * 0.02), rel_tol=1e-6)
    assert math.isclose(eff_off, 0.04, rel_tol=1e-6)

    # Healthy config untouched: 0.85 * sqrt(2*0.1*0.02) = 0.0538 > 0.01.
    cfg_h = validate_asm_config(mode="asm_const", theta_peak=0.01, lr_peak=0.02, asm_critical_clamp=True, asm_critical_safety=0.85)
    assert cfg_h is not None
    assert math.isclose(resolve_asm_eff_lr_scalar(cfg_h, 0.02, 1, 32, 32, 1.0, 1.0, wd=0.1), 0.01, rel_tol=1e-7)

    # Multi-step supercritical training converges stably under clamp=True.
    net = _TinyAsmNet(32, dtype=torch.float32)
    opt = MuonWithZipSRAux(net, muon_lr=0.02, weight_decay=0.01, muon_weight_mode="fp32", promote_dtypes=False, use_triton=False)
    opt.configure_asm("asm_const", theta_peak=0.04, lr_peak=0.02, asm_critical_clamp=True, asm_critical_safety=0.85)
    for _ in range(10):
        net.w.grad = torch.randn_like(net.w) * 0.1
        opt.step()
        assert bool(torch.isfinite(net.w).all().item())
    assert float(net.w.norm().item()) < 50.0

    # Lazy 3D MoE expert step passes wd through clamp.
    p_e = torch.randn(32, 32) * 0.2
    o_e = torch.randn(32, 32) * 0.2
    sched = LazyDecaySchedule()
    sched.advance(0.02, 0.01)
    entry = {"w_sq_sum": torch.zeros(1), "w_sq_valid": [False], "schedule": sched}
    step_lazy_moe3d_asm_expert(p_e, o_e, entry, 0, 1.0, {"asm_cfg": cfg_on, "lr": 0.02, "wd": 0.01})
    assert bool(torch.isfinite(p_e).all().item())

    # wd == 0.0: warn_passthrough emits at most once per configure(); fail_closed raises.
    net_w = _TinyAsmNet(16, dtype=torch.float32)
    opt_w = MuonWithZipSRAux(net_w, muon_lr=0.02, weight_decay=0.0, muon_weight_mode="fp32", promote_dtypes=False, use_triton=False)
    opt_w.configure_asm("asm_const", theta_peak=0.02, lr_peak=0.02, asm_zero_wd_policy="warn_passthrough")
    with warnings.catch_warnings(record=True) as recs:
        warnings.simplefilter("always")
        for _ in range(3):
            net_w.w.grad = torch.randn_like(net_w.w) * 0.1
            opt_w.step()
    assert sum(1 for r in recs if "wd == 0.0" in str(r.message)) == 1

    opt_f = MuonWithZipSRAux(net_w, muon_lr=0.02, weight_decay=0.0, muon_weight_mode="fp32", promote_dtypes=False, use_triton=False)
    opt_f.configure_asm("asm_const", theta_peak=0.02, lr_peak=0.02, asm_zero_wd_policy="fail_closed")
    net_w.w.grad = torch.randn_like(net_w.w) * 0.1
    with pytest.raises(ValueError, match="wd == 0.0"):
        opt_f.step()


def test_opt3a_schatten4_no_overflow_exact_3k_bmm_and_no_slice() -> None:
    torch.manual_seed(29)
    # 1. Extreme 1e20 input must NOT overflow (0-GEMM pre-scale prevents 1e40 > 3.4e38).
    huge = torch.randn(2, 64, 64, dtype=torch.float32) * 1e20
    u_huge = batched_polar_express_3d(huge, variant="smooth_knee_8bit_1p02", steps=4, work_dtype=torch.float32)
    assert bool(torch.isfinite(u_huge).all().item())

    # 2. Forbid slicing 5-step tables (WBF-PERF-04b).
    with pytest.raises(ValueError, match="slicing 5-step"):
        batched_polar_express_3d(torch.randn(1, 32, 32), variant="smooth_knee_8bit_1p02", steps=3, work_dtype=torch.float32)
    with pytest.raises(ValueError, match="slicing 5-step"):
        batched_polar_express_3d(torch.randn(1, 32, 32), variant="nanochat_prebaked_1p02", steps=4, work_dtype=torch.float32)

    # 3. Exact 3k torch.bmm count for k=4 and k=5.
    orig_bmm = torch.bmm
    count = 0

    def _counting_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        nonlocal count
        count += 1
        return orig_bmm(a, b)

    x32 = torch.randn(1, 512, 256, dtype=torch.float32)
    torch.bmm = _counting_bmm  # type: ignore[assignment]
    try:
        x0, gram0 = schatten4_prenorm_and_gram0(x32, torch.float32, is_pe=True)
        out4 = pe_loop_tight_gram0(x0, gram0, POLAR_EXPRESS_COEFFS_BY_STEPS[("smooth_knee_8bit_1p02", 4)], torch.float32)
    finally:
        torch.bmm = orig_bmm  # type: ignore[assignment]
    assert count == 12, f"Expected strictly 3*4=12 bmm calls, got {count}"
    sv = torch.linalg.svdvals(out4[0])
    err = float((sv.square() - 1.0).abs().max().item())
    assert err <= 0.25, f"Spectral error {err:.4f} > 0.25"

    # 4. FP16 remains strictly forbidden.
    with pytest.raises(ValueError, match="float16"):
        batched_polar_express_3d(torch.randn(1, 16, 16, dtype=torch.float16), variant="smooth_knee_8bit_1p02", steps=4)
