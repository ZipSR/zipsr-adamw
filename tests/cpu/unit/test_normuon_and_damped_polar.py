# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU zero-mock regression tests for clamped Muon^2-F (`bi_pre`) and damped Polar Express."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_damped_polar import (
    MUON2F_MAX_GAIN_DEFAULT,
    MUON2F_REL_VAR_FLOOR_DEFAULT,
    MUON_DAMPED_DEFAULT_C_LAMBDA,
    apply_clamped_muon2f_pre_ortho,
    compute_bi_normuon_extra_bytes_per_param,
    damped_polar_express_2d,
    damped_polar_express_3d,
    validate_damped_polar_config,
    validate_normuon_mode_config,
)
from zipsr_adamw.integrations.muon_ortho import POLAR_EXPRESS_COEFFS
from zipsr_adamw.integrations.muon_ortho_tight import (
    damped_pe_loop_reuse_gram0,
    pe_loop_reuse_gram0,
    schatten4_prenorm_and_gram0_with_alpha,
)

SEED_BASE = 42


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.to(torch.float32), b.to(torch.float32)
    return float((af * bf).sum().item() / (float(af.norm().item()) * float(bf.norm().item())))


def test_clamped_muon2f_pre_ortho_bounds_dead_rows_and_aurora_mutex() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    r_sc = torch.exp(torch.linspace(0.0, math.log(30.0), 64)).unsqueeze(1)
    c_sc = torch.exp(torch.linspace(0.0, math.log(30.0), 128)).unsqueeze(0)
    m_aniso = torch.randn(64, 128, generator=gen, dtype=torch.float32) * r_sc * c_sc
    m_aniso[0, :] = 1e-6

    sv_before = torch.linalg.svdvals(m_aniso[1:, :])
    kappa_before = float(sv_before[0] / sv_before[-1])
    m_wh, vr, vc = apply_clamped_muon2f_pre_ortho(
        m_aniso, None, None, beta2=0.95, rel_floor=MUON2F_REL_VAR_FLOOR_DEFAULT, max_gain=MUON2F_MAX_GAIN_DEFAULT
    )
    sv_after = torch.linalg.svdvals(m_wh[1:, :])
    assert kappa_before / float(sv_after[0] / sv_after[-1]) >= 10.0
    dead_gain = float(m_wh[0, :].abs().max().item() / m_aniso[0, :].abs().max().item())
    assert dead_gain <= MUON2F_MAX_GAIN_DEFAULT * MUON2F_MAX_GAIN_DEFAULT + 1e-5

    m_wh2, vr2, vc2 = apply_clamped_muon2f_pre_ortho(m_aniso * 0.5, vr, vc, beta2=0.95, v_dtype=torch.bfloat16)
    assert bool(torch.isfinite(m_wh2).all().item())
    assert vr2.dtype == torch.bfloat16 and vc2.dtype == torch.bfloat16

    b_14b_mlp = compute_bi_normuon_extra_bytes_per_param(5120, 13824, v_dtype=torch.float32)
    b_14b_qo = compute_bi_normuon_extra_bytes_per_param(5120, 5120, v_dtype=torch.float32)
    assert 0.0010 <= b_14b_mlp <= 0.0012
    assert b_14b_qo == pytest.approx(4.0 * (5120 + 5120) / (5120 * 5120))
    assert compute_bi_normuon_extra_bytes_per_param(5120, 5120, v_dtype=torch.bfloat16) == pytest.approx(b_14b_qo * 0.5)

    for bad_kw in (
        dict(mode="bi_post"),
        dict(mode="invalid_mode"),
        dict(mode="bi_pre", rel_floor=0.0),
        dict(mode="bi_pre", rel_floor=0.005),
        dict(mode="bi_pre", max_gain=5.0),
        dict(mode="bi_pre", max_gain=True),
        dict(mode="bi_pre", ortho_precond="aurora_diag"),
    ):
        with pytest.raises(ValueError):
            validate_normuon_mode_config(**bad_kw)  # type: ignore[arg-type]

    torch.manual_seed(SEED_BASE)
    net = nn.Sequential(nn.Linear(64, 64, bias=False))
    # GUARD-R100-01: top-level default use_normuon stays False while configure_normuon_mode defaults to bi_pre.
    opt_def = MuonWithZipSRAux(net, ortho_method="polar_express", use_triton=False)
    assert opt_def.use_normuon is False and opt_def._r12.normuon_mode == "none"

    opt_aur = MuonWithZipSRAux(net, ortho_method="polar_express", ortho_precond="aurora_diag", use_triton=False)
    with pytest.raises(ValueError, match="mutually exclusive"):
        opt_aur.configure_normuon_mode()

    opt_pre = MuonWithZipSRAux(net, ortho_method="polar_express", use_triton=False)
    assert not hasattr(opt_pre, "configure_damped_4bit")
    with pytest.raises(ValueError, match="beta2"):
        opt_pre.configure_normuon_mode("bi_pre", beta2=1.0)
    with pytest.raises(ValueError, match="dtype"):
        opt_pre.configure_normuon_mode("bi_pre", dtype="float16")
    opt_pre.configure_normuon_mode(beta2=0.9, dtype="bfloat16")
    for _ in range(2):
        for p in net.parameters():
            p.grad = torch.randn_like(p) * 0.05
        opt_pre.step()
    p0 = next(iter(net.parameters()))
    assert "muon2f_v_row" in opt_pre.muon_state[p0] and "muon2f_v_col" in opt_pre.muon_state[p0]
    sd = opt_pre.state_dict()
    assert sd["zipsr_muon_meta"]["normuon_mode"] == "bi_pre"
    opt_pre.load_state_dict(sd)
    with pytest.raises(ValueError, match="zipsr_muon_meta mismatch"):
        opt_def.load_state_dict(sd)
    opt_pre.configure_normuon_mode("none")
    assert opt_pre.use_normuon is False


def test_damped_polar_express_scale_invariance_signal_gain_and_bf16_gram_rejection() -> None:
    assert MUON_DAMPED_DEFAULT_C_LAMBDA == 1.5
    gen = torch.Generator().manual_seed(SEED_BASE)
    for shape in ((64, 128), (128, 64)):
        mat = torch.randn(shape, generator=gen, dtype=torch.float32)
        sig0 = 0.05
        for solver in ("xaug_bf16", "gram_fp32"):
            ref = damped_polar_express_2d(mat, raw_lambda=sig0, c_lambda=1.5, work_dtype=torch.bfloat16, solver=solver)
            for exp in (-16, -8, 8, 16):
                sc = float(2.0**exp)
                out = damped_polar_express_2d(mat * sc, raw_lambda=sig0 * sc, c_lambda=1.5, work_dtype=torch.bfloat16, solver=solver)
                rel_drift = float((out - ref).norm().item() / float(ref.norm().item()))
                assert rel_drift == 0.0, f"shape={shape} solver={solver} exp={exp} drift={rel_drift}"

    u, _, vt = torch.linalg.svd(torch.randn(128, 256, generator=gen), full_matrices=False)
    sv = torch.linspace(1.0, 128.0, 128) ** (-1.5)
    m_pl = (u * sv) @ vt
    sig = 0.05
    k_sig = int((sv > sig).sum().item())
    q_sig = u[:, :k_sig] @ vt[:k_sig, :]
    lam_phys = 1.5 * sig
    q_tikh = (u * (sv / torch.sqrt(sv * sv + lam_phys * lam_phys))) @ vt

    o_undamp = damped_polar_express_2d(m_pl, raw_lambda=0.0, c_lambda=0.0, work_dtype=torch.bfloat16, solver="xaug_bf16")
    o_xaug = damped_polar_express_2d(m_pl, raw_lambda=sig, c_lambda=1.5, work_dtype=torch.bfloat16, solver="xaug_bf16")
    o_g32 = damped_polar_express_2d(m_pl, raw_lambda=sig, c_lambda=1.5, work_dtype=torch.bfloat16, solver="gram_fp32")
    assert _cosine_sim(o_xaug, q_sig) > _cosine_sim(o_undamp, q_sig) + 0.15
    assert _cosine_sim(o_g32, q_sig) > _cosine_sim(o_undamp, q_sig) + 0.15
    assert _cosine_sim(o_xaug, q_tikh) > 0.99
    assert _cosine_sim(o_g32, q_tikh) > 0.99
    assert _cosine_sim(o_xaug, o_g32) > 0.99

    zero_b = torch.zeros(2, 16, 32, dtype=torch.float32)
    x0_z, g0_z, a_z = schatten4_prenorm_and_gram0_with_alpha(zero_b, torch.bfloat16, is_pe=True)
    assert float(x0_z.abs().max().item()) == 0.0 and float(a_z.abs().max().item()) == 0.0 and g0_z.shape == (2, 16, 16)
    rand_b = torch.randn(2, 16, 32, generator=gen, dtype=torch.float32)
    out_dt = damped_polar_express_3d(rand_b, damping_tilde=torch.tensor([0.05, 0.1]), solver="gram_fp32")
    assert bool(torch.isfinite(out_dt).all().item())
    assert bool(torch.isfinite(damped_polar_express_3d(rand_b, solver="xaug_bf16")).all().item())

    for bad_kw in (
        dict(damped_solver="gram_bf16"),
        dict(c_lambda=-0.5),
        dict(ortho_method="ns5"),
    ):
        with pytest.raises(ValueError):
            validate_damped_polar_config(**bad_kw)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="damped_solver"):
        damped_polar_express_2d(m_pl, raw_lambda=sig, c_lambda=1.5, solver="gram_bf16")
    with pytest.raises(ValueError, match="3D non-float16"):
        damped_polar_express_3d(rand_b.to(torch.float16))
    with pytest.raises(ValueError, match="2D"):
        damped_polar_express_2d(rand_b)
    with pytest.raises(ValueError, match="batch length"):
        damped_polar_express_3d(rand_b, raw_lambda=torch.tensor([0.1, 0.2, 0.3]))


def _naive_xaug_reference(
    x0: torch.Tensor,
    lam_tilde: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
) -> torch.Tensor:
    b_sz, s_dim = int(x0.shape[0]), int(x0.shape[1])
    inv_z = torch.rsqrt(1.0 + lam_tilde.square())
    eye = torch.eye(s_dim, dtype=torch.float32, device=x0.device).unsqueeze(0).expand(b_sz, s_dim, s_dim)
    x_aug = torch.cat((x0.to(torch.float32) * inv_z, eye * (lam_tilde * inv_z)), dim=2).to(dtype=w_dt)
    for ak, bk, ck in coeffs:
        g_k = torch.bmm(x_aug, x_aug.transpose(1, 2)).to(torch.float32)
        b_m = (bk * g_k + ck * torch.bmm(g_k, g_k)).to(dtype=w_dt)
        x_aug = torch.baddbmm(x_aug, b_m, x_aug, beta=ak, alpha=1.0)
    return x_aug[:, :, : int(x0.shape[2])]


def test_damped_pe_loop_reuse_gram0_parity_and_fast_paths() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    coeffs = POLAR_EXPRESS_COEFFS["paper_v5_1p01_unbuffered_last"]
    x_in = torch.randn(2, 32, 64, generator=gen, dtype=torch.float32)
    lam = torch.tensor([[[0.05]], [[0.12]]], dtype=torch.float32)

    for w_dt in (torch.float32, torch.bfloat16):
        buf_x = torch.empty_like(x_in, dtype=w_dt)
        buf_g = torch.empty((2, 32, 32), dtype=w_dt)
        x0, g0, _ = schatten4_prenorm_and_gram0_with_alpha(x_in.to(dtype=w_dt), w_dt, is_pe=True, buf_x=buf_x, buf_g=buf_g)
        ref = _naive_xaug_reference(x0, lam, coeffs, w_dt)
        out = damped_pe_loop_reuse_gram0(x0, g0.clone(), lam, coeffs, w_dt, buf_g=torch.empty_like(buf_g))
        rel_err = float((out.float() - ref.float()).norm().item() / float(ref.float().norm().item()))
        out_nog = damped_pe_loop_reuse_gram0(x0, None, lam, coeffs, w_dt)
        if w_dt == torch.float32:
            assert rel_err < 1e-5
            assert float((out_nog.float() - out.float()).norm().item() / float(out.float().norm().item())) < 1e-5
        else:
            ref_k1 = _naive_xaug_reference(x0, lam, coeffs[:1], w_dt)
            out_k1 = damped_pe_loop_reuse_gram0(x0, g0.clone(), lam, coeffs[:1], w_dt, buf_g=torch.empty_like(buf_g))
            assert float((out_k1.float() - ref_k1.float()).norm().item() / float(ref_k1.float().norm().item())) < 5e-3
            assert (1.0 - _cosine_sim(out, ref)) < 5e-3
            assert float((out.float() - ref.float()).abs().mean().item()) < 5e-3
            assert rel_err < 0.06
            assert (1.0 - _cosine_sim(out_nog, out)) < 5e-3

    x0_b, g0_b, _ = schatten4_prenorm_and_gram0_with_alpha(x_in, torch.float32, is_pe=True)
    for k in (1, 2):
        out_k = damped_pe_loop_reuse_gram0(x0_b, g0_b.clone(), lam, coeffs[:k], torch.float32)
        ref_k = _naive_xaug_reference(x0_b, lam, coeffs[:k], torch.float32)
        assert float((out_k - ref_k).norm().item() / float(ref_k.norm().item())) < 1e-5
    lam_zero = torch.zeros((2, 1, 1), dtype=torch.float32)
    out_l0 = damped_pe_loop_reuse_gram0(x0_b, g0_b.clone(), lam_zero, coeffs, torch.float32)
    ref_l0 = pe_loop_reuse_gram0(x0_b, g0_b.clone(), coeffs, torch.float32)
    assert float((out_l0 - ref_l0).norm().item() / float(ref_l0.norm().item())) < 1e-5

    x_bf = x_in.to(torch.bfloat16)
    out_fast = damped_polar_express_3d(x_bf, work_dtype=torch.bfloat16, solver="xaug_bf16")
    buf_x2, buf_g2 = torch.empty_like(x_bf), torch.empty((2, 32, 32), dtype=torch.bfloat16)
    x0_f, g0_f, _ = schatten4_prenorm_and_gram0_with_alpha(x_bf, torch.bfloat16, is_pe=True, buf_x=buf_x2, buf_g=buf_g2)
    assert bool(torch.equal(out_fast, pe_loop_reuse_gram0(x0_f, g0_f, coeffs, torch.bfloat16, buf_g=buf_g2).contiguous()))
