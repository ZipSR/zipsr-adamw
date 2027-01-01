# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU zero-mock regression tests for Bi-NorMuon, clamped Muon^2-F, and 4-bit damped Polar Express."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_asm import (
    reduce_packed_bi_normuon_col_means,
    reduce_packed_norm_sq_scalars,
)
from zipsr_adamw.integrations.muon_damped_4bit import (
    MUON2F_MAX_GAIN_DEFAULT,
    MUON2F_REL_VAR_FLOOR_DEFAULT,
    MUON_4BIT_BLOCK_SIZE,
    MUON_DAMPED_DEFAULT_C_LAMBDA,
    apply_clamped_muon2f_pre_ortho,
    compute_bi_normuon_col_allreduce_bytes,
    compute_bi_normuon_extra_bytes_per_param,
    compute_muon_4bit_bytes_per_param,
    damped_polar_express_2d,
    damped_polar_express_3d,
    dequantize_muon_4bit_block128,
    estimate_mp_noise_radius_from_scales,
    muon_4bit_momentum_prepare,
    quantize_muon_4bit_block128,
    validate_damped_4bit_config,
    validate_normuon_mode_config,
)
from zipsr_adamw.integrations.muon_ortho import POLAR_EXPRESS_COEFFS, apply_bi_normuon_post_ortho_local
from zipsr_adamw.integrations.muon_ortho_tight import (
    damped_pe_loop_reuse_gram0,
    pe_loop_reuse_gram0,
    schatten4_prenorm_and_gram0_with_alpha,
)

SEED_BASE = 42


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.to(torch.float32), b.to(torch.float32)
    return float((af * bf).sum().item() / (float(af.norm().item()) * float(bf.norm().item())))


def test_bi_normuon_preserves_frobenius_norm_asm_and_comm_accounting() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    o_f32 = torch.randn(64, 128, generator=gen, dtype=torch.float32)
    o_f32[0, :] = 0.0
    o_f32[:, 0] = 0.0

    vr: torch.Tensor | None = None
    vc: torch.Tensor | None = None
    for _ in range(3):
        o_bi, vr, vc = apply_bi_normuon_post_ortho_local(o_f32, vr, vc, beta2=0.95, rel_floor=0.01)
        assert bool(torch.isfinite(o_bi).all().item())
        rel_norm_err = abs(float(o_bi.norm().item()) - float(o_f32.norm().item())) / float(o_f32.norm().item())
        assert rel_norm_err < 1e-5

    o_bf16 = o_f32.to(torch.bfloat16)
    o_bi_bf, vr_bf, vc_bf = apply_bi_normuon_post_ortho_local(
        o_bf16, None, None, beta2=0.95, v_dtype=torch.bfloat16
    )
    assert o_bi_bf.dtype == torch.bfloat16 and vr_bf.dtype == torch.bfloat16 and vc_bf.dtype == torch.bfloat16
    assert abs(float(o_bi_bf.float().norm().item()) - float(o_bf16.float().norm().item())) / float(o_bf16.float().norm().item()) < 5e-3

    # Exact persistent byte overhead for 7B/14B shapes (+0.0013..+0.0016 B/2D-p FP32; half in BF16).
    b_14b_mlp = compute_bi_normuon_extra_bytes_per_param(5120, 13824, v_dtype=torch.float32)
    b_14b_qo = compute_bi_normuon_extra_bytes_per_param(5120, 5120, v_dtype=torch.float32)
    assert 0.0010 <= b_14b_mlp <= 0.0012
    assert b_14b_qo == pytest.approx(4.0 * (5120 + 5120) / (5120 * 5120))
    assert compute_bi_normuon_extra_bytes_per_param(5120, 5120, v_dtype=torch.bfloat16) == pytest.approx(b_14b_qo * 0.5)

    shapes = [(5120, 5120), (5120, 13824)]
    assert compute_bi_normuon_col_allreduce_bytes(shapes) == 4 * (5120 + 13824)
    assert reduce_packed_bi_normuon_col_means([], []) == []
    e0, e1 = reduce_packed_norm_sq_scalars([], [], [])
    assert e0.numel() == 0 and e1.numel() == 0

    # End-to-end MuonWithZipSRAux + Bi-NorMuon + ASM stability preservation.
    torch.manual_seed(SEED_BASE)
    net = nn.Sequential(nn.Linear(64, 128, bias=False), nn.Linear(128, 64, bias=False))
    opt = MuonWithZipSRAux(
        net,
        muon_lr=0.02,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        ortho_method="polar_express",
        use_triton=False,
    )
    opt.configure_normuon_mode("bi_post", beta2=0.95, dtype="float32")
    opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
    for _ in range(3):
        for p in net.parameters():
            p.grad = torch.randn_like(p) * 0.05
        opt.step()
    for p in net.parameters():
        assert bool(torch.isfinite(p).all().item())
        st = opt.muon_state[p]
        assert "normuon_v" in st and "normuon_v_col" in st
        assert tuple(st["normuon_v"].shape) == (p.shape[0], 1)
        assert tuple(st["normuon_v_col"].shape) == (1, p.shape[1])


def test_clamped_muon2f_pre_ortho_bounds_dead_rows_and_aurora_mutex() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    r_sc = torch.exp(torch.linspace(0.0, math.log(30.0), 64)).unsqueeze(1)
    c_sc = torch.exp(torch.linspace(0.0, math.log(30.0), 128)).unsqueeze(0)
    m_aniso = torch.randn(64, 128, generator=gen, dtype=torch.float32) * r_sc * c_sc
    m_aniso[0, :] = 1e-6  # Near-dead row guarded by rel_floor=0.01 * mean(v) and max_gain=4.0.

    sv_before = torch.linalg.svdvals(m_aniso[1:, :])
    kappa_before = float(sv_before[0] / sv_before[-1])
    m_wh, vr, vc = apply_clamped_muon2f_pre_ortho(
        m_aniso, None, None, beta2=0.95, rel_floor=MUON2F_REL_VAR_FLOOR_DEFAULT, max_gain=MUON2F_MAX_GAIN_DEFAULT
    )
    sv_after = torch.linalg.svdvals(m_wh[1:, :])
    kappa_after = float(sv_after[0] / sv_after[-1])
    assert kappa_before / kappa_after >= 10.0
    dead_gain = float(m_wh[0, :].abs().max().item() / m_aniso[0, :].abs().max().item())
    assert dead_gain <= MUON2F_MAX_GAIN_DEFAULT * MUON2F_MAX_GAIN_DEFAULT + 1e-5

    # Multi-step EMA update remains finite.
    m_wh2, vr2, vc2 = apply_clamped_muon2f_pre_ortho(m_aniso * 0.5, vr, vc, beta2=0.95, v_dtype=torch.bfloat16)
    assert bool(torch.isfinite(m_wh2).all().item())
    assert vr2.dtype == torch.bfloat16 and vc2.dtype == torch.bfloat16

    # Fail-closed validation on invalid modes, floors, gain bounds, and aurora_diag mutual exclusion.
    with pytest.raises(ValueError, match="normuon_mode"):
        validate_normuon_mode_config("invalid_mode")
    with pytest.raises(ValueError, match="rel_floor"):
        validate_normuon_mode_config("bi_pre", rel_floor=0.0)
    with pytest.raises(ValueError, match="rel_floor"):
        validate_normuon_mode_config("bi_pre", rel_floor=0.005)
    with pytest.raises(ValueError, match="max_gain"):
        validate_normuon_mode_config("bi_pre", max_gain=5.0)
    with pytest.raises(ValueError, match="finite float"):
        validate_normuon_mode_config("bi_pre", max_gain=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_normuon_mode_config("bi_pre", ortho_precond="aurora_diag")

    torch.manual_seed(SEED_BASE)
    net = nn.Sequential(nn.Linear(64, 64, bias=False))
    opt_aur = MuonWithZipSRAux(
        net, ortho_method="polar_express", ortho_precond="aurora_diag", use_triton=False
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        opt_aur.configure_normuon_mode("bi_pre")

    opt_pre = MuonWithZipSRAux(net, ortho_method="polar_express", use_triton=False)
    with pytest.raises(ValueError, match="beta2"):
        opt_pre.configure_normuon_mode("bi_pre", beta2=1.0)
    with pytest.raises(ValueError, match="dtype"):
        opt_pre.configure_normuon_mode("bi_pre", dtype="float16")
    opt_pre.configure_normuon_mode("bi_pre", beta2=0.9, dtype="bfloat16")
    for _ in range(2):
        for p in net.parameters():
            p.grad = torch.randn_like(p) * 0.05
        opt_pre.step()
    p0 = next(iter(net.parameters()))
    assert "muon2f_v_row" in opt_pre.muon_state[p0] and "muon2f_v_col" in opt_pre.muon_state[p0]
    opt_pre.configure_normuon_mode("none")
    assert opt_pre.use_normuon is False


def test_four_bit_block128_momentum_codec_and_exact_byte_accounting() -> None:
    assert MUON_4BIT_BLOCK_SIZE == 128
    assert MUON_DAMPED_DEFAULT_C_LAMBDA == 1.5
    assert compute_muon_4bit_bytes_per_param(5120, 5120, scale_dtype="e8m0", weight_bytes_per_param=2.0) == pytest.approx(2.5078125)
    assert compute_muon_4bit_bytes_per_param(5120, 5120, scale_dtype="fp32", weight_bytes_per_param=2.0) == pytest.approx(2.53125)
    assert compute_muon_4bit_bytes_per_param(5120, 5120, scale_dtype="e8m0", weight_bytes_per_param=1.5009765625) == pytest.approx(2.0087890625)

    gen = torch.Generator().manual_seed(SEED_BASE)
    for scale_dtype in ("e8m0", "fp32"):
        for cols in (128, 131, 256):
            mat = torch.randn(32, cols, generator=gen, dtype=torch.float32)
            mat[0, :] = 0.0  # Exact zero row must produce zero scale and finite output.
            mq, ms = quantize_muon_4bit_block128(mat, scale_dtype=scale_dtype)
            assert mq.dtype == torch.uint8 and tuple(mq.shape) == (32, (cols + 1) // 2)
            assert tuple(ms.shape) == (32, (cols + 127) // 128)
            assert ms.dtype == (torch.uint8 if scale_dtype == "e8m0" else torch.float32)
            deq = dequantize_muon_4bit_block128(mq, ms, cols, scale_dtype=scale_dtype)
            assert tuple(deq.shape) == (32, cols)
            assert bool(torch.isfinite(deq).all().item())
            assert float(deq[0, :].abs().max().item()) == 0.0
            assert _cosine_sim(deq[1:, :], mat[1:, :]) > 0.96

            sig0 = estimate_mp_noise_radius_from_scales(ms, 32, cols, scale_dtype=scale_dtype)
            _, ms_hi = quantize_muon_4bit_block128(mat * 1024.0, scale_dtype=scale_dtype)
            sig_hi = estimate_mp_noise_radius_from_scales(ms_hi, 32, cols, scale_dtype=scale_dtype)
            assert float(sig_hi.item()) == pytest.approx(float(sig0.item()) * 1024.0, rel=1e-6)

        # In-place prepare path on first and second step.
        g = torch.randn(16, 130, generator=gen, dtype=torch.bfloat16)
        mq_buf = torch.full((16, 65), 0x77, dtype=torch.uint8)
        ms_buf = torch.zeros((16, 2), dtype=(torch.uint8 if scale_dtype == "e8m0" else torch.float32))
        out_buf = torch.empty_like(g)
        u1, s1 = muon_4bit_momentum_prepare(g, mq_buf, ms_buf, out_buf, beta=0.95, nesterov=True, is_first=True, scale_dtype=scale_dtype)
        u2, s2 = muon_4bit_momentum_prepare(g * 0.5, mq_buf, ms_buf, out_buf, beta=0.95, nesterov=False, is_first=False, scale_dtype=scale_dtype)
        assert bool(torch.isfinite(u1).all().item()) and bool(torch.isfinite(u2).all().item())
        assert float(s1.item()) > 0.0 and float(s2.item()) > 0.0

    with pytest.raises(ValueError, match="2D"):
        quantize_muon_4bit_block128(torch.zeros(4, 4, 4))
    with pytest.raises(ValueError, match="scale_dtype"):
        quantize_muon_4bit_block128(torch.zeros(4, 4), scale_dtype="bad")
    with pytest.raises(ValueError, match="scale_dtype"):
        compute_muon_4bit_bytes_per_param(4, 4, scale_dtype="bad")


def test_damped_polar_express_scale_invariance_signal_gain_and_bf16_gram_rejection() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    for shape in ((64, 128), (128, 64)):
        mat = torch.randn(shape, generator=gen, dtype=torch.float32)
        mq0, ms0 = quantize_muon_4bit_block128(mat, scale_dtype="e8m0")
        md0 = dequantize_muon_4bit_block128(mq0, ms0, shape[1], scale_dtype="e8m0")
        sig0 = estimate_mp_noise_radius_from_scales(ms0, shape[0], shape[1], scale_dtype="e8m0")
        for solver in ("xaug_bf16", "gram_fp32"):
            ref = damped_polar_express_2d(md0, raw_lambda=sig0, c_lambda=1.5, work_dtype=torch.bfloat16, solver=solver)
            for exp in (-16, -8, 8, 16):
                sc = float(2.0**exp)
                mq, ms = quantize_muon_4bit_block128(mat * sc, scale_dtype="e8m0")
                md = dequantize_muon_4bit_block128(mq, ms, shape[1], scale_dtype="e8m0")
                sig = estimate_mp_noise_radius_from_scales(ms, shape[0], shape[1], scale_dtype="e8m0")
                out = damped_polar_express_2d(md, raw_lambda=sig, c_lambda=1.5, work_dtype=torch.bfloat16, solver=solver)
                rel_drift = float((out - ref).norm().item() / float(ref.norm().item()))
                assert rel_drift == 0.0, f"shape={shape} solver={solver} exp={exp} drift={rel_drift}"

    # Power-law spectrum: damped XAug-BF16 & Gram-FP32 beat undamped 4-bit and track exact Tikhonov SVD.
    u, _, vt = torch.linalg.svd(torch.randn(128, 256, generator=gen), full_matrices=False)
    sv = torch.linspace(1.0, 128.0, 128) ** (-1.5)
    m_pl = (u * sv) @ vt
    mq, ms = quantize_muon_4bit_block128(m_pl, scale_dtype="e8m0")
    md = dequantize_muon_4bit_block128(mq, ms, 256, scale_dtype="e8m0")
    sig = estimate_mp_noise_radius_from_scales(ms, 128, 256, scale_dtype="e8m0")
    k_sig = int((sv > float(sig.item())).sum().item())
    q_sig = u[:, :k_sig] @ vt[:k_sig, :]
    ud, sd, vtd = torch.linalg.svd(md, full_matrices=False)
    lam_phys = 1.5 * float(sig.item())
    q_tikh = (ud * (sd / torch.sqrt(sd * sd + lam_phys * lam_phys))) @ vtd

    o_undamp = damped_polar_express_2d(md, raw_lambda=0.0, c_lambda=0.0, work_dtype=torch.bfloat16, solver="xaug_bf16")
    o_xaug = damped_polar_express_2d(md, raw_lambda=sig, c_lambda=1.5, work_dtype=torch.bfloat16, solver="xaug_bf16")
    o_g32 = damped_polar_express_2d(md, raw_lambda=sig, c_lambda=1.5, work_dtype=torch.bfloat16, solver="gram_fp32")
    assert _cosine_sim(o_xaug, q_sig) > _cosine_sim(o_undamp, q_sig) + 0.15
    assert _cosine_sim(o_g32, q_sig) > _cosine_sim(o_undamp, q_sig) + 0.15
    assert _cosine_sim(o_xaug, q_tikh) > 0.99
    assert _cosine_sim(o_g32, q_tikh) > 0.99
    assert _cosine_sim(o_xaug, o_g32) > 0.99

    # Direct damping_tilde, 3D batching, zero-matrix safety, and buf_x/buf_g in-place parity.
    zero_b = torch.zeros(2, 16, 32, dtype=torch.float32)
    x0_z, g0_z, a_z = schatten4_prenorm_and_gram0_with_alpha(zero_b, torch.bfloat16, is_pe=True)
    assert float(x0_z.abs().max().item()) == 0.0 and float(a_z.abs().max().item()) == 0.0 and g0_z.shape == (2, 16, 16)
    rand_b = torch.randn(2, 16, 32, generator=gen, dtype=torch.float32)
    bx = torch.empty((2, 16, 32), dtype=torch.bfloat16)
    bg = torch.empty((2, 16, 16), dtype=torch.bfloat16)
    x0_i, _, a_i = schatten4_prenorm_and_gram0_with_alpha(rand_b, torch.bfloat16, is_pe=True, buf_x=bx, buf_g=bg)
    x0_o, _, a_o = schatten4_prenorm_and_gram0_with_alpha(rand_b, torch.bfloat16, is_pe=True)
    assert torch.allclose(x0_i.float(), x0_o.float(), atol=1e-2) and torch.allclose(a_i, a_o, atol=1e-5)
    out_dt = damped_polar_express_3d(rand_b, damping_tilde=torch.tensor([0.05, 0.1]), solver="gram_fp32")
    assert bool(torch.isfinite(out_dt).all().item())
    out_none = damped_polar_express_3d(rand_b, solver="xaug_bf16")
    assert bool(torch.isfinite(out_none).all().item())

    # Naive unwhitened BF16 Gram is strictly forbidden (fail-closed).
    with pytest.raises(ValueError, match="damped_solver"):
        validate_damped_4bit_config(damped_solver="gram_bf16")
    with pytest.raises(ValueError, match="damped_solver"):
        damped_polar_express_2d(md, raw_lambda=sig, c_lambda=1.5, solver="gram_bf16")
    with pytest.raises(ValueError, match="c_lambda"):
        validate_damped_4bit_config(c_lambda=-0.5)
    with pytest.raises(ValueError, match="scale_dtype"):
        validate_damped_4bit_config(scale_dtype="int4")
    with pytest.raises(ValueError, match="polar_express"):
        validate_damped_4bit_config(ortho_method="ns5")
    with pytest.raises(ValueError, match="3D non-float16"):
        damped_polar_express_3d(rand_b.to(torch.float16))
    with pytest.raises(ValueError, match="2D"):
        damped_polar_express_2d(rand_b)
    with pytest.raises(ValueError, match="batch length"):
        damped_polar_express_3d(rand_b, raw_lambda=torch.tensor([0.1, 0.2, 0.3]))


def test_muon_optimizer_damped_4bit_and_bi_normuon_end_to_end_and_meta_guards() -> None:
    torch.manual_seed(SEED_BASE)
    net_ns = nn.Sequential(nn.Linear(64, 64, bias=False))
    opt_ns = MuonWithZipSRAux(net_ns, ortho_method="ns5", use_triton=False)
    with pytest.raises(ValueError, match="polar_express"):
        opt_ns.configure_damped_4bit(enabled=True)

    for scale_dtype, solver, nm_mode in (
        ("e8m0", "xaug_bf16", "bi_post"),
        ("fp32", "gram_fp32", "bi_pre"),
    ):
        net = nn.Sequential(nn.Linear(64, 130, bias=False), nn.Linear(130, 64, bias=False))
        opt = MuonWithZipSRAux(
            net,
            muon_lr=0.02,
            muon_momentum_mode="int8_block128",
            muon_weight_mode="bf16_sr",
            ortho_method="polar_express",
            polar_express_variant="paper_v5_1p01_unbuffered_last",
            use_triton=False,
        )
        with pytest.raises(ValueError, match="0/256"):
            opt.configure_damped_4bit(enabled=True, scale_dtype=scale_dtype, c_lambda=1.5, damped_solver=solver)
        with pytest.warns(UserWarning, match="0/256"):
            opt.configure_damped_4bit(
                enabled=True, scale_dtype=scale_dtype, c_lambda=1.5, damped_solver=solver,
                allow_experimental_4bit_ema=True,
            )
        opt.configure_normuon_mode(nm_mode)
        for _ in range(3):
            for p in net.parameters():
                p.grad = torch.randn_like(p) * 0.05
            opt.step()
        for p in net.parameters():
            assert bool(torch.isfinite(p).all().item())
            st = opt.muon_state[p]
            assert st["m_q_4b"].dtype == torch.uint8
            assert tuple(st["m_q_4b"].shape) == (p.shape[0], (p.shape[1] + 1) // 2)
            assert st["m_scale_4b"].dtype == (torch.uint8 if scale_dtype == "e8m0" else torch.float32)

        sd = opt.state_dict()
        meta = sd["zipsr_muon_meta"]
        assert meta["damped_4bit_enabled"] is True
        assert meta["damped_4bit_scale_dtype"] == scale_dtype
        assert meta["damped_4bit_solver"] == solver
        assert meta["normuon_mode"] == nm_mode
        opt.load_state_dict(sd)

        # Mismatched optimizer config rejects checkpoint load fail-closed.
        opt_other = MuonWithZipSRAux(
            net,
            muon_lr=0.02,
            muon_momentum_mode="int8_block128",
            muon_weight_mode="bf16_sr",
            ortho_method="polar_express",
            polar_express_variant="paper_v5_1p01_unbuffered_last",
            use_triton=False,
        )
        with pytest.raises(ValueError, match="zipsr_muon_meta mismatch"):
            opt_other.load_state_dict(sd)

        opt.configure_damped_4bit(enabled=False)
        assert opt._r12.damped_4bit_enabled is False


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


def test_damped_pe_loop_reuse_gram0_parity_scale_invariance_and_fast_paths() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    coeffs = POLAR_EXPRESS_COEFFS["paper_v5_1p01_unbuffered_last"]
    x_in = torch.randn(2, 32, 64, generator=gen, dtype=torch.float32)
    lam = torch.tensor([[[0.05]], [[0.12]]], dtype=torch.float32)

    # 1) Equivalence against naive concatenated X_aug reference:
    #    FP32 full 5-step rel_err < 1e-5; BF16 1-step rel_err < 5e-3 and full 5-step
    #    (1 - cosine_sim) < 5e-3, mean_abs < 5e-3 (5-step PE amplifies 1-ULP BF16 rounding ~10x).
    for w_dt in (torch.float32, torch.bfloat16):
        buf_x = torch.empty_like(x_in, dtype=w_dt)
        buf_g = torch.empty((2, 32, 32), dtype=w_dt)
        x0, g0, _ = schatten4_prenorm_and_gram0_with_alpha(
            x_in.to(dtype=w_dt), w_dt, is_pe=True, buf_x=buf_x, buf_g=buf_g
        )
        ref = _naive_xaug_reference(x0, lam, coeffs, w_dt)
        out = damped_pe_loop_reuse_gram0(x0, g0.clone(), lam, coeffs, w_dt, buf_g=torch.empty_like(buf_g))
        rel_err = float((out.float() - ref.float()).norm().item() / float(ref.float().norm().item()))
        out_nog = damped_pe_loop_reuse_gram0(x0, None, lam, coeffs, w_dt)
        if w_dt == torch.float32:
            assert rel_err < 1e-5, f"FP32 rel_err={rel_err} >= 1e-5"
            rel_nog = float((out_nog.float() - out.float()).norm().item() / float(out.float().norm().item()))
            assert rel_nog < 1e-5
        else:
            ref_k1 = _naive_xaug_reference(x0, lam, coeffs[:1], w_dt)
            out_k1 = damped_pe_loop_reuse_gram0(x0, g0.clone(), lam, coeffs[:1], w_dt, buf_g=torch.empty_like(buf_g))
            rel_k1 = float((out_k1.float() - ref_k1.float()).norm().item() / float(ref_k1.float().norm().item()))
            assert rel_k1 < 5e-3, f"BF16 k=1 rel_err={rel_k1} >= 5e-3"
            assert (1.0 - _cosine_sim(out, ref)) < 5e-3, f"BF16 1-cos={1.0 - _cosine_sim(out, ref)}"
            assert float((out.float() - ref.float()).abs().mean().item()) < 5e-3
            assert rel_err < 0.06, f"BF16 rel_err={rel_err} >= 0.06"
            assert (1.0 - _cosine_sim(out_nog, out)) < 5e-3

    # 2) Exact 2^k power-of-two scale invariance for BOTH float32 and bfloat16 inputs.
    for in_dt in (torch.float32, torch.bfloat16):
        mat = torch.randn(64, 128, generator=gen, dtype=torch.float32)
        mq0, ms0 = quantize_muon_4bit_block128(mat, scale_dtype="e8m0")
        md0 = dequantize_muon_4bit_block128(mq0, ms0, 128, scale_dtype="e8m0").to(dtype=in_dt)
        sig0 = estimate_mp_noise_radius_from_scales(ms0, 64, 128, scale_dtype="e8m0")
        ref = damped_polar_express_2d(md0, raw_lambda=sig0, c_lambda=1.5, work_dtype=torch.bfloat16, solver="xaug_bf16")
        for exp in (-16, -8, 8, 16):
            sc = float(2.0**exp)
            mq, ms = quantize_muon_4bit_block128(mat * sc, scale_dtype="e8m0")
            md = dequantize_muon_4bit_block128(mq, ms, 128, scale_dtype="e8m0").to(dtype=in_dt)
            sig = estimate_mp_noise_radius_from_scales(ms, 64, 128, scale_dtype="e8m0")
            out = damped_polar_express_2d(md, raw_lambda=sig, c_lambda=1.5, work_dtype=torch.bfloat16, solver="xaug_bf16")
            rel_drift = float((out.float() - ref.float()).norm().item() / float(ref.float().norm().item()))
            assert rel_drift == 0.0, f"in_dt={in_dt} exp={exp} drift={rel_drift}"

    # 3) steps=1 and lam=0 boundary checks.
    x0_b, g0_b, _ = schatten4_prenorm_and_gram0_with_alpha(x_in, torch.float32, is_pe=True)
    out_s1 = damped_pe_loop_reuse_gram0(x0_b, g0_b.clone(), lam, coeffs[:1], torch.float32)
    ref_s1 = _naive_xaug_reference(x0_b, lam, coeffs[:1], torch.float32)
    assert float((out_s1 - ref_s1).norm().item() / float(ref_s1.norm().item())) < 1e-5

    out_s2 = damped_pe_loop_reuse_gram0(x0_b, g0_b.clone(), lam, coeffs[:2], torch.float32)
    ref_s2 = _naive_xaug_reference(x0_b, lam, coeffs[:2], torch.float32)
    assert float((out_s2 - ref_s2).norm().item() / float(ref_s2.norm().item())) < 1e-5

    lam_zero = torch.zeros((2, 1, 1), dtype=torch.float32)
    out_l0 = damped_pe_loop_reuse_gram0(x0_b, g0_b.clone(), lam_zero, coeffs, torch.float32)
    ref_l0 = pe_loop_reuse_gram0(x0_b, g0_b.clone(), coeffs, torch.float32)
    assert float((out_l0 - ref_l0).norm().item() / float(ref_l0.norm().item())) < 1e-5

    # 4) raw_lambda=None, damping_tilde=None fast path is bit-for-bit identical to pe_loop_reuse_gram0.
    x_bf = x_in.to(torch.bfloat16)
    out_fast = damped_polar_express_3d(x_bf, raw_lambda=None, damping_tilde=None, work_dtype=torch.bfloat16, solver="xaug_bf16")
    buf_x2 = torch.empty_like(x_bf)
    buf_g2 = torch.empty((2, 32, 32), dtype=torch.bfloat16)
    x0_f, g0_f, _ = schatten4_prenorm_and_gram0_with_alpha(x_bf, torch.bfloat16, is_pe=True, buf_x=buf_x2, buf_g=buf_g2)
    ref_fast = pe_loop_reuse_gram0(x0_f, g0_f, coeffs, torch.bfloat16, buf_g=buf_g2).contiguous()
    assert bool(torch.equal(out_fast, ref_fast))

