# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock CPU unit tests for opt-in Dion D2 BF16 zero-copy subspace ASM helper."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from zipsr_adamw.integrations import dion_asm
from zipsr_adamw.integrations.dion_ops import (
    DION_EXACT_STATE_KEYS,
    compute_dion_trunk_bytes_per_param,
    init_dion_param_state,
    qr_canonical_fp32,
)
from zipsr_adamw.quant import DEFAULT_PHILOX_ROUNDS


def test_dion_asm_validation_fail_closed() -> None:
    bad_cases = [
        dict(theta_sub=0.0, lr_peak=0.02),
        dict(theta_sub=1.0, lr_peak=0.02),
        dict(theta_sub=-0.01, lr_peak=0.02),
        dict(theta_sub=float("nan"), lr_peak=0.02),
        dict(theta_sub=True, lr_peak=0.02),
        dict(theta_sub=0.01, lr_peak=0.0),
        dict(theta_sub=0.01, lr_peak=-1.0),
        dict(theta_sub=0.01, lr_peak=float("inf")),
        dict(theta_sub=0.01, lr_peak=True),
        dict(theta_sub=0.01, lr_peak=0.02, decay_power=-0.1),
        dict(theta_sub=0.01, lr_peak=0.02, decay_power=1.1),
        dict(theta_sub=0.01, lr_peak=0.02, decay_power=False),
        dict(theta_sub=0.01, lr_peak=0.02, t_pivot=0),
        dict(theta_sub=0.01, lr_peak=0.02, t_pivot=True),
    ]
    for kw in bad_cases:
        with pytest.raises(ValueError):
            dion_asm.validate_dion_asm_config(**kw)


def test_dion_d2_bessel_inequality_and_fp32_alignment() -> None:
    torch.manual_seed(17)
    for rows, cols, rank, is_tall in ((64, 32, 8, True), (32, 64, 8, False)):
        w_bf16 = (torch.randn((rows, cols)) * 0.25).to(torch.bfloat16)
        p_cur = qr_canonical_fp32(torch.randn((rows, rank)))
        r_cur = qr_canonical_fp32(torch.randn((cols, rank)))
        q_cur = torch.randn(((cols if is_tall else rows), rank))

        sub_n, u_n = dion_asm.compute_dion_d2_subspace_norms_bf16(
            w_bf16, p_cur, r_cur, q_cur, is_tall=is_tall
        )
        ref_proj = (p_cur.t() @ w_bf16.float()) if is_tall else (w_bf16.float() @ r_cur)
        ref_sub = float(torch.linalg.vector_norm(ref_proj).item())
        ref_u = float(torch.linalg.vector_norm(q_cur).item())
        assert math.isclose(float(sub_n.item()), ref_sub, rel_tol=2e-2, abs_tol=1e-3)
        assert math.isclose(float(u_n.item()), ref_u, rel_tol=1e-5, abs_tol=1e-6)

        s_val, w_val, ok = dion_asm.verify_bessel_inequality(
            w_bf16, p_cur, r_cur, is_tall=is_tall
        )
        assert ok is True and s_val <= w_val * 1.01


def test_dion_d2_batch_4keys_zero_extra_bytes_and_fallbacks() -> None:
    torch.manual_seed(29)
    p_tall = (torch.randn((32, 16)) * 0.2).to(torch.bfloat16)
    p_wide = (torch.randn((16, 32)) * 0.2).to(torch.bfloat16)
    p_zero = torch.zeros((32, 16), dtype=torch.bfloat16)
    st_t = init_dion_param_state(p_tall, 4)
    st_w = init_dion_param_state(p_wide, 4)
    st_z = init_dion_param_state(p_zero, 4)
    bytes_before = compute_dion_trunk_bytes_per_param(32, 16, 4)["opt_bytes"]

    items = [
        dict(p_loc=p_tall, g_loc=torch.randn_like(p_tall) * 0.1, state=st_t, rank=4, lr=0.02, weight_decay=0.01, momentum=0.95, seed=101),
        dict(p_loc=p_wide, g_loc=torch.randn_like(p_wide) * 0.1, state=st_w, rank=4, lr=0.02, weight_decay=0.01, momentum=0.95, seed=103),
        dict(p_loc=p_zero, g_loc=torch.randn_like(p_zero) * 0.1, state=st_z, rank=4, lr=0.02, weight_decay=0.01, momentum=0.95, seed=107),
    ]
    eff = dion_asm.step_dion_d2_subspace_batch(
        items, theta_sub=0.014, lr_peak=0.02, step_num=1,
        philox_rounds=DEFAULT_PHILOX_ROUNDS, colnorm_eps=1e-8, use_triton=False,
    )
    assert eff.shape == (3,)
    assert float(eff[0].item()) > 0.0 and float(eff[1].item()) > 0.0
    # Zero-init fallback uses lr * sqrt(rows / cols) = 0.02 * sqrt(2).
    assert math.isclose(float(eff[2].item()), 0.02 * math.sqrt(2.0), rel_tol=1e-5)
    for st in (st_t, st_w, st_z):
        assert tuple(sorted(st.keys())) == DION_EXACT_STATE_KEYS
    bytes_after = sum(int(t.numel() * t.element_size()) for t in st_t.values())
    assert bytes_after == bytes_before  # strictly +0 B persistent state

    # Zero-grad u_norm <= 1e-8 yields eff_lr == 0.0 while keeping decoupled WD intact.
    p_zg = torch.ones((16, 16), dtype=torch.bfloat16)
    st_zg = init_dion_param_state(p_zg, 4)
    eff_zg = dion_asm.step_dion_d2_subspace_batch(
        [dict(p_loc=p_zg, g_loc=torch.zeros_like(p_zg), state=st_zg, rank=4, lr=0.02, weight_decay=0.5, momentum=0.95, seed=109)],
        theta_sub=0.014, lr_peak=0.02, step_num=1,
        philox_rounds=DEFAULT_PHILOX_ROUNDS, colnorm_eps=1e-8, use_triton=False,
    )
    assert float(eff_zg[0].item()) == 0.0
    assert torch.allclose(p_zg.float(), torch.full_like(p_zg.float(), 1.0 - 0.02 * 0.5), rtol=1e-2, atol=1e-2)


def test_dion_d2_ast_zero_item_and_no_w_f32_copy() -> None:
    src_path = Path(dion_asm.__file__)
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    hot_fns = {
        "compute_dion_d2_subspace_norms_bf16",
        "compute_dion_d2_eff_lr_vec_device",
        "_prepare_dion_d2_item",
        "step_dion_d2_subspace_batch",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in hot_fns:
            items = [
                n for n in ast.walk(node)
                if isinstance(n, ast.Attribute) and n.attr == "item"
            ]
            names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]
            assert items == [], f"Unexpected .item() in {node.name}"
            assert "w_f32" not in names and "w_norm" not in names, f"Redundant copy in {node.name}"
