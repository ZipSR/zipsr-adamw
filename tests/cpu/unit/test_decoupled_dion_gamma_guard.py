# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for Decoupled ZipSR-Dion byte/comm estimators and gamma_perp == 1.0 hard lock."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations import dion as dion_mod
from zipsr_adamw.integrations import dion_asm, dion_ops
from zipsr_adamw.integrations.dion import DecoupledZipSRDion, ZipSRDionWithAux
from zipsr_adamw.integrations.dion_asm import (
    estimate_dion_bytes_per_param,
    estimate_dion_comm_ratio,
    step_dion_d2_subspace_batch,
)
from zipsr_adamw.integrations.dion_ops import (
    DION_EXACT_STATE_KEYS,
    compute_dion_trunk_bytes_per_param,
    resolve_dion_rank,
)
from zipsr_adamw.integrations.dion_sharded import ShardedLowbitDionConfig
from zipsr_adamw.quant import DEFAULT_PHILOX_ROUNDS

_BAD_GAMMA_VALUES: tuple[Any, ...] = (
    0.0,
    0.5,
    0.99,
    1.01,
    -1.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
    "invalid",
)

# (layers, hidden_dim, intermediate_dim, kv_dim) for standard SwiGLU LLaMA 2D trunks.
_LLAMA_TRUNK_SPECS: dict[str, tuple[int, int, int, int]] = {
    "124M": (12, 768, 2048, 768),
    "1B": (16, 2048, 8192, 512),
    "7B": (32, 4096, 11008, 1024),
    "14B": (40, 5120, 13824, 1024),
}


def _trunk_shapes(layers: int, dim: int, inter: int, kv_dim: int) -> list[tuple[int, int]]:
    per_layer = [
        (dim, dim),
        (kv_dim, dim),
        (kv_dim, dim),
        (dim, dim),
        (inter, dim),
        (inter, dim),
        (dim, inter),
    ]
    return per_layer * layers


def test_dion_estimators_reexported_and_llama_budgets() -> None:
    assert dion_mod.estimate_dion_bytes_per_param is estimate_dion_bytes_per_param
    assert dion_mod.estimate_dion_comm_ratio is estimate_dion_comm_ratio

    for name, spec in _LLAMA_TRUNK_SPECS.items():
        shapes = _trunk_shapes(*spec)
        total_params = sum(r * c for r, c in shapes)
        ratios: dict[float, float] = {}
        for rank_ratio in (0.125, 0.0625):
            total_bytes = sum(
                estimate_dion_bytes_per_param(s, rank_ratio) * (s[0] * s[1]) for s in shapes
            )
            agg_bpp = total_bytes / float(total_params)
            assert agg_bpp < 3.5, f"{name} rank_ratio={rank_ratio} exceeded 3.5 B/p: {agg_bpp}"

            total_comm = sum(
                estimate_dion_comm_ratio(s, rank_ratio) * (2 * s[0] * s[1]) for s in shapes
            )
            total_comm_gram = sum(
                estimate_dion_comm_ratio(s, rank_ratio, include_gram=True) * (2 * s[0] * s[1])
                for s in shapes
            )
            weighted_comm = total_comm / float(2 * total_params)
            weighted_gram = total_comm_gram / float(2 * total_params)
            assert weighted_gram > weighted_comm
            ratios[rank_ratio] = weighted_comm

        assert 0.32 < ratios[0.125] < 0.40, f"{name} r/8 comm ratio out of range: {ratios[0.125]}"
        assert math.isclose(ratios[0.0625], ratios[0.125] * 0.5, rel_tol=1e-6)

    sample_shape = (1024, 512)
    sample_rank = resolve_dion_rank(sample_shape[0], sample_shape[1], rank=None, rank_fraction=0.125)
    expected_ledger = compute_dion_trunk_bytes_per_param(sample_shape[0], sample_shape[1], sample_rank)
    assert math.isclose(
        estimate_dion_bytes_per_param(sample_shape, 0.125),
        float(expected_ledger["total_bytes_per_param"]),
        rel_tol=0.0,
        abs_tol=0.0,
    )
    assert math.isclose(
        estimate_dion_comm_ratio(sample_shape, 0.125, factor_bytes=2, weight_bytes=2),
        estimate_dion_comm_ratio(sample_shape, 0.125, factor_bytes=4, weight_bytes=2) * 0.5,
        rel_tol=0.0,
        abs_tol=1e-12,
    )


def test_dion_estimators_reject_invalid_inputs() -> None:
    bad_shapes: tuple[Any, ...] = ((128,), (128, 64, 32), (0, 64), (-16, 64), (True, 64), (64.0, 64))
    for bad_shape in bad_shapes:
        with pytest.raises(ValueError):
            estimate_dion_bytes_per_param(bad_shape, 0.125)
        with pytest.raises(ValueError):
            estimate_dion_comm_ratio(bad_shape, 0.125)

    for bad_ratio in (0.0, -0.1, 1.01, float("nan"), float("inf"), True, "bad"):
        with pytest.raises(ValueError):
            estimate_dion_bytes_per_param((128, 128), bad_ratio)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            estimate_dion_comm_ratio((128, 128), bad_ratio)  # type: ignore[arg-type]

    for bad_int in (0, -2, True, False, 1.5):
        with pytest.raises(ValueError):
            estimate_dion_bytes_per_param((128, 128), 0.125, block_size=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            estimate_dion_comm_ratio((128, 128), 0.125, factor_bytes=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            estimate_dion_comm_ratio((128, 128), 0.125, weight_bytes=bad_int)  # type: ignore[arg-type]


def test_dion_cpu_multistep_convergence_and_error_feedback() -> None:
    torch.manual_seed(42)
    in_dim, out_dim = 32, 64
    model = nn.Sequential(nn.Linear(in_dim, out_dim, bias=True))
    opt = DecoupledZipSRDion(
        model,
        dion_lr=0.05,
        aux_lr=1e-2,
        weight_decay=0.0,
        rank_fraction=0.125,
        gamma_perp=1.0,
        use_triton=False,
    )
    x = torch.randn(16, in_dim, dtype=torch.float32)
    target = torch.randn(16, out_dim, dtype=torch.float32)

    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            pred = model(x).float()
        loss = torch.nn.functional.mse_loss(pred, target)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0]
    assert len(opt.dion_state) == 1
    st = next(iter(opt.dion_state.values()))
    assert tuple(sorted(st.keys())) == DION_EXACT_STATE_KEYS
    for tensor in st.values():
        assert torch.isfinite(tensor.float()).all()
    assert st["m_perp_q"].dtype == torch.int8
    assert st["m_perp_e8m0"].dtype == torch.uint8
    assert int(st["m_perp_q"].abs().sum().item()) > 0
    assert int(st["m_perp_e8m0"].sum().item()) > 0

    cfg = ShardedLowbitDionConfig(gamma_perp=1.0)
    assert cfg.gamma_perp == 1.0
    empty_eff = step_dion_d2_subspace_batch(
        [],
        theta_sub=0.014,
        lr_peak=0.02,
        step_num=1,
        philox_rounds=DEFAULT_PHILOX_ROUNDS,
        colnorm_eps=1e-8,
        gamma_perp=1.0,
        use_triton=False,
    )
    assert empty_eff.shape == (0,)


def test_gamma_perp_lock_enforced_across_all_entry_points() -> None:
    pattern = r"(?=.*NEG-DION-01)(?=.*NEG_DION_01_GAMMA_PERP_LOCK)"
    base_model = nn.Sequential(nn.Linear(16, 16, bias=False))
    opt = ZipSRDionWithAux(base_model, gamma_perp=1.0, use_triton=False)
    valid_sd = opt.state_dict()

    for bad_gamma in _BAD_GAMMA_VALUES:
        with pytest.raises(ValueError, match=pattern):
            ZipSRDionWithAux(nn.Sequential(nn.Linear(16, 16, bias=False)), gamma_perp=bad_gamma)

        with pytest.raises(ValueError, match=pattern):
            ShardedLowbitDionConfig(gamma_perp=bad_gamma)

        with pytest.raises(ValueError, match=pattern):
            step_dion_d2_subspace_batch(
                [],
                theta_sub=0.014,
                lr_peak=0.02,
                step_num=1,
                philox_rounds=DEFAULT_PHILOX_ROUNDS,
                colnorm_eps=1e-8,
                gamma_perp=bad_gamma,
                use_triton=False,
            )

        opt.gamma_perp = bad_gamma
        try:
            with pytest.raises(ValueError, match=pattern):
                opt.step()
            with pytest.raises(ValueError, match=pattern):
                opt._step_dion_group(opt._dion_groups[0])
        finally:
            opt.gamma_perp = 1.0

        tampered_sd = copy.deepcopy(valid_sd)
        tampered_sd["dion_meta"]["gamma_perp"] = bad_gamma
        with pytest.raises(ValueError, match=pattern):
            opt.load_state_dict(tampered_sd, strict_meta=False)
        with pytest.raises(ValueError, match=pattern):
            opt.load_state_dict(tampered_sd, strict_meta=True)

    opt.load_state_dict(valid_sd, strict_meta=True)
    with pytest.raises(ValueError, match="Unsupported distributed_dion_mode"):
        ShardedLowbitDionConfig(distributed_dion_mode="invalid_mode")


def test_dion_ops_line_count_under_budget() -> None:
    line_count = len(Path(dion_ops.__file__).read_text(encoding="utf-8").splitlines())
    assert line_count < 600, f"dion_ops.py exceeded 600 lines: {line_count}"
    assert Path(dion_asm.__file__).is_file()
