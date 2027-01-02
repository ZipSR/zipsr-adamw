# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_decoupled_zipsr_dion, test_decoupled_dion_gamma_guard)."""
from __future__ import annotations

# --- consolidated from test_decoupled_zipsr_dion.py ---
import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.integrations import (
    DecoupledZipSRDion,
    MuonWithZipSRAux,
    ZipSRDionWithAux,
    assert_disjoint_optimizer_params,
    compute_dion_rho_perp,
    compute_dion_trunk_bytes_per_param,
    lowrank_frobenius_norm_fp32,
    split_dion_and_zipsr_param_groups,
)
from zipsr_adamw.integrations.dion_ops import (
    DION_EXACT_STATE_KEYS,
    colnorm_fp32,
    dequant_m_perp_block,
    resolve_dion_rank,
    validate_dion_block_offset,
)


class _MixedRoutingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(64, 128)
        self.trunk_tall = nn.Linear(128, 256, bias=True)
        self.trunk_wide = nn.Linear(256, 128, bias=False)
        self.trunk_rect_tail = nn.Linear(96, 160, bias=False)
        self.norm = nn.LayerNorm(128)
        self.conv3d = nn.Conv3d(1, 2, kernel_size=2)
        self.mamba = nn.Module()
        self.mamba.A_log = nn.Parameter(torch.zeros(16))
        self.mamba.dt_bias = nn.Parameter(torch.zeros(16))
        self.gdn = nn.Module()
        self.gdn.beta = nn.Parameter(torch.zeros(16))
        self.moe = nn.Module()
        self.moe.router = nn.Linear(128, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(128, 8, bias=False)
        self.lm_head = nn.Linear(128, 64, bias=False)


def _step_synthetic(model: _MixedRoutingModel, opt: ZipSRDionWithAux, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 64, (2, 4), generator=gen)
    emb = model.embed_tokens(ids)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        h = model.trunk_tall(emb)
        h = model.trunk_wide(h)
    h = model.norm(h.float())
    logits = model.lm_head(h)
    tail_x = torch.randn(2, 96, generator=gen, dtype=torch.bfloat16)
    tail_y = model.trunk_rect_tail(tail_x).float().pow(2).mean()
    c_in = torch.randn(1, 1, 3, 3, 3, generator=gen)
    c_y = model.conv3d(c_in).pow(2).mean()
    aux_y = (
        model.mamba.A_log.pow(2).mean()
        + model.mamba.dt_bias.pow(2).mean()
        + model.gdn.beta.pow(2).mean()
        + model.moe.router(h).pow(2).mean()
        + model.mlp.gate(h).pow(2).mean()
    )
    loss = logits.pow(2).mean() + tail_y + c_y + aux_y
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def test_neg_dion_01_and_rank_precedence() -> None:
    assert DecoupledZipSRDion is ZipSRDionWithAux
    for bad_gamma in (0.98, 0.99, 0.995, 0.998, 0.0, 1.01, True, False, float("nan"), float("inf")):
        m = nn.Sequential(nn.Linear(128, 128, bias=False))
        with pytest.raises(ValueError, match="NEG-DION-01"):
            ZipSRDionWithAux(m, gamma_perp=bad_gamma, allow_narrow_width=True)  # type: ignore[arg-type]

    assert resolve_dion_rank(256, 128, rank=12, rank_fraction=0.5) == 12
    assert resolve_dion_rank(256, 128, rank=None, rank_fraction=0.125) == 16
    assert resolve_dion_rank(160, 96, rank=None, rank_fraction=0.125) == 12
    for bad_rank in (0, -1, 129, True):
        with pytest.raises(ValueError):
            resolve_dion_rank(256, 128, rank=bad_rank)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_dion_rank(256, 128, rank=None, rank_fraction=0.0)


def test_routing_exclusions_emb_precedence_and_disjoint_check() -> None:
    model = _MixedRoutingModel()
    dion_groups, aux_groups, emb_ids, norm_ids = split_dion_and_zipsr_param_groups(
        model, rank_fraction=0.125, emb_state_mode="row_v_int8_m"
    )
    dion_ids = {id(p) for g in dion_groups for p in g["params"]}
    aux_ids = {id(p) for g in aux_groups for p in g["params"]}
    assert dion_ids.isdisjoint(aux_ids)
    assert dion_ids == {
        id(model.trunk_tall.weight),
        id(model.trunk_wide.weight),
        id(model.trunk_rect_tail.weight),
    }
    must_be_aux = (
        model.embed_tokens.weight,
        model.lm_head.weight,
        model.norm.weight,
        model.norm.bias,
        model.trunk_tall.bias,
        model.conv3d.weight,
        model.conv3d.bias,
        model.mamba.A_log,
        model.mamba.dt_bias,
        model.gdn.beta,
        model.moe.router.weight,
        model.mlp.gate.weight,
    )
    for p in must_be_aux:
        assert id(p) not in dion_ids
        assert id(p) in aux_ids
    assert id(model.embed_tokens.weight) in emb_ids
    assert id(model.norm.weight) in norm_ids

    with pytest.raises(ValueError, match="Contradictory"):
        ZipSRDionWithAux(
            nn.Sequential(nn.Embedding(16, 128), nn.Linear(128, 128, bias=False)),
            emb_state_mode="row_v_int8_m",
            allow_narrow_width=True,
            aux_kwargs={"emb_state_fp32": True},
        )

    m_overlap = nn.Sequential(nn.Linear(128, 128, bias=False))
    opt_d = ZipSRDionWithAux(m_overlap, allow_narrow_width=True)
    opt_m = MuonWithZipSRAux(m_overlap)
    opt_a = ZipSRAdamW(m_overlap.parameters(), lr=1e-4)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_optimizer_params(opt_d, opt_m)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint_optimizer_params(opt_d, opt_a)
    with pytest.raises(ValueError, match="overlap"):
        opt_d.add_param_group({"params": [m_overlap[0].weight], "is_dion": True})


def test_colnorm_stability_strict_4_keys_and_resume_0bit() -> None:
    zero_col_mat = torch.tensor([[3.0, 0.0], [4.0, 0.0]], dtype=torch.bfloat16)
    normed = colnorm_fp32(zero_col_mat, eps=1e-8)
    assert normed.dtype == torch.float32
    assert torch.isfinite(normed).all()
    assert abs(float(normed[:, 0].norm().item()) - 1.0) < 1e-6
    assert float(normed[:, 1].norm().item()) == 0.0

    torch.manual_seed(17)
    m_cont = _MixedRoutingModel()
    m_res = _MixedRoutingModel()
    m_res.load_state_dict(m_cont.state_dict())

    opt_cont = ZipSRDionWithAux(
        m_cont, rank_fraction=0.125, global_seed=7, use_triton=False, emb_state_mode="row_v_int8_m", allow_narrow_width=True
    )
    for step_idx in range(5):
        _step_synthetic(m_cont, opt_cont, seed=100 + step_idx)

    for grp in opt_cont._dion_groups:
        assert grp["step"] == 5
        for p in grp["params"]:
            st = opt_cont.state[p]
            assert tuple(sorted(st.keys())) == DION_EXACT_STATE_KEYS
            assert "step" not in st
            assert st["P_prev"].dtype == torch.bfloat16
            assert st["R_prev"].dtype == torch.bfloat16
            assert st["m_perp_e8m0"].dtype == torch.uint8
            assert st["m_perp_q"].dtype == torch.int8
            assert torch.isfinite(st["P_prev"].float()).all()
            assert torch.isfinite(st["R_prev"].float()).all()

    opt_cont.synchronize_for_checkpoint()
    sd = opt_cont.state_dict()
    assert "dion_meta" in sd
    assert sd["dion_meta"]["gamma_perp"] == 1.0
    saved_model = {k: v.detach().clone() for k, v in m_cont.state_dict().items()}

    for step_idx in range(5, 10):
        _step_synthetic(m_cont, opt_cont, seed=100 + step_idx)

    opt_res = ZipSRDionWithAux(
        m_res, rank_fraction=0.125, global_seed=999, use_triton=False, emb_state_mode="row_v_int8_m", allow_narrow_width=True
    )
    m_res.load_state_dict(saved_model)
    opt_res.load_state_dict(sd, strict_meta=True)
    for step_idx in range(5, 10):
        _step_synthetic(m_res, opt_res, seed=100 + step_idx)

    for (n1, p1), (n2, p2) in zip(m_cont.named_parameters(), m_res.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1.view(torch.uint8) if p1.dtype == torch.bfloat16 else p1,
                           p2.view(torch.uint8) if p2.dtype == torch.bfloat16 else p2), n1
    for p1, p2 in zip(opt_cont._dion_groups[0]["params"], opt_res._dion_groups[0]["params"], strict=True):
        for k in DION_EXACT_STATE_KEYS:
            assert torch.equal(opt_cont.dion_state[p1][k], opt_res.dion_state[p2][k]), k


def test_cross_optimizer_meta_fail_closed() -> None:
    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    opt_d = ZipSRDionWithAux(model, use_triton=False, allow_narrow_width=True)
    x = torch.randn(2, 128)
    model(x.to(dtype=torch.bfloat16)).float().pow(2).mean().backward()
    opt_d.step()
    opt_d.zero_grad(set_to_none=True)
    opt_m = MuonWithZipSRAux(nn.Sequential(nn.Linear(128, 128, bias=False)), use_triton=False)
    opt_a = ZipSRAdamW(nn.Sequential(nn.Linear(128, 128, bias=False)).parameters(), lr=1e-3, use_triton=False)

    sd_d = opt_d.state_dict()
    sd_m = opt_m.state_dict()
    sd_a = opt_a.state_dict()
    assert "dion_meta" in sd_d and "zipsr_muon_meta" not in sd_d and "zipsr_meta" not in sd_d

    with pytest.raises(ValueError, match="zipsr_muon_meta"):
        opt_d.load_state_dict(sd_m, strict_meta=True)
    with pytest.raises(ValueError, match="zipsr_meta"):
        opt_d.load_state_dict(sd_a, strict_meta=True)
    sd_missing = {k: v for k, v in sd_d.items() if k != "dion_meta"}
    with pytest.raises(ValueError, match="dion_meta"):
        opt_d.load_state_dict(sd_missing, strict_meta=True)
    sd_bad_gamma = dict(sd_d, dion_meta=dict(sd_d["dion_meta"], gamma_perp=0.99))
    with pytest.raises(ValueError, match="NEG-DION-01"):
        opt_d.load_state_dict(sd_bad_gamma, strict_meta=True)
    with pytest.raises(ValueError):
        opt_a.load_state_dict(sd_d, strict_meta=True, allow_dcp_stripped=False)


def test_step0_reverse_meta_guard_3x3_and_dcp_stripped_compat() -> None:
    def _make_opts() -> dict[str, torch.optim.Optimizer]:
        return {
            "adamw": ZipSRAdamW(
                nn.Sequential(nn.Linear(128, 128, bias=False)).parameters(),
                lr=1e-3,
                use_triton=False,
                warn_untagged_params=False,
            ),
            "muon": MuonWithZipSRAux(
                nn.Sequential(nn.Linear(128, 128, bias=False)),
                use_triton=False,
            ),
            "dion": ZipSRDionWithAux(
                nn.Sequential(nn.Linear(128, 128, bias=False)),
                use_triton=False,
                allow_narrow_width=True,
            ),
        }

    src_opts = _make_opts()
    dst_opts = _make_opts()
    snapshots = {k: opt.state_dict() for k, opt in src_opts.items()}
    assert snapshots["adamw"]["state"] == {}
    assert snapshots["muon"]["state"] == {}
    assert snapshots["dion"]["state"] == {}

    for dst_name, dst_opt in dst_opts.items():
        for src_name, sd in snapshots.items():
            if dst_name == src_name:
                dst_opt.load_state_dict(sd, strict_meta=True)
            else:
                with pytest.raises(ValueError, match="Cross-optimizer load rejected"):
                    dst_opt.load_state_dict(sd, strict_meta=True)

    # Legitimate DCP-stripped ZipSRAdamW snapshot (no foreign *_meta keys) remains loadable.
    m_dcp = nn.Sequential(nn.Linear(128, 128, bias=False))
    opt_dcp_src = ZipSRAdamW(m_dcp, lr=1e-3, use_triton=False)
    m_dcp(torch.randn(2, 128)).pow(2).mean().backward()
    opt_dcp_src.step()
    opt_dcp_src.zero_grad(set_to_none=True)
    sd_stripped = {k: v for k, v in opt_dcp_src.state_dict().items() if k != "zipsr_meta"}
    assert "dion_meta" not in sd_stripped and "zipsr_muon_meta" not in sd_stripped
    opt_dcp_dst = ZipSRAdamW(nn.Sequential(nn.Linear(128, 128, bias=False)), lr=1e-3, use_triton=False)
    with pytest.warns(UserWarning, match="missing top-level 'zipsr_meta'"):
        opt_dcp_dst.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=True)


def test_sharded_dtensor_fail_closed_and_block_offset(tmp_path: Path) -> None:
    t_ok = torch.zeros((256,), dtype=torch.bfloat16)
    assert validate_dion_block_offset(t_ok, 0) == 0
    assert validate_dion_block_offset(t_ok, 256) == 2
    with pytest.raises(ValueError):
        validate_dion_block_offset(t_ok, 64)
    with pytest.raises(ValueError):
        validate_dion_block_offset(torch.zeros((2, 128)).t(), 0)

    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    init_file = tmp_path / "pg_init"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=0,
        world_size=1,
    )
    try:
        mesh = DeviceMesh("cpu", [0])
        local_w = torch.randn((128, 128), dtype=torch.bfloat16)
        dt_w = DTensor.from_local(local_w, device_mesh=mesh, placements=[Shard(0)], run_check=False)
        p_dt = nn.Parameter(dt_w)
        mod = nn.Module()
        mod.weight = p_dt
        with pytest.raises(ValueError, match="Sharded DTensor"):
            split_dion_and_zipsr_param_groups(mod, promote_dtypes=False)
        plain_opt = ZipSRDionWithAux(nn.Sequential(nn.Linear(128, 128, bias=False)), use_triton=False, allow_narrow_width=True)
        with pytest.raises(ValueError, match="Sharded DTensor"):
            plain_opt.add_param_group({"params": [p_dt], "is_dion": True})
    finally:
        dist.destroy_process_group()


def test_memory_ledger_trace_norm_and_interop_schema() -> None:
    d = 1024
    r_128 = d // 8
    shapes = (
        ((d, d), r_128, 3.5078125),
        ((3 * d, d), r_128, 3.3411458333333335),
        ((7 * d // 2, d), r_128, 3.3292410714285716),
        ((4 * d, d), r_128, 3.3203125),
    )
    for (m, n), r, exp_tot in shapes:
        led = compute_dion_trunk_bytes_per_param(m, n, r)
        assert led["fp32_master_bytes"] == 0
        assert led["transient_q_cache_bytes"] == 0
        assert math.isclose(led["total_bytes_per_param"], exp_tot, rel_tol=0.0, abs_tol=1e-9)

    # Exact 350M GPT-2 Medium 2D optimizer bytes match PASS_STAGE1_HOLDOUT (405,012,480 B).
    opt_350m = 24 * (
        compute_dion_trunk_bytes_per_param(3 * d, d, r_128)["opt_bytes"]
        + compute_dion_trunk_bytes_per_param(d, d, r_128)["opt_bytes"]
        + compute_dion_trunk_bytes_per_param(4 * d, d, r_128)["opt_bytes"]
        + compute_dion_trunk_bytes_per_param(d, 4 * d, r_128)["opt_bytes"]
    )
    assert opt_350m == 405_012_480

    # Non-orthogonal ColNorm columns: trace identity must match ||P R^T||_F, NOT ||R||_F.
    gen = torch.Generator().manual_seed(23)
    p_mat = colnorm_fp32(torch.randn((64, 8), generator=gen), eps=1e-8)
    r_mat = torch.randn((32, 8), generator=gen)
    dense_norm = float(torch.linalg.norm(p_mat @ r_mat.t(), ord="fro").item())
    trace_norm = lowrank_frobenius_norm_fp32(p_mat, r_mat)
    r_only_norm = float(torch.linalg.norm(r_mat, ord="fro").item())
    assert abs(trace_norm - dense_norm) <= 1e-5 * dense_norm
    assert abs(trace_norm - r_only_norm) > 1e-3

    m_q = torch.randint(-127, 127, (64, 32), generator=gen, dtype=torch.int8)
    m_e8 = torch.full((64, 1), 120, dtype=torch.uint8)
    rho = compute_dion_rho_perp(p_mat, r_mat, m_q, m_e8)
    m_dense = float(torch.linalg.norm(dequant_m_perp_block(m_q, m_e8), ord="fro").item())
    assert math.isclose(rho, m_dense / (dense_norm + m_dense + 1e-12), rel_tol=1e-5, abs_tol=1e-6)

# --- consolidated from test_decoupled_dion_gamma_guard.py ---
import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations import dion as dion_mod
from zipsr_adamw.integrations import dion_ops, dion_sharded
from zipsr_adamw.integrations.dion import DecoupledZipSRDion, ZipSRDionWithAux
from zipsr_adamw.integrations.dion_ops import (
    DION_EXACT_STATE_KEYS,
    compute_dion_trunk_bytes_per_param,
    resolve_dion_rank,
)
from zipsr_adamw.integrations.dion_sharded import (
    ShardedLowbitDionConfig,
    estimate_dion_bytes_per_param,
    estimate_dion_comm_ratio,
)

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
        allow_narrow_width=True,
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


def test_gamma_perp_lock_enforced_across_all_entry_points() -> None:
    pattern = r"(?=.*NEG-DION-01)(?=.*NEG_DION_01_GAMMA_PERP_LOCK)"
    base_model = nn.Sequential(nn.Linear(16, 16, bias=False))
    with pytest.raises(ValueError, match="KS-R3 = KILL"):
        ZipSRDionWithAux(base_model, gamma_perp=1.0, use_triton=False)
    opt = ZipSRDionWithAux(base_model, gamma_perp=1.0, use_triton=False, allow_narrow_width=True)
    valid_sd = opt.state_dict()

    for bad_gamma in _BAD_GAMMA_VALUES:
        with pytest.raises(ValueError, match=pattern):
            ZipSRDionWithAux(nn.Sequential(nn.Linear(16, 16, bias=False)), gamma_perp=bad_gamma, allow_narrow_width=True)

        with pytest.raises(ValueError, match=pattern):
            ShardedLowbitDionConfig(gamma_perp=bad_gamma)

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
    for mod in (dion_mod, dion_ops, dion_sharded):
        line_count = len(Path(mod.__file__).read_text(encoding="utf-8").splitlines())
        assert line_count < 600, f"{mod.__name__} exceeded 600 lines: {line_count}"
