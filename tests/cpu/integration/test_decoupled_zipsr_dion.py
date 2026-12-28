# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock CPU tests for Decoupled ZipSR-Dion (ColNorm) covering BG-DION-01..07."""

from __future__ import annotations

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
    build_dion_bench_interop_record,
    compute_dion_rho_perp,
    compute_dion_trunk_bytes_per_param,
    lowrank_frobenius_norm_fp32,
    split_dion_and_zipsr_param_groups,
)
from zipsr_adamw.integrations.dion_ops import (
    DION_EXACT_STATE_KEYS,
    EXTERNAL_PEER_SLOT_PENDING,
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
            ZipSRDionWithAux(m, gamma_perp=bad_gamma)  # type: ignore[arg-type]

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
            aux_kwargs={"emb_state_fp32": True},
        )

    m_overlap = nn.Sequential(nn.Linear(128, 128, bias=False))
    opt_d = ZipSRDionWithAux(m_overlap)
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
        m_cont, rank_fraction=0.125, global_seed=7, use_triton=False, emb_state_mode="row_v_int8_m"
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
        m_res, rank_fraction=0.125, global_seed=999, use_triton=False, emb_state_mode="row_v_int8_m"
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
    opt_d = ZipSRDionWithAux(model, use_triton=False)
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

    if not dist.is_available():
        pytest.skip("torch.distributed unavailable")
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
        plain_opt = ZipSRDionWithAux(nn.Sequential(nn.Linear(128, 128, bias=False)), use_triton=False)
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

    rec = build_dion_bench_interop_record(
        implementation_id="zipsr-adamw-dion-cpu-test",
        run_metadata={"model_tag": "unit", "params_2d": 1},
        rho_perp_telemetry={"rho_perp_final": rho},
        memory_ledger={"fp32_master_bytes": 0, "transient_q_cache_bytes": 0},
        same_machine_throughput={"instance_match_verified": False},
        bitexact_and_kernel_audit={"resume_0bit_sha256_match": True},
    )
    assert rec["schema_version"] == "zipsr_dion_bench_interop_v1"
    assert rec["external_peer_slot"] == EXTERNAL_PEER_SLOT_PENDING
    with pytest.raises(ValueError, match="external_peer_slot"):
        build_dion_bench_interop_record(
            implementation_id="x",
            run_metadata={},
            rho_perp_telemetry={},
            memory_ledger={},
            same_machine_throughput={},
            bitexact_and_kernel_audit={},
            external_peer_slot="unauthorized",
        )
