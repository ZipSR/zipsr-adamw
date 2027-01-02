# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_track_d_muon_asm_fused, test_muon_asm_clamp_and_ortho_tight)."""
from __future__ import annotations

# --- consolidated from test_track_d_muon_asm_fused.py ---
import ast
import math
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw.distributed.fsdp2_controller import FSDP2StepInBackwardController
from zipsr_adamw.distributed.moe_expert_pager import MoeExpertPager
from zipsr_adamw.integrations import muon_asm as asm_mod
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_int8_triton import _muon_bf16_sr_writeback_ref
from zipsr_adamw.integrations.muon_ops import (
    _resolve_rms_matched_eff_lr,
    flush_muon_moe3d_lazy_entry,
)


class _TinyNet(nn.Module):
    def __init__(self, *, zero_init: bool = False, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 16)
        self.w1 = nn.Parameter(
            torch.zeros((16, 32), dtype=dtype)
            if zero_init
            else torch.randn((16, 32), dtype=dtype) * 0.1
        )
        self.w2 = nn.Parameter(torch.randn((32, 16), dtype=dtype) * 0.1)
        self.norm = nn.LayerNorm(16)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.norm((self.embed(ids).to(self.w1.dtype) @ self.w1) @ self.w2)


class _SimpleExtMuon:
    def __init__(self, groups: list[dict]) -> None:
        self.param_groups = groups
        self.state: dict = {}

    def step(self) -> None:
        return None

    def zero_grad(self, set_to_none: bool = True) -> None:
        del set_to_none

    def state_dict(self) -> dict:
        return {"state": {}, "param_groups": []}

    def load_state_dict(self, sd: dict) -> None:
        del sd


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_hsdp_worker(rank: int, world_size: int, port: int, out_q: object) -> None:
    dist.init_process_group(
        backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor import DTensor, Replicate, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (world_size,))
        p_sh = DTensor.from_local(torch.full((2, 2), float(rank + 1)), mesh, [Shard(0)])
        p_rp = DTensor.from_local(torch.full((2, 2), 5.0), mesh, [Replicate()])
        loc_v = torch.tensor([float(rank + 1), 5.0], dtype=torch.float32)
        glb_v = torch.zeros_like(loc_v)
        asm_mod.packed_shard_sum_all_reduce(loc_v, glb_v, [p_sh, p_rp])
        # Shard slot sums (1 + 2 = 3); Replicate slot stays 5 (never doubled to 10).
        hsdp_ok = torch.allclose(glb_v, torch.tensor([3.0, 5.0]))

        # Real FSDP2StepInBackwardController.finish_step invokes _sync_asm_w_sq_all_reduce.
        torch.manual_seed(77)
        lin = nn.Linear(8, 8, bias=False)
        fully_shard(lin)
        opt = MuonWithZipSRAux(
            lin, muon_lr=0.02, muon_weight_mode="fp32", promote_dtypes=False, use_triton=False
        )
        opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
        opt.state_format = "subclass"  # type: ignore[attr-defined]
        hits = 0
        orig_sync = opt._sync_asm_w_sq_all_reduce

        def _counted_sync() -> None:
            nonlocal hits
            hits += 1
            orig_sync()

        opt._sync_asm_w_sq_all_reduce = _counted_sync  # type: ignore[method-assign]
        ctrl = FSDP2StepInBackwardController(lin, opt, clip_mode="none")
        ctrl._step_enabled = True
        ctrl._stepped_this_iter.add(id(next(lin.parameters())))
        res = ctrl.finish_step()
        out_q.put((rank, bool(hsdp_ok), hits, int(res["stepped_params"]), glb_v.tolist()))  # type: ignore[attr-defined]
    finally:
        dist.destroy_process_group()


def test_default_off_0bit_parity_and_direct_init_rejected() -> None:
    torch.manual_seed(11)
    m_ref = _TinyNet()
    m_chk = _TinyNet()
    m_chk.load_state_dict(m_ref.state_dict())
    opt_ref = MuonWithZipSRAux(m_ref, muon_lr=0.02, aux_lr=1e-3, use_triton=False, muon_weight_mode="bf16_sr")
    opt_chk = MuonWithZipSRAux(m_chk, muon_lr=0.02, aux_lr=1e-3, use_triton=False, muon_weight_mode="bf16_sr")
    assert opt_ref.muon_adjust_lr_mode == "match_shape"
    opt_chk.configure_asm("asm_const", theta_peak=0.01)
    opt_chk.configure_asm("off")
    assert opt_chk.muon_adjust_lr_mode == "match_shape"
    for _ in range(2):
        g1 = torch.randn_like(m_ref.w1) * 0.05
        g2 = torch.randn_like(m_ref.w2) * 0.05
        m_ref.w1.grad, m_chk.w1.grad = g1.clone(), g1.clone()
        m_ref.w2.grad, m_chk.w2.grad = g2.clone(), g2.clone()
        opt_ref.step()
        opt_chk.step()
    assert torch.equal(m_ref.w1, m_chk.w1)
    assert torch.equal(m_ref.w2, m_chk.w2)
    with pytest.raises(ValueError, match="configure_asm"):
        MuonWithZipSRAux(_TinyNet(), muon_adjust_lr_mode="asm_const", use_triton=False)
    with pytest.raises(ValueError, match="configure_asm"):
        MuonWithZipSRAux(_TinyNet(), muon_adjust_lr_mode="asm_decay", use_triton=False)


def test_fail_closed_validation_matrix() -> None:
    opt = MuonWithZipSRAux(_TinyNet(), muon_lr=0.02, use_triton=False)
    bad_calls = [
        dict(mode="asm_const", theta_peak=None),
        dict(mode="asm_const", theta_peak="auto"),
        dict(mode="asm_const", theta_peak=0.0),
        dict(mode="asm_const", theta_peak=1.0),
        dict(mode="asm_const", theta_peak=-0.01),
        dict(mode="asm_const", theta_peak=float("nan")),
        dict(mode="asm_const", theta_peak=float("inf")),
        dict(mode="asm_const", theta_peak=True),
        dict(mode="asm_const", theta_peak=0.01, sub_ulp_stride=4),
        dict(mode="asm_const", theta_peak=0.01, sub_ulp_stride=True),
        dict(mode="asm_const", theta_peak=0.01, decay_power=0.2),
        dict(mode="asm_decay", theta_peak=0.01, decay_power=0.0),
        dict(mode="asm_decay", theta_peak=0.01, decay_power=1.2),
        dict(mode="asm_decay", theta_peak=0.01, decay_power=0.5, t_pivot=0),
        dict(mode="asm_decay", theta_peak=0.01, decay_power=0.5, t_pivot=False),
        dict(mode="asm_const", theta_peak=0.01, lr_peak=0.0),
        dict(mode="asm_const", theta_peak=0.01, lr_peak=float("nan")),
        dict(mode="asm_const", theta_peak=0.01, lr_peak=True),
        dict(mode="off", theta_peak=0.01),
        dict(mode="bad_mode", theta_peak=0.01),
    ]
    for kw in bad_calls:
        with pytest.raises(ValueError):
            opt.configure_asm(**kw)

    opt_zero = MuonWithZipSRAux(_TinyNet(), muon_lr=0.0, use_triton=False)
    with pytest.raises(ValueError, match="asm_lr_peak"):
        opt_zero.configure_asm("asm_const", theta_peak=0.01)
    opt_zero.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
    assert opt_zero._asm.cfg is not None and opt_zero._asm.cfg["lr_peak"] == 0.02

    opt_ext = MuonWithZipSRAux(
        _TinyNet(), muon_lr=0.02, use_triton=False, muon_optimizer_factory=_SimpleExtMuon
    )
    with pytest.raises(ValueError, match="external_muon"):
        opt_ext.configure_asm("asm_const", theta_peak=0.01)


def test_zero_init_fallback_y_zero_guard_and_wd_isolation() -> None:
    torch.manual_seed(23)
    net = _TinyNet(zero_init=True, dtype=torch.float32)
    opt = MuonWithZipSRAux(
        net, muon_lr=0.02, weight_decay=0.1, muon_weight_mode="fp32",
        promote_dtypes=False, use_triton=False,
    )
    opt.configure_asm("asm_const", theta_peak=0.006, lr_peak=0.02)
    net.w1.grad = torch.randn_like(net.w1) * 0.2
    net.w2.grad = torch.randn_like(net.w2) * 0.2
    opt.step()
    assert float(net.w1.detach().abs().sum().item()) > 0.0
    assert opt._asm.w_sq_local is not None
    assert torch.allclose(opt._asm.w_sq_local[0], net.w1.detach().square().sum(), rtol=1e-5, atol=1e-6)
    assert torch.allclose(opt._asm.w_sq_local[1], net.w2.detach().square().sum(), rtol=1e-5, atol=1e-6)

    net.w1.grad = torch.randn_like(net.w1) * 0.2
    net.w2.grad = torch.randn_like(net.w2) * 0.2
    opt.step()
    assert opt._asm.eff_lr_vec is not None and float(opt._asm.eff_lr_vec[1].item()) > 0.0
    assert torch.allclose(opt._asm.w_sq_local[1], net.w2.detach().square().sum(), rtol=1e-5, atol=1e-6)

    net_z = _TinyNet(dtype=torch.float32)
    w1_init = net_z.w1.detach().clone()
    opt_z = MuonWithZipSRAux(
        net_z, muon_lr=0.02, weight_decay=0.5, muon_weight_mode="fp32",
        promote_dtypes=False, use_triton=False,
    )
    opt_z.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
    net_z.w1.grad = torch.zeros_like(net_z.w1)
    opt_z.step()
    assert opt_z._asm.eff_lr_vec is not None and float(opt_z._asm.eff_lr_vec[0].item()) == 0.0
    assert torch.allclose(net_z.w1.detach(), w1_init * (1.0 - 0.02 * 0.5), rtol=1e-6, atol=1e-7)
    assert opt_z._asm.cfg is not None
    assert math.isclose(
        _resolve_rms_matched_eff_lr(0.02, 16, 32, 0.2),
        float(asm_mod.resolve_asm_eff_lr_scalar(opt_z._asm.cfg, 0.02, 1, 16, 32, 0.0, 0.2)),
        rel_tol=1e-7,
    )


def test_asm_decay_bf16_sr_normuon_and_noop_preservation() -> None:
    torch.manual_seed(31)
    net = _TinyNet(dtype=torch.bfloat16)
    opt = MuonWithZipSRAux(
        net, muon_lr=0.02, weight_decay=0.05, muon_weight_mode="bf16_sr",
        use_normuon=True, use_triton=False,
    )
    opt.configure_asm("asm_decay", theta_peak=0.01, decay_power=0.5, t_pivot=1, lr_peak=0.02)
    for _ in range(2):
        net.w1.grad = torch.randn_like(net.w1) * 0.1
        net.w2.grad = torch.randn_like(net.w2) * 0.1
        opt.step()
    assert opt._asm.w_sq_local is not None and opt._asm.cfg is not None
    assert torch.allclose(opt._asm.w_sq_local[0], net.w1.detach().float().square().sum(), rtol=1e-5, atol=1e-6)
    assert torch.allclose(opt._asm.w_sq_local[1], net.w2.detach().float().square().sum(), rtol=1e-5, atol=1e-6)

    o_dummy = [torch.randn((16, 32)) * 0.5]
    vec = asm_mod.compute_asm_eff_lr_vec_device(
        opt._asm.cfg, 4, [net.w1], o_dummy, [0.01], opt._asm.w_sq_local[:1],
    )
    r_w = math.sqrt(float(opt._asm.w_sq_local[0].item()) / float(net.w1.numel()))
    r_y = float(o_dummy[0].square().mean().sqrt().item())
    exp = 0.01 * (0.01 / 0.02) * (4.0 ** -0.5) * (r_w / r_y)
    assert math.isclose(float(vec[0].item()), exp, rel_tol=1e-5)

    w1_snap = net.w1.detach().clone()
    wsq_snap = opt._asm.w_sq_local.clone()
    opt.param_groups[0]["lr"] = 0.0
    net.w1.grad = torch.randn_like(net.w1) * 0.1
    opt.step()
    assert torch.equal(net.w1.detach(), w1_snap)
    assert torch.equal(opt._asm.w_sq_local, wsq_snap)


def test_version_drift_invalidation_load_state_dict_and_add_group() -> None:
    torch.manual_seed(41)
    net = _TinyNet(dtype=torch.bfloat16)
    opt = MuonWithZipSRAux(net, muon_lr=0.02, muon_weight_mode="bf16_sr", use_triton=False)
    opt.configure_asm("asm_const", theta_peak=0.008, lr_peak=0.02)
    net.w1.grad = torch.randn_like(net.w1) * 0.1
    net.w2.grad = torch.randn_like(net.w2) * 0.1
    opt.step()
    sd = opt.state_dict()
    assert sd["zipsr_muon_meta"]["muon_adjust_lr_mode"] == "asm_const"
    assert sd["zipsr_muon_meta"]["asm_theta_peak"] == 0.008

    with torch.no_grad():
        net.w1.mul_(2.0)
    expected_sq = float(net.w1.detach().float().square().sum().item())
    opt._asm.refresh_stale([(opt._muon_groups[0], 0, net.w1, net.w1)])
    assert opt._asm.w_sq_local is not None
    assert math.isclose(float(opt._asm.w_sq_local[0].item()), expected_sq, rel_tol=1e-5)

    opt.invalidate_asm_norm_cache([net.w1])
    assert opt._asm.valid[0] is False and opt._asm.valid[1] is True

    opt.load_state_dict(sd)
    assert not any(opt._asm.valid)
    bad_sd = {**sd, "zipsr_muon_meta": {**sd["zipsr_muon_meta"], "asm_theta_peak": 0.02}}
    with pytest.raises(ValueError, match="ASM mismatch"):
        opt.load_state_dict(bad_sd)

    extra = nn.Parameter(torch.randn((8, 16), dtype=torch.bfloat16) * 0.1)
    opt.add_param_group({"params": [extra], "is_muon": True, "param_names": ["extra"]})
    assert opt._asm.slot_map == {}
    extra.grad = torch.randn_like(extra) * 0.1
    opt.step()
    assert len(opt._asm.slot_map) == 3


def test_real_gloo_hsdp_no_double_count_and_fsdp2_controller() -> None:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_gloo_hsdp_worker, args=(2, port, out_q), nprocs=2, join=True)
    rows = [out_q.get(timeout=10) for _ in range(2)]
    assert len(rows) == 2
    for rank, hsdp_ok, hits, stepped, glb_vals in rows:
        assert hsdp_ok is True, f"rank={rank} glb_vals={glb_vals}"
        assert hits >= 1, f"rank={rank} sync_asm not called"
        assert stepped >= 1


def test_lazy_moe3d_asm_pager_callback_writeback_ref_and_zero_item() -> None:
    torch.manual_seed(53)
    net = _TinyNet(dtype=torch.float32)
    opt = MuonWithZipSRAux(net, muon_lr=0.02, weight_decay=0.1, promote_dtypes=False, use_triton=False)
    opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
    opt.enable_lazy_moe3d(True)
    w3d = nn.Parameter(torch.randn((4, 8, 8), dtype=torch.float32) * 0.2)
    g0 = torch.zeros_like(w3d)
    g0[0] = torch.randn((8, 8)) * 0.1
    assert opt.step_moe3d_lazy(w3d, g0) == 1
    entry = opt._lazy_moe3d_entries[id(w3d)][1]
    assert entry["w_sq_valid"][0] is True and entry["w_sq_valid"][1] is False
    assert torch.allclose(entry["w_sq_sum"][0], w3d[0].detach().square().sum(), rtol=1e-5, atol=1e-6)

    g1 = torch.zeros_like(w3d)
    g1[1] = torch.randn((8, 8)) * 0.1
    assert opt.step_moe3d_lazy(w3d, g1) == 1
    assert flush_muon_moe3d_lazy_entry(w3d, entry) >= 1
    assert torch.allclose(entry["w_sq_sum"][0], w3d[0].detach().square().sum(), rtol=1e-5, atol=1e-6)

    class _MoeToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.randn((2, 8, 8), dtype=torch.float32))

    pager = MoeExpertPager(_MoeToy(), hot_expert_slots_per_layer=1, use_pinned_mem=False)
    events: list[tuple[str, int]] = []
    pager.set_asm_invalidate_callback(lambda nm, eid: events.append((nm, eid)))
    pager.commit_backward_grads(0, {0: torch.ones((8, 8))})
    pager.flush_dirty_experts(clear_grads=False)
    assert ("experts", 0) in events
    events.clear()
    pager.step_lazy_schedule(0, [0], 0.02, 0.1)
    pager.flush_lazy_experts()
    assert ("experts", 1) in events
    pager.close()

    wb_p = torch.randn((16, 16), dtype=torch.bfloat16)
    wb_o = torch.randn((16, 16), dtype=torch.bfloat16)
    w_sq_buf = torch.zeros((2,), dtype=torch.float32)
    eff_buf = torch.tensor([0.0, 0.01], dtype=torch.float32)
    _muon_bf16_sr_writeback_ref(
        wb_p, wb_o, lr=0.02, eff_lr=0.0, weight_decay=0.1, base_seed=7, step_counter=1,
        w_sq_sum_buf=w_sq_buf, w_sq_sum_slot=1, eff_lr_buf=eff_buf,
    )
    assert torch.allclose(w_sq_buf[1], wb_p.float().square().sum(), rtol=1e-5, atol=1e-6)

    tree = ast.parse(Path(asm_mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "compute_asm_eff_lr_vec_device":
            item_calls = [
                n for n in ast.walk(node)
                if isinstance(n, ast.Attribute) and n.attr == "item"
            ]
            assert item_calls == [], f"Unexpected .item() inside compute_asm_eff_lr_vec_device: {item_calls}"

# --- consolidated from test_muon_asm_clamp_and_ortho_tight.py ---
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
