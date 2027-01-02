# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU behavioral tests exercising core, sync, runtime, cli, muon, and helper contracts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.cli import export_delta as export_delta_cli
from zipsr_adamw.core import config as cfg_mod, primitives as prim_mod, schema as schema_mod, state_ops
from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.distributed import layer_pager_hooks as lph
from zipsr_adamw.integrations import muon_damped_polar as mdp, muon_ops
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.kernels import dispatch as disp_mod, dispatch_epilogue as disp_ep, epilogue_delta_ema as ede, plugin_api, triton_moe3d as moe3d
from zipsr_adamw.monitor import ZipSRMonitor
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime import epilogue_plugins as ep_plug, presets as presets_mod
from zipsr_adamw.runtime.ema import schedules as ema_sched
from zipsr_adamw.runtime.grad_pipeline import GradPipeline, _validate_grad_pipeline_args
from zipsr_adamw.runtime.host_dma_arena import SlabSlot
from zipsr_adamw.sync import checkpoint_io as ckpt_io, rollout_verify as rv
from zipsr_adamw.sync.bridges import AnchorFullSyncRequired
from zipsr_adamw.sync.delta_artifact import export_delta
from zipsr_adamw.sync.ring_slice_table import ExpertSliceGuard, SLICE_GUARD_FENCED, SLICE_GUARD_OPEN, SliceGuardTable


def test_muon_damped_polar_validation_and_state_lifecycle() -> None:
    assert mdp.validate_normuon_mode_config("bi_pre", rel_floor=0.05, max_gain=2.5) == ("bi_pre", 0.05, 2.5)
    for bad_kw in (
        {"mode": "bogus"}, {"mode": "bi_pre", "rel_floor": True}, {"mode": "bi_pre", "rel_floor": float("nan")},
        {"mode": "bi_pre", "rel_floor": 0.001}, {"mode": "bi_pre", "max_gain": 0.5}, {"mode": "bi_pre", "ortho_precond": "aurora_diag"},
    ):
        with pytest.raises(ValueError):
            mdp.validate_normuon_mode_config(**bad_kw)  # type: ignore[arg-type]
    assert mdp.compute_bi_normuon_extra_bytes_per_param(4, 8, v_dtype=torch.float32) == pytest.approx(1.5)
    assert mdp.compute_bi_normuon_extra_bytes_per_param(4, 8, v_dtype=torch.bfloat16) == pytest.approx(0.75)
    mat = torch.tensor([[1.0, 2.0, 3.0, 4.0], [10.0, 0.1, 0.1, 0.1]])
    out0, vr0, vc0 = mdp.apply_clamped_muon2f_pre_ortho(mat, None, None, beta2=0.9, v_dtype=torch.float32)
    out1, _vr1, vc1 = mdp.apply_clamped_muon2f_pre_ortho(mat, vr0, vc0, beta2=0.9, v_dtype=torch.bfloat16)
    assert out0.shape == mat.shape and out1.shape == mat.shape and vr0.dtype == torch.float32 and vc1.dtype == torch.bfloat16
    model = nn.Sequential(nn.Linear(128, 4, bias=False))
    real_muon = MuonWithZipSRAux(model, muon_lr=0.01, use_triton=False, muon_momentum_mode="int8_block128")
    p, g = model[0].weight, torch.randn(4, 128)
    ctrl = mdp.MuonBiPreState(use_normuon=False)
    ctrl.configure_normuon(real_muon, "bi_pre", beta2=0.9, rel_floor=0.02, max_gain=3.0, dtype="float32")
    assert ctrl.uses_custom_prepare() and real_muon.use_normuon is False
    upd, step_n = ctrl.prepare_entry(real_muon, p, g, 0.9, True)
    assert upd.shape == g.shape and step_n == 1 and "muon2f_v_row" in real_muon.muon_state[p]
    real_muon_fp32 = MuonWithZipSRAux(model, muon_lr=0.01, use_triton=False, muon_momentum_mode="fp32")
    ctrl_fp32 = mdp.MuonBiPreState(use_normuon=False)
    ctrl_fp32.configure_normuon(real_muon_fp32, "bi_pre", beta2=0.9, rel_floor=0.02, max_gain=3.0, dtype="float32")
    upd2, step_n2 = ctrl_fp32.prepare_entry(real_muon_fp32, p, g, 0.9, False)
    assert upd2.shape == g.shape and step_n2 >= 1 and ctrl.build_meta() == {"normuon_mode": "bi_pre"}
    ctrl.validate_meta({"normuon_mode": "bi_pre"})
    for fn, args, msg in (
        (ctrl.validate_meta, ({"normuon_mode": "none"},), "mismatch"),
        (ctrl.configure_normuon, (real_muon, "bi_pre"), "beta2"),
    ):
        with pytest.raises(ValueError, match=msg):
            fn(*args, **({"beta2": 1.0} if msg == "beta2" else {}))
    with pytest.raises(ValueError, match="dtype"):
        ctrl.configure_normuon(real_muon, "bi_pre", dtype="float16")


def test_checkpoint_io_bundles_energy_and_streaming_paths(tmp_path: Path) -> None:
    t_a = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    pt_path, raw_pt, bad_pt = tmp_path / "bundle.pt", tmp_path / "model.pt", tmp_path / "bad.pt"
    ckpt_io._save_tensor_bundle({"w": t_a}, pt_path, {"ver": "1"})
    loaded_t, loaded_md = ckpt_io._load_tensor_bundle(pt_path)
    assert torch.equal(loaded_t["w"], t_a) and loaded_md == {"ver": "1"}
    torch.save({"w": t_a}, raw_pt)
    torch.save([1, 2, 3], bad_pt)
    rt, rmd = ckpt_io._load_tensor_bundle(raw_pt)
    assert torch.equal(rt["w"], t_a) and rmd == {} and torch.equal(ckpt_io.load_state_dict_source(tmp_path)["w"], t_a)
    for fn, arg, exc in (
        (ckpt_io.load_state_dict_source, bad_pt, TypeError),
        (ckpt_io._load_tensor_bundle, bad_pt, TypeError),
        (ckpt_io.load_state_dict_source, tmp_path / "missing.pt", FileNotFoundError),
    ):
        with pytest.raises(exc):
            fn(arg)
    empty_dir, bad_idx_dir = tmp_path / "empty_dir", tmp_path / "bad_idx"
    empty_dir.mkdir()
    bad_idx_dir.mkdir()
    (bad_idx_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": [1]}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        ckpt_io.load_state_dict_source(empty_dir)
    for fn in (ckpt_io.load_state_dict_source, ckpt_io._collect_streaming_st_files):
        with pytest.raises(ValueError, match="weight_map"):
            fn(bad_idx_dir)
    assert ckpt_io._collect_streaming_st_files(empty_dir) == []
    assert ckpt_io._collect_streaming_st_files(tmp_path / "foo.safetensors") == [tmp_path / "foo.safetensors"]
    assert ckpt_io._weighted_energy_avg([0.0], [("a", 0.5, 1.0, 2.0, 1.0)]) == 1.0
    assert ckpt_io._compute_global_energy([("a", 0.5, 1.0, 0.0, 0.0)]) == 1.0
    assert ckpt_io._compute_global_energy([("a", 0.5, float("nan"), 1.0, float("inf"))]) == pytest.approx(0.5)
    assert ckpt_io._compute_global_energy([("a", 0.8, 1.0, 0.0, 2.0)]) == pytest.approx(0.8)
    assert ckpt_io._aggregate_energy_metrics([])["energy_severity"] == "PASS"
    agg = ckpt_io._aggregate_energy_metrics([("k1", 0.9, 9.0, 10.0, 3.1), ("k2", 0.7, 7.0, 10.0, 3.1)])
    assert agg["min_layer_energy_key"] == "k2" and len(agg["worst_layers_top5"]) == 2
    with ckpt_io._open_streaming_source({"w": t_a}) as view:
        assert "w" in view and view.keys() == ["w"] and view.get_shape("w") == (2, 4) and torch.equal(view.get_tensor("w"), t_a)
    with ckpt_io._open_streaming_source(raw_pt) as view_pt:
        assert "w" in view_pt and view_pt.get_shape("w") == (2, 4)
    with pytest.raises(FileNotFoundError), ckpt_io._open_streaming_source(tmp_path / "nope.pt"):
        pass


def test_grad_pipeline_export_delta_cli_and_state_ops(tmp_path: Path) -> None:
    model = nn.Linear(4, 4, bias=False)
    opt = ZipSRAdamW(model, lr=1e-2, use_triton=False, warn_untagged_params=False)
    opt_c = ZipSRAdamW(model, lr=1e-2, use_triton=False, warn_untagged_params=False)
    opt_c._step_controller = object()
    for args in (
        ("bad", "single", 1, opt, 1.0, {}), ("native", "bad", 1, opt, 1.0, {}), ("native", "single", 0, opt, 1.0, {}),
        ("native", "single", 1, opt_c, 1.0, {}), ("step_in_backward", "ddp", 1, opt, None, {}),
        ("transient_fp32", "fsdp2", 1, opt, 1.0, {}), ("step_in_backward", "fsdp2", 1, opt, 1.0, {}),
    ):
        with pytest.raises(ValueError):
            _validate_grad_pipeline_args(*args)
    pipe = GradPipeline(model, opt, accum_mode="native", dist_mode="single", grad_accum_steps=1, max_grad_norm=1.0)
    assert pipe.backend is not None and pipe.detached is False
    pipe.register_post_accumulate_grad_hook(model.weight, lambda _t: None)
    pipe.detach()
    pipe.detach()
    assert pipe.detached is True
    with pytest.raises(RuntimeError):
        pipe.register_post_accumulate_grad_hook(model.weight, lambda _t: None)
    with pytest.raises(RuntimeError):
        pipe.step()

    w_base = torch.zeros(16, 16, dtype=torch.float32)
    w_ft = w_base.clone()
    w_ft[0, 0] = 0.5
    base_p, ft_p, delta_p, merged_p = tmp_path / "b.pt", tmp_path / "f.pt", tmp_path / "d.safetensors", tmp_path / "m.pt"
    torch.save({"layer.weight": w_base}, base_p)
    torch.save({"layer.weight": w_ft}, ft_p)
    export_delta(base_p, ft_p, delta_p, fmt="zdr2-safetensors")
    assert export_delta_cli.main(["--apply", "--base", str(base_p), "--delta", str(delta_p), "--out", str(merged_p)]) == 0 and merged_p.is_file()
    assert list(dict(export_delta_cli._DictModule({"layer.weight": w_base}).named_parameters()).keys()) == ["layer.weight"]
    for cli_args in (["--base", str(base_p)], ["--apply", "--base", str(base_p)]):
        with pytest.raises(SystemExit):
            export_delta_cli.main(cli_args)

    assert state_ops._resolve_view_shape(128, (2, -1)) == torch.Size((2, 64))
    assert state_ops._resolve_view_shape(0, (0, -1)) == torch.Size((0, 0))
    for numel, sh in ((128, (-1, -1)), (128, (-2, 64)), (128, (0, -1)), (128, (3, -1)), (128, (4, 4))):
        with pytest.raises(ValueError):
            state_ops._resolve_view_shape(numel, sh)
    src = torch.arange(128, dtype=torch.float32).reshape(2, 64)
    q = ZipSRState4Bit.from_float(src, kind="nf4", block_size=64, dtype=torch.float32)
    assert isinstance(torch.empty_like(q), ZipSRState4Bit) and isinstance(q.new_empty((2, 64)), ZipSRState4Bit)
    assert not isinstance(q.new_empty((3, 5)), ZipSRState4Bit) and torch.cat([q, q], dim=0).shape == (4, 64)
    assert isinstance(torch.cat([q, q], dim=1), ZipSRState4Bit) and not isinstance(torch.cat([q, src], dim=0), ZipSRState4Bit)
    with pytest.raises(ValueError, match="non-empty"):
        torch.cat([])
    assert torch.lerp(q, src, 0.5).shape == src.shape


def test_schema_muon_ops_delta_and_moe3d_helpers() -> None:
    bad_q = ZipSRState4Bit.from_float(torch.zeros(64), kind="nf4", block_size=64, dtype=torch.float32)
    bad_q.scale = bad_q.scale.to(torch.float16)
    with pytest.raises(ValueError, match="internal dtypes"):
        schema_mod._validate_one_state_entry(0, "m_q", bad_q)
    with pytest.raises(ValueError, match="Non-DCP-safe"):
        schema_mod._pack_one_serialized_state(0, {"bad": object()}, 1, {}, {})
    shapes_out: dict[str, list[int]] = {}
    packed = schema_mod._pack_one_serialized_state(
        0, {"ema_grad_norm": torch.tensor(1.0), "param_shape": (4, 8), "m_q": torch.zeros(16, dtype=torch.uint8)}, 2, {}, shapes_out,
    )
    assert packed is not None and packed["ema_world_size"] == 2 and "param_shape" not in packed and shapes_out["0"] == [4, 8]
    assert schema_mod._scan_dcp_stripped_meta("not_a_dict", "nf4") is None
    with pytest.raises(ValueError, match="lacks m_codebook"):
        schema_mod._scan_dcp_stripped_meta({0: {"m_q": torch.zeros(8, dtype=torch.uint8)}}, "int4")
    q_nf4 = ZipSRState4Bit.from_float(torch.zeros(64), kind="nf4", block_size=64, dtype=torch.float32)
    assert schema_mod._scan_dcp_stripped_meta({0: {"ema_world_size": 4, "m_q": q_nf4}}, "nf4") == 4
    assert schema_mod._resolve_empty_logical_shape(0, {}, (2, 4), ()) == (2, 4)
    assert schema_mod._resolve_empty_logical_shape(0, {"param_shape": (3, 5)}, None, ()) == (3, 5)
    assert schema_mod._resolve_empty_logical_shape(0, {}, None, (4, 6)) == (4, 6)
    with pytest.raises(ValueError, match="Missing logical shape"):
        schema_mod._resolve_empty_logical_shape(0, {}, None, ())
    for k, t, st, sh, ne, bs in (
        ("ema_grad_norm", torch.zeros(2), {}, (4,), 4, 128), ("expert_steps", torch.zeros(1, dtype=torch.int64), {"expert_steps": 1}, (2, 4, 4), 32, 16),
        ("m_q", torch.zeros(1, dtype=torch.uint8), {"expert_steps": 1}, (2, 8, 8), 128, 64), ("m_q", torch.zeros(1, dtype=torch.uint8), {}, (4, 8), 32, 16),
        ("m_scale", torch.zeros(1), {}, (4, 8), 32, 16), ("kahan_i8", torch.zeros(1, dtype=torch.int8), {}, (4, 8), 32, 16),
        ("exp_avg", torch.zeros(2, 2), {}, (4, 8), 32, 16), ("v_row", torch.zeros(2), {}, (4, 8), 32, 16), ("m_q_i8", torch.zeros(2, 2, dtype=torch.int8), {}, (4, 8), 32, 16),
    ):
        with pytest.raises(ValueError):
            schema_mod._validate_loaded_plain_state_shape(k, t, 0, st, sh, ne, bs)

    p = nn.Parameter(torch.zeros(4, 128, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="non-2D"):
        muon_ops.convert_loaded_muon_entry(p, {"momentum_buffer": torch.zeros(8)}, momentum_mode="int8_block128", scale_dtype="fp32")
    st_i8 = muon_ops.convert_loaded_muon_entry(p, {"momentum_buffer": torch.randn(4, 128), "step": 3}, momentum_mode="int8_block128", scale_dtype="fp32")
    st_e8 = muon_ops.convert_loaded_muon_entry(p, st_i8, momentum_mode="int8_block128", scale_dtype="e8m0")
    assert st_e8["m_scale"].dtype == torch.uint8 and muon_ops.convert_loaded_muon_entry(p, st_e8, momentum_mode="int8_block128", scale_dtype="fp32")["m_scale"].dtype == torch.float32
    assert muon_ops.convert_loaded_muon_entry(p, st_e8, momentum_mode="fp32", scale_dtype="fp32")["momentum_buffer"].shape == (4, 128)
    ede._validate_mt_delta_spans((0,), (0,), 4)
    for offs, caps, total in (((-1,), (4,), 4), ((0,), (-1,), 4), ((0,), (8,), 4), ((0, 2), (4, 4), 8)):
        with pytest.raises(ValueError):
            ede._validate_mt_delta_spans(offs, caps, total)
    assert moe3d.plan_lazy_wd_catchup_grid(4, 512, block=256) == (2, 4)
    db = ede.DeltaBuffers(torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.uint16), torch.tensor([2], dtype=torch.int32), torch.tensor([1], dtype=torch.int32), 4, cnt_b_u8=torch.ones(2, dtype=torch.uint8))
    assert db.read_count_and_overflow() == (2, True) and ede.pack_delta_descriptor(db) is ede.pack_delta_descriptor(db)
    db.reset()
    assert db.read_count_and_overflow() == (0, False) and int(db.cnt_b_u8.sum().item()) == 0 and ede._ptr_to_i64((1 << 63) + 16) == -(1 << 63) + 16  # type: ignore[union-attr]

    dev = torch.device("cpu")
    dummies = moe3d._get_moe3d_dummy_tensors(dev)
    lr_t = moe3d._get_moe3d_lr_tensor(dev, 1e-3)
    assert dummies is moe3d._get_moe3d_dummy_tensors(dev) and lr_t is moe3d._get_moe3d_lr_tensor(dev, 1e-3)
    assert torch.equal(moe3d._get_moe3d_lr_tensor(dev, lr_t), lr_t) and moe3d._get_moe3d_lr_tensor(dev, torch.tensor([2e-3], dtype=torch.float64)).ndim == 0
    base_kw: dict[str, object] = {"cap": False, "lr": 1e-3, "sparse": False, "eid_map": None, "mask": None, "lazy": False, "lr_scale": None}
    st_empty: dict[str, object] = {"step": 2}
    st_cap: dict[str, object] = {"step": 1}
    p_empty = torch.zeros(0, 4, 4)
    assert moe3d._moe3d_validate_and_check_empty(p_empty, p_empty, st_empty, base_kw) is None and st_empty["step"] == 3
    assert moe3d._moe3d_validate_and_check_empty(p_empty, p_empty, st_cap, {**base_kw, "cap": True}) is None and int(st_cap["step"].item()) == 2  # type: ignore[attr-defined]
    for pp, gg, kw, pat in (
        (torch.zeros(2, 4, 4), torch.zeros(2, 4, 4), {**base_kw, "cap": True, "sparse": True}, "sparse_pg_indexing"),
        (torch.zeros(2, 4, 4), torch.zeros(3, 4, 4), base_kw, "shape mismatch"),
        (torch.zeros(2, 4, 4), torch.zeros(2, 2, 2), {**base_kw, "sparse": True}, "expert_numel mismatch"),
    ):
        with pytest.raises(ValueError, match=pat):
            moe3d._moe3d_validate_and_check_empty(pp, gg, {}, kw)
    assert bool(moe3d._moe3d_eval_lr_guard(None, 1e-3, torch.tensor(0.5), dev)[1].item()) is True
    assert bool(moe3d._moe3d_eval_lr_guard(None, -1.0, torch.tensor(1.0), dev)[1].item()) is False
    st_m: dict[str, object] = {"expert_steps": torch.zeros(2, dtype=torch.int64)}
    g = torch.zeros(2, 4, 4)
    g[1, 0, 0] = 1.0
    assert moe3d._moe3d_prep_mask_and_steps(st_m, g, dev, 2, False, dummies, {**base_kw, "lazy": True})[0].tolist() == [0, 1]
    assert moe3d._moe3d_prep_mask_and_steps(st_m, g, dev, 2, True, dummies, {**base_kw, "lr_scale": torch.tensor(0.5)})[1] is True
    assert moe3d._moe3d_prep_mask_and_steps(st_m, g, dev, 2, False, dummies, {**base_kw, "mask": torch.tensor([1, 0], dtype=torch.uint8), "lr_scale": 0.25})[0].tolist() == [1, 0]


def test_dispatch_rollout_slab_and_guard_helpers() -> None:
    dev = torch.device("cpu")
    real_opt = ZipSRAdamW(nn.Linear(4, 4, bias=False), lr=1e-2, use_triton=False, warn_untagged_params=False)
    assert float(disp_mod._fill_plugin_scalars(real_opt, dev, "k", lr=1e-2, prev_step_val=0, b1=0.9, b2=0.999, capturable=False)[0].item()) == pytest.approx(1e-2)  # type: ignore[index]
    assert disp_mod._fill_plugin_scalars(real_opt, dev, "k", lr=float("nan"), prev_step_val=0, b1=0.9, b2=0.999, capturable=False) is None
    assert bool(disp_mod._fill_plugin_scalars(real_opt, dev, "kc", lr=torch.tensor(2e-3), prev_step_val=torch.tensor(1.0), b1=0.9, b2=0.99, capturable=True)[4].item()) is True  # type: ignore[index,union-attr]
    tgt_bf, stu_f, tk = torch.ones(64, dtype=torch.bfloat16), torch.full((64,), 2.0), torch.zeros(64, dtype=torch.int8)
    disp_ep._apply_target_ema_bf16_kahan(tgt_bf, tk, stu_f, tgt_bf.float(), torch.tensor(0.5), torch.tensor(True))
    disp_ep._apply_target_ema_bf16(real_opt, stu_f, ep_plug.TargetEMAEpilogueTarget(stu_f, tgt_bf, torch.tensor(0.5), target_mode="bf16_sr"), tgt_bf, stu_f, torch.tensor(0.5), torch.tensor(True))
    st_packed: dict[str, object] = {"step": 0, "m_q": torch.zeros(128, dtype=torch.uint8), "m_scale": torch.ones(2), "v_q": torch.zeros(128, dtype=torch.uint8), "v_scale": torch.ones(2)}
    tgt_fp32 = torch.zeros(16, 16)
    ep_plug.step_target_ema_eager(torch.ones(16, 16), torch.full((16, 16), 0.1), tgt_fp32, st_packed, tau=0.5, lr=1e-2, weight_decay=0.0)
    assert float(tgt_fp32.abs().sum().item()) > 0.0 and any(b.name == "triton" for b in plugin_api.discover_kernel_backends(force_rescan=True))

    for bad_cfg in ({"verify_every_n_steps": -1}, {"algorithm": "bogus"}, {"chunk_bytes": 0}):
        with pytest.raises(ValueError):
            rv.RolloutHashConfig(**bad_cfg)  # type: ignore[arg-type]
    stamp = rv.RolloutStamp(branch_tag="main", head_ver=3, layout_sig_u64=42)
    with pytest.raises(ValueError, match="Unsupported"):
        rv.StreamingRolloutHasher("invalid", stamp)
    h_fn = rv.StreamingRolloutHasher("chunked_blake3", stamp, chunk_bytes=8, chunk_hasher_fn=lambda _a, b: f"{len(b):04x}")
    h_fn.update_tensor("empty", torch.empty(0))
    h_fn.update_tensor("w", torch.arange(8, dtype=torch.float32))
    h_sha = rv.StreamingRolloutHasher("sha256", stamp, chunk_bytes=8)
    h_sha.update_tensor("w", torch.arange(8, dtype=torch.float32))
    assert len(h_fn.hexdigest()) == 64 and len(h_sha.hexdigest()) == 64
    hs, ds = SlabSlot(cap_bytes=256, align_bytes=16), SlabSlot(cap_bytes=256, align_bytes=16)
    t_host = torch.arange(4, dtype=torch.float32)
    host_st: dict[str, object] = {"step": torch.tensor(2, dtype=torch.int64), "flag": 7}
    dev_st, txs = lph._stage_slab_state_views(hs, ds, host_st, [("m", t_host)], dev)
    txs[0][2].add_(1.0)
    dev_st["step"] = torch.tensor(3, dtype=torch.int64)
    lph._writeback_slab_host(host_st, dev_st, txs)
    assert torch.equal(t_host, torch.arange(1, 5, dtype=torch.float32)) and int(host_st["step"].item()) == 3  # type: ignore[union-attr]

    tbl = SliceGuardTable()
    prev_open = ExpertSliceGuard("e0", "l0", 0, 1, 0, 64, 2, 100, state=SLICE_GUARD_OPEN)
    prev_fenced = ExpertSliceGuard("e0", "l0", 0, 1, 0, 64, 2, 100, state=SLICE_GUARD_FENCED)
    for tok, prev, slot, ptr, ver, pat in (
        (2, None, None, None, None, "unknown_slice_guard"), (2, prev_open, None, None, None, "slice_not_fenced"),
        (9, prev_fenced, None, None, None, "epoch_token_mismatch"), (2, prev_fenced, 99, None, None, "slot_mutation"),
        (2, prev_fenced, 1, 999, None, "data_ptr_mutation"), (2, prev_fenced, 1, 100, -1, "slice_ver"), (2, prev_fenced, 1, 100, 4, "slice_ver_rewind"),
    ):
        with pytest.raises((AnchorFullSyncRequired, ValueError), match=pat):
            tbl._validate_release_guard("e0", tok, prev, 5, slot, ptr, ver)
    assert tbl._validate_release_guard("e0", 2, prev_fenced, 5, 1, 100, 5) is prev_fenced
    gamma = ema_sched.edm2_std_to_exp(0.10)
    assert gamma > 0.0 and ema_sched.edm2_exp_to_std(gamma) == pytest.approx(0.10, rel=1e-5) and ema_sched.edm2_std_to_exp(ema_sched.EDM2_MAX_SIGMA_REL) == 0.0
    for bad_s in (0.0, -0.1, float("nan"), 1e-200):
        with pytest.raises(ValueError):
            ema_sched.edm2_std_to_exp(bad_s)
    for fn, args in ((ema_sched._chk_int_min, (0, 1, "staging_chunk_mb")), (ema_sched._chk_pos_float, (-1.0, "inv_gamma"))):
        with pytest.raises(ValueError):
            fn(*args)
    for kw in ({"mode": "bogus"}, {"mode": "ema", "decay_schedule": "bogus"}):
        with pytest.raises(ValueError):
            ema_sched._validate_hparams(decay=0.9, update_every=1, warmup_steps=0, window_size=2, **kw)
    mon = ZipSRMonitor(enabled=True, device=dev)
    assert mon.latest_update_ulp_snr() is None
    with pytest.raises(KeyError, match="Unknown ZipSRMonitor"):
        mon.record_metrics({"not_a_real_key": 1.0})
    mon.record_step_stats_from_tensors(step=1, m_scale=torch.ones(2), v_scale=torch.ones(2), active_mask=torch.tensor([1, 0], dtype=torch.uint8), lr_scale=torch.tensor(0.5), update_ulp_snr_rho=torch.tensor(1.5))
    mon.record_update_ulp_snr(2.0, step=1)
    assert float(mon.counts.sum().item()) > 0.0 and isinstance(mon.maybe_flush(1, force=True), list)
    raw_t = torch.arange(8, dtype=torch.float32)
    assert presets_mod._unpack_activation(raw_t, {}) is raw_t and torch.equal(presets_mod._unpack_activation(("__zipsr_offload__", raw_t, dev, torch.float32, None), {}), raw_t)
    assert prim_mod.is_accelerator_tensor(raw_t) is False and isinstance(prim_mod.is_accelerator_available(), bool) and isinstance(prim_mod.is_xpu_bf16_supported(), bool)
    for bad_cfg in ({"mode": "bogus"}, {"block_size": 64}, {"philox_rounds": 0}, {"mode": "bf16_sr_noeco", "eco_ef_gain": 0.5}, {"use_hw_bf16_sr": "bogus"}):
        with pytest.raises(ValueError):
            cfg_mod.validate_config_matrix(**bad_cfg)  # type: ignore[arg-type]
