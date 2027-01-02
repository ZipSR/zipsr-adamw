# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_modA_exp2_split_mxfp8_2p5bp, test_rc_phaseb_reclaim_routing)."""
from __future__ import annotations

# --- consolidated from test_modA_exp2_split_mxfp8_2p5bp.py ---
import ast
import gc
import json
from pathlib import Path
import struct
from typing import Any
import weakref

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_gather import (
    SMX_CKPT_SCHEMA,
    SplitMXFP8AllGatherHandle,
    SplitMXFP8AllGatherRegistry,
    SplitMXFP8LocalHandle,
    dequantize_e4m3_ue8m0,
    export_split_mxfp8_ckpt,
    export_split_mxfp8_safetensors,
    is_split_mxfp8_eligible,
    reshard_split_mxfp8_ckpt,
)
from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_reclaim import (
    PhaseBReclaimController,
    build_split_mxfp8_param_groups,
)
from zipsr_adamw.integrations.deepspeed_zero3.version_guards import detect_assert_ints_arity
from zipsr_adamw.integrations.fsdp2_split_mxfp8 import (
    FSDP2SplitMXFP8Layer,
    pack_fsdp2_split_mxfp8_model,
    verify_fsdp2_zero3_parity,
)
from zipsr_adamw.integrations.masterless_2p5bp import (
    BPP_OPT_ADAMW_4BIT,
    BPP_OPT_ADAMW_TAIL_VROW,
    BPP_OPT_MUON_INT8,
    BPP_WEIGHT_SPLIT_MXFP8,
    QUALIFICATION_STATUS,
    audit_persistent_bpp,
    enable_masterless_2p5bp_adamw,
    enable_masterless_2p5bp_muon,
)
from zipsr_adamw.integrations.split_mxfp8 import _sr_quant_s4, quantize_split_mxfp8
from zipsr_adamw.sync.safetensors_stream import ST_TO_TORCH

_SRC_INT = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "integrations"


class _Status:
    NOT_AVAILABLE, INFLIGHT, AVAILABLE = 0, 1, 2


class _AgHandle:
    def wait(self, handle_dependency: bool = True) -> None:
        return None


class _MultiHandle:
    def __init__(self, handles: list[Any]) -> None:
        self.handles = list(handles)

    def wait(self, handle_dependency: bool = True) -> None:
        for h in self.handles:
            h.wait(handle_dependency=handle_dependency)


class _ZeroParam(nn.Parameter):
    def __new__(cls, ds_id: int, full_shape: tuple[int, ...], shard: torch.Tensor) -> _ZeroParam:
        obj = super().__new__(cls, shard.clone(), requires_grad=True)
        obj.ds_id = ds_id
        obj.ds_shape = full_shape
        obj.ds_tensor = shard
        obj.ds_numel = int(torch.tensor(full_shape).prod().item())
        obj.ds_status = _Status.NOT_AVAILABLE
        obj.ds_process_group = None
        obj.plain_calls = 0
        obj.all_gather_coalesced = obj._orig_agc
        return obj

    def _orig_agc(self, params: Any, safe_mode: bool = False, quantize: bool = False) -> _AgHandle:
        for p in params:
            p.plain_calls += 1
            p.ds_status = _Status.AVAILABLE
        return _AgHandle()


class _DSOptHarness:
    def __init__(
        self, groups: list[list[_ZeroParam]], *, version: str = "0.20.4", world_size: int = 4, rank: int = 0,
    ) -> None:
        self.fp16_groups = groups
        self.fp16_partitioned_groups_flat = [torch.cat([p.ds_tensor.reshape(-1) for p in g]) for g in groups]
        self.fp32_partitioned_groups_flat = list(self.fp16_partitioned_groups_flat)
        self.averaged_gradients = {sg: [torch.randn_like(p.ds_tensor) for p in g] for sg, g in enumerate(groups)}
        self.deepspeed_version = version
        self.dp_world_size = world_size
        self.dp_rank = rank
        self.orig_prep_calls: list[int] = []
        self.orig_reas_calls: list[int] = []

    def assert_ints_same_as_other_ranks(self, vals: list[int]) -> None:
        return None

    def _prepare_sub_group(self, sub_group_id: int) -> None:
        self.orig_prep_calls.append(int(sub_group_id))

    def _reassign_or_swap_out_partitioned_parameters(self, sub_group_id: int) -> None:
        self.orig_reas_calls.append(int(sub_group_id))


def _make_peer_gather(peer_by_id: dict[int, list[torch.Tensor]]) -> Any:
    def _gather(loc: torch.Tensor, flat_u8: torch.Tensor, _pg: Any) -> _AgHandle:
        world = int(flat_u8.numel() // loc.numel())
        ranks = flat_u8.view(world, -1)
        for r in range(world):
            ranks[r].copy_(peer_by_id[0][r])
        return _AgHandle()
    return _gather


def _read_st(path: Path) -> dict[str, torch.Tensor]:
    raw = path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    out: dict[str, torch.Tensor] = {}
    for k, info in hdr.items():
        dt = ST_TO_TORCH[info["dtype"]][0]
        s, e = info["data_offsets"]
        out[k] = torch.frombuffer(bytearray(raw[base + s : base + e]), dtype=torch.uint8).view(dt).reshape(info["shape"]).clone()
    return out


def test_w1_w4_global_elem_offset_and_local_vs_ag_handle_0bit() -> None:
    torch.manual_seed(42)
    r_res = torch.randn(256, dtype=torch.float32) * 3.0
    s_full = _sr_quant_s4(r_res, 42, 3, 7, global_elem_offset=0)
    s_parts = [_sr_quant_s4(r_res[i * 64 : (i + 1) * 64], 42, 3, 7, global_elem_offset=i * 64) for i in range(4)]
    assert torch.equal(s_full, torch.cat(s_parts))

    w_full = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    q_w1 = quantize_split_mxfp8(w_full, base_seed=42, step_counter=2, global_elem_offset=0)
    s4_w4 = []
    e4_w4 = []
    ue_w4 = []
    for rk in range(4):
        sh = w_full[rk * 32 : (rk + 1) * 32]
        qk = quantize_split_mxfp8(sh, base_seed=42, step_counter=2, global_elem_offset=rk * 32 * 64)
        e4_w4.append(qk.e4m3_data.view(torch.uint8))
        ue_w4.append(qk.shared_ue8m0)
        s4_w4.append(qk.s4_residual.reshape(32, -1))
    assert torch.equal(q_w1.e4m3_data.view(torch.uint8), torch.cat(e4_w4, dim=0))
    assert torch.equal(q_w1.shared_ue8m0, torch.cat(ue_w4, dim=0))
    assert torch.equal(q_w1.s4_residual, torch.cat(s4_w4, dim=0).reshape(-1))

    # Landmine 1: W=1 SplitMXFP8LocalHandle matches W=4 SplitMXFP8AllGatherHandle 0-bit (no s4).
    p1 = _ZeroParam(10, (128, 64), w_full.clone())
    opt1 = _DSOptHarness([[p1]], world_size=1, rank=0)
    reg1 = SplitMXFP8AllGatherRegistry()
    assert reg1.install(None, opt1, named_params=[("layers.2.self_attn.q_proj.weight", p1)], status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8) == 1
    h1 = p1.all_gather_coalesced([p1])
    assert isinstance(h1, SplitMXFP8LocalHandle)
    h1.wait()
    h1.wait()  # idempotent
    w_fwd_w1 = p1.data.clone()

    p4 = _ZeroParam(10, (128, 64), w_full[:32].clone())
    opt4 = _DSOptHarness([[p4]], world_size=4, rank=0)
    reg4 = SplitMXFP8AllGatherRegistry()
    # Build peer wire bytes from all 4 ranks.
    peers: list[torch.Tensor] = []
    for rk in range(4):
        qr = quantize_split_mxfp8(w_full[rk * 32 : (rk + 1) * 32], global_elem_offset=rk * 32 * 64)
        peers.append(torch.cat([qr.e4m3_data.view(torch.uint8).reshape(-1), qr.shared_ue8m0.reshape(-1)]))
    reg4.install(None, opt4, named_params=[("layers.2.self_attn.q_proj.weight", p4)], dist_allgather_fn=_make_peer_gather({0: peers}), status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8)
    h4 = p4.all_gather_coalesced([p4])
    assert isinstance(h4, SplitMXFP8AllGatherHandle)
    h4.wait(handle_dependency=False)
    assert len(h4.data_buffer) == 1
    h4.wait(handle_dependency=True)  # idempotent
    assert torch.equal(w_fwd_w1.view(torch.int16), p4.data.view(torch.int16))
    assert reg4.s4_bytes_on_wire == 0
    assert abs((reg4.wire_bytes_sent / reg4.bf16_equiv_wire_bytes) - (1.0009765625 / 2.0)) < 1e-9
    assert not any(k.startswith("_zipsr_") or k == "ds_quant_scale" for k in p4.__dict__)


def test_mixed_bucket_multi_handle_and_all_negative_controls() -> None:
    torch.manual_seed(42)
    p_plain = _ZeroParam(1, (128, 64), torch.randn(32, 64, dtype=torch.bfloat16))
    p_smx = _ZeroParam(2, (128, 64), torch.randn(32, 64, dtype=torch.bfloat16))
    opt = _DSOptHarness([[p_plain, p_smx]], world_size=4, rank=0)
    peers = [torch.zeros(32 * 64 + 2, dtype=torch.uint8) for _ in range(4)]
    reg = SplitMXFP8AllGatherRegistry()
    n_el = reg.install(
        None, opt,
        named_params=[("layers.0.self_attn.q_proj.weight", p_plain), ("layers.2.self_attn.q_proj.weight", p_smx)],
        dist_allgather_fn=_make_peer_gather({0: peers}),
        status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8,
    )
    assert n_el == 1
    # Call through plain param [0] (mixed bucket trap!).
    mh = p_plain.all_gather_coalesced([p_plain, p_smx])
    assert isinstance(mh, _MultiHandle)
    mh.wait()
    assert p_plain.plain_calls == 1 and p_plain.ds_status == _Status.AVAILABLE and p_smx.ds_status == _Status.AVAILABLE

    # NaN bytes rejected.
    with pytest.raises(ValueError, match="E8M0 NaN"):
        dequantize_e4m3_ue8m0(torch.zeros(32, 32, dtype=torch.uint8), torch.full((1, 1), 0xFF, dtype=torch.uint8))
    with pytest.raises(ValueError, match="E4M3 NaN"):
        dequantize_e4m3_ue8m0(torch.full((32, 32), 0x7F, dtype=torch.uint8), torch.full((1, 1), 127, dtype=torch.uint8))

    # Conflicts trigger atomic uninstall + RuntimeError.
    orig_fn = p_smx.all_gather_coalesced
    p_bad = _ZeroParam(3, (128, 64), torch.randn(32, 64, dtype=torch.bfloat16))
    p_bad.ds_quant_scale = torch.tensor(1.0)
    reg_c = SplitMXFP8AllGatherRegistry()
    with pytest.raises(RuntimeError, match="SMX-CONFLICT"):
        reg_c.install(None, opt, named_params=[("layers.2.mlp.up_proj.weight", p_bad)], status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle)
    assert not reg_c.installed
    # Runtime conflict also uninstalls cleanly.
    p_smx.ds_quant_scale = torch.tensor(1.0)
    with pytest.raises(RuntimeError, match="SMX-CONFLICT"):
        p_smx.all_gather_coalesced([p_smx])
    assert not reg.installed and p_smx.all_gather_coalesced is not orig_fn
    delattr(p_smx, "ds_quant_scale")

    # hpZ > 1 conflict.
    with pytest.raises(RuntimeError, match="zero_hpz_partition_size"):
        SplitMXFP8AllGatherRegistry().install(None, opt, named_params=[("layers.2.mlp.gate_proj.weight", p_smx)], ds_config={"zero_optimization": {"zero_hpz_partition_size": 2}}, status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle)

    # Simulated DeepSpeed 0.21.0 broken handle signature rejected; 0.20.4 vs 0.20.5 arity detected.
    class _BrokenHandle:
        def wait(self) -> None:
            return None

    with pytest.raises(RuntimeError, match="SMX-DS021-PROBE"):
        SplitMXFP8AllGatherRegistry().install(
            None, opt, named_params=[("layers.2.self_attn.k_proj.weight", p_smx)],
            deepspeed_version="0.21.0", status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_BrokenHandle,
        )
    assert detect_assert_ints_arity(lambda ints: None) == 1
    assert detect_assert_ints_arity(lambda ints, pg: None) == 2

    # Admission excludes Layer 0, Layer L-1, o_proj, down_proj, embed, lm_head, 1D.
    assert not is_split_mxfp8_eligible("layers.0.self_attn.q_proj.weight", (128, 64), 4, num_layers=8)
    assert not is_split_mxfp8_eligible("layers.7.self_attn.q_proj.weight", (128, 64), 4, num_layers=8)
    assert not is_split_mxfp8_eligible("layers.2.self_attn.o_proj.weight", (128, 64), 4, num_layers=8)
    assert not is_split_mxfp8_eligible("layers.2.mlp.down_proj.weight", (128, 64), 4, num_layers=8)
    assert not is_split_mxfp8_eligible("layers.2.norm.weight", (128,), 4, num_layers=8)
    assert is_split_mxfp8_eligible("layers.2.self_attn.q_proj.weight", (128, 64), 4, num_layers=8)


def test_ckpt_reshard_0bit_and_dual_mode_safetensors_export(tmp_path: Path) -> None:
    torch.manual_seed(42)
    w_full = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    ckpts_w4 = []
    for rk in range(4):
        pr = _ZeroParam(1, (128, 64), w_full[rk * 32 : (rk + 1) * 32].clone())
        reg = SplitMXFP8AllGatherRegistry()
        reg.install(None, _DSOptHarness([[pr]], world_size=4, rank=rk), named_params=[("layers.2.q.weight", pr)], status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8)
        ck = export_split_mxfp8_ckpt(reg)
        assert ck["schema"] == SMX_CKPT_SCHEMA
        ckpts_w4.append(ck)
    r_w2 = reshard_split_mxfp8_ckpt(ckpts_w4, full_shape=(128, 64), old_world=4, new_world=2)
    r_w1 = reshard_split_mxfp8_ckpt(ckpts_w4, full_shape=(128, 64), old_world=4, new_world=1)
    assert torch.equal(r_w1[0]["layers.2.q.weight"]["e4m3_u8"], torch.cat([r_w2[i]["layers.2.q.weight"]["e4m3_u8"] for i in range(2)], dim=0))
    assert torch.equal(r_w1[0]["layers.2.q.weight"]["s4_packed_u8"], torch.cat([r_w2[i]["layers.2.q.weight"]["s4_packed_u8"] for i in range(2)], dim=0))

    # Dual-mode SafeTensors round-trip + CVE-2026-65920 traversal guard.
    reg0 = SplitMXFP8AllGatherRegistry()
    p0 = _ZeroParam(1, (128, 64), w_full.clone())
    reg0.install(None, _DSOptHarness([[p0]], world_size=1, rank=0), named_params=[("layers.2.q.weight", p0)], status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8)
    smap = {"layers.2.q.weight": reg0.shards[1]}
    p_e4 = Path("m_e4.safetensors")
    p_bf = Path("m_bf.safetensors")
    export_split_mxfp8_safetensors(smap, p_e4, mode="e4m3_ue8m0", base_dir=tmp_path)
    export_split_mxfp8_safetensors(smap, p_bf, mode="bf16_with_s4", base_dir=tmp_path)
    d_e4 = _read_st(tmp_path / p_e4)
    d_bf = _read_st(tmp_path / p_bf)
    assert torch.equal(d_e4["layers.2.q.weight.e4m3"], reg0.shards[1].e4m3_u8)
    assert torch.equal(d_e4["layers.2.q.weight.ue8m0"], reg0.shards[1].ue8m0_u8)
    assert d_bf["layers.2.q.weight"].dtype == torch.bfloat16 and d_bf["layers.2.q.weight"].shape == (128, 64)
    with pytest.raises(ValueError):
        export_split_mxfp8_safetensors(smap, Path("../escape.safetensors"), mode="e4m3_ue8m0", base_dir=tmp_path)


def test_phase_b_reclaim_fallback_bpp_ledger_fsdp2_and_ast_hygiene() -> None:
    torch.manual_seed(42)
    p_smx = _ZeroParam(10, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    p_sen = _ZeroParam(11, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    p_nrm = _ZeroParam(12, (64,), torch.randn(64, dtype=torch.float32))
    named = [
        ("layers.2.self_attn.q_proj.weight", p_smx),
        ("layers.0.self_attn.q_proj.weight", p_sen),
        ("layers.2.input_layernorm.weight", p_nrm),
    ]
    pgs = build_split_mxfp8_param_groups(named, 4, num_layers=8)
    assert len(pgs.smx_2d) == 1 and len(pgs.bf16_sensitive) == 1 and len(pgs.fp32_1d) == 1

    # 1. Mixed subgroup auto-falls back to Phase A (0 B reclaimed).
    opt_mix = _DSOptHarness([[p_smx, p_sen]], version="0.20.4", world_size=4, rank=0)
    reg_mix = SplitMXFP8AllGatherRegistry()
    reg_mix.install(None, opt_mix, named_params=named[:2], status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8)
    rep_mix = PhaseBReclaimController().reclaim_flat_buffers(opt_mix, reg_mix, deepspeed_version="0.20.4")
    assert rep_mix["phase_active"] == "phase_a" and rep_mix["reclaimed_bytes"] == 0

    # 2. DS 0.21.0 broken Phase B hook signature auto-falls back to Phase A.
    reg_mix.uninstall()
    p_021 = _ZeroParam(21, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    opt_021 = _DSOptHarness([[p_021]], version="0.21.0", world_size=4, rank=0)
    opt_021._prepare_sub_group = lambda sg, extra_arg: None  # type: ignore[assignment,method-assign]
    reg_021 = SplitMXFP8AllGatherRegistry()
    reg_021.install(None, opt_021, named_params=[("layers.2.self_attn.q_proj.weight", p_021)], deepspeed_version="0.21.0", status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8)
    rep_021 = PhaseBReclaimController().reclaim_flat_buffers(opt_021, reg_021, deepspeed_version="0.21.0")
    assert rep_021["phase_active"] == "phase_a" and rep_021["reclaimed_bytes"] == 0

    # 3. Pure subgroup under certified 0.20.4 reclaims exact 2.0 B/2D-p & bypasses hooks.
    opt_ok = _DSOptHarness([[p_smx], [p_sen]], version="0.20.4", world_size=4, rank=0)
    b_muon = enable_masterless_2p5bp_muon(
        None, z3_opt=opt_ok, named_params=[named[0], named[1]], world_size=4, rank=0,
        deepspeed_version="0.20.4", num_layers=8, status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle,
    )
    opt_ok._prepare_sub_group(0)
    opt_ok._reassign_or_swap_out_partitioned_parameters(0)
    opt_ok._prepare_sub_group(1)
    opt_ok._reassign_or_swap_out_partitioned_parameters(1)
    assert opt_ok.orig_prep_calls == [1] and opt_ok.orig_reas_calls == [1]
    assert opt_ok.fp16_partitioned_groups_flat[0].numel() == 0 and p_smx.ds_numel == 256 * 64
    aud = audit_persistent_bpp(b_muon, non_smx_params=64 * 64)
    assert aud["phase_active"] == "phase_b"
    assert aud["bf16_flat_reclaimed_bytes"] == 64 * 64 * 2
    assert aud["s4_bytes_on_wire"] == 0
    assert abs(aud["measured_2d_bpp"] - round(BPP_WEIGHT_SPLIT_MXFP8 + BPP_OPT_MUON_INT8, 6)) < 1e-6
    b_adam = enable_masterless_2p5bp_adamw(None, z3_opt=None, named_params=[named[0]], world_size=4)
    assert b_adam.opt_bpp == BPP_OPT_ADAMW_4BIT
    assert abs((BPP_WEIGHT_SPLIT_MXFP8 + BPP_OPT_ADAMW_4BIT) - 2.5634765625) < 1e-9
    assert abs((BPP_WEIGHT_SPLIT_MXFP8 + BPP_OPT_ADAMW_TAIL_VROW) - 2.064453125) < 1e-9
    assert b_muon.reclaim is not None
    assert QUALIFICATION_STATUS == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"
    assert b_muon.qualification_status == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"
    assert b_adam.qualification_status == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"
    b_muon.reclaim.restore()

    # 4. FSDP2 Layer-3 parity with ZeRO-3 (0-bit) + wire/persistent bytes.
    w_full = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    fls, _ = pack_fsdp2_split_mxfp8_model([("layers.2.self_attn.q_proj.weight", w_full)], world_size=4, rank=0, num_layers=8)
    fl = fls["layers.2.self_attn.q_proj.weight"]
    assert abs(fl.persistent_bytes_per_param() - BPP_WEIGHT_SPLIT_MXFP8) < 1e-9
    assert abs(fl.wire_bytes_per_param() - (1.0 + 1.0 / 1024.0)) < 1e-9
    z_p = _ZeroParam(99, (128, 64), w_full[:32].clone())
    z_reg = SplitMXFP8AllGatherRegistry()
    z_reg.install(None, _DSOptHarness([[z_p]], world_size=4, rank=0), named_params=[("layers.2.self_attn.q_proj.weight", z_p)], status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8)
    assert verify_fsdp2_zero3_parity(fl, z_reg.shards[99])
    fl_w1 = FSDP2SplitMXFP8Layer("layers.2.self_attn.q_proj.weight", w_full, full_shape=(128, 64), world_size=1, rank=0, num_layers=8)
    peers = [FSDP2SplitMXFP8Layer("layers.2.self_attn.q_proj.weight", w_full[r * 32 : (r + 1) * 32], full_shape=(128, 64), world_size=4, rank=r, num_layers=8).shard for r in range(4)]
    assert torch.equal(fl_w1.all_gather_forward_weight().view(torch.int16), fl.all_gather_forward_weight(peers).view(torch.int16))

    # 5. AST scan: zero MethodType, zero writes to _zipsr_* or ds_quant_scale attrs.
    targets = [
        _SRC_INT / "split_mxfp8.py",
        _SRC_INT / "fsdp2_split_mxfp8.py",
        _SRC_INT / "masterless_2p5bp.py",
        _SRC_INT / "deepspeed_zero3" / "split_mxfp8_gather.py",
        _SRC_INT / "deepspeed_zero3" / "split_mxfp8_reclaim.py",
        _SRC_INT / "deepspeed_zero3" / "version_guards.py",
    ]
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        assert "MethodType" not in txt, f"MethodType forbidden in {path}"
        tree = ast.parse(txt, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                assert not node.attr.startswith("_zipsr_") and node.attr != "ds_quant_scale", f"Bad attr write {node.attr} in {path}"


def test_phase_b_atomic_validation_weakref_gc_restore_and_fsdp2_fail_closed() -> None:
    torch.manual_seed(42)
    # 1. Atomic pre-validation across all pure subgroups before mutation.
    p0 = _ZeroParam(101, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    p1 = _ZeroParam(102, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    opt_bad = _DSOptHarness([[p0], [p1]], version="0.20.4", world_size=4, rank=0)
    reg_bad = SplitMXFP8AllGatherRegistry()
    reg_bad.install(
        None, opt_bad,
        named_params=[("layers.2.self_attn.q_proj.weight", p0), ("layers.3.self_attn.q_proj.weight", p1)],
        status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8,
    )
    reg_bad.shards[102].ue8m0_u8.fill_(0xFF)
    ctrl_bad = PhaseBReclaimController()
    with pytest.raises(ValueError, match="E8M0 NaN"):
        ctrl_bad.reclaim_flat_buffers(opt_bad, reg_bad, deepspeed_version="0.20.4")
    assert ctrl_bad.phase_active == "phase_a"
    assert opt_bad.fp16_partitioned_groups_flat[0].numel() == 64 * 64
    assert p0.ds_tensor.numel() == 64 * 64

    # 2. Default keep_restore_backup=False frees original tensors (weakref -> None) and rebuilds on restore().
    p_gc = _ZeroParam(103, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    opt_gc = _DSOptHarness([[p_gc]], version="0.20.4", world_size=4, rank=0)
    reg_gc = SplitMXFP8AllGatherRegistry()
    reg_gc.install(
        None, opt_gc, named_params=[("layers.2.self_attn.q_proj.weight", p_gc)],
        status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8,
    )
    orig_ds_ref = weakref.ref(p_gc.ds_tensor)
    orig_flat_ref = weakref.ref(opt_gc.fp16_partitioned_groups_flat[0])
    orig_shape = tuple(p_gc.ds_tensor.shape)
    orig_dtype = p_gc.ds_tensor.dtype
    orig_device = p_gc.ds_tensor.device
    orig_vals = p_gc.ds_tensor.clone()

    ctrl_gc = PhaseBReclaimController()
    rep_gc = ctrl_gc.reclaim_flat_buffers(opt_gc, reg_gc, deepspeed_version="0.20.4")
    assert rep_gc["phase_active"] == "phase_b"
    assert ctrl_gc._orig_flats16 == {} and ctrl_gc._orig_ds_tensors == {}
    gc.collect()
    assert orig_ds_ref() is None
    assert orig_flat_ref() is None

    ctrl_gc.restore(reg_gc)
    assert ctrl_gc.phase_active == "phase_a"
    assert tuple(p_gc.ds_tensor.shape) == orig_shape
    assert p_gc.ds_tensor.dtype == orig_dtype and p_gc.ds_tensor.device == orig_device
    assert opt_gc.fp16_partitioned_groups_flat[0].numel() == 64 * 64
    torch.testing.assert_close(p_gc.ds_tensor.float(), orig_vals.float(), rtol=2e-2, atol=2e-2)

    # 3. Explicit keep_restore_backup=True retains exact original tensor identity.
    p_bak = _ZeroParam(104, (256, 64), torch.randn(64, 64, dtype=torch.bfloat16) * 0.2)
    opt_bak = _DSOptHarness([[p_bak]], version="0.20.4", world_size=4, rank=0)
    reg_bak = SplitMXFP8AllGatherRegistry()
    reg_bak.install(
        None, opt_bak, named_params=[("layers.2.self_attn.q_proj.weight", p_bak)],
        status_enum=_Status, multi_handle_cls=_MultiHandle, ag_handle_cls=_AgHandle, num_layers=8,
    )
    saved_flat = opt_bak.fp16_partitioned_groups_flat[0]
    saved_ds = p_bak.ds_tensor
    ctrl_bak = PhaseBReclaimController()
    ctrl_bak.reclaim_flat_buffers(opt_bak, reg_bak, deepspeed_version="0.20.4", keep_restore_backup=True)
    ctrl_bak.restore()
    assert opt_bak.fp16_partitioned_groups_flat[0] is saved_flat
    assert p_bak.ds_tensor is saved_ds

    # 4. FSDP2 backend fails closed instead of returning an empty 0.0 B/p bundle.
    with pytest.raises(NotImplementedError, match="pack_fsdp2_split_mxfp8_model"):
        enable_masterless_2p5bp_muon(None, backend="fsdp2", named_params=[("layers.2.q.weight", p_bak)], world_size=4)
    with pytest.raises(NotImplementedError, match="pack_fsdp2_split_mxfp8_model"):
        enable_masterless_2p5bp_adamw(None, backend="fsdp2", named_params=[("layers.2.q.weight", p_bak)], world_size=4)

# --- consolidated from test_rc_phaseb_reclaim_routing.py ---
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3.optimizer_wrapper import ZipSRDeepSpeedOptimizer
from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import ZipSRDeepSpeedZero3Bridge
from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_gather import SplitMXFP8AllGatherRegistry
from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_reclaim import PhaseBReclaimController

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _StatusEnum:
    NOT_AVAILABLE, INFLIGHT, AVAILABLE = 0, 1, 2


class _Zero3Param:
    def __init__(self, ds_id: int, full_shape: tuple[int, ...], local_data: torch.Tensor) -> None:
        self.ds_id = int(ds_id)
        self.ds_shape = tuple(int(d) for d in full_shape)
        self.ds_numel = int(torch.Size(self.ds_shape).numel())
        self.shape = self.ds_shape
        self.dtype = local_data.dtype
        self.device = local_data.device
        self.ds_tensor = local_data.clone()
        self.data = local_data.clone()
        self.ds_status = _StatusEnum.NOT_AVAILABLE
        self.all_gather_coalesced: Callable[..., Any] = lambda params, safe_mode=False, quantize=False: None

    def numel(self) -> int:
        return self.ds_numel


class _RcMultiHandle:
    def __init__(self, handles: Any) -> None:
        self.handles = list(handles)

    def wait(self, handle_dependency: bool = True) -> None:
        for h in self.handles:
            h.wait(handle_dependency=handle_dependency)


class _RcAgHandle:
    def wait(self) -> None:
        return None


class _Zero3OptHarness:
    def __init__(self, groups: list[list[_Zero3Param]], *, world_size: int, rank: int) -> None:
        self.fp16_groups = groups
        self.fp16_partitioned_groups_flat = [torch.cat([p.ds_tensor.reshape(-1) for p in g]) for g in groups]
        self.fp32_partitioned_groups_flat = list(self.fp16_partitioned_groups_flat)
        self.averaged_gradients: dict[int, list[torch.Tensor | None]] = {}
        self.aliased_fp32_sub_groups: set[int] = set()
        self.dp_world_size = int(world_size)
        self.dp_rank = int(rank)
        self.deepspeed_version = "0.20.4"
        self.opt_callback: Callable[[], Any] | None = None
        self.orig_prep_calls: list[int] = []
        self.orig_reas_calls: list[int] = []

    def _prepare_sub_group(self, sub_group_id: int) -> None:
        self.orig_prep_calls.append(int(sub_group_id))

    def _reassign_or_swap_out_partitioned_parameters(self, sub_group_id: int) -> None:
        self.orig_reas_calls.append(int(sub_group_id))

    def _optimizer_step(self, sub_group_id: int) -> None:
        if self.opt_callback is not None:
            self.opt_callback()


def _build_reclaim_rank(
    w_smx_loc: torch.Tensor, w_sen_loc: torch.Tensor, *, world_size: int, rank: int,
) -> tuple[_Zero3OptHarness, SplitMXFP8AllGatherRegistry, PhaseBReclaimController, ZipSRDeepSpeedOptimizer, _Zero3Param]:
    p_smx = _Zero3Param(10, (128, 64), w_smx_loc)
    p_sen = _Zero3Param(11, (128, 64), w_sen_loc)
    named = [("layers.2.self_attn.q_proj.weight", p_smx), ("layers.0.self_attn.q_proj.weight", p_sen)]
    harness = _Zero3OptHarness([[p_smx], [p_sen]], world_size=world_size, rank=rank)
    bridge = ZipSRDeepSpeedZero3Bridge(global_seed=42, min_numel=4096, allow_bf16_grads=False)
    bridge.attach(harness, named_params=named)
    reg = SplitMXFP8AllGatherRegistry()
    reg.install(None, harness, named_params=named, status_enum=_StatusEnum, multi_handle_cls=_RcMultiHandle, ag_handle_cls=_RcAgHandle, deepspeed_version="0.20.4", num_layers=8)
    reclaim = PhaseBReclaimController()
    rep = reclaim.reclaim_flat_buffers(harness, reg, deepspeed_version="0.20.4", status_enum=_StatusEnum)
    assert rep["phase_active"] == "phase_b" and p_smx.ds_tensor.numel() == 0
    opt = ZipSRDeepSpeedOptimizer(bridge=bridge, lr=1e-2, weight_decay=1e-2, use_triton=False)
    opt.attach_split_mxfp8_reclaim(reg, reclaim)
    harness.opt_callback = opt.step
    return harness, reg, reclaim, opt, p_smx


def test_seam1_partition_bridge_uses_is_triton_device() -> None:
    pb_txt = (_REPO_ROOT / "src" / "zipsr_adamw" / "integrations" / "deepspeed_zero3" / "partition_bridge.py").read_text(encoding="utf-8")
    assert 'p_ds.device.type == "cuda"' not in pb_txt
    assert "is_triton_device(p_ds.device)" in pb_txt
    assert "is_triton_device(p_view.device)" in pb_txt


def test_seam2_phase_b_reclaimed_subgroup_routing_and_w1_w4_zero_ulp() -> None:
    torch.manual_seed(42)
    w_smx = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    w_sen = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    g_steps = [torch.randn(128, 64, dtype=torch.float32) * 0.05 for _ in range(2)]
    g_sen = torch.randn(128, 64, dtype=torch.float32) * 0.02

    r1 = _build_reclaim_rank(w_smx.clone(), w_sen.clone(), world_size=1, rank=0)
    r4 = [_build_reclaim_rank(w_smx[rk * 32 : (rk + 1) * 32].clone(), w_sen[rk * 32 : (rk + 1) * 32].clone(), world_size=4, rank=rk) for rk in range(4)]
    init_e4 = r1[1].shards[10].e4m3_u8.clone()

    for g_full in g_steps:
        r1[0].averaged_gradients[0] = [g_full.clone()]
        r1[0]._prepare_sub_group(0)
        r1[0]._optimizer_step(0)
        r1[0]._reassign_or_swap_out_partitioned_parameters(0)
        for rk, tup in enumerate(r4):
            tup[0].averaged_gradients[0] = [g_full[rk * 32 : (rk + 1) * 32].clone()]
            tup[0]._prepare_sub_group(0)
            tup[0]._optimizer_step(0)
            tup[0]._reassign_or_swap_out_partitioned_parameters(0)

    # Pure smx_2d subgroup bypassed ZipSRDeepSpeedZero3Bridge._step_one_param completely.
    assert "layers.2.self_attn.q_proj.weight" not in r1[3].bridge.states
    assert r1[3]._smx_steps_routed == 2 and r1[2].captured_grads == {}
    assert not torch.equal(init_e4, r1[1].shards[10].e4m3_u8)

    # Exact W1 == W4 0-bit parity on (e4m3_u8, ue8m0_u8, s4_packed_u8).
    assert torch.equal(r1[1].shards[10].e4m3_u8, torch.cat([t[1].shards[10].e4m3_u8 for t in r4], dim=0))
    assert torch.equal(r1[1].shards[10].ue8m0_u8, torch.cat([t[1].shards[10].ue8m0_u8 for t in r4], dim=0))
    assert torch.equal(r1[1].shards[10].s4_packed_u8, torch.cat([t[1].shards[10].s4_packed_u8 for t in r4], dim=0))

    # Sensitive subgroup still routes through ZipSRDeepSpeedZero3Bridge.
    r1[0].averaged_gradients[1] = [g_sen.clone()]
    r1[0]._prepare_sub_group(1)
    r1[0]._optimizer_step(1)
    assert "layers.0.self_attn.q_proj.weight" in r1[3].bridge.states
    assert r1[0].orig_prep_calls == [1]

    # Missing captured_grads fails closed.
    with pytest.raises(RuntimeError, match="SMX-PHASEB"):
        r1[2].step_reclaimed_subgroup(0, r1[1], update_fn=lambda w, g: w - g)
    r1[2].restore()
    for tup in r4:
        tup[2].restore()
