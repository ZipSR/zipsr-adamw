# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU unit tests for Split-MXFP8 s4_14 sync, knee_c1 soft limiter, and s2_wrap4 E4M5."""
from __future__ import annotations

from pathlib import Path
import struct
import json
import warnings

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_gather import (
    SMX_CKPT_SCHEMA,
    SplitMXFP8AllGatherRegistry,
    _build_export_tensors,
    export_split_mxfp8_ckpt,
    export_split_mxfp8_safetensors,
    reshard_split_mxfp8_ckpt,
)
from zipsr_adamw.integrations.deepspeed_zero3.split_mxfp8_reclaim import (
    PhaseBReclaimController,
    _dequant_param_shard,
)
from zipsr_adamw.integrations.fsdp2_split_mxfp8 import (
    pack_fsdp2_split_mxfp8_model,
    verify_fsdp2_zero3_parity,
)
from zipsr_adamw.integrations.masterless_2p5bp import (
    enable_masterless_2p5bp_muon,
    reset_masterless_2p5bp_warnings,
)
from zipsr_adamw.integrations.split_mxfp8 import (
    MXFP8_E8M0_NAN,
    MXFP8_S4_SCALE_DEFAULT,
    MXFP8_S4_SCALE_LEGACY,
    MXFP8_S4_SCALE_UNBIASED,
    SUPPORTED_S4_SCALES,
    SplitMXFP8Tensor,
    apply_split_mxfp8_writeback,
    dequantize_split_mxfp8,
    quantize_split_mxfp8,
)
from zipsr_adamw.integrations.split_mxfp8_s2 import (
    BPP_OPT_MUON_4BIT_UE8M0,
    BPP_S1_S2_WRAP4_2D_TOTAL,
    BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4,
    RESIDUAL_TRAFFIC_REDUCTION_VS_S4_PCT,
    S2_ELEMS_PER_U32,
    S2_ELEMS_PER_U8,
    SOFTLIM_DEFAULT_K,
    SUB2BP_QUALIFICATION_STATUS,
    SplitMXFP8S2Tensor,
    apply_split_mxfp8_s2_writeback,
    apply_writeback_soft_limiter,
    dequantize_split_mxfp8_s2_wrap4,
    pack_s2_u32,
    pack_s2_u8,
    quantize_split_mxfp8_s2_wrap4,
    softlim_knee_c1,
    softlim_tanh,
    unpack_s2_u32,
    unpack_s2_u8,
    validate_s2_residual_spec,
)

SEED = 42


class _ShardStatus:
    NOT_AVAILABLE = 0
    INFLIGHT = 1
    AVAILABLE = 2


class _GatherHandle:
    def __init__(self, params: list[_ShardParam]) -> None:
        self._params = params

    def wait(self, handle_dependency: bool = True) -> None:
        del handle_dependency


class _MultiGatherHandle:
    def __init__(self, handles: list[_GatherHandle]) -> None:
        self._handles = handles

    def wait(self, handle_dependency: bool = True) -> None:
        for h in self._handles:
            h.wait(handle_dependency=handle_dependency)


class _ShardParam:
    def __init__(self, ds_id: int, full_shape: tuple[int, ...], local_tensor: torch.Tensor) -> None:
        self.ds_id = ds_id
        self.ds_shape = full_shape
        self.shape = local_tensor.shape
        self.ds_tensor = local_tensor
        self.ds_status = _ShardStatus.NOT_AVAILABLE

    def all_gather_coalesced(
        self, params: list[_ShardParam], safe_mode: bool = False, quantize: bool = False
    ) -> _GatherHandle:
        del safe_mode, quantize
        return _GatherHandle(params)


class _Zero3OptHarness:
    def __init__(self, groups: list[list[_ShardParam]], *, world_size: int = 4, rank: int = 0) -> None:
        self.dp_world_size = world_size
        self.dp_rank = rank
        self.fp16_groups = groups
        self.fp16_partitioned_groups_flat = [
            torch.cat([p.ds_tensor.reshape(-1) for p in grp]) for grp in groups
        ]
        self.fp32_partitioned_groups_flat = [t.to(dtype=torch.float32) for t in self.fp16_partitioned_groups_flat]
        self.averaged_gradients: dict[int, list[torch.Tensor | None]] = {}

    def _prepare_sub_group(self, sub_group_id: int) -> None:
        del sub_group_id

    def _reassign_or_swap_out_partitioned_parameters(self, sub_group_id: int) -> None:
        del sub_group_id


def _read_safetensors_bf16(path: Path) -> dict[str, torch.Tensor]:
    raw = path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    body = raw[8 + hdr_len :]
    out: dict[str, torch.Tensor] = {}
    for key, meta in header.items():
        start, end = meta["data_offsets"]
        buf = bytearray(body[start:end])
        out[key] = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(meta["shape"]).clone()
    return out


def test_s4_scale_default_sync_and_fsdp2_zero3_parity(tmp_path: Path) -> None:
    """Default s4_scale is 14.0 across FSDP2/ZeRO-3/masterless/reclaim with 0-bit parity."""
    torch.manual_seed(SEED)
    assert MXFP8_S4_SCALE_DEFAULT == 14.0
    assert MXFP8_S4_SCALE_UNBIASED == 14.0
    assert MXFP8_S4_SCALE_LEGACY == 16.0
    assert SUPPORTED_S4_SCALES == (14.0, 16.0)

    w_full = torch.randn(128, 64, dtype=torch.bfloat16) * 0.2
    name = "layers.2.self_attn.q_proj.weight"

    reset_masterless_2p5bp_warnings()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fls, _ = pack_fsdp2_split_mxfp8_model([(name, w_full)], world_size=4, rank=0, num_layers=8)
    fl = fls[name]
    assert fl.s4_scale == 14.0

    p_z3 = _ShardParam(7, (128, 64), w_full[:32].clone())
    opt_z3 = _Zero3OptHarness([[p_z3]], world_size=4, rank=0)
    reg_z3 = SplitMXFP8AllGatherRegistry()
    reg_z3.install(
        None,
        opt_z3,
        named_params=[(name, p_z3)],
        status_enum=_ShardStatus,
        multi_handle_cls=_MultiGatherHandle,
        ag_handle_cls=_GatherHandle,
        num_layers=8,
    )
    assert reg_z3.shards[7].s4_scale == 14.0
    assert verify_fsdp2_zero3_parity(fl, reg_z3.shards[7]) is True

    # Masterless assembly defaults to 14.0; pretrain + pure e4m3 fails closed.
    p_ml = _ShardParam(8, (128, 64), w_full[:32].clone())
    opt_ml = _Zero3OptHarness([[p_ml]], world_size=4, rank=0)
    with pytest.raises(ValueError, match="PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"):
        enable_masterless_2p5bp_muon(
            None, z3_opt=opt_ml, named_params=[(name, p_ml)], world_size=4,
            workload="pretrain", forward_materialize="e4m3",
        )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        bundle = enable_masterless_2p5bp_muon(
            None,
            z3_opt=opt_ml,
            named_params=[(name, p_ml)],
            world_size=4,
            rank=0,
            num_layers=8,
            deepspeed_version="0.20.4",
            status_enum=_ShardStatus,
            multi_handle_cls=_MultiGatherHandle,
            ag_handle_cls=_GatherHandle,
        )
    assert bundle.registry.shards[8].s4_scale == 14.0
    assert verify_fsdp2_zero3_parity(fl, bundle.registry.shards[8]) is True
    assert bundle.reclaim is not None
    opt_ml.averaged_gradients[0] = [torch.randn(32, 64, dtype=torch.float32) * 0.01]
    assert bundle.reclaim._orig_prep is not None
    opt_ml._prepare_sub_group(0)
    updated = bundle.reclaim.step_reclaimed_subgroup(
        0,
        bundle.registry,
        update_fn=lambda w, g: w - 0.01 * g,
        base_seed=SEED,
        step_counter=1,
    )
    assert updated == 1
    assert bundle.registry.shards[8].s4_scale == 14.0
    bundle.reclaim.restore(bundle.registry)

    # Export persists s4_scale=14.0; legacy missing-key dict falls back to 16.0.
    ckpt_list = []
    for rk in range(4):
        pr = _ShardParam(1, (128, 64), w_full[rk * 32 : (rk + 1) * 32].clone())
        rg = SplitMXFP8AllGatherRegistry()
        rg.install(
            None,
            _Zero3OptHarness([[pr]], world_size=4, rank=rk),
            named_params=[(name, pr)],
            status_enum=_ShardStatus,
            multi_handle_cls=_MultiGatherHandle,
            ag_handle_cls=_GatherHandle,
            num_layers=8,
        )
        ck = export_split_mxfp8_ckpt(rg)
        assert ck["schema"] == SMX_CKPT_SCHEMA
        assert ck["shards"][name]["s4_scale"] == 14.0
        ckpt_list.append(ck)
    r_w2 = reshard_split_mxfp8_ckpt(ckpt_list, full_shape=(128, 64), old_world=4, new_world=2)
    assert r_w2[0][name]["s4_scale"] == 14.0

    legacy_list = []
    for ck in ckpt_list:
        entry = dict(ck["shards"][name])
        entry.pop("s4_scale")
        legacy_list.append({"schema": SMX_CKPT_SCHEMA, "shards": {name: entry}})
    r_leg = reshard_split_mxfp8_ckpt(legacy_list, full_shape=(128, 64), old_world=4, new_world=1)
    assert r_leg[0][name]["s4_scale"] == 16.0

    leg_entry = dict(r_leg[0][name])
    leg_entry.pop("s4_scale")
    built_leg = _build_export_tensors({name: leg_entry}, mode="bf16_with_s4")
    smx_16 = SplitMXFP8Tensor(
        leg_entry["e4m3_u8"].view(torch.float8_e4m3fn),
        leg_entry["ue8m0_u8"],
        leg_entry["s4_packed_u8"],
        leg_entry["orig_shard_shape"],
        leg_entry["orig_shard_shape"],
        s4_scale=16.0,
    )
    smx_14 = SplitMXFP8Tensor(
        leg_entry["e4m3_u8"].view(torch.float8_e4m3fn),
        leg_entry["ue8m0_u8"],
        leg_entry["s4_packed_u8"],
        leg_entry["orig_shard_shape"],
        leg_entry["orig_shard_shape"],
        s4_scale=14.0,
    )
    ref_16 = dequantize_split_mxfp8(smx_16, dtype=torch.bfloat16)
    ref_14 = dequantize_split_mxfp8(smx_14, dtype=torch.bfloat16)
    assert torch.equal(built_leg[name].view(torch.int16), ref_16.view(torch.int16))
    assert not torch.equal(built_leg[name].view(torch.int16), ref_14.view(torch.int16))

    st_rel = Path("legacy_export.safetensors")
    export_split_mxfp8_safetensors({name: leg_entry}, st_rel, mode="bf16_with_s4", base_dir=tmp_path)
    loaded = _read_safetensors_bf16(tmp_path / st_rel)
    assert torch.equal(loaded[name].view(torch.int16), ref_16.view(torch.int16))

    # Reclaim restore preserves explicit legacy 16.0 shard fidelity.
    p_l16 = _ShardParam(9, (128, 64), w_full[:32].clone())
    opt_l16 = _Zero3OptHarness([[p_l16]], world_size=4, rank=0)
    reg_l16 = SplitMXFP8AllGatherRegistry()
    reg_l16.install(
        None,
        opt_l16,
        named_params=[(name, p_l16)],
        status_enum=_ShardStatus,
        multi_handle_cls=_MultiGatherHandle,
        ag_handle_cls=_GatherHandle,
        num_layers=8,
        s4_scale=16.0,
    )
    assert reg_l16.shards[9].s4_scale == 16.0
    deq_16 = _dequant_param_shard(reg_l16.shards[9], ((32, 64), torch.bfloat16, torch.device("cpu")))
    q16_chk = SplitMXFP8Tensor(
        reg_l16.shards[9].e4m3_u8.view(torch.float8_e4m3fn),
        reg_l16.shards[9].ue8m0_u8,
        reg_l16.shards[9].s4_packed_u8,
        (32, 64),
        (32, 64),
        s4_scale=16.0,
    )
    assert torch.equal(deq_16.view(torch.int16), dequantize_split_mxfp8(q16_chk, dtype=torch.bfloat16).view(torch.int16))
    ctrl = PhaseBReclaimController()
    rep = ctrl.reclaim_flat_buffers(opt_l16, reg_l16, deepspeed_version="0.20.4", status_enum=_ShardStatus)
    assert rep["phase_active"] == "phase_b"
    ctrl.restore(reg_l16)
    assert torch.equal(p_l16.ds_tensor.view(torch.int16), deq_16.view(torch.int16))


def test_s4_14_eliminates_small_step_deadzone_vs_legacy_16() -> None:
    """Steady small-drift projection ratio recovers near 1.0 under s4_14 vs collapsed s4_16."""
    torch.manual_seed(SEED)
    w0 = torch.randn(64, 64, dtype=torch.float32) * 0.2 + 0.5
    step_dir = torch.full_like(w0, 3e-4)

    def _run_drift(scale: float) -> float:
        q = quantize_split_mxfp8(w0, base_seed=SEED, step_counter=0, s4_scale=scale)
        for st in range(1, 201):
            w_cur = dequantize_split_mxfp8(q, dtype=torch.float32) + step_dir
            q = quantize_split_mxfp8(w_cur, base_seed=SEED, step_counter=st, s4_scale=scale)
        dw = dequantize_split_mxfp8(q, dtype=torch.float32) - w0
        target = step_dir * 200.0
        return float((dw * target).sum().item() / (target * target).sum().item())

    proj_14 = _run_drift(14.0)
    proj_16 = _run_drift(16.0)
    assert 0.85 <= proj_14 <= 1.15
    assert proj_16 < 0.55
    assert proj_14 > proj_16 * 1.8


def test_softlim_knee_c1_core_identity_guards_and_spike_suppression() -> None:
    """knee_c1(3.5) preserves core bit-exact, suppresses 500x spikes, and rejects bad sigma."""
    torch.manual_seed(SEED)
    assert SOFTLIM_DEFAULT_K == 3.5
    sigma = 0.003

    # Exact core identity for |u| <= (k - 1) * sigma = 2.5 * sigma vs tanh shrinkage.
    core = torch.linspace(-2.5 * sigma, 2.5 * sigma, 1001, dtype=torch.float32)
    out_knee = softlim_knee_c1(core, sigma=sigma, k=3.5)
    out_tanh = softlim_tanh(core, sigma=sigma, k=3.5)
    assert torch.equal(out_knee, core)
    assert float(out_tanh.abs().mean().item()) < float(core.abs().mean().item()) * 0.98

    # Odd symmetry, C1 continuity at |u|=2.5*sigma, strict tail bound under 500x spike.
    spikes = torch.tensor([-500.0 * sigma, -10.0 * sigma, 2.5 * sigma, 10.0 * sigma, 500.0 * sigma])
    limited = softlim_knee_c1(spikes, sigma=torch.tensor(sigma), k=3.5)
    assert torch.allclose(limited[:1], -limited[-1:], atol=1e-7)
    assert torch.allclose(limited[1:2], -limited[3:4], atol=1e-7)
    assert float(limited.abs().max().item()) <= 3.5 * sigma + 1e-7

    eps = 1e-2 * sigma
    tau0 = 2.5 * sigma
    slope_left = float((softlim_knee_c1(torch.tensor(tau0), sigma=sigma) - softlim_knee_c1(torch.tensor(tau0 - eps), sigma=sigma)).item() / eps)
    slope_right = float((softlim_knee_c1(torch.tensor(tau0 + eps), sigma=sigma) - softlim_knee_c1(torch.tensor(tau0), sigma=sigma)).item() / eps)
    assert abs(slope_left - 1.0) < 1e-4
    assert abs(slope_right - 1.0) < 1e-3

    # Dispatch modes + split_mxfp8 writeback hook (+0 B/p).
    assert torch.equal(apply_writeback_soft_limiter(spikes, sigma=None, mode="none"), spikes)
    assert torch.equal(apply_writeback_soft_limiter(spikes, sigma=sigma, mode="tanh"), softlim_tanh(spikes, sigma=sigma, k=3.5))
    w_init = torch.randn(64, 64, dtype=torch.float32) * 0.2
    smx_0 = quantize_split_mxfp8(w_init, base_seed=SEED)
    dw_spike = torch.randn_like(w_init) * sigma
    dw_spike[0, 0] = 500.0 * sigma
    smx_1 = apply_split_mxfp8_writeback(smx_0, dw_spike, sigma=sigma, softlim_mode="knee_c1", k=3.5, base_seed=SEED, step_counter=1)
    assert smx_1.bytes_per_param() == pytest.approx(smx_0.bytes_per_param(), abs=0.0)
    assert smx_1.s4_scale == 14.0

    # Fail-closed validation (forbid sigma=None / block-local vector / invalid k or mode).
    with pytest.raises(ValueError, match="layer-global scalar"):
        softlim_knee_c1(core, sigma=None)
    with pytest.raises(ValueError, match="numel == 1"):
        softlim_knee_c1(core, sigma=torch.ones(32))
    with pytest.raises(ValueError, match="finite and > 0"):
        softlim_knee_c1(core, sigma=0.0)
    with pytest.raises(ValueError, match="finite and > 0"):
        softlim_knee_c1(core, sigma=float("nan"))
    with pytest.raises(ValueError, match="finite and > 0"):
        softlim_knee_c1(core, sigma=torch.tensor(-1.0))
    with pytest.raises(ValueError, match="k > 1.0"):
        softlim_knee_c1(core, sigma=sigma, k=1.0)
    with pytest.raises(ValueError, match="k > 0.0"):
        softlim_tanh(core, sigma=sigma, k=0.0)
    with pytest.raises(ValueError, match="Unsupported softlim mode"):
        apply_writeback_soft_limiter(core, sigma=sigma, mode="hard")

    # VEC32 Monte Carlo: 500x tail spikes inflate UE8M0 upshift; knee_c1 suppresses it.
    n_blocks = 20_000
    w_blk = torch.randn(n_blocks, 32, dtype=torch.float32)
    w_blk = w_blk / w_blk.square().mean(dim=-1, keepdim=True).sqrt()
    u_raw = torch.randn_like(w_blk) * 0.003
    spike_mask = torch.rand_like(u_raw) < 0.0005
    u_raw = torch.where(spike_mask, u_raw + torch.sign(torch.randn_like(u_raw)) * (500.0 * 0.003), u_raw)
    u_lim = softlim_knee_c1(u_raw, sigma=0.003, k=3.5)

    def _upshift_rate(delta: torch.Tensor) -> tuple[float, float]:
        e_before = torch.ceil(torch.log2(w_blk.abs().amax(dim=-1).clamp_min(1e-12) / 448.0))
        e_after = torch.ceil(torch.log2((w_blk + delta).abs().amax(dim=-1).clamp_min(1e-12) / 448.0))
        diff = e_after - e_before
        return float((diff >= 1).float().mean().item()), float((diff >= 2).float().mean().item())

    raw_ge1, _ = _upshift_rate(u_raw)
    lim_ge1, _ = _upshift_rate(u_lim)
    assert raw_ge1 > lim_ge1
    assert lim_ge1 <= 0.001

    # Large-step (0.05) 500x spike: unclipped triggers >=+2 cascade, knee_c1 eliminates it.
    u_big = torch.randn_like(w_blk) * 0.05
    u_big = torch.where(spike_mask, u_big + torch.sign(torch.randn_like(u_big)) * (500.0 * 0.05), u_big)
    _, raw_ge2 = _upshift_rate(u_big)
    _, lim_ge2 = _upshift_rate(softlim_knee_c1(u_big, sigma=0.05, k=3.5))
    assert raw_ge2 > 0.005
    assert lim_ge2 == 0.0


def test_s2_wrap4_packing_bytes_unbiased_and_s3_rejection() -> None:
    """s2_wrap4 packs 4/u8 & 16/u32 at 1.2509765625 B/p, unbiased carry wrap, rejects s3."""
    torch.manual_seed(SEED)
    assert S2_ELEMS_PER_U8 == 4
    assert S2_ELEMS_PER_U32 == 16
    assert BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4 == pytest.approx(1.2509765625, abs=0.0)
    assert BPP_S1_S2_WRAP4_2D_TOTAL == pytest.approx(1.2509765625 + BPP_OPT_MUON_4BIT_UE8M0, abs=0.0)
    assert BPP_S1_S2_WRAP4_2D_TOTAL == pytest.approx(1.7587890625, abs=0.0)
    assert RESIDUAL_TRAFFIC_REDUCTION_VS_S4_PCT == -50.0
    assert SUB2BP_QUALIFICATION_STATUS == "EXPERIMENTAL_SUB2BP_SFT_RLVR"

    # Bit-exact 4/u8 and 16/u32 packing roundtrip (zero cross-word split).
    codes = torch.randint(-2, 2, (163,), dtype=torch.int8)
    packed_u8 = pack_s2_u8(codes)
    assert packed_u8.dtype == torch.uint8 and packed_u8.numel() == (163 + 3) // 4
    assert torch.equal(unpack_s2_u8(packed_u8, 163), codes.to(dtype=torch.float32))

    packed_u32 = pack_s2_u32(codes)
    assert packed_u32.dtype == torch.uint32 and packed_u32.numel() == (163 + 15) // 16
    assert torch.equal(unpack_s2_u32(packed_u32, 163), codes.to(dtype=torch.float32))
    # Verify exact zero-cross-word 2-bit lane positions inside each 32-bit word via int64 view.
    words_i64 = packed_u32.view(torch.int32).to(dtype=torch.int64) & 0xFFFFFFFF
    for idx in range(163):
        lane = (int(words_i64[idx // 16].item()) >> ((idx % 16) * 2)) & 0x3
        assert lane - 2 == int(codes[idx].item())
    with pytest.raises(ValueError, match="uint32 or int32"):
        unpack_s2_u32(packed_u8, 16)

    # Exact byte accounting and -50% residual traffic vs s4.
    w = torch.randn(128, 128, dtype=torch.float32) * 0.25
    q_s2 = quantize_split_mxfp8_s2_wrap4(w, base_seed=SEED, step_counter=1)
    q_s4 = quantize_split_mxfp8(w, base_seed=SEED, step_counter=1)
    assert isinstance(q_s2, SplitMXFP8S2Tensor)
    assert q_s2.fp8_weight_shadow_bytes() == 0
    assert q_s2.bytes_per_param() == pytest.approx(1.2509765625, abs=0.0)
    assert q_s2.s2_residual.numel() * 2 == q_s4.s4_residual.numel()
    assert q_s2.s2_residual_u32().dtype == torch.uint32
    assert q_s2.s2_residual_u32().numel() == (128 * 128) // 16
    assert int((q_s2.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_s2.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0

    # Binade-boundary & extreme finite safety (UE8M0 <= 0xFE, E4M3 != 0x7F/0xFF).
    extreme = torch.full((32, 32), 3.4e38, dtype=torch.float32)
    q_ext = quantize_split_mxfp8_s2_wrap4(extreme, base_seed=SEED, step_counter=0)
    assert int((q_ext.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_ext.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0

    edge = torch.full((32, 32), 1.9375, dtype=torch.float32)
    edge[0, :4] = torch.tensor([-2.0, 0.0, 448.0, -448.0])
    q_edge = quantize_split_mxfp8_s2_wrap4(edge, base_seed=SEED, step_counter=0)
    assert int((q_edge.shared_ue8m0 == MXFP8_E8M0_NAN).sum().item()) == 0
    assert int(((q_edge.e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).sum().item()) == 0
    assert bool(torch.isfinite(dequantize_split_mxfp8_s2_wrap4(q_edge)).all().item())

    # Multi-step unbiasedness across binade boundary (1.875 -> 2.0) and normal tiles.
    probe_vals = torch.full((32, 32), 1.91, dtype=torch.float32)
    probe_vals[0, 0] = 2.0  # anchor tile scale at 2^0 so 1.91 sits right below 2.0 binade
    probe_vals[0, 1] = -1.91
    acc = torch.zeros_like(probe_vals)
    n_mc = 256
    for st in range(n_mc):
        acc += dequantize_split_mxfp8_s2_wrap4(
            quantize_split_mxfp8_s2_wrap4(probe_vals, base_seed=SEED, step_counter=st)
        )
    mean_rec = acc / float(n_mc)
    assert float((mean_rec - probe_vals).abs().max().item()) < 0.015

    # Unaligned shape roundtrip + writeback integration + NaN rejection.
    w_u = torch.randn(100, 70, dtype=torch.float32) * 0.1
    q_u = quantize_split_mxfp8_s2_wrap4(w_u, base_seed=SEED, step_counter=3)
    w_u_rec = dequantize_split_mxfp8_s2_wrap4(q_u)
    assert w_u_rec.shape == (100, 70) and bool(torch.isfinite(w_u_rec).all().item())
    q_u_wb = apply_split_mxfp8_s2_writeback(
        q_u, torch.randn_like(w_u) * 0.002, sigma=0.002, softlim_mode="knee_c1", base_seed=SEED, step_counter=4
    )
    assert q_u_wb.orig_shape == (100, 70)

    bad_ue = q_u.shared_ue8m0.clone()
    bad_ue[0, 0] = MXFP8_E8M0_NAN
    with pytest.raises(ValueError, match="0xFF"):
        dequantize_split_mxfp8_s2_wrap4(
            SplitMXFP8S2Tensor(q_u.e4m3_data, bad_ue, q_u.s2_residual, q_u.orig_shape, q_u.padded_shape)
        )

    # Explicit rejection of s3 / 3-bit residual & invalid inputs.
    for bad_mode in ("s3", "s3_8_wrap", "s3_6"):
        with pytest.raises(ValueError, match="s3"):
            validate_s2_residual_spec(bad_mode)
        with pytest.raises(ValueError, match="s3"):
            quantize_split_mxfp8_s2_wrap4(w, residual_mode=bad_mode)
    with pytest.raises(ValueError, match="s3"):
        quantize_split_mxfp8_s2_wrap4(w, residual_bits=3)
    with pytest.raises(ValueError, match="residual_bits"):
        validate_s2_residual_spec("s2_wrap4", 4)
    with pytest.raises(ValueError, match="residual_mode"):
        validate_s2_residual_spec("s2_sym3", 2)
    with pytest.raises(ValueError, match="2D tensor"):
        quantize_split_mxfp8_s2_wrap4(torch.zeros(16))
    with pytest.raises(ValueError, match="finite weights"):
        quantize_split_mxfp8_s2_wrap4(torch.full((32, 32), float("nan")))
    with pytest.raises(ValueError, match="global_elem_offset"):
        quantize_split_mxfp8_s2_wrap4(w, global_elem_offset=-1)
