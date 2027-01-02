# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_memory_planner, test_planner_step_and_graph_guards, test_distributed_quant_planner_guards)."""
from __future__ import annotations

# --- consolidated from test_memory_planner.py ---
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.cli.plan_memory import main as plan_cli_main
from zipsr_adamw.core.grouping_policy import ArchProfile, register_arch_profile
from zipsr_adamw.grouping import split_zipsr_param_groups
from zipsr_adamw.integrations.dion import ZipSRDionWithAux
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.kernels import emb_rowv as _emb_rowv_ops  # noqa: F401
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime.memory_planner import (
    ModelMemorySpec,
    TensorMemoryEntry,
    plan_memory,
    spec_from_module,
)
from zipsr_adamw.runtime.presets import enable_fast_full_ft


class _ToyMoEBlock(nn.Module):
    def __init__(self, num_experts: int = 4, d_model: int = 64, d_ff: int = 64) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.Module()
        self.experts.w1 = nn.Parameter(torch.randn(num_experts, d_ff, d_model, dtype=torch.bfloat16))
        self.attn_proj = nn.Linear(d_model, d_model, bias=False).to(dtype=torch.bfloat16)
        self.norm = nn.LayerNorm(d_model)


class _ToyLM(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 64, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim).to(dtype=torch.bfloat16)
        self.layers = nn.ModuleList([_ToyMoEBlock(4, dim, dim) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(dim)


def _actual_state_bytes(state_map: dict[Any, Any]) -> int:
    total = 0
    seen: set[int] = set()
    for entry in state_map.values():
        if not isinstance(entry, dict):
            continue
        for val in entry.values():
            if isinstance(val, torch.Tensor) and id(val) not in seen:
                seen.add(id(val))
                total += int(val.numel() * val.element_size())
    return total


def _actual_weight_bytes(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += int(p.numel() * p.element_size())
    return total


def test_zero_byte_exact_ledger_adamw_muon_dion() -> None:
    # 1. ZipSRAdamW (bf16_sr_noeco + bf16_int8_kahan + 3D MoE chunked/dense + emb_rowv)
    for mode, emb_mode, chunk3d in (
        ("bf16_sr_noeco", "4bit", False),
        ("bf16_sr_noeco", "4bit", True),
        ("bf16_int8_kahan", "row_v_int8_m", True),
    ):
        model = _ToyLM(vocab=128, dim=64, n_layers=1)
        plan = plan_memory(
            model, optimizer="zipsr_adamw", mode=mode, emb_state_mode=emb_mode,
            min_numel=256, expert_chunked_3d=chunk3d,
        )
        opt = ZipSRAdamW(
            model,
            lr=1e-3,
            mode=mode,
            emb_state_mode=emb_mode,
            min_numel=256,
            expert_chunked_3d=chunk3d,
            use_triton=False,
        )
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        opt.step()
        assert plan.static_weight_bytes == _actual_weight_bytes(model)
        assert plan.static_optimizer_state_bytes == _actual_state_bytes(opt.state)

    # 2. MuonWithZipSRAux (both e8m0=1B and fp32=4B row-wise block-128 scales)
    for sc_dt in ("e8m0", "fp32"):
        model_m = _ToyLM(vocab=128, dim=64, n_layers=1)
        plan_m = plan_memory(
            model_m,
            optimizer="muon",
            mode="bf16_sr_noeco",
            emb_state_mode="4bit",
            muon_momentum_mode="int8_block128",
            muon_scale_dtype=sc_dt,
            min_numel=256,
        )
        opt_m = MuonWithZipSRAux(
            model_m,
            muon_momentum_mode="int8_block128",
            muon_weight_mode="bf16_sr",
            muon_scale_dtype=sc_dt,
            promote_dtypes=False,
            use_triton=False,
            aux_kwargs={"min_numel": 256},
        )
        for p in model_m.parameters():
            p.grad = torch.ones_like(p)
        opt_m.step()
        assert plan_m.static_weight_bytes == _actual_weight_bytes(model_m)
        assert plan_m.static_optimizer_state_bytes == _actual_state_bytes(opt_m.state)

    # 3. Decoupled ZipSRDionWithAux (transient_q_cache_bytes == 0, uint8 m_perp_e8m0)
    model_d = _ToyLM(vocab=128, dim=64, n_layers=1)
    plan_d = plan_memory(
        model_d,
        optimizer="dion",
        mode="bf16_sr_noeco",
        emb_state_mode="4bit",
        dion_rank=8,
        min_numel=256,
    )
    opt_d = ZipSRDionWithAux(
        model_d,
        rank=8,
        promote_dtypes=False,
        use_triton=False,
        allow_narrow_width=True,
        aux_kwargs={"min_numel": 256},
    )
    for p in model_d.parameters():
        p.grad = torch.ones_like(p)
    opt_d.step()
    assert plan_d.transient_q_cache_bytes == 0
    assert plan_d.static_weight_bytes == _actual_weight_bytes(model_d)
    assert plan_d.static_optimizer_state_bytes == _actual_state_bytes(opt_d.state)


def test_tier_waterfall_cli_and_auto_plan_pop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Large-vocab MoE HF config exercising resident -> resident_emb_rowv -> moe_expert_pager -> layer_pager -> infeasible
    moe_cfg = {
        "model_type": "qwen2_moe",
        "hidden_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 65536,
        "intermediate_size": 2048,
        "num_experts": 16,
        "moe_intermediate_size": 1024,
        "num_experts_per_tok": 2,
    }
    p_unb = plan_memory(moe_cfg, optimizer="zipsr_adamw", emb_state_mode="fp32")
    assert p_unb.recommended_tier == "resident"
    p_res = plan_memory(moe_cfg, optimizer="zipsr_adamw", emb_state_mode="fp32", vram_budget_gb=12.0)
    assert p_res.recommended_tier == "resident"
    p_moe = plan_memory(moe_cfg, optimizer="zipsr_adamw", emb_state_mode="4bit", vram_budget_gb=1.6, host_ram_budget_gb=16.0)
    assert p_moe.recommended_tier == "moe_expert_pager"
    p_inf = plan_memory(moe_cfg, optimizer="zipsr_adamw", emb_state_mode="4bit", vram_budget_gb=0.05, host_ram_budget_gb=0.1)
    assert p_inf.recommended_tier == "infeasible" and p_inf.shortfall_bytes > 0

    # resident_emb_rowv trigger on large vocab dense config
    dense_cfg = {
        "model_type": "qwen2",
        "hidden_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 16,
        "vocab_size": 131072,
        "intermediate_size": 4096,
    }
    p_fp32 = plan_memory(dense_cfg, emb_state_mode="fp32")
    p_rv = plan_memory(dense_cfg, emb_state_mode="row_v_int8_m")
    mid_gb = (p_rv.safe_reserved_upper_bound_gib + p_fp32.safe_reserved_upper_bound_gib) / (2.0 * 0.88)
    assert plan_memory(dense_cfg, emb_state_mode="fp32", vram_budget_gb=mid_gb).recommended_tier == "resident_emb_rowv"

    # Explicit ModelMemorySpec path & layer_pager fallback
    spec = ModelMemorySpec(
        entries=(
            TensorMemoryEntry("embed.weight", (32, 64), "bfloat16", "emb"),
            TensorMemoryEntry("layers.0.w", (1024, 1024), "bfloat16", "trunk_2d", layer_idx=0),
            TensorMemoryEntry("layers.1.w", (1024, 1024), "bfloat16", "trunk_2d", layer_idx=1),
        ),
        num_layers=2,
        hidden_size=1024,
        vocab_size=32,
    )
    p_lp = plan_memory(spec, vram_budget_gb=0.015, host_ram_budget_gb=4.0)
    assert p_lp.recommended_tier == "layer_pager"

    # CLI JSON smoke
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(moe_cfg), encoding="utf-8")
    rc = plan_cli_main(["--config", str(cfg_path), "--json", "--emb-state-mode", "fp32", "--vram-budget-gb", "12"])
    assert rc == 0
    out_obj = json.loads(capsys.readouterr().out)
    assert out_obj["recommended_tier"] == "resident"
    assert out_obj["static_persistent_bytes"] == p_res.static_persistent_bytes

    # BG-V0210-02: enable_fast_full_ft consumes & pops auto_plan without TypeError
    tiny = nn.Sequential(nn.Linear(64, 64, bias=False).to(dtype=torch.bfloat16))
    bundle = enable_fast_full_ft(tiny, use_liger=False, auto_plan=True, vram_budget_gb=4.0, use_triton=False, plan_batch_size=1, plan_seq_len=16)
    try:
        assert bundle.memory_plan is not None and bundle.memory_plan.recommended_tier == "resident"
    finally:
        bundle.detach()

    with pytest.raises(MemoryError, match="infeasible"):
        enable_fast_full_ft(tiny, use_liger=False, auto_plan=True, vram_budget_gb=0.000001, use_triton=False)


def test_custom_arch_profile_non_embedding_vocab_module_classified_as_emb() -> None:
    prof_name = "custom_vocab_table_test_profile"
    prof_obj = ArchProfile(name=prof_name, embed_module_tokens=("vocab_table",))
    register_arch_profile(prof_obj)

    class _VocabTableModule(nn.Module):
        def __init__(self, vocab: int = 128, dim: int = 64) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(vocab, dim, dtype=torch.bfloat16))

    class _CustomVocabModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vocab_table = _VocabTableModule(128, 64)
            self.proj = nn.Linear(64, 64, bias=False).to(dtype=torch.bfloat16)

    model = _CustomVocabModel()
    spec = spec_from_module(model, profile=prof_name)
    by_name = {e.name: e for e in spec.entries}
    assert by_name["vocab_table.weight"].role == "emb"

    plan = plan_memory(
        model,
        optimizer="zipsr_adamw",
        mode="bf16_sr_noeco",
        emb_state_mode="row_v_int8_m",
        min_numel=256,
        profile=prof_name,
    )
    q_g, f_g, _, _ = split_zipsr_param_groups(
        model, lr=1e-3, profile=prof_obj, emb_state_mode="row_v_int8_m", promote_dtypes=False
    )
    opt = ZipSRAdamW(
        q_g + f_g,
        lr=1e-3,
        mode="bf16_sr_noeco",
        emb_state_mode="row_v_int8_m",
        min_numel=256,
        use_triton=False,
        quiet_startup_summary=True,
    )
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    assert plan.static_weight_bytes == _actual_weight_bytes(model)
    assert plan.static_optimizer_state_bytes == _actual_state_bytes(opt.state)


def test_hf_config_and_auto_plan_promote_embeddings_fp32() -> None:
    smollm3_cfg = {
        "model_type": "smollm3",
        "hidden_size": 2048,
        "num_hidden_layers": 36,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 128256,
        "intermediate_size": 11008,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    p_def = plan_memory(
        smollm3_cfg, optimizer="zipsr_adamw", mode="bf16_sr_noeco", emb_state_mode="row_v_int8_m",
        vram_budget_gb=10.8, batch_size=1, seq_len=512, gradient_checkpointing=True,
    )
    p_raw = plan_memory(
        smollm3_cfg, optimizer="zipsr_adamw", mode="bf16_sr_noeco", emb_state_mode="row_v_int8_m",
        vram_budget_gb=10.8, batch_size=1, seq_len=512, gradient_checkpointing=True,
        promote_embeddings=False,
    )
    emb_delta = 128256 * 2048 * 2
    assert p_def.static_weight_bytes - p_raw.static_weight_bytes == emb_delta
    assert p_def.static_weight_bytes == 6675832832
    assert p_def.static_optimizer_state_bytes == 3260634112
    assert p_def.static_persistent_bytes == 9936466944

    model = _ToyLM(vocab=128, dim=64, n_layers=1)
    p_mod = plan_memory(model, emb_state_mode="row_v_int8_m", promote_embeddings=True)
    split_zipsr_param_groups(model, lr=1e-3, emb_state_mode="row_v_int8_m", promote_embeddings=True, promote_dtypes=True)
    assert p_mod.static_weight_bytes == _actual_weight_bytes(model)

# --- consolidated from test_planner_step_and_graph_guards.py ---
import ast
from pathlib import Path

import pytest
import torch

from tests.conftest import REPO_ROOT
from zipsr_adamw.cli.plan_memory import main as plan_memory_main
from zipsr_adamw.integrations.dion_ops import compute_dion_trunk_bytes_per_param, resolve_dion_rank
from zipsr_adamw.kernels.backend import advance_step_and_validate_lr
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory


def test_advance_step_empty_state_no_keyerror() -> None:
    st: dict[str, object] = {}
    adv = advance_step_and_validate_lr(
        st, lr=1e-3, beta1=0.9, beta2=0.95, step_counter=None,
        is_first_step=None, capturable=False, dev=torch.device("cpu"),
    )
    assert adv.ok is True
    assert adv.step_int == 1
    assert adv.is_first is True
    assert st["step"] == 1


def test_memory_planner_dion_default_matches_resolve_dion_rank() -> None:
    spec = ModelMemorySpec(
        (TensorMemoryEntry("layers.0.mlp.w", (500, 500), "bfloat16", "trunk_2d", layer_idx=0),),
        num_layers=1, hidden_size=500, vocab_size=0, label="dion_rank_check",
    )
    mp = plan_memory(spec, optimizer="dion")
    r_expected = resolve_dion_rank(500, 500)
    assert r_expected == 63
    expected_opt_b = int(compute_dion_trunk_bytes_per_param(500, 500, r_expected)["opt_bytes"])
    assert mp.static_optimizer_state_bytes == expected_opt_b


def test_plan_memory_cli_rejects_symlink_config(tmp_path: Path) -> None:
    real_cfg = tmp_path / "cfg.json"
    real_cfg.write_text('{"hidden_size": 64, "num_hidden_layers": 1, "vocab_size": 128}', encoding="utf-8")
    link_cfg = tmp_path / "cfg_link.json"
    link_cfg.symlink_to(real_cfg)
    with pytest.raises(ValueError, match="symlink"):
        plan_memory_main(["--config", str(link_cfg), "--json"])


def test_muon_wrap_launch_and_signed_coalesce_int64() -> None:
    mg_src = (REPO_ROOT / "src/zipsr_adamw/integrations/muon_graph_ops.py").read_text(encoding="utf-8")
    assert "_wrap_launch(kernel_fn)[(rows, n_blk)]" in mg_src
    assert "_wrap_launch(kernel_fn)[(n_blocks,)]" in mg_src
    assert "kernel_fn[(" not in mg_src

    mt_src = (REPO_ROOT / "src/zipsr_adamw/integrations/muon_int8_triton.py").read_text(encoding="utf-8")
    assert "register_fake" in mt_src and "_muon_prepare_fake" in mt_src and "_muon_wb_fake" in mt_src

    sc_src = (REPO_ROOT / "src/zipsr_adamw/sync/signed_delta_coalesce.py").read_text(encoding="utf-8")
    assert sc_src.count("tl.program_id(0).to(tl.int64)") == 4
    tree = ast.parse(sc_src)
    assert tree is not None

# --- consolidated from test_distributed_quant_planner_guards.py ---
import os
import socket
import warnings
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.distributed.dcp_block128 import (
    compute_block128_dim0_chunks,
    pack_elastic_dcp_bundle,
    reshard_elastic_dcp_bundles,
)
from zipsr_adamw.distributed.hsdp_resync import (
    HSDPReplicaHashGuard,
    _gather_hash_matrix,
    _resolve_hash_gather_device,
)
from zipsr_adamw.distributed.moe_expert_pager import MoeExpertPager, _record_compute_stream
from zipsr_adamw.integrations.split_mxfp8 import (
    SplitMXFP8Tensor,
    _compute_tile_ue8m0,
    dequantize_split_mxfp8,
    quantize_split_mxfp8,
)
from zipsr_adamw.kernels.epilogue_fp8 import f32_to_e8m0_rceil_ref
from zipsr_adamw.runtime.grad_pipeline import NonFiniteGradGuard
from zipsr_adamw.runtime.memory_planner import (
    ModelMemorySpec,
    TensorMemoryEntry,
    _clamp_budget_bytes,
    plan_memory,
)
from zipsr_adamw.runtime.presets import _select_resident_layers, enable_fast_full_ft


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _hsdp_subgroup_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=4)
    try:
        g02 = dist.new_group(ranks=[0, 2])
        g13 = dist.new_group(ranks=[1, 3])
        grp = g02 if rank in (0, 2) else g13
        w = torch.full((16,), float(rank + 1), dtype=torch.float32)
        rep = HSDPReplicaHashGuard(check_every=1, src_rank=(0 if rank in (0, 2) else 1)).check_and_resync(
            {"w": w}, replicate_group=grp, step=1, force=True
        )
        assert rep.drift_detected and rep.resynced and rep.post_resync_hashes_match
        assert torch.allclose(w, torch.full_like(w, 1.0 if rank in (0, 2) else 2.0))
        # Explicit global src_rank inside subgroup [1, 3] must also succeed.
        w2 = torch.full((16,), float(rank + 10), dtype=torch.float32)
        rep2 = HSDPReplicaHashGuard(check_every=1, src_rank=(2 if rank in (0, 2) else 3)).check_and_resync(
            {"w": w2}, replicate_group=grp, step=2, force=True
        )
        assert rep2.resynced and rep2.post_resync_hashes_match
        assert torch.allclose(w2, torch.full_like(w2, 12.0 if rank in (0, 2) else 13.0))
        # Out-of-group src_rank=0 must fail closed on subgroup [1, 3] (DISTSYNC-11).
        if rank in (1, 3):
            w_bad = torch.full((16,), float(rank + 20), dtype=torch.float32)
            with pytest.raises(ValueError, match="src_rank"):
                HSDPReplicaHashGuard(check_every=1, src_rank=0).check_and_resync(
                    {"w": w_bad}, replicate_group=grp, step=3, force=True
                )
        assert _gather_hash_matrix([], 2, grp) == []
    finally:
        dist.destroy_process_group()


def test_hsdp_subgroup_src_rank_and_nccl_device_routing() -> None:
    mp.spawn(_hsdp_subgroup_worker, args=(_find_free_port(),), nprocs=4, join=True)
    assert _resolve_hash_gather_device([torch.zeros(4)], "gloo").type == "cpu"
    cuda_meta = torch.empty(4, device="meta")
    assert cuda_meta.device.type == "meta"
    class _DevTensor:
        device = torch.device("cuda", 2)
    assert _resolve_hash_gather_device([_DevTensor()], "nccl") == torch.device("cuda", 2)  # type: ignore[list-item]


def test_split_mxfp8_finite_guards_and_ue8m0_parity() -> None:
    for bad_val in (float("inf"), float("-inf"), float("nan")):
        w_bad = torch.zeros((32, 32), dtype=torch.float32)
        w_bad[0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            quantize_split_mxfp8(w_bad)

    q = quantize_split_mxfp8(torch.randn((32, 32), dtype=torch.float32), base_seed=7, step_counter=1)
    for bad_byte in (0x7F, 0xFF):
        corrupt_u8 = q.e4m3_data.view(torch.uint8).clone()
        corrupt_u8[0, 0] = bad_byte
        bad_t = SplitMXFP8Tensor(
            corrupt_u8.view(torch.float8_e4m3fn), q.shared_ue8m0, q.s4_residual, q.orig_shape, q.padded_shape
        )
        with pytest.raises(ValueError, match="E4M3 NaN"):
            dequantize_split_mxfp8(bad_t)

    bounds = torch.tensor([0.0, 1e-40, 2.0**-126, 448.0, 449.0, 1e10], dtype=torch.float32)
    got_u8, _ = _compute_tile_ue8m0(bounds.view(-1, 1, 1).expand(-1, 32, 32).contiguous())
    ref_u8, _ = f32_to_e8m0_rceil_ref(bounds, max_finite=448.0)
    assert torch.equal(got_u8, ref_u8)
    def_u8, def_rcp = f32_to_e8m0_rceil_ref(bounds)
    exp_u8, exp_rcp = f32_to_e8m0_rceil_ref(bounds, max_finite=448.0)
    assert torch.equal(def_u8, exp_u8) and torch.equal(def_rcp, exp_rcp)

    # RT1-P1-02-REG: Split-MXFP8 uses unbiased finite cap 448.0 with UE8M0 <= 0xFE clamp.
    reg_vals = [0.2185, 447.0, *(446.5 * (2.0**k) for k in (-14, -11, -5, 0, 3))]
    for v in reg_vals:
        w = torch.full((32, 32), float(v), dtype=torch.float32)
        q_reg = quantize_split_mxfp8(w, base_seed=7, step_counter=1)
        assert float(q_reg.e4m3_data.to(torch.float32).abs().max().item()) <= 448.0
        recon = dequantize_split_mxfp8(q_reg)
        rel_err = float(((recon - w).abs().max() / abs(v)).item())
        assert rel_err < 0.005, f"v={v} rel_err={rel_err:.6f}"


def test_moe_pager_hot_pool_flush_and_compute_stream_binding() -> None:
    torch.manual_seed(42)

    class _ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Parameter(torch.randn(1, 16, 16, dtype=torch.float32).repeat(4, 1, 1).contiguous())

    toy_m = _ToyMoE()
    pager = MoeExpertPager(toy_m, moe_params=[("gate_proj", toy_m.gate_proj)], hot_expert_slots_per_layer=2, device="cpu", use_pinned_mem=False)
    ls = pager.layers[0]
    hot0_before = ls["hot_pool"][0].clone()
    pager.step_lazy_schedule(0, [], lr=0.1, wd=0.5)
    assert pager.flush_lazy_experts() == 4
    w_hot0 = pager.get_resident_weights(0, [0], torch.device("cpu"))[0]
    w_cold3 = ls["store"].read_expert(3)
    assert not torch.equal(w_hot0, hot0_before)
    assert torch.equal(w_hot0, w_cold3)
    assert torch.equal(ls["param"].data[0], w_cold3)

    seen_streams: list[Any] = []

    class _StreamTarget:
        device = torch.device("cuda", 0)

        def record_stream(self, s: Any) -> None:
            seen_streams.append(s)

    cmp_s = object()
    _record_compute_stream([_StreamTarget()], torch.device("cuda", 0), cmp_s)
    _record_compute_stream([_StreamTarget()], torch.device("cpu"), cmp_s)
    assert seen_streams == [cmp_s]


def _make_smollm3_3b_meta() -> tuple[nn.Module, ModelMemorySpec]:
    v, d, nl, ff, nh, nkv = 128256, 2048, 36, 11008, 16, 4
    hd = d // nh
    entries = [
        TensorMemoryEntry("model.embed_tokens.weight", (v, d), "bfloat16", "emb"),
        TensorMemoryEntry("lm_head.weight", (v, d), "bfloat16", "emb"),
    ]
    for i in range(nl):
        entries.extend([
            TensorMemoryEntry(f"model.layers.{i}.self_attn.q_proj.weight", (d, d), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.self_attn.k_proj.weight", (nkv * hd, d), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.self_attn.v_proj.weight", (nkv * hd, d), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.self_attn.o_proj.weight", (d, d), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.mlp.gate_proj.weight", (ff, d), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.mlp.up_proj.weight", (ff, d), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.mlp.down_proj.weight", (d, ff), "bfloat16", "trunk_2d", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.input_layernorm.weight", (d,), "float32", "fp32_island", layer_idx=i),
            TensorMemoryEntry(f"model.layers.{i}.post_attention_layernorm.weight", (d,), "float32", "fp32_island", layer_idx=i),
        ])
    entries.append(TensorMemoryEntry("model.norm.weight", (d,), "float32", "fp32_island"))

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.empty((2, 2), device="meta", dtype=torch.bfloat16))

    class _Dummy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block() for _ in range(nl)])

    return _Dummy(), ModelMemorySpec(tuple(entries), nl, d, v, "smollm3_3b")


def test_t4_budget_cap_ga_accounting_and_auto_plan_anchor() -> None:
    assert _clamp_budget_bytes(15.0, 15_637_086_208) == pytest.approx(14.563173294067383, rel=1e-6)
    dummy_m, spec = _make_smollm3_3b_meta()
    mp_ga8 = plan_memory(
        spec, mode="bf16_sr_noeco", emb_state_mode="row_v_int8_m", vram_budget_gb=14.5632,
        batch_size=2, seq_len=512, gradient_checkpointing=True, step_in_backward=False, grad_accum=8,
    )
    assert mp_ga8.recommended_tier == "layer_pager"
    assert 16 <= int(mp_ga8.recommended_kwargs["resident_layer_count"]) <= 24
    assert mp_ga8.recommended_kwargs["step_in_backward"] is False

    n_trunk = 36 * (2048 * (2048 + 2 * 4 * 128) + 2048 * 2048 + 3 * 2048 * 11008)
    n_emb = 2 * 128256 * 2048
    res_sel = _select_resident_layers(dummy_m, 14.5632, "bf16_sr_noeco", n_trunk, n_emb, True, grad_accum=8)
    assert res_sel is not None and 16 <= res_sel <= 24

    class _SmallLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(128, 32)
            self.fc = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.embed_tokens(x))

    for auto_plan in (False, True):
        bundle = enable_fast_full_ft(
            _SmallLM(), vram_budget_gb=14.5632, grad_accum=8, auto_plan=auto_plan,
            use_liger=False, lm_head_backend="zipsr", packing="none", auto_chunked_ce=False,
            plan_batch_size=1, plan_seq_len=16, use_triton=False,
        )
        assert bundle.anchor is not None
        assert bundle.anchor.gpu_persistent_bytes() == 0
        assert bundle.controller is None or bundle.controller.use_transient_fp32_grad is False
        assert bundle.memory_plan is None or bundle.memory_plan.usable_vram_bytes <= int(14.5632 * (1024**3))


def test_elastic_dcp_rejects_missing_dup_and_offset_gap() -> None:
    chunks = compute_block128_dim0_chunks((48, 64), 4, block_size=128)
    full_4b = ZipSRState4Bit.from_float(torch.randn((48, 64), dtype=torch.float32), kind="nf4", block_size=128)
    bundles = [
        pack_elastic_dcp_bundle(state4bit={"w": full_4b[s:e]}, expert_steps=None, ema_shadow=None, global_elem_offsets={"w": s * 64}, world_size=4, block_size=128)
        for s, e in chunks
    ]
    r3, _ = reshard_elastic_dcp_bundles(bundles, 3)
    r1, _ = reshard_elastic_dcp_bundles(r3, 1)
    assert torch.equal(r1[0]["state4bit"]["w"]["codes"], full_4b.codes)

    with pytest.raises(ValueError, match="Incomplete/duplicate"):
        reshard_elastic_dcp_bundles([bundles[0], bundles[2], bundles[3]], 3)
    with pytest.raises(ValueError, match="start at global block offset 0|gap/overlap"):
        reshard_elastic_dcp_bundles([bundles[0], bundles[0], bundles[2], bundles[3]], 3)
    bad_off = [dict(b, meta=dict(b["meta"], philox_block_offsets=dict(b["meta"]["philox_block_offsets"]))) for b in bundles]
    bad_off[2]["meta"]["philox_block_offsets"]["w"] += 1
    with pytest.raises(ValueError, match="gap/overlap"):
        reshard_elastic_dcp_bundles(bad_off, 3)


def test_zdr2_rollback_keeps_global_step_and_clean_warnings() -> None:
    torch.manual_seed(7)
    m = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 4, bias=False))
    opt = ZipSRAdamW(m, lr=1e-2, mode="bf16_sr_noeco", use_triton=False, min_numel=128, quiet_startup_summary=True)
    with warnings.catch_warnings(record=True) as caught_init:
        warnings.simplefilter("always")
        opt.register_plugin(NonFiniteGradGuard(step_in_backward_mode="zdr2_rollback"))
        ctrl = ZipsrEmb32StepController(m, opt, step_in_backward=True)
        ctrl.install_backward_hooks()
    assert not any("without ZDR2" in str(w.message) for w in caught_init)
    step_before = int(getattr(opt, "_global_step", 0))
    out = m(torch.randn(2, 16))
    out.register_hook(lambda g: g.fill_(float("nan")))
    with warnings.catch_warnings(record=True) as caught_step:
        warnings.simplefilter("always")
        out.sum().backward()
        res = ctrl.step()
    assert res["nonfinite_detected"] is True
    assert int(getattr(opt, "_global_step", 0)) == step_before
    msgs = [str(w.message) for w in caught_step]
    assert not any("without ZDR2" in msg or "(half-model step skew)" in msg for msg in msgs)
    assert any("ZDR2 atomic rollback" in msg for msg in msgs)
