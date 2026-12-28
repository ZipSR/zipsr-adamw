# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for pure-CPU 0-byte static memory planner (`U3`) and `auto_plan` wiring."""
from __future__ import annotations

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
    mid_gb = ((p_rv.static_persistent_bytes + p_rv.estimated_dynamic_peak_bytes) + (p_fp32.static_persistent_bytes + p_fp32.estimated_dynamic_peak_bytes)) / (2.0 * 1024**3 * 0.88)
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
