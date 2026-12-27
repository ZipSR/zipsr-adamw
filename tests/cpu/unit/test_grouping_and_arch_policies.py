# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for parameter grouping, 10-family golden fixtures, multimodal tokens, and arch policies."""

from __future__ import annotations

from tests.conftest import REPO_ROOT

import logging
import pytest
import torch
import torch.nn as nn
from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.grouping_policy import is_1d_norm_module, is_adaln_module
from zipsr_adamw.grouping import split_zipsr_param_groups
import json
from pathlib import Path
from typing import Any
from zipsr_adamw.grouping import split_zipsr_named_params
import warnings
import zipsr_adamw
from zipsr_adamw import (
    HostPolyakEMA, ParamOverrideRule, build_zipsr_adamw, tag_zipsr_param_groups, unfreeze_module_for_zipsr,
)
from zipsr_adamw.core.grouping_policy import normalize_emb_state_mode
from zipsr_adamw.grouping import _DIT_COND_FP32_TOKENS, _VLA_FP32_HEAD_TOKENS, is_modality_fp32_param_name
from zipsr_adamw import ArchProfile, GroupingPolicy, get_arch_profile, list_arch_profiles, register_arch_profile
from zipsr_adamw.core import grouping_policy as gp_mod

class _FSDPModule(nn.Module):
    pass

class _Qwen3RMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

class _AdaLayerNormZero(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d, d * 6, bias=True)
        self.norm = nn.LayerNorm(d)

def _wrap_fsdp2(mod: nn.Module) -> nn.Module:
    orig_cls = type(mod)
    fsdp_cls = type(f"FSDP{orig_cls.__name__}", (_FSDPModule, orig_cls), {})
    fsdp_cls.__bases__ = (orig_cls,)
    # Recreate authentic FSDP2 base order: [FSDP<Orig>, FSDPModule, Orig, ...]
    fsdp_cls2 = type(f"FSDP{orig_cls.__name__}", (_FSDPModule, orig_cls), {})
    mod.__class__ = fsdp_cls2
    return mod

def test_fsdp2_mro_and_rmsnorm_detection() -> None:
    if hasattr(nn, "RMSNorm"):
        rn = nn.RMSNorm(64)
        assert is_1d_norm_module(rn)
        # Rename class via dynamic FSDP2 subclass
        f_rn = type("FSDPRMSNorm", (_FSDPModule, nn.RMSNorm), {})
        inst = nn.RMSNorm(64)
        inst.__class__ = f_rn
        assert is_1d_norm_module(inst)

    q3 = _Qwen3RMSNorm(64)
    f_q3 = type("FSDPQwen3RMSNorm", (_FSDPModule, _Qwen3RMSNorm), {})
    q3.__class__ = f_q3
    assert is_1d_norm_module(q3)

    adaln = _AdaLayerNormZero(64)
    f_adaln = type("FSDPAdaLayerNormZero", (_FSDPModule, _AdaLayerNormZero), {})
    adaln.__class__ = f_adaln
    assert is_adaln_module(adaln)

def test_moe_2d_router_fp32_and_cautious_exempt() -> None:
    class _ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(64, 256)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(256, 8, bias=False)
            self.mlp.proj = nn.Linear(256, 256, bias=False)

    m = _ToyMoE()
    q_grps, f_grps, _, _ = split_zipsr_param_groups(
        m, lr=1e-3, promote_dtypes=False, max_fp32_non_emb_2d_ratio=1.0, fp32_guard_action="ignore"
    )
    all_grps = q_grps + f_grps
    gate_grp = next(g for g in all_grps if any(n.endswith("mlp.gate.weight") for n in g["param_names"]))
    proj_grp = next(g for g in all_grps if any(n.endswith("mlp.proj.weight") for n in g["param_names"]))
    assert gate_grp["fp32_state"] is True
    assert gate_grp["cautious_exempt"] is True
    assert proj_grp["fp32_state"] is False
    assert proj_grp["cautious_exempt"] is False

def test_flux_adaln_large_2d_not_promoted_and_guard_warns_or_raises() -> None:
    class _SyntheticFlux(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.double_blocks = nn.ModuleList([nn.Module()])
            self.double_blocks[0].norm1 = _AdaLayerNormZero(512)  # 512*3072 = 1.57M >= 1M
            self.double_blocks[0].attn = nn.Linear(512, 512, bias=False)

    m = _SyntheticFlux()
    q_grps, f_grps, _, _ = split_zipsr_param_groups(
        m, lr=1e-3, promote_dtypes=False, adaln_fp32_max_numel=1_048_576, fp32_guard_action="raise"
    )
    all_grps = q_grps + f_grps
    big_grp = next(g for g in all_grps if any(n.endswith("norm1.linear.weight") for n in g["param_names"]))
    assert big_grp["fp32_state"] is False

    # Force high FP32-2D ratio by lowering threshold -> warn or raise with Top-3 patterns.
    with pytest.warns(UserWarning, match="fp32_non_emb_2d_ratio="):
        split_zipsr_param_groups(m, lr=1e-3, promote_dtypes=False, adaln_fp32_max_numel=None, fp32_guard_action="warn")
    with pytest.raises(ValueError, match="norm1.linear.weight"):
        split_zipsr_param_groups(m, lr=1e-3, promote_dtypes=False, adaln_fp32_max_numel=None, fp32_guard_action="raise")

def test_rank0_three_line_startup_summary(caplog: pytest.LogCaptureFixture) -> None:
    m = nn.Sequential(nn.Linear(256, 256, bias=False), nn.Linear(256, 128, bias=False))
    with caplog.at_level(logging.INFO, logger="zipsr_adamw"):
        ZipSRAdamW(m, profile="llm_pretrain", use_triton=False, rank=0)
    msgs = [r.getMessage() for r in caplog.records if r.name == "zipsr_adamw"]
    assert len(msgs) == 3
    assert msgs[0].startswith("ZipSRAdamW[profile=llm_pretrain mode=bf16_sr_noeco")
    assert "memory estimate:" in msgs[1]
    assert "top FP32-2D:" in msgs[2]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="zipsr_adamw"):
        ZipSRAdamW(m, profile="llm_pretrain", use_triton=False, rank=1)
    assert not [r for r in caplog.records if r.name == "zipsr_adamw"]

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "grouping_parity"

class _RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

class AdaLayerNormZero(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True, dtype=torch.bfloat16)

class _TinyExperts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w13 = nn.Parameter(torch.zeros(4, 256, 64, dtype=torch.bfloat16))
        self.w2 = nn.Parameter(torch.zeros(4, 64, 128, dtype=torch.bfloat16))
        self.gate_up_proj = nn.Parameter(torch.zeros(4, 2, 128, 64, dtype=torch.bfloat16))
        self.tiny = nn.Parameter(torch.zeros(4, 4, 4, dtype=torch.bfloat16))

def _make_dense_llm(*, tied: bool) -> nn.Module:
    m = nn.Module()
    m.embed_tokens = nn.Embedding(64, 32, dtype=torch.bfloat16)
    m.norm = _RMSNorm(32)
    layer = nn.Module()
    layer.input_layernorm = _RMSNorm(32)
    layer.q_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    layer.k_proj = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
    layer.gate_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    layer.down_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    layer.post_attention_layernorm = nn.LayerNorm(32, dtype=torch.bfloat16)
    m.layers = nn.ModuleList([layer])
    m.lm_head = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    if tied:
        m.lm_head.weight = m.embed_tokens.weight
    return m

def _make_qwen35_nested() -> nn.Module:
    m = nn.Module()
    m.embed_tokens = nn.Embedding(64, 32, dtype=torch.bfloat16)
    m.embed_tokens_per_layer = nn.Embedding(64, 16, dtype=torch.bfloat16)
    m.ngram_embedding = nn.Parameter(torch.zeros(32, 16, dtype=torch.bfloat16))
    layer = nn.Module()
    layer.q_norm = _RMSNorm(16)
    layer.k_norm = _RMSNorm(16)
    layer.per_layer_input_gate = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    layer.per_layer_projection_norm = _RMSNorm(16)
    layer.input_mix_weight_down = nn.Parameter(torch.zeros(32, 8, dtype=torch.bfloat16))
    layer.input_mix_weight_up = nn.Parameter(torch.zeros(8, 32, dtype=torch.bfloat16))
    sc = nn.Module()
    sc.in_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.out_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.conv = nn.Conv1d(32, 32, kernel_size=4, groups=32, dtype=torch.bfloat16)
    layer.short_conv = sc
    m.layers = nn.ModuleList([layer])
    return m

def _make_qwen4_new() -> nn.Module:
    m = nn.Module()
    m.embed_tokens = nn.Embedding(64, 32, dtype=torch.bfloat16)
    m.position_embedding_table = nn.Parameter(torch.zeros(16, 32, dtype=torch.bfloat16))
    layer = nn.Module()
    layer.block_inject_weight = nn.Parameter(torch.zeros(32, 32, dtype=torch.bfloat16))
    layer.index_qk_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    layer.hc_norm = _RMSNorm(32)
    layer.enorm = _RMSNorm(32)
    layer.hnorm = _RMSNorm(32)
    layer.operator_norm = _RMSNorm(32)
    layer.post_operator_norm = _RMSNorm(32)
    layer.post_ffn_norm = _RMSNorm(32)
    layer.shared_expert_gate = nn.Linear(32, 1, bias=False, dtype=torch.bfloat16)
    layer.router = nn.Linear(32, 8, bias=False, dtype=torch.bfloat16)
    m.layers = nn.ModuleList([layer])
    return m

def _make_vlm() -> nn.Module:
    m = nn.Module()
    vis = nn.Module()
    pe = nn.Module()
    pe.proj = nn.Conv2d(3, 32, kernel_size=4, stride=4, dtype=torch.bfloat16)
    vis.patch_embed = pe
    vis.pos_embed = nn.Parameter(torch.zeros(1, 16, 32, dtype=torch.bfloat16))
    vis.cls_token = nn.Parameter(torch.zeros(1, 1, 32, dtype=torch.bfloat16))
    vis.register_tokens = nn.Parameter(torch.zeros(1, 4, 32, dtype=torch.bfloat16))
    vis.storage_tokens = nn.Parameter(torch.zeros(1, 2, 32, dtype=torch.bfloat16))
    vis.mask_token = nn.Parameter(torch.zeros(1, 1, 32, dtype=torch.bfloat16))
    vis.vlln = _RMSNorm(32)
    m.vision_tower = vis
    m.deepstack_merger_list = nn.ModuleList([nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)])
    m.mm_projector = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    m.embed_tokens = nn.Embedding(64, 64, dtype=torch.bfloat16)
    return m

def _make_dit_diffusion() -> nn.Module:
    m = nn.Module()
    m.t_embedder = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
    m.time_embed = nn.Linear(32, 32, bias=True, dtype=torch.bfloat16)
    m.timestep_embedder = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.diffusion_step_encoder = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.adaln_modulation = nn.Linear(32, 64, bias=True, dtype=torch.bfloat16)
    m.sigma_embed = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    m.guidance_in = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    m.scale_shift_table = nn.Parameter(torch.zeros(2, 32, dtype=torch.bfloat16))
    m.single_stream_modulation = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    m.norm_out = nn.LayerNorm(32, dtype=torch.bfloat16)
    m.proj_out = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.proj_out_1 = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.proj_out_2 = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    blk = nn.Module()
    blk.norm1 = AdaLayerNormZero(32, 64)
    blk.norm_big = AdaLayerNormZero(1024, 1536)
    blk.proj_out = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    blk.attn_q = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    m.double_blocks = nn.ModuleList([blk])
    return m

def _make_vla_robotics() -> nn.Module:
    m = nn.Module()
    m.action_in_proj = nn.Linear(17, 32, bias=True, dtype=torch.bfloat16)
    m.action_out_proj = nn.Linear(32, 17, bias=True, dtype=torch.bfloat16)
    m.action_head = nn.Linear(32, 37, bias=False, dtype=torch.bfloat16)
    m.action_encoder = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    m.action_decoder = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    m.state_proj = nn.Linear(14, 32, bias=False, dtype=torch.bfloat16)
    m.proprio_proj = nn.Linear(14, 32, bias=False, dtype=torch.bfloat16)
    m.final_layer = nn.Linear(32, 17, bias=False, dtype=torch.bfloat16)
    m.encoder_robot_state_input_proj = nn.Linear(14, 32, bias=False, dtype=torch.bfloat16)
    m.action_queries = nn.Parameter(torch.zeros(8, 32, dtype=torch.bfloat16))
    m.odd_head = nn.Linear(129, 32, bias=False, dtype=torch.bfloat16)
    m.trunk = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    return m

def _make_moe_3d() -> nn.Module:
    m = nn.Module()
    layer = nn.Module()
    layer.experts = _TinyExperts()
    mlp = nn.Module()
    mlp.gate = nn.Linear(64, 4, bias=False, dtype=torch.bfloat16)
    mlp.gate_proj = nn.Linear(64, 128, bias=False, dtype=torch.bfloat16)
    layer.mlp = mlp
    layer.w13 = nn.Parameter(torch.zeros(4, 64, 64, dtype=torch.bfloat16))
    layer.w2 = nn.Parameter(torch.zeros(4, 64, 64, dtype=torch.bfloat16))
    layer.conv1d = nn.Conv1d(32, 32, kernel_size=4, dtype=torch.bfloat16)
    m.layers = nn.ModuleList([layer])
    return m

def _make_ssm_mamba() -> nn.Module:
    m = nn.Module()
    m.A_log = nn.Parameter(torch.zeros(16, 8, dtype=torch.bfloat16))
    m.dt_bias = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    m.in_proj_a = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    m.in_proj_b = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    m.conv1d = nn.Conv1d(32, 32, kernel_size=4, dtype=torch.bfloat16)
    q = nn.Module()
    q.weight = nn.Parameter(torch.zeros(64, 4, dtype=torch.bfloat16))
    m.q_conv1d = q
    m.dconv = nn.Conv1d(16, 16, kernel_size=3, dtype=torch.bfloat16)
    m.causal_conv = nn.Conv1d(16, 16, kernel_size=3, dtype=torch.bfloat16)
    sc = nn.Module()
    sc.in_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.out_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    sc.conv = nn.Parameter(torch.zeros(32, 4, dtype=torch.bfloat16))
    m.short_conv = sc
    m.norm_conv = _RMSNorm(32)
    return m

def _make_conv1d_unet() -> nn.Module:
    m = nn.Module()
    db = nn.Module()
    db.conv_large = nn.Conv1d(256, 256, kernel_size=2, bias=False, dtype=torch.bfloat16)
    db.conv_depthwise = nn.Conv1d(256, 256, kernel_size=2, groups=256, bias=False, dtype=torch.bfloat16)
    db.conv_small = nn.Conv1d(16, 16, kernel_size=3, bias=True, dtype=torch.bfloat16)
    m.down_blocks = nn.ModuleList([db])
    mb = nn.Module()
    mb.norm = nn.GroupNorm(4, 32, dtype=torch.bfloat16)
    m.mid_block = mb
    m.final_conv = nn.Conv1d(256, 256, kernel_size=2, bias=False, dtype=torch.bfloat16)
    return m

_FAMILIES = {
    "dense_llm_untied": lambda: _make_dense_llm(tied=False), "dense_llm_tied": lambda: _make_dense_llm(tied=True),
    "qwen35_nested": _make_qwen35_nested, "qwen4_new": _make_qwen4_new, "vlm": _make_vlm,
    "dit_diffusion": _make_dit_diffusion, "vla_robotics": _make_vla_robotics, "moe_3d": _make_moe_3d,
    "ssm_mamba": _make_ssm_mamba, "conv1d_unet": _make_conv1d_unet,
}

def _snapshot_family(name: str) -> dict[str, Any]:
    model = _FAMILIES[name]()
    orig_dtypes = {n: str(p.dtype) for n, p in model.named_parameters()}
    shapes = {n: list(p.shape) for n, p in model.named_parameters()}
    q_named, f_named, _, _ = split_zipsr_named_params(
        model.named_parameters(), lr=1e-3, weight_decay=0.1, emb_state_mode="4bit"
    )
    q_mod, f_mod, _, _ = split_zipsr_param_groups(
        model, lr=1e-3, weight_decay=0.1, promote_dtypes=True, emb_state_mode="4bit"
    )

    def _flatten(q_grps: list[dict[str, Any]], f_grps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for kind, grps in (("quant", q_grps), ("fp32", f_grps)):
            for g in grps:
                for p, nm in zip(g["params"], g["param_names"], strict=True):
                    rows.append(
                        {
                            "name": nm,
                            "group_kind": kind,
                            "zipsr_emb": bool(g["zipsr_emb"]),
                            "zipsr_norm": bool(g["zipsr_norm"]),
                            "fp32_state": bool(g["fp32_state"]),
                            "cautious_exempt": bool(g["cautious_exempt"]),
                            "is_moe_grouped": bool(g["is_moe_grouped"]),
                            "emb_state_mode": g["emb_state_mode"],
                            "emb_row_v_int8_m": bool(g.get("emb_row_v_int8_m", False)),
                            "weight_decay": float(g["weight_decay"]),
                            "orig_dtype": orig_dtypes[nm],
                            "post_dtype": str(p.dtype),
                            "shape": shapes[nm],
                            "cast_to_bf16_candidate": bool(
                                p.ndim == 2 and p.is_floating_point() and not g["fp32_state"]
                            ),
                        }
                    )
        rows.sort(key=lambda r: r["name"])
        return rows

    named_rows = _flatten(q_named, f_named)
    mod_rows = _flatten(q_mod, f_mod)

    # Also capture row_v_int8_m variant on module path for complete mode parity.
    model_rv = _FAMILIES[name]()
    q_rv, f_rv, _, _ = split_zipsr_param_groups(
        model_rv, lr=1e-3, weight_decay=0.1, promote_dtypes=False, emb_state_mode="row_v_int8_m"
    )
    rv_rows = _flatten(q_rv, f_rv)
    return {
        "family": name, "named_params": named_rows, "module_promote_dtypes_true": mod_rows,
        "module_row_v_int8_m": rv_rows,
    }

@pytest.mark.parametrize("family", sorted(_FAMILIES.keys()))
def test_grouping_parity_fixture_exact_match(family: str) -> None:
    fixture_path = FIXTURE_DIR / f"{family}.json"
    assert fixture_path.is_file(), f"Missing grouping parity fixture: {fixture_path}"
    expected = json.loads(fixture_path.read_text(encoding="utf-8"))
    actual = _snapshot_family(family)
    assert actual == expected, f"Grouping parity mismatch on family={family!r}"

def _generate_fixtures() -> None:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for family in sorted(_FAMILIES.keys()):
        snap = _snapshot_family(family)
        out = FIXTURE_DIR / f"{family}.json"
        out.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {out.name} ({len(snap['module_promote_dtypes_true'])} params)")

if __name__ == "__main__":
    _generate_fixtures()

class AdaLayerNormZeroMm(nn.Module):
    """Minimal Flux/DiT-style AdaLayerNorm with child 2D modulation linear."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.linear = nn.Linear(dim, dim * 6)

class _TinyVLA(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.proj = nn.Linear(dim, dim, bias=False)
        self.vision_tower.register_tokens = nn.Parameter(torch.randn(1, 4, dim))
        self.vision_tower.storage_tokens = nn.Parameter(torch.randn(1, 4, dim))
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(64, dim)
        self.language_model.blk = nn.Linear(dim, dim, bias=False)
        self.language_model.per_layer_projection_norm = nn.LayerNorm(dim)
        self.action_head = nn.Linear(dim, 7, bias=False)
        self.action_out_proj = nn.Linear(dim, 14, bias=False)
        self.norm1 = AdaLayerNormZeroMm(dim)
        self.scale_shift_table = nn.Parameter(torch.randn(2, dim))
        self.mask_tokens = nn.Parameter(torch.randn(1, 2, dim))
        self.predictor_pos_embed = nn.Parameter(torch.randn(1, 8, dim))
        self.img_mod_embed = nn.Parameter(torch.randn(1, 2, dim))
        self.video_mod_embed = nn.Parameter(torch.randn(1, 2, dim))

def test_version_and_wave1_exports_and_rowv_alias() -> None:
    assert zipsr_adamw.__version__ == "0.2.9"
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    assert normalize_emb_state_mode("row_fp32_v_int8_m") == ("row_v_int8_m", False)
    assert normalize_emb_state_mode("row_v_fp32_m_int8") == ("row_v_int8_m", False)
    assert normalize_emb_state_mode("row_v_int8_m") == ("row_v_int8_m", False)

    tiny = nn.Sequential(nn.Embedding(32, 128), nn.Linear(128, 128, bias=False))
    b = build_zipsr_adamw(
        tiny,
        lr=1e-3,
        preset="rlvr",
        emb_state_mode="row_fp32_v_int8_m",
        cast_2d_to_bf16=False,
    )
    assert b.optimizer.mode == "bf16_int8_kahan"
    assert b.optimizer.use_cautious is False
    assert b.optimizer.emb_state_mode == "row_v_int8_m"

def test_param_override_rules_per_group_mode_and_safety_guards() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        ParamOverrideRule(pattern="vision_tower.", lr=1e-5, lr_scale=0.1)

    m = _TinyVLA(dim=128)
    b = build_zipsr_adamw(
        m,
        lr=1e-4,
        mode="bf16_sr_noeco",
        lr_rules={
            "vision_tower.": 1e-5,
            "language_model.blk": {"lr_scale": 0.5, "mode": "bf16_int8_kahan"},
        },
        param_overrides={"action_head.weight": {"lr_scale": 10.0, "weight_decay": 0.05}},
        cast_2d_to_bf16=False,
    )
    opt = b.optimizer
    by_name: dict[str, dict[str, object]] = {}
    for g in opt.param_groups:
        for nm in g["param_names"]:
            by_name[nm] = g

    assert by_name["vision_tower.proj.weight"]["lr"] == pytest.approx(1e-5)
    assert by_name["vision_tower.register_tokens"]["lr"] == pytest.approx(1e-5)
    assert by_name["vision_tower.register_tokens"]["zipsr_emb"] is True
    assert by_name["vision_tower.register_tokens"]["cautious_exempt"] is True
    assert by_name["language_model.blk.weight"]["lr"] == pytest.approx(5e-5)
    assert by_name["language_model.blk.weight"]["mode"] == "bf16_int8_kahan"
    assert by_name["action_head.weight"]["lr"] == pytest.approx(1e-3)
    assert by_name["action_head.weight"]["fp32_state"] is True
    assert by_name["action_head.weight"]["cautious_exempt"] is True
    assert by_name["action_head.weight"]["weight_decay"] == pytest.approx(0.05)

    # Mixed modes produce distinct effective_weight_mode and stay isolated in state_dict roundtrip.
    p_sr = m.vision_tower.proj.weight
    p_kh = m.language_model.blk.weight
    assert opt._effective_weight_mode(p_sr.to(torch.bfloat16), by_name["vision_tower.proj.weight"]) != (
        opt._effective_weight_mode(p_kh.to(torch.bfloat16), by_name["language_model.blk.weight"])
    )
    # Run one step with BF16 tensors for MT/group mode bucket isolation check.
    p_sr.data = p_sr.data.to(torch.bfloat16)
    p_kh.data = p_kh.data.to(torch.bfloat16)
    for p in m.parameters():
        p.grad = torch.randn_like(p) * 0.01
    opt.step()
    sd = opt.state_dict()
    opt2 = build_zipsr_adamw(
        _TinyVLA(dim=128),
        lr=1e-4,
        mode="bf16_sr_noeco",
        lr_rules={
            "vision_tower.": 1e-5,
            "language_model.blk": {"lr_scale": 0.5, "mode": "bf16_int8_kahan"},
        },
        param_overrides={"action_head.weight": {"lr_scale": 10.0, "weight_decay": 0.05}},
        cast_2d_to_bf16=False,
    ).optimizer
    opt2.load_state_dict(sd)
    assert any(g.get("mode") == "bf16_int8_kahan" for g in opt2.param_groups)

    # Unsafe downgrade raises ValueError.
    with pytest.raises(ValueError, match="cannot force fp32_state=False"):
        build_zipsr_adamw(
            m,
            lr=1e-4,
            lr_rules=[ParamOverrideRule(pattern="action_head.weight", fp32_state=False)],
            cast_2d_to_bf16=False,
        )
    with pytest.raises(ValueError, match="cannot strip cautious_exempt=True"):
        build_zipsr_adamw(
            m,
            lr=1e-4,
            lr_rules=[ParamOverrideRule(pattern="vision_tower.register_tokens", cautious_exempt=False)],
            cast_2d_to_bf16=False,
        )
    # Invalid group mode fails validation.
    with pytest.raises(ValueError, match="Unsupported per-group mode"):
        opt.add_param_group({"params": [torch.randn(8, 8, requires_grad=True)], "mode": "bad_mode"})

def test_untagged_raw_multi_group_warning_and_tag_zipsr_param_groups() -> None:
    m = _TinyVLA(dim=128)
    raw = [
        {
            "params": [m.vision_tower.proj.weight, m.vision_tower.register_tokens],
            "lr": 1e-5,
            "weight_decay": 0.02,
            "custom_tag": "vit",
        },
        {
            "params": [
                m.language_model.blk.weight, m.language_model.per_layer_projection_norm.weight,
            ],
            "lr": 2e-4,
            "weight_decay": 0.1,
            "custom_tag": "llm",
        },
    ]
    with pytest.warns(UserWarning, match="tag_zipsr_param_groups"):
        ZipSRAdamW(raw, warn_untagged_params=True)

    tagged = tag_zipsr_param_groups(m, raw)
    assert len(tagged) >= 4
    by_name = {nm: g for g in tagged for nm in g["param_names"]}
    assert by_name["vision_tower.proj.weight"]["lr"] == pytest.approx(1e-5)
    assert by_name["vision_tower.proj.weight"]["custom_tag"] == "vit"
    assert by_name["vision_tower.register_tokens"]["zipsr_emb"] is True
    assert by_name["vision_tower.register_tokens"]["cautious_exempt"] is True
    assert by_name["language_model.per_layer_projection_norm.weight"]["zipsr_norm"] is True
    assert by_name["language_model.per_layer_projection_norm.weight"]["weight_decay"] == 0.0
    assert by_name["language_model.blk.weight"]["custom_tag"] == "llm"

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ZipSRAdamW(tagged, warn_untagged_params=True)
    assert not any("raw untagged param_groups" in str(w.message) for w in rec)

def test_hot_unfreeze_ema_register_and_dtensor_auto_upgrade() -> None:
    m = _TinyVLA(dim=128)
    for p in m.vision_tower.parameters():
        p.requires_grad_(False)
    b = build_zipsr_adamw(m, lr=1e-4, cast_2d_to_bf16=False)
    ema = HostPolyakEMA(m, decay=0.9, update_every=1, async_cpu_thread=False)
    tracked_p1 = set(ema._shadows.keys())
    assert not any(k.startswith("vision_tower.") for k in tracked_p1)

    sched = torch.optim.lr_scheduler.ConstantLR(b.optimizer, factor=1.0, total_iters=2)
    with pytest.warns(UserWarning, match="rebuild the LRScheduler"):
        appended = unfreeze_module_for_zipsr(
            m,
            "vision_tower.",
            b.optimizer,
            lr=1e-5,
            ema=ema,
            controller=b.controller,
            scheduler=sched,
        )
    assert appended
    assert all(p.requires_grad for p in m.vision_tower.parameters())
    assert any(k.startswith("vision_tower.") for k in ema._shadows)
    assert ema.report_memory_bytes()["gpu_persistent_bytes"] == 0
    for nm, p in m.vision_tower.named_parameters():
        if nm == "register_tokens":
            g = b.optimizer._param_index_cache[id(p)][0]
            assert g["zipsr_emb"] is True and g["cautious_exempt"] is True
    ema.close()

    def _make_fake_dtensor_param() -> nn.Parameter:
        p = nn.Parameter(torch.randn(16, 16))
        p.device_mesh = "mock_mesh"  # type: ignore[attr-defined]
        p.placements = ()  # type: ignore[attr-defined]
        return p

    # DTensor state_format="auto": upgrade when state empty, fail closed after packed state exists.
    p_plain = nn.Parameter(torch.randn(16, 16))
    opt_auto_empty = ZipSRAdamW([p_plain], state_format="auto", warn_untagged_params=False)
    assert opt_auto_empty.state_format == "packed"
    opt_auto_empty.add_param_group({"params": [_make_fake_dtensor_param()]})
    assert opt_auto_empty.state_format == "subclass"

    p_plain2 = nn.Parameter(torch.randn(16, 16))
    opt_auto_used = ZipSRAdamW([p_plain2], state_format="auto", warn_untagged_params=False)
    p_plain2.grad = torch.randn_like(p_plain2)
    opt_auto_used.step()
    with pytest.raises(ValueError, match="state_format='subclass'"):
        opt_auto_used.add_param_group({"params": [_make_fake_dtensor_param()]})

def test_all_53_modality_tokens_adaln_recurse_and_zero_llm_false_positives() -> None:
    assert len(_VLA_FP32_HEAD_TOKENS) == 18  # 17 upstream + Qwen3-VL deepstack_merger_list
    assert len(_DIT_COND_FP32_TOKENS) == 22  # 17 upstream + 4 FLUX.2 + diffusion_step_encoder

    all_53_names = [
        *[f"model.{tok}.weight" for tok in _VLA_FP32_HEAD_TOKENS],
        *[f"model.{tok}.weight" for tok in _DIT_COND_FP32_TOKENS],
        *[
            "vit.register_tokens", "vit.mask_token", "vit.mask_tokens", "policy.action_queries", "vit.spatial_pos_embed",
            "vit.temporal_pos_embed", "pred.predictor_pos_embed", "enc.encoder_1d_feature_pos_embed", "dec.decoder_pos_embed",
            "vit.img_mod_embed", "vit.video_mod_embed", "enc.position_embedding", "vit.storage_tokens",
        ],
        "model.vlln.weight",
        "model.per_layer_projection_norm.weight",
    ]
    assert len(all_53_names) == 55  # 18+22+13+2=55 (incl. vlln, per_layer_projection_norm, diffusion_step_encoder)
    named = [
        (
            nm,
            nn.Parameter(
                torch.randn(128)
                if nm.endswith((".vlln.weight", ".per_layer_projection_norm.weight"))
                else torch.randn(8, 128)
            ),
        )
        for nm in all_53_names
    ]
    q_grps, f_grps, emb_ids, norm_ids = split_zipsr_named_params(named, lr=1e-4)
    assert len(q_grps) == 0, f"Unexpected quantized modality params: {[g['param_names'] for g in q_grps]}"
    for g in f_grps:
        if g["zipsr_norm"]:
            assert g["fp32_state"] is True
        elif not g["zipsr_emb"]:
            assert g["fp32_state"] is True
            assert g["cautious_exempt"] is True
        else:
            assert g["cautious_exempt"] is True

    # Zero false positives on canonical LLM parameter names.
    llm_names = [
        "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight", "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.out_proj.weight", "transformer.h.0.attn.c_attn.weight", "transformer.h.0.mlp.c_fc.weight",
        "transformer.h.0.mlp.c_proj.weight",
    ]
    for nm in llm_names:
        assert not is_modality_fp32_param_name(nm), f"False positive modality match: {nm}"

    # AdaLayerNorm* recurse=True + cast_2d_to_bf16 immunity for learnable 2D/3D tokens.
    m = _TinyVLA(dim=128)
    assert is_adaln_module(m.norm1)
    b = build_zipsr_adamw(m, lr=1e-4, cast_2d_to_bf16=True)
    assert m.norm1.linear.weight.dtype == torch.float32
    assert m.vision_tower.register_tokens.dtype == torch.float32
    assert m.vision_tower.storage_tokens.dtype == torch.float32
    assert m.scale_shift_table.dtype == torch.float32
    assert m.mask_tokens.dtype == torch.float32
    assert m.predictor_pos_embed.dtype == torch.float32
    assert m.img_mod_embed.dtype == torch.float32
    assert m.video_mod_embed.dtype == torch.float32
    assert m.vision_tower.proj.weight.dtype == torch.bfloat16
    assert m.language_model.blk.weight.dtype == torch.bfloat16
    norm_grp = b.optimizer._param_index_cache[id(m.norm1.linear.weight)][0]
    assert norm_grp["zipsr_norm"] is True and norm_grp["cautious_exempt"] is True
    assert norm_grp["weight_decay"] == 0.0

def test_v025_flux_block_proj_out_adaln_size_gate_pusht_and_qwen4_tokens() -> None:
    # 1. FLUX single_transformer_blocks.*.proj_out quantized; top-level proj_out stays FP32.
    named_flux = [
        ("single_transformer_blocks.0.proj_out.weight", nn.Parameter(torch.randn(1024, 2048))),
        ("proj_out.weight", nn.Parameter(torch.randn(64, 1024))),
        ("model.proj_out.weight", nn.Parameter(torch.randn(64, 1024))),
        ("norm_out.linear.weight", nn.Parameter(torch.randn(256, 128))),
        ("transformer_blocks.0.norm_out.linear.weight", nn.Parameter(torch.randn(256, 128))),
        ("unet.diffusion_step_encoder.1.weight", nn.Parameter(torch.randn(128, 512))),
        (
            "layers.0.attn_hyper_connection.block_inject_weight.weight",
            nn.Parameter(torch.randn(128, 128)),
        ),
        (
            "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            nn.Parameter(torch.randn(128, 128)),
        ),
        (
            "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            nn.Parameter(torch.randn(128, 128)),
        ),
        ("layers.0.self_attn.indexer.index_qk_proj.weight", nn.Parameter(torch.randn(128, 128))),
    ]
    q_grps, f_grps, _, _ = split_zipsr_named_params(named_flux, lr=1e-4)
    by_nm: dict[str, dict[str, object]] = {}
    for bkt, grps in (("quant", q_grps), ("fp32", f_grps)):
        for g in grps:
            for nm in g["param_names"]:
                by_nm[nm] = {
                    "bucket": bkt,
                    "fp32_state": g["fp32_state"],
                    "cautious_exempt": g["cautious_exempt"],
                }

    assert by_nm["single_transformer_blocks.0.proj_out.weight"]["bucket"] == "quant"
    assert by_nm["single_transformer_blocks.0.proj_out.weight"]["fp32_state"] is False
    assert by_nm["transformer_blocks.0.norm_out.linear.weight"]["bucket"] == "quant"
    assert by_nm["proj_out.weight"]["fp32_state"] is True
    assert by_nm["model.proj_out.weight"]["fp32_state"] is True
    assert by_nm["norm_out.linear.weight"]["fp32_state"] is True
    assert by_nm["unet.diffusion_step_encoder.1.weight"]["fp32_state"] is True
    for q4_nm in (
        "layers.0.attn_hyper_connection.block_inject_weight.weight",
        "layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "layers.0.self_attn.indexer.index_qk_proj.weight",
    ):
        assert by_nm[q4_nm]["cautious_exempt"] is True

    # 2. Repeating-block giant AdaLayerNorm* 2D linear (>= 1M) quantized without cautious_exempt;
    #    its 1D bias and small (< 1M) or top-level AdaLN stay FP32.
    class _FluxStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([nn.Module()])
            self.transformer_blocks[0].norm1 = AdaLayerNormZeroMm(512)  # replaced below
            self.transformer_blocks[0].norm1.linear = nn.Linear(512, 4096)  # 2,097,152 >= 1M
            self.transformer_blocks[0].norm_small = AdaLayerNormZeroMm(128)  # 128*768 = 98,304 < 1M
            self.norm_out = AdaLayerNormZeroMm(512)
            self.norm_out.linear = nn.Linear(512, 4096)  # top-level >= 1M -> stays FP32

    stub = _FluxStub()
    q2, f2, _, _ = split_zipsr_param_groups(stub, lr=2e-5, promote_dtypes=False)
    by2: dict[str, dict[str, object]] = {}
    for bkt, grps in (("quant", q2), ("fp32", f2)):
        for g in grps:
            for nm in g["param_names"]:
                by2[nm] = {
                    "bucket": bkt,
                    "fp32_state": g["fp32_state"],
                    "cautious_exempt": g["cautious_exempt"],
                }

    assert by2["transformer_blocks.0.norm1.linear.weight"]["bucket"] == "quant"
    assert by2["transformer_blocks.0.norm1.linear.weight"]["fp32_state"] is False
    assert by2["transformer_blocks.0.norm1.linear.weight"]["cautious_exempt"] is False
    assert by2["transformer_blocks.0.norm1.linear.bias"]["fp32_state"] is True
    assert by2["transformer_blocks.0.norm_small.linear.weight"]["fp32_state"] is True
    assert by2["norm_out.linear.weight"]["fp32_state"] is True

def test_size_gated_conv_compression() -> None:
    class _ConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_large_1d = nn.Conv1d(128, 256, kernel_size=5, bias=False)  # 163,840 >= 65536
            self.conv_large_3d = nn.Conv3d(64, 64, kernel_size=3, bias=False)  # 110,592 >= 65536
            self.conv_small = nn.Conv1d(16, 32, kernel_size=3, bias=False)  # 1,536 < 65536
            self.conv_dw = nn.Conv2d(256, 256, kernel_size=16, groups=256, bias=False)  # groups>1
            self.patch_embedding = nn.Conv3d(16, 256, kernel_size=(1, 4, 4), bias=False)  # 65,536
            self.final_conv = nn.Conv1d(256, 128, kernel_size=3, bias=False)  # 98,304 always FP32

    net = _ConvNet()
    b = build_zipsr_adamw(net, lr=1e-4, conv_fp32_max_numel=65536, cast_2d_to_bf16=False)
    by_name = {nm: g for g in b.optimizer.param_groups for nm in g["param_names"]}

    for nm in ("conv_large_1d.weight", "conv_large_3d.weight"):
        assert by_name[nm]["fp32_state"] is False
        assert by_name[nm]["cautious_exempt"] is True
        assert by_name[nm]["is_moe_grouped"] is False
    for nm in (
        "conv_small.weight",
        "conv_dw.weight",
        "patch_embedding.weight",
        "final_conv.weight",
    ):
        assert by_name[nm]["fp32_state"] is True
        assert by_name[nm]["is_moe_grouped"] is False

    # Passing conv_fp32_max_numel=None restores strict v0.2.2 all-Conv-FP32 behavior.
    b_none = build_zipsr_adamw(net, lr=1e-4, conv_fp32_max_numel=None, cast_2d_to_bf16=False)
    by_none = {nm: g for g in b_none.optimizer.param_groups for nm in g["param_names"]}
    assert by_none["conv_large_1d.weight"]["fp32_state"] is True
    assert by_none["conv_large_3d.weight"]["fp32_state"] is True

def test_quiet_odd_dim_fallback_modes_and_probe_telemetry(caplog: pytest.LogCaptureFixture) -> None:
    p7 = nn.Parameter(torch.randn(1024, 7))  # 7168 % 128 == 0 -> make odd:
    p_odd1 = nn.Parameter(torch.randn(701, 7))  # 4907 >= 4096, % 128 != 0
    p_odd2 = nn.Parameter(torch.randn(311, 14))  # 4354 >= 4096, % 128 != 0
    del p7

    # Default "summary": zero warnings, 1 debug log, probe counters populated.
    opt = ZipSRAdamW(
        [("act1.weight", p_odd1), ("act2.weight", p_odd2)],
        lr=1e-4,
        warn_non_multiple="summary",
    )
    p_odd1.grad = torch.randn_like(p_odd1)
    p_odd2.grad = torch.randn_like(p_odd2)
    with (
        warnings.catch_warnings(record=True) as rec,
        caplog.at_level(logging.DEBUG, logger="zipsr_adamw"),
    ):
        warnings.simplefilter("always")
        probe = opt.step_with_probe()
    assert not any("not divisible" in str(w.message) for w in rec)
    assert any("odd-dim FP32 fallback: 2 parameter(s)" in r.message for r in caplog.records)
    assert probe["num_odd_dim_fp32_fallback"] == 2
    assert probe["odd_dim_fp32_fallback_bytes"] == (p_odd1.numel() + p_odd2.numel()) * 8

    # "once": exactly one aggregated UserWarning.
    p_a = nn.Parameter(torch.randn(701, 7))
    p_b = nn.Parameter(torch.randn(311, 14))
    opt_once = ZipSRAdamW([p_a, p_b], lr=1e-4, warn_non_multiple="once", warn_untagged_params=False)
    p_a.grad = torch.randn_like(p_a)
    p_b.grad = torch.randn_like(p_b)
    with warnings.catch_warnings(record=True) as rec_once:
        warnings.simplefilter("always")
        opt_once.step()
    odd_ws = [str(w.message) for w in rec_once if "odd-dim FP32 fallback" in str(w.message)]
    assert len(odd_ws) == 1

    # "silent": zero warnings and zero debug logs.
    caplog.clear()
    p_c = nn.Parameter(torch.randn(701, 7))
    opt_sil = ZipSRAdamW([p_c], lr=1e-4, warn_non_multiple="silent", warn_untagged_params=False)
    p_c.grad = torch.randn_like(p_c)
    with (
        warnings.catch_warnings(record=True) as rec_sil,
        caplog.at_level(logging.DEBUG, logger="zipsr_adamw"),
    ):
        warnings.simplefilter("always")
        pr_s = opt_sil.step_with_probe()
    assert not rec_sil
    assert not caplog.records
    assert pr_s["num_odd_dim_fp32_fallback"] == 1

def test_custom_arch_profile_registration_and_from_json(tmp_path: Path) -> None:
    prof_name = "wave2_custom_sensor_net"
    orig_profiles = dict(gp_mod._PROFILE_REGISTRY)
    try:
        # <= 5-line custom profile registration.
        custom = ArchProfile(
            name=prof_name,
            modality_fp32_tokens=("sensor_proj",),
            cautious_exempt_tokens=("sensor_proj",),
        )
        register_arch_profile(custom)
        assert prof_name in list_arch_profiles()
        assert get_arch_profile(prof_name) == custom

        # from_json accepts mapping, JSON string, and file path.
        payload = {
            "name": "wave2_json_profile",
            "modality_fp32_tokens": ["lidar_head"],
            "default_conv_fp32_max_numel": 16384,
        }
        p_map = ArchProfile.from_json(payload)
        p_str = ArchProfile.from_json(json.dumps(payload))
        jpath = tmp_path / "arch.json"
        jpath.write_text(json.dumps(payload), encoding="utf-8")
        p_file = ArchProfile.from_json(jpath)
        assert p_map == p_str == p_file
        assert p_map.default_conv_fp32_max_numel == 16384

        class _SensorNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sensor_proj = nn.Linear(64, 64, bias=False)
                self.backbone = nn.Linear(64, 64, bias=False)

        net = _SensorNet()
        policy = GroupingPolicy(profile=custom)
        q_grps, f_grps, _e, _n = policy.split_model(net, lr=1e-3, weight_decay=0.01)
        q_ids = {id(p) for g in q_grps for p in g["params"]}
        f_ids = {id(p) for g in f_grps for p in g["params"]}
        assert id(net.sensor_proj.weight) in f_ids
        assert id(net.backbone.weight) in q_ids
    finally:
        gp_mod._PROFILE_REGISTRY.clear()
        gp_mod._PROFILE_REGISTRY.update(orig_profiles)
