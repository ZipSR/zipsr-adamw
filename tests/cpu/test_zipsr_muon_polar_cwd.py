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
"""CPU regression suite for ZipSR-Muon v0.2.9 (R-P0-1/2, R-P1-1..4, R-P2-1, SG-1 cross-vendor)."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRMuon
from zipsr_adamw.core.primitives import DELTA_MODE_SIGNED_ULP_MOD16
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_ops import split_muon_and_zipsr_param_groups
from zipsr_adamw.integrations.muon_ortho import (
    POLAR_EXPRESS_COEFFS,
    apply_normuon_post_ortho_local,
    batched_polar_express_3d,
    build_ortho_buckets,
    polar_express_2d,
)
from zipsr_adamw.integrations.muon_int8_triton import (
    _muon_bf16_sr_writeback_ref,
    _muon_int8_prepare_ref,
)
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_MONO_TRIT_1ULP, allocate_delta_buffers

_MLX_FIXTURES = Path(__file__).resolve().parents[2].parent / "zipsr-mlx" / "tests" / "fixtures"


def _sha16_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def test_alias_and_core_hook_registration() -> None:
    """Confirm ZipSRMuon alias matches MuonWithZipSRAux and hooks register cleanly."""
    assert ZipSRMuon is MuonWithZipSRAux
    import zipsr_adamw.integrations.muon_int8_triton as mi8

    assert mi8._MUON_PREPARE_REF_FN is _muon_int8_prepare_ref
    assert mi8._MUON_WRITEBACK_REF_FN is _muon_bf16_sr_writeback_ref


def test_cross_vendor_5x_int8_and_20x_bf16_sr_cwd_golden_cpu() -> None:
    """Verify CPU ref matches Stage 3A Metal golden fixtures 0-bit (5/5 + 20/20)."""
    p_i8 = _MLX_FIXTURES / "muon_int8_e8m0_golden.json"
    p_wb = _MLX_FIXTURES / "muon_bf16_sr_cwd_golden.json"
    if not (p_i8.is_file() and p_wb.is_file()):
        pytest.skip("Sibling zipsr-mlx fixtures not present")

    raw_i8 = p_i8.read_bytes()
    assert _sha16_bytes(raw_i8) == "804fcdf7ef44f1e6"
    for name, blk in json.loads(raw_i8.decode("utf-8"))["blocks"].items():
        g_u32 = torch.tensor([int(h, 16) for h in blk["input_u32_hex"]], dtype=torch.int64).to(
            torch.uint32
        )
        g_f32 = g_u32.view(torch.float32).reshape(1, 128)
        mq = torch.zeros((1, 128), dtype=torch.int8)
        ms = torch.full((1, 1), 127, dtype=torch.uint8)
        out = torch.empty((1, 128), dtype=torch.bfloat16)
        _muon_int8_prepare_ref(
            g_f32, mq, ms, out, beta=0.0, nesterov=False, is_first=True, scale_dtype="e8m0"
        )
        assert int(ms[0, 0].item()) == blk["e8m0_u8"], name
        assert _sha16_bytes(mq.numpy().tobytes()) == blk["sha256_16"]["q_int8_rint"], name

    raw_wb = p_wb.read_bytes()
    assert _sha16_bytes(raw_wb) == "f2c17449ba8e6b9a"
    for vec in json.loads(raw_wb.decode("utf-8"))["vectors"]:
        shape = tuple(vec["shape"])
        p_u16 = torch.tensor([int(h, 16) for h in vec["p_bf16_u16_hex"]], dtype=torch.int64).to(
            torch.uint16
        )
        p_bf = p_u16.view(torch.bfloat16).reshape(shape).clone()
        if vec["o_is_bf16_u16"]:
            o_t = (
                torch.tensor([int(h, 16) for h in vec["o_hex"]], dtype=torch.int64)
                .to(torch.uint16)
                .view(torch.bfloat16)
                .reshape(shape)
            )
        else:
            o_t = (
                torch.tensor([int(h, 16) for h in vec["o_hex"]], dtype=torch.int64)
                .to(torch.uint32)
                .view(torch.float32)
                .reshape(shape)
            )
        _muon_bf16_sr_writeback_ref(
            p_bf,
            o_t,
            lr=1.0,
            eff_lr=vec["eff_lr"],
            weight_decay=0.0,
            base_seed=int(vec["seed_hex"], 16),
            step_counter=vec["step"],
            philox_rounds=vec["n_rounds"],
            use_cwd=vec["use_cwd"],
            decay_override=vec["decay"],
        )
        got = hashlib.sha256(p_bf.view(torch.uint16).reshape(-1).numpy().tobytes()).hexdigest()
        assert got == vec["expected_sha256"], f"{vec['id']}: CPU ref mismatch"


def test_r_p1_1_and_r_p1_2_routing_safety() -> None:
    """Verify aux safety tags preserved, tied aliases aggregated, and hard exclusions un-clearable."""

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(64, 32)  # anonymous Embedding name
            self.lm_head = nn.Linear(32, 64, bias=False)
            self.lm_head.weight = self.tok.weight  # tied to tok!
            self.output = nn.Linear(32, 64, bias=False)  # top-level output.weight
            self.router = nn.Linear(32, 8, bias=False)
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.mlp = nn.ModuleDict(
                {
                    "gate_proj": nn.Linear(32, 64, bias=False),  # dense SwiGLU -> Muon!
                    "gate": nn.Linear(32, 8, bias=False),  # MoE router -> aux!
                }
            )
            self.ln = nn.LayerNorm(32)
            self.conv = nn.Conv2d(4, 4, 3)

    m = _ToyModel()
    m_groups, aux_groups, emb_ids, norm_ids = split_muon_and_zipsr_param_groups(
        m,
        promote_embeddings=True,
        promote_norms=True,
        promote_dtypes=False,
        exempt_patterns=(),  # MUST NOT clear hard exclusions!
    )
    muon_ids = {id(p) for g in m_groups for p in g["params"]}
    assert id(m.q_proj.weight) in muon_ids
    assert id(m.mlp["gate_proj"].weight) in muon_ids
    for excl in (
        m.tok.weight,
        m.lm_head.weight,
        m.output.weight,
        m.router.weight,
        m.mlp["gate"].weight,
        m.ln.weight,
        m.conv.weight,
    ):
        assert id(excl) not in muon_ids, f"Should be excluded from Muon: {excl.shape}"
    assert id(m.tok.weight) in emb_ids
    assert id(m.router.weight) in norm_ids
    # R-P1-1: aux groups must preserve emb/router safety tags even with promote_dtypes=False.
    aux_router = [g for g in aux_groups if any(id(p) == id(m.router.weight) for p in g["params"])]
    assert aux_router and aux_router[0].get("fp32_state") is True
    assert float(aux_router[0].get("weight_decay", 1.0)) == 0.0
    aux_emb = [g for g in aux_groups if any(id(p) == id(m.tok.weight) for p in g["params"])]
    assert aux_emb and aux_emb[0].get("is_embedding") is True


def test_add_param_group_guards_and_delta_zdr2_default() -> None:
    """Enforce ndim==2 on is_muon=True, warn on ambiguous None, default ZDR2, reject odd ZDR1."""
    m = nn.Sequential(nn.Linear(16, 16, bias=False))
    opt = ZipSRMuon(m, muon_momentum_mode="int8_block128", muon_weight_mode="bf16_sr")
    with pytest.raises(ValueError, match="2D"):
        opt.add_param_group({"params": [nn.Parameter(torch.randn(16))], "is_muon": True})
    with pytest.raises(ValueError, match="2D"):
        opt.add_param_group({"params": [nn.Parameter(torch.randn(2, 4, 8))], "is_muon": True})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.add_param_group({"params": [nn.Parameter(torch.randn(8, 8))]})
    assert any(issubclass(w.category, UserWarning) for w in caught)

    odd_p = nn.Parameter(torch.randn(3, 5, dtype=torch.bfloat16))
    bufs = allocate_delta_buffers(128, torch.device("cpu"), delta_mode=DELTA_MODE_SIGNED_ULP_MOD16)
    opt.attach_delta_buffers({odd_p: bufs})
    assert opt._delta_attachments[id(odd_p)][1] == DELTA_MODE_SIGNED_ULP_MOD16
    bufs_zdr1 = allocate_delta_buffers(
        128, torch.device("cpu"), delta_mode=DELTA_MODE_MONO_TRIT_1ULP
    )
    with pytest.raises(ValueError, match="ZDR1"):
        opt.attach_delta_buffers({odd_p: bufs_zdr1}, delta_mode=DELTA_MODE_MONO_TRIT_1ULP)


def test_polar_express_normuon_bucketing_and_ckpt_backcompat() -> None:
    """Verify two PE enums, FP16 rejection, 3D bmm, bucketing, NorMuon, and v0.2.8.8 ckpt load."""
    assert (
        POLAR_EXPRESS_COEFFS["nanochat_prebaked_1p02"]
        != (POLAR_EXPRESS_COEFFS["paper_v5_1p01_unbuffered_last"])
    )
    with pytest.raises(ValueError, match="float16"):
        polar_express_2d(torch.randn(8, 8, dtype=torch.float16))
    with pytest.raises(ValueError, match="float16"):
        polar_express_2d(torch.randn(8, 8, dtype=torch.bfloat16), work_dtype="float16")

    mats = torch.randn(3, 32, 64, dtype=torch.bfloat16)
    o_b = batched_polar_express_3d(mats, variant="nanochat_prebaked_1p02")
    o_u = batched_polar_express_3d(mats, variant="paper_v5_1p01_unbuffered_last")
    o_0 = polar_express_2d(mats[0], variant="nanochat_prebaked_1p02")
    assert torch.allclose(o_b[0].float(), o_0.float(), atol=1e-2, rtol=1e-2)
    assert not torch.equal(o_b, o_u)

    # Bucketing caps batch by max_bucket_bytes and max_batch <= 16.
    ps = [torch.randn(64, 64) for _ in range(20)]
    chunks = build_ortho_buckets(
        [(p, p) for p in ps],
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        steps=5,
        work_dtype=torch.bfloat16,
        max_bucket_bytes=128 * 1024 * 1024,
        max_batch=32,
    )
    assert len(chunks) == 2 and len(chunks[0]) == 16 and len(chunks[1]) == 4

    # NorMuon preserves Frobenius norm.
    o_in = torch.randn(16, 32, dtype=torch.float32)
    o_nm, v_nm = apply_normuon_post_ortho_local(o_in, None, beta2=0.95)
    assert v_nm.shape == (16, 1)
    assert torch.allclose(o_nm.norm(), o_in.norm(), rtol=1e-5, atol=1e-5)

    # v0.2.8.8 checkpoint missing ortho_method / use_normuon / cwd_2d_only must load cleanly.
    m = nn.Sequential(nn.Linear(32, 32, bias=False))
    m[0].weight.data = m[0].weight.data.to(torch.bfloat16)
    opt_old = ZipSRMuon(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
        ortho_method="ns5",
        use_normuon=False,
        cwd_2d_only=False,
    )
    m[0].weight.grad = torch.randn_like(m[0].weight)
    opt_old.step()
    sd_legacy = opt_old.state_dict()
    for k in ("ortho_method", "polar_express_variant", "use_normuon", "cwd_2d_only"):
        sd_legacy["zipsr_muon_meta"].pop(k, None)
    opt_new = ZipSRMuon(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
    )
    opt_new.load_state_dict(sd_legacy, strict_meta=True)

    # normuon_v survives fp32 -> int8 conversion branch!
    opt_nm_f = ZipSRMuon(
        m,
        muon_momentum_mode="fp32",
        muon_weight_mode="bf16_sr",
        ortho_method="polar_express",
        use_normuon=True,
        cwd_2d_only=True,
    )
    m[0].weight.grad = torch.randn_like(m[0].weight)
    opt_nm_f.step()
    sd_nm = opt_nm_f.state_dict()
    opt_nm_i8 = ZipSRMuon(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
        ortho_method="polar_express",
        use_normuon=True,
        cwd_2d_only=True,
    )
    opt_nm_i8.load_state_dict(sd_nm, strict_meta=False)
    st_converted = opt_nm_i8.muon_state[m[0].weight]
    assert "m_q" in st_converted and "m_scale" in st_converted and "normuon_v" in st_converted


def test_smooth_knee_8bit_6bit_and_4bit_hold() -> None:
    """Verify smooth_knee 8-bit/6-bit enums are finite, reject FP16, and 4-bit raises ValueError."""
    assert set(POLAR_EXPRESS_COEFFS) == {
        "nanochat_prebaked_1p02",
        "paper_v5_1p01_unbuffered_last",
        "smooth_knee_8bit_1p02",
        "smooth_knee_6bit_1p02",
    }
    assert "smooth_knee_4bit_1p02" not in POLAR_EXPRESS_COEFFS

    torch.manual_seed(0)
    mats_bf16 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    mats_tall = torch.randn(64, 32, dtype=torch.float32)
    ref_nc = batched_polar_express_3d(mats_bf16, variant="nanochat_prebaked_1p02")

    for var in ("smooth_knee_8bit_1p02", "smooth_knee_6bit_1p02"):
        assert len(POLAR_EXPRESS_COEFFS[var]) == 5
        o3 = batched_polar_express_3d(mats_bf16, variant=var, work_dtype=torch.bfloat16)
        o2 = polar_express_2d(mats_bf16[0], variant=var, work_dtype=torch.bfloat16)
        ot = polar_express_2d(mats_tall, variant=var, work_dtype=torch.float32)
        assert torch.isfinite(o3).all() and torch.isfinite(ot).all()
        assert torch.allclose(o3[0].float(), o2.float(), atol=1e-2, rtol=1e-2)
        assert not torch.equal(o3, ref_nc)
        with pytest.raises(ValueError, match="float16"):
            polar_express_2d(torch.randn(8, 8, dtype=torch.float16), variant=var)
        with pytest.raises(ValueError, match="float16"):
            polar_express_2d(
                torch.randn(8, 8, dtype=torch.bfloat16), variant=var, work_dtype="float16"
            )

    with pytest.raises(ValueError, match="smooth_knee_4bit_1p02"):
        polar_express_2d(mats_tall, variant="smooth_knee_4bit_1p02")
    m = nn.Sequential(nn.Linear(32, 32, bias=False))
    with pytest.raises(ValueError, match="smooth_knee_4bit_1p02"):
        ZipSRMuon(
            m,
            ortho_method="polar_express",
            polar_express_variant="smooth_knee_4bit_1p02",  # type: ignore[arg-type]
        )
