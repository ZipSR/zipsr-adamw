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
"""Unit tests for Dyn4 SR, dyn_signed codebook, and MXFP8 SWIZZLE_32_4_4 bijection."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn
from zipsr_adamw.quant import (
    DYN4_LEVELS_TUPLE, dyn4_sr_prob_and_quant_l1_nodiv_cpu, dyn4_sr_prob_and_quant_lut_ref, dyn4_sr_prob_and_quant_nodiv,
)
from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw.kernels.backend import (
    DYN_SIGNED_LEVELS_TUPLE, DYN_SIGNED_MIDS_TUPLE, quantize_m_rtn_codes, quantize_m_sr_codes,
)
from typing import Any
from zipsr_adamw.kernels.epilogue_fp8 import (
    launch_zipsr_fp8_epilogue_step, step_fp8_epilogue_cpu_ref, swizzle_mxfp8_scales_32_4_4_ref, unswizzle_mxfp8_scales_32_4_4_ref,
)

def test_dyn4_sr_zero_mismatch_100098_cpu_mirror() -> None:
    """Verify exact 0 / 100,098 parity across nodiv, L1-LUT nodiv, and LUT reference paths."""
    gen = torch.Generator(device="cpu").manual_seed(20261220)
    n_rand = 100_000
    levels = torch.tensor(DYN4_LEVELS_TUPLE, dtype=torch.float32)
    # 98 explicit boundary/tie-break cases: exact breakpoints, +/-1 ULP, 0.0, 1.0, eps-dominated.
    minus_ulp = torch.nextafter(levels, torch.zeros_like(levels))
    plus_ulp = torch.nextafter(levels, torch.ones_like(levels))
    boundary = torch.cat(
        [
            levels,
            minus_ulp,
            plus_ulp,
            levels * 0.5,
            torch.clamp(levels + 1e-7, 0.0, 1.0),
            levels,
            torch.tensor([0.0, 1.0]),
        ]
    )
    assert boundary.numel() == 98
    v_pos = torch.cat([torch.empty(n_rand).uniform_(0.0, 1.0, generator=gen), boundary])
    assert v_pos.numel() == 100_098

    v_scale = torch.ones_like(v_pos)
    # Exercise eps-dominated brackets on the last 16 boundary entries.
    v_scale[-16:] = 1e-12
    v_pos[-16:] = v_pos[-16:] * 1e-12

    u_rand = torch.empty(v_pos.numel()).uniform_(0.0, 1.0, generator=gen)
    inv_sbc2 = 1.0 / math.sqrt(0.05)
    eps = 1e-8

    q_ref, p_ref = dyn4_sr_prob_and_quant_lut_ref(v_pos, v_scale, inv_sbc2, eps, u_rand)
    q_l1, p_l1 = dyn4_sr_prob_and_quant_l1_nodiv_cpu(v_pos, v_scale, inv_sbc2, eps, u_rand)

    # Direct nodiv call with hoisted block scalars
    inv_v_sc = 1.0 / v_scale
    sqrt_v_bc2 = torch.sqrt(v_pos) * inv_sbc2
    inv_den = 1.0 / (sqrt_v_bc2 + eps)
    scale_sqrt_bc2 = torch.sqrt(v_scale) * inv_sbc2
    inv_scale_sqrt_bc2 = 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30)
    q_reg, p_reg = dyn4_sr_prob_and_quant_nodiv(
        v_pos, sqrt_v_bc2, inv_den, inv_v_sc, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand
    )

    assert int((q_ref != q_l1).sum().item()) == 0
    assert int((q_ref != q_reg).sum().item()) == 0
    assert float((p_ref - p_l1).abs().max().item()) == 0.0
    assert float((p_ref - p_reg).abs().max().item()) == 0.0

    # Dedicated eps-dominated test: scale_sqrt_bc2 (~4.47e-6) << eps (1e4) so d_r == d_l in FP32.
    # RT-05: unconditional at_hi ensures exact codebook levels [0..15] (including v_bar == 1.0 -> 15) are preserved.
    v_tiny_scale = torch.full((16,), 1e-12, dtype=torch.float32)
    v_tiny_pos = levels * 1e-12
    u_tiny = torch.rand(16, generator=gen)
    q_eps_dom, p_eps_dom = dyn4_sr_prob_and_quant_lut_ref(v_tiny_pos, v_tiny_scale, inv_sbc2, 1e4, u_tiny)
    assert torch.equal(q_eps_dom, torch.arange(16, dtype=torch.uint8))
    assert float(p_eps_dom[0].item()) == 1.0
    assert float(p_eps_dom[15].item()) == 0.0

def test_m_codebook_validation_and_schema_compat() -> None:
    m = nn.Linear(128, 128, bias=False)
    with pytest.raises(ValueError, match="m_codebook"):
        ZipSRAdamW(m, lr=1e-3, m_codebook="bogus", use_triton=False)

    opt_nf4 = build_zipsr_adamw(m, lr=1e-3, use_triton=False).optimizer
    sd_nf4 = opt_nf4.state_dict()
    # Default NF4 must keep legacy Schema v2 metadata unchanged (zero extra key).
    assert "m_codebook" not in sd_nf4["zipsr_meta"]

    m2 = nn.Linear(128, 128, bias=False)
    opt_ds = build_zipsr_adamw(m2, lr=1e-3, m_codebook="dyn_signed", use_triton=False).optimizer
    assert opt_ds.m_codebook == "dyn_signed"
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    m2(x).float().sum().backward()
    opt_ds.step()
    sd_ds = opt_ds.state_dict()
    assert sd_ds["zipsr_meta"]["m_codebook"] == "dyn_signed"

    # Cross-codebook load_state_dict must fail closed.
    with pytest.raises(ValueError, match="m_codebook"):
        opt_nf4.load_state_dict(sd_ds)
    with pytest.raises(ValueError, match="m_codebook"):
        opt_ds.load_state_dict(sd_nf4)

    # Same-codebook roundtrip succeeds.
    m3 = nn.Linear(128, 128, bias=False)
    opt_ds2 = build_zipsr_adamw(m3, lr=1e-3, m_codebook="dyn_signed", use_triton=False).optimizer
    opt_ds2.load_state_dict(sd_ds)

def test_dynsigned_cpu_quantizers_and_step() -> None:
    mids = torch.tensor(DYN_SIGNED_MIDS_TUPLE, dtype=torch.float32)
    lvls = torch.tensor(DYN_SIGNED_LEVELS_TUPLE, dtype=torch.float32)
    x = torch.linspace(-1.05, 1.05, 1024, dtype=torch.float32)
    ones = torch.ones_like(x)
    c_rtn = quantize_m_rtn_codes(x, ones, "dyn_signed")
    ref_rtn = torch.bucketize(x.clamp(-1.0, 1.0), mids, right=True).to(torch.uint8)
    assert torch.equal(c_rtn, ref_rtn)

    u = torch.rand_like(x)
    c_sr = quantize_m_sr_codes(x, ones, u, "dyn_signed")
    assert int(c_sr.min().item()) >= 0 and int(c_sr.max().item()) <= 15
    assert torch.isfinite(lvls[c_sr.long()]).all()

    # Exact endpoints stay pinned.
    assert (
        int(quantize_m_sr_codes(torch.tensor([-1.0]), torch.tensor([1.0]), torch.tensor([0.99]), "dyn_signed").item())
        == 0
    )
    assert (
        int(quantize_m_sr_codes(torch.tensor([1.0]), torch.tensor([1.0]), torch.tensor([0.0]), "dyn_signed").item())
        == 15
    )

    # RT1-P1-1: dyn_signed + m_nf4_sr=True fails closed cleanly (asymmetric -0.8875 endpoint).
    m_sr_fail = nn.Linear(128, 64, bias=False)
    with pytest.raises(ValueError, match="dyn_signed"):
        build_zipsr_adamw(m_sr_fail, lr=1e-3, m_nf4_sr=True, m_codebook="dyn_signed", use_triton=False)

    m = nn.Linear(128, 64, bias=False)
    opt = build_zipsr_adamw(m, lr=1e-3, m_nf4_sr=False, m_codebook="dyn_signed", use_triton=False).optimizer
    for _ in range(3):
        x_in = torch.randn(4, 128, dtype=torch.bfloat16)
        m(x_in).float().pow(2).mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert torch.isfinite(m.weight).all()

def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b

def _scalar_swizzle_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = int(scales.shape[0]), int(scales.shape[1])
    nrb, ncb = _cdiv(rows, 128), _cdiv(cols, 4)
    out = torch.zeros(nrb * ncb * 512, dtype=torch.uint8)
    for row in range(rows):
        r128 = row % 128
        for col in range(cols):
            flat_idx = (((row // 128) * ncb + (col // 4)) * 32 + (r128 % 32)) * 16 + ((r128 // 32) * 4 + (col % 4))
            out[flat_idx] = scales[row, col]
    return out.view(nrb * 128, ncb * 4)

def _require_fp8() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")

def _init_4bit_state(numel: int, block_size: int = 128) -> dict[str, Any]:
    n_blk = numel // block_size
    return {
        "step": 0,
        "m_q": torch.full((numel // 2,), 0x77, dtype=torch.uint8),
        "m_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
        "v_q": torch.zeros(numel // 2, dtype=torch.uint8),
        "v_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
    }

@pytest.mark.parametrize("shape", [(128, 4), (256, 8), (32, 4), (160, 5), (192, 6)])
def test_swizzle_32_4_4_bijection_and_te_formula_parity(shape: tuple[int, int]) -> None:
    rows, cols = shape
    scales = torch.arange(1, rows * cols + 1, dtype=torch.int64).remainder(255).to(torch.uint8)
    scales = scales.view(rows, cols)
    sw = swizzle_mxfp8_scales_32_4_4_ref(scales)
    sw_scalar = _scalar_swizzle_32_4_4(scales)
    nrb, ncb = _cdiv(rows, 128), _cdiv(cols, 4)
    assert sw.shape == (nrb * 128, ncb * 4)
    assert sw.numel() == nrb * ncb * 512
    assert torch.equal(sw, sw_scalar)
    # Round-trip exactness and strictly zero padding slots.
    rec = unswizzle_mxfp8_scales_32_4_4_ref(sw, rows, cols)
    assert torch.equal(rec, scales)
    assert int(sw.to(torch.int64).sum().item()) == int(scales.to(torch.int64).sum().item())
    assert int((sw != 0).sum().item()) == int((scales != 0).sum().item())

@pytest.mark.parametrize("shape", [(64, 128), (160, 128)])
@pytest.mark.parametrize(
    ("mode", "col_transposed"),
    [
        ("mxfp8_ue8m0_rowwise", True),
        ("mxfp8_ue8m0_dual", True),
        ("mxfp8_ue8m0_dual", False),
    ],
)
def test_step_fp8_epilogue_cpu_ref_swizzle_parity(shape: tuple[int, int], mode: str, col_transposed: bool) -> None:
    _require_fp8()
    rows, cols = shape
    p0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    g = torch.randn_like(p0) * 0.05
    p_lin, p_sw = p0.clone(), p0.clone()
    st_lin = _init_4bit_state(rows * cols)
    st_sw = _init_4bit_state(rows * cols)

    rb, cb = cols // 32, rows // 32
    r_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, rb), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_sw = torch.full((_cdiv(rows, 128) * 128, _cdiv(rb, 4) * 4), 0xEE, dtype=torch.uint8)

    if mode == "mxfp8_ue8m0_dual":
        c_shape = (cols, rows) if col_transposed else (rows, cols)
        c_d_lin = torch.zeros(c_shape, dtype=torch.float8_e4m3fn)
        c_s_lin = torch.zeros((cols, cb) if col_transposed else (cb, cols), dtype=torch.uint8)
        c_d_sw = torch.zeros(c_shape, dtype=torch.float8_e4m3fn)
        c_s_sw_shape = (
            (_cdiv(cols, 128) * 128, _cdiv(cb, 4) * 4) if col_transposed else (_cdiv(cb, 4) * 4, _cdiv(cols, 128) * 128)
        )
        c_s_sw = torch.full(c_s_sw_shape, 0xEE, dtype=torch.uint8)
    else:
        c_d_lin = c_s_lin = c_d_sw = c_s_sw = None

    step_fp8_epilogue_cpu_ref(
        p_lin, g, st_lin, mode=mode, row_data=r_d_lin, row_scale=r_s_lin,
        col_data=c_d_lin, col_scale=c_s_lin, base_seed=17, col_transposed=col_transposed,
        swizzle_32_4_4=False,
    )  # fmt: skip
    step_fp8_epilogue_cpu_ref(
        p_sw, g, st_sw, mode=mode, row_data=r_d_sw, row_scale=r_s_sw,
        col_data=c_d_sw, col_scale=c_s_sw, base_seed=17, col_transposed=col_transposed,
        swizzle_32_4_4=True,
    )  # fmt: skip

    assert torch.equal(p_lin, p_sw)
    assert torch.equal(r_d_lin.view(torch.uint8), r_d_sw.view(torch.uint8))
    assert torch.equal(unswizzle_mxfp8_scales_32_4_4_ref(r_s_sw, rows, rb), r_s_lin)
    assert int((r_s_sw != 0).sum().item()) == int((r_s_lin != 0).sum().item())
    if mode == "mxfp8_ue8m0_dual":
        assert c_d_lin is not None and c_d_sw is not None
        assert c_s_lin is not None and c_s_sw is not None
        exp_c_lin = c_s_lin if col_transposed else c_s_lin.t().contiguous()
        assert torch.equal(c_d_lin.view(torch.uint8), c_d_sw.view(torch.uint8))
        assert torch.equal(unswizzle_mxfp8_scales_32_4_4_ref(c_s_sw, cols, cb), exp_c_lin)
        assert int((c_s_sw != 0).sum().item()) == int((c_s_lin != 0).sum().item())

def test_colwise_nontransposed_swizzle_matches_te_v3_kernel_formula() -> None:
    _require_fp8()
    rows, cols = 64, 128
    p0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    g = torch.randn_like(p0) * 0.05
    p_lin, p_sw = p0.clone(), p0.clone()
    r_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, cols // 32), dtype=torch.uint8)
    c_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_lin = torch.zeros((rows // 32, cols), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_sw = torch.full((128, 4), 0xEE, dtype=torch.uint8)
    c_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_sw = torch.full((4, 128), 0xEE, dtype=torch.uint8)
    assert c_s_sw.numel() == 512

    step_fp8_epilogue_cpu_ref(
        p_lin, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_lin, row_scale=r_s_lin,
        col_data=c_d_lin, col_scale=c_s_lin, base_seed=23, col_transposed=False,
        swizzle_32_4_4=False,
    )  # fmt: skip
    step_fp8_epilogue_cpu_ref(
        p_sw, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_sw, row_scale=r_s_sw,
        col_data=c_d_sw, col_scale=c_s_sw, base_seed=23, col_transposed=False,
        swizzle_32_4_4=True,
    )  # fmt: skip

    # Independent scalar mirror of TE v3 pack_mxfp8_columnwise_scales_for_batched_gemm_kernel.
    num_tiles_x = _cdiv(rows // 32, 4)
    expected = torch.zeros(512, dtype=torch.uint8)
    for feature in range(cols):
        r128 = feature % 128
        for scale_row in range(rows // 32):
            idx = (((feature // 128) * num_tiles_x + (scale_row // 4)) * 32 + (r128 % 32)) * 16 + (
                (r128 // 32) * 4 + (scale_row % 4)
            )
            expected[idx] = c_s_lin[scale_row, feature]
    assert torch.equal(c_s_sw.view(-1), expected)
    assert int((c_s_sw != 0).sum().item()) == int((c_s_lin != 0).sum().item())

def test_colwise_nontransposed_swizzle_multitile_160x256() -> None:
    _require_fp8()
    rows, cols = 160, 256  # rows // 32 = 5 (not divisible by 4) across 2x2 colwise macroblocks
    p0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    g = torch.randn_like(p0) * 0.05
    p_lin, p_sw = p0.clone(), p0.clone()
    r_d_lin = torch.zeros((rows, cols), dtype=torch.uint8).view(torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, cols // 32), dtype=torch.uint8)
    c_d_lin = torch.zeros((rows, cols), dtype=torch.uint8).view(torch.float8_e4m3fn)
    c_s_lin = torch.zeros((rows // 32, cols), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.uint8).view(torch.float8_e4m3fn)
    r_s_sw = torch.full((256, 8), 0xEE, dtype=torch.uint8)
    c_d_sw = torch.zeros((rows, cols), dtype=torch.uint8).view(torch.float8_e4m3fn)
    c_s_sw = torch.full((8, 256), 0xEE, dtype=torch.uint8)
    assert c_s_sw.numel() == 2048

    step_fp8_epilogue_cpu_ref(
        p_lin, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_lin,
        row_scale=r_s_lin, col_data=c_d_lin, col_scale=c_s_lin, base_seed=31,
        col_transposed=False, swizzle_32_4_4=False,
    )  # fmt: skip
    step_fp8_epilogue_cpu_ref(
        p_sw, g, _init_4bit_state(rows * cols), mode="mxfp8_ue8m0_dual", row_data=r_d_sw,
        row_scale=r_s_sw, col_data=c_d_sw, col_scale=c_s_sw, base_seed=31,
        col_transposed=False, swizzle_32_4_4=True,
    )  # fmt: skip

    num_tiles_x = _cdiv(rows // 32, 4)
    expected = torch.zeros(2048, dtype=torch.uint8)
    for feature in range(cols):
        r128 = feature % 128
        for scale_row in range(rows // 32):
            idx = (((feature // 128) * num_tiles_x + (scale_row // 4)) * 32 + (r128 % 32)) * 16 + (
                (r128 // 32) * 4 + (scale_row % 4)
            )
            expected[idx] = c_s_lin[scale_row, feature]
    assert torch.equal(c_s_sw.view(-1), expected)
    assert int((c_s_sw != 0).sum().item()) == int((c_s_lin != 0).sum().item())

def test_swizzle_fail_closed_validations() -> None:
    _require_fp8()
    p = torch.randn(64, 128, dtype=torch.bfloat16)
    g = torch.randn_like(p) * 0.05
    r_d = torch.zeros((64, 128), dtype=torch.float8_e4m3fn)

    with pytest.raises(ValueError, match="numel"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_rowwise", row_data=r_d,
            row_scale=torch.zeros((64, 4), dtype=torch.uint8), swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="uint8"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="mxfp8_ue8m0_rowwise", row_data=r_d,
            row_scale=torch.zeros(512, dtype=torch.int8), swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
    with pytest.raises(ValueError, match="unsupported"):
        launch_zipsr_fp8_epilogue_step(
            p, g, {}, mode="fp8_rowwise", row_data=r_d,
            row_scale=torch.ones(64, dtype=torch.float32), swizzle_32_4_4=True, use_triton=False,
        )  # fmt: skip
