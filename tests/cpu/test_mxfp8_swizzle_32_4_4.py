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
"""Pure CPU tests for MXFP8 SWIZZLE_32_4_4 layout, TE preswizzle binding, and Blackwell profile."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.kernels import backend
from zipsr_adamw.kernels.epilogue_fp8 import (
    launch_zipsr_fp8_epilogue_step,
    step_fp8_epilogue_cpu_ref,
    swizzle_mxfp8_scales_32_4_4_ref,
    unswizzle_mxfp8_scales_32_4_4_ref,
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _scalar_swizzle_32_4_4(scales: torch.Tensor) -> torch.Tensor:
    rows, cols = int(scales.shape[0]), int(scales.shape[1])
    nrb, ncb = _cdiv(rows, 128), _cdiv(cols, 4)
    out = torch.zeros(nrb * ncb * 512, dtype=torch.uint8)
    for row in range(rows):
        r128 = row % 128
        for col in range(cols):
            flat_idx = (((row // 128) * ncb + (col // 4)) * 32 + (r128 % 32)) * 16 + (
                (r128 // 32) * 4 + (col % 4)
            )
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


def _make_swizzled_te_ws(
    rows: int, cols: int, *, col_transposed: bool = False, sentinel: int = 0xAA
) -> SimpleNamespace:
    row_blocks = cols // 32
    col_blocks = rows // 32
    r_nrb, r_ncb = _cdiv(rows, 128), _cdiv(row_blocks, 4)
    c_nrb, c_ncb = _cdiv(cols, 128), _cdiv(col_blocks, 4)
    c_shape = (cols, rows) if col_transposed else (rows, cols)
    c_sc_shape = (c_nrb * 128, c_ncb * 4) if col_transposed else (c_ncb * 4, c_nrb * 128)
    return SimpleNamespace(
        _rowwise_data=torch.zeros((rows, cols), dtype=torch.uint8),
        _rowwise_scale_inv=torch.full((r_nrb * 128, r_ncb * 4), sentinel, dtype=torch.uint8),
        _columnwise_data=torch.zeros(c_shape, dtype=torch.uint8),
        _columnwise_scale_inv=torch.full(c_sc_shape, sentinel, dtype=torch.uint8),
        _with_gemm_swizzled_scales=True,
        _quantizer=SimpleNamespace(with_2d_quantization=False),
    )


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
def test_step_fp8_epilogue_cpu_ref_swizzle_parity(
    shape: tuple[int, int], mode: str, col_transposed: bool
) -> None:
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
            (_cdiv(cols, 128) * 128, _cdiv(cb, 4) * 4)
            if col_transposed
            else (_cdiv(cb, 4) * 4, _cdiv(cols, 128) * 128)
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
    r_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_lin = torch.zeros((rows, cols // 32), dtype=torch.uint8)
    c_d_lin = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    c_s_lin = torch.zeros((rows // 32, cols), dtype=torch.uint8)
    r_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
    r_s_sw = torch.full((256, 8), 0xEE, dtype=torch.uint8)
    c_d_sw = torch.zeros((rows, cols), dtype=torch.float8_e4m3fn)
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


@pytest.mark.parametrize(
    ("cap", "expected_stages"),
    [
        ((8, 0), 2),
        ((10, 0), 1),
        ((12, 0), 1),
    ],
)
def test_resolve_backend_profile_blackwell_num_stages(
    monkeypatch: pytest.MonkeyPatch, cap: tuple[int, int], expected_stages: int
) -> None:
    saved = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: cap)
        backend._BACKEND_PROFILE_CACHE.clear()
        prof = backend.resolve_backend_profile("cuda:0")
        assert prof.family == f"cuda_sm{cap[0]}{cap[1]}"
        assert prof.num_warps == 1
        assert prof.num_stages == expected_stages
        assert prof.blocks_per_program == 8
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved)


