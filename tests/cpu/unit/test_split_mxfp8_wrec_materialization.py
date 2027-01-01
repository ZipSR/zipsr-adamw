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
"""Pure-CPU tests for zero-byte Split-MXFP8 w_rec forward materialization and writeback switch."""

from __future__ import annotations

import pytest
import torch

from zipsr_adamw.integrations.split_mxfp8 import (
    MXFP8_E8M0_NAN,
    SUPPORTED_FORWARD_MATERIALIZE_MODES,
    SplitMXFP8Tensor,
    apply_split_mxfp8_writeback,
    dequantize_split_mxfp8,
    materialize_split_mxfp8_forward_weight,
    quantize_split_mxfp8,
)
from zipsr_adamw.integrations.split_mxfp8_s2 import (
    SplitMXFP8S2Tensor,
    apply_split_mxfp8_s2_writeback,
    dequantize_split_mxfp8_s2_wrap4,
    materialize_split_mxfp8_s2_forward_weight,
    quantize_split_mxfp8_s2_wrap4,
)

SEED = 42


@pytest.mark.parametrize("shape", [(64, 64), (50, 37)])
@pytest.mark.parametrize("s4_scale", [14.0, 16.0])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_materialize_wrec_matches_dequantize_and_differs_from_e4m3(
    shape: tuple[int, int],
    s4_scale: float,
    dtype: torch.dtype,
) -> None:
    """mode='w_rec' is 0-bit identical to dequantize_split_mxfp8 and strictly refines mode='e4m3'."""
    assert SUPPORTED_FORWARD_MATERIALIZE_MODES == ("w_rec", "e4m3")
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    w_src = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25
    smx = quantize_split_mxfp8(w_src, base_seed=SEED, step_counter=3, s4_scale=s4_scale)
    assert smx.fp8_weight_shadow_bytes() == 0

    w_rec = materialize_split_mxfp8_forward_weight(smx, mode="w_rec", dtype=dtype)
    w_e4 = materialize_split_mxfp8_forward_weight(smx, mode="e4m3", dtype=dtype)
    ref = dequantize_split_mxfp8(smx, dtype=dtype)

    view_dt = torch.int16 if dtype == torch.bfloat16 else torch.int32
    assert w_rec.shape == shape and w_rec.dtype == dtype
    assert w_e4.shape == shape and w_e4.dtype == dtype
    assert torch.equal(w_rec.view(view_dt), ref.view(view_dt))
    assert not torch.equal(w_rec.view(view_dt), w_e4.view(view_dt))

    mse_rec = float((w_rec.to(torch.float32) - w_src).square().mean().item())
    mse_e4 = float((w_e4.to(torch.float32) - w_src).square().mean().item())
    assert mse_rec < mse_e4 * 0.25
    assert smx.fp8_weight_shadow_bytes() == 0


def test_materialize_inplace_out_preserves_data_ptr_for_s4_and_s2() -> None:
    """In-place out= materialization keeps identical data_ptr() and adds 0 persistent bytes."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
    w_src = torch.randn((64, 96), generator=gen, dtype=torch.float32) * 0.2
    smx = quantize_split_mxfp8(w_src, base_seed=SEED, step_counter=1)
    bpp_before = smx.bytes_per_param()

    out_buf = torch.empty((64, 96), dtype=torch.bfloat16)
    orig_ptr = out_buf.data_ptr()

    ret_e4 = materialize_split_mxfp8_forward_weight(smx, mode="e4m3", dtype=torch.bfloat16, out=out_buf)
    assert ret_e4 is out_buf
    assert ret_e4.data_ptr() == orig_ptr
    fresh_e4 = materialize_split_mxfp8_forward_weight(smx, mode="e4m3", dtype=torch.bfloat16)
    assert torch.equal(out_buf.view(torch.int16), fresh_e4.view(torch.int16))

    ret_wr = materialize_split_mxfp8_forward_weight(smx, mode="w_rec", dtype=torch.bfloat16, out=out_buf)
    assert ret_wr is out_buf
    assert ret_wr.data_ptr() == orig_ptr
    ref_wr = dequantize_split_mxfp8(smx, dtype=torch.bfloat16)
    assert torch.equal(out_buf.view(torch.int16), ref_wr.view(torch.int16))
    assert not torch.equal(out_buf.view(torch.int16), fresh_e4.view(torch.int16))
    assert smx.bytes_per_param() == pytest.approx(bpp_before, abs=0.0)
    assert smx.fp8_weight_shadow_bytes() == 0

    # Same zero-byte in-place contract for 10-bit s2_wrap4 storage.
    s2 = quantize_split_mxfp8_s2_wrap4(w_src, base_seed=SEED, step_counter=1)
    assert s2.fp8_weight_shadow_bytes() == 0
    s2_buf = torch.empty((64, 96), dtype=torch.bfloat16)
    s2_ptr = s2_buf.data_ptr()
    ret_s2_e4 = materialize_split_mxfp8_s2_forward_weight(s2, mode="e4m3", dtype=torch.bfloat16, out=s2_buf)
    assert ret_s2_e4 is s2_buf and ret_s2_e4.data_ptr() == s2_ptr
    snap_s2_e4 = s2_buf.clone()
    ret_s2_wr = materialize_split_mxfp8_s2_forward_weight(s2, mode="w_rec", dtype=torch.bfloat16, out=s2_buf)
    assert ret_s2_wr is s2_buf and ret_s2_wr.data_ptr() == s2_ptr
    ref_s2_wr = dequantize_split_mxfp8_s2_wrap4(s2, dtype=torch.bfloat16)
    assert torch.equal(s2_buf.view(torch.int16), ref_s2_wr.view(torch.int16))
    assert not torch.equal(s2_buf.view(torch.int16), snap_s2_e4.view(torch.int16))


def test_materialize_fail_closed_validation() -> None:
    """Reject 0xFF UE8M0, 0x7F/0xFF E4M3 NaN, invalid mode, and mismatched out shape/dtype/device."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 2)
    w_src = torch.randn((32, 64), generator=gen, dtype=torch.float32) * 0.2
    smx = quantize_split_mxfp8(w_src, base_seed=SEED, step_counter=0)
    s2 = quantize_split_mxfp8_s2_wrap4(w_src, base_seed=SEED, step_counter=0)

    # Reserved UE8M0 0xFF NaN rejected on both modes.
    bad_ue = smx.shared_ue8m0.clone()
    bad_ue[0, 0] = MXFP8_E8M0_NAN
    smx_bad_ue = SplitMXFP8Tensor(
        smx.e4m3_data, bad_ue, smx.s4_residual, smx.orig_shape, smx.padded_shape, smx.tile_dim, smx.s4_scale
    )
    for mode in ("w_rec", "e4m3"):
        with pytest.raises(ValueError, match="0xFF"):
            materialize_split_mxfp8_forward_weight(smx_bad_ue, mode=mode)

    # Reserved E4M3 0x7F and 0xFF NaN bytes rejected on both modes.
    for nan_byte in (0x7F, 0xFF):
        bad_e4_u8 = smx.e4m3_data.view(torch.uint8).clone()
        bad_e4_u8[0, 0] = nan_byte
        smx_bad_e4 = SplitMXFP8Tensor(
            bad_e4_u8.view(torch.float8_e4m3fn),
            smx.shared_ue8m0,
            smx.s4_residual,
            smx.orig_shape,
            smx.padded_shape,
            smx.tile_dim,
            smx.s4_scale,
        )
        for mode in ("w_rec", "e4m3"):
            with pytest.raises(ValueError, match="E4M3 NaN"):
                materialize_split_mxfp8_forward_weight(smx_bad_e4, mode=mode)

    # Invalid mode rejected on both s4 and s2.
    with pytest.raises(ValueError, match="Unsupported forward materialization mode"):
        materialize_split_mxfp8_forward_weight(smx, mode="bf16")
    with pytest.raises(ValueError, match="Unsupported forward materialization mode"):
        materialize_split_mxfp8_s2_forward_weight(s2, mode="fp8")

    # Bad out shape, dtype, and device rejected fail-closed.
    with pytest.raises(ValueError, match="out tensor shape"):
        materialize_split_mxfp8_forward_weight(smx, out=torch.empty((32, 32), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out tensor dtype"):
        materialize_split_mxfp8_forward_weight(
            smx, dtype=torch.bfloat16, out=torch.empty((32, 64), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="out tensor device"):
        materialize_split_mxfp8_forward_weight(
            smx, dtype=torch.bfloat16, out=torch.empty((32, 64), dtype=torch.bfloat16, device="meta")
        )

    # S2 bad E8M0 also fails closed in e4m3 mode.
    bad_s2_ue = s2.shared_ue8m0.clone()
    bad_s2_ue[0, 0] = MXFP8_E8M0_NAN
    s2_bad_ue = SplitMXFP8S2Tensor(s2.e4m3_data, bad_s2_ue, s2.s2_residual, s2.orig_shape, s2.padded_shape)
    with pytest.raises(ValueError, match="0xFF"):
        materialize_split_mxfp8_s2_forward_weight(s2_bad_ue, mode="e4m3")


def test_writeback_use_wrec_wfwd_switch_matches_materialization() -> None:
    """use_wrec_wfwd=True/False in-place writeback matches mode='w_rec'/'e4m3' for s4 and s2."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 3)
    w0 = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.25
    dw = torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.002

    # Split-MXFP8 s4_14 writeback path.
    smx0 = quantize_split_mxfp8(w0, base_seed=SEED, step_counter=0)
    smx_plain = apply_split_mxfp8_writeback(
        smx0, dw, sigma=0.002, softlim_mode="knee_c1", base_seed=SEED, step_counter=1
    )
    buf_e4 = torch.empty((64, 64), dtype=torch.bfloat16)
    buf_wr = torch.empty((64, 64), dtype=torch.bfloat16)
    ptr_e4, ptr_wr = buf_e4.data_ptr(), buf_wr.data_ptr()

    smx_e4 = apply_split_mxfp8_writeback(
        smx0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=buf_e4,
        use_wrec_wfwd=False,
    )
    smx_wr = apply_split_mxfp8_writeback(
        smx0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=buf_wr,
        use_wrec_wfwd=True,
    )
    assert buf_e4.data_ptr() == ptr_e4 and buf_wr.data_ptr() == ptr_wr
    assert torch.equal(smx_e4.e4m3_data.view(torch.uint8), smx_plain.e4m3_data.view(torch.uint8))
    assert torch.equal(smx_wr.e4m3_data.view(torch.uint8), smx_plain.e4m3_data.view(torch.uint8))
    assert torch.equal(smx_wr.s4_residual, smx_plain.s4_residual)
    assert smx_wr.bytes_per_param() == pytest.approx(smx0.bytes_per_param(), abs=0.0)

    ref_e4 = materialize_split_mxfp8_forward_weight(smx_plain, mode="e4m3", dtype=torch.bfloat16)
    ref_wr = materialize_split_mxfp8_forward_weight(smx_plain, mode="w_rec", dtype=torch.bfloat16)
    assert torch.equal(buf_e4.view(torch.int16), ref_e4.view(torch.int16))
    assert torch.equal(buf_wr.view(torch.int16), ref_wr.view(torch.int16))
    assert not torch.equal(buf_wr.view(torch.int16), buf_e4.view(torch.int16))

    # Split-MXFP8 s2_wrap4 writeback path.
    s2_0 = quantize_split_mxfp8_s2_wrap4(w0, base_seed=SEED, step_counter=0)
    s2_plain = apply_split_mxfp8_s2_writeback(
        s2_0, dw, sigma=0.002, softlim_mode="knee_c1", base_seed=SEED, step_counter=1
    )
    s2_buf_e4 = torch.empty((64, 64), dtype=torch.bfloat16)
    s2_buf_wr = torch.empty((64, 64), dtype=torch.bfloat16)
    s2_ptr_e4, s2_ptr_wr = s2_buf_e4.data_ptr(), s2_buf_wr.data_ptr()

    s2_e4 = apply_split_mxfp8_s2_writeback(
        s2_0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=s2_buf_e4,
        use_wrec_wfwd=False,
    )
    s2_wr = apply_split_mxfp8_s2_writeback(
        s2_0,
        dw,
        sigma=0.002,
        softlim_mode="knee_c1",
        base_seed=SEED,
        step_counter=1,
        w_fwd_out=s2_buf_wr,
        use_wrec_wfwd=True,
    )
    assert s2_buf_e4.data_ptr() == s2_ptr_e4 and s2_buf_wr.data_ptr() == s2_ptr_wr
    assert torch.equal(s2_e4.s2_residual, s2_plain.s2_residual)
    assert torch.equal(s2_wr.s2_residual, s2_plain.s2_residual)
    assert s2_wr.bytes_per_param() == pytest.approx(s2_0.bytes_per_param(), abs=0.0)

    ref_s2_e4 = materialize_split_mxfp8_s2_forward_weight(s2_plain, mode="e4m3", dtype=torch.bfloat16)
    ref_s2_wr = materialize_split_mxfp8_s2_forward_weight(s2_plain, mode="w_rec", dtype=torch.bfloat16)
    assert torch.equal(s2_buf_e4.view(torch.int16), ref_s2_e4.view(torch.int16))
    assert torch.equal(s2_buf_wr.view(torch.int16), ref_s2_wr.view(torch.int16))
    assert not torch.equal(s2_buf_wr.view(torch.int16), s2_buf_e4.view(torch.int16))
