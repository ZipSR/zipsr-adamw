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
"""Unit tests for DirtyQuant-RL dirty-block requantization (T1..T12) and UE8M0 packing."""

from __future__ import annotations

from tests.conftest import REPO_ROOT

import ast
import json
import os
import subprocess
import sys
import pytest
import torch
import torch.nn as nn
from zipsr_adamw.kernels.epilogue_fp8 import swizzle_mxfp8_scales_32_4_4_ref
from zipsr_adamw.sync.dirty_requant import (
    AnchorFullSyncRequired, LayerRequantSpec, NVFP4HysteresisState, dirty_requant_mxfp8_inplace_, dirty_requant_nvfp4_inplace_,
    init_nvfp4_hysteresis_state, make_sglang_dirty_requant_custom_loader, pack_4xe8m0_to_u32_mn_major, patch_deepgemm_ue8m0_bytes_,
    quantize_mxfp8_block32_ref, quantize_mxfp8_full_ref, quantize_nvfp4_full_ref, run_layout_index_probe, swizzle_128x4_5d_tensor,
    swizzle_128x4_flat_index, unswizzle_128x4_flat_index,
)
from zipsr_adamw.sync.dirty_requant_triton import triton_dirty_requant_available
from zipsr_adamw.sync.ring import SliceGuardTable

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

def _sglang_swizzle_blockscale_ref(scale_2d: torch.Tensor) -> torch.Tensor:
    m, k_s = int(scale_2d.shape[0]), int(scale_2d.shape[1])
    nrb, ncb = (m + 127) // 128, (k_s + 3) // 4
    pad = torch.zeros((nrb * 128, ncb * 4), dtype=scale_2d.dtype)
    pad[:m, :k_s].copy_(scale_2d)
    return pad.view(nrb, 4, 32, ncb, 4).permute(0, 3, 2, 1, 4).contiguous().view(nrb * 128, ncb * 4)

def _dequant_nvfp4_ref(q_u8: torch.Tensor, scale_row_major_fp8: torch.Tensor, weight_scale_2: float) -> torch.Tensor:
    lo = _E2M1_TABLE[(q_u8 & 0x0F).to(torch.int64)]
    hi = _E2M1_TABLE[((q_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack([lo, hi], dim=-1).reshape(q_u8.shape[0], q_u8.shape[1] * 2)
    s_f32 = scale_row_major_fp8.to(torch.float32) * float(weight_scale_2)
    return vals.view(q_u8.shape[0], -1, 16) * s_f32.unsqueeze(-1)

def test_5d_swizzle_bijection_and_padding() -> None:
    """T1: closed-form forward/inverse bijection, reference parity, and zero padding slots."""
    for shp in ((128, 4), (130, 5), (255, 7), (256, 8), (4, 130, 5)):
        src_u8 = torch.randint(1, 255, shp, dtype=torch.uint8)
        swz_proto = swizzle_128x4_5d_tensor(src_u8)
        if len(shp) == 2:
            b, m, k_s = 1, shp[0], shp[1]
            assert torch.equal(swz_proto, swizzle_mxfp8_scales_32_4_4_ref(src_u8))
            assert torch.equal(swz_proto, _sglang_swizzle_blockscale_ref(src_u8))
            src_3 = src_u8.unsqueeze(0)
        else:
            b, m, k_s = shp
            for bi in range(b):
                assert torch.equal(swz_proto[bi], swizzle_mxfp8_scales_32_4_4_ref(src_u8[bi]))
            src_3 = src_u8
        flat = swz_proto.reshape(-1)
        valid_phys: set[int] = set()
        for bi in range(b):
            for ri in range(m):
                for ki in range(k_s):
                    phys = swizzle_128x4_flat_index(ri, ki, m, k_s, b=bi)
                    assert unswizzle_128x4_flat_index(phys, m, k_s) == (bi, ri, ki)
                    assert int(flat[phys].item()) == int(src_3[bi, ri, ki].item())
                    valid_phys.add(phys)
        for phys in range(int(flat.numel())):
            if phys not in valid_phys:
                assert int(flat[phys].item()) == 0

def test_deepgemm_4xe8m0_u32_pack_and_single_byte_patch() -> None:
    """T2: vllm#75835 MN-major uint32 packing + single-byte patch without sibling corruption."""
    gen = torch.Generator().manual_seed(11)
    scale_u8 = torch.randint(0, 255, (130, 11), generator=gen, dtype=torch.uint8)
    packed = pack_4xe8m0_to_u32_mn_major(scale_u8)
    assert packed.dtype == torch.int32 and packed.stride(-2) == 1 and packed.stride(-1) == 132
    for r in range(130):
        for kq in range(3):
            b0 = int(scale_u8[r, 4 * kq].item())
            b1 = int(scale_u8[r, 4 * kq + 1].item()) if 4 * kq + 1 < 11 else 0
            b2 = int(scale_u8[r, 4 * kq + 2].item()) if 4 * kq + 2 < 11 else 0
            b3 = int(scale_u8[r, 4 * kq + 3].item()) if 4 * kq + 3 < 11 else 0
            assert (int(packed[r, kq].item()) & 0xFFFFFFFF) == (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    ptr_before = int(packed.data_ptr())
    for sub_k in range(4):
        k_idx, r_idx = 4 + sub_k, 17 + sub_k
        new_val = (int(scale_u8[r_idx, k_idx].item()) + 37) % 255
        before_word = int(packed[r_idx, 1].item()) & 0xFFFFFFFF
        written = patch_deepgemm_ue8m0_bytes_(
            packed,
            torch.tensor([0], dtype=torch.int64),
            torch.tensor([r_idx], dtype=torch.int64),
            torch.tensor([k_idx], dtype=torch.int64),
            torch.tensor([new_val], dtype=torch.uint8),
        )
        assert written == 1 and int(packed.data_ptr()) == ptr_before
        after_word = int(packed[r_idx, 1].item()) & 0xFFFFFFFF
        assert after_word == ((before_word & ~(0xFF << (8 * sub_k))) | (new_val << (8 * sub_k)))

def test_mxfp8_dirty_cross_block_0ulp_parity() -> None:
    """T3: cross-boundary flips, non-amax flip, 0.76% sparse flips -> 0-ULP parity & data_ptr."""
    gen = torch.Generator().manual_seed(2026)
    m, k = 128, 1024
    w_old = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    q_ref0, s_ref0 = quantize_mxfp8_full_ref(w_old)
    q_swz, s_swz, s_canon = q_ref0.clone(), swizzle_128x4_5d_tensor(s_ref0), s_ref0.clone()
    q_dg, s_dg = q_ref0.clone(), pack_4xe8m0_to_u32_mn_major(s_ref0)
    ptrs = (
        q_swz.data_ptr(),
        s_swz.data_ptr(),
        s_canon.data_ptr(),
        q_dg.data_ptr(),
        s_dg.data_ptr(),
    )

    w_new = w_old.clone()
    flat_w = w_new.view(-1)
    n_elems = int(flat_w.numel())
    forced = [31, 32, k + 3]
    flat_w[31] = torch.tensor(3.25, dtype=torch.bfloat16)
    flat_w[32] = torch.tensor(-4.5, dtype=torch.bfloat16)
    max_pos = int(flat_w[k : k + 32].to(torch.float32).abs().argmax().item())
    tweak_pos = 0 if max_pos != 0 else 1
    flat_w[k + tweak_pos] = torch.tensor(0.001, dtype=torch.bfloat16)
    forced.append(k + tweak_pos)
    n_rand = int(round(0.0076 * n_elems))
    rand_idx = torch.randperm(n_elems, generator=gen)[:n_rand]
    flat_w[rand_idx] = (torch.randn((n_rand,), generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16)
    changed_idx = torch.unique(torch.cat([torch.tensor(forced, dtype=torch.int64), rand_idx]))

    tel_swz = dirty_requant_mxfp8_inplace_(
        w_new,
        changed_idx,
        q_swz,
        s_swz,
        layout_kind="flashinfer_128x4_5d",
        canonical_scale_u8=s_canon,
    )
    tel_dg = dirty_requant_mxfp8_inplace_(w_new, changed_idx, q_dg, s_dg, layout_kind="deepgemm_mn_major_u32")
    q_full_new, s_full_new = quantize_mxfp8_full_ref(w_new)
    assert torch.equal(q_swz.view(torch.uint8), q_full_new.view(torch.uint8))
    assert torch.equal(s_canon, s_full_new)
    assert torch.equal(s_swz, swizzle_128x4_5d_tensor(s_full_new))
    assert torch.equal(q_dg.view(torch.uint8), q_full_new.view(torch.uint8))
    assert torch.equal(s_dg, pack_4xe8m0_to_u32_mn_major(s_full_new))
    assert (
        q_swz.data_ptr(),
        s_swz.data_ptr(),
        s_canon.data_ptr(),
        q_dg.data_ptr(),
        s_dg.data_ptr(),
    ) == ptrs
    assert tel_swz.n_scale_unchanged_blocks > 0
    assert tel_dg.n_dirty_blocks == tel_swz.n_dirty_blocks
    assert 0.7568 <= tel_swz.clean_skip_ratio <= 0.9924

def test_mxfp8_zero_blocks_and_e8m0_saturation_underflow() -> None:
    """T4: all-zero block, subnormal (<2^-127 FTZ edge), and huge saturation."""
    blocks = torch.zeros((4, 32), dtype=torch.float32)
    blocks[1, 0], blocks[1, 1] = 1e-39, -2e-39
    blocks[2, :] = torch.linspace(-10.0, 10.0, 32)
    blocks[3, 0], blocks[3, 1] = 3.0e38, -3.0e38
    q_fp8, exp_u8 = quantize_mxfp8_block32_ref(blocks)
    q_f32 = q_fp8.to(torch.float32)
    assert not bool(torch.isnan(q_f32).any().item()) and not bool(torch.isinf(q_f32).any().item())
    assert int(exp_u8[0].item()) == 0 and int(exp_u8[1].item()) == 0 and int(exp_u8[3].item()) == 247
    assert float(q_f32[3, 0].item()) == -float(q_f32[3, 1].item())
    assert 0.0 < float(q_f32[3, 0].item()) <= 448.0

def test_nvfp4_hysteresis_in_band_0ulp_parity() -> None:
    """T5: in-band 0.76% flips (h=1.08) -> 0-ULP parity, fixed scale2/alpha, custom_loader ptr."""
    gen = torch.Generator().manual_seed(77)
    m, k = 128, 1024
    w_old = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    state = init_nvfp4_hysteresis_state(w_old, headroom_factor=1.08)
    s2_init, input_s2 = state.weight_scale_2, 0.25
    q_init, s_init = quantize_nvfp4_full_ref(w_old, s2_init)
    q_buf, s_buf = q_init.clone(), swizzle_128x4_5d_tensor(s_init)
    ws2_buf = torch.tensor([s2_init], dtype=torch.float32)
    alpha_buf = torch.tensor([input_s2 * s2_init], dtype=torch.float32)
    ptrs = (q_buf.data_ptr(), s_buf.data_ptr(), ws2_buf.data_ptr(), alpha_buf.data_ptr())

    w_new = w_old.clone()
    flat_w = w_new.view(-1)
    n_rand = int(round(0.0076 * int(flat_w.numel())))
    rand_idx = torch.randperm(int(flat_w.numel()), generator=gen)[:n_rand]
    flat_w[rand_idx] = torch.clamp(
        torch.randn((n_rand,), generator=gen, dtype=torch.float32) * 0.3,
        -state.amax_ref,
        state.amax_ref,
    ).to(torch.bfloat16)

    tel = dirty_requant_nvfp4_inplace_(
        w_new,
        rand_idx,
        q_buf,
        s_buf,
        state,
        target_weight_scale_2=ws2_buf,
        target_alpha=alpha_buf,
        input_scale_2=input_s2,
    )
    assert not tel.triggered_full_rescale and state.weight_scale_2 == s2_init
    assert float(alpha_buf.item()) == pytest.approx(input_s2 * s2_init)
    assert (q_buf.data_ptr(), s_buf.data_ptr(), ws2_buf.data_ptr(), alpha_buf.data_ptr()) == ptrs
    q_full_new, s_full_new = quantize_nvfp4_full_ref(w_new, s2_init)
    assert torch.equal(q_buf, q_full_new)
    assert torch.equal(s_buf.view(torch.uint8), swizzle_128x4_5d_tensor(s_full_new).view(torch.uint8))
    assert 0.8784 <= tel.clean_skip_ratio <= 0.9924

    class _TinyLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(q_buf, requires_grad=False)
            self.weight_scale_interleaved = nn.Parameter(s_buf, requires_grad=False)
            self.weight_scale_2 = nn.Parameter(ws2_buf, requires_grad=False)
            self.alpha = nn.Parameter(alpha_buf, requires_grad=False)

    model = _TinyLinear()
    loader = make_sglang_dirty_requant_custom_loader(
        {
            "proj.weight": LayerRequantSpec(
                fmt="nvfp4",
                layout_kind="flashinfer_128x4_5d",
                weight_attr="weight",
                scale_attr="weight_scale_interleaved",
                changed_indices_key="proj.changed_idx",
                weight_scale_2_attr="weight_scale_2",
                alpha_attr="alpha",
                input_scale_2=input_s2,
                hyst_state=state,
            )
        }
    )
    assert loader(model, [("proj.weight", w_new), ("proj.changed_idx", rand_idx[:32])]) == 1
    assert (
        model.weight.data_ptr(),
        model.weight_scale_interleaved.data_ptr(),
        model.weight_scale_2.data_ptr(),
        model.alpha.data_ptr(),
    ) == ptrs

def test_nvfp4_hysteresis_upper_breach_and_shrink_reset() -> None:
    """T6: (a) upper breach 1.15x amax_ref; (b) shrink <0.75x at T_max -> atomic full rescale."""
    with pytest.raises(ValueError, match="headroom_factor"):
        NVFP4HysteresisState(amax_ref=1.0, headroom_factor=1.20)
    gen = torch.Generator().manual_seed(99)
    w0 = (torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    state = init_nvfp4_hysteresis_state(w0, headroom_factor=1.08, shrink_ratio=0.75, max_steps_without_refresh=2)
    input_s2 = 0.5
    q0, s0 = quantize_nvfp4_full_ref(w0, state.weight_scale_2)
    q_buf, s_buf = q0.clone(), swizzle_128x4_5d_tensor(s0)
    ws2_buf = torch.tensor([state.weight_scale_2], dtype=torch.float32)
    alpha_buf = torch.tensor([input_s2 * state.weight_scale_2], dtype=torch.float32)
    ptrs = (q_buf.data_ptr(), s_buf.data_ptr(), ws2_buf.data_ptr(), alpha_buf.data_ptr())

    w_spike = w0.clone()
    w_spike[0, 5] = torch.tensor(float(1.15 * state.amax_ref), dtype=torch.bfloat16)
    tel_a = dirty_requant_nvfp4_inplace_(
        w_spike,
        torch.tensor([5], dtype=torch.int64),
        q_buf,
        s_buf,
        state,
        target_weight_scale_2=ws2_buf,
        target_alpha=alpha_buf,
        input_scale_2=input_s2,
    )
    assert tel_a.triggered_full_rescale and state.full_fallback_count == 1
    assert float(alpha_buf.item()) == pytest.approx(input_s2 * state.weight_scale_2)

    w_small = (w_spike.to(torch.float32) * 0.5).to(torch.bfloat16)
    tel_b1 = dirty_requant_nvfp4_inplace_(
        w_small,
        torch.arange(w_small.numel(), dtype=torch.int64),
        q_buf,
        s_buf,
        state,
        target_weight_scale_2=ws2_buf,
        target_alpha=alpha_buf,
        input_scale_2=input_s2,
    )
    assert not tel_b1.triggered_full_rescale
    tel_b2 = dirty_requant_nvfp4_inplace_(
        w_small,
        torch.tensor([0], dtype=torch.int64),
        q_buf,
        s_buf,
        state,
        target_weight_scale_2=ws2_buf,
        target_alpha=alpha_buf,
        input_scale_2=input_s2,
    )
    assert tel_b2.triggered_full_rescale and state.full_fallback_count == 2
    assert float(alpha_buf.item()) == pytest.approx(input_s2 * state.weight_scale_2)
    assert (q_buf.data_ptr(), s_buf.data_ptr(), ws2_buf.data_ptr(), alpha_buf.data_ptr()) == ptrs

def test_negative_repacked_moe_layout_probe_intercept() -> None:
    """T7: repacked TRT-LLM / Mxfp8CuteDslMoEMethod / w4a16 / swapped w13 fail closed (0 bytes)."""
    m, k = 128, 128
    k_s = k // 32
    w = torch.randn((m, k), dtype=torch.bfloat16)
    q_init, s_init = quantize_mxfp8_full_ref(w)
    s_swz = swizzle_128x4_5d_tensor(s_init)
    q_snap, s_snap = q_init.view(torch.uint8).clone(), s_swz.clone()

    for bad_layout in (
        "flashinfer_trtllm",
        "mxfp8_cutedsl_moe",
        "marlin",
        "megamoe",
        "w4a16_repacked",
    ):
        pr = run_layout_index_probe((m, k_s), bad_layout, lambda x: x)
        assert not pr.ok and pr.mismatches > 0
        with pytest.raises(AnchorFullSyncRequired):
            dirty_requant_mxfp8_inplace_(
                w,
                torch.tensor([0, 32], dtype=torch.int64),
                q_init,
                s_swz,
                layout_kind=bad_layout,
                probe_result=pr,
            )  # type: ignore[arg-type]

    pr_perm = run_layout_index_probe(
        (m, k_s), "flashinfer_128x4_5d", lambda x: swizzle_128x4_5d_tensor(x).roll(1, dims=0)
    )
    assert not pr_perm.ok
    with pytest.raises(AnchorFullSyncRequired):
        dirty_requant_mxfp8_inplace_(w, torch.tensor([0, 32], dtype=torch.int64), q_init, s_swz, probe_result=pr_perm)

    pr_swap = run_layout_index_probe((2, m, k_s), "flashinfer_128x4_5d", swizzle_128x4_5d_tensor, w13_order="up_gate")
    assert not pr_swap.ok
    with pytest.raises(AnchorFullSyncRequired):
        dirty_requant_mxfp8_inplace_(w, torch.tensor([0], dtype=torch.int64), q_init, s_swz, probe_result=pr_swap)

    assert torch.equal(q_init.view(torch.uint8), q_snap) and torch.equal(s_swz, s_snap)

def test_negative_ctrl_eplb_fenced_slice_and_stale_epoch() -> None:
    """T8: SliceGuardTable fenced slice, stale epoch, and data_ptr drift fail closed (0 bytes)."""
    m, k = 128, 128
    w = torch.randn((m, k), dtype=torch.bfloat16)
    q_buf, s_buf = quantize_mxfp8_full_ref(w)
    s_swz = swizzle_128x4_5d_tensor(s_buf)
    q_snap, s_snap = q_buf.view(torch.uint8).clone(), s_swz.clone()

    table = SliceGuardTable()
    table.register_slice(
        "layer0.e0",
        layer_name="layer0",
        logical_expert_id=0,
        physical_slot_id=0,
        slice_offset=0,
        slice_numel=m * k,
        epoch_token=5,
        data_ptr=int(q_buf.data_ptr()),
    )
    w_mod = w.clone()
    w_mod[0, 0] = torch.tensor(4.0, dtype=torch.bfloat16)

    with pytest.raises(AnchorFullSyncRequired):
        dirty_requant_mxfp8_inplace_(
            w_mod,
            torch.tensor([0], dtype=torch.int64),
            q_buf,
            s_swz,
            slice_guard_table=table,
            slice_key="layer0.e0",
            expected_epoch=4,
        )
    table.set_guard("layer0.e0", epoch_token=6, physical_slot_id=0, data_ptr=int(q_buf.data_ptr()), fenced=True)
    with pytest.raises(AnchorFullSyncRequired):
        dirty_requant_mxfp8_inplace_(
            w_mod,
            torch.tensor([0], dtype=torch.int64),
            q_buf,
            s_swz,
            slice_guard_table=table,
            slice_key="layer0.e0",
            expected_epoch=6,
        )
    table.release_guard("layer0.e0", epoch_token=6, physical_slot_id=0, data_ptr=int(q_buf.data_ptr()))
    q_other = q_buf.clone()
    with pytest.raises(AnchorFullSyncRequired):
        dirty_requant_mxfp8_inplace_(
            w_mod,
            torch.tensor([0], dtype=torch.int64),
            q_other,
            s_swz,
            slice_guard_table=table,
            slice_key="layer0.e0",
            expected_epoch=6,
        )
    assert torch.equal(q_buf.view(torch.uint8), q_snap) and torch.equal(s_swz, s_snap)

def test_nvfp4_heavy_tail_same_sign_drift_fallback_rate_le_5pct() -> None:
    """T9: 200-step heavy-tail same-sign BF16 ULP drift -> fallback <= 5%, exact alpha, MSE < 2%."""
    gen = torch.Generator().manual_seed(202604)
    m, k = 128, 256
    w = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    state = init_nvfp4_hysteresis_state(w, headroom_factor=1.10, shrink_ratio=0.75, max_steps_without_refresh=25)
    input_s2 = 0.375
    q_buf, s_rm = quantize_nvfp4_full_ref(w, state.weight_scale_2)
    ws2_buf = torch.tensor([state.weight_scale_2], dtype=torch.float32)
    alpha_buf = torch.tensor([input_s2 * state.weight_scale_2], dtype=torch.float32)

    flat = w.view(-1)
    n_elems = int(flat.numel())
    top_idx = int(flat.to(torch.float32).abs().argmax().item())
    top_sign = 1.0 if float(flat[top_idx].item()) >= 0.0 else -1.0
    n_flips = int(round(0.0076 * n_elems))
    steps = 200

    for step in range(steps):
        rand_idx = torch.randperm(n_elems, generator=gen)[:n_flips]
        noise = (torch.randn((n_flips,), generator=gen, dtype=torch.float32) * 0.004).to(torch.bfloat16)
        flat[rand_idx] = (flat[rand_idx].to(torch.float32) + noise.to(torch.float32)).to(torch.bfloat16)
        changed = rand_idx
        # Every 2 steps inject a same-sign +1 ULP heavy-tail drift on the extremal weight (~0.39%-0.78%/step).
        if step % 2 == 0:
            cur = flat[top_idx : top_idx + 1].to(torch.float32)
            step_val = cur + top_sign * (cur.abs() * 0.0055)
            flat[top_idx] = step_val.to(torch.bfloat16)[0]
            changed = torch.unique(torch.cat([changed, torch.tensor([top_idx], dtype=torch.int64)]))

        dirty_requant_nvfp4_inplace_(
            w,
            changed,
            q_buf,
            s_rm,
            state,
            layout_kind="row_major",
            target_weight_scale_2=ws2_buf,
            target_alpha=alpha_buf,
            input_scale_2=input_s2,
        )
        assert float(ws2_buf.item()) == pytest.approx(state.weight_scale_2)
        assert float(alpha_buf.item()) == pytest.approx(input_s2 * state.weight_scale_2)

    fallback_rate = state.full_fallback_count / steps
    assert fallback_rate <= 0.05, f"fallback_rate={fallback_rate:.4f} exceeded 0.05"
    # Verify E2M1 reconstruction MSE stays within < 2.0% of tight full-tensor requantization.
    w_f32 = w.to(torch.float32).view(m, -1, 16)
    rec_hyst = _dequant_nvfp4_ref(q_buf, s_rm, state.weight_scale_2)
    tight_s2 = float(w_f32.abs().amax().item() / 2688.0)
    q_tight, s_tight = quantize_nvfp4_full_ref(w, tight_s2)
    rec_tight = _dequant_nvfp4_ref(q_tight, s_tight, tight_s2)
    mse_hyst = float(((w_f32 - rec_hyst) ** 2).mean().item())
    mse_tight = float(((w_f32 - rec_tight) ** 2).mean().item())
    rel_deg = (mse_hyst - mse_tight) / max(mse_tight, 1e-12)
    assert rel_deg < 0.02, f"E2M1 MSE relative degradation {rel_deg:.4%} >= 2.0%"

def test_nvfp4_moe_alpha_and_swiglu_interleave_fail_closed() -> None:
    """T10: Fused MoE g1_alphas/g1_alphas_up/g2_alphas refresh + SwiGLU interleave fail-closed."""
    gen = torch.Generator().manual_seed(303)
    w = (torch.randn((128, 128), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    state = init_nvfp4_hysteresis_state(w, headroom_factor=1.08, shrink_ratio=0.75)
    q0, s0 = quantize_nvfp4_full_ref(w, state.weight_scale_2)
    s_swz = swizzle_128x4_5d_tensor(s0)
    input_s2 = 0.5

    class _TinyMoE(nn.Module):
        def __init__(self, interleave: bool) -> None:
            super().__init__()
            self._interleave_for_swiglu_fusion = interleave
            self.w13_weight = nn.Parameter(q0.clone(), requires_grad=False)
            self.w13_weight_scale = nn.Parameter(s_swz.clone(), requires_grad=False)
            self.w13_weight_scale_2 = nn.Parameter(torch.full((2,), state.weight_scale_2), requires_grad=False)
            self.g1_alphas = nn.Parameter(torch.full((2,), input_s2 * state.weight_scale_2), requires_grad=False)
            self.g1_alphas_up = nn.Parameter(torch.full((2,), input_s2 * state.weight_scale_2), requires_grad=False)
            self.g2_alphas = nn.Parameter(torch.full((2,), input_s2 * state.weight_scale_2), requires_grad=False)

    # SwiGLU interleaved layer must fail closed with 0 bytes mutated.
    bad_mod = _TinyMoE(interleave=True)
    snap_q = bad_mod.w13_weight.clone()
    loader_bad = make_sglang_dirty_requant_custom_loader(
        {
            "moe.w13": LayerRequantSpec(
                fmt="nvfp4",
                layout_kind="flashinfer_128x4_5d",
                weight_attr="w13_weight",
                scale_attr="w13_weight_scale",
                changed_indices_key="moe.idx",
                weight_scale_2_attr="w13_weight_scale_2",
                g1_alphas_attr="g1_alphas",
                g1_alphas_up_attr="g1_alphas_up",
                g2_alphas_attr="g2_alphas",
                expert_idx=1,
                input_scale_2=input_s2,
                hyst_state=state,
            )
        }
    )
    w_spike = w.clone()
    w_spike[0, 0] = torch.tensor(float(1.25 * state.amax_ref), dtype=torch.bfloat16)
    with pytest.raises(AnchorFullSyncRequired, match="swiglu_interleaved"):
        loader_bad(bad_mod, [("moe.w13", w_spike), ("moe.idx", torch.tensor([0], dtype=torch.int64))])
    assert torch.equal(bad_mod.w13_weight, snap_q)

    # Non-interleaved MoE refreshes expert 1's g1_alphas/g1_alphas_up/g2_alphas atomically.
    ok_mod = _TinyMoE(interleave=False)
    e0_before = float(ok_mod.g1_alphas[0].item())
    assert loader_bad(ok_mod, [("moe.w13", w_spike), ("moe.idx", torch.tensor([0], dtype=torch.int64))]) == 1
    assert float(ok_mod.g1_alphas[0].item()) == pytest.approx(e0_before)
    assert float(ok_mod.g1_alphas[1].item()) == pytest.approx(input_s2 * state.weight_scale_2)
    assert float(ok_mod.g1_alphas_up[1].item()) == pytest.approx(input_s2 * state.weight_scale_2)
    assert float(ok_mod.g2_alphas[1].item()) == pytest.approx(input_s2 * state.weight_scale_2)

def test_triton_kernel_module_and_modal_script_contract() -> None:
    """T11: Triton helper imports cleanly on CPU; Modal v2 script passes PIT-1..3 & G1..G7."""
    assert isinstance(triton_dirty_requant_available(), bool)
    repo_root = REPO_ROOT
    script = repo_root / "benchmarks" / "bench_modal_sglang_dirty_requant.py"
    text = script.read_text(encoding="utf-8")
    tree = ast.parse(text)
    # Static hygiene & PIT-1..3 guards.
    assert "sgl-kernel" not in text
    assert "add_local_python_source" not in text
    assert "add_local_dir" in text and "PYTHONPATH" in text
    assert "20261226" not in text
    assert "B200+" not in text
    assert "nvidia/cuda:12.8.1-devel-ubuntu24.04" in text
    assert "lmsysorg/sglang:v1.0.0-cu130-runtime" in text
    assert "lmsysorg/sglang:v0.5.19-cu129-runtime" in text
    assert ".entrypoint([])" in text
    # Top-level app functions locked to B200 / 4 CPU / 32 GiB / 720s / retries=0.
    expected_fns = {
        "run_b200_ab_cuda128_devel",
        "run_b200_ab_sglang_cu130",
        "run_b200_ab_sglang_cu129",
    }
    expected_kw = {
        "gpu": "B200", "cpu": 4.0, "memory": 32768, "timeout": 720, "retries": 0, "max_containers": 1,
        "scaledown_window": 2,
    }
    seen_fns: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_fns:
            seen_fns.add(node.name)
            dec = next(
                d
                for d in node.decorator_list
                if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "function"
            )
            kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
            for k, val in expected_kw.items():
                got = ast.literal_eval(kw_map[k])
                assert got == val, f"{node.name}: {k}={got!r} != {val!r}"
    assert seen_fns == expected_fns
    # Plain CLI without flags or local smoke without --contract/--seed must fail closed.
    assert subprocess.run([sys.executable, str(script)], capture_output=True, check=False).returncode != 0
    assert (
        subprocess.run([sys.executable, str(script), "--local-cpu-smoke"], capture_output=True, check=False).returncode
        != 0
    )
    sub_env = dict(os.environ)
    src_dir = str(REPO_ROOT / "src")
    sub_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else src_dir
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--local-cpu-smoke",
            "--seed",
            "17001",
            "--m",
            "128",
            "--k",
            "128",
            "--steps",
            "2",
        ],
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "dirty_requant_b200_modal_v2"
    assert payload["is_dry_run"] is True
    assert payload["steps_completed"] == 2
    assert payload["no_pip_install_sgl_kernel"] is True
    assert payload["zero_ulp_ok"] is True
    assert payload["oob_zero_ok"] is True
    assert payload["data_ptr_invariant"] is True
    assert "nvfp4_breakdown_ms" in payload["primary_4096x4096"]
    adapter = payload["paper2_table_adapter"]
    assert adapter["pending_h100_scale"] is None
    assert [r["format"] for r in adapter["pending_b200_dirtyquant"]["rows"]] == [
        "NVFP4 16-elem local patch", "MXFP8 32-elem local patch",
    ]

def test_nvfp4_negzero_signbit_parity_and_triton_ast() -> None:
    """T12: Verify Triton _quant_e2m1_codes uses IEEE bitcast signbit and -0.0 maps to 0x80."""
    repo_root = REPO_ROOT
    triton_src = (repo_root / "src" / "zipsr_adamw" / "sync" / "dirty_requant_triton.py").read_text(encoding="utf-8")
    tree = ast.parse(triton_src)
    quant_fns = [
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_quant_e2m1_codes"
    ]
    assert len(quant_fns) == 1
    qfn = quant_fns[0]
    has_bitcast_call = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "to"
        and any(
            kw.arg == "bitcast" and isinstance(kw.value, ast.Constant) and kw.value.value is True for kw in n.keywords
        )
        for n in ast.walk(qfn)
    )
    assert has_bitcast_call, "_quant_e2m1_codes must bitcast IEEE fp32 bits for signbit"
    has_float_lt_zero = any(
        isinstance(n, ast.Compare)
        and len(n.ops) == 1
        and isinstance(n.ops[0], ast.Lt)
        and len(n.comparators) == 1
        and isinstance(n.comparators[0], ast.Constant)
        and isinstance(n.comparators[0].value, float)
        and n.comparators[0].value == 0.0
        for n in ast.walk(qfn)
    )
    assert not has_float_lt_zero, "_quant_e2m1_codes must not use `x < 0.0` (drops -0.0 signbit)"

    # Verify IEEE int32 bitcast `< 0` matches torch.signbit on all zero/subnormal edge floats.
    edge_f32 = torch.tensor([0.0, -0.0, 1e-42, -1e-42, 1.0 * 0.0, -1.0 * 0.0, 6.0, -6.0], dtype=torch.float32)
    assert torch.equal(edge_f32.view(torch.int32) < 0, torch.signbit(edge_f32))

    # Block 0 (normal scale): (+0.0, -0.0) -> 0x80, (+0.0, -bf16_subnormal) -> 0x80, (+0.0, +0.0) -> 0x00.
    # Block 1 (tiny scale underflowing s_blk to 0 -> inv_denom=0 -> (-val)*0 == -0.0): -> 0x80.
    neg_sub_bf16 = torch.tensor([0x8001], dtype=torch.uint16).view(torch.bfloat16).item()
    pos_sub_bf16 = torch.tensor([0x0001], dtype=torch.uint16).view(torch.bfloat16).item()
    row = torch.zeros((1, 32), dtype=torch.bfloat16)
    row[0, 1] = -0.0
    row[0, 3] = neg_sub_bf16
    row[0, 5] = pos_sub_bf16
    row[0, 6] = -0.0
    row[0, 8] = -0.0
    row[0, 9] = -0.0
    row[0, 15] = 6.0
    row[0, 17] = neg_sub_bf16
    row[0, 19] = pos_sub_bf16
    packed, _ = quantize_nvfp4_full_ref(row, weight_scale_2=1.0)
    assert int(packed[0, 0].item()) == 0x80
    assert int(packed[0, 1].item()) == 0x80
    assert int(packed[0, 2].item()) == 0x00
    assert int(packed[0, 3].item()) == 0x08
    assert int(packed[0, 4].item()) == 0x88
    assert int(packed[0, 8].item()) == 0x80
    assert int(packed[0, 9].item()) == 0x00
