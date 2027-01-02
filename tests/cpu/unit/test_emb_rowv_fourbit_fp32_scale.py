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
"""Unit tests for packed 4-bit FP32-scale and row-v-only embedding optimizer modes."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from zipsr_adamw.kernels.emb_rowv import (
    EMB_ROWV_BLOCK_C,
    EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR,
    _emb_row_v_fp32_m_int8_kernel,
    _pack_i4_nibbles,
    _unpack_i4_nibbles,
    init_emb_rowv_state,
    launch_emb_rowv_int8_m_step,
    step_emb_rowv_int8_m_eager,
    validate_emb_rowv_mode,
)


def _reference_int8_step(
    p: torch.Tensor,
    g: torch.Tensor,
    v_row: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    step_idx: int,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    block_c: int = EMB_ROWV_BLOCK_C,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent reference implementation of the original INT8 row-v embedding step."""
    v_dim, d_dim = int(p.shape[0]), int(p.numel() // p.shape[0])
    n_blk = (d_dim + block_c - 1) // block_c
    pad = n_blk * block_c - d_dim
    inv_bc1 = 1.0 / max(1.0 - (beta1**step_idx), 1e-30)
    inv_sqrt_bc2 = 1.0 / math.sqrt(max(1.0 - (beta2**step_idx), 1e-30))
    g2d = g.detach().reshape(v_dim, d_dim).to(dtype=torch.float32)
    w2d = p.detach().reshape(v_dim, d_dim).to(dtype=torch.float32)
    from zipsr_adamw.kernels.emb_rowv import _canonical_sum_g2_eager
    mean_g2 = _canonical_sum_g2_eager(g2d, block_c) * (1.0 / float(d_dim))
    v_prev = torch.zeros_like(v_row) if step_idx == 1 else v_row
    v_new = beta2 * v_prev + (1.0 - beta2) * mean_g2
    inv_den = 1.0 / (torch.sqrt(torch.clamp(v_new, min=0.0)) * inv_sqrt_bc2 + eps)
    if step_idx == 1:
        m_prev = torch.zeros_like(g2d)
    else:
        mq_f = m_q.to(dtype=torch.float32)
        mq_pad = F.pad(mq_f, (0, pad)) if pad else mq_f
        m_prev = (mq_pad.view(v_dim, n_blk, block_c) * m_scale.view(v_dim, n_blk, 1)).reshape(
            v_dim, n_blk * block_c
        )[:, :d_dim]
    m_new = beta1 * m_prev + (1.0 - beta1) * g2d
    upd = (m_new * inv_bc1) * inv_den.view(v_dim, 1)
    w_dec = w2d - (lr * weight_decay) * w2d
    w_out = w_dec - lr * upd if lr != 0.0 else w_dec
    if pad:
        col_mask = (torch.arange(n_blk * block_c) < d_dim).view(1, -1)
        m_blk = (F.pad(m_new, (0, pad)) * col_mask).view(v_dim, n_blk, block_c)
    else:
        m_blk = m_new.view(v_dim, n_blk, block_c)
    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0
    s_new = torch.where(is_zero, torch.zeros_like(amax), torch.clamp(amax * (1.0 / 127.0), min=1e-35))
    s_div = torch.where(is_zero, torch.ones_like(amax), s_new)
    scaled = torch.clamp(m_blk / s_div.view(v_dim, n_blk, 1), -127.0, 127.0)
    q_f = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
    q_i8 = (
        torch.where(is_zero.view(v_dim, n_blk, 1), torch.zeros_like(q_f), q_f)
        .to(dtype=torch.int8)
        .reshape(v_dim, n_blk * block_c)[:, :d_dim]
    )
    max_abs_g = g2d.abs().amax(dim=1)
    ms_zero = torch.ones((v_dim,), dtype=torch.bool) if step_idx == 1 else (m_scale == 0.0).all(dim=1)
    is_cold = (mean_g2 == 0.0) & (max_abs_g == 0.0) & (weight_decay == 0.0) & (v_prev == 0.0) & (eps > 0.0) & ms_zero
    v_out = torch.where(is_cold, torch.zeros_like(v_new), v_new)
    q_out = torch.where(is_cold.view(v_dim, 1), m_q, q_i8)
    s_out = torch.where(is_cold.view(v_dim, 1), m_scale, s_new.to(dtype=torch.float32))
    p_out = torch.where(is_cold.view(v_dim, 1), p.reshape(v_dim, d_dim), w_out.to(dtype=p.dtype)).reshape_as(p)
    return p_out, v_out, q_out, s_out


def test_nibble_pack_unpack_bijection_and_odd_padding() -> None:
    vals = torch.arange(-7, 8, dtype=torch.int32)
    grid_lo, grid_hi = torch.meshgrid(vals, vals, indexing="ij")
    pairs = torch.stack((grid_lo.reshape(-1), grid_hi.reshape(-1)), dim=1)
    packed = _pack_i4_nibbles(pairs)
    assert packed.dtype is torch.int8
    assert packed.shape == (pairs.shape[0], 1)
    unpacked = _unpack_i4_nibbles(packed, 2)
    assert torch.equal(unpacked, pairs.to(dtype=torch.float32))

    # Odd width keeps padded high nibble strictly zero.
    odd = torch.tensor([[-7, 7, -1], [0, -3, 5]], dtype=torch.int32)
    packed_odd = _pack_i4_nibbles(odd)
    assert packed_odd.shape == (2, 2)
    assert torch.equal(_unpack_i4_nibbles(packed_odd, 3), odd.to(dtype=torch.float32))
    assert torch.equal(_unpack_i4_nibbles(packed_odd, 4)[:, 3], torch.zeros(2, dtype=torch.float32))


@pytest.mark.parametrize("d_dim", [1, 2, 17, 127, 128, 129, 255, 256, 301])
def test_fourbit_fp32_scale_packed_shape_odd_boundaries_and_keys(d_dim: int) -> None:
    torch.manual_seed(42)
    v_dim = 11
    p = torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.02
    st = init_emb_rowv_state(p, mode="row_v_4bit_m_fp32s")
    assert set(st.keys()) == {"step", "v_row", "m_q_i8", "m_scale_i8"}
    assert st["m_q_i8"].dtype is torch.int8
    assert st["m_q_i8"].shape == (v_dim, (d_dim + 1) // 2)
    assert st["m_scale_i8"].dtype is torch.float32
    assert st["m_scale_i8"].shape == (v_dim, (d_dim + EMB_ROWV_BLOCK_C - 1) // EMB_ROWV_BLOCK_C)
    assert st["v_row"].dtype is torch.float32

    for step_idx in range(1, 5):
        g = torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.05
        g[0].zero_()
        tag = launch_emb_rowv_int8_m_step(
            p, g, st, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8,
            weight_decay=0.0, use_triton=False, mode="row_v_4bit_m_fp32s",
        )
        assert tag == "eager_emb_row_v_4bit_m_fp32s"
        assert st["step"] == step_idx
        assert p.dtype is torch.float32
        assert torch.isfinite(p).all()
        assert torch.isfinite(st["v_row"]).all()
        assert torch.isfinite(st["m_scale_i8"]).all()
        assert ((st["m_scale_i8"] == 0.0) | (st["m_scale_i8"] >= 1e-35)).all()
        unpacked = _unpack_i4_nibbles(st["m_q_i8"], d_dim)
        assert unpacked.abs().max().item() <= 7.0
        if d_dim & 1:
            assert torch.equal(_unpack_i4_nibbles(st["m_q_i8"], d_dim + 1)[:, d_dim], torch.zeros(v_dim))


def test_fourbit_fp32_scale_and_row_v_only_byte_budget() -> None:
    v_dim, d_dim = 151_936, 5120
    n_blk = math.ceil(d_dim / EMB_ROWV_BLOCK_C)
    bytes_int8 = 4 * v_dim + v_dim * d_dim + 4 * v_dim * n_blk
    bytes_4bit = 4 * v_dim + v_dim * ((d_dim + 1) // 2) + 4 * v_dim * n_blk
    bytes_vonly = 4 * v_dim
    bpp_int8 = bytes_int8 / (v_dim * d_dim)
    bpp_4bit = bytes_4bit / (v_dim * d_dim)
    bpp_vonly = bytes_vonly / (v_dim * d_dim)
    reduction_pct = (bpp_4bit - bpp_int8) / bpp_int8 * 100.0
    assert round(bpp_4bit, 4) == 0.5320
    assert round(reduction_pct, 1) == -48.4
    assert round(bpp_vonly, 4) == 0.0008


def test_sparse_zipf_1000_steps_no_tail_explosion_and_mse_ratio_below_2() -> None:
    torch.manual_seed(42)
    v_dim, d_dim = 256, 256
    target = torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.1
    init_w = torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.05

    ranks = torch.arange(v_dim, dtype=torch.float32)
    probs = (ranks + 2.0).pow(-1.05)
    probs = probs / probs.sum()

    p_i8, p_i4, p_vo = init_w.clone(), init_w.clone(), init_w.clone()
    st_i8 = init_emb_rowv_state(p_i8, mode="row_v_int8_m")
    st_i4 = init_emb_rowv_state(p_i4, mode="row_v_4bit_m_fp32s")
    st_vo = init_emb_rowv_state(p_vo, mode="row_v_only", is_lm_head=False)

    gen = torch.Generator().manual_seed(42)
    for _ in range(1000):
        active = torch.multinomial(probs, num_samples=16, replacement=True, generator=gen).unique()
        noise = torch.randn((active.numel(), d_dim), generator=gen, dtype=torch.float32) * 0.02
        g_i8 = torch.zeros_like(p_i8)
        g_i4 = torch.zeros_like(p_i4)
        g_vo = torch.zeros_like(p_vo)
        g_i8[active] = (p_i8[active] - target[active]) + noise
        g_i4[active] = (p_i4[active] - target[active]) + noise
        g_vo[active] = (p_vo[active] - target[active]) + noise

        step_emb_rowv_int8_m_eager(
            p_i8, g_i8, st_i8, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0,
            mode="row_v_int8_m",
        )
        step_emb_rowv_int8_m_eager(
            p_i4, g_i4, st_i4, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0,
            mode="row_v_4bit_m_fp32s",
        )
        step_emb_rowv_int8_m_eager(
            p_vo, g_vo, st_vo, lr=1e-2, beta1=0.0, beta2=0.95, eps=1e-8, weight_decay=0.0,
            mode="row_v_only", is_lm_head=False,
        )

    for tensor in (p_i8, p_i4, p_vo, st_i4["v_row"], st_i4["m_scale_i8"], st_vo["v_row"]):
        assert torch.isfinite(tensor).all()

    mse_i8 = float((p_i8 - target).pow(2).mean().item())
    mse_i4 = float((p_i4 - target).pow(2).mean().item())
    tail_mse_i8 = float((p_i8[64:] - target[64:]).pow(2).mean().item())
    tail_mse_i4 = float((p_i4[64:] - target[64:]).pow(2).mean().item())
    tail_mse_vo = float((p_vo[64:] - target[64:]).pow(2).mean().item())
    assert mse_i4 / mse_i8 < 2.0
    assert tail_mse_i4 / tail_mse_i8 < 2.0
    assert tail_mse_vo / tail_mse_i8 < 2.0
    assert float(p_i4.abs().max().item()) < 5.0

    # Explicit idle-row geometric decay check: FP32 block scale decays smoothly (no q=4 fixed point).
    p_dec = torch.zeros(4, 128, dtype=torch.float32)
    st_dec = init_emb_rowv_state(p_dec, mode="row_v_4bit_m_fp32s")
    g_once = torch.full((4, 128), 0.5, dtype=torch.float32)
    step_emb_rowv_int8_m_eager(
        p_dec, g_once, st_dec, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0,
        mode="row_v_4bit_m_fp32s",
    )
    s0 = float(st_dec["m_scale_i8"][0, 0].item())
    assert s0 > 0.0
    g_zero = torch.zeros_like(p_dec)
    for _ in range(500):
        step_emb_rowv_int8_m_eager(
            p_dec, g_zero, st_dec, lr=1e-2, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0,
            mode="row_v_4bit_m_fp32s",
        )
    assert float(st_dec["m_scale_i8"].max().item()) < s0 * 1e-15
    assert torch.isfinite(p_dec).all()
    assert float(p_dec.abs().max().item()) < 1.0


def test_fail_closed_guards_for_ue8m0_lm_head_and_invalid_args() -> None:
    p = torch.randn(8, 128, dtype=torch.float32)
    g = torch.randn_like(p)
    st_i4 = init_emb_rowv_state(p, mode="row_v_4bit_m_fp32s")
    st_vo = init_emb_rowv_state(p, mode="row_v_only", is_lm_head=False)

    # Hard reject UE8M0 4-bit across all entrypoints.
    for bad_kw in (
        {"mode": "row_v_4bit_m_ue8m0"},
        {"mode": "ROW_V_4BIT_M_UE8M0"},
        {"mode": "row_v_4bit_m_fp32s", "scale_format": "ue8m0"},
        {"mode": "row_v_int8_m", "scale_format": "ue8m0"},
    ):
        with pytest.raises(ValueError, match=EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR):
            validate_emb_rowv_mode(**bad_kw)
        with pytest.raises(ValueError, match=EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR):
            init_emb_rowv_state(p, **bad_kw)
        with pytest.raises(ValueError, match=EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR):
            step_emb_rowv_int8_m_eager(
                p, g, st_i4, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, **bad_kw
            )
        with pytest.raises(ValueError, match=EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR):
            launch_emb_rowv_int8_m_step(
                p, g, st_i4, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
                use_triton=False, **bad_kw,
            )

    # Hard reject row_v_only on dense lm_head across all entrypoints.
    with pytest.raises(ValueError, match="lm_head"):
        validate_emb_rowv_mode("row_v_only", is_lm_head=True)
    with pytest.raises(ValueError, match="lm_head"):
        init_emb_rowv_state(p, mode="row_v_only", is_lm_head=True)
    with pytest.raises(ValueError, match="lm_head"):
        step_emb_rowv_int8_m_eager(
            p, g, st_vo, lr=1e-3, beta1=0.0, beta2=0.999, eps=1e-8, weight_decay=0.0,
            mode="row_v_only", is_lm_head=True,
        )
    with pytest.raises(ValueError, match="lm_head"):
        launch_emb_rowv_int8_m_step(
            p, g, st_vo, lr=1e-3, beta1=0.0, beta2=0.999, eps=1e-8, weight_decay=0.0,
            use_triton=False, mode="row_v_only", is_lm_head=True,
        )

    # Allowed: row_v_4bit_m_fp32s on lm_head=True; row_v_only on sparse embed_tokens (is_lm_head=False).
    assert validate_emb_rowv_mode("row_v_4bit_m_fp32s", is_lm_head=True) == "row_v_4bit_m_fp32s"
    assert set(st_vo.keys()) == {"step", "v_row"}
    assert launch_emb_rowv_int8_m_step(
        p.clone(), g, st_vo, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
        use_triton=False, mode="row_v_only", is_lm_head=False,
    ) == "eager_emb_row_v_only"

    # Other fail-closed checks: scale_format, mode, odd block_c, 1D tensor, mismatched m_q shape.
    with pytest.raises(ValueError, match="scale_format"):
        validate_emb_rowv_mode("row_v_4bit_m_fp32s", scale_format="e4m3")
    with pytest.raises(ValueError, match="Unsupported emb_rowv mode"):
        validate_emb_rowv_mode("row_v_2bit")
    with pytest.raises(ValueError, match="even block_c"):
        init_emb_rowv_state(p, mode="row_v_4bit_m_fp32s", block_c=3)
    with pytest.raises(ValueError, match=">=2D"):
        init_emb_rowv_state(torch.zeros(16), mode="row_v_4bit_m_fp32s")
    st_wrong_shape = init_emb_rowv_state(p, mode="row_v_int8_m")
    with pytest.raises(ValueError, match="expects m_q_i8 shape"):
        step_emb_rowv_int8_m_eager(
            p, g, st_wrong_shape, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
            mode="row_v_4bit_m_fp32s",
        )


def test_emb32_precision_preservation_cold_rows_bf16_sr_and_lr_scale_guards() -> None:
    torch.manual_seed(42)
    p = torch.ones(8, 129, dtype=torch.float32)
    p[0].fill_(-0.0)
    st4 = init_emb_rowv_state(p, mode="row_v_4bit_m_fp32s", capturable=True)
    p_before = p.clone()

    # Sub-BF16 FP32 update (delta ~ 1e-6) must stay exact in FP32 master copy (Emb32 invariant).
    g = torch.randn(8, 129, dtype=torch.float32)
    g[0].zero_()
    step_emb_rowv_int8_m_eager(
        p, g, st4, lr=1e-6, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
        capturable=True, mode="row_v_4bit_m_fp32s", is_lm_head=True,
    )
    assert p.dtype is torch.float32
    delta_active = (p[1:] - p_before[1:]).abs()
    assert float(delta_active.max().item()) > 0.0
    assert float(delta_active.max().item()) < 1e-4
    # Cold row 0 preserves -0.0 sign bits exactly.
    assert torch.equal(p[0].view(torch.int32), p_before[0].view(torch.int32))
    assert float(st4["v_row"][0].item()) == 0.0

    # Invalid lr_scale leaves state bit-exact untouched for both 4-bit and row_v_only.
    p_snap, v_snap = p.clone(), st4["v_row"].clone()
    mq_snap, ms_snap = st4["m_q_i8"].clone(), st4["m_scale_i8"].clone()
    step_snap = st4["step"].clone()
    for bad_scale in (0.0, float("nan"), float("inf"), -1.0):
        step_emb_rowv_int8_m_eager(
            p, torch.full_like(p, float("nan")), st4,
            lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01,
            capturable=True, lr_scale=torch.tensor(bad_scale), mode="row_v_4bit_m_fp32s",
        )
        assert torch.equal(p, p_snap)
        assert torch.equal(st4["v_row"], v_snap)
        assert torch.equal(st4["m_q_i8"], mq_snap)
        assert torch.equal(st4["m_scale_i8"], ms_snap)
        assert torch.equal(st4["step"], step_snap)

    # row_v_only capturable + lr_scale guard + cold-row invariance + BF16 SR.
    p_vo = torch.ones(6, 130, dtype=torch.bfloat16)
    st_vo = init_emb_rowv_state(p_vo, mode="row_v_only", capturable=True)
    g_vo = torch.randn(6, 130, dtype=torch.bfloat16)
    g_vo[0].zero_()
    p_vo_row0 = p_vo[0].clone()
    step_emb_rowv_int8_m_eager(
        p_vo, g_vo, st_vo, lr=1e-2, beta1=0.0, beta2=0.95, eps=1e-8, weight_decay=0.0,
        capturable=True, use_bf16_sr=True, base_seed=42, mode="row_v_only",
    )
    assert torch.isfinite(p_vo.float()).all()
    assert torch.equal(p_vo[0], p_vo_row0)
    p_vo_snap, v_vo_snap = p_vo.clone(), st_vo["v_row"].clone()
    step_emb_rowv_int8_m_eager(
        p_vo, torch.full_like(p_vo, float("nan")), st_vo,
        lr=1e-2, beta1=0.0, beta2=0.95, eps=1e-8, weight_decay=0.0,
        capturable=True, lr_scale=torch.tensor(0.0), mode="row_v_only",
    )
    assert torch.equal(p_vo, p_vo_snap)
    assert torch.equal(st_vo["v_row"], v_vo_snap)

    # Non-capturable invalid lr (-1.0) returns early leaving state untouched.
    p_nc = torch.ones(4, 128, dtype=torch.float32)
    st_nc = init_emb_rowv_state(p_nc, mode="row_v_4bit_m_fp32s", capturable=False)
    step_emb_rowv_int8_m_eager(
        p_nc, torch.ones_like(p_nc), st_nc,
        lr=-1.0, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
        capturable=False, mode="row_v_4bit_m_fp32s",
    )
    assert st_nc["step"] == 0 and torch.equal(p_nc, torch.ones_like(p_nc))


@pytest.mark.parametrize("shape", [(16, 256), (13, 131)])
def test_int8_default_path_zero_ulp_exact_parity_and_kernel_constexpr_signature(
    shape: tuple[int, int],
) -> None:
    torch.manual_seed(42)
    v_dim, d_dim = shape
    p_ref = torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.02
    p_cur = p_ref.clone()
    p_alias = p_ref.clone()
    st_cur = init_emb_rowv_state(p_cur)
    st_alias = init_emb_rowv_state(p_alias, mode="row_v_fp32_m_int8")
    v_ref = torch.zeros(v_dim, dtype=torch.float32)
    n_blk = (d_dim + EMB_ROWV_BLOCK_C - 1) // EMB_ROWV_BLOCK_C
    mq_ref = torch.zeros(v_dim, d_dim, dtype=torch.int8)
    ms_ref = torch.zeros(v_dim, n_blk, dtype=torch.float32)

    for step_idx in range(1, 6):
        g = torch.randn(v_dim, d_dim, dtype=torch.float32) * 0.05
        g[:3].zero_()
        p_ref, v_ref, mq_ref, ms_ref = _reference_int8_step(
            p_ref, g, v_ref, mq_ref, ms_ref, step_idx,
            lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
        )
        tag = launch_emb_rowv_int8_m_step(
            p_cur, g, st_cur, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
            use_triton=False,
        )
        assert tag == "eager_emb_rowv_int8_m"
        step_emb_rowv_int8_m_eager(
            p_alias, g, st_alias, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0,
            mode="row_v_fp32_m_int8",
        )
        assert torch.equal(p_cur, p_ref)
        assert torch.equal(st_cur["v_row"], v_ref)
        assert torch.equal(st_cur["m_q_i8"], mq_ref)
        assert torch.equal(st_cur["m_scale_i8"], ms_ref)
        assert torch.equal(p_alias, p_ref)
        assert torch.equal(st_alias["m_q_i8"], mq_ref)

    # Single parameterized Triton kernel exposes IS_4BIT_M=False and ROW_V_ONLY=False defaults.
    raw_fn = getattr(_emb_row_v_fp32_m_int8_kernel, "fn", _emb_row_v_fp32_m_int8_kernel)
    params = inspect.signature(raw_fn).parameters
    assert "IS_4BIT_M" in params and params["IS_4BIT_M"].default is False
    assert "ROW_V_ONLY" in params and params["ROW_V_ONLY"].default is False
