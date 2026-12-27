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
"""Pure-PyTorch CPU reference implementations for INT8-UE8M0 Muon & BF16-SR CWD writeback.

Migrated from `kernels/muon_int8.py` (Layer 1 -> Layer 5) via `register_muon_cpu_refs`
to keep `core_total_loc` strictly below the 16,000-line ceiling with zero upward AST edges.
"""

from __future__ import annotations

import torch

from ..core.primitives import DELTA_MODE_SIGNED_ULP_MOD16, bf16_to_mono_u16
from ..kernels.epilogue_delta_ema import (
    DELTA_MODE_MONO_TRIT_1ULP,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
)
from ..kernels.muon_int8 import (
    _I32_MAX,
    MUON_INT8_BLOCK_SIZE,
    _validate_muon_epilogue,
    _validate_scale_dtype,
    decode_e8m0_to_f32,
    encode_f32_to_e8m0,
)
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32


def _muon_int8_prepare_ref(
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    beta: float,
    nesterov: bool = True,
    is_first: bool = False,
    scale_dtype: str = "fp32",
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Pure-PyTorch bit-exact reference for row-wise block-128 INT8 RTN Muon momentum prepare."""
    _validate_scale_dtype(scale_dtype)
    if g.ndim != 2 or m_q.ndim != 2 or m_scale.ndim != 2 or out_bf16.ndim != 2:
        raise ValueError("muon_int8_prepare expects 2D tensors (g, m_q, m_scale, out_bf16).")
    rows, cols = g.shape
    n_blk = (cols + block_size - 1) // block_size
    if (
        m_q.shape != (rows, cols)
        or out_bf16.shape != (rows, cols)
        or m_scale.shape != (rows, n_blk)
    ):
        raise ValueError(
            f"Shape mismatch: g={tuple(g.shape)}, m_q={tuple(m_q.shape)}, "
            f"m_scale={tuple(m_scale.shape)}, out_bf16={tuple(out_bf16.shape)}"
        )

    g_f32 = g.detach().to(dtype=torch.float32)
    b = float(beta)
    one_m_b = 1.0 - b
    pad = n_blk * block_size - cols

    if is_first:
        m_prev = torch.zeros((rows, cols), dtype=torch.float32, device=g.device)
    else:
        s_prev = (
            decode_e8m0_to_f32(m_scale).to(device=g.device)
            if scale_dtype == "e8m0"
            else m_scale.to(device=g.device, dtype=torch.float32)
        )
        m_q_pad = (
            torch.nn.functional.pad(m_q.to(dtype=torch.float32), (0, pad))
            if pad
            else m_q.to(dtype=torch.float32)
        )
        m_prev_pad = m_q_pad.view(rows, n_blk, block_size) * s_prev.view(rows, n_blk, 1)
        m_prev = m_prev_pad.reshape(rows, n_blk * block_size)[:, :cols]

    m_new = b * m_prev + one_m_b * g_f32

    if pad:
        m_pad = torch.nn.functional.pad(m_new, (0, pad))
        mask_row = torch.arange(n_blk * block_size, device=g.device) < cols
        m_blk = (m_pad * mask_row.view(1, -1)).view(rows, n_blk, block_size)
    else:
        m_blk = m_new.view(rows, n_blk, block_size)

    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0

    if scale_dtype == "e8m0":
        s_for_e8 = torch.where(is_zero, torch.ones_like(amax), amax / 127.0)
        e8m0_u8, s_eff = encode_f32_to_e8m0(s_for_e8)
        e8m0_u8 = torch.where(is_zero, torch.full_like(e8m0_u8, 127), e8m0_u8)
        s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
        m_scale.copy_(e8m0_u8.to(device=m_scale.device, dtype=m_scale.dtype))
    else:
        s_eff = torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30))
        m_scale.copy_(s_eff.to(device=m_scale.device, dtype=m_scale.dtype))

    # Deterministic symmetric INT8 IEEE-754 ties-to-even rint (MuonQ App E: NO SR on momentum).
    scaled = torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)
    q_blk = torch.clamp(torch.round(scaled), -127.0, 127.0).to(dtype=torch.int8)
    m_q.copy_(q_blk.reshape(rows, n_blk * block_size)[:, :cols].to(device=m_q.device))

    upd_in = (one_m_b * g_f32 + b * m_new) if nesterov else m_new
    out_bf16.copy_(upd_in.to(device=out_bf16.device, dtype=torch.bfloat16))
    return out_bf16


def _emit_muon_delta_ref(
    old_u16: torch.Tensor,
    new_u16: torch.Tensor,
    delta_buffers: DeltaBuffers,
    *,
    delta_mode: int,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> None:
    """Bit-exact CPU reference for in-register Muon `EPILOGUE=4` delta modes 0/1/2/3."""
    n_el = int(old_u16.numel())
    if n_el == 0:
        return
    old_i32 = old_u16.to(torch.int32)
    new_i32 = new_u16.to(torch.int32)
    dirty_mask = old_i32 != new_i32
    cap = int(delta_buffers.max_entries)

    if delta_mode == DELTA_MODE_MONO_TRIT_1ULP:
        assert delta_buffers.cnt_b_u8 is not None
        e_base = int(delta_buffers.e_base)
        n_blk = (n_el + block_size - 1) // block_size
        cnt_out = delta_buffers.cnt_b_u8
        idx_list: list[int] = []
        val_list: list[int] = []
        old_list = old_i32.tolist()
        new_list = new_i32.tolist()
        for blk_id in range(n_blk):
            start = blk_id * block_size
            end = min(start + block_size, n_el)
            bucket_counts = [0] * 8
            for local_i in range(end - start):
                ov = old_list[start + local_i]
                nv = new_list[start + local_i]
                eo = (ov >> 7) & 0xFF
                bk = min(max(eo - e_base, 0), 7)
                local_rank = bucket_counts[bk]
                bucket_counts[bk] = local_rank + 1
                if ov != nv:
                    mo = (ov ^ 0x8000) if (ov & 0x8000) == 0 else (ov ^ 0xFFFF)
                    mn = (nv ^ 0x8000) if (nv & 0x8000) == 0 else (nv ^ 0xFFFF)
                    du = mn - mo
                    esc = 1 if abs(du) >= 16 else 0
                    packed_idx = (blk_id << 11) | (esc << 7) | (bk << 8) | local_rank
                    emit_val = nv if esc else ((du + 16) & 0xFFFF)
                    idx_list.append(packed_idx)
                    val_list.append(emit_val)
            cnt_base = blk_id * 8
            for bk in range(8):
                cnt_out[cnt_base + bk] = bucket_counts[bk]
        n_new = len(idx_list)
        if n_new == 0:
            return
        base = int(delta_buffers.cursor_i32.item())
        if base >= 0 and (base + n_new) <= _I32_MAX:
            delta_buffers.cursor_i32.fill_(base + n_new)
        else:
            delta_buffers.overflow_i32.fill_(1)
            return
        if base >= 0 and (base + n_new) <= cap:
            dev = delta_buffers.idx_i32.device
            delta_buffers.idx_i32[base : base + n_new].copy_(
                torch.tensor(idx_list, dtype=torch.int64, device=dev)
            )
            delta_buffers.val_u16[base : base + n_new].copy_(
                torch.tensor(val_list, dtype=torch.uint16, device=dev)
            )
        else:
            delta_buffers.overflow_i32.fill_(1)
        return

    dirty_idx = torch.nonzero(dirty_mask, as_tuple=False).flatten().to(torch.int32)
    n_new = int(dirty_idx.numel())
    if n_new == 0:
        return
    base = int(delta_buffers.cursor_i32.item())
    if base >= 0 and (base + n_new) <= _I32_MAX:
        delta_buffers.cursor_i32.fill_(base + n_new)
    else:
        delta_buffers.overflow_i32.fill_(1)
        return
    if base >= 0 and (base + n_new) <= cap:
        d_l = dirty_idx.to(torch.int64)
        o_sel = old_i32.index_select(0, d_l)
        n_sel = new_i32.index_select(0, d_l)
        if delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
            emit_u16 = (
                (
                    bf16_to_mono_u16(n_sel.to(torch.uint16))
                    - bf16_to_mono_u16(o_sel.to(torch.uint16))
                )
                & 0xFFFF
            ).to(torch.uint16)
        elif delta_mode == DELTA_MODE_XOR_U16:
            emit_u16 = (o_sel ^ n_sel).to(torch.uint16)
        else:
            emit_u16 = n_sel.to(torch.uint16)
        delta_buffers.idx_i32[base : base + n_new].copy_(dirty_idx.to(delta_buffers.idx_i32.device))
        delta_buffers.val_u16[base : base + n_new].copy_(emit_u16.to(delta_buffers.val_u16.device))
    else:
        delta_buffers.overflow_i32.fill_(1)


def _muon_bf16_sr_writeback_ref(
    p: torch.Tensor,
    ortho: torch.Tensor,
    *,
    lr: float,
    eff_lr: float,
    weight_decay: float,
    base_seed: int,
    step_counter: int,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    epilogue: int = 0,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    delta_buffers: DeltaBuffers | None = None,
    block_size: int = MUON_INT8_BLOCK_SIZE,
    use_cwd: bool = False,
    decay_override: float | None = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for decoupled WD / SG-1 CWD + Philox-4x32-7 BF16 SR writeback."""
    ep, dm = _validate_muon_epilogue(
        epilogue, delta_mode, delta_buffers, p, ortho, block_size=block_size
    )
    old_u16_copy = (
        p.detach().reshape(-1).view(torch.uint16).clone()
        if (ep == 4 and p.dtype == torch.bfloat16)
        else None
    )
    p_f32 = p.detach().to(dtype=torch.float32)
    o_f32 = ortho.detach().to(dtype=torch.float32, device=p.device)
    raw_decay = (
        (1.0 - float(lr) * float(weight_decay)) if decay_override is None else float(decay_override)
    )
    if float(eff_lr) == 0.0 and raw_decay == 1.0:
        if ep == 4 and dm == DELTA_MODE_MONO_TRIT_1ULP and old_u16_copy is not None:
            assert delta_buffers is not None
            _emit_muon_delta_ref(
                old_u16_copy, old_u16_copy, delta_buffers, delta_mode=dm, block_size=block_size
            )
        return p
    dec_t = torch.tensor(raw_decay, dtype=torch.float32, device=p.device)
    # IEEE-754 SG-1: strict > 0.0 (zero fast-math sign folding; +0.0/-0.0 do not decay).
    if use_cwd:
        dec_t = torch.where((p_f32 * o_f32) > 0.0, dec_t, torch.ones_like(p_f32))
    upd = (
        torch.zeros_like(o_f32)
        if float(eff_lr) == 0.0
        else (torch.tensor(float(eff_lr), dtype=torch.float32, device=p.device) * o_f32)
    )
    w_ideal = p_f32 * dec_t - upd

    if p.dtype == torch.bfloat16:
        offsets = torch.arange(p.numel(), dtype=torch.int64, device=p.device)
        ctr0, _c1, _c2, _c3 = philox4x32(
            int(base_seed),
            offsets,
            step_counter=int(step_counter),
            n_rounds=int(philox_rounds),
        )
        w_out = fp32_to_bf16_sr_u16(w_ideal.reshape(-1), ctr0 & 0xFFFF).view(p.shape)
        p.copy_(w_out)
        if ep == 4 and old_u16_copy is not None:
            assert delta_buffers is not None
            _emit_muon_delta_ref(
                old_u16_copy,
                w_out.detach().reshape(-1).view(torch.uint16),
                delta_buffers,
                delta_mode=dm,
                block_size=block_size,
            )
    else:
        p.copy_(w_ideal.to(dtype=p.dtype))
    return p
