# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Row-FP32 `v_row[V]` + block-128 symmetric INT8 `m` embedding optimizer kernel.
Achieves `1.032 B/p` (`4/d + 1 + 4/128` B/p) on large vocab / PLE tables with full
FP32 dynamic range for row-level second moments and safe 64-bit indexing for `>2.14B`-element
embedding tensors (e.g. `[262144, 8960]`).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from ..core.grouping_policy import (
    EMB_ROWV_BLOCK_C,
    EMB_STATE_MODE_ALIASES,
    RLVR_PRESET_DEFAULTS,
    SUPPORTED_EMB_STATE_MODES,
    SUPPORTED_PRESETS,
    normalize_emb_state_mode,
    resolve_preset,
)
from ..core.primitives import is_xla_device, to_signed_i64
from ..core.runtime_hooks import register_emb_rowv_ops
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    needs_nv_noftz_ptx,
    tl,
    triton_launch_kwargs,
)
from .nv_noftz_math import nv_add_rn, nv_ceil, nv_div_rn, nv_floor, nv_mul_rn, nv_sqrt_rn
from .shell_helpers import _canonical_tree_sum_128, _carry_stack_push, _compute_bias_correction_rt
from .triton_adamw.quant_helpers import _fp32_to_bf16_sr_u16_triton, _philox4x32_scalar_hi


EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR = "EMB_ROWV_UE8M0_Q4_FIXED_POINT_FORBIDDEN"


def validate_emb_rowv_mode(
    mode: str = "row_v_int8_m",
    *,
    is_lm_head: bool = False,
    scale_format: str = "fp32",
    block_c: int = EMB_ROWV_BLOCK_C,
) -> str:
    """Validate `emb_rowv` state mode; fail-closed on UE8M0 4-bit and dense `lm_head` `row_v_only`."""
    m = "row_v_int8_m" if str(mode).strip().lower() == "row_v_fp32_m_int8" else str(mode).strip().lower()
    sf = str(scale_format).strip().lower()
    if m == "row_v_4bit_m_ue8m0" or (sf == "ue8m0" and m != "row_v_only"):
        raise ValueError(EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR)
    if sf != "fp32":
        raise ValueError(f"Unsupported emb_rowv scale_format={scale_format!r}; expected 'fp32'")
    if m not in ("row_v_int8_m", "row_v_4bit_m_fp32s", "row_v_only"):
        raise ValueError(f"Unsupported emb_rowv mode={mode!r}")
    if m == "row_v_only" and is_lm_head:
        raise ValueError("row_v_only is restricted to sparse embed_tokens and forbidden for dense lm_head")
    if m == "row_v_4bit_m_fp32s" and (block_c < 2 or (block_c & 1) != 0):
        raise ValueError(f"row_v_4bit_m_fp32s requires even block_c >= 2, got {block_c}")
    return m


def _unpack_i4_nibbles(m_q: torch.Tensor, d_dim: int) -> torch.Tensor:
    raw = m_q.to(dtype=torch.int32)
    lo = ((raw & 0xF) ^ 0x8) - 0x8
    hi = (((raw >> 4) & 0xF) ^ 0x8) - 0x8
    return torch.stack((lo, hi), dim=-1).reshape(m_q.shape[0], -1)[:, :d_dim].to(dtype=torch.float32)


def _pack_i4_nibbles(q_i32: torch.Tensor) -> torch.Tensor:
    if q_i32.shape[1] & 1:
        q_i32 = F.pad(q_i32, (0, 1))
    pairs = q_i32.reshape(q_i32.shape[0], -1, 2)
    byte_u = (pairs[:, :, 0] & 0xF) | ((pairs[:, :, 1] & 0xF) << 4)
    return ((byte_u ^ 0x80) - 0x80).to(dtype=torch.int8)


def init_emb_rowv_state(
    p_local: torch.Tensor,
    *,
    capturable: bool = False,
    block_c: int = EMB_ROWV_BLOCK_C,
    mode: str = "row_v_int8_m",
    is_lm_head: bool = False,
    scale_format: str = "fp32",
) -> dict[str, Any]:
    """Allocate `v_row` (`fp32`) and optional `m_q_i8` (`int8` / packed 4-bit) + `m_scale_i8`."""
    canon = validate_emb_rowv_mode(mode, is_lm_head=is_lm_head, scale_format=scale_format, block_c=block_c)
    if p_local.ndim < 2:
        raise ValueError(f"{canon} requires >=2D embedding, got shape={tuple(p_local.shape)}")
    v_dim, dev = int(p_local.shape[0]), p_local.device
    d_dim = p_local.numel() // v_dim
    out: dict[str, Any] = {
        "step": torch.zeros((), dtype=torch.float32, device=dev) if (capturable or is_xla_device(dev)) else 0,
        "v_row": torch.zeros((v_dim,), dtype=torch.float32, device=dev),
    }
    if canon == "row_v_only":
        return out
    out["m_q_i8"] = torch.zeros(
        (v_dim, (d_dim + 1) // 2 if canon == "row_v_4bit_m_fp32s" else d_dim),
        dtype=torch.int8,
        device=dev,
    )
    out["m_scale_i8"] = torch.zeros(
        (v_dim, (d_dim + block_c - 1) // block_c), dtype=torch.float32, device=dev
    )
    return out


@_triton_jit
def _emb_row_v_fp32_m_int8_kernel(
    p_ptr, g_ptr, v_row_ptr, m_q_ptr, m_scale_ptr,
    rows, cols, n_blk, inv_cols,
    lr, beta1, one_m_beta1, beta2, one_m_beta2, inv_bc1, inv_sqrt_bc2, eps, wd,
    lr_scale_ptr, step_ptr, base_seed=0, step_counter=0,
    IS_FIRST: tl.constexpr = False, IS_BF16_P: tl.constexpr = False,
    IS_BF16_G: tl.constexpr = False, BLOCK_C: tl.constexpr = 128,
    HAS_LR_SCALE: tl.constexpr = False, CAPTURED_STEP: tl.constexpr = False,
    USE_BF16_SR: tl.constexpr = False, PHILOX_ROUNDS: tl.constexpr = 7,
    NV_NOFTZ_PTX: tl.constexpr = False, IS_4BIT_M: tl.constexpr = False,
    ROW_V_ONLY: tl.constexpr = False,
):
    flt_max_f: tl.constexpr = 3.4028234663852886e38
    qmax_f: tl.constexpr = 7.0 if IS_4BIT_M else 127.0
    inv_qmax_f: tl.constexpr = (1.0 / 7.0) if IS_4BIT_M else (1.0 / 127.0)
    if HAS_LR_SCALE:
        lr_sc_f = tl.load(lr_scale_ptr).to(tl.float32)
    else:
        lr_sc_f = tl.full((), 1.0, dtype=tl.float32)
    lr_f = lr.to(tl.float32) * lr_sc_f
    if not (
        (lr_sc_f == lr_sc_f)
        & (lr_sc_f > 0.0)
        & (lr_f == lr_f)
        & (tl.abs(lr_f) < flt_max_f)
        & (lr_f >= 0.0)
    ):
        return
    r = tl.program_id(0).to(tl.int64)
    # Safe 64-bit promotion (Triton specializes scalar args == 1 as Python int).
    rows_64 = tl.zeros((), dtype=tl.int64) + rows
    cols_64 = tl.zeros((), dtype=tl.int64) + cols
    n_blk_64 = tl.zeros((), dtype=tl.int64) + n_blk
    if r >= rows_64:
        return
    b1_f = beta1.to(tl.float32)
    b2_f = beta2.to(tl.float32)
    if CAPTURED_STEP:
        step_f = tl.load(step_ptr).to(tl.float32)
        _bc1_unused, inv_bc1_f, inv_sbc2_f = _compute_bias_correction_rt(step_f, b1_f, b2_f, NV_NOFTZ_PTX)  # fmt: skip
        is_first_rt = step_f <= 1.5
    else:
        inv_bc1_f = inv_bc1.to(tl.float32)
        inv_sbc2_f = inv_sqrt_bc2.to(tl.float32)
        is_first_rt = IS_FIRST
    row_base = r * cols_64
    s_row_base = r * n_blk_64
    c_local = tl.arange(0, BLOCK_C).to(tl.int64)
    # Pass 1: row-level FP32 second moment v_row[r] = beta2 * v_prev + (1 - beta2) * mean_d(g^2).
    t0 = tl.full((), 0.0, dtype=tl.float32)
    t1, t2, t3, t4, t5, t6, t7, t8 = t0, t0, t0, t0, t0, t0, t0, t0
    max_abs_g = tl.full((), 0.0, dtype=tl.float32)
    for b in range(0, n_blk):
        b_64 = tl.zeros((), dtype=tl.int64) + b
        c_offs = b_64 * BLOCK_C + c_local
        mask = c_offs < cols_64
        g_val = tl.load(g_ptr + row_base + c_offs, mask=mask, other=0.0).to(tl.float32)
        c_sum = _canonical_tree_sum_128(nv_mul_rn(g_val, g_val, NV_NOFTZ_PTX), NV_NOFTZ_PTX)
        t0, t1, t2, t3, t4, t5, t6, t7, t8 = _carry_stack_push(b, c_sum, t0, t1, t2, t3, t4, t5, t6, t7, t8, NV_NOFTZ_PTX)
        max_abs_g = tl.maximum(max_abs_g, tl.max(tl.abs(g_val), axis=0))
    sum_g2 = nv_add_rn(nv_add_rn(nv_add_rn(nv_add_rn(nv_add_rn(nv_add_rn(nv_add_rn(nv_add_rn(t0, t1, NV_NOFTZ_PTX), t2, NV_NOFTZ_PTX), t3, NV_NOFTZ_PTX), t4, NV_NOFTZ_PTX), t5, NV_NOFTZ_PTX), t6, NV_NOFTZ_PTX), t7, NV_NOFTZ_PTX), t8, NV_NOFTZ_PTX)
    v_prev = 0.0 if is_first_rt else tl.load(v_row_ptr + r).to(tl.float32)
    wd_f, eps_f = wd.to(tl.float32), eps.to(tl.float32)
    # Exact cold-row guard: prevents FP32 g^2/v_1 underflow, beta2<beta1, load_state_dict, eps=0 mismatch.
    is_cold = (sum_g2 == 0.0) & (max_abs_g == 0.0) & (wd_f == 0.0) & (v_prev == 0.0) & (eps_f > 0.0)
    if ((not ROW_V_ONLY) and is_cold) and (not is_first_rt):
        for sb in range(0, n_blk):
            sv = tl.load(m_scale_ptr + s_row_base + (tl.zeros((), dtype=tl.int64) + sb)).to(
                tl.float32
            )
            is_cold = is_cold & (sv == 0.0)
    if is_cold:
        tl.store(v_row_ptr + r, 0.0)
        return
    v_new = b2_f * v_prev + one_m_beta2 * (sum_g2 * inv_cols)
    tl.store(v_row_ptr + r, v_new)
    inv_den = nv_div_rn(1.0, nv_sqrt_rn(tl.maximum(v_new, 0.0), NV_NOFTZ_PTX) * inv_sbc2_f + eps_f, NV_NOFTZ_PTX)  # fmt: skip
    # Pass 2: block-128 symmetric INT8 / packed 4-bit first moment m + decoupled weight decay.
    decay_step = lr_f * wd_f
    pairs_per_row = (cols_64 + 1) // 2
    offs_half = tl.arange(0, BLOCK_C // 2).to(tl.int64)
    seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64, bitcast=True)
    st_i64 = step_f.to(tl.int64) if CAPTURED_STEP else (tl.zeros((), dtype=tl.int64) + step_counter)
    c2_s = (st_i64 & 0xFFFFFFFF).to(tl.uint32)
    c3_s = ((st_i64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    for b in range(0, n_blk):
        b_64 = tl.zeros((), dtype=tl.int64) + b
        c_offs = b_64 * BLOCK_C + c_local
        mask = c_offs < cols_64
        elem_offs = row_base + c_offs
        half_offs = b_64 * (BLOCK_C // 2) + offs_half
        g_val = tl.load(g_ptr + elem_offs, mask=mask, other=0.0).to(tl.float32)
        w_f32 = tl.load(p_ptr + elem_offs, mask=mask, other=0.0).to(tl.float32)
        if ROW_V_ONLY or is_first_rt:
            m_prev = tl.zeros([BLOCK_C], dtype=tl.float32)
        elif IS_4BIT_M:
            s_prev = tl.load(m_scale_ptr + s_row_base + b_64).to(tl.float32)
            raw = tl.load(m_q_ptr + r * pairs_per_row + half_offs, mask=half_offs < pairs_per_row, other=0).to(tl.int32)
            mq_prev = tl.reshape(tl.join(((raw & 0xF) ^ 0x8) - 0x8, (((raw >> 4) & 0xF) ^ 0x8) - 0x8), (BLOCK_C,)).to(tl.float32)
            m_prev = tl.where(mask, mq_prev * s_prev, 0.0)
        else:
            s_prev = tl.load(m_scale_ptr + s_row_base + b_64).to(tl.float32)
            mq_prev = tl.load(m_q_ptr + elem_offs, mask=mask, other=0).to(tl.float32)
            m_prev = mq_prev * s_prev
        m_new = g_val if ROW_V_ONLY else (b1_f * m_prev + one_m_beta1 * g_val)
        upd = (m_new * inv_bc1_f) * inv_den
        w_dec = w_f32 - decay_step * w_f32
        w_out = tl.where(lr_f != 0.0, w_dec - lr_f * upd, w_dec)
        if IS_BF16_P and USE_BF16_SR:
            pair_base = r * pairs_per_row + b_64 * (BLOCK_C // 2)
            base_lo = (pair_base & 0xFFFFFFFF).to(tl.uint32)
            c0_v = base_lo + offs_half.to(tl.uint32)
            c1_s = ((pair_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
            r0, _r1, _r2, _r3 = _philox4x32_scalar_hi(
                seed_u64, c0_v, c1_s, c2_s, c3_s, N_ROUNDS=PHILOX_ROUNDS, VEC_LEN=BLOCK_C // 2
            )
            u0 = r0.to(tl.uint32, bitcast=True)
            if base_lo > (0xFFFFFFFF - (BLOCK_C // 2)):
                r0_hi, _a, _b, _c = _philox4x32_scalar_hi(seed_u64, c0_v, c1_s + 1, c2_s, c3_s, N_ROUNDS=PHILOX_ROUNDS, VEC_LEN=BLOCK_C // 2)  # fmt: skip
                u0 = tl.where(c0_v < offs_half.to(tl.uint32), r0_hi.to(tl.uint32, bitcast=True), u0)
            r16 = tl.reshape(tl.join(u0 & 0xFFFF, (u0 >> 16) & 0xFFFF), (BLOCK_C,))
            w_sr = _fp32_to_bf16_sr_u16_triton(w_out, r16)
            tl.store(p_ptr + elem_offs, w_sr.to(tl.bfloat16), mask=mask)
        elif IS_BF16_P:
            tl.store(p_ptr + elem_offs, w_out.to(tl.bfloat16), mask=mask)
        else:
            tl.store(p_ptr + elem_offs, w_out.to(tl.float32), mask=mask)
        if not ROW_V_ONLY:
            abs_m = tl.where(mask, tl.abs(m_new), 0.0)
            amax = tl.max(abs_m, axis=0)
            is_zero = amax == 0.0
            s_new = tl.where(is_zero, 0.0, tl.maximum(amax * inv_qmax_f, 1e-35))
            s_div = tl.where(is_zero, 1.0, s_new)
            scaled = tl.minimum(tl.maximum(nv_div_rn(m_new, s_div, NV_NOFTZ_PTX), -qmax_f), qmax_f)
            q_f = tl.where(scaled >= 0.0, nv_floor(scaled + 0.5, NV_NOFTZ_PTX), nv_ceil(scaled - 0.5, NV_NOFTZ_PTX))  # fmt: skip
            if IS_4BIT_M:
                q_lo, q_hi = tl.split(tl.reshape(tl.where(is_zero | (~mask), 0, q_f.to(tl.int32)), (BLOCK_C // 2, 2)))
                byte_u = (q_lo & 0xF) | ((q_hi & 0xF) << 4)
                tl.store(m_q_ptr + r * pairs_per_row + half_offs, ((byte_u ^ 0x80) - 0x80).to(tl.int8), mask=half_offs < pairs_per_row)
            else:
                q_i8 = tl.where(is_zero, 0, q_f.to(tl.int32)).to(tl.int8)
                tl.store(m_q_ptr + elem_offs, q_i8, mask=mask)
            tl.store(m_scale_ptr + s_row_base + b_64, s_new.to(tl.float32))
def _canonical_sum_g2_eager(g2d: torch.Tensor, block_c: int = EMB_ROWV_BLOCK_C) -> torch.Tensor:
    """Bit-exact CPU/eager dual of 6-level tree + 9-slot binary carry-stack `sum_g2`."""
    v_dim, d_dim = int(g2d.shape[0]), int(g2d.shape[1])
    n_blk = (d_dim + block_c - 1) // block_c
    s = (F.pad(g2d, (0, n_blk * block_c - d_dim)) if n_blk * block_c != d_dim else g2d)
    s = (s * s).view(v_dim, n_blk, block_c)
    while s.shape[-1] > 1:
        s = s.view(v_dim, n_blk, -1, 2)
        s = s[..., 0] + s[..., 1]
    slots = [torch.zeros((v_dim,), dtype=torch.float32, device=g2d.device) for _ in range(9)]
    for b in range(n_blk):
        c_sum = s[..., 0][:, b]
        for k in range(8):
            if (b & (1 << k)) == 0:
                slots[k], c_sum = c_sum, None  # type: ignore[assignment]
                break
            c_sum, slots[k] = slots[k] + c_sum, torch.zeros_like(c_sum)
        if c_sum is not None:
            slots[8] = slots[8] + c_sum
    return ((((((((slots[0] + slots[1]) + slots[2]) + slots[3]) + slots[4]) + slots[5]) + slots[6]) + slots[7]) + slots[8])


def step_emb_rowv_int8_m_eager(
    p: torch.Tensor, g: torch.Tensor, st: dict[str, Any], *,
    lr: float | torch.Tensor, beta1: float, beta2: float, eps: float, weight_decay: float,
    capturable: bool = False, block_c: int = EMB_ROWV_BLOCK_C, lr_scale: torch.Tensor | None = None,
    base_seed: int = 0, philox_rounds: int = DEFAULT_PHILOX_ROUNDS, use_bf16_sr: bool = False,
    mode: str = "row_v_int8_m", is_lm_head: bool = False, scale_format: str = "fp32",
) -> None:
    """Exact CPU/eager parity reference for `_emb_row_v_fp32_m_int8_kernel` with `lr_scale` guard."""
    canon = validate_emb_rowv_mode(mode, is_lm_head=is_lm_head, scale_format=scale_format, block_c=block_c)
    is_4bit, is_row_v_only = canon == "row_v_4bit_m_fp32s", canon == "row_v_only"
    dev, v_dim = p.device, int(p.shape[0])
    d_dim = p.numel() // v_dim
    n_blk = (d_dim + block_c - 1) // block_c
    pad, eff_b1 = n_blk * block_c - d_dim, (0.0 if is_row_v_only else float(beta1))
    v_row = st["v_row"]
    m_q: torch.Tensor | None = None if is_row_v_only else st["m_q_i8"]
    m_scale: torch.Tensor | None = None if is_row_v_only else st["m_scale_i8"]
    if m_q is not None and tuple(m_q.shape) != (v_dim, (d_dim + 1) // 2 if is_4bit else d_dim):
        raise ValueError(f"{canon} expects m_q_i8 shape {(v_dim, (d_dim + 1) // 2 if is_4bit else d_dim)}, got {tuple(m_q.shape)}")
    lr_base = (
        lr.to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=dev)
    )
    use_tensor_step = capturable or (lr_scale is not None) or isinstance(lr, torch.Tensor) or is_xla_device(dev)  # fmt: skip
    if lr_scale is not None:
        ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
        eff_lr = lr_base * ls_f
        do_step_t = torch.isfinite(ls_f) & (ls_f > 0.0) & torch.isfinite(eff_lr) & (eff_lr >= 0.0)
    else:
        eff_lr = lr_base
        do_step_t = torch.isfinite(eff_lr) & (eff_lr >= 0.0)
    if use_tensor_step:
        prev_raw = st["step"]
        step_t = (
            prev_raw.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(prev_raw, torch.Tensor)
            else torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        )
        st["step"] = step_t
        step_t.add_(do_step_t.to(dtype=torch.float32))
        is_first_t = step_t <= 1.5
        bc2 = torch.clamp(1.0 - (float(beta2) ** step_t), min=1e-30)
        inv_bc1: float | torch.Tensor = 1.0 if is_row_v_only else (1.0 / torch.clamp(1.0 - (eff_b1 ** step_t), min=1e-30))
        inv_sqrt_bc2: float | torch.Tensor = torch.rsqrt(bc2)
        is_first_flag = False
    else:
        if not bool(do_step_t.item()):
            return
        prev_step = (
            int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        )
        step_next = prev_step + 1
        st["step"] = step_next
        is_first_flag = step_next == 1
        is_first_t = torch.tensor(is_first_flag, dtype=torch.bool, device=dev)
        bc2_f = 1.0 - (float(beta2) ** step_next)
        inv_bc1 = 1.0 if is_row_v_only else (1.0 / max(1.0 - (eff_b1 ** step_next), 1e-30))
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2_f, 1e-30))
    g2d = g.detach().reshape(v_dim, d_dim).to(dtype=torch.float32)
    w2d = p.detach().reshape(v_dim, d_dim).to(dtype=torch.float32)
    mean_g2 = _canonical_sum_g2_eager(g2d, block_c) * (1.0 / float(d_dim))
    v_prev = torch.where(is_first_t, torch.zeros_like(v_row), v_row)
    v_new = float(beta2) * v_prev + (1.0 - float(beta2)) * mean_g2
    inv_den = 1.0 / (torch.sqrt(torch.clamp(v_new, min=0.0)) * inv_sqrt_bc2 + float(eps))
    if is_first_flag or m_q is None or m_scale is None:
        m_prev = torch.zeros_like(g2d)
    else:
        mq_f = _unpack_i4_nibbles(m_q, d_dim) if is_4bit else m_q.to(dtype=torch.float32)
        mq_pad = F.pad(mq_f, (0, pad)) if pad else mq_f
        m_prev_all = (mq_pad.view(v_dim, n_blk, block_c) * m_scale.view(v_dim, n_blk, 1)).reshape(
            v_dim, n_blk * block_c
        )[:, :d_dim]
        m_prev = torch.where(is_first_t, torch.zeros_like(g2d), m_prev_all)
    m_new = g2d if is_row_v_only else (eff_b1 * m_prev + (1.0 - eff_b1) * g2d)
    upd = (m_new * inv_bc1) * inv_den.view(v_dim, 1)
    w_dec = w2d - (eff_lr * float(weight_decay)) * w2d
    w_out = torch.where(eff_lr != 0.0, w_dec - eff_lr * upd, w_dec)
    # Exact cold-row guard mirrored from Triton kernel (preserves -0.0 / 0x8000 bits & eps=0 NaN).
    max_abs_g = g2d.abs().amax(dim=1)
    if m_scale is None:
        ms_zero = torch.ones((v_dim,), dtype=torch.bool, device=dev)
    else:
        ms_zero = is_first_t if is_first_flag else (is_first_t | (m_scale == 0.0).all(dim=1))
    is_cold_r = (
        (mean_g2 == 0.0) & (max_abs_g == 0.0) & (float(weight_decay) == 0.0)
        & (v_prev == 0.0) & (float(eps) > 0.0) & ms_zero
    )
    if use_bf16_sr and p.dtype == torch.bfloat16:
        pairs_per_row = (d_dim + 1) // 2
        row_ids = torch.arange(v_dim, device=dev, dtype=torch.int64).view(v_dim, 1)
        pair_dt = torch.int32 if is_xla_device(dev) else torch.int64
        pair_c = torch.arange(pairs_per_row, device=dev, dtype=pair_dt).view(1, pairs_per_row)
        st_ctr: int | torch.Tensor = step_t.to(dtype=pair_dt) if use_tensor_step else step_next
        r0, _r1, _r2, _r3 = philox4x32(
            int(base_seed), row_ids * pairs_per_row + pair_c,
            step_counter=st_ctr, n_rounds=int(philox_rounds),
        )
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=-1).reshape(v_dim, -1)[:, :d_dim]
        p_new = fp32_to_bf16_sr_u16(w_out, r16).reshape_as(p)
    else:
        p_new = w_out.to(dtype=p.dtype).reshape_as(p)
    v_new = torch.where(is_cold_r, torch.zeros_like(v_new), v_new)
    p_new = torch.where(
        is_cold_r.view(v_dim, 1), p.reshape(v_dim, d_dim), p_new.reshape(v_dim, d_dim)
    ).reshape_as(p)
    if m_q is not None and m_scale is not None:
        if pad:
            col_mask = (torch.arange(n_blk * block_c, device=dev) < d_dim).view(1, -1)
            m_blk = (F.pad(m_new, (0, pad)) * col_mask).view(v_dim, n_blk, block_c)
        else:
            m_blk = m_new.view(v_dim, n_blk, block_c)
        amax, qmax_f = m_blk.abs().amax(dim=-1), (7.0 if is_4bit else 127.0)
        is_zero = amax == 0.0
        s_new = torch.where(is_zero, torch.zeros_like(amax), torch.clamp(amax * (1.0 / qmax_f), min=1e-35))
        scaled = torch.clamp(m_blk / torch.where(is_zero, torch.ones_like(amax), s_new).view(v_dim, n_blk, 1), -qmax_f, qmax_f)
        q_f = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
        q_vals = torch.where(is_zero.view(v_dim, n_blk, 1), torch.zeros_like(q_f), q_f).reshape(v_dim, n_blk * block_c)[:, :d_dim]
        q_out = _pack_i4_nibbles(q_vals.to(dtype=torch.int32)) if is_4bit else q_vals.to(dtype=torch.int8)
        q_out = torch.where(is_cold_r.view(v_dim, 1), m_q, q_out)
        s_new = torch.where(is_cold_r.view(v_dim, 1), m_scale, s_new.to(dtype=torch.float32))
        m_q.copy_(torch.where(do_step_t, q_out, m_q) if use_tensor_step else q_out)
        m_scale.copy_(torch.where(do_step_t, s_new, m_scale) if use_tensor_step else s_new)
    v_row.copy_(torch.where(do_step_t, v_new, v_row) if use_tensor_step else v_new)
    p.copy_(torch.where(do_step_t, p_new, p) if use_tensor_step else p_new)


def launch_emb_rowv_int8_m_step(
    p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
    lr: float | torch.Tensor, beta1: float, beta2: float, eps: float, weight_decay: float,
    capturable: bool = False, use_triton: bool = True, block_c: int = EMB_ROWV_BLOCK_C,
    lr_scale: torch.Tensor | None = None, base_seed: int = 0,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS, use_bf16_sr: bool = False,
    mode: str = "row_v_int8_m", is_lm_head: bool = False, scale_format: str = "fp32",
) -> str:
    """Launch `_emb_row_v_fp32_m_int8_kernel` on GPU or fall back to exact eager reference."""
    canon = validate_emb_rowv_mode(mode, is_lm_head=is_lm_head, scale_format=scale_format, block_c=block_c)
    is_4bit, is_row_v_only = canon == "row_v_4bit_m_fp32s", canon == "row_v_only"
    tag = "emb_rowv_int8_m" if canon == "row_v_int8_m" else f"emb_{canon}"
    dev = p_local.device
    can_triton = (
        bool(use_triton)
        and TRITON_ZIPSR_AVAILABLE
        and dev.type in ("cuda", "xpu")
        and p_local.ndim >= 2
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and p_local.dtype in (torch.float32, torch.bfloat16)
        and g_local.dtype in (torch.float32, torch.bfloat16)
        and not isinstance(lr, torch.Tensor)
        and (
            lr_scale is None
            or (
                isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
            )
        )
    )
    if not can_triton:
        step_emb_rowv_int8_m_eager(
            p_local, g_local, st, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
            weight_decay=weight_decay, capturable=capturable, block_c=block_c,
            lr_scale=lr_scale, base_seed=base_seed, philox_rounds=philox_rounds,
            use_bf16_sr=use_bf16_sr, mode=canon, is_lm_head=is_lm_head, scale_format=scale_format,
        )
        return f"eager_{tag}"
    v_dim = int(p_local.shape[0])
    d_dim = p_local.numel() // v_dim
    n_blk = (d_dim + block_c - 1) // block_c
    has_lr_scale = lr_scale is not None
    captured_step = bool(capturable or has_lr_scale)
    eff_b1 = 0.0 if is_row_v_only else float(beta1)
    if captured_step:
        prev_raw = st["step"]
        step_t = (
            prev_raw.to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(prev_raw, torch.Tensor)
            else torch.tensor(float(prev_raw), dtype=torch.float32, device=dev)
        )
        st["step"] = step_t
        if has_lr_scale:
            assert lr_scale is not None
            ls_f = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
            lr_f = float(lr) * ls_f
            inc = (torch.isfinite(ls_f) & (ls_f > 0.0) & torch.isfinite(lr_f) & (lr_f >= 0.0)).to(
                dtype=torch.float32
            )
            step_t.add_(inc)
        else:
            lr_s = float(lr)
            if not (math.isfinite(lr_s) and lr_s >= 0.0 and lr_s < 3.4028234663852886e38):
                return f"triton_{tag}"
            step_t.add_(1.0)
        inv_bc1 = 1.0
        inv_sqrt_bc2 = 1.0
        is_first = False
        step_ptr = step_t
    else:
        lr_s = float(lr)
        if not (math.isfinite(lr_s) and lr_s >= 0.0 and lr_s < 3.4028234663852886e38):
            return f"triton_{tag}"
        prev_step = (
            int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        )
        step_next = prev_step + 1
        st["step"] = step_next
        bc2 = 1.0 - (float(beta2) ** step_next)
        inv_bc1 = 1.0 if is_row_v_only else (1.0 / max(1.0 - (eff_b1 ** step_next), 1e-30))
        inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
        is_first = step_next == 1
        step_ptr = st["v_row"]
    lr_scale_ptr = lr_scale if has_lr_scale else st["v_row"]
    is_w64 = (
        dev.type == "cuda"
        and getattr(torch.version, "hip", None) is not None
        and torch.cuda.is_available()
        and getattr(torch.cuda.get_device_properties(dev), "warp_size", 32) == 64
    )
    lk = triton_launch_kwargs(
        dev, num_warps=(1 if is_w64 else 4), num_stages=1, kernel_fn=_emb_row_v_fp32_m_int8_kernel
    )
    _emb_row_v_fp32_m_int8_kernel[(v_dim,)](
        p_local,
        g_local,
        st["v_row"],
        st["v_row"] if is_row_v_only else st["m_q_i8"],
        st["v_row"] if is_row_v_only else st["m_scale_i8"],
        v_dim,
        d_dim,
        n_blk,
        1.0 / float(d_dim),
        float(lr),
        eff_b1,
        1.0 - eff_b1,
        float(beta2),
        1.0 - float(beta2),
        inv_bc1,
        inv_sqrt_bc2,
        float(eps),
        float(weight_decay),
        lr_scale_ptr,
        step_ptr,
        to_signed_i64(int(base_seed)),
        0 if captured_step else int(step_next),
        IS_FIRST=is_first,
        IS_BF16_P=(p_local.dtype == torch.bfloat16),
        IS_BF16_G=(g_local.dtype == torch.bfloat16),
        BLOCK_C=block_c,
        HAS_LR_SCALE=has_lr_scale,
        CAPTURED_STEP=captured_step,
        USE_BF16_SR=bool(use_bf16_sr and p_local.dtype == torch.bfloat16),
        PHILOX_ROUNDS=int(philox_rounds),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
        IS_4BIT_M=is_4bit,
        ROW_V_ONLY=is_row_v_only,
        **lk,
    )
    return f"triton_{tag}"


register_emb_rowv_ops(init_emb_rowv_state, launch_emb_rowv_int8_m_step)
__all__ = [
    "EMB_ROWV_BLOCK_C",
    "EMB_ROWV_UE8M0_Q4_FORBIDDEN_ERR",
    "EMB_STATE_MODE_ALIASES",
    "RLVR_PRESET_DEFAULTS",
    "SUPPORTED_EMB_STATE_MODES",
    "SUPPORTED_PRESETS",
    "_emb_row_v_fp32_m_int8_kernel",
    "init_emb_rowv_state",
    "launch_emb_rowv_int8_m_step",
    "normalize_emb_state_mode",
    "resolve_preset",
    "step_emb_rowv_int8_m_eager",
    "validate_emb_rowv_mode",
]
