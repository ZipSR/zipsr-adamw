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


def _emb_rowv_eager_sched(
    st: dict[str, Any], dev: torch.device, cfg: dict[str, Any]
) -> dict[str, Any] | None:
    lr_b = (
        cfg["lr"].to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(cfg["lr"], torch.Tensor)
        else torch.tensor(float(cfg["lr"]), dtype=torch.float32, device=dev)
    )
    if cfg["lr_scale"] is not None:
        ls = cfg["lr_scale"].to(device=dev, dtype=torch.float32).reshape(())
        eff_lr = lr_b * ls
        do_t = torch.isfinite(ls) & (ls > 0.0) & torch.isfinite(eff_lr) & (eff_lr >= 0.0)
    else:
        eff_lr = lr_b
        do_t = torch.isfinite(lr_b) & (lr_b >= 0.0)
    if cfg["cap"] or (cfg["lr_scale"] is not None) or isinstance(cfg["lr"], torch.Tensor) or is_xla_device(dev):
        st_t = (
            st["step"].to(device=dev, dtype=torch.float32).reshape(())
            if isinstance(st["step"], torch.Tensor)
            else torch.tensor(float(st["step"]), dtype=torch.float32, device=dev)
        )
        st["step"] = st_t
        st_t.add_(do_t.to(dtype=torch.float32))
        ib1: float | torch.Tensor = (
            1.0
            if cfg["rvo"]
            else (1.0 / torch.clamp(1.0 - (cfg["eff_b1"] ** st_t), min=1e-30))
        )
        return {
            "use_ts": True,
            "eff_lr": eff_lr,
            "do_t": do_t,
            "is_first_t": st_t <= 1.5,
            "is_first_flag": False,
            "ib1": ib1,
            "ib2": torch.rsqrt(torch.clamp(1.0 - (float(cfg["b2"]) ** st_t), min=1e-30)),
            "step_val": st_t,
        }
    if not bool(do_t.item()):
        return None
    step_next = (
        int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    ) + 1
    st["step"] = step_next
    return {
        "use_ts": False,
        "eff_lr": eff_lr,
        "do_t": do_t,
        "is_first_t": torch.tensor(step_next == 1, dtype=torch.bool, device=dev),
        "is_first_flag": step_next == 1,
        "ib1": 1.0 if cfg["rvo"] else (1.0 / max(1.0 - (cfg["eff_b1"] ** step_next), 1e-30)),
        "ib2": 1.0 / math.sqrt(max(1.0 - (float(cfg["b2"]) ** step_next), 1e-30)),
        "step_val": step_next,
    }


def _emb_rowv_eager_m_prev(
    g2d: torch.Tensor,
    st: dict[str, Any],
    geom: tuple[int, ...],
    sc: dict[str, Any],
    cfg: dict[str, Any],
) -> torch.Tensor:
    v_dim, d_dim, n_blk, pad = geom
    if sc["is_first_flag"] or cfg["rvo"]:
        return torch.zeros_like(g2d)
    mq_f = (
        _unpack_i4_nibbles(st["m_q_i8"], d_dim)
        if cfg["is_4bit"]
        else st["m_q_i8"].to(dtype=torch.float32)
    )
    mq_pad = F.pad(mq_f, (0, pad)) if pad else mq_f
    m_scaled = mq_pad.view(v_dim, n_blk, cfg["bc"]) * st["m_scale_i8"].view(v_dim, n_blk, 1)
    m_all = m_scaled.reshape(v_dim, n_blk * cfg["bc"])[:, :d_dim]
    return torch.where(sc["is_first_t"], torch.zeros_like(g2d), m_all)


def _emb_rowv_eager_update_p(
    p: torch.Tensor,
    w_out: torch.Tensor,
    sc: dict[str, Any],
    cfg: dict[str, Any],
    geom: tuple[int, ...],
) -> torch.Tensor:
    v_dim, d_dim = geom[0], geom[1]
    if not (cfg["sr"] and p.dtype == torch.bfloat16):
        return w_out.to(dtype=p.dtype).reshape_as(p)
    ppr = (d_dim + 1) // 2
    dev = p.device
    pair_dt = torch.int32 if is_xla_device(dev) else torch.int64
    rids = torch.arange(v_dim, device=dev, dtype=torch.int64).view(v_dim, 1)
    pc = torch.arange(ppr, device=dev, dtype=pair_dt).view(1, ppr)
    st_c: int | torch.Tensor = sc["step_val"].to(dtype=pair_dt) if sc["use_ts"] else sc["step_val"]
    r0 = philox4x32(
        int(cfg["seed"]), rids * ppr + pc, step_counter=st_c, n_rounds=int(cfg["rounds"])
    )[0]
    r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=-1).reshape(v_dim, -1)[:, :d_dim]
    return fp32_to_bf16_sr_u16(w_out, r16).reshape_as(p)


def _pad_emb_m_blocks(m_new: torch.Tensor, bc: int, geom: tuple[int, ...]) -> torch.Tensor:
    if not geom[3]:
        return m_new.view(geom[0], geom[2], bc)
    cm = (torch.arange(geom[2] * bc, device=m_new.device) < geom[1]).view(1, -1)
    return (F.pad(m_new, (0, geom[3])) * cm).view(geom[0], geom[2], bc)


def _quant_emb_m_codes(
    m_new: torch.Tensor,
    is_4bit: bool,
    bc: int,
    geom: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    m_blk = _pad_emb_m_blocks(m_new, bc, geom)
    amax = m_blk.abs().amax(dim=-1)
    qmax = 7.0 if is_4bit else 127.0
    is_z = amax == 0.0
    s_new = torch.where(
        is_z, torch.zeros_like(amax), torch.clamp(amax * (1.0 / qmax), min=1e-35)
    )
    scaled = torch.clamp(
        m_blk / torch.where(is_z, torch.ones_like(amax), s_new).view(geom[0], geom[2], 1),
        -qmax,
        qmax,
    )
    q_f = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
    q_2d = (
        torch.where(is_z.view(geom[0], geom[2], 1), torch.zeros_like(q_f), q_f)
        .reshape(geom[0], geom[2] * bc)[:, : geom[1]]
    )
    q_out = _pack_i4_nibbles(q_2d.to(dtype=torch.int32)) if is_4bit else q_2d.to(dtype=torch.int8)
    return q_out, s_new.to(dtype=torch.float32)


def _emb_rowv_eager_quant_m(
    m_new: torch.Tensor,
    st: dict[str, Any],
    is_cold: torch.Tensor,
    sc: dict[str, Any],
    cfg: dict[str, Any],
    geom: tuple[int, ...],
) -> None:
    q_raw, s_raw = _quant_emb_m_codes(m_new, cfg["is_4bit"], cfg["bc"], geom)
    cold_v = is_cold.view(geom[0], 1)
    q_out = torch.where(cold_v, st["m_q_i8"], q_raw)
    s_out = torch.where(cold_v, st["m_scale_i8"], s_raw)
    st["m_q_i8"].copy_(torch.where(sc["do_t"], q_out, st["m_q_i8"]) if sc["use_ts"] else q_out)
    st["m_scale_i8"].copy_(
        torch.where(sc["do_t"], s_out, st["m_scale_i8"]) if sc["use_ts"] else s_out
    )


def _emb_rowv_cold_mask(
    g2d: torch.Tensor,
    mean_g2: torch.Tensor,
    v_prev: torch.Tensor,
    st: dict[str, Any],
    sc: dict[str, Any],
    cfg: dict[str, Any],
) -> torch.Tensor:
    if cfg["rvo"]:
        ms_z = torch.ones((int(g2d.shape[0]),), dtype=torch.bool, device=g2d.device)
    elif sc["is_first_flag"]:
        ms_z = sc["is_first_t"]
    else:
        ms_z = sc["is_first_t"] | (st["m_scale_i8"] == 0.0).all(dim=1)
    return (
        (mean_g2 == 0.0)
        & (g2d.abs().amax(dim=1) == 0.0)
        & (float(cfg["wd"]) == 0.0)
        & (v_prev == 0.0)
        & (float(cfg["eps"]) > 0.0)
        & ms_z
    )


def _emb_rowv_eager_moments(
    g2d: torch.Tensor,
    st: dict[str, Any],
    geom: tuple[int, ...],
    sc: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean_g2 = _canonical_sum_g2_eager(g2d, cfg["bc"]) * (1.0 / float(geom[1]))
    v_prev = torch.where(sc["is_first_t"], torch.zeros_like(st["v_row"]), st["v_row"])
    v_new = float(cfg["b2"]) * v_prev + (1.0 - float(cfg["b2"])) * mean_g2
    inv_den = 1.0 / (torch.sqrt(torch.clamp(v_new, min=0.0)) * sc["ib2"] + float(cfg["eps"]))
    m_new = (
        g2d
        if cfg["rvo"]
        else cfg["eff_b1"] * _emb_rowv_eager_m_prev(g2d, st, geom, sc, cfg)
        + (1.0 - cfg["eff_b1"]) * g2d
    )
    return m_new, v_new, inv_den, v_prev, mean_g2


def _emb_rowv_eager_step_body(
    p: torch.Tensor,
    g: torch.Tensor,
    st: dict[str, Any],
    geom: tuple[int, ...],
    sc: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    g2d = g.detach().reshape(geom[0], geom[1]).to(dtype=torch.float32)
    mom = _emb_rowv_eager_moments(g2d, st, geom, sc, cfg)
    w2d = p.detach().reshape(geom[0], geom[1]).to(dtype=torch.float32)
    w_dec = w2d - (sc["eff_lr"] * float(cfg["wd"])) * w2d
    w_out = torch.where(
        sc["eff_lr"] != 0.0,
        w_dec - sc["eff_lr"] * ((mom[0] * sc["ib1"]) * mom[2].view(geom[0], 1)),
        w_dec,
    )
    is_cold = _emb_rowv_cold_mask(g2d, mom[4], mom[3], st, sc, cfg)
    p_new = torch.where(
        is_cold.view(geom[0], 1),
        p.reshape(geom[0], geom[1]),
        _emb_rowv_eager_update_p(p, w_out, sc, cfg, geom).reshape(geom[0], geom[1]),
    ).reshape_as(p)
    if not cfg["rvo"]:
        _emb_rowv_eager_quant_m(mom[0], st, is_cold, sc, cfg, geom)
    v_out = torch.where(is_cold, torch.zeros_like(mom[1]), mom[1])
    st["v_row"].copy_(torch.where(sc["do_t"], v_out, st["v_row"]) if sc["use_ts"] else v_out)
    p.copy_(torch.where(sc["do_t"], p_new, p) if sc["use_ts"] else p_new)


def step_emb_rowv_int8_m_eager(
    p: torch.Tensor, g: torch.Tensor, st: dict[str, Any], *,
    lr: float | torch.Tensor, beta1: float, beta2: float, eps: float, weight_decay: float,
    capturable: bool = False, block_c: int = EMB_ROWV_BLOCK_C, lr_scale: torch.Tensor | None = None,
    base_seed: int = 0, philox_rounds: int = DEFAULT_PHILOX_ROUNDS, use_bf16_sr: bool = False,
    mode: str = "row_v_int8_m", is_lm_head: bool = False, scale_format: str = "fp32",
) -> None:
    """Exact CPU/eager parity reference for `_emb_row_v_fp32_m_int8_kernel` with `lr_scale` guard."""
    canon = validate_emb_rowv_mode(mode, is_lm_head=is_lm_head, scale_format=scale_format, block_c=block_c)
    v_dim, d_dim = int(p.shape[0]), p.numel() // int(p.shape[0])
    n_blk = (d_dim + block_c - 1) // block_c
    cfg = {
        "lr": lr, "b2": beta2, "eps": eps, "wd": weight_decay, "cap": capturable,
        "bc": block_c, "lr_scale": lr_scale, "seed": base_seed, "rounds": philox_rounds,
        "sr": use_bf16_sr, "is_4bit": canon == "row_v_4bit_m_fp32s",
        "rvo": canon == "row_v_only", "eff_b1": 0.0 if canon == "row_v_only" else float(beta1),
    }
    exp_cols = (d_dim + 1) // 2 if cfg["is_4bit"] else d_dim
    if not cfg["rvo"] and tuple(st["m_q_i8"].shape) != (v_dim, exp_cols):
        raise ValueError(f"{canon} expects m_q_i8 shape {(v_dim, exp_cols)}, got {tuple(st['m_q_i8'].shape)}")
    sc = _emb_rowv_eager_sched(st, p.device, cfg)
    if sc is not None:
        _emb_rowv_eager_step_body(p, g, st, (v_dim, d_dim, n_blk, n_blk * block_c - d_dim), sc, cfg)


def _emb_rowv_triton_sched(
    st: dict[str, Any], dev: torch.device, lr: float | torch.Tensor,
    eff_b1: float, beta2: float, capturable: bool, lr_scale: torch.Tensor | None, rvo: bool,
) -> tuple[Any, ...] | None:
    if capturable or (lr_scale is not None):
        prev = st["step"]
        st_t = prev.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(prev, torch.Tensor) else torch.tensor(float(prev), dtype=torch.float32, device=dev)
        st["step"] = st_t
        if lr_scale is not None:
            ls = lr_scale.to(device=dev, dtype=torch.float32).reshape(())
            lr_f = float(lr) * ls
            st_t.add_((torch.isfinite(ls) & (ls > 0.0) & torch.isfinite(lr_f) & (lr_f >= 0.0)).to(dtype=torch.float32))
        elif not (math.isfinite(float(lr)) and 0.0 <= float(lr) < 3.4028234663852886e38):
            return None
        else:
            st_t.add_(1.0)
        return True, 1.0, 1.0, False, st_t, 0
    if not (math.isfinite(float(lr)) and 0.0 <= float(lr) < 3.4028234663852886e38):
        return None
    step_next = (int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])) + 1
    st["step"] = step_next
    ib1 = 1.0 if rvo else (1.0 / max(1.0 - (eff_b1 ** step_next), 1e-30))
    return False, ib1, 1.0 / math.sqrt(max(1.0 - (float(beta2) ** step_next), 1e-30)), step_next == 1, st["v_row"], step_next


def _emb_rowv_is_w64(dev: torch.device) -> bool:
    return (
        dev.type == "cuda" and getattr(torch.version, "hip", None) is not None
        and torch.cuda.is_available() and getattr(torch.cuda.get_device_properties(dev), "warp_size", 32) == 64
    )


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
    rvo, tag, dev = canon == "row_v_only", ("emb_rowv_int8_m" if canon == "row_v_int8_m" else f"emb_{canon}"), p_local.device
    can_triton = (
        bool(use_triton) and TRITON_ZIPSR_AVAILABLE and dev.type in ("cuda", "xpu")
        and p_local.ndim >= 2 and p_local.is_contiguous() and g_local.is_contiguous()
        and p_local.dtype in (torch.float32, torch.bfloat16) and g_local.dtype in (torch.float32, torch.bfloat16)
        and not isinstance(lr, torch.Tensor)
        and (lr_scale is None or (isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev))
    )
    if not can_triton:
        step_emb_rowv_int8_m_eager(
            p_local, g_local, st, lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay,
            capturable=capturable, block_c=block_c, lr_scale=lr_scale, base_seed=base_seed,
            philox_rounds=philox_rounds, use_bf16_sr=use_bf16_sr, mode=canon,
            is_lm_head=is_lm_head, scale_format=scale_format,
        )
        return f"eager_{tag}"
    eff_b1 = 0.0 if rvo else float(beta1)
    sc = _emb_rowv_triton_sched(st, dev, lr, eff_b1, beta2, capturable, lr_scale, rvo)
    if sc is None:
        return f"triton_{tag}"
    v_dim, d_dim = int(p_local.shape[0]), p_local.numel() // int(p_local.shape[0])
    lk = triton_launch_kwargs(dev, num_warps=(2 if _emb_rowv_is_w64(dev) else 4), num_stages=1, kernel_fn=_emb_row_v_fp32_m_int8_kernel, disable_hip_fp_fusion=True)
    _emb_row_v_fp32_m_int8_kernel[(v_dim,)](
        p_local, g_local, st["v_row"], st["v_row"] if rvo else st["m_q_i8"],
        st["v_row"] if rvo else st["m_scale_i8"], v_dim, d_dim, (d_dim + block_c - 1) // block_c,
        1.0 / float(d_dim), float(lr), eff_b1, 1.0 - eff_b1, float(beta2), 1.0 - float(beta2),
        sc[1], sc[2], float(eps), float(weight_decay), lr_scale if lr_scale is not None else st["v_row"],
        sc[4], to_signed_i64(int(base_seed)), int(sc[5]),
        IS_FIRST=sc[3], IS_BF16_P=(p_local.dtype == torch.bfloat16), IS_BF16_G=(g_local.dtype == torch.bfloat16),
        BLOCK_C=block_c, HAS_LR_SCALE=(lr_scale is not None), CAPTURED_STEP=sc[0],
        USE_BF16_SR=bool(use_bf16_sr and p_local.dtype == torch.bfloat16),
        PHILOX_ROUNDS=int(philox_rounds), NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
        IS_4BIT_M=(canon == "row_v_4bit_m_fp32s"), ROW_V_ONLY=rvo, **lk,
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
