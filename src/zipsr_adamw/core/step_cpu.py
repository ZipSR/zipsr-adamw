# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure PyTorch CPU/eager step math and writeback policies for `ZipSRAdamW`."""
from __future__ import annotations
from typing import Any
import torch
from ..quant import (
    DYN4_LEVELS_TUPLE, FP32_MAX, GUARDED_ABSMAX_EPS,
    WEIGHT_MODE_BF16_RTN_ECO050, WEIGHT_MODE_FP32_MASTER,
    dequantize_table_block128, dyn4_sr_prob_and_quant_nodiv, m_codebook_levels,
    make_codebook_tensor, pack_uint4, philox4x32, quantize_m_rtn_codes, quantize_m_sr_codes,
)
from .primitives import is_xla_device, unwrap_local
from .step_cpu_common import (
    apply_cautious_block128, compute_writeback_flat, is_zero_lr as is_zero_lr, resolve_cpu_step_schedule,
)
from .step_dirty import validate_fsdp2_global_offset_layout, write_p_with_dirty_bitmap

def writeback_bf16_policy(
    p_local: torch.Tensor, w_flat: torch.Tensor, upd: torch.Tensor, m_new: torch.Tensor,
    g_flat: torch.Tensor, den: torch.Tensor, st: dict[str, Any], *,
    lr_f: float | torch.Tensor, bc1: float | torch.Tensor, decay: float | torch.Tensor,
    eff_mode: int, base_seed: int, step_counter: int | torch.Tensor, philox_rounds: int,
    eco_ef_gain: float, eco_ef_cap: float, lr_sc_dev: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply mode-specific weight writeback (FP32 master / BF16 SR / Kahan / bounded ECO)."""
    keep_mask = (torch.isfinite(lr_sc_dev) & (lr_sc_dev > 0.0)) if lr_sc_dev is not None else None
    w_out, m_out = compute_writeback_flat(
        w_flat, upd, m_new, g_flat, den, st, out_dt=p_local.dtype, lr_f=lr_f, bc1=bc1,
        decay=decay, eff_mode=eff_mode, r0=None, base_seed=base_seed, step_counter=step_counter,
        philox_rounds=philox_rounds, eco_gain=eco_ef_gain, eco_cap=eco_ef_cap, valid_lr=keep_mask,
    )
    if eff_mode == 2 and not isinstance(lr_f, torch.Tensor) and float(lr_f) == 0.0 and float(decay) == 1.0:
        return m_out
    w_v = w_out.view_as(p_local)
    p_local.copy_(torch.where(keep_mask, w_v, p_local) if keep_mask is not None else w_v)
    return m_out

def step_fp32_state_param(
    p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
    lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float,
    capturable: bool, use_cautious: bool, eff_mode: int, block_size: int,
    philox_rounds: int, eco_ef_gain: float, eco_ef_cap: float, base_seed: int = 0,
    lr_scale: torch.Tensor | None = None, cautious_max_scale: float | None = None,
) -> None:
    """Execute one AdamW step for an FP32-state parameter."""
    sched = resolve_cpu_step_schedule(lr, lr_scale, st, b1=b1, b2=b2, dev=p_local.device, capturable=capturable)
    if sched is None:
        return
    _use_ts, lr_t, valid_lr_sc, bc1, _bc2, inv_bc1, inv_sqrt_bc2, _is_first, step_counter = sched
    m, v = unwrap_local(st["exp_avg"]), unwrap_local(st["exp_avg_sq"])
    g_f32 = g_local.to(dtype=torch.float32)
    if valid_lr_sc is not None:
        m.copy_(torch.where(valid_lr_sc, b1 * m + (1.0 - b1) * g_f32, m))
        v.copy_(torch.where(valid_lr_sc, b2 * v + (1.0 - b2) * (g_f32 * g_f32), v))
    else:
        m.mul_(b1).add_(g_f32, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(g_f32, g_f32, value=1.0 - b2)
    den = torch.sqrt(torch.clamp(v, min=0.0)) * inv_sqrt_bc2 + eps
    upd = (m * inv_bc1) / den
    if use_cautious and upd.numel() > 0:
        upd = apply_cautious_block128(
            upd.reshape(-1), m.reshape(-1), g_f32.reshape(-1),
            block_size=block_size, cautious_max_scale=cautious_max_scale,
        ).view_as(upd)
    decay: float | torch.Tensor = 1.0 - lr_t * wd
    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        w = p_local.to(dtype=torch.float32) * decay if wd != 0.0 else p_local.to(dtype=torch.float32)
        w = torch.where(lr_t != 0.0, w - lr_t * upd, w) if isinstance(lr_t, torch.Tensor) else ((w - lr_t * upd) if float(lr_t) != 0.0 else w)
        w_out = w.to(dtype=p_local.dtype)
        p_local.copy_(torch.where(valid_lr_sc, w_out, p_local) if valid_lr_sc is not None else w_out)
        return
    m_store = writeback_bf16_policy(
        p_local, p_local.reshape(-1).to(dtype=torch.float32), upd.reshape(-1), m.reshape(-1),
        g_f32.reshape(-1), den.reshape(-1), st, lr_f=lr_t, bc1=bc1, decay=decay,
        eff_mode=eff_mode, base_seed=base_seed, step_counter=step_counter,
        philox_rounds=philox_rounds, eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap,
        lr_sc_dev=valid_lr_sc.to(dtype=torch.float32) if valid_lr_sc is not None else None,
    )
    if eff_mode == WEIGHT_MODE_BF16_RTN_ECO050:
        m.copy_(m_store.view_as(m))

def step_quant_cpu_or_eager(
    p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
    lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float, base_seed: int,
    capturable: bool, use_cautious: bool, eff_mode: int, state_format: str, block_size: int,
    philox_rounds: int, m_nf4_sr: bool, eco_ef_gain: float, eco_ef_cap: float,
    lr_scale: torch.Tensor | None = None, m_codebook: str = "nf4",
    cautious_max_scale: float | None = None, global_elem_offset: int = 0,
    in_place_donated: bool = True, skip_zero_dirty_store: bool = False,
    dirty_bitmap: torch.Tensor | None = None,
) -> None:
    """Execute one quantized 4-bit ZipSR-AdamW step using PyTorch CPU/eager ops."""
    if not in_place_donated and skip_zero_dirty_store:
        raise ValueError("skip_zero_dirty_store=True requires in_place_donated=True.")
    if str(m_codebook) == "dyn_signed" and m_nf4_sr:
        raise ValueError("m_codebook='dyn_signed' rejects m_nf4_sr=True (asymmetric -0.8875).")
    g_blk_off = validate_fsdp2_global_offset_layout(p_local, global_elem_offset, block_size=block_size) if int(global_elem_offset) else 0
    numel, n_blk, dev = p_local.numel(), p_local.numel() // block_size, p_local.device
    sched = resolve_cpu_step_schedule(lr, lr_scale, st, b1=b1, b2=b2, dev=dev, capturable=capturable)
    if sched is None:
        return
    use_ts, lr_f, valid_lr_sc, bc1, _bc2, inv_bc1, inv_sqrt_bc2, is_first_step, step_counter = sched
    if state_format == "subclass":
        from .state_subclass import is_zipsr_state_4bit
        m_obj, v_obj = unwrap_local(st["exp_avg"]), unwrap_local(st["exp_avg_sq"])
        if not is_zipsr_state_4bit(m_obj) or not is_zipsr_state_4bit(v_obj):
            raise TypeError("state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq")
        m_q, m_scale, v_q, v_scale = m_obj.codes, m_obj.scale, v_obj.codes, v_obj.scale
    else:
        m_q, m_scale, v_q, v_scale = st["m_q"], st["m_scale"], st["v_q"], st["v_scale"]
    w_flat, g_flat = p_local.reshape(-1).to(dtype=torch.float32), g_local.reshape(-1).to(dtype=torch.float32)
    if is_first_step:
        m_prev, v_prev = torch.zeros_like(w_flat), torch.zeros_like(w_flat)
    else:
        nf4_tbl = make_codebook_tensor(m_codebook_levels(m_codebook), dev)
        dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
        m_prev = dequantize_table_block128(m_q, m_scale, nf4_tbl, numel, block_size=block_size)
        v_prev = dequantize_table_block128(v_q, v_scale, dyn4_tbl, numel, block_size=block_size)
        if use_ts:
            keep_m = 1.0 - (st["step"] <= 1.5).to(dtype=torch.float32)
            m_prev, v_prev = m_prev * keep_m, v_prev * keep_m
    m_new = b1 * m_prev + (1.0 - b1) * g_flat
    v_new = b2 * v_prev + (1.0 - b2) * (g_flat * g_flat)
    if valid_lr_sc is not None:
        m_new, v_new = torch.where(valid_lr_sc, m_new, m_prev), torch.where(valid_lr_sc, v_new, v_prev)
    v_pos = torch.clamp(v_new, min=0.0)
    sqrt_v_bc2 = torch.sqrt(v_pos) * inv_sqrt_bc2
    den = sqrt_v_bc2 + eps
    inv_den = 1.0 / den
    upd = (m_new * inv_bc1) * inv_den
    if use_cautious:
        upd = apply_cautious_block128(upd, m_new, g_flat, block_size=block_size, cautious_max_scale=cautious_max_scale)
    po = torch.arange(numel // 2, device=dev, dtype=(torch.int32 if is_xla_device(dev) else torch.int64)) + (g_blk_off * (block_size // 2))
    r0, r1, r2, r3 = philox4x32(base_seed, po, step_counter=step_counter, n_rounds=philox_rounds)
    w_out, m_store = compute_writeback_flat(
        w_flat, upd, m_new, g_flat, den, st, out_dt=p_local.dtype, lr_f=lr_f, bc1=bc1,
        decay=1.0 - lr_f * wd, eff_mode=eff_mode, r0=r0, base_seed=base_seed,
        step_counter=step_counter, philox_rounds=philox_rounds, eco_gain=eco_ef_gain,
        eco_cap=eco_ef_cap, valid_lr=valid_lr_sc,
    )
    write_p_with_dirty_bitmap(
        p_local, torch.where(valid_lr_sc, w_out.view_as(p_local), p_local) if valid_lr_sc is not None else w_out.view_as(p_local),
        n_blk, block_size, in_place_donated=in_place_donated,
        skip_zero_dirty_store=skip_zero_dirty_store, dirty_bitmap=dirty_bitmap,
    )
    m_2d, v_2d = m_store.view(n_blk, block_size), v_pos.view(n_blk, block_size)
    m_sc_new = torch.clamp(m_2d.abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    v_sc_new = torch.clamp(v_2d.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    scale_sqrt_bc2 = (torch.sqrt(v_sc_new) * inv_sqrt_bc2).view(n_blk, 1)
    if m_nf4_sr:
        um = torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1).reshape(n_blk, block_size).to(dtype=torch.float32) * 1.52587890625e-05
        q_m = quantize_m_sr_codes(m_2d, (1.0 / m_sc_new).view(n_blk, 1), um, m_codebook)
    else:
        q_m = quantize_m_rtn_codes(m_2d, (1.0 / m_sc_new).view(n_blk, 1), m_codebook)
    uv = torch.stack(((r1 >> 8) & 0xFFFFFF, (r2 >> 8) & 0xFFFFFF), dim=1).reshape(n_blk, block_size).to(dtype=torch.float32) * 5.960464477539063e-08
    q_v, _ = dyn4_sr_prob_and_quant_nodiv(
        v_2d, sqrt_v_bc2.view(n_blk, block_size), inv_den.view(n_blk, block_size),
        (1.0 / v_sc_new).view(n_blk, 1), scale_sqrt_bc2, 1.0 / torch.clamp(scale_sqrt_bc2, min=1e-30),
        eps, uv, v_sc=v_sc_new.view(n_blk, 1),
    )
    if str(m_codebook) == "dyn_signed":
        q_v = torch.where((q_m != 7) & (q_v == 0) & (v_2d > 0.0), torch.ones_like(q_v), q_v)
    m_q_new, v_q_new = pack_uint4(q_m), pack_uint4(q_v)
    for dst, src in ((m_q, m_q_new), (v_q, v_q_new), (m_scale, m_sc_new), (v_scale, v_sc_new)):
        dst.copy_(torch.where(valid_lr_sc, src, dst) if valid_lr_sc is not None else src)

from .step_moe_cpu import (  # noqa: E402, F401
    _apply_lazy_wd_to_row, _deq_expert_mv, _moe3d_expert_step_math, _run_moe3d_cpu_ref,
    _step_moe3d_cpu_ref_capturable, compute_step_log_decay, derive_expert_seed,
    detect_active_expert_mask, flush_fp32_foreach_bucket, flush_lazy_expert_decay_state,
    init_moe3d_expert_state, moe_expert_state_geometry, normalize_active_expert_mask,
    step_moe3d_cpu_ref, validate_cold_wd_policy, view_moe_experts_2d,
)
