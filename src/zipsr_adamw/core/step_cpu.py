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

def _fp32_writeback_or_master(
    p_local: torch.Tensor,
    m: torch.Tensor,
    g_f32: torch.Tensor,
    den: torch.Tensor,
    upd: torch.Tensor,
    st: dict[str, Any],
    sched: tuple[Any, ...],
    kw: dict[str, Any],
) -> None:
    decay: float | torch.Tensor = 1.0 - sched[1] * kw["wd"]
    if kw["eff_mode"] == WEIGHT_MODE_FP32_MASTER:
        w = p_local.to(dtype=torch.float32)
        if kw["wd"] != 0.0:
            w = w * decay
        if isinstance(sched[1], torch.Tensor):
            w = torch.where(sched[1] != 0.0, w - sched[1] * upd, w)
        elif float(sched[1]) != 0.0:
            w = w - sched[1] * upd
        w_out = w.to(dtype=p_local.dtype)
        dst = torch.where(sched[2], w_out, p_local) if sched[2] is not None else w_out
        p_local.copy_(dst)
        return
    m_store = writeback_bf16_policy(
        p_local,
        p_local.reshape(-1).to(dtype=torch.float32),
        upd.reshape(-1),
        m.reshape(-1),
        g_f32.reshape(-1),
        den.reshape(-1),
        st,
        lr_f=sched[1],
        bc1=sched[3],
        decay=decay,
        eff_mode=kw["eff_mode"],
        base_seed=kw["base_seed"],
        step_counter=sched[8],
        philox_rounds=kw["philox_rounds"],
        eco_ef_gain=kw["eco_ef_gain"],
        eco_ef_cap=kw["eco_ef_cap"],
        lr_sc_dev=sched[2].to(dtype=torch.float32) if sched[2] is not None else None,
    )
    if kw["eff_mode"] == WEIGHT_MODE_BF16_RTN_ECO050:
        m.copy_(m_store.view_as(m))


def step_fp32_state_param(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    capturable: bool,
    use_cautious: bool,
    eff_mode: int,
    block_size: int,
    philox_rounds: int,
    eco_ef_gain: float,
    eco_ef_cap: float,
    base_seed: int = 0,
    lr_scale: torch.Tensor | None = None,
    cautious_max_scale: float | None = None,
) -> None:
    """Execute one AdamW step for an FP32-state parameter."""
    sched = resolve_cpu_step_schedule(
        lr, lr_scale, st, b1=b1, b2=b2, dev=p_local.device, capturable=capturable
    )
    if sched is None:
        return
    m = unwrap_local(st["exp_avg"])
    v = unwrap_local(st["exp_avg_sq"])
    g_f32 = g_local.to(dtype=torch.float32)
    if sched[2] is not None:
        m.copy_(torch.where(sched[2], b1 * m + (1.0 - b1) * g_f32, m))
        v.copy_(torch.where(sched[2], b2 * v + (1.0 - b2) * (g_f32 * g_f32), v))
    else:
        m.mul_(b1).add_(g_f32, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(g_f32, g_f32, value=1.0 - b2)
    den = torch.sqrt(torch.clamp(v, min=0.0)) * sched[6] + eps
    upd = (m * sched[5]) / den
    if use_cautious and upd.numel() > 0:
        upd = apply_cautious_block128(
            upd.reshape(-1),
            m.reshape(-1),
            g_f32.reshape(-1),
            block_size=block_size,
            cautious_max_scale=cautious_max_scale,
        ).view_as(upd)
    wb_kw = {
        "wd": wd,
        "eff_mode": eff_mode,
        "base_seed": base_seed,
        "philox_rounds": philox_rounds,
        "eco_ef_gain": eco_ef_gain,
        "eco_ef_cap": eco_ef_cap,
    }
    _fp32_writeback_or_master(p_local, m, g_f32, den, upd, st, sched, wb_kw)

def _unpack_quant_state_refs(st: dict[str, Any], state_format: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if state_format != "subclass":
        return st["m_q"], st["m_scale"], st["v_q"], st["v_scale"]
    from .state_subclass import is_zipsr_state_4bit
    m_obj, v_obj = unwrap_local(st["exp_avg"]), unwrap_local(st["exp_avg_sq"])
    if not is_zipsr_state_4bit(m_obj) or not is_zipsr_state_4bit(v_obj):
        raise TypeError("state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq")
    return m_obj.codes, m_obj.scale, v_obj.codes, v_obj.scale
def _quant_update_moments(
    w_flat: torch.Tensor,
    g_flat: torch.Tensor,
    qrefs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    st: dict[str, Any],
    sched: tuple[Any, ...],
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if sched[7]:
        m_prev, v_prev = torch.zeros_like(w_flat), torch.zeros_like(w_flat)
    else:
        m_prev = dequantize_table_block128(
            qrefs[0],
            qrefs[1],
            make_codebook_tensor(m_codebook_levels(cfg["cb"]), w_flat.device),
            w_flat.numel(),
            block_size=cfg["bs"],
        )
        v_prev = dequantize_table_block128(
            qrefs[2],
            qrefs[3],
            make_codebook_tensor(DYN4_LEVELS_TUPLE, w_flat.device),
            w_flat.numel(),
            block_size=cfg["bs"],
        )
        if sched[0]:
            keep = 1.0 - (st["step"] <= 1.5).to(dtype=torch.float32)
            m_prev, v_prev = m_prev * keep, v_prev * keep
    m_new = cfg["b1"] * m_prev + (1.0 - cfg["b1"]) * g_flat
    v_new = cfg["b2"] * v_prev + (1.0 - cfg["b2"]) * (g_flat * g_flat)
    if sched[2] is not None:
        m_new = torch.where(sched[2], m_new, m_prev)
        v_new = torch.where(sched[2], v_new, v_prev)
    v_pos = torch.clamp(v_new, min=0.0)
    sqrt_v = torch.sqrt(v_pos) * sched[6]
    den = sqrt_v + cfg["eps"]
    upd = (m_new * sched[5]) * (1.0 / den)
    if cfg["cautious"]:
        upd = apply_cautious_block128(
            upd,
            m_new,
            g_flat,
            block_size=cfg["bs"],
            cautious_max_scale=cfg["c_max"],
        )
    return m_new, v_pos, sqrt_v, den, 1.0 / den, upd
def _quantize_m_codes(
    m_2d: torch.Tensor,
    m_sc: torch.Tensor,
    r3: torch.Tensor,
    n_blk: int,
    cfg: dict[str, Any],
) -> torch.Tensor:
    inv_sc = (1.0 / m_sc).view(n_blk, 1)
    if not cfg["m_sr"]:
        return quantize_m_rtn_codes(m_2d, inv_sc, cfg["cb"])
    um_pair = torch.stack((r3 & 0xFFFF, (r3 >> 16) & 0xFFFF), dim=1)
    um = um_pair.reshape(n_blk, cfg["bs"]).to(dtype=torch.float32) * 1.52587890625e-05
    return quantize_m_sr_codes(m_2d, inv_sc, um, cfg["cb"])


def _requant_and_commit_mv(
    m_store: torch.Tensor,
    mom: tuple[torch.Tensor, ...],
    rng: tuple[torch.Tensor, ...],
    qrefs: tuple[torch.Tensor, ...],
    sched: tuple[Any, ...],
    cfg: dict[str, Any],
) -> None:
    n_blk = m_store.numel() // cfg["bs"]
    m_sc = torch.clamp(m_store.view(n_blk, cfg["bs"]).abs().amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    v_sc = torch.clamp(mom[1].view(n_blk, cfg["bs"]).amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    q_m = _quantize_m_codes(m_store.view(n_blk, cfg["bs"]), m_sc, rng[3], n_blk, cfg)
    ss_bc2 = (torch.sqrt(v_sc) * sched[6]).view(n_blk, 1)
    q_v, _ = dyn4_sr_prob_and_quant_nodiv(
        mom[1].view(n_blk, cfg["bs"]),
        mom[2].view(n_blk, cfg["bs"]),
        mom[4].view(n_blk, cfg["bs"]),
        (1.0 / v_sc).view(n_blk, 1),
        ss_bc2,
        1.0 / torch.clamp(ss_bc2, min=1e-30),
        cfg["eps"],
        torch.stack(((rng[1] >> 8) & 0xFFFFFF, (rng[2] >> 8) & 0xFFFFFF), dim=1)
        .reshape(n_blk, cfg["bs"])
        .to(dtype=torch.float32)
        * 5.960464477539063e-08,
        v_sc=v_sc.view(n_blk, 1),
    )
    if str(cfg["cb"]) == "dyn_signed":
        q_v = torch.where(
            (q_m != 7) & (q_v == 0) & (mom[1].view(n_blk, cfg["bs"]) > 0.0),
            torch.ones_like(q_v),
            q_v,
        )
    for dst, src in ((qrefs[0], pack_uint4(q_m)), (qrefs[2], pack_uint4(q_v)), (qrefs[1], m_sc), (qrefs[3], v_sc)):
        dst.copy_(torch.where(sched[2], src, dst) if sched[2] is not None else src)


def _run_philox_and_writeback(
    p_local: torch.Tensor,
    w_flat: torch.Tensor,
    g_flat: torch.Tensor,
    mom: tuple[torch.Tensor, ...],
    st: dict[str, Any],
    sched: tuple[Any, ...],
    cfg: dict[str, Any],
    g_off: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    idx_dt = torch.int32 if is_xla_device(p_local.device) else torch.int64
    offs = torch.arange(p_local.numel() // 2, device=p_local.device, dtype=idx_dt)
    rng = philox4x32(
        cfg["seed"],
        offs + (g_off * (cfg["bs"] // 2)),
        step_counter=sched[8],
        n_rounds=cfg["rounds"],
    )
    w_out, m_store = compute_writeback_flat(
        w_flat, mom[5], mom[0], g_flat, mom[3], st, out_dt=p_local.dtype,
        lr_f=sched[1], bc1=sched[3], decay=1.0 - sched[1] * cfg["wd"], eff_mode=cfg["mode"],
        r0=rng[0], base_seed=cfg["seed"], step_counter=sched[8], philox_rounds=cfg["rounds"],
        eco_gain=cfg["eco_g"], eco_cap=cfg["eco_c"], valid_lr=sched[2],
    )
    w_v = w_out.view_as(p_local)
    w_dst = torch.where(sched[2], w_v, p_local) if sched[2] is not None else w_v
    write_p_with_dirty_bitmap(
        p_local, w_dst, p_local.numel() // cfg["bs"], cfg["bs"],
        in_place_donated=cfg["in_place"], skip_zero_dirty_store=cfg["skip_zd"],
        dirty_bitmap=cfg["dirty"],
    )
    return m_store, rng


def _step_quant_impl(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    if not cfg["in_place"] and cfg["skip_zd"]:
        raise ValueError("skip_zero_dirty_store=True requires in_place_donated=True.")
    if str(cfg["cb"]) == "dyn_signed" and cfg["m_sr"]:
        raise ValueError("m_codebook='dyn_signed' rejects m_nf4_sr=True (asymmetric -0.8875).")
    g_off = (
        validate_fsdp2_global_offset_layout(p_local, cfg["g_off"], block_size=cfg["bs"])
        if int(cfg["g_off"])
        else 0
    )
    sched = resolve_cpu_step_schedule(
        cfg["lr"], cfg["lr_scale"], st, b1=cfg["b1"], b2=cfg["b2"],
        dev=p_local.device, capturable=cfg["cap"],
    )
    if sched is None:
        return
    qrefs = _unpack_quant_state_refs(st, cfg["fmt"])
    w_flat = p_local.reshape(-1).to(dtype=torch.float32)
    g_flat = g_local.reshape(-1).to(dtype=torch.float32)
    mom = _quant_update_moments(w_flat, g_flat, qrefs, st, sched, cfg)
    m_store, rng = _run_philox_and_writeback(p_local, w_flat, g_flat, mom, st, sched, cfg, g_off)
    _requant_and_commit_mv(m_store, mom, rng, qrefs, sched, cfg)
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
    _step_quant_impl(p_local, g_local, st, {
        "lr": lr, "b1": b1, "b2": b2, "eps": eps, "wd": wd, "seed": base_seed, "cap": capturable,
        "cautious": use_cautious, "mode": eff_mode, "fmt": state_format, "bs": block_size,
        "rounds": philox_rounds, "m_sr": m_nf4_sr, "eco_g": eco_ef_gain, "eco_c": eco_ef_cap,
        "lr_scale": lr_scale, "cb": m_codebook, "c_max": cautious_max_scale, "g_off": global_elem_offset,
        "in_place": in_place_donated, "skip_zd": skip_zero_dirty_store, "dirty": dirty_bitmap,
    })

from .step_moe_cpu import (  # noqa: E402, F401
    _apply_lazy_wd_to_row, _deq_expert_mv, _moe3d_expert_step_math, _run_moe3d_cpu_ref,
    _step_moe3d_cpu_ref_capturable, compute_step_log_decay, derive_expert_seed,
    detect_active_expert_mask, flush_fp32_foreach_bucket, flush_lazy_expert_decay_state,
    init_moe3d_expert_state, moe_expert_state_geometry, normalize_active_expert_mask,
    step_moe3d_cpu_ref, validate_cold_wd_policy, view_moe_experts_2d,
)
