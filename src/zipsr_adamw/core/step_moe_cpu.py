# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Grouped-3D MoE lazy weight-decay and CPU/eager reference step math."""
from __future__ import annotations
import math
from typing import Any, cast
import torch
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE, DYN4_LEVELS_TUPLE, FP32_MAX,
    WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_FP32_MASTER,
    fp32_to_bf16_sr_u16, m_codebook_levels, make_codebook_tensor, philox4x32,
)
from .moe_lazy_decay import (
    VALID_COLD_WD_POLICIES as VALID_COLD_WD_POLICIES,
    _apply_lazy_wd_to_row as _apply_lazy_wd_to_row,
    compute_step_log_decay,
    flush_lazy_expert_decay_state as flush_lazy_expert_decay_state,
    normalize_active_expert_mask, validate_cold_wd_policy,
)
from .primitives import is_xla_device, to_signed_i64, unwrap_local
from .step_moe_state import (
    _EXPERT_SEED_MIX_U64 as _EXPERT_SEED_MIX_U64, _deq_expert_mv, _sc as _sc, derive_expert_seed,
    detect_active_expert_mask, init_moe3d_expert_state as init_moe3d_expert_state, moe3d_quantize_mv,
    moe3d_writeback_expert, moe_expert_state_geometry as moe_expert_state_geometry, view_moe_experts_2d,
)
def _moe3d_expert_step_math(
    w_raw: torch.Tensor,
    g_raw: torch.Tensor,
    m_prev: torch.Tensor,
    v_prev: torch.Tensor,
    kahan_row: torch.Tensor | None,
    valid_1d: torch.Tensor,
    pair_offs: torch.Tensor,
    *,
    blocks_per_expert: int,
    expert_numel: int,
    pad_len: int,
    out_dtype: torch.dtype,
    e_seed: int,
    step_arg: int | torch.Tensor,
    lr_f: float | torch.Tensor,
    decay_f: float | torch.Tensor,
    bc1: float | torch.Tensor,
    inv_bc1: float | torch.Tensor,
    inv_sqrt_bc2: float | torch.Tensor,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    eco_ef_gain: float,
    eco_ef_cap: float,
    weight_mode: int,
    use_cautious: bool,
    m_stochastic: bool,
    m_codebook: str = "nf4",
    philox_rounds: int,
    nz_lr_t: torch.Tensor | None = None,
    catchup_f: float | torch.Tensor = 1.0,
    cautious_max_scale: float | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
]:
    """Single-expert masked block-128 ZipSR update shared by eager and capturable MoE3D CPU refs."""
    w_pad = torch.nn.functional.pad(w_raw, (0, pad_len)) if pad_len > 0 else w_raw
    g_pad = torch.nn.functional.pad(g_raw, (0, pad_len)) if pad_len > 0 else g_raw
    m_new = (beta1 * m_prev + (1.0 - beta1) * g_pad) * valid_1d
    v_new = torch.clamp(beta2 * v_prev + (1.0 - beta2) * (g_pad * g_pad), min=0.0) * valid_1d
    sqrt_v_bc2 = torch.sqrt(v_new) * inv_sqrt_bc2
    den = sqrt_v_bc2 + eps
    inv_den = 1.0 / den
    upd = (m_new * inv_bc1) * inv_den
    if use_cautious:
        m_b = m_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        g_b = g_pad.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        v_b = valid_1d.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
        cm = ((m_b * g_b) > 0.0).to(dtype=torch.float32) * v_b
        act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
        v_cnt = torch.clamp(v_b.sum(dim=1, keepdim=True), min=1.0)
        c_scale = torch.clamp(v_cnt / act, max=float(cautious_max_scale)) if cautious_max_scale is not None else (v_cnt / act)  # fmt: skip
        upd = (upd.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE) * cm * c_scale).reshape(-1)
    r0, r1, r2, r3 = philox4x32(e_seed, pair_offs, step_counter=step_arg, n_rounds=philox_rounds)
    r0, r1, r2, r3 = philox4x32(e_seed, pair_offs, step_counter=step_arg, n_rounds=philox_rounds)
    w_out, m_store, k_new_out = moe3d_writeback_expert(
        w_raw, w_pad, upd, m_new, g_pad, den, kahan_row, valid_1d, r0,
        expert_numel=expert_numel, pad_len=pad_len, out_dtype=out_dtype, lr_f=lr_f,
        decay_f=decay_f, bc1=bc1, weight_decay=weight_decay, eco_ef_gain=eco_ef_gain,
        eco_ef_cap=eco_ef_cap, weight_mode=weight_mode, nz_lr_t=nz_lr_t, catchup_f=catchup_f,
    )
    m_q_new, v_q_new, m_sc_new, v_sc_new = moe3d_quantize_mv(
        m_store, v_new, sqrt_v_bc2, inv_den, valid_1d, r1, r2, r3,
        blocks_per_expert=blocks_per_expert, inv_sqrt_bc2=inv_sqrt_bc2, eps=eps,
        m_stochastic=m_stochastic, m_codebook=m_codebook,
    )
    return w_out, m_q_new, v_q_new, m_sc_new, v_sc_new, k_new_out
@torch.no_grad()
def _step_moe3d_cpu_ref_capturable(
    p_2d: torch.Tensor, g_src: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any], *,
    num_experts: int, expert_numel: int, lr: float | torch.Tensor, beta1: float, beta2: float,
    eps: float, weight_decay: float, eco_ef_gain: float, eco_ef_cap: float, base_seed: int,
    weight_mode: int, use_cautious: bool, m_stochastic: bool, m_codebook: str = "nf4",
    lazy_expert_step: bool, active_expert_mask: torch.Tensor | None,
    lr_scale: torch.Tensor | float | None, philox_rounds: int, cold_wd_policy: str = "lazy_exact", cautious_max_scale: float | None = None,
) -> torch.Tensor:  # fmt: skip
    """Zero-`.item()` pure-tensor reference matching `CAPTURED_TENSORS=True` MoE3D semantics."""
    # fmt: off
    return cast(torch.Tensor, _run_moe3d_cpu_ref(
        p_2d, g_src, g_2d, state, num_experts=num_experts, expert_numel=expert_numel,
        lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay,
        eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, base_seed=base_seed,
        weight_mode=weight_mode, use_cautious=use_cautious, m_stochastic=m_stochastic,
        m_codebook=m_codebook, lazy_expert_step=lazy_expert_step,
        active_expert_mask=active_expert_mask, expert_id_map=None, lr_scale=lr_scale,
        sparse_pg_indexing=False, philox_rounds=philox_rounds, use_cap=True,
        cold_wd_policy=cold_wd_policy, cautious_max_scale=cautious_max_scale,
    ))
    # fmt: on
def _run_moe3d_cpu_ref(
    p_2d: torch.Tensor, g_src: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any], *,
    num_experts: int, expert_numel: int, lr: float | torch.Tensor, beta1: float, beta2: float,
    eps: float, weight_decay: float, eco_ef_gain: float, eco_ef_cap: float, base_seed: int,
    weight_mode: int, use_cautious: bool, m_stochastic: bool, m_codebook: str,
    lazy_expert_step: bool, active_expert_mask: torch.Tensor | None,
    expert_id_map: torch.Tensor | None, lr_scale: torch.Tensor | float | None,
    sparse_pg_indexing: bool, philox_rounds: int, use_cap: bool, cold_wd_policy: str, cautious_max_scale: float | None = None,
) -> int | torch.Tensor:  # fmt: skip
    eff_policy = validate_cold_wd_policy(cold_wd_policy)
    dev = p_2d.device
    m_q, m_scale, v_q, v_scale = state["m_q"], state["m_scale"], state["v_q"], state["v_scale"]
    expert_steps = state["expert_steps"]
    kahan_buf = state.get("kahan_i8")
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and kahan_buf is None:
        kahan_buf = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=dev)
        state["kahan_i8"] = kahan_buf
    n_slots = num_experts if use_cap else (int(m_q.shape[0]) if sparse_pg_indexing else num_experts)
    if use_cap:
        lr_t = lr.detach().to(device=dev, dtype=torch.float32).reshape(()) if isinstance(lr, torch.Tensor) else torch.tensor(float(lr), dtype=torch.float32, device=dev)  # fmt: skip
        lr_sc_t = lr_scale.detach().to(device=dev, dtype=torch.float32).reshape(()) if isinstance(lr_scale, torch.Tensor) else (torch.tensor(float(lr_scale), dtype=torch.float32, device=dev) if lr_scale is not None else torch.ones((), dtype=torch.float32, device=dev))  # fmt: skip
        lr_ok = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t.abs() < FP32_MAX)
        sc_ok = torch.isfinite(lr_sc_t) & (lr_sc_t > 0.0) & (lr_sc_t.abs() < FP32_MAX)
        eff_prod = lr_t * torch.where(lr_ok & sc_ok, lr_sc_t, torch.zeros_like(lr_sc_t))
        sc_active = lr_ok & sc_ok & torch.isfinite(eff_prod) & (eff_prod >= 0.0) & (eff_prod.abs() < FP32_MAX)  # fmt: skip
        lr_f_t = torch.where(sc_active, eff_prod, torch.zeros_like(eff_prod))
        decay_f_t = 1.0 - lr_f_t * float(weight_decay)
        lr_f: float | torch.Tensor = lr_f_t
        decay_f: float | torch.Tensor = decay_f_t
        nz_lr: torch.Tensor | None = sc_active & (lr_f_t != 0.0)
        skip_kahan: torch.Tensor | None = (lr_f_t == 0.0) & (decay_f_t == 1.0)
    else:
        sc_f = float(cast(float, lr_scale.detach().reshape(()).tolist())) if isinstance(lr_scale, torch.Tensor) else (float(lr_scale) if lr_scale is not None else 1.0)  # fmt: skip
        eff_prod_f = float(lr) * sc_f
        if not (math.isfinite(sc_f) and 0.0 < sc_f < FP32_MAX and math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX and math.isfinite(eff_prod_f) and 0.0 <= eff_prod_f < FP32_MAX):  # fmt: skip
            state["step"] = int(state.get("step", 0)) + 1
            return 0
        sc_active, lr_f, decay_f, nz_lr, skip_kahan = None, eff_prod_f, 1.0 - eff_prod_f * float(weight_decay), None, None  # fmt: skip
    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    padded_numel = blocks_per_expert * ADAMW4BIT_BLOCK_SIZE
    pad_len = padded_numel - expert_numel
    eff_mask = (
        (detect_active_expert_mask(g_src) if (lazy_expert_step and not sparse_pg_indexing) else torch.ones(n_slots, dtype=torch.uint8, device=dev))
        if active_expert_mask is None
        else normalize_active_expert_mask(active_expert_mask, n_slots, dev)
    )  # fmt: skip
    active_and_sc = ((eff_mask > 0) & sc_active) if (use_cap and sc_active is not None) else None
    if use_cap:
        assert active_and_sc is not None
        expert_steps.add_(active_and_sc.to(dtype=expert_steps.dtype))
    use_lazy_wd = eff_policy == "lazy_exact" and not sparse_pg_indexing and float(weight_decay) != 0.0 and (lazy_expert_step or active_expert_mask is not None)  # fmt: skip
    l_acc_t = e_acc_t = l_prev_t = l_next_t = None
    l_prev_f = l_next_f = 0.0
    if use_lazy_wd:
        l_raw = state.get("log_decay_acc")
        e_acc_t = state.get("expert_log_decay_acc")
        if not isinstance(e_acc_t, torch.Tensor):
            e_acc_t = torch.zeros(n_slots, dtype=torch.float32, device=dev)
            state["expert_log_decay_acc"] = e_acc_t
        if use_cap:
            assert isinstance(lr_f, torch.Tensor) and sc_active is not None
            l_acc_t = l_raw if isinstance(l_raw, torch.Tensor) else torch.tensor(float(l_raw or 0.0), dtype=torch.float32, device=dev)  # fmt: skip
            state["log_decay_acc"] = l_acc_t
            l_prev_t = l_acc_t.clone()
            prod_t = lr_f * float(weight_decay)
            step_ld = torch.where(sc_active & (prod_t > 0.0), torch.log1p(-torch.clamp(prod_t, min=0.0, max=1.0 - 1e-7)), torch.zeros_like(lr_f))  # fmt: skip
            l_next_t = l_prev_t + step_ld
            l_acc_t.copy_(l_next_t)
        else:
            l_prev_f = float(l_raw.detach().item() if isinstance(l_raw, torch.Tensor) else (l_raw or 0.0))  # fmt: skip
            l_next_f = l_prev_f + compute_step_log_decay(float(lr_f), float(weight_decay))
            if isinstance(l_raw, torch.Tensor):
                l_raw.fill_(l_next_f)
            else:
                state["log_decay_acc"] = l_next_f
    nf4_tbl = make_codebook_tensor(m_codebook_levels(m_codebook), dev)
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, dev)
    pair_offs = torch.arange(padded_numel // 2, device=dev, dtype=(torch.int32 if is_xla_device(dev) else torch.int64))  # fmt: skip
    zeros_pad = torch.zeros(padded_numel, dtype=torch.float32, device=dev)
    valid_1d = torch.ones(padded_numel, dtype=torch.float32, device=dev)
    if pad_len > 0:
        valid_1d[expert_numel:] = 0.0
    updated = 0
    for e_id in range(n_slots):
        if use_cap:
            assert active_and_sc is not None
            upd_e = active_and_sc[e_id]
            t_e_t = expert_steps[e_id]
            t_e_safe = torch.clamp(t_e_t, min=1)
            bc1: float | torch.Tensor = torch.clamp(1.0 - (float(beta1) ** t_e_safe.to(dtype=torch.float32)), min=1e-30)  # fmt: skip
            bc2_t = torch.clamp(1.0 - (float(beta2) ** t_e_safe.to(dtype=torch.float32)), min=1e-30)  # fmt: skip
            bc2: float | torch.Tensor = bc2_t
            m_dec, v_dec = _deq_expert_mv(m_q[e_id], m_scale[e_id], v_q[e_id], v_scale[e_id], nf4_tbl, dyn4_tbl, padded_numel)  # fmt: skip
            is_first_e = t_e_t <= 1
            m_prev, v_prev = torch.where(is_first_e, zeros_pad, m_dec), torch.where(is_first_e, zeros_pad, v_dec)  # fmt: skip
            catchup_e: float | torch.Tensor = torch.exp(torch.clamp(l_prev_t - e_acc_t[e_id], max=0.0)) if (use_lazy_wd and l_prev_t is not None and e_acc_t is not None) else 1.0  # fmt: skip
            orig_e_id, pg_e_id = e_id, e_id
            step_arg: int | torch.Tensor = t_e_safe
            inv_sbc2: float | torch.Tensor = torch.rsqrt(bc2_t)
        else:
            if int(eff_mask[e_id].item()) == 0:
                continue
            t_e = int(expert_steps[e_id].item()) + 1
            expert_steps[e_id] = t_e
            bc1, bc2 = max(1.0 - (float(beta1) ** t_e), 1e-30), max(1.0 - (float(beta2) ** t_e), 1e-30)  # fmt: skip
            orig_e_id = int(expert_id_map[e_id].item()) if expert_id_map is not None else e_id
            pg_e_id = orig_e_id if (sparse_pg_indexing and expert_id_map is not None) else e_id
            m_prev, v_prev = (zeros_pad, zeros_pad) if t_e == 1 else _deq_expert_mv(m_q[e_id], m_scale[e_id], v_q[e_id], v_scale[e_id], nf4_tbl, dyn4_tbl, padded_numel)  # fmt: skip
            catchup_e = math.exp(min(0.0, l_prev_f - float(e_acc_t[e_id].item()))) if (use_lazy_wd and e_acc_t is not None) else 1.0  # fmt: skip
            step_arg, inv_sbc2 = t_e, 1.0 / math.sqrt(float(bc2))
        w_out, m_q_new, v_q_new, m_sc_new, v_sc_new, k_new = _moe3d_expert_step_math(
            p_2d[pg_e_id].to(dtype=torch.float32), g_2d[pg_e_id].to(dtype=torch.float32),
            m_prev, v_prev, kahan_buf[e_id] if kahan_buf is not None else None,
            valid_1d, pair_offs, blocks_per_expert=blocks_per_expert, expert_numel=expert_numel,
            pad_len=pad_len, out_dtype=p_2d.dtype, e_seed=to_signed_i64(derive_expert_seed(base_seed, orig_e_id)),
            step_arg=step_arg, lr_f=lr_f, decay_f=decay_f, bc1=bc1, inv_bc1=1.0 / bc1,
            inv_sqrt_bc2=inv_sbc2, beta1=float(beta1), beta2=float(beta2), eps=float(eps),
            weight_decay=float(weight_decay), eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap),
            weight_mode=weight_mode, use_cautious=use_cautious, m_stochastic=m_stochastic,
            m_codebook=m_codebook, philox_rounds=philox_rounds, nz_lr_t=nz_lr, catchup_f=catchup_e, cautious_max_scale=cautious_max_scale,
        )  # fmt: skip
        if use_cap:
            assert skip_kahan is not None
            if k_new is not None and kahan_buf is not None:
                kahan_buf[e_id].copy_(
                    torch.where(
                        upd_e & (~(skip_kahan & (catchup_e == 1.0))), k_new, kahan_buf[e_id]
                    )
                )
            for dst, src in (
                (p_2d, w_out),
                (m_q, m_q_new),
                (v_q, v_q_new),
                (m_scale, m_sc_new),
                (v_scale, v_sc_new),
            ):
                dst[e_id].copy_(torch.where(upd_e, src, dst[e_id]))
            if use_lazy_wd and e_acc_t is not None and l_next_t is not None:
                e_acc_t[e_id].copy_(torch.where(upd_e, l_next_t, e_acc_t[e_id]))
        else:
            if k_new is not None and kahan_buf is not None:
                kahan_buf[e_id].copy_(k_new)
            p_2d[pg_e_id].copy_(w_out)
            m_q[e_id].copy_(m_q_new)
            v_q[e_id].copy_(v_q_new)
            m_scale[e_id].copy_(m_sc_new)
            v_scale[e_id].copy_(v_sc_new)
            if use_lazy_wd and e_acc_t is not None:
                e_acc_t[e_id] = l_next_f
            updated += 1
    step_cur = state.get("step")
    if use_cap:
        assert active_and_sc is not None
        if isinstance(step_cur, torch.Tensor):
            step_cur.add_(1)
        else:
            state["step"] = torch.tensor(float(step_cur or 0) + 1.0, dtype=torch.float32, device=dev)  # fmt: skip
        return active_and_sc.sum()
    state["step"] = int(step_cur or 0) + 1
    return updated
@torch.no_grad()
def step_moe3d_cpu_ref(
    param: torch.Tensor, grad: torch.Tensor, state: dict[str, Any], *,
    lr: float | torch.Tensor, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    weight_decay: float = 0.0, eco_ef_gain: float = 0.0, eco_ef_cap: float = 0.15,
    base_seed: int = 0, weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO, use_cautious: bool = True,
    m_stochastic: bool = False, m_codebook: str = "nf4", lazy_expert_step: bool = True,
    active_expert_mask: torch.Tensor | None = None, expert_id_map: torch.Tensor | None = None,
    lr_scale: torch.Tensor | float | None = None, sparse_pg_indexing: bool = False,
    philox_rounds: int = 7, capturable: bool = False, cold_wd_policy: str = "lazy_exact", cautious_max_scale: float | None = None,
) -> int | torch.Tensor:  # fmt: skip
    """Single CPU source of truth matching `zipsr_moe3d_shell_kernel` (`0` drift on cold experts)."""
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}")  # fmt: skip
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")
    use_cap = bool(capturable or isinstance(lr, torch.Tensor) or isinstance(state.get("step"), torch.Tensor) or is_xla_device(param.device))  # fmt: skip
    if use_cap and (sparse_pg_indexing or expert_id_map is not None):
        raise ValueError("capturable=True on MoE3D does not support sparse_pg_indexing=True or expert_id_map.")  # fmt: skip
    # fmt: off
    return _run_moe3d_cpu_ref(
        p_2d, g_src, g_2d, state, num_experts=num_experts, expert_numel=expert_numel,
        lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay,
        eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, base_seed=base_seed,
        weight_mode=weight_mode, use_cautious=use_cautious, m_stochastic=m_stochastic,
        m_codebook=m_codebook, lazy_expert_step=lazy_expert_step,
        active_expert_mask=active_expert_mask, expert_id_map=expert_id_map, lr_scale=lr_scale,
        sparse_pg_indexing=sparse_pg_indexing, philox_rounds=philox_rounds, use_cap=use_cap,
        cold_wd_policy=cold_wd_policy, cautious_max_scale=cautious_max_scale,
    )
    # fmt: on
def flush_fp32_foreach_bucket(items: list[dict[str, Any]], *, philox_rounds: int) -> None:
    """Vectorize FP32-state non-cautious updates (FP32 and batched BF16-SR) via `torch._foreach_*`."""
    first = items[0]
    b1, b2, eps, wd = first["b1"], first["b2"], first["eps"], first["wd"]
    lr_f = first["lr_f"]
    step_next = first["step_next"]
    eff_mode = int(first.get("eff_mode", WEIGHT_MODE_FP32_MASTER))
    bc1 = 1.0 - (b1**step_next)
    bc2 = 1.0 - (b2**step_next)
    inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
    step_size = lr_f / max(bc1, 1e-30)
    ps = [it["p_local"] for it in items]
    gs = [
        it["g_local"]
        if it["g_local"].dtype is torch.float32
        else it["g_local"].to(dtype=torch.float32)
        for it in items
    ]
    ms = [unwrap_local(it["st"]["exp_avg"]) for it in items]
    vs = [unwrap_local(it["st"]["exp_avg_sq"]) for it in items]
    torch._foreach_mul_(ms, b1)
    torch._foreach_add_(ms, gs, alpha=1.0 - b1)
    torch._foreach_mul_(vs, b2)
    torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
    denoms = torch._foreach_sqrt(vs)
    torch._foreach_mul_(denoms, inv_sqrt_bc2)
    torch._foreach_add_(denoms, eps)
    if eff_mode == WEIGHT_MODE_FP32_MASTER:
        if wd != 0.0 and lr_f != 0.0:
            torch._foreach_mul_(ps, 1.0 - lr_f * wd)
        if lr_f != 0.0:
            torch._foreach_addcdiv_(ps, ms, denoms, value=-step_size)
        return
    w_f32s = [p.reshape(-1).to(dtype=torch.float32) for p in ps]
    if wd != 0.0 and lr_f != 0.0:
        torch._foreach_mul_(w_f32s, 1.0 - lr_f * wd)
    if lr_f != 0.0:
        ms_flat = [m.reshape(-1) for m in ms]
        ds_flat = [d.reshape(-1) for d in denoms]
        torch._foreach_addcdiv_(w_f32s, ms_flat, ds_flat, value=-step_size)
    dev = ps[0].device
    sizes = [int(w.numel()) for w in w_f32s]
    pair_sizes = [(n + 1) // 2 for n in sizes]
    w_cat = torch.cat(w_f32s, dim=0)
    seed_chunks = [
        torch.full((pn,), int(to_signed_i64(it["base_seed"])), device=dev, dtype=torch.int64)
        for it, pn in zip(items, pair_sizes, strict=True)
    ]
    offs_chunks = [torch.arange(pn, device=dev, dtype=torch.int64) for pn in pair_sizes]
    r0, _r1, _r2, _r3 = philox4x32(
        torch.cat(seed_chunks, dim=0),
        torch.cat(offs_chunks, dim=0),
        step_counter=step_next,
        n_rounds=philox_rounds,
    )
    r16_all = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
    if all((n % 2) == 0 for n in sizes):
        w_out_cat = fp32_to_bf16_sr_u16(w_cat, r16_all[: w_cat.numel()]).to(dtype=ps[0].dtype)
        pos = 0
        for p, n in zip(ps, sizes, strict=True):
            p.copy_(w_out_cat[pos : pos + n].view_as(p))
            pos += n
    else:
        r_parts: list[torch.Tensor] = []
        r_pos = 0
        for n, pn in zip(sizes, pair_sizes, strict=True):
            r_parts.append(r16_all[r_pos : r_pos + n])
            r_pos += pn * 2
        w_out_cat = fp32_to_bf16_sr_u16(w_cat, torch.cat(r_parts, dim=0)).to(dtype=ps[0].dtype)
        pos = 0
        for p, n in zip(ps, sizes, strict=True):
            p.copy_(w_out_cat[pos : pos + n].view_as(p))
            pos += n
