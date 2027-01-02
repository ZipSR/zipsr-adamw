# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Grouped-3D MoE lazy weight-decay and CPU/eager reference step math."""
from __future__ import annotations
import math
from typing import Any, cast
import torch
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE, DYN4_LEVELS_TUPLE, FP32_MAX,
    WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_BF16_SR_NOECO,
    m_codebook_levels, make_codebook_tensor, philox4x32,
)
from .moe_lazy_decay import (
    VALID_COLD_WD_POLICIES as VALID_COLD_WD_POLICIES,
    _apply_lazy_wd_to_row as _apply_lazy_wd_to_row,
    compute_step_log_decay,
    flush_lazy_expert_decay_state as flush_lazy_expert_decay_state,
    normalize_active_expert_mask, validate_cold_wd_policy,
)
from .primitives import is_xla_device, to_signed_i64
from .step_moe_state import (
    _EXPERT_SEED_MIX_U64 as _EXPERT_SEED_MIX_U64,
    _deq_expert_mv,
    _flush_fp32_bf16sr as _flush_fp32_bf16sr,
    _sc as _sc,
    derive_expert_seed,
    detect_active_expert_mask,
    flush_fp32_foreach_bucket as flush_fp32_foreach_bucket,
    init_moe3d_expert_state as init_moe3d_expert_state,
    moe3d_quantize_mv,
    moe3d_writeback_expert,
    moe_expert_state_geometry as moe_expert_state_geometry,
    view_moe_experts_2d,
)
def _moe3d_cautious_scale(upd: torch.Tensor, m_new: torch.Tensor, g_pad: torch.Tensor, valid_1d: torch.Tensor, blocks_per_expert: int, cautious_max_scale: float | None) -> torch.Tensor:
    cm = ((m_new.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE) * g_pad.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)) > 0.0).to(dtype=torch.float32) * valid_1d.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE)
    act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
    vc = torch.clamp(valid_1d.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE).sum(dim=1, keepdim=True), min=1.0)
    cs = torch.clamp(vc / act, max=float(cautious_max_scale)) if cautious_max_scale is not None else (vc / act)
    return (upd.view(blocks_per_expert, ADAMW4BIT_BLOCK_SIZE) * cm * cs).reshape(-1)
def _moe3d_expert_step_math(
    w_raw: torch.Tensor, g_raw: torch.Tensor, m_prev: torch.Tensor, v_prev: torch.Tensor,
    kahan_row: torch.Tensor | None, valid_1d: torch.Tensor, pair_offs: torch.Tensor, *,
    blocks_per_expert: int, expert_numel: int, pad_len: int, out_dtype: torch.dtype,
    e_seed: int, step_arg: int | torch.Tensor, lr_f: float | torch.Tensor, decay_f: float | torch.Tensor,
    bc1: float | torch.Tensor, inv_bc1: float | torch.Tensor, inv_sqrt_bc2: float | torch.Tensor,
    beta1: float, beta2: float, eps: float, weight_decay: float, eco_ef_gain: float, eco_ef_cap: float,
    weight_mode: int, use_cautious: bool, m_stochastic: bool, m_codebook: str = "nf4",
    philox_rounds: int, nz_lr_t: torch.Tensor | None = None, catchup_f: float | torch.Tensor = 1.0,
    cautious_max_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Single-expert masked block-128 ZipSR update shared by eager and capturable MoE3D CPU refs."""
    w_pad = torch.nn.functional.pad(w_raw, (0, pad_len)) if pad_len > 0 else w_raw
    g_pad = torch.nn.functional.pad(g_raw, (0, pad_len)) if pad_len > 0 else g_raw
    m_new = (beta1 * m_prev + (1.0 - beta1) * g_pad) * valid_1d
    sqrt_v = torch.sqrt(torch.clamp(beta2 * v_prev + (1.0 - beta2) * (g_pad * g_pad), min=0.0) * valid_1d) * inv_sqrt_bc2
    upd = (m_new * inv_bc1) * (1.0 / (sqrt_v + eps))
    if use_cautious:
        upd = _moe3d_cautious_scale(upd, m_new, g_pad, valid_1d, blocks_per_expert, cautious_max_scale)
    rng = philox4x32(e_seed, pair_offs, step_counter=step_arg, n_rounds=philox_rounds)
    wb = moe3d_writeback_expert(w_raw, w_pad, upd, m_new, g_pad, sqrt_v + eps, kahan_row, valid_1d, rng[0], expert_numel=expert_numel, pad_len=pad_len, out_dtype=out_dtype, lr_f=lr_f, decay_f=decay_f, bc1=bc1, weight_decay=weight_decay, eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, weight_mode=weight_mode, nz_lr_t=nz_lr_t, catchup_f=catchup_f)
    mq = moe3d_quantize_mv(wb[1], torch.clamp(beta2 * v_prev + (1.0 - beta2) * (g_pad * g_pad), min=0.0) * valid_1d, sqrt_v, 1.0 / (sqrt_v + eps), valid_1d, rng[1], rng[2], rng[3], blocks_per_expert=blocks_per_expert, inv_sqrt_bc2=inv_sqrt_bc2, eps=eps, m_stochastic=m_stochastic, m_codebook=m_codebook)
    return wb[0], mq[0], mq[1], mq[2], mq[3], wb[2]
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
def _moe3d_init_cap_lr(cfg: dict[str, Any], dev: torch.device) -> tuple[Any, Any, Any, Any, Any]:
    lr_t = (
        cfg["lr"].detach().to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(cfg["lr"], torch.Tensor)
        else torch.tensor(float(cfg["lr"]), dtype=torch.float32, device=dev)
    )
    sc_t = (
        cfg["lr_scale"].detach().to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(cfg["lr_scale"], torch.Tensor)
        else (
            torch.tensor(float(cfg["lr_scale"]), dtype=torch.float32, device=dev)
            if cfg["lr_scale"] is not None
            else torch.ones((), dtype=torch.float32, device=dev)
        )
    )
    ok = (
        torch.isfinite(lr_t)
        & (lr_t >= 0.0)
        & (lr_t.abs() < FP32_MAX)
        & torch.isfinite(sc_t)
        & (sc_t > 0.0)
        & (sc_t.abs() < FP32_MAX)
    )
    prod = lr_t * torch.where(ok, sc_t, torch.zeros_like(sc_t))
    sc_act = ok & torch.isfinite(prod) & (prod >= 0.0) & (prod.abs() < FP32_MAX)
    lr_f = torch.where(sc_act, prod, torch.zeros_like(prod))
    dec_f = 1.0 - lr_f * float(cfg["wd"])
    return sc_act, lr_f, dec_f, sc_act & (lr_f != 0.0), (lr_f == 0.0) & (dec_f == 1.0)
def _moe3d_init_eager_lr(cfg: dict[str, Any], state: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any] | None:
    sc_f = (
        float(cast(float, cfg["lr_scale"].detach().reshape(()).tolist()))
        if isinstance(cfg["lr_scale"], torch.Tensor)
        else (float(cfg["lr_scale"]) if cfg["lr_scale"] is not None else 1.0)
    )
    eff = float(cfg["lr"]) * sc_f
    ok = (
        math.isfinite(sc_f)
        and 0.0 < sc_f < FP32_MAX
        and math.isfinite(float(cfg["lr"]))
        and 0.0 <= float(cfg["lr"]) < FP32_MAX
        and math.isfinite(eff)
        and 0.0 <= eff < FP32_MAX
    )
    if not ok:
        state["step"] = int(state.get("step", 0)) + 1
        return None
    return None, eff, 1.0 - eff * float(cfg["wd"]), None, None
def _moe3d_update_lazy_wd(
    state: dict[str, Any],
    dev: torch.device,
    n_slots: int,
    cfg: dict[str, Any],
    sc_act: Any,
    lr_f: Any,
    r: dict[str, Any],
) -> None:
    e_acc = (
        state["expert_log_decay_acc"]
        if isinstance(state.get("expert_log_decay_acc"), torch.Tensor)
        else torch.zeros(n_slots, dtype=torch.float32, device=dev)
    )
    state["expert_log_decay_acc"] = e_acc
    r["e_acc"] = e_acc
    l_raw = state.get("log_decay_acc")
    if cfg["use_cap"]:
        l_acc = (
            l_raw
            if isinstance(l_raw, torch.Tensor)
            else torch.tensor(float(l_raw or 0.0), dtype=torch.float32, device=dev)
        )
        state["log_decay_acc"] = l_acc
        r["l_prev_t"] = l_acc.clone()
        prod = lr_f * float(cfg["wd"])
        clamped = torch.clamp(prod, min=0.0, max=1.0 - 1e-7)
        step_ld = torch.where(sc_act & (prod > 0.0), torch.log1p(-clamped), torch.zeros_like(lr_f))
        r["l_next_t"] = r["l_prev_t"] + step_ld
        l_acc.copy_(r["l_next_t"])
        return
    r["l_prev_f"] = float(l_raw.detach().item() if isinstance(l_raw, torch.Tensor) else (l_raw or 0.0))
    r["l_next_f"] = r["l_prev_f"] + compute_step_log_decay(float(lr_f), float(cfg["wd"]))
    if isinstance(l_raw, torch.Tensor):
        l_raw.fill_(r["l_next_f"])
    else:
        state["log_decay_acc"] = r["l_next_f"]
def _moe3d_init_lr_and_lazy(
    state: dict[str, Any],
    dev: torch.device,
    n_slots: int,
    g_src: torch.Tensor,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    lr_t = _moe3d_init_cap_lr(cfg, dev) if cfg["use_cap"] else _moe3d_init_eager_lr(cfg, state)
    if lr_t is None:
        return None
    if cfg["mask"] is not None:
        mask = normalize_active_expert_mask(cfg["mask"], n_slots, dev)
    elif cfg["lazy"] and not cfg["sparse"]:
        mask = detect_active_expert_mask(g_src)
    else:
        mask = torch.ones(n_slots, dtype=torch.uint8, device=dev)
    act_sc = ((mask > 0) & lr_t[0]) if (cfg["use_cap"] and lr_t[0] is not None) else None
    if cfg["use_cap"] and act_sc is not None:
        state["expert_steps"].add_(act_sc.to(dtype=state["expert_steps"].dtype))
    use_lwd = (
        cfg["policy"] == "lazy_exact"
        and not cfg["sparse"]
        and float(cfg["wd"]) != 0.0
        and (cfg["lazy"] or cfg["mask"] is not None)
    )
    r: dict[str, Any] = {
        "lr_f": lr_t[1],
        "dec_f": lr_t[2],
        "nz_lr": lr_t[3],
        "skip_k": lr_t[4],
        "mask": mask,
        "act_sc": act_sc,
        "use_lwd": use_lwd,
        "e_acc": None,
        "l_prev_t": None,
        "l_next_t": None,
        "l_prev_f": 0.0,
        "l_next_f": 0.0,
    }
    if use_lwd:
        _moe3d_update_lazy_wd(state, dev, n_slots, cfg, lr_t[0], lr_t[1], r)
    return r
def _moe3d_prep_expert_bc(
    e_id: int,
    state: dict[str, Any],
    st_c: dict[str, Any],
    cfg: dict[str, Any],
    tbls: tuple[Any, ...],
) -> tuple[Any, ...]:
    if cfg["use_cap"]:
        return _moe3d_prep_bc_cap(e_id, state, st_c, cfg, tbls)
    t_i = int(state["expert_steps"][e_id].item()) + 1
    state["expert_steps"][e_id] = t_i
    bc1_f = max(1.0 - (float(cfg["b1"]) ** t_i), 1e-30)
    bc2_f = max(1.0 - (float(cfg["b2"]) ** t_i), 1e-30)
    orig_e = int(cfg["eid_map"][e_id].item()) if cfg["eid_map"] is not None else e_id
    pg_e = orig_e if (cfg["sparse"] and cfg["eid_map"] is not None) else e_id
    mv = (
        (tbls[3], tbls[3])
        if t_i == 1
        else _deq_expert_mv(state["m_q"][e_id], state["m_scale"][e_id], state["v_q"][e_id], state["v_scale"][e_id], tbls[0], tbls[1], tbls[2])
    )
    cu_f = math.exp(min(0.0, st_c["l_prev_f"] - float(st_c["e_acc"][e_id].item()))) if st_c["use_lwd"] else 1.0
    return orig_e, pg_e, t_i, bc1_f, 1.0 / math.sqrt(bc2_f), mv, cu_f


def _moe3d_prep_bc_cap(
    e_id: int,
    state: dict[str, Any],
    st_c: dict[str, Any],
    cfg: dict[str, Any],
    tbls: tuple[Any, ...],
) -> tuple[Any, ...]:
    t_e = torch.clamp(state["expert_steps"][e_id], min=1)
    bc1: Any = torch.clamp(1.0 - (float(cfg["b1"]) ** t_e.to(dtype=torch.float32)), min=1e-30)
    bc2: Any = torch.clamp(1.0 - (float(cfg["b2"]) ** t_e.to(dtype=torch.float32)), min=1e-30)
    dec = _deq_expert_mv(state["m_q"][e_id], state["m_scale"][e_id], state["v_q"][e_id], state["v_scale"][e_id], tbls[0], tbls[1], tbls[2])
    is_f = state["expert_steps"][e_id] <= 1
    mv = (torch.where(is_f, tbls[3], dec[0]), torch.where(is_f, tbls[3], dec[1]))
    cu: Any = torch.exp(torch.clamp(st_c["l_prev_t"] - st_c["e_acc"][e_id], max=0.0)) if (st_c["use_lwd"] and st_c["l_prev_t"] is not None) else 1.0
    return e_id, e_id, t_e, bc1, torch.rsqrt(bc2), mv, cu


def _moe3d_commit_expert(
    e_id: int, p_2d: torch.Tensor, state: dict[str, Any], st_c: dict[str, Any],
    ex: tuple[Any, ...], out: tuple[Any, ...], use_cap: bool,
) -> int:
    kb = state.get("kahan_i8")
    if use_cap:
        ue = st_c["act_sc"][e_id]
        if out[5] is not None and kb is not None:
            kb[e_id].copy_(torch.where(ue & (~(st_c["skip_k"] & (ex[6] == 1.0))), out[5], kb[e_id]))
        for dst, src in ((p_2d, out[0]), (state["m_q"], out[1]), (state["v_q"], out[2]), (state["m_scale"], out[3]), (state["v_scale"], out[4])):
            dst[e_id].copy_(torch.where(ue, src, dst[e_id]))
        if st_c["use_lwd"] and st_c["e_acc"] is not None:
            st_c["e_acc"][e_id].copy_(torch.where(ue, st_c["l_next_t"], st_c["e_acc"][e_id]))
        return 0
    if out[5] is not None and kb is not None:
        kb[e_id].copy_(out[5])
    for dst, src in ((p_2d[ex[1]], out[0]), (state["m_q"][e_id], out[1]), (state["v_q"][e_id], out[2]), (state["m_scale"][e_id], out[3]), (state["v_scale"][e_id], out[4])):
        dst.copy_(src)
    if st_c["use_lwd"] and st_c["e_acc"] is not None:
        st_c["e_acc"][e_id] = st_c["l_next_f"]
    return 1


def _moe3d_step_one_expert(
    e_id: int, p_2d: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any],
    st_c: dict[str, Any], cfg: dict[str, Any], tbls: tuple[Any, ...],
) -> int:
    if not cfg["use_cap"] and int(st_c["mask"][e_id].item()) == 0:
        return 0
    ex = _moe3d_prep_expert_bc(e_id, state, st_c, cfg, tbls)
    kb = state.get("kahan_i8")
    out = _moe3d_expert_step_math(
        p_2d[ex[1]].to(dtype=torch.float32), g_2d[ex[1]].to(dtype=torch.float32),
        ex[5][0], ex[5][1], kb[e_id] if kb is not None else None, tbls[4], tbls[5],
        blocks_per_expert=tbls[6], expert_numel=cfg["ne"], pad_len=tbls[7], out_dtype=p_2d.dtype,
        e_seed=to_signed_i64(derive_expert_seed(cfg["seed"], ex[0])), step_arg=ex[2],
        lr_f=st_c["lr_f"], decay_f=st_c["dec_f"], bc1=ex[3], inv_bc1=1.0 / ex[3],
        inv_sqrt_bc2=ex[4], beta1=float(cfg["b1"]), beta2=float(cfg["b2"]), eps=float(cfg["eps"]),
        weight_decay=float(cfg["wd"]), eco_ef_gain=float(cfg["eco_g"]), eco_ef_cap=float(cfg["eco_c"]),
        weight_mode=cfg["mode"], use_cautious=cfg["cautious"], m_stochastic=cfg["m_sr"],
        m_codebook=cfg["cb"], philox_rounds=cfg["rounds"], nz_lr_t=st_c["nz_lr"],
        catchup_f=ex[6], cautious_max_scale=cfg["c_max"],
    )
    return _moe3d_commit_expert(e_id, p_2d, state, st_c, ex, out, cfg["use_cap"])
def _run_moe3d_cpu_ref(
    p_2d: torch.Tensor, g_src: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any], *,
    num_experts: int, expert_numel: int, lr: float | torch.Tensor, beta1: float, beta2: float,
    eps: float, weight_decay: float, eco_ef_gain: float, eco_ef_cap: float, base_seed: int,
    weight_mode: int, use_cautious: bool, m_stochastic: bool, m_codebook: str,
    lazy_expert_step: bool, active_expert_mask: torch.Tensor | None,
    expert_id_map: torch.Tensor | None, lr_scale: torch.Tensor | float | None,
    sparse_pg_indexing: bool, philox_rounds: int, use_cap: bool, cold_wd_policy: str, cautious_max_scale: float | None = None,
) -> int | torch.Tensor:
    cfg = {"policy": validate_cold_wd_policy(cold_wd_policy), "ne": expert_numel, "lr": lr, "b1": beta1, "b2": beta2, "eps": eps, "wd": weight_decay, "eco_g": eco_ef_gain, "eco_c": eco_ef_cap, "seed": base_seed, "mode": weight_mode, "cautious": use_cautious, "m_sr": m_stochastic, "cb": m_codebook, "lazy": lazy_expert_step, "mask": active_expert_mask, "eid_map": expert_id_map, "lr_scale": lr_scale, "sparse": sparse_pg_indexing, "rounds": philox_rounds, "use_cap": use_cap, "c_max": cautious_max_scale}
    if weight_mode == WEIGHT_MODE_BF16_INT8_KAHAN and state.get("kahan_i8") is None:
        state["kahan_i8"] = torch.zeros((num_experts, expert_numel), dtype=torch.int8, device=p_2d.device)
    n_slots = num_experts if use_cap else (int(state["m_q"].shape[0]) if sparse_pg_indexing else num_experts)
    if (st_c := _moe3d_init_lr_and_lazy(state, p_2d.device, n_slots, g_src, cfg)) is None:
        return 0
    bpe = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    pad_n = bpe * ADAMW4BIT_BLOCK_SIZE
    valid_1d = torch.ones(pad_n, dtype=torch.float32, device=p_2d.device)
    if pad_n > expert_numel:
        valid_1d[expert_numel:] = 0.0
    tbls = (make_codebook_tensor(m_codebook_levels(m_codebook), p_2d.device), make_codebook_tensor(DYN4_LEVELS_TUPLE, p_2d.device), pad_n, torch.zeros(pad_n, dtype=torch.float32, device=p_2d.device), valid_1d, torch.arange(pad_n // 2, device=p_2d.device, dtype=(torch.int32 if is_xla_device(p_2d.device) else torch.int64)), bpe, pad_n - expert_numel)
    updated = sum(_moe3d_step_one_expert(e_id, p_2d, g_2d, state, st_c, cfg, tbls) for e_id in range(n_slots))
    if use_cap:
        if isinstance(state.get("step"), torch.Tensor):
            state["step"].add_(1)
        else:
            state["step"] = torch.tensor(float(state.get("step") or 0) + 1.0, dtype=torch.float32, device=p_2d.device)
        return st_c["act_sc"].sum()
    state["step"] = int(state.get("step") or 0) + 1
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
