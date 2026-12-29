# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Drop-in Muon + `ZipSRAdamW` auxiliary optimizer ops."""
from __future__ import annotations
import copy
import math
import warnings
from collections import defaultdict
from collections.abc import Sequence
from typing import Any
import torch
import torch.nn as nn
from ..core.moe_lazy_decay import (
    apply_lazy_wd_to_row, normalize_active_expert_mask, scale_int8_e8m0_decay,
)
from ..core.primitives import unwrap_local as _unwrap_local
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, _name_matches_exempt_cautious,
    _name_matches_patterns, promote_embeddings_and_norms_to_fp32,
    split_zipsr_param_groups,
)
from .muon_int8_triton import MUON_INT8_BLOCK_SIZE, decode_e8m0_to_f32, encode_f32_to_e8m0
from .muon_ortho import batched_polar_express_3d, wrap_normuon_v_dtensor
from .muon_state import (
    _ASM_ADJUST_LR_MODES as _ASM_ADJUST_LR_MODES, _HARD_EMBED_TOKENS as _HARD_EMBED_TOKENS, _MUON_EXCLUDED_EXTRA_PATTERNS,
    _MuonLiveStateDict as _MuonLiveStateDict, _TOP_OUTPUT_PARENTS as _TOP_OUTPUT_PARENTS, _VALID_MUON_ADJUST_LR_MODES as _VALID_MUON_ADJUST_LR_MODES,
    _VALID_MUON_MOMENTUM_MODES as _VALID_MUON_MOMENTUM_MODES, _VALID_MUON_ORTHO_PRECONDS as _VALID_MUON_ORTHO_PRECONDS,
    _VALID_MUON_SCALE_DTYPES as _VALID_MUON_SCALE_DTYPES, _VALID_MUON_WEIGHT_MODES as _VALID_MUON_WEIGHT_MODES,
    _collect_structural_muon_exclusions, _init_muon_moe3d_lazy_entry as _init_muon_moe3d_lazy_entry,
    _is_final_output_head as _is_final_output_head, _is_hard_muon_excluded_name,
    _validate_muon_init_modes as _validate_muon_init_modes, _wrap_row_state_dtensor,
)
# Bounded RMS-matched LR anchored to Moonlight (Liu et al., arXiv:2502.16982v1, Section 2.2):
# full-rank semi-orthogonal outputs satisfy 0.2 / rms(O) == 0.2 * sqrt(max(M, N)).
MUON_RMS_MATCHED_TARGET_RMS: float = 0.2
MUON_RMS_MATCHED_MAX_GAIN_MULT: float = 1.50
MUON_RMS_MATCHED_MIN_RMS: float = 1e-8
def _resolve_rms_matched_eff_lr(lr: float, rows: int, cols: int, rms_val: float) -> float:
    """Compute bounded RMS-matched eff_lr, anchored to Moonlight (arXiv:2502.16982v1 Sec 2.2)."""
    if not math.isfinite(rms_val) or rms_val <= MUON_RMS_MATCHED_MIN_RMS:
        return 0.0
    moonlight_gain = MUON_RMS_MATCHED_TARGET_RMS * math.sqrt(float(max(1, rows, cols)))
    return float(lr) * min(MUON_RMS_MATCHED_TARGET_RMS / rms_val, MUON_RMS_MATCHED_MAX_GAIN_MULT * moonlight_gain)
def _run_ns5_ortho(mat: torch.Tensor, ns_steps: int, compute_dtype: torch.dtype | None, ortho_precond: str) -> torch.Tensor:
    if ortho_precond == "aurora_diag":
        w_dt = compute_dtype if compute_dtype is not None else (torch.bfloat16 if mat.dtype == torch.bfloat16 else torch.float32)
        return batched_polar_express_3d(mat.unsqueeze(0), ortho_method="ns5", steps=ns_steps, work_dtype=w_dt, ortho_precond=ortho_precond).squeeze(0)
    return newton_schulz_5(mat, steps=ns_steps, compute_dtype=compute_dtype)
def _all_gather_and_ortho(
    upd_local: torch.Tensor,
    p: torch.Tensor,
    ns_steps: int,
    *,
    compute_dtype: torch.dtype | None = None,
    ortho_precond: str = "none",
    rms_out: dict[int, float] | None = None,
) -> torch.Tensor:
    """Compute global Newton-Schulz orthogonalization for plain or sharded `DTensor` params."""
    if hasattr(p, "device_mesh") and hasattr(p, "placements"):
        placements = p.placements
        if any(type(pl).__name__ == "Shard" for pl in placements):
            from torch.distributed.tensor import DTensor, Replicate
            mesh = p.device_mesh
            g_shape = torch.Size(tuple(int(d) for d in p.shape))
            g_stride = (max(1, int(g_shape[1])), 1)
            upd_dt = DTensor.from_local(
                upd_local.contiguous(), device_mesh=mesh, placements=placements,
                run_check=False, shape=g_shape, stride=g_stride,
            )
            full_ortho = _run_ns5_ortho(upd_dt.full_tensor(), ns_steps, compute_dtype, ortho_precond)
            if rms_out is not None:
                rms_out[id(p)] = float(full_ortho.to(torch.float32).square().mean().sqrt().item())
            rep = [Replicate() for _ in placements]
            ortho_dt = DTensor.from_local(
                full_ortho.contiguous(), device_mesh=mesh, placements=rep,
                run_check=False, shape=g_shape, stride=g_stride,
            ).redistribute(mesh, placements)
            return ortho_dt.to_local().contiguous()
    ortho = _run_ns5_ortho(upd_local, ns_steps, compute_dtype, ortho_precond)
    if rms_out is not None:
        rms_out[id(p)] = float(ortho.to(torch.float32).square().mean().sqrt().item())
    return ortho
def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-dependency quintic Newton-Schulz orthogonalization (`G -> ~U V^T`)."""
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = grad.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32)
    )
    x_f32 = grad.to(dtype=torch.float32)
    transposed = x_f32.shape[0] > x_f32.shape[1]
    if transposed:
        x_f32 = x_f32.t()
    x = (x_f32 / (x_f32.norm() + float(eps))).to(dtype=work_dtype)
    for _ in range(max(1, int(steps))):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.t()
    return x.to(dtype=orig_dtype).contiguous()
def _is_muon_excluded_name(name: str, pats: Sequence[str]) -> bool:
    if _name_matches_exempt_cautious(name, pats):
        return True
    return _name_matches_patterns(name, _MUON_EXCLUDED_EXTRA_PATTERNS)
def split_muon_and_zipsr_param_groups(
    model: nn.Module,
    *,
    muon_lr: float = 0.02,
    aux_lr: float = 3e-4,
    weight_decay: float = 0.1,
    aux_weight_decay: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Partition `model` into `(muon_groups, zipsr_aux_groups, emb_ids, norm_ids)`."""
    eff_aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
    before_dtypes = {
        id(p): p.dtype for p in model.parameters() if p.requires_grad and p.is_floating_point()
    }
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        promote_dtypes=promote_dtypes,
    )
    if promote_dtypes:
        promoted_any = any(
            (
                id(p) in before_dtypes
                and p.dtype == torch.float32
                and before_dtypes[id(p)] != torch.float32
            )
            for p in model.parameters()
            if p.requires_grad and p.is_floating_point()
        )
        has_non_fp32 = any(
            p.dtype != torch.float32
            for p in model.parameters()
            if p.requires_grad and p.is_floating_point()
        )
        if promoted_any and has_non_fp32:
            warnings.warn(
                "MuonWithZipSRAux promoted embedding/norm parameters to FP32 while leaving "
                "other trainable weights in non-FP32 (e.g. BF16). Run forward passes under "
                "torch.amp.autocast(..., dtype=torch.bfloat16) or pass promote_dtypes=False.",
                UserWarning,
                stacklevel=2,
            )
    pats = tuple(exempt_patterns)
    hard_ids = _collect_structural_muon_exclusions(model)
    alias_names: dict[int, list[str]] = defaultdict(list)
    param_by_id: dict[int, nn.Parameter] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        pid = id(p)
        alias_names[pid].append(name)
        param_by_id.setdefault(pid, p)
    muon_params: list[nn.Parameter] = []
    muon_names: list[str] = []
    muon_ids: set[int] = set()
    for pid, p in param_by_id.items():
        names_for_p = alias_names[pid]
        if (
            p.is_floating_point()
            and _unwrap_local(p).ndim == 2
            and pid not in emb_ids
            and pid not in norm_ids
            and pid not in hard_ids
            and not any(
                _is_hard_muon_excluded_name(nm, p) or _is_muon_excluded_name(nm, pats)
                for nm in names_for_p
            )
        ):
            muon_params.append(p)
            muon_names.append(names_for_p[0])
            muon_ids.add(pid)
    # R-P1-1: preserve promote_embeddings/promote_norms safety tags in aux groups without recasting.
    q_groups, f_groups, _, _ = split_zipsr_param_groups(
        model,
        lr=float(aux_lr),
        weight_decay=eff_aux_wd,
        betas=betas,
        eps=float(eps),
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        promote_dtypes=False,
        exempt_cautious_patterns=pats,
    )
    aux_groups: list[dict[str, Any]] = []
    for grp in q_groups + f_groups:
        kept_p: list[nn.Parameter] = []
        kept_n: list[str] = []
        for p, name in zip(grp["params"], grp["param_names"], strict=True):
            if id(p) not in muon_ids:
                kept_p.append(p)
                kept_n.append(name)
        if kept_p:
            g_out = dict(grp)
            g_out["params"] = kept_p
            g_out["param_names"] = kept_n
            g_out["is_muon"] = False
            aux_groups.append(g_out)
    muon_groups: list[dict[str, Any]] = []
    if muon_params:
        muon_groups.append(
            {
                "params": muon_params,
                "param_names": muon_names,
                "lr": float(muon_lr),
                "weight_decay": float(weight_decay),
                "momentum": float(momentum),
                "nesterov": bool(nesterov),
                "ns_steps": int(ns_steps),
                "is_muon": True,
            }
        )
    return muon_groups, aux_groups, emb_ids, norm_ids
def _place_state(t: torch.Tensor, p_live: nn.Parameter, *, is_scale: bool = False) -> torch.Tensor:
    cloned = t.to(device=p_live.device).clone()
    return cloned if hasattr(t, "device_mesh") else _wrap_row_state_dtensor(cloned, p_live, is_scale=is_scale)  # fmt: skip
def _attach_normuon(
    entry: dict[str, Any], st_saved: dict[str, Any], p_live: nn.Parameter
) -> dict[str, Any]:
    nv = st_saved.get("normuon_v")
    if isinstance(nv, torch.Tensor):
        cloned = nv.to(device=p_live.device).clone()
        entry["normuon_v"] = cloned if hasattr(nv, "device_mesh") else wrap_normuon_v_dtensor(cloned, p_live)  # fmt: skip
    return entry
def _quant_buf_to_int8(
    buf_f32: torch.Tensor, scale_dtype: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = buf_f32.shape
    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
    m_blk = (torch.nn.functional.pad(buf_f32, (0, pad)) if pad else buf_f32).view(rows, n_blk, MUON_INT8_BLOCK_SIZE)  # fmt: skip
    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0
    if scale_dtype == "e8m0":
        e8_u8, s_eff = encode_f32_to_e8m0(torch.where(is_zero, torch.ones_like(amax), amax / 127.0))  # fmt: skip
        s_store = torch.where(is_zero, torch.full_like(e8_u8, 127), e8_u8)
        s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
    else:
        s_eff = torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30))
        s_store = s_eff
    q_blk = torch.clamp(torch.round(torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)), -127.0, 127.0).to(dtype=torch.int8)  # fmt: skip
    return q_blk.reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols].contiguous(), s_store.contiguous()  # fmt: skip
def _dequant_int8_to_f32(mq_loc: torch.Tensor, ms_raw: torch.Tensor) -> torch.Tensor:
    s_f32 = decode_e8m0_to_f32(ms_raw) if ms_raw.dtype == torch.uint8 else ms_raw.to(dtype=torch.float32)  # fmt: skip
    rows, cols = mq_loc.shape
    n_blk = ms_raw.shape[1]
    pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
    mq_pad = torch.nn.functional.pad(mq_loc, (0, pad)) if pad else mq_loc
    return (mq_pad.view(rows, n_blk, MUON_INT8_BLOCK_SIZE) * s_f32.view(rows, n_blk, 1)).reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols].contiguous()  # fmt: skip
def convert_loaded_muon_entry(
    p_live: nn.Parameter,
    st_saved: dict[str, Any],
    *,
    momentum_mode: str,
    scale_dtype: str,
) -> dict[str, Any]:
    """Convert legacy / mismatched Muon state entries & re-wrap DTensors (preserving normuon_v)."""
    if momentum_mode == "int8_block128" and "momentum_buffer" in st_saved and "m_q" not in st_saved:
        buf_f32 = _unwrap_local(st_saved["momentum_buffer"]).to(device=p_live.device, dtype=torch.float32)  # fmt: skip
        if buf_f32.ndim != 2:
            raise ValueError(f"Cannot convert non-2D momentum_buffer shape {tuple(buf_f32.shape)}")
        mq_loc, s_store = _quant_buf_to_int8(buf_f32, scale_dtype)
        return _attach_normuon(
            {"step": int(st_saved.get("step", 0)), "m_q": _place_state(mq_loc, p_live), "m_scale": _place_state(s_store, p_live, is_scale=True)},
            st_saved, p_live,
        )  # fmt: skip
    if momentum_mode == "fp32" and "m_q" in st_saved and "momentum_buffer" not in st_saved:
        mq_loc = _unwrap_local(st_saved["m_q"]).to(device=p_live.device, dtype=torch.float32)
        buf_f32 = _dequant_int8_to_f32(mq_loc, _unwrap_local(st_saved["m_scale"]).to(device=p_live.device))  # fmt: skip
        entry: dict[str, Any] = {"momentum_buffer": _place_state(buf_f32, p_live)}
        if "step" in st_saved:
            entry["step"] = int(st_saved["step"])
        return _attach_normuon(entry, st_saved, p_live)
    if momentum_mode == "int8_block128" and "m_q" in st_saved and "m_scale" in st_saved:
        ms_src = _unwrap_local(st_saved["m_scale"])
        want_u8 = scale_dtype == "e8m0"
        if want_u8 and ms_src.dtype != torch.uint8:
            mq_loc = _unwrap_local(st_saved["m_q"]).to(device=p_live.device, dtype=torch.float32)
            buf = _dequant_int8_to_f32(mq_loc, ms_src.to(device=p_live.device))
            mq_out, s_store = _quant_buf_to_int8(buf, "e8m0")
            entry = {"m_q": _place_state(mq_out, p_live), "m_scale": _place_state(s_store, p_live, is_scale=True)}  # fmt: skip
            if "step" in st_saved:
                entry["step"] = int(st_saved["step"])
            return _attach_normuon(entry, st_saved, p_live)
        if (not want_u8) and ms_src.dtype == torch.uint8:
            s_dec = decode_e8m0_to_f32(ms_src.to(device=p_live.device)).contiguous()
            out_dec = {k: (_place_state(s_dec, p_live, is_scale=True) if k == "m_scale" else (_place_state(v, p_live) if isinstance(v, torch.Tensor) else copy.deepcopy(v))) for k, v in st_saved.items() if k != "normuon_v"}  # fmt: skip
            return _attach_normuon(out_dec, st_saved, p_live)
    out = {k: (_place_state(v, p_live, is_scale=(k == "m_scale")) if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in st_saved.items() if k != "normuon_v"}  # fmt: skip
    return _attach_normuon(out, st_saved, p_live)
def _step_one_muon_moe3d_expert(
    p_e: torch.Tensor,
    g_e: torch.Tensor,
    entry: dict[str, Any],
    e_id: int,
    s_prev: int,
    cfg: dict[str, Any],
) -> None:
    sched = entry["schedule"]
    fac = sched.factor(s_prev, sched.step - 1) if s_prev < sched.step - 1 else 1.0
    if fac != 1.0:
        apply_lazy_wd_to_row(p_e, fac)
    if s_prev > 0 and (dt := max(0, (sched.step - 1) - s_prev)) > 0:
        scale_int8_e8m0_decay(entry["m_q"][e_id], entry["m_scale"][e_id], dt, entry["beta"])
    elif s_prev == 0:
        entry["m_q"][e_id].zero_()
        entry["m_scale"][e_id].fill_(127 if entry["m_scale"].dtype == torch.uint8 else 1.0)
    buf = _dequant_int8_to_f32(entry["m_q"][e_id], entry["m_scale"][e_id]).lerp(g_e.float(), 1.0 - entry["beta"])
    upd = g_e.float().lerp(buf, entry["beta"]) if cfg["nesterov"] else buf
    mq_n, ms_n = _quant_buf_to_int8(buf, "e8m0" if entry["m_scale"].dtype == torch.uint8 else "fp32")
    entry["m_q"][e_id].copy_(mq_n)
    entry["m_scale"][e_id].copy_(ms_n)
    ortho = newton_schulz_5(upd, steps=cfg["ns_steps"], compute_dtype=torch.float32)
    if cfg.get("asm_cfg") is not None:
        from .muon_asm import step_lazy_moe3d_asm_expert
        step_lazy_moe3d_asm_expert(p_e, ortho, entry, e_id, fac, cfg)
        return
    p_e.copy_((p_e.float() * (1.0 - cfg["lr"] * cfg["wd"]) - cfg["lr"] * ortho).to(dtype=p_e.dtype))


@torch.no_grad()
def step_muon_moe3d_lazy_inactive_wd(
    param: torch.Tensor,
    grad: torch.Tensor,
    entry: dict[str, Any],
    cfg: dict[str, Any],
    active_mask: torch.Tensor | None = None,
) -> int:
    """Sparse 3D MoE Muon `inactive_wd_only` step (NOT equivalent to dense Muon)."""
    p_loc, g_loc = _unwrap_local(param), _unwrap_local(grad)
    cur_step = entry["schedule"].advance(cfg["lr"], cfg["wd"])
    mask = ((g_loc.view(int(p_loc.shape[0]), -1) != 0).any(dim=1) if active_mask is None else normalize_active_expert_mask(active_mask, int(p_loc.shape[0]), p_loc.device) > 0)
    active_ids = [int(i) for i in torch.nonzero(mask, as_tuple=False).reshape(-1).tolist()]
    ls_cpu = entry["tracker"].i32_view(cur_step).detach().cpu().tolist()
    for e_id in active_ids:
        _step_one_muon_moe3d_expert(p_loc[e_id], g_loc[e_id], entry, e_id, int(ls_cpu[e_id]), cfg)
    entry["tracker"].mark_active(cur_step, mask)
    return len(active_ids)


@torch.no_grad()
def flush_muon_moe3d_lazy_entry(param: torch.Tensor, entry: dict[str, Any]) -> int:
    """Flush lagging 3D MoE Muon slots via exact `D_wd(s, T)` and momentum decay (no ortho)."""
    sched, tracker = entry["schedule"], entry["tracker"]
    cur_step = sched.step
    pending = tracker.pending_indices(cur_step)
    if not pending:
        return 0
    p_loc = _unwrap_local(param)
    ls_cpu = tracker.i32_view(cur_step).detach().cpu().tolist()
    for e_id in pending:
        s_prev = int(ls_cpu[e_id])
        fac = sched.factor(s_prev, cur_step)
        if fac != 1.0:
            apply_lazy_wd_to_row(p_loc[e_id], fac)
            if "w_sq_sum" in entry and entry["w_sq_valid"][e_id]:
                entry["w_sq_sum"][e_id].mul_(float(fac) * float(fac))
        if s_prev > 0:
            scale_int8_e8m0_decay(entry["m_q"][e_id], entry["m_scale"][e_id], cur_step - s_prev, entry["beta"])
    tracker.mark_all_synced(cur_step)
    return len(pending)


from .muon_graph_ops import (  # noqa: E402, F401
    resolve_rms_matched_eff_lr_device,
    step_muon_moe3d_capturable_masked,
)
