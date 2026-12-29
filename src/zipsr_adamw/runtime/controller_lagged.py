# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lagged global clip and non-finite guard helpers extracted from `controller.py`."""
from __future__ import annotations

import warnings
from typing import Any, cast

import torch

from ..core.runtime_hooks import begin_opt_monitor


def ensure_lagged_clip_buffers(ctrl: Any) -> None:
    if ctrl._accum_sq_norm_t is None:
        ctrl._accum_sq_norm_t = torch.zeros((), dtype=torch.float32, device=ctrl._clip_device)
    if ctrl._prev_norm_t is None:
        ctrl._prev_norm_t = torch.zeros((), dtype=torch.float32, device=ctrl._clip_device)
    if ctrl._lagged_lr_scale_t is None:
        ctrl._lagged_lr_scale_t = torch.ones((), dtype=torch.float32, device=ctrl._clip_device)
    if ctrl._step_has_nonfinite_t is None:
        ctrl._step_has_nonfinite_t = torch.zeros((), dtype=torch.float32, device=ctrl._clip_device)
    if ctrl._has_prev_norm_t is None:
        ctrl._has_prev_norm_t = torch.zeros((), dtype=torch.bool, device=ctrl._clip_device)


def reset_lagged_accum(ctrl: Any) -> None:
    if ctrl._accum_sq_norm_t is not None:
        ctrl._accum_sq_norm_t.zero_()
    if ctrl._step_has_nonfinite_t is not None:
        ctrl._step_has_nonfinite_t.zero_()
    if ctrl._step_nf_count_t is not None:
        ctrl._step_nf_count_t.zero_()
    ctrl._awaiting_step_finalize = False
    ctrl._final_step_touched_pids.clear()


def sib_guard_mode(ctrl: Any) -> str | None:
    base_opt = getattr(ctrl.optimizer, "base_optimizer", ctrl.optimizer)
    plugins = [
        pl for o in (ctrl.optimizer, base_opt)
        if isinstance(getattr(o, "_plugins", None), dict)
        for pl in o._plugins.values()
    ]
    for pl in plugins:
        gm = getattr(pl, "step_in_backward_mode", "reject") if type(pl).__name__ == "NonFiniteGradGuard" else None
        if gm in ("per_tensor", "zdr2_rollback"):
            return str(gm)
    return None


def per_tensor_nonfinite_lr_scale(ctrl: Any, g_used: torch.Tensor) -> torch.Tensor | None:
    if not ctrl.step_in_backward or sib_guard_mode(ctrl) is None:
        return None
    g_f32 = g_used if g_used.dtype is torch.float32 else g_used.float()
    is_fin = torch.isfinite(torch.linalg.vector_norm(g_f32))
    cdev = ctrl._clip_device
    nf_f = (~is_fin).to(device=cdev, dtype=torch.float32)
    if ctrl._step_has_nonfinite_t is None or ctrl._step_has_nonfinite_t.device != cdev:
        ctrl._step_has_nonfinite_t = torch.zeros((), dtype=torch.float32, device=cdev)
    if ctrl._step_nf_count_t is None or ctrl._step_nf_count_t.device != cdev:
        ctrl._step_nf_count_t = torch.zeros((), dtype=torch.float32, device=cdev)
    ctrl._step_has_nonfinite_t.copy_(torch.maximum(ctrl._step_has_nonfinite_t, nf_f))
    ctrl._step_nf_count_t.add_(nf_f)
    return is_fin.to(device=g_used.device, dtype=torch.float32)


def accum_and_get_lagged_lr_scale(ctrl: Any, g_used: torch.Tensor) -> torch.Tensor | None:
    if not (ctrl.step_in_backward and ctrl.lagged_global_clip):
        return None
    ensure_lagged_clip_buffers(ctrl)
    g_f32 = g_used if g_used.dtype is torch.float32 else g_used.float()
    p_norm = torch.linalg.vector_norm(g_f32)
    is_fin = torch.isfinite(p_norm)
    nf_f = (~is_fin).to(device=ctrl._step_has_nonfinite_t.device, dtype=torch.float32)
    ctrl._step_has_nonfinite_t.copy_(torch.maximum(ctrl._step_has_nonfinite_t, nf_f))
    if ctrl._step_nf_count_t is None or ctrl._step_nf_count_t.device != nf_f.device:
        ctrl._step_nf_count_t = torch.zeros((), dtype=torch.float32, device=nf_f.device)
    ctrl._step_nf_count_t.add_(nf_f)
    p_sq = p_norm * p_norm
    f32_max = torch.full_like(p_sq, torch.finfo(torch.float32).max)
    safe_sq = torch.where(is_fin, torch.where(torch.isfinite(p_sq), p_sq, f32_max), torch.zeros_like(p_sq))
    ctrl._accum_sq_norm_t.add_(safe_sq.to(device=ctrl._accum_sq_norm_t.device))
    base_scale = ctrl._lagged_lr_scale_t.to(device=g_used.device)
    return base_scale * is_fin.to(device=g_used.device, dtype=torch.float32)


def record_lagged_monitor_metrics(ctrl: Any) -> None:
    mon = ctrl.monitor if ctrl.monitor is not None else getattr(ctrl.optimizer, "monitor", None)
    if mon is None or not getattr(mon, "enabled", True):
        return
    if not getattr(ctrl.optimizer, "_monitor_step_begun", False):
        begin_opt_monitor(ctrl.optimizer, fallback_monitor=ctrl.monitor)
    mon.record_metrics(
        lagged_clip_triggered=(ctrl._lagged_lr_scale_t < 1.0).to(dtype=torch.float32),
        nonfinite_step_flag=ctrl._step_has_nonfinite_t,
    )


def finalize_lagged_clip_step(ctrl: Any) -> bool:
    if not (ctrl.step_in_backward and ctrl.lagged_global_clip):
        return False
    ensure_lagged_clip_buffers(ctrl)
    raw_norm = torch.sqrt(torch.clamp(ctrl._accum_sq_norm_t, min=0.0))
    safe_norm = torch.where(torch.isfinite(raw_norm), raw_norm, torch.zeros_like(raw_norm))
    if ctrl.lagged_clip_ema_beta > 0.0:
        beta = ctrl.lagged_clip_ema_beta
        ema_norm = beta * ctrl._prev_norm_t + (1.0 - beta) * safe_norm
        prev_n = torch.where(ctrl._has_prev_norm_t, ema_norm, safe_norm)
    else:
        prev_n = safe_norm
    has_nf = ctrl._step_has_nonfinite_t > 0.0
    new_scale = torch.clamp(float(ctrl.max_grad_norm) / (prev_n + 1e-6), max=1.0)
    ctrl._prev_norm_t.copy_(torch.where(has_nf, ctrl._prev_norm_t, prev_n))
    ctrl._lagged_lr_scale_t.copy_(torch.where(has_nf, ctrl._lagged_lr_scale_t, new_scale))
    ctrl._has_prev_norm_t.copy_(torch.where(has_nf, ctrl._has_prev_norm_t, torch.ones_like(ctrl._has_prev_norm_t)))
    ctrl._has_prev_norm = True
    ctrl._last_lagged_norm_t = ctrl._prev_norm_t.clone()
    record_lagged_monitor_metrics(ctrl)
    nf_detected = bool(float(cast(float, ctrl._step_has_nonfinite_t.tolist())) > 0.0)
    ctrl._accum_sq_norm_t.zero_()
    ctrl._step_has_nonfinite_t.zero_()
    return nf_detected


def maybe_warn_ga_scaling_contract(ctrl: Any) -> None:
    if ctrl._warned_ga_scaling_contract or ctrl.grad_accum <= 1 or not ctrl.use_transient_fp32_grad:
        return
    ctrl._warned_ga_scaling_contract = True
    contract = (
        "scale_grads_by_inv_ga=True (pass UNSCALED micro-loss.backward(); "
        "pre-dividing by grad_accum would cause 1/grad_accum^2 double scaling)"
        if ctrl.scale_grads_by_inv_ga else
        "scale_grads_by_inv_ga=False (pass pre-divided (loss / grad_accum).backward(); "
        "unscaled micro-losses would inflate accumulated gradients by grad_accum)"
    )
    warnings.warn(
        f"ZipsrEmb32StepController: transient FP32 grad accumulation is active with "
        f"grad_accum={ctrl.grad_accum} and {contract}.",
        UserWarning,
        stacklevel=3,
    )
