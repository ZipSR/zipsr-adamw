# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Validation, state serialization, ZDR2 rollback, and plugin finalize helpers for step controller."""

from __future__ import annotations
import math
import warnings
from typing import Any
import torch
import torch.distributed as dist
import torch.nn as nn
from ..core.primitives import is_dtensor as _is_dtensor


def validate_controller_init(
    grad_accum: int,
    use_transient: bool | str,
    ema_beta: float,
    lagged_clip: bool,
    max_norm: float | None,
) -> None:
    if int(grad_accum) < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if use_transient not in (True, False, "auto"):
        raise ValueError(f"use_transient_fp32_grad must be bool or 'auto', got {use_transient!r}")
    if not (0.0 <= float(ema_beta) < 1.0):
        raise ValueError(f"lagged_clip_ema_beta must be in [0.0, 1.0), got {ema_beta}")
    if lagged_clip and (
        max_norm is None or not math.isfinite(float(max_norm)) or float(max_norm) <= 0.0
    ):
        raise ValueError(
            f"lagged_global_clip=True requires a finite positive max_grad_norm, got {max_norm!r}"
        )


def validate_step_in_backward(ctrl: Any) -> None:
    base_opt_chk: Any = getattr(ctrl.optimizer, "base_optimizer", ctrl.optimizer)
    for pl in (getattr(base_opt_chk, "_plugins", None) or {}).values():
        if type(pl).__name__ == "NonFiniteGradGuard":
            gm = getattr(pl, "step_in_backward_mode", "reject")
            if gm not in ("per_tensor", "zdr2_rollback"):
                raise ValueError(
                    "step_in_backward=True is incompatible with NonFiniteGradGuard (backward-hook steps bypass ZipSRAdamW.step() and on_step_pre)."
                )
            if gm == "per_tensor" and not getattr(pl, "_warned_sib_per_tensor", False):
                pl._warned_sib_per_tensor = True
                warnings.warn(
                    "NonFiniteGradGuard(step_in_backward_mode='per_tensor'): without ZDR2, in-place BF16-SR and 4-bit updates from earlier layers are irreversible; this mode skips only non-finite individual tensors (not global atomic rollback).",
                    UserWarning,
                    stacklevel=3,
                )
    if ctrl.scaler is not None or getattr(base_opt_chk, "_grad_scaler", None) is not None:
        raise ValueError(
            "step_in_backward=True cannot be combined with GradScaler (requires global unscale)."
        )
    if ctrl.max_grad_norm is not None and not ctrl.lagged_global_clip:
        raise ValueError(
            "step_in_backward=True is incompatible with global max_grad_norm; use per_param_clip_norm, pass lagged_global_clip=True, or disable step_in_backward."
        )
    if ctrl.lagged_global_clip and (
        ctrl.max_grad_norm is None
        or not math.isfinite(float(ctrl.max_grad_norm))
        or float(ctrl.max_grad_norm) <= 0.0
    ):
        raise ValueError(
            f"lagged_global_clip=True requires a finite positive max_grad_norm, got {ctrl.max_grad_norm!r}"
        )
    if ctrl.ddp_controller is not None:
        raise ValueError(
            "step_in_backward=True cannot be combined with DDPTransientFP32GradController."
        )
    ddp_cls = nn.parallel.DistributedDataParallel
    if isinstance(ctrl.model, ddp_cls) or any(isinstance(m, ddp_cls) for m in ctrl.model.modules()):
        raise ValueError(
            "step_in_backward=True is incompatible with DistributedDataParallel (DDP fires post_accumulate_grad_hook before bucket all-reduce); switch to preset='small_cluster_fsdp2' (FSDP2 post-reduce-scatter) or LocalStepsZDR2Wrapper."
        )
    for p in ctrl._params:
        if _is_dtensor(p):
            raise RuntimeError(
                "step_in_backward=True does not support DTensor / FSDP2 sharded parameters."
            )
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        raise ValueError(
            "step_in_backward=True on ZipsrEmb32StepController does not support multi-rank non-DTensor models (would step on unreduced rank-local gradients and diverge); use DDPTransientFP32GradController for DDP or FSDP2StepInBackwardController for FSDP2."
        )


def controller_state_dict(ctrl: Any) -> dict[str, Any]:
    return {
        "prev_norm_t": (
            ctrl._prev_norm_t.detach().to(device="cpu", dtype=torch.float32).clone()
            if ctrl._prev_norm_t is not None
            else None
        ),
        "lagged_lr_scale_t": (
            ctrl._lagged_lr_scale_t.detach().to(device="cpu", dtype=torch.float32).clone()
            if ctrl._lagged_lr_scale_t is not None
            else None
        ),
        "has_prev_norm_t": (
            ctrl._has_prev_norm_t.detach().to(device="cpu", dtype=torch.bool).clone()
            if ctrl._has_prev_norm_t is not None
            else None
        ),
        "has_prev_norm": bool(ctrl._has_prev_norm),
        "microstep_idx": int(ctrl._microstep_idx),
    }


def load_controller_state_dict(ctrl: Any, state_dict: dict[str, Any]) -> None:
    if not isinstance(state_dict, dict):
        raise ValueError(f"controller state_dict must be a dict, got {type(state_dict).__name__}")
    if ctrl.lagged_global_clip:
        ctrl._ensure_lagged_clip_buffers()
    for key, attr, dt in (
        ("prev_norm_t", "_prev_norm_t", torch.float32),
        ("lagged_lr_scale_t", "_lagged_lr_scale_t", torch.float32),
        ("has_prev_norm_t", "_has_prev_norm_t", torch.bool),
    ):
        val = state_dict.get(key)
        if val is not None:
            if getattr(ctrl, attr) is None:
                ctrl._ensure_lagged_clip_buffers()
            getattr(ctrl, attr).copy_(
                torch.as_tensor(val, dtype=dt, device=ctrl._clip_device).reshape(())
            )
    if "has_prev_norm" in state_dict:
        ctrl._has_prev_norm = bool(state_dict["has_prev_norm"])
    if "microstep_idx" in state_dict:
        ctrl._microstep_idx = int(state_dict["microstep_idx"])
    ctrl._awaiting_step_finalize = False
    ctrl._final_step_touched_pids.clear()


def step_param_zdr2(
    ctrl: Any, param: nn.Parameter, g_ov: torch.Tensor, eff_ls: torch.Tensor | None, pid: int
) -> None:
    if param.dtype != torch.bfloat16 or not param.is_contiguous():
        ctrl._zdr2_deferred.append((param, g_ov, eff_ls, pid))
        return
    from ..sync.branch_table import WeightBranchTable
    from ..sync.delta_math import compute_signed_ulp_delta
    from ..sync.ring import VersionedDeltaRing

    base_opt: Any = getattr(ctrl.optimizer, "base_optimizer", ctrl.optimizer)
    st_map = getattr(base_opt, "state", None)
    old_st = st_map.get(param) if isinstance(st_map, dict) else None
    snap = (
        None
        if not old_st
        else {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in old_st.items()
        }
    )
    w_before = param.detach().clone()
    ctrl.optimizer.step_single_param(
        param, grad_override=g_ov, **({"lr_scale": eff_ls} if eff_ls is not None else {})
    )
    patch = compute_signed_ulp_delta(str(pid), w_before, param.detach())
    if ctrl._zdr2_table is None:
        ctrl._zdr2_table = WeightBranchTable(VersionedDeltaRing(capacity=4))
        ctrl._zdr2_table.branch("sib_step", version=0)
    if patch.indices_i32.numel() > 0:
        ctrl._zdr2_table.append_branch_step("sib_step", [patch], clone=False)
        ctrl._zdr2_patches.append((param, patch))
    ctrl._zdr2_state_snaps.append((param, snap))


def rollback_zdr2_state(ctrl: Any) -> None:
    if ctrl._zdr2_table is not None and ctrl._zdr2_patches:
        target_map = {str(id(p)): p.detach() for p, _ in ctrl._zdr2_patches}
        ctrl._zdr2_table.checkout_delta("sib_step", ("sib_step", 0), target_params=target_map)
    base_opt: Any = getattr(ctrl.optimizer, "base_optimizer", ctrl.optimizer)
    st_map = getattr(base_opt, "state", None)
    if isinstance(st_map, dict):
        for p, snap in reversed(ctrl._zdr2_state_snaps):
            st_map.pop(p, None) if snap is None else st_map.__setitem__(p, snap)


def finalize_zdr2_step(ctrl: Any, nf_detected: bool) -> None:
    if ctrl._sib_guard_mode() != "zdr2_rollback":
        return
    try:
        if nf_detected:
            rollback_zdr2_state(ctrl)
        else:
            for p, g_ov, eff_ls, _pid in ctrl._zdr2_deferred:
                ctrl.optimizer.step_single_param(
                    p, grad_override=g_ov, **({"lr_scale": eff_ls} if eff_ls is not None else {})
                )
    finally:
        ctrl._zdr2_table = None
        ctrl._zdr2_patches.clear()
        ctrl._zdr2_state_snaps.clear()
        ctrl._zdr2_deferred.clear()


def finalize_sib_plugins_and_monitor(ctrl: Any, nf_detected: bool, nf_cnt: int) -> None:
    from ..core.runtime_hooks import StepContext, begin_opt_monitor, finish_opt_monitor

    base_opt = getattr(ctrl.optimizer, "base_optimizer", ctrl.optimizer)
    zdr2_skipped = bool(nf_detected and ctrl._sib_guard_mode() == "zdr2_rollback")
    if not zdr2_skipped:
        for obj in (ctrl.optimizer, *((base_opt,) if base_opt is not ctrl.optimizer else ())):
            if hasattr(obj, "_global_step"):
                obj._global_step = int(getattr(obj, "_global_step", 0)) + 1
    mon = (
        ctrl.monitor
        if ctrl.monitor is not None
        else getattr(base_opt, "monitor", getattr(ctrl.optimizer, "monitor", None))
    )
    try:
        plugins = getattr(base_opt, "_plugins", None) or (
            getattr(ctrl.optimizer, "_plugins", None) if base_opt is not ctrl.optimizer else None
        )
        if plugins:
            s_ctx = StepContext(
                step=int(getattr(base_opt, "_global_step", 0)),
                has_nonfinite=nf_detected,
                metadata={"step_in_backward": True, "nonfinite_tensor_count": nf_cnt, "zdr2_step_skipped": zdr2_skipped},
            )
            for plugin in list(plugins.values()):
                plugin.on_step_post(base_opt, s_ctx)
        if mon is not None and getattr(mon, "enabled", True):
            if not getattr(base_opt, "_monitor_step_begun", False):
                begin_opt_monitor(base_opt, fallback_monitor=ctrl.monitor)
            finish_opt_monitor(base_opt, fallback_monitor=ctrl.monitor)
    finally:
        for obj in (base_opt, *((ctrl.optimizer,) if base_opt is not ctrl.optimizer else ())):
            if hasattr(obj, "_monitor_step_begun"):
                obj._monitor_step_begun = False
