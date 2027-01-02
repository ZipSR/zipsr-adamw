# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Step controller for gradient accumulation, transient FP32 grads, and `step_in_backward`."""
from __future__ import annotations
import contextlib
import warnings
from collections.abc import Iterable, Iterator
from typing import Any, cast
import torch
import torch.nn as nn
from .core.grad_source import validate_main_grad_controller_compat
from .runtime.controller_helpers import (
    controller_state_dict, finalize_sib_plugins_and_monitor, finalize_zdr2_step,
    load_controller_state_dict, rollback_zdr2_state, step_param_zdr2,
    validate_controller_init as _validate_controller_init,
    validate_step_in_backward,
)
DEFAULT_TRANSIENT_FP32_MIN_GA: int = 5
class ZipsrEmb32StepController:
    """Coordinate microstep accumulation, optional transient FP32 grads, and safe backwar..."""
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        grad_accum: int = 1,
        use_transient_fp32_grad: bool | str = "auto",
        transient_fp32_min_grad_accum: int = DEFAULT_TRANSIENT_FP32_MIN_GA,
        scale_grads_by_inv_ga: bool = False,
        step_in_backward: bool = False,
        max_grad_norm: float | None = None,
        per_param_clip_norm: float | None = None,
        lagged_global_clip: bool = False,
        lagged_clip_ema_beta: float = 0.0,
        ddp_controller: Any | None = None,
        scaler: Any | None = None,
        monitor: Any | None = None,
    ) -> None:
        _validate_controller_init(grad_accum, use_transient_fp32_grad, lagged_clip_ema_beta, lagged_global_clip, max_grad_norm)
        self.model, self.grad_accum = model, int(grad_accum)
        self.optimizer: Any = optimizer
        self.transient_fp32_min_grad_accum = max(1, int(transient_fp32_min_grad_accum))
        self.use_transient_fp32_grad_setting = use_transient_fp32_grad
        self.scale_grads_by_inv_ga, self.step_in_backward = bool(scale_grads_by_inv_ga), bool(step_in_backward)
        self.max_grad_norm, self.per_param_clip_norm = max_grad_norm, per_param_clip_norm
        self.lagged_global_clip, self.lagged_clip_ema_beta = bool(lagged_global_clip), float(lagged_clip_ema_beta)
        self.ddp_controller, self.scaler, self.monitor = ddp_controller, scaler, monitor
        self._params: list[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
        self._params_by_id = {id(p): p for p in self._params}
        self._param_pos_by_id = {id(p): i for i, p in enumerate(self._params)}
        self._fp32_grads: dict[int, torch.Tensor] = {}
        self._touched_ids: set[int] = set()
        self._hook_handles: list[Any] = []
        self._microstep_idx, self._warned_ga_scaling_contract = 0, False
        self._clip_device = self._params[0].device if self._params else torch.device("cpu")
        self._accum_sq_norm_t: torch.Tensor | None = None
        self._prev_norm_t: torch.Tensor | None = None
        self._lagged_lr_scale_t: torch.Tensor | None = None
        self._step_has_nonfinite_t: torch.Tensor | None = None
        self._step_nf_count_t: torch.Tensor | None = None
        self._has_prev_norm_t: torch.Tensor | None = None
        self._last_lagged_norm_t: torch.Tensor | None = None
        self._has_prev_norm = self._awaiting_step_finalize = False
        self._final_step_touched_pids: set[int] = set()
        self._zdr2_patches: list[tuple[nn.Parameter, Any]] = []
        self._zdr2_state_snaps: list[tuple[nn.Parameter, dict[str, Any] | None]] = []
        self._zdr2_deferred: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor | None, int]] = []
        self._zdr2_table: Any = None
        if self.step_in_backward:
            self._validate_step_in_backward()
        opt_base: Any = getattr(optimizer, "base_optimizer", optimizer)
        validate_main_grad_controller_compat(bool(getattr(opt_base, "use_main_grad", False)), self)
        opt_base._step_controller = self
        if self.step_in_backward and self.lagged_global_clip:
            self._ensure_lagged_clip_buffers()
        if self.use_transient_fp32_grad or self.step_in_backward:
            self.install_backward_hooks()
    def _validate_step_in_backward(self) -> None:
        validate_step_in_backward(self)
    def state_dict(self) -> dict[str, Any]:
        """Serialize lagged clipping buffers and microstep state for checkpoint resume."""
        return controller_state_dict(self)
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore lagged clipping buffers and microstep state onto `_clip_device`."""
        load_controller_state_dict(self, state_dict)
    def _ensure_lagged_clip_buffers(self) -> None:
        from .runtime.controller_lagged import ensure_lagged_clip_buffers
        ensure_lagged_clip_buffers(self)
    def _reset_lagged_accum(self) -> None:
        from .runtime.controller_lagged import reset_lagged_accum
        reset_lagged_accum(self)
    def _sib_guard_mode(self) -> str | None:
        from .runtime.controller_lagged import sib_guard_mode
        return sib_guard_mode(self)
    def _per_tensor_guard(self) -> Any:
        return self._sib_guard_mode()
    def _per_tensor_nonfinite_lr_scale(self, g_used: torch.Tensor) -> torch.Tensor | None:
        from .runtime.controller_lagged import per_tensor_nonfinite_lr_scale
        return per_tensor_nonfinite_lr_scale(self, g_used)
    def _resolve_eff_lr_scale(self, g_used: torch.Tensor) -> torch.Tensor | None:
        eff = self._accum_and_get_lagged_lr_scale(g_used)
        return eff if eff is not None else self._per_tensor_nonfinite_lr_scale(g_used)
    def _accum_and_get_lagged_lr_scale(self, g_used: torch.Tensor) -> torch.Tensor | None:
        from .runtime.controller_lagged import accum_and_get_lagged_lr_scale
        return accum_and_get_lagged_lr_scale(self, g_used)
    def _finalize_lagged_clip_step(self) -> bool:
        from .runtime.controller_lagged import finalize_lagged_clip_step
        return finalize_lagged_clip_step(self)
    def _record_lagged_monitor_metrics(self) -> None:
        from .runtime.controller_lagged import record_lagged_monitor_metrics
        record_lagged_monitor_metrics(self)
    def _maybe_warn_ga_scaling_contract(self) -> None:
        from .runtime.controller_lagged import maybe_warn_ga_scaling_contract
        maybe_warn_ga_scaling_contract(self)
    @property
    def use_transient_fp32_grad(self) -> bool:
        """Resolved boolean indicating whether transient FP32 gradient accumulation is active."""
        if self.use_transient_fp32_grad_setting == "auto":
            return self.grad_accum >= self.transient_fp32_min_grad_accum
        return bool(self.use_transient_fp32_grad_setting)
    @property
    def active_transient_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._fp32_grads.values())
    @property
    def has_transient_grads(self) -> bool:
        return bool(self._fp32_grads)
    def _inv_ga(self) -> float:
        return (1.0 / float(self.grad_accum)) if self.scale_grads_by_inv_ga else 1.0
    def _clip_per_param_device(self, grad: torch.Tensor) -> torch.Tensor:
        """Pure device-side L2 clip with zero host `.item()` synchronization."""
        if self.per_param_clip_norm is None:
            return grad
        max_n = float(self.per_param_clip_norm)
        g_norm = torch.linalg.vector_norm(grad.float())
        coef = torch.clamp(max_n / (g_norm + 1e-6), max=1.0).to(device=grad.device)
        return grad * coef if grad.dtype == torch.float32 else (grad.float() * coef).to(dtype=grad.dtype)
    def _clip_per_param_inplace(self, grad: torch.Tensor) -> None:
        if self.per_param_clip_norm is None:
            return
        max_n = float(self.per_param_clip_norm)
        g_norm = torch.linalg.vector_norm(grad.float())
        coef = torch.clamp(max_n / (g_norm + 1e-6), max=1.0).to(device=grad.device)
        if grad.dtype == torch.float32:
            grad.mul_(coef)
        else:
            grad.copy_(grad.float().mul_(coef).to(dtype=grad.dtype))
    def _step_param_from_hook(self, param: nn.Parameter, t: torch.Tensor, pid: int) -> None:
        if pid in self._final_step_touched_pids:
            raise RuntimeError("step_in_backward=True detected consecutive final microsteps without an intervening controller.step(); call controller.step() after each optimizer step.")
        self._final_step_touched_pids.add(pid)
        g_src = t.grad.detach() if t.grad is not None else torch.empty(0)
        if self.use_transient_fp32_grad:
            g_ov = g_src.to(dtype=torch.float32)
            if self._inv_ga() != 1.0:
                g_ov.mul_(self._inv_ga())
            if (prev := self._fp32_grads.pop(pid, None)) is not None:
                g_ov.add_(prev)
        else:
            g_ov = g_src * self._inv_ga() if self.scale_grads_by_inv_ga else g_src.clone()
        self._clip_per_param_inplace(g_ov)
        eff_ls = self._resolve_eff_lr_scale(g_ov)
        t.grad = None
        if self._sib_guard_mode() == "zdr2_rollback" and hasattr(self.optimizer, "step_single_param"):
            self._step_param_zdr2(param, g_ov, eff_ls, pid)
        elif hasattr(self.optimizer, "step_single_param"):
            self.optimizer.step_single_param(param, grad_override=g_ov, **({"lr_scale": eff_ls} if eff_ls is not None else {}))
        if hasattr(self.optimizer, "prefetch_param") and (p_pos := self._param_pos_by_id.get(pid)) is not None and p_pos > 0:
            self.optimizer.prefetch_param(self._params[p_pos - 1])
        self._touched_ids.discard(pid)
    def _step_param_zdr2(self, param: nn.Parameter, g_ov: torch.Tensor, eff_ls: torch.Tensor | None, pid: int) -> None:
        step_param_zdr2(self, param, g_ov, eff_ls, pid)
    def _rollback_zdr2_state(self) -> None:
        rollback_zdr2_state(self)
    def _finalize_zdr2_step(self, nf_detected: bool) -> None:
        finalize_zdr2_step(self, nf_detected)
    def _accum_transient_from_hook(self, t: torch.Tensor, pid: int) -> None:
        g_f32 = t.grad.detach().to(dtype=torch.float32) if t.grad is not None else torch.empty(0)
        if self._inv_ga() != 1.0:
            g_f32.mul_(self._inv_ga())
        prev = self._fp32_grads.get(pid)
        if prev is None:
            self._fp32_grads[pid] = g_f32.clone()
        else:
            prev.add_(g_f32)
        self._touched_ids.add(pid)
        t.grad = None
    def install_backward_hooks(self) -> None:
        """Register post-accumulate gradient hooks for transient FP32 or `step_in_backward`."""
        self.remove_hooks()
        if not (self.use_transient_fp32_grad or self.step_in_backward):
            return
        if self.step_in_backward:
            self._validate_step_in_backward()
        for p in self._params:
            if hasattr(p, "register_post_accumulate_grad_hook"):
                def _hook(t: torch.Tensor, _p: nn.Parameter = p) -> None:
                    if t.grad is None:
                        return
                    if self.step_in_backward and (self._microstep_idx == self.grad_accum - 1):
                        self._step_param_from_hook(_p, t, id(_p))
                    elif self.use_transient_fp32_grad:
                        self._accum_transient_from_hook(t, id(_p))
                self._hook_handles.append(p.register_post_accumulate_grad_hook(_hook))
    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
    def register_params(self, params: Iterable[nn.Parameter]) -> list[nn.Parameter]:
        """Track newly unfrozen parameters and attach backward hooks if already active."""
        existing = {id(p) for p in self._params}
        added: list[nn.Parameter] = []
        for p in params:
            if id(p) in existing or not p.requires_grad:
                continue
            existing.add(id(p))
            self._params.append(p)
            self._param_pos_by_id[id(p)] = len(self._params) - 1
            self._params_by_id[id(p)] = p
            added.append(p)
        if added and self._hook_handles:
            self.install_backward_hooks()
        return added
    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Track microstep index for `step_in_backward` and DDP sync gating."""
        self._maybe_warn_ga_scaling_contract()
        is_final_ms = self.step_in_backward and (int(microstep_idx) == self.grad_accum - 1)
        if is_final_ms and self._awaiting_step_finalize:
            raise RuntimeError(
                "step_in_backward=True detected consecutive final microsteps without an "
                "intervening controller.step(); call controller.step() after each optimizer step."
            )
        prev_idx = self._microstep_idx
        self._microstep_idx = int(microstep_idx)
        if self.ddp_controller is not None:
            self.ddp_controller.set_sync_microstep(microstep_idx == self.grad_accum - 1)
        try:
            yield
        except BaseException:
            self._reset_lagged_accum()
            self._zdr2_table = None
            self._zdr2_patches.clear()
            self._zdr2_state_snaps.clear()
            self._zdr2_deferred.clear()
            raise
        else:
            if is_final_ms:
                self._awaiting_step_finalize = True
        finally:
            self._microstep_idx = prev_idx
            if self.ddp_controller is not None:
                self.ddp_controller.set_sync_microstep(prev_idx == self.grad_accum - 1)
    def accumulate_from_native_grads(self, *, clear_native_grads: bool = True) -> int:
        """Manually fold current `p.grad` tensors into transient FP32 buffers (no hooks needed)."""
        if not self.use_transient_fp32_grad:
            return 0
        self._maybe_warn_ga_scaling_contract()
        alpha = self._inv_ga()
        count = 0
        for p in self._params:
            if p.grad is None:
                continue
            pid = id(p)
            g_f32 = p.grad.detach().to(dtype=torch.float32, copy=(alpha != 1.0))
            if alpha != 1.0:
                g_f32.mul_(alpha)
            prev = self._fp32_grads.get(pid)
            if prev is None:
                self._fp32_grads[pid] = g_f32.clone()
            else:
                prev.add_(g_f32)
            self._touched_ids.add(pid)
            if clear_native_grads:
                p.grad = None
            count += 1
        return count
    def get_transient_grad(self, param: torch.Tensor) -> torch.Tensor | None:
        """Return accumulated FP32 transient gradient for `param`, if present."""
        return self._fp32_grads.get(id(param))
    def sync_transient_to_params(self) -> None:
        """Pass transient FP32 gradients cleanly via optimizer override map for BF16 params."""
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        for pid, g_f32 in self._fp32_grads.items():
            p = self._params_by_id.get(pid)
            if p is None:
                continue
            if p.dtype == g_f32.dtype:
                p.grad = g_f32
            elif isinstance(overrides, dict):
                overrides[pid] = g_f32
            else:
                p.grad = g_f32.to(dtype=p.dtype)
    def clip_grads(self) -> torch.Tensor | None:
        """Apply optional per-parameter (device-only) or global L2 gradient clipping."""
        clip_fn = getattr(self.optimizer, "clip_grad_norm_", None)
        if self.max_grad_norm is not None and callable(clip_fn):
            if self.per_param_clip_norm is not None:
                overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
                for p in self._params:
                    g = (
                        overrides.get(id(p))
                        if isinstance(overrides, dict) and id(p) in overrides
                        else p.grad
                    )
                    if g is not None:
                        self._clip_per_param_inplace(g)
            return clip_fn(float(self.max_grad_norm))
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        active_grads: list[torch.Tensor] = []
        for p in self._params:
            g = (
                overrides.get(id(p))
                if isinstance(overrides, dict) and id(p) in overrides
                else p.grad
            )
            if g is not None:
                active_grads.append(g)
        if not active_grads:
            return None
        if self.per_param_clip_norm is not None:
            for g in active_grads:
                self._clip_per_param_inplace(g)
        if self.max_grad_norm is not None:
            sq_sums = torch.stack([(g.float() * g.float()).sum() for g in active_grads])
            total_norm = torch.sqrt(sq_sums.sum())
            coef = torch.clamp(float(self.max_grad_norm) / (total_norm + 1e-6), max=1.0)
            for g in active_grads:
                c_dev = coef.to(device=g.device)
                if g.dtype == torch.float32:
                    g.mul_(c_dev)
                else:
                    g.copy_(g.float().mul_(c_dev).to(dtype=g.dtype))
            return total_norm
        return None
    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None:
        """Free transient FP32 buffers while respecting `zero_grad(set_to_none=False)`."""
        self._fp32_grads.clear()
        self._touched_ids.clear()
        overrides = getattr(self.optimizer, "_transient_grad_overrides", None)
        if isinstance(overrides, dict):
            overrides.clear()
        if clear_native_grads:
            for p in self._params:
                p.grad = None
        if self.ddp_controller is not None:
            self.ddp_controller.release_transient_grads(clear_native_grads=clear_native_grads)
    def _flush_pending_sib_grads(self) -> int:
        flushed = 0
        for pid in list(self._fp32_grads.keys()):
            p, g_f32 = self._params_by_id.get(pid), self._fp32_grads.pop(pid, None)
            if p is None or g_f32 is None:
                continue
            if p.grad is not None:
                g_src = p.grad.detach().to(dtype=torch.float32)
                g_f32.add_(g_src.mul_(self._inv_ga()) if self._inv_ga() != 1.0 else g_src)
                p.grad = None
            self._dispatch_single_step(p, g_f32, pid)
            flushed += 1
        for p in self._params:
            if p.grad is None:
                continue
            g_src = p.grad.detach() * self._inv_ga() if self.scale_grads_by_inv_ga else p.grad.detach().clone()
            p.grad = None
            self._dispatch_single_step(p, g_src, id(p))
            flushed += 1
        return flushed
    def _dispatch_single_step(self, p: nn.Parameter, grad: torch.Tensor, pid: int) -> None:
        self._clip_per_param_inplace(grad)
        eff_ls = self._resolve_eff_lr_scale(grad)
        if hasattr(self.optimizer, "step_single_param"):
            self.optimizer.step_single_param(p, grad_override=grad, **({"lr_scale": eff_ls} if eff_ls is not None else {}))
        self._touched_ids.discard(pid)
    def _finalize_sib_plugins_and_monitor(self, nf_detected: bool, nf_cnt: int) -> None:
        finalize_sib_plugins_and_monitor(self, nf_detected, nf_cnt)
    def _step_in_backward_finalize(self, set_to_none: bool) -> dict[str, Any]:
        if not self._hook_handles:
            raise RuntimeError("step_in_backward=True requires backward hooks to be installed; call install_backward_hooks() before backward().")
        try:
            flushed = self._flush_pending_sib_grads()
            nf_cnt = int(float(cast(float, self._step_nf_count_t.tolist()))) if self._step_nf_count_t is not None else 0
            if self._step_nf_count_t is not None:
                self._step_nf_count_t.zero_()
            nf_detected = self._finalize_lagged_clip_step()
            if not nf_detected and not self.lagged_global_clip and self._step_has_nonfinite_t is not None and self._per_tensor_guard() is not None:
                nf_detected = bool(float(cast(float, self._step_has_nonfinite_t.tolist())) > 0.0)
                self._step_has_nonfinite_t.zero_()
            self._finalize_zdr2_step(nf_detected)
            if hasattr(self.optimizer, "flush_async"):
                self.optimizer.flush_async()
        except BaseException:
            self._reset_lagged_accum()
            self._zdr2_table = None
            self._zdr2_patches.clear()
            self._zdr2_state_snaps.clear()
            self._zdr2_deferred.clear()
            raise
        finally:
            self._awaiting_step_finalize = False
            self._final_step_touched_pids.clear()
            self.release_transient_grads(clear_native_grads=set_to_none)
        if nf_detected:
            if self._sib_guard_mode() == "zdr2_rollback":
                warnings.warn("ZipsrEmb32StepController(step_in_backward=True) detected non-finite gradient(s) during this step; ZDR2 atomic rollback restored pre-step weights and state.", RuntimeWarning, stacklevel=2)
            else:
                warnings.warn("ZipsrEmb32StepController(step_in_backward=True) detected non-finite gradient(s) during this step; affected parameter(s) were fused/skipped while earlier parameters in backward may have already stepped (half-model step skew). Lagged clip scale was held conservatively.", RuntimeWarning, stacklevel=2)
        self._finalize_sib_plugins_and_monitor(nf_detected, nf_cnt)
        out: dict[str, Any] = {"step_in_backward": True, "grad_norm": None, "flushed_params": flushed, "nonfinite_detected": nf_detected}
        if self.lagged_global_clip:
            out["grad_norm_tensor"], out["lagged_lr_scale_tensor"] = self._last_lagged_norm_t, self._lagged_lr_scale_t
        return out
    def step(self, *, set_to_none: bool = True) -> dict[str, Any]:
        """Finalize accumulated gradients, clip, step optimizer, and release transient buffers."""
        if self.ddp_controller is not None:
            return self.ddp_controller.step_and_release(self.optimizer, max_grad_norm=self.max_grad_norm, set_to_none=set_to_none)
        self._maybe_warn_ga_scaling_contract()
        if self.step_in_backward:
            return self._step_in_backward_finalize(set_to_none)
        if self.use_transient_fp32_grad and self._fp32_grads:
            self.sync_transient_to_params()
        grad_norm: torch.Tensor | None = None
        from .core.runtime_hooks import begin_opt_monitor, finish_opt_monitor
        mon = self.monitor if self.monitor is not None else getattr(self.optimizer, "monitor", None)
        mon_on = mon is not None and getattr(mon, "enabled", True)
        try:
            grad_norm = self.clip_grads()
            if mon is not None and mon_on:
                begin_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
                self._record_clip_norm_metric(mon, grad_norm)
            if grad_norm is not None and not bool(torch.isfinite(grad_norm).item()):
                if hasattr(self.optimizer, "_global_step"):
                    self.optimizer._global_step = int(getattr(self.optimizer, "_global_step", 0)) + 1
                if mon_on:
                    finish_opt_monitor(self.optimizer, fallback_monitor=self.monitor)
            else:
                self.optimizer.step()
        finally:
            if hasattr(self.optimizer, "_monitor_step_begun"):
                self.optimizer._monitor_step_begun = False
            self.release_transient_grads(clear_native_grads=set_to_none)
            if not set_to_none:
                self._zero_live_grads()
        return {"step_in_backward": False, "transient_active": self.use_transient_fp32_grad, "grad_norm": float(grad_norm.item()) if grad_norm is not None else None}
    def _zero_live_grads(self) -> None:
        for p in self._params:
            if p.grad is not None:
                p.grad.zero_()
    def _record_clip_norm_metric(self, mon: Any, grad_norm: torch.Tensor | None) -> None:
        if grad_norm is None:
            return
        clip_t = (grad_norm > float(self.max_grad_norm)).to(dtype=torch.float32) if self.max_grad_norm is not None else None
        mon.record_metrics(lagged_clip_triggered=clip_t, nonfinite_step_flag=(~torch.isfinite(grad_norm)).to(dtype=torch.float32))
