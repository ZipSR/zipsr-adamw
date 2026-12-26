# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unified `GradPipeline(accum_mode, dist_mode)` facade over ZipSR gradient controllers."""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn

from ..controller import ZipsrEmb32StepController
from ..core.primitives import unwrap_local
from ..core.runtime_hooks import ParamStepStats, StepContext
from ..distributed.fsdp2_controller import (
    FSDP2StepInBackwardController,
    ZeroSyncInBackwardClipper,
)
from ..distributed.mesh_ddp import DDPTransientFP32GradController

AccumMode = Literal["native", "transient_fp32", "step_in_backward"]
DistMode = Literal["single", "ddp", "fsdp2"]

_VALID_ACCUM_MODES: tuple[str, ...] = ("native", "transient_fp32", "step_in_backward")
_VALID_DIST_MODES: tuple[str, ...] = ("single", "ddp", "fsdp2")


def _base_optimizer(optimizer: Any) -> Any:
    return getattr(optimizer, "base_optimizer", optimizer)


class GradPipeline:
    """Unified gradient accumulation, clipping, and hook-lifecycle coordinator.

    Delegates cleanly to `ZipsrEmb32StepController`, `DDPTransientFP32GradController`,
    `FSDP2StepInBackwardController`, and `ZeroSyncInBackwardClipper` while owning a
    single `register_post_accumulate_grad_hook` registry and deterministic `detach()`.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Any,
        *,
        accum_mode: AccumMode = "native",
        dist_mode: DistMode = "single",
        grad_accum_steps: int = 1,
        max_grad_norm: float | None = 1.0,
        per_param_clip_norm: float | None = None,
        process_group: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if accum_mode not in _VALID_ACCUM_MODES:
            raise ValueError(
                f"Invalid accum_mode={accum_mode!r}; expected one of {_VALID_ACCUM_MODES}"
            )
        if dist_mode not in _VALID_DIST_MODES:
            raise ValueError(
                f"Invalid dist_mode={dist_mode!r}; expected one of {_VALID_DIST_MODES}"
            )
        if int(grad_accum_steps) < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")

        base_opt: Any = _base_optimizer(optimizer)
        if getattr(base_opt, "_step_controller", None) is not None:
            raise ValueError(
                "Cannot attach GradPipeline: optimizer._step_controller is already attached."
            )

        if accum_mode == "step_in_backward" and dist_mode == "ddp":
            raise ValueError(
                "accum_mode='step_in_backward' is incompatible with dist_mode='ddp' "
                "(DDP fires post_accumulate_grad_hook before bucket all-reduce)."
            )
        if accum_mode == "transient_fp32" and dist_mode == "fsdp2":
            raise ValueError(
                "accum_mode='transient_fp32' is not supported for dist_mode='fsdp2'; "
                "use accum_mode='native' or 'step_in_backward'."
            )
        if accum_mode == "step_in_backward" and max_grad_norm is not None:
            if dist_mode == "fsdp2" or not bool(kwargs.get("lagged_global_clip", False)):
                raise ValueError(
                    "accum_mode='step_in_backward' is incompatible with global max_grad_norm; "
                    "pass max_grad_norm=None (optionally with per_param_clip_norm or clip_mode)."
                )

        self.model = model
        self.optimizer = optimizer
        self.accum_mode: AccumMode = accum_mode
        self.dist_mode: DistMode = dist_mode
        self.grad_accum_steps = int(grad_accum_steps)
        self.max_grad_norm = max_grad_norm
        self.per_param_clip_norm = per_param_clip_norm
        self.process_group = process_group
        self._hook_handles: list[Any] = []
        self._detached = False
        self._backend: Any
        self.clipper: ZeroSyncInBackwardClipper | None = None

        if dist_mode == "single":
            use_transient = accum_mode == "transient_fp32"
            use_sib = accum_mode == "step_in_backward"
            self._backend = ZipsrEmb32StepController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                use_transient_fp32_grad=use_transient,
                step_in_backward=use_sib,
                max_grad_norm=max_grad_norm,
                per_param_clip_norm=per_param_clip_norm,
                **kwargs,
            )
        elif dist_mode == "ddp":
            use_transient = accum_mode == "transient_fp32"
            self._backend = DDPTransientFP32GradController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                process_group=process_group,
                max_grad_norm=max_grad_norm,
                use_transient_fp32_grad=use_transient,
                **kwargs,
            )
            base_opt._step_controller = self
        elif accum_mode == "step_in_backward":
            self._backend = FSDP2StepInBackwardController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                per_param_clip_norm=per_param_clip_norm,
                global_max_grad_norm=max_grad_norm,
                process_group=process_group,
                **kwargs,
            )
            self.clipper = self._backend.clipper
            base_opt._step_controller = self
        else:
            self._backend = ZipsrEmb32StepController(
                model,
                optimizer,
                grad_accum=self.grad_accum_steps,
                use_transient_fp32_grad=False,
                step_in_backward=False,
                max_grad_norm=max_grad_norm,
                per_param_clip_norm=per_param_clip_norm,
                **kwargs,
            )

    @property
    def backend(self) -> Any:
        """Underlying legacy controller instance."""
        return self._backend

    @property
    def detached(self) -> bool:
        return self._detached

    def register_post_accumulate_grad_hook(
        self,
        param: nn.Parameter,
        hook: Callable[[torch.Tensor], Any],
    ) -> Any:
        """Register a custom post-accumulate grad hook tracked for deterministic `detach()`."""
        if self._detached:
            raise RuntimeError("Cannot register hooks on a detached GradPipeline.")
        handle = param.register_post_accumulate_grad_hook(hook)
        self._hook_handles.append(handle)
        return handle

    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Forward to backend microstep context when supported."""
        if hasattr(self._backend, "microstep_context"):
            with self._backend.microstep_context(microstep_idx):
                yield
            return
        if hasattr(self._backend, "set_sync_microstep"):
            is_sync = (microstep_idx + 1) >= self.grad_accum_steps
            self._backend.set_sync_microstep(is_sync)
        yield

    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None:
        """Release transient gradient buffers held by the underlying controller."""
        if hasattr(self._backend, "release_transient_grads"):
            self._backend.release_transient_grads(clear_native_grads=clear_native_grads)
        elif clear_native_grads:
            for p in self.model.parameters():
                p.grad = None

    def step(self, *, set_to_none: bool = True) -> Any:
        """Run one full optimizer/controller step through the active backend."""
        if self._detached:
            raise RuntimeError("Cannot call step() on a detached GradPipeline.")
        if isinstance(self._backend, ZipsrEmb32StepController):
            return self._backend.step(set_to_none=set_to_none)
        if isinstance(self._backend, DDPTransientFP32GradController):
            return self._backend.step_and_release(
                max_grad_norm=self.max_grad_norm,
                set_to_none=set_to_none,
            )
        return self._backend.finish_step()

    def detach(self) -> None:
        """Idempotently remove all registered hooks, release transient grads, and clear slot."""
        if self._detached:
            return
        self._detached = True
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        if hasattr(self._backend, "remove_hooks"):
            self._backend.remove_hooks()
        if hasattr(self._backend, "release_transient_grads"):
            self._backend.release_transient_grads(clear_native_grads=False)
        base_opt: Any = _base_optimizer(self.optimizer)
        if getattr(base_opt, "_step_controller", None) in (self, self._backend):
            base_opt._step_controller = None

    def __enter__(self) -> GradPipeline:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.detach()


_COMPRESSED_SPARSE_LAYOUTS: tuple[Any, ...] = tuple(
    lay
    for name in ("sparse_csr", "sparse_csc", "sparse_bsr", "sparse_bsc")
    if (lay := getattr(torch, name, None)) is not None
)


def _is_float8_dtype(dt: torch.dtype) -> bool:
    return str(dt).startswith("torch.float8")


def _check_sib_guard(ctrl: Any, optimizer: Any, allow_sib: bool, guard: Any) -> None:
    ctrl_bk = getattr(ctrl, "_backend", ctrl)
    if type(ctrl_bk).__name__ == "FSDP2StepInBackwardController":
        raise ValueError(
            "NonFiniteGradGuard is incompatible with FSDP2StepInBackwardController "
            "(finish_step() does not compute per-shard lr_scale or dispatch on_step_post)."
        )
    if not allow_sib:
        raise ValueError(
            "NonFiniteGradGuard is incompatible with step_in_backward=True "
            "(backward-hook steps bypass ZipSRAdamW.step() and on_step_pre)."
        )
    if getattr(ctrl, "scaler", None) is not None or getattr(optimizer, "_grad_scaler", None) is not None:  # fmt: skip
        raise ValueError(
            "NonFiniteGradGuard(step_in_backward_mode='per_tensor') cannot be combined with "
            "torch.amp.GradScaler (requires global unscale)."
        )
    if guard is not None and not getattr(guard, "_warned_sib_per_tensor", False):
        guard._warned_sib_per_tensor = True
        warnings.warn(
            "NonFiniteGradGuard(step_in_backward_mode='per_tensor'): without ZDR2, in-place "
            "BF16-SR and 4-bit updates from earlier layers are irreversible; this mode skips "
            "only non-finite individual tensors (not global atomic rollback).",
            UserWarning,
            stacklevel=4,
        )


def _check_not_capturable(
    optimizer: Any,
    *,
    allow_step_in_backward: bool = False,
    guard: Any = None,
) -> None:
    """Fail closed on CUDAGraph `capturable=True`, active capture, or disallowed `step_in_backward`."""
    if bool(getattr(optimizer, "capturable", False)):
        raise ValueError(
            "NonFiniteGradGuard is incompatible with capturable=True "
            "(CUDA Graph replay cannot branch on host skip_step)."
        )
    for group in getattr(optimizer, "param_groups", ()):
        if isinstance(group, dict) and bool(group.get("capturable", False)):
            raise ValueError(
                "NonFiniteGradGuard is incompatible with param-group capturable=True "
                "(CUDA Graph replay cannot branch on host skip_step)."
            )
    ctrl = getattr(optimizer, "_step_controller", None)
    ctrl_bk = getattr(ctrl, "_backend", ctrl) if ctrl is not None else None
    if ctrl is not None and (
        bool(getattr(ctrl, "step_in_backward", False))
        or getattr(ctrl, "accum_mode", None) == "step_in_backward"
        or bool(getattr(ctrl_bk, "step_in_backward", False))
        or type(ctrl_bk).__name__ == "FSDP2StepInBackwardController"
    ):
        _check_sib_guard(ctrl, optimizer, allow_step_in_backward, guard)
    if torch.cuda.is_available():
        try:
            capturing = bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            capturing = False
        if capturing:
            raise ValueError(
                "NonFiniteGradGuard cannot run during active CUDA Graph stream capture "
                "(host .item() sync is forbidden while capturing)."
            )


def _iter_active_grads(optimizer: Any) -> list[torch.Tensor]:
    overrides: dict[int, torch.Tensor] = getattr(optimizer, "_transient_grad_overrides", {}) or {}
    grads: list[torch.Tensor] = []
    for group in getattr(optimizer, "param_groups", ()):
        for p in group.get("params", ()):
            g = overrides.get(id(p), getattr(p, "grad", None))
            if g is not None:
                grads.append(g)
    return grads


def _loss_is_nonfinite(step_ctx: StepContext) -> bool:
    """Check `raw_loss` safely without crashing on complex, `meta`, or `DTensor` losses."""
    raw_loss = step_ctx.metadata.get("raw_loss", step_ctx.loss)
    if raw_loss is None:
        return False
    if isinstance(raw_loss, (int, float)):
        return not math.isfinite(float(raw_loss))
    if isinstance(raw_loss, torch.Tensor):
        t_loc = unwrap_local(raw_loss).detach()
        if t_loc.device.type == "meta" or t_loc.numel() == 0:
            return False
        if torch.is_complex(t_loc):
            t_loc = torch.view_as_real(t_loc)
        if not t_loc.is_floating_point():
            return False
        if _is_float8_dtype(t_loc.dtype):
            t_loc = t_loc.to(dtype=torch.float32)
        return not bool(torch.isfinite(t_loc).all().item())
    return False


def _grads_all_finite(grads: list[torch.Tensor]) -> bool:
    """Single batched L-inf norm finiteness check per (device, dtype) (handles sparse, complex, FP8)."""
    if not grads:
        return True
    by_dev_dtype: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for g in grads:
        g_loc = unwrap_local(g)
        if g_loc.layout == torch.sparse_coo:
            g_chk = g_loc.coalesce().values()
        elif g_loc.layout in _COMPRESSED_SPARSE_LAYOUTS:
            g_chk = g_loc.values()
        elif g_loc.is_sparse:
            g_chk = g_loc.coalesce().values()
        else:
            g_chk = g_loc
        if g_chk.device.type == "meta" or g_chk.numel() == 0:
            continue
        if torch.is_complex(g_chk):
            g_chk = torch.view_as_real(g_chk)
        if not g_chk.is_floating_point():
            continue
        if _is_float8_dtype(g_chk.dtype):
            if not bool(torch.isfinite(g_chk.detach().to(dtype=torch.float32)).all().item()):
                return False
            continue
        by_dev_dtype.setdefault((g_chk.device, g_chk.dtype), []).append(g_chk.detach())

    for bucket_grads in by_dev_dtype.values():
        norms = torch._foreach_norm(bucket_grads, ord=float("inf"))
        stacked = torch.stack([n.reshape(()).to(dtype=torch.float32) for n in norms])
        if not bool(torch.isfinite(stacked).all().item()):
            return False
    return True


def _resolve_sync_device(
    optimizer: Any, grads: list[torch.Tensor], process_group: Any
) -> torch.device:
    try:
        backend = str(dist.get_backend(process_group)).lower()
    except Exception:
        backend = ""
    if "nccl" in backend and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    for g in grads:
        g_loc = unwrap_local(g)
        if g_loc.device.type != "meta":
            return g_loc.device
    for group in getattr(optimizer, "param_groups", ()):
        for p in group.get("params", ()):
            p_loc = unwrap_local(p)
            if p_loc.device.type != "meta":
                return p_loc.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _zero_grads_inplace(grads: list[torch.Tensor]) -> None:
    for g in grads:
        g_loc = unwrap_local(g)
        if g_loc.device.type == "meta":
            continue
        if g_loc.layout in _COMPRESSED_SPARSE_LAYOUTS:
            vals = g_loc.values()
            if vals.numel() > 0:
                vals.zero_()
        elif g_loc.is_sparse:
            if g_loc._values().numel() > 0:
                g_loc._values().zero_()
        else:
            g_loc.zero_()


class NonFiniteGradGuard:
    """`ZipSRPlugin` circuit breaker skipping optimizer updates on NaN/Inf grads or loss.

    Applies to eager `ZipSRAdamW.step()` only (not `step_in_backward=True`).
    """

    def __init__(
        self,
        *,
        zero_poisoned_grads: bool = False,
        max_consecutive_skips: int | None = None,
        sync_distributed: bool = True,
        process_group: Any = None,
        name: str = "nonfinite_grad_guard",
        step_in_backward_mode: Literal["reject", "per_tensor"] = "reject",
    ) -> None:
        if step_in_backward_mode not in ("reject", "per_tensor"):
            raise ValueError(
                f"step_in_backward_mode must be 'reject' or 'per_tensor', got {step_in_backward_mode!r}"
            )
        if not name or not isinstance(name, str):
            raise ValueError(f"NonFiniteGradGuard.name must be a non-empty string, got {name!r}")
        if max_consecutive_skips is not None and (
            isinstance(max_consecutive_skips, bool)
            or not isinstance(max_consecutive_skips, int)
            or max_consecutive_skips < 1
        ):
            raise ValueError(
                f"max_consecutive_skips must be a positive int or None, got {max_consecutive_skips!r}"
            )
        self.name: str = name
        self.zero_poisoned_grads: bool = bool(zero_poisoned_grads)
        self.max_consecutive_skips: int | None = max_consecutive_skips
        self.sync_distributed: bool = bool(sync_distributed)
        self.process_group: Any = process_group
        self.step_in_backward_mode: Literal["reject", "per_tensor"] = step_in_backward_mode
        self.checked_steps: int = 0
        self.skipped_steps: int = 0
        self.consecutive_skips: int = 0
        self.nonfinite_tensors_skipped: int = 0
        self.last_skipped_step: int | None = None
        self._warned_sib_per_tensor: bool = False

    def on_attach(self, optimizer: Any) -> None:
        try:
            _check_not_capturable(
                optimizer,
                allow_step_in_backward=(self.step_in_backward_mode == "per_tensor"),
                guard=self,
            )
        except ValueError:
            plugins = getattr(optimizer, "_plugins", None)
            if isinstance(plugins, dict) and plugins.get(self.name) is self:
                plugins.pop(self.name, None)
            raise

    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        try:
            _check_not_capturable(
                optimizer,
                allow_step_in_backward=(self.step_in_backward_mode == "per_tensor"),
                guard=self,
            )
        except ValueError:
            if hasattr(optimizer, "_global_step"):
                optimizer._global_step = max(0, int(optimizer._global_step) - 1)
            raise
        self.checked_steps += 1
        loss_nonfinite = _loss_is_nonfinite(step_ctx)
        grads = _iter_active_grads(optimizer)
        grads_nonfinite = False if loss_nonfinite else (not _grads_all_finite(grads))
        any_nonfinite = bool(loss_nonfinite or grads_nonfinite)
        if (
            self.sync_distributed
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(self.process_group) > 1
        ):
            sync_dev = _resolve_sync_device(optimizer, grads, self.process_group)
            flag = torch.tensor([1 if any_nonfinite else 0], dtype=torch.int32, device=sync_dev)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self.process_group)
            any_nonfinite = bool(flag.item())
        if any_nonfinite:
            step_ctx.has_nonfinite = True
            step_ctx.skip_step = True
            self.skipped_steps += 1
            self.consecutive_skips += 1
            self.last_skipped_step = int(step_ctx.step)
            if self.zero_poisoned_grads and grads:
                _zero_grads_inplace(grads)
            if (
                self.max_consecutive_skips is not None
                and self.consecutive_skips >= self.max_consecutive_skips
            ):
                if hasattr(optimizer, "_global_step"):
                    optimizer._global_step = max(0, int(optimizer._global_step) - 1)
                raise FloatingPointError(
                    f"NonFiniteGradGuard abort: {self.consecutive_skips} consecutive non-finite "
                    f"steps reached max_consecutive_skips={self.max_consecutive_skips} "
                    f"(last_skipped_step={self.last_skipped_step})."
                )
            return
        self.consecutive_skips = 0

    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group, stats

    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        is_sib_ctx = bool(step_ctx.metadata.get("step_in_backward"))
        if self.step_in_backward_mode != "per_tensor" and not is_sib_ctx:
            return
        _check_not_capturable(
            optimizer,
            allow_step_in_backward=(self.step_in_backward_mode == "per_tensor"),
            guard=self,
        )
        if not is_sib_ctx and not step_ctx.has_nonfinite:
            return
        self.checked_steps += 1
        if step_ctx.has_nonfinite:
            self.skipped_steps += 1
            self.consecutive_skips += 1
            self.last_skipped_step = int(step_ctx.step)
            self.nonfinite_tensors_skipped += max(
                0, int(step_ctx.metadata.get("nonfinite_tensor_count", 1))
            )
            if (
                self.max_consecutive_skips is not None
                and self.consecutive_skips >= self.max_consecutive_skips
            ):
                if hasattr(optimizer, "_global_step"):
                    optimizer._global_step = max(0, int(optimizer._global_step) - 1)
                raise FloatingPointError(
                    f"NonFiniteGradGuard abort: {self.consecutive_skips} consecutive non-finite "
                    f"steps reached max_consecutive_skips={self.max_consecutive_skips} "
                    f"(last_skipped_step={self.last_skipped_step})."
                )
            return
        self.consecutive_skips = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "checked_steps": int(self.checked_steps),
            "skipped_steps": int(self.skipped_steps),
            "consecutive_skips": int(self.consecutive_skips),
            "nonfinite_tensors_skipped": int(self.nonfinite_tensors_skipped),
            "last_skipped_step": self.last_skipped_step,
            "zero_poisoned_grads": bool(self.zero_poisoned_grads),
            "max_consecutive_skips": self.max_consecutive_skips,
            "step_in_backward_mode": self.step_in_backward_mode,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "checked_steps" in state:
            self.checked_steps = max(0, int(state["checked_steps"]))
        if "skipped_steps" in state:
            self.skipped_steps = max(0, int(state["skipped_steps"]))
        if "consecutive_skips" in state:
            self.consecutive_skips = max(0, int(state["consecutive_skips"]))
        if "nonfinite_tensors_skipped" in state:
            self.nonfinite_tensors_skipped = max(0, int(state["nonfinite_tensors_skipped"]))
        if "step_in_backward_mode" in state:
            mode = state["step_in_backward_mode"]
            if mode not in ("reject", "per_tensor"):
                raise ValueError(f"Invalid step_in_backward_mode in state_dict: {mode!r}")
            self.step_in_backward_mode = mode
        if "last_skipped_step" in state:
            ls = state["last_skipped_step"]
            self.last_skipped_step = int(ls) if ls is not None else None
        if "zero_poisoned_grads" in state:
            self.zero_poisoned_grads = bool(state["zero_poisoned_grads"])
        if "max_consecutive_skips" in state:
            mc = state["max_consecutive_skips"]
            if mc is not None and (isinstance(mc, bool) or not isinstance(mc, int) or mc < 1):
                raise ValueError(f"Invalid max_consecutive_skips in state_dict: {mc!r}")
            self.max_consecutive_skips = mc

    def on_detach(self, optimizer: Any) -> None:
        del optimizer


def attach_nonfinite_grad_guard(
    optimizer: Any,
    *,
    zero_poisoned_grads: bool = False,
    max_consecutive_skips: int | None = None,
    sync_distributed: bool = True,
    process_group: Any = None,
    name: str = "nonfinite_grad_guard",
    step_in_backward_mode: Literal["reject", "per_tensor"] = "reject",
) -> NonFiniteGradGuard:
    """Attach a `NonFiniteGradGuard` plugin to an eager (non-capturable) `ZipSRAdamW` optimizer."""
    guard = NonFiniteGradGuard(
        zero_poisoned_grads=zero_poisoned_grads,
        max_consecutive_skips=max_consecutive_skips,
        sync_distributed=sync_distributed,
        process_group=process_group,
        name=name,
        step_in_backward_mode=step_in_backward_mode,
    )
    _check_not_capturable(
        optimizer,
        allow_step_in_backward=(step_in_backward_mode == "per_tensor"),
        guard=guard,
    )
    optimizer.register_plugin(guard)
    return guard


__all__ = [
    "AccumMode",
    "DistMode",
    "GradPipeline",
    "NonFiniteGradGuard",
    "attach_nonfinite_grad_guard",
]
