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
"""Core trainer bridges and optimizer factories (Accelerate, HF Trainer, TailSwitch, TorchTitan)."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from ..controller import ZipsrEmb32StepController
from ..core.primitives import is_dtensor as _is_dtensor
from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_param_groups
from ..losses.chunked_ce import _is_plain_linear, chunked_linear_cross_entropy
from ..optim import ZipSRAdamW
from ..quant import ADAMW4BIT_BLOCK_SIZE
from ..runtime.builder import build_zipsr_adamw


class AccelerateZipSRBridge:
    """Thin adapter connecting `accelerate.Accelerator` to `ZipsrEmb32StepController`.

    Avoids dropped sync-step gradients, clips `_transient_grad_overrides` in-place via
    `controller.clip_grads()`, and fails closed if multi-process transient FP32 accumulation
    is enabled without `DDPTransientFP32GradController` (`P0-05`).
    """

    def __init__(
        self,
        accelerator: Any,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        controller: ZipsrEmb32StepController | None = None,
        *,
        max_grad_norm: float | None = 1.0,
    ) -> None:
        self.accelerator = accelerator
        self.model = model
        self.optimizer = optimizer
        self.controller = controller
        self.max_grad_norm = max_grad_norm
        self._last_norm: torch.Tensor | None = None

    @property
    def sync_gradients(self) -> bool:
        return bool(getattr(self.accelerator, "sync_gradients", True))

    def _num_processes(self) -> int:
        return int(getattr(self.accelerator, "num_processes", 1) or 1)

    def _guard_multiprocess_transient(self) -> None:
        if (
            self.controller is not None
            and self.controller.use_transient_fp32_grad
            and self._num_processes() > 1
            and self.controller.ddp_controller is None
        ):
            raise RuntimeError(
                "AccelerateZipSRBridge with num_processes > 1 and transient FP32 accumulation "
                "requires DDPTransientFP32GradController so no_sync() microsteps are not mixed "
                "with an already all-reduced sync microstep gradient."
            )

    def clip_grad_norm_(self, max_norm: float | None = None) -> torch.Tensor | None:
        """Clip gradients (including BF16 `_transient_grad_overrides`) when `sync_gradients=True`."""
        if not self.sync_gradients:
            return None
        cap = self.max_grad_norm if max_norm is None else max_norm
        if cap is None:
            return None
        if self.controller is not None and (
            self.controller.has_transient_grads
            or bool(getattr(self.optimizer, "_transient_grad_overrides", None))
        ):
            if self.controller.has_transient_grads:
                self.controller.sync_transient_to_params()
            saved_cap = self.controller.max_grad_norm
            self.controller.max_grad_norm = float(cap)
            try:
                self._last_norm = self.controller.clip_grads()
            finally:
                self.controller.max_grad_norm = saved_cap
            return self._last_norm
        params = [p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if not params:
            return None
        if hasattr(self.accelerator, "clip_grad_norm_"):
            self._last_norm = self.accelerator.clip_grad_norm_(params, float(cap))
        else:
            self._last_norm = torch.nn.utils.clip_grad_norm_(params, float(cap))
        return self._last_norm

    def after_backward(self) -> None:
        """Fold native grads into transient FP32 buffer on every microstep (incl. sync step)."""
        if self.controller is not None and self.controller.use_transient_fp32_grad:
            self._guard_multiprocess_transient()
            self.controller.accumulate_from_native_grads(clear_native_grads=not self.sync_gradients)

    def step(self, *, max_norm: float | None = None, set_to_none: bool = True) -> bool:
        """Clip and step optimizer strictly on `sync_gradients=True` boundaries."""
        if not self.sync_gradients:
            return False
        self._guard_multiprocess_transient()
        if self.controller is not None and self.controller.has_transient_grads:
            self.controller.sync_transient_to_params()
        self.clip_grad_norm_(max_norm=max_norm)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=set_to_none)
        if self.controller is not None:
            self.controller.release_transient_grads(clear_native_grads=set_to_none)
        return True


_WARNED_SOFTCAP_FALLBACK: set[int] = set()


def resolve_base_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Linear] | None:
    """Unwrap DDP/FSDP2/PEFT wrappers to locate `(backbone, lm_head)` without allocating logits.

    Fails closed (returns `None`) for custom/non-Linear heads (including PEFT `lora.Linear` and
    quantized heads), sharded `DTensor` `lm_head.weight`, or models declaring
    `final_logit_softcapping` or non-unit `logit_scale` / `logits_scaling`.
    """
    raw = model.module if hasattr(model, "module") else model
    if hasattr(raw, "get_base_model") and callable(raw.get_base_model):
        inner = raw.get_base_model()
    else:
        inner = raw
    lm_head = getattr(inner, "lm_head", None) or getattr(inner, "embed_out", None)
    backbone = (
        getattr(inner, "model", None)
        or getattr(inner, "transformer", None)
        or getattr(inner, "gpt_neox", None)
    )
    if backbone is None or lm_head is None or not _is_plain_linear(lm_head):
        return None
    if _is_dtensor(lm_head.weight):
        return None
    cfg = getattr(inner, "config", None)
    softcap = getattr(cfg, "final_logit_softcapping", None)
    logit_scale = getattr(cfg, "logit_scale", None)
    logits_scaling = getattr(cfg, "logits_scaling", None)
    bad_scale = (logit_scale is not None and float(logit_scale) != 1.0) or (
        logits_scaling is not None and float(logits_scaling) != 1.0
    )
    if softcap is not None or bad_scale:
        mid = id(inner)
        if mid not in _WARNED_SOFTCAP_FALLBACK:
            _WARNED_SOFTCAP_FALLBACK.add(mid)
            reason = (
                "final_logit_softcapping"
                if softcap is not None
                else "non-unit logit_scale/logits_scaling"
            )
            warnings.warn(
                f"resolve_base_and_lm_head: model declares {reason}; "
                "failing closed to standard forward/loss.",
                UserWarning,
                stacklevel=2,
            )
        return None
    return backbone, lm_head


def compute_chunked_ce_loss(
    model: nn.Module,
    inputs: dict[str, Any],
    *,
    chunk_size: int = 2048,
    num_items_in_batch: Any = None,
    ignore_index: int = -100,
) -> Any | None:
    """Compute exact chunked CE loss without `[B, T, V]` logits, honoring `num_items_in_batch`."""
    if "labels" not in inputs:
        return None
    resolved = resolve_base_and_lm_head(model)
    if resolved is None:
        return None
    backbone, lm_head = resolved
    labels = inputs["labels"]
    fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
    fwd_inputs.setdefault("use_cache", False)
    out = backbone(**fwd_inputs)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return chunked_linear_cross_entropy(
        hidden,
        lm_head.weight,
        labels,
        bias=getattr(lm_head, "bias", None),
        ignore_index=ignore_index,
        shift_labels=True,
        n_items=num_items_in_batch,
        chunk_size=chunk_size,
        reduction="mean",
    )


class ZipSRTrainerMixin:
    """Shared HF `Trainer` / `LLaMA-Factory` mixin attaching `ZipSRAdamW` + optional chunked CE."""

    zipsr_optimizer_overrides: dict[str, Any] | None = None
    zipsr_chunked_ce: bool = False
    zipsr_chunked_ce_chunk_size: int = 2048

    def create_optimizer(self) -> Any:
        if getattr(self, "optimizer", None) is None:
            factory = ZipSROptimizerFactory(
                mode="bf16_sr_noeco",
                use_cautious=True,
                cautious_2d_only=True,
                emb_state_fp32=False,
                use_l1_lut=True,
                **dict(self.zipsr_optimizer_overrides or {}),
            )
            self.optimizer = factory(self.model, self.args)  # type: ignore[attr-defined]
        return self.optimizer

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        if self.zipsr_chunked_ce and not return_outputs and "labels" in inputs:
            loss = compute_chunked_ce_loss(
                model,
                inputs,
                chunk_size=self.zipsr_chunked_ce_chunk_size,
                num_items_in_batch=num_items_in_batch,
            )
            if loss is not None:
                return loss
        return super().compute_loss(  # type: ignore[misc]
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def make_zipsr_factory(
    model: nn.Module | None = None,
    *,
    mode: str = "bf16_sr_noeco",
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    cast_2d_to_bf16: bool = True,
    use_cautious: bool = True,
    cautious_2d_only: bool = True,
    exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    m_nf4_sr: bool = False,
    emb_state_fp32: bool = False,
    eco_ef_gain: float | None = None,
    eco_ef_cap: float = 0.15,
    use_l1_lut: bool = True,
    use_triton: bool = True,
    triton_num_warps: int | None = None,
    triton_maxnreg: int | None = None,
    grad_accum: int = 1,
    use_transient_fp32_grad: bool | str = "auto",
    scale_grads_by_inv_ga: bool = False,
    capturable: bool = False,
    global_seed: int = 0,
    state_format: str = "packed",
    expert_chunked_3d: bool = False,
    lazy_expert_step: bool = True,
) -> tuple[type[ZipSRAdamW], dict[str, Any]] | ZipSRAdamW:
    """Build a model-aware `ZipSRAdamW`, or return `(ZipSRAdamW, kwargs)` when `model is None`.

    IMPORTANT: Hugging Face `Trainer(optimizer_cls_and_kwargs=...)` passes neither `model` nor
    parameter names to `Optimizer.__init__`, so `model=None` cannot promote embeddings/norms to
    FP32 or exempt embeddings/routers/untied `lm_head` from Cautious masking by name. For full
    Emb32/LN32 and untied-head protection, pass `optimizers=(make_zipsr_factory(model, ...), None)`
    or override `Trainer.create_optimizer(self)` (`P0-06`).
    """
    kwargs: dict[str, Any] = {
        "mode": mode,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "betas": tuple(float(b) for b in betas),
        "eps": float(eps),
        "use_cautious": bool(use_cautious),
        "cautious_2d_only": bool(cautious_2d_only),
        "m_nf4_sr": bool(m_nf4_sr),
        "emb_state_fp32": bool(emb_state_fp32),
        "eco_ef_gain": eco_ef_gain,
        "eco_ef_cap": float(eco_ef_cap),
        "use_l1_lut": bool(use_l1_lut),
        "use_triton": bool(use_triton),
        "triton_num_warps": triton_num_warps,
        "triton_maxnreg": triton_maxnreg,
        "capturable": bool(capturable),
        "global_seed": int(global_seed),
        "state_format": state_format,
        "expert_chunked_3d": bool(expert_chunked_3d),
        "lazy_expert_step": bool(lazy_expert_step),
    }
    if model is None:
        warnings.warn(
            "make_zipsr_factory(model=None) returns untagged (ZipSRAdamW, kwargs); "
            "HF Trainer(optimizer_cls_and_kwargs=...) does not pass model/param_names, "
            "so Emb32/LN32 promotion and name-based Cautious exemptions (embed/router/lm_head) "
            "will NOT be applied. Prefer optimizers=(make_zipsr_factory(model, ...), None).",
            UserWarning,
            stacklevel=2,
        )
        return ZipSRAdamW, kwargs

    bundle = build_zipsr_adamw(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        cast_2d_to_bf16=cast_2d_to_bf16,
        exempt_cautious_patterns=exempt_cautious_patterns,
        grad_accum=grad_accum,
        use_transient_fp32_grad=use_transient_fp32_grad,
        scale_grads_by_inv_ga=scale_grads_by_inv_ga,
        create_step_controller=False,
        **kwargs,
    )
    return bundle.optimizer


class ZipSROptimizerFactory:
    """Axolotl / custom-builder double-call factory (`cls()(model, training_args, **kwargs)`).

    Do NOT pass `ZipSROptimizerFactory` as `optimizer_cls` to HF `Trainer(optimizer_cls_and_kwargs=...)`:
    HF passes a `list[dict]` of parameter groups instead of an `nn.Module`.
    """

    def __init__(self, **defaults: Any) -> None:
        self._defaults = dict(defaults)

    def __call__(
        self,
        model: nn.Module,
        training_args: Any | None = None,
        **kwargs: Any,
    ) -> ZipSRAdamW:
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"ZipSROptimizerFactory expects an nn.Module as its first argument, got {type(model).__name__}. "
                "Do not pass ZipSROptimizerFactory to HF Trainer(optimizer_cls_and_kwargs=...); "
                "use optimizers=(make_zipsr_factory(model, ...), None) or subclass Trainer.create_optimizer(self)."
            )
        cfg = dict(self._defaults)
        cfg.update(kwargs)
        lr = cfg.pop("lr", getattr(training_args, "learning_rate", 2e-5))
        weight_decay = cfg.pop("weight_decay", getattr(training_args, "weight_decay", 0.01))
        grad_accum = cfg.pop("grad_accum", getattr(training_args, "gradient_accumulation_steps", 1))
        betas = cfg.pop(
            "betas",
            (
                getattr(training_args, "adam_beta1", 0.9),
                getattr(training_args, "adam_beta2", 0.999),
            ),
        )
        eps = cfg.pop("eps", getattr(training_args, "adam_epsilon", 1e-8))
        bundle = build_zipsr_adamw(
            model,
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            grad_accum=int(grad_accum),
            create_step_controller=False,
            **cfg,
        )
        return bundle.optimizer


if TYPE_CHECKING:

    class _BaseTrainerCallback:
        pass
else:
    try:
        from transformers import TrainerCallback as _BaseTrainerCallback
    except ImportError:

        class _BaseTrainerCallback:
            """Fallback base when `transformers` is not installed."""


_ALLOWED_TARGET_MODES: tuple[str, ...] = ("bf16_sr_noeco", "bf16_int8_kahan")


def _validate_opt_bound(name: str, val: float | None, *, allow_zero: bool, allow_one: bool) -> float | None:  # fmt: skip
    if val is None:
        return None
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a finite float or None, got bool {val!r}.")
    f_val = float(val)
    lo_ok = f_val >= 0.0 if allow_zero else f_val > 0.0
    hi_ok = f_val <= 1.0 if allow_one else f_val < 1.0
    if not (math.isfinite(f_val) and lo_ok and hi_ok):
        lo_br = "[" if allow_zero else "("
        hi_br = "]" if allow_one else ")"
        raise ValueError(f"{name} must be finite in {lo_br}0.0, 1.0{hi_br}, got {val!r}.")
    return f_val


def _unwrap_zipsr_optimizer(optimizer: Any) -> Any | None:
    """Walk Accelerate / FSDP / offload wrappers (cycle-safe) to find switchable ZipSR optimizer."""
    cur = optimizer
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if callable(getattr(cur, "switch_mode", None)) and hasattr(cur, "mode"):
            return cur
        nxt = None
        for attr in ("optimizer", "base_optimizer", "basic_optimizer"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                nxt = cand
                break
        cur = nxt
    return None


def _read_current_lr(lr_scheduler: Any, optimizer: Any) -> float | None:
    raw: Any = None
    if lr_scheduler is not None and callable(getattr(lr_scheduler, "get_last_lr", None)):
        try:
            lrs = lr_scheduler.get_last_lr()
        except AttributeError:
            lrs = None
        if lrs:
            raw = lrs[0]
    if raw is None and optimizer is not None:
        pgs = getattr(optimizer, "param_groups", None)
        if pgs:
            raw = pgs[0].get("lr")
    if raw is None or isinstance(raw, bool):
        return None
    f_val = float(raw.item()) if callable(getattr(raw, "item", None)) else float(raw)
    return f_val if (math.isfinite(f_val) and f_val >= 0.0) else None


class ZipSRTailSwitchCallback(_BaseTrainerCallback):
    """Idempotent WSD cooldown mode-switcher & optional `HostPolyakEMA` tail driver.

    `switch_at_fraction` and `switch_at_lr_ratio` combine via logical `OR` semantics:
    the first trigger satisfied after warmup switches `opt.mode` once. `_peak_lr` is
    tracked purely in memory (not serialized into trainer checkpoints).
    """

    def __init__(
        self,
        target_mode: str = "bf16_int8_kahan",
        *,
        switch_at_fraction: float | None = 0.85,
        switch_at_lr_ratio: float | None = None,
        switch_at_sub_ulp_ratio: float | None = None,
        switch_at_flip_ratio_below: float | None = None,
        min_switch_fraction: float = 0.25,
        monitor_patience: int = 3,
        ema: Any | None = None,
        ema_start_fraction: float | None = None,
    ) -> None:
        if target_mode not in _ALLOWED_TARGET_MODES:
            raise ValueError(f"target_mode must be one of {_ALLOWED_TARGET_MODES}, got {target_mode!r}.")  # fmt: skip
        if (
            isinstance(monitor_patience, bool)
            or not isinstance(monitor_patience, int)
            or monitor_patience < 1
        ):
            raise ValueError(f"monitor_patience must be a positive int, got {monitor_patience!r}.")
        self.target_mode = target_mode
        self.switch_at_fraction = _validate_opt_bound("switch_at_fraction", switch_at_fraction, allow_zero=False, allow_one=True)  # fmt: skip
        self.switch_at_lr_ratio = _validate_opt_bound("switch_at_lr_ratio", switch_at_lr_ratio, allow_zero=False, allow_one=False)  # fmt: skip
        self.switch_at_sub_ulp_ratio = _validate_opt_bound("switch_at_sub_ulp_ratio", switch_at_sub_ulp_ratio, allow_zero=True, allow_one=True)  # fmt: skip
        self.switch_at_flip_ratio_below = _validate_opt_bound("switch_at_flip_ratio_below", switch_at_flip_ratio_below, allow_zero=False, allow_one=True)  # fmt: skip
        self.min_switch_fraction = _validate_opt_bound("min_switch_fraction", min_switch_fraction, allow_zero=True, allow_one=True) or 0.0  # fmt: skip
        self.monitor_patience = monitor_patience
        self.ema = ema
        self.ema_start_fraction = _validate_opt_bound("ema_start_fraction", ema_start_fraction, allow_zero=True, allow_one=True)  # fmt: skip
        self._peak_lr: float = 0.0
        self._switched: bool = False
        self._monitor_hits: int = 0
        self._last_monitor_step: float | None = None
        self.last_switch_report: dict[str, Any] | None = None

    def _check_monitor_trigger(self, opt: Any, progress: float | None, max_steps: int) -> bool:
        if self.switch_at_sub_ulp_ratio is None and self.switch_at_flip_ratio_below is None:
            return False
        if progress is None or max_steps <= 0 or progress < self.min_switch_fraction:
            return False
        row = getattr(getattr(opt, "monitor", None), "last_flushed_row", None)
        if not isinstance(row, dict):
            return False
        sid = row.get("step")
        if sid is not None and (
            sid == self._last_monitor_step or (float(sid) / max_steps) < self.min_switch_fraction
        ):
            return False
        self._last_monitor_step = sid
        sub_v = row.get("zipsr/sub_ulp_update_ratio")
        flip_v = row.get("zipsr/step_weight_flip_ratio")
        hit_sub = (
            self.switch_at_sub_ulp_ratio is not None
            and isinstance(sub_v, (int, float))
            and math.isfinite(float(sub_v))
            and float(sub_v) >= self.switch_at_sub_ulp_ratio
        )
        hit_flip = (
            self.switch_at_flip_ratio_below is not None
            and isinstance(flip_v, (int, float))
            and math.isfinite(float(flip_v))
            and float(flip_v) <= self.switch_at_flip_ratio_below
        )
        self._monitor_hits = (self._monitor_hits + 1) if (hit_sub or hit_flip) else 0
        return self._monitor_hits >= self.monitor_patience

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        del args, kwargs
        step = int(getattr(state, "global_step", 0) or 0)
        max_steps = int(getattr(state, "max_steps", 0) or 0)
        progress = min(max(step / max_steps, 0.0), 1.0) if max_steps > 0 else None
        opt = _unwrap_zipsr_optimizer(optimizer)
        cur_lr = _read_current_lr(lr_scheduler, opt if opt is not None else optimizer)
        if cur_lr is not None and cur_lr > self._peak_lr:
            self._peak_lr = cur_lr

        if opt is not None and not self._switched:
            if opt.mode == self.target_mode:
                self._switched = True
            else:
                by_frac = self.switch_at_fraction is not None and progress is not None and progress >= self.switch_at_fraction  # fmt: skip
                by_lr = self.switch_at_lr_ratio is not None and cur_lr is not None and self._peak_lr > 0.0 and cur_lr < self._peak_lr and cur_lr <= self._peak_lr * self.switch_at_lr_ratio  # fmt: skip
                by_monitor = self._check_monitor_trigger(opt, progress, max_steps)
                if by_frac or by_lr or by_monitor:
                    self.last_switch_report = opt.switch_mode(self.target_mode)
                    self._switched = True

        if self.ema is not None and step >= 1:
            in_window = self.ema_start_fraction is None or (progress is not None and progress >= self.ema_start_fraction)  # fmt: skip
            lr_max = self._peak_lr if self._peak_lr > 0.0 else None
            swa_mode = getattr(self.ema, "swa_weight_mode", None)
            needs_progress = swa_mode in ("tail_uniform", "poly_suffix", "inv_lr")
            needs_lr = swa_mode == "inv_lr"
            progress_ok = (not needs_progress) or (progress is not None)
            lr_ok = (not needs_lr) or (cur_lr is not None and lr_max is not None)
            if in_window and progress_ok and lr_ok:
                self.ema.update(step=step, progress=progress, lr=cur_lr, lr_max=lr_max)
        return control


def _check_supported_accelerator() -> None:
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "current_accelerator"):
        acc = torch.accelerator.current_accelerator()
        if acc is not None and acc.type not in ("cuda", "xpu", "cpu"):
            raise RuntimeError(
                f"ZipSRTitanOptimizer currently supports 'cuda' (incl. ROCm), 'xpu', and 'cpu', got {acc.type!r}. "
                "For Apple Silicon MPS, install `pip install zipsr-mlx`."
            )


@dataclass(kw_only=True, slots=True)
class ZipSRTitanConfig:
    """Configuration mirroring TorchTitan `BaseOptimizer.Config`."""

    pattern: str = ".*"
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    mode: str = "bf16_sr_noeco"
    use_cautious: bool = True
    cautious_2d_only: bool = True
    exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
    promote_embeddings: bool = True
    promote_norms: bool = True
    m_nf4_sr: bool = False
    emb_state_fp32: bool = False
    eco_ef_gain: float | None = None
    eco_ef_cap: float = 0.15
    use_l1_lut: bool = True
    use_triton: bool = True
    capturable: bool = False
    global_seed: int = 0
    state_format: str = "auto"
    block_size: int = ADAMW4BIT_BLOCK_SIZE
    expert_chunked_3d: bool = False
    lazy_expert_step: bool = True

    def build(
        self,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
        parallelism_context: Any | None = None,
    ) -> ZipSRTitanOptimizer:
        return ZipSRTitanOptimizer(
            self,
            params=params,
            parallelism_context=parallelism_context,
        )


class ZipSRTitanOptimizer(ZipSRAdamW):
    """`ZipSRAdamW` subclass conforming to TorchTitan's `BaseOptimizer` duck-type protocol."""

    Config = ZipSRTitanConfig

    def __init__(
        self,
        config: ZipSRTitanConfig,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
        parallelism_context: Any | None = None,
    ) -> None:
        _check_supported_accelerator()
        self.config = config
        self.parallelism_context = parallelism_context
        rank = 0
        sharded = False
        if parallelism_context is not None:
            rank = int(getattr(parallelism_context, "global_rank", 0) or 0)
            sharded = bool(getattr(parallelism_context, "is_sharded", False))

        super().__init__(
            params,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            mode=config.mode,
            block_size=config.block_size,
            use_cautious=config.use_cautious,
            cautious_2d_only=config.cautious_2d_only,
            m_nf4_sr=config.m_nf4_sr,
            emb_state_fp32=config.emb_state_fp32,
            eco_ef_gain=config.eco_ef_gain,
            eco_ef_cap=config.eco_ef_cap,
            use_triton=config.use_triton,
            use_l1_lut=config.use_l1_lut,
            capturable=config.capturable,
            global_seed=config.global_seed,
            sharded_optimizer=sharded,
            rank=rank,
            state_format=config.state_format,
            expert_chunked_3d=config.expert_chunked_3d,
            lazy_expert_step=config.lazy_expert_step,
        )

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = False,
        strict_meta: bool = False,
        allow_dcp_stripped: bool = True,
        _map_device: torch.device | None = None,
    ) -> None:
        """Default to TorchTitan `#6663` semantics (`load_hparams=False`, `strict_meta=False`)."""
        super().load_state_dict(
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=_map_device,
        )

    def init_optim_state(self) -> None:
        """Zero-step state materialization without bumping `step` (safe under `capturable=True`)."""
        for g in self.param_groups:
            cap = bool(g.get("capturable", self.capturable))
            for p in g["params"]:
                if p not in self.state or len(self.state[p]) == 0:
                    use_fp32 = self._should_use_fp32_state(p, g)
                    self.state[p] = self._init_param_state(
                        p, g, use_fp32_state=use_fp32, capturable=cap
                    )

    def clip_grad_norm_4d(
        self,
        max_norm: float,
        *,
        norm_type: float = 2.0,
        pp_mesh: Any | None = None,
        foreach: bool | None = True,
        error_if_nonfinite: bool = False,
    ) -> torch.Tensor:
        """Clip gradients across `HSDP + TP + EP + PP` meshes without replica double-counting."""
        from ..distributed.mesh_ddp import clip_grad_norm_4d_mesh

        params = [p for g in self.param_groups for p in g["params"]]
        return clip_grad_norm_4d_mesh(
            params,
            max_norm,
            norm_type=norm_type,
            pp_mesh=pp_mesh,
            foreach=foreach,
            error_if_nonfinite=error_if_nonfinite,
        )


def clip_grad_norm_4d_mesh(*args: Any, **kwargs: Any) -> torch.Tensor:
    """Lazy forwarding helper exposing `distributed.mesh4d.clip_grad_norm_4d_mesh`."""
    from ..distributed.mesh_ddp import clip_grad_norm_4d_mesh as _impl

    return _impl(*args, **kwargs)


def match_titan_param_group(
    model: torch.nn.Module,
    config: ZipSRTitanConfig,
) -> list[dict[str, Any]]:
    """Split parameters matching `config.pattern` via `split_zipsr_param_groups`.

    Returns a list of tagged parameter groups (`zipsr_emb`, `zipsr_norm`, `fp32_state`,
    `cautious_exempt`, `param_names`, and `weight_decay=0.0` on 1D/norms/biases).
    """
    regex = re.compile(config.pattern)
    matched_ids = {
        id(p) for name, p in model.named_parameters() if p.requires_grad and regex.search(name)
    }
    if not matched_ids:
        raise ValueError(f"ZipSRTitanConfig pattern {config.pattern!r} matched 0 parameters.")

    quant_groups, fp32_groups, _emb_ids, _norm_ids = split_zipsr_param_groups(
        model,
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=config.betas,
        eps=config.eps,
        promote_embeddings=config.promote_embeddings,
        promote_norms=config.promote_norms,
        promote_dtypes=False,
        emb_state_fp32=config.emb_state_fp32,
        exempt_cautious_patterns=config.exempt_cautious_patterns,
        block_size=config.block_size,
    )
    out: list[dict[str, Any]] = []
    for grp in quant_groups + fp32_groups:
        kept_params: list[torch.nn.Parameter] = []
        kept_names: list[str] = []
        for p, name in zip(grp["params"], grp["param_names"], strict=True):
            if id(p) in matched_ids:
                kept_params.append(p)
                kept_names.append(name)
        if kept_params:
            g_copy = dict(grp)
            g_copy["params"] = kept_params
            g_copy["param_names"] = kept_names
            out.append(g_copy)
    return out


__all__ = [
    "AccelerateZipSRBridge",
    "ZipSROptimizerFactory",
    "ZipSRTailSwitchCallback",
    "ZipSRTitanConfig",
    "ZipSRTitanOptimizer",
    "ZipSRTrainerMixin",
    "clip_grad_norm_4d_mesh",
    "compute_chunked_ce_loss",
    "make_zipsr_factory",
    "match_titan_param_group",
    "resolve_base_and_lm_head",
]
