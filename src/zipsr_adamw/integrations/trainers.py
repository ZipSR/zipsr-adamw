# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core trainer bridges and optimizer factories (Accelerate, HF Trainer, TailSwitch, TorchTitan)."""
from __future__ import annotations
import math
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
import torch
import torch.nn as nn
from ..controller import ZipsrEmb32StepController
from ..core.primitives import is_dtensor as _is_dtensor
from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
from ..losses.chunked_ce import _is_plain_linear, chunked_linear_cross_entropy
from ..optim import ZipSRAdamW
from ..runtime.builder import build_zipsr_adamw
class AccelerateZipSRBridge:
    """Thin adapter connecting `accelerate.Accelerator` to `ZipsrEmb32StepController`."""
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
_WARNED_DIST_WRAPPER_FALLBACK: set[int] = set()
_WARNED_NO_AMP_CAST: set[int] = set()
_NESTED_CFG_ATTRS: tuple[str, ...] = ("text_config", "llm_config", "language_config")
_KNOWN_AXOLOTL_ZIPSR_KEYS: frozenset[str] = frozenset({
    "zipsr_chunked_ce", "zipsr_chunk_size", "zipsr_weight_mode", "zipsr_use_cautious",
    "zipsr_state_format", "zipsr_cpu_offload", "zipsr_vram_budget_gb", "zipsr_preset",
    "zipsr_create_step_controller",
})
def _dist_wrapper_types() -> tuple[type[Any], ...]:
    types: list[type[Any]] = [nn.DataParallel, nn.parallel.DistributedDataParallel]
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
        types.append(FullyShardedDataParallel)
    except (ImportError, AttributeError):
        pass
    try:
        from torch.distributed.fsdp import FSDPModule
        types.append(FSDPModule)
    except (ImportError, AttributeError):
        try:
            from torch.distributed._composable.fsdp import FSDPModule as _CompFSDP
            types.append(_CompFSDP)
        except (ImportError, AttributeError):
            pass
    return tuple(types)
def has_unbypassable_dist_wrapper(model: nn.Module) -> bool:
    """Return True if `model` (or a nested `.module`) is wrapped by DDP/FSDP/DataParallel."""
    wrapper_types, cur = _dist_wrapper_types(), model
    for _ in range(8):
        if isinstance(cur, wrapper_types):
            return True
        nxt = getattr(cur, "module", None)
        if not isinstance(nxt, nn.Module) or nxt is cur:
            break
        cur = nxt
    return False
def _iter_nested_configs(cfg: Any, depth: int = 2) -> list[Any]:
    out: list[Any] = []
    if cfg is None:
        return out
    out.append(cfg)
    if depth <= 0:
        return out
    for attr in _NESTED_CFG_ATTRS:
        sub = getattr(cfg, attr, None)
        if sub is not None and sub is not cfg:
            out.extend(_iter_nested_configs(sub, depth - 1))
    return out
def _find_unsupported_ce_reason(cfg: Any) -> str | None:
    for c in _iter_nested_configs(cfg):
        if bool(getattr(c, "output_router_logits", False)):
            return "output_router_logits"
        for k in ("router_aux_loss_coef",):
            v = getattr(c, k, None)
            if v is not None and float(v) > 0.0:
                return k
        for k in ("num_local_experts", "num_experts"):
            v = getattr(c, k, None)
            if v is not None and int(v) > 1:
                return k
        for k in ("final_logit_softcapping", "attn_logit_softcapping"):
            if getattr(c, k, None) is not None:
                return k
        for k in ("logit_scale", "logits_scaling"):
            v = getattr(c, k, None)
            if v is not None and float(v) != 1.0:
                return "non-unit logit_scale/logits_scaling"
    return None
def _warn_once(seen: set[int], key: int, msg: str) -> None:
    if key not in seen:
        seen.add(key)
        warnings.warn(msg, UserWarning, stacklevel=3)
def resolve_base_and_lm_head(model: nn.Module) -> tuple[nn.Module, nn.Linear] | None:
    """Unwrap PEFT/non-sync wrappers to locate `(backbone, lm_head)`; refuse DDP/FSDP/MoE/softcap bypass."""
    if has_unbypassable_dist_wrapper(model):
        _warn_once(_WARNED_DIST_WRAPPER_FALLBACK, id(model), "resolve_base_and_lm_head: refusing to unwrap DDP/FSDP/DataParallel wrapper; failing closed to standard model forward.")
        return None
    raw = model.module if hasattr(model, "module") else model
    inner = raw.get_base_model() if (hasattr(raw, "get_base_model") and callable(raw.get_base_model)) else raw
    get_oe = getattr(inner, "get_output_embeddings", None)
    oe = get_oe() if callable(get_oe) else None
    lm_head = oe if isinstance(oe, nn.Module) else (getattr(inner, "lm_head", None) or getattr(inner, "embed_out", None))
    backbone = getattr(inner, "model", None) or getattr(inner, "transformer", None) or getattr(inner, "gpt_neox", None) or getattr(inner, "decoder", None)
    if backbone is None or lm_head is None or not isinstance(lm_head, nn.Linear) or not _is_plain_linear(lm_head) or getattr(type(lm_head), "forward", None) is not nn.Linear.forward or "forward" in getattr(lm_head, "__dict__", {}):
        return None
    if _is_dtensor(lm_head.weight):
        return None
    reason = _find_unsupported_ce_reason(getattr(inner, "config", None)) or _find_unsupported_ce_reason(getattr(model, "config", None))
    if reason is not None:
        _warn_once(_WARNED_SOFTCAP_FALLBACK, id(inner), f"resolve_base_and_lm_head: model declares {reason}; failing closed to standard forward/loss.")
        return None
    return backbone, lm_head
def _resolve_trainer_cast_bf16(training_args: Any, overrides: dict[str, Any]) -> None:
    if training_args is None or "cast_2d_to_bf16" in overrides:
        return
    if not bool(getattr(training_args, "bf16", False) or getattr(training_args, "fp16", False)):
        overrides["cast_2d_to_bf16"] = False
        _warn_once(_WARNED_NO_AMP_CAST, id(training_args), "No bf16/fp16 mixed precision detected on training_args; defaulting cast_2d_to_bf16=False to prevent mixed-dtype Linear errors.")
def _resolve_step_controller_flag(grad_accum: int, use_transient: bool | str, create_ctrl: bool | None) -> bool:
    if create_ctrl is False and use_transient is True:
        raise ValueError("use_transient_fp32_grad=True requires create_step_controller=True.")
    if create_ctrl is not None:
        return bool(create_ctrl)
    return bool(use_transient is True or (use_transient == "auto" and int(grad_accum) > 1))
def compute_chunked_ce_loss(
    model: nn.Module, inputs: dict[str, Any], *, chunk_size: int = 2048,
    num_items_in_batch: Any = None, ignore_index: int = -100,
    loss_fn: Any | None = None,
) -> Any | None:
    """Compute exact chunked CE loss without `[B, T, V]` logits, honoring `num_items_in_batch`."""
    if "labels" not in inputs or bool(inputs.get("output_router_logits", False)):
        return None
    resolved = resolve_base_and_lm_head(model)
    if resolved is None:
        return None
    backbone, lm_head = resolved
    fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
    fwd_inputs.setdefault("use_cache", False)
    out = backbone(**fwd_inputs)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    fn = chunked_linear_cross_entropy if loss_fn is None else loss_fn
    return fn(hidden, lm_head.weight, inputs["labels"], bias=getattr(lm_head, "bias", None), ignore_index=ignore_index, shift_labels=True, n_items=num_items_in_batch, chunk_size=chunk_size, reduction="mean")
def _bind_chunked_ce_compute_loss(trainer: Any, loss_fn: Any, *, chunk_size: int = 2048) -> None:
    orig_fn = getattr(trainer, "compute_loss", None)
    def _wrapped_compute_loss(model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None) -> Any:
        if not return_outputs and "labels" in inputs and not has_unbypassable_dist_wrapper(model):
            loss = compute_chunked_ce_loss(model, inputs, chunk_size=chunk_size, num_items_in_batch=num_items_in_batch, loss_fn=loss_fn)
            if loss is not None:
                return loss
        if callable(orig_fn):
            return orig_fn(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
        return model(**inputs)["loss"]
    trainer.compute_loss = _wrapped_compute_loss
class ZipSRTrainerMixin:
    """Shared HF `Trainer` / `LLaMA-Factory` mixin attaching `ZipSRAdamW` + optional chunked CE."""
    zipsr_optimizer_overrides: dict[str, Any] | None = None
    zipsr_chunked_ce: bool = False
    zipsr_chunked_ce_chunk_size: int = 2048
    def create_optimizer(self) -> Any:
        if getattr(self, "optimizer", None) is None:
            ov = dict(self.zipsr_optimizer_overrides or {})
            _resolve_trainer_cast_bf16(getattr(self, "args", None), ov)
            factory = ZipSROptimizerFactory(mode="bf16_sr_noeco", use_cautious=True, cautious_2d_only=True, emb_state_fp32=False, use_l1_lut=True, **ov)
            self.optimizer = factory(self.model, self.args)  # type: ignore[attr-defined]
            ctrl = getattr(self.optimizer, "step_controller", None)
            if ctrl is not None:
                self.zipsr_controller = ctrl
        return self.optimizer
    def compute_loss(self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None) -> Any:
        if self.zipsr_chunked_ce and not return_outputs and "labels" in inputs:
            loss = compute_chunked_ce_loss(model, inputs, chunk_size=self.zipsr_chunked_ce_chunk_size, num_items_in_batch=num_items_in_batch)
            if loss is not None:
                return loss
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)  # type: ignore[misc]
def make_zipsr_factory(
    model: nn.Module | None = None, *, mode: str = "bf16_sr_noeco", lr: float = 2e-5,
    weight_decay: float = 0.01, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
    promote_embeddings: bool = True, promote_norms: bool = True, cast_2d_to_bf16: bool = True,
    use_cautious: bool = True, cautious_2d_only: bool = True,
    exempt_cautious_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    m_nf4_sr: bool = False, emb_state_fp32: bool = False, eco_ef_gain: float | None = None,
    eco_ef_cap: float = 0.15, use_l1_lut: bool = True, use_triton: bool = True,
    triton_num_warps: int | None = None, triton_maxnreg: int | None = None,
    grad_accum: int = 1, use_transient_fp32_grad: bool | str = "auto",
    scale_grads_by_inv_ga: bool = False, create_step_controller: bool | None = None,
    capturable: bool = False, global_seed: int = 0, state_format: str = "packed",
    expert_chunked_3d: bool = False, lazy_expert_step: bool = True,
) -> tuple[type[ZipSRAdamW], dict[str, Any]] | ZipSRAdamW:
    """Build a model-aware `ZipSRAdamW`, or return `(ZipSRAdamW, kwargs)` when `model is None`."""
    kwargs: dict[str, Any] = {
        "mode": mode, "lr": float(lr), "weight_decay": float(weight_decay),
        "betas": tuple(float(b) for b in betas), "eps": float(eps),
        "use_cautious": bool(use_cautious), "cautious_2d_only": bool(cautious_2d_only),
        "m_nf4_sr": bool(m_nf4_sr), "emb_state_fp32": bool(emb_state_fp32),
        "eco_ef_gain": eco_ef_gain, "eco_ef_cap": float(eco_ef_cap),
        "use_l1_lut": bool(use_l1_lut), "use_triton": bool(use_triton),
        "triton_num_warps": triton_num_warps, "triton_maxnreg": triton_maxnreg,
        "capturable": bool(capturable), "global_seed": int(global_seed),
        "state_format": state_format, "expert_chunked_3d": bool(expert_chunked_3d),
        "lazy_expert_step": bool(lazy_expert_step),
    }
    if model is None:
        warnings.warn("make_zipsr_factory(model=None) returns untagged (ZipSRAdamW, kwargs); Emb32/LN32 promotion and name-based Cautious exemptions will NOT be applied.", UserWarning, stacklevel=2)
        return ZipSRAdamW, kwargs
    eff_ctrl = _resolve_step_controller_flag(grad_accum, use_transient_fp32_grad, create_step_controller)
    bundle = build_zipsr_adamw(model, promote_embeddings=promote_embeddings, promote_norms=promote_norms, cast_2d_to_bf16=cast_2d_to_bf16, exempt_cautious_patterns=exempt_cautious_patterns, grad_accum=grad_accum, use_transient_fp32_grad=use_transient_fp32_grad, scale_grads_by_inv_ga=scale_grads_by_inv_ga, create_step_controller=eff_ctrl, **kwargs)
    if bundle.controller is not None:
        opt_any: Any = bundle.optimizer
        opt_any.step_controller = bundle.controller
    return bundle.optimizer
class ZipSROptimizerFactory:
    """Axolotl / custom-builder double-call factory (`cls()(model, training_args, **kwargs)`)."""
    def __init__(self, **defaults: Any) -> None:
        self._defaults = dict(defaults)
    def __call__(self, model: nn.Module, training_args: Any | None = None, **kwargs: Any) -> ZipSRAdamW:
        if not isinstance(model, nn.Module):
            raise TypeError(f"ZipSROptimizerFactory expects an nn.Module as its first argument, got {type(model).__name__}.")
        cfg = dict(self._defaults)
        cfg.update(kwargs)
        _resolve_trainer_cast_bf16(training_args, cfg)
        lr = cfg.pop("lr", getattr(training_args, "learning_rate", 2e-5))
        weight_decay = cfg.pop("weight_decay", getattr(training_args, "weight_decay", 0.01))
        grad_accum = cfg.pop("grad_accum", getattr(training_args, "gradient_accumulation_steps", 1))
        betas = cfg.pop("betas", (getattr(training_args, "adam_beta1", 0.9), getattr(training_args, "adam_beta2", 0.999)))
        eps = cfg.pop("eps", getattr(training_args, "adam_epsilon", 1e-8))
        raw_ctrl = cfg.pop("create_step_controller", None)
        eff_ctrl = _resolve_step_controller_flag(int(grad_accum), cfg.get("use_transient_fp32_grad", "auto"), raw_ctrl)
        bundle = build_zipsr_adamw(model, lr=float(lr), weight_decay=float(weight_decay), betas=(float(betas[0]), float(betas[1])), eps=float(eps), grad_accum=int(grad_accum), create_step_controller=eff_ctrl, **cfg)
        if bundle.controller is not None:
            opt_any: Any = bundle.optimizer
            opt_any.step_controller = bundle.controller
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
    """Idempotent WSD cooldown mode-switcher & optional `HostPolyakEMA` tail driver."""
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
    def _maybe_tail_switch(self, opt: Any, progress: float | None, cur_lr: float | None, max_steps: int) -> None:
        if opt is None or self._switched:
            return
        if opt.mode == self.target_mode:
            self._switched = True
            return
        by_frac = self.switch_at_fraction is not None and progress is not None and progress >= self.switch_at_fraction
        by_lr = self.switch_at_lr_ratio is not None and cur_lr is not None and self._peak_lr > 0.0 and cur_lr < self._peak_lr and cur_lr <= self._peak_lr * self.switch_at_lr_ratio
        if by_frac or by_lr or self._check_monitor_trigger(opt, progress, max_steps):
            self.last_switch_report = opt.switch_mode(self.target_mode)
            self._switched = True
    def _maybe_ema_update(self, step: int, progress: float | None, cur_lr: float | None) -> None:
        if self.ema is None or step < 1:
            return
        if self.ema_start_fraction is not None and (progress is None or progress < self.ema_start_fraction):
            return
        lr_max, swa_mode = (self._peak_lr if self._peak_lr > 0.0 else None), getattr(self.ema, "swa_weight_mode", None)
        if swa_mode in ("tail_uniform", "poly_suffix", "inv_lr") and progress is None:
            return
        if swa_mode == "inv_lr" and (cur_lr is None or lr_max is None):
            return
        self.ema.update(step=step, progress=progress, lr=cur_lr, lr_max=lr_max)
    def on_step_end(self, args: Any, state: Any, control: Any, optimizer: Any = None, lr_scheduler: Any = None, **kwargs: Any) -> Any:
        del args, kwargs
        step, max_steps = int(getattr(state, "global_step", 0) or 0), int(getattr(state, "max_steps", 0) or 0)
        progress = min(max(step / max_steps, 0.0), 1.0) if max_steps > 0 else None
        opt = _unwrap_zipsr_optimizer(optimizer)
        cur_lr = _read_current_lr(lr_scheduler, opt if opt is not None else optimizer)
        if cur_lr is not None and cur_lr > self._peak_lr:
            self._peak_lr = cur_lr
        self._maybe_tail_switch(opt, progress, cur_lr, max_steps)
        self._maybe_ema_update(step, progress, cur_lr)
        return control
def attach_zipsr_fullft(
    trainer: Any, *, vram_budget_gb: float | None = None, preset: str = "sft_low_forget",
    tail_switch: bool = True, tail_switch_kwargs: dict[str, Any] | None = None,
    use_chunked_ce: bool = True, chunk_size: int = 2048, **kwargs: Any,
) -> Any:
    """Attach `enable_fast_full_ft` (+ optional `ZipSRTailSwitchCallback`) to an HF/TRL Trainer."""
    from ..runtime.presets import enable_fast_full_ft
    args = getattr(trainer, "args", None)
    lr = float(kwargs.pop("lr", getattr(args, "learning_rate", 1e-5)))
    _resolve_trainer_cast_bf16(args, kwargs)
    bundle = enable_fast_full_ft(trainer.model, lr=lr, preset=preset, vram_budget_gb=vram_budget_gb, **kwargs)
    trainer.optimizer = bundle.optimizer
    if bundle.chunked_ce_loss_fn is not None:
        trainer.zipsr_chunked_ce_loss_fn = bundle.chunked_ce_loss_fn
        if use_chunked_ce:
            _bind_chunked_ce_compute_loss(trainer, bundle.chunked_ce_loss_fn, chunk_size=int(chunk_size))
    if bundle.controller is not None:
        trainer.zipsr_controller = bundle.controller
    if tail_switch and callable(getattr(trainer, "add_callback", None)):
        trainer.add_callback(ZipSRTailSwitchCallback(**dict(tail_switch_kwargs or {})))
    trainer.zipsr_fast_ft_bundle = bundle
    return bundle
def build_llamafactory_zipsr_optimizer(model: nn.Module, training_args: Any | None = None, **kwargs: Any) -> ZipSRAdamW:
    """Zero-dependency LLaMA-Factory optimizer factory delegating to `ZipSROptimizerFactory`."""
    return ZipSROptimizerFactory(mode="bf16_sr_noeco", use_cautious=True, cautious_2d_only=True, emb_state_fp32=False, use_l1_lut=True, **kwargs)(model, training_args)
def register_llamafactory_v1_plugin(registry: dict[str, Any] | None = None, *, name: str = "zipsr_adamw_4bit") -> dict[str, Any]:
    """Register `ZipSROptimizerFactory` into a LLaMA-Factory optimizer registry dict."""
    target = {} if registry is None else registry
    target[name] = build_llamafactory_zipsr_optimizer
    return target
def _collect_cfg_mapping(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "items") and callable(cfg.items):
        return dict(cfg.items())
    items: dict[str, Any] = {}
    for cls in reversed(type(cfg).__mro__):
        if cls is not object:
            items.update({k: v for k, v in cls.__dict__.items() if not k.startswith("__")})
    items.update(getattr(cfg, "__dict__", {}))
    return items
def _build_axolotl_opt_kw(items: dict[str, Any]) -> dict[str, Any]:
    opt_kw: dict[str, Any] = {}
    if (extra := items.get("optimizer_kwargs")) is not None:
        if not hasattr(extra, "items"):
            raise TypeError(f"optimizer_kwargs must be a mapping, got {type(extra).__name__}")
        opt_kw.update(extra.items())
    for src_k, dst_k in (("learning_rate", "lr"), ("weight_decay", "weight_decay"), ("gradient_accumulation_steps", "grad_accum"), ("adam_epsilon", "eps"), ("zipsr_weight_mode", "mode"), ("zipsr_use_cautious", "use_cautious"), ("zipsr_state_format", "state_format"), ("zipsr_create_step_controller", "create_step_controller")):
        if items.get(src_k) is not None:
            opt_kw.setdefault(dst_k, items[src_k])
    if items.get("adam_beta1") is not None or items.get("adam_beta2") is not None:
        opt_kw.setdefault("betas", (float(0.9 if items.get("adam_beta1") is None else items["adam_beta1"]), float(0.999 if items.get("adam_beta2") is None else items["adam_beta2"])))
    return opt_kw
def _parse_axolotl_zipsr_config(cfg: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if cfg is None:
        return {}, {}
    items = _collect_cfg_mapping(cfg)
    unknown = sorted(k for k in items if isinstance(k, str) and k.startswith("zipsr_") and k not in _KNOWN_AXOLOTL_ZIPSR_KEYS)
    if unknown:
        raise ValueError(f"Unknown Axolotl zipsr_* config key(s): {unknown}")
    if bool(items.get("zipsr_cpu_offload", False)):
        raise ValueError("zipsr_cpu_offload=True is deprecated; specify zipsr_vram_budget_gb to enable LayerPagedZipSR.")
    raw_cs = items.get("zipsr_chunk_size", 2048)
    chunk_sz = 2048 if raw_cs is None else int(raw_cs)
    if chunk_sz < 1:
        raise ValueError(f"zipsr_chunk_size must be >= 1, got {chunk_sz}")
    tcfg = {"chunked_ce": bool(items.get("zipsr_chunked_ce", True)), "chunk_size": chunk_sz, "vram_budget_gb": items.get("zipsr_vram_budget_gb"), "preset": items.get("zipsr_preset")}
    return _build_axolotl_opt_kw(items), tcfg
class ZipSRAxolotlPlugin:
    """Zero-dependency Axolotl plugin hook exposing `ZipSROptimizerFactory` and chunked CE config."""
    optimizer_name: str = "zipsr_adamw_4bit"
    def __init__(self, **defaults: Any) -> None:
        self.factory = ZipSROptimizerFactory(**defaults)
    def get_optimizer_cls_and_kwargs(self, cfg: Any = None, model: nn.Module | None = None) -> tuple[Any, dict[str, Any]]:
        kw = dict(self.factory._defaults)
        parsed_kw, _tcfg = _parse_axolotl_zipsr_config(cfg)
        for k, v in parsed_kw.items():
            kw.setdefault(k, v)
        if model is None:
            return ZipSRAdamW, kw
        factory = self.factory
        def _bound_factory(_params: Any = None, **call_kw: Any) -> ZipSRAdamW:
            merged = dict(kw)
            merged.update(call_kw)
            return factory(model, cfg, **merged)
        return _bound_factory, kw
    def create_optimizer(self, cfg: Any, trainer: Any) -> Any:
        if cfg is None:
            return None
        if _collect_cfg_mapping(cfg).get("optimizer") != self.optimizer_name:
            return None
        model = getattr(trainer, "model", None)
        if not isinstance(model, nn.Module):
            raise ValueError("trainer.model must be an nn.Module for ZipSRAxolotlPlugin.")
        bound_factory, _kw = self.get_optimizer_cls_and_kwargs(cfg, model=model)
        return bound_factory()
    def pre_model_load(self, cfg: Any) -> Any:
        _parse_axolotl_zipsr_config(cfg)
        return cfg
    def post_trainer_create(self, cfg: Any, trainer: Any) -> Any:
        opt_kw, tcfg = _parse_axolotl_zipsr_config(cfg)
        vram_gb = tcfg.get("vram_budget_gb")
        if vram_gb is not None:
            ex_kw = dict(opt_kw)
            if tcfg.get("preset") is not None:
                ex_kw["preset"] = str(tcfg["preset"])
            attach_zipsr_fullft(trainer, vram_budget_gb=float(vram_gb), use_chunked_ce=bool(tcfg["chunked_ce"]), chunk_size=int(tcfg["chunk_size"]), **ex_kw)
        elif tcfg.get("chunked_ce"):
            _bind_chunked_ce_compute_loss(trainer, chunked_linear_cross_entropy, chunk_size=int(tcfg["chunk_size"]))
        return trainer
__all__ = [
    "AccelerateZipSRBridge",
    "ZipSRAxolotlPlugin",
    "ZipSROptimizerFactory",
    "ZipSRTailSwitchCallback",
    "ZipSRTrainerMixin",
    "attach_zipsr_fullft",
    "build_llamafactory_zipsr_optimizer",
    "compute_chunked_ce_loss",
    "make_zipsr_factory",
    "register_llamafactory_v1_plugin",
    "resolve_base_and_lm_head",
]
