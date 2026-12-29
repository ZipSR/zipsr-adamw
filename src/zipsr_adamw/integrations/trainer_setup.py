# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Framework guardrails for HF TRL, Accelerate, and Lightning (`WBF-ECO2-1`)."""
from __future__ import annotations

import warnings
from typing import Any

import torch.nn as nn

from ..core.primitives import is_dtensor


def detect_activation_checkpointing_api(model: nn.Module) -> dict[str, Any]:
    """Probe both `transformers>=5.23.0` (`activation_*`) and legacy (`gradient_*`) APIs."""
    enable_new = getattr(model, "activation_checkpointing_enable", None)
    enable_old = getattr(model, "gradient_checkpointing_enable", None)
    disable_new = getattr(model, "activation_checkpointing_disable", None)
    disable_old = getattr(model, "gradient_checkpointing_disable", None)
    is_new = getattr(model, "is_activation_checkpointing", None)
    is_old = getattr(model, "is_gradient_checkpointing", None)
    active = bool(is_new) if is_new is not None else bool(is_old) if is_old is not None else False
    return {
        "api_family": "activation" if callable(enable_new) else ("gradient" if callable(enable_old) else "none"),
        "enable_fn": enable_new if callable(enable_new) else (enable_old if callable(enable_old) else None),
        "disable_fn": disable_new if callable(disable_new) else (disable_old if callable(disable_old) else None),
        "kwargs_name": "activation_checkpointing_kwargs" if callable(enable_new) else "gradient_checkpointing_kwargs",
        "is_enabled": active,
    }


def enable_model_checkpointing(model: nn.Module) -> str:
    """Enable activation/gradient checkpointing via whichever naming convention exists."""
    info = detect_activation_checkpointing_api(model)
    enable_fn = info["enable_fn"]
    if not callable(enable_fn):
        return "none"
    try:
        enable_fn(**{str(info["kwargs_name"]): {"use_reentrant": False}})
    except TypeError:
        enable_fn()
    return str(info["api_family"])


def _is_scaler_enabled(scaler: Any) -> bool:
    if scaler is None:
        return False
    check = getattr(scaler, "is_enabled", None)
    return bool(check()) if callable(check) else bool(scaler)


def _check_precision_and_scaler_guards(
    *,
    model: nn.Module,
    mode: str,
    fp16: bool,
    scaler: Any,
    precision: str | None,
    step_in_backward: bool,
) -> None:
    is_bf16_mode = mode.startswith("bf16_")
    if is_bf16_mode and (fp16 or _is_scaler_enabled(scaler)):
        raise ValueError(
            "GRADSCALER_BF16_CONFLICT: GradScaler / fp16=True is incompatible with masterless BF16 ZipSR; "
            "disable GradScaler and use bf16 mixed precision."
        )
    if step_in_backward and (fp16 or _is_scaler_enabled(scaler)):
        raise ValueError(
            "step_in_backward=True cannot be used with fp16 or an enabled GradScaler."
        )
    if precision is not None and str(precision).strip().lower() == "bf16-true":
        warnings.warn(
            "Fabric precision='bf16-true' may downcast Emb32/LN32 FP32 islands to BF16; "
            "prefer precision='bf16-mixed' or call setup_zipsr_optimizer() after fabric.setup_module(model).",
            UserWarning,
            stacklevel=3,
        )
        for name, param in model.named_parameters():
            low = name.lower()
            if ("embed" in low or "norm" in low) and str(param.dtype) == "torch.bfloat16":
                raise ValueError(
                    f"Emb32/LN32 downcast detected on {name!r} under precision='bf16-true'."
                )


def _check_pager_and_step_guards(
    model: nn.Module,
    *,
    allow_layer_pager: bool,
    step_in_backward: bool,
    max_grad_norm: float,
    lightning_auto_opt: bool | None,
) -> None:
    has_pager = allow_layer_pager or hasattr(model, "clip_grad_norm_")
    if has_pager:
        if any(is_dtensor(p) for p in model.parameters()) or hasattr(model, "module"):
            raise ValueError("LayerPagedZipSR cannot be combined with DDP, FSDP2, or DTensor wrappers.")
        if float(max_grad_norm) > 0.0:
            raise ValueError(
                "LayerPagedZipSR requires max_grad_norm=0.0; clip gradients via pager.clip_grad_norm_()."
            )
    if step_in_backward and float(max_grad_norm) > 0.0:
        raise ValueError(
            "step_in_backward=True requires global max_grad_norm=0.0 (use lagged per-step clipping)."
        )
    if step_in_backward and lightning_auto_opt is True:
        raise ValueError(
            "Lightning step_in_backward=True requires automatic_optimization=False."
        )


def _ensure_train_mode_if_needed(model: nn.Module, ensure_train_mode: bool) -> None:
    if ensure_train_mode and not model.training:
        model.train()
        warnings.warn(
            "Model was in .eval() mode (common after from_pretrained()); automatically switched to .train() "
            "so activation checkpointing is not silently skipped.",
            UserWarning,
            stacklevel=3,
        )


def setup_zipsr_optimizer(
    model: nn.Module, *, lr: float = 1e-5, weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
    preset: str = "sft_low_forget", mode: str | None = None,
    emb_state_mode: str | None = None, vram_budget_gb: float | None = None,
    grad_accum: int = 1, step_in_backward: bool = False,
    ensure_train_mode: bool = True, gradient_checkpointing: bool = False,
    max_grad_norm: float = 1.0, scaler: Any = None, fp16: bool = False,
    precision: str | None = None, allow_layer_pager: bool = False,
    lightning_auto_opt: bool | None = None, **kwargs: Any,
) -> Any:
    """Construct ZipSR optimizer with 6 framework safety guards (`WBF-ECO2-1`)."""
    eff_mode = str(mode or "bf16_sr_noeco")
    _check_precision_and_scaler_guards(
        model=model, mode=eff_mode, fp16=bool(fp16), scaler=scaler,
        precision=precision, step_in_backward=bool(step_in_backward),
    )
    _check_pager_and_step_guards(
        model, allow_layer_pager=bool(allow_layer_pager),
        step_in_backward=bool(step_in_backward), max_grad_norm=float(max_grad_norm),
        lightning_auto_opt=lightning_auto_opt,
    )
    _ensure_train_mode_if_needed(model, bool(ensure_train_mode))
    if gradient_checkpointing:
        enable_model_checkpointing(model)
    from ..runtime.presets import build_zipsr_preset

    overrides: dict[str, Any] = dict(kwargs)
    if mode is not None:
        overrides["mode"] = str(mode)
    if emb_state_mode is not None:
        overrides["emb_state_mode"] = emb_state_mode
    if vram_budget_gb is not None:
        overrides["vram_budget_gb"] = float(vram_budget_gb)
    bundle = build_zipsr_preset(
        model, preset, lr=float(lr), weight_decay=float(weight_decay),
        betas=betas, eps=float(eps), grad_accum=int(grad_accum), **overrides,
    )
    return bundle.optimizer


def make_trl_zipsr_optimizer(
    model: nn.Module,
    training_args: Any = None,
    *,
    preset: str = "llm_rlvr",
    scheduler: Any = None,
    vram_budget_gb: float | None = None,
    ensure_train_mode: bool = True,
    allow_layer_pager: bool = False,
    **kwargs: Any,
) -> tuple[Any, Any | None]:
    """Build `(optimizer, scheduler)` tuple for HF `SFTTrainer` / `DPOTrainer` / `GRPOTrainer`."""
    lr = float(kwargs.pop("lr", getattr(training_args, "learning_rate", 1e-5)))
    wd = float(kwargs.pop("weight_decay", getattr(training_args, "weight_decay", 0.0)))
    ga = int(kwargs.pop("grad_accum", getattr(training_args, "gradient_accumulation_steps", 1)))
    mgn = float(kwargs.pop("max_grad_norm", getattr(training_args, "max_grad_norm", 1.0)))
    fp16 = bool(kwargs.pop("fp16", getattr(training_args, "fp16", False)))
    gc_flag = bool(
        kwargs.pop(
            "gradient_checkpointing",
            getattr(
                training_args,
                "activation_checkpointing",
                getattr(training_args, "gradient_checkpointing", False),
            ),
        )
    )
    opt = setup_zipsr_optimizer(
        model,
        lr=lr,
        weight_decay=wd,
        preset=preset,
        vram_budget_gb=vram_budget_gb,
        grad_accum=ga,
        ensure_train_mode=ensure_train_mode,
        gradient_checkpointing=gc_flag,
        max_grad_norm=mgn,
        fp16=fp16,
        allow_layer_pager=allow_layer_pager,
        **kwargs,
    )
    return opt, scheduler


__all__ = [
    "detect_activation_checkpointing_api",
    "enable_model_checkpointing",
    "make_trl_zipsr_optimizer",
    "setup_zipsr_optimizer",
]
