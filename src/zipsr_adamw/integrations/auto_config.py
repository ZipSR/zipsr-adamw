# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Single-entrypoint `auto_zipsr()` facade with zero-side-effect `dry_run` planning."""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.primitives import is_triton_device, is_xpu_available
from ..runtime.memory_planner import plan_memory

AutoPreset = Literal["balanced", "max_memory", "max_speed", "masterless_bf16"]
AutoBackend = Literal["auto", "cuda", "rocm", "xpu", "cpu"]

_PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "balanced": {
        "mode": "bf16_sr_noeco",
        "emb_state_mode": "4bit",
        "lr": 1e-4,
        "weight_decay": 0.01,
    },
    "max_memory": {
        "mode": "bf16_sr_noeco",
        "emb_state_mode": "row_v_int8_m",
        "lr": 1e-4,
        "weight_decay": 0.01,
    },
    "max_speed": {
        "mode": "bf16_sr_noeco",
        "emb_state_mode": "4bit",
        "lr": 1e-4,
        "weight_decay": 0.01,
    },
    "masterless_bf16": {
        "mode": "bf16_int8_kahan",
        "emb_state_mode": "row_v_int8_m",
        "lr": 1e-4,
        "weight_decay": 0.01,
    },
}


@dataclass(frozen=True)
class AutoZipSRPlan:
    """JSON-serializable plan returned by `auto_zipsr(..., dry_run=True)`."""

    preset: str
    backend: str
    mode: str
    emb_state_mode: str
    lr: float
    weight_decay: float
    recommended_tier: str
    use_triton: bool
    protected_params: tuple[str, ...]
    static_weight_bytes: int
    static_optimizer_state_bytes: int
    estimated_total_peak_bytes: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["protected_params"] = list(self.protected_params)
        return data


def _resolve_backend(
    backend: AutoBackend,
    *,
    cuda_available: bool | None = None,
    xpu_available: bool | None = None,
    is_hip: bool | None = None,
) -> str:
    req = str(backend).strip().lower()
    if req not in ("auto", "cuda", "rocm", "xpu", "cpu"):
        raise ValueError(f"Unsupported backend={backend!r}; expected auto|cuda|rocm|xpu|cpu.")
    if req != "auto":
        return req
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if has_cuda:
        hip = getattr(torch.version, "hip", None) is not None if is_hip is None else bool(is_hip)
        return "rocm" if hip else "cuda"
    has_xpu = is_xpu_available() if xpu_available is None else bool(xpu_available)
    return "xpu" if has_xpu else "cpu"


def _find_protected_params(model: nn.Module, exclude_modules: tuple[str, ...]) -> tuple[str, ...]:
    tokens = tuple(tok.strip().lower() for tok in exclude_modules if tok.strip())
    if not tokens:
        return ()
    protected: list[str] = []
    for name, _param in model.named_parameters():
        low = name.lower()
        if any(tok in low for tok in tokens):
            protected.append(name)
    return tuple(protected)


def _sm75_throughput_notice(
    resolved_backend: str, *, capability: tuple[int, int] | None = None
) -> str:
    if resolved_backend != "cuda":
        return ""
    if capability is None:
        if not torch.cuda.is_available():
            return ""
        try:
            cap = tuple(int(x) for x in torch.cuda.get_device_capability())
        except Exception:
            return ""
    else:
        cap = (int(capability[0]), int(capability[1]))
    if cap != (7, 5):
        return ""
    msg = (
        "sm_75 (Turing T4) lacks hardware BF16 Tensor Cores and uses PCIe paging: "
        "expect 2.3x-4.8x slower step throughput vs QLoRA in exchange for "
        "full-parameter precision and 2x decode speedup."
    )
    warnings.warn(msg, UserWarning, stacklevel=3)
    return msg


def _plan_auto_zipsr(
    model: nn.Module,
    *,
    preset: AutoPreset,
    vram_budget_gb: float | None,
    backend: AutoBackend,
    exclude_modules: tuple[str, ...],
    lr: float | None,
    weight_decay: float | None,
) -> AutoZipSRPlan:
    key = str(preset).strip().lower()
    if key not in _PRESET_DEFAULTS:
        valid = ", ".join(sorted(_PRESET_DEFAULTS))
        raise ValueError(f"Unsupported preset={preset!r}; expected one of: {valid}.")
    cfg = _PRESET_DEFAULTS[key]
    resolved_backend = _resolve_backend(backend)
    mem_plan = plan_memory(
        model,
        optimizer="zipsr_adamw",
        mode=str(cfg["mode"]),
        emb_state_mode=str(cfg["emb_state_mode"]),
        vram_budget_gb=vram_budget_gb,
    )
    protected = _find_protected_params(model, exclude_modules)
    eff_lr = float(cfg["lr"] if lr is None else lr)
    eff_wd = float(cfg["weight_decay"] if weight_decay is None else weight_decay)
    sm75_note = _sm75_throughput_notice(resolved_backend)
    reason = str(mem_plan.reason)
    if sm75_note:
        reason = f"{reason}; {sm75_note}"
    return AutoZipSRPlan(
        preset=key,
        backend=resolved_backend,
        mode=str(cfg["mode"]),
        emb_state_mode=str(cfg["emb_state_mode"]),
        lr=eff_lr,
        weight_decay=eff_wd,
        recommended_tier=mem_plan.recommended_tier,
        use_triton=resolved_backend in ("cuda", "rocm") or (resolved_backend == "xpu" and is_triton_device("xpu")),
        protected_params=protected,
        static_weight_bytes=int(mem_plan.static_weight_bytes),
        static_optimizer_state_bytes=int(mem_plan.static_optimizer_state_bytes),
        estimated_total_peak_bytes=int(mem_plan.estimated_total_peak_bytes),
        reason=reason,
    )


def _build_protected_rules(exclude_modules: tuple[str, ...]) -> list[Any]:
    from ..grouping import ParamOverrideRule

    return [
        ParamOverrideRule(
            pattern=f"*{tok.strip()}*",
            fp32_state=True,
            cautious_exempt=True,
            match_kind="glob",
        )
        for tok in exclude_modules
        if tok.strip()
    ]


def auto_zipsr(
    model: nn.Module,
    *,
    preset: AutoPreset = "balanced",
    vram_budget_gb: float | None = None,
    backend: AutoBackend = "auto",
    exclude_modules: tuple[str, ...] = ("embed", "norm", "lm_head"),
    dry_run: bool = False,
    lr: float | None = None,
    weight_decay: float | None = None,
    **kwargs: Any,
) -> Any:
    """Plan or construct ZipSR optimizer stack with automatic FP32 island protection."""
    plan = _plan_auto_zipsr(
        model,
        preset=preset,
        vram_budget_gb=vram_budget_gb,
        backend=backend,
        exclude_modules=exclude_modules,
        lr=lr,
        weight_decay=weight_decay,
    )
    if dry_run:
        return plan
    if kwargs.pop("deepspeed_zero3", False):
        from .deepspeed_zero3 import ZipSRDeepSpeedOptimizer

        return ZipSRDeepSpeedOptimizer(
            lr=plan.lr,
            weight_decay=plan.weight_decay,
            use_triton=bool(kwargs.pop("use_triton", plan.use_triton)),
        )
    if plan.recommended_tier == "infeasible":
        raise MemoryError(f"auto_zipsr plan infeasible: {plan.reason}")

    use_triton = bool(kwargs.pop("use_triton", plan.use_triton))
    if plan.recommended_tier == "layer_pager":
        from ..distributed.layer_pager import LayerPagedZipSR

        return LayerPagedZipSR.for_consumer_gpu(
            model,
            vram_gb=float(vram_budget_gb if vram_budget_gb is not None else 16.0),
            lr=plan.lr,
            weight_decay=plan.weight_decay,
            mode=plan.mode,
            emb_state_mode=plan.emb_state_mode,
            pin_memory=plan.backend in ("cuda", "xpu"),
            use_triton=use_triton,
            **kwargs,
        )

    from ..runtime.builder import build_zipsr_adamw

    rules = list(kwargs.pop("lr_rules", ())) + _build_protected_rules(exclude_modules)
    cast_bf16 = bool(kwargs.pop("cast_2d_to_bf16", plan.backend in ("cuda", "rocm", "xpu")))
    return build_zipsr_adamw(
        model,
        lr=plan.lr,
        weight_decay=plan.weight_decay,
        mode=plan.mode,
        emb_state_mode=plan.emb_state_mode,
        lr_rules=rules,
        cast_2d_to_bf16=cast_bf16,
        use_triton=use_triton,
        **kwargs,
    )


__all__ = ["AutoZipSRPlan", "auto_zipsr"]
