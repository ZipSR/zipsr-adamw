# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Single-entrypoint `auto_zipsr()` facade with zero-side-effect `dry_run` planning."""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.primitives import is_triton_device, is_xpu_available
from ..distributed.fsdp2_controller import (
    FSDP2StepInBackwardController,
    check_not_graph_capturing,
)
from ..runtime.memory_planner import plan_memory
from .masterless_2p5bp import maybe_adjust_auto_plan_for_2p5bp

AC_FALLBACK_ORDER: tuple[str, ...] = (
    "full_ac_off",
    "selective_ac_50",
    "full_ac",
    "activation_offload",
)


def _clear_device_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if is_xpu_available():
        xpu_empty = getattr(getattr(torch, "xpu", None), "empty_cache", None)
        if callable(xpu_empty):
            xpu_empty()


class ACFallbackController:
    """Deterministic OOM AC-policy ladder downgrade without corrupting optimizer `step` counts."""

    def __init__(self, initial_policy: str = "full_ac_off") -> None:
        self.current_policy: str = (
            initial_policy if initial_policy in AC_FALLBACK_ORDER else "full_ac"
        )
        self.fallback_history: list[str] = [self.current_policy]
        self.oom_events: int = 0

    def next_policy(self) -> str | None:
        try:
            idx = AC_FALLBACK_ORDER.index(self.current_policy)
        except ValueError:
            return None
        if idx + 1 >= len(AC_FALLBACK_ORDER):
            return None
        return AC_FALLBACK_ORDER[idx + 1]

    @staticmethod
    def clear_pending_state(
        model: nn.Module | None = None,
        optimizer: Any | None = None,
        controller: Any | None = None,
    ) -> None:
        if model is not None:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = None
        if optimizer is not None and callable(getattr(optimizer, "zero_grad", None)):
            optimizer.zero_grad(set_to_none=True)
        if controller is not None:
            stepped = getattr(controller, "_stepped_this_iter", None)
            if isinstance(stepped, set):
                stepped.clear()
            if hasattr(controller, "_awaiting_finish_step"):
                controller._awaiting_finish_step = False
        _clear_device_cache()

    def run_step(
        self,
        step_fn: Callable[[str], Any],
        *,
        model: nn.Module | None = None,
        optimizer: Any | None = None,
        controller: Any | None = None,
        on_policy_change: Callable[[str], None] | None = None,
    ) -> Any:
        while True:
            try:
                return step_fn(self.current_policy)
            except torch.OutOfMemoryError:
                self.oom_events += 1
                self.clear_pending_state(model=model, optimizer=optimizer, controller=controller)
                nxt = self.next_policy()
                if nxt is None:
                    raise
                prev = self.current_policy
                self.current_policy = nxt
                self.fallback_history.append(nxt)
                warnings.warn(
                    f"[auto_ac_off] OOM under policy={prev!r}; downgraded to {nxt!r} and retrying step.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                if callable(on_policy_change):
                    on_policy_change(nxt)

AutoPreset = Literal["balanced", "max_memory", "max_speed", "masterless_bf16", "pretrain_2p5bp"]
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
    "pretrain_2p5bp": {
        "mode": "split_mxfp8_wrec",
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
    fsdp2: bool = False
    dp_world_size: int = 1
    auto_ac_off: bool = False
    ac_policy: str = "full_ac"
    ac_off_headroom_bytes: int = 0
    ac_off_headroom_fraction: float = 0.0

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
    fsdp2: bool = False,
    auto_ac_off: bool = False,
    dp_world_size: int = 1,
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
        mode="bf16_sr_noeco" if key == "pretrain_2p5bp" else str(cfg["mode"]),
        emb_state_mode=str(cfg["emb_state_mode"]),
        vram_budget_gb=vram_budget_gb,
        dp_world_size=dp_world_size,
        auto_ac_off=auto_ac_off,
    )
    mem_bytes = (
        maybe_adjust_auto_plan_for_2p5bp(model, key, mem_plan, dp_world_size=dp_world_size)
        if key == "pretrain_2p5bp"
        else (int(mem_plan.static_weight_bytes), int(mem_plan.static_optimizer_state_bytes), int(mem_plan.estimated_total_peak_bytes), str(mem_plan.reason))
    )
    sm75_note = _sm75_throughput_notice(resolved_backend)
    return AutoZipSRPlan(
        preset=key, backend=resolved_backend, mode=str(cfg["mode"]), emb_state_mode=str(cfg["emb_state_mode"]),
        lr=float(cfg["lr"] if lr is None else lr), weight_decay=float(cfg["weight_decay"] if weight_decay is None else weight_decay),
        recommended_tier=mem_plan.recommended_tier,
        use_triton=resolved_backend in ("cuda", "rocm") or (resolved_backend == "xpu" and is_triton_device("xpu")),
        protected_params=_find_protected_params(model, exclude_modules),
        static_weight_bytes=mem_bytes[0], static_optimizer_state_bytes=mem_bytes[1], estimated_total_peak_bytes=mem_bytes[2],
        reason=f"{mem_bytes[3]}; {sm75_note}" if sm75_note else mem_bytes[3],
        fsdp2=bool(fsdp2), dp_world_size=int(mem_plan.dp_world_size), auto_ac_off=bool(auto_ac_off),
        ac_policy=str(mem_plan.ac_policy), ac_off_headroom_bytes=int(mem_plan.ac_off_headroom_bytes),
        ac_off_headroom_fraction=float(mem_plan.ac_off_headroom_fraction),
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


_DEFAULT_LAYER_PAGER_EXCLUDES: frozenset[str] = frozenset({"embed", "norm", "lm_head"})


class ZipSRAutoHandle:
    """Unified handle returned by `auto_zipsr()` across resident, layer_pager, and zero3."""

    def __init__(
        self,
        raw: Any,
        *,
        optimizer: Any,
        backend: str,
        tier: str,
        plan: AutoZipSRPlan,
        protected_params: tuple[str, ...],
        controller: Any = None,
        ac_fallback: ACFallbackController | None = None,
    ) -> None:
        self._raw = raw
        self.optimizer = optimizer
        self.backend = backend
        self.tier = tier
        self.plan = plan
        self.protected_params = protected_params
        self.controller = controller
        self.ac_fallback = ac_fallback
        self._closed = False

    @property
    def raw(self) -> Any:
        return self._raw

    @property
    def __class__(self) -> type[Any]:
        return type(self._raw)

    @__class__.setter
    def __class__(self, _value: type[Any]) -> None:
        raise TypeError("ZipSRAutoHandle.__class__ is read-only.")

    def run_step_with_ac_fallback(
        self,
        step_fn: Callable[[str], Any],
        *,
        model: nn.Module | None = None,
        on_policy_change: Callable[[str], None] | None = None,
    ) -> Any:
        """Run one step with deterministic OOM AC-policy ladder downgrade."""
        fb = self.ac_fallback or ACFallbackController(initial_policy=self.plan.ac_policy)
        self.ac_fallback = fb
        return fb.run_step(
            step_fn,
            model=model,
            optimizer=self.optimizer,
            controller=self.controller,
            on_policy_change=on_policy_change,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.controller is not None and callable(getattr(self.controller, "remove_hooks", None)):
            self.controller.remove_hooks()
        for attr in ("close", "detach"):
            fn = getattr(self._raw, attr, None)
            if callable(fn):
                fn()
                return

    def __enter__(self) -> ZipSRAutoHandle:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _build_zero3_handle(plan: AutoZipSRPlan, clean_excl: tuple[str, ...], kwargs: dict[str, Any]) -> ZipSRAutoHandle:
    from .deepspeed_zero3 import ZipSRDeepSpeedOptimizer, ZipSRDeepSpeedZero3Bridge

    explicit_br = kwargs.pop("bridge", None)
    if explicit_br is not None and clean_excl:
        raise NotImplementedError("auto_zipsr(deepspeed_zero3=True) cannot merge exclude_modules into a pre-built bridge.")
    bridge = explicit_br or ZipSRDeepSpeedZero3Bridge(global_seed=int(kwargs.pop("global_seed", 0)), exclude_modules=clean_excl)
    z3_opt = ZipSRDeepSpeedOptimizer(bridge=bridge, lr=plan.lr, weight_decay=plan.weight_decay, use_triton=bool(kwargs.pop("use_triton", plan.use_triton)))
    return ZipSRAutoHandle(z3_opt, optimizer=z3_opt, backend=plan.backend, tier="deepspeed_zero3", plan=plan, protected_params=plan.protected_params)


def _build_fsdp2_handle(
    model: nn.Module,
    plan: AutoZipSRPlan,
    clean_excl: tuple[str, ...],
    use_triton: bool,
    kwargs: dict[str, Any],
) -> ZipSRAutoHandle:
    check_not_graph_capturing(is_capturing=kwargs.pop("is_capturing", None))
    fully_shard_fn = kwargs.pop("fully_shard_fn", None)
    ctrl_kwargs = dict(kwargs.pop("fsdp2_controller_kwargs", None) or {})
    if not (hasattr(model, "set_requires_gradient_sync") and hasattr(model, "set_post_optim_event")):
        fp_dtypes = {p.dtype for p in model.parameters() if p.is_floating_point()}
        if len(fp_dtypes) > 1:
            raise ValueError(
                f"Root-level fully_shard requires uniform floating-point parameter dtypes, got {sorted(map(str, fp_dtypes))}; "
                "apply per-block fully_shard before auto_zipsr(..., fsdp2=True) or pass a uniform-dtype model."
            )
        if fully_shard_fn is None:
            from torch.distributed.fsdp import fully_shard as _default_fully_shard
            fully_shard_fn = _default_fully_shard
        fully_shard_fn(model)
        kwargs.setdefault("promote_embeddings", False)
        kwargs.setdefault("promote_norms", False)
    from ..runtime.builder import build_zipsr_adamw

    bundle = build_zipsr_adamw(
        model,
        lr=plan.lr,
        weight_decay=plan.weight_decay,
        mode=plan.mode,
        emb_state_mode=plan.emb_state_mode,
        lr_rules=list(kwargs.pop("lr_rules", ())) + _build_protected_rules(clean_excl),
        create_step_controller=False,
        state_format="subclass",
        cast_2d_to_bf16=False,
        use_triton=use_triton,
        **kwargs,
    )
    ctrl = FSDP2StepInBackwardController(model, bundle.optimizer, **ctrl_kwargs)
    ac_fb = ACFallbackController(initial_policy=plan.ac_policy)
    return ZipSRAutoHandle(
        bundle, optimizer=bundle.optimizer, backend=plan.backend, tier="fsdp2",
        plan=plan, protected_params=plan.protected_params, controller=ctrl, ac_fallback=ac_fb,
    )


def _build_pager_handle(model: nn.Module, plan: AutoZipSRPlan, clean_excl: tuple[str, ...], vram_budget_gb: float | None, use_triton: bool, kwargs: dict[str, Any]) -> ZipSRAutoHandle:
    custom_excl = [t for t in clean_excl if t.lower() not in _DEFAULT_LAYER_PAGER_EXCLUDES]
    if custom_excl:
        raise NotImplementedError(f"layer_pager backend does not support custom exclude_modules={custom_excl!r}.")
    from ..distributed.layer_pager import LayerPagedZipSR

    pager = LayerPagedZipSR.for_consumer_gpu(model, vram_gb=float(vram_budget_gb if vram_budget_gb is not None else 16.0), lr=plan.lr, weight_decay=plan.weight_decay, mode=plan.mode, emb_state_mode=plan.emb_state_mode, pin_memory=plan.backend in ("cuda", "xpu"), use_triton=use_triton, **kwargs)
    return ZipSRAutoHandle(pager, optimizer=pager, backend=plan.backend, tier="layer_pager", plan=plan, protected_params=plan.protected_params)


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
    fsdp2: bool = False,
    auto_ac_off: bool = False,
    dp_world_size: int = 1,
    **kwargs: Any,
) -> Any:
    """Plan or construct ZipSR optimizer stack with automatic FP32 island protection."""
    want_z3 = bool(kwargs.pop("deepspeed_zero3", False))
    if fsdp2 and want_z3:
        raise ValueError("auto_zipsr cannot enable both fsdp2=True and deepspeed_zero3=True.")
    plan = _plan_auto_zipsr(
        model, preset=preset, vram_budget_gb=vram_budget_gb, backend=backend,
        exclude_modules=exclude_modules, lr=lr, weight_decay=weight_decay,
        fsdp2=fsdp2, auto_ac_off=auto_ac_off, dp_world_size=dp_world_size,
    )
    if dry_run:
        return plan
    clean_excl = tuple(tok.strip() for tok in exclude_modules if tok.strip())
    if plan.preset == "pretrain_2p5bp":
        from .masterless_2p5bp import assemble_auto_pretrain_2p5bp

        return assemble_auto_pretrain_2p5bp(
            model, plan, clean_excl=clean_excl, kwargs=kwargs, handle_cls=ZipSRAutoHandle
        )
    if want_z3:
        return _build_zero3_handle(plan, clean_excl, kwargs)
    if plan.recommended_tier == "infeasible":
        raise MemoryError(f"auto_zipsr plan infeasible: {plan.reason}")
    use_triton = bool(kwargs.pop("use_triton", plan.use_triton))
    if fsdp2:
        return _build_fsdp2_handle(model, plan, clean_excl, use_triton, kwargs)
    if plan.recommended_tier == "layer_pager":
        return _build_pager_handle(model, plan, clean_excl, vram_budget_gb, use_triton, kwargs)
    from ..runtime.builder import build_zipsr_adamw

    bundle = build_zipsr_adamw(
        model, lr=plan.lr, weight_decay=plan.weight_decay, mode=plan.mode, emb_state_mode=plan.emb_state_mode,
        lr_rules=list(kwargs.pop("lr_rules", ())) + _build_protected_rules(clean_excl),
        cast_2d_to_bf16=bool(kwargs.pop("cast_2d_to_bf16", plan.backend in ("cuda", "rocm", "xpu"))),
        use_triton=use_triton, **kwargs,
    )
    ac_fb = ACFallbackController(initial_policy=plan.ac_policy)
    return ZipSRAutoHandle(bundle, optimizer=bundle.optimizer, backend=plan.backend, tier="resident", plan=plan, protected_params=plan.protected_params, ac_fallback=ac_fb)


__all__ = ["ACFallbackController", "AC_FALLBACK_ORDER", "AutoZipSRPlan", "ZipSRAutoHandle", "auto_zipsr"]
