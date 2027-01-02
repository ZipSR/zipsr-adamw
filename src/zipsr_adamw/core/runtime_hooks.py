# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`ZipSRPlugin` extension protocols, launcher hooks, and param-name lookup."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from .attachment_registry import (
    _REGISTRY as _REGISTRY, RuntimeAttachmentRegistry, StagedParamTags, _IdentityWeakMap as _IdentityWeakMap,
    _fallback_attr, _iter_groups, clear_cached_fp8, clear_expert_pager,
    clear_host_weight, clear_layer_pager, clear_logical_shape,
    clear_staged_param_tags, clear_step_provider, get_cached_fp8,
    get_expert_pager, get_host_weight, get_layer_pager, get_logical_shape,
    get_param_role_flags, get_staged_param_tags, get_step_provider,
    register_param_names_in_groups, set_cached_fp8, set_expert_pager,
    set_host_weight, set_layer_pager, set_logical_shape, set_step_provider,
    stage_param_tags,
)
@dataclass
class StepContext:
    """Eager outer-step context passed to `ZipSRPlugin` hooks (never traced into Triton)."""
    step: int
    loss: float | None = None
    has_nonfinite: bool = False
    skip_step: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
@dataclass
class ParamStepStats:
    """Optional lightweight per-parameter statistics emitted to `ZipSRPlugin.on_param_post_step`."""
    sub_ulp_hits: int = 0
    total_elems: int = 0
    cautious_active: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
@runtime_checkable
class ZipSRPlugin(Protocol):
    """Composable optimizer extension protocol invoked at eager `step()` boundaries."""
    name: str
    def on_attach(self, optimizer: Any) -> None: ...
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None: ...
    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None: ...
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
    def on_detach(self, optimizer: Any) -> None: ...
@runtime_checkable
class StepControllerProtocol(Protocol):
    """Typed contract implemented by `ZipsrEmb32StepController` / `GradPipeline`."""
    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None: ...
@runtime_checkable
class MonitorHookProtocol(Protocol):
    """Callback bundle registered by `zipsr_adamw.monitor` so `core` never imports it."""
    def active_monitor_step(self, optimizer: Any) -> int | Any: ...
    def begin_opt_monitor(
        self,
        optimizer: Any,
        *,
        fallback_monitor: Any = None,
    ) -> None: ...
    def finish_opt_monitor(
        self,
        optimizer: Any,
        use_flush: bool = True,
        *,
        fallback_monitor: Any = None,
    ) -> None: ...
    def record_optimizer_step_stats(
        self,
        monitor: Any,
        *,
        step: int | Any,
        st: dict[str, Any] | None = None,
        lr_scale: Any = None,
        active_mask: Any = None,
    ) -> None: ...
_ACTIVE_MONITOR_PROVIDER: MonitorHookProtocol | None = None
def set_active_monitor_provider(provider: MonitorHookProtocol | None) -> None:
    """Register (or clear) the active monitor hook provider from `runtime`/`monitor`."""
    global _ACTIVE_MONITOR_PROVIDER
    _ACTIVE_MONITOR_PROVIDER = provider
def get_active_monitor_provider() -> MonitorHookProtocol | None:
    """Return the currently registered monitor hook provider (or `None`)."""
    return _ACTIVE_MONITOR_PROVIDER
def active_monitor_step(optimizer: Any) -> int | Any:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is None:
        return int(getattr(optimizer, "_monitor_step_idx", 0))
    return prov.active_monitor_step(optimizer)
def begin_opt_monitor(optimizer: Any, *, fallback_monitor: Any = None) -> None:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is not None:
        prov.begin_opt_monitor(optimizer, fallback_monitor=fallback_monitor)
def finish_opt_monitor(
    optimizer: Any,
    use_flush: bool = True,
    *,
    fallback_monitor: Any = None,
) -> None:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is not None:
        prov.finish_opt_monitor(optimizer, use_flush=use_flush, fallback_monitor=fallback_monitor)
def record_optimizer_step_stats(
    monitor: Any,
    *,
    step: int | Any,
    st: dict[str, Any] | None = None,
    lr_scale: Any = None,
    active_mask: Any = None,
) -> None:
    prov = _ACTIVE_MONITOR_PROVIDER
    if prov is not None:
        prov.record_optimizer_step_stats(
            monitor,
            step=step,
            st=st,
            lr_scale=lr_scale,
            active_mask=active_mask,
        )
_EMB_ROWV_OPS: tuple[Callable[..., dict[str, Any]], Callable[..., str]] | None = None
def register_emb_rowv_ops(
    init_fn: Callable[..., dict[str, Any]],
    launch_fn: Callable[..., str],
) -> None:
    """Register `kernels.emb_rowv` ops without `core -> runtime` imports."""
    global _EMB_ROWV_OPS
    _EMB_ROWV_OPS = (init_fn, launch_fn)
def get_emb_rowv_ops() -> tuple[Callable[..., dict[str, Any]], Callable[..., str]]:
    """Return registered `(init_emb_rowv_state, launch_emb_rowv_int8_m_step)` callables."""
    if _EMB_ROWV_OPS is None:
        raise RuntimeError(
            "row_v_int8_m embedding ops are not registered. Import "
            "`zipsr_adamw.kernels.emb_rowv` or construct via "
            "`from zipsr_adamw import ZipSRAdamW` / `build_zipsr_adamw` / `build_zipsr_preset`."
        )
    return _EMB_ROWV_OPS
_FP8_EPILOGUE_LAUNCHER: Callable[..., str] | None = None
_TARGET_EMA_LAUNCHER: Callable[..., tuple[str, Any]] | None = None
_DELTA_EPILOGUE_LAUNCHER: Callable[..., Any] | None = None
def register_fp8_epilogue_launcher(fn: Callable[..., str]) -> None:
    """Register `kernels.epilogue_fp8` launcher without `core -> runtime` imports."""
    global _FP8_EPILOGUE_LAUNCHER
    _FP8_EPILOGUE_LAUNCHER = fn
def get_fp8_epilogue_launcher() -> Callable[..., str]:
    """Return registered `launch_zipsr_fp8_epilogue_step` wrapper."""
    if _FP8_EPILOGUE_LAUNCHER is None:
        raise RuntimeError(
            "FP8/MXFP8 epilogue launcher is not registered. Import "
            "`zipsr_adamw.kernels.epilogue_fp8` or attach via "
            "`zipsr_adamw.runtime.epilogue_plugins`."
        )
    return _FP8_EPILOGUE_LAUNCHER
_TARGET_EMA_CPU_REF: Callable[..., Any] | None = None
def register_target_ema_cpu_ref(fn: Callable[..., Any]) -> None:
    """Register `runtime.epilogue_plugins.step_target_ema_eager` without upward imports."""
    global _TARGET_EMA_CPU_REF
    _TARGET_EMA_CPU_REF = fn
def get_target_ema_cpu_ref() -> Callable[..., Any]:
    """Return registered Target-EMA CPU/eager reference step callable."""
    if _TARGET_EMA_CPU_REF is None:
        raise RuntimeError(
            "Target-EMA CPU reference is not registered. Import "
            "`zipsr_adamw.runtime.epilogue_plugins` first."
        )
    return _TARGET_EMA_CPU_REF
def register_target_ema_launcher(fn: Callable[..., tuple[str, Any]]) -> None:
    """Register `kernels.epilogue_delta_ema` launcher without `core -> runtime` imports."""
    global _TARGET_EMA_LAUNCHER
    _TARGET_EMA_LAUNCHER = fn
def get_target_ema_launcher() -> Callable[..., tuple[str, Any]]:
    """Return registered `launch_zipsr_target_ema_step` wrapper."""
    if _TARGET_EMA_LAUNCHER is None:
        raise RuntimeError(
            "Target-EMA epilogue launcher is not registered. Import "
            "`zipsr_adamw.kernels.epilogue_delta_ema` or attach via "
            "`zipsr_adamw.runtime.epilogue_plugins`."
        )
    return _TARGET_EMA_LAUNCHER
def register_delta_epilogue_launcher(fn: Callable[..., Any]) -> None:
    """Register `kernels.epilogue_delta_ema` launcher without `core -> runtime` imports."""
    global _DELTA_EPILOGUE_LAUNCHER
    _DELTA_EPILOGUE_LAUNCHER = fn
def get_delta_epilogue_launcher() -> Callable[..., Any]:
    """Return registered `launch_zipsr_delta_epilogue_step` wrapper."""
    if _DELTA_EPILOGUE_LAUNCHER is None:
        raise RuntimeError(
            "Delta epilogue launcher is not registered. Import "
            "`zipsr_adamw.kernels.epilogue_delta_ema` or `zipsr_adamw.sync.delta_math`."
        )
    return _DELTA_EPILOGUE_LAUNCHER
def _find_param_name_in_group(param: Any, pid: int, grp: Any) -> str:
    names = grp.get("param_names")
    if names is None:
        return ""
    for p, nm in zip(grp.get("params", ()), names, strict=False):
        if p is param or id(p) == pid:
            return str(nm) if nm else ""
    return ""
def get_param_name(param: Any, opt_or_group: Any = None) -> str:
    """Resolve canonical parameter FQN from `param_groups`, falling back read-only."""
    pid = id(param)
    for grp in _iter_groups(opt_or_group):
        found = _find_param_name_in_group(param, pid, grp)
        if found:
            return found
    staged = get_staged_param_tags(param)
    if staged is not None and staged.name:
        return staged.name
    legacy = _fallback_attr(param, "_zipsr_" + "name", "")
    return str(legacy) if legacy else ""
__all__ = [
    "MonitorHookProtocol",
    "ParamStepStats",
    "RuntimeAttachmentRegistry",
    "StagedParamTags",
    "StepContext",
    "StepControllerProtocol",
    "ZipSRPlugin",
    "active_monitor_step",
    "begin_opt_monitor",
    "clear_cached_fp8",
    "clear_expert_pager",
    "clear_host_weight",
    "clear_layer_pager",
    "clear_logical_shape",
    "clear_staged_param_tags",
    "clear_step_provider",
    "finish_opt_monitor",
    "get_active_monitor_provider",
    "get_dcp_storage_backend",
    "get_expert_pager_cls",
    "get_cached_fp8",
    "get_delta_epilogue_launcher",
    "get_emb_rowv_ops",
    "get_expert_pager",
    "get_fp8_epilogue_launcher",
    "get_host_weight",
    "get_layer_pager",
    "get_logical_shape",
    "get_param_name",
    "get_param_role_flags",
    "get_staged_param_tags",
    "get_step_provider",
    "get_target_ema_cpu_ref",
    "get_target_ema_launcher",
    "record_optimizer_step_stats",
    "register_delta_epilogue_launcher",
    "register_emb_rowv_ops",
    "register_fp8_epilogue_launcher",
    "register_param_names_in_groups",
    "register_dcp_storage_backend",
    "register_expert_pager_cls",
    "register_target_ema_cpu_ref",
    "register_target_ema_launcher",
    "set_active_monitor_provider",
    "set_cached_fp8",
    "set_expert_pager",
    "set_host_weight",
    "set_layer_pager",
    "set_logical_shape",
    "set_step_provider",
    "stage_param_tags",
]
_DCP_STORAGE_BACKENDS: dict[str, dict[str, Any]] = {}
def register_dcp_storage_backend(
    name: str,
    *,
    writer_cls: Any,
    reader_cls: Any,
    validate_io_alignment: Any = None,
) -> None:
    """Register an optional DCP storage backend without `distributed -> staging` imports."""
    _DCP_STORAGE_BACKENDS[str(name)] = {
        "writer_cls": writer_cls,
        "reader_cls": reader_cls,
        "validate_io_alignment": validate_io_alignment,
    }
def get_dcp_storage_backend(name: str) -> dict[str, Any]:
    """Look up a registered optional DCP storage backend or fail closed."""
    key = str(name)
    spec = _DCP_STORAGE_BACKENDS.get(key)
    if spec is None:
        raise RuntimeError(
            f"DCP storage backend {key!r} is not registered. "
            "Use PyTorch native DCP with Block-128 planners."
        )
    return spec
_EXPERT_PAGER_CLS: Any = None
def register_expert_pager_cls(cls: Any) -> None:
    """Register the optional MoE expert pager class without upward imports."""
    global _EXPERT_PAGER_CLS
    _EXPERT_PAGER_CLS = cls
def get_expert_pager_cls() -> Any:
    """Return the registered MoE expert pager class or fail closed."""
    if _EXPERT_PAGER_CLS is None:
        raise RuntimeError(
            "ExpertPagedZipSR is not registered. "
            "Use `MoeExpertPager` from `zipsr_adamw.distributed` instead."
        )
    return _EXPERT_PAGER_CLS
