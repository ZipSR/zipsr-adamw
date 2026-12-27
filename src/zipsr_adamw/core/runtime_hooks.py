# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`ZipSRPlugin` extension protocols, launcher hooks, and ephemeral attachment registry."""
from __future__ import annotations
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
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
@dataclass(frozen=True, slots=True)
class StagedParamTags:
    """Ephemeral pre-construction handoff tags materialized into `param_groups` on init."""
    name: str
    is_emb: bool = False
    is_norm: bool = False
    is_conv: bool = False
    is_moe_grouped: bool = False
class _IdentityWeakMap:
    """O(1) identity-keyed weak map immune to `torch.Tensor.__eq__` ambiguity."""
    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ref[Any], Any]] = {}
    def _evict(self, obj_id: int, dead_ref: weakref.ref[Any]) -> None:
        cur = self._entries.get(obj_id)
        if cur is not None and cur[0] is dead_ref:
            self._entries.pop(obj_id, None)
    def set(self, obj: Any, value: Any) -> None:
        oid = id(obj)
        def _cb(r: weakref.ref[Any], k: int = oid) -> None:
            self._evict(k, r)
        ref = weakref.ref(obj, _cb)
        self._entries[oid] = (ref, value)
    def get(self, obj: Any, default: Any = None) -> Any:
        entry = self._entries.get(id(obj))
        if entry is None:
            return default
        ref, val = entry
        if ref() is not obj:
            return default
        return val
    def pop(self, obj: Any, default: Any = None) -> Any:
        entry = self._entries.get(id(obj))
        if entry is None:
            return default
        ref, val = entry
        if ref() is not obj:
            return default
        self._entries.pop(id(obj), None)
        return val
def _fallback_attr(obj: Any, attr_name: str, default: Any = None) -> Any:
    """Read-only fallback for external legacy stubs (never writes attributes)."""
    return getattr(obj, attr_name, default)
class RuntimeAttachmentRegistry:
    """Process-local ephemeral attachment store (strictly outside `torch.compile`)."""
    def __init__(self) -> None:
        self._host_weights = _IdentityWeakMap()
        self._logical_shapes = _IdentityWeakMap()
        self._layer_pagers = _IdentityWeakMap()
        self._expert_pagers = _IdentityWeakMap()
        self._cached_fp8 = _IdentityWeakMap()
        self._step_providers = _IdentityWeakMap()
        self._staged_tags = _IdentityWeakMap()
    def set_host_weight(self, param: Any, host_weight: Any) -> None:
        if host_weight is None:
            self._host_weights.pop(param, None)
        else:
            self._host_weights.set(param, host_weight)
    def get_host_weight(self, param: Any, default: Any = None) -> Any:
        val = self._host_weights.get(param, None)
        if val is not None:
            return val
        return _fallback_attr(param, "_zipsr_" + "host_weight", default)
    def clear_host_weight(self, param: Any) -> None:
        self._host_weights.pop(param, None)
    def set_logical_shape(self, param: Any, shape: tuple[int, ...] | None) -> None:
        if shape is None:
            self._logical_shapes.pop(param, None)
        else:
            self._logical_shapes.set(param, tuple(int(d) for d in shape))
    def get_logical_shape(self, param: Any, default: Any = None) -> tuple[int, ...] | None:
        val = self._logical_shapes.get(param, None)
        if val is not None:
            return tuple(int(d) for d in val)
        raw = _fallback_attr(param, "_zipsr_" + "logical_shape", default)
        if raw is None:
            return None
        return tuple(int(d) for d in raw)
    def clear_logical_shape(self, param: Any) -> None:
        self._logical_shapes.pop(param, None)
    def set_layer_pager(self, model: Any, pager: Any) -> None:
        if pager is None:
            self._layer_pagers.pop(model, None)
        else:
            self._layer_pagers.set(model, pager)
    def get_layer_pager(self, model: Any, default: Any = None) -> Any:
        val = self._layer_pagers.get(model, None)
        if val is not None:
            return val
        return _fallback_attr(model, "_zipsr_" + "layer_pager", default)
    def clear_layer_pager(self, model: Any, expected: Any = None) -> None:
        if expected is not None:
            cur = self._layer_pagers.get(model, None)
            if cur is not expected:
                return
        self._layer_pagers.pop(model, None)
    def set_expert_pager(self, model: Any, pager: Any) -> None:
        if pager is None:
            self._expert_pagers.pop(model, None)
        else:
            self._expert_pagers.set(model, pager)
    def get_expert_pager(self, model: Any, default: Any = None) -> Any:
        val = self._expert_pagers.get(model, None)
        if val is not None:
            return val
        return _fallback_attr(model, "_zipsr_" + "expert_pager", default)
    def clear_expert_pager(self, model: Any, expected: Any = None) -> None:
        if expected is not None:
            cur = self._expert_pagers.get(model, None)
            if cur is not expected:
                return
        self._expert_pagers.pop(model, None)
    def set_cached_fp8(self, module: Any, pair: tuple[Any, Any] | None) -> None:
        if pair is None:
            self._cached_fp8.pop(module, None)
        else:
            self._cached_fp8.set(module, pair)
    def get_cached_fp8(self, module: Any, default: Any = None) -> Any:
        val = self._cached_fp8.get(module, None)
        if val is not None:
            return val
        return _fallback_attr(module, "_zipsr_" + "cached_fp8", default)
    def clear_cached_fp8(self, module: Any) -> None:
        self._cached_fp8.pop(module, None)
    def set_step_provider(self, tensor: Any, fn: Callable[[], int] | None) -> None:
        if fn is None:
            self._step_providers.pop(tensor, None)
        else:
            self._step_providers.set(tensor, fn)
    def get_step_provider(self, tensor: Any) -> Callable[[], int] | None:
        val = self._step_providers.get(tensor, None)
        if val is not None:
            return val
        return _fallback_attr(tensor, "_zipsr_" + "get_step", None)
    def clear_step_provider(self, tensor: Any) -> None:
        self._step_providers.pop(tensor, None)
    def stage_param_tags(self, param: Any, tags: StagedParamTags) -> None:
        self._staged_tags.set(param, tags)
    def get_staged_param_tags(self, param: Any) -> StagedParamTags | None:
        val = self._staged_tags.get(param, None)
        if isinstance(val, StagedParamTags):
            return val
        legacy_name = _fallback_attr(param, "_zipsr_" + "param_name", None)
        if legacy_name is not None:
            return StagedParamTags(
                name=str(legacy_name),
                is_emb=bool(_fallback_attr(param, "_zipsr_" + "is_emb", False)),
                is_norm=bool(_fallback_attr(param, "_zipsr_" + "is_norm", False)),
                is_conv=bool(_fallback_attr(param, "_zipsr_" + "is_conv", False)),
                is_moe_grouped=bool(_fallback_attr(param, "_zipsr_" + "is_moe_grouped", False)),
            )
        return None
    def clear_staged_param_tags(self, param: Any) -> None:
        self._staged_tags.pop(param, None)
_REGISTRY = RuntimeAttachmentRegistry()
set_host_weight = _REGISTRY.set_host_weight
get_host_weight = _REGISTRY.get_host_weight
clear_host_weight = _REGISTRY.clear_host_weight
set_logical_shape = _REGISTRY.set_logical_shape
get_logical_shape = _REGISTRY.get_logical_shape
clear_logical_shape = _REGISTRY.clear_logical_shape
set_layer_pager = _REGISTRY.set_layer_pager
get_layer_pager = _REGISTRY.get_layer_pager
clear_layer_pager = _REGISTRY.clear_layer_pager
set_expert_pager = _REGISTRY.set_expert_pager
get_expert_pager = _REGISTRY.get_expert_pager
clear_expert_pager = _REGISTRY.clear_expert_pager
set_cached_fp8 = _REGISTRY.set_cached_fp8
get_cached_fp8 = _REGISTRY.get_cached_fp8
clear_cached_fp8 = _REGISTRY.clear_cached_fp8
set_step_provider = _REGISTRY.set_step_provider
get_step_provider = _REGISTRY.get_step_provider
clear_step_provider = _REGISTRY.clear_step_provider
stage_param_tags = _REGISTRY.stage_param_tags
get_staged_param_tags = _REGISTRY.get_staged_param_tags
clear_staged_param_tags = _REGISTRY.clear_staged_param_tags
def register_param_names_in_groups(
    param_groups: Iterable[dict[str, Any]],
    id_to_name: Mapping[int, str] | None = None,
) -> int:
    """Populate `param_names` aligned with `group['params']` inside `param_groups`."""
    total = 0
    lookup = id_to_name or {}
    for group in param_groups:
        params = list(group.get("params", ()))
        existing = list(group.get("param_names", ()))
        if len(existing) == len(params):
            names = [
                str(existing[i]) if existing[i] else str(lookup.get(id(p), ""))
                for i, p in enumerate(params)
            ]
        else:
            names = [str(lookup.get(id(p), "")) for p in params]
        group["param_names"] = names
        total += sum(1 for nm in names if nm)
    return total
def _iter_groups(opt_or_group: Any) -> Iterable[Mapping[str, Any]]:
    if opt_or_group is None:
        return ()
    if isinstance(opt_or_group, Mapping):
        return (opt_or_group,)
    pgs = getattr(opt_or_group, "param_groups", None)
    if pgs is None:
        return ()
    return pgs
def get_param_name(param: Any, opt_or_group: Any = None) -> str:
    """Resolve canonical parameter FQN from `param_groups`, falling back read-only."""
    pid = id(param)
    for grp in _iter_groups(opt_or_group):
        params = grp.get("params", ())
        names = grp.get("param_names")
        if names is None:
            continue
        for p, nm in zip(params, names, strict=False):
            if p is param or id(p) == pid:
                if nm:
                    return str(nm)
                break
    staged = get_staged_param_tags(param)
    if staged is not None and staged.name:
        return staged.name
    legacy = _fallback_attr(param, "_zipsr_" + "name", "")
    return str(legacy) if legacy else ""
def get_param_role_flags(param: Any, opt_or_group: Any = None) -> dict[str, bool]:
    """Read immutable policy role flags for `param` from its owning `param_group`."""
    pid = id(param)
    for grp in _iter_groups(opt_or_group):
        for p in grp.get("params", ()):
            if p is param or id(p) == pid:
                return {
                    "zipsr_emb": bool(grp.get("zipsr_emb", False)),
                    "zipsr_norm": bool(grp.get("zipsr_norm", False)),
                    "fp32_state": bool(grp.get("fp32_state", False)),
                    "cautious_exempt": bool(grp.get("cautious_exempt", False)),
                    "is_moe_grouped": bool(grp.get("is_moe_grouped", False)),
                }
    staged = get_staged_param_tags(param)
    if staged is not None:
        return {
            "zipsr_emb": bool(staged.is_emb),
            "zipsr_norm": bool(staged.is_norm),
            "fp32_state": bool(staged.is_emb or staged.is_norm or staged.is_conv),
            "cautious_exempt": bool(staged.is_emb or staged.is_norm or staged.is_conv),
            "is_moe_grouped": bool(staged.is_moe_grouped),
        }
    return {
        "zipsr_emb": False,
        "zipsr_norm": False,
        "fp32_state": False,
        "cautious_exempt": False,
        "is_moe_grouped": False,
    }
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
            "See `extras/staging_archive/fdp_storage` for the archived backend."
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
            "See `extras/staging_archive/moe_pager` for the archived pager."
        )
    return _EXPERT_PAGER_CLS
