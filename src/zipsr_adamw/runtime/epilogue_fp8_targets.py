# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""FP8/MXFP8 epilogue buffer allocation, target dataclasses, and `torchao` subclass builder."""
from __future__ import annotations
import inspect
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn
from ..core.primitives import unwrap_local
from ..core.runtime_hooks import (
    ParamStepStats, StepContext, clear_cached_fp8, clear_step_provider,
    get_step_provider, set_cached_fp8, set_step_provider,
)
from ..kernels.epilogue_fp8 import (
    FP8_E4M3FN_MAX, MXFP8_BLOCK_SIZE, SUPPORTED_FP8_EPILOGUE_MODES,
    validate_fp8_epilogue_shape,
)
_PRECOMPUTED_FP8_CLS_CACHE: dict[type[Any], type[Any]] = {}
_MXFP8_SMALL_DIM_THRESHOLD: int = 2048
def _maybe_warn_small_mxfp8_dim(
    mode: str, shapes: list[tuple[int, ...]], *, warn_small_dim: bool
) -> None:
    if not warn_small_dim or not mode.startswith("mxfp8"):
        return
    small = [sh for sh in shapes if len(sh) == 2 and min(sh) < _MXFP8_SMALL_DIM_THRESHOLD]
    if small:
        warnings.warn(
            f"MXFP8 epilogue ({mode!r}) attached to 2D weight(s) with min(shape) < "
            f"{_MXFP8_SMALL_DIM_THRESHOLD} (first={small[0]}); standalone quantization overhead "
            "often exceeds Tensor Core speedup below D=2048 (pass warn_small_dim=False to silence).",
            UserWarning,
            stacklevel=3,
        )
def _require_fp8_dtype() -> torch.dtype:
    dt = getattr(torch, "float8_e4m3fn", None)
    if dt is None:
        raise RuntimeError("This PyTorch build does not expose torch.float8_e4m3fn.")
    return dt
@dataclass
class FP8EpilogueTarget:
    """Registered output buffers and freshness tag for single-pass FP8/MXFP8 epilogue."""
    param: torch.Tensor
    mode: str
    scale_is_inv: bool = False
    fresh_step: int = -1
    row_data: torch.Tensor | None = None
    row_scale: torch.Tensor | None = None
    col_data: torch.Tensor | None = None
    col_scale: torch.Tensor | None = None
    amax_buf: torch.Tensor | None = None
    delayed_scale_update: bool = False
    default_scale: float = 1.0
    te_workspace_key: str = "weight"
    te_param_attr: str = "weight"
    col_transposed: bool = True
    swizzle_32_4_4: bool = False
    name: str = "fp8_epilogue_target"
    is_2d_block32: bool = False
    _on_fresh: list[Callable[[FP8EpilogueTarget, int], None]] = field(default_factory=list, repr=False)
    _te_unswizzle_ws: Any = field(default=None, repr=False)
    _ao_base_cls: type[Any] | None = field(default=None, repr=False)
    _ao_sub_cls: type[Any] | None = field(default=None, repr=False)
    _ao_orig_cls: type[Any] | None = field(default=None, repr=False)
    _ao_bound_loc: Any = field(default=None, repr=False)
    _ao_optimizer: Any = field(default=None, repr=False)
    def detach_ao_binding(self) -> None:
        wl, orig = self._ao_bound_loc, self._ao_orig_cls
        self._ao_bound_loc = self._ao_orig_cls = self._te_unswizzle_ws = None
        self._on_fresh.clear()
        if wl is not None:
            if hasattr(wl, "invalidate_zipsr_cache"):
                wl.invalidate_zipsr_cache()
            wl._precomputed_fp8_data = wl._precomputed_scale = None
            clear_step_provider(wl)
            if orig is not None:
                wl.__class__ = orig
    def invalidate(self) -> None:
        self.fresh_step = -1
        if self.delayed_scale_update:
            def_sc = float(self.default_scale)
            for buf in (self.row_scale, self.amax_buf):
                if buf is not None and buf.is_floating_point():
                    buf.copy_(torch.where(torch.isfinite(buf), buf, torch.full_like(buf, def_sc)))
    def is_fresh(self, step: int) -> bool:
        s = int(step)
        return s >= 0 and self.fresh_step == s
    def mark_fresh(self, step: int) -> None:
        self.fresh_step = int(step)
        for cb in self._on_fresh:
            cb(self, self.fresh_step)
    def update_delayed_scale_from_amax(self) -> None:
        if not self.delayed_scale_update or self.amax_buf is None or self.row_scale is None:
            return
        amax_f = self.amax_buf.to(dtype=torch.float32)
        valid = torch.isfinite(amax_f) & (amax_f > 0.0)
        safe = torch.clamp(torch.where(valid, amax_f, torch.ones_like(amax_f)), min=1e-12)
        comp = (safe / FP8_E4M3FN_MAX) if self.scale_is_inv else (FP8_E4M3FN_MAX / safe)
        cur = self.row_scale.to(dtype=torch.float32)
        fb = torch.where(torch.isfinite(cur) & (cur > 0.0), cur, torch.full_like(cur, float(self.default_scale)))
        self.row_scale.copy_(torch.where(valid, comp, fb).to(dtype=self.row_scale.dtype))
    def on_attach(self, optimizer: Any) -> None:
        _bind_optimizer_fp8_registry(optimizer)[id(self.param)] = self
        self._ao_optimizer = optimizer
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def on_param_post_step(self, optimizer: Any, param: Any, group: dict[str, Any], stats: ParamStepStats | None) -> None:
        del optimizer, param, group, stats
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def state_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("mode", "scale_is_inv", "fresh_step", "delayed_scale_update", "default_scale")}
    def load_state_dict(self, state: dict[str, Any]) -> None:
        for k, fn in (("mode", str), ("scale_is_inv", bool), ("fresh_step", int), ("delayed_scale_update", bool), ("default_scale", float)):
            if k in state:
                setattr(self, k, fn(state[k]))
    def on_detach(self, optimizer: Any) -> None:
        reg = getattr(optimizer, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict) and reg.get(id(self.param)) is self:
            reg.pop(id(self.param), None)
        self.detach_ao_binding()
        self.invalidate()
class FP8EpilogueHandle:
    """Lifecycle handle returned by `attach_torchao_fp8_epilogue`."""
    def __init__(
        self,
        optimizer: Any,
        targets: list[FP8EpilogueTarget],
        hook_handles: list[Any],
        *,
        on_detach: list[Callable[[], None]] | None = None,
    ) -> None:
        self._optimizer = optimizer
        self.targets = list(targets)
        self._hook_handles = list(hook_handles)
        self._on_detach = list(on_detach or ())
        self._detached = False
    def invalidate_all(self) -> None:
        for t in self.targets:
            t.invalidate()
    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        reg = getattr(self._optimizer, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict):
            for t in self.targets:
                if reg.get(id(t.param)) is t:
                    reg.pop(id(t.param), None)
        for t in self.targets:
            t.detach_ao_binding()
        for fn in self._on_detach:
            fn()
        self.invalidate_all()
def _current_param_step(optimizer: Any, param: torch.Tensor) -> int:
    host_map = getattr(optimizer, "_param_step_host", None)
    if isinstance(host_map, dict) and id(param) in host_map:
        return int(host_map[id(param)])
    st = (getattr(optimizer, "state", None) or {}).get(param)
    if isinstance(st, dict) and "step" in st:
        sv = st["step"]
        if isinstance(sv, torch.Tensor):
            return int(sv.item()) if sv.device.type == "cpu" else int(getattr(optimizer, "_global_step", 0))
        return int(sv)
    return int(getattr(optimizer, "_global_step", 0))
def _sync_ao_target(t: FP8EpilogueTarget, step: int) -> None:
    wl = t._ao_bound_loc
    if wl is not None and t.row_data is not None and t.row_scale is not None:
        wl.set_zipsr_precomputed(t.row_data, t.row_scale, step)
def _bind_ao_loc_to_target(
    w_loc: Any, target: FP8EpilogueTarget, optimizer: Any, ao_base: type[Any], ao_sub: type[Any]
) -> None:
    orig_cls = w_loc.__class__
    if not isinstance(w_loc, ao_sub):
        w_loc.__class__ = ao_sub
    target._ao_base_cls, target._ao_sub_cls = ao_base, ao_sub
    target._ao_orig_cls = orig_cls if orig_cls is not ao_sub else (target._ao_orig_cls or ao_base)
    target._ao_bound_loc, target._ao_optimizer = w_loc, optimizer
    w_loc.attach_zipsr_cache(
        data=target.row_data, scale=target.row_scale,
        get_step=lambda opt=optimizer, t=target: _current_param_step(opt, t.param), step_tag=-1,
    )
    if _sync_ao_target not in target._on_fresh:
        target._on_fresh.append(_sync_ao_target)
def _allocate_epilogue_buffers(p_local: torch.Tensor, mode: str) -> tuple[Any, ...]:
    fp8_dt, dev = _require_fp8_dtype(), p_local.device
    shape = tuple(int(d) for d in p_local.shape)
    validate_fp8_epilogue_shape(mode, shape)
    if mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        r_d = torch.empty(shape, dtype=fp8_dt, device=dev)
        r_s = torch.full((shape[0], shape[1] // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev)
        if mode == "mxfp8_ue8m0_rowwise":
            return r_d, r_s, None, None, None, False
        return r_d, r_s, torch.empty((shape[1], shape[0]), dtype=fp8_dt, device=dev), torch.full((shape[1], shape[0] // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev), None, False
    if mode in ("fp8_rowwise", "fp8_tensorwise"):
        sc_sh = (shape[0],) if mode == "fp8_rowwise" else (1,)
        return torch.empty(shape, dtype=fp8_dt, device=dev), torch.ones(sc_sh, dtype=torch.float32, device=dev), None, None, torch.zeros(sc_sh, dtype=torch.float32, device=dev), True
    raise ValueError(f"Unsupported mode={mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}")
def _realloc_target_if_needed(target: FP8EpilogueTarget, new_loc: torch.Tensor) -> None:
    if target.row_data is not None and target.row_scale is not None and tuple(int(d) for d in target.row_data.shape) == tuple(int(d) for d in new_loc.shape) and target.row_data.device == new_loc.device:
        return
    target.row_data, target.row_scale, target.col_data, target.col_scale, target.amax_buf, target.delayed_scale_update = _allocate_epilogue_buffers(new_loc, target.mode)
def _rebind_target_if_assigned(module: nn.Module, target: FP8EpilogueTarget, reg: dict[int, FP8EpilogueTarget], *, invalidate_on_change: bool = True, param_attr: str | None = None) -> bool:
    w_now = getattr(module, param_attr or target.te_param_attr, None)
    if not isinstance(w_now, torch.Tensor) or w_now is target.param:
        return False
    if reg.get(id(target.param)) is target:
        reg.pop(id(target.param), None)
    ao_base, ao_sub, ao_opt, had_ao = target._ao_base_cls, target._ao_sub_cls, target._ao_optimizer, target._ao_bound_loc is not None
    if had_ao:
        target.detach_ao_binding()
    target.param = w_now
    reg[id(w_now)] = target
    new_loc = unwrap_local(w_now)
    if had_ao and ao_base is not None and ao_sub is not None and isinstance(new_loc, ao_base):
        _realloc_target_if_needed(target, new_loc)
        _bind_ao_loc_to_target(new_loc, target, ao_opt, ao_base, ao_sub)
    if invalidate_on_change:
        target.invalidate()
    return True
def _ao_attach_zipsr_cache(self: Any, *, data: Any = None, scale: Any = None, get_step: Any = None, step_tag: int = -1) -> None:
    self._precomputed_fp8_data, self._precomputed_scale, self._fp8_step_tag = data, scale, int(step_tag)
    set_step_provider(self, get_step)
def _ao_set_zipsr_precomputed(self: Any, data: torch.Tensor, scale: torch.Tensor, step_tag: int) -> None:
    self._precomputed_fp8_data, self._precomputed_scale, self._fp8_step_tag = data, scale, int(step_tag)
def _ao_invalidate_zipsr_cache(self: Any) -> None:
    self._fp8_step_tag = -1
def _rebuild_precomputed_fp8_weight(base_cls: type[Any], raw_tensor: torch.Tensor, state: dict[str, Any] | None = None) -> Any:
    sub_cls = make_precomputed_fp8_weight_cls(base_cls)
    obj = torch.Tensor._make_subclass(sub_cls, raw_tensor, require_grad=bool(raw_tensor.requires_grad))
    if state:
        obj.__dict__.update(state)
    obj._precomputed_fp8_data = obj._precomputed_scale = None
    obj._fp8_step_tag = -1
    clear_step_provider(obj)
    return obj
def _build_ao_hit_metadata(pre_scale: torch.Tensor) -> Any | None:
    try:
        from torchao.float8.fsdp_utils import Float8AllGatherMetadata
    except Exception:
        return (pre_scale,)
    try:
        return (Float8AllGatherMetadata(pre_scale),)
    except TypeError:
        return None
def make_precomputed_fp8_weight_cls(base_cls: type[Any]) -> type[Any]:
    """Build cached, picklable dynamic-FP8 tensor subclass skipping redundant cast when fresh."""
    cached = _PRECOMPUTED_FP8_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached
    base_fn = getattr(base_cls, "fsdp_pre_all_gather", None)
    sig_params = list(inspect.signature(base_fn).parameters.values()) if base_fn is not None else []
    is_5arg = len(sig_params) >= 6 or (len(sig_params) == 5 and sig_params[0].name != "self")
    if is_5arg:
        def _fsdp_pre_all_gather(self: Any, mesh: Any, orig_size: Any, contig_stride: Any, module: Any, mp_policy: Any) -> Any:
            pd, ps = getattr(self, "_precomputed_fp8_data", None), getattr(self, "_precomputed_scale", None)
            gs, tag = get_step_provider(self), getattr(self, "_fp8_step_tag", -1)
            cur = int(gs()) if gs is not None else None
            msz = int(mesh.size()) if hasattr(mesh, "size") else 1
            even = pd is not None and orig_size is not None and len(orig_size) >= 1 and int(pd.shape[0]) * msz == int(orig_size[0])
            if pd is not None and ps is not None and cur is not None and tag == cur and even:
                meta = _build_ao_hit_metadata(ps)
                if meta is not None:
                    return (pd,), meta
            return base_cls.fsdp_pre_all_gather(self, mesh, orig_size, contig_stride, module, mp_policy)
    else:
        def _fsdp_pre_all_gather(self: Any, mesh: Any) -> Any:  # type: ignore[misc]
            pd, ps = getattr(self, "_precomputed_fp8_data", None), getattr(self, "_precomputed_scale", None)
            gs, tag = get_step_provider(self), getattr(self, "_fp8_step_tag", -1)
            cur = int(gs()) if gs is not None else None
            if pd is not None and ps is not None and cur is not None and tag == cur:
                return (pd,), (ps,)
            return base_cls.fsdp_pre_all_gather(self, mesh)
    def _reduce_ex(self: Any, _proto: int) -> Any:
        raw = torch.Tensor._make_subclass(torch.Tensor, self.detach(), require_grad=bool(self.requires_grad))
        skip = ("_precomputed_fp8_data", "_precomputed_scale", "_fp8_step_tag", "_zipsr_get_step")
        state = {k: v for k, v in getattr(self, "__dict__", {}).items() if k not in skip}
        return (_rebuild_precomputed_fp8_weight, (base_cls, raw, state))
    cls_name = f"_ZipSRPrecomputed_{base_cls.__name__}"
    sub_cls = type(cls_name, (base_cls,), {
        "__module__": __name__, "__qualname__": cls_name,
        "__reduce_ex__": _reduce_ex, "attach_zipsr_cache": _ao_attach_zipsr_cache,
        "set_zipsr_precomputed": _ao_set_zipsr_precomputed,
        "invalidate_zipsr_cache": _ao_invalidate_zipsr_cache,
        "fsdp_pre_all_gather": _fsdp_pre_all_gather,
    })
    globals()[cls_name] = sub_cls
    _PRECOMPUTED_FP8_CLS_CACHE[base_cls] = sub_cls
    return sub_cls
def _default_torchao_predicate(module: nn.Module) -> bool:
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    wl = unwrap_local(w)
    if wl.ndim != 2 or wl.dtype != torch.bfloat16:
        return False
    cn = module.__class__.__name__
    return "Float8Linear" in cn or "MXLinear" in cn or type(wl).__name__ == "WeightWithDynamicFloat8CastTensor"
def _bind_optimizer_fp8_registry(optimizer: Any) -> dict[int, FP8EpilogueTarget]:
    if not hasattr(optimizer, "_global_step"):
        optimizer._global_step = 0
    reg = getattr(optimizer, "_fp8_epilogue_targets", None)
    if not isinstance(reg, dict):
        reg = {}
        optimizer._fp8_epilogue_targets = reg
    return reg
def _collect_fp8_matches(model: nn.Module, pred: Callable[[nn.Module], bool], ao_base: type[Any] | None, mode: str, allow_shadow_cache: bool) -> list[tuple[nn.Module, torch.Tensor, torch.Tensor, bool]]:
    matched: list[tuple[nn.Module, torch.Tensor, torch.Tensor, bool]] = []
    for mod in model.modules():
        w = getattr(mod, "weight", None) if pred(mod) else None
        if not isinstance(w, torch.Tensor):
            continue
        wl = unwrap_local(w)
        is_ao = ao_base is not None and isinstance(wl, ao_base)
        if is_ao and mode.startswith("mxfp8"):
            raise ValueError(f"WeightWithDynamicFloat8CastTensor incompatible with mode={mode!r}.")
        if not is_ao and not allow_shadow_cache:
            raise ValueError(f"Module {mod.__class__.__name__} uses non-FSDP2 weight {type(wl).__name__}; pass allow_shadow_cache=True to opt in.")
        validate_fp8_epilogue_shape(mode, tuple(int(d) for d in wl.shape))
        matched.append((mod, w, wl, is_ao))
    return matched
def _register_fp8_module_target(mod: nn.Module, w: torch.Tensor, wl: torch.Tensor, is_ao: bool, optimizer: Any, reg: dict[int, FP8EpilogueTarget], mode: str, scale_is_inv: bool, ao_base: type[Any] | None, ao_sub: type[Any] | None) -> tuple[FP8EpilogueTarget, list[Any], Callable[[], None]]:
    r_d, r_s, c_d, c_s, amax, delayed = _allocate_epilogue_buffers(wl, mode)
    tgt = FP8EpilogueTarget(param=w, mode=mode, scale_is_inv=bool(scale_is_inv), row_data=r_d, row_scale=r_s, col_data=c_d, col_scale=c_s, amax_buf=amax, delayed_scale_update=delayed)
    if is_ao and ao_base is not None and ao_sub is not None:
        _bind_ao_loc_to_target(wl, tgt, optimizer, ao_base, ao_sub)
    reg[id(w)] = tgt
    def _pre(m: nn.Module, _args: Any, t: FP8EpilogueTarget = tgt, opt: Any = optimizer) -> None:
        _rebind_target_if_assigned(m, t, reg, invalidate_on_change=True)
        set_cached_fp8(m, (t.row_data, t.row_scale)) if t.is_fresh(_current_param_step(opt, t.param)) else clear_cached_fp8(m)
    def _post(m: nn.Module, _inc: Any, t: FP8EpilogueTarget = tgt) -> None:
        _rebind_target_if_assigned(m, t, reg, invalidate_on_change=True)
        t.invalidate()
    return tgt, [mod.register_forward_pre_hook(_pre), mod.register_load_state_dict_post_hook(_post)], (lambda m=mod: clear_cached_fp8(m))
