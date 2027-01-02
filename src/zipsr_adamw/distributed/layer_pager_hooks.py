# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""MegaTrain-orthogonal layer-streaming trainer/optimizer wrapper (`LayerPagedZipSR`)."""
from __future__ import annotations
import sys
import types
import warnings
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _torch_checkpoint
from ..core.primitives import get_device_module, is_accelerator_tensor, unwrap_local as _unwrap_local, wrap_host_tensor_for_dtensor
from ..core.runtime_hooks import set_host_weight, set_layer_pager, set_logical_shape
from ..core.state_subclass import ZipSRState4Bit
from ..runtime.host_dma import allocate_aligned_host_tensor as _allocate_aligned_host_tensor, create_device_event, safe_pin_memory
def _pin_if_possible(t: torch.Tensor, *, use_pin_memory: bool, target_device: torch.device | None = None) -> torch.Tensor:
    if t.device.type != "cpu":
        t = t.detach().to(device="cpu")
    return safe_pin_memory(t, device=target_device, enabled=use_pin_memory)
def _state_item_to_host(val: Any, *, use_pin_memory: bool, dst_existing: Any = None, target_device: torch.device | None = None, ref_param: torch.Tensor | None = None, global_shape: tuple[int, ...] | torch.Size | None = None) -> Any:
    if isinstance(val, ZipSRState4Bit):
        if isinstance(dst_existing, ZipSRState4Bit) and dst_existing._shape == val._shape:
            dst_existing.codes.copy_(val.codes.detach(), non_blocking=is_accelerator_tensor(val.codes) and dst_existing.codes.is_pinned())
            dst_existing.scale.copy_(val.scale.detach(), non_blocking=is_accelerator_tensor(val.scale) and dst_existing.scale.is_pinned())
            return dst_existing
        c_cpu = _pin_if_possible(val.codes.detach().to(device="cpu").clone(), use_pin_memory=use_pin_memory, target_device=target_device)
        s_cpu = _pin_if_possible(val.scale.detach().to(device="cpu").clone(), use_pin_memory=use_pin_memory, target_device=target_device)
        sub_cpu = ZipSRState4Bit(c_cpu, s_cpu, kind=val.kind, shape=val._shape, block_size=val.block_size, dtype=val.dtype)
        if ref_param is not None and hasattr(ref_param, "device_mesh") and hasattr(ref_param, "placements"):
            return wrap_host_tensor_for_dtensor(sub_cpu, ref_param, global_shape=global_shape)
        return sub_cpu
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val)
        if isinstance(v_loc, ZipSRState4Bit):
            dst_loc = _unwrap_local(dst_existing) if isinstance(dst_existing, torch.Tensor) else dst_existing
            if isinstance(dst_loc, ZipSRState4Bit) and dst_loc._shape == v_loc._shape:
                dst_loc.codes.copy_(v_loc.codes.detach(), non_blocking=is_accelerator_tensor(v_loc.codes) and dst_loc.codes.is_pinned())
                dst_loc.scale.copy_(v_loc.scale.detach(), non_blocking=is_accelerator_tensor(v_loc.scale) and dst_loc.scale.is_pinned())
                return dst_existing
            return _state_item_to_host(v_loc, use_pin_memory=use_pin_memory, target_device=target_device, ref_param=ref_param, global_shape=global_shape)
        if isinstance(dst_existing, torch.Tensor):
            dst_loc = _unwrap_local(dst_existing)
            if dst_loc.shape == v_loc.shape and dst_loc.dtype == v_loc.dtype:
                dst_loc.copy_(v_loc.detach(), non_blocking=is_accelerator_tensor(v_loc) and dst_loc.is_pinned())
                return dst_existing
        cpu_t = _pin_if_possible(v_loc.detach().to(device="cpu").clone(), use_pin_memory=use_pin_memory, target_device=target_device)
        if ref_param is not None and hasattr(ref_param, "device_mesh") and hasattr(ref_param, "placements"):
            return wrap_host_tensor_for_dtensor(cpu_t, ref_param, global_shape=global_shape)
        return cpu_t
    return val
def _dtensor_global_shape_for_key(
    key: str, val: Any, ref_param: torch.Tensor | None, *, is_moe_st: bool = False
) -> tuple[int, ...] | None:
    if ref_param is None or not (hasattr(ref_param, "device_mesh") and hasattr(ref_param, "placements")):
        return None
    if key in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
        return None
    v_loc = _unwrap_local(val) if isinstance(val, torch.Tensor) else val
    if is_moe_st and key in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8"):
        return (int(ref_param.shape[0]),) + tuple(int(s) for s in v_loc.shape[1:]) if isinstance(v_loc, torch.Tensor) else None
    return tuple(int(s) for s in ref_param.shape) if key in ("exp_avg", "exp_avg_sq", "kahan_i8") else None
def _state_dict_to_host(
    st: dict[str, Any], *, use_pin_memory: bool, existing: dict[str, Any] | None = None,
    target_device: torch.device | None = None, ref_param: torch.Tensor | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_moe_st = "expert_steps" in st
    for k, v in st.items():
        if k == "step":
            out[k] = v.detach().to(device="cpu").clone() if isinstance(v, torch.Tensor) else int(v)
        elif k in ("ema_grad_norm", "ema_norm_step"):
            out[k] = _unwrap_local(v).detach().to(device="cpu").clone() if isinstance(v, torch.Tensor) else v
        else:
            prev = existing.get(k) if existing is not None else None
            gs = _dtensor_global_shape_for_key(k, v, ref_param, is_moe_st=is_moe_st)
            out[k] = _state_item_to_host(v, use_pin_memory=use_pin_memory, dst_existing=prev, target_device=target_device, ref_param=ref_param if gs is not None else None, global_shape=gs)
    return out
def _state_dict_to_device(host_st: dict[str, Any], device: torch.device, *, capturable: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in host_st.items():
        if k == "step":
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device=device, dtype=torch.float32, non_blocking=True).reshape(())
            else:
                out[k] = torch.tensor(float(v), dtype=torch.float32, device=device) if capturable else int(v)
            continue
        vl = _unwrap_local(v) if isinstance(v, torch.Tensor) else v
        if isinstance(vl, ZipSRState4Bit):
            out[k] = ZipSRState4Bit(vl.codes.to(device=device, non_blocking=True), vl.scale.to(device=device, non_blocking=True), kind=vl.kind, shape=vl._shape, block_size=vl.block_size, dtype=vl.dtype)
        elif isinstance(vl, torch.Tensor):
            out[k] = vl.to(device=device, non_blocking=True)
        else:
            out[k] = v
    return out
def _tensor_bytes_and_pinned(val: Any) -> tuple[int, int]:
    if not isinstance(val, torch.Tensor):
        return 0, 0
    vl = _unwrap_local(val)
    if isinstance(vl, ZipSRState4Bit):
        nb = vl.codes.numel() * vl.codes.element_size() + vl.scale.numel() * vl.scale.element_size()
        return nb, (nb if (vl.codes.is_pinned() and vl.scale.is_pinned()) else 0)
    nb = vl.numel() * vl.element_size()
    return nb, (nb if (vl.device.type == "cpu" and vl.is_pinned()) else 0)
def _get_param_by_path(module: Any, path: str) -> Any:
    cur: Any = module
    for seg in path.split("."):
        cur = getattr(cur, seg)
    return cur
def _is_inside_checkpoint_forward(max_depth: int = 24) -> bool:
    try:
        frame: types.FrameType | None = sys._getframe(1)
    except Exception:
        return False
    depth = 0
    while frame is not None and depth < max_depth:
        fn = frame.f_code.co_filename.replace("\\", "/")
        if fn.endswith("torch/utils/checkpoint.py") and frame.f_code.co_name in ("forward", "_checkpoint_impl", "checkpoint"):
            return True
        frame = frame.f_back
        depth += 1
    return False
_MEGATRAIN_FP32_BPP: float = 12.0  # 4.0 FP32 master + 4.0 m + 4.0 v
_ZIPSR_TRUNK_BPP: float = 3.0625  # 2.0 BF16 SR weight + 1.0625 NF4/Dyn4 state
_HOST_RAM_GUARD_FRACTION: float = 0.85
class _WeakIdentitySet:
    """Weak reference set keyed by object identity (safe for multi-element Tensors)."""
    def __init__(self) -> None:
        self._refs: dict[int, weakref.ref[Any]] = {}
    def add(self, obj: Any) -> None:
        oid = id(obj)
        def _drop(r: Any, k: int = oid) -> None: self._refs.pop(k, None) if self._refs.get(k) is r else None
        self._refs[oid] = weakref.ref(obj, _drop)
    def __contains__(self, obj: Any) -> bool:
        ref = self._refs.get(id(obj))
        return ref is not None and ref() is obj
_MATERIALIZED_PAGED_WEIGHTS = _WeakIdentitySet()
_WRAPPED_HF_GC_FUNCS = _WeakIdentitySet()
def is_materialized_paged_weight(tensor: Any) -> bool:
    return tensor in _MATERIALIZED_PAGED_WEIGHTS
def _dedup_layers(layers: Sequence[nn.Module]) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()
    for mod in layers:
        mid = id(mod)
        if mid not in seen:
            seen.add(mid)
            out.append(mod)
    return out
def _discover_transformer_layers(model: nn.Module, *, dedup: bool = True) -> list[nn.Module]:
    """Auto-discover sequential transformer blocks via `.layers`, `.model.layers`, or `.transformer.h`."""
    candidates = [
        getattr(model, "layers", None),
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
    ]
    for cand in candidates:
        if isinstance(cand, (nn.ModuleList, list, tuple)) and len(cand) > 0:
            if all(isinstance(m, nn.Module) for m in cand):
                mod_list: list[nn.Module] = [m for m in cand if isinstance(m, nn.Module)]
                return _dedup_layers(mod_list) if dedup else mod_list
    raise ValueError(
        "LayerPagedZipSR could not auto-discover transformer layers via "
        "'.layers', '.model.layers', or '.transformer.h'; pass layers=<Sequence[nn.Module]>."
    )
def _is_inside_checkpoint_recompute(max_depth: int = 32) -> bool:
    """Return True strictly inside `torch.utils.checkpoint` backward recomputation."""
    try:
        frame: types.FrameType | None = sys._getframe(1)
    except Exception:
        return False
    depth = 0
    while frame is not None and depth < max_depth:
        fn = frame.f_code.co_filename.replace("\\", "/")
        if fn.endswith("torch/utils/checkpoint.py") and frame.f_code.co_name in (
            "recompute_fn",
            "unpack_hook",
            "backward",
        ):
            return True
        frame = frame.f_back
        depth += 1
    return False
def _assert_no_ddp_fast(model: nn.Module) -> None:
    cls_list: list[type[Any]] = [nn.parallel.DistributedDataParallel, nn.DataParallel]
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
        cls_list.append(FullyShardedDataParallel)
    except ImportError:
        pass
    try:
        from torch.distributed.fsdp import FSDPModule
        cls_list.append(FSDPModule)
    except ImportError:
        pass
    blocked = tuple(cls_list)
    if isinstance(model, blocked):
        raise RuntimeError(
            f"LayerPagedZipSR does not support {type(model).__name__}; "
            "use an un-wrapped single-node model with host paging."
        )
def _assert_no_ddp(model: nn.Module) -> None:
    _assert_no_ddp_fast(model)
    cls_list: list[type[Any]] = [nn.parallel.DistributedDataParallel, nn.DataParallel]
    for mod_name, attr in (("torch.distributed.fsdp", "FullyShardedDataParallel"), ("torch.distributed.fsdp", "FSDPModule")):
        try:
            cls = getattr(__import__(mod_name, fromlist=[attr]), attr, None)
            if isinstance(cls, type):
                cls_list.append(cls)
        except ImportError:
            pass
    blocked = tuple(cls_list)
    dtensor_cls: tuple[type[Any], ...] = ()
    try:
        from torch.distributed.tensor import DTensor
        dtensor_cls = (DTensor,)
    except ImportError:
        try:
            from torch.distributed._tensor import DTensor
            dtensor_cls = (DTensor,)
        except ImportError:
            pass
    for m_name, mod in model.named_modules():
        if isinstance(mod, blocked):
            raise RuntimeError(
                f"LayerPagedZipSR detected {type(mod).__name__} submodule {m_name!r}; "
                "refusing to replace wrapped/sharded parameters with 0-element sentinels."
            )
    if dtensor_cls:
        for p_name, p in model.named_parameters(remove_duplicate=False):
            if isinstance(p, dtensor_cls):
                raise RuntimeError(
                    f"LayerPagedZipSR detected DTensor parameter {p_name!r}; "
                    "refusing to replace sharded DTensor parameters with 0-element sentinels."
                )
def _first_floating_input_dtype(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> torch.dtype | None:
    for obj in args:
        if isinstance(obj, torch.Tensor) and obj.is_floating_point():
            return obj.dtype
    for obj in kwargs.values():
        if isinstance(obj, torch.Tensor) and obj.is_floating_point():
            return obj.dtype
    return None
def _any_input_requires_grad(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    for obj in args:
        if isinstance(obj, torch.Tensor) and obj.requires_grad:
            return True
    for obj in kwargs.values():
        if isinstance(obj, torch.Tensor) and obj.requires_grad:
            return True
    return False
def _is_autocast_active(device: torch.device) -> bool:
    if device.type in ("cpu", "cuda", "xpu"):
        return bool(torch.is_autocast_enabled(device.type))
    return bool(torch.is_autocast_enabled())
class _FetchPagedParamFn(torch.autograd.Function):
    """Fetch a paged host tensor for forward and stage its gradient without mutating weights."""
    @staticmethod
    def forward(
        ctx: Any,
        sentinel: torch.Tensor,
        pager: Any,
        layer_id: int,
        param_ref: nn.Parameter,
        compute_dtype: torch.dtype,
        grad_enabled_outer: bool,
        slot_hint: int,
        is_recompute: bool = False,
    ) -> torch.Tensor:
        w_dev = pager._materialize_param_for_forward(
            layer_id,
            param_ref,
            compute_dtype=compute_dtype,
            grad_enabled_outer=grad_enabled_outer,
            slot_hint=slot_hint,
            is_recompute=is_recompute,
        )
        ctx.pager = pager
        ctx.param_ref = param_ref
        ctx.orig_dtype = sentinel.dtype
        ctx.orig_device = sentinel.device
        return w_dev
    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        pager: Any = ctx.pager
        p: nn.Parameter = ctx.param_ref
        # Deferred step invariant (`RT20-02`): stage FP32 grad only; NEVER step in backward!
        if grad_out is not None and ctx.needs_input_grad[0]:
            pager._stage_param_grad(p, grad_out)
            # 0-element sentinel grad triggers post_accumulate_grad_hook on `.backward()` only,
            # leaving `torch.autograd.grad(y.sum(), x)` completely side-effect free.
            tok = torch.zeros((0,), dtype=ctx.orig_dtype, device=ctx.orig_device)
            return tok, None, None, None, None, None, None, None
        return None, None, None, None, None, None, None, None
@dataclass
class _PagedParamBinding:
    owner: nn.Module
    attr_name: str
    rel_name: str
    param: nn.Parameter
    orig_device: torch.device
    orig_dtype: torch.dtype
    slab_dtype: torch.dtype
@dataclass
class _PagedLayerRecord:
    layer_id: int
    module: nn.Module
    orig_forward: Callable[..., Any]
    bindings: list[_PagedParamBinding] = field(default_factory=list)
    unique_params: list[nn.Parameter] = field(default_factory=list)
    sd_hook_handle: Any = None
    ld_hook_handle: Any = None
    ld_post_hook_handle: Any = None
    grad_hook_handles: list[Any] = field(default_factory=list)
    hf_gc_taken_over: bool = False
    orig_hf_gc_flag: bool | None = None
    has_orig_hf_gc_func: bool = False
    orig_hf_gc_func: Any = None
    materialized_depth: int = 0
def _evict_param_to_host(pager: Any, p: nn.Parameter) -> None:
    orig_dev, orig_dt, orig_shape = p.device, p.dtype, tuple(int(s) for s in p.shape)
    slab_dt = torch.bfloat16 if (pager.demote_to_bf16 and orig_dt == torch.float32) else orig_dt
    hw, raw = _allocate_aligned_host_tensor(p, dtype=slab_dt, pin_memory=pager.use_pin_memory, target_device=(orig_dev if orig_dev.type != "cpu" else None))
    pager.host_weights[p] = hw
    pager._host_weight_raws[p] = raw
    pager._host_weight_pinned[p] = bool(hw.is_pinned())
    pager._orig_meta[p] = (orig_dev, orig_dt, orig_shape)
    set_logical_shape(p, orig_shape)
    set_host_weight(p, hw)
    set_layer_pager(p, pager)
    p.data = torch.empty((0,), dtype=slab_dt, device=orig_dev)
def _collect_layer_bindings(pager: Any, mod: nn.Module, eligible_ids: set[int], paged_seen: set[int]) -> tuple[list[_PagedParamBinding], list[nn.Parameter]]:
    bindings, unique_params, layer_seen = [], [], set()
    for rel_name, p in mod.named_parameters(remove_duplicate=False):
        if id(p) not in eligible_ids:
            continue
        owner, attr_name = (mod.get_submodule(rel_name.rsplit(".", 1)[0]), rel_name.rsplit(".", 1)[1]) if "." in rel_name else (mod, rel_name)
        if id(p) not in paged_seen:
            paged_seen.add(id(p))
            _evict_param_to_host(pager, p)
        orig_dev, orig_dt, _ = pager._orig_meta[p]
        bindings.append(_PagedParamBinding(owner, attr_name, rel_name, p, orig_dev, orig_dt, pager.host_weights[p].dtype))
        if id(p) not in layer_seen:
            layer_seen.add(id(p))
            unique_params.append(p)
    return bindings, unique_params
def _materialize_layer_weights(pager: Any, rec: _PagedLayerRecord, grad_enabled: bool, is_recompute: bool, inp_dt: torch.dtype | None) -> dict[int, torch.Tensor]:
    autocast_on = _is_autocast_active(rec.bindings[0].param.device)
    has_fp32_res = any(q.is_floating_point() and q.dtype == torch.float32 and q not in pager.host_weights for q in rec.module.parameters(recurse=True))
    base_slot = (rec.layer_id % max(1, pager.prefetch_depth)) * max(1, getattr(pager, "_slab_stride", len(rec.unique_params)))
    w_map: dict[int, torch.Tensor] = {}
    for p_idx, p in enumerate(rec.unique_params):
        hw_dt = pager._sync_host_weight_pin(p, p.device if p.device.type != "cpu" else pager._orig_meta[p][0]).dtype
        c_dt = inp_dt if (inp_dt is not None and not autocast_on and inp_dt != hw_dt and has_fp32_res) else hw_dt
        w_mat = _FetchPagedParamFn.apply(p, pager, rec.layer_id, p, c_dt, True, base_slot + p_idx, is_recompute) if grad_enabled else pager._materialize_param_for_forward(rec.layer_id, p, compute_dtype=c_dt, grad_enabled_outer=False, slot_hint=base_slot + p_idx, is_recompute=False)
        try:
            _MATERIALIZED_PAGED_WEIGHTS.add(w_mat)
        except TypeError:
            pass
        w_map[id(p)] = w_mat
    return w_map
def _run_paged_layer_inner(pager: Any, rec: _PagedLayerRecord, *args: Any, _call_fn: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
    grad_on = bool(torch.is_grad_enabled())
    in_reent = (not grad_on) and _is_inside_checkpoint_forward() and _any_input_requires_grad(args, kwargs)
    is_recomp, tok = grad_on and _is_inside_checkpoint_recompute(), None
    if in_reent:
        pager._ckpt_layers.add(rec.layer_id)
    elif is_recomp:
        pager._ckpt_layers.add(rec.layer_id)
        pager.bwd_pin_hits += 1
    elif grad_on:
        pager._next_fwd_tok += 1
        tok = pager._next_fwd_tok
        pager._active_fwd_tokens.add(tok)
        pager._fwd_seen_layers.add(rec.layer_id)
    w_map = _materialize_layer_weights(pager, rec, grad_on, is_recomp, _first_floating_input_dtype(args, kwargs))
    saved = [(b.owner, b.attr_name, b.param) for b in rec.bindings]
    rec.materialized_depth += 1
    try:
        for b in rec.bindings:
            b.owner._parameters[b.attr_name] = w_map[id(b.param)]  # type: ignore[assignment]
        return (_call_fn or rec.orig_forward)(*args, **kwargs)
    finally:
        rec.materialized_depth -= 1
        for owner, attr_name, orig_p in saved:
            owner._parameters[attr_name] = orig_p
        if tok is not None:
            pager._active_fwd_tokens.discard(tok)
        pager._bwd_weight_pin.pop(rec.layer_id, None)
def _make_paged_hf_gc_wrapper(pager: Any, rec: _PagedLayerRecord, orig_gc_fn: Callable[..., Any]) -> Callable[..., Any]:
    def _wrapped_gc(fn: Callable[..., Any], *f_args: Any, **f_kwargs: Any) -> Any:
        if pager._detached or rec.materialized_depth > 0:
            return orig_gc_fn(fn, *f_args, **f_kwargs)
        def _mat_and_run(*a: Any, **kw: Any) -> Any:
            return _run_paged_layer_inner(pager, rec, *a, _call_fn=fn, **kw)
        return orig_gc_fn(_mat_and_run, *f_args, **f_kwargs)
    try:
        _WRAPPED_HF_GC_FUNCS.add(_wrapped_gc)
    except TypeError:
        pass
    return _wrapped_gc
def _take_over_hf_gc(pager: Any, rec: _PagedLayerRecord) -> None:
    if hasattr(rec.module, "gradient_checkpointing"):
        cur_flag = bool(rec.module.gradient_checkpointing)
        if rec.orig_hf_gc_flag is None:
            rec.orig_hf_gc_flag = cur_flag
        if cur_flag:
            setattr(rec.module, "gradient_checkpointing", False)  # noqa: B010
            rec.hf_gc_taken_over = True
    gc_fn = getattr(rec.module, "_gradient_checkpointing_func", None)
    if callable(gc_fn):
        try:
            already = gc_fn in _WRAPPED_HF_GC_FUNCS
        except TypeError:
            already = False
        if not already:
            if not rec.has_orig_hf_gc_func:
                rec.orig_hf_gc_func = gc_fn
                rec.has_orig_hf_gc_func = True
            setattr(rec.module, "_gradient_checkpointing_func", _make_paged_hf_gc_wrapper(pager, rec, gc_fn))  # noqa: B010
def _make_paged_forward(pager: Any, rec: _PagedLayerRecord) -> Callable[..., Any]:
    def _run_inner(*args: Any, **kwargs: Any) -> Any:
        return _run_paged_layer_inner(pager, rec, *args, **kwargs)
    def _paged_forward(*args: Any, **kwargs: Any) -> Any:
        if pager._detached:
            return rec.orig_forward(*args, **kwargs)
        _assert_no_ddp_fast(pager.model)
        _assert_no_ddp_fast(rec.module)
        _take_over_hf_gc(pager, rec)
        need_ckpt = bool(torch.is_grad_enabled()) and not _is_inside_checkpoint_forward() and not _is_inside_checkpoint_recompute()
        if need_ckpt and (pager.auto_checkpoint or rec.hf_gc_taken_over):
            return _torch_checkpoint(_run_inner, *args, use_reentrant=False, **kwargs)
        if need_ckpt:
            pager._unckpt_fwd_layers.add(rec.layer_id)
            if len(pager._unckpt_fwd_layers) >= 2 and not pager._warned_unckpt:
                pager._warned_unckpt = True
                warnings.warn("LayerPagedZipSR forward is running multiple layers without activation checkpointing; autograd will retain materialized weights across layers. Pass auto_checkpoint=True or wrap layers in torch.utils.checkpoint.", UserWarning, stacklevel=2)
        return _run_inner(*args, **kwargs)
    return _paged_forward
def _register_layer_hooks(pager: Any, rec: _PagedLayerRecord) -> None:
    def _sd_hook(_m: nn.Module, sd: dict[str, Any], prefix: str, _meta: dict[str, Any], _rec: _PagedLayerRecord = rec) -> dict[str, Any]:
        pager.flush_async()
        for b in _rec.bindings:
            key = f"{prefix}{b.rel_name}"
            if key in sd and b.param in pager.host_weights:
                sd[key] = pager.host_weights[b.param]
        return sd
    def _ld_pre_hook(sd: dict[str, Any], prefix: str, *_rest: Any, _rec: _PagedLayerRecord = rec) -> None:
        pager._clear_transient_state(clear_pending=True)
        for b in _rec.bindings:
            key = f"{prefix}{b.rel_name}"
            if key in sd and b.param in pager.host_weights and sd[key].shape == pager.host_weights[b.param].shape:
                hw = pager.host_weights[b.param]
                hw.copy_(sd[key].detach().to(device="cpu", dtype=hw.dtype))
                sd[key] = b.param.data
    def _ld_post_hook(module: nn.Module, _inc: Any, _rec: _PagedLayerRecord = rec) -> None:
        for b in _rec.bindings:
            if _get_param_by_path(module, b.rel_name) is not b.param:
                raise RuntimeError(f"load_state_dict(assign=True) replaced a LayerPagedZipSR Parameter ({b.rel_name!r}) and would orphan host_weights / optimizer state. Call detach_layer_hooks() first or pass assign=False.")
    def _commit_staged(p_sent: torch.Tensor) -> None:
        staged = pager._staged_grads.pop(p_sent, None)
        if staged:
            acc = pager._pending_grads.get(p_sent)
            for gp in staged:
                acc = gp.clone() if acc is None else acc.add_(gp)
            assert acc is not None
            pager._pending_grads[p_sent] = acc
        p_sent.grad = None
        if getattr(pager, "step_in_backward", False) and not _is_inside_checkpoint_recompute():
            pager._try_sib_paged_step(p_sent)
    rec.sd_hook_handle = rec.module._register_state_dict_hook(_sd_hook)
    rec.ld_hook_handle = rec.module._register_load_state_dict_pre_hook(_ld_pre_hook)
    rec.ld_post_hook_handle = rec.module.register_load_state_dict_post_hook(_ld_post_hook)
    rec.grad_hook_handles = [p.register_post_accumulate_grad_hook(_commit_staged) for p in rec.unique_params]
def _attach_layers_impl(self, layer_list: list[nn.Module], eligible_ids: set[int]) -> None:
    paged_seen: set[int] = set()
    for lid, mod in enumerate(layer_list):
        bindings, unique_params = _collect_layer_bindings(self, mod, eligible_ids, paged_seen)
        if not bindings:
            continue
        rec = _PagedLayerRecord(lid, mod, mod.forward, bindings, unique_params)
        _take_over_hf_gc(self, rec)
        mod.forward = _make_paged_forward(self, rec)
        _register_layer_hooks(self, rec)
        self._layer_records.append(rec)
def _collect_slab_state_items(host_st: dict[str, Any]) -> tuple[bool, list[tuple[str, torch.Tensor]]]:
    items: list[tuple[str, torch.Tensor]] = []
    for k, v in host_st.items():
        if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size") or not isinstance(v, torch.Tensor):
            continue
        v_loc = _unwrap_local(v)
        if isinstance(v_loc, ZipSRState4Bit):
            return True, []
        items.append((k, v_loc))
    return False, items
def _step_paged_subclass_dev(pager: Any, p: nn.Parameter, hw: torch.Tensor, g_host: torch.Tensor, host_st: dict[str, Any], group: dict[str, Any], local_idx: int, global_idx: int, target_dev: torch.device, lr_sc_dev: torch.Tensor | None) -> None:
    mod, s0 = get_device_module(target_dev), pager._get_copy_streams(target_dev)[0]
    with mod.stream(s0):
        dev_st = _state_dict_to_device(host_st, target_dev, capturable=bool(group.get("capturable", pager.base_optimizer.capturable)))
        d_w, d_g = hw.to(device=target_dev, non_blocking=True), g_host.to(device=target_dev, non_blocking=True)
        ev_h2d = create_device_event(target_dev, device_mod=mod)
        ev_h2d.record(s0)
    mod.current_stream(target_dev).wait_event(ev_h2d)
    pager.base_optimizer.state[d_w] = dev_st
    try:
        pager.base_optimizer._step_one_param(d_w, group, local_idx, global_idx, grad_override=d_g, lr_scale=lr_sc_dev)
        ev_cmp = create_device_event(target_dev, device_mod=mod)
        ev_cmp.record(mod.current_stream(target_dev))
        s0.wait_event(ev_cmp)
        with mod.stream(s0):
            upd_host = _state_dict_to_host(dev_st, use_pin_memory=pager.use_pin_memory, existing=host_st, target_device=target_dev)
            hw_tmp = d_w.detach().to(device="cpu").clone()
            ev_d2h = create_device_event(target_dev, device_mod=mod)
            ev_d2h.record(s0)
        ev_d2h.synchronize()
        hw.copy_(hw_tmp)
        pager.host_state[p] = upd_host
    finally:
        pager.base_optimizer.state.pop(d_w, None)
        pager.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
        pager.base_optimizer._mt_cache.clear()
def _writeback_slab_host(host_st: dict[str, Any], dev_st: dict[str, Any], transfers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
    for _k, t_host, h_v, _d_v in transfers:
        t_host.copy_(h_v)
    if "step" in dev_st:
        sv = dev_st["step"]
        host_st["step"] = sv.detach().to(device="cpu").clone() if isinstance(sv, torch.Tensor) else int(sv)
    tx_keys = {tk for tk, *_ in transfers}
    for k, v in dev_st.items():
        if k != "step" and k not in tx_keys:
            host_st[k] = v.detach().to(device="cpu").clone() if isinstance(v, torch.Tensor) else v
def _stage_slab_state_views(h_slot: Any, d_slot: Any, host_st: dict[str, Any], state_items: list[tuple[str, torch.Tensor]], target_dev: torch.device) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    dev_st: dict[str, Any] = {}
    transfers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for k, t_host in state_items:
        h_v, d_v = h_slot.view(t_host.dtype, t_host.shape), d_slot.view(t_host.dtype, t_host.shape)
        h_v.copy_(t_host)
        dev_st[k] = d_v
        transfers.append((k, t_host, h_v, d_v))
    for k, v in host_st.items():
        if k not in dev_st:
            dev_st[k] = v.to(device=target_dev, dtype=torch.float32).reshape(()) if (k == "step" and isinstance(v, torch.Tensor)) else v
    return dev_st, transfers
def _slab_d2h_sync(pager: Any, mod: Any, st_s: Any, cur_s: Any, target_dev: torch.device, h_slot: Any, d_slot: Any) -> None:
    ev_cmp = create_device_event(target_dev, device_mod=mod)
    ev_cmp.record(cur_s)
    st_s.wait_event(ev_cmp)
    with mod.stream(st_s):
        h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
        ev_d2h = create_device_event(target_dev, device_mod=mod)
        ev_d2h.record(st_s)
    ev_d2h.synchronize()
    pager.bytes_transferred_d2h += int(h_slot.cursor)
def _prepare_slab_pair(pager: Any, hw: torch.Tensor, g_host: torch.Tensor, host_st: dict[str, Any], state_items: list[tuple[str, torch.Tensor]], target_dev: torch.device) -> tuple[int, Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    s_idx, h_slot, d_slot = pager._slab_pool.acquire_slot(target_dev, pager._slab_pool.estimate_packed_bytes([(hw.dtype, hw.shape), (torch.float32, g_host.shape), *((t.dtype, t.shape) for _, t in state_items)]), need_device=True, use_pin_memory=pager.use_pin_memory)
    assert d_slot is not None
    h_w = h_slot.view(hw.dtype, hw.shape)
    h_w.copy_(hw)
    h_slot.view(torch.float32, g_host.shape).copy_(g_host)
    dev_st, transfers = _stage_slab_state_views(h_slot, d_slot, host_st, state_items, target_dev)
    return s_idx, h_slot, d_slot, h_w, d_slot.view(hw.dtype, hw.shape), d_slot.view(torch.float32, g_host.shape), dev_st, transfers
def _step_paged_slab_dev(pager: Any, hw: torch.Tensor, g_host: torch.Tensor, host_st: dict[str, Any], state_items: list[tuple[str, torch.Tensor]], group: dict[str, Any], local_idx: int, global_idx: int, target_dev: torch.device, lr_sc_dev: torch.Tensor | None) -> None:
    s_idx, h_slot, d_slot, h_w, d_w, d_g, dev_st, transfers = _prepare_slab_pair(pager, hw, g_host, host_st, state_items, target_dev)
    mod, st_s = get_device_module(target_dev), pager._get_copy_streams(target_dev)[s_idx % len(pager._get_copy_streams(target_dev))]
    cur_s = mod.current_stream(target_dev)
    ev_alloc = create_device_event(target_dev, device_mod=mod)
    ev_alloc.record(cur_s)
    with mod.stream(st_s):
        st_s.wait_event(ev_alloc)
        d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
        ev_h2d = create_device_event(target_dev, device_mod=mod)
        ev_h2d.record(st_s)
    cur_s.wait_event(ev_h2d)
    pager.bytes_transferred_h2d += int(h_slot.cursor)
    pager.base_optimizer.state[d_w] = dev_st
    try:
        pager.base_optimizer._step_one_param(d_w, group, local_idx, global_idx, grad_override=d_g, lr_scale=lr_sc_dev)
        _slab_d2h_sync(pager, mod, st_s, cur_s, target_dev, h_slot, d_slot)
        hw.copy_(h_w)
        _writeback_slab_host(host_st, dev_st, transfers)
    finally:
        pager.base_optimizer.state.pop(d_w, None)
        pager.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
        pager.base_optimizer._mt_cache.clear()
def _step_paged_param_impl(self, p: nn.Parameter, g_host: torch.Tensor, group: dict[str, Any], local_idx: int, global_idx: int, *, lr_scale: torch.Tensor | None, scale_val: float) -> None:
    target_dev = p.device if p.device.type != "cpu" else self._orig_meta[p][0]
    hw = self._sync_host_weight_pin(p, target_dev)
    host_st = self._ensure_host_state(p, hw, group)
    lr_raw = group["lr"]
    lr_eff = float(lr_raw.item() if isinstance(lr_raw, torch.Tensor) else lr_raw) * scale_val
    if scale_val == 0.0 or (lr_eff == 0.0 and float(group["weight_decay"]) == 0.0):
        return
    if target_dev.type not in ("cuda", "xpu"):
        self.base_optimizer.state[hw] = host_st
        try:
            self.base_optimizer._step_one_param(hw, group, local_idx, global_idx, grad_override=g_host.to(dtype=torch.float32), lr_scale=lr_scale)
            self.host_state[p] = self.base_optimizer.state.pop(hw)
        finally:
            self.base_optimizer.state.pop(hw, None)
        return
    has_sub, state_items = _collect_slab_state_items(host_st)
    lr_sc_dev = lr_scale.to(device=target_dev) if isinstance(lr_scale, torch.Tensor) else lr_scale
    if has_sub:
        _step_paged_subclass_dev(self, p, hw, g_host, host_st, group, local_idx, global_idx, target_dev, lr_sc_dev)
    else:
        _step_paged_slab_dev(self, hw, g_host, host_st, state_items, group, local_idx, global_idx, target_dev, lr_sc_dev)
