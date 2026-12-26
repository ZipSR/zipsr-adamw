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
"""MegaTrain-orthogonal layer-streaming trainer/optimizer wrapper (`LayerPagedZipSR`).

Replaces MegaTrain's `12.0 B/p` FP32 CPU master + FP32 AdamW host pool with ZipSR's
masterless `2.0 B/p` BF16 weights + `1.0625 B/p` 4-bit NF4/Dyn4 host states (`3.0625 B/p`,
`3.92x` smaller on trunk), while retaining `Emb32`/`LN32` in FP32 and enforcing all
`RT20-01`..`RT20-05` safety invariants:
  - Deferred updates only (`post_accumulate_grad_hook` -> `step()`; never inside `.backward()`
    or `torch.autograd.grad(y.sum(), x)`).
  - Supports `lr_scale=0.0` skip and `lr == 0.0 and weight_decay == 0.0` `NaN` guard.
  - Supports `checkpoint(..., use_reentrant=False)` and `use_reentrant=True`; `torch.no_grad()`
    eval forwards never poison checkpoint/training caches.
  - Full `state_dict()` / `load_state_dict()` lifecycle (`assign=True` rejected fail-closed),
    `zero_grad()`, `detach_layer_hooks()`, and fail-closed `DistributedDataParallel` guard.
"""

from __future__ import annotations

import sys
import types
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from ..core.primitives import get_device_module
from ..core.primitives import unwrap_local as _unwrap_local
from ..core.runtime_hooks import (
    set_host_weight,
    set_logical_shape,
)
from ..core.state_subclass import ZipSRState4Bit
from ..runtime.host_dma import allocate_aligned_host_tensor as _allocate_aligned_host_tensor
from ..runtime.host_dma import (
    create_device_event,
)
from .pager_helpers import (
    _get_param_by_path,
    _is_inside_checkpoint_forward,
    _state_dict_to_device,
    _state_dict_to_host,
)

_MEGATRAIN_FP32_BPP: float = 12.0  # 4.0 FP32 master + 4.0 m + 4.0 v
_ZIPSR_TRUNK_BPP: float = 3.0625  # 2.0 BF16 SR weight + 1.0625 NF4/Dyn4 state
_HOST_RAM_GUARD_FRACTION: float = 0.85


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


def _assert_no_ddp(model: nn.Module) -> None:
    ddp_cls = nn.parallel.DistributedDataParallel
    if isinstance(model, ddp_cls):
        raise RuntimeError(
            "LayerPagedZipSR does not support DistributedDataParallel; "
            "use an un-wrapped single-node model with host paging."
        )
    fsdp_cls: tuple[type[Any], ...] = ()
    try:
        from torch.distributed.fsdp import FSDPModule

        fsdp_cls = (FSDPModule,)
    except ImportError:
        pass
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

    if fsdp_cls and isinstance(model, fsdp_cls):
        raise RuntimeError(
            "LayerPagedZipSR does not support FSDP2/FSDPModule; "
            "use an un-wrapped single-node model with host paging."
        )
    for m_name, mod in model.named_modules():
        if isinstance(mod, ddp_cls):
            raise RuntimeError(
                f"LayerPagedZipSR detected DistributedDataParallel submodule {m_name!r}; "
                "refusing to replace live DDP parameters with 0-element sentinels."
            )
        if fsdp_cls and isinstance(mod, fsdp_cls):
            raise RuntimeError(
                f"LayerPagedZipSR detected FSDP2/FSDPModule submodule {m_name!r}; "
                "refusing to replace sharded parameters with 0-element sentinels."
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


def _attach_layers_impl(self, layer_list: list[nn.Module], eligible_ids: set[int]) -> None:
    paged_seen: set[int] = set()
    for lid, mod in enumerate(layer_list):
        bindings: list[_PagedParamBinding] = []
        unique_params: list[nn.Parameter] = []
        layer_seen: set[int] = set()
        for rel_name, p in mod.named_parameters(remove_duplicate=False):
            pid = id(p)
            if pid not in eligible_ids:
                continue
            if "." in rel_name:
                owner_path, attr_name = rel_name.rsplit(".", 1)
                owner = mod.get_submodule(owner_path)
            else:
                owner = mod
                attr_name = rel_name
            if pid not in paged_seen:
                paged_seen.add(pid)
                orig_dev = p.device
                orig_dt = p.dtype
                orig_shape = tuple(int(s) for s in p.shape)
                slab_dt = (
                    torch.bfloat16
                    if (self.demote_to_bf16 and orig_dt == torch.float32)
                    else orig_dt
                )
                hw, raw = _allocate_aligned_host_tensor(
                    p,
                    dtype=slab_dt,
                    pin_memory=self.use_pin_memory,
                    target_device=(orig_dev if orig_dev.type != "cpu" else None),
                )
                self.host_weights[p] = hw
                self._host_weight_raws[p] = raw
                self._host_weight_pinned[p] = bool(hw.is_pinned())
                self._orig_meta[p] = (orig_dev, orig_dt, orig_shape)
                set_logical_shape(p, orig_shape)
                set_host_weight(p, hw)
                p.data = torch.empty((0,), dtype=slab_dt, device=orig_dev)
            orig_dev, orig_dt, _orig_shape = self._orig_meta[p]
            slab_dt = self.host_weights[p].dtype
            bindings.append(
                _PagedParamBinding(
                    owner=owner,
                    attr_name=attr_name,
                    rel_name=rel_name,
                    param=p,
                    orig_device=orig_dev,
                    orig_dtype=orig_dt,
                    slab_dtype=slab_dt,
                )
            )
            if pid not in layer_seen:
                layer_seen.add(pid)
                unique_params.append(p)

        if not bindings:
            continue

        orig_fwd = mod.forward
        rec = _PagedLayerRecord(
            layer_id=lid,
            module=mod,
            orig_forward=orig_fwd,
            bindings=bindings,
            unique_params=unique_params,
        )

        def _make_fwd(_rec: _PagedLayerRecord) -> Callable[..., Any]:
            def _run_layer_inner(*args: Any, **kwargs: Any) -> Any:
                grad_enabled = bool(torch.is_grad_enabled())
                in_ckpt_reentrant = (
                    (not grad_enabled)
                    and _is_inside_checkpoint_forward()
                    and _any_input_requires_grad(args, kwargs)
                )
                is_recompute = grad_enabled and _is_inside_checkpoint_recompute()
                tok: int | None = None
                if in_ckpt_reentrant:
                    self._ckpt_layers.add(_rec.layer_id)
                elif is_recompute:
                    self._ckpt_layers.add(_rec.layer_id)
                    self.bwd_pin_hits += 1
                elif grad_enabled:
                    self._next_fwd_tok += 1
                    tok = self._next_fwd_tok
                    self._active_fwd_tokens.add(tok)
                    self._fwd_seen_layers.add(_rec.layer_id)

                inp_dt = _first_floating_input_dtype(args, kwargs)
                dev0 = _rec.bindings[0].param.device
                autocast_on = _is_autocast_active(dev0)
                slot_hint = _rec.layer_id % max(2, self.prefetch_depth)
                layer_has_fp32_resident = any(
                    q.is_floating_point()
                    and q.dtype == torch.float32
                    and q not in self.host_weights
                    for q in _rec.module.parameters(recurse=True)
                )

                w_map: dict[int, torch.Tensor] = {}
                for p in _rec.unique_params:
                    hw_now = self._sync_host_weight_pin(
                        p, p.device if p.device.type != "cpu" else self._orig_meta[p][0]
                    )
                    hw_dt = hw_now.dtype
                    compute_dt = (
                        inp_dt
                        if (
                            inp_dt is not None
                            and not autocast_on
                            and inp_dt != hw_dt
                            and layer_has_fp32_resident
                        )
                        else hw_dt
                    )
                    if grad_enabled:
                        w_map[id(p)] = _FetchPagedParamFn.apply(
                            p,
                            self,
                            _rec.layer_id,
                            p,
                            compute_dt,
                            True,
                            slot_hint,
                            is_recompute,
                        )
                    else:
                        w_map[id(p)] = self._materialize_param_for_forward(
                            _rec.layer_id,
                            p,
                            compute_dtype=compute_dt,
                            grad_enabled_outer=False,
                            slot_hint=slot_hint,
                            is_recompute=False,
                        )

                saved_entries: list[tuple[nn.Module, str, nn.Parameter]] = []
                try:
                    for b in _rec.bindings:
                        saved_entries.append((b.owner, b.attr_name, b.param))
                        b.owner._parameters[b.attr_name] = w_map[id(b.param)]  # type: ignore[assignment]
                    return _rec.orig_forward(*args, **kwargs)
                finally:
                    for owner, attr_name, orig_p in saved_entries:
                        owner._parameters[attr_name] = orig_p
                    if tok is not None:
                        self._active_fwd_tokens.discard(tok)
                    if _rec.layer_id in self._bwd_weight_pin:
                        self._bwd_weight_pin.pop(_rec.layer_id, None)

            def _paged_forward(*args: Any, **kwargs: Any) -> Any:
                if self._detached:
                    return _rec.orig_forward(*args, **kwargs)
                grad_enabled = bool(torch.is_grad_enabled())
                in_ckpt_outer = _is_inside_checkpoint_forward()
                in_ckpt_recompute = _is_inside_checkpoint_recompute()
                if (
                    self.auto_checkpoint
                    and grad_enabled
                    and not in_ckpt_outer
                    and not in_ckpt_recompute
                ):
                    return _torch_checkpoint(_run_layer_inner, *args, use_reentrant=False, **kwargs)
                if (
                    not self.auto_checkpoint
                    and grad_enabled
                    and not in_ckpt_outer
                    and not in_ckpt_recompute
                ):
                    self._unckpt_fwd_layers.add(_rec.layer_id)
                    if len(self._unckpt_fwd_layers) >= 2 and not self._warned_unckpt:
                        self._warned_unckpt = True
                        warnings.warn(
                            "LayerPagedZipSR forward is running multiple layers without activation "
                            "checkpointing; autograd will retain materialized weights across layers. "
                            "Pass auto_checkpoint=True or wrap layers in torch.utils.checkpoint.",
                            UserWarning,
                            stacklevel=2,
                        )
                return _run_layer_inner(*args, **kwargs)

            return _paged_forward

        mod.forward = _make_fwd(rec)

        def _sd_hook(
            _module: nn.Module,
            state_dict: dict[str, Any],
            prefix: str,
            _local_metadata: dict[str, Any],
            _rec: _PagedLayerRecord = rec,
        ) -> dict[str, Any]:
            self.flush_async()
            for b in _rec.bindings:
                key = f"{prefix}{b.rel_name}"
                if key in state_dict and b.param in self.host_weights:
                    state_dict[key] = self.host_weights[b.param]
            return state_dict

        def _ld_pre_hook(
            state_dict: dict[str, Any],
            prefix: str,
            _local_metadata: dict[str, Any],
            _strict: bool,
            _missing: list[str],
            _unexpected: list[str],
            _error_msgs: list[str],
            _rec: _PagedLayerRecord = rec,
        ) -> None:
            # Invalidate ALL cached/pending state before loading checkpoint weights (`RT20-01`).
            self._clear_transient_state(clear_pending=True)
            for b in _rec.bindings:
                key = f"{prefix}{b.rel_name}"
                if key in state_dict and b.param in self.host_weights:
                    incoming = state_dict[key]
                    hw = self.host_weights[b.param]
                    if incoming.shape == hw.shape:
                        hw.copy_(incoming.detach().to(device="cpu", dtype=hw.dtype))
                        state_dict[key] = b.param.data

        def _ld_post_hook(
            module: nn.Module,
            _incompatible_keys: Any,
            _rec: _PagedLayerRecord = rec,
        ) -> None:
            for b in _rec.bindings:
                cur = _get_param_by_path(module, b.rel_name)
                if cur is not b.param:
                    raise RuntimeError(
                        "load_state_dict(assign=True) replaced a LayerPagedZipSR Parameter "
                        f"({b.rel_name!r}) and would orphan host_weights / optimizer state. "
                        "Call detach_layer_hooks() first or pass assign=False."
                    )

        rec.sd_hook_handle = mod._register_state_dict_hook(_sd_hook)
        rec.ld_hook_handle = mod._register_load_state_dict_pre_hook(_ld_pre_hook)
        rec.ld_post_hook_handle = mod.register_load_state_dict_post_hook(_ld_post_hook)

        def _commit_staged(p_sent: torch.Tensor) -> None:
            staged = self._staged_grads.pop(p_sent, None)
            if staged:
                acc = self._pending_grads.get(p_sent)
                for g_part in staged:
                    if acc is None:
                        acc = g_part.clone()
                    else:
                        acc.add_(g_part)
                assert acc is not None
                self._pending_grads[p_sent] = acc
            p_sent.grad = None

        for p in unique_params:
            rec.grad_hook_handles.append(p.register_post_accumulate_grad_hook(_commit_staged))
        self._layer_records.append(rec)


def _step_paged_param_impl(
    self,
    p: nn.Parameter,
    g_host: torch.Tensor,
    group: dict[str, Any],
    local_idx: int,
    global_idx: int,
    *,
    lr_scale: torch.Tensor | None,
    scale_val: float,
) -> None:
    orig_dev, _orig_dt, _orig_shape = self._orig_meta[p]
    target_dev = p.device if p.device.type != "cpu" else orig_dev
    hw = self._sync_host_weight_pin(p, target_dev)
    host_st = self._ensure_host_state(p, hw, group)
    lr_raw = group["lr"]
    lr_eff = float(lr_raw.item() if isinstance(lr_raw, torch.Tensor) else lr_raw) * scale_val
    wd_f = float(group["weight_decay"])
    if scale_val == 0.0 or (lr_eff == 0.0 and wd_f == 0.0):
        return

    if target_dev.type not in ("cuda", "xpu"):
        self.base_optimizer.state[hw] = host_st
        try:
            self.base_optimizer._step_one_param(
                hw,
                group,
                local_idx,
                global_idx,
                grad_override=g_host.to(dtype=torch.float32),
                lr_scale=lr_scale,
            )
            self.host_state[p] = self.base_optimizer.state.pop(hw)
        finally:
            self.base_optimizer.state.pop(hw, None)
        return

    # Accelerator path: stage weight + gradient + state into 4KB-aligned slab slot, step, write back.
    has_subclass_state = False
    state_items: list[tuple[str, torch.Tensor]] = []
    for k, v in host_st.items():
        if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
            continue
        if isinstance(v, torch.Tensor):
            v_loc = _unwrap_local(v)
            if isinstance(v_loc, ZipSRState4Bit):
                has_subclass_state = True
                break
            state_items.append((k, v_loc))
    lr_sc_dev = lr_scale.to(device=target_dev) if isinstance(lr_scale, torch.Tensor) else lr_scale
    if has_subclass_state:
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        mod = get_device_module(target_dev)
        s0 = self._get_copy_streams(target_dev)[0]
        cur_stream = mod.current_stream(target_dev)
        with mod.stream(s0):
            dev_st = _state_dict_to_device(host_st, target_dev, capturable=capturable)
            d_w = hw.to(device=target_dev, non_blocking=True)
            d_g = g_host.to(device=target_dev, non_blocking=True)
            ev_h2d = create_device_event(target_dev, device_mod=mod)
            ev_h2d.record(s0)
        cur_stream.wait_event(ev_h2d)
        self.base_optimizer.state[d_w] = dev_st
        try:
            self.base_optimizer._step_one_param(
                d_w, group, local_idx, global_idx, grad_override=d_g, lr_scale=lr_sc_dev
            )
            ev_cmp = create_device_event(target_dev, device_mod=mod)
            ev_cmp.record(cur_stream)
            s0.wait_event(ev_cmp)
            with mod.stream(s0):
                updated_host = _state_dict_to_host(
                    dev_st,
                    use_pin_memory=self.use_pin_memory,
                    target_device=target_dev,
                )
                hw_tmp = d_w.detach().to(device="cpu").clone()
                ev_d2h = create_device_event(target_dev, device_mod=mod)
                ev_d2h.record(s0)
            ev_d2h.synchronize()
            hw.copy_(hw_tmp)
            self.host_state[p] = updated_host
        finally:
            self.base_optimizer.state.pop(d_w, None)
            self.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
            self.base_optimizer._mt_cache.clear()
        return
    specs: list[tuple[torch.dtype, torch.Size]] = [
        (hw.dtype, hw.shape),
        (torch.float32, g_host.shape),
    ]
    specs.extend((t.dtype, t.shape) for _k, t in state_items)
    need_bytes = self._slab_pool.estimate_packed_bytes(specs)
    s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
        target_dev,
        need_bytes,
        need_device=True,
        use_pin_memory=self.use_pin_memory,
    )
    assert d_slot is not None
    h_w = h_slot.view(hw.dtype, hw.shape)
    d_w = d_slot.view(hw.dtype, hw.shape)
    h_w.copy_(hw)
    h_g = h_slot.view(torch.float32, g_host.shape)
    d_g = d_slot.view(torch.float32, g_host.shape)
    h_g.copy_(g_host)
    dev_st = {}
    transfers: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for k, t_host in state_items:
        h_v = h_slot.view(t_host.dtype, t_host.shape)
        h_v.copy_(t_host)
        d_v = d_slot.view(t_host.dtype, t_host.shape)
        dev_st[k] = d_v
        transfers.append((k, t_host, h_v, d_v))
    for k, v in host_st.items():
        if k not in dev_st:
            if k == "step" and isinstance(v, torch.Tensor):
                dev_st[k] = v.to(device=target_dev, dtype=torch.float32).reshape(())
            else:
                dev_st[k] = v

    mod = get_device_module(target_dev)
    st_stream = self._get_copy_streams(target_dev)[s_idx % len(self._get_copy_streams(target_dev))]
    cur_stream = mod.current_stream(target_dev)
    with mod.stream(st_stream):
        d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
        ev_h2d = create_device_event(target_dev, device_mod=mod)
        ev_h2d.record(st_stream)
    cur_stream.wait_event(ev_h2d)

    self.bytes_transferred_h2d += int(h_slot.cursor)
    self.base_optimizer.state[d_w] = dev_st
    try:
        lr_sc_dev = (
            lr_scale.to(device=target_dev) if isinstance(lr_scale, torch.Tensor) else lr_scale
        )
        self.base_optimizer._step_one_param(
            d_w,
            group,
            local_idx,
            global_idx,
            grad_override=d_g,
            lr_scale=lr_sc_dev,
        )
        ev_cmp = create_device_event(target_dev, device_mod=mod)
        ev_cmp.record(cur_stream)
        st_stream.wait_event(ev_cmp)
        with mod.stream(st_stream):
            h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_d2h = create_device_event(target_dev, device_mod=mod)
            ev_d2h.record(st_stream)
        ev_d2h.synchronize()
        self.bytes_transferred_d2h += int(h_slot.cursor)
        hw.copy_(h_w)
        for _k, t_host, h_v, _d_v in transfers:
            t_host.copy_(h_v)
        if "step" in dev_st:
            st_val = dev_st["step"]
            host_st["step"] = (
                st_val.detach().to(device="cpu").clone()
                if isinstance(st_val, torch.Tensor)
                else int(st_val)
            )
        for k, v in dev_st.items():
            if k not in ("step",) and k not in {tk for tk, *_ in transfers}:
                host_st[k] = (
                    v.detach().to(device="cpu").clone() if isinstance(v, torch.Tensor) else v
                )
    finally:
        self.base_optimizer.state.pop(d_w, None)
        self.base_optimizer._fp32_state_decision_cache.pop(id(d_w), None)
        self.base_optimizer._mt_cache.clear()
