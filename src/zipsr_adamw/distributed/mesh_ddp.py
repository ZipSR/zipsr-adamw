# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""DDP communication hook with transient FP32 gradient accumulation and async all-red..."""
import inspect
import math
from collections.abc import Callable, Iterable
from typing import Any
import torch
import torch.distributed as dist
import torch.nn as nn
from ..core.primitives import get_device_module, is_accelerator_tensor, is_dtensor, unwrap_local
from ..grouping import (
    _DIRECT_EMBED_PARAM_TOKENS,
    _SSM_FP32_TOKENS,
    _is_conv_param_name,
    _is_norm_param_name,
    _name_matches_patterns,
)
from ..runtime.host_dma import create_device_event
def _is_compiling() -> bool:
    return bool(
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    )
def _fp32_transient_bucket_comm_hook(
    state: "DDPTransientFP32GradController",
    bucket: dist.GradBucket,
) -> torch.futures.Future[torch.Tensor]:
    """DDP comm hook folding prior `no_sync()` FP32 grads into a single FP32 `all_reduce`."""
    return state._handle_bucket(bucket)
class DDPTransientFP32GradController:
    """Manage transient FP32 gradient buffers across DDP `no_sync()` microsteps and async..."""
    def __init__(
        self,
        ddp_model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        grad_accum: int = 1,
        scale_grads_by_inv_ga: bool = False,
        async_comm: bool = True,
        process_group: Any | None = None,
        max_grad_norm: float | None = None,
        use_transient_fp32_grad: bool = True,
        transient_fp32_min_grad_accum: int | None = None,
        register_hooks: bool = True,
    ) -> None:
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        self.ddp_model = ddp_model
        self.optimizer = optimizer
        self.grad_accum = int(grad_accum)
        self.scale_grads_by_inv_ga = bool(scale_grads_by_inv_ga)
        self.async_comm = bool(async_comm)
        self.process_group = process_group
        self.max_grad_norm = max_grad_norm
        self.use_transient_fp32_grad = bool(use_transient_fp32_grad)
        self.transient_fp32_min_grad_accum = transient_fp32_min_grad_accum
        self._fp32_grads: dict[int, torch.Tensor] = {}
        self._touched_ids: set[int] = set()
        self._sync_active_ids: set[int] = set()
        self._synced_param_ids: set[int] = set()
        self._pending_events: list[Any] = []
        self._hook_handles: list[Any] = []
        self._comm_hook_registered = False
        self._params_by_id: dict[int, nn.Parameter] = {}
        self._in_sync_microstep = False
        self._bucket_count = 0
        for p in ddp_model.parameters():
            if p.requires_grad:
                self._params_by_id[id(p)] = p
        if register_hooks:
            self.register_hooks()
    def _inv_ga(self) -> float:
        return (1.0 / float(self.grad_accum)) if self.scale_grads_by_inv_ga else 1.0
    def _world_size(self) -> int:
        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size(group=self.process_group))
        return 1
    def _should_use_transient(self) -> bool:
        if not self.use_transient_fp32_grad:
            return False
        if self.transient_fp32_min_grad_accum is not None:
            return self.grad_accum >= int(self.transient_fp32_min_grad_accum)
        return True
    def register_hooks(self) -> None:
        if self._comm_hook_registered:
            return
        reg_comm_hook = getattr(self.ddp_model, "register_comm_hook", None)
        if callable(reg_comm_hook):
            reg_comm_hook(self, _fp32_transient_bucket_comm_hook)
            self._comm_hook_registered = True
        for p in self._params_by_id.values():
            if hasattr(p, "register_post_accumulate_grad_hook"):
                h = p.register_post_accumulate_grad_hook(self._make_post_accum_hook(p))
                self._hook_handles.append(h)
    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
    def set_sync_microstep(self, is_sync: bool) -> None:
        """Explicitly mark whether the upcoming backward pass synchronizes DDP buckets."""
        self._in_sync_microstep = bool(is_sync)
    def _is_sync_active(self) -> bool:
        if hasattr(self.ddp_model, "require_backward_grad_sync"):
            return bool(self.ddp_model.require_backward_grad_sync)
        return self._in_sync_microstep
    def _make_post_accum_hook(self, param: nn.Parameter) -> Callable[[torch.Tensor], None]:
        pid = id(param)
        def _hook(p: torch.Tensor) -> None:
            if p.grad is None:
                return
            # On the final synchronized DDP microstep, record active status and keep `p.grad`
            # intact for the DDP reducer so truly unused parameters remain skipped (P1-03).
            if self._is_sync_active() and self._comm_hook_registered:
                self._sync_active_ids.add(pid)
                return
            if not self._should_use_transient():
                return
            alpha = self._inv_ga()
            g_f32 = p.grad.detach().to(dtype=torch.float32)
            if alpha != 1.0:
                g_f32 = g_f32 * alpha
            prev = self._fp32_grads.get(pid)
            if prev is None:
                self._fp32_grads[pid] = g_f32.clone()
            else:
                prev.add_(g_f32)
            self._touched_ids.add(pid)
            p.grad = None
        return _hook
    def _exact_bucket_offsets(self, buf: torch.Tensor, params: list[torch.Tensor], grads: list[torch.Tensor], total: int) -> list[tuple[torch.Tensor, int, int]] | None:
        buf_ptr, buf_off, entries = buf.untyped_storage().data_ptr(), int(buf.storage_offset()), []
        for p, g in zip(params, grads, strict=True):
            if g is None or g.untyped_storage().data_ptr() != buf_ptr or not g.is_contiguous():
                return None
            start, end = int(g.storage_offset()) - buf_off, int(g.storage_offset()) - buf_off + int(p.numel())
            if start < 0 or end > total:
                return None
            entries.append((p, start, end))
        return entries
    def _compute_param_offsets(self, bucket: dist.GradBucket) -> list[tuple[torch.Tensor, int, int]]:
        """Resolve exact parameter slices inside `bucket.buffer()` via `bucket.gradients()`."""
        buf, params = bucket.buffer(), list(bucket.parameters())
        total, grads = int(buf.numel()), list(bucket.gradients()) if hasattr(bucket, "gradients") else []
        if grads and len(grads) == len(params):
            if (exact := self._exact_bucket_offsets(buf, params, grads, total)) is not None:
                return exact
        out, offset = [], 0
        for p in params:
            if offset + int(p.numel()) > total:
                break
            out.append((p, offset, offset + int(p.numel())))
            offset += int(p.numel())
        return out
    def _store_bucket_slices(self, reduced_t: torch.Tensor, slices: list[tuple[torch.Tensor, int, int]], active_mask: list[bool]) -> None:
        for (p, start, end), is_act in zip(slices, active_mask, strict=True):
            if is_act:
                self._fp32_grads[id(p)] = reduced_t[start:end].reshape(p.shape).clone()
                self._touched_ids.add(id(p))
    def _resolve_bucket_active_mask(self, fp32_buf: torch.Tensor, slices: list[tuple[torch.Tensor, int, int]], world_size: int) -> list[bool]:
        local_active: list[int] = []
        for p, start, end in slices:
            self._synced_param_ids.add(id(p))
            if (prior := self._fp32_grads.get(id(p))) is not None:
                fp32_buf[start:end].add_(prior.reshape(-1).to(device=fp32_buf.device))
            local_active.append(1 if (id(p) in self._touched_ids or id(p) in self._sync_active_ids) else 0)
        if world_size <= 1:
            return [bool(v) for v in local_active]
        fp32_buf.div_(float(world_size))
        if not local_active:
            return []
        flags = torch.tensor(local_active, dtype=torch.int32, device=fp32_buf.device)
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self.process_group, async_op=False)
        return [bool(v) for v in flags.tolist()]
    def _handle_bucket(self, bucket: dist.GradBucket) -> torch.futures.Future:
        self._bucket_count += 1
        raw_buf, world_size = bucket.buffer(), self._world_size()
        fp32_buf = raw_buf.detach().to(dtype=torch.float32)
        if self._inv_ga() != 1.0:
            fp32_buf.mul_(self._inv_ga())
        slices = self._compute_param_offsets(bucket)
        active_mask = self._resolve_bucket_active_mask(fp32_buf, slices, world_size)
        launch_st = get_device_module(fp32_buf.device).current_stream(fp32_buf.device) if is_accelerator_tensor(fp32_buf) else None
        def _finish(reduced_t: torch.Tensor, *, record_ev: bool = False) -> torch.Tensor:
            if record_ev and is_accelerator_tensor(reduced_t) and launch_st is not None:
                with get_device_module(reduced_t.device).stream(launch_st):
                    self._store_bucket_slices(reduced_t, slices, active_mask)
                    ev = create_device_event(reduced_t.device)
                    ev.record(launch_st)
                    self._pending_events.append((reduced_t.device, ev))
            else:
                self._store_bucket_slices(reduced_t, slices, active_mask)
            return raw_buf
        if _is_compiling() and world_size > 1 and hasattr(dist, "_functional_collectives"):
            pg = self.process_group if self.process_group is not None else dist.group.WORLD
            assert pg is not None
            fut: torch.futures.Future = torch.futures.Future()
            fut.set_result(_finish(dist._functional_collectives.all_reduce(fp32_buf, "sum", pg)))
            return fut
        if world_size > 1 and self.async_comm:
            work = dist.all_reduce(fp32_buf, group=self.process_group, async_op=True)
            assert work is not None
            return work.get_future().then(lambda f: _finish(f.value()[0] if isinstance(f.value(), (list, tuple)) else f.value(), record_ev=True))
        if world_size > 1:
            dist.all_reduce(fp32_buf, group=self.process_group, async_op=False)
        fut_sync: torch.futures.Future = torch.futures.Future()
        fut_sync.set_result(_finish(fp32_buf))
        return fut_sync
    def sync_into_params(self) -> int:
        """Install accumulated FP32 gradients without violating BF16 `p.grad` dtype checks."""
        overrides = (
            getattr(self.optimizer, "_transient_grad_overrides", None)
            if self.optimizer is not None
            else None
        )
        count = 0
        for pid in sorted(self._touched_ids):
            p = self._params_by_id.get(pid)
            g = self._fp32_grads.get(pid)
            if p is not None and g is not None:
                if p.dtype == g.dtype:
                    p.grad = g
                elif isinstance(overrides, dict):
                    overrides[pid] = g
                else:
                    p.grad = g.to(dtype=p.dtype)
                count += 1
        return count
    def clip_touched_grads(self, max_norm: float | None = None) -> torch.Tensor | None:
        """Clip gradients strictly over parameters touched during this step (frozen-safe)."""
        norm_cap = self.max_grad_norm if max_norm is None else max_norm
        if norm_cap is None:
            return None
        touched_grads = [
            self._fp32_grads[pid] for pid in self._touched_ids if pid in self._fp32_grads
        ]
        if not touched_grads:
            return None
        device = touched_grads[0].device
        sq_sums = torch.stack([(g.float() * g.float()).sum() for g in touched_grads])
        total_norm = torch.sqrt(sq_sums.sum())
        coef = torch.clamp(float(norm_cap) / (total_norm + 1e-6), max=1.0)
        for g in touched_grads:
            g.mul_(coef.to(device=g.device, dtype=g.dtype))
        return total_norm.to(device=device)
    def release_transient_grads(self, *, clear_native_grads: bool = True) -> None:
        """Drop transient FP32 gradient buffers and optionally clear `p.grad`."""
        self._fp32_grads.clear()
        self._touched_ids.clear()
        self._sync_active_ids.clear()
        self._synced_param_ids.clear()
        self._pending_events.clear()
        overrides = (
            getattr(self.optimizer, "_transient_grad_overrides", None)
            if self.optimizer is not None
            else None
        )
        if isinstance(overrides, dict):
            overrides.clear()
        if clear_native_grads:
            for p in self._params_by_id.values():
                p.grad = None
    def _wait_pending_events(self) -> None:
        for item in self._pending_events:
            if isinstance(item, tuple) and len(item) == 2 and item[0].type in ("cuda", "xpu"):
                get_device_module(item[0]).current_stream(item[0]).wait_event(item[1])
            elif not isinstance(item, tuple) and torch.cuda.is_available():
                torch.cuda.current_stream().wait_event(item)
        self._pending_events.clear()
    def step_and_release(self, optimizer: torch.optim.Optimizer | None = None, *, max_grad_norm: float | None = None, set_to_none: bool = True) -> dict[str, Any]:
        """Wait for async bucket events, verify sync coverage, apply FP32 grads, and step."""
        opt = self.optimizer if optimizer is None else optimizer
        if opt is None:
            raise ValueError("No optimizer provided to step_and_release()")
        if self._pending_events:
            self._wait_pending_events()
        if self._world_size() > 1 and self._comm_hook_registered:
            missing = self._touched_ids - self._synced_param_ids
            if missing:
                self.release_transient_grads(clear_native_grads=set_to_none)
                raise RuntimeError(
                    f"DDP rank-sync violation: {len(missing)} parameter(s) accumulated local "
                    "no_sync() gradients without traversing a synchronized DDP bucket."
                )
        touched_count = len(self._touched_ids)
        total_norm: torch.Tensor | None = None
        try:
            self.sync_into_params()
            total_norm = self.clip_touched_grads(max_norm=max_grad_norm)
            opt.step()
        finally:
            self.release_transient_grads(clear_native_grads=set_to_none)
            if not set_to_none:
                for p in self._params_by_id.values():
                    if p.grad is not None:
                        p.grad.zero_()
        return {
            "touched_params": touched_count,
            "buckets_seen": self._bucket_count,
            "grad_norm": float(total_norm.item()) if total_norm is not None else None,
        }
    @property
    def active_transient_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._fp32_grads.values())
    @property
    def touched_count(self) -> int:
        return len(self._touched_ids)
_ROUTER_TOKENS: tuple[str, ...] = ("router", "mlp.gate", "shared_expert_gate")
def deduplicated_mesh_axes(placements: Iterable[Any]) -> list[int]:
    """Return mesh axis indices carrying `Shard(...)` placements (never `Replicate()`)."""
    axes: list[int] = []
    for axis, pl in enumerate(placements):
        if type(pl).__name__ == "Shard":
            axes.append(axis)
    return axes
def _get_group_safe(mesh: Any, axis: int | None = None) -> Any:
    if mesh is None:
        return None
    if hasattr(mesh, "get_group"):
        try:
            return mesh.get_group(axis) if axis is not None else mesh.get_group()
        except Exception:
            return None
    return mesh if axis is None else None
def _reduce_scalar_over_group(
    val: torch.Tensor,
    group: Any,
    norm_type: float,
) -> torch.Tensor:
    if group is None or not (dist.is_available() and dist.is_initialized()):
        return val
    try:
        ws = dist.get_world_size(group)
    except Exception:
        return val
    if ws <= 1:
        return val
    out = val.clone()
    op = dist.ReduceOp.MAX if math.isinf(norm_type) else dist.ReduceOp.SUM
    dist.all_reduce(out, op=op, group=group)
    return out
def _compute_bucket_dedup_norm(
    bucket_grads: list[torch.Tensor],
    mesh: Any,
    placements: tuple[Any, ...],
    *,
    norm_type: float,
    foreach: bool,
    error_if_nonfinite: bool,
) -> torch.Tensor:
    """Compute a single `(mesh, placements)` bucket's deduplicated global norm."""
    del error_if_nonfinite  # RT030-06: defer non-finite raise until after global all_reduce.
    has_partial = any("Partial" in type(pl).__name__ for pl in placements)
    if has_partial:
        n_m = torch.nn.utils.get_total_norm(
            bucket_grads,
            norm_type=norm_type,
            error_if_nonfinite=False,
            foreach=foreach,
        )
        if is_dtensor(n_m):
            n_m = n_m.full_tensor()  # type: ignore[attr-defined]
        return n_m.detach().to(dtype=torch.float64)
    local_grads = [unwrap_local(g) for g in bucket_grads]
    n_loc = torch.nn.utils.get_total_norm(
        local_grads,
        norm_type=norm_type,
        error_if_nonfinite=False,
        foreach=foreach,
    ).detach()
    shard_axes = deduplicated_mesh_axes(placements)
    if not shard_axes or mesh is None:
        return n_loc.to(dtype=torch.float64)
    if math.isinf(norm_type):
        acc = n_loc.to(dtype=torch.float64)
        for ax in shard_axes:
            acc = _reduce_scalar_over_group(acc, _get_group_safe(mesh, ax), norm_type)
        return acc
    if norm_type == 0.0:
        acc = n_loc.to(dtype=torch.float64)
        for ax in shard_axes:
            acc = _reduce_scalar_over_group(acc, _get_group_safe(mesh, ax), norm_type)
        return acc
    acc = n_loc.to(dtype=torch.float64).pow(norm_type)
    for ax in shard_axes:
        acc = _reduce_scalar_over_group(acc, _get_group_safe(mesh, ax), norm_type)
    return acc.pow(1.0 / norm_type)
def _combine_norms(norms: list[torch.Tensor], norm_type: float) -> torch.Tensor:
    if not norms:
        return torch.tensor(0.0, dtype=torch.float64)
    target_dev = norms[0].device
    stacked = torch.stack([n.to(device=target_dev, dtype=torch.float64) for n in norms])
    if math.isinf(norm_type):
        return stacked.max()
    if norm_type == 0.0:
        return stacked.sum()
    return torch.linalg.vector_norm(stacked, ord=norm_type)
def _group_grads_by_mesh(grads: list[torch.Tensor]) -> dict[tuple[int, tuple[str, ...]], tuple[Any, tuple[Any, ...], list[torch.Tensor]]]:
    buckets: dict[tuple[int, tuple[str, ...]], tuple[Any, tuple[Any, ...], list[torch.Tensor]]] = {}
    for g in grads:
        mesh = getattr(g, "device_mesh", None) if is_dtensor(g) else None
        pls = tuple(getattr(g, "placements", ())) if is_dtensor(g) else ()
        bkey = (id(mesh) if mesh is not None else 0, tuple(repr(pl) for pl in pls))
        buckets.setdefault(bkey, (mesh, pls, []))[2].append(g)
    return buckets
def _reduce_pp_norm(total_f64: torch.Tensor, pp_mesh: Any | None, nt: float) -> torch.Tensor:
    if pp_mesh is None:
        return total_f64
    pp_grp = _get_group_safe(pp_mesh, None)
    if math.isinf(nt) or nt == 0.0:
        return _reduce_scalar_over_group(total_f64, pp_grp, nt)
    return _reduce_scalar_over_group(total_f64.pow(nt), pp_grp, nt).pow(1.0 / nt)
def _apply_clip_scale_local(grads: list[torch.Tensor], clip_coef: torch.Tensor, eff_foreach: bool) -> None:
    by_dd: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for g in grads:
        gl = unwrap_local(g)
        by_dd.setdefault((gl.device, gl.dtype), []).append(gl)
    for (dev, dt), g_list in by_dd.items():
        scale_t = clip_coef.to(device=dev, dtype=dt)
        if eff_foreach and len(g_list) > 1 and hasattr(torch, "_foreach_mul_"):
            try:
                torch._foreach_mul_(g_list, scale_t)
                continue
            except RuntimeError:
                pass
        for gl in g_list:
            gl.mul_(scale_t)
def clip_grad_norm_4d_mesh(parameters: torch.Tensor | Iterable[torch.Tensor], max_norm: float, *, norm_type: float = 2.0, pp_mesh: Any | None = None, foreach: bool | None = True, error_if_nonfinite: bool = False) -> torch.Tensor:
    """Clip gradients across `HSDP + TP + EP + PP` meshes without double-counting replicas."""
    params = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    grads, nt, eff_fe = [p.grad for p in params if p.grad is not None], float(norm_type), True if foreach is None else bool(foreach)
    if not grads:
        return _reduce_pp_norm(torch.tensor(0.0, dtype=torch.float64), pp_mesh, nt).to(dtype=torch.float32)
    norms = [_compute_bucket_dedup_norm(bg, mesh, pls, norm_type=nt, foreach=eff_fe, error_if_nonfinite=error_if_nonfinite) for mesh, pls, bg in _group_grads_by_mesh(grads).values()]
    total_norm = _reduce_pp_norm(_combine_norms(norms, nt), pp_mesh, nt).to(dtype=torch.float32)
    if error_if_nonfinite and not bool(torch.isfinite(total_norm).item()):
        raise RuntimeError(f"The total norm of order {nt} for gradients from `parameters` is non-finite, so it cannot be clipped.")
    _apply_clip_scale_local(grads, torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0), eff_fe)
    return total_norm
def _should_preserve_fp32_param(
    name: str,
    param: torch.Tensor | None,
    explicit_names: frozenset[str],
) -> bool:
    if name in explicit_names:
        return True
    if _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):
        return True
    if _name_matches_patterns(name, _ROUTER_TOKENS):
        return True
    if _name_matches_patterns(name, _SSM_FP32_TOKENS):
        return True
    if param is not None and _is_conv_param_name(name, param):
        return True
    if param is None and _name_matches_patterns(
        name, ("conv", "conv1d", "short_conv", "dconv", "causal_conv")
    ):
        return True
    if _is_norm_param_name(name) and (param is None or unwrap_local(param).ndim <= 1):
        return True
    return False
def build_zipsr_mp_policy_kwargs(
    preserve_dtype_params: nn.Module | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build ZipSR `MixedPrecisionPolicy` kwargs (`bf16` compute/params, `fp32` reduce-sc..."""
    explicit_names: set[str] = set()
    if isinstance(preserve_dtype_params, nn.Module):
        for name, p in preserve_dtype_params.named_parameters(remove_duplicate=False):
            if _should_preserve_fp32_param(name, p, frozenset()):
                explicit_names.add(name)
    elif preserve_dtype_params is not None:
        explicit_names.update(str(n) for n in preserve_dtype_params)
    frozen_names = frozenset(explicit_names)
    def _override_fn(name: str, param: torch.Tensor | None = None) -> torch.dtype | None:
        if _should_preserve_fp32_param(str(name), param, frozen_names):
            return torch.float32
        return None
    return {
        "param_dtype": torch.bfloat16,
        "reduce_dtype": torch.float32,
        "output_dtype": None,
        "cast_forward_inputs": True,
        "preserve_dtype_params": frozen_names,
        "param_dtype_override_fn": _override_fn,
    }
def make_zipsr_fsdp2_mp_policy(
    preserve_dtype_params: nn.Module | Iterable[str] | None = None,
) -> tuple[Any, Callable[..., torch.dtype | None]]:
    """Construct a PyTorch FSDP2 `MixedPrecisionPolicy` lazily with ZipSR's override callback."""
    from torch.distributed.fsdp import MixedPrecisionPolicy  # lazy import
    kw = build_zipsr_mp_policy_kwargs(preserve_dtype_params)
    override_fn = kw["param_dtype_override_fn"]
    sig_params = set(inspect.signature(MixedPrecisionPolicy).parameters.keys())
    policy_kw = {k: v for k, v in kw.items() if k in sig_params}
    return MixedPrecisionPolicy(**policy_kw), override_fn
__all__ = [
    "build_zipsr_mp_policy_kwargs",
    "clip_grad_norm_4d_mesh",
    "deduplicated_mesh_axes",
    "make_zipsr_fsdp2_mp_policy",
]
