# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Activation offload buffer lifecycle, sm_75 H2D guard, and paged kwargs helpers."""
from __future__ import annotations

import warnings
from collections import deque
from typing import Any

import torch
import torch.nn as nn

from ..core.primitives import get_device_module
from ..core.runtime_hooks import get_host_weight, get_layer_pager
from ..distributed.layer_pager_hooks import is_materialized_paged_weight
from .host_dma import create_device_event, create_device_stream, safe_pin_memory

_OFFLOAD_SKIP_COUNTS: dict[str, int] = {
    "tensor_subclass": 0,
    "torch_compile": 0,
    "cuda_graph_capture": 0,
}
_OFFLOAD_WARNED_REASONS: set[str] = set()


def get_activation_offload_skip_stats() -> dict[str, int]:
    """Return copy of module-level activation-offload guard skip counters."""
    return dict(_OFFLOAD_SKIP_COUNTS)


def reset_activation_offload_skip_stats(*, reset_warnings: bool = False) -> None:
    """Reset module-level activation-offload guard skip counters (and optionally warnings)."""
    for key in _OFFLOAD_SKIP_COUNTS:
        _OFFLOAD_SKIP_COUNTS[key] = 0
    if reset_warnings:
        _OFFLOAD_WARNED_REASONS.clear()


def _is_torch_compiling() -> bool:
    return bool(
        hasattr(torch, "compiler")
        and hasattr(torch.compiler, "is_compiling")
        and torch.compiler.is_compiling()
    )


def _is_cuda_graph_capturing(tensor: torch.Tensor) -> bool:
    if tensor.device.type != "cuda":
        return False
    cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if not callable(cap_fn):
        return False
    try:
        return bool(cap_fn())
    except Exception:
        return False


def _record_guard_skip(reason: str, detail: str, stats: dict[str, int] | None = None) -> None:
    _OFFLOAD_SKIP_COUNTS[reason] = _OFFLOAD_SKIP_COUNTS.get(reason, 0) + 1
    if stats is not None:
        stats[reason] = stats.get(reason, 0) + 1
    if reason not in _OFFLOAD_WARNED_REASONS:
        _OFFLOAD_WARNED_REASONS.add(reason)
        warnings.warn(
            f"[activation_offload] skipped offload (reason={reason}, detail={detail}).",
            UserWarning,
            stacklevel=4,
        )


class _PendingHostPool:
    """Keep pinned CPU buffers alive until their async H2D copy events finish."""

    def __init__(self) -> None:
        self._pending: deque[tuple[Any, torch.Tensor, Any]] = deque()

    def keep(self, ev: Any, buf: torch.Tensor, stream: Any = None) -> None:
        self._pending.append((ev, buf, stream))

    def reap(self) -> None:
        while self._pending:
            ev, _buf, _stream = self._pending[0]
            try:
                done = bool(ev.query())
            except Exception:
                done = False
            if not done:
                break
            self._pending.popleft()

    def drain(self) -> None:
        while self._pending:
            ev, _buf, _stream = self._pending.popleft()
            try:
                ev.synchronize()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.drain()
        except Exception:
            pass


def _allow_async_h2d(dev: torch.device) -> bool:
    """Use blocking H2D on legacy CUDA (sm < 8.0) where concurrent stream teardown can fault."""
    if dev.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return True
    try:
        return int(torch.cuda.get_device_capability(dev)[0]) >= 8
    except Exception:
        return False


def _should_skip_offload(
    tensor: Any,
    threshold: int,
    param_ptrs: set[int],
    *,
    stats: dict[str, int] | None = None,
    is_compiling: bool | None = None,
    is_capturing: bool | None = None,
) -> bool:
    if (
        not isinstance(tensor, torch.Tensor)
        or isinstance(tensor, nn.Parameter)
        or bool(getattr(tensor, "_is_param", False))
    ):
        return True
    if type(tensor) is not torch.Tensor:
        _record_guard_skip("tensor_subclass", type(tensor).__name__, stats)
        return True
    if _is_torch_compiling() if is_compiling is None else bool(is_compiling):
        _record_guard_skip("torch_compile", "torch.compiler.is_compiling", stats)
        return True
    if _is_cuda_graph_capturing(tensor) if is_capturing is None else bool(is_capturing):
        _record_guard_skip("cuda_graph_capture", str(tensor.device), stats)
        return True
    if (
        is_materialized_paged_weight(tensor)
        or tensor.is_sparse
        or tensor.is_meta
        or not tensor.is_floating_point()
    ):
        return True
    if get_layer_pager(tensor) is not None or get_host_weight(tensor) is not None:
        return True
    if not tensor.is_contiguous() or int(tensor.storage_offset()) != 0:
        return True
    nbytes = int(tensor.numel() * tensor.element_size())
    if int(tensor.numel()) == 0 or nbytes < threshold:
        return True
    try:
        storage = tensor.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return True
    return int(storage.nbytes()) < nbytes or bool(
        param_ptrs and int(storage.data_ptr()) in param_ptrs
    )


def _collect_param_storage_ptrs(model: nn.Module | None) -> set[int]:
    if model is None:
        return set()
    ptrs: set[int] = set()
    for t in model.parameters():
        if t.numel() > 0:
            try:
                ptrs.add(int(t.untyped_storage().data_ptr()))
            except (RuntimeError, NotImplementedError):
                continue
    for b in model.buffers():
        if b.numel() > 0:
            try:
                ptrs.add(int(b.untyped_storage().data_ptr()))
            except (RuntimeError, NotImplementedError):
                continue
    return ptrs


def _get_offload_stream(streams: dict[tuple[str, int], Any], dev: torch.device) -> Any:
    mod = get_device_module(dev)
    key = (dev.type, int(dev.index if dev.index is not None else mod.current_device()))
    if key not in streams:
        streams[key] = create_device_stream(dev)
    return streams[key]


def _pack_activation(
    tensor: torch.Tensor,
    threshold: int,
    want_pin: bool,
    param_ptrs: set[int],
    streams: dict[tuple[str, int], Any],
    *,
    stats: dict[str, int] | None = None,
    is_compiling: bool | None = None,
    is_capturing: bool | None = None,
) -> Any:
    if _should_skip_offload(
        tensor,
        threshold,
        param_ptrs,
        stats=stats,
        is_compiling=is_compiling,
        is_capturing=is_capturing,
    ):
        return tensor
    orig_dev, orig_dt, detached = tensor.device, tensor.dtype, tensor.detach()
    host_buf = torch.empty(tensor.shape, dtype=orig_dt, device="cpu")
    if orig_dev.type not in ("cuda", "xpu"):
        host_buf.copy_(detached)
        return ("__zipsr_offload__", host_buf, orig_dev, orig_dt, None)
    mod, copy_s = get_device_module(orig_dev), _get_offload_stream(streams, orig_dev)
    host_buf = safe_pin_memory(host_buf, device=orig_dev) if want_pin else host_buf
    ev_ready, ev_d2h = create_device_event(orig_dev), create_device_event(orig_dev)
    ev_ready.record(mod.current_stream(device=orig_dev))
    detached.record_stream(copy_s)
    with mod.stream(copy_s):
        copy_s.wait_event(ev_ready)
        host_buf.copy_(detached, non_blocking=bool(host_buf.is_pinned()))
        ev_d2h.record(copy_s)
    return ("__zipsr_offload__", host_buf, orig_dev, orig_dt, ev_d2h)


def _consume_paged_controller_kwargs(pkw: dict[str, Any], step_in_backward: bool) -> bool:
    for ck in ("scale_grads_by_inv_ga", "use_transient_fp32_grad", "transient_fp32_min_grad_accum"):
        pkw.pop(ck, None)
    ga_raw = pkw.pop("grad_accum", None)
    if ga_raw is None:
        return step_in_backward
    ga = int(ga_raw)
    if ga < 1:
        raise ValueError(f"grad_accum must be >= 1, got {ga_raw}")
    if ga > 1 and step_in_backward:
        warnings.warn(
            f"LayerPagedZipSR with grad_accum={ga} disables step_in_backward "
            "so gradients accumulate before optimizer.step().",
            UserWarning,
            stacklevel=3,
        )
        return False
    return step_in_backward


__all__ = [
    "_PendingHostPool",
    "_allow_async_h2d",
    "_collect_param_storage_ptrs",
    "_consume_paged_controller_kwargs",
    "_get_offload_stream",
    "_pack_activation",
    "_should_skip_offload",
    "get_activation_offload_skip_stats",
    "reset_activation_offload_skip_stats",
]
