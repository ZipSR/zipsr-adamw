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


def _should_skip_offload(tensor: Any, threshold: int, param_ptrs: set[int]) -> bool:
    if (
        not isinstance(tensor, torch.Tensor)
        or isinstance(tensor, nn.Parameter)
        or bool(getattr(tensor, "_is_param", False))
    ):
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
            ptrs.add(int(t.untyped_storage().data_ptr()))
    for b in model.buffers():
        if b.numel() > 0:
            ptrs.add(int(b.untyped_storage().data_ptr()))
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
) -> Any:
    if _should_skip_offload(tensor, threshold, param_ptrs):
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
]
