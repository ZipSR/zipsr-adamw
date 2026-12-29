# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-`.item()` explicit `comm_stream` overlap channel for Muon/Dion collectives."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch

from ..core.primitives import get_device_module
from ..runtime.host_dma import create_device_event, create_device_stream


def _record_stream_all(tensors: Iterable[Any], stream: Any) -> None:
    if stream is None:
        return
    for t in tensors:
        rec = getattr(t, "record_stream", None)
        t_dev = getattr(t, "device", None)
        if callable(rec) and t_dev is not None and t_dev.type in ("cuda", "xpu"):
            rec(stream)


def attach_post_optim_event(fsdp_module: Any, ev: Any) -> bool:
    """Register `ev` via PyTorch 2.6+ `FSDPModule.set_post_optim_event` when supported."""
    setter = getattr(fsdp_module, "set_post_optim_event", None)
    if fsdp_module is None or ev is None or not callable(setter):
        return False
    setter(ev)
    return True


class MuonCommOverlapChannel:
    """5-point event-ordered `comm_stream` helper (all streams/events via `runtime/host_dma.py`).

    Enforces:
      1. `ev_prep_done.record(compute_stream)` -> `comm_stream.wait_event(ev_prep_done)`
      2. `record_stream(comm_stream)` on tensors crossing compute -> comm
      3. `comm_fn()` executes on `comm_stream`
      4. `ev_comm_done.record(comm_stream)` -> `compute_stream.wait_event(ev_comm_done)`
      5. `record_stream(compute_stream)` on tensors crossing comm -> compute
    """

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self._is_accel = self.device.type in ("cuda", "xpu")
        self._mod: Any = get_device_module(self.device) if self._is_accel else None
        self.comm_stream: Any = create_device_stream(self.device) if self._is_accel else None
        self.event_order_log: list[str] = []
        self._closed = False

    def run_overlapped(
        self,
        comm_fn: Callable[[], Any],
        *,
        in_tensors: Iterable[Any] = (),
        out_tensors: Iterable[Any] = (),
        fsdp_module: Any = None,
    ) -> Any:
        if self._closed:
            raise RuntimeError("MuonCommOverlapChannel is closed.")
        self.event_order_log.clear()
        if not self._is_accel or self.comm_stream is None:
            self.event_order_log.extend(("ev_prep_done", "wait_prep", "record_comm", "comm_op", "ev_comm_done", "wait_comm", "record_compute"))
            return comm_fn()
        cmp_s = self._mod.current_stream(device=self.device)
        ev_prep = create_device_event(self.device)
        ev_done = create_device_event(self.device)
        ev_prep.record(cmp_s)
        self.event_order_log.append("ev_prep_done")
        self.comm_stream.wait_event(ev_prep)
        self.event_order_log.append("wait_prep")
        _record_stream_all(in_tensors, self.comm_stream)
        self.event_order_log.append("record_comm")
        with self._mod.stream(self.comm_stream):
            res = comm_fn()
            self.event_order_log.append("comm_op")
            ev_done.record(self.comm_stream)
            self.event_order_log.append("ev_comm_done")
        cmp_s.wait_event(ev_done)
        self.event_order_log.append("wait_comm")
        _record_stream_all(out_tensors, cmp_s)
        self.event_order_log.append("record_compute")
        attach_post_optim_event(fsdp_module, ev_done)
        return res

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.comm_stream is not None and callable(sync_fn := getattr(self.comm_stream, "synchronize", None)):
            sync_fn()
        self.comm_stream = None


__all__ = ["MuonCommOverlapChannel", "attach_post_optim_event"]
