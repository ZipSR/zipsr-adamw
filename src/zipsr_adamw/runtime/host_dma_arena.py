# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unified host-RAM budget, 4KB-aligned pinned slab arena, and async DMA engine (`R2`)."""
from __future__ import annotations
import math
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any
import torch
from ..core.primitives import get_device_module, pin_memory_supported
SLAB_ALIGNMENT_BYTES: int = 4096
_DEFAULT_MEM_LIMIT_FRACTION: float = 0.80
_DTYPE_ITEMSIZE: dict[torch.dtype, int] = {
    torch.uint8: 1,
    torch.int8: 1,
    torch.bool: 1,
    torch.int16: 2,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.float32: 4,
    torch.int64: 8,
    torch.float64: 8,
}
from .host_dma import (
    HostMemoryBudget,
    LeaseToken,
    align_up,
    create_device_event,
    create_device_stream,
    dtype_size,
    safe_pin_memory,
)

class SlabSlot:
    """Single aligned contiguous `uint8` staging slab supporting bump-allocated typed views."""
    def __init__(
        self,
        cap_bytes: int = 0,
        device: torch.device | None = None,
        *,
        slot_id: int = 0,
        align_bytes: int = SLAB_ALIGNMENT_BYTES,
        pin_memory: bool = False,
        pin_target_device: torch.device | None = None,
        budget: HostMemoryBudget | None = None,
        owner: str = "arena",
    ) -> None:
        self.slot_id = int(slot_id)
        self.align_bytes = max(1, int(align_bytes))
        self.device: torch.device = torch.device("cpu") if device is None else torch.device(device)
        self._budget = budget
        self._owner = str(owner)
        self._token: LeaseToken | None = None
        self.raw: torch.Tensor | None = None
        self.buf: torch.Tensor | None = None
        self.cap_bytes: int = 0
        self.cursor: int = 0
        self.event: Any = None
        self.events: list[Any] = []
        self.future: Future[Any] | None = None
        self.pending_callbacks: list[Callable[[], None]] = []
        if cap_bytes > 0:
            self.ensure_capacity(
                cap_bytes,
                device=pin_target_device or self.device,
                use_pin=pin_memory,
            )
    @property
    def aligned(self) -> torch.Tensor | None:
        return self.buf
    @property
    def capacity(self) -> int:
        return self.cap_bytes
    @property
    def alloc_bytes(self) -> int:
        return int(self.raw.numel()) if self.raw is not None else 0
    @property
    def is_pinned(self) -> bool:
        return self.device.type == "cpu" and self.raw is not None and bool(self.raw.is_pinned())
    @property
    def pinned(self) -> bool:
        return self.is_pinned
    def ensure_capacity(self, needed: int, *, device: torch.device, use_pin: bool) -> None:
        req = align_up(max(int(needed), self.align_bytes), self.align_bytes)
        if self.buf is not None and self.cap_bytes >= req:
            return
        self.wait_and_drain()
        if self._budget is not None and self._token is not None:
            self._budget.release(self._token)
            self._token = None
        alloc_bytes = req + self.align_bytes
        want_pin = bool(self.device.type == "cpu" and use_pin and pin_memory_supported(device))
        tok = (
            self._budget.try_reserve(self._owner, alloc_bytes, pinned=want_pin)
            if (self._budget is not None and self.device.type == "cpu")
            else None
        )
        try:
            raw = torch.empty(alloc_bytes, dtype=torch.uint8, device=self.device)
            if want_pin:
                raw = safe_pin_memory(raw, device=device, enabled=True)
        except Exception:
            if self._budget is not None:
                self._budget.release(tok)
            raise
        off = (self.align_bytes - (int(raw.data_ptr()) % self.align_bytes)) % self.align_bytes
        self.raw = raw
        self.buf = raw[off : off + req]
        self.cap_bytes = req
        self._token = tok
    def reset(self) -> None:
        self.cursor = 0
    reset_cursor = reset
    def wait_and_drain(self) -> None:
        evs = list(self.events)
        if self.event is not None and self.event not in evs:
            evs.append(self.event)
        self.event = None
        self.events.clear()
        for ev in evs:
            try:
                ev.synchronize()
            except Exception:
                pass
        if self.pending_callbacks:
            cbs = self.pending_callbacks
            self.pending_callbacks = []
            for cb in cbs:
                cb()
    def view(
        self,
        dtype: torch.dtype,
        shape: tuple[int, ...] | torch.Size,
        *,
        align: int = 256,
    ) -> torch.Tensor:
        if self.buf is None:
            raise RuntimeError(f"SlabSlot {self.slot_id} has no backing buffer.")
        sh = tuple(int(s) for s in shape)
        numel = math.prod(sh) if sh else 1
        elem_sz = dtype_size(dtype)
        eff_align = max(int(align), elem_sz)
        off = align_up(self.cursor, eff_align) if self.cursor > 0 else 0
        nbytes = numel * elem_sz
        if off + nbytes > self.cap_bytes:
            raise BufferError(
                f"Aligned slab overflow: need {off + nbytes} B exceeds cap_bytes={self.cap_bytes}"
            )
        self.cursor = off + nbytes
        if nbytes == 0:
            return torch.empty(sh, dtype=dtype, device=self.device)
        return self.buf[off : off + nbytes].view(dtype).reshape(sh)
    def alloc_view(self, dtype: torch.dtype, shape: tuple[int, ...] | torch.Size) -> torch.Tensor:
        return self.view(dtype, shape, align=16)
    def used_slice(self) -> torch.Tensor:
        if self.buf is None:
            return torch.empty(0, dtype=torch.uint8, device=self.device)
        return self.buf[: self.cursor]
    def release(self) -> None:
        self.wait_and_drain()
        self.future = None
        self.raw = None
        self.buf = None
        self.cap_bytes = 0
        self.cursor = 0
        if self._budget is not None and self._token is not None:
            self._budget.release(self._token)
            self._token = None
@dataclass
class SlabLease:
    """Lease returned by `PinnedSlabArena.acquire(...)`."""
    slot_idx: int
    host_slot: SlabSlot
    device_slot: SlabSlot | None = None
    _released: bool = False
    @property
    def tensor(self) -> torch.Tensor:
        if self.host_slot.buf is None:
            raise RuntimeError("SlabLease buffer has been released.")
        return self.host_slot.buf
class PinnedSlabArena:
    """Unified 4KB-aligned ring/bucketed pinned-memory slab arena backed by `HostMemoryBudget`."""
    def __init__(
        self,
        *,
        slab_bytes: int = 0,
        num_slabs: int | None = None,
        prefetch_depth: int = 2,
        align_bytes: int = SLAB_ALIGNMENT_BYTES,
        device: torch.device | str = "cpu",
        budget: HostMemoryBudget | None = None,
        owner: str = "arena",
        use_pinned_mem: bool = True,
    ) -> None:
        self.n_slots: int = max(2, int(prefetch_depth if num_slabs is None else num_slabs))
        self.align_bytes: int = max(1, int(align_bytes))
        self.slab_bytes: int = max(0, int(slab_bytes))
        self.default_device: torch.device = torch.device(device)
        self.budget: HostMemoryBudget | None = budget
        self.owner: str = str(owner)
        self.use_pinned_mem: bool = bool(use_pinned_mem)
        self._lock = threading.Lock()
        self._rings: dict[tuple[str, int], list[tuple[SlabSlot, SlabSlot | None]]] = {}
        self._next_idx: dict[tuple[str, int], int] = {}
        self._in_use: dict[tuple[str, int], set[int]] = {}
        self._closed = False
        if self.slab_bytes > 0:
            self._ensure_ring(
                self.default_device,
                self.slab_bytes,
                need_device=False,
                use_pin_memory=self.use_pinned_mem,
            )
    @staticmethod
    def _dev_key(device: torch.device) -> tuple[str, int]:
        if device.type == "cpu":
            return ("cpu", -1)
        if device.index is not None:
            return (device.type, int(device.index))
        return (device.type, int(get_device_module(device).current_device()))
    @staticmethod
    def estimate_packed_bytes(
        specs: Iterable[tuple[torch.dtype, tuple[int, ...] | torch.Size]],
        *,
        align: int = 256,
    ) -> int:
        total = 0
        for dtype, shape in specs:
            sh = tuple(int(s) for s in shape)
            numel = math.prod(sh) if sh else 1
            elem_sz = dtype_size(dtype)
            total = align_up(total, max(int(align), elem_sz)) + numel * elem_sz
        return align_up(total, SLAB_ALIGNMENT_BYTES)
    def _ensure_ring(
        self,
        device: torch.device,
        min_bytes: int,
        *,
        need_device: bool,
        use_pin_memory: bool,
        pinned_slots: set[int] | None = None,
    ) -> tuple[tuple[str, int], list[tuple[SlabSlot, SlabSlot | None]]]:
        key = self._dev_key(device)
        req = align_up(max(int(min_bytes), self.align_bytes), self.align_bytes)
        pin_target = device if device.type != "cpu" else None
        ring = self._rings.get(key)
        if ring is None:
            ring = [
                (
                    SlabSlot(
                        req,
                        torch.device("cpu"),
                        slot_id=i,
                        align_bytes=self.align_bytes,
                        pin_memory=use_pin_memory,
                        pin_target_device=pin_target,
                        budget=self.budget,
                        owner=self.owner,
                    ),
                    SlabSlot(req, device, slot_id=i, align_bytes=self.align_bytes)
                    if (need_device and device.type != "cpu")
                    else None,
                )
                for i in range(self.n_slots)
            ]
            self._rings[key] = ring
            self._next_idx[key] = 0
            self._in_use[key] = set()
            return key, ring
        protected = (pinned_slots or set()) | self._in_use.get(key, set())
        for idx, (h_slot, d_slot) in enumerate(ring):
            if idx in protected:
                continue
            need_h = h_slot.cap_bytes < req
            need_d = (
                need_device and device.type != "cpu" and (d_slot is None or d_slot.cap_bytes < req)
            )
            if need_h or need_d:
                new_cap = max(req, h_slot.cap_bytes, d_slot.cap_bytes if d_slot is not None else 0)
                if need_h:
                    h_slot.ensure_capacity(new_cap, device=device, use_pin=use_pin_memory)
                if need_d:
                    d_slot = SlabSlot(new_cap, device, slot_id=idx, align_bytes=self.align_bytes)
                ring[idx] = (h_slot, d_slot)
        return key, ring
    def acquire_slot(
        self,
        device: torch.device,
        min_bytes: int,
        *,
        slot_idx: int | None = None,
        need_device: bool = True,
        use_pin_memory: bool = True,
        pinned_slots: set[int] | None = None,
    ) -> tuple[int, SlabSlot, SlabSlot | None]:
        with self._lock:
            if self._closed:
                raise RuntimeError("PinnedSlabArena is closed.")
            protected = (pinned_slots or set()) | self._in_use.get(self._dev_key(device), set())
            key, ring = self._ensure_ring(
                device,
                min_bytes,
                need_device=need_device,
                use_pin_memory=use_pin_memory,
                pinned_slots=protected,
            )
            n_ring = len(ring)
            chosen: int | None = None
            start = (self._next_idx[key] if slot_idx is None else int(slot_idx)) % n_ring
            for off in range(n_ring):
                cand = (start + off) % n_ring
                if cand not in protected:
                    chosen = cand
                    self._next_idx[key] = (cand + 1) % n_ring
                    break
            if chosen is None:
                req = align_up(max(int(min_bytes), self.align_bytes), self.align_bytes)
                pin_target = device if device.type != "cpu" else None
                h_new = SlabSlot(
                    req,
                    torch.device("cpu"),
                    slot_id=n_ring,
                    align_bytes=self.align_bytes,
                    pin_memory=use_pin_memory,
                    pin_target_device=pin_target,
                    budget=self.budget,
                    owner=self.owner,
                )
                d_new = (
                    SlabSlot(req, device, slot_id=n_ring, align_bytes=self.align_bytes)
                    if (need_device and device.type != "cpu")
                    else None
                )
                chosen = n_ring
                ring.append((h_new, d_new))
                self._next_idx[key] = (chosen + 1) % len(ring)
            h_slot, d_slot = ring[chosen]
            h_slot.wait_and_drain()
            if d_slot is not None:
                d_slot.wait_and_drain()
            h_slot.reset()
            if d_slot is not None:
                d_slot.reset()
            return chosen, h_slot, d_slot
    def acquire(self, min_bytes: int, *, stream: Any | None = None) -> SlabLease:
        del stream
        idx, h_slot, d_slot = self.acquire_slot(
            self.default_device,
            min_bytes,
            need_device=False,
            use_pin_memory=self.use_pinned_mem,
        )
        key = self._dev_key(self.default_device)
        with self._lock:
            self._in_use.setdefault(key, set()).add(idx)
        return SlabLease(slot_idx=idx, host_slot=h_slot, device_slot=d_slot)
    def release(self, lease: SlabLease | None, *, ready_event: Any | None = None) -> None:
        if lease is None or lease._released:
            return
        lease._released = True
        if ready_event is not None:
            lease.host_slot.events.append(ready_event)
        key = self._dev_key(self.default_device)
        with self._lock:
            used = self._in_use.get(key)
            if used is not None:
                used.discard(lease.slot_idx)
    def get_slot(self, device: torch.device, idx: int) -> tuple[SlabSlot, SlabSlot | None]:
        return self._rings[self._dev_key(device)][int(idx)]
    def host_bytes(self) -> int:
        return sum(h.alloc_bytes for ring in self._rings.values() for h, _d in ring)
    def pinned_host_bytes(self) -> int:
        return sum(h.alloc_bytes for ring in self._rings.values() for h, _d in ring if h.is_pinned)
    def device_bytes(self) -> int:
        return sum(
            d.alloc_bytes for ring in self._rings.values() for _h, d in ring if d is not None
        )
    def wait_all(self) -> None:
        for ring in self._rings.values():
            for h_slot, d_slot in ring:
                if h_slot.future is not None:
                    h_slot.future.result()
                    h_slot.future = None
                h_slot.wait_and_drain()
                if d_slot is not None:
                    d_slot.wait_and_drain()
    def flush_async(self) -> None:
        """Wait for all pending async slab futures and device events without dropping slabs."""
        self.wait_all()
    def clear(self) -> None:
        """Drain and release all cached slabs while keeping the arena open for reuse."""
        with self._lock:
            rings = list(self._rings.values())
            self._rings.clear()
            self._next_idx.clear()
            self._in_use.clear()
        for ring in rings:
            for h_slot, d_slot in ring:
                if h_slot.future is not None:
                    h_slot.future.result()
                    h_slot.future = None
                h_slot.release()
                if d_slot is not None:
                    d_slot.release()
    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            rings = list(self._rings.values())
            self._rings.clear()
            self._next_idx.clear()
            self._in_use.clear()
        for ring in rings:
            for h_slot, d_slot in ring:
                if h_slot.future is not None:
                    h_slot.future.result()
                    h_slot.future = None
                h_slot.release()
                if d_slot is not None:
                    d_slot.release()
@dataclass
class DMAHandle:
    event: Any | None = None
    lease: SlabLease | None = None
    def synchronize(self) -> None:
        if self.event is not None:
            self.event.synchronize()
class AsyncDMAEngine:
    """Per-device H2D/D2H async transfer engine enforcing `Event` + `record_stream` contracts."""
    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        arena: PinnedSlabArena | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.arena = arena
        self._h2d_stream: Any = None
        self._d2h_stream: Any = None
        self._closed = False
    @property
    def is_accelerator(self) -> bool:
        return self.device.type in ("cuda", "xpu")
    def _ensure_streams(self) -> tuple[Any, Any]:
        if self._h2d_stream is None:
            self._h2d_stream = create_device_stream(self.device)
        if self._d2h_stream is None:
            self._d2h_stream = create_device_stream(self.device)
        return self._h2d_stream, self._d2h_stream
    def d2h_async(
        self,
        src_gpu: torch.Tensor,
        dst_host: torch.Tensor,
        *,
        compute_stream: Any | None = None,
        lease: SlabLease | None = None,
    ) -> DMAHandle:
        if not self.is_accelerator or src_gpu.device.type == "cpu":
            dst_host.copy_(src_gpu)
            return DMAHandle(event=None, lease=lease)
        mod = get_device_module(self.device)
        _h2d, d2h = self._ensure_streams()
        cmp_st = mod.current_stream(self.device) if compute_stream is None else compute_stream
        ev_ready = create_device_event(self.device)
        ev_done = create_device_event(self.device)
        ev_ready.record(cmp_st)
        src_gpu.record_stream(d2h)
        with mod.stream(d2h):
            d2h.wait_event(ev_ready)
            dst_host.copy_(src_gpu, non_blocking=bool(dst_host.is_pinned()))
            ev_done.record(d2h)
        return DMAHandle(event=ev_done, lease=lease)
    def h2d_async(
        self,
        src_host: torch.Tensor,
        dst_gpu: torch.Tensor,
        *,
        compute_stream: Any | None = None,
        lease: SlabLease | None = None,
    ) -> DMAHandle:
        if not self.is_accelerator or dst_gpu.device.type == "cpu":
            dst_gpu.copy_(src_host)
            return DMAHandle(event=None, lease=lease)
        mod = get_device_module(self.device)
        h2d, _d2h = self._ensure_streams()
        cmp_st = mod.current_stream(self.device) if compute_stream is None else compute_stream
        ev_alloc = create_device_event(self.device)
        ev_done = create_device_event(self.device)
        ev_alloc.record(cmp_st)
        dst_gpu.record_stream(h2d)
        with mod.stream(h2d):
            h2d.wait_event(ev_alloc)
            dst_gpu.copy_(src_host, non_blocking=bool(src_host.is_pinned()))
            ev_done.record(h2d)
        cmp_st.wait_event(ev_done)
        return DMAHandle(event=ev_done, lease=lease)
    def synchronize(self) -> None:
        if not self.is_accelerator:
            return
        if self._h2d_stream is not None:
            self._h2d_stream.synchronize()
        if self._d2h_stream is not None:
            self._d2h_stream.synchronize()
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.synchronize()
        self._h2d_stream = None
        self._d2h_stream = None
