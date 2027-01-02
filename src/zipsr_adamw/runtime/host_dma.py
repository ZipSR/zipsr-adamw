# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unified host-RAM budget, 4KB-aligned pinned slab arena, and async DMA engine (`R2`)."""
from __future__ import annotations
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from ..core.primitives import _set_active_pin_provider, get_device_module, pin_memory_supported
from ..core.primitives import unwrap_local as _unwrap_local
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
def dtype_size(dtype: torch.dtype) -> int:
    sz = _DTYPE_ITEMSIZE.get(dtype)
    return sz if sz is not None else int(torch.empty((), dtype=dtype).element_size())
def align_up(n: int, align: int = SLAB_ALIGNMENT_BYTES) -> int:
    return int(n) if align <= 1 else ((int(n) + align - 1) // align) * align
def is_rocm_build() -> bool:
    return getattr(torch.version, "hip", None) is not None
def read_proc_mem_available_bytes(meminfo_path: str = "/proc/meminfo") -> int | None:
    """Parse `MemAvailable:` (kB) from Linux `/proc/meminfo`, returning bytes or `None`."""
    try:
        text = Path(meminfo_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    for line in text.splitlines():
        if not line.startswith("MemAvailable:"):
            continue
        parts = line.split()
        if len(parts) < 3 or parts[2] != "kB":
            continue
        try:
            return int(parts[1]) * 1024
        except ValueError:
            return None
    return None
def _read_cgroup_remaining_bytes() -> int | None:
    try:
        raw_max = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if not raw_max or raw_max == "max":
            return None
        raw_cur = Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip()
        return max(0, int(raw_max) - int(raw_cur))
    except (OSError, ValueError):
        return None
def create_device_stream(device: torch.device | str, *, device_mod: Any | None = None) -> Any:
    """Create a backend-agnostic accelerator stream (`CUDA`/`ROCm`/`XPU`)."""
    dev = torch.device(device)
    mod = get_device_module(dev) if device_mod is None else device_mod
    return mod.Stream(device=dev)
def create_device_event(
    device: torch.device | str,
    *,
    device_mod: Any | None = None,
    enable_timing: bool = False,
) -> Any:
    """Create a backend-agnostic accelerator event (`CUDA`/`ROCm`/`XPU`)."""
    dev = torch.device(device)
    mod = get_device_module(dev) if device_mod is None else device_mod
    return mod.Event(enable_timing=True) if enable_timing else mod.Event()
@dataclass(frozen=True, slots=True)
class LeaseToken:
    owner: str
    nbytes: int
    pinned: bool
    token_id: int
class HostMemoryBudget:
    """Process-local ledger bounding ZipSR host allocations against `MemAvailable`."""
    def __init__(
        self,
        *,
        hard_limit_bytes: int | None = None,
        reserve_headroom_bytes: int = 0,
        meminfo_path: str = "/proc/meminfo",
        fraction: float = _DEFAULT_MEM_LIMIT_FRACTION,
    ) -> None:
        self._lock = threading.Lock()
        self._meminfo_path = str(meminfo_path)
        self._fraction = float(fraction)
        self.reserve_headroom_bytes = max(0, int(reserve_headroom_bytes))
        self._explicit_limit = None if hard_limit_bytes is None else max(0, int(hard_limit_bytes))
        self._effective_limit: int | None = self._explicit_limit
        self._initialized = self._explicit_limit is not None
        self._next_id = 1
        self._leases: dict[int, LeaseToken] = {}
        self._by_owner: dict[str, int] = {}
        self._pinned_bytes = 0
        self._pageable_bytes = 0
    def _ensure_limit_locked(self) -> int | None:
        if not self._initialized:
            self._initialized = True
            avail = read_proc_mem_available_bytes(self._meminfo_path)
            candidates: list[int] = []
            if avail is not None:
                candidates.append(max(0, int(avail * self._fraction) - self.reserve_headroom_bytes))
            cg = _read_cgroup_remaining_bytes()
            if cg is not None and self._meminfo_path == "/proc/meminfo":
                candidates.append(max(0, cg - self.reserve_headroom_bytes))
            self._effective_limit = min(candidates) if candidates else None
        return self._effective_limit
    @property
    def hard_limit_bytes(self) -> int | None:
        with self._lock:
            return self._ensure_limit_locked()
    @property
    def live_bytes(self) -> int:
        with self._lock:
            return self._pinned_bytes + self._pageable_bytes
    def try_reserve(self, owner: str, nbytes: int, *, pinned: bool = True) -> LeaseToken:
        req = max(0, int(nbytes))
        own = str(owner) or "default"
        with self._lock:
            limit = self._ensure_limit_locked()
            cur = self._pinned_bytes + self._pageable_bytes
            if limit is not None and cur + req > limit:
                avail = read_proc_mem_available_bytes(self._meminfo_path)
                raise MemoryError(
                    f"HostMemoryBudget refused {req} B ({'pinned' if pinned else 'pageable'}) "
                    f"for owner={own!r}: live={cur} B + req={req} B > limit={limit} B "
                    f"(MemAvailable={avail})"
                )
            tid = self._next_id
            self._next_id += 1
            tok = LeaseToken(owner=own, nbytes=req, pinned=bool(pinned), token_id=tid)
            self._leases[tid] = tok
            self._by_owner[own] = self._by_owner.get(own, 0) + req
            if tok.pinned:
                self._pinned_bytes += req
            else:
                self._pageable_bytes += req
            return tok
    def release(self, token: LeaseToken | None) -> None:
        if token is None:
            return
        with self._lock:
            existing = self._leases.pop(token.token_id, None)
            if existing is None:
                return
            rem = self._by_owner.get(existing.owner, 0) - existing.nbytes
            if rem > 0:
                self._by_owner[existing.owner] = rem
            else:
                self._by_owner.pop(existing.owner, None)
            if existing.pinned:
                self._pinned_bytes = max(0, self._pinned_bytes - existing.nbytes)
            else:
                self._pageable_bytes = max(0, self._pageable_bytes - existing.nbytes)
    def snapshot(self) -> dict[str, int]:
        with self._lock:
            limit = self._ensure_limit_locked()
            out: dict[str, int] = {
                "live_bytes": self._pinned_bytes + self._pageable_bytes,
                "pinned_bytes": self._pinned_bytes,
                "pageable_bytes": self._pageable_bytes,
                "active_leases": len(self._leases),
                "hard_limit_bytes": -1 if limit is None else int(limit),
            }
            avail = read_proc_mem_available_bytes(self._meminfo_path)
            if avail is not None:
                out["mem_available_bytes"] = avail
            for own, val in sorted(self._by_owner.items()):
                out[f"owner:{own}"] = val
            return out
_GLOBAL_BUDGET_LOCK = threading.Lock()
_GLOBAL_BUDGET: HostMemoryBudget | None = None
def get_global_host_memory_budget() -> HostMemoryBudget:
    global _GLOBAL_BUDGET
    with _GLOBAL_BUDGET_LOCK:
        if _GLOBAL_BUDGET is None:
            _GLOBAL_BUDGET = HostMemoryBudget()
        return _GLOBAL_BUDGET
def reset_global_host_memory_budget(budget: HostMemoryBudget | None = None) -> HostMemoryBudget:
    global _GLOBAL_BUDGET
    with _GLOBAL_BUDGET_LOCK:
        _GLOBAL_BUDGET = HostMemoryBudget() if budget is None else budget
        return _GLOBAL_BUDGET
def safe_pin_memory(
    t: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> torch.Tensor:
    """Single canonical pinning helper (CUDA/ROCm/XPU safe, CPU fail-open no-op)."""
    if not enabled or t.device.type != "cpu" or t.is_pinned():
        return t
    if not pin_memory_supported(device):
        return t
    try:
        if device is not None and torch.device(device).type == "xpu":
            return t.pin_memory(device=torch.device(device))
        return t.pin_memory()
    except (RuntimeError, TypeError):
        return t
_set_active_pin_provider(safe_pin_memory)
class _LeaseRefGuard:
    """Ref-counted weakref finalizer releasing a `LeaseToken` once all owning views expire."""

    __slots__ = ("_budget", "_token", "_refs", "_lock")

    def __init__(self, budget: HostMemoryBudget, token: LeaseToken, refs: int) -> None:
        self._budget, self._token, self._refs, self._lock = budget, token, refs, threading.Lock()

    def release_one(self) -> None:
        with self._lock:
            self._refs -= 1
            if self._refs <= 0:
                self._budget.release(self._token)


def _attach_lease_finalizer(
    budget: HostMemoryBudget | None,
    token: LeaseToken | None,
    raw: torch.Tensor,
    aligned: torch.Tensor,
) -> None:
    if budget is None or token is None:
        return
    if aligned is raw:
        weakref.finalize(raw, budget.release, token)
        return
    guard = _LeaseRefGuard(budget, token, 2)
    weakref.finalize(raw, guard.release_one)
    weakref.finalize(aligned, guard.release_one)


def allocate_aligned_host_tensor(
    src: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    pin_memory: bool = False,
    target_device: torch.device | None = None,
    align_bytes: int = SLAB_ALIGNMENT_BYTES,
    budget: HostMemoryBudget | None = None,
    owner: str = "host_tensor",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy `src` into an `align_bytes`-aligned CPU tensor (pinned when targeting an accelerator)."""
    eff_dtype = src.dtype if dtype is None else dtype
    src_cpu = _unwrap_local(src).detach().to(device="cpu", dtype=eff_dtype).contiguous()
    nbytes = int(src_cpu.numel() * src_cpu.element_size())
    alloc_bytes = max(nbytes, 1) + align_bytes
    is_accel = target_device is not None and target_device.type in ("cuda", "xpu")
    want_pin = bool(pin_memory and is_accel)
    token = budget.try_reserve(owner, alloc_bytes, pinned=want_pin) if budget is not None else None
    try:
        raw = torch.empty(alloc_bytes, dtype=torch.uint8, device="cpu")
        if want_pin:
            raw = safe_pin_memory(raw, device=target_device, enabled=True)
    except Exception:
        if budget is not None:
            budget.release(token)
        raise
    off = (align_bytes - (int(raw.data_ptr()) % align_bytes)) % align_bytes
    aligned = raw[off : off + nbytes].view(eff_dtype).view(src_cpu.shape)
    aligned.copy_(src_cpu)
    _attach_lease_finalizer(budget, token, raw, aligned)
    return aligned, raw
__all__ = [
    "HostMemoryBudget",
    "LeaseToken",
    "SLAB_ALIGNMENT_BYTES",
    "align_up",
    "allocate_aligned_host_tensor",
    "create_device_event",
    "create_device_stream",
    "dtype_size",
    "get_global_host_memory_budget",
    "is_rocm_build",
    "read_proc_mem_available_bytes",
    "reset_global_host_memory_budget",
    "safe_pin_memory",
]

