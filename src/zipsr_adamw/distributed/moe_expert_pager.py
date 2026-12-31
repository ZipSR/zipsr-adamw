# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Split-Pass async dual-stream `MoeExpertPager` with exact backward prefetch (`U1`).

All host pinning, 4KB-aligned staging slabs, streams, and events route exclusively
through `zipsr_adamw.runtime.host_dma` (`BG-V0210-01`).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import weakref
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.moe_lazy_decay import LazyDecaySchedule, LazySlotTracker, apply_lazy_wd_to_row
from ..core.primitives import get_device_module, unwrap_local
from ..core.runtime_hooks import (
    clear_expert_pager,
    get_expert_pager,
    get_layer_pager,
    set_expert_pager,
)
from ..runtime.host_dma_arena import PinnedSlabArena
from ..runtime.host_dma import (
    HostMemoryBudget,
    allocate_aligned_host_tensor,
    create_device_event,
    create_device_stream,
)
from ..sync.expert_slot_guard import ExpertSlotSyncGuard
from .moe_expert_pager_hooks import (
    SlotFence,
    current_device_stream,
    discover_moe_expert_params,
    partition_active_experts,
    run_split_pass_moe_linear,
    sync_stream_wait,
)


class ExpertBackingStore(ABC):
    """Abstract backing store for cold/paged MoE experts."""

    kind: str

    @abstractmethod
    def read_expert(self, expert_id: int) -> torch.Tensor: ...

    @abstractmethod
    def write_expert(self, expert_id: int, data: torch.Tensor) -> None: ...

    @property
    @abstractmethod
    def num_experts(self) -> int: ...

    @property
    @abstractmethod
    def expert_nbytes(self) -> int: ...

    @abstractmethod
    def host_tensor(self) -> torch.Tensor: ...

    @abstractmethod
    def close(self) -> None: ...


class PinnedHostExpertStore(ExpertBackingStore):
    """Default 4KB-aligned host slab backing store (zero SSD writes / zero TBW wear)."""

    kind = "pinned_host"

    def __init__(
        self,
        layer_name: str,
        weight: torch.Tensor,
        *,
        use_pinned_mem: bool = True,
        target_device: torch.device | None = None,
        budget: HostMemoryBudget | None = None,
    ) -> None:
        self.layer_name = str(layer_name)
        self._num_experts = int(weight.shape[0])
        self._slab, self._raw = allocate_aligned_host_tensor(
            weight, pin_memory=use_pinned_mem, target_device=target_device,
            budget=budget, owner=f"moe_pager:{self.layer_name}",
        )
        self._expert_nbytes = int(self._slab[0].numel() * self._slab.element_size())

    @property
    def num_experts(self) -> int:
        return self._num_experts

    @property
    def expert_nbytes(self) -> int:
        return self._expert_nbytes

    def read_expert(self, expert_id: int) -> torch.Tensor:
        return self._slab[int(expert_id)]

    def write_expert(self, expert_id: int, data: torch.Tensor) -> None:
        src = data.detach().to(device="cpu", dtype=self._slab.dtype) if data.device.type != "cpu" else data.detach().to(dtype=self._slab.dtype)
        self._slab[int(expert_id)].copy_(src)

    def host_tensor(self) -> torch.Tensor:
        return self._slab

    def close(self) -> None:
        self._slab = torch.empty(0, dtype=torch.uint8)
        self._raw = torch.empty(0, dtype=torch.uint8)


class ColdMmapExpertStore(ExpertBackingStore):
    """Placeholder interface for future explicit opt-in mmap cold storage (unused by default)."""

    kind = "mmap_cold"

    def __init__(self, path: str) -> None:
        raise NotImplementedError(
            f"ColdMmapExpertStore({path!r}) is reserved only; default v0.2.10 keeps experts in pinned host RAM (zero SSD TBW)."
        )

    @property
    def num_experts(self) -> int:
        return 0

    @property
    def expert_nbytes(self) -> int:
        return 0

    def read_expert(self, expert_id: int) -> torch.Tensor:
        raise NotImplementedError

    def write_expert(self, expert_id: int, data: torch.Tensor) -> None:
        raise NotImplementedError

    def host_tensor(self) -> torch.Tensor:
        raise NotImplementedError

    def close(self) -> None:
        return None


def _build_layer_state(
    name: str,
    param: nn.Parameter,
    k_hot: int,
    dev: torch.device,
    store: PinnedHostExpertStore,
) -> dict[str, Any]:
    e_cnt = int(param.shape[0])
    k_eff = max(0, min(int(k_hot), e_cnt))
    hot_pool = {e: store.read_expert(e).to(device=dev).clone() for e in range(k_eff)}
    return {
        "name": name, "param": param, "store": store, "num_experts": e_cnt,
        "out_dim": int(param.shape[1]), "hot_ids": set(range(k_eff)), "hot_pool": hot_pool,
        "window_cache": {}, "window_grads": {}, "active_stack": [], "prefetched": {},
        "prefetch_event": None,
        "schedule": LazyDecaySchedule(), "tracker": LazySlotTracker(e_cnt, device="cpu"),
        "dirty_mask": 0, "slot_version": 0,
    }


def _mount_layers(
    found: list[tuple[str, nn.Parameter]],
    k_hot: int,
    dev: torch.device,
    use_pinned: bool,
    budget: HostMemoryBudget | None,
) -> tuple[list[dict[str, Any]], dict[torch.Tensor, torch.Tensor]]:
    layers: list[dict[str, Any]] = []
    hw_map: dict[torch.Tensor, torch.Tensor] = {}
    stores_by_pid: dict[int, PinnedHostExpertStore] = {}
    for nm, p in found:
        pid = id(p)
        store = stores_by_pid.get(pid)
        if store is None:
            store = PinnedHostExpertStore(nm, unwrap_local(p), use_pinned_mem=use_pinned, target_device=dev, budget=budget)
            stores_by_pid[pid] = store
        layers.append(_build_layer_state(nm, p, k_hot, dev, store))
        hw_map[p] = store.host_tensor()
    return layers, hw_map


def _record_compute_stream(tensors: Any, dev: torch.device, cmp_s: Any) -> None:
    if dev.type not in ("cuda", "xpu") or cmp_s is None:
        return
    for t in tensors:
        t_dev = getattr(t, "device", None)
        rec_fn = getattr(t, "record_stream", None)
        if t_dev is not None and t_dev.type in ("cuda", "xpu") and callable(rec_fn):
            rec_fn(cmp_s)


class MoeExpertPager:
    """Split-Pass async dual-stream MoE expert pager with exact backward prefetch."""

    def __init__(
        self,
        model: nn.Module,
        *,
        moe_params: Sequence[tuple[str, nn.Parameter]] | None = None,
        hot_expert_slots_per_layer: int = 0,
        grad_accum_steps: int = 1,
        reuse_staged_experts_in_accum: bool = True,
        device: torch.device | str | None = None,
        use_pinned_mem: bool = True,
        host_budget: HostMemoryBudget | None = None,
    ) -> None:
        if get_layer_pager(model) is not None:
            raise ValueError("Cannot mount MoeExpertPager on a model with LayerPagedZipSR attached.")
        if get_expert_pager(model) is not None:
            raise ValueError("Model already has a MoeExpertPager attached.")
        found = discover_moe_expert_params(model, moe_params)
        if not found:
            raise ValueError("MoeExpertPager found no 3D/4D MoE expert parameters.")
        for _nm, p in found:
            if get_layer_pager(p) is not None or get_expert_pager(p) is not None:
                raise RuntimeError("Cannot mount MoeExpertPager: parameter already owned by another pager.")
        self.model = model
        self.device = torch.device(found[0][1].device if device is None else device)
        self.hot_slots = max(0, int(hot_expert_slots_per_layer))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.reuse_in_accum = bool(reuse_staged_experts_in_accum)
        self.layers, self.host_weights = _mount_layers(found, self.hot_slots, self.device, use_pinned_mem, host_budget)
        for _nm, p in found:
            set_expert_pager(p, self)
        max_eb = max(ls["store"].expert_nbytes for ls in self.layers)
        self.arena = PinnedSlabArena(slab_bytes=0, prefetch_depth=2, device=self.device, budget=host_budget, owner="moe_staging", use_pinned_mem=use_pinned_mem)
        self._max_expert_bytes = max_eb
        self.fences = [SlotFence(0), SlotFence(1)]
        self._h2d_stream = create_device_stream(self.device) if self.device.type in ("cuda", "xpu") else None
        self._d2h_stream = create_device_stream(self.device) if self.device.type in ("cuda", "xpu") else None
        self._telemetry = {"bytes_h2d": 0, "bytes_d2h": 0, "prefetch_hits": 0, "prefetch_misses": 0, "cold_skipped": 0, "reuse_hits": 0}
        self._window_active = False
        self._window_remaining = 0
        self._closed = False
        self._asm_invalidate_cb: Callable[[str, int], None] | None = None
        set_expert_pager(model, self)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MoeExpertPager has been closed.")

    def reset_fences(self) -> None:
        """Reset all staging slot fences to idle (explicit recovery after forward error)."""
        for fence in self.fences:
            fence.event = None
            fence.state = "idle"
            fence.owner_layer = None

    def _abort_forward_layer(self, layer_idx: int, *, token: Any = None) -> None:
        fence = self.fences[layer_idx % 2]
        if fence.owner_layer == int(layer_idx):
            fence.release()
        if token is not None:
            stack = self.layers[layer_idx]["active_stack"]
            self.layers[layer_idx]["active_stack"] = [it for it in stack if not (isinstance(it, tuple) and it[0]() is token)]

    def set_asm_invalidate_callback(self, cb: Callable[[str, int], None] | None) -> None:
        self._asm_invalidate_cb = cb

    def layer_out_dim(self, layer_idx: int) -> int:
        return int(self.layers[layer_idx]["out_dim"])

    def forward_layer(self, layer_idx: int, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        self._ensure_open()
        return run_split_pass_moe_linear(x, topk_ids, topk_weights, self, layer_idx)

    def begin_accum_window(self, grad_accum_steps: int | None = None) -> None:
        self._window_active = True
        self._window_remaining = max(1, int(self.grad_accum_steps if grad_accum_steps is None else grad_accum_steps))

    def end_accum_window(self, *, writeback: bool = True) -> None:
        self._window_active = False
        self._window_remaining = 0
        if writeback:
            self.flush_dirty_experts()

    def _resident_set(self, ls: dict[str, Any]) -> set[int]:
        return set(ls["hot_ids"]) | (set(ls["window_cache"].keys()) if self._window_active and self.reuse_in_accum else set())

    def _prune_dead_stack(self, ls: dict[str, Any]) -> None:
        ls["active_stack"] = [it for it in ls["active_stack"] if not isinstance(it, tuple) or it[0]() is not None]

    def _entry_experts(self, entry: Any) -> list[int]:
        return list(entry[1] if isinstance(entry, tuple) else entry)

    def prepare_forward_layer(self, layer_idx: int, topk_ids: torch.Tensor, dev: torch.device) -> tuple[list[int], list[int], list[int]]:
        self._ensure_open()
        del dev
        ls = self.layers[layer_idx]
        active, hits, misses = partition_active_experts(topk_ids, self._resident_set(ls), ls["num_experts"])
        self._telemetry["cold_skipped"] += max(0, ls["num_experts"] - len(active))
        self._telemetry["reuse_hits"] += sum(1 for e in hits if e in ls["window_cache"])
        return active, hits, misses

    def _copy_h2d_one(self, ls: dict[str, Any], e_id: int, dev: torch.device, stream: Any) -> torch.Tensor:
        src = ls["store"].read_expert(e_id)
        self._telemetry["bytes_h2d"] += int(ls["store"].expert_nbytes)
        if dev.type in ("cuda", "xpu") and stream is not None:
            mod = get_device_module(dev)
            with mod.stream(stream):
                dst = src.to(device=dev, non_blocking=bool(src.is_pinned()))
                dst.record_stream(stream)
            return dst
        return src.to(device=dev).clone()

    def start_async_h2d(self, layer_idx: int, miss_ids: list[int], dev: torch.device) -> tuple[dict[int, torch.Tensor], Any]:
        self._ensure_open()
        ls = self.layers[layer_idx]
        fence = self.fences[layer_idx % 2]
        fence.acquire_h2d(layer_idx)
        staged = {e: self._copy_h2d_one(ls, e, dev, self._h2d_stream) for e in miss_ids}
        ev = create_device_event(dev) if (dev.type in ("cuda", "xpu") and self._h2d_stream is not None) else None
        if ev is not None:
            ev.record(self._h2d_stream)
        return staged, ev

    def get_resident_weights(self, layer_idx: int, hit_ids: list[int], dev: torch.device) -> dict[int, torch.Tensor]:
        del dev
        ls = self.layers[layer_idx]
        return {e: (ls["hot_pool"][e] if e in ls["hot_pool"] else ls["window_cache"][e]) for e in hit_ids}

    def await_staged_weights(self, layer_idx: int, miss_ids: list[int], h2d_tok: Any, dev: torch.device) -> dict[int, torch.Tensor]:
        staged, ev = h2d_tok
        ls = self.layers[layer_idx]
        fence = self.fences[layer_idx % 2]
        cmp_s = current_device_stream(dev)
        sync_stream_wait(dev, cmp_s, ev)
        _record_compute_stream(staged.values(), dev, cmp_s)
        fence.transition_to_compute(layer_idx)
        if self._window_active and self.reuse_in_accum:
            for e in miss_ids:
                ls["window_cache"][e] = staged[e]
        elif layer_idx == len(self.layers) - 1:
            for e in miss_ids:
                ls["prefetched"][e] = staged[e]
        return staged

    def finish_forward_layer(
        self,
        layer_idx: int,
        active: list[int],
        hits: list[int],
        misses: list[int],
        *,
        track_backward: bool | None = None,
        token: Any = None,
    ) -> bool:
        del hits
        ls = self.layers[layer_idx]
        self._prune_dead_stack(ls)
        want_push = (bool(torch.is_grad_enabled()) and bool(ls["param"].requires_grad)) if track_backward is None else (bool(track_backward) and bool(ls["param"].requires_grad))
        if want_push:
            ls["active_stack"].append((weakref.ref(token), list(active)) if token is not None else list(active))
        if misses or self.fences[layer_idx % 2].owner_layer == int(layer_idx):
            self.fences[layer_idx % 2].release()
        return want_push

    def pop_active_for_backward(self, layer_idx: int, *, token: Any = None) -> list[int]:
        ls = self.layers[layer_idx]
        self._prune_dead_stack(ls)
        stack = ls["active_stack"]
        if token is not None:
            for idx in range(len(stack) - 1, -1, -1):
                it = stack[idx]
                if isinstance(it, tuple) and it[0]() is token:
                    return list(stack.pop(idx)[1])
            return []
        return self._entry_experts(stack.pop()) if stack else []

    def _record_h2d_event(self, dev: torch.device) -> Any:
        if dev.type in ("cuda", "xpu") and self._h2d_stream is not None:
            ev = create_device_event(dev)
            ev.record(self._h2d_stream)
            return ev
        return None

    def prefetch_prev_layer_backward(self, prev_idx: int, dev: torch.device) -> None:
        ls = self.layers[prev_idx]
        self._prune_dead_stack(ls)
        if not ls["active_stack"]:
            return
        res = self._resident_set(ls) | set(ls["prefetched"].keys())
        copied = False
        for e in self._entry_experts(ls["active_stack"][-1]):
            if e not in res:
                ls["prefetched"][e] = self._copy_h2d_one(ls, e, dev, self._h2d_stream)
                copied = True
        if copied and (ev := self._record_h2d_event(dev)) is not None:
            ls["prefetch_event"] = ev

    def fetch_for_backward(self, layer_idx: int, active: list[int], dev: torch.device) -> dict[int, torch.Tensor]:
        ls = self.layers[layer_idx]
        ev = ls.pop("prefetch_event", None)
        cmp_s = current_device_stream(dev)
        if ev is not None:
            sync_stream_wait(dev, cmp_s, ev)
        out: dict[int, torch.Tensor] = {}
        missed = False
        for e in active:
            if e in ls["hot_pool"] or e in ls["window_cache"] or e in ls["prefetched"]:
                self._telemetry["prefetch_hits"] += 1
                out[e] = ls["hot_pool"][e] if e in ls["hot_pool"] else (ls["window_cache"][e] if e in ls["window_cache"] else ls["prefetched"].pop(e))
            else:
                self._telemetry["prefetch_misses"] += 1
                out[e] = self._copy_h2d_one(ls, e, dev, self._h2d_stream)
                missed = True
        if missed and (m_ev := self._record_h2d_event(dev)) is not None:
            sync_stream_wait(dev, cmp_s, m_ev)
        _record_compute_stream(out.values(), dev, cmp_s)
        return out

    def commit_backward_grads(self, layer_idx: int, grad_map: dict[int, torch.Tensor]) -> None:
        ls = self.layers[layer_idx]
        for e_id, dw in grad_map.items():
            prev = ls["window_grads"].get(e_id)
            ls["window_grads"][e_id] = dw.detach().clone() if prev is None else (prev + dw.detach())
            ls["dirty_mask"] |= 1 << e_id
        if not self._window_active:
            ls["prefetched"].clear()
            ls["prefetch_event"] = None

    def _sync_layer_before_writeback(self, ls: dict[str, Any]) -> None:
        ev = ls.get("prefetch_event")
        if ev is not None and callable(ev_sync := getattr(ev, "synchronize", None)):
            ev_sync()
        if self._h2d_stream is not None and callable(h_sync := getattr(self._h2d_stream, "synchronize", None)):
            h_sync()
        cmp_s = current_device_stream(self.device)
        if cmp_s is not None and callable(c_sync := getattr(cmp_s, "synchronize", None)):
            c_sync()

    def _writeback_dirty_layer(self, ls: dict[str, Any], *, clear_grads: bool = False) -> int:
        dirty_ids = [e_id for e_id in sorted(ls["window_grads"]) if ls["dirty_mask"] & (1 << e_id)]
        if dirty_ids:
            self._sync_layer_before_writeback(ls)
        cnt = 0
        cb = getattr(self, "_asm_invalidate_cb", None)
        for e_id in dirty_ids:
            src = ls["hot_pool"].get(e_id, ls["window_cache"].get(e_id))
            if src is not None:
                ls["store"].write_expert(e_id, src)
                ls["dirty_mask"] &= ~(1 << e_id)
                if cb is not None:
                    cb(ls["name"], e_id)
                self._telemetry["bytes_d2h"] += int(ls["store"].expert_nbytes)
                cnt += 1
        if clear_grads:
            ls["window_grads"].clear()
            ls["dirty_mask"] = 0
        ls["window_cache"].clear()
        ls["prefetched"].clear()
        ls["prefetch_event"] = None
        if cnt > 0:
            ls["slot_version"] += 1
        return cnt

    def materialize_expert_grads(self, *, zero_missing: bool = True) -> dict[nn.Parameter, torch.Tensor]:
        """Accumulate `window_grads` into `param.grad` (safe for shared parameters across layers)."""
        out: dict[nn.Parameter, torch.Tensor] = {}
        seen_params: set[nn.Parameter] = set()
        for ls in self.layers:
            p = ls["param"]
            seen_params.add(p)
            if not ls["window_grads"]:
                continue
            g_buf = out.get(p)
            if g_buf is None:
                g_buf = torch.zeros_like(p.data)
                out[p] = g_buf
            for e_id, dw in ls["window_grads"].items():
                g_buf[e_id].add_(dw.to(device=p.device, dtype=p.dtype))
        if zero_missing:
            for p in seen_params:
                if p not in out:
                    p.grad = None
        for p, g_buf in out.items():
            p.grad = g_buf
        return out

    def _sync_layer_after_step(self, ls: dict[str, Any], cfg: tuple[bool, bool, bool]) -> int:
        sync_hot, writeback, clear_grads = cfg
        active_ids = sorted(ls["window_grads"])
        if writeback and active_ids:
            self._sync_layer_before_writeback(ls)
        cb = getattr(self, "_asm_invalidate_cb", None)
        for e_id in active_ids:
            upd = ls["param"].data[e_id]
            if writeback:
                ls["store"].write_expert(e_id, upd)
                ls["dirty_mask"] &= ~(1 << e_id)
                if cb is not None:
                    cb(ls["name"], e_id)
                self._telemetry["bytes_d2h"] += int(ls["store"].expert_nbytes)
            if sync_hot and e_id in ls["hot_pool"]:
                ls["hot_pool"][e_id].copy_(upd.to(device=self.device, dtype=ls["hot_pool"][e_id].dtype))
        if active_ids:
            ls["slot_version"] += 1
        if clear_grads:
            ls["window_grads"].clear()
            ls["dirty_mask"] = 0
        ls["window_cache"].clear()
        ls["prefetched"].clear()
        ls["prefetch_event"] = None
        return len(active_ids)

    def step_experts(
        self,
        optimizer: Any,
        *,
        sync_hot_pool: bool = True,
        writeback: bool = True,
        clear_grads: bool = True,
    ) -> int:
        """Consume `window_grads`, run `optimizer.step()`, and D2H-write updated experts back."""
        self._ensure_open()
        self.materialize_expert_grads(zero_missing=True)
        if hasattr(optimizer, "set_active_expert_mask"):
            masks: dict[nn.Parameter, torch.Tensor] = {}
            for ls in self.layers:
                p = ls["param"]
                m = masks.setdefault(p, torch.zeros(ls["num_experts"], dtype=torch.uint8, device=p.device))
                for e_id in ls["window_grads"]:
                    m[e_id] = 1
            for p, m in masks.items():
                optimizer.set_active_expert_mask(p, m)
        optimizer.step()
        cfg = (bool(sync_hot_pool), bool(writeback), bool(clear_grads))
        total = sum(self._sync_layer_after_step(ls, cfg) for ls in self.layers)
        if clear_grads:
            for ls in self.layers:
                ls["param"].grad = None
        return total

    def flush_dirty_experts(self, *, clear_grads: bool = False) -> int:
        self._ensure_open()
        return sum(self._writeback_dirty_layer(ls, clear_grads=clear_grads) for ls in self.layers)

    def step_lazy_schedule(self, layer_idx: int, active_ids: Sequence[int], lr: float, wd: float) -> int:
        ls = self.layers[layer_idx]
        cur = ls["schedule"].advance(lr, wd)
        mask = torch.zeros(ls["num_experts"], dtype=torch.uint8)
        for e in active_ids:
            mask[int(e)] = 1
        ls["tracker"].mark_active(cur, mask)
        return cur

    def has_pending_lazy_experts(self) -> bool:
        return any(bool(ls["tracker"].pending_indices(ls["schedule"].step)) for ls in self.layers)

    def _flush_one_lazy_expert(self, ls: dict[str, Any], e_id: int, fac: float) -> None:
        if fac != 1.0:
            host_row = ls["store"].read_expert(e_id)
            apply_lazy_wd_to_row(host_row, fac)
            if e_id in ls["hot_pool"]:
                hot_t = ls["hot_pool"][e_id]
                hot_t.copy_(host_row.to(device=hot_t.device, dtype=hot_t.dtype))
            p = ls.get("param")
            if p is not None:
                p_loc = unwrap_local(p)
                if p_loc.ndim >= 1 and 0 <= e_id < p_loc.shape[0]:
                    p_loc.data[e_id].copy_(host_row.to(device=p_loc.device, dtype=p_loc.dtype))
            if self._asm_invalidate_cb is not None:
                self._asm_invalidate_cb(ls["name"], e_id)

    def flush_lazy_experts(self) -> int:
        """Apply lazy WD catch-up in-place on pinned host slab (zero GPU round-trip, 0-bit idempotent)."""
        self._ensure_open()
        total = 0
        for ls in self.layers:
            cur = ls["schedule"].step
            pending = ls["tracker"].pending_indices(cur)
            if not pending:
                continue
            ls_cpu = ls["tracker"].i32_view(cur).detach().cpu().tolist()
            for e_id in pending:
                self._flush_one_lazy_expert(ls, e_id, ls["schedule"].factor(int(ls_cpu[e_id]), cur))
            ls["tracker"].mark_all_synced(cur)
            ls["slot_version"] += 1
            total += len(pending)
        return total

    def export_slot_sync_guards(self) -> list[ExpertSlotSyncGuard]:
        guards: list[ExpertSlotSyncGuard] = []
        for ls in self.layers:
            width = max(1, (ls["num_experts"] + 3) // 4)
            guards.append(
                ExpertSlotSyncGuard(
                    layer_name=ls["name"], num_experts=ls["num_experts"],
                    slot_version=int(ls["slot_version"]),
                    dirty_expert_mask_hex=f"0x{ls['dirty_mask']:0{width}x}",
                    lazy_flushed=not bool(ls["tracker"].pending_indices(ls["schedule"].step)),
                    backing_store_kind=ls["store"].kind,
                )
            )
        return guards

    def report_transfer_telemetry(self) -> dict[str, Any]:
        hits, misses = self._telemetry["prefetch_hits"], self._telemetry["prefetch_misses"]
        tot = hits + misses
        h2d, d2h = self._telemetry["bytes_h2d"], self._telemetry["bytes_d2h"]
        return {
            **self._telemetry,
            "prefetch_hit_rate": 100.0 if tot == 0 else (100.0 * hits / tot),
            "slot_reuse_ratio": float(self._telemetry["reuse_hits"]) / max(1.0, float(hits + misses + self._telemetry["reuse_hits"])),
            "total_transfer_bytes": int(h2d + d2h),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for stream in (self._h2d_stream, self._d2h_stream):
            if stream is not None and callable(sync_fn := getattr(stream, "synchronize", None)):
                sync_fn()
        for fence in self.fences:
            fence.event = None
            fence.state = "idle"
            fence.owner_layer = None
        for ls in self.layers:
            ls.pop("prefetch_event", None)
            ls["hot_pool"].clear()
            ls["window_cache"].clear()
            ls["window_grads"].clear()
            ls["prefetched"].clear()
            ls["store"].close()
            clear_expert_pager(ls["param"], expected=self)
        self.arena.close()
        self._h2d_stream = None
        self._d2h_stream = None
        clear_expert_pager(self.model, expected=self)


__all__ = [
    "ColdMmapExpertStore",
    "ExpertBackingStore",
    "MoeExpertPager",
    "PinnedHostExpertStore",
    "SlotFence",
]
