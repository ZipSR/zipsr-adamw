# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""2-slot async pinned-host D2H staging engine delegating state ownership to `ShadowAggregator`."""
from __future__ import annotations
import contextlib
import threading
import warnings
import weakref
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, cast
import torch
import torch.nn as nn
from ...core.primitives import contiguous_stride, cpu_mirror_mesh, get_device_module, is_accelerator_tensor, is_dtensor as _is_dtensor
from ...core.primitives import unwrap_local as _unwrap_local
from ...core.runtime_hooks import ParamStepStats, StepContext, get_host_weight
from ...grouping import _DIRECT_EMBED_PARAM_TOKENS, _name_matches_patterns
from ..host_dma import create_device_event, create_device_stream, safe_pin_memory
from .aggregators import ExponentialMovingAggregator, PolyakWindowAggregator, WeightedSWAAggregator, _align_up, _BaseShadowAggregator, create_shadow_aggregator, build_validated_window_bufs, parse_swa_weight_spans, parse_swa_weight_sums
try:
    from torch.distributed.checkpoint.stateful import Stateful as _DCPStatefulBase
except Exception:
    class _DCPStatefulBase:  # type: ignore[no-redef]
        pass
from .dual_regime import DualRegimeTailMixin, TailSwitchController
from .schedules import _DEFAULT_UPDATE_EVERY, _TAIL_SWA_MODES, DecaySchedule, EMAMode, SWAWeightMode, _validate_hparams, check_host_ram_for_ema, effective_ema_decay, resolve_update_weight
_WARN_LARGE_MODEL_BYTES: int = 2 * (1024**3)  # 2 GiB
_SlabEntry = tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]
def _unwrap_live_local(t: torch.Tensor) -> torch.Tensor:
    loc = _unwrap_local(t)
    if loc.numel() == 0:
        hw = get_host_weight(t)
        if isinstance(hw, torch.Tensor) and hw.numel() > 0:
            return _unwrap_local(hw)
    return loc
def _shutdown_executor_box(exec_box: list[ThreadPoolExecutor | None]) -> None:
    ex = exec_box[0]
    exec_box[0] = None
    if ex is not None:
        ex.shutdown(wait=False)
def _init_ema_tracked(ema: HostPolyakEMA, model: nn.Module) -> None:
    emb_ids = {id(ep) for m in model.modules() if isinstance(m, nn.Embedding) for ep in m.parameters(recurse=False)}  # fmt: skip
    seen: set[int] = set()
    req_b = sum(int(_unwrap_live_local(p).numel()) * 4 for p in {id(p): p for p in model.parameters() if p.is_floating_point() and (not ema.trainable_only or p.requires_grad)}.values())  # fmt: skip
    check_host_ram_for_ema(req_b)
    for name, p in model.named_parameters():
        if p.is_floating_point() and (not ema.trainable_only or p.requires_grad) and id(p) not in seen:
            seen.add(id(p))
            if id(p) in emb_ids or any(t in name.lower() for t in ("embed", "wte", "wpe")) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):  # fmt: skip
                ema._aggregator.emb_param_names.add(name)
            ema._register_tensor(name, p)
    if ema.include_buffers:
        for name, b in model.named_buffers():
            if b.is_floating_point() and id(b) not in seen:
                seen.add(id(b))
                ema._register_tensor(f"__buffer__.{name}", b)
    if not ema._aggregator.shadows:
        warnings.warn("HostPolyakEMA initialized with 0 tracked floating-point parameters (check trainable_only=True on frozen models before attaching LoRA/unfreezing).", UserWarning, stacklevel=2)
    if ema._total_acc_bytes >= _WARN_LARGE_MODEL_BYTES and ema.update_every == 1:
        warnings.warn(f"HostPolyakEMA tracks {float(ema._total_acc_bytes) / float(1024**3):.2f} GiB of accelerator weights with update_every=1; recommend update_every=10..50 (default 10).", UserWarning, stacklevel=2)
def _load_ema_shadows(ema: HostPolyakEMA, inc: dict[str, Any], label: str, is_dcp: bool) -> dict[str, torch.Tensor]:
    old_agg = ema._aggregator
    if set(inc) != set(old_agg.shadows):
        raise ValueError(f"{label} shadow keys mismatch: {sorted(inc)} vs {sorted(old_agg.shadows)}")
    new_sh: dict[str, torch.Tensor] = {}
    for nm, val in inc.items():
        if is_dcp and not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected Tensor for EMA shadow {nm!r}, got {type(val).__name__}")
        loc = _unwrap_local(val).detach().to(device="cpu", dtype=torch.float32)
        if is_dcp:
            loc = loc.clone()
        if loc.shape != old_agg.shadows[nm].shape:
            raise ValueError(f"EMA shadow shape mismatch for {nm!r}: {tuple(loc.shape)} vs {tuple(old_agg.shadows[nm].shape)}")
        tdev = _unwrap_local(ema._params_by_name[nm]).device
        new_sh[nm] = safe_pin_memory(loc, device=tdev if tdev.type != "cpu" else None, enabled=old_agg.pin_shadow and tdev.type != "cpu") if is_dcp else loc
    return new_sh
def _apply_ema_hparams(ema: HostPolyakEMA, hp: tuple[Any, ...], sd: dict[str, Any], n_upd: int, is_dcp: bool) -> None:
    (ema.mode, ema.decay, ema.update_every, ema.warmup_steps, ema.window_size, ema.decay_schedule, ema.sigma_rel, ema.gamma, ema.inv_gamma, ema.power, ema.min_decay, ema.update_after_step, ema.swa_weight_mode) = hp  # fmt: skip
    ema.num_updates = n_upd
    ema.call_count = int(sd.get("call_count", ema.call_count if is_dcp else 0))
    ema._last_step = int(sd.get("last_step", 0))
class HostPolyakEMA(DualRegimeTailMixin):
    """Strict 0-byte GPU VRAM pinned-host FP32 EMA / Polyak / SWA engine."""
    name: str = "host_polyak_ema"
    def __init__(
        self, model: nn.Module, *, decay: float = 0.999, mode: EMAMode = "ema",
        update_every: int | None = None, update_interval: int | None = None,
        warmup_steps: int = 0, window_size: int = 16, pin_shadow: bool = False,
        staging_chunk_mb: int = 64, async_cpu_thread: bool = True, include_buffers: bool = False,
        trainable_only: bool = True, restore_row_rms: bool = False, sigma_rel: float | None = None,
        gamma: float | None = None, decay_schedule: DecaySchedule | None = None,
        inv_gamma: float = 1.0, power: float = 0.75, min_decay: float = 0.0,
        update_after_step: int = 0, swa_weight_mode: SWAWeightMode = "uniform",
    ) -> None:  # fmt: skip
        if update_every is not None and update_interval is not None and int(update_every) != int(update_interval):  # fmt: skip
            raise ValueError(f"Conflicting update_every={update_every} and update_interval={update_interval}; pass only one or matching values.")
        eff_ue = int(update_every) if update_every is not None else (int(update_interval) if update_interval is not None else _DEFAULT_UPDATE_EVERY)  # fmt: skip
        hp = _validate_hparams(mode=mode, decay=decay, update_every=eff_ue, warmup_steps=warmup_steps, window_size=window_size, staging_chunk_mb=staging_chunk_mb, sigma_rel=sigma_rel, gamma=gamma, decay_schedule=decay_schedule, inv_gamma=inv_gamma, power=power, min_decay=min_decay, update_after_step=update_after_step, swa_weight_mode=swa_weight_mode)  # fmt: skip
        self.model = model
        self.mode, self.decay, self.update_every, self.warmup_steps, self.window_size, self.decay_schedule, self.sigma_rel, self.gamma, self.inv_gamma, self.power, self.min_decay, self.update_after_step, self.swa_weight_mode = hp  # fmt: skip
        self._tail_ctrl: TailSwitchController | None = None
        self.staging_chunk_mb, self.async_cpu_thread = int(staging_chunk_mb), bool(async_cpu_thread)
        self.include_buffers, self.trainable_only = bool(include_buffers), bool(trainable_only)
        self._aggregator: _BaseShadowAggregator = create_shadow_aggregator(
            self.mode, decay=self.decay, decay_schedule=self.decay_schedule, min_decay=self.min_decay,
            warmup_steps=self.warmup_steps, update_every=self.update_every, update_after_step=self.update_after_step,
            inv_gamma=self.inv_gamma, power=self.power, gamma=self.gamma, window_size=self.window_size,
            swa_weight_mode=self.swa_weight_mode, pin_shadow=bool(pin_shadow), restore_row_rms=bool(restore_row_rms),
        )  # fmt: skip
        self.num_updates, self.call_count, self._last_step, self._swapped_depth = 0, 0, 0, 0
        self._params_by_name: dict[str, torch.Tensor] = {}
        self._has_accelerator, self._max_param_bytes, self._total_acc_bytes = False, 0, 0
        self._active_swap_backups: dict[str, torch.Tensor] | None = None
        _init_ema_tracked(self, model)
        self._d2h_streams: dict[tuple[str, int], Any] = {}
        self._staging_slabs: list[Any] = []
        self._staging_slab_bytes, self._slot_cursor = 0, 0
        self._slot_free = [threading.Event(), threading.Event()]
        for ev in self._slot_free:
            ev.set()
        self._ensure_staging_slabs()
        self._aggregator.ensure_cpu_scratch()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zipsr-host-ema") if self.async_cpu_thread else None  # fmt: skip
        self._exec_box: list[ThreadPoolExecutor | None] = [self._executor]
        self._pending_futures: list[Future[None]] = []
        self._lock, self._closed = threading.Lock(), False
        self._finalizer = weakref.finalize(self, _shutdown_executor_box, self._exec_box)
    @property
    def update_interval(self) -> int:
        return self.update_every
    @property
    def pin_shadow(self) -> bool:
        return self._aggregator.pin_shadow
    @pin_shadow.setter
    def pin_shadow(self, val: bool) -> None:
        self._aggregator.pin_shadow = bool(val)
    @property
    def restore_row_rms(self) -> bool:
        return self._aggregator.restore_row_rms
    @restore_row_rms.setter
    def restore_row_rms(self, val: bool) -> None:
        self._aggregator.restore_row_rms = bool(val)
    @property
    def _shadows(self) -> dict[str, torch.Tensor]:
        return self._aggregator.shadows
    @_shadows.setter
    def _shadows(self, val: dict[str, torch.Tensor]) -> None:
        self._aggregator.shadows = val
    @property
    def _cpu_f32_scratch(self) -> torch.Tensor | None:
        return self._aggregator.cpu_f32_scratch
    @_cpu_f32_scratch.setter
    def _cpu_f32_scratch(self, val: torch.Tensor | None) -> None:
        self._aggregator.cpu_f32_scratch = val
    @property
    def _emb_param_names(self) -> set[str]:
        return self._aggregator.emb_param_names
    @property
    def _window_bufs(self) -> dict[str, deque[torch.Tensor]]:
        return self._aggregator.window_bufs if isinstance(self._aggregator, PolyakWindowAggregator) else {}
    @_window_bufs.setter
    def _window_bufs(self, val: dict[str, deque[torch.Tensor]]) -> None:
        if isinstance(self._aggregator, PolyakWindowAggregator):
            self._aggregator.window_bufs = val
    @property
    def _window_sums(self) -> dict[str, torch.Tensor]:
        return self._aggregator.window_sums if isinstance(self._aggregator, PolyakWindowAggregator) else {}
    @property
    def _window_inc_steps(self) -> dict[str, int]:
        return self._aggregator.window_inc_steps if isinstance(self._aggregator, PolyakWindowAggregator) else {}
    @property
    def _swa_weight_sums(self) -> dict[str, float]:
        return self._aggregator.swa_weight_sums if isinstance(self._aggregator, WeightedSWAAggregator) else {}
    @property
    def _swa_weight_spans(self) -> dict[str, list[tuple[int, float]]]:
        return self._aggregator.swa_weight_spans if isinstance(self._aggregator, WeightedSWAAggregator) else {}
    def _to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor:
        return self._aggregator.to_f32_chunk(src_1d)
    def _apply_chunk_to_shadow(self, name: str, elem_offset: int, sample_1d: torch.Tensor, *, update_idx: int, step_count: int | None = None, is_final_chunk: bool, full_shape: tuple[int, ...], full_numel: int, sample_weight: float | None = None) -> None:
        eff_step = int(self.call_count if step_count is None else step_count)
        self._aggregator.apply_chunk(
            name, elem_offset, sample_1d, update_idx=update_idx, step_count=eff_step,
            is_final_chunk=is_final_chunk, full_shape=full_shape, full_numel=full_numel,
            sample_weight=sample_weight,
        )  # fmt: skip
    def _eval_shadow_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor:
        return self._aggregator.eval_tensor(name, p_loc)
    def _effective_ema_decay(self, update_idx: int, step_count: int | None = None) -> float:
        s = int(self.call_count if step_count is None else step_count)
        if isinstance(self._aggregator, ExponentialMovingAggregator):
            return self._aggregator.effective_decay(update_idx, s)
        return effective_ema_decay(
            mode=self.mode, decay_schedule=self.decay_schedule, decay=self.decay,
            min_decay=self.min_decay, warmup_steps=self.warmup_steps,
            update_every=self.update_every, update_after_step=self.update_after_step,
            inv_gamma=self.inv_gamma, power=self.power, gamma=self.gamma,
            update_idx=update_idx, step_count=s,
        )  # fmt: skip
    def _ensure_staging_slabs(self) -> None:
        if not (self._has_accelerator and self._total_acc_bytes > 0):
            return
        slab_bytes = max(16, min(self.staging_chunk_mb * 1024 * 1024, _align_up(self._total_acc_bytes, 16)))  # fmt: skip
        if slab_bytes <= self._staging_slab_bytes and len(self._staging_slabs) == 2:
            return
        first_dev = next(
            _unwrap_local(p).device
            for p in self._params_by_name.values()
            if is_accelerator_tensor(_unwrap_local(p))
        )
        self._staging_slabs = [
            safe_pin_memory(torch.empty(slab_bytes, dtype=torch.uint8, device="cpu"), device=first_dev, enabled=True)
            for _ in range(2)
        ]  # fmt: skip
        self._staging_slab_bytes = slab_bytes
    def register_module(self, module_or_named_params: nn.Module | Iterable[tuple[str, torch.Tensor]], *, prefix: str = "") -> list[str]:
        """Register newly unfrozen floating-point parameters (`0 B` GPU VRAM host shadows)."""
        if self._closed:
            raise RuntimeError("HostPolyakEMA.register_module() called after close().")
        self.wait()
        raw_items = (
            module_or_named_params.named_parameters()
            if isinstance(module_or_named_params, nn.Module)
            else module_or_named_params
        )
        existing_ids = {id(p) for p in self._params_by_name.values()}
        added: list[str] = []
        for raw_name, p in raw_items:
            name = f"{prefix}.{raw_name}" if prefix else str(raw_name)
            if not p.is_floating_point() or (self.trainable_only and not p.requires_grad):
                continue
            if name in self._params_by_name or id(p) in existing_ids:
                continue
            existing_ids.add(id(p))
            if any(tok in name.lower() for tok in ("embed", "wte", "wpe")) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):  # fmt: skip
                self._aggregator.emb_param_names.add(name)
            self._register_tensor(name, p)
            added.append(name)
        if added:
            self._ensure_staging_slabs()
            self._aggregator.ensure_cpu_scratch()
        return added
    def refresh_trainable_params(self) -> list[str]:
        return [] if self.model is None else self.register_module(self.model)
    def _register_tensor(self, name: str, t: torch.Tensor) -> None:
        loc = _unwrap_live_local(t)
        is_acc = is_accelerator_tensor(loc)
        nbytes = int(loc.numel() * loc.element_size())
        if is_acc:
            self._has_accelerator = True
            self._total_acc_bytes += _align_up(max(1, nbytes), 16)
        self._max_param_bytes = max(self._max_param_bytes, nbytes)
        self._params_by_name[name] = t
        self._aggregator.register_shadow(name, loc, is_acc=is_acc)
    def _get_d2h_stream(self, device: torch.device) -> Any:
        mod = get_device_module(device)
        key = (device.type, int(device.index if device.index is not None else mod.current_device()))
        st = self._d2h_streams.get(key)
        if st is None:
            st = create_device_stream(device)
            self._d2h_streams[key] = st
        return st
    def _drain_completed_futures(self) -> None:
        with self._lock:
            if not self._pending_futures:
                return
            done_futs = [f for f in self._pending_futures if f.done()]
            self._pending_futures = [f for f in self._pending_futures if not f.done()]
        for fut in done_futs:
            fut.result()
    def _process_packed_slab_cpu(self, entries: list[_SlabEntry], *, update_idx: int, step_count: int | None = None, ev_read: Any | None = None, slot_idx: int | None = None, sample_weight: float | None = None) -> None:
        try:
            if ev_read is not None:
                ev_read.synchronize()
            for name, elem_offset, sample_1d, is_final, full_shape, full_numel in entries:
                self._apply_chunk_to_shadow(
                    name, elem_offset, sample_1d, update_idx=update_idx, step_count=step_count,
                    is_final_chunk=is_final, full_shape=full_shape, full_numel=full_numel,
                    sample_weight=sample_weight,
                )  # fmt: skip
        finally:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()
    def _dispatch_slab(self, entries: list[_SlabEntry], *, update_idx: int, step_count: int | None = None, ev_read: Any | None = None, slot_idx: int | None = None, sample_weight: float | None = None) -> None:
        if not entries:
            if slot_idx is not None:
                self._slot_free[slot_idx].set()
            return
        if self._executor is not None and not self._closed:
            fut = self._executor.submit(self._process_packed_slab_cpu, entries, update_idx=update_idx, step_count=step_count, ev_read=ev_read, slot_idx=slot_idx, sample_weight=sample_weight)  # fmt: skip
            with self._lock:
                self._pending_futures.append(fut)
        else:
            self._process_packed_slab_cpu(entries, update_idx=update_idx, step_count=step_count, ev_read=ev_read, slot_idx=slot_idx, sample_weight=sample_weight)  # fmt: skip
    def _acquire_slot(self) -> int:
        idx = self._slot_cursor & 1
        self._slot_cursor += 1
        self._slot_free[idx].wait()
        self._slot_free[idx].clear()
        return idx
    def _stage_one_tensor(self, name: str, p_loc: torch.Tensor, st: dict[str, Any], commit: Any, d2h_st: Any) -> None:
        es, p_flat = int(p_loc.element_size()), p_loc.detach().reshape(-1)
        fn, fs, off = int(p_flat.numel()), tuple(p_loc.shape), 0
        while off < fn:
            cb = _align_up(st["cursor"], 16)
            rem = self._staging_slab_bytes - cb
            if rem < es:
                commit(acquire_next=True)
                cb, rem = 0, self._staging_slab_bytes
            take = min(fn - off, rem // es)
            tb = take * es
            dst = self._staging_slabs[st["slot"]][cb : cb + tb].view(p_loc.dtype)
            dst.copy_(p_flat[off : off + take], non_blocking=dst.is_pinned())
            st["cursor"] = cb + tb
            st["entries"].append((name, off, dst, (off + take) >= fn, fs, fn))
            off += take
        if hasattr(p_loc, "record_stream"):
            p_loc.record_stream(d2h_st)
    def _stage_device_items(self, dev: torch.device, items: list[tuple[str, torch.Tensor]], *, u_idx: int, step_snap: int, w_f: float | None) -> None:
        mod, d2h_st = get_device_module(dev), self._get_d2h_stream(dev)
        cur_st = mod.current_stream(dev)
        d2h_st.wait_stream(cur_st)
        slot = self._acquire_slot()
        st: dict[str, Any] = {"slot": slot, "held": slot, "cursor": 0, "entries": [], "ev": None}
        def _commit(*, acquire_next: bool) -> None:
            with mod.stream(d2h_st):
                ev = create_device_event(dev)
                ev.record(d2h_st)
            st["ev"], handed, st["held"] = ev, st["slot"], None
            self._dispatch_slab(st["entries"], update_idx=u_idx, step_count=step_snap, ev_read=ev, slot_idx=handed, sample_weight=w_f)
            st["entries"], st["cursor"] = [], 0
            if acquire_next:
                st["slot"] = st["held"] = self._acquire_slot()
        try:
            with mod.stream(d2h_st):
                for name, p_loc in items:
                    self._stage_one_tensor(name, p_loc, st, _commit, d2h_st)
            if st["entries"]:
                _commit(acquire_next=False)
            elif st["held"] is not None:
                self._slot_free[st["held"]].set()
                st["held"] = None
        finally:
            if st["held"] is not None:
                self._slot_free[st["held"]].set()
        if st["ev"] is not None:
            cur_st.wait_event(st["ev"])
    def _advance_update_cursor(self, step: int | None, w_f: float | None) -> bool:
        if step is not None:
            if int(step) < 1:
                raise ValueError(f"HostPolyakEMA.update(step=...) expects 1-based step >= 1, got {step}")
            if self._last_step > 0 and int(step) == self._last_step:
                return False
            nxt = int(step)
        else:
            nxt = self.call_count + 1
        if w_f == 0.0 or (nxt % self.update_every) != 0:
            self._last_step = nxt if step is not None else self._last_step
            self.call_count = nxt
            return False
        if isinstance(self._aggregator, WeightedSWAAggregator):
            self._aggregator.check_overflow(self.num_updates + 1, w_f)
        self._last_step = nxt if step is not None else self._last_step
        self.call_count, self.num_updates = nxt, self.num_updates + 1
        return True
    def _collect_update_items(self) -> tuple[dict[torch.device, list[tuple[str, torch.Tensor]]], list[_SlabEntry]]:
        by_dev: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        cpu_entries: list[_SlabEntry] = []
        clone_cpu = self._executor is not None and not self._closed
        for name, p in self._params_by_name.items():
            p_loc = _unwrap_live_local(p)
            if p_loc.numel() == 0:
                continue
            if is_accelerator_tensor(p_loc):
                by_dev.setdefault(p_loc.device, []).append((name, p_loc))
            else:
                flat = p_loc.detach().reshape(-1)
                cpu_entries.append((name, 0, flat.clone() if clone_cpu else flat, True, tuple(p_loc.shape), int(p_loc.numel())))
        return by_dev, cpu_entries
    def update(self, step: int | None = None, *, weight: float | None = None, progress: float | None = None, lr: float | None = None, lr_max: float | None = None, rho_t: float | None = None, sub_ulp_ratio: float | None = None) -> bool:
        """Sample live parameters into host FP32 shadow state with 0 B GPU VRAM allocation."""
        if not (tail_res := self._gate_tail_update(step, rho_t, sub_ulp_ratio))[0]:
            return False
        w_f = resolve_update_weight(self.mode, self.swa_weight_mode, weight=weight, progress=progress, lr=lr, lr_max=lr_max, update_idx=self.num_updates + 1, rho_t=tail_res[1], lambda_sr=tail_res[2])
        self._drain_completed_futures()
        if not self._advance_update_cursor(step, w_f):
            return False
        with torch.no_grad():
            by_dev, cpu_entries = self._collect_update_items()
            if cpu_entries:
                self._dispatch_slab(cpu_entries, update_idx=self.num_updates, step_count=self.call_count, sample_weight=w_f)
            if by_dev and self._staging_slabs:
                for dev, items in by_dev.items():
                    self._stage_device_items(dev, items, u_idx=self.num_updates, step_snap=self.call_count, w_f=w_f)
        return True
    def _await_future_batch(self, futs: list[Future[None]]) -> BaseException | None:
        first_err: BaseException | None = None
        for fut in futs:
            try:
                fut.result()
            except BaseException as exc:
                first_err = exc if first_err is None else first_err
            finally:
                with self._lock:
                    while fut in self._pending_futures:
                        self._pending_futures.remove(fut)
        return first_err
    def wait(self) -> None:
        """Join all pending async D2H and background CPU accumulation tasks (idempotent)."""
        while True:
            with self._lock:
                if not self._pending_futures:
                    break
                futs = list(self._pending_futures)
            err = self._await_future_batch(futs)
            if err is not None:
                raise err
    @contextlib.contextmanager
    def swap_for_eval(self) -> Iterator[None]:
        """Temporarily swap host FP32 shadow weights into `model` with full partial-copy rollback."""
        self.wait()
        backups: dict[str, torch.Tensor] = {}
        copied_names: list[str] = []
        entered_yield, prev_backups = False, self._active_swap_backups
        try:
            with torch.no_grad():
                for name, p in self._params_by_name.items():
                    p_loc = _unwrap_local(p)
                    if p_loc.numel() == 0:
                        continue
                    backups[name] = p_loc.detach().to(device="cpu").clone()
                    copied_names.append(name)
                    p_loc.copy_(self._eval_shadow_tensor(name, p_loc))
            self._active_swap_backups = backups if prev_backups is None else prev_backups
            self._swapped_depth += 1
            entered_yield = True
            yield
        finally:
            self._swapped_depth -= int(entered_yield)
            self._active_swap_backups = prev_backups
            self._restore_backups(copied_names, backups)
    def _restore_backups(self, copied_names: list[str], backups: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name in reversed(copied_names):
                p_orig = self._params_by_name.get(name)
                if p_orig is not None:
                    _unwrap_local(p_orig).copy_(backups[name])
    def copy_to_model(self) -> None:
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.copy_to_model() cannot be called inside swap_for_eval().")  # fmt: skip
        self.wait()
        with torch.no_grad():
            for name, p in self._params_by_name.items():
                p_loc = _unwrap_live_local(p)
                if p_loc.numel() != 0:
                    p_loc.copy_(self._eval_shadow_tensor(name, p_loc))
    def export_state_dict(self) -> dict[str, torch.Tensor]:
        self.wait()
        with torch.no_grad():
            return {n: (self._aggregator.shadows[n] if _unwrap_local(p).numel() == 0 else self._eval_shadow_tensor(n, _unwrap_local(p))).detach().cpu().clone() for n, p in self._params_by_name.items()}
    def get_shadow(self, name: str) -> torch.Tensor:
        self.wait()
        return self._aggregator.shadows[name]
    def state_dict(self) -> dict[str, Any]:
        return build_ema_state_dict(self)
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        load_ema_state_dict(self, state_dict)
    def as_dcp_stateful(self) -> _HostEMADCPStateful:
        return _HostEMADCPStateful(self)
    def report_memory_bytes(self) -> dict[str, int]:
        self.wait()
        m, st_b = self._aggregator.memory_bytes(), int(sum(s.numel() * s.element_size() for s in self._staging_slabs))  # fmt: skip
        return {
            "gpu_persistent_bytes": 0, "gpu_scratch_bytes": 0,
            "host_shadow_bytes": m["host_shadow_bytes"], "host_staging_bytes": st_b,
            "host_scratch_bytes": m["host_scratch_bytes"], "host_window_bytes": m["host_window_bytes"],
            "host_total_bytes": int(sum(m.values()) + st_b),
            "num_tracked_tensors": len(self._aggregator.shadows),
        }  # fmt: skip
    def on_attach(self, optimizer: Any) -> None:
        del optimizer
        if self.mode == "swa" and self.swa_weight_mode in _TAIL_SWA_MODES:
            raise ValueError(f"HostPolyakEMA(swa_weight_mode={self.swa_weight_mode!r}) has no progress/lr source as an optimizer plugin; call ema.update(progress=..., lr=..., lr_max=...) directly.")  # fmt: skip
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None: del optimizer, step_ctx  # noqa: E701  # fmt: skip
    def on_param_post_step(self, optimizer: Any, param: Any, group: dict[str, Any], stats: ParamStepStats | None) -> None: del optimizer, param, group, stats  # noqa: E701  # fmt: skip
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer
        if not self._closed and self._swapped_depth == 0:
            self.update(step=step_ctx.step if step_ctx.step >= 1 else None)
    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        if not self._closed:
            self.wait()
    def close(self) -> None:
        if self._swapped_depth > 0:
            raise RuntimeError("HostPolyakEMA.close() cannot be called while inside swap_for_eval().")  # fmt: skip
        if self._closed:
            return
        try:
            self.wait()
        finally:
            self._closed = True
            self._finalizer.detach()
            ex = self._exec_box[0]
            self._exec_box[0] = None
            if ex is not None:
                ex.shutdown(wait=True)
            self._executor = None
            self.model = None  # type: ignore[assignment]
            self._params_by_name.clear()
            self._aggregator.clear()
            self._staging_slabs.clear()
            self._d2h_streams.clear()
def _materialize_dtensor(template: torch.Tensor, local_cpu: torch.Tensor) -> torch.Tensor:
    loc = local_cpu.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    if not _is_dtensor(template):
        return loc
    cpu_mesh = cpu_mirror_mesh(getattr(template, "device_mesh", None))
    if cpu_mesh is None:
        return loc
    from torch.distributed.tensor import DTensor
    gs = tuple(int(s) for s in template.shape)
    return DTensor.from_local(loc, device_mesh=cpu_mesh, placements=cast(Any, template).placements, run_check=False, shape=torch.Size(gs), stride=contiguous_stride(gs))
def _materialize_window_stack(template: torch.Tensor, dq: deque[torch.Tensor], *, window_size: int, local_shape: tuple[int, ...]) -> torch.Tensor:
    dt = dq[-1].dtype if len(dq) > 0 else _unwrap_local(template).dtype
    stk = torch.zeros((int(window_size),) + tuple(local_shape), dtype=dt, device="cpu")
    for i, item in enumerate(list(dq)[-int(window_size):]):
        il = _unwrap_local(item).detach().to(device="cpu", dtype=dt)
        if tuple(il.shape) != tuple(local_shape):
            raise ValueError(f"EMA window snapshot shape mismatch: {tuple(il.shape)} vs {tuple(local_shape)}")
        stk[i].copy_(il)
    if not _is_dtensor(template):
        return stk
    cpu_mesh = cpu_mirror_mesh(getattr(template, "device_mesh", None))
    if cpu_mesh is None:
        return stk
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Shard
    gs = (int(window_size),) + tuple(int(s) for s in template.shape)
    pls = tuple(Shard(int(p.dim) + 1) if isinstance(p, Shard) else p for p in cast(Any, template).placements)
    return DTensor.from_local(stk, device_mesh=cpu_mesh, placements=pls, run_check=False, shape=torch.Size(gs), stride=contiguous_stride(gs))
def _serialize_ema_meta(ema: HostPolyakEMA) -> dict[str, Any]:
    agg = ema._aggregator
    ss = agg.swa_weight_sums if isinstance(agg, WeightedSWAAggregator) else {}
    sp = agg.swa_weight_spans if isinstance(agg, WeightedSWAAggregator) else {}
    return {
        "mode": ema.mode, "decay": ema.decay, "update_every": ema.update_every,
        "warmup_steps": ema.warmup_steps, "window_size": ema.window_size,
        "num_updates": ema.num_updates, "call_count": ema.call_count, "last_step": int(ema._last_step),
        "restore_row_rms": bool(agg.restore_row_rms), "sigma_rel": ema.sigma_rel, "gamma": ema.gamma,
        "decay_schedule": ema.decay_schedule, "inv_gamma": ema.inv_gamma, "power": ema.power,
        "min_decay": ema.min_decay, "update_after_step": ema.update_after_step, "swa_weight_mode": ema.swa_weight_mode,
        "swa_weight_sums": {k: float(v) for k, v in ss.items()},
        "swa_weight_spans": {k: [[int(e), float(w)] for e, w in x] for k, x in sp.items()},
    }
def build_ema_state_dict(ema: HostPolyakEMA) -> dict[str, Any]:
    ema.wait()
    agg = ema._aggregator
    out = _serialize_ema_meta(ema)
    out["shadows"] = {k: v.detach().cpu().clone() for k, v in agg.shadows.items()}
    wb = agg.window_bufs if isinstance(agg, PolyakWindowAggregator) else {}
    out["window_bufs"] = {k: [x.detach().cpu().clone() for x in dq] for k, dq in wb.items()}
    return out
def _apply_loaded_state(ema: HostPolyakEMA, sd: dict[str, Any], *, is_dcp: bool) -> None:
    label = "HostPolyakEMA DCP" if is_dcp else "HostPolyakEMA"
    ema.wait()
    if "shadows" not in sd:
        raise ValueError(f"{label} state_dict missing 'shadows' key.")
    im = sd.get("mode", ema.mode)
    hp = _validate_hparams(
        mode=im, decay=sd.get("decay", ema.decay), update_every=sd.get("update_every", ema.update_every),
        warmup_steps=sd.get("warmup_steps", ema.warmup_steps), window_size=sd.get("window_size", ema.window_size),
        sigma_rel=sd.get("sigma_rel", None), gamma=sd.get("gamma", None),
        decay_schedule=sd.get("decay_schedule", "edm2_power" if im == "edm2_power" else "linear_warmup"),
        inv_gamma=sd.get("inv_gamma", 1.0), power=sd.get("power", 0.75), min_decay=sd.get("min_decay", 0.0),
        update_after_step=sd.get("update_after_step", 0), swa_weight_mode=sd.get("swa_weight_mode", "uniform"),
    )
    old_agg, new_sh = ema._aggregator, _load_ema_shadows(ema, sd["shadows"], label, is_dcp)
    n_upd = int(sd.get("num_updates", ema.num_updates if is_dcp else 0))
    rwb = build_validated_window_bufs(sd.get("window_bufs"), window_valid_len=sd.get("window_valid_len"), target_mode=hp[0], target_window_size=hp[4], expected_shadows=new_sh)
    rws = parse_swa_weight_sums(sd.get("swa_weight_sums"), target_mode=hp[0], num_updates=n_upd, expected_shadows=new_sh)
    rsp = parse_swa_weight_spans(sd.get("swa_weight_spans"), target_mode=hp[0], swa_weight_sums=rws, expected_shadows=new_sh)
    if not is_dcp:
        for nm, loc in new_sh.items():
            old_agg.shadows[nm].copy_(loc)
    ema._aggregator = create_shadow_aggregator(
        hp[0], decay=hp[1], decay_schedule=hp[5], min_decay=hp[10], warmup_steps=hp[3], update_every=hp[2],
        update_after_step=hp[11], inv_gamma=hp[8], power=hp[9], gamma=hp[7], window_size=hp[4], swa_weight_mode=hp[12],
        pin_shadow=old_agg.pin_shadow, restore_row_rms=bool(sd.get("restore_row_rms", old_agg.restore_row_rms)),
        shadows=new_sh if is_dcp else old_agg.shadows, cpu_f32_scratch=old_agg.cpu_f32_scratch,
        max_param_numel=old_agg.max_param_numel, needs_f32_scratch=old_agg.needs_f32_scratch,
        emb_param_names=old_agg.emb_param_names, window_bufs=rwb, swa_weight_sums=rws, swa_weight_spans=rsp,
    )
    _apply_ema_hparams(ema, hp, sd, n_upd, is_dcp)
def load_ema_state_dict(ema: HostPolyakEMA, state_dict: dict[str, Any]) -> None:
    _apply_loaded_state(ema, state_dict, is_dcp=False)
class _HostEMADCPStateful(_DCPStatefulBase):
    def __init__(self, ema: HostPolyakEMA) -> None:
        self._ema = ema
    def state_dict(self) -> dict[str, Any]:
        self._ema.wait()
        agg = self._ema._aggregator
        sh_out, wb_out, wl_out = {}, {}, {}
        wb = agg.window_bufs if isinstance(agg, PolyakWindowAggregator) else {}
        for nm, sc in agg.shadows.items():
            p = self._ema._params_by_name[nm]
            sh_out[nm] = _materialize_dtensor(p, sc) if _is_dtensor(p) else sc.detach().clone()
            if isinstance(agg, PolyakWindowAggregator):
                dq = wb.get(nm, deque(maxlen=self._ema.window_size))
                wb_out[nm] = _materialize_window_stack(p, dq, window_size=self._ema.window_size, local_shape=tuple(sc.shape))
                wl_out[nm] = min(len(dq), self._ema.window_size)
        out = _serialize_ema_meta(self._ema)
        out.update({"shadows": sh_out, "window_bufs": wb_out, "window_valid_len": wl_out})
        return out
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        _apply_loaded_state(self._ema, state_dict, is_dcp=True)
__all__ = ["HostPolyakEMA", "_HostEMADCPStateful", "_WARN_LARGE_MODEL_BYTES", "_materialize_dtensor", "_shutdown_executor_box", "_unwrap_live_local", "build_ema_state_dict", "load_ema_state_dict"]
