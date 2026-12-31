# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-sync GPU-resident `ZipSRMonitor` ring buffer and lazy telemetry sinks (`M3.4`)."""
from __future__ import annotations
import warnings
from collections.abc import Iterable
from typing import Any
import torch
from .core.primitives import get_device_module, pin_memory_supported
from .core.runtime_hooks import (
    ParamStepStats,
    StepContext,
    get_active_monitor_provider,
    set_active_monitor_provider,
)
from .runtime.host_dma import create_device_event, safe_pin_memory
from .runtime.telemetry.hooks import (
    _MONITOR_HOOK_PROVIDER,  # noqa: F401
    _MonitorHookProvider,  # noqa: F401
    active_monitor_step,
    begin_opt_monitor,
    finish_opt_monitor,
    record_optimizer_step_stats,
)
from .runtime.telemetry.metrics_schema import (
    _METRIC_NAME_TO_IDX,  # noqa: F401
    MONITOR_METRIC_KEYS,
    MONITOR_NUM_METRICS,
    RLVR_MONITOR_SLOT_ALIASES,
    compute_canary_logit_hash,
)
from .runtime.telemetry.sinks import (
    CallbackSink,
    PrometheusOTelSink,
    WandBSink,
    _is_rocm_build,  # noqa: F401
)

class ZipSRMonitor:
    """Fixed-size GPU-resident ring buffer telemetry with zero per-step `.item()` sync."""
    def __init__(
        self,
        device: torch.device | str = "cpu",
        *,
        ring_capacity: int = 256,
        flush_every: int = 50,
        enabled: bool = True,
        sinks: Iterable[Any] | None = None,
    ) -> None:
        if int(ring_capacity) < 1:
            raise ValueError(f"ring_capacity must be >= 1, got {ring_capacity}")
        if int(flush_every) < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every}")
        self.device = torch.device(device)
        self.ring_capacity = int(ring_capacity)
        self.flush_every = int(flush_every)
        self.enabled = bool(enabled)
        self.sinks: list[Any] = list(sinks) if sinks is not None else []
        # Fixed device-resident ring storage: [256, 16] FP32 == 16,384 bytes (1 cacheline/row).
        self.ring = torch.zeros(
            (self.ring_capacity, MONITOR_NUM_METRICS),
            dtype=torch.float32,
            device=self.device,
        )
        self.counts = torch.zeros(
            (self.ring_capacity, MONITOR_NUM_METRICS),
            dtype=torch.float32,
            device=self.device,
        )
        self.step_ids = torch.full(
            (self.ring_capacity,),
            -1,
            dtype=torch.int64,
            device=self.device,
        )
        self.cursor = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # Preallocated device constants avoid allocations inside CUDAGraph capture.
        self._one_f32 = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._one_i64 = torch.ones((1,), dtype=torch.int64, device=self.device)
        self._zero_f32 = torch.zeros((), dtype=torch.float32, device=self.device)
        self._zero_f32_1d = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._scratch_f32_1d = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self._active_slot_idx_1d = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._active_slot_int: int | None = None
        # Preallocated host staging mirror (pinned only on non-ROCm CUDA devices).
        use_pin = (self.device.type == "xpu" and pin_memory_supported(self.device)) or (self.device.type == "cuda" and not _is_rocm_build())
        self._host_ring = safe_pin_memory(
            torch.zeros((self.ring_capacity, MONITOR_NUM_METRICS), dtype=torch.float32),
            device=self.device,
            enabled=use_pin,
        )
        self._host_counts = safe_pin_memory(
            torch.zeros((self.ring_capacity, MONITOR_NUM_METRICS), dtype=torch.float32),
            device=self.device,
            enabled=use_pin,
        )
        self._host_step_ids = safe_pin_memory(
            torch.full((self.ring_capacity,), -1, dtype=torch.int64),
            device=self.device,
            enabled=use_pin,
        )
        self._pending_event: Any = None
        self._last_flushed_step: int = -1
        self.last_flushed_row: dict[str, float] | None = None
        self._unflushed_steps: int = 0
        self._flush_count: int = 0
        self._sink_history: list[dict[str, float]] = []
        if get_active_monitor_provider() is None:
            set_active_monitor_provider(_MONITOR_HOOK_PROVIDER)
    name: str = "monitor"
    def on_attach(self, optimizer: Any) -> None:
        del optimizer
        if get_active_monitor_provider() is None:
            set_active_monitor_provider(_MONITOR_HOOK_PROVIDER)
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        if not self.enabled:
            return
        if not getattr(optimizer, "_monitor_step_begun", False):
            self.begin_step(step_ctx.step)
    def on_param_post_step(
        self,
        optimizer: Any,
        param: Any,
        group: dict[str, Any],
        stats: ParamStepStats | None,
    ) -> None:
        del optimizer, param, group
        if not self.enabled or stats is None or stats.total_elems <= 0:
            return
        denom = float(stats.total_elems)
        self.record_metrics(
            sub_ulp_update_ratio=float(stats.sub_ulp_hits) / denom,
            cautious_active_rate=float(stats.cautious_active) / denom,
        )
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        if not self.enabled:
            return
        if not bool(getattr(optimizer, "capturable", False)):
            self.maybe_flush(step_ctx.step)
    def state_dict(self) -> dict[str, Any]:
        return {
            "ring_capacity": self.ring_capacity,
            "flush_every": self.flush_every,
            "enabled": self.enabled,
            "last_flushed_step": self._last_flushed_step,
            "unflushed_steps": self._unflushed_steps,
            "flush_count": self._flush_count,
            "ring": self.ring.detach().cpu().clone(),
            "counts": self.counts.detach().cpu().clone(),
            "step_ids": self.step_ids.detach().cpu().clone(),
            "cursor": self.cursor.detach().cpu().clone(),
        }
    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "enabled" in state:
            self.enabled = bool(state["enabled"])
        if "flush_every" in state:
            self.flush_every = int(state["flush_every"])
        if "last_flushed_step" in state:
            self._last_flushed_step = int(state["last_flushed_step"])
        if "unflushed_steps" in state:
            self._unflushed_steps = int(state["unflushed_steps"])
        if "flush_count" in state:
            self._flush_count = int(state["flush_count"])
        if "ring" in state and isinstance(state["ring"], torch.Tensor):
            src_r = state["ring"].to(device=self.device, dtype=self.ring.dtype)
            if src_r.ndim != 2 or src_r.shape[0] != self.ring_capacity or not (1 <= src_r.shape[1] <= self.ring.shape[1]):
                raise ValueError(f"monitor ring shape mismatch: got {tuple(src_r.shape)}, expected ({self.ring_capacity}, 1..{self.ring.shape[1]}).")
            if src_r.shape[1] < self.ring.shape[1]:
                self.ring.zero_()
                self.ring[:, : src_r.shape[1]].copy_(src_r)
            else:
                self.ring.copy_(src_r)
        if "counts" in state and isinstance(state["counts"], torch.Tensor):
            src_c = state["counts"].to(device=self.device, dtype=self.counts.dtype)
            if src_c.ndim != 2 or src_c.shape[0] != self.ring_capacity or not (1 <= src_c.shape[1] <= self.counts.shape[1]):
                raise ValueError(f"monitor counts shape mismatch: got {tuple(src_c.shape)}, expected ({self.ring_capacity}, 1..{self.counts.shape[1]}).")
            if src_c.shape[1] < self.counts.shape[1]:
                self.counts.zero_()
                self.counts[:, : src_c.shape[1]].copy_(src_c)
            else:
                self.counts.copy_(src_c)
        if "step_ids" in state and isinstance(state["step_ids"], torch.Tensor):
            src_s = state["step_ids"].to(device=self.device, dtype=self.step_ids.dtype)
            if tuple(src_s.shape) != tuple(self.step_ids.shape):
                raise ValueError(f"monitor step_ids shape mismatch: got {tuple(src_s.shape)}, expected {tuple(self.step_ids.shape)}.")
            self.step_ids.copy_(src_s)
        if "cursor" in state and isinstance(state["cursor"], torch.Tensor):
            src_cur = state["cursor"].to(device=self.device, dtype=self.cursor.dtype)
            if tuple(src_cur.shape) != tuple(self.cursor.shape):
                raise ValueError(f"monitor cursor shape mismatch: got {tuple(src_cur.shape)}, expected {tuple(self.cursor.shape)}.")
            self.cursor.copy_(src_cur)
    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        if self.enabled:
            self.drain()
    def add_sink(self, sink: Any) -> None:
        self.sinks.append(sink)
    def ring_nbytes(self) -> int:
        return int(self.ring.numel() * self.ring.element_size())
    def reset(self) -> None:
        """Clear device ring buffers, host mirror, and flush watermark."""
        if self._pending_event is not None:
            try:
                self._pending_event.synchronize()
            except Exception:
                pass
            self._pending_event = None
        self.ring.zero_()
        self.counts.zero_()
        self.step_ids.fill_(-1)
        self.cursor.zero_()
        self._active_slot_idx_1d.zero_()
        self._active_slot_int = None
        self._host_ring.zero_()
        self._host_counts.zero_()
        self._host_step_ids.fill_(-1)
        self._last_flushed_step = -1
        self.last_flushed_row = None
        self._unflushed_steps = 0
        self._flush_count = 0
    def slot_tensors(
        self, step: int | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(ring, counts, slot_idx_0d)` purely on device with zero `.item()` sync."""
        if isinstance(step, torch.Tensor):
            step_i64 = step.detach().to(device=self.device, dtype=torch.int64).reshape(())
            slot_t = torch.remainder(step_i64, self.ring_capacity)
        else:
            slot_t = torch.full(
                (), int(step) % self.ring_capacity, dtype=torch.int64, device=self.device
            )
        return self.ring, self.counts, slot_t
    def begin_step(self, step: int | torch.Tensor) -> None:
        """Zero target ring slot, record `step_id`, and advance cursor purely on device."""
        if not self.enabled:
            return
        if isinstance(step, torch.Tensor):
            step_i64 = step.detach().to(device=self.device, dtype=torch.int64).reshape(())
            slot_1d = torch.remainder(step_i64, self.ring_capacity).reshape(1)
            self.ring.index_fill_(0, slot_1d, 0.0)
            self.counts.index_fill_(0, slot_1d, 0.0)
            self.step_ids.index_copy_(0, slot_1d, step_i64.reshape(1))
            self._active_slot_idx_1d.copy_(slot_1d)
            self._active_slot_int = None
        else:
            s_int = int(step)
            slot = s_int % self.ring_capacity
            self.ring[slot].zero_()
            self.counts[slot].zero_()
            self.step_ids[slot].fill_(s_int)
            self._active_slot_idx_1d.fill_(slot)
            self._active_slot_int = slot
        self.cursor.add_(self._one_i64)
        self._unflushed_steps += 1
    def _resolve_slot_1d(self, step: int | torch.Tensor | None) -> tuple[int | None, torch.Tensor]:
        if step is None:
            return self._active_slot_int, self._active_slot_idx_1d
        if isinstance(step, torch.Tensor):
            step_i64 = step.detach().to(device=self.device, dtype=torch.int64).reshape(())
            return None, torch.remainder(step_i64, self.ring_capacity).reshape(1)
        slot = int(step) % self.ring_capacity
        self._active_slot_idx_1d.fill_(slot)
        return slot, self._active_slot_idx_1d
    def _to_1d_f32(self, value: torch.Tensor | float, *, use_scratch: bool = True) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=self.device, dtype=torch.float32).reshape(1)
        fv = float(value)
        if fv == 0.0:
            return self._zero_f32_1d
        if fv == 1.0:
            return self._one_f32
        if use_scratch:
            self._scratch_f32_1d.fill_(fv)
            return self._scratch_f32_1d
        return torch.tensor([fv], dtype=torch.float32, device=self.device)
    def record_metrics(
        self,
        metrics: dict[str, torch.Tensor | float] | None = None,
        *,
        step: int | torch.Tensor | None = None,
        sub_ulp_update_ratio: torch.Tensor | float | None = None,
        cautious_active_rate: torch.Tensor | float | None = None,
        m_scale_log_mean: torch.Tensor | float | None = None,
        v_scale_log_mean: torch.Tensor | float | None = None,
        lagged_clip_triggered: torch.Tensor | float | None = None,
        hsdp_hash_drift_flag: torch.Tensor | float | None = None,
        cold_expert_skip_ratio: torch.Tensor | float | None = None,
        nonfinite_step_flag: torch.Tensor | float | None = None,
        step_weight_flip_ratio: torch.Tensor | float | None = None,
        delta_overflow_block_ratio: torch.Tensor | float | None = None,
        anchor_staleness_lambda: torch.Tensor | float | None = None,
        update_ulp_snr_rho: torch.Tensor | float | None = None,
        rlvr_policy_entropy: torch.Tensor | float | None = None,
        rlvr_ref_kl: torch.Tensor | float | None = None,
        rlvr_spec_accept_rate: torch.Tensor | float | None = None,
        sync_canary_logit_hash_drift: torch.Tensor | float | None = None,
        weight: torch.Tensor | float | None = None,
    ) -> None:
        """Accumulate any subset of the 16 telemetry metrics purely on device (zero `.item()`)."""
        if not self.enabled:
            return
        slot_int, slot_1d = self._resolve_slot_1d(step)
        w_is_t = isinstance(weight, torch.Tensor)
        w_val_f = 1.0 if weight is None else (0.0 if w_is_t else float(weight))
        w_1d = self._one_f32 if weight is None else self._to_1d_f32(weight, use_scratch=False)
        updates: dict[int, torch.Tensor | float] = {}
        if metrics:
            for k, v in metrics.items():
                col = _METRIC_NAME_TO_IDX.get(k)
                if col is None:
                    raise KeyError(
                        f"Unknown ZipSRMonitor metric key {k!r}; expected one of {MONITOR_METRIC_KEYS}"
                    )
                updates[col] = v
        named = (
            (0, sub_ulp_update_ratio),
            (1, cautious_active_rate),
            (2, m_scale_log_mean),
            (3, v_scale_log_mean),
            (4, lagged_clip_triggered),
            (5, hsdp_hash_drift_flag),
            (6, cold_expert_skip_ratio),
            (7, nonfinite_step_flag),
            (8, step_weight_flip_ratio),
            (9, delta_overflow_block_ratio),
            (10, anchor_staleness_lambda),
            (11, update_ulp_snr_rho),
            (12, rlvr_policy_entropy),
            (13, rlvr_ref_kl),
            (14, rlvr_spec_accept_rate),
            (15, sync_canary_logit_hash_drift),
        )
        for col, val in named:
            if val is not None:
                updates[col] = val
        if not updates:
            return
        for col, val in updates.items():
            if slot_int is not None:
                if isinstance(val, torch.Tensor):
                    self.ring[slot_int, col].add_(
                        val.detach().to(device=self.device, dtype=torch.float32).reshape(())
                    )
                else:
                    self.ring[slot_int, col].add_(float(val))
                if w_is_t:
                    self.counts[slot_int, col].add_(w_1d.reshape(()))
                else:
                    self.counts[slot_int, col].add_(w_val_f)
            else:
                v_1d = self._to_1d_f32(val)
                self.ring.select(1, col).index_add_(0, slot_1d, v_1d)
                self.counts.select(1, col).index_add_(0, slot_1d, w_1d)
    def record_step_stats_from_tensors(
        self,
        *,
        step: int | torch.Tensor | None = None,
        m_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
        sub_ulp_update_ratio: torch.Tensor | None = None,
        cautious_active_rate: torch.Tensor | None = None,
        hsdp_hash_drift_flag: torch.Tensor | float | None = None,
        step_weight_flip_ratio: torch.Tensor | None = None,
        update_ulp_snr_rho: torch.Tensor | float | None = None,
    ) -> None:
        """Compute and accumulate device-only health metrics with zero `.item()` sync."""
        if not self.enabled:
            return
        kwargs: dict[str, torch.Tensor | float] = {}
        if sub_ulp_update_ratio is not None:
            kwargs["sub_ulp_update_ratio"] = sub_ulp_update_ratio
        if cautious_active_rate is not None:
            kwargs["cautious_active_rate"] = cautious_active_rate
        if hsdp_hash_drift_flag is not None:
            kwargs["hsdp_hash_drift_flag"] = hsdp_hash_drift_flag
        if step_weight_flip_ratio is not None:
            kwargs["step_weight_flip_ratio"] = step_weight_flip_ratio
        if update_ulp_snr_rho is not None:
            kwargs["update_ulp_snr_rho"] = update_ulp_snr_rho
        if m_scale is not None and m_scale.numel() > 0:
            ms_f = m_scale.detach().to(device=self.device, dtype=torch.float32)
            kwargs["m_scale_log_mean"] = torch.log10(torch.clamp(ms_f, min=1e-30)).mean()
        if v_scale is not None and v_scale.numel() > 0:
            vs_f = v_scale.detach().to(device=self.device, dtype=torch.float32)
            kwargs["v_scale_log_mean"] = torch.log10(torch.clamp(vs_f, min=1e-30)).mean()
        if active_mask is not None and active_mask.numel() > 0:
            am_f = active_mask.detach().to(device=self.device, dtype=torch.float32)
            kwargs["cold_expert_skip_ratio"] = 1.0 - am_f.mean()
        if lr_scale is not None:
            ls_f = lr_scale.detach().to(device=self.device, dtype=torch.float32).reshape(())
            kwargs["lagged_clip_triggered"] = (ls_f < 1.0).to(dtype=torch.float32)
            kwargs["nonfinite_step_flag"] = (~torch.isfinite(ls_f)).to(dtype=torch.float32)
        self.record_metrics(step=step, metrics=kwargs)
    def record_update_ulp_snr(
        self,
        update_ulp_snr_rho: torch.Tensor | float,
        *,
        step: int | torch.Tensor | None = None,
        weight: torch.Tensor | float | None = None,
    ) -> None:
        """Accumulate column 11 (`zipsr/update_ulp_snr_rho`) purely on device (zero `.item()`)."""
        self.record_metrics(step=step, update_ulp_snr_rho=update_ulp_snr_rho, weight=weight)
    def latest_update_ulp_snr(self) -> float | None:
        """Return the last flushed coarse-window `zipsr/update_ulp_snr_rho` without device sync."""
        if self.last_flushed_row is None:
            return None
        val = self.last_flushed_row.get("zipsr/update_ulp_snr_rho")
        return None if val is None or val != val else float(val)
    def _emit_from_host_mirror(self) -> list[dict[str, float]]:
        step_ids_list = self._host_step_ids.tolist()
        ring_cpu = self._host_ring
        cnt_cpu = self._host_counts
        candidates: list[tuple[int, int]] = []
        for slot_i, sid in enumerate(step_ids_list):
            if sid >= 0 and sid > self._last_flushed_step:
                candidates.append((int(sid), slot_i))
        candidates.sort(key=lambda pair: pair[0])
        rows: list[dict[str, float]] = []
        for sid, slot_i in candidates:
            vals = (ring_cpu[slot_i] / torch.clamp(cnt_cpu[slot_i], min=1.0)).tolist()
            cnts = cnt_cpu[slot_i].tolist()
            row: dict[str, float] = {"step": float(sid)}
            for col, key in enumerate(MONITOR_METRIC_KEYS):
                row[key] = float(vals[col]) if cnts[col] > 0.0 else float("nan")
            rows.append(row)
            self.last_flushed_row = row
            self._last_flushed_step = sid
            for sink in self.sinks:
                try:
                    sink.emit(row, step=sid)
                except Exception as exc:
                    if getattr(sink, "strict", False):
                        raise
                    if hasattr(sink, "dropped_rows"):
                        sink.dropped_rows = int(sink.dropped_rows) + 1
                    warnings.warn(
                        f"ZipSRMonitor sink {type(sink).__name__}.emit() failed at step={sid} "
                        f"(strict=False, row dropped): {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        return rows
    def _copy_to_host(self, *, non_blocking: bool) -> list[dict[str, float]]:
        emitted: list[dict[str, float]] = []
        if self.device.type in ("cuda", "xpu"):
            mod = get_device_module(self.device)
            if self._pending_event is not None:
                self._pending_event.synchronize()
                emitted.extend(self._emit_from_host_mirror())
                self._pending_event = None
            can_nb = bool(non_blocking and self._host_ring.is_pinned())
            self._host_ring.copy_(self.ring, non_blocking=can_nb)
            self._host_counts.copy_(self.counts, non_blocking=can_nb)
            self._host_step_ids.copy_(self.step_ids, non_blocking=can_nb)
            ev = create_device_event(self.device)
            ev.record(mod.current_stream(self.device))
            if can_nb:
                self._pending_event = ev
                self._flush_count += 1
                self._unflushed_steps = 0
                return emitted
            ev.synchronize()
            emitted.extend(self._emit_from_host_mirror())
            self._flush_count += 1
            self._unflushed_steps = 0
            return emitted
        # CPU (or non-CUDA fallback): synchronous copy directly into preallocated host mirror.
        self._host_ring.copy_(self.ring)
        self._host_counts.copy_(self.counts)
        self._host_step_ids.copy_(self.step_ids)
        emitted.extend(self._emit_from_host_mirror())
        self._flush_count += 1
        self._unflushed_steps = 0
        return emitted
    def maybe_flush(self, step: int, *, force: bool = False) -> list[dict[str, float]]:
        """Flush buffered ring rows every `flush_every` steps (or immediately when `force=True`)."""
        if not self.enabled:
            return []
        if not force and self._unflushed_steps < self.flush_every:
            return []
        return self._copy_to_host(non_blocking=not force)
    def drain(self) -> list[dict[str, float]]:
        """Synchronously flush all pending ring rows and emit them to registered sinks."""
        if not self.enabled:
            return []
        rows = self._copy_to_host(non_blocking=False)
        if self._pending_event is not None:
            self._pending_event.synchronize()
            rows.extend(self._emit_from_host_mirror())
            self._pending_event = None
        return rows
__all__ = [
    "MONITOR_METRIC_KEYS",
    "MONITOR_NUM_METRICS",
    "RLVR_MONITOR_SLOT_ALIASES",
    "CallbackSink",
    "PrometheusOTelSink",
    "WandBSink",
    "ZipSRMonitor",
    "active_monitor_step",
    "begin_opt_monitor",
    "compute_canary_logit_hash",
    "finish_opt_monitor",
    "record_optimizer_step_stats",
]
