# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-dependency duck-typed telemetry sinks and `ZipSRTelemetryCallback`."""
from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..monitor import ZipSRMonitor
from ..sync.checkpoint_io import _validate_safe_path


def _clean_finite_payload(row: dict[str, Any], prefix: str, *, keep_none: bool) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, val in row.items():
        if key == "step":
            continue
        fval = float(val)
        if math.isfinite(fval):
            out[f"{prefix}{key}"] = fval
        elif keep_none:
            out[f"{prefix}{key}"] = None
    return out


class DuckLogSink:
    """Zero-dep sink calling `target.log(payload, step=int(step))` without `commit=`."""

    def __init__(
        self,
        target: Any,
        *,
        prefix: str = "",
        owns_handle: bool = False,
        strict: bool = False,
    ) -> None:
        log_fn = getattr(target, "log", None)
        if not callable(log_fn):
            raise TypeError(f"DuckLogSink expects an object with callable .log(), got {type(target).__name__}")
        self.target = target
        self.prefix = str(prefix)
        self.owns_handle = bool(owns_handle)
        self.strict = bool(strict)
        self.emitted_rows: int = 0
        self.dropped_rows: int = 0

    def emit(self, row: dict[str, float], step: int) -> None:
        payload = _clean_finite_payload(row, self.prefix, keep_none=False)
        if not payload:
            return
        self.target.log(payload, step=int(step))
        self.emitted_rows += 1

    def close(self) -> None:
        if not self.owns_handle:
            return
        fin = getattr(self.target, "finish", None)
        if callable(fin):
            fin()


class TensorBoardSink:
    """Zero-dep sink filtering non-finite scalars for `SummaryWriter.add_scalar`."""

    def __init__(
        self,
        writer: Any,
        *,
        prefix: str = "",
        owns_handle: bool = False,
        strict: bool = False,
    ) -> None:
        add_fn = getattr(writer, "add_scalar", None)
        if not callable(add_fn):
            raise TypeError(f"TensorBoardSink expects callable .add_scalar(), got {type(writer).__name__}")
        self.writer = writer
        self.prefix = str(prefix)
        self.owns_handle = bool(owns_handle)
        self.strict = bool(strict)
        self.emitted_rows: int = 0
        self.dropped_rows: int = 0

    def emit(self, row: dict[str, float], step: int) -> None:
        payload = _clean_finite_payload(row, self.prefix, keep_none=False)
        step_i = int(step)
        for key, val in payload.items():
            if val is not None:
                self.writer.add_scalar(key, float(val), global_step=step_i)
        flush_fn = getattr(self.writer, "flush", None)
        if callable(flush_fn):
            flush_fn()
        if payload:
            self.emitted_rows += 1

    def close(self) -> None:
        if not self.owns_handle:
            return
        close_fn = getattr(self.writer, "close", None)
        if callable(close_fn):
            close_fn()


class JsonlSink:
    """Strict RFC 8259 JSONL telemetry sink protected by `_validate_safe_path`."""

    def __init__(
        self,
        path: str | Path,
        *,
        prefix: str = "",
        fsync_on_close: bool = True,
        strict: bool = False,
    ) -> None:
        self.path = _validate_safe_path(Path(path), "telemetry_jsonl")
        self.prefix = str(prefix)
        self.fsync_on_close = bool(fsync_on_close)
        self.strict = bool(strict)
        self.emitted_rows: int = 0
        self.dropped_rows: int = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def emit(self, row: dict[str, float], step: int) -> None:
        record: dict[str, Any] = {"step": int(step)}
        record.update(_clean_finite_payload(row, self.prefix, keep_none=True))
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        self._fh.write(line + "\n")
        self._fh.flush()
        self.emitted_rows += 1

    def close(self) -> None:
        if self._fh.closed:
            return
        self._fh.flush()
        if self.fsync_on_close:
            os.fsync(self._fh.fileno())
        self._fh.close()


from ..core.primitives import get_device_module, is_xpu_available


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(cap_fn()) if callable(cap_fn) else False


def _sample_vram_counters(device: torch.device, *, mod: Any = None) -> dict[str, float]:
    dev_mod = mod
    if dev_mod is None:
        if device.type == "cuda" and torch.cuda.is_available():
            dev_mod = torch.cuda
        elif device.type == "xpu" and is_xpu_available():
            dev_mod = get_device_module(device)
    if dev_mod is None:
        return {
            "zipsr/vram_allocated_bytes": 0.0,
            "zipsr/vram_max_allocated_bytes": 0.0,
            "zipsr/vram_reserved_bytes": 0.0,
            "zipsr/vram_max_reserved_bytes": 0.0,
        }
    return {
        "zipsr/vram_allocated_bytes": float(dev_mod.memory_allocated(device)),
        "zipsr/vram_max_allocated_bytes": float(dev_mod.max_memory_allocated(device)),
        "zipsr/vram_reserved_bytes": float(dev_mod.memory_reserved(device)),
        "zipsr/vram_max_reserved_bytes": float(dev_mod.max_memory_reserved(device)),
    }


def _compute_sample_w_rms(model: nn.Module | None) -> float | None:
    if model is None:
        return None
    for param in model.parameters():
        if param.ndim == 2 and param.numel() > 0:
            data = param.detach().to(dtype=torch.float32)
            return float(torch.sqrt(torch.mean(data * data)).item())
    return None


class ZipSRTelemetryCallback:
    """HF `TrainerCallback`-compatible observer with zero per-step `.item()` sync."""

    def __init__(
        self,
        sinks: Iterable[Any] = (),
        *,
        monitor: ZipSRMonitor | None = None,
        device: torch.device | str = "cpu",
        flush_every: int = 50,
        w_rms_every: int = 100,
        fallback_sink: Any | None = None,
    ) -> None:
        if int(flush_every) < 1:
            raise ValueError(f"flush_every must be >= 1, got {flush_every}")
        if int(w_rms_every) < 100:
            raise ValueError(f"w_rms_every must be >= 100, got {w_rms_every}")
        self.device = torch.device(device)
        self.flush_every = int(flush_every)
        self.w_rms_every = int(w_rms_every)
        self.sinks: list[Any] = list(sinks)
        self.fallback_sink = fallback_sink
        self.monitor = monitor if monitor is not None else ZipSRMonitor(device=self.device, flush_every=self.flush_every)
        self.alg1_latch_state: int = 0

    def _emit_to_sinks(self, row: dict[str, float], step: int) -> None:
        for sink in self.sinks:
            try:
                sink.emit(row, step=step)
            except Exception as exc:
                if hasattr(sink, "dropped_rows"):
                    sink.dropped_rows = int(sink.dropped_rows) + 1
                warnings.warn(
                    f"ZipSRTelemetryCallback sink {type(sink).__name__} failed at step={step}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                if self.fallback_sink is not None:
                    self.fallback_sink.emit(row, step=step)

    def set_alg1_latch_state(self, state: int) -> None:
        val = int(state)
        if val not in (0, 1, 2):
            raise ValueError(f"alg1_latch_state must be 0, 1, or 2; got {state}")
        self.alg1_latch_state = val

    def _flush_boundary(self, step: int, model: nn.Module | None, *, force: bool) -> list[dict[str, float]]:
        rows = self.monitor.drain() if force else self.monitor.maybe_flush(step, force=False)
        merged = dict(rows[-1]) if rows else {"step": float(step)}
        merged["zipsr/alg1_latch_state"] = float(self.alg1_latch_state)
        merged.update(_sample_vram_counters(self.device))
        if step > 0 and step % self.w_rms_every == 0:
            w_rms = _compute_sample_w_rms(model)
            if w_rms is not None:
                merged["zipsr/w_rms"] = w_rms
        self._emit_to_sinks(merged, step=step)
        return [merged]

    def step_end(
        self,
        step: int,
        *,
        model: nn.Module | None = None,
        scale_upshift_rate: float | None = None,
        force_flush: bool = False,
    ) -> list[dict[str, float]]:
        """Record step boundary without calling `.item()` on the hot path."""
        if _is_graph_capturing(self.device):
            return []
        if not force_flush and (int(step) <= 0 or int(step) % self.flush_every != 0):
            return []
        rows = self._flush_boundary(int(step), model, force=force_flush)
        if scale_upshift_rate is not None and rows:
            rows[-1]["zipsr/scale_upshift_rate"] = float(scale_upshift_rate)
        return rows

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        step = int(getattr(state, "global_step", 0))
        self.step_end(step, model=kwargs.get("model"))
        return control

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        if logs and "zipsr/alg1_latch_state" in logs:
            self.set_alg1_latch_state(int(logs["zipsr/alg1_latch_state"]))
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        step = int(getattr(state, "global_step", 0))
        self.step_end(step, model=kwargs.get("model"), force_flush=True)
        for sink in self.sinks:
            close_fn = getattr(sink, "close", None)
            if callable(close_fn):
                close_fn()
        return control


__all__ = [
    "DuckLogSink",
    "JsonlSink",
    "TensorBoardSink",
    "ZipSRTelemetryCallback",
]
