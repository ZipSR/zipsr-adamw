# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-4 telemetry sinks (`CallbackSink`, `WandBSink`, `PrometheusOTelSink`)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _is_rocm_build() -> bool:
    return getattr(torch.version, "hip", None) is not None
class CallbackSink:
    """Invoke a user callback `fn(row, step=step_id)` for each flushed telemetry row."""
    def __init__(self, fn: Callable[..., Any]) -> None:
        if not callable(fn):
            raise TypeError(f"CallbackSink expects a callable, got {type(fn).__name__}")
        self.fn = fn
    def emit(self, row: dict[str, float], step: int) -> None:
        self.fn(row, step=step)
class WandBSink:
    """Lazy Weights & Biases sink (`import wandb` runs inside `emit()` only)."""
    def __init__(
        self,
        project: str | None = None,
        *,
        prefix: str = "",
        strict: bool = False,
        **init_kwargs: Any,
    ) -> None:
        self.project = project
        self.prefix = str(prefix)
        self.strict = bool(strict)
        self.init_kwargs = dict(init_kwargs)
        self.dropped_rows: int = 0
        self.emitted_rows: int = 0
    def emit(self, row: dict[str, float], step: int) -> None:
        try:
            import wandb
        except ImportError:
            self.dropped_rows += 1
            if self.strict:
                raise
            return
        if self.project is not None and getattr(wandb, "run", None) is None:
            wandb.init(project=self.project, **self.init_kwargs)
        payload = {f"{self.prefix}{k}": float(v) for k, v in row.items() if k != "step"}
        wandb.log(payload, step=int(step))
        self.emitted_rows += 1
class PrometheusOTelSink:
    """Lazy Prometheus / OpenTelemetry sink (zero top-level framework imports)."""
    def __init__(
        self,
        namespace: str = "zipsr",
        *,
        mode: str = "auto",
        strict: bool = False,
    ) -> None:
        if mode not in ("auto", "prometheus", "otel"):
            raise ValueError(
                f"PrometheusOTelSink mode must be 'auto', 'prometheus', or 'otel', got {mode!r}"
            )
        self.namespace = str(namespace)
        self.mode = mode
        self.strict = bool(strict)
        self.last_values: dict[str, float] = {}
        self.dropped_rows: int = 0
        self.emitted_rows: int = 0
        self.active_backend: str | None = None
        self._prom_gauges: dict[str, Any] = {}
        self._otel_meter: Any = None
        self._otel_gauges: dict[str, Any] = {}
    def _metric_name(self, key: str) -> str:
        short = key.split("/", 1)[1] if "/" in key else key
        return f"{self.namespace}_{short}" if self.namespace else short
    def _try_emit_prometheus(self, row: dict[str, float]) -> bool:
        try:
            import prometheus_client
        except ImportError:
            return False
        gauge_cls = prometheus_client.Gauge
        for key, val in row.items():
            if key == "step":
                continue
            mname = self._metric_name(key)
            g = self._prom_gauges.get(mname)
            if g is None:
                g = gauge_cls(mname, f"ZipSR telemetry metric {key}")
                self._prom_gauges[mname] = g
            g.set(float(val))
        self.active_backend = "prometheus"
        return True
    def _try_emit_otel(self, row: dict[str, float]) -> bool:
        try:
            import opentelemetry.metrics as otel_metrics
        except ImportError:
            return False
        if self._otel_meter is None:
            self._otel_meter = otel_metrics.get_meter(self.namespace or "zipsr")
        for key, val in row.items():
            if key == "step":
                continue
            mname = self._metric_name(key)
            if hasattr(self._otel_meter, "create_gauge"):
                g = self._otel_gauges.get(mname)
                if g is None:
                    g = self._otel_meter.create_gauge(mname)
                    self._otel_gauges[mname] = g
                g.set(float(val))
            elif mname not in self._otel_gauges and hasattr(
                self._otel_meter, "create_observable_gauge"
            ):
                def _make_cb(metric_key: str) -> Callable[[Any], Any]:
                    def _cb(_options: Any) -> list[Any]:
                        return [otel_metrics.Observation(self.last_values.get(metric_key, 0.0))]
                    return _cb
                self._otel_gauges[mname] = self._otel_meter.create_observable_gauge(
                    mname, callbacks=[_make_cb(key)]
                )
        self.active_backend = "otel"
        return True
    def emit(self, row: dict[str, float], step: int) -> None:
        del step
        for key, val in row.items():
            if key != "step":
                self.last_values[key] = float(val)
        emitted = False
        if self.mode in ("auto", "prometheus"):
            emitted = self._try_emit_prometheus(row)
        if not emitted and self.mode in ("auto", "otel"):
            emitted = self._try_emit_otel(row)
        if emitted:
            self.emitted_rows += 1
            return
        self.dropped_rows += 1
        if self.strict:
            raise ImportError(
                f"PrometheusOTelSink(mode={self.mode!r}, strict=True) could not import "
                "prometheus_client or opentelemetry.metrics."
            )
