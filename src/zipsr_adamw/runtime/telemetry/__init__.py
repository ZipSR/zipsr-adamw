# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-4 runtime telemetry package (schema, sinks, and optimizer hooks)."""
from __future__ import annotations

from .hooks import (
    active_monitor_step,
    begin_opt_monitor,
    finish_opt_monitor,
    record_optimizer_step_stats,
)
from .metrics_schema import (
    MONITOR_METRIC_KEYS,
    MONITOR_NUM_METRICS,
    RLVR_MONITOR_SLOT_ALIASES,
    compute_canary_logit_hash,
)
from .sinks import CallbackSink, PrometheusOTelSink, WandBSink

__all__ = [
    "CallbackSink", "MONITOR_METRIC_KEYS", "MONITOR_NUM_METRICS",
    "PrometheusOTelSink", "RLVR_MONITOR_SLOT_ALIASES", "WandBSink",
    "active_monitor_step", "begin_opt_monitor", "compute_canary_logit_hash",
    "finish_opt_monitor", "record_optimizer_step_stats",
]
