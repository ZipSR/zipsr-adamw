# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Modular kernel epilogue helpers package."""
from __future__ import annotations

from .target_ema import (
    _dispatch_target_ema_epilogue,
    _warn_target_ema_fallback,
    launch_zipsr_target_ema_step,
    validate_target_ema_mode,
)

__all__ = [
    "_dispatch_target_ema_epilogue",
    "_warn_target_ema_fallback",
    "launch_zipsr_target_ema_step",
    "validate_target_ema_mode",
]
