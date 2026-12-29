# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Modular multi-tensor dispatch helpers package."""
from __future__ import annotations

from .mt_flush import (
    enqueue_mt_if_eligible,
    flush_mt_buckets,
)

__all__ = ["enqueue_mt_if_eligible", "flush_mt_buckets"]
