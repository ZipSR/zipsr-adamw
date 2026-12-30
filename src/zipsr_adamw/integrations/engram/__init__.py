# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lazy exports for Layer-3 `Dual-Engram x LoopCD` (`feat/v030-engram-tier1`)."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "DualEndEngramGate", "DualEngramTable", "Dory2Adapter", "HuginnAdapter",
    "OuroAdapter", "ThinkLoopWatchdog", "audit_and_patch_dory2_chat_template",
    "clamp_delta_tv_fp32", "compute_engram_slots", "export_engram_dual_v1",
    "loopcd_apple_hidden", "loopcd_apple_logits", "loopcd_postech_logits",
    "read_engram_dual_v1",
]

_MAP: dict[str, tuple[str, ...]] = {
    ".hash_slots": ("compute_engram_slots",),
    ".dual_engram": ("DualEngramTable",),
    ".dual_hooks": ("DualEndEngramGate",),
    ".loopcd": ("Dory2Adapter", "HuginnAdapter", "OuroAdapter", "loopcd_apple_hidden", "loopcd_apple_logits", "loopcd_postech_logits"),
    ".loopcd_guards": ("ThinkLoopWatchdog", "audit_and_patch_dory2_chat_template", "clamp_delta_tv_fp32"),
    ".wire_io": ("export_engram_dual_v1", "read_engram_dual_v1"),
}


def __getattr__(name: str) -> Any:
    for mod_name, symbols in _MAP.items():
        if name in symbols:
            val = getattr(importlib.import_module(mod_name, __name__), name)
            globals()[name] = val
            return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
