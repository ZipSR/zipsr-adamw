# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Command-line utilities for `zipsr-adamw`."""
from __future__ import annotations
from typing import Any
__all__ = ["convert_main"]
def __getattr__(name: str) -> Any:
    if name == "convert_main":
        from .convert import main as convert_main
        return convert_main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
def __dir__() -> list[str]:
    return sorted(__all__)
