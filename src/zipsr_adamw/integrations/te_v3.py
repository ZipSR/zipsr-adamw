# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Fail-closed TransformerEngine v3 FP8 workspace binding guards (`is_fsdp2` & `2D 32x32`)."""
from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn as nn

from ..runtime.epilogue_plugins import FP8EpilogueTarget

_SEEN_TE_WARNINGS: set[str] = set()


def _warn_te_once(key: str, msg: str) -> None:
    if key not in _SEEN_TE_WARNINGS:
        _SEEN_TE_WARNINGS.add(key)
        warnings.warn(msg, UserWarning, stacklevel=2)


def _unbind_target(target: FP8EpilogueTarget) -> None:
    target.row_data = None
    target.row_scale = None
    target.col_data = None
    target.col_scale = None
    target.swizzle_32_4_4 = False
    target._te_unswizzle_ws = None
    target.invalidate()


def _is_te_2d32_compact_workspace(ws: Any) -> tuple[bool, bool]:
    """Inspect whether a TE workspace uses `2D 32x32` quantization and compact unswizzled scales."""
    is_2d = bool(getattr(getattr(ws, "_quantizer", None), "with_2d_quantization", False))
    is_compact = not bool(getattr(ws, "_with_gemm_swizzled_scales", False))
    return is_2d, is_compact


def _bind_te_workspace(
    mod: nn.Module,
    target: FP8EpilogueTarget,
    *,
    unswizzle_te_scales: bool = False,
    swizzle_te_scales: bool = False,
    allow_pad_zero: bool = True,
) -> bool:
    """Fail-closed TE workspace guard blocking `is_fsdp2=True` and unopted `2D 32x32` layouts."""
    del allow_pad_zero
    if swizzle_te_scales and unswizzle_te_scales:
        raise ValueError("Cannot pass both swizzle_te_scales=True and unswizzle_te_scales=True.")
    if getattr(mod, "is_fsdp2", False):
        _unbind_target(target)
        _warn_te_once(
            "is_fsdp2",
            "TransformerEngine module has is_fsdp2=True; refusing to bind FP8 workspace (fail-closed).",
        )
        return False
    ws_map = getattr(mod, "_fp8_workspaces", None)
    ws = ws_map.get(target.te_workspace_key) if isinstance(ws_map, dict) else None
    if ws is None:
        _unbind_target(target)
        return False
    is_2d, is_compact = _is_te_2d32_compact_workspace(ws)
    if is_2d:
        _unbind_target(target)
        layout = "compact unswizzled" if is_compact else "gemm swizzled"
        _warn_te_once(
            "with_2d_quantization",
            f"TransformerEngine workspace uses with_2d_quantization=True ({layout} 2D 32x32); "
            "refusing to bind FP8 workspace until 2D tile-scale writeback is explicitly enabled.",
        )
        return False
    if bool(getattr(ws, "_with_gemm_swizzled_scales", False)) and not unswizzle_te_scales and not swizzle_te_scales:
        _unbind_target(target)
        _warn_te_once(
            "gemm_swizzled_scales",
            "TransformerEngine workspace has _with_gemm_swizzled_scales=True; refusing to bind linear "
            "MXFP8 scales (pass unswizzle_te_scales=True or swizzle_te_scales=True).",
        )
        return False
    return False


def is_te_module_fp8_bind_allowed(mod: nn.Module) -> bool:
    """Return False for FSDP2-wrapped TE modules that must stay fail-closed."""
    return not bool(getattr(mod, "is_fsdp2", False))


def validate_te_v3_main_grad_alignment(tensor: torch.Tensor, align_bytes: int = 16) -> None:
    """Validate TE v3 `GroupedLinear` `main_grad` 16-byte alignment (`TE#3838`)."""
    if tensor.data_ptr() % int(align_bytes) != 0:
        raise ValueError(f"TE v3 main_grad data_ptr {tensor.data_ptr()} violates {align_bytes}-byte alignment.")


__all__ = [
    "is_te_module_fp8_bind_allowed",
    "validate_te_v3_main_grad_alignment",
]
