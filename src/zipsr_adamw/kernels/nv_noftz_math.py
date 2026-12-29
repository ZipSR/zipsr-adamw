# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Minimal IEEE-754 non-FTZ CUDA PTX math helpers for Triton < 3.8 fallback (`FU-W1-NV-NOFTZ`)."""

from __future__ import annotations

from .backend import _triton_jit, tl


@_triton_jit
def _as_f32(x):
    return tl.where(tl.full((), True, dtype=tl.int1), x, 0.0).to(tl.float32)


@_triton_jit
def nv_div_rn(a, b, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        a_b, b_b = tl.broadcast(_as_f32(a), _as_f32(b))
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;", "=f,f,f", [a_b, b_b], dtype=tl.float32, is_pure=True, pack=1
        )
    return tl.div_rn(a, b)


@_triton_jit
def nv_sqrt_rn(x, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        return tl.inline_asm_elementwise(
            "sqrt.rn.f32 $0, $1;", "=f,f", [_as_f32(x)], dtype=tl.float32, is_pure=True, pack=1
        )
    return tl.sqrt_rn(x)


@_triton_jit
def nv_floor(x, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        return tl.inline_asm_elementwise(
            "cvt.rmi.f32.f32 $0, $1;", "=f,f", [_as_f32(x)], dtype=tl.float32, is_pure=True, pack=1
        )
    return tl.floor(x)


@_triton_jit
def nv_ceil(x, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        return tl.inline_asm_elementwise(
            "cvt.rpi.f32.f32 $0, $1;", "=f,f", [_as_f32(x)], dtype=tl.float32, is_pure=True, pack=1
        )
    return tl.ceil(x)


__all__ = ["nv_ceil", "nv_div_rn", "nv_floor", "nv_sqrt_rn"]
