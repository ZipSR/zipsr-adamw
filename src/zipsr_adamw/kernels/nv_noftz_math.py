# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Minimal IEEE-754 non-FTZ CUDA PTX math helpers (`FU-W1-NV-NOFTZ`, v0.3.4 non-FMA)."""
from __future__ import annotations
from .backend import _triton_jit, tl
@_triton_jit
def _as_f32(x):
    return tl.where(tl.full((), True, dtype=tl.int1), x, 0.0).to(tl.float32)
@_triton_jit
def nv_div_rn(a, b, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        a_b, b_b = tl.broadcast(_as_f32(a), _as_f32(b))
        return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [a_b, b_b], dtype=tl.float32, is_pure=True, pack=1)
    return tl.div_rn(a, b)
@_triton_jit
def nv_sqrt_rn(x, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        return tl.inline_asm_elementwise("sqrt.rn.f32 $0, $1;", "=f,f", [_as_f32(x)], dtype=tl.float32, is_pure=True, pack=1)
    xf = _as_f32(x)
    is_sub = (xf > 0.0) & (xf < 1.1754943508222875e-38)
    r = tl.sqrt_rn(tl.where(is_sub, xf * 16777216.0, xf))
    return tl.where(is_sub, r * 0.000244140625, r)
@_triton_jit
def nv_floor(x, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        return tl.inline_asm_elementwise("cvt.rmi.f32.f32 $0, $1;", "=f,f", [_as_f32(x)], dtype=tl.float32, is_pure=True, pack=1)
    return tl.floor(x)
@_triton_jit
def nv_ceil(x, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        return tl.inline_asm_elementwise("cvt.rpi.f32.f32 $0, $1;", "=f,f", [_as_f32(x)], dtype=tl.float32, is_pure=True, pack=1)
    return tl.ceil(x)
@_triton_jit
def nv_mul_rn(a, b, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        a_b, b_b = tl.broadcast(_as_f32(a), _as_f32(b))
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a_b, b_b], dtype=tl.float32, is_pure=True, pack=1)
    return a * b
@_triton_jit
def nv_add_rn(a, b, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        a_b, b_b = tl.broadcast(_as_f32(a), _as_f32(b))
        return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a_b, b_b], dtype=tl.float32, is_pure=True, pack=1)
    return a + b
@_triton_jit
def nv_sub_rn(a, b, NV_NOFTZ_PTX: tl.constexpr = False):
    if NV_NOFTZ_PTX:
        a_b, b_b = tl.broadcast(_as_f32(a), _as_f32(b))
        return tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [a_b, b_b], dtype=tl.float32, is_pure=True, pack=1)
    return a - b
__all__ = ["nv_add_rn", "nv_ceil", "nv_div_rn", "nv_floor", "nv_mul_rn", "nv_sqrt_rn", "nv_sub_rn"]
