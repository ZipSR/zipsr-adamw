# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Single-source 3-silicon upper-triangle symmetric SYRK Triton kernel (`V032-ALG-2`).

Clean-room Apache-2.0 port of the 1D upper-triangle tile mapping from
`zipsr-mlx@574271cf7735` (`src/zipsr_mlx/kernels/zipsr_metal_ext.metal:160-177`,
`decode_upper_tile`). Single FP32 accumulation per off-diagonal tile mirrors
both `G[r, c]` and `G[c, r]` for bitwise `G == G.transpose(-1, -2)`.
"""
from __future__ import annotations

import ast
import math
import os
import re
from collections.abc import Sequence
from typing import Any

import torch

from ..core.primitives import is_triton_device
from ..kernels.backend import TRITON_ZIPSR_AVAILABLE, _triton_jit, tl, triton, triton_launch_kwargs
from ..kernels.backend_profile import _detect_hip_family
from ..kernels.dispatch_mt import _ptr_to_i64

VALID_SYRK_MODES: tuple[str, ...] = ("auto", "syrk", "matmul")
SYRK_CROSSOVER_MIN_S_BY_FAMILY: dict[str, int] = {
    "cuda": 2048,
    "rocm": 2048,
    "rocm_cdna3": 4096,
    "rocm_cdna4": 4096,
    "xpu": 1 << 30,
    "cpu": 1 << 30,
}
_SYRK_DEFAULT_BM: int = 64
_SYRK_DEFAULT_BK: int = 32
_IR_FORBIDDEN_ASSERT_RE = re.compile(r"\b(?:tt\.assert|triton\.language\.device_assert|tl\.device_assert|gpu\.barrier|llvm\.nvvm\.barrier0)\b")


def upper_triangle_tile_count(n_tiles: int) -> int:
    """Return number of upper-triangle (including diagonal) tiles `T * (T + 1) // 2`."""
    t = int(n_tiles)
    if t < 1:
        raise ValueError(f"n_tiles must be >= 1, got {t}")
    return (t * (t + 1)) // 2


def decode_upper_tile(idx: int, n_tiles: int) -> tuple[int, int]:
    """Decode linear 1D index `idx` into upper-triangle `(r, c)` with `0 <= r <= c < n_tiles`."""
    t = int(n_tiles)
    if t < 1:
        raise ValueError(f"n_tiles must be >= 1, got {t}")
    total = (t * (t + 1)) // 2
    i = int(idx)
    if i < 0 or i >= total:
        raise ValueError(f"idx={i} out of range [0, {total}) for n_tiles={t}")
    b = 2.0 * float(t) + 1.0
    disc = max(b * b - 8.0 * float(i), 0.0)
    r = int(max(0.0, math.floor((b - math.sqrt(disc)) * 0.5)))
    if r >= t:
        r = t - 1
    while r > 0 and (r * t - (r * (r - 1)) // 2) > i:
        r -= 1
    while r + 1 < t and ((r + 1) * t - ((r + 1) * r) // 2) <= i:
        r += 1
    row_start = r * t - (r * (r - 1)) // 2
    return r, r + (i - row_start)


def resolve_syrk_mode(mode: str | None = None) -> str:
    """Resolve `ZIPSR_MUON_SYRK_MODE` (`auto`, `syrk`, or `matmul`), fail-closed."""
    raw = os.environ.get("ZIPSR_MUON_SYRK_MODE", "auto") if mode is None else mode
    val = str(raw).strip().lower()
    if val not in VALID_SYRK_MODES:
        raise ValueError(f"Unsupported ZIPSR_MUON_SYRK_MODE={raw!r}; expected one of {VALID_SYRK_MODES}.")
    return val


def _detect_silicon_family(dev: torch.device) -> str:
    if dev.type == "xpu":
        return "xpu"
    if dev.type != "cuda":
        return "cpu"
    if getattr(torch.version, "hip", None) is None:
        return "cuda"
    hip_fam = _detect_hip_family(dev)
    return f"rocm_{hip_fam}" if hip_fam in ("cdna3", "cdna4") else "rocm"


def should_use_triton_syrk(
    x: torch.Tensor,
    *,
    tall: bool = False,
    mode: str | None = None,
    force_available: bool | None = None,
    device_family: str | None = None,
) -> bool:
    """Gate whether to dispatch Triton upper-triangle SYRK vs `torch.bmm`."""
    eff_mode = resolve_syrk_mode(mode)
    if eff_mode == "matmul" or x.ndim != 3 or x.dtype not in (torch.bfloat16, torch.float32):
        return False
    avail = TRITON_ZIPSR_AVAILABLE if force_available is None else bool(force_available)
    if not avail:
        return False
    dev = x.device
    fam = _detect_silicon_family(dev) if device_family is None else str(device_family).lower()
    if fam == "cpu" or (force_available is None and not is_triton_device(dev)):
        return False
    if eff_mode == "syrk":
        return True
    m_dim, n_dim = int(x.shape[1]), int(x.shape[2])
    s_dim, k_dim = (n_dim, m_dim) if tall else (m_dim, n_dim)
    min_s = SYRK_CROSSOVER_MIN_S_BY_FAMILY.get(fam, SYRK_CROSSOVER_MIN_S_BY_FAMILY["cuda"])
    enforce_aspect = fam in ("cuda", "rocm_cdna3", "rocm_cdna4")
    return s_dim >= min_s and k_dim >= 64 and ((not enforce_aspect) or k_dim <= 2 * s_dim)


@_triton_jit
def _decode_upper_tile_triton(idx, n_tiles):
    t_f = n_tiles.to(tl.float32)
    b = 2.0 * t_f + 1.0
    disc = tl.maximum(b * b - 8.0 * idx.to(tl.float32), 0.0)
    r_f = tl.maximum(0.0, tl.floor((b - tl.sqrt(disc)) * 0.5))
    r = r_f.to(tl.int64)
    r = tl.minimum(r, n_tiles - 1)
    while (r > 0) & ((r * n_tiles - (r * (r - 1)) // 2) > idx):
        r = r - 1
    while (r + 1 < n_tiles) & (((r + 1) * n_tiles - ((r + 1) * r) // 2) <= idx):
        r = r + 1
    row_start = r * n_tiles - (r * (r - 1)) // 2
    return r, r + (idx - row_start)


@_triton_jit
def _syrk_dot_and_mirror(
    x_base_ptr, g_base_ptr, m_dim, n_dim, s_dim, k_dim, tr, tc,
    TALL: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    offs_m = tl.arange(0, BM).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    r_idx = tr * BM + offs_m
    c_idx = tc * BM + offs_m
    r_ok = r_idx < s_dim
    c_ok = c_idx < s_dim
    acc = tl.zeros([BM, BM], dtype=tl.float32)
    for k0 in range(0, k_dim, BK):
        ks = k0 + offs_k
        k_ok = ks < k_dim
        if TALL:
            a_off = ks[None, :] * n_dim + r_idx[:, None]
            b_off = ks[None, :] * n_dim + c_idx[:, None]
        else:
            a_off = r_idx[:, None] * n_dim + ks[None, :]
            b_off = c_idx[:, None] * n_dim + ks[None, :]
        a_tile = tl.load(x_base_ptr + a_off, mask=r_ok[:, None] & k_ok[None, :], other=0.0)
        b_tile = a_tile if tr == tc else tl.load(x_base_ptr + b_off, mask=c_ok[:, None] & k_ok[None, :], other=0.0)
        acc = tl.dot(a_tile, tl.trans(b_tile), acc=acc)
    out_val = acc.to(g_base_ptr.dtype.element_ty)
    rc_mask = r_ok[:, None] & c_ok[None, :]
    if tr == tc:
        tl.store(g_base_ptr + r_idx[:, None] * s_dim + c_idx[None, :], out_val, mask=rc_mask & (r_idx[:, None] <= c_idx[None, :]))
        tl.store(g_base_ptr + c_idx[None, :] * s_dim + r_idx[:, None], out_val, mask=rc_mask & (r_idx[:, None] < c_idx[None, :]))
    else:
        tl.store(g_base_ptr + r_idx[:, None] * s_dim + c_idx[None, :], out_val, mask=rc_mask)
        tl.store(g_base_ptr + c_idx[None, :] * s_dim + r_idx[:, None], out_val, mask=rc_mask)


@_triton_jit
def _syrk_upper_tri_kernel(
    x_ptr, g_ptr, m_dim, n_dim, s_dim, k_dim, n_tiles,
    TALL: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nt64 = tl.zeros((), dtype=tl.int64) + n_tiles
    m64 = tl.zeros((), dtype=tl.int64) + m_dim
    n64 = tl.zeros((), dtype=tl.int64) + n_dim
    s64 = tl.zeros((), dtype=tl.int64) + s_dim
    k64 = tl.zeros((), dtype=tl.int64) + k_dim
    tri = (nt64 * (nt64 + 1)) // 2
    b_idx = pid // tri
    tile_idx = pid - b_idx * tri
    tr, tc = _decode_upper_tile_triton(tile_idx, nt64)
    _syrk_dot_and_mirror(
        x_ptr + b_idx * m64 * n64, g_ptr + b_idx * s64 * s64,
        m64, n64, s64, k64, tr, tc, TALL=TALL, BM=BM, BK=BK,
    )


@_triton_jit
def _syrk_batched_varlen_kernel(
    x_ptrs_i64, g_ptrs_i64, m_dims, n_dims, tile_prefix, n_mats,
    TALL: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nm64 = tl.zeros((), dtype=tl.int64) + n_mats
    lo = tl.zeros((), dtype=tl.int64)
    hi = nm64
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if tl.load(tile_prefix + mid) <= pid:
            lo = mid
        else:
            hi = mid
    start_tile = tl.load(tile_prefix + lo)
    local_idx = pid - start_tile
    m64 = tl.load(m_dims + lo).to(tl.int64)
    n64 = tl.load(n_dims + lo).to(tl.int64)
    s64 = n64 if TALL else m64
    k64 = m64 if TALL else n64
    nt64 = (s64 + BM - 1) // BM
    tr, tc = _decode_upper_tile_triton(local_idx, nt64)
    x_p = tl.load(x_ptrs_i64 + lo).to(tl.uint64).to(tl.pointer_type(tl.bfloat16))
    g_p = tl.load(g_ptrs_i64 + lo).to(tl.uint64).to(tl.pointer_type(tl.bfloat16))
    _syrk_dot_and_mirror(x_p, g_p, m64, n64, s64, k64, tr, tc, TALL=TALL, BM=BM, BK=BK)


def _check_non_aliasing(src: torch.Tensor, dst: torch.Tensor, label: str) -> None:
    if src.device != dst.device or src.numel() == 0 or dst.numel() == 0:
        return
    if src.untyped_storage().data_ptr() != dst.untyped_storage().data_ptr():
        return
    a0 = src.storage_offset() * src.element_size()
    b0 = dst.storage_offset() * dst.element_size()
    a1 = a0 + src.numel() * src.element_size()
    b1 = b0 + dst.numel() * dst.element_size()
    if a0 < b1 and b0 < a1:
        raise ValueError(f"{label}: output tensor must not alias input storage.")


def syrk_ref_symmetric(
    x: torch.Tensor, *, tall: bool = False, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Bitwise-symmetric PyTorch reference for `X^T X` (`tall=True`) or `X X^T`."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, M, N], got shape {tuple(x.shape)}")
    s_dim = int(x.shape[2] if tall else x.shape[1])
    if out is None:
        g = torch.empty((int(x.shape[0]), s_dim, s_dim), dtype=x.dtype, device=x.device)
    else:
        _check_non_aliasing(x, out, "syrk_ref_symmetric")
        g = out
    lhs, rhs = (x.transpose(1, 2), x) if tall else (x, x.transpose(1, 2))
    torch.bmm(lhs, rhs, out=g)
    tri_u = torch.triu(g)
    g.copy_(tri_u + torch.triu(g, diagonal=1).transpose(1, 2))
    return g


def _syrk_launch_kwargs(
    dev: torch.device, *, num_warps: int | None, grf_mode: str | None, kernel_fn: Any
) -> dict[str, Any]:
    is_gpu_auto = num_warps is None and _detect_silicon_family(dev) in ("rocm", "rocm_cdna3", "rocm_cdna4", "cuda")
    return triton_launch_kwargs(
        dev,
        num_warps=(8 if is_gpu_auto else num_warps),
        num_stages=(1 if is_gpu_auto else None),
        grf_mode=grf_mode,
        kernel_fn=kernel_fn,
    )


def syrk_gram(
    x: torch.Tensor,
    *,
    tall: bool = False,
    mode: str | None = None,
    out: torch.Tensor | None = None,
    num_warps: int | None = None,
    grf_mode: str | None = None,
) -> torch.Tensor:
    """Compute Gram matrix via 1D upper-triangle Triton SYRK or `torch.bmm` fallback."""
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, M, N], got shape {tuple(x.shape)}")
    eff_mode = resolve_syrk_mode(mode)
    s_dim = int(x.shape[2] if tall else x.shape[1])
    if out is not None:
        _check_non_aliasing(x, out, "syrk_gram")
    if int(x.shape[0]) == 0 or s_dim == 0:
        return torch.empty((int(x.shape[0]), s_dim, s_dim), dtype=x.dtype, device=x.device) if out is None else out
    if should_use_triton_syrk(x, tall=tall, mode=eff_mode) and x.is_contiguous() and (out is None or out.is_contiguous()):
        g = torch.empty((int(x.shape[0]), s_dim, s_dim), dtype=x.dtype, device=x.device) if out is None else out
        n_tiles = triton.cdiv(s_dim, _SYRK_DEFAULT_BM)
        _syrk_upper_tri_kernel[(int(x.shape[0]) * upper_triangle_tile_count(n_tiles),)](
            x, g, int(x.shape[1]), int(x.shape[2]), s_dim, int(x.shape[1] if tall else x.shape[2]), n_tiles,
            TALL=bool(tall), BM=_SYRK_DEFAULT_BM, BK=_SYRK_DEFAULT_BK, debug=False,
            **_syrk_launch_kwargs(x.device, num_warps=num_warps, grf_mode=grf_mode, kernel_fn=_syrk_upper_tri_kernel),
        )
        return g
    if eff_mode == "syrk":
        return syrk_ref_symmetric(x, tall=tall, out=out)
    lhs, rhs = (x.transpose(1, 2), x) if tall else (x, x.transpose(1, 2))
    return torch.bmm(lhs, rhs) if out is None else torch.bmm(lhs, rhs, out=out)


def pack_varlen_syrk_descriptors(
    mats: Sequence[torch.Tensor],
    out_bufs: Sequence[torch.Tensor],
    *,
    tall: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack `int64` varlen SYRK descriptors via `_ptr_to_i64` (Level-Zero `>= 2^63` safe)."""
    if len(mats) != len(out_bufs) or not mats:
        raise ValueError("mats and out_bufs must be non-empty and have matching lengths.")
    x_ptrs: list[int] = []
    g_ptrs: list[int] = []
    ms: list[int] = []
    ns: list[int] = []
    prefix: list[int] = [0]
    for m_t, g_t in zip(mats, out_bufs, strict=True):
        if m_t.ndim != 2 or g_t.ndim != 2:
            raise ValueError("varlen SYRK expects 2D matrices.")
        _check_non_aliasing(m_t, g_t, "pack_varlen_syrk_descriptors")
        x_ptrs.append(_ptr_to_i64(m_t.data_ptr()))
        g_ptrs.append(_ptr_to_i64(g_t.data_ptr()))
        ms.append(int(m_t.shape[0]))
        ns.append(int(m_t.shape[1]))
        prefix.append(prefix[-1] + upper_triangle_tile_count((int(m_t.shape[1] if tall else m_t.shape[0]) + _SYRK_DEFAULT_BM - 1) // _SYRK_DEFAULT_BM))
    return {
        "x_ptrs_i64": torch.tensor(x_ptrs, dtype=torch.int64, device=mats[0].device),
        "g_ptrs_i64": torch.tensor(g_ptrs, dtype=torch.int64, device=mats[0].device),
        "m_dims": torch.tensor(ms, dtype=torch.int64, device=mats[0].device),
        "n_dims": torch.tensor(ns, dtype=torch.int64, device=mats[0].device),
        "tile_prefix": torch.tensor(prefix, dtype=torch.int64, device=mats[0].device),
    }


def zipsr_syrk_batched_varlen(
    mats: Sequence[torch.Tensor],
    *,
    tall: bool = False,
    out_bufs: Sequence[torch.Tensor] | None = None,
    mode: str | None = None,
    num_warps: int | None = None,
    grf_mode: str | None = None,
) -> list[torch.Tensor]:
    """Compute batched variable-length symmetric Grams with Level-Zero safe `int64` descriptors."""
    if not mats:
        return []
    outs = (
        list(out_bufs)
        if out_bufs is not None
        else [
            torch.empty(
                (int(m.shape[1] if tall else m.shape[0]), int(m.shape[1] if tall else m.shape[0])),
                dtype=m.dtype, device=m.device,
            )
            for m in mats
        ]
    )
    eff_mode = resolve_syrk_mode(mode)
    can_triton = (
        eff_mode != "matmul"
        and TRITON_ZIPSR_AVAILABLE
        and is_triton_device(mats[0].device)
        and (eff_mode == "syrk" or all(should_use_triton_syrk(m.unsqueeze(0), tall=tall, mode=eff_mode) for m in mats))
        and all(m.dtype == torch.bfloat16 and g.dtype == torch.bfloat16 and m.is_contiguous() and g.is_contiguous() for m, g in zip(mats, outs, strict=True))
    )
    if can_triton:
        desc = pack_varlen_syrk_descriptors(mats, outs, tall=tall)
        total_tiles = int(desc["tile_prefix"][-1].item())
        lkw = _syrk_launch_kwargs(mats[0].device, num_warps=num_warps, grf_mode=grf_mode, kernel_fn=_syrk_batched_varlen_kernel)
        _syrk_batched_varlen_kernel[(total_tiles,)](
            desc["x_ptrs_i64"], desc["g_ptrs_i64"], desc["m_dims"], desc["n_dims"], desc["tile_prefix"],
            len(mats), TALL=bool(tall), BM=_SYRK_DEFAULT_BM, BK=_SYRK_DEFAULT_BK, debug=False, **lkw,
        )
        return outs
    return [syrk_ref_symmetric(m.unsqueeze(0), tall=tall, out=g.unsqueeze(0)).squeeze(0) for m, g in zip(mats, outs, strict=True)]


def scan_ir_no_assert_or_debug(ir_text: str, label: str) -> list[str]:
    """Scan TTIR/SPIR-V/text IR for forbidden `tt.assert`, `device_assert`, or debug barriers."""
    hits: list[str] = []
    for lineno, line in enumerate(ir_text.splitlines(), start=1):
        if _IR_FORBIDDEN_ASSERT_RE.search(line):
            hits.append(f"{label}:{lineno}: forbidden assert/barrier in IR: {line.strip()[:120]}")
    return hits


def scan_source_no_debug_true(source_text: str, label: str) -> list[str]:
    """AST scan for `debug=True` kwargs or `tl.device_assert` / `tt.assert` calls."""
    tree = ast.parse(source_text, filename=label)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "debug":
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                hits.append(f"{label}:{node.lineno}: forbidden debug=True in Triton kernel launch")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("device_assert", "assert") and isinstance(node.func.value, ast.Name) and node.func.value.id in ("tl", "tt"):
                hits.append(f"{label}:{node.lineno}: forbidden {node.func.value.id}.{node.func.attr} in Triton source")
    return hits


__all__ = [
    "SYRK_CROSSOVER_MIN_S_BY_FAMILY",
    "VALID_SYRK_MODES",
    "decode_upper_tile",
    "pack_varlen_syrk_descriptors",
    "resolve_syrk_mode",
    "scan_ir_no_assert_or_debug",
    "scan_source_no_debug_true",
    "should_use_triton_syrk",
    "syrk_gram",
    "syrk_ref_symmetric",
    "upper_triangle_tile_count",
    "zipsr_syrk_batched_varlen",
]
