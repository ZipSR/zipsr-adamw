# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Schatten-4 tight pre-scaling & independently refitted Polar Express tables (`OPT-3a`).

NO `[:n]` slicing of 5-step Remez tables (`WBF-PERF-04b`). NO manual Triton SYRK (`OPT-3b` deferred).
Step 0 reuses `gram_pre` scaled by `alpha^2`, yielding strictly `3k` `torch.bmm` calls for `k` steps.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch

# Independently refitted Schatten-4 Remez tables copied from `zipsr-mlx` `core/constants.py:228-235`.
# Only step counts passing the ||O^T O - I||_2 <= 0.25 gate are registered:
#   ("smooth_knee_8bit_1p02", 4): worst=0.207176 (PASS)
#   ("smooth_knee_8bit_1p02", 3): worst=1.297456 (REJECTED - omitted fail-closed)
POLAR_EXPRESS_COEFFS_BY_STEPS: dict[tuple[str, int], tuple[tuple[float, float, float], ...]] = {
    ("smooth_knee_8bit_1p02", 4): (
        (4.15417607648586, -11.754520463747907, 8.365951000278892),
        (4.134576219218343, -11.616435848972795, 8.36578486693424),
        (3.883542744279056, -9.731746157241062, 6.759449771364237),
        (3.360317015355637, -5.486462731234994, 3.1935975884284513),
    ),
}


def resolve_polar_express_coeffs_strict(
    variant: str,
    steps: int,
    full_table: Mapping[str, tuple[tuple[float, float, float], ...]],
) -> tuple[tuple[float, float, float], ...]:
    """Return validated Remez table without ever slicing 5-step tables (`WBF-PERF-04b`)."""
    if variant not in full_table:
        raise ValueError(f"Unsupported polar_express_variant={variant!r}")
    n = int(steps)
    if n == 5:
        return full_table[variant]
    key = (variant, n)
    if key in POLAR_EXPRESS_COEFFS_BY_STEPS:
        return POLAR_EXPRESS_COEFFS_BY_STEPS[key]
    raise ValueError(
        f"No Schatten-4 refitted Polar Express coefficients registered for "
        f"variant={variant!r}, steps={n}; slicing 5-step Remez tables is forbidden."
    )


def schatten4_prenorm_and_gram0(
    x32: torch.Tensor, w_dt: torch.dtype, *, is_pe: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-GEMM Frobenius pre-scale (avoids `1e20 -> 1e40` overflow) + Schatten-4 `gram0`."""
    eps_pre = 1e-6 if is_pe else 1e-7
    safety = 1.01 if is_pe else 1.0
    x_pre = (x32 / (x32.norm(dim=(-2, -1), keepdim=True) + eps_pre)).to(dtype=w_dt)
    gram_pre = torch.bmm(x_pre, x_pre.transpose(1, 2))
    s4 = gram_pre.to(torch.float32).norm(dim=(-2, -1), keepdim=True).sqrt()
    alpha = 1.0 / (s4 * safety + eps_pre)
    x0 = (x_pre.to(torch.float32) * alpha).to(dtype=w_dt)
    gram0 = (gram_pre.to(torch.float32) * (alpha * alpha)).to(dtype=w_dt)
    return x0, gram0


def pe_loop_tight_gram0(
    x: torch.Tensor,
    gram0: torch.Tensor,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: torch.dtype,
) -> torch.Tensor:
    """Run Polar Express reusing precomputed `gram0` on step 0 (strictly `3k` `bmm` total)."""
    for idx, (ak, bk, ck) in enumerate(coeffs):
        gram = gram0 if idx == 0 else torch.bmm(x, x.transpose(1, 2))
        b_mat = (bk * gram.to(torch.float32) + ck * torch.bmm(gram, gram).to(torch.float32)).to(dtype=w_dt)  # fmt: skip
        x = (ak * x.to(torch.float32) + torch.bmm(b_mat, x).to(torch.float32)).to(dtype=w_dt)
    return x


def validate_ortho_steps_contract(
    ortho_method: str,
    variant: str,
    steps: int,
    full_table: Mapping[str, tuple[tuple[float, float, float], ...]],
) -> int:
    """Fail-fast validator for `(ortho_method, variant, steps)` usable from `__init__`."""
    if isinstance(steps, bool) or not isinstance(steps, int) or int(steps) < 1:
        raise ValueError(f"ns_steps/ortho_steps must be a positive int, got {steps!r}")
    n = int(steps)
    if ortho_method == "polar_express":
        resolve_polar_express_coeffs_strict(variant, n, full_table)
    elif ortho_method != "ns5":
        raise ValueError(f"Unsupported ortho_method={ortho_method!r}")
    return n


__all__ = [
    "POLAR_EXPRESS_COEFFS_BY_STEPS",
    "pe_loop_tight_gram0",
    "resolve_polar_express_coeffs_strict",
    "schatten4_prenorm_and_gram0",
    "validate_ortho_steps_contract",
]
