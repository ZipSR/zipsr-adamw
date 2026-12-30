# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Critical `theta-WD` stability clamp helpers for `ZipSR-Muon-ASM` (`OPT-2`, `WBF-PERF-03`)."""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import torch

VALID_ZERO_WD_POLICIES: tuple[str, ...] = ("warn_passthrough", "fail_closed")
ASM_CORE_META_KEYS: tuple[str, ...] = (
    "muon_adjust_lr_mode", "asm_theta_peak", "asm_decay_power", "asm_t_pivot", "asm_lr_peak",
)
ASM_CLAMP_META_KEYS: tuple[str, ...] = ("asm_critical_clamp", "asm_critical_safety")


def validate_asm_clamp_config(
    *, asm_critical_clamp: Any = True, asm_critical_safety: Any = 0.85,
    asm_zero_wd_policy: str = "warn_passthrough",
) -> dict[str, Any]:
    """Validate `OPT-2` clamp settings (fail-closed on bool/non-finite/range/policy)."""
    if not isinstance(asm_critical_clamp, bool):
        raise ValueError(f"asm_critical_clamp must be bool, got {asm_critical_clamp!r}.")
    if isinstance(asm_critical_safety, bool) or not isinstance(asm_critical_safety, (int, float)):
        raise ValueError(f"asm_critical_safety must be finite float in (0, 1), got {asm_critical_safety!r}.")
    safety = float(asm_critical_safety)
    if not math.isfinite(safety) or not (0.0 < safety < 1.0):
        raise ValueError(f"asm_critical_safety must satisfy 0.0 < c < 1.0, got {safety!r}.")
    policy = str(asm_zero_wd_policy)
    if policy not in VALID_ZERO_WD_POLICIES:
        raise ValueError(f"asm_zero_wd_policy must be in {VALID_ZERO_WD_POLICIES}, got {policy!r}.")
    return {"asm_critical_clamp": asm_critical_clamp, "asm_critical_safety": safety, "asm_zero_wd_policy": policy}


def check_zero_wd_host(wds: Sequence[float], cfg: Mapping[str, Any], warned_box: list[bool]) -> None:
    """Host-only zero-WD policy check (zero `.item()`, warns at most once per `configure()`)."""
    if not cfg.get("asm_critical_clamp", False) or not any(float(w) == 0.0 for w in wds):
        return
    if cfg.get("asm_zero_wd_policy", "warn_passthrough") == "fail_closed":
        raise ValueError("asm_critical_clamp=True with wd == 0.0 has no stability bound (fail_closed).")
    if not warned_box[0]:
        warned_box[0] = True
        warnings.warn("asm_critical_clamp=True with wd == 0.0 has no critical stability bound; passing nominal theta through.", UserWarning, stacklevel=3)


def clamp_theta_scalar(
    theta_t: float, wd: float | None, lr_t: float, cfg: Mapping[str, Any], warned_box: list[bool]
) -> float:
    """Apply scalar `min(theta_t, c * sqrt(2 * wd * lr_t))` when enabled and `wd` supplied."""
    if not cfg.get("asm_critical_clamp", False) or wd is None or lr_t <= 0.0:
        return theta_t
    wd_f = float(wd)
    if wd_f == 0.0:
        check_zero_wd_host((wd_f,), cfg, warned_box)
        return theta_t
    if wd_f < 0.0:
        return theta_t
    return min(theta_t, float(cfg["asm_critical_safety"]) * math.sqrt(2.0 * wd_f * float(lr_t)))


def clamp_theta_vec_device(
    theta_vec: torch.Tensor, lr_vec: torch.Tensor, wds: Sequence[float] | None, cfg: Mapping[str, Any]
) -> torch.Tensor:
    """Pure tensor-op device critical clamp (zero `.item()` host syncs)."""
    if not cfg.get("asm_critical_clamp", False) or wds is None:
        return theta_vec
    wd_vec = torch.tensor([float(w) for w in wds], dtype=torch.float32, device=theta_vec.device)
    crit = float(cfg["asm_critical_safety"]) * torch.sqrt(torch.clamp(2.0 * wd_vec * lr_vec, min=0.0))
    return torch.where((wd_vec > 0.0) & (lr_vec > 0.0), torch.minimum(theta_vec, crit), theta_vec)


__all__ = [
    "ASM_CLAMP_META_KEYS", "ASM_CORE_META_KEYS", "VALID_ZERO_WD_POLICIES",
    "check_zero_wd_host", "clamp_theta_scalar", "clamp_theta_vec_device", "validate_asm_clamp_config",
]
