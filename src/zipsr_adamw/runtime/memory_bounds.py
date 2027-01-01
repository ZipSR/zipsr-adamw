# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Conservative VRAM upper-bound estimator and adaptive Muon bucket sizing (`L3 runtime`)."""
from __future__ import annotations
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
import torch

GIB: float = float(1024**3)
MIB: int = 1024 * 1024
FRAGMENTATION_FACTOR: float = 1.12
AUTOGRAD_REF_OVERHEAD_FRACTION: float = 0.05
COMM_BUCKET_STATIC_FRACTION: float = 0.04
COMM_BUCKET_CAP_BYTES: int = 2 * 1024**3
DRIVER_PAD_ALLOC_FRACTION: float = 0.04
DRIVER_PAD_FLOOR_BYTES: int = 1536 * MIB
DRIVER_PAD_CAP_BYTES: int = 4 * 1024**3
DEFAULT_MUON_ORTHO_BUCKET_BYTES: int = 128 * MIB
MAX_AUTO_MUON_ORTHO_BUCKET_BYTES: int = 1024 * MIB
MIN_AUTO_MUON_ORTHO_BUCKET_MIB: int = 128
MAX_AUTO_MUON_ORTHO_BUCKET_ENV_MIB: int = 4096
MUON_AUTO_VRAM_THRESHOLD_BYTES: int = 24 * 1024**3
MUON_AUTO_VRAM_FRACTION: float = 0.08
MUON_AUTO_HEADROOM_TIER1_BYTES: int = 16 * 1024**3
MUON_AUTO_HEADROOM_TIER2_BYTES: int = 32 * 1024**3
MUON_AUTO_HEADROOM_TIER3_BYTES: int = 64 * 1024**3
MIN_SAFETY_HEADROOM_FRACTION: float = 0.10
DEFAULT_VRAM_RESERVE_FRACTION: float = 0.12
AC_LADDER_POLICIES: tuple[str, ...] = (
    "full_ac_off",
    "selective_ac_50",
    "full_ac",
    "activation_offload",
    "layer_pager",
)


@dataclass(frozen=True)
class MemoryBounds:
    """Dual-accounting theoretical lower bound and conservative reserved upper bound."""

    theoretical_alloc_bytes: int
    safe_reserved_upper_bound_bytes: int
    fragmentation_pad_bytes: int
    comm_bucket_bytes: int
    autograd_overhead_bytes: int
    driver_context_pad_bytes: int

    @property
    def theoretical_alloc_gib(self) -> float:
        return float(self.theoretical_alloc_bytes) / GIB

    @property
    def safe_reserved_upper_bound_gib(self) -> float:
        return float(self.safe_reserved_upper_bound_bytes) / GIB


def _validate_nonneg_bytes(val: int | float | None, name: str) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a non-negative number, not bool.")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return int(fval)


def _resolve_max_auto_ortho_bucket_cap_bytes() -> int:
    raw = os.environ.get("ZIPSR_MUON_MAX_AUTO_BUCKET_MIB")
    if raw is None or not raw.strip():
        return MAX_AUTO_MUON_ORTHO_BUCKET_BYTES
    try:
        mib = int(raw.strip(), 10)
    except ValueError as exc:
        raise ValueError(
            f"ZIPSR_MUON_MAX_AUTO_BUCKET_MIB must be an integer in "
            f"[{MIN_AUTO_MUON_ORTHO_BUCKET_MIB}, {MAX_AUTO_MUON_ORTHO_BUCKET_ENV_MIB}], got {raw!r}."
        ) from exc
    if mib < MIN_AUTO_MUON_ORTHO_BUCKET_MIB or mib > MAX_AUTO_MUON_ORTHO_BUCKET_ENV_MIB:
        raise ValueError(
            f"ZIPSR_MUON_MAX_AUTO_BUCKET_MIB must be in "
            f"[{MIN_AUTO_MUON_ORTHO_BUCKET_MIB}, {MAX_AUTO_MUON_ORTHO_BUCKET_ENV_MIB}], got {mib}."
        )
    return mib * MIB


def _resolve_headroom_bucket_bytes(headroom: int, cap_bytes: int | None = None) -> int:
    cap = _resolve_max_auto_ortho_bucket_cap_bytes() if cap_bytes is None else cap_bytes
    if headroom < MUON_AUTO_HEADROOM_TIER1_BYTES:
        return DEFAULT_MUON_ORTHO_BUCKET_BYTES
    if headroom < MUON_AUTO_HEADROOM_TIER2_BYTES:
        return min(cap, 256 * MIB)
    if headroom < MUON_AUTO_HEADROOM_TIER3_BYTES:
        return min(cap, 512 * MIB)
    scaled = int(MUON_AUTO_VRAM_FRACTION * float(headroom))
    aligned = (scaled // DEFAULT_MUON_ORTHO_BUCKET_BYTES) * DEFAULT_MUON_ORTHO_BUCKET_BYTES
    return min(cap, max(min(cap, 512 * MIB), aligned))


def resolve_max_ortho_bucket_bytes(
    bucket_bytes: int | Literal["auto"] = "auto",
    total_vram_bytes: int | float | None = None,
    *,
    free_vram_bytes: int | float | None = None,
    static_estimate_bytes: int | float | None = None,
) -> int:
    """Resolve headroom-aware `ZipSRMuon` ortho bucket (`"auto"` up to `1 GiB`; explicit `int` opt-in)."""
    if isinstance(bucket_bytes, str):
        if bucket_bytes.strip().lower() != "auto":
            raise ValueError(f"Unsupported max_ortho_bucket_bytes={bucket_bytes!r}; expected positive int or 'auto'.")
        cap = _resolve_max_auto_ortho_bucket_cap_bytes()
        total_b = _validate_nonneg_bytes(total_vram_bytes, "total_vram_bytes")
        free_b = _validate_nonneg_bytes(free_vram_bytes, "free_vram_bytes")
        static_b = _validate_nonneg_bytes(static_estimate_bytes, "static_estimate_bytes")
        if free_b is not None:
            return _resolve_headroom_bucket_bytes(free_b, cap)
        if total_b is not None and static_b is not None:
            return _resolve_headroom_bucket_bytes(max(0, total_b - static_b), cap)
        return DEFAULT_MUON_ORTHO_BUCKET_BYTES
    if isinstance(bucket_bytes, bool):
        raise TypeError("max_ortho_bucket_bytes must be a positive int or 'auto', not bool.")
    val = int(bucket_bytes)
    if val <= 0:
        raise ValueError(f"max_ortho_bucket_bytes must be > 0, got {val}.")
    return val


def probe_groups_total_vram_bytes(groups: Sequence[Any]) -> int | None:
    """Best-effort query of physical VRAM bytes from the first CUDA/XPU parameter in `groups`."""
    for grp in groups:
        params = grp.get("params", ()) if isinstance(grp, dict) else ()
        for p in params:
            dev = getattr(p, "device", None)
            if dev is None or dev.type not in ("cuda", "xpu"):
                continue
            props_fn = getattr(torch.xpu if dev.type == "xpu" else torch.cuda, "get_device_properties", None)
            if not callable(props_fn):
                continue
            try:
                return int(props_fn(dev).total_memory)
            except Exception:
                continue
    return None


def compute_memory_bounds(
    static_bytes: int,
    dynamic_bytes: int,
    *,
    fragmentation_factor: float = FRAGMENTATION_FACTOR,
    include_comm_buckets: bool = True,
    include_driver_pad: bool = True,
) -> MemoryBounds:
    """Compute theoretical allocated bytes and conservative reserved/driver upper bound (`0` underestimation)."""
    st, dyn = max(0, int(static_bytes)), max(0, int(dynamic_bytes))
    frag = max(FRAGMENTATION_FACTOR, float(fragmentation_factor))
    autograd_b = int(math.ceil(float(dyn) * AUTOGRAD_REF_OVERHEAD_FRACTION))
    theoretical_b = st + dyn
    alloc_with_ag = theoretical_b + autograd_b
    frag_pad_b = int(math.ceil(float(alloc_with_ag) * (frag - 1.0)))
    comm_b = min(COMM_BUCKET_CAP_BYTES, int(math.ceil(float(st) * COMM_BUCKET_STATIC_FRACTION))) if include_comm_buckets else 0
    drv_b = min(DRIVER_PAD_CAP_BYTES, max(DRIVER_PAD_FLOOR_BYTES, int(math.ceil(float(alloc_with_ag) * DRIVER_PAD_ALLOC_FRACTION)))) if (include_driver_pad and theoretical_b > 0) else 0
    return MemoryBounds(
        theoretical_alloc_bytes=theoretical_b,
        safe_reserved_upper_bound_bytes=alloc_with_ag + frag_pad_b + comm_b + drv_b,
        fragmentation_pad_bytes=frag_pad_b,
        comm_bucket_bytes=comm_b,
        autograd_overhead_bytes=autograd_b,
        driver_context_pad_bytes=drv_b,
    )


def _activation_bytes_for_policy(
    hidden_size: int,
    num_layers: int,
    toks: int,
    *,
    q_dim: int,
    kv_dim: int,
    intermediate_size: int,
    ac_mode: str,
) -> int:
    h, nl = max(1, int(hidden_size)), max(1, int(num_layers))
    if q_dim > 0 or kv_dim > 0 or intermediate_size > 0:
        eff_q = max(0, int(q_dim)) or h
        full_layer = toks * (3 * h + 2 * eff_q + 2 * (max(0, int(kv_dim)) or eff_q) + 3 * (max(0, int(intermediate_size)) or 4 * h)) * 2
    else:
        full_layer = toks * h * 10 * 2
    ckpt_layer = toks * h * 2 * 2
    if ac_mode == "full_ac_off":
        return int(full_layer * nl)
    if ac_mode == "selective_ac_50":
        return int(full_layer * (nl // 2) + ckpt_layer * (nl - nl // 2))
    if ac_mode == "full_ac":
        return int(ckpt_layer * nl)
    if ac_mode in ("activation_offload", "layer_pager"):
        return int(ckpt_layer * min(2, nl))
    raise ValueError(f"Unsupported ac_mode={ac_mode!r}; expected one of {AC_LADDER_POLICIES}.")


def estimate_dynamic_bytes_raw(
    hidden_size: int, num_layers: int, vocab_size: int, grad_bytes: int, *,
    batch_size: int, seq_len: int, gradient_checkpointing: bool,
    chunk_tokens: int = 512, vocab_tile: int = 4096,
    q_dim: int = 0, kv_dim: int = 0, intermediate_size: int = 0,
    ac_mode: str | None = None, dp_world_size: int = 1,
    single_layer_param_bytes: int = 0,
) -> int:
    """Estimate dynamic grad + GQA/SwiGLU activation + chunked-CE + FSDP2 workspace bytes."""
    toks = max(1, int(batch_size) * int(seq_len))
    eff_mode = ac_mode if ac_mode is not None else ("full_ac" if gradient_checkpointing else "full_ac_off")
    act_b = _activation_bytes_for_policy(
        hidden_size, num_layers, toks,
        q_dim=q_dim, kv_dim=kv_dim, intermediate_size=intermediate_size, ac_mode=eff_mode,
    )
    ce_tile_b = min(toks, int(chunk_tokens)) * min(max(1, int(vocab_size)), int(vocab_tile)) * 8 if vocab_size > 0 else 0
    comm_ws_b = 2 * max(0, int(single_layer_param_bytes)) if int(dp_world_size) > 1 else 0
    return int(max(0, grad_bytes) + act_b + ce_tile_b + comm_ws_b)


@dataclass(frozen=True)
class AutoACOffDecision:
    """Result of solving the fixed-intercept `Auto-AC-Off` activation-checkpointing ladder."""

    policy: str
    gradient_checkpointing: bool
    selective_ac_fraction: float
    activation_offload: bool
    estimated_dynamic_bytes: int
    safe_reserved_upper_bound_bytes: int
    ac_off_headroom_bytes: int
    ac_off_headroom_fraction: float


_AC_POLICY_META: dict[str, tuple[bool, float, bool]] = {
    "full_ac_off": (False, 0.0, False),
    "selective_ac_50": (True, 0.5, False),
    "full_ac": (True, 1.0, False),
    "activation_offload": (True, 1.0, True),
}


def _safe_bound(static_b: int, dyn_b: int, frag: float) -> int:
    return compute_memory_bounds(static_b, dyn_b, fragmentation_factor=frag).safe_reserved_upper_bound_bytes


def solve_auto_ac_off_ladder(
    static_sharded_bytes: int,
    *,
    total_vram_bytes: int | None,
    usable_vram_bytes: int | None,
    dyn_by_policy_fn: Any,
    fragmentation_factor: float = FRAGMENTATION_FACTOR,
) -> AutoACOffDecision:
    """Solve `full_ac_off -> selective_ac_50 -> full_ac -> activation_offload -> layer_pager`."""
    frag = max(FRAGMENTATION_FACTOR, float(fragmentation_factor))
    dyn_off = int(dyn_by_policy_fn("full_ac_off"))
    safe_off = _safe_bound(static_sharded_bytes, dyn_off, frag)
    if usable_vram_bytes is None or total_vram_bytes is None or total_vram_bytes <= 0:
        return AutoACOffDecision("full_ac_off", False, 0.0, False, dyn_off, safe_off, 0, 1.0)
    hd_b = int(usable_vram_bytes) - int(safe_off)
    hd_frac = float(int(total_vram_bytes) - int(safe_off)) / float(total_vram_bytes)
    last = (dyn_off, safe_off)
    for pol in ("full_ac_off", "selective_ac_50", "full_ac", "activation_offload"):
        last = (dyn_off, safe_off) if pol == "full_ac_off" else ((d := int(dyn_by_policy_fn(pol))), _safe_bound(static_sharded_bytes, d, frag))
        if last[1] <= int(usable_vram_bytes) and (float(int(total_vram_bytes) - last[1]) / float(total_vram_bytes)) >= MIN_SAFETY_HEADROOM_FRACTION:
            return AutoACOffDecision(pol, *_AC_POLICY_META[pol], last[0], last[1], hd_b, hd_frac)
    return AutoACOffDecision("layer_pager", True, 1.0, True, last[0], last[1], hd_b, hd_frac)


__all__ = [
    "AC_LADDER_POLICIES", "AUTOGRAD_REF_OVERHEAD_FRACTION", "AutoACOffDecision",
    "COMM_BUCKET_CAP_BYTES", "COMM_BUCKET_STATIC_FRACTION", "DEFAULT_MUON_ORTHO_BUCKET_BYTES",
    "DEFAULT_VRAM_RESERVE_FRACTION", "DRIVER_PAD_ALLOC_FRACTION", "DRIVER_PAD_CAP_BYTES",
    "DRIVER_PAD_FLOOR_BYTES", "FRAGMENTATION_FACTOR", "GIB", "MAX_AUTO_MUON_ORTHO_BUCKET_BYTES",
    "MIN_SAFETY_HEADROOM_FRACTION", "MUON_AUTO_VRAM_FRACTION", "MUON_AUTO_VRAM_THRESHOLD_BYTES",
    "MemoryBounds", "compute_memory_bounds", "estimate_dynamic_bytes_raw",
    "probe_groups_total_vram_bytes", "resolve_max_ortho_bucket_bytes", "solve_auto_ac_off_ladder",
]
