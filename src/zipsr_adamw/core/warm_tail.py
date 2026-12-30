# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-0 pure warm-tail dynamic precision escalation latch (one-way monotonic)."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

VALID_TAIL_MODES: frozenset[str] = frozenset({"bf16_int8_kahan", "split_mxfp8_s4"})
VALID_GRAPH_POLICIES: frozenset[str] = frozenset({"prealloc", "invalidate_once"})
BANNED_TAIL_MODES: frozenset[str] = frozenset(
    {
        "asm_sub_ulp_stride",
        "stride_k",
        "auto_theta",
        "readam_4b",
        "bred_3bit",
        "amuse_4b",
        "dion_d1",
        "dion_d3",
    }
)
MIN_ESCALATION_STREAK: int = 16
DEFAULT_LOSS_SPIKE_CAP_NATS: float = 0.003


def validate_no_banned_tail_mode(mode: str) -> str:
    """Fail closed if a caller requests any permanently banned tail/optimizer mode."""
    norm = str(mode).strip().lower()
    if norm in BANNED_TAIL_MODES:
        raise ValueError(f"Mode {mode!r} is permanently disabled; use warm-tail escalation.")
    if norm not in VALID_TAIL_MODES:
        raise ValueError(f"Unsupported tail mode {mode!r}; expected one of {sorted(VALID_TAIL_MODES)}.")
    return norm


@dataclass(frozen=True)
class WarmTailConfig:
    """Configuration for one-way `update/ULP` warm-tail escalation."""

    min_consecutive_steps: int = MIN_ESCALATION_STREAK
    ulp_snr_threshold: float = 0.5
    target_mode: str = "bf16_int8_kahan"
    capturable: bool = False
    graph_policy: str = "prealloc"
    max_loss_spike_nats: float = DEFAULT_LOSS_SPIKE_CAP_NATS
    min_effective_grad_norm: float = 0.0
    lazy_alloc: bool = False

    def __post_init__(self) -> None:
        if int(self.min_consecutive_steps) < MIN_ESCALATION_STREAK:
            raise ValueError(
                f"min_consecutive_steps must be >= {MIN_ESCALATION_STREAK}, "
                f"got {self.min_consecutive_steps}"
            )
        if float(self.ulp_snr_threshold) <= 0.0:
            raise ValueError(f"ulp_snr_threshold must be > 0, got {self.ulp_snr_threshold}")
        validate_no_banned_tail_mode(self.target_mode)
        if self.graph_policy not in VALID_GRAPH_POLICIES:
            raise ValueError(f"graph_policy must be in {sorted(VALID_GRAPH_POLICIES)}, got {self.graph_policy!r}")
        if float(self.max_loss_spike_nats) <= 0.0:
            raise ValueError(f"max_loss_spike_nats must be > 0, got {self.max_loss_spike_nats}")
        if float(self.min_effective_grad_norm) < 0.0:
            raise ValueError(f"min_effective_grad_norm must be >= 0.0, got {self.min_effective_grad_norm}")


@dataclass(frozen=True)
class WarmTailDecision:
    """Immutable per-step decision emitted by `WarmTailEscalationLatch`."""

    state: str
    escalated: bool
    just_escalated: bool
    allocate_residual_now: bool
    use_prealloc_slot: bool
    graph_invalidate_on_escalation: bool
    circuit_broken: bool
    global_ulp_snr: float


def reduce_global_ulp_snr(
    local_snr: float | torch.Tensor,
    *,
    group: Any | None = None,
    reduce_max_fn: Callable[[float], float] | None = None,
) -> float:
    """Compute cross-rank consensus `update/ULP` SNR via MAX reduction (FSDP2/HSDP safe)."""
    val = float(local_snr.detach().item()) if isinstance(local_snr, torch.Tensor) else float(local_snr)
    if reduce_max_fn is not None:
        return float(reduce_max_fn(val))
    import torch.distributed as dist

    if group is None or not (dist.is_available() and dist.is_initialized()):
        return val
    if dist.get_world_size(group=group) <= 1:
        return val
    buf = torch.tensor([val], dtype=torch.float64)
    dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=group)
    return float(buf.item())


class WarmTailEscalationLatch:
    """One-way monotonic warm-tail latch with graph safety and anomaly downgrade fuse."""

    def __init__(self, config: WarmTailConfig | None = None) -> None:
        self.cfg = config if config is not None else WarmTailConfig()
        self.state = "base"
        self.consecutive_below = 0
        self.transition_count = 0
        self.circuit_broken = False
        self.last_global_snr = float("inf")

    def reset_latch(self) -> None:
        """Reset latch state for a new training phase or resumed run."""
        self.state = "base"
        self.consecutive_below = 0
        self.circuit_broken = False
        self.last_global_snr = float("inf")

    def _make_decision(self, just_escalated: bool, global_snr: float) -> WarmTailDecision:
        prealloc = bool(self.cfg.capturable and self.cfg.graph_policy == "prealloc" and not self.cfg.lazy_alloc)
        inv_graph = bool(
            just_escalated and self.cfg.capturable and self.cfg.graph_policy == "invalidate_once"
        )
        alloc_now = bool(just_escalated and not prealloc)
        return WarmTailDecision(
            state=self.state,
            escalated=(self.state == "escalated"),
            just_escalated=just_escalated,
            allocate_residual_now=alloc_now,
            use_prealloc_slot=(self.state == "escalated" and prealloc),
            graph_invalidate_on_escalation=inv_graph,
            circuit_broken=self.circuit_broken,
            global_ulp_snr=global_snr,
        )

    def observe(
        self,
        local_ulp_snr: float | torch.Tensor,
        *,
        group: Any | None = None,
        reduce_max_fn: Callable[[float], float] | None = None,
        effective_grad_norm: float | None = None,
    ) -> WarmTailDecision:
        """Advance the monotonic latch using consensus global `update/ULP` SNR."""
        min_gn = float(self.cfg.min_effective_grad_norm)
        if effective_grad_norm is not None and min_gn > 0.0 and float(effective_grad_norm) < min_gn:
            return self._make_decision(False, self.last_global_snr)
        global_snr = reduce_global_ulp_snr(local_ulp_snr, group=group, reduce_max_fn=reduce_max_fn)
        self.last_global_snr = global_snr
        if self.state in ("escalated", "circuit_broken"):
            return self._make_decision(False, global_snr)
        if global_snr < float(self.cfg.ulp_snr_threshold):
            self.consecutive_below += 1
        else:
            self.consecutive_below = 0
        if self.consecutive_below >= int(self.cfg.min_consecutive_steps):
            self.state = "escalated"
            self.transition_count += 1
            return self._make_decision(True, global_snr)
        return self._make_decision(False, global_snr)

    def check_anomaly_fuse(self, *, loss_delta_nats: float = 0.0, has_nonfinite: bool = False) -> bool:
        """Trip one-way downgrade fuse on non-finite values or loss spike above threshold."""
        if self.state == "circuit_broken":
            return True
        if has_nonfinite or float(loss_delta_nats) > float(self.cfg.max_loss_spike_nats):
            self.state = "circuit_broken"
            self.circuit_broken = True
            return True
        return False


def apply_kahan_residual_step(
    w_bf16: torch.Tensor,
    residual_fp32: torch.Tensor,
    delta_fp32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate sub-ULP BF16 deltas in preallocated FP32 Kahan residual buffer."""
    ideal = w_bf16.to(dtype=torch.float32) + residual_fp32.to(dtype=torch.float32) + delta_fp32.to(dtype=torch.float32)
    w_new = ideal.to(dtype=torch.bfloat16)
    res_new = ideal - w_new.to(dtype=torch.float32)
    w_bf16.copy_(w_new)
    residual_fp32.copy_(res_new)
    return w_bf16, residual_fp32


__all__ = [
    "BANNED_TAIL_MODES",
    "DEFAULT_LOSS_SPIKE_CAP_NATS",
    "MIN_ESCALATION_STREAK",
    "VALID_GRAPH_POLICIES",
    "VALID_TAIL_MODES",
    "WarmTailConfig",
    "WarmTailDecision",
    "WarmTailEscalationLatch",
    "apply_kahan_residual_step",
    "reduce_global_ulp_snr",
    "validate_no_banned_tail_mode",
]
