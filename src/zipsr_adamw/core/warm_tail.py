# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-0 pure warm-tail dynamic precision latch with reversible hysteresis and Philox-7 SR fold."""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import torch
from ..quant import DEFAULT_PHILOX_ROUNDS, bf16_half_ulp_f32, fp32_to_bf16_sr_u16, philox4x32
from .primitives import unwrap_local
VALID_TAIL_MODES: frozenset[str] = frozenset({"bf16_int8_kahan", "split_mxfp8_s4"})
VALID_GRAPH_POLICIES: frozenset[str] = frozenset({"prealloc", "invalidate_once"})
BANNED_TAIL_MODES: frozenset[str] = frozenset({"asm_sub_ulp_stride", "stride_k", "auto_theta", "readam_4b", "bred_3bit", "amuse_4b", "dion_d1", "dion_d3"})
MIN_ESCALATION_STREAK: int = 16
MIN_COOLDOWN_STREAK: int = 64
DEFAULT_DEESCALATION_SNR_THRESHOLD: float = 1.25
DEFAULT_DEESCALATION_COOLDOWN_STEPS: int = 500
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
    """Configuration for `update/ULP` warm-tail escalation and optional reversible hysteresis."""
    min_consecutive_steps: int = MIN_ESCALATION_STREAK
    ulp_snr_threshold: float = 0.5
    target_mode: str = "bf16_int8_kahan"
    capturable: bool = False
    graph_policy: str = "prealloc"
    max_loss_spike_nats: float = DEFAULT_LOSS_SPIKE_CAP_NATS
    min_effective_grad_norm: float = 0.0
    lazy_alloc: bool = False
    reversible: bool = False
    deescalation_snr_threshold: float | None = None
    min_cooldown_steps: int = MIN_COOLDOWN_STREAK
    min_steps_between_deescalations: int = DEFAULT_DEESCALATION_COOLDOWN_STEPS
    @property
    def effective_deescalation_threshold(self) -> float:
        if self.deescalation_snr_threshold is not None:
            return float(self.deescalation_snr_threshold)
        return max(DEFAULT_DEESCALATION_SNR_THRESHOLD, 2.0 * float(self.ulp_snr_threshold))
    def __post_init__(self) -> None:
        if int(self.min_consecutive_steps) < MIN_ESCALATION_STREAK:
            raise ValueError(f"min_consecutive_steps must be >= {MIN_ESCALATION_STREAK}, got {self.min_consecutive_steps}")
        if float(self.ulp_snr_threshold) <= 0.0:
            raise ValueError(f"ulp_snr_threshold must be > 0, got {self.ulp_snr_threshold}")
        validate_no_banned_tail_mode(self.target_mode)
        if self.graph_policy not in VALID_GRAPH_POLICIES:
            raise ValueError(f"graph_policy must be in {sorted(VALID_GRAPH_POLICIES)}, got {self.graph_policy!r}")
        if float(self.max_loss_spike_nats) <= 0.0:
            raise ValueError(f"max_loss_spike_nats must be > 0, got {self.max_loss_spike_nats}")
        if float(self.min_effective_grad_norm) < 0.0:
            raise ValueError(f"min_effective_grad_norm must be >= 0.0, got {self.min_effective_grad_norm}")
        if self.deescalation_snr_threshold is not None and float(self.deescalation_snr_threshold) < 2.0 * float(self.ulp_snr_threshold):
            raise ValueError(f"deescalation_snr_threshold ({self.deescalation_snr_threshold}) must be >= 2.0 * ulp_snr_threshold ({2.0 * float(self.ulp_snr_threshold)}).")
        if int(self.min_cooldown_steps) < MIN_COOLDOWN_STREAK:
            raise ValueError(f"min_cooldown_steps must be >= {MIN_COOLDOWN_STREAK}, got {self.min_cooldown_steps}")
        if int(self.min_steps_between_deescalations) < DEFAULT_DEESCALATION_COOLDOWN_STEPS:
            raise ValueError(f"min_steps_between_deescalations must be >= {DEFAULT_DEESCALATION_COOLDOWN_STEPS}, got {self.min_steps_between_deescalations}")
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
    just_deescalated: bool = False
    fold_residual_now: bool = False
    release_residual_now: bool = False
    zero_prealloc_slot_now: bool = False
    graph_invalidate_on_deescalation: bool = False
def _resolve_reduce_device_for_backend(
    backend: str, *, cuda_available: bool, cuda_device: int = 0, xpu_available: bool = False, xpu_device: int = 0
) -> torch.device:
    b = backend.lower()
    if b == "nccl" and cuda_available:
        return torch.device("cuda", int(cuda_device))
    if b == "xccl" and xpu_available:
        return torch.device("xpu", int(xpu_device))
    return torch.device("cpu")
def _resolve_reduce_device(dist: Any, group: Any) -> torch.device:
    xpu_ok = hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    return _resolve_reduce_device_for_backend(
        str(dist.get_backend(group)),
        cuda_available=bool(torch.cuda.is_available()),
        cuda_device=int(torch.cuda.current_device()) if torch.cuda.is_available() else 0,
        xpu_available=xpu_ok,
        xpu_device=int(torch.xpu.current_device()) if xpu_ok else 0,
    )
def reduce_global_ulp_snr(
    local_snr: float | torch.Tensor, *, group: Any | None = None,
    reduce_max_fn: Callable[[float], float] | None = None, op: str = "max",
) -> float:
    """Compute cross-rank consensus `update/ULP` SNR via MAX (escalate) or MIN (de-escalate)."""
    if op not in ("max", "min"):
        raise ValueError(f"Unsupported reduction op {op!r}; expected 'max' or 'min'.")
    val = float(local_snr.detach().item()) if isinstance(local_snr, torch.Tensor) else float(local_snr)
    if reduce_max_fn is not None:
        return float(reduce_max_fn(val))
    import torch.distributed as dist
    if group is None or not (dist.is_available() and dist.is_initialized()) or dist.get_world_size(group=group) <= 1:
        return val
    buf = torch.tensor([val], dtype=torch.float64, device=_resolve_reduce_device(dist, group))
    dist.all_reduce(buf, op=(dist.ReduceOp.MAX if op == "max" else dist.ReduceOp.MIN), group=group)
    return float(buf.item())
class WarmTailEscalationLatch:
    """One-way or reversible dual-threshold hysteresis warm-tail state machine."""
    def __init__(self, config: WarmTailConfig | None = None) -> None:
        self.cfg = config if config is not None else WarmTailConfig()
        self.state = "base"
        self.consecutive_below = 0
        self.consecutive_above = 0
        self.transition_count = 0
        self.deescalation_count = 0
        self.step_index = 0
        self.last_deescalation_step = -int(self.cfg.min_steps_between_deescalations)
        self.circuit_broken = False
        self.last_global_snr = float("inf")
    def reset_latch(self) -> None:
        """Reset latch state for a new training phase or resumed run."""
        self.state = "base"
        self.consecutive_below = self.consecutive_above = self.step_index = 0
        self.last_deescalation_step = -int(self.cfg.min_steps_between_deescalations)
        self.circuit_broken = False
        self.last_global_snr = float("inf")
    def _make_decision(self, just_escalated: bool, global_snr: float, *, just_deescalated: bool = False) -> WarmTailDecision:
        prealloc = bool(self.cfg.capturable and self.cfg.graph_policy == "prealloc" and not self.cfg.lazy_alloc)
        is_inv = bool(self.cfg.capturable and self.cfg.graph_policy == "invalidate_once")
        active = self.state in ("escalated", "cooldown_deescalating")
        return WarmTailDecision(
            state=self.state, escalated=active, just_escalated=just_escalated,
            allocate_residual_now=bool(just_escalated and not prealloc),
            use_prealloc_slot=(active and prealloc), graph_invalidate_on_escalation=bool(just_escalated and is_inv),
            circuit_broken=self.circuit_broken, global_ulp_snr=global_snr,
            just_deescalated=just_deescalated, fold_residual_now=just_deescalated,
            release_residual_now=bool(just_deescalated and not prealloc),
            zero_prealloc_slot_now=bool(just_deescalated and prealloc),
            graph_invalidate_on_deescalation=bool(just_deescalated and is_inv),
        )
    def _step_reversible_cooldown(self, global_snr: float, cur_step: int) -> WarmTailDecision:
        if global_snr < self.cfg.effective_deescalation_threshold:
            self.consecutive_above = 0
            self.state = "escalated"
            return self._make_decision(False, global_snr)
        self.consecutive_above += 1
        self.state = "cooldown_deescalating"
        cooled = self.consecutive_above >= int(self.cfg.min_cooldown_steps)
        spaced = (cur_step - self.last_deescalation_step) >= int(self.cfg.min_steps_between_deescalations)
        if cooled and spaced:
            self.state = "base"
            self.consecutive_above = self.consecutive_below = 0
            self.last_deescalation_step = cur_step
            self.deescalation_count += 1
            self.transition_count += 1
            return self._make_decision(False, global_snr, just_deescalated=True)
        return self._make_decision(False, global_snr)
    def observe(
        self, local_ulp_snr: float | torch.Tensor, *, group: Any | None = None,
        reduce_max_fn: Callable[[float], float] | None = None,
        reduce_min_fn: Callable[[float], float] | None = None,
        effective_grad_norm: float | None = None, step: int | None = None,
    ) -> WarmTailDecision:
        """Advance the state machine using cross-rank consensus `update/ULP` SNR."""
        cur_step = self.step_index + 1 if step is None else int(step)
        self.step_index = cur_step
        if effective_grad_norm is not None and float(self.cfg.min_effective_grad_norm) > 0.0 and float(effective_grad_norm) < float(self.cfg.min_effective_grad_norm):
            return self._make_decision(False, self.last_global_snr)
        if self.state == "circuit_broken":
            self.last_global_snr = reduce_global_ulp_snr(local_ulp_snr, group=group, reduce_max_fn=reduce_max_fn)
            return self._make_decision(False, self.last_global_snr)
        if self.state in ("escalated", "cooldown_deescalating"):
            if not self.cfg.reversible:
                self.last_global_snr = reduce_global_ulp_snr(local_ulp_snr, group=group, reduce_max_fn=reduce_max_fn)
                return self._make_decision(False, self.last_global_snr)
            self.last_global_snr = reduce_global_ulp_snr(local_ulp_snr, group=group, reduce_max_fn=reduce_min_fn, op="min")
            return self._step_reversible_cooldown(self.last_global_snr, cur_step)
        global_snr = reduce_global_ulp_snr(local_ulp_snr, group=group, reduce_max_fn=reduce_max_fn, op="max")
        self.last_global_snr = global_snr
        self.consecutive_below = (self.consecutive_below + 1) if global_snr < float(self.cfg.ulp_snr_threshold) else 0
        if self.consecutive_below >= int(self.cfg.min_consecutive_steps):
            self.state = "escalated"
            self.consecutive_below = 0
            self.transition_count += 1
            return self._make_decision(True, global_snr)
        return self._make_decision(False, global_snr)
    def check_anomaly_fuse(self, *, loss_delta_nats: float = 0.0, has_nonfinite: bool = False) -> bool:
        """Trip downgrade fuse on non-finite values or loss spike above threshold."""
        if self.state == "circuit_broken":
            return True
        if has_nonfinite or float(loss_delta_nats) > float(self.cfg.max_loss_spike_nats):
            self.state = "circuit_broken"
            self.circuit_broken = True
            return True
        return False
def apply_kahan_residual_step(
    w_bf16: torch.Tensor, residual_fp32: torch.Tensor, delta_fp32: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate sub-ULP BF16 deltas in preallocated FP32 Kahan residual buffer."""
    ideal = w_bf16.to(dtype=torch.float32) + residual_fp32.to(dtype=torch.float32) + delta_fp32.to(dtype=torch.float32)
    w_new = ideal.to(dtype=torch.bfloat16)
    res_new = ideal - w_new.to(dtype=torch.float32)
    w_bf16.copy_(w_new)
    residual_fp32.copy_(res_new)
    return w_bf16, residual_fp32
def _fold_sr_seed(seed: int, w_loc: torch.Tensor, expert_steps: torch.Tensor | None) -> int | torch.Tensor:
    if expert_steps is None or w_loc.ndim < 3 or int(w_loc.shape[0]) <= 0:
        return int(seed)
    es = unwrap_local(expert_steps).detach().to(device=w_loc.device, dtype=torch.int64).reshape(-1)
    if es.numel() != int(w_loc.shape[0]):
        return int(seed)
    return (int(seed) ^ (es.repeat_interleave(w_loc.numel() // int(w_loc.shape[0])) * 0x9E3779B9)) & 0x7FFFFFFFFFFFFFFF
@torch.no_grad()
def fold_kahan_i8_philox_sr(
    w_bf16: torch.Tensor, kahan_i8: torch.Tensor, *, seed: int = 0,
    step_counter: int | torch.Tensor = 0, global_elem_offset: int = 0,
    n_rounds: int = DEFAULT_PHILOX_ROUNDS, expert_steps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure unbiased Philox-7 SR fold of `kahan_i8 / 127.0 * 0.5 * ULP` into BF16 weights."""
    w_loc, k_loc = unwrap_local(w_bf16), unwrap_local(kahan_i8)
    if w_loc.dtype != torch.bfloat16:
        raise ValueError(f"fold_kahan_i8_philox_sr requires bfloat16 weights, got {w_loc.dtype}.")
    if k_loc.dtype != torch.int8 or k_loc.numel() != w_loc.numel():
        raise ValueError(f"kahan_i8 must be int8 with numel={w_loc.numel()}, got {k_loc.dtype} ({k_loc.numel()}).")
    if w_loc.numel() == 0:
        return w_loc.clone()
    w_f32 = w_loc.detach().reshape(-1).to(dtype=torch.float32)
    return fp32_to_bf16_sr_u16(
        w_f32 + (k_loc.detach().reshape(-1).to(dtype=torch.float32) * (1.0 / 127.0)) * bf16_half_ulp_f32(w_f32),
        philox4x32(
            _fold_sr_seed(seed, w_loc, expert_steps),
            torch.arange(w_f32.numel(), device=w_f32.device, dtype=torch.int64) + int(global_elem_offset),
            step_counter=step_counter, n_rounds=n_rounds,
        )[0] & 0xFFFF,
    ).view(w_loc.shape)
@torch.no_grad()
def fold_and_release_kahan_slot(
    param: torch.Tensor, state: dict[str, Any], *, seed: int = 0,
    step_counter: int | torch.Tensor = 0, global_elem_offset: int = 0,
    capturable: bool = False, graph_policy: str = "prealloc",
) -> int:
    """Fold `state['kahan_i8']` via Philox-7 SR into `param`; zero prealloc slot or release to `None`."""
    k_slot = state.get("kahan_i8")
    if not isinstance(k_slot, torch.Tensor):
        return 0
    unwrap_local(param).copy_(
        fold_kahan_i8_philox_sr(
            param, k_slot, seed=seed, step_counter=step_counter,
            global_elem_offset=global_elem_offset, expert_steps=state.get("expert_steps"),
        )
    )
    if capturable and graph_policy == "prealloc":
        unwrap_local(k_slot).zero_()
        return 0
    reclaimed = int(unwrap_local(k_slot).numel() * unwrap_local(k_slot).element_size())
    state["kahan_i8"] = None
    return reclaimed
__all__ = [
    "BANNED_TAIL_MODES", "DEFAULT_DEESCALATION_COOLDOWN_STEPS", "DEFAULT_DEESCALATION_SNR_THRESHOLD",
    "DEFAULT_LOSS_SPIKE_CAP_NATS", "MIN_COOLDOWN_STREAK", "MIN_ESCALATION_STREAK",
    "VALID_GRAPH_POLICIES", "VALID_TAIL_MODES", "WarmTailConfig", "WarmTailDecision",
    "WarmTailEscalationLatch", "apply_kahan_residual_step", "fold_and_release_kahan_slot",
    "fold_kahan_i8_philox_sr", "reduce_global_ulp_snr", "validate_no_banned_tail_mode",
]
