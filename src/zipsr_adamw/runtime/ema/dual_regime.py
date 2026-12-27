# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-Python dual-regime KKT tail-averaging solver and hysteresis tail-switch controller."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any


def _sr_variance_proxy(rho: float | None) -> float:
    """Bounded Bernoulli BF16-SR variance factor `<= 0.25` (constant `0.25` when `rho` absent)."""
    if rho is None:
        return 0.25
    if isinstance(rho, bool):
        raise ValueError(f"rho must be a finite non-negative float or None, got bool {rho!r}.")
    r_f = float(rho)
    if not math.isfinite(r_f) or r_f < 0.0:
        raise ValueError(f"rho must be finite and >= 0.0, got {rho!r}.")
    return min(r_f * max(1.0 - r_f, 0.25), 0.25)


def _validate_kkt_inputs(
    etas: Iterable[float],
    rhos: Iterable[float] | None,
    lambda_sr: float,
    kappa_d: float,
    bisection_iters: int,
) -> tuple[list[float], list[float] | None, float, float, int]:
    eta_list = [float(e) for e in etas]
    if not eta_list:
        raise ValueError("solve_dual_regime_kkt requires at least one eta value.")
    for e_v in eta_list:
        if not math.isfinite(e_v) or e_v <= 0.0:
            raise ValueError(f"All etas must be finite and > 0.0, got {e_v!r}.")
    if isinstance(lambda_sr, bool) or not math.isfinite(float(lambda_sr)) or float(lambda_sr) < 0.0:
        raise ValueError(f"lambda_sr must be finite and >= 0.0, got {lambda_sr!r}.")
    if isinstance(kappa_d, bool) or not math.isfinite(float(kappa_d)) or float(kappa_d) <= 0.0:
        raise ValueError(f"kappa_d must be finite and > 0.0, got {kappa_d!r}.")
    if isinstance(bisection_iters, bool) or int(bisection_iters) < 40:
        raise ValueError(f"bisection_iters must be an int >= 40, got {bisection_iters!r}.")
    rho_list: list[float] | None = None
    if rhos is not None:
        rho_list = [float(r) for r in rhos]
        if len(rho_list) != len(eta_list):
            raise ValueError(
                f"rhos length ({len(rho_list)}) must match etas length ({len(eta_list)})."
            )
        for r_v in rho_list:
            if not math.isfinite(r_v) or r_v < 0.0:
                raise ValueError(f"All rhos must be finite and >= 0.0, got {r_v!r}.")
    return eta_list, rho_list, float(lambda_sr), float(kappa_d), int(bisection_iters)


def _bisect_kkt_threshold(
    b_vals: list[float], v_vals: list[float], kap_f: float, n_it: int
) -> float:
    def _g(c_val: float) -> float:
        acc = 0.0
        for b_i, v_i in zip(b_vals, v_vals, strict=True):
            rem = 1.0 - c_val * b_i
            if rem > 0.0:
                acc += (rem * b_i) / v_i
        return c_val - kap_f * acc

    lo, hi = 0.0, 1.0
    while _g(hi) < 0.0:
        hi *= 2.0
        if not math.isfinite(hi):
            raise OverflowError("Dual-regime KKT bisection upper bracket overflowed.")
    for _ in range(n_it):
        mid = 0.5 * (lo + hi)
        if _g(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _build_dual_regime_bv(
    eta_list: list[float], rho_list: list[float] | None, lam_f: float
) -> tuple[list[float], list[float]]:
    t_len = len(eta_list)
    b_vals = [0.0] * t_len
    running = 0.0
    for idx in range(t_len - 1, -1, -1):
        b_vals[idx] = running / float(t_len)
        running += eta_list[idx]
    eta_max_sq = max(eta_list) ** 2
    v_vals = [
        (eta_list[i] * eta_list[i])
        + 4.0 * lam_f * eta_max_sq * _sr_variance_proxy(None if rho_list is None else rho_list[i])
        for i in range(t_len)
    ]
    return b_vals, v_vals


def solve_dual_regime_kkt(
    etas: Iterable[float],
    rhos: Iterable[float] | None = None,
    *,
    lambda_sr: float = 0.04,
    kappa_d: float = 1.0,
    bisection_iters: int = 40,
) -> tuple[list[float], float]:
    """Closed-form KKT water-filling dual-regime tail weights and threshold `(alpha*, c*)`."""
    eta_list, rho_list, lam_f, kap_f, n_it = _validate_kkt_inputs(
        etas, rhos, lambda_sr, kappa_d, bisection_iters
    )
    b_vals, v_vals = _build_dual_regime_bv(eta_list, rho_list, lam_f)
    c_star = _bisect_kkt_threshold(b_vals, v_vals, kap_f, n_it)
    return _normalize_kkt(b_vals, v_vals, c_star), c_star


def _normalize_kkt(b_vals: list[float], v_vals: list[float], c_star: float) -> list[float]:
    u_vals = [max(0.0, 1.0 - c_star * b_i) / v_i for b_i, v_i in zip(b_vals, v_vals, strict=True)]
    u_sum = sum(u_vals)
    if not (math.isfinite(u_sum) and u_sum > 0.0):
        raise ValueError(f"Dual-regime KKT normalization invalid: u_sum={u_sum!r}.")
    return [u / u_sum for u in u_vals]


def solve_dual_regime_weights(
    etas: Iterable[float],
    rhos: Iterable[float] | None = None,
    *,
    lambda_sr: float = 0.04,
    kappa_d: float = 1.0,
    bisection_iters: int = 40,
) -> list[float]:
    """Return normalized closed-form KKT dual-regime tail weights `alpha*` (pure `math`)."""
    weights, _c_star = solve_dual_regime_kkt(
        etas, rhos, lambda_sr=lambda_sr, kappa_d=kappa_d, bisection_iters=bisection_iters
    )
    return weights


def _swa_dual_regime_sr_weight(
    _update_idx: int,
    _progress: float | None,
    lr: float | None,
    lr_max: float | None,
    *,
    rho_t: float | None = None,
    lambda_sr: float = 0.04,
) -> float:
    if lr is None or lr_max is None or isinstance(lr, bool) or isinstance(lr_max, bool):
        raise ValueError(
            "swa_weight_mode='dual_regime_sr' requires finite lr >= 0.0 and lr_max > 0.0."
        )
    lr_f, lrm_f = float(lr), float(lr_max)
    if not (math.isfinite(lr_f) and lr_f >= 0.0 and math.isfinite(lrm_f) and lrm_f > 0.0):
        raise ValueError(
            f"swa_weight_mode='dual_regime_sr' requires finite lr >= 0.0 and lr_max > 0.0, got lr={lr!r}, lr_max={lr_max!r}."
        )
    if isinstance(lambda_sr, bool) or not math.isfinite(float(lambda_sr)) or float(lambda_sr) < 0.0:
        raise ValueError(f"lambda_sr must be finite and >= 0.0, got {lambda_sr!r}.")
    denom = lr_f * lr_f + 4.0 * float(lambda_sr) * (lrm_f * lrm_f) * _sr_variance_proxy(rho_t)
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError(f"swa_weight_mode='dual_regime_sr' denominator invalid: {denom!r}.")
    return 1.0 / denom


@dataclass
class TailSwitchController:
    """CPU-only hysteresis state machine switching `IDLE <-> TAIL_ACTIVE` from Slot-11 `rho_t`."""

    lambda_sr: float = 0.04
    rho_enter: float = 0.50
    rho_exit: float = 0.65
    sub_ulp_min: float = 0.50
    patience: int = 3
    ema_alpha: float = 0.2
    state: str = "IDLE"
    active: bool = False
    rho_hat: float | None = None
    consec_count: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.patience = max(1, int(self.patience))
        if not (0.0 <= self.rho_enter < self.rho_exit and math.isfinite(self.rho_exit)):
            raise ValueError(
                f"Require finite 0.0 <= tail_rho_enter ({self.rho_enter}) < tail_rho_exit ({self.rho_exit})."
            )
        if not (
            0.0 < self.ema_alpha <= 1.0 and math.isfinite(self.lambda_sr) and self.lambda_sr >= 0.0
        ):
            raise ValueError(
                f"Invalid tail_ema_alpha={self.ema_alpha!r} or dual_regime_lambda_sr={self.lambda_sr!r}."
            )

    def observe(
        self,
        rho_t: float | None,
        sub_ulp_ratio: float | None = None,
        *,
        step: int | None = None,
        on_reset: Callable[[], None] | None = None,
    ) -> str:
        if rho_t is None or isinstance(rho_t, bool):
            return self.state
        rho_f = float(rho_t)
        if not math.isfinite(rho_f) or rho_f < 0.0:
            return self.state
        self.rho_hat = (
            rho_f
            if self.rho_hat is None
            else ((1.0 - self.ema_alpha) * self.rho_hat + self.ema_alpha * rho_f)
        )
        sub_ok = (
            sub_ulp_ratio is not None
            and not isinstance(sub_ulp_ratio, bool)
            and math.isfinite(float(sub_ulp_ratio))
            and float(sub_ulp_ratio) >= self.sub_ulp_min
        )
        if self.state == "IDLE":
            if self.rho_hat <= self.rho_enter and sub_ok:
                self.consec_count += 1
                if self.consec_count >= self.patience:
                    if on_reset is not None:
                        on_reset()
                    self.state, self.active, self.consec_count = "TAIL_ACTIVE", True, 0
                    self.events.append(
                        {"event": "IDLE->TAIL_ACTIVE", "step": step, "rho_hat": self.rho_hat}
                    )
            else:
                self.consec_count = 0
            return self.state
        if self.state == "TAIL_ACTIVE" and self.rho_hat >= self.rho_exit:
            if on_reset is not None:
                on_reset()
            self.state, self.active, self.consec_count = "IDLE", False, 0
            self.events.append(
                {"event": "TAIL_ACTIVE->IDLE", "step": step, "rho_hat": self.rho_hat}
            )
        return self.state


def reset_ema_tail_window(ema: Any) -> None:
    """Clear host-side EMA/SWA/window tail accumulators (`0 B` GPU VRAM)."""
    from .aggregators import PolyakWindowAggregator, WeightedSWAAggregator

    ema.wait()
    ema.num_updates = 0
    agg = ema._aggregator
    if isinstance(agg, WeightedSWAAggregator):
        agg.swa_weight_sums.clear()
        agg.swa_weight_spans.clear()
        return
    if isinstance(agg, PolyakWindowAggregator):
        for dq in agg.window_bufs.values():
            dq.clear()
        agg.window_sums.clear()
        agg.window_inc_steps.clear()
        agg.window_partials.clear()
        agg.window_nonfinite.clear()
        return
    import torch

    from ...core.primitives import unwrap_local

    with torch.no_grad():
        for name, p in ema._params_by_name.items():
            p_loc = unwrap_local(p)
            if p_loc.numel() > 0 and name in agg.shadows:
                agg.shadows[name].copy_(p_loc.detach().to(device="cpu", dtype=torch.float32))


class DualRegimeTailMixin:
    """Mixin adding Slot-11 hysteresis auto tail-switch while keeping `HostPolyakEMA` slim."""

    _tail_ctrl: TailSwitchController | None
    call_count: int
    _last_step: int

    def enable_auto_tail_switch(
        self,
        *,
        dual_regime_lambda_sr: float = 0.04,
        tail_rho_enter: float = 0.50,
        tail_rho_exit: float = 0.65,
        tail_sub_ulp_min: float = 0.50,
        tail_patience: int = 3,
        tail_ema_alpha: float = 0.2,
    ) -> Any:
        """Enable Slot-11 `rho_t` hysteresis auto tail-switch with `__init__` ABI unchanged."""
        self._tail_ctrl = TailSwitchController(
            dual_regime_lambda_sr,
            tail_rho_enter,
            tail_rho_exit,
            tail_sub_ulp_min,
            tail_patience,
            tail_ema_alpha,
        )
        return self

    @property
    def tail_state(self) -> str:
        return "MANUAL" if self._tail_ctrl is None else self._tail_ctrl.state

    @property
    def tail_active(self) -> bool:
        return True if self._tail_ctrl is None else self._tail_ctrl.active

    @property
    def rho_hat(self) -> float | None:
        return None if self._tail_ctrl is None else self._tail_ctrl.rho_hat

    @property
    def tail_switch_events(self) -> list[dict[str, Any]]:
        return [] if self._tail_ctrl is None else self._tail_ctrl.events

    def reset_tail_window(self) -> None:
        reset_ema_tail_window(self)

    def observe_tail_telemetry(
        self, rho_t: float | None, sub_ulp_ratio: float | None = None, *, step: int | None = None
    ) -> str:
        if self._tail_ctrl is None:
            return "MANUAL"
        return self._tail_ctrl.observe(
            rho_t, sub_ulp_ratio, step=step, on_reset=self.reset_tail_window
        )

    def _gate_tail_update(
        self, step: int | None, rho_t: float | None, sub_ulp_ratio: float | None
    ) -> tuple[bool, float | None, float]:
        if getattr(self, "_closed", False):
            raise RuntimeError("HostPolyakEMA.update() called after close().")
        if getattr(self, "_swapped_depth", 0) > 0:
            raise RuntimeError("HostPolyakEMA.update() cannot be called inside swap_for_eval().")
        ctrl = self._tail_ctrl
        if ctrl is not None and rho_t is not None:
            ctrl.observe(rho_t, sub_ulp_ratio, step=step, on_reset=self.reset_tail_window)
        if ctrl is not None and not ctrl.active:
            self.call_count = int(step) if step is not None else self.call_count + 1
            if step is not None:
                self._last_step = self.call_count
            return False, None, 0.04
        eff_rho = ctrl.rho_hat if (ctrl is not None and ctrl.rho_hat is not None) else rho_t
        return True, eff_rho, (0.04 if ctrl is None else ctrl.lambda_sr)
