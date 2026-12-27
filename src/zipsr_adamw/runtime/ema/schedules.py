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
"""Pure decay, warmup, EDM2 power-function, and SWA weight schedules (zero DMA dependencies)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn

from .dual_regime import (
    _swa_dual_regime_sr_weight,
    solve_dual_regime_kkt,
    solve_dual_regime_weights,
)

if TYPE_CHECKING:
    from .engine import HostPolyakEMA

EMAMode = Literal["ema", "polyak_window", "swa", "edm2_power"]
DecaySchedule = Literal["fixed", "linear_warmup", "diffusers_power", "edm2_power"]
SWAWeightMode = Literal[
    "uniform", "linear", "quadratic", "tail_uniform", "poly_suffix", "inv_lr", "dual_regime_sr"
]

EDM2_MAX_SIGMA_REL: float = 12.0**-0.5
_DEFAULT_UPDATE_EVERY: int = 10
_VALID_EMA_MODES: tuple[str, ...] = ("ema", "polyak_window", "swa", "edm2_power")
_VALID_DECAY_SCHEDULES: tuple[str, ...] = (
    "fixed",
    "linear_warmup",
    "diffusers_power",
    "edm2_power",
)
_VALID_SWA_WEIGHT_MODES: tuple[str, ...] = (
    "uniform",
    "linear",
    "quadratic",
    "tail_uniform",
    "poly_suffix",
    "inv_lr",
    "dual_regime_sr",
)
_TAIL_SWA_MODES: frozenset[str] = frozenset(
    {"tail_uniform", "poly_suffix", "inv_lr", "dual_regime_sr"}
)


def edm2_exp_to_std(gamma: float) -> float:
    """Clean-room Apache-2.0 utility: map EDM2 power exponent `gamma >= 0` to `sigma_rel`.

    Implements the CVPR 2024 power-function EMA relation
    `sigma_rel(gamma) = sqrt((gamma + 1) / ((gamma + 2)^2 * (gamma + 3)))` using pure `math`
    (zero `numpy` dependency, no code copied from `CC-BY-NC-SA-4.0` sources; utility only).
    """
    g = float(gamma)
    if not math.isfinite(g) or g < 0.0:
        raise ValueError(f"EDM2 gamma must be finite and >= 0.0, got {gamma!r}")
    return math.sqrt((g + 1.0) / (((g + 2.0) ** 2) * (g + 3.0)))


def edm2_std_to_exp(sigma_rel: float) -> float:
    """Clean-room Apache-2.0 utility: solve EDM2 cubic for exponent `gamma >= 0` from `sigma_rel`.

    Solves `x^3 + 7x^2 + (16 - c)x + (12 - c) = 0` (`c = sigma_rel**-2 >= 12.0`) on the unique
    non-negative root via safeguarded Newton-bisection in pure Python `math` (zero `numpy`
    dependency, `< 1e-13` accuracy; no code copied from `CC-BY-NC-SA-4.0` sources).
    """
    s = float(sigma_rel)
    if not math.isfinite(s) or s <= 0.0 or s > EDM2_MAX_SIGMA_REL * (1.0 + 1e-12):
        raise ValueError(
            f"EDM2 sigma_rel must be in (0.0, {EDM2_MAX_SIGMA_REL:.12f}] (12**-0.5), got {sigma_rel!r}"
        )
    s2 = s * s
    if s2 == 0.0:
        raise ValueError(f"EDM2 sigma_rel={sigma_rel!r} is too small (sigma_rel^2 underflowed).")
    c = 1.0 / s2
    if not math.isfinite(c):
        raise ValueError(f"EDM2 sigma_rel={sigma_rel!r} is too small (1/sigma_rel^2 overflowed).")
    if c <= 12.0:
        return 0.0

    def _f(x: float) -> float:
        return ((x + 7.0) * x + (16.0 - c)) * x + (12.0 - c)

    def _df(x: float) -> float:
        return (3.0 * x + 14.0) * x + (16.0 - c)

    lo = 0.0
    hi = max(1.0, math.sqrt(c))
    while _f(hi) < 0.0:
        next_hi = hi * 2.0
        if not math.isfinite(next_hi):
            raise ValueError(f"EDM2 bracket overflowed for sigma_rel={sigma_rel!r}")
        hi = next_hi
    x = 0.5 * (lo + hi)
    for _ in range(80):
        fx = _f(x)
        if fx < 0.0:
            lo = x
        else:
            hi = x
        if abs(fx) <= 1e-15 * max(1.0, c) and (hi - lo) <= 1e-15 * max(1.0, x):
            break
        dfx = _df(x)
        cand = x - fx / dfx if dfx > 0.0 else 0.5 * (lo + hi)
        x = cand if (lo < cand < hi) else 0.5 * (lo + hi)
    return x


def _validate_edm2_pair(
    *,
    sigma_rel: float | None,
    gamma: float | None,
    require_for_edm2: bool,
) -> tuple[float | None, float | None]:
    if sigma_rel is not None and gamma is not None:
        s = float(sigma_rel)
        g = float(gamma)
        g_from_s = edm2_std_to_exp(s)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"EDM2 gamma must be finite and > 0.0, got {gamma!r}")
        if not math.isclose(g_from_s, g, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Inconsistent EDM2 sigma_rel={sigma_rel!r} (gamma={g_from_s:.8g}) and gamma={gamma!r}."
            )
        return s, g
    if sigma_rel is not None:
        s = float(sigma_rel)
        return s, edm2_std_to_exp(s)
    if gamma is not None:
        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"EDM2 gamma must be finite and > 0.0, got {gamma!r}")
        return edm2_exp_to_std(g), g
    if require_for_edm2:
        s_def = 0.10
        return s_def, edm2_std_to_exp(s_def)
    return None, None


def _validate_hparams(
    *,
    mode: Any,
    decay: Any,
    update_every: Any,
    warmup_steps: Any,
    window_size: Any,
    staging_chunk_mb: int | None = None,
    sigma_rel: float | None = None,
    gamma: float | None = None,
    decay_schedule: Any = None,
    inv_gamma: float = 1.0,
    power: float = 0.75,
    min_decay: float = 0.0,
    update_after_step: int = 0,
    swa_weight_mode: Any = "uniform",
) -> tuple[
    EMAMode,
    float,
    int,
    int,
    int,
    DecaySchedule,
    float | None,
    float | None,
    float,
    float,
    float,
    int,
    SWAWeightMode,
]:
    if mode not in _VALID_EMA_MODES:
        raise ValueError(
            f"Unsupported HostPolyakEMA mode={mode!r}; expected one of {_VALID_EMA_MODES}."
        )
    dec_f = float(decay)
    if not (0.0 <= dec_f < 1.0):
        raise ValueError(f"decay must be in [0.0, 1.0), got {decay}")
    ue_i = int(update_every)
    if ue_i < 1:
        raise ValueError(f"update_every must be >= 1, got {update_every}")
    ws_i = int(warmup_steps)
    if ws_i < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    win_i = int(window_size)
    if win_i < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if staging_chunk_mb is not None and int(staging_chunk_mb) < 1:
        raise ValueError(f"staging_chunk_mb must be >= 1, got {staging_chunk_mb}")

    eff_sched = (
        ("edm2_power" if mode == "edm2_power" else "linear_warmup")
        if decay_schedule is None
        else str(decay_schedule)
    )
    if eff_sched not in _VALID_DECAY_SCHEDULES:
        raise ValueError(
            f"Unsupported decay_schedule={decay_schedule!r}; expected one of {_VALID_DECAY_SCHEDULES}."
        )
    inv_g_f = float(inv_gamma)
    if not math.isfinite(inv_g_f) or inv_g_f <= 0.0:
        raise ValueError(f"inv_gamma must be finite and > 0.0, got {inv_gamma!r}")
    pow_f = float(power)
    if not math.isfinite(pow_f) or pow_f <= 0.0:
        raise ValueError(f"power must be finite and > 0.0, got {power!r}")
    min_dec_f = float(min_decay)
    if not math.isfinite(min_dec_f) or not (0.0 <= min_dec_f < 1.0):
        raise ValueError(f"min_decay must be in [0.0, 1.0), got {min_decay!r}")
    if min_dec_f > dec_f:
        raise ValueError(f"min_decay ({min_dec_f}) must be <= decay ({dec_f}).")
    ua_i = int(update_after_step)
    if ua_i < 0:
        raise ValueError(f"update_after_step must be >= 0, got {update_after_step!r}")
    swa_wm_s = str(swa_weight_mode)
    if swa_wm_s not in _VALID_SWA_WEIGHT_MODES:
        raise ValueError(
            f"Unsupported swa_weight_mode={swa_weight_mode!r}; expected one of {_VALID_SWA_WEIGHT_MODES}."
        )
    need_edm2 = mode == "edm2_power" or eff_sched == "edm2_power"
    s_rel_v, gamma_v = _validate_edm2_pair(
        sigma_rel=sigma_rel, gamma=gamma, require_for_edm2=need_edm2
    )
    return (
        mode,
        dec_f,
        ue_i,
        ws_i,
        win_i,
        eff_sched,  # type: ignore[return-value]
        s_rel_v,
        gamma_v,
        inv_g_f,
        pow_f,
        min_dec_f,
        ua_i,
        swa_wm_s,
    )


def effective_ema_decay(
    *,
    mode: EMAMode,
    decay_schedule: DecaySchedule,
    decay: float,
    min_decay: float,
    warmup_steps: int,
    update_every: int,
    update_after_step: int,
    inv_gamma: float,
    power: float,
    gamma: float | None,
    update_idx: int,
    step_count: int,
) -> float:
    """Compute effective scalar EMA decay for `update_idx` / `step_count`."""
    if step_count <= update_after_step:
        return 0.0
    if mode == "edm2_power" or decay_schedule == "edm2_power":
        assert gamma is not None
        t_next = float(max(1, step_count - update_after_step))
        t_delta = float(min(update_every, max(1, step_count - update_after_step)))
        return max(0.0, min(1.0, (1.0 - t_delta / t_next) ** (gamma + 1.0)))
    if decay_schedule == "diffusers_power":
        s_eff = float(max(0, step_count - update_after_step - 1))
        val = 1.0 - (1.0 + s_eff / inv_gamma) ** (-power)
        return max(min_decay, min(decay, val))
    if decay_schedule == "fixed":
        return decay
    if warmup_steps > 0 and update_idx <= warmup_steps:
        return min(decay, (1.0 + float(update_idx)) / (10.0 + float(update_idx)))
    return decay


def check_host_ram_for_ema(required_bytes: int, *, safety_fraction: float = 0.90) -> None:
    """Fail fast before allocating 1x Host RAM FP32 EMA shadow buffers."""
    if required_bytes <= 0:
        return
    from .. import host_dma

    avail = host_dma.read_proc_mem_available_bytes()
    cg = host_dma._read_cgroup_remaining_bytes()
    cands = [v for v in (avail, cg) if v is not None]
    if not cands:
        return
    limit = int(min(cands) * float(safety_fraction))
    if int(required_bytes) > limit:
        raise MemoryError(
            f"HostPolyakEMA requires {required_bytes / float(1024**3):.2f} GiB host RAM "
            f"exceeding {int(safety_fraction * 100)}% of available {min(cands) / float(1024**3):.2f} GiB."
        )


def _req_unit_progress(mode: str, progress: float | None) -> float:
    if progress is None or isinstance(progress, bool):
        raise ValueError(f"swa_weight_mode={mode!r} requires finite progress in [0.0, 1.0], got {progress!r}.")  # fmt: skip
    p_f = float(progress)
    if not (math.isfinite(p_f) and 0.0 <= p_f <= 1.0):
        raise ValueError(f"swa_weight_mode={mode!r} requires finite progress in [0.0, 1.0], got {progress!r}.")  # fmt: skip
    return p_f


def _swa_inv_lr_weight(
    _update_idx: int, progress: float | None, lr: float | None, lr_max: float | None
) -> float:
    p_f = _req_unit_progress("inv_lr", progress)
    if lr is None or lr_max is None or isinstance(lr, bool) or isinstance(lr_max, bool):
        raise ValueError("swa_weight_mode='inv_lr' requires finite lr >= 0.0 and lr_max > 0.0.")  # fmt: skip
    lr_f, lrm_f = float(lr), float(lr_max)
    if not (math.isfinite(lr_f) and lr_f >= 0.0 and math.isfinite(lrm_f) and lrm_f > 0.0):
        raise ValueError(f"swa_weight_mode='inv_lr' requires finite lr >= 0.0 and lr_max > 0.0, got lr={lr!r}, lr_max={lr_max!r}.")  # fmt: skip
    if p_f < 0.50:
        return 0.0
    denom = lr_f + 0.05 * lrm_f
    if not (math.isfinite(denom) and denom > 0.0):
        raise ValueError(f"swa_weight_mode='inv_lr' denominator invalid: {denom!r}.")
    return 1.0 / denom


_SWA_WEIGHT_DISPATCH: dict[str, Any] = {
    "linear": lambda idx, _p, _lr, _lrm: float(idx),
    "quadratic": lambda idx, _p, _lr, _lrm: float(idx * idx),
    "tail_uniform": lambda _idx, p, _lr, _lrm: (
        1.0 if _req_unit_progress("tail_uniform", p) >= 0.75 else 0.0
    ),  # fmt: skip
    "poly_suffix": lambda _idx, p, _lr, _lrm: _req_unit_progress("poly_suffix", p) ** 4,
    "inv_lr": _swa_inv_lr_weight,
    "dual_regime_sr": _swa_dual_regime_sr_weight,
}


def swa_effective_weight(
    swa_weight_mode: SWAWeightMode,
    update_idx: int,
    sample_weight: float | None,
    *,
    progress: float | None = None,
    lr: float | None = None,
    lr_max: float | None = None,
    rho_t: float | None = None,
    lambda_sr: float = 0.04,
) -> float:
    """Compute per-update online SWA weight (incl. `tail_uniform`, `poly_suffix`, `inv_lr`, `dual_regime_sr`)."""
    if sample_weight is not None:
        out = float(sample_weight)
    elif swa_weight_mode == "dual_regime_sr":
        out = _swa_dual_regime_sr_weight(
            update_idx, progress, lr, lr_max, rho_t=rho_t, lambda_sr=lambda_sr
        )
    else:
        fn = _SWA_WEIGHT_DISPATCH.get(swa_weight_mode)
        out = fn(update_idx, progress, lr, lr_max) if fn is not None else 1.0
    if not math.isfinite(out):
        raise ValueError(f"swa_effective_weight produced non-finite value {out!r} for mode={swa_weight_mode!r}.")  # fmt: skip
    return out


def resolve_update_weight(
    mode: EMAMode,
    swa_weight_mode: SWAWeightMode,
    *,
    weight: float | None,
    progress: float | None,
    lr: float | None,
    lr_max: float | None,
    update_idx: int,
    rho_t: float | None = None,
    lambda_sr: float = 0.04,
) -> float | None:
    """Validate explicit `weight` or compute online tail-weighted SWA weight (`0.0` skips)."""
    if weight is not None:
        if isinstance(weight, bool):
            raise TypeError(f"HostPolyakEMA.update(weight=...) must be a positive finite float, got bool {weight!r}")  # fmt: skip
        if mode != "swa":
            raise ValueError(f"HostPolyakEMA.update(weight=...) is supported only in mode='swa', got mode={mode!r}")  # fmt: skip
        w_f = float(weight)
        if not math.isfinite(w_f) or w_f <= 0.0:
            raise ValueError(f"HostPolyakEMA.update(weight=...) must be finite and > 0.0, got {weight!r}")  # fmt: skip
        return w_f
    if mode == "swa" and swa_weight_mode in _TAIL_SWA_MODES:
        return swa_effective_weight(
            swa_weight_mode,
            update_idx,
            None,
            progress=progress,
            lr=lr,
            lr_max=lr_max,
            rho_t=rho_t,
            lambda_sr=lambda_sr,
        )
    return None


class HostEDM2MultiEMA:
    """Clean-room `0 B` GPU VRAM multi-profile EDM2 Power-Function EMA wrapper.

    Manages multiple `sigma_rel` profiles (default `(0.05, 0.10)`) while sharing the primary
    profile's pinned D2H staging slabs on accelerators so only one D2H copy runs per update.
    Apache-2.0 clean-room utility (no `numpy`, no code copied from `CC-BY-NC-SA-4.0` sources).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        stds: Iterable[float] = (0.05, 0.10),
        update_every: int = _DEFAULT_UPDATE_EVERY,
        update_after_step: int = 0,
        pin_shadow: bool = False,
        staging_chunk_mb: int = 64,
        async_cpu_thread: bool = True,
        include_buffers: bool = False,
        trainable_only: bool = True,
        restore_row_rms: bool = False,
    ) -> None:
        parsed: list[float] = [float(s) for s in stds]
        if not parsed:
            raise ValueError("HostEDM2MultiEMA requires at least one sigma_rel in `stds`.")
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"HostEDM2MultiEMA `stds` must be unique, got {parsed!r}.")
        self.profiles: tuple[float, ...] = tuple(parsed)
        from .engine import HostPolyakEMA

        self.emas: dict[float, HostPolyakEMA] = {}
        self._ema_list: list[HostPolyakEMA] = []
        for idx, s_rel in enumerate(self.profiles):
            ema = HostPolyakEMA(
                model,
                mode="edm2_power",
                sigma_rel=s_rel,
                update_every=update_every,
                update_after_step=update_after_step,
                pin_shadow=pin_shadow,
                staging_chunk_mb=staging_chunk_mb,
                async_cpu_thread=async_cpu_thread if idx == 0 else False,
                include_buffers=include_buffers,
                trainable_only=trainable_only,
                restore_row_rms=restore_row_rms,
            )
            if idx > 0:
                ema._staging_slabs.clear()
                ema._staging_slab_bytes = 0
            self.emas[s_rel] = ema
            self._ema_list.append(ema)
        self._primary: HostPolyakEMA = self._ema_list[0]
        self._secondaries: list[HostPolyakEMA] = self._ema_list[1:]
        self._orig_process_slab = self._primary._process_packed_slab_cpu
        if self._secondaries:

            def _fanout_process_slab(
                entries: list[tuple[str, int, torch.Tensor, bool, tuple[int, ...], int]],
                *,
                update_idx: int,
                step_count: int | None = None,
                ev_read: Any | None = None,
                slot_idx: int | None = None,
                sample_weight: float | None = None,
            ) -> None:
                try:
                    if ev_read is not None:
                        ev_read.synchronize()
                    for name, elem_offset, sample_1d, is_final, full_shape, full_numel in entries:
                        for ema_i in self._ema_list:
                            ema_i._apply_chunk_to_shadow(
                                name,
                                elem_offset,
                                sample_1d,
                                update_idx=update_idx,
                                step_count=step_count,
                                is_final_chunk=is_final,
                                full_shape=full_shape,
                                full_numel=full_numel,
                                sample_weight=sample_weight,
                            )
                finally:
                    if slot_idx is not None:
                        self._primary._slot_free[slot_idx].set()

            self._primary._process_packed_slab_cpu = _fanout_process_slab  # type: ignore[method-assign]

    def get_ema(self, sigma_rel: float) -> HostPolyakEMA:
        return self.emas[float(sigma_rel)]

    def update(self, step: int | None = None) -> bool:
        """Advance all EDM2 profiles using a single D2H pass on accelerators."""
        prev_updates = self._primary.num_updates
        did_update = self._primary.update(step=step)
        if did_update:
            for sec in self._secondaries:
                sec.call_count = self._primary.call_count
                sec._last_step = self._primary._last_step
                sec.num_updates = self._primary.num_updates
        elif self._primary.num_updates == prev_updates:
            for sec in self._secondaries:
                sec.call_count = self._primary.call_count
                sec._last_step = self._primary._last_step
        return did_update

    def wait(self) -> None:
        for ema in self._ema_list:
            ema.wait()

    def register_module(
        self,
        module_or_named_params: nn.Module | Iterable[tuple[str, torch.Tensor]],
        *,
        prefix: str = "",
    ) -> list[str]:
        added = self._primary.register_module(module_or_named_params, prefix=prefix)
        for sec in self._secondaries:
            sec.register_module(module_or_named_params, prefix=prefix)
            sec._staging_slabs.clear()
            sec._staging_slab_bytes = 0
        return added

    def refresh_trainable_params(self) -> list[str]:
        added = self._primary.refresh_trainable_params()
        for sec in self._secondaries:
            sec.refresh_trainable_params()
            sec._staging_slabs.clear()
            sec._staging_slab_bytes = 0
        return added

    @contextlib.contextmanager
    def swap_for_eval(self, sigma_rel: float | None = None) -> Iterator[None]:
        key = self.profiles[0] if sigma_rel is None else float(sigma_rel)
        self.wait()
        with self.emas[key].swap_for_eval():
            yield

    def copy_to_model(self, sigma_rel: float | None = None) -> None:
        key = self.profiles[0] if sigma_rel is None else float(sigma_rel)
        self.wait()
        self.emas[key].copy_to_model()

    def export_state_dict(self, sigma_rel: float | None = None) -> dict[str, torch.Tensor]:
        key = self.profiles[0] if sigma_rel is None else float(sigma_rel)
        self.wait()
        return self.emas[key].export_state_dict()

    def report_memory_bytes(self) -> dict[str, int]:
        self.wait()
        reps = [ema.report_memory_bytes() for ema in self._ema_list]
        return {
            "gpu_persistent_bytes": 0,
            "gpu_scratch_bytes": 0,
            "host_shadow_bytes": sum(r["host_shadow_bytes"] for r in reps),
            "host_staging_bytes": sum(r["host_staging_bytes"] for r in reps),
            "host_scratch_bytes": sum(r["host_scratch_bytes"] for r in reps),
            "host_window_bytes": sum(r["host_window_bytes"] for r in reps),
            "host_total_bytes": sum(r["host_total_bytes"] for r in reps),
            "num_profiles": len(self._ema_list),
            "num_tracked_tensors": reps[0]["num_tracked_tensors"] if reps else 0,
        }

    def state_dict(self) -> dict[str, Any]:
        self.wait()
        return {
            "profiles": [float(s) for s in self.profiles],
            "emas": {f"{s:.12g}": self.emas[s].state_dict() for s in self.profiles},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.wait()
        if "profiles" not in state_dict or "emas" not in state_dict:
            raise ValueError("HostEDM2MultiEMA state_dict missing 'profiles' or 'emas' key.")
        in_profiles = [float(s) for s in state_dict["profiles"]]
        if len(in_profiles) != len(self.profiles) or not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
            for a, b in zip(in_profiles, self.profiles, strict=True)
        ):
            raise ValueError(
                f"HostEDM2MultiEMA profiles mismatch: got {in_profiles}, expected {list(self.profiles)}"
            )
        in_emas = state_dict["emas"]
        for s in self.profiles:
            k = f"{s:.12g}"
            if k not in in_emas:
                raise ValueError(f"HostEDM2MultiEMA state_dict missing profile {k!r}.")
            self.emas[s].load_state_dict(in_emas[k])

    def close(self) -> None:
        self.wait()
        for ema in self._ema_list:
            ema.close()


__all__ = [
    "DecaySchedule",
    "EDM2_MAX_SIGMA_REL",
    "EMAMode",
    "HostEDM2MultiEMA",
    "SWAWeightMode",
    "_DEFAULT_UPDATE_EVERY",
    "_TAIL_SWA_MODES",
    "_VALID_DECAY_SCHEDULES",
    "_VALID_EMA_MODES",
    "_VALID_SWA_WEIGHT_MODES",
    "_validate_edm2_pair",
    "_validate_hparams",
    "check_host_ram_for_ema",
    "edm2_exp_to_std",
    "edm2_std_to_exp",
    "effective_ema_decay",
    "resolve_update_weight",
    "solve_dual_regime_kkt",
    "solve_dual_regime_weights",
    "swa_effective_weight",
]
