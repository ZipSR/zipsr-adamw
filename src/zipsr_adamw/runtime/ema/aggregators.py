# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Concrete `ShadowAggregator` implementations (`ema`, `polyak_window`, `swa`)."""
from __future__ import annotations
import math
import warnings
from collections import deque
from typing import Any
import torch
from .aggregator_base import (
    ShadowAggregator, _BaseShadowAggregator, _MAX_SCRATCH_F32_ELEMS,
    _align_up, _merge_weight_spans, _validate_window_entry as _validate_window_entry,
    build_validated_window_bufs, parse_swa_weight_spans, parse_swa_weight_sums,
)
from .schedules import DecaySchedule, EMAMode, SWAWeightMode, effective_ema_decay, swa_effective_weight
class ExponentialMovingAggregator(_BaseShadowAggregator):
    """Stateful exponential moving average aggregator (`mode='ema'` or `'edm2_power'`)."""
    def __init__(
        self,
        *,
        mode: EMAMode = "ema",
        decay: float = 0.999,
        decay_schedule: DecaySchedule = "linear_warmup",
        min_decay: float = 0.0,
        warmup_steps: int = 0,
        update_every: int = 10,
        update_after_step: int = 0,
        inv_gamma: float = 1.0,
        power: float = 0.75,
        gamma: float | None = None,
        **base_kw: Any,
    ) -> None:
        super().__init__(mode=mode, **base_kw)
        self.decay = float(decay)
        self.decay_schedule: DecaySchedule = decay_schedule
        self.min_decay = float(min_decay)
        self.warmup_steps = int(warmup_steps)
        self.update_every = int(update_every)
        self.update_after_step = int(update_after_step)
        self.inv_gamma = float(inv_gamma)
        self.power = float(power)
        self.gamma: float | None = gamma
    def effective_decay(self, update_idx: int, step_count: int) -> float:
        return effective_ema_decay(
            mode=self.mode,
            decay_schedule=self.decay_schedule,
            decay=self.decay,
            min_decay=self.min_decay,
            warmup_steps=self.warmup_steps,
            update_every=self.update_every,
            update_after_step=self.update_after_step,
            inv_gamma=self.inv_gamma,
            power=self.power,
            gamma=self.gamma,
            update_idx=update_idx,
            step_count=step_count,
        )
    def apply_chunk(
        self,
        name: str,
        elem_offset: int,
        sample_1d: torch.Tensor,
        *,
        update_idx: int,
        step_count: int | None = None,
        is_final_chunk: bool,
        full_shape: tuple[int, ...],
        full_numel: int,
        sample_weight: float | None = None,
    ) -> None:
        del is_final_chunk, full_shape, full_numel, sample_weight
        shadow_flat = self.shadows[name].view(-1)
        total_n = int(sample_1d.numel())
        step_elems = _MAX_SCRATCH_F32_ELEMS
        d = self.effective_decay(update_idx, int(update_idx if step_count is None else step_count))
        one_m_d = 1.0 - d
        for start in range(0, total_n, step_elems):
            end = min(start + step_elems, total_n)
            x_sl = self.to_f32_chunk(sample_1d[start:end])
            if not bool(torch.isfinite(x_sl).all().item()):
                warnings.warn(
                    f"ExponentialMovingAggregator skipped non-finite chunk for {name!r} at update={update_idx}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            s_sl = shadow_flat[elem_offset + start : elem_offset + end]
            if d == 0.0:
                s_sl.copy_(x_sl)
            else:
                s_sl.mul_(d).add_(x_sl, alpha=one_m_d)
class PolyakWindowAggregator(_BaseShadowAggregator):
    """Stateful `O(N)` incremental rolling-window Polyak aggregator (`mode='polyak_window'`)."""
    def __init__(
        self,
        *,
        window_size: int = 16,
        window_bufs: dict[str, deque[torch.Tensor]] | None = None,
        **base_kw: Any,
    ) -> None:
        super().__init__(mode="polyak_window", **base_kw)
        self.window_size = int(window_size)
        self.window_bufs: dict[str, deque[torch.Tensor]] = (
            {} if window_bufs is None else window_bufs
        )
        self.window_sums: dict[str, torch.Tensor] = {}
        self.window_inc_steps: dict[str, int] = {}
        self.window_partials: dict[str, torch.Tensor] = {}
        self.window_nonfinite: set[str] = set()
        if self.window_bufs:
            self.rebuild_window_sums()
    def register_shadow(self, name: str, loc: torch.Tensor, *, is_acc: bool) -> torch.Tensor:
        shadow = super().register_shadow(name, loc, is_acc=is_acc)
        self.window_bufs[name] = deque(maxlen=self.window_size)
        return shadow
    def rebuild_window_sums(self) -> None:
        self.window_sums.clear()
        self.window_inc_steps.clear()
        if self.window_size == 1:
            return
        for name, dq in self.window_bufs.items():
            if len(dq) == 0 or name not in self.shadows:
                continue
            shadow_flat = self.shadows[name].reshape(-1)
            full_numel = int(shadow_flat.numel())
            wsum = torch.zeros_like(shadow_flat, dtype=torch.float32)
            for item in dq:
                item_flat = item.reshape(-1)
                for start in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                    end = min(start + _MAX_SCRATCH_F32_ELEMS, full_numel)
                    wsum[start:end].add_(self.to_f32_chunk(item_flat[start:end]))
            self.window_sums[name] = wsum
            self.window_inc_steps[name] = 0
    def rebuild_window_bufs(self, raw_wb: Any = None, window_valid_len: Any = None) -> None:
        self.window_partials.clear()
        self.window_nonfinite.clear()
        self.window_bufs = build_validated_window_bufs(
            raw_wb,
            window_valid_len=window_valid_len,
            target_mode="polyak_window",
            target_window_size=self.window_size,
            expected_shadows=self.shadows,
        )
        self.rebuild_window_sums()
    def _assemble_snap(self, name: str, elem_offset: int, sample_1d: torch.Tensor, update_idx: int, is_final_chunk: bool, full_shape: tuple[int, ...], full_numel: int) -> torch.Tensor | None:
        chunk_finite = bool(torch.isfinite(sample_1d).all().item())
        if not chunk_finite:
            self.window_nonfinite.add(name)
            warnings.warn(f"PolyakWindowAggregator skipped non-finite chunk for {name!r} at update={update_idx}.", RuntimeWarning, stacklevel=2)
        if elem_offset == 0 and is_final_chunk:
            if name in self.window_nonfinite:
                self.window_nonfinite.discard(name)
                return None
            return sample_1d.detach().to(device="cpu", dtype=sample_1d.dtype).view(full_shape).clone()
        partial = self.window_partials.get(name)
        if partial is None or partial.numel() != full_numel or partial.dtype != sample_1d.dtype:
            partial = torch.empty(full_numel, dtype=sample_1d.dtype, device="cpu")
            self.window_partials[name] = partial
        if chunk_finite:
            partial[elem_offset : elem_offset + int(sample_1d.numel())].copy_(sample_1d.detach())
        if not is_final_chunk:
            return None
        snap = self.window_partials.pop(name).view(full_shape)
        if name in self.window_nonfinite:
            self.window_nonfinite.discard(name)
            return None
        return snap
    def _recompute_window_sum(self, name: str, buf: deque[torch.Tensor], shadow_flat: torch.Tensor, full_numel: int) -> torch.Tensor:
        wsum = self.window_sums.get(name)
        if wsum is None or wsum.shape != shadow_flat.shape or wsum.dtype != torch.float32:
            wsum = torch.empty_like(shadow_flat, dtype=torch.float32)
            self.window_sums[name] = wsum
        wsum.zero_()
        for item in buf:
            it_f = item.reshape(-1)
            for s in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
                e = min(s + _MAX_SCRATCH_F32_ELEMS, full_numel)
                wsum[s:e].add_(self.to_f32_chunk(it_f[s:e]))
        self.window_inc_steps[name] = 0
        return wsum
    def apply_chunk(self, name: str, elem_offset: int, sample_1d: torch.Tensor, *, update_idx: int, step_count: int | None = None, is_final_chunk: bool, full_shape: tuple[int, ...], full_numel: int, sample_weight: float | None = None) -> None:
        del step_count, sample_weight
        snap = self._assemble_snap(name, elem_offset, sample_1d, update_idx, is_final_chunk, full_shape, full_numel)
        if snap is None:
            return
        shadow_flat = self.shadows[name].view(-1)
        buf = self.window_bufs.setdefault(name, deque(maxlen=self.window_size))
        evicted = buf.popleft() if len(buf) >= self.window_size else None
        buf.append(snap)
        if self.window_size == 1:
            self.window_sums.pop(name, None)
            self.window_inc_steps.pop(name, None)
            shadow_flat.copy_(snap.reshape(-1))
            return
        wsum = self.window_sums.get(name)
        inc = self.window_inc_steps.get(name, 0)
        if wsum is None or wsum.shape != shadow_flat.shape or wsum.dtype != torch.float32 or inc >= self.window_size:
            wsum = self._recompute_window_sum(name, buf, shadow_flat, full_numel)
        elif not self._inc_window_sum(wsum, snap.reshape(-1), evicted.reshape(-1) if evicted is not None else None, full_numel):
            wsum = self._recompute_window_sum(name, buf, shadow_flat, full_numel)
        else:
            self.window_inc_steps[name] = inc + 1
        torch.div(wsum, float(len(buf)), out=shadow_flat)
    def _inc_window_sum(self, wsum: torch.Tensor, snap_f: torch.Tensor, ev_f: torch.Tensor | None, full_numel: int) -> bool:
        for s in range(0, full_numel, _MAX_SCRATCH_F32_ELEMS):
            e = min(s + _MAX_SCRATCH_F32_ELEMS, full_numel)
            sl = wsum[s:e]
            if ev_f is not None:
                sl.sub_(self.to_f32_chunk(ev_f[s:e]))
            sl.add_(self.to_f32_chunk(snap_f[s:e]))
            if not bool(torch.isfinite(sl).all().item()):
                return False
        return True
    def memory_bytes(self) -> dict[str, int]:
        rep = super().memory_bytes()
        rep["host_window_bytes"] = int(
            sum(
                item.numel() * item.element_size()
                for dq in self.window_bufs.values()
                for item in dq
            )
            + sum(t.numel() * t.element_size() for t in self.window_sums.values())
        )
        return rep
    def clear(self) -> None:
        super().clear()
        self.window_bufs.clear()
        self.window_sums.clear()
        self.window_inc_steps.clear()
        self.window_partials.clear()
        self.window_nonfinite.clear()
class WeightedSWAAggregator(_BaseShadowAggregator):
    """Stateful span-merged weighted Stochastic Weight Averaging aggregator (`mode='swa'`)."""
    def __init__(
        self,
        *,
        swa_weight_mode: SWAWeightMode = "uniform",
        swa_start_step: int = 0,
        swa_weight_sums: dict[str, float] | None = None,
        swa_weight_spans: dict[str, list[tuple[int, float]]] | None = None,
        **base_kw: Any,
    ) -> None:
        super().__init__(mode="swa", **base_kw)
        self.swa_weight_mode: SWAWeightMode = swa_weight_mode
        self.swa_start_step = int(swa_start_step)
        self.swa_weight_sums: dict[str, float] = {} if swa_weight_sums is None else swa_weight_sums
        self.swa_weight_spans: dict[str, list[tuple[int, float]]] = (
            {} if swa_weight_spans is None else swa_weight_spans
        )
    def effective_weight(self, update_idx: int, sample_weight: float | None) -> float:
        return swa_effective_weight(self.swa_weight_mode, update_idx, sample_weight)
    def ensure_spans(self, name: str, full_numel: int) -> list[tuple[int, float]]:
        spans = self.swa_weight_spans.get(name)
        if not spans or spans[-1][0] != full_numel:
            init_w = float(self.swa_weight_sums.get(name, 0.0))
            spans = [(full_numel, init_w)]
            self.swa_weight_spans[name] = spans
        return spans
    def check_overflow(self, next_update_idx: int, sample_weight: float | None) -> None:
        chk_w = self.effective_weight(next_update_idx, sample_weight)
        for pname in self.shadows:
            sp = self.swa_weight_spans.get(pname)
            max_w = (
                max((w for _, w in sp), default=0.0)
                if sp
                else float(self.swa_weight_sums.get(pname, 0.0))
            )
            if not math.isfinite(max_w + chk_w):
                raise OverflowError(
                    f"WeightedSWAAggregator SWA weight sum overflowed for {pname!r}: "
                    f"prev={max_w!r} + weight={chk_w!r}"
                )
    def _merge_span_slice(self, spans: list[tuple[int, float]], abs_pos: int, abs_end: int, x_sl: torch.Tensor, shadow_flat: torch.Tensor, eff_w: float) -> list[tuple[int, float]]:
        new_spans: list[tuple[int, float]] = []
        seg_start = 0
        for span_end, prev_cw in spans:
            if span_end <= abs_pos or seg_start >= abs_end:
                new_spans.append((span_end, prev_cw))
                seg_start = span_end
                continue
            if seg_start < abs_pos:
                new_spans.append((abs_pos, prev_cw))
            ov_s, ov_e = max(seg_start, abs_pos), min(span_end, abs_end)
            x_seg, s_seg, new_cw = x_sl[ov_s - abs_pos : ov_e - abs_pos], shadow_flat[ov_s:ov_e], prev_cw + eff_w
            if prev_cw <= 0.0:
                s_seg.copy_(x_seg)
            else:
                s_seg.add_(x_seg - s_seg, alpha=eff_w / new_cw)
            new_spans.append((ov_e, new_cw))
            if ov_e < span_end:
                new_spans.append((span_end, prev_cw))
            seg_start = span_end
        return _merge_weight_spans(new_spans)
    def apply_chunk(self, name: str, elem_offset: int, sample_1d: torch.Tensor, *, update_idx: int, step_count: int | None = None, is_final_chunk: bool, full_shape: tuple[int, ...], full_numel: int, sample_weight: float | None = None) -> None:
        del step_count, full_shape
        eff_w = self.effective_weight(update_idx, sample_weight)
        if eff_w == 0.0:
            return
        spans = self.ensure_spans(name, full_numel)
        for _end_idx, cw_v in spans:
            if not math.isfinite(cw_v + eff_w):
                raise OverflowError(f"WeightedSWAAggregator SWA weight sum overflowed for {name!r}: prev={cw_v!r} + weight={eff_w!r}")
        shadow_flat, total_n = self.shadows[name].view(-1), int(sample_1d.numel())
        for start in range(0, total_n, _MAX_SCRATCH_F32_ELEMS):
            end = min(start + _MAX_SCRATCH_F32_ELEMS, total_n)
            x_sl = self.to_f32_chunk(sample_1d[start:end])
            if not bool(torch.isfinite(x_sl).all().item()):
                warnings.warn(f"WeightedSWAAggregator skipped non-finite chunk for {name!r} at update={update_idx}.", RuntimeWarning, stacklevel=2)
                continue
            spans = self._merge_span_slice(spans, elem_offset + start, elem_offset + end, x_sl, shadow_flat, eff_w)
            self.swa_weight_spans[name] = spans
        if is_final_chunk:
            self.swa_weight_sums[name] = max((w for _, w in spans), default=0.0)
    def clear(self) -> None:
        super().clear()
        self.swa_weight_sums.clear()
        self.swa_weight_spans.clear()
def create_shadow_aggregator(
    mode: EMAMode,
    *,
    decay: float = 0.999,
    decay_schedule: DecaySchedule = "linear_warmup",
    min_decay: float = 0.0,
    warmup_steps: int = 0,
    update_every: int = 10,
    update_after_step: int = 0,
    inv_gamma: float = 1.0,
    power: float = 0.75,
    gamma: float | None = None,
    window_size: int = 16,
    swa_weight_mode: SWAWeightMode = "uniform",
    pin_shadow: bool = False,
    restore_row_rms: bool = False,
    shadows: dict[str, torch.Tensor] | None = None,
    cpu_f32_scratch: torch.Tensor | None = None,
    max_param_numel: int = 0,
    needs_f32_scratch: bool = False,
    emb_param_names: set[str] | None = None,
    window_bufs: dict[str, deque[torch.Tensor]] | None = None,
    swa_weight_sums: dict[str, float] | None = None,
    swa_weight_spans: dict[str, list[tuple[int, float]]] | None = None,
) -> _BaseShadowAggregator:
    """Instantiate the concrete stateful `ShadowAggregator` matching `mode`."""
    base_kw: dict[str, Any] = {
        "pin_shadow": pin_shadow,
        "restore_row_rms": restore_row_rms,
        "shadows": shadows,
        "cpu_f32_scratch": cpu_f32_scratch,
        "max_param_numel": max_param_numel,
        "needs_f32_scratch": needs_f32_scratch,
        "emb_param_names": emb_param_names,
    }
    if mode == "polyak_window":
        return PolyakWindowAggregator(window_size=window_size, window_bufs=window_bufs, **base_kw)
    if mode == "swa":
        return WeightedSWAAggregator(
            swa_weight_mode=swa_weight_mode,
            swa_start_step=update_after_step,
            swa_weight_sums=swa_weight_sums,
            swa_weight_spans=swa_weight_spans,
            **base_kw,
        )
    return ExponentialMovingAggregator(
        mode=mode,
        decay=decay,
        decay_schedule=decay_schedule,
        min_decay=min_decay,
        warmup_steps=warmup_steps,
        update_every=update_every,
        update_after_step=update_after_step,
        inv_gamma=inv_gamma,
        power=power,
        gamma=gamma,
        **base_kw,
    )
__all__ = [
    "ExponentialMovingAggregator",
    "PolyakWindowAggregator",
    "ShadowAggregator",
    "WeightedSWAAggregator",
    "_BaseShadowAggregator",
    "_MAX_SCRATCH_F32_ELEMS",
    "_align_up",
    "_merge_weight_spans",
    "build_validated_window_bufs",
    "create_shadow_aggregator",
    "parse_swa_weight_spans",
    "parse_swa_weight_sums",
]
