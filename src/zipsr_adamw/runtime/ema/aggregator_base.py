# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Base `ShadowAggregator` protocol, host-shadow owner, and window/SWA parsers."""
from __future__ import annotations
import math
from collections import deque
from typing import Any, Protocol, runtime_checkable
import torch
from ...core.primitives import unwrap_local as _unwrap_local
from ..host_dma import safe_pin_memory
from .schedules import EMAMode
_MAX_SCRATCH_F32_ELEMS: int = 16 * 1024 * 1024  # 64 MiB max reusable CPU FP32 scratch
@runtime_checkable
class ShadowAggregator(Protocol):
    """Chunked host-FP32 shadow state owner shared by EMA, Polyak-window, and SWA engines."""
    mode: EMAMode
    shadows: dict[str, torch.Tensor]
    cpu_f32_scratch: torch.Tensor | None
    max_param_numel: int
    needs_f32_scratch: bool
    pin_shadow: bool
    restore_row_rms: bool
    emb_param_names: set[str]
    def register_shadow(self, name: str, loc: torch.Tensor, *, is_acc: bool) -> torch.Tensor: ...
    def ensure_cpu_scratch(self) -> None: ...
    def to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor: ...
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
    ) -> None: ...
    def eval_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor: ...
    def memory_bytes(self) -> dict[str, int]: ...
    def clear(self) -> None: ...
def _align_up(val: int, align: int = 16) -> int:
    return ((val + align - 1) // align) * align
def _merge_weight_spans(spans: list[tuple[int, float]]) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for end_idx, w in spans:
        if out and out[-1][1] == w:
            out[-1] = (end_idx, w)
        else:
            out.append((end_idx, w))
    return out
def _validate_window_entry(
    k: str, entry: Any, exp_sh: torch.Tensor, wl_map: dict[str, Any], max_w: int
) -> deque[torch.Tensor]:
    dq: deque[torch.Tensor] = deque(maxlen=max_w)
    if entry is None:
        return dq
    if isinstance(entry, torch.Tensor):
        loc = _unwrap_local(entry).detach().to(device="cpu")
        if loc.ndim != exp_sh.ndim + 1 or tuple(loc.shape[1:]) != tuple(exp_sh.shape):
            raise ValueError(
                f"EMA window_bufs shape mismatch for {k!r}: got {tuple(loc.shape)}, "
                f"expected (W, {', '.join(str(d) for d in exp_sh.shape)})"
            )
        n_valid = max(0, min(int(wl_map.get(k, int(loc.shape[0]))), int(loc.shape[0]), max_w))
        for i in range(n_valid):
            dq.append(loc[i].contiguous().clone())
        return dq
    if not isinstance(entry, (list, tuple, deque)):
        raise TypeError(f"Unsupported window_bufs entry type for {k!r}: {type(entry).__name__}")
    for item in entry:
        if not isinstance(item, torch.Tensor):
            raise TypeError(f"Expected Tensor in window_bufs[{k!r}], got {type(item).__name__}")
        loc = _unwrap_local(item).detach().to(device="cpu")
        if tuple(loc.shape) != tuple(exp_sh.shape):
            raise ValueError(
                f"EMA window_bufs shape mismatch for {k!r}: got {tuple(loc.shape)}, expected {tuple(exp_sh.shape)}"
            )
        dq.append(loc.contiguous().clone())
    return dq
def build_validated_window_bufs(
    raw_wb: Any,
    *,
    window_valid_len: Any = None,
    target_mode: EMAMode,
    target_window_size: int,
    expected_shadows: dict[str, torch.Tensor],
) -> dict[str, deque[torch.Tensor]]:
    if target_mode != "polyak_window":
        return {}
    if not isinstance(raw_wb, dict):
        return {k: deque(maxlen=target_window_size) for k in expected_shadows}
    wl_map = window_valid_len if isinstance(window_valid_len, dict) else {}
    return {
        k: _validate_window_entry(k, raw_wb.get(k), exp_sh, wl_map, target_window_size)
        for k, exp_sh in expected_shadows.items()
    }
def parse_swa_weight_sums(
    raw_ws: Any,
    *,
    target_mode: EMAMode,
    num_updates: int,
    expected_shadows: dict[str, torch.Tensor],
) -> dict[str, float]:
    if target_mode != "swa":
        return {}
    if raw_ws is None:
        return {k: float(num_updates) for k in expected_shadows} if num_updates > 0 else {}
    if not isinstance(raw_ws, dict):
        raise TypeError(f"EMA swa_weight_sums must be a dict or None, got {type(raw_ws).__name__}")
    out: dict[str, float] = {}
    for k, v in raw_ws.items():
        if k not in expected_shadows:
            continue
        if isinstance(v, bool):
            raise TypeError(f"EMA swa_weight_sums[{k!r}] must be float, got bool {v!r}")
        vf = float(v)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"EMA swa_weight_sums[{k!r}] must be finite and >= 0.0, got {v!r}")
        if vf > 0.0:
            out[k] = vf
    return out
def _parse_single_swa_spans(k: str, vals: Any, full_numel: int) -> list[tuple[int, float]]:
    if not isinstance(vals, (list, tuple)) or len(vals) == 0:
        raise TypeError(f"EMA swa_weight_spans[{k!r}] must be a non-empty list/tuple of (end_idx, weight)")
    parsed: list[tuple[int, float]] = []
    prev_end = 0
    for item in vals:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise TypeError(f"EMA swa_weight_spans[{k!r}] entries must be 2-element (end_idx, weight)")
        end_idx, w = item
        if isinstance(end_idx, bool) or not isinstance(end_idx, int):
            raise TypeError(f"EMA swa_weight_spans[{k!r}] endpoint must be int, got {end_idx!r}")
        if not (prev_end < end_idx <= full_numel):
            raise ValueError(f"EMA swa_weight_spans[{k!r}] endpoints must be strictly increasing in (0, {full_numel}], got {end_idx} after {prev_end}")
        if isinstance(w, bool):
            raise TypeError(f"EMA swa_weight_spans[{k!r}] weight must be float, got bool")
        vf = float(w)
        if not math.isfinite(vf) or vf < 0.0:
            raise ValueError(f"EMA swa_weight_spans[{k!r}] weights must be finite and >= 0.0, got {w!r}")
        parsed.append((end_idx, vf))
        prev_end = end_idx
    if prev_end != full_numel:
        raise ValueError(f"EMA swa_weight_spans[{k!r}] must end at full_numel={full_numel}, got {prev_end}")
    return _merge_weight_spans(parsed)
def parse_swa_weight_spans(raw_sp: Any, *, target_mode: EMAMode, swa_weight_sums: dict[str, float], expected_shadows: dict[str, torch.Tensor]) -> dict[str, list[tuple[int, float]]]:
    if target_mode != "swa" or raw_sp is None:
        return {}
    if not isinstance(raw_sp, dict):
        raise TypeError(f"EMA swa_weight_spans must be a dict or None, got {type(raw_sp).__name__}")
    out: dict[str, list[tuple[int, float]]] = {}
    for k, vals in raw_sp.items():
        full_numel = int(expected_shadows[k].numel()) if k in expected_shadows else 0
        if full_numel == 0:
            continue
        merged = _parse_single_swa_spans(k, vals, full_numel)
        out[k] = merged
        max_w = max(w for _, w in merged)
        if max_w > 0.0:
            swa_weight_sums[k] = max_w
        else:
            swa_weight_sums.pop(k, None)
    return out
class _BaseShadowAggregator:
    """Owns persistent host-FP32 shadow tensors, reusable CPU FP32 scratch, and row-RMS scaling."""
    def __init__(
        self,
        *,
        mode: EMAMode,
        pin_shadow: bool = False,
        restore_row_rms: bool = False,
        shadows: dict[str, torch.Tensor] | None = None,
        cpu_f32_scratch: torch.Tensor | None = None,
        max_param_numel: int = 0,
        needs_f32_scratch: bool = False,
        emb_param_names: set[str] | None = None,
    ) -> None:
        self.mode: EMAMode = mode
        self.pin_shadow = bool(pin_shadow)
        self.restore_row_rms = bool(restore_row_rms)
        self.shadows: dict[str, torch.Tensor] = {} if shadows is None else shadows
        self.cpu_f32_scratch: torch.Tensor | None = cpu_f32_scratch
        self.max_param_numel: int = int(max_param_numel)
        self.needs_f32_scratch: bool = bool(needs_f32_scratch)
        self.emb_param_names: set[str] = set() if emb_param_names is None else emb_param_names
    def register_shadow(self, name: str, loc: torch.Tensor, *, is_acc: bool) -> torch.Tensor:
        """Register one host-FP32 shadow copy (strictly pinned via `runtime/host_dma.py`)."""
        self.max_param_numel = max(self.max_param_numel, int(loc.numel()))
        if loc.dtype is not torch.float32:
            self.needs_f32_scratch = True
        shadow = loc.detach().to(device="cpu", dtype=torch.float32).clone()
        shadow = safe_pin_memory(
            shadow,
            device=loc.device if is_acc else None,
            enabled=self.pin_shadow and is_acc,
        )
        self.shadows[name] = shadow
        return shadow
    def ensure_cpu_scratch(self) -> None:
        """Allocate or grow the reusable CPU FP32 scratch buffer up to `_MAX_SCRATCH_F32_ELEMS`."""
        if not self.needs_f32_scratch:
            return
        scratch_elems = min(self.max_param_numel, _MAX_SCRATCH_F32_ELEMS)
        cur_elems = int(self.cpu_f32_scratch.numel()) if self.cpu_f32_scratch is not None else 0
        if scratch_elems > cur_elems:
            self.cpu_f32_scratch = torch.empty(scratch_elems, dtype=torch.float32, device="cpu")
    def to_f32_chunk(self, src_1d: torch.Tensor) -> torch.Tensor:
        if src_1d.dtype is torch.float32:
            return src_1d
        n = int(src_1d.numel())
        if self.cpu_f32_scratch is None or self.cpu_f32_scratch.numel() < n:
            cap = max(n, min(self.max_param_numel, _MAX_SCRATCH_F32_ELEMS))
            self.cpu_f32_scratch = torch.empty(cap, dtype=torch.float32, device="cpu")
        x_f32 = self.cpu_f32_scratch[:n]
        x_f32.copy_(src_1d)
        return x_f32
    def eval_tensor(self, name: str, p_loc: torch.Tensor) -> torch.Tensor:
        """Return CPU FP32 shadow, optionally restoring live `theta_T` row L2 norms."""
        shadow = self.shadows[name]
        if (
            not self.restore_row_rms
            or p_loc.ndim != 2
            or name in self.emb_param_names
            or name.startswith("__buffer__.")
        ):
            return shadow
        live_norm = p_loc.detach().to(device="cpu", dtype=torch.float32).norm(dim=-1, keepdim=True)
        avg_norm = shadow.norm(dim=-1, keepdim=True)
        scale = torch.where(
            torch.isfinite(live_norm) & (avg_norm > 1e-12),
            live_norm / avg_norm.clamp_min(1e-12),
            torch.ones_like(avg_norm),
        )
        return shadow * scale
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
        raise NotImplementedError
    def memory_bytes(self) -> dict[str, int]:
        shadow_bytes = sum(t.numel() * t.element_size() for t in self.shadows.values())
        scratch_bytes = (
            int(self.cpu_f32_scratch.numel() * self.cpu_f32_scratch.element_size())
            if self.cpu_f32_scratch is not None
            else 0
        )
        return {
            "host_shadow_bytes": int(shadow_bytes),
            "host_scratch_bytes": int(scratch_bytes),
            "host_window_bytes": 0,
        }
    def clear(self) -> None:
        self.shadows.clear()
        self.cpu_f32_scratch = None
