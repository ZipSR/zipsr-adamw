# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""HostPolyakEMA tracking initialization, shadow loading, and DCP state serialization."""

from __future__ import annotations
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast
import torch
import torch.nn as nn
from ...core.primitives import contiguous_stride, cpu_mirror_mesh, is_dtensor as _is_dtensor
from ...core.primitives import unwrap_local as _unwrap_local
from ...core.runtime_hooks import get_host_weight
from ...grouping import _DIRECT_EMBED_PARAM_TOKENS, _name_matches_patterns
from ..host_dma import safe_pin_memory
from .aggregators import PolyakWindowAggregator, WeightedSWAAggregator
from .schedules import check_host_ram_for_ema

try:
    from torch.distributed.checkpoint.stateful import Stateful as _DCPStatefulBase
except Exception:

    class _DCPStatefulBase:  # type: ignore[no-redef]
        pass


_WARN_LARGE_MODEL_BYTES: int = 2 * (1024**3)  # 2 GiB


def _unwrap_live_local(t: torch.Tensor) -> torch.Tensor:
    loc = _unwrap_local(t)
    if loc.numel() == 0:
        hw = get_host_weight(t)
        if isinstance(hw, torch.Tensor) and hw.numel() > 0:
            return _unwrap_local(hw)
    return loc


def _shutdown_executor_box(exec_box: list[ThreadPoolExecutor | None]) -> None:
    ex = exec_box[0]
    exec_box[0] = None
    if ex is not None:
        ex.shutdown(wait=False)


def _init_ema_tracked(ema: Any, model: nn.Module) -> None:
    emb_ids = {id(ep) for m in model.modules() if isinstance(m, nn.Embedding) for ep in m.parameters(recurse=False)}  # fmt: skip
    seen: set[int] = set()
    req_b = sum(int(_unwrap_live_local(p).numel()) * 4 for p in {id(p): p for p in model.parameters() if p.is_floating_point() and (not ema.trainable_only or p.requires_grad)}.values())  # fmt: skip
    check_host_ram_for_ema(req_b)
    for name, p in model.named_parameters():
        if (
            p.is_floating_point()
            and (not ema.trainable_only or p.requires_grad)
            and id(p) not in seen
        ):
            seen.add(id(p))
            if id(p) in emb_ids or any(t in name.lower() for t in ("embed", "wte", "wpe")) or _name_matches_patterns(name, _DIRECT_EMBED_PARAM_TOKENS):  # fmt: skip
                ema._aggregator.emb_param_names.add(name)
            ema._register_tensor(name, p)
    if ema.include_buffers:
        for name, b in model.named_buffers():
            if b.is_floating_point() and id(b) not in seen:
                seen.add(id(b))
                ema._register_tensor(f"__buffer__.{name}", b)
    if not ema._aggregator.shadows:
        warnings.warn(
            "HostPolyakEMA initialized with 0 tracked floating-point parameters (check trainable_only=True on frozen models before attaching LoRA/unfreezing).",
            UserWarning,
            stacklevel=2,
        )
    if ema._total_acc_bytes >= _WARN_LARGE_MODEL_BYTES and ema.update_every == 1:
        warnings.warn(
            f"HostPolyakEMA tracks {float(ema._total_acc_bytes) / float(1024**3):.2f} GiB of accelerator weights with update_every=1; recommend update_every=10..50 (default 10).",
            UserWarning,
            stacklevel=2,
        )


def _load_ema_shadows(
    ema: Any, inc: dict[str, Any], label: str, is_dcp: bool
) -> dict[str, torch.Tensor]:
    old_agg = ema._aggregator
    if set(inc) != set(old_agg.shadows):
        raise ValueError(
            f"{label} shadow keys mismatch: {sorted(inc)} vs {sorted(old_agg.shadows)}"
        )
    new_sh: dict[str, torch.Tensor] = {}
    for nm, val in inc.items():
        if is_dcp and not isinstance(val, torch.Tensor):
            raise TypeError(f"Expected Tensor for EMA shadow {nm!r}, got {type(val).__name__}")
        loc = _unwrap_local(val).detach().to(device="cpu", dtype=torch.float32)
        if is_dcp:
            loc = loc.clone()
        if loc.shape != old_agg.shadows[nm].shape:
            raise ValueError(
                f"EMA shadow shape mismatch for {nm!r}: {tuple(loc.shape)} vs {tuple(old_agg.shadows[nm].shape)}"
            )
        tdev = _unwrap_local(ema._params_by_name[nm]).device
        new_sh[nm] = (
            safe_pin_memory(
                loc,
                device=tdev if tdev.type != "cpu" else None,
                enabled=old_agg.pin_shadow and tdev.type != "cpu",
            )
            if is_dcp
            else loc
        )
    return new_sh


def _apply_ema_hparams(
    ema: Any, hp: tuple[Any, ...], sd: dict[str, Any], n_upd: int, is_dcp: bool
) -> None:
    (ema.mode, ema.decay, ema.update_every, ema.warmup_steps, ema.window_size, ema.decay_schedule, ema.sigma_rel, ema.gamma, ema.inv_gamma, ema.power, ema.min_decay, ema.update_after_step, ema.swa_weight_mode) = hp  # fmt: skip
    ema.num_updates = n_upd
    ema.call_count = int(sd.get("call_count", ema.call_count if is_dcp else 0))
    ema._last_step = int(sd.get("last_step", 0))


def _materialize_dtensor(template: torch.Tensor, local_cpu: torch.Tensor) -> torch.Tensor:
    loc = local_cpu.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    if not _is_dtensor(template):
        return loc
    cpu_mesh = cpu_mirror_mesh(getattr(template, "device_mesh", None))
    if cpu_mesh is None:
        return loc
    from torch.distributed.tensor import DTensor

    gs = tuple(int(s) for s in template.shape)
    return DTensor.from_local(
        loc,
        device_mesh=cpu_mesh,
        placements=cast(Any, template).placements,
        run_check=False,
        shape=torch.Size(gs),
        stride=contiguous_stride(gs),
    )


def _materialize_window_stack(
    template: torch.Tensor,
    dq: deque[torch.Tensor],
    *,
    window_size: int,
    local_shape: tuple[int, ...],
) -> torch.Tensor:
    dt = dq[-1].dtype if len(dq) > 0 else _unwrap_local(template).dtype
    stk = torch.zeros((int(window_size),) + tuple(local_shape), dtype=dt, device="cpu")
    for i, item in enumerate(list(dq)[-int(window_size) :]):
        il = _unwrap_local(item).detach().to(device="cpu", dtype=dt)
        if tuple(il.shape) != tuple(local_shape):
            raise ValueError(
                f"EMA window snapshot shape mismatch: {tuple(il.shape)} vs {tuple(local_shape)}"
            )
        stk[i].copy_(il)
    if not _is_dtensor(template):
        return stk
    cpu_mesh = cpu_mirror_mesh(getattr(template, "device_mesh", None))
    if cpu_mesh is None:
        return stk
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Shard

    gs = (int(window_size),) + tuple(int(s) for s in template.shape)
    pls = tuple(
        Shard(int(p.dim) + 1) if isinstance(p, Shard) else p for p in cast(Any, template).placements
    )
    return DTensor.from_local(
        stk,
        device_mesh=cpu_mesh,
        placements=pls,
        run_check=False,
        shape=torch.Size(gs),
        stride=contiguous_stride(gs),
    )


def _serialize_ema_meta(ema: Any) -> dict[str, Any]:
    agg = ema._aggregator
    ss = agg.swa_weight_sums if isinstance(agg, WeightedSWAAggregator) else {}
    sp = agg.swa_weight_spans if isinstance(agg, WeightedSWAAggregator) else {}
    return {
        "mode": ema.mode,
        "decay": ema.decay,
        "update_every": ema.update_every,
        "warmup_steps": ema.warmup_steps,
        "window_size": ema.window_size,
        "num_updates": ema.num_updates,
        "call_count": ema.call_count,
        "last_step": int(ema._last_step),
        "restore_row_rms": bool(agg.restore_row_rms),
        "sigma_rel": ema.sigma_rel,
        "gamma": ema.gamma,
        "decay_schedule": ema.decay_schedule,
        "inv_gamma": ema.inv_gamma,
        "power": ema.power,
        "min_decay": ema.min_decay,
        "update_after_step": ema.update_after_step,
        "swa_weight_mode": ema.swa_weight_mode,
        "swa_weight_sums": {k: float(v) for k, v in ss.items()},
        "swa_weight_spans": {k: [[int(e), float(w)] for e, w in x] for k, x in sp.items()},
    }


def build_ema_state_dict(ema: Any) -> dict[str, Any]:
    ema.wait()
    agg = ema._aggregator
    out = _serialize_ema_meta(ema)
    out["shadows"] = {k: v.detach().cpu().clone() for k, v in agg.shadows.items()}
    wb = agg.window_bufs if isinstance(agg, PolyakWindowAggregator) else {}
    out["window_bufs"] = {k: [x.detach().cpu().clone() for x in dq] for k, dq in wb.items()}
    return out


class _HostEMADCPStateful(_DCPStatefulBase):
    def __init__(self, ema: Any) -> None:
        self._ema = ema

    def state_dict(self) -> dict[str, Any]:
        self._ema.wait()
        agg = self._ema._aggregator
        sh_out, wb_out, wl_out = {}, {}, {}
        wb = agg.window_bufs if isinstance(agg, PolyakWindowAggregator) else {}
        for nm, sc in agg.shadows.items():
            p = self._ema._params_by_name[nm]
            sh_out[nm] = _materialize_dtensor(p, sc) if _is_dtensor(p) else sc.detach().clone()
            if isinstance(agg, PolyakWindowAggregator):
                dq = wb.get(nm, deque(maxlen=self._ema.window_size))
                wb_out[nm] = _materialize_window_stack(
                    p, dq, window_size=self._ema.window_size, local_shape=tuple(sc.shape)
                )
                wl_out[nm] = min(len(dq), self._ema.window_size)
        out = _serialize_ema_meta(self._ema)
        out.update({"shadows": sh_out, "window_bufs": wb_out, "window_valid_len": wl_out})
        return out

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        from .engine import _apply_loaded_state

        _apply_loaded_state(self._ema, state_dict, is_dcp=True)
