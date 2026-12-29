# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-4 optimizer monitor hook provider and step-stats recording helpers."""
from __future__ import annotations

from typing import Any

import torch

from ...core.runtime_hooks import set_active_monitor_provider

def record_optimizer_step_stats(
    monitor: Any | None,
    *,
    step: int | torch.Tensor,
    st: dict[str, Any] | None = None,
    lr_scale: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
) -> None:
    """Lightweight helper invoked by `ZipSRAdamW` without bloating `optim.py`."""
    if monitor is None or not monitor.enabled:
        return
    m_scale = st.get("m_scale") if st is not None else None
    v_scale = st.get("v_scale") if st is not None else None
    if m_scale is None and st is not None and "exp_avg" in st:
        m_obj = st["exp_avg"]
        m_scale = getattr(m_obj, "scale", None)
    if v_scale is None and st is not None and "exp_avg_sq" in st:
        v_obj = st["exp_avg_sq"]
        v_scale = getattr(v_obj, "scale", None)
    monitor.record_step_stats_from_tensors(
        step=step,
        m_scale=m_scale,
        v_scale=v_scale,
        active_mask=active_mask,
        lr_scale=lr_scale,
    )
def active_monitor_step(optimizer: Any) -> int | torch.Tensor:
    """Return the active monitor step cursor (device Tensor when `capturable=True`)."""
    st_t = getattr(optimizer, "_monitor_step_t", None)
    if isinstance(st_t, torch.Tensor):
        return st_t
    return int(getattr(optimizer, "_monitor_step_idx", 0))
def begin_opt_monitor(optimizer: Any, *, fallback_monitor: Any | None = None) -> None:
    """Start a monitor step once per optimizer step, using a device Tensor when `capturable=True`."""
    opt_mon = getattr(optimizer, "monitor", None)
    mon = opt_mon if opt_mon is not None else fallback_monitor
    if mon is None or not getattr(mon, "enabled", True):
        return
    if getattr(optimizer, "_monitor_step_begun", False):
        return
    eff_cap = bool(
        getattr(optimizer, "capturable", False)
        or any(bool(g.get("capturable", False)) for g in getattr(optimizer, "param_groups", ()))
    )
    if eff_cap and hasattr(optimizer, "_monitor_step_t"):
        st_t = getattr(optimizer, "_monitor_step_t", None)
        if not isinstance(st_t, torch.Tensor) or st_t.device != mon.device:
            st_t = torch.zeros((), dtype=torch.int64, device=mon.device)
            optimizer._monitor_step_t = st_t
        st_t.add_(1)
        mon.begin_step(st_t)
    else:
        nxt = int(getattr(optimizer, "_monitor_step_idx", 0)) + 1
        if hasattr(optimizer, "_monitor_step_idx"):
            optimizer._monitor_step_idx = nxt
        mon.begin_step(nxt)
    if hasattr(optimizer, "_monitor_step_begun"):
        optimizer._monitor_step_begun = True
def finish_opt_monitor(
    optimizer: Any,
    use_flush: bool = True,
    *,
    fallback_monitor: Any | None = None,
) -> None:
    """Close the active monitor step and trigger non-blocking flush when not capturable."""
    opt_mon = getattr(optimizer, "monitor", None)
    mon = opt_mon if opt_mon is not None else fallback_monitor
    if hasattr(optimizer, "_monitor_step_begun"):
        optimizer._monitor_step_begun = False
    if (
        mon is not None
        and getattr(mon, "enabled", True)
        and use_flush
        and not bool(getattr(optimizer, "capturable", False))
    ):
        mon.maybe_flush(int(getattr(optimizer, "_monitor_step_idx", 0)))
class _MonitorHookProvider:
    """Default `MonitorHookProtocol` implementation registered by `zipsr_adamw.monitor`."""
    def active_monitor_step(self, optimizer: Any) -> int | torch.Tensor:
        return active_monitor_step(optimizer)
    def begin_opt_monitor(self, optimizer: Any, *, fallback_monitor: Any = None) -> None:
        begin_opt_monitor(optimizer, fallback_monitor=fallback_monitor)
    def finish_opt_monitor(
        self,
        optimizer: Any,
        use_flush: bool = True,
        *,
        fallback_monitor: Any = None,
    ) -> None:
        finish_opt_monitor(optimizer, use_flush=use_flush, fallback_monitor=fallback_monitor)
    def record_optimizer_step_stats(
        self,
        monitor: Any,
        *,
        step: int | Any,
        st: dict[str, Any] | None = None,
        lr_scale: Any = None,
        active_mask: Any = None,
    ) -> None:
        record_optimizer_step_stats(
            monitor,
            step=step,
            st=st,
            lr_scale=lr_scale,
            active_mask=active_mask,
        )
_MONITOR_HOOK_PROVIDER = _MonitorHookProvider()
set_active_monitor_provider(_MONITOR_HOOK_PROVIDER)
