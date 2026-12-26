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
"""Pinned host-RAM offload wrapper for `ZipSRAdamW` with 4096-byte aligned slab pooling.

Aligns with ROCm/CUDA/XPU-safe pinned host offload semantics:
  - 4-bit optimizer states (`m_q`/`m_scale`/`v_q`/`v_scale`, optional `kahan_i8`, or
    `exp_avg`/`exp_avg_sq` FP32 / `ZipSRState4Bit` subclass tensors) live persistently
    in host CPU RAM (`pin_memory=True` when an accelerator is active; plain CPU tensors on CPU),
    keeping CPU-mirror `DTensor` wrappers on FSDP2 parameters for `2->1`/`2->4` DCP resharding.
  - Subclasses `torch.optim.Optimizer` (delegating `param_groups`, `defaults`, and `state`
    without re-splitting parameters) so PyTorch `LRScheduler` and `get_optimizer_state_dict`
    work natively.
  - GPU execution uses a reusable 4096-byte aligned contiguous `_AlignedSlabPool` with bounded
    ring-buffered async double-buffering (`max(2, prefetch_depth)` slots), coalescing small
    tensor H2D/D2H transfers into single DMA bursts and supporting `prefetch_param()`,
    `flush_async()`, and `clear_staging_cache()`.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import torch

from ..core.primitives import (
    get_device_module,
    is_accelerator_tensor,
)
from ..core.primitives import unwrap_local as _unwrap_local
from ..optim import ZipSRAdamW
from ..runtime.host_dma import SLAB_ALIGNMENT_BYTES as SLAB_ALIGNMENT_BYTES
from ..runtime.host_dma import PinnedSlabArena as _AlignedSlabPool
from ..runtime.host_dma import (
    create_device_event,
    create_device_stream,
)
from .pager_helpers import (
    _AlignedSlabSlot as _AlignedSlabSlot,
)
from .pager_helpers import (
    _pack_tensor_state_to_slab_impl,
    _state_dict_to_host,
    _step_params_device_impl,
    report_device_vs_host_bytes_impl,
    switch_mode_impl,
)


class CPUOffloadZipSR(torch.optim.Optimizer):
    """Host-offloaded `ZipSRAdamW` keeping 4-bit optimizer states in (pinned) CPU RAM.

    - Subclasses `torch.optim.Optimizer` without re-splitting parameters so PyTorch
      `LRScheduler` and `get_optimizer_state_dict` work natively.
    - On CUDA/ROCm/XPU: uses a 4096-byte aligned contiguous `_AlignedSlabPool` with bounded
      ring-buffered async double-buffering for overlapped H2D prefetch, compute, and D2H writeback.
    - On CPU: runs synchronous zero-copy passthrough directly on `self.host_state`.
    """

    def __init__(
        self,
        params_or_optimizer: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | ZipSRAdamW,
        *,
        pin_memory: bool = True,
        double_buffer: bool = True,
        prefetch_depth: int = 2,
        **optimizer_kwargs: Any,
    ) -> None:
        if isinstance(params_or_optimizer, ZipSRAdamW):
            self.base_optimizer = params_or_optimizer
        else:
            self.base_optimizer = ZipSRAdamW(params_or_optimizer, **optimizer_kwargs)

        # Initialize Optimizer hook registries directly without re-running add_param_group().
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._zero_grad_profile_name = f"Optimizer.zero_grad#{self.__class__.__name__}.zero_grad"
        self._step_supports_amp_scaling = False
        if hasattr(self, "_patch_step_function"):
            self._patch_step_function()

        self.use_pin_memory = bool(pin_memory)
        self.double_buffer = bool(double_buffer)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.host_state: defaultdict[torch.Tensor, Any] = defaultdict(dict)
        self._copy_streams: dict[tuple[str, int], list[Any]] = {}
        self._slab_pool = _AlignedSlabPool(prefetch_depth=max(2, self.prefetch_depth))
        self._prefetched_params: dict[
            int, tuple[torch.device, int, dict[str, Any], dict[str, Any], Any]
        ] = {}
        self._pending_step_fences: list[Any] = []
        self._closed: bool = False

        # Offload any pre-existing state on the wrapped optimizer immediately.
        if self.base_optimizer.state:
            for p, st in list(self.base_optimizer.state.items()):
                p_dev = _unwrap_local(p).device
                self.host_state[p] = _state_dict_to_host(
                    st,
                    use_pin_memory=self.use_pin_memory,
                    target_device=p_dev if p_dev.type != "cpu" else None,
                    ref_param=p,
                )
            self.base_optimizer.state.clear()
            self.base_optimizer._mt_cache.clear()

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.base_optimizer.param_groups

    @param_groups.setter
    def param_groups(self, value: list[dict[str, Any]]) -> None:
        self.base_optimizer.param_groups = value

    @property
    def defaults(self) -> dict[str, Any]:
        return self.base_optimizer.defaults

    @defaults.setter
    def defaults(self, value: dict[str, Any]) -> None:
        self.base_optimizer.defaults = value

    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        return self.host_state

    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self.host_state = value

    @property
    def _transient_grad_overrides(self) -> dict[int, torch.Tensor]:
        return self.base_optimizer._transient_grad_overrides

    def _get_copy_streams(self, device: torch.device) -> list[Any]:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        streams = self._copy_streams.get(key)
        n_streams = max(2, self.prefetch_depth)
        if streams is None:
            streams = [create_device_stream(device) for _ in range(n_streams)]
            self._copy_streams[key] = streams
        return streams

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self.base_optimizer.add_param_group(param_group)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def flush_async(self) -> None:
        """Wait for all in-flight ring-buffered H2D/D2H slab events and apply pending callbacks."""
        self._slab_pool.flush_async()
        self._prefetched_params.clear()

    def clear_staging_cache(self) -> None:
        """Drain async transfers and release all pooled host/device staging slabs."""
        self.flush_async()
        self._slab_pool.clear()

    def _ensure_host_state(
        self, p: torch.Tensor, group: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Ensure host state exists for `p`; preserves CPU-mirror `DTensor` wrapping."""
        host_st = self.host_state.get(p)
        if host_st is not None and (
            "step" in host_st
            or "exp_avg" in host_st
            or "m_q" in host_st
            or "expert_steps" in host_st
        ):
            return host_st, False
        p_local = _unwrap_local(p)
        use_fp32 = self.base_optimizer._should_use_fp32_state(p, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        # Materialize directly on CPU host RAM (never allocating persistent GPU state).
        p_cpu_view = (
            p_local if p_local.device.type == "cpu" else torch.empty_like(p_local, device="cpu")
        )
        raw_st = self.base_optimizer._init_param_state(
            p_cpu_view, group, use_fp32_state=use_fp32, capturable=capturable
        )
        new_host = _state_dict_to_host(
            raw_st,
            use_pin_memory=self.use_pin_memory,
            target_device=p_local.device if p_local.device.type != "cpu" else None,
            ref_param=p,
        )
        if host_st is not None:
            for ek, ev in host_st.items():
                if ek not in new_host:
                    new_host[ek] = (
                        _unwrap_local(ev).detach().to(device="cpu").clone()
                        if isinstance(ev, torch.Tensor)
                        else ev
                    )
        self.host_state[p] = new_host
        return new_host, True

    @staticmethod
    def _group_lr_is_zero(group: dict[str, Any]) -> bool:
        lr = group["lr"]
        return float(lr.item() if isinstance(lr, torch.Tensor) else lr) == 0.0

    def _pack_tensor_state_to_slab(self, *args: Any, **kwargs: Any) -> Any:
        return _pack_tensor_state_to_slab_impl(self, *args, **kwargs)

    def prefetch_param(self, param: torch.Tensor) -> bool:
        """Enqueue async H2D prefetch for `param` onto the ring transfer stream."""
        p_loc = _unwrap_local(param)
        if not is_accelerator_tensor(p_loc):
            return False
        pid = id(param)
        if pid in self._prefetched_params:
            return True
        info = self.base_optimizer._param_index_cache.get(pid)
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(pid)
        if info is None:
            return False
        group, _li, _gi = info
        host_st, newly_init = self._ensure_host_state(param, group)
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        if newly_init and not capturable and self._group_lr_is_zero(group):
            return False
        dev = p_loc.device
        mod = get_device_module(dev)
        streams = self._get_copy_streams(dev)
        packed = self._pack_tensor_state_to_slab(host_st, dev, capturable=capturable)
        if packed is None:
            return False
        s_idx, h_slot, d_slot, dev_st, transfers = packed
        st_stream = streams[s_idx % len(streams)]
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev_h2d = create_device_event(dev)
            ev_h2d.record(st_stream)
        self._prefetched_params[pid] = (dev, s_idx, host_st, dev_st, (ev_h2d, transfers))
        return True

    def _step_param_cpu(
        self,
        p: torch.Tensor,
        group: dict[str, Any],
        local_idx: int,
        global_idx: int,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        capturable = bool(group.get("capturable", self.base_optimizer.capturable))
        host_st, newly_init = self._ensure_host_state(p, group)
        if newly_init and not capturable and self._group_lr_is_zero(group):
            return
        self.base_optimizer.state[p] = host_st
        try:
            self.base_optimizer._step_one_param(
                p, group, local_idx, global_idx, grad_override=grad_override, lr_scale=lr_scale
            )
            self.host_state[p] = self.base_optimizer.state[p]
        finally:
            self.base_optimizer.state.pop(p, None)

    def _step_params_device(self, *args: Any, **kwargs: Any) -> Any:
        return _step_params_device_impl(self, *args, **kwargs)

    def _drain_pending_step_fences(self) -> None:
        if not self._pending_step_fences:
            return
        cbs = list(self._pending_step_fences)
        self._pending_step_fences.clear()
        for cb in cbs:
            cb(self)

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single parameter with ring-buffered slab transfer (`step_in_backward`)."""
        if self._closed:
            raise RuntimeError("CPUOffloadZipSR is closed.")
        self._drain_pending_step_fences()
        info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        g = (
            grad_override
            if grad_override is not None
            else self._transient_grad_overrides.get(id(param), param.grad)
        )
        if g is None:
            return
        with torch.no_grad():
            if is_accelerator_tensor(_unwrap_local(param)):
                self._step_params_device(
                    [(group, local_idx, global_idx, param, grad_override, lr_scale)]
                )
            else:
                self._step_param_cpu(
                    param,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=grad_override,
                    lr_scale=lr_scale,
                )

    def step(
        self,
        closure: Callable[[], Any] | None = None,
        *,
        lr_scale: torch.Tensor | float | None = 1.0,
    ) -> Any:
        """Run one optimizer step while keeping persistent states off-device in CPU RAM."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if lr_scale is None:
            scale_val = 1.0
            lr_sc_t: torch.Tensor | None = None
        elif isinstance(lr_scale, torch.Tensor):
            scale_val = float(lr_scale.item())
            lr_sc_t = lr_scale
        else:
            scale_val = float(lr_scale)
            lr_sc_t = None if scale_val == 1.0 else torch.tensor(scale_val, dtype=torch.float32)

        if scale_val == 0.0:
            return loss

        cpu_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
        dev_items: list[
            tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        ] = []
        if self._closed:
            raise RuntimeError("CPUOffloadZipSR is closed.")
        self._drain_pending_step_fences()
        with torch.no_grad():
            global_idx = 0
            for group in self.base_optimizer.param_groups:
                for local_idx, p in enumerate(group["params"]):
                    g = self._transient_grad_overrides.get(id(p), p.grad)
                    if g is not None:
                        if is_accelerator_tensor(_unwrap_local(p)):
                            dev_items.append((group, local_idx, global_idx, p, None, lr_sc_t))
                        else:
                            cpu_items.append((group, local_idx, global_idx, p))
                    global_idx += 1

            for group, local_idx, global_idx, p in cpu_items:
                self._step_param_cpu(p, group, local_idx, global_idx, lr_scale=lr_sc_t)
            if dev_items:
                self._step_params_device(dev_items)
                self.flush_async()
        return loss

    def state_dict(self) -> dict[str, Any]:
        """Serialize Schema v2 `state_dict` directly from host-resident state."""
        self.flush_async()
        saved_dev = self.base_optimizer.state
        self.base_optimizer.state = self.host_state
        try:
            return self.base_optimizer.state_dict()
        finally:
            self.base_optimizer.state = saved_dev

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
        allow_dcp_stripped: bool = True,
    ) -> None:
        """Load Schema v2 `state_dict` strictly into host CPU RAM (0 B transient GPU allocation)."""
        self.flush_async()
        self.base_optimizer.load_state_dict(
            state_dict,
            load_hparams=load_hparams,
            strict_meta=strict_meta,
            allow_dcp_stripped=allow_dcp_stripped,
            _map_device=torch.device("cpu"),
        )
        new_host: defaultdict[torch.Tensor, Any] = defaultdict(dict)
        try:
            for p, st in self.base_optimizer.state.items():
                p_dev = _unwrap_local(p).device
                new_host[p] = _state_dict_to_host(
                    st,
                    use_pin_memory=self.use_pin_memory,
                    target_device=p_dev if p_dev.type != "cpu" else None,
                    ref_param=p,
                )
            self.host_state = new_host
        finally:
            self.base_optimizer.state.clear()
            self.base_optimizer._mt_cache.clear()

    @property
    def mode(self) -> str:
        return str(self.base_optimizer.mode)

    def switch_mode(self, *args: Any, **kwargs: Any) -> Any:
        return switch_mode_impl(self, *args, **kwargs)

    def report_device_vs_host_bytes(self, *args: Any, **kwargs: Any) -> Any:
        return report_device_vs_host_bytes_impl(self, *args, **kwargs)

    def close(self) -> None:
        """Flush async transfers and release slab/stream/state caches (idempotent)."""
        if self._closed:
            return
        self._closed = True
        first_err: BaseException | None = None
        try:
            self.flush_async()
        except BaseException as exc:
            first_err = exc
        finally:
            try:
                self._pending_step_fences.clear()
                self._prefetched_params.clear()
                self._copy_streams.clear()
                self.host_state.clear()
                self.base_optimizer.state.clear()
                if hasattr(self.base_optimizer, "_mt_cache"):
                    self.base_optimizer._mt_cache.clear()
            finally:
                self._slab_pool.close()
        if first_err is not None:
            raise first_err

    def __enter__(self) -> CPUOffloadZipSR:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    @staticmethod
    def estimate_offload_bytes(
        n_params: int,
        *,
        weight_bpp: float = 2.0,
        state_bpp: float = 1.0625,
    ) -> dict[str, float]:
        """Analytical device vs host memory estimate for `n_params` (e.g., 7B class)."""
        wt_bytes = float(n_params) * float(weight_bpp)
        st_bytes = float(n_params) * float(state_bpp)
        gib = 1024.0**3
        return {
            "n_params": float(n_params),
            "weight_device_gib": wt_bytes / gib,
            "state_host_gib": st_bytes / gib,
            "state_device_gib": 0.0,
            "weight_device_gb": wt_bytes / 1e9,
            "state_host_gb": st_bytes / 1e9,
        }
