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
"""Step, RAM-budget, and state-init helpers for `ExpertPagedZipSR`."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from ...core.primitives import get_device_module, is_accelerator_tensor
from ...core.primitives import unwrap_local as _unwrap_local
from ...distributed.pager_helpers import _state_dict_to_host
from ...kernels.triton_moe3d import (
    detect_active_expert_mask,
    init_moe3d_expert_state,
    launch_zipsr_moe3d_step,
    moe_expert_state_geometry,
)
from ...runtime.host_dma import create_device_event
from .moe_weight_ops import _evict_non_moe_gpu_scalars


def _check_host_ram_budget_impl(self) -> None:
    total_state_bytes = int(self._slab_pool.host_bytes())
    total_weight_bytes = 0
    seen: set[int] = set()
    for g in self.base_optimizer.param_groups:
        for p in g["params"]:
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            p_loc = _unwrap_local(p)
            sh = self._param_logical_shape(p)
            numel = math.prod(sh) if sh else 0
            if self.base_optimizer._should_use_fp32_state(p, g):
                bpp = 8.0
                if self.base_optimizer.mode == "bf16_int8_kahan" and p_loc.dtype == torch.bfloat16:
                    bpp += 1.0
            else:
                bpp = 1.0625
                if self.base_optimizer.mode == "bf16_int8_kahan" and p_loc.dtype == torch.bfloat16:
                    bpp += 1.0
            total_state_bytes += int(math.ceil(numel * bpp))
            if self.page_mode == "weights_and_states" and self._is_moe_grouped_param(p, g):
                elem_sz = (
                    int(self.host_weights[p].element_size())
                    if p in self.host_weights
                    else int(p_loc.element_size())
                )
                total_weight_bytes += int(numel * elem_sz)
    # Account for already-attached dual-paged weights even if frozen / outside param_groups.
    for hp, hw in self.host_weights.items():
        if id(hp) not in seen:
            total_weight_bytes += int(hw.numel() * hw.element_size())
    est_gb = float(total_state_bytes + total_weight_bytes) / 1e9
    if est_gb > self.host_ram_budget_gb:
        raise MemoryError(
            f"ExpertPagedZipSR persistent host footprint ({est_gb:.4f} GB: "
            f"weights={float(total_weight_bytes) / 1e9:.4f} GB, "
            f"states+slabs={float(total_state_bytes) / 1e9:.4f} GB) "
            f"exceeds host_ram_budget_gb={self.host_ram_budget_gb:.4f} GB and nvme_spill_dir is None."
        )


def _ensure_moe_host_state_impl(self, p: torch.Tensor) -> tuple[dict[str, Any], bool]:
    existing = self.host_state.get(p)
    if existing is not None and "expert_steps" in existing:
        _evict_non_moe_gpu_scalars(existing)
        return existing, False
    p_ref = self.host_weights[p] if p in self.host_weights else _unwrap_local(p)
    p_loc = _unwrap_local(p)
    eff_mode = self.base_optimizer._effective_weight_mode(p_ref)
    raw_st = init_moe3d_expert_state(p_ref, weight_mode=eff_mode, device=torch.device("cpu"))
    host_st = _state_dict_to_host(
        raw_st,
        use_pin_memory=self.use_pin_memory,
        target_device=p_loc.device if p_loc.device.type != "cpu" else None,
        ref_param=p,
    )
    # Merge any pre-existing non-MoE keys (e.g. ema_grad_norm, ema_norm_step, ema_world_size) onto CPU.
    if existing is not None:
        for ek, ev in existing.items():
            if ek in host_st:
                continue
            if isinstance(ev, torch.Tensor):
                host_st[ek] = _unwrap_local(ev).detach().to(device="cpu").clone()
            else:
                host_st[ek] = ev
    _evict_non_moe_gpu_scalars(host_st)
    self.host_state[p] = host_st
    return host_st, True


def _step_moe_param_paged_impl(
    self,
    p: torch.Tensor,
    group: dict[str, Any],
    local_idx: int,
    global_idx: int,
    *,
    grad_override: torch.Tensor | None = None,
    lr_scale: torch.Tensor | None = None,
    active_expert_mask: torch.Tensor | None = None,
    active_idx_cpu: torch.Tensor | None = None,
    slot_idx: int = 0,
) -> None:
    g = (
        grad_override
        if grad_override is not None
        else self._transient_grad_overrides.get(id(p), p.grad)
    )
    if g is None:
        return
    p_loc = _unwrap_local(p)
    g_loc = _unwrap_local(g)
    num_experts, expert_numel, blocks_per_expert = moe_expert_state_geometry(p_loc.shape)
    if num_experts == 0 or expert_numel == 0:
        return

    host_st, newly_init = self._ensure_moe_host_state(p)
    capturable = bool(group.get("capturable", self.base_optimizer.capturable))
    if newly_init and not capturable and self._group_lr_is_zero(group):
        return

    if active_expert_mask is None:
        eff_mask = (
            detect_active_expert_mask(g_loc)
            if self.lazy_expert_step
            else torch.ones(num_experts, dtype=torch.uint8, device=g_loc.device)
        )
    else:
        eff_mask = active_expert_mask.to(device=g_loc.device, dtype=torch.uint8).reshape(
            num_experts
        )

    if active_idx_cpu is not None:
        idx_cpu = active_idx_cpu.to(device="cpu", dtype=torch.int64).reshape(-1)
        n_active = int(idx_cpu.numel())
        active_idx_t = idx_cpu.to(device=p_loc.device, dtype=torch.int64)
    else:
        active_idx_t = torch.nonzero(eff_mask > 0, as_tuple=False).reshape(-1)
        n_active = int(active_idx_t.numel())
        idx_cpu = (
            active_idx_t.to(device="cpu", dtype=torch.int64)
            if is_accelerator_tensor(p_loc)
            else active_idx_t
        )

    n_cold = num_experts - n_active
    has_kahan = "kahan_i8" in host_st
    bytes_per_expert_state = (
        blocks_per_expert * (64 + 64 + 4 + 4) + 8 + (expert_numel if has_kahan else 0)
    )
    # Count bidirectional round-trip (H2D + D2H = 2x) accurately (`FIND-10`).
    self.experts_total_seen += num_experts
    self.experts_active_transferred += n_active
    self.experts_cold_skipped += n_cold
    self.bytes_transferred_estimate += 2 * n_active * bytes_per_expert_state
    self.bytes_skipped_estimate += 2 * n_cold * bytes_per_expert_state

    if n_active == 0:
        host_st["step"] = int(host_st.get("step", 0)) + 1
        return

    base_seed = self.base_optimizer._derive_seed(p, group, local_idx, global_idx, 0)
    eff_mode = self.base_optimizer._effective_weight_mode(p_loc)
    use_cautious = self.base_optimizer._should_apply_cautious(p, group)
    lr = group["lr"]
    if isinstance(lr, torch.Tensor) or capturable:
        raise ValueError(
            "capturable=True / Tensor lr is not supported on ExpertPagedZipSR MoE3D params yet; "
            "pass capturable=False."
        )
    lr_f = float(lr)
    b1, b2 = group["betas"]
    eps = float(group["eps"])
    wd = float(group["weight_decay"])

    if not is_accelerator_tensor(p_loc):
        # Synchronous zero-copy CPU execution (unwrap CPU-mirror DTensor views if present).
        local_st: dict[str, Any] = {
            mk: (_unwrap_local(mv) if isinstance(mv, torch.Tensor) else mv)
            for mk, mv in host_st.items()
            if mk in ("m_q", "m_scale", "v_q", "v_scale", "expert_steps", "kahan_i8", "step")
        }
        launch_zipsr_moe3d_step(
            p_loc,
            g_loc,
            local_st,
            lr=lr_f,
            beta1=float(b1),
            beta2=float(b2),
            eps=eps,
            weight_decay=wd,
            eco_ef_gain=self.base_optimizer.eco_ef_gain,
            eco_ef_cap=self.base_optimizer.eco_ef_cap,
            base_seed=base_seed,
            weight_mode=eff_mode,
            use_cautious=use_cautious,
            m_stochastic=self.base_optimizer.m_nf4_sr,
            m_codebook=getattr(self.base_optimizer, "m_codebook", "nf4"),
            use_l1_lut=self.base_optimizer.use_l1_lut,
            lazy_expert_step=True,
            active_expert_mask=eff_mask,
            lr_scale=lr_scale,
            philox_rounds=self.base_optimizer.philox_rounds,
            cautious_max_scale=getattr(self.base_optimizer, "cautious_max_scale", None),
            use_triton=False,
        )
        host_st["step"] = int(local_st.get("step", host_st.get("step", 0)))
        _evict_non_moe_gpu_scalars(host_st)
        return

    # Accelerator path: 4KB-aligned contiguous slab slot + ring-buffered async D2H writeback.
    dev = p_loc.device
    mod = get_device_module(dev)
    streams = self._get_copy_streams(dev)
    cur_stream = mod.current_stream(dev)
    q_bytes = max(1, (self.base_optimizer.block_size // 2))
    keys = ("m_q", "m_scale", "v_q", "v_scale", "expert_steps") + (
        ("kahan_i8",) if has_kahan else ()
    )
    specs: list[tuple[torch.dtype, tuple[int, ...]]] = [
        (torch.uint8, (n_active, blocks_per_expert, q_bytes)),
        (torch.float32, (n_active, blocks_per_expert)),
        (torch.uint8, (n_active, blocks_per_expert, q_bytes)),
        (torch.float32, (n_active, blocks_per_expert)),
        (torch.int64, (n_active,)),
    ]
    if has_kahan:
        specs.append((torch.int8, (n_active, expert_numel)))

    need_bytes = self._slab_pool.estimate_packed_bytes(specs)
    s_idx, h_slot, d_slot = self._slab_pool.acquire_slot(
        dev,
        need_bytes,
        slot_idx=slot_idx,
        need_device=True,
        use_pin_memory=self.use_pin_memory,
    )
    assert d_slot is not None
    st_stream = streams[s_idx % len(streams)]

    # Gather active experts into the contiguous pinned host slab slot.
    h_views: dict[str, torch.Tensor] = {}
    sub_st: dict[str, Any] = {"step": int(host_st.get("step", 0))}
    for k, (dt, sh) in zip(keys, specs, strict=True):
        h_v = h_slot.view(dt, sh)
        d_v = d_slot.view(dt, sh)
        torch.index_select(_unwrap_local(host_st[k]), 0, idx_cpu, out=h_v)
        h_views[k] = h_v
        sub_st[k] = d_v

    # Single coalesced H2D DMA burst for all active expert state tensors.
    with mod.stream(st_stream):
        d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
        ev_h2d = create_device_event(dev)
        ev_h2d.record(st_stream)
    cur_stream.wait_event(ev_h2d)

    launch_zipsr_moe3d_step(
        p_loc,
        g_loc,
        sub_st,
        lr=lr_f,
        beta1=float(b1),
        beta2=float(b2),
        eps=eps,
        weight_decay=wd,
        eco_ef_gain=self.base_optimizer.eco_ef_gain,
        eco_ef_cap=self.base_optimizer.eco_ef_cap,
        base_seed=base_seed,
        weight_mode=eff_mode,
        use_cautious=use_cautious,
        m_stochastic=self.base_optimizer.m_nf4_sr,
        m_codebook=getattr(self.base_optimizer, "m_codebook", "nf4"),
        use_l1_lut=self.base_optimizer.use_l1_lut,
        lazy_expert_step=False,
        expert_id_map=active_idx_t,
        lr_scale=lr_scale,
        sparse_pg_indexing=True,
        philox_rounds=self.base_optimizer.philox_rounds,
        num_warps=self.base_optimizer.triton_num_warps,
        num_stages=self.base_optimizer.triton_num_stages,
        maxnreg=self.base_optimizer.triton_maxnreg,
        waves_per_eu=self.base_optimizer.triton_waves_per_eu,
        cautious_max_scale=getattr(self.base_optimizer, "cautious_max_scale", None),
        use_triton=self.base_optimizer.use_triton,
    )

    # Single coalesced async D2H DMA burst; scatter back on slot reuse or flush_async().
    ev_cmp = create_device_event(dev)
    ev_cmp.record(cur_stream)
    st_stream.wait_event(ev_cmp)
    with mod.stream(st_stream):
        h_slot.used_slice().copy_(d_slot.used_slice(), non_blocking=h_slot.is_pinned)
        ev_d2h = create_device_event(dev)
        ev_d2h.record(st_stream)
    h_slot.event = ev_d2h
    d_slot.event = ev_d2h
    host_st["step"] = int(sub_st.get("step", host_st.get("step", 0)))
    idx_cpu_ref = idx_cpu.clone()

    def _scatter_back(
        _hst: dict[str, Any] = host_st,
        _keys: tuple[str, ...] = keys,
        _hviews: dict[str, torch.Tensor] = h_views,
        _idx: torch.Tensor = idx_cpu_ref,
    ) -> None:
        for mk in _keys:
            _unwrap_local(_hst[mk]).index_copy_(0, _idx, _hviews[mk])

    h_slot.pending_callbacks.append(_scatter_back)
    _evict_non_moe_gpu_scalars(host_st)


def step_impl(
    self,
    closure: Callable[[], Any] | None = None,
    *,
    active_expert_masks: dict[int, torch.Tensor] | None = None,
    lr_scale: torch.Tensor | float | None = 1.0,
) -> Any:
    """Run one optimizer step, paging only active experts for 3D/4D MoE parameters."""
    if self._closed:
        raise RuntimeError("ExpertPagedZipSR has been closed.")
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
        # Clear deferred sparse grads and transient caches without mutating weights/states.
        self._pending_sparse_grads.clear()
        self._pending_sparse_meta.clear()
        self._staged_sparse_grads.clear()
        self._grad_accum_bufs.clear()
        self._ckpt_layers.clear()
        self._fwd_seen_layers.clear()
        self._bwd_weight_pin.clear()
        self._layer_micro_step.clear()
        return loss

    cpu_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
    dev_items: list[
        tuple[dict[str, Any], int, int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ] = []
    moe_items: list[tuple[dict[str, Any], int, int, torch.Tensor]] = []
    with torch.no_grad():
        global_idx = 0
        for group in self.base_optimizer.param_groups:
            for local_idx, p in enumerate(group["params"]):
                g = self._transient_grad_overrides.get(id(p), p.grad)
                if g is not None:
                    if self._is_moe_grouped_param(p, group):
                        moe_items.append((group, local_idx, global_idx, p))
                    elif is_accelerator_tensor(_unwrap_local(p)):
                        dev_items.append((group, local_idx, global_idx, p, None, lr_sc_t))
                    else:
                        cpu_items.append((group, local_idx, global_idx, p))
                global_idx += 1

        # Batch active-expert mask detection into ONE D2H sync across all MoE params (`FIND-10`).
        batched_masks: dict[int, torch.Tensor] = {}
        batched_idx_cpu: dict[int, torch.Tensor] = {}
        if moe_items and active_expert_masks is None and self.lazy_expert_step:
            gpu_masks: list[tuple[int, torch.Tensor]] = []
            for _g, _li, _gi, p in moe_items:
                raw_g = self._transient_grad_overrides.get(id(p), p.grad)
                if raw_g is None:
                    continue
                g_loc = _unwrap_local(raw_g)
                m = detect_active_expert_mask(g_loc)
                if is_accelerator_tensor(m):
                    gpu_masks.append((id(p), m))
                else:
                    batched_masks[id(p)] = m
                    batched_idx_cpu[id(p)] = torch.nonzero(m > 0, as_tuple=False).reshape(-1)
            if gpu_masks:
                lengths = [int(m.numel()) for _pid, m in gpu_masks]
                cat_cpu = torch.cat([m for _pid, m in gpu_masks], dim=0).to(device="cpu")
                pos = 0
                for (pid, m_gpu), ln in zip(gpu_masks, lengths, strict=True):
                    m_cpu = cat_cpu[pos : pos + ln]
                    batched_masks[pid] = m_gpu
                    batched_idx_cpu[pid] = torch.nonzero(m_cpu > 0, as_tuple=False).reshape(-1)
                    pos += ln

        for slot_i, (group, local_idx, global_idx, p) in enumerate(moe_items):
            pid = id(p)
            mask = (
                active_expert_masks.get(pid)
                if active_expert_masks is not None
                else batched_masks.get(pid)
            )
            self._step_moe_param_paged(
                p,
                group,
                local_idx,
                global_idx,
                lr_scale=lr_sc_t,
                active_expert_mask=mask,
                active_idx_cpu=batched_idx_cpu.get(pid),
                slot_idx=slot_i,
            )
        for group, local_idx, global_idx, p in cpu_items:
            self._step_param_cpu(p, group, local_idx, global_idx, lr_scale=lr_sc_t)
        if dev_items:
            self._step_params_device(dev_items)
        # Commit deferred dual-paged MoE sparse gradients accumulated during backward().
        if self._pending_sparse_grads:
            from .moe_weight_hooks import commit_pending_sparse_grad

            for p_pending in list(self._pending_sparse_grads.keys()):
                commit_pending_sparse_grad(self, p_pending, lr_scale=lr_sc_t)
        self._ckpt_layers.clear()
        self._fwd_seen_layers.clear()
        self._bwd_weight_pin.clear()
        self._layer_micro_step.clear()
        # Drain all ring-buffered D2H writebacks at step boundary.
        self.flush_async()
    return loss
