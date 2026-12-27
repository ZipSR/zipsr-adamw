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
"""Reversible router-aware dual-paging hooks for 3D/4D MoE expert weights (`M2.1`).

Key invariants:
  - Relocates ONLY grouped 3D/4D `is_moe_grouped` expert weights (`gate_up_proj`/`down_proj`
    or `w13`/`w2`) into 4096-byte aligned pinned host memory (`pager.host_weights[p]`),
    replacing `p.data` with a `0`-element device sentinel.
  - Non-expert trunk (`embed_tokens`, `lm_head`, attention, norms, router, `shared_expert`)
    remains GPU-resident.
  - `_PagedMoEExpertsFn` NEVER saves full `[E, *inner]` weights or `d_w_view` inside `ctx`,
    computes compact sparse `dW_active` (`[n_active, *inner]`), supports `grad_ckpt=True`
    single-layer double-forward weight reuse (`<= 1` pinned layer), spare-VRAM LRU caching,
    and `grad_accum > 1` sparse gradient accumulation before stepping on microstep `ga - 1`.
  - Registers `state_dict` / `load_state_dict` hooks substituting real full `[E, *inner]`
    host weights for `0`-element sentinels during checkpoint save/load.
  - Cold experts (`e not in active_idx_cpu`) see `0` H2D/D2H, `0` WD drift, and untouched
    `expert_steps[e]` and `host_weights[p][e]`.
"""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core.primitives import get_device_module, is_accelerator_tensor
from ...core.primitives import unwrap_local as _unwrap_local
from ...core.runtime_hooks import (
    set_host_weight,
)
from ...distributed.pager_helpers import (
    _get_param_by_path,  # noqa: F401
    _is_inside_checkpoint_forward,  # noqa: F401
)
from ...kernels.triton_moe3d import launch_zipsr_moe3d_step, moe_expert_state_geometry
from ...runtime.host_dma import (
    SLAB_ALIGNMENT_BYTES,
    allocate_aligned_host_tensor,
    create_device_event,
)


def allocate_aligned_host_weight(
    param: torch.Tensor,
    *,
    pin_memory: bool = True,
    target_device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy `param` into a 4096-byte aligned (pinned when possible) host tensor."""
    return allocate_aligned_host_tensor(
        param,
        pin_memory=pin_memory,
        target_device=target_device,
        align_bytes=SLAB_ALIGNMENT_BYTES,
        owner="moe_weight",
    )


class ExpertLRUCache:
    """Bounded per-layer LRU cache for hot `[e]` BF16/FP32 expert weight slices."""

    def __init__(self, *, max_experts: int = 0, max_mb: int = 0) -> None:
        self.max_experts = max(0, int(max_experts))
        self.max_bytes = max(0, int(max_mb)) * 1024 * 1024
        self._entries: OrderedDict[tuple[int, int, int], torch.Tensor] = OrderedDict()
        self.cur_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0

    @property
    def enabled(self) -> bool:
        return self.max_experts > 0 or self.max_bytes > 0

    def get(self, key: tuple[int, int, int]) -> torch.Tensor | None:
        if not self.enabled:
            return None
        val = self._entries.get(key)
        if val is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return val

    def put(self, key: tuple[int, int, int], slice_tensor: torch.Tensor) -> None:
        if not self.enabled:
            return
        nbytes = int(slice_tensor.numel() * slice_tensor.element_size())
        if self.max_bytes > 0 and nbytes > self.max_bytes:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self.cur_bytes -= int(old.numel() * old.element_size())
        while (
            (self.max_experts > 0 and len(self._entries) >= self.max_experts)
            or (self.max_bytes > 0 and self.cur_bytes + nbytes > self.max_bytes)
        ) and self._entries:
            _k, ev = self._entries.popitem(last=False)
            self.cur_bytes -= int(ev.numel() * ev.element_size())
        stored = slice_tensor.detach().clone()
        self._entries[key] = stored
        self.cur_bytes += nbytes

    def update_if_present(self, key: tuple[int, int, int], new_slice: torch.Tensor) -> None:
        if key in self._entries:
            old = self._entries[key]
            old.copy_(new_slice.detach().to(device=old.device, dtype=old.dtype))
            self._entries.move_to_end(key)

    def evict_param(self, layer_id: int, param_idx: int) -> int:
        """Evict all cached expert slices belonging to `(layer_id, param_idx, *)` (`RT021-03`)."""
        keys = [k for k in self._entries if k[0] == layer_id and k[1] == param_idx]
        for k in keys:
            ev = self._entries.pop(k)
            self.cur_bytes -= int(ev.numel() * ev.element_size())
        return len(keys)

    def clear(self) -> None:
        self._entries.clear()
        self.cur_bytes = 0


def _detect_expert_pair(module: nn.Module) -> tuple[str, str, bool] | None:
    """Detect `(gate_up_attr, down_attr, is_w13_w2)` on common HF & TorchTitan MoE modules."""
    if hasattr(module, "gate_up_proj") and hasattr(module, "down_proj"):
        gu = module.gate_up_proj
        dn = module.down_proj
        if (
            isinstance(gu, nn.Parameter)
            and isinstance(dn, nn.Parameter)
            and gu.ndim in (3, 4)
            and dn.ndim == 3
        ):
            return "gate_up_proj", "down_proj", False
    if hasattr(module, "w13") and hasattr(module, "w2"):
        w13_m = module.w13
        w2_m = module.w2
        gu_w: Any = getattr(w13_m, "weight", None)
        dn_w: Any = getattr(w2_m, "weight", None)
        if (
            isinstance(gu_w, nn.Parameter)
            and isinstance(dn_w, nn.Parameter)
            and gu_w.ndim in (3, 4)
            and dn_w.ndim == 3
        ):
            return "w13.weight", "w2.weight", True
    return None


def _sync_host_weight_dtype_and_pin(
    pager: Any,
    param: torch.Tensor,
    target_device: torch.device,
) -> torch.Tensor:
    """Keep `pager.host_weights[param]` aligned with sentinel `.dtype` and lazily pin on GPU."""
    host_w: torch.Tensor = pager.host_weights[param]
    is_accel = is_accelerator_tensor(torch.empty(0, device=target_device))
    want_dtype = param.dtype
    need_dtype_cast = host_w.dtype != want_dtype
    need_lazy_pin = (
        bool(pager.use_pin_memory)
        and is_accel
        and not bool(pager._host_weight_pinned.get(param, False))
        and not host_w.is_pinned()
    )
    if need_dtype_cast or need_lazy_pin:
        src = host_w.to(dtype=want_dtype) if need_dtype_cast else host_w
        new_hw, new_raw = allocate_aligned_host_weight(
            src,
            pin_memory=bool(pager.use_pin_memory),
            target_device=(target_device if is_accel else None),
        )
        pager.host_weights[param] = new_hw
        pager._host_weight_raws[param] = new_raw
        pager._host_weight_pinned[param] = bool(new_hw.is_pinned())
        set_host_weight(param, new_hw)
        if need_dtype_cast:
            pager._lru_cache.clear()
        host_w = new_hw
    return host_w


def _fetch_active_weight_slice(
    pager: Any,
    layer_id: int,
    param_idx: int,
    param: nn.Parameter,
    active_idx_cpu: torch.Tensor,
    target_device: torch.device,
    *,
    slot_idx: int = 0,
) -> torch.Tensor:
    """Gather `[n_active, *inner]` from LRU cache or aligned host weight slab."""
    host_w = _sync_host_weight_dtype_and_pin(pager, param, target_device)
    logical_shape = tuple(int(d) for d in host_w.shape)
    num_e = logical_shape[0]
    inner_shape = logical_shape[1:]
    inner_numel = math.prod(inner_shape)
    elem_sz = int(host_w.element_size())
    idx_list = [int(x) for x in active_idx_cpu.tolist()]
    n_active = len(idx_list)
    n_cold = num_e - n_active
    pager.weight_bytes_skipped += 2 * n_cold * inner_numel * elem_sz
    if n_active == 0:
        return torch.empty((0, *inner_shape), dtype=host_w.dtype, device=target_device)

    lru: ExpertLRUCache = pager._lru_cache
    if not lru.enabled:
        pager.weight_bytes_transferred += n_active * inner_numel * elem_sz
        if not is_accelerator_tensor(torch.empty(0, device=target_device)):
            return torch.index_select(host_w, 0, active_idx_cpu).contiguous()
        need_bytes = pager._slab_pool.estimate_packed_bytes(
            [(host_w.dtype, (n_active, *inner_shape))]
        )
        s_idx, h_slot, d_slot = pager._slab_pool.acquire_slot(
            target_device,
            need_bytes,
            slot_idx=slot_idx,
            need_device=True,
            use_pin_memory=pager.use_pin_memory,
        )
        assert d_slot is not None
        h_v = h_slot.view(host_w.dtype, (n_active, *inner_shape))
        d_v = d_slot.view(host_w.dtype, (n_active, *inner_shape))
        torch.index_select(host_w, 0, active_idx_cpu, out=h_v)
        mod = get_device_module(target_device)
        st_stream = pager._get_copy_streams(target_device)[
            s_idx % len(pager._get_copy_streams(target_device))
        ]
        cur_stream = mod.current_stream(target_device)
        with mod.stream(st_stream):
            d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
            ev = create_device_event(target_device)
            ev.record(st_stream)
        h_slot.event = ev
        d_slot.event = ev
        cur_stream.wait_event(ev)
        return d_v.clone()

    # Check spare-VRAM LRU cache per expert; DMA only cache misses.
    rows: list[torch.Tensor] = [torch.empty(0)] * n_active
    miss_pos: list[int] = []
    miss_eids: list[int] = []
    for pos, eid in enumerate(idx_list):
        hit = lru.get((layer_id, param_idx, eid))
        if hit is not None:
            rows[pos] = hit
        else:
            miss_pos.append(pos)
            miss_eids.append(eid)

    if miss_eids:
        miss_idx_cpu = torch.tensor(miss_eids, dtype=torch.int64, device="cpu")
        if is_accelerator_tensor(torch.empty(0, device=target_device)):
            need_bytes = pager._slab_pool.estimate_packed_bytes(
                [(host_w.dtype, (len(miss_eids), *inner_shape))]
            )
            s_idx, h_slot, d_slot = pager._slab_pool.acquire_slot(
                target_device,
                need_bytes,
                slot_idx=slot_idx,
                need_device=True,
                use_pin_memory=pager.use_pin_memory,
            )
            assert d_slot is not None
            h_v = h_slot.view(host_w.dtype, (len(miss_eids), *inner_shape))
            d_v = d_slot.view(host_w.dtype, (len(miss_eids), *inner_shape))
            torch.index_select(host_w, 0, miss_idx_cpu, out=h_v)
            mod = get_device_module(target_device)
            st_stream = pager._get_copy_streams(target_device)[
                s_idx % len(pager._get_copy_streams(target_device))
            ]
            cur_stream = mod.current_stream(target_device)
            with mod.stream(st_stream):
                d_slot.used_slice().copy_(h_slot.used_slice(), non_blocking=h_slot.is_pinned)
                ev = create_device_event(target_device)
                ev.record(st_stream)
            h_slot.event = ev
            d_slot.event = ev
            cur_stream.wait_event(ev)
            gathered = d_v.clone()
        else:
            gathered = torch.index_select(host_w, 0, miss_idx_cpu).contiguous()
        pager.weight_bytes_transferred += len(miss_eids) * inner_numel * elem_sz
        for m_i, (pos, eid) in enumerate(zip(miss_pos, miss_eids, strict=True)):
            sl = gathered[m_i]
            lru.put((layer_id, param_idx, eid), sl)
            rows[pos] = sl
    return torch.stack(rows, dim=0).contiguous()


def _writeback_active_weight_slice(
    pager: Any,
    layer_id: int,
    param_idx: int,
    param: torch.Tensor,
    active_idx_cpu: torch.Tensor,
    updated_active: torch.Tensor,
) -> None:
    """Scatter updated active expert weights back to `pager.host_weights[param]` and refresh LRU."""
    host_w: torch.Tensor = pager.host_weights[param]
    elem_sz = int(host_w.element_size())
    inner_numel = math.prod(host_w.shape[1:])
    pager.weight_bytes_transferred += int(active_idx_cpu.numel()) * inner_numel * elem_sz
    host_updated = updated_active.detach().to(device="cpu", dtype=host_w.dtype)
    host_w.index_copy_(0, active_idx_cpu, host_updated)
    lru: ExpertLRUCache = pager._lru_cache
    if lru.enabled:
        for pos, eid in enumerate(active_idx_cpu.tolist()):
            lru.update_if_present((layer_id, param_idx, int(eid)), updated_active[pos])


def _accumulate_pending_sparse_grad(
    pager: Any,
    param: torch.Tensor,
    active_idx_cpu: torch.Tensor,
    d_active: torch.Tensor,
    *,
    layer_id: int,
    param_idx: int,
) -> None:
    """Queue sparse FP32 expert gradients into `pager._pending_sparse_grads[param]` (deferred to `step()`)."""
    if int(active_idx_cpu.numel()) == 0:
        return
    buf_map: dict[int, torch.Tensor] = pager._pending_sparse_grads.setdefault(param, {})
    pager._pending_sparse_meta[param] = (int(layer_id), int(param_idx))
    d_cpu = d_active.detach().to(device="cpu", dtype=torch.float32)
    for pos, eid_t in enumerate(active_idx_cpu.tolist()):
        eid = int(eid_t)
        if eid < 0:
            continue
        if eid in buf_map:
            buf_map[eid].add_(d_cpu[pos])
        else:
            buf_map[eid] = d_cpu[pos].clone()


def commit_pending_sparse_grad(
    pager: Any,
    param: torch.Tensor,
    *,
    lr_scale: torch.Tensor | float | None = None,
) -> None:
    """Step compact active experts from deferred `pager._pending_sparse_grads[param]`."""
    buf_map = pager._pending_sparse_grads.pop(param, None)
    layer_id, param_idx = pager._pending_sparse_meta.pop(param, (0, 0))
    pager._grad_accum_bufs.pop(id(param), None)
    if not buf_map:
        return

    all_eids = sorted(buf_map.keys())
    if not all_eids:
        return
    if lr_scale is not None:
        scale_val = float(lr_scale.item() if isinstance(lr_scale, torch.Tensor) else lr_scale)
        if scale_val == 0.0:
            return
    else:
        scale_val = 1.0

    info = pager.base_optimizer._param_index_cache.get(id(param))
    if info is None:
        pager.base_optimizer._rebuild_param_index_cache()
        info = pager.base_optimizer._param_index_cache.get(id(param))
    if info is None:
        return
    group, local_idx, global_idx = info
    dev = param.device
    host_w = _sync_host_weight_dtype_and_pin(pager, param, dev)
    host_st, _newly = pager._ensure_moe_host_state(param)

    eff_idx_cpu = torch.tensor(all_eids, dtype=torch.int64, device="cpu")
    # Preserve FP32 accumulated precision (avoid unnecessary RTN BF16 downcast before MoE kernel).
    eff_grad = torch.stack([buf_map[eid] for eid in all_eids], dim=0).to(
        device=dev, dtype=torch.float32
    )

    n_active = int(eff_idx_cpu.numel())
    num_e, expert_numel, blocks_per_expert = moe_expert_state_geometry(host_w.shape)
    n_cold = num_e - n_active
    has_kahan = "kahan_i8" in host_st
    bytes_per_expert_state = (
        blocks_per_expert * (64 + 64 + 4 + 4) + 8 + (expert_numel if has_kahan else 0)
    )
    pager.experts_total_seen += num_e
    pager.experts_active_transferred += n_active
    pager.experts_cold_skipped += n_cold
    pager.bytes_transferred_estimate += 2 * n_active * bytes_per_expert_state
    pager.bytes_skipped_estimate += 2 * n_cold * bytes_per_expert_state

    w_active = torch.index_select(host_w, 0, eff_idx_cpu).to(device=dev)
    keys = ("m_q", "m_scale", "v_q", "v_scale", "expert_steps") + (
        ("kahan_i8",) if has_kahan else ()
    )
    sub_st: dict[str, Any] = {"step": int(host_st.get("step", 0))}
    for mk in keys:
        sub_st[mk] = torch.index_select(_unwrap_local(host_st[mk]), 0, eff_idx_cpu).to(device=dev)

    eff_idx_dev = eff_idx_cpu.to(device=dev, dtype=torch.int64)
    base_seed = pager.base_optimizer._derive_seed(param, group, local_idx, global_idx, 0)
    eff_mode = pager.base_optimizer._effective_weight_mode(host_w)
    use_cautious = pager.base_optimizer._should_apply_cautious(param, group)
    lr_f = float(group["lr"]) * scale_val
    b1, b2 = group["betas"]
    eps = float(group["eps"])
    wd = float(group["weight_decay"])

    launch_zipsr_moe3d_step(
        w_active,
        eff_grad,
        sub_st,
        lr=lr_f,
        beta1=float(b1),
        beta2=float(b2),
        eps=eps,
        weight_decay=wd,
        eco_ef_gain=pager.base_optimizer.eco_ef_gain,
        eco_ef_cap=pager.base_optimizer.eco_ef_cap,
        base_seed=base_seed,
        weight_mode=eff_mode,
        use_cautious=use_cautious,
        m_stochastic=pager.base_optimizer.m_nf4_sr,
        m_codebook=getattr(pager.base_optimizer, "m_codebook", "nf4"),
        use_l1_lut=pager.base_optimizer.use_l1_lut,
        lazy_expert_step=False,
        expert_id_map=eff_idx_dev,
        sparse_pg_indexing=False,
        philox_rounds=pager.base_optimizer.philox_rounds,
        num_warps=pager.base_optimizer.triton_num_warps,
        num_stages=pager.base_optimizer.triton_num_stages,
        maxnreg=pager.base_optimizer.triton_maxnreg,
        waves_per_eu=pager.base_optimizer.triton_waves_per_eu,
        cautious_max_scale=getattr(pager.base_optimizer, "cautious_max_scale", None),
        use_triton=(pager.base_optimizer.use_triton and is_accelerator_tensor(w_active)),
    )

    host_st["step"] = int(sub_st.get("step", host_st.get("step", 0)))
    for mk in keys:
        _unwrap_local(host_st[mk]).index_copy_(0, eff_idx_cpu, sub_st[mk].detach().to(device="cpu"))
    _writeback_active_weight_slice(pager, layer_id, param_idx, param, eff_idx_cpu, w_active)


def _routed_swiglu_fwd(
    hidden_2d: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gu_active: torch.Tensor,
    dn_active: torch.Tensor,
    active_idx_cpu: torch.Tensor,
) -> torch.Tensor:
    """Exact routed SwiGLU forward using compact `[n_active, 2F, D]` & `[n_active, D, F]` slices."""
    num_t, d_model = hidden_2d.shape
    out = torch.zeros((num_t, d_model), dtype=torch.float32, device=hidden_2d.device)
    if active_idx_cpu.numel() == 0:
        return out.to(dtype=hidden_2d.dtype)
    two_f = gu_active.shape[1]
    half_f = two_f // 2
    idx_list = active_idx_cpu.tolist()
    for pos, eid in enumerate(idx_list):
        hit = top_k_index == int(eid)
        t_idx, k_idx = torch.nonzero(hit, as_tuple=True)
        if t_idx.numel() == 0:
            continue
        x_e = hidden_2d[t_idx].to(dtype=torch.float32)
        gu_i = gu_active[pos].to(dtype=torch.float32)
        dn_i = dn_active[pos].to(dtype=torch.float32)
        gate_up = x_e @ gu_i.t()
        g = gate_up[:, :half_f]
        u = gate_up[:, half_f:]
        h = F.silu(g) * u
        y_e = h @ dn_i.t()
        w_e = top_k_weights[t_idx, k_idx].to(dtype=torch.float32).unsqueeze(-1)
        out.index_add_(0, t_idx, w_e * y_e)
    return out.to(dtype=hidden_2d.dtype)


def _routed_swiglu_bwd(
    grad_out_2d: torch.Tensor,
    hidden_2d: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gu_active: torch.Tensor,
    dn_active: torch.Tensor,
    active_idx_cpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact backward returning `(grad_hidden, grad_weights, d_gu_active, d_dn_active)`."""
    grad_h = torch.zeros_like(hidden_2d, dtype=torch.float32)
    grad_w = torch.zeros_like(top_k_weights, dtype=torch.float32)
    d_gu = torch.zeros_like(gu_active, dtype=torch.float32)
    d_dn = torch.zeros_like(dn_active, dtype=torch.float32)
    two_f = gu_active.shape[1]
    half_f = two_f // 2
    for pos, eid in enumerate(active_idx_cpu.tolist()):
        hit = top_k_index == int(eid)
        t_idx, k_idx = torch.nonzero(hit, as_tuple=True)
        if t_idx.numel() == 0:
            continue
        x_e = hidden_2d[t_idx].to(dtype=torch.float32)
        go_e = grad_out_2d[t_idx].to(dtype=torch.float32)
        w_e = top_k_weights[t_idx, k_idx].to(dtype=torch.float32)
        gu_i = gu_active[pos].to(dtype=torch.float32)
        dn_i = dn_active[pos].to(dtype=torch.float32)

        gate_up = x_e @ gu_i.t()
        g = gate_up[:, :half_f]
        u = gate_up[:, half_f:]
        sig_g = torch.sigmoid(g)
        silu_g = g * sig_g
        h = silu_g * u
        y_e = h @ dn_i.t()

        grad_w[t_idx, k_idx] += (go_e * y_e).sum(dim=-1)
        d_y_e = go_e * w_e.unsqueeze(-1)
        d_dn[pos] = d_y_e.t() @ h
        d_h = d_y_e @ dn_i
        d_u = d_h * silu_g
        d_silu_g = d_h * u
        d_g = d_silu_g * (sig_g * (1.0 + g * (1.0 - sig_g)))
        d_gu_act = torch.cat((d_g, d_u), dim=-1)
        d_gu[pos] = d_gu_act.t() @ x_e
        grad_h.index_add_(0, t_idx, d_gu_act @ gu_i)

    return (
        grad_h.to(dtype=hidden_2d.dtype),
        grad_w.to(dtype=top_k_weights.dtype),
        d_gu,
        d_dn,
    )


def _evict_non_moe_gpu_scalars(host_st: dict[str, Any]) -> None:
    """Move any accelerator metadata scalars (e.g. `ema_grad_norm`) placed in `host_st` to CPU."""
    for mk in ("ema_grad_norm", "ema_norm_step"):
        val = host_st.get(mk)
        if isinstance(val, torch.Tensor) and val.device.type != "cpu":
            host_st[mk] = _unwrap_local(val).detach().to(device="cpu").clone()


def estimate_moe_host_ram_bytes(
    n_params: int,
    *,
    weight_bpp: float = 2.0,
    state_bpp: float = 1.0625,
    staging_bytes: int = 256 * 1024 * 1024,
    host_ram_budget_gb: float = 112.0,
    total_system_ram_gb: float = 128.0,
    warn_on_exceed: bool = True,
) -> dict[str, Any]:
    """Estimate host RAM requirements for full-parameter MoE BF16 + ZipSR 4-bit training.

    Uses decimal GB (`1e9` bytes) to align with RAM module capacities (`128 GB`, `91.9 GB`, `160 GB`).
    """
    n_p = float(n_params)
    wt_bytes = n_p * float(weight_bpp)
    st_bytes = n_p * float(state_bpp)
    comb_bytes = wt_bytes + st_bytes
    total_bytes = comb_bytes + float(staging_bytes)
    wt_gb = wt_bytes / 1e9
    st_gb = st_bytes / 1e9
    comb_gb = comb_bytes / 1e9
    total_gb = total_bytes / 1e9
    fp32_oom_gb = (n_p * 12.0) / 1e9
    compression_vs_fp32_oom = fp32_oom_gb / max(comb_gb, 1e-9)
    fits_budget = total_gb <= float(host_ram_budget_gb)
    fits_128gb = comb_gb <= float(total_system_ram_gb)

    warning_msg: str | None = None
    if comb_gb > float(total_system_ram_gb):
        recommended_mode = "nvme_spill_or_fp8_cold_weights"
        warning_msg = (
            f"Estimated MoE full-parameter footprint ({comb_gb:.1f} GB: "
            f"weights={wt_gb:.1f} GB + 4-bit state={st_gb:.1f} GB) exceeds "
            f"{total_system_ram_gb:.1f} GB host RAM. Configure nvme_spill_dir or "
            "FP8/NF4 cold weight storage instead of RAM-resident BF16 weights."
        )
    elif not fits_budget:
        recommended_mode = "states_only_or_nvme_spill"
        warning_msg = (
            f"Estimated MoE footprint with staging ({total_gb:.1f} GB) exceeds "
            f"host_ram_budget_gb={host_ram_budget_gb:.1f} GB inside "
            f"{total_system_ram_gb:.1f} GB RAM; consider page_mode='states_only' "
            "or nvme_spill_dir."
        )
    else:
        recommended_mode = "weights_and_states"

    if warn_on_exceed and warning_msg is not None:
        warnings.warn(warning_msg, UserWarning, stacklevel=2)

    return {
        "n_params": int(n_params),
        "weight_bytes": int(wt_bytes),
        "state_bytes": int(st_bytes),
        "combined_persistent_bytes": int(comb_bytes),
        "staging_bytes": int(staging_bytes),
        "total_bytes": int(total_bytes),
        "weight_gb": wt_gb,
        "state_gb": st_gb,
        "combined_persistent_gb": comb_gb,
        "total_gb": total_gb,
        "fp32_oom_gb": fp32_oom_gb,
        "compression_vs_fp32_oom": compression_vs_fp32_oom,
        "fits_budget": bool(fits_budget),
        "fits_128gb": bool(fits_128gb),
        "recommended_mode": recommended_mode,
        "warning": warning_msg,
    }
