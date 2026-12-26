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
"""Dual-paged MoE expert autograd hooks and lifecycle handles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from ...core.runtime_hooks import (
    clear_expert_pager,
    clear_host_weight,
    clear_logical_shape,
    set_expert_pager,
    set_host_weight,
    set_logical_shape,
)
from .moe_weight_ops import (
    ExpertLRUCache as ExpertLRUCache,
)
from .moe_weight_ops import (
    _accumulate_pending_sparse_grad,
    _detect_expert_pair,
    _fetch_active_weight_slice,
    _get_param_by_path,
    _is_inside_checkpoint_forward,
    _routed_swiglu_bwd,
    _routed_swiglu_fwd,
    allocate_aligned_host_weight,
)
from .moe_weight_ops import (
    commit_pending_sparse_grad as commit_pending_sparse_grad,
)


class _PagedMoEExpertsFn(torch.autograd.Function):
    """Router-aware autograd function that never saves full `[E, *inner]` expert weights in `ctx`."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gu_sentinel: torch.Tensor,
        dn_sentinel: torch.Tensor,
        pager: Any,
        layer_id: int,
        gu_param: nn.Parameter,
        dn_param: nn.Parameter,
        grad_enabled_outer: bool,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        d_model = orig_shape[-1]
        h_2d = hidden_states.detach().reshape(-1, d_model)
        tk_idx = top_k_index.detach().reshape(-1, top_k_index.shape[-1])
        tk_w = top_k_weights.detach().reshape(-1, top_k_weights.shape[-1])

        raw_unique = torch.unique(tk_idx.to(device="cpu", dtype=torch.int64), sorted=True).reshape(
            -1
        )
        active_idx_cpu = raw_unique[raw_unique >= 0]
        dev = hidden_states.device
        gu_active_raw = _fetch_active_weight_slice(
            pager, layer_id, 0, gu_param, active_idx_cpu, dev, slot_idx=0
        )
        dn_active_raw = _fetch_active_weight_slice(
            pager, layer_id, 1, dn_param, active_idx_cpu, dev, slot_idx=1
        )

        gu_logical = pager.host_weights[gu_param].shape
        gu_2d_view = (
            gu_active_raw.view(active_idx_cpu.numel(), -1, gu_logical[-1])
            if gu_active_raw.ndim == 4
            else gu_active_raw
        )

        out_2d = _routed_swiglu_fwd(h_2d, tk_idx, tk_w, gu_2d_view, dn_active_raw, active_idx_cpu)

        # Support BOTH use_reentrant=True and use_reentrant=False checkpoint recompute
        # (2x PCIe instead of 3x; <= 1 pinned layer) while ignoring torch.no_grad() eval passes.
        if not grad_enabled_outer:
            if _is_inside_checkpoint_forward():
                pager._ckpt_layers.add(layer_id)
        elif layer_id in pager._ckpt_layers or layer_id in pager._fwd_seen_layers:
            pager._bwd_weight_pin.clear()
            pager._bwd_weight_pin[layer_id] = (gu_active_raw, dn_active_raw)
            pager.max_pinned_layers_seen = max(
                pager.max_pinned_layers_seen, len(pager._bwd_weight_pin)
            )
        else:
            pager._fwd_seen_layers.add(layer_id)

        # NEVER save gu_active / dn_active in ctx!
        ctx.save_for_backward(h_2d, tk_idx, tk_w, active_idx_cpu, gu_sentinel, dn_sentinel)
        ctx.pager = pager
        ctx.layer_id = layer_id
        ctx.gu_param = gu_param
        ctx.dn_param = dn_param
        ctx.orig_shape = orig_shape
        ctx.tk_w_shape = top_k_weights.shape
        return out_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        h_2d, tk_idx, tk_w, active_idx_cpu, gu_sent, dn_sent = ctx.saved_tensors
        pager = ctx.pager
        layer_id = ctx.layer_id
        gu_param = ctx.gu_param
        dn_param = ctx.dn_param
        dev = grad_output.device

        pager._fwd_seen_layers.discard(layer_id)
        pinned = pager._bwd_weight_pin.pop(layer_id, None)
        if int(active_idx_cpu.numel()) == 0:
            return (
                torch.zeros(ctx.orig_shape, dtype=grad_output.dtype, device=dev),
                None,
                torch.zeros(ctx.tk_w_shape, dtype=tk_w.dtype, device=dev),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        if pinned is not None:
            gu_active_raw, dn_active_raw = pinned
            pager.bwd_pin_hits += 1
        else:
            gu_active_raw = _fetch_active_weight_slice(
                pager, layer_id, 0, gu_param, active_idx_cpu, dev, slot_idx=0
            )
            dn_active_raw = _fetch_active_weight_slice(
                pager, layer_id, 1, dn_param, active_idx_cpu, dev, slot_idx=1
            )

        gu_logical = pager.host_weights[gu_param].shape
        gu_2d_view = (
            gu_active_raw.view(active_idx_cpu.numel(), -1, gu_logical[-1])
            if gu_active_raw.ndim == 4
            else gu_active_raw
        )
        go_2d = grad_output.detach().reshape(-1, ctx.orig_shape[-1])

        grad_h, grad_w, d_gu_2d, d_dn = _routed_swiglu_bwd(
            go_2d, h_2d, tk_idx, tk_w, gu_2d_view, dn_active_raw, active_idx_cpu
        )
        d_gu = d_gu_2d.view(gu_active_raw.shape)

        # Stage sparse grads and return empty 0-elem sentinel tokens so PyTorch's
        # post_accumulate_grad_hook commits them strictly on .backward() / requested params
        # (NEVER on torch.autograd.grad(y.sum(), x)!).
        need_gu = bool(ctx.needs_input_grad[3])
        need_dn = bool(ctx.needs_input_grad[4])
        if need_gu or need_dn:
            micro_idx = pager._layer_micro_step.get(layer_id, 0)
            ga = int(pager.grad_accum)
            pager._layer_micro_step[layer_id] = 0 if (micro_idx + 1) >= ga else (micro_idx + 1)
        gu_tok: torch.Tensor | None = None
        dn_tok: torch.Tensor | None = None
        if need_gu:
            pager._staged_sparse_grads.setdefault(gu_param, []).append(
                (
                    active_idx_cpu,
                    d_gu.detach().to(device="cpu", dtype=torch.float32),
                    int(layer_id),
                    0,
                )
            )
            gu_tok = torch.empty_like(gu_sent)
        if need_dn:
            pager._staged_sparse_grads.setdefault(dn_param, []).append(
                (
                    active_idx_cpu,
                    d_dn.detach().to(device="cpu", dtype=torch.float32),
                    int(layer_id),
                    1,
                )
            )
            dn_tok = torch.empty_like(dn_sent)

        return (
            grad_h.view(ctx.orig_shape),
            None,
            grad_w.view(ctx.tk_w_shape),
            gu_tok,
            dn_tok,
            None,
            None,
            None,
            None,
            None,
        )


def _offsets_to_topk_index_weights(
    num_tokens: int,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adapt TorchTitan cumulative `offsets[E]` into `(top_k_index[T,1], top_k_weights[T,1])`.

    Validates monotonic non-decreasing cumulative offsets (`>= 0`) and explicitly leaves
    dropped tail tokens `>= offsets[-1]` unassigned (`idx=-1`, `weight=0.0`, closing `RT20-04`).
    """
    if offsets.ndim != 1:
        raise ValueError(f"offsets_E must be a 1D tensor [E], got shape {tuple(offsets.shape)}")
    off_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
    idx = torch.full((num_tokens, 1), -1, dtype=torch.int64, device=offsets.device)
    weights = torch.zeros((num_tokens, 1), dtype=torch.float32, device=offsets.device)
    prev = 0
    for e_id, end_t_raw in enumerate(off_cpu.tolist()):
        end_t = int(end_t_raw)
        if end_t < prev:
            raise ValueError(
                f"offsets must be monotonically non-decreasing; got {end_t} after {prev} at expert {e_id}"
            )
        end_clamped = min(end_t, num_tokens)
        if end_clamped > prev:
            idx[prev:end_clamped, 0] = e_id
            weights[prev:end_clamped, 0] = 1.0
        prev = end_clamped
    if prev < num_tokens:
        idx[prev:, 0] = -1
        weights[prev:, 0] = 0.0
    return idx, weights


@dataclass
class _WrappedModuleRecord:
    module: nn.Module
    layer_id: int
    gu_path: str
    dn_path: str
    gu_param: nn.Parameter
    dn_param: nn.Parameter
    orig_device: torch.device
    orig_dtype: torch.dtype
    orig_forward: Callable[..., Any]
    sd_hook_handle: Any
    ld_hook_handle: Any
    ld_post_hook_handle: Any
    grad_hook_handles: list[Any] = field(default_factory=list)


def _safe_restore_param(p: torch.Tensor, host_w: torch.Tensor) -> None:
    target = p.device
    if target.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, _total_b = torch.cuda.mem_get_info(target)
            if int(host_w.numel() * host_w.element_size()) + 256 * 1024 * 1024 > int(free_b):
                target = torch.device("cpu")
        except Exception:
            target = torch.device("cpu")
    try:
        p.data = host_w.detach().to(device=target, dtype=host_w.dtype).contiguous()
    except RuntimeError:
        p.data = host_w.detach().cpu().contiguous()


@dataclass
class DualPagedMoEHandle:
    """Reversible handle returned by `attach_dual_paged_moe_hooks(model, pager)`."""

    pager: Any
    model: nn.Module | None = None
    records: list[_WrappedModuleRecord] = field(default_factory=list)
    _detached: bool = False

    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        try:
            self.pager.flush_async()
        finally:
            self.pager._bwd_weight_pin.clear()
            self.pager._ckpt_layers.clear()
            self.pager._fwd_seen_layers.clear()
            self.pager._lru_cache.clear()
            self.pager._pending_sparse_grads.clear()
            self.pager._pending_sparse_meta.clear()
            self.pager._staged_sparse_grads.clear()
            if hasattr(self.pager, "_grad_accum_bufs"):
                self.pager._grad_accum_bufs.clear()
            if hasattr(self.pager, "_layer_micro_step"):
                self.pager._layer_micro_step.clear()
            if self.model is not None:
                clear_expert_pager(self.model, expected=self.pager)
            try:
                for rec in self.records:
                    rec.module.forward = rec.orig_forward
                    rec.sd_hook_handle.remove()
                    rec.ld_hook_handle.remove()
                    rec.ld_post_hook_handle.remove()
                    for gh in rec.grad_hook_handles:
                        gh.remove()
                    for p in (rec.gu_param, rec.dn_param):
                        host_w = self.pager.host_weights.get(p)
                        if host_w is not None:
                            _safe_restore_param(p, host_w)
                        self.pager.host_weights.pop(p, None)
                        self.pager._host_weight_raws.pop(p, None)
                        self.pager._host_weight_pinned.pop(p, None)
                        clear_logical_shape(p)
                        clear_host_weight(p)
            finally:
                self.records.clear()
                self.model = None


def attach_dual_paged_moe_hooks(model: nn.Module, pager: Any) -> DualPagedMoEHandle:
    """Relocate 3D/4D MoE expert weights to 4KB-aligned pinned host memory and attach dual-paging hooks."""
    ddp_cls = torch.nn.parallel.DistributedDataParallel
    if isinstance(model, ddp_cls) or any(isinstance(m, ddp_cls) for m in model.modules()):
        raise RuntimeError(
            "attach_dual_paged_moe_hooks does not support DistributedDataParallel: 0-element "
            "sentinels bypass DDP gradient all-reduce. Use FSDP2/single-rank or page_mode='states_only'."
        )
    handle = DualPagedMoEHandle(pager=pager, model=model)
    set_expert_pager(model, pager)
    layer_id = 0

    for _mod_name, mod in model.named_modules():
        pair = _detect_expert_pair(mod)
        if pair is None:
            continue
        gu_path, dn_path, _is_w13 = pair
        gu_param = _get_param_by_path(mod, gu_path)
        dn_param = _get_param_by_path(mod, dn_path)
        if gu_param in pager.host_weights:
            continue

        orig_dev = gu_param.device
        orig_dt = gu_param.dtype
        for p in (gu_param, dn_param):
            host_w, raw_back = allocate_aligned_host_weight(
                p,
                pin_memory=pager.use_pin_memory,
                target_device=(orig_dev if orig_dev.type != "cpu" else None),
            )
            pager.host_weights[p] = host_w
            pager._host_weight_raws[p] = raw_back
            pager._host_weight_pinned[p] = bool(host_w.is_pinned())
            set_logical_shape(p, tuple(int(d) for d in host_w.shape))
            set_host_weight(p, host_w)
            p.data = torch.empty((0,), dtype=orig_dt, device=orig_dev)

        orig_fwd = mod.forward
        lid = layer_id
        layer_id += 1

        def _make_fwd(_lid: int, _gu: nn.Parameter, _dn: nn.Parameter) -> Callable[..., Any]:
            def _paged_forward(
                hidden_states: torch.Tensor,
                top_k_index_or_offsets: torch.Tensor,
                top_k_weights: torch.Tensor | None = None,
            ) -> torch.Tensor:
                if top_k_weights is None:
                    # TorchTitan RoutedExperts signature: (hidden_states, offsets)
                    h_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
                    tk_idx, tk_w = _offsets_to_topk_index_weights(
                        h_2d.shape[0], top_k_index_or_offsets
                    )
                else:
                    tk_idx = top_k_index_or_offsets
                    tk_w = top_k_weights
                return _PagedMoEExpertsFn.apply(
                    hidden_states,
                    tk_idx,
                    tk_w,
                    _gu,
                    _dn,
                    pager,
                    _lid,
                    _gu,
                    _dn,
                    bool(torch.is_grad_enabled()),
                )

            return _paged_forward

        mod.forward = _make_fwd(lid, gu_param, dn_param)

        def _sd_hook(
            _module: nn.Module,
            state_dict: dict[str, Any],
            prefix: str,
            _local_metadata: dict[str, Any],
            _gu_path: str = gu_path,
            _dn_path: str = dn_path,
            _gu: nn.Parameter = gu_param,
            _dn: nn.Parameter = dn_param,
        ) -> dict[str, Any]:
            pager.flush_async()
            gu_key = f"{prefix}{_gu_path}"
            dn_key = f"{prefix}{_dn_path}"
            if gu_key in state_dict and _gu in pager.host_weights:
                state_dict[gu_key] = pager.host_weights[_gu]
            if dn_key in state_dict and _dn in pager.host_weights:
                state_dict[dn_key] = pager.host_weights[_dn]
            return state_dict

        def _ld_pre_hook(
            state_dict: dict[str, Any],
            prefix: str,
            _local_metadata: dict[str, Any],
            _strict: bool,
            _missing: list[str],
            _unexpected: list[str],
            _error_msgs: list[str],
            _gu_path: str = gu_path,
            _dn_path: str = dn_path,
            _gu: nn.Parameter = gu_param,
            _dn: nn.Parameter = dn_param,
        ) -> None:
            # Invalidate ALL cached/pending state before loading new checkpoint weights!
            pager._lru_cache.clear()
            pager._bwd_weight_pin.clear()
            pager._ckpt_layers.clear()
            pager._fwd_seen_layers.clear()
            pager._grad_accum_bufs.clear()
            pager._layer_micro_step.clear()
            pager._pending_sparse_grads.clear()
            pager._pending_sparse_meta.clear()
            pager._staged_sparse_grads.clear()
            for attr_p, param in ((_gu_path, _gu), (_dn_path, _dn)):
                key = f"{prefix}{attr_p}"
                if key in state_dict and param in pager.host_weights:
                    incoming = state_dict[key]
                    hw = pager.host_weights[param]
                    if incoming.shape == hw.shape:
                        hw.copy_(incoming.detach().to(device="cpu", dtype=hw.dtype))
                        state_dict[key] = param.data

        def _ld_post_hook(
            module: nn.Module,
            _incompatible_keys: Any,
            _gu_path: str = gu_path,
            _dn_path: str = dn_path,
            _gu: nn.Parameter = gu_param,
            _dn: nn.Parameter = dn_param,
        ) -> None:
            cur_gu = _get_param_by_path(module, _gu_path)
            cur_dn = _get_param_by_path(module, _dn_path)
            if cur_gu is not _gu or cur_dn is not _dn:
                raise RuntimeError(
                    "load_state_dict(assign=True) replaced a dual-paged MoE Parameter and would "
                    "orphan pager.host_weights / base_optimizer. Call pager.detach_moe_hooks() "
                    "first or pass assign=False."
                )

        sd_h = mod._register_state_dict_hook(_sd_hook)
        ld_h = mod._register_load_state_dict_pre_hook(_ld_pre_hook)
        ld_post_h = mod.register_load_state_dict_post_hook(_ld_post_hook)
        grad_hs: list[Any] = []

        def _commit_staged(p_sent: torch.Tensor) -> None:
            staged = pager._staged_sparse_grads.pop(p_sent, None)
            if staged:
                for act_idx, d_act, l_id, p_idx in staged:
                    _accumulate_pending_sparse_grad(
                        pager,
                        p_sent,
                        act_idx,
                        d_act,
                        layer_id=l_id,
                        param_idx=p_idx,
                    )
            p_sent.grad = None

        for p_s in (gu_param, dn_param):
            grad_hs.append(p_s.register_post_accumulate_grad_hook(_commit_staged))

        handle.records.append(
            _WrappedModuleRecord(
                module=mod,
                layer_id=lid,
                gu_path=gu_path,
                dn_path=dn_path,
                gu_param=gu_param,
                dn_param=dn_param,
                orig_device=orig_dev,
                orig_dtype=orig_dt,
                orig_forward=orig_fwd,
                sd_hook_handle=sd_h,
                ld_hook_handle=ld_h,
                ld_post_hook_handle=ld_post_h,
                grad_hook_handles=grad_hs,
            )
        )

    return handle
