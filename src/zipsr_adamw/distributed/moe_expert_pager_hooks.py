# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Discovery, Split-Pass autograd bridge, and slot-fence helpers for `MoeExpertPager` (`U1`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..core.primitives import get_device_module


@dataclass
class SlotFence:
    """Exclusive ownership guard preventing copy/compute overlap on a staging slab."""

    slot_id: int
    state: str = "idle"
    owner_layer: int | None = None
    event: Any = None

    def acquire_h2d(self, layer_idx: int) -> None:
        if self.state != "idle":
            raise AssertionError(
                f"Staging slot {self.slot_id} conflict: acquire_h2d(layer={layer_idx}) "
                f"while state={self.state!r} owner={self.owner_layer}."
            )
        self.state = "h2d_write"
        self.owner_layer = int(layer_idx)

    def transition_to_compute(self, layer_idx: int) -> None:
        if self.state not in ("h2d_write", "idle") or (
            self.owner_layer is not None and self.owner_layer != int(layer_idx)
        ):
            raise AssertionError(
                f"Staging slot {self.slot_id} conflict: compute(layer={layer_idx}) "
                f"while state={self.state!r} owner={self.owner_layer}."
            )
        self.state = "compute_read"
        self.owner_layer = int(layer_idx)

    def release(self, event: Any = None) -> None:
        self.state = "idle"
        self.owner_layer = None
        self.event = event


def discover_moe_expert_params(
    model: nn.Module,
    moe_params: Sequence[tuple[str, nn.Parameter]] | None = None,
) -> list[tuple[str, nn.Parameter]]:
    """Locate 3D/4D MoE expert parameters (explicit list or auto-detected by name/ndim)."""
    if moe_params is not None:
        out = [(str(n), p) for n, p in moe_params]
        for nm, p in out:
            if p.ndim < 3:
                raise ValueError(f"MoE expert param {nm!r} must have ndim >= 3, got shape {tuple(p.shape)}.")
        return out
    found: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen or p.ndim < 3:
            continue
        low = name.lower()
        if any(tok in low for tok in ("expert", "moe", "switch")):
            seen.add(id(p))
            found.append((name, p))
    return found


def partition_active_experts(
    topk_ids: torch.Tensor,
    resident_set: set[int],
    num_experts: int,
) -> tuple[list[int], list[int], list[int]]:
    """Split sorted unique active IDs into `(active_ids, hit_ids, miss_ids)`."""
    flat = [int(i) for i in torch.unique(topk_ids.detach()).reshape(-1).tolist()]
    for e_id in flat:
        if e_id < 0 or e_id >= int(num_experts):
            raise IndexError(f"Expert id {e_id} out of range [0, {num_experts}).")
    active = sorted(flat)
    hits = [e for e in active if e in resident_set]
    misses = [e for e in active if e not in resident_set]
    return active, hits, misses


def _apply_expert_group_fwd(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w_map: dict[int, torch.Tensor],
    expert_ids: Sequence[int],
) -> dict[tuple[int, int], torch.Tensor]:
    out: dict[tuple[int, int], torch.Tensor] = {}
    k_dim = int(topk_ids.shape[1])
    for e_id in expert_ids:
        w_e = w_map[e_id]
        for k_idx in range(k_dim):
            toks = torch.nonzero(topk_ids[:, k_idx] == e_id, as_tuple=False).reshape(-1)
            if toks.numel() == 0:
                continue
            out[(e_id, k_idx)] = x.index_select(0, toks) @ w_e.to(dtype=x.dtype).t()
    return out


def _reduce_deterministic_tk(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    partial: dict[tuple[int, int], torch.Tensor],
    out_dim: int,
) -> torch.Tensor:
    y = torch.zeros((x.shape[0], out_dim), dtype=x.dtype, device=x.device)
    k_dim = int(topk_ids.shape[1])
    active_sorted = sorted({e for e, _ in partial})
    for k_idx in range(k_dim):
        y_k = torch.zeros_like(y)
        for e_id in active_sorted:
            blk = partial.get((e_id, k_idx))
            if blk is None:
                continue
            toks = torch.nonzero(topk_ids[:, k_idx] == e_id, as_tuple=False).reshape(-1)
            y_k.index_copy_(0, toks, blk)
        y = y + topk_weights[:, k_idx : k_idx + 1].to(dtype=x.dtype) * y_k
    return y


def _bwd_one_slot(
    x: torch.Tensor,
    go: torch.Tensor,
    tw_k: torch.Tensor,
    w_e: torch.Tensor,
    toks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_s = x.index_select(0, toks)
    go_s = go.index_select(0, toks)
    w_c = w_e.to(dtype=go_s.dtype)
    gtw_s = (go_s * (x_s.to(dtype=go_s.dtype) @ w_c.t())).sum(dim=-1)
    scaled_go = go_s * tw_k.index_select(0, toks)
    return (scaled_go @ w_c).to(dtype=x.dtype), gtw_s, (scaled_go.t() @ x_s.to(dtype=go_s.dtype)).to(dtype=w_e.dtype)


def _bwd_expert_grads(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    grad_out: torch.Tensor,
    w_map: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    gx, gtw = torch.zeros_like(x), torch.zeros_like(topk_weights)
    gw: dict[int, torch.Tensor] = {}
    for k_idx in range(int(topk_ids.shape[1])):
        for e_id in sorted(w_map):
            toks = torch.nonzero(topk_ids[:, k_idx] == e_id, as_tuple=False).reshape(-1)
            if toks.numel() == 0:
                continue
            dx, dtw, dw = _bwd_one_slot(x, grad_out, topk_weights[:, k_idx : k_idx + 1].to(dtype=grad_out.dtype), w_map[e_id], toks)
            gx.index_add_(0, toks, dx)
            gtw[toks, k_idx] = dtw.to(dtype=topk_weights.dtype)
            gw[e_id] = dw if e_id not in gw else (gw[e_id] + dw)
    return gx, gtw, gw


class _ActiveStackToken:
    """Autograd-lifetime token so unconsumed graphs auto-prune from `active_stack`."""


class _SplitPassMoEFn(torch.autograd.Function):
    """Split-Pass forward (hot hit overlap + async H2D misses) & exact backward prefetch."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        pager: Any,
        layer_idx: int,
    ) -> torch.Tensor:
        pushed_tok: _ActiveStackToken | None = None
        try:
            active, hits, misses = pager.prepare_forward_layer(layer_idx, topk_ids, x.device)
            partial: dict[tuple[int, int], torch.Tensor] = {}
            ev_h2d = pager.start_async_h2d(layer_idx, misses, x.device) if misses else None
            if hits:
                partial.update(_apply_expert_group_fwd(x, topk_ids, pager.get_resident_weights(layer_idx, hits, x.device), hits))
            if misses:
                partial.update(_apply_expert_group_fwd(x, topk_ids, pager.await_staged_weights(layer_idx, misses, ev_h2d, x.device), misses))
            out = _reduce_deterministic_tk(x, topk_ids, topk_weights, partial, pager.layer_out_dim(layer_idx))
            track = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[2])
            tok = _ActiveStackToken() if track else None
            if pager.finish_forward_layer(layer_idx, active, hits, misses, track_backward=track, token=tok):
                pushed_tok = tok
        except Exception:
            pager._abort_forward_layer(layer_idx, token=pushed_tok)
            raise
        ctx.save_for_backward(x, topk_ids, topk_weights)
        ctx.pager = pager
        ctx.layer_idx = int(layer_idx)
        ctx.active_experts = list(active)
        ctx._active_token = pushed_tok
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x, topk_ids, topk_weights = ctx.saved_tensors
        pager, layer_idx = ctx.pager, ctx.layer_idx
        active = pager.pop_active_for_backward(layer_idx, token=getattr(ctx, "_active_token", None)) or list(ctx.active_experts)
        if layer_idx > 0:
            pager.prefetch_prev_layer_backward(layer_idx - 1, grad_out.device)
        gx, gtw, gw_map = _bwd_expert_grads(x, topk_ids, topk_weights, grad_out, pager.fetch_for_backward(layer_idx, active, grad_out.device))
        pager.commit_backward_grads(layer_idx, gw_map)
        ctx._active_token = None
        return gx, None, gtw, None, None


def _run_split_pass_eager_nograd(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pager: Any,
    layer_idx: int,
) -> torch.Tensor:
    try:
        active, hits, misses = pager.prepare_forward_layer(layer_idx, topk_ids, x.device)
        partial: dict[tuple[int, int], torch.Tensor] = {}
        ev_h2d = pager.start_async_h2d(layer_idx, misses, x.device) if misses else None
        if hits:
            partial.update(_apply_expert_group_fwd(x, topk_ids, pager.get_resident_weights(layer_idx, hits, x.device), hits))
        if misses:
            partial.update(_apply_expert_group_fwd(x, topk_ids, pager.await_staged_weights(layer_idx, misses, ev_h2d, x.device), misses))
        out = _reduce_deterministic_tk(x, topk_ids, topk_weights, partial, pager.layer_out_dim(layer_idx))
        pager.finish_forward_layer(layer_idx, active, hits, misses, track_backward=False)
        return out
    except Exception:
        pager._abort_forward_layer(layer_idx)
        raise


def run_split_pass_moe_linear(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    pager: Any,
    layer_idx: int,
) -> torch.Tensor:
    """Execute one paged sparse MoE layer with Split-Pass forward and exact backward prefetch."""
    li = int(layer_idx)
    if not (torch.is_grad_enabled() and (x.requires_grad or topk_weights.requires_grad)):
        return _run_split_pass_eager_nograd(x, topk_ids, topk_weights, pager, li)
    return _SplitPassMoEFn.apply(x, topk_ids, topk_weights, pager, li)


def sync_stream_wait(src_device: torch.device, stream: Any, event: Any) -> None:
    if src_device.type in ("cuda", "xpu") and stream is not None and event is not None:
        stream.wait_event(event)


def current_device_stream(device: torch.device) -> Any:
    if device.type in ("cuda", "xpu"):
        return get_device_module(device).current_stream(device)
    return None
