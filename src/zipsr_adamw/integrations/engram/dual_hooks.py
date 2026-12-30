# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`DualEndEngramGate` (`-0.0` guard), recompute-safe `ContextVar`, and frozen `R_theta` check."""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import hashlib
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

_STREAM_CHUNK_BYTES = 8 * 1024 * 1024
_ACTIVE_CTX: contextvars.ContextVar[EngramStepState | None] = contextvars.ContextVar(
    "engram_step_state", default=None
)
_FALLBACK_LOCK = threading.Lock()
_ACTIVE_FALLBACKS: list[tuple[object, EngramStepState]] = []


def _peek_fallback_context() -> EngramStepState | None:
    with _FALLBACK_LOCK:
        return _ACTIVE_FALLBACKS[-1][1] if _ACTIVE_FALLBACKS else None


def _pop_fallback_context(fb_tok: object) -> None:
    with _FALLBACK_LOCK:
        for i in range(len(_ACTIVE_FALLBACKS) - 1, -1, -1):
            if _ACTIVE_FALLBACKS[i][0] is fb_tok:
                del _ACTIVE_FALLBACKS[i]
                break


def _active_hook_context() -> EngramStepState | None:
    ctx = _ACTIVE_CTX.get()
    if ctx is None and torch.is_grad_enabled():
        # B9: CUDA autograd worker threads do not inherit the main thread's ContextVar.
        ctx = _peek_fallback_context()
    return ctx


@dataclass
class EngramStepState:
    """Per-step context surviving `torch.utils.checkpoint` activation recomputation."""

    engram_table: Any
    slot_ids: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    uniq_ids: torch.Tensor | None = None
    inv_map: torch.Tensor | None = None
    inverse_map: torch.Tensor | None = None
    _resolved_vec: torch.Tensor | None = None
    step_token_seq: int | None = None

    def reset_decode_step(self, seq_len: int | None = None) -> None:
        """Invalidate cached resolved vector across `prefill -> decode` step transitions."""
        self._resolved_vec = None
        self.step_token_seq = None if seq_len is None else int(seq_len)


@contextlib.contextmanager
def engram_step_context(state: EngramStepState) -> Iterator[EngramStepState]:
    """Bind `EngramStepState` across `forward + backward` via `ContextVar` + scoped worker fallback (B9)."""
    state._resolved_vec = None
    tok = _ACTIVE_CTX.set(state)
    fb_tok = object()
    with _FALLBACK_LOCK:
        _ACTIVE_FALLBACKS.append((fb_tok, state))
    try:
        yield state
    finally:
        state._resolved_vec = None
        _pop_fallback_context(fb_tok)
        _ACTIVE_CTX.reset(tok)


def current_engram_context() -> EngramStepState | None:
    return _ACTIVE_CTX.get()


def _sanitize_neg_zero(t: torch.Tensor) -> torch.Tensor:
    # B8: IEEE-754 `t + 0.0` normalizes `-0.0 -> +0.0` bit-for-bit while preserving `dy/dt == 1.0`.
    return t + 0.0


class DualEndEngramGate(nn.Module):
    """Dual-end context-gated Engram injection module (exact `a2o.engram_dual_v1` key names)."""

    def __init__(self, hidden_dim: int = 3072, engram_dim: int = 512, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.hidden_dim, self.engram_dim = int(hidden_dim), int(engram_dim)
        self.norm_w = nn.Parameter(torch.ones(self.engram_dim, dtype=dtype))
        self.proj_w = nn.Parameter(torch.empty((self.hidden_dim, self.engram_dim), dtype=dtype))
        self.gate_w = nn.Parameter(torch.zeros(self.hidden_dim, dtype=dtype))
        self.ctx_q_w = nn.Parameter(torch.empty((64, self.hidden_dim), dtype=dtype))
        self.ctx_k_w = nn.Parameter(torch.empty((64, self.engram_dim), dtype=dtype))
        nn.init.normal_(self.proj_w, mean=0.0, std=0.02)
        nn.init.normal_(self.ctx_q_w, mean=0.0, std=0.02)
        nn.init.normal_(self.ctx_k_w, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor, engram_vec: torch.Tensor) -> torch.Tensor:
        """Return `hidden + gate_w * (rms(proj_w(engram_vec)) * ctx_alpha)` (`+0.0` at step 0)."""
        gw = _sanitize_neg_zero(self.gate_w.to(dtype=torch.float32))
        if (not (self.training and torch.is_grad_enabled())) and (not bool((gw != 0.0).any().item())):
            return hidden
        hf = hidden.to(dtype=torch.float32)
        ef = engram_vec.to(dtype=torch.float32)
        rms = torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        en = ef * rms * self.norm_w.to(dtype=torch.float32)
        q = torch.matmul(hf, self.ctx_q_w.to(dtype=torch.float32).t())
        k = torch.matmul(en, self.ctx_k_w.to(dtype=torch.float32).t())
        alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / (float(k.shape[-1]) ** 0.5))
        proj = torch.matmul(en, self.proj_w.to(dtype=torch.float32).t())
        delta = proj * alpha * gw
        return (hf + _sanitize_neg_zero(delta)).to(dtype=hidden.dtype)


def _feed_tensor_sha256(hasher: Any, t: torch.Tensor) -> None:
    cpu_t = t.detach().contiguous().cpu()
    nbytes = int(cpu_t.numel()) * int(cpu_t.element_size())
    if nbytes == 0:
        return
    mv = memoryview((ctypes.c_ubyte * nbytes).from_address(int(cpu_t.data_ptr())))
    for off in range(0, nbytes, _STREAM_CHUNK_BYTES):
        hasher.update(mv[off : min(nbytes, off + _STREAM_CHUNK_BYTES)])


def assert_r_theta_frozen(
    model: nn.Module,
    *,
    layer_indices: Sequence[int] = tuple(range(14, 38)),
    expected_sha256: str | None = None,
) -> str:
    """Fail-closed verify all `R_theta` layers have `requires_grad=False` and unchanged SHA-256."""
    layers = getattr(model, "layers", None)
    if layers is None:
        raise ValueError("Model lacks `.layers` attribute required for R_theta freeze check.")
    hasher = hashlib.sha256()
    for idx in layer_indices:
        if int(idx) >= len(layers):
            continue
        for name, param in layers[int(idx)].named_parameters():
            if param.requires_grad:
                raise RuntimeError(f"R_theta parameter layers[{idx}].{name} must remain frozen (requires_grad=False).")  # fmt: skip
            hasher.update(f"layers.{idx}.{name}:{param.dtype}:{tuple(param.shape)}".encode())
            _feed_tensor_sha256(hasher, param)
    digest = hasher.hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(f"R_theta frozen SHA-256 mismatch: expected {expected_sha256[:16]}, got {digest[:16]}.")
    return digest


def _fetch_compact_rows(table: Any) -> torch.Tensor | None:
    if getattr(table, "_pending_gpu", None) is not None and hasattr(table, "wait_prefetch"):
        _u, rows = table.wait_prefetch()
        return rows
    if hasattr(table, "cached_prefetch"):
        _u, rows = table.cached_prefetch()
        return rows
    return None


def _resolve_engram_vec(
    ctx: EngramStepState, target_device: torch.device, *, reuse_cache: bool
) -> torch.Tensor | None:
    inv = ctx.inverse_map if ctx.inverse_map is not None else ctx.inv_map
    if inv is None:
        return None
    cur_seq = int(inv.shape[-2]) if inv.ndim >= 2 else int(inv.shape[0])
    # B9: reuse `_resolved_vec` only under `no_grad` so training/recompute re-gathers cleanly (0 extra H2D).
    if reuse_cache and ctx._resolved_vec is not None and ctx.step_token_seq == cur_seq and not torch.is_grad_enabled():
        return ctx._resolved_vec
    gpu_rows = _fetch_compact_rows(ctx.engram_table)
    if gpu_rows is None:
        return None
    inv_d = inv.to(device=gpu_rows.device, dtype=torch.int64)
    gathered = gpu_rows.index_select(0, inv_d.clamp_min(0).reshape(-1)).view(*inv_d.shape, gpu_rows.shape[-1])
    vec = (gathered * (inv_d >= 0).unsqueeze(-1).to(dtype=gathered.dtype)).reshape(*inv_d.shape[:-1], -1)
    if vec.device != target_device:
        vec = vec.to(device=target_device)
    ctx._resolved_vec = vec
    ctx.step_token_seq = cur_seq
    return vec


def attach_dual_engram_hooks(
    model: nn.Module,
    in_gate: DualEndEngramGate,
    out_gate: DualEndEngramGate,
    *,
    in_layer_idx: int = 4,
    out_layer_idx: int = 41,
) -> list[Any]:
    """Register `layers[in_layer_idx]` / `layers[out_layer_idx]` hooks with zero `_zipsr_*` writes."""
    layers = getattr(model, "layers", None)
    if layers is None or max(in_layer_idx, out_layer_idx) >= len(layers):
        raise ValueError("Model `.layers` missing or shorter than requested dual-engram indices.")

    def _make_hook(gate: DualEndEngramGate, *, reuse_cache: bool) -> Any:
        def _hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            ctx = _active_hook_context()
            if ctx is None:
                return output
            is_tup = isinstance(output, tuple)
            h = output[0] if is_tup else output
            vec = _resolve_engram_vec(ctx, h.device, reuse_cache=reuse_cache)
            if vec is None:
                return output
            new_h = gate(h, vec)
            return (new_h, *output[1:]) if is_tup else new_h
        return _hook

    return [
        layers[int(in_layer_idx)].register_forward_hook(_make_hook(in_gate, reuse_cache=False)),
        layers[int(out_layer_idx)].register_forward_hook(_make_hook(out_gate, reuse_cache=True)),
    ]


__all__ = [
    "DualEndEngramGate", "EngramStepState", "assert_r_theta_frozen",
    "attach_dual_engram_hooks", "current_engram_context", "engram_step_context",
]
