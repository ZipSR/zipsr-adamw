# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""`DualEndEngramGate` (`-0.0` guard), recompute-safe `ContextVar`, and frozen `R_theta` check."""
from __future__ import annotations

import contextlib
import contextvars
import ctypes
import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

_STREAM_CHUNK_BYTES = 8 * 1024 * 1024
_ACTIVE_CTX: contextvars.ContextVar[EngramStepState | None] = contextvars.ContextVar(
    "engram_step_state", default=None
)


@dataclass
class EngramStepState:
    """Per-step context surviving `torch.utils.checkpoint` activation recomputation."""

    engram_table: Any
    slot_ids: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None
    uniq_ids: torch.Tensor | None = None
    inv_map: torch.Tensor | None = None


@contextlib.contextmanager
def engram_step_context(state: EngramStepState) -> Iterator[EngramStepState]:
    """Bind `EngramStepState` across full `forward + backward` lifecycle via `ContextVar`."""
    tok = _ACTIVE_CTX.set(state)
    try:
        yield state
    finally:
        _ACTIVE_CTX.reset(tok)


def current_engram_context() -> EngramStepState | None:
    return _ACTIVE_CTX.get()


def _sanitize_neg_zero(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t == 0.0, torch.zeros_like(t), t)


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
        if not bool((gw != 0.0).any().item()):
            return hidden
        hf = hidden.to(dtype=torch.float32)
        ef = engram_vec.to(dtype=torch.float32)
        rms = torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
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

    def _make_hook(gate: DualEndEngramGate, *, is_out: bool) -> Any:
        def _hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            ctx = current_engram_context()
            if ctx is None:
                return output
            vec = ctx.engram_table.cached_vec if hasattr(ctx.engram_table, "cached_vec") else None
            if vec is None and is_out:
                return output
            if vec is None:
                return output
            return gate(output, vec)
        return _hook

    return [
        layers[int(in_layer_idx)].register_forward_hook(_make_hook(in_gate, is_out=False)),
        layers[int(out_layer_idx)].register_forward_hook(_make_hook(out_gate, is_out=True)),
    ]


__all__ = [
    "DualEndEngramGate", "EngramStepState", "assert_r_theta_frozen",
    "attach_dual_engram_hooks", "current_engram_context", "engram_step_context",
]
