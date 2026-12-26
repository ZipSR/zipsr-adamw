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
"""Zero-`.item()`, zero-graph-break exact chunked linear cross-entropy.

Supports:
  - `lm_head: nn.Module | torch.Tensor` (plain `nn.Linear`, raw weight Tensor, or wrapped/quantized modules)
  - `chunk_size` and legacy alias `chunk_tokens`
  - `shift_labels`, `n_items`, `label_smoothing`, `logit_softcapping`, `logit_scale_multiply`,
    `logit_scale_divide`, `z_loss` / `z_loss_weight`, adaptive `target_mb`, `reduction`
  - Analytical softmax/softcap/z-loss backward accumulating weight gradients in-place via `addmm_`
    (zero `torch.autograd.grad`, zero `.item()` syncs, zero Dynamo graph breaks)
  - Multi-backend autocast (`cuda`, `cpu`, `xpu`, `mps`) and BF16-hidden + FP32-head alignment
  - Safe all-ignored fallback with `requires_grad=True` anchor and `parameters(recurse=True)` dtype probe

Note on `fsdp2_unshard=True`: wrapping only the Python forward call does not prevent FSDP2's
post-forward resharding hook from resharding `lm_head` before `loss.backward()` unless the caller
manages `set_reshard_after_forward(False)` outside the loss invocation.
"""

from __future__ import annotations

import contextlib
import sys
import weakref
from collections.abc import Iterator
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_fsdp2_module(module: nn.Module) -> bool:
    """Return True if `module` is an FSDP2 `FSDPModule` or exposes `unshard`/`reshard`."""
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FSDPModule", None) if fsdp_mod is not None else None
    if fsdp_cls is not None and isinstance(module, fsdp_cls):
        return True
    return callable(getattr(module, "unshard", None)) and callable(getattr(module, "reshard", None))


def _is_plain_linear(module: nn.Module) -> bool:
    """Return True only for an unwrapped, non-quantized `torch.nn.Linear`."""
    if type(module) is not nn.Linear:
        return False
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    if w.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return False
    if type(w) is not torch.Tensor and type(w) is not nn.Parameter:
        return False
    return True


def _is_fast_linear(module: nn.Module) -> bool:
    """Return True for plain `nn.Linear` or unsharded FSDP2 `FSDPLinear` with dense weight."""
    if not isinstance(module, nn.Linear):
        return False
    if type(module) is not nn.Linear and not _is_fsdp2_module(module):
        return False
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    if w.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return False
    if type(w) is not torch.Tensor and type(w) is not nn.Parameter:
        return False
    return True


def _get_fsdp2_reshard_after_forward(sub: Any) -> Any:
    """Read actual FSDP2 `post_forward_mesh_info` verbatim when present (preserves HSDP int degrees)."""
    get_state = getattr(sub, "_get_fsdp_state", None)
    if callable(get_state):
        state = get_state()
        pg = getattr(state, "_fsdp_param_group", None)
        if pg is not None and hasattr(pg, "post_forward_mesh_info"):
            return ("__mesh_info__", pg.post_forward_mesh_info)
    if hasattr(sub, "reshard_after_forward"):
        return sub.reshard_after_forward
    if hasattr(sub, "_reshard_after_forward"):
        return sub._reshard_after_forward
    return True


def _restore_fsdp2_reshard_after_forward(sub: Any, prev_raf: Any) -> None:
    """Restore FSDP2 `post_forward_mesh_info` verbatim (or call `set_reshard_after_forward`)."""
    if isinstance(prev_raf, tuple) and len(prev_raf) == 2 and prev_raf[0] == "__mesh_info__":
        get_state = getattr(sub, "_get_fsdp_state", None)
        if callable(get_state):
            pg = getattr(get_state(), "_fsdp_param_group", None)
            if pg is not None and hasattr(pg, "post_forward_mesh_info"):
                pg.post_forward_mesh_info = prev_raf[1]
                return
        prev_raf = prev_raf[1] is not None
    set_raf = getattr(sub, "set_reshard_after_forward", None)
    if callable(set_raf):
        set_raf(prev_raf)


def _make_fsdp2_zero_anchor_scalar(
    h_2d: torch.Tensor,
    lm_head: nn.Module,
    *,
    detach_input: bool = False,
) -> torch.Tensor:
    """Run a zero-token forward through `FSDPLinear` returning a `0.0`-scaled hook anchor scalar."""
    h_zero = h_2d[:0]
    if detach_input:
        h_zero = h_zero.detach()
    w = getattr(lm_head, "weight", None)
    if (
        isinstance(w, torch.Tensor)
        and not torch.is_autocast_enabled(h_zero.device.type)
        and h_zero.dtype != w.dtype
    ):
        h_zero = h_zero.to(dtype=w.dtype)
    # FSDP2 skips RegisterPostBackwardFunction if no input tensor requires_grad (frozen hidden).
    if not h_zero.requires_grad and (
        detach_input
        or any(
            isinstance(p, torch.Tensor) and p.requires_grad
            for p in lm_head.parameters(recurse=True)
        )
    ):
        h_zero = h_zero.detach().requires_grad_(True)
    y_zero = lm_head(h_zero)
    return y_zero.sum().to(dtype=torch.float32) * 0.0


def _attach_fsdp2_zero_anchor(
    h_2d: torch.Tensor,
    lm_head: nn.Module,
    *,
    precomputed_anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attach a zero-token `FSDPLinear` forward anchor so FSDP2 registers post-backward hooks."""
    if not (_is_fsdp2_module(lm_head) and torch.is_grad_enabled()):
        return h_2d
    if precomputed_anchor is not None:
        return h_2d + precomputed_anchor.to(device=h_2d.device, dtype=h_2d.dtype)
    zero_anchor = _make_fsdp2_zero_anchor_scalar(h_2d, lm_head, detach_input=False)
    return h_2d + zero_anchor.to(dtype=h_2d.dtype)


def _resolve_chunk_size(
    n_tokens: int,
    vocab_size: int,
    *,
    chunk_size: int | None,
    target_mb: float,
) -> int:
    if chunk_size is not None:
        return max(1, min(n_tokens, int(chunk_size)))
    eff_mb = min(4096.0, max(1.0, float(target_mb)))
    bytes_per_token = max(1, int(vocab_size) * 16)
    budget_bytes = eff_mb * (1024.0 * 1024.0)
    auto_c = max(1, int(budget_bytes // bytes_per_token))
    if auto_c >= 128:
        auto_c = (auto_c // 128) * 128
    return max(1, min(n_tokens, auto_c))


def _compiler_disable(fn: Any) -> Any:
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
        return torch.compiler.disable(fn)
    return fn


@_compiler_disable
def _fsdp2_discover_modules(module: nn.Module) -> list[Any]:
    fsdp_mod = sys.modules.get("torch.distributed.fsdp")
    fsdp_cls = getattr(fsdp_mod, "FSDPModule", None) if fsdp_mod is not None else None
    found: list[Any] = []
    if fsdp_cls is not None:
        for sub in module.modules():
            if isinstance(sub, fsdp_cls) and hasattr(sub, "unshard"):
                found.append(sub)
    if not found and hasattr(module, "unshard") and callable(module.unshard):
        found.append(module)
    return found


@_compiler_disable
def _fsdp2_unshard_submodules(module: nn.Module) -> list[tuple[Any, Any]]:
    unsharded: list[tuple[Any, Any]] = []
    for sub in _fsdp2_discover_modules(module):
        prev_raf = _get_fsdp2_reshard_after_forward(sub)
        set_raf = getattr(sub, "set_reshard_after_forward", None)
        if callable(set_raf):
            set_raf(False)
        handle = sub.unshard()
        if handle is not None and hasattr(handle, "wait"):
            handle.wait()
        unsharded.append((sub, prev_raf))
    return unsharded


@_compiler_disable
def _fsdp2_reshard_submodules(modules: list[tuple[Any, Any]]) -> None:
    for sub, prev_raf in reversed(modules):
        reshard_fn = getattr(sub, "reshard", None)
        if callable(reshard_fn):
            reshard_fn()
        _restore_fsdp2_reshard_after_forward(sub, prev_raf)


@_compiler_disable
def _bind_standalone_fsdp2_release(
    lm_head: nn.Module,
    unsharded: list[tuple[Any, Any]],
    out_tensors: tuple[torch.Tensor, ...],
) -> None:
    """Defer `fsdp2_unshard=True` reshard until post-backward (with GC finalizer for skipped bwd)."""
    req_out = tuple(t for t in out_tensors if t.requires_grad)
    if not req_out:
        _fsdp2_reshard_submodules(unsharded)
        return
    req_params = tuple(p for p in lm_head.parameters(recurse=True) if p.requires_grad)
    req_targets = req_params if req_params else req_out
    released = [False]
    handles: list[Any] = []
    finalizers: list[Any] = []

    def _done() -> None:
        if not released[0]:
            released[0] = True
            for fin in finalizers:
                fin.detach()
            finalizers.clear()
            for hd in handles:
                hd.remove()
            handles.clear()
            _fsdp2_reshard_submodules(unsharded)

    def _on_grad(_grad: torch.Tensor) -> None:
        torch.autograd.Variable._execution_engine.queue_callback(_done)

    for t in req_targets:
        handles.append(t.register_hook(_on_grad))
    for ot in req_out:
        finalizers.append(weakref.finalize(ot, _done))


@contextlib.contextmanager
def _maybe_fsdp2_unshard(module: nn.Module, enabled: bool) -> Iterator[None]:
    """Lazily call FSDP2 `unshard()`/`reshard()` around forward chunk execution only.

    For autograd-enabled `chunked_linear_cross_entropy` / `chunked_per_token_logps_and_entropy`
    calls, reshard is deferred to post-backward via `_bind_standalone_fsdp2_release` so saved
    unsharded weight tensors remain valid during `.backward()`.
    """
    if not enabled:
        yield
        return
    unsharded = _fsdp2_unshard_submodules(module)
    try:
        yield
    finally:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)


def _compute_logit_scale(
    logit_scale_multiply: float | None,
    logit_scale_divide: float | None,
) -> float:
    eff = 1.0
    if logit_scale_multiply is not None:
        eff *= float(logit_scale_multiply)
    if logit_scale_divide is not None and float(logit_scale_divide) != 0.0:
        eff /= float(logit_scale_divide)
    return eff


def _chunk_loss_and_terms_branchless(
    logits_f32: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    label_smoothing: float,
    logit_softcapping: float | None,
    eff_scale: float,
    z_loss: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Branchless per-chunk loss sum and valid token count (zero `.item()`, zero boolean index)."""
    valid_mask = targets != ignore_index
    valid_f = valid_mask.to(dtype=torch.float32)
    valid_count = valid_f.sum()

    if eff_scale != 1.0:
        logits_f32 = logits_f32 * eff_scale
    if logit_softcapping is not None and logit_softcapping > 0.0:
        cap = float(logit_softcapping)
        logits_f32 = cap * torch.tanh(logits_f32 / cap)

    ce_sum = F.cross_entropy(
        logits_f32,
        targets,
        ignore_index=ignore_index,
        reduction="sum",
        label_smoothing=float(label_smoothing),
    )
    total = ce_sum
    if z_loss > 0.0:
        lse = torch.logsumexp(logits_f32, dim=-1)
        total = total + float(z_loss) * ((lse * lse) * valid_f).sum()
    return total, valid_count


class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Exact zero-`.item()`, zero-graph-break chunked linear CE with in-place `addmm_` backward."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        label_smoothing: float,
        logit_softcapping: float | None,
        eff_scale: float,
        z_loss: float,
        n_items: torch.Tensor | None,
        reduction: str,
    ) -> torch.Tensor:
        n_tokens = hidden.shape[0]
        device = hidden.device
        dev_type = device.type
        if dev_type in ("cuda", "xpu", "cpu", "mps") and torch.is_autocast_enabled(dev_type):
            compute_dtype = torch.get_autocast_dtype(dev_type)
        elif hidden.dtype == weight.dtype:
            compute_dtype = hidden.dtype
        else:
            compute_dtype = torch.float32

        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )

        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        valid_count = torch.zeros((), dtype=torch.float32, device=device)

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden[start:end]
                if h_c.dtype != compute_dtype:
                    h_c = h_c.to(dtype=compute_dtype)
                t_c = targets[start:end]
                valid_mask = t_c != ignore_index
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
                logits_c = F.linear(h_c, w_comp, b_comp).float()
                c_loss, c_cnt = _chunk_loss_and_terms_branchless(
                    logits_c,
                    t_c,
                    ignore_index=ignore_index,
                    label_smoothing=label_smoothing,
                    logit_softcapping=logit_softcapping,
                    eff_scale=eff_scale,
                    z_loss=z_loss,
                )
                loss_sum = loss_sum + c_loss
                valid_count = valid_count + c_cnt

        if reduction == "sum":
            denom = torch.ones((), dtype=torch.float32, device=device)
            out = torch.where(
                valid_count > 0.0,
                loss_sum,
                torch.zeros((), dtype=torch.float32, device=device),
            )
        elif n_items is not None:
            denom = torch.clamp(n_items.to(device=device, dtype=torch.float32).reshape(()), min=1.0)
            out = torch.where(
                valid_count > 0.0,
                loss_sum / denom,
                torch.zeros((), dtype=torch.float32, device=device),
            )
        else:
            denom = torch.clamp(valid_count, min=1.0)
            out = torch.where(
                valid_count > 0.0,
                loss_sum / denom,
                torch.zeros((), dtype=torch.float32, device=device),
            )

        if bias is not None:
            ctx.save_for_backward(hidden, weight, bias, targets, valid_count, denom)
        else:
            ctx.save_for_backward(hidden, weight, targets, valid_count, denom)
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.chunk_size = chunk_size
        ctx.ignore_index = ignore_index
        ctx.label_smoothing = float(label_smoothing)
        ctx.logit_softcapping = logit_softcapping
        ctx.eff_scale = float(eff_scale)
        ctx.z_loss = float(z_loss)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        if ctx.has_bias:
            hidden, weight, bias, targets, valid_count, denom = ctx.saved_tensors
        else:
            hidden, weight, targets, valid_count, denom = ctx.saved_tensors
            bias = None

        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(bias is not None and ctx.needs_input_grad[2])

        n_tokens = hidden.shape[0]
        compute_dtype: torch.dtype = ctx.compute_dtype
        c_size: int = ctx.chunk_size
        ign: int = ctx.ignore_index
        ls: float = ctx.label_smoothing
        softcap: float | None = ctx.logit_softcapping
        eff_scale: float = ctx.eff_scale
        z_loss: float = ctx.z_loss
        softcap_active = softcap is not None and softcap > 0.0

        grad_h = torch.zeros_like(hidden) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_b = torch.zeros_like(bias) if need_b else None

        scale = torch.where(
            valid_count > 0.0,
            grad_output.to(dtype=torch.float32) / denom,
            torch.zeros((), dtype=torch.float32, device=hidden.device),
        )
        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )
        vocab_size = float(weight.shape[0])

        with torch.no_grad():
            for start in range(0, n_tokens, c_size):
                end = min(start + c_size, n_tokens)
                t_c = targets[start:end]
                valid_mask = t_c != ign

                h_orig = hidden[start:end]
                h_c = h_orig if h_orig.dtype == compute_dtype else h_orig.to(dtype=compute_dtype)
                # RT021-07: scrub ignored rows BEFORE F.linear so Inf/NaN hidden states cannot poison grads.
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
                logits_c = F.linear(h_c, w_comp, b_comp).float()
                if eff_scale != 1.0:
                    logits_c.mul_(eff_scale)
                tanh_c: torch.Tensor | None = None
                if softcap_active:
                    cap = float(softcap)  # type: ignore[arg-type]
                    tanh_c = torch.tanh(logits_c / cap)
                    logits_c = cap * tanh_c

                lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
                probs_c = torch.exp(logits_c - lse_c)
                del logits_c

                if z_loss > 0.0:
                    probs_c.mul_(1.0 + (2.0 * z_loss) * lse_c)
                if ls > 0.0:
                    probs_c.sub_(ls / vocab_size)

                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
                valid_col = valid_mask.unsqueeze(-1).to(dtype=probs_c.dtype)
                probs_c.scatter_add_(1, safe_t.unsqueeze(1), -(1.0 - ls) * valid_col)
                probs_c = torch.where(valid_mask.unsqueeze(-1), probs_c, torch.zeros_like(probs_c))
                if tanh_c is not None:
                    probs_c.mul_(1.0 - tanh_c * tanh_c)
                    del tanh_c
                if eff_scale != 1.0:
                    probs_c.mul_(eff_scale)
                probs_c.mul_(scale)
                d_logits_c = (
                    probs_c if probs_c.dtype == compute_dtype else probs_c.to(dtype=compute_dtype)
                )
                del probs_c

                if grad_h is not None:
                    gh_c = torch.matmul(d_logits_c, w_comp)
                    grad_h[start:end] = (
                        gh_c if gh_c.dtype == grad_h.dtype else gh_c.to(dtype=grad_h.dtype)
                    )
                    del gh_c

                if grad_w is not None:
                    if grad_w.dtype == compute_dtype:
                        grad_w.addmm_(d_logits_c.t(), h_c)
                    elif grad_w.dtype == torch.float32:
                        grad_w.addmm_(d_logits_c.float().t(), h_c.float())
                    else:
                        grad_w.addmm_(
                            d_logits_c.to(dtype=grad_w.dtype).t(),
                            h_c.to(dtype=grad_w.dtype),
                        )

                if grad_b is not None:
                    grad_b.add_(d_logits_c.sum(dim=0, dtype=torch.float32).to(dtype=grad_b.dtype))

                del d_logits_c

        return (
            grad_h,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _chunked_module_fallback(
    hidden_2d: torch.Tensor,
    lm_head: nn.Module,
    targets_1d: torch.Tensor,
    *,
    chunk_size: int,
    ignore_index: int,
    label_smoothing: float,
    logit_softcapping: float | None,
    eff_scale: float,
    z_loss: float,
    n_items: torch.Tensor | None,
    reduction: str,
) -> torch.Tensor:
    """Branchless chunked forward/backward fallback for wrapped/quantized `lm_head` modules."""
    n_tokens = hidden_2d.shape[0]
    device = hidden_2d.device
    head_dtype = None
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point():
            head_dtype = p.dtype
            break

    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    total_valid = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        t_c = targets_1d[start:end]
        h_c = hidden_2d[start:end]
        if head_dtype is not None and h_c.dtype != head_dtype:
            h_c = h_c.to(dtype=head_dtype)
        h_c = torch.where((t_c != ignore_index).unsqueeze(-1), h_c, torch.zeros_like(h_c))
        logits_c = lm_head(h_c).float()
        c_loss, c_cnt = _chunk_loss_and_terms_branchless(
            logits_c,
            t_c,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            logit_softcapping=logit_softcapping,
            eff_scale=eff_scale,
            z_loss=z_loss,
        )
        total_loss = total_loss + c_loss
        total_valid = total_valid + c_cnt

    # Zero-multiplied anchor guarantees `loss.requires_grad=True` on all-ignored microbatches.
    anchor = hidden_2d.sum().float() * 0.0
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point() and p.requires_grad:
            anchor = anchor + p.sum().float() * 0.0
    total_loss = total_loss + anchor

    if reduction == "sum":
        return total_loss
    if n_items is not None:
        return total_loss / torch.clamp(
            n_items.to(device=device, dtype=torch.float32).reshape(()), min=1.0
        )
    return total_loss / torch.clamp(total_valid, min=1.0)


def _resolve_compute_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    dev_type = hidden.device.type
    if dev_type in ("cuda", "xpu", "cpu", "mps") and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    if hidden.dtype == weight.dtype:
        return hidden.dtype
    return torch.float32


class _ChunkedLogpsEntropyFn(torch.autograd.Function):
    """Exact zero-`.item()` chunked per-token log-probs and optional Shannon entropy.

    Forward and backward materialize at most `[chunk_size, V]` logits in FP32, giving
    `O(chunk_size * V)` peak memory for long-completion RLVR (GRPO / PPO).
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        chunk_size: int,
        temperature: float,
        compute_entropy: bool,
        ignore_index: int,
        logit_softcapping: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tokens = hidden.shape[0]
        device = hidden.device
        compute_dtype = _resolve_compute_dtype(hidden, weight)
        temp_f = float(temperature)
        softcap_f = (
            float(logit_softcapping)
            if (logit_softcapping is not None and float(logit_softcapping) > 0.0)
            else None
        )

        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )

        logps_out = torch.empty(n_tokens, dtype=torch.float32, device=device)
        ent_out = torch.empty(
            n_tokens if compute_entropy else 0,
            dtype=torch.float32,
            device=device,
        )

        with torch.no_grad():
            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                h_c = hidden[start:end]
                if h_c.dtype != compute_dtype:
                    h_c = h_c.to(dtype=compute_dtype)
                t_c = targets[start:end]
                valid_mask = t_c != ignore_index
                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))

                z = F.linear(h_c, w_comp, b_comp).float()
                if temp_f != 1.0:
                    z = z / temp_f
                if softcap_f is not None:
                    z = softcap_f * torch.tanh(z / softcap_f)
                lse = torch.logsumexp(z, dim=-1)
                z_y = z.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                logp_c = torch.where(valid_mask, z_y - lse, torch.zeros_like(lse))
                logps_out[start:end] = logp_c

                if compute_entropy:
                    log_p = z - lse.unsqueeze(-1)
                    p_c = torch.exp(log_p)
                    ent_c = -(p_c * log_p).sum(dim=-1)
                    ent_out[start:end] = torch.where(valid_mask, ent_c, torch.zeros_like(ent_c))

        if bias is not None:
            ctx.save_for_backward(hidden, weight, bias, targets)
        else:
            ctx.save_for_backward(hidden, weight, targets)
        ctx.has_bias = bias is not None
        ctx.compute_dtype = compute_dtype
        ctx.chunk_size = int(chunk_size)
        ctx.temperature = temp_f
        ctx.compute_entropy = bool(compute_entropy)
        ctx.ignore_index = int(ignore_index)
        ctx.logit_softcapping = softcap_f
        return logps_out, ent_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_logps: torch.Tensor | None,
        grad_ent: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        if ctx.has_bias:
            hidden, weight, bias, targets = ctx.saved_tensors
        else:
            hidden, weight, targets = ctx.saved_tensors
            bias = None

        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(bias is not None and ctx.needs_input_grad[2])

        n_tokens = hidden.shape[0]
        compute_dtype: torch.dtype = ctx.compute_dtype
        c_size: int = ctx.chunk_size
        temp_f: float = ctx.temperature
        compute_entropy: bool = ctx.compute_entropy
        ign: int = ctx.ignore_index
        softcap_f: float | None = ctx.logit_softcapping

        grad_h = torch.zeros_like(hidden) if need_h else None
        grad_w = torch.zeros_like(weight) if need_w else None
        grad_b = torch.zeros_like(bias) if need_b else None

        if grad_logps is None and grad_ent is None:
            return grad_h, grad_w, grad_b, None, None, None, None, None, None

        w_comp = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_comp = (
            None
            if bias is None
            else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        )

        with torch.no_grad():
            for start in range(0, n_tokens, c_size):
                end = min(start + c_size, n_tokens)
                t_c = targets[start:end]
                valid_mask = t_c != ign
                safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))

                h_orig = hidden[start:end]
                h_c = h_orig if h_orig.dtype == compute_dtype else h_orig.to(dtype=compute_dtype)
                # RT021-07: scrub ignored rows BEFORE F.linear so Inf/NaN hidden states cannot poison grads.
                h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
                z = F.linear(h_c, w_comp, b_comp).float()
                if temp_f != 1.0:
                    z = z / temp_f
                tanh_c: torch.Tensor | None = None
                if softcap_f is not None:
                    tanh_c = torch.tanh(z / softcap_f)
                    z = softcap_f * tanh_c
                lse = torch.logsumexp(z, dim=-1, keepdim=True)
                p_c = torch.exp(z - lse)

                d_z = torch.zeros_like(p_c)
                if grad_logps is not None:
                    gl_c = grad_logps[start:end].float().unsqueeze(-1)
                    # d(logp_y)/dz_j = (1_{j==y} - p_j)
                    d_logp = -p_c * gl_c
                    d_logp.scatter_add_(1, safe_t.unsqueeze(1), gl_c)
                    d_z.add_(d_logp)

                if compute_entropy and grad_ent is not None:
                    ge_c = grad_ent[start:end].float().unsqueeze(-1)
                    # H = -sum p log p => dH/dz_j = -p_j * (z_j - lse + H)
                    log_p = z - lse
                    ent_c = -(p_c * log_p).sum(dim=-1, keepdim=True)
                    d_z.add_(-p_c * (log_p + ent_c) * ge_c)

                d_z = torch.where(valid_mask.unsqueeze(-1), d_z, torch.zeros_like(d_z))
                if tanh_c is not None:
                    d_z.mul_(1.0 - tanh_c * tanh_c)
                    del tanh_c
                if temp_f != 1.0:
                    d_z.div_(temp_f)

                d_logits_c = d_z if d_z.dtype == compute_dtype else d_z.to(dtype=compute_dtype)
                del d_z, p_c, z

                if grad_h is not None:
                    gh_c = torch.matmul(d_logits_c, w_comp)
                    grad_h[start:end] = (
                        gh_c if gh_c.dtype == grad_h.dtype else gh_c.to(dtype=grad_h.dtype)
                    )
                    del gh_c
                if grad_w is not None:
                    if grad_w.dtype == compute_dtype:
                        grad_w.addmm_(d_logits_c.t(), h_c)
                    elif grad_w.dtype == torch.float32:
                        grad_w.addmm_(d_logits_c.float().t(), h_c.float())
                    else:
                        grad_w.addmm_(
                            d_logits_c.to(dtype=grad_w.dtype).t(),
                            h_c.to(dtype=grad_w.dtype),
                        )
                if grad_b is not None:
                    grad_b.add_(d_logits_c.sum(dim=0, dtype=torch.float32).to(dtype=grad_b.dtype))
                del d_logits_c

        return grad_h, grad_w, grad_b, None, None, None, None, None, None


def _chunked_logps_module_fallback(
    hidden_2d: torch.Tensor,
    lm_head: nn.Module,
    targets_1d: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None,
    chunk_size: int,
    temperature: float,
    compute_entropy: bool,
    ignore_index: int,
    logit_softcapping: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked module-call fallback for wrapped/quantized `lm_head` lacking raw `.weight` (`RT021-07`)."""
    n_tokens = hidden_2d.shape[0]
    head_dtype = None
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point():
            head_dtype = p.dtype
            break
    temp_f = float(temperature)
    softcap_f = float(logit_softcapping) if logit_softcapping is not None else None
    mod_has_bias = getattr(lm_head, "bias", None) is not None
    logps_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        t_c = targets_1d[start:end]
        valid_mask = t_c != ignore_index
        safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
        h_c = hidden_2d[start:end]
        if head_dtype is not None and h_c.dtype != head_dtype:
            h_c = h_c.to(dtype=head_dtype)
        h_c = torch.where(valid_mask.unsqueeze(-1), h_c, torch.zeros_like(h_c))
        z = lm_head(h_c).float()
        if lm_head_bias is not None and not mod_has_bias:
            z = z + lm_head_bias.float()
        if temp_f != 1.0:
            z = z / temp_f
        if softcap_f is not None:
            z = softcap_f * torch.tanh(z / softcap_f)
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        log_p = z - lse
        lp_c = log_p.gather(1, safe_t.unsqueeze(1)).squeeze(1)
        logps_chunks.append(torch.where(valid_mask, lp_c, torch.zeros_like(lp_c)))
        if compute_entropy:
            p_c = torch.exp(log_p)
            ent_c = -(p_c * log_p).sum(dim=-1)
            ent_chunks.append(torch.where(valid_mask, ent_c, torch.zeros_like(ent_c)))
    logps_1d = torch.cat(logps_chunks, dim=0) if logps_chunks else hidden_2d[:, 0].float() * 0.0
    ent_1d = (
        (torch.cat(ent_chunks, dim=0) if ent_chunks else hidden_2d[:, 0].float() * 0.0)
        if compute_entropy
        else None
    )
    return logps_1d, ent_1d
