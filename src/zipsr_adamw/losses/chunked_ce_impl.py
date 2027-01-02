# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-`.item()`, zero-graph-break exact chunked linear cross-entropy."""
from __future__ import annotations
import contextlib
import math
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
    """Lazily call FSDP2 `unshard()`/`reshard()` around forward chunk execution only."""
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
        if isinstance(logit_scale_multiply, bool):
            raise ValueError(f"logit_scale_multiply must be a finite positive float, got {logit_scale_multiply!r}")
        mul = float(logit_scale_multiply)
        if not math.isfinite(mul) or mul <= 0.0:
            raise ValueError(f"logit_scale_multiply must be finite and > 0.0, got {logit_scale_multiply!r}")
        eff *= mul
    if logit_scale_divide is not None:
        if isinstance(logit_scale_divide, bool):
            raise ValueError(f"logit_scale_divide must be a finite positive float, got {logit_scale_divide!r}")
        div = float(logit_scale_divide)
        if not math.isfinite(div) or div <= 0.0:
            raise ValueError(f"logit_scale_divide must be finite and > 0.0, got {logit_scale_divide!r}")
        eff /= div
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
def _cast_opt(t: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    return None if t is None else (t if t.dtype == dtype else t.to(dtype=dtype))
def _accum_chunk_grads(
    d_logits_c: torch.Tensor, h_c: torch.Tensor, w_comp: torch.Tensor,
    start: int, end: int, grad_h: torch.Tensor | None, grad_w: torch.Tensor | None, grad_b: torch.Tensor | None,
) -> None:
    if grad_h is not None:
        gh_c = torch.matmul(d_logits_c, w_comp)
        grad_h[start:end] = gh_c if gh_c.dtype == grad_h.dtype else gh_c.to(dtype=grad_h.dtype)
    if grad_w is not None:
        if grad_w.dtype == d_logits_c.dtype:
            grad_w.addmm_(d_logits_c.t(), h_c)
        elif grad_w.dtype == torch.float32:
            grad_w.addmm_(d_logits_c.float().t(), h_c.float())
        else:
            grad_w.addmm_(d_logits_c.to(dtype=grad_w.dtype).t(), h_c.to(dtype=grad_w.dtype))
    if grad_b is not None:
        grad_b.add_(d_logits_c.sum(dim=0, dtype=torch.float32).to(dtype=grad_b.dtype))
def _ce_reduce_out(
    loss_sum: torch.Tensor, valid_count: torch.Tensor, n_items: torch.Tensor | None,
    reduction: str, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce chunk sums; all-`ignore_index` batches deterministically return `0.0`."""
    z = torch.zeros((), dtype=torch.float32, device=device)
    if reduction == "sum":
        if n_items is not None:
            raise ValueError("n_items cannot be combined with reduction='sum'.")
        return torch.ones((), dtype=torch.float32, device=device), torch.where(valid_count > 0.0, loss_sum, z)
    denom = torch.clamp(n_items.to(device=device, dtype=torch.float32).reshape(()), min=1.0) if n_items is not None else torch.clamp(valid_count, min=1.0)
    return denom, torch.where(valid_count > 0.0, loss_sum / denom, z)
def _ce_chunk_dlogits(
    logits_c: torch.Tensor,
    t_c: torch.Tensor,
    valid_mask: torch.Tensor,
    cfg: tuple[float, float | None, float, float, float, torch.Tensor, torch.dtype],
) -> torch.Tensor:
    if cfg[2] != 1.0:
        logits_c.mul_(cfg[2])
    sc = cfg[1]
    tanh_c = torch.tanh(logits_c / float(sc)) if (sc is not None and sc > 0.0) else None
    if tanh_c is not None and sc is not None:
        logits_c = float(sc) * tanh_c
    lse_c = torch.logsumexp(logits_c, dim=-1, keepdim=True)
    probs_c = torch.exp(logits_c - lse_c)
    if cfg[3] > 0.0:
        probs_c.mul_(1.0 + (2.0 * cfg[3]) * lse_c)
    if cfg[0] > 0.0:
        probs_c.sub_(cfg[0] / cfg[4])
    safe_t = torch.where(valid_mask, t_c, torch.zeros_like(t_c))
    probs_c.scatter_add_(1, safe_t.unsqueeze(1), -(1.0 - cfg[0]) * valid_mask.unsqueeze(-1).to(dtype=probs_c.dtype))
    probs_c = torch.where(valid_mask.unsqueeze(-1), probs_c, torch.zeros_like(probs_c))
    if tanh_c is not None:
        probs_c.mul_(1.0 - tanh_c * tanh_c)
    if cfg[2] != 1.0:
        probs_c.mul_(cfg[2])
    probs_c.mul_(cfg[5])
    return probs_c if probs_c.dtype == cfg[6] else probs_c.to(dtype=cfg[6])
def _run_ce_fwd_loop(
    hidden: torch.Tensor, targets: torch.Tensor, w_comp: torch.Tensor, b_comp: torch.Tensor | None,
    chunk_size: int, ignore_index: int, compute_dtype: torch.dtype,
    label_smoothing: float, logit_softcapping: float | None, eff_scale: float, z_loss: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    valid_count = torch.zeros((), dtype=torch.float32, device=hidden.device)
    with torch.no_grad():
        for start in range(0, hidden.shape[0], chunk_size):
            t_c = targets[start : min(start + chunk_size, hidden.shape[0])]
            hs = hidden[start : min(start + chunk_size, hidden.shape[0])]
            hs = hs if hs.dtype == compute_dtype else hs.to(dtype=compute_dtype)
            c_l, c_n = _chunk_loss_and_terms_branchless(
                F.linear(torch.where((t_c != ignore_index).unsqueeze(-1), hs, torch.zeros_like(hs)), w_comp, b_comp).float(),
                t_c, ignore_index=ignore_index, label_smoothing=label_smoothing,
                logit_softcapping=logit_softcapping, eff_scale=eff_scale, z_loss=z_loss,
            )
            loss_sum, valid_count = loss_sum + c_l, valid_count + c_n
    return loss_sum, valid_count
class _ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Exact zero-`.item()`, zero-graph-break chunked linear CE with in-place `addmm_` backward."""
    @staticmethod
    def forward(
        ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
        targets: torch.Tensor, chunk_size: int, ignore_index: int, label_smoothing: float,
        logit_softcapping: float | None, eff_scale: float, z_loss: float,
        n_items: torch.Tensor | None, reduction: str,
    ) -> torch.Tensor:
        compute_dtype = _resolve_compute_dtype(hidden, weight)
        loss_sum, valid_count = _run_ce_fwd_loop(
            hidden, targets, weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype),
            _cast_opt(bias, compute_dtype), chunk_size, ignore_index, compute_dtype,
            label_smoothing, logit_softcapping, eff_scale, z_loss,
        )
        denom, out = _ce_reduce_out(loss_sum, valid_count, n_items, reduction, hidden.device)
        ctx.save_for_backward(*((hidden, weight, bias, targets, valid_count, denom) if bias is not None else (hidden, weight, targets, valid_count, denom)))
        ctx.has_bias, ctx.compute_dtype, ctx.chunk_size = bias is not None, compute_dtype, chunk_size
        ctx.ignore_index, ctx.label_smoothing, ctx.logit_softcapping = ignore_index, float(label_smoothing), logit_softcapping
        ctx.eff_scale, ctx.z_loss = float(eff_scale), float(z_loss)
        return out
    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        hidden, weight, targets, valid_count, denom = (saved[0], saved[1], saved[3], saved[4], saved[5]) if ctx.has_bias else saved
        bias = saved[2] if ctx.has_bias else None
        grads = (
            torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None,
            torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
            torch.zeros_like(bias) if (bias is not None and ctx.needs_input_grad[2]) else None,
        )
        scale = torch.where(valid_count > 0.0, grad_output.to(dtype=torch.float32) / denom, torch.zeros((), dtype=torch.float32, device=hidden.device))
        _run_ce_bwd_loop(
            hidden, targets, weight if weight.dtype == ctx.compute_dtype else weight.to(dtype=ctx.compute_dtype),
            _cast_opt(bias, ctx.compute_dtype), ctx.chunk_size, ctx.ignore_index, ctx.compute_dtype,
            (ctx.label_smoothing, ctx.logit_softcapping, ctx.eff_scale, ctx.z_loss, float(weight.shape[0]), scale, ctx.compute_dtype),
            grads,
        )
        return grads[0], grads[1], grads[2], None, None, None, None, None, None, None, None, None
def _run_ce_bwd_loop(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    w_comp: torch.Tensor,
    b_comp: torch.Tensor | None,
    chunk_size: int,
    ignore_index: int,
    compute_dtype: torch.dtype,
    cfg: tuple[Any, ...],
    grads: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
) -> None:
    with torch.no_grad():
        for start in range(0, hidden.shape[0], chunk_size):
            end = min(start + chunk_size, hidden.shape[0])
            t_c = targets[start:end]
            vm = t_c != ignore_index
            hs = hidden[start:end] if hidden.dtype == compute_dtype else hidden[start:end].to(dtype=compute_dtype)
            h_c = torch.where(vm.unsqueeze(-1), hs, torch.zeros_like(hs))
            d_l = _ce_chunk_dlogits(F.linear(h_c, w_comp, b_comp).float(), t_c, vm, cfg)
            _accum_chunk_grads(d_l, h_c, w_comp, start, end, grads[0], grads[1], grads[2])
def _first_fp_param_dtype(module: nn.Module) -> torch.dtype | None:
    return next((p.dtype for p in module.parameters(recurse=True) if p.is_floating_point()), None)
def _module_loss_anchor(hidden_2d: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
    anchor = hidden_2d.sum().float() * 0.0
    for p in lm_head.parameters(recurse=True):
        if p.is_floating_point() and p.requires_grad:
            anchor = anchor + p.sum().float() * 0.0
    return anchor
def _chunked_module_fallback(
    hidden_2d: torch.Tensor, lm_head: nn.Module, targets_1d: torch.Tensor, *,
    chunk_size: int, ignore_index: int, label_smoothing: float, logit_softcapping: float | None,
    eff_scale: float, z_loss: float, n_items: torch.Tensor | None, reduction: str,
) -> torch.Tensor:
    """Branchless chunked forward/backward fallback for wrapped/quantized `lm_head` modules."""
    head_dt = _first_fp_param_dtype(lm_head)
    tot_l = torch.zeros((), dtype=torch.float32, device=hidden_2d.device)
    tot_n = torch.zeros((), dtype=torch.float32, device=hidden_2d.device)
    for start in range(0, hidden_2d.shape[0], chunk_size):
        t_c = targets_1d[start : min(start + chunk_size, hidden_2d.shape[0])]
        hs = hidden_2d[start : min(start + chunk_size, hidden_2d.shape[0])]
        hs = hs if (head_dt is None or hidden_2d.dtype == head_dt) else hs.to(dtype=head_dt)
        c_l, c_n = _chunk_loss_and_terms_branchless(
            lm_head(torch.where((t_c != ignore_index).unsqueeze(-1), hs, torch.zeros_like(hs))).float(),
            t_c, ignore_index=ignore_index, label_smoothing=label_smoothing,
            logit_softcapping=logit_softcapping, eff_scale=eff_scale, z_loss=z_loss,
        )
        tot_l, tot_n = tot_l + c_l, tot_n + c_n
    tot_l = tot_l + _module_loss_anchor(hidden_2d, lm_head)
    if reduction == "sum":
        if n_items is not None:
            raise ValueError("n_items cannot be combined with reduction='sum'.")
        return tot_l
    denom = n_items.to(device=hidden_2d.device, dtype=torch.float32).reshape(()) if n_items is not None else tot_n
    return tot_l / torch.clamp(denom, min=1.0)
def _resolve_compute_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    dev_type = hidden.device.type
    if dev_type in ("cuda", "xpu", "cpu", "mps") and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return hidden.dtype if hidden.dtype == weight.dtype else torch.float32
def _logps_chunk_fwd(
    h_c: torch.Tensor, t_c: torch.Tensor, w_comp: torch.Tensor, b_comp: torch.Tensor | None,
    ignore_index: int, temp_f: float, softcap_f: float | None, compute_entropy: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    vm = t_c != ignore_index
    safe_t = torch.where(vm, t_c, torch.zeros_like(t_c))
    z = F.linear(torch.where(vm.unsqueeze(-1), h_c, torch.zeros_like(h_c)), w_comp, b_comp).float()
    if softcap_f is not None:
        z = softcap_f * torch.tanh(z / softcap_f)
    if temp_f != 1.0:
        z = z / temp_f
    lse = torch.logsumexp(z, dim=-1)
    logp = torch.where(vm, z.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1) - lse, torch.zeros_like(lse))
    if not compute_entropy:
        return logp, None
    log_p = z - lse.unsqueeze(-1)
    ent = -(torch.exp(log_p) * log_p).sum(dim=-1)
    return logp, torch.where(vm, ent, torch.zeros_like(ent))
def _logps_chunk_dlogits(
    z: torch.Tensor, safe_t: torch.Tensor, vm: torch.Tensor,
    gl_c: torch.Tensor | None, ge_c: torch.Tensor | None,
    temp_f: float, softcap_f: float | None, compute_dtype: torch.dtype,
) -> torch.Tensor:
    tanh_c: torch.Tensor | None = None
    if softcap_f is not None:
        tanh_c = torch.tanh(z / softcap_f)
        z = softcap_f * tanh_c
    if temp_f != 1.0:
        z = z / temp_f
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    p_c = torch.exp(z - lse)
    d_z = torch.zeros_like(p_c)
    if gl_c is not None:
        d_lp = -p_c * gl_c
        d_lp.scatter_add_(1, safe_t.unsqueeze(1), gl_c)
        d_z.add_(d_lp)
    if ge_c is not None:
        log_p = z - lse
        d_z.add_(-p_c * (log_p - (p_c * log_p).sum(dim=-1, keepdim=True)) * ge_c)
    d_z = torch.where(vm.unsqueeze(-1), d_z, torch.zeros_like(d_z))
    if temp_f != 1.0:
        d_z.div_(temp_f)
    if tanh_c is not None:
        d_z.mul_(1.0 - tanh_c * tanh_c)
    return d_z if d_z.dtype == compute_dtype else d_z.to(dtype=compute_dtype)
def _run_logps_fwd_loop(
    hidden: torch.Tensor, targets: torch.Tensor, w_comp: torch.Tensor, b_comp: torch.Tensor | None,
    chunk_size: int, ignore_index: int, temp_f: float, sc_f: float | None,
    compute_entropy: bool, compute_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tok = hidden.shape[0]
    logps_out = torch.empty(n_tok, dtype=torch.float32, device=hidden.device)
    ent_out = torch.empty(n_tok if compute_entropy else 0, dtype=torch.float32, device=hidden.device)
    with torch.no_grad():
        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            hs = hidden[start:end] if hidden.dtype == compute_dt else hidden[start:end].to(dtype=compute_dt)
            lp, ent = _logps_chunk_fwd(hs, targets[start:end], w_comp, b_comp, ignore_index, temp_f, sc_f, compute_entropy)
            logps_out[start:end] = lp
            if compute_entropy and ent is not None:
                ent_out[start:end] = ent
    return logps_out, ent_out
def _logps_bwd_chunk(ctx: Any, hidden: torch.Tensor, w_comp: torch.Tensor, b_comp: torch.Tensor | None, targets: torch.Tensor, grad_logps: torch.Tensor | None, grad_ent: torch.Tensor | None, grads: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None], start: int) -> None:
    end = min(start + ctx.chunk_size, hidden.shape[0])
    t_c = targets[start:end]
    vm = t_c != ctx.ignore_index
    h_c = torch.where(vm.unsqueeze(-1), hidden[start:end] if hidden.dtype == ctx.compute_dtype else hidden[start:end].to(dtype=ctx.compute_dtype), torch.zeros_like(hidden[start:end].to(dtype=ctx.compute_dtype)))
    gl_c = grad_logps[start:end].float().unsqueeze(-1) if grad_logps is not None else None
    ge_c = grad_ent[start:end].float().unsqueeze(-1) if (ctx.compute_entropy and grad_ent is not None) else None
    _accum_chunk_grads(_logps_chunk_dlogits(F.linear(h_c, w_comp, b_comp).float(), torch.where(vm, t_c, torch.zeros_like(t_c)), vm, gl_c, ge_c, ctx.temperature, ctx.logit_softcapping, ctx.compute_dtype), h_c, w_comp, start, end, grads[0], grads[1], grads[2])
def _run_logps_bwd_loop(
    ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, targets: torch.Tensor,
    grad_logps: torch.Tensor | None, grad_ent: torch.Tensor | None,
    grads: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
) -> None:
    w_comp = weight if weight.dtype == ctx.compute_dtype else weight.to(dtype=ctx.compute_dtype)
    b_comp = _cast_opt(bias, ctx.compute_dtype)
    with torch.no_grad():
        for start in range(0, hidden.shape[0], ctx.chunk_size):
            _logps_bwd_chunk(ctx, hidden, w_comp, b_comp, targets, grad_logps, grad_ent, grads, start)
class _ChunkedLogpsEntropyFn(torch.autograd.Function):
    """Exact zero-`.item()` chunked per-token log-probs and optional Shannon entropy."""
    @staticmethod
    def forward(
        ctx: Any, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
        targets: torch.Tensor, chunk_size: int, temperature: float,
        compute_entropy: bool, ignore_index: int, logit_softcapping: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        compute_dt = _resolve_compute_dtype(hidden, weight)
        temp_f = float(temperature)
        sc_f = float(logit_softcapping) if (logit_softcapping is not None and float(logit_softcapping) > 0.0) else None
        logps_out, ent_out = _run_logps_fwd_loop(
            hidden, targets, weight if weight.dtype == compute_dt else weight.to(dtype=compute_dt),
            _cast_opt(bias, compute_dt), int(chunk_size), int(ignore_index), temp_f, sc_f, bool(compute_entropy), compute_dt,
        )
        ctx.save_for_backward(*((hidden, weight, bias, targets) if bias is not None else (hidden, weight, targets)))
        ctx.has_bias, ctx.compute_dtype, ctx.chunk_size = bias is not None, compute_dt, int(chunk_size)
        ctx.temperature, ctx.compute_entropy, ctx.ignore_index, ctx.logit_softcapping = temp_f, bool(compute_entropy), int(ignore_index), sc_f
        return logps_out, ent_out
    @staticmethod
    def backward(ctx: Any, grad_logps: torch.Tensor | None, grad_ent: torch.Tensor | None) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        hidden, weight, targets = (saved[0], saved[1], saved[3]) if ctx.has_bias else saved
        bias = saved[2] if ctx.has_bias else None
        grads = (
            torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None,
            torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
            torch.zeros_like(bias) if (bias is not None and ctx.needs_input_grad[2]) else None,
        )
        if grad_logps is not None or grad_ent is not None:
            _run_logps_bwd_loop(ctx, hidden, weight, bias, targets, grad_logps, grad_ent, grads)
        return grads[0], grads[1], grads[2], None, None, None, None, None, None
def _logps_mod_chunk(lm_head: nn.Module, h_c: torch.Tensor, t_c: torch.Tensor, bias: torch.Tensor | None, ignore_index: int, sc_f: float | None, temp_f: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vm = t_c != ignore_index
    z = lm_head(torch.where(vm.unsqueeze(-1), h_c, torch.zeros_like(h_c))).float()
    if bias is not None:
        z = z + bias.float()
    if sc_f is not None:
        z = sc_f * torch.tanh(z / sc_f)
    if temp_f != 1.0:
        z = z / temp_f
    log_p = z - torch.logsumexp(z, dim=-1, keepdim=True)
    return vm, log_p, log_p.gather(1, torch.where(vm, t_c, torch.zeros_like(t_c)).unsqueeze(1)).squeeze(1)
def _chunked_logps_module_fallback(
    hidden_2d: torch.Tensor, lm_head: nn.Module, targets_1d: torch.Tensor, *,
    lm_head_bias: torch.Tensor | None, chunk_size: int, temperature: float,
    compute_entropy: bool, ignore_index: int, logit_softcapping: float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked module-call fallback for wrapped/quantized `lm_head` lacking raw `.weight` (`RT021-07`)."""
    head_dt = _first_fp_param_dtype(lm_head)
    ext_bias = None if getattr(lm_head, "bias", None) is not None else lm_head_bias
    sc_f = float(logit_softcapping) if logit_softcapping is not None else None
    lp_chunks, ent_chunks = [], []
    for start in range(0, hidden_2d.shape[0], chunk_size):
        hs = hidden_2d[start : min(start + chunk_size, hidden_2d.shape[0])]
        res = _logps_mod_chunk(lm_head, hs if (head_dt is None or hs.dtype == head_dt) else hs.to(dtype=head_dt), targets_1d[start : min(start + chunk_size, hidden_2d.shape[0])], ext_bias, ignore_index, sc_f, float(temperature))
        lp_chunks.append(torch.where(res[0], res[2], torch.zeros_like(res[2])))
        if compute_entropy:
            ent_chunks.append(torch.where(res[0], -(torch.exp(res[1]) * res[1]).sum(dim=-1), torch.zeros_like(res[2])))
    z_fb = hidden_2d[:, 0].float() * 0.0
    return (torch.cat(lp_chunks, dim=0) if lp_chunks else z_fb, (torch.cat(ent_chunks, dim=0) if ent_chunks else z_fb) if compute_entropy else None)
