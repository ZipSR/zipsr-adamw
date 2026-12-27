# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-`.item()`, zero-graph-break exact chunked linear cross-entropy public API."""
from __future__ import annotations
import contextlib
import math
import weakref
from collections.abc import Iterator
from typing import Any
import torch
import torch.nn as nn
from .chunked_ce_impl import (
    _attach_fsdp2_zero_anchor,
    _bind_standalone_fsdp2_release,
    _chunked_logps_module_fallback,
    _chunked_module_fallback,
    _ChunkedLinearCrossEntropyFn,
    _ChunkedLogpsEntropyFn,
    _compiler_disable,
    _compute_logit_scale,
    _fsdp2_discover_modules,
    _fsdp2_reshard_submodules,
    _fsdp2_unshard_submodules,
    _get_fsdp2_reshard_after_forward,
    _is_fast_linear,
    _is_plain_linear,  # noqa: F401
    _resolve_chunk_size,
    _restore_fsdp2_reshard_after_forward,
)
def _prepare_ce_inputs(hidden: torch.Tensor, labels: torch.Tensor, reduction: str, label_smoothing: float, eff_z: float, softcap: float | None, shift_labels: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction: {reduction!r} (expected 'mean' or 'sum')")
    if not (0.0 <= float(label_smoothing) < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if eff_z < 0.0:
        raise ValueError(f"z_loss must be >= 0, got {eff_z}")
    if softcap is not None and not (math.isfinite(float(softcap)) and float(softcap) > 0.0):
        raise ValueError(f"logit_softcapping must be finite and > 0.0 when set, got {softcap}")
    if shift_labels:
        if hidden.ndim < 2 or labels.ndim < 1:
            raise ValueError("shift_labels=True requires sequence dimension on hidden and labels")
        hidden, labels = hidden[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
    h_2d, t_1d = hidden.reshape(-1, hidden.shape[-1]), labels.reshape(-1).to(dtype=torch.long)
    if h_2d.shape[0] != t_1d.shape[0]:
        raise ValueError(f"Token count mismatch after flattening: hidden={h_2d.shape[0]} vs labels={t_1d.shape[0]}")
    return h_2d, t_1d
def _infer_vocab_size(lm_head: nn.Module | torch.Tensor) -> int:
    if isinstance(lm_head, torch.Tensor):
        return int(lm_head.shape[0])
    v = int(getattr(lm_head, "out_features", 0) or 0)
    if v <= 0 and isinstance((w_attr := getattr(lm_head, "weight", None)), torch.Tensor):
        v = int(w_attr.shape[0])
    return v if v > 0 else 32000
def _run_module_chunked_ce(h_2d: torch.Tensor, lm_head: nn.Module, bias: torch.Tensor | None, t_1d: torch.Tensor, eff_chunk: int, ignore_index: int, ls: float, eff_sc: float | None, eff_scale: float | None, eff_z: float, n_items_t: torch.Tensor | None, reduction: str, fsdp2_unshard: bool, pre_anchor: torch.Tensor | None, skip_anchor: bool) -> torch.Tensor:
    unsharded = _fsdp2_unshard_submodules(lm_head) if fsdp2_unshard else []
    try:
        if _is_fast_linear(lm_head):
            assert isinstance(lm_head, nn.Linear)
            h_in = h_2d if skip_anchor else _attach_fsdp2_zero_anchor(h_2d, lm_head, precomputed_anchor=pre_anchor)
            out = _ChunkedLinearCrossEntropyFn.apply(h_in, lm_head.weight, lm_head.bias if lm_head.bias is not None else bias, t_1d, eff_chunk, ignore_index, ls, eff_sc, eff_scale, eff_z, n_items_t, reduction)
        else:
            out = _chunked_module_fallback(h_2d, lm_head, t_1d, chunk_size=eff_chunk, ignore_index=ignore_index, label_smoothing=ls, logit_softcapping=eff_sc, eff_scale=1.0 if eff_scale is None else float(eff_scale), z_loss=eff_z, n_items=n_items_t, reduction=reduction)
    except BaseException:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)
        raise
    if unsharded:
        _bind_standalone_fsdp2_release(lm_head, unsharded, (out,)) if (torch.is_grad_enabled() and out.requires_grad) else _fsdp2_reshard_submodules(unsharded)
    return out
def _slice_logps_inputs(hidden: torch.Tensor, target_ids: torch.Tensor, logits_to_keep: int | None, shift_inputs: bool) -> tuple[torch.Tensor, torch.Tensor] | None:
    _, h_len, _ = hidden.shape
    t_len = target_ids.shape[1]
    if logits_to_keep is not None:
        k = int(logits_to_keep)
        if k < 0:
            raise ValueError(f"logits_to_keep must be >= 0, got {k}")
        if k == 0:
            return None
        if shift_inputs and h_len < k + 1:
            raise ValueError(f"Causal shift requires hidden_states seq len >= logits_to_keep + 1 (got hidden={h_len}, logits_to_keep={k}). Pass shift_inputs=False only if hidden_states and target_ids are already pre-shifted.")
        if not shift_inputs and h_len < k:
            raise ValueError(f"hidden_states seq len {h_len} too short for logits_to_keep={k}")
        if t_len < k:
            raise ValueError(f"target_ids seq len {t_len} too short for logits_to_keep={k}")
        return (hidden[:, -k - 1 : -1, :] if shift_inputs else hidden[:, -k:, :]), target_ids[:, -k:]
    if h_len == t_len:
        return None if h_len < 2 else (hidden[:, :-1, :], target_ids[:, 1:])
    if h_len >= t_len + 1:
        return hidden[:, -t_len - 1 : -1, :], target_ids
    raise ValueError(f"Incompatible sequence lengths: hidden={h_len}, target_ids={t_len}")
def _eval_logps_target(h_2d: torch.Tensor, lm_head_weight: nn.Module | torch.Tensor, lm_head_bias: torch.Tensor | None, y_1d: torch.Tensor, eff_chunk: int, temp: float, comp_ent: bool, ign: int, sc: float | None, pre_anchor: torch.Tensor | None, skip_anchor: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(lm_head_weight, nn.Module):
        inner = lm_head_weight.lm_head if isinstance(lm_head_weight, ZipSRFSDP2LMHead) else lm_head_weight
        raw_w = getattr(inner, "weight", None)
        if not isinstance(raw_w, torch.Tensor):
            return _chunked_logps_module_fallback(h_2d, lm_head_weight, y_1d, lm_head_bias=lm_head_bias, chunk_size=eff_chunk, temperature=temp, compute_entropy=comp_ent, ignore_index=ign, logit_softcapping=sc)
        h_in = h_2d if skip_anchor else _attach_fsdp2_zero_anchor(h_2d, inner, precomputed_anchor=pre_anchor)
        mod_b = getattr(inner, "bias", None)
        return _ChunkedLogpsEntropyFn.apply(h_in, raw_w, mod_b if mod_b is not None else lm_head_bias, y_1d, eff_chunk, temp, comp_ent, ign, sc)
    return _ChunkedLogpsEntropyFn.apply(h_2d, lm_head_weight, lm_head_bias, y_1d, eff_chunk, temp, comp_ent, ign, sc)
def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head: nn.Module | torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: bool = False,
    n_items: torch.Tensor | float | int | None = None,
    label_smoothing: float = 0.0,
    logit_softcapping: float | None = None,
    logit_scale_multiply: float | None = None,
    logit_scale_divide: float | None = None,
    z_loss: float = 0.0,
    z_loss_weight: float | None = None,
    chunk_size: int | None = None,
    chunk_tokens: int | None = None,
    target_mb: float = 32.0,
    reduction: str = "mean",
    fsdp2_unshard: bool = False,
    _precomputed_zero_anchor: torch.Tensor | None = None,
    _skip_zero_anchor: bool = False,
) -> torch.Tensor:
    """Compute cross-entropy over `(hidden, lm_head, labels)` without full `[N, V]` logits."""
    eff_z = float(z_loss if z_loss_weight is None else z_loss_weight)
    h_2d, t_1d = _prepare_ce_inputs(hidden, labels, reduction, label_smoothing, eff_z, logit_softcapping, shift_labels)
    if h_2d.shape[0] == 0:
        return h_2d.sum().float() * 0.0
    eff_chunk = _resolve_chunk_size(h_2d.shape[0], _infer_vocab_size(lm_head), chunk_size=(chunk_tokens if chunk_tokens is not None else chunk_size), target_mb=target_mb)
    eff_scale, eff_sc = _compute_logit_scale(logit_scale_multiply, logit_scale_divide), (None if logit_softcapping is None else float(logit_softcapping))
    n_items_t = None if n_items is None else (n_items.to(device=h_2d.device, dtype=torch.float32).reshape(()) if isinstance(n_items, torch.Tensor) else torch.tensor(float(n_items), dtype=torch.float32, device=h_2d.device))
    if isinstance(lm_head, torch.Tensor):
        return _ChunkedLinearCrossEntropyFn.apply(h_2d, lm_head, bias, t_1d, eff_chunk, int(ignore_index), float(label_smoothing), eff_sc, eff_scale, eff_z, n_items_t, reduction)
    return _run_module_chunked_ce(h_2d, lm_head, bias, t_1d, eff_chunk, int(ignore_index), float(label_smoothing), eff_sc, eff_scale, eff_z, n_items_t, reduction, fsdp2_unshard, _precomputed_zero_anchor, _skip_zero_anchor)
def chunked_per_token_logps_and_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: nn.Module | torch.Tensor,
    target_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    logits_to_keep: int | None = None,
    shift_inputs: bool = True,
    temperature: float = 1.0,
    compute_entropy: bool = False,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    logit_softcapping: float | None = None,
    fsdp2_unshard: bool = False,
    _precomputed_zero_anchor: torch.Tensor | None = None,
    _skip_zero_anchor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact per-token log-probabilities and optional Shannon entropy in `[chunk_..."""
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0) or int(chunk_size) < 1:
        raise ValueError(f"Invalid temperature={temperature} or chunk_size={chunk_size}")
    if logit_softcapping is not None and not (math.isfinite(float(logit_softcapping)) and float(logit_softcapping) > 0.0):
        raise ValueError(f"logit_softcapping must be finite and > 0.0 when set, got {logit_softcapping}")
    if hidden_states.ndim != 3 or target_ids.ndim != 2 or hidden_states.shape[0] != target_ids.shape[0]:
        raise ValueError(f"Expected hidden_states [B, T, H] and target_ids [B, T_tgt], got {tuple(hidden_states.shape)} and {tuple(target_ids.shape)}")
    sliced = _slice_logps_inputs(hidden_states, target_ids, logits_to_keep, shift_inputs)
    if sliced is None:
        empty = hidden_states[:, :0, 0].float() * 0.0
        return empty, (empty.clone() if compute_entropy else None)
    if not isinstance(lm_head_weight, nn.Module) and fsdp2_unshard:
        raise ValueError("fsdp2_unshard=True requires passing the FSDP2-wrapped lm_head nn.Module, not a raw Tensor.")
    h_2d = sliced[0].contiguous().reshape(-1, hidden_states.shape[2])
    y_1d = sliced[1].contiguous().reshape(-1).to(dtype=torch.long)
    eff_chunk = max(1, min(int(chunk_size), max(1, h_2d.shape[0])))
    unsharded = _fsdp2_unshard_submodules(lm_head_weight) if (fsdp2_unshard and isinstance(lm_head_weight, nn.Module)) else []
    try:
        lp_1d, ent_1d = _eval_logps_target(h_2d, lm_head_weight, lm_head_bias, y_1d, eff_chunk, float(temperature), bool(compute_entropy), int(ignore_index), None if logit_softcapping is None else float(logit_softcapping), _precomputed_zero_anchor, _skip_zero_anchor)
    except BaseException:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)
        raise
    logps_2d = lp_1d.reshape(hidden_states.shape[0], sliced[1].shape[1])
    ent_2d = ent_1d.reshape(hidden_states.shape[0], sliced[1].shape[1]) if (compute_entropy and ent_1d is not None) else None
    if unsharded and isinstance(lm_head_weight, nn.Module):
        out_t = (logps_2d, ent_2d) if ent_2d is not None else (logps_2d,)
        _bind_standalone_fsdp2_release(lm_head_weight, unsharded, out_t) if (torch.is_grad_enabled() and any(t.requires_grad for t in out_t)) else _fsdp2_reshard_submodules(unsharded)
    return logps_2d, ent_2d
class ZipSRFSDP2LMHead(nn.Module):
    """Lightweight wrapper around plain or FSDP2-wrapped `lm_head` for chunked loss/logps."""
    def __init__(
        self,
        lm_head: nn.Module,
        *,
        default_chunk_size: int | None = None,
        default_target_mb: float = 32.0,
        auto_manage_reshard: bool = True,
    ) -> None:
        super().__init__()
        self.lm_head = lm_head
        self.default_chunk_size = default_chunk_size
        self.default_target_mb = float(default_target_mb)
        self.auto_manage_reshard = bool(auto_manage_reshard)
        self._in_context: int = 0
        self._active_owners: int = 0
        self._held_entries: list[tuple[Any, Any]] = []
        self._has_fsdp2_submodules: bool = bool(_fsdp2_discover_modules(lm_head))
        self._ctx_zero_anchor: torch.Tensor | None = None
        self._ctx_zero_anchor_dev: torch.device | None = None
        self._ctx_anchor_gen: int = 0
        self._ctx_saw_backward: bool = False
        self._ctx_pending_done: list[Any] = []
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)
    @_compiler_disable
    def _reduce_one_deferred_grad(self, p: Any, g: torch.Tensor, dist: Any, dt_cls: Any) -> None:
        if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
            p.grad = g if p.grad is None else (p.grad + g)
            return
        pls, mesh = p.placements, p.device_mesh
        shard_dims = [(i, int(pl.dim)) for i, pl in enumerate(pls) if type(pl).__name__ == "Shard"]
        if len(shard_dims) != 1 or shard_dims[0][1] != 0 or g.shape != p.shape:
            return
        g_work = g.clone()
        for m_dim in range(int(getattr(mesh, "ndim", 1))):
            if int(mesh.size(m_dim)) > 1:
                dist.all_reduce(g_work, op=dist.ReduceOp.AVG, group=mesh.get_group(m_dim))
        local_g = torch.tensor_split(g_work, int(mesh.size(shard_dims[0][0])), dim=0)[int(mesh.get_local_rank(shard_dims[0][0]))].contiguous()
        dt_g = dt_cls.from_local(local_g, device_mesh=mesh, placements=pls, run_check=False, shape=p.shape, stride=p.stride())
        p.grad = dt_g if p.grad is None else (p.grad + dt_g)
    def _reduce_deferred_fsdp2_grads(self, saved_grads: list[tuple[Any, str, torch.Tensor]]) -> None:
        """Reduce-scatter unsharded grads captured prior to `sub.reshard()` onto sharded `DTensor`s."""
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            for sub, pname, g in saved_grads:
                if (p := dict(sub.named_parameters(recurse=False)).get(pname)) is not None:
                    p.grad = g if p.grad is None else (p.grad + g)
            return
        try:
            from torch.distributed.tensor import DTensor
        except ImportError:
            return
        for sub, pname, g in saved_grads:
            if (p := dict(sub.named_parameters(recurse=False)).get(pname)) is not None:
                self._reduce_one_deferred_grad(p, g, dist, DTensor)
    @_compiler_disable
    def _bind_ctx_output_release(self, tensors: tuple[torch.Tensor, ...]) -> None:
        """Hold unsharded FSDP2 weights alive until every output created in context finishes backward or GCs."""
        req_out = tuple(t for t in tensors if t.requires_grad)
        if not req_out:
            return
        self._active_owners += 1
        released = [False]
        handles: list[Any] = []
        finalizers: list[Any] = []
        self_ref = weakref.ref(self)
        def _done(*, ran_bwd: bool = False) -> None:
            if not released[0]:
                released[0] = True
                for fin in finalizers:
                    fin.detach()
                finalizers.clear()
                for hd in handles:
                    hd.remove()
                handles.clear()
                obj = self_ref()
                if obj is not None:
                    if ran_bwd:
                        obj._ctx_saw_backward = True
                    obj._release_fsdp2()
        def _on_grad(_grad: torch.Tensor) -> None:
            torch.autograd.Variable._execution_engine.queue_callback(lambda: _done(ran_bwd=True))
        self._ctx_pending_done.append(_done)
        for ot in req_out:
            handles.append(ot.register_hook(_on_grad))
            finalizers.append(weakref.finalize(ot, _done))
    @_compiler_disable
    def _acquire_fsdp2(self) -> bool:
        if not self.auto_manage_reshard:
            return False
        modules = _fsdp2_discover_modules(self.lm_head)
        if not modules:
            return False
        if self._active_owners == 0:
            held: list[tuple[Any, Any]] = []
            for sub in modules:
                prev_raf = _get_fsdp2_reshard_after_forward(sub)
                set_raf = getattr(sub, "set_reshard_after_forward", None)
                if callable(set_raf):
                    set_raf(False)
                handle = sub.unshard()
                if handle is not None and hasattr(handle, "wait"):
                    handle.wait()
                held.append((sub, prev_raf))
            self._held_entries = held
        self._active_owners += 1
        return True
    @_compiler_disable
    def _release_fsdp2(self) -> None:
        if self._active_owners > 0:
            self._active_owners -= 1
        if self._active_owners == 0 and self._held_entries:
            entries = self._held_entries
            saw_bwd = self._ctx_saw_backward
            self._held_entries = []
            self._ctx_saw_backward = False
            self._ctx_pending_done.clear()
            saved_grads = [(sub, pn, p.grad.detach()) for sub, _ in entries for pn, p in sub.named_parameters(recurse=False) if saw_bwd and isinstance(p.grad, torch.Tensor) and not (hasattr(p.grad, "device_mesh") and hasattr(p.grad, "placements"))]
            for sub, prev_raf in reversed(entries):
                reshard_fn = getattr(sub, "reshard", None)
                if callable(reshard_fn):
                    reshard_fn()
                _restore_fsdp2_reshard_after_forward(sub, prev_raf)
            if saved_grads:
                self._reduce_deferred_fsdp2_grads(saved_grads)
    @_compiler_disable
    def reshard(self) -> None:
        """Manually release any held FSDP2 unshard state and restore `reshard_after_forward`."""
        self._ctx_zero_anchor = None
        self._ctx_zero_anchor_dev = None
        self._active_owners = 1
        self._release_fsdp2()
    @_compiler_disable
    def _bind_post_backward_release(self, tensors: tuple[torch.Tensor, ...]) -> None:
        req_out = tuple(t for t in tensors if t.requires_grad)
        req_params = tuple(p for p in self.lm_head.parameters(recurse=True) if p.requires_grad)
        req_targets = req_params if req_params else req_out
        if not req_targets:
            self._release_fsdp2()
            return
        released = [False]
        handles: list[Any] = []
        finalizers: list[Any] = []
        self_ref = weakref.ref(self)
        def _done() -> None:
            if not released[0]:
                released[0] = True
                for fin in finalizers:
                    fin.detach()
                finalizers.clear()
                for hd in handles:
                    hd.remove()
                handles.clear()
                obj = self_ref()
                if obj is not None:
                    obj._release_fsdp2()
        def _on_grad(_grad: torch.Tensor) -> None:
            torch.autograd.Variable._execution_engine.queue_callback(_done)
        for t in req_targets:
            handles.append(t.register_hook(_on_grad))
        for ot in req_out:
            finalizers.append(weakref.finalize(ot, _done))
    @contextlib.contextmanager
    def unsharded_context(self) -> Iterator[None]:
        """Keep an FSDP2 `lm_head` unsharded with `reshard_after_forward=False` across fwd+bwd."""
        self._in_context += 1
        acquired = False
        pending_start = len(self._ctx_pending_done)
        try:
            acquired = self._acquire_fsdp2()
            yield
        except BaseException:
            # On abort/exception, immediately release output ownership tokens created in this context.
            aborted = self._ctx_pending_done[pending_start:]
            del self._ctx_pending_done[pending_start:]
            for done_fn in aborted:
                done_fn(ran_bwd=False)
            raise
        finally:
            self._in_context -= 1
            if self._in_context == 0:
                self._ctx_zero_anchor = None
                self._ctx_zero_anchor_dev = None
            if acquired:
                self._release_fsdp2()
    def chunked_loss(
        self,
        hidden: torch.Tensor,
        labels: torch.Tensor,
        *,
        ignore_index: int = -100,
        shift_labels: bool = False,
        n_items: torch.Tensor | float | int | None = None,
        label_smoothing: float = 0.0,
        logit_softcapping: float | None = None,
        logit_scale_multiply: float | None = None,
        logit_scale_divide: float | None = None,
        z_loss: float = 0.0,
        z_loss_weight: float | None = None,
        chunk_size: int | None = None,
        chunk_tokens: int | None = None,
        target_mb: float | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute chunked linear cross-entropy while managing FSDP2 resharding cleanly."""
        eff_chunk = self.default_chunk_size if chunk_size is None else chunk_size
        eff_mb = self.default_target_mb if target_mb is None else target_mb
        need_fsdp2 = (
            self.auto_manage_reshard
            and self._in_context == 0
            and (self._has_fsdp2_submodules or hasattr(self.lm_head, "unshard"))
        )
        in_ctx_fsdp2 = (
            self._in_context > 0 and self.auto_manage_reshard and bool(self._held_entries)
        )
        acquired = self._acquire_fsdp2() if need_fsdp2 else False
        try:
            loss = chunked_linear_cross_entropy(
                hidden,
                self.lm_head,
                labels,
                ignore_index=ignore_index,
                shift_labels=shift_labels,
                n_items=n_items,
                label_smoothing=label_smoothing,
                logit_softcapping=logit_softcapping,
                logit_scale_multiply=logit_scale_multiply,
                logit_scale_divide=logit_scale_divide,
                z_loss=z_loss,
                z_loss_weight=z_loss_weight,
                chunk_size=eff_chunk,
                chunk_tokens=chunk_tokens,
                target_mb=eff_mb,
                reduction=reduction,
                fsdp2_unshard=False,
                _skip_zero_anchor=in_ctx_fsdp2,
            )
        except BaseException:
            if acquired:
                self._release_fsdp2()
            raise
        if acquired:
            if torch.is_grad_enabled() and loss.requires_grad:
                self._bind_post_backward_release((loss,))
            else:
                self._release_fsdp2()
        elif in_ctx_fsdp2 and torch.is_grad_enabled() and loss.requires_grad:
            self._bind_ctx_output_release((loss,))
        return loss
    def chunked_logps_and_entropy(
        self,
        hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        logits_to_keep: int | None = None,
        shift_inputs: bool = True,
        temperature: float = 1.0,
        compute_entropy: bool = False,
        chunk_size: int | None = None,
        ignore_index: int = -100,
        logit_softcapping: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute chunked per-token log-probs/entropy while managing FSDP2 resharding cleanly."""
        eff_chunk = (
            self.default_chunk_size
            if (chunk_size is None and self.default_chunk_size is not None)
            else (1024 if chunk_size is None else chunk_size)
        )
        need_fsdp2 = (
            self.auto_manage_reshard
            and self._in_context == 0
            and (self._has_fsdp2_submodules or hasattr(self.lm_head, "unshard"))
        )
        in_ctx_fsdp2 = (
            self._in_context > 0 and self.auto_manage_reshard and bool(self._held_entries)
        )
        acquired = self._acquire_fsdp2() if need_fsdp2 else False
        try:
            logps, ent = chunked_per_token_logps_and_entropy(
                hidden_states,
                self.lm_head,
                target_ids,
                logits_to_keep=logits_to_keep,
                shift_inputs=shift_inputs,
                temperature=temperature,
                compute_entropy=compute_entropy,
                chunk_size=eff_chunk,
                ignore_index=ignore_index,
                logit_softcapping=logit_softcapping,
                fsdp2_unshard=False,
                _skip_zero_anchor=in_ctx_fsdp2,
            )
        except BaseException:
            if acquired:
                self._release_fsdp2()
            raise
        out_t = (logps, ent) if ent is not None else (logps,)
        if acquired:
            if torch.is_grad_enabled() and any(t.requires_grad for t in out_t):
                self._bind_post_backward_release(out_t)
            else:
                self._release_fsdp2()
        elif in_ctx_fsdp2 and torch.is_grad_enabled() and any(t.requires_grad for t in out_t):
            self._bind_ctx_output_release(out_t)
        return logps, ent
chunked_lm_head_cross_entropy = chunked_linear_cross_entropy
