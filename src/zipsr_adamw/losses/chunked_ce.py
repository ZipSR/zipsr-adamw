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
    """Compute cross-entropy over `(hidden, lm_head, labels)` without full `[N, V]` logits.

    Accepts either an `nn.Module` (plain `nn.Linear` or wrapped/quantized module) or a raw
    `torch.Tensor` weight matrix as `lm_head`, and accepts `chunk_tokens` as an alias for
    `chunk_size` for compatibility with legacy harnesses.
    """
    eff_z_loss = float(z_loss if z_loss_weight is None else z_loss_weight)
    eff_chunk_arg = chunk_tokens if chunk_tokens is not None else chunk_size
    if reduction not in ("mean", "sum"):
        raise ValueError(f"Unsupported reduction: {reduction!r} (expected 'mean' or 'sum')")
    if not (0.0 <= float(label_smoothing) < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    if eff_z_loss < 0.0:
        raise ValueError(f"z_loss must be >= 0, got {eff_z_loss}")
    if logit_softcapping is not None and not (
        math.isfinite(float(logit_softcapping)) and float(logit_softcapping) > 0.0
    ):
        raise ValueError(
            f"logit_softcapping must be finite and > 0.0 when set, got {logit_softcapping}"
        )

    if shift_labels:
        if hidden.ndim < 2 or labels.ndim < 1:
            raise ValueError("shift_labels=True requires sequence dimension on hidden and labels")
        h_work = hidden[..., :-1, :].contiguous()
        t_work = labels[..., 1:].contiguous()
    else:
        h_work = hidden
        t_work = labels

    h_2d = h_work.reshape(-1, h_work.shape[-1])
    t_1d = t_work.reshape(-1).to(dtype=torch.long)
    if h_2d.shape[0] != t_1d.shape[0]:
        raise ValueError(
            f"Token count mismatch after flattening: hidden={h_2d.shape[0]} vs labels={t_1d.shape[0]}"
        )
    if h_2d.shape[0] == 0:
        return h_2d.sum().float() * 0.0

    if isinstance(lm_head, torch.Tensor):
        vocab_size = int(lm_head.shape[0])
    else:
        vocab_size = int(getattr(lm_head, "out_features", 0) or 0)
        if (
            vocab_size <= 0
            and hasattr(lm_head, "weight")
            and isinstance(lm_head.weight, torch.Tensor)
        ):
            vocab_size = int(lm_head.weight.shape[0])
        if vocab_size <= 0:
            vocab_size = 32000

    eff_chunk = _resolve_chunk_size(
        h_2d.shape[0],
        vocab_size,
        chunk_size=eff_chunk_arg,
        target_mb=target_mb,
    )
    eff_scale = _compute_logit_scale(logit_scale_multiply, logit_scale_divide)
    eff_softcap = float(logit_softcapping) if logit_softcapping is not None else None

    if n_items is None:
        n_items_t: torch.Tensor | None = None
    elif isinstance(n_items, torch.Tensor):
        n_items_t = n_items.to(device=h_2d.device, dtype=torch.float32).reshape(())
    else:
        n_items_t = torch.tensor(float(n_items), dtype=torch.float32, device=h_2d.device)

    if isinstance(lm_head, torch.Tensor):
        return _ChunkedLinearCrossEntropyFn.apply(
            h_2d,
            lm_head,
            bias,
            t_1d,
            eff_chunk,
            int(ignore_index),
            float(label_smoothing),
            eff_softcap,
            eff_scale,
            eff_z_loss,
            n_items_t,
            reduction,
        )

    unsharded = _fsdp2_unshard_submodules(lm_head) if fsdp2_unshard else []
    try:
        if _is_fast_linear(lm_head):
            assert isinstance(lm_head, nn.Linear)
            h_in = (
                h_2d
                if _skip_zero_anchor
                else _attach_fsdp2_zero_anchor(
                    h_2d, lm_head, precomputed_anchor=_precomputed_zero_anchor
                )
            )
            out = _ChunkedLinearCrossEntropyFn.apply(
                h_in,
                lm_head.weight,
                lm_head.bias if lm_head.bias is not None else bias,
                t_1d,
                eff_chunk,
                int(ignore_index),
                float(label_smoothing),
                eff_softcap,
                eff_scale,
                eff_z_loss,
                n_items_t,
                reduction,
            )
        else:
            out = _chunked_module_fallback(
                h_2d,
                lm_head,
                t_1d,
                chunk_size=eff_chunk,
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
                logit_softcapping=eff_softcap,
                eff_scale=eff_scale,
                z_loss=eff_z_loss,
                n_items=n_items_t,
                reduction=reduction,
            )
    except BaseException:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)
        raise
    if unsharded:
        if torch.is_grad_enabled() and out.requires_grad:
            _bind_standalone_fsdp2_release(lm_head, unsharded, (out,))
        else:
            _fsdp2_reshard_submodules(unsharded)
    return out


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
    """Compute exact per-token log-probabilities and optional Shannon entropy in `[chunk_size, V]` slices.

    Alignment contract:
      - When `logits_to_keep is not None`:
        - If `shift_inputs=True` (default): requires `hidden_states.shape[1] >= k + 1` and
          aligns `hidden[:, -k-1:-1]` with `target_ids[:, -k:]` (prevents causal self-prediction leak).
        - If `shift_inputs=False`: aligns pre-shifted `hidden[:, -k:]` with `target_ids[:, -k:]`.
      - When `logits_to_keep is None`:
        - If `hidden_states.shape[1] == target_ids.shape[1]`: applies causal shift (`[:, :-1]` vs `[:, 1:]`).
        - Else if `hidden_states.shape[1] >= target_ids.shape[1] + 1`: aligns `[:, -t_len-1:-1]` vs `target_ids`.
    - Accepts `lm_head_weight: nn.Module | torch.Tensor` uniformly; `fsdp2_unshard=True` requires an `nn.Module`.
    - Optional `logit_softcapping` applies `sc * tanh(logits / sc)` prior to `log_softmax` (Gemma-2/3/4 RLVR).
    - Zero `.item()` host syncs; empty returns stay anchored to `hidden_states` for autograd safety.
    """
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}")
    if logit_softcapping is not None and not (
        math.isfinite(float(logit_softcapping)) and float(logit_softcapping) > 0.0
    ):
        raise ValueError(
            f"logit_softcapping must be finite and > 0.0 when set, got {logit_softcapping}"
        )
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if hidden_states.ndim != 3 or target_ids.ndim != 2:
        raise ValueError(
            f"Expected hidden_states [B, T, H] and target_ids [B, T_tgt], got "
            f"{tuple(hidden_states.shape)} and {tuple(target_ids.shape)}"
        )
    bsz, h_len, h_dim = hidden_states.shape
    t_bsz, t_len = target_ids.shape
    if bsz != t_bsz:
        raise ValueError(f"Batch size mismatch: hidden={bsz} vs target_ids={t_bsz}")

    if logits_to_keep is not None:
        k = int(logits_to_keep)
        if k < 0:
            raise ValueError(f"logits_to_keep must be >= 0, got {k}")
        if k == 0:
            empty = hidden_states[:, :0, 0].float() * 0.0
            return empty, (empty.clone() if compute_entropy else None)
        if shift_inputs:
            if h_len < k + 1:
                raise ValueError(
                    f"Causal shift requires hidden_states seq len >= logits_to_keep + 1 "
                    f"(got hidden={h_len}, logits_to_keep={k}). Pass shift_inputs=False only "
                    "if hidden_states and target_ids are already pre-shifted."
                )
            h_keep = hidden_states[:, -k - 1 : -1, :]
        elif h_len >= k:
            h_keep = hidden_states[:, -k:, :]
        else:
            raise ValueError(f"hidden_states seq len {h_len} too short for logits_to_keep={k}")
        if t_len < k:
            raise ValueError(f"target_ids seq len {t_len} too short for logits_to_keep={k}")
        y_keep = target_ids[:, -k:]
    elif h_len == t_len:
        if h_len < 2:
            empty = hidden_states[:, :0, 0].float() * 0.0
            return empty, (empty.clone() if compute_entropy else None)
        h_keep = hidden_states[:, :-1, :]
        y_keep = target_ids[:, 1:]
    elif h_len >= t_len + 1:
        h_keep = hidden_states[:, -t_len - 1 : -1, :]
        y_keep = target_ids
    else:
        raise ValueError(f"Incompatible sequence lengths: hidden={h_len}, target_ids={t_len}")

    keep_len = y_keep.shape[1]
    h_2d = h_keep.contiguous().reshape(-1, h_dim)
    y_1d = y_keep.contiguous().reshape(-1).to(dtype=torch.long)
    eff_chunk = max(1, min(int(chunk_size), max(1, h_2d.shape[0])))

    if not isinstance(lm_head_weight, nn.Module) and fsdp2_unshard:
        raise ValueError(
            "fsdp2_unshard=True requires passing the FSDP2-wrapped lm_head nn.Module, not a raw Tensor."
        )
    unsharded = (
        _fsdp2_unshard_submodules(lm_head_weight)
        if (fsdp2_unshard and isinstance(lm_head_weight, nn.Module))
        else []
    )
    try:
        use_fast_fn = True
        if isinstance(lm_head_weight, nn.Module):
            inner_mod = (
                lm_head_weight.lm_head
                if isinstance(lm_head_weight, ZipSRFSDP2LMHead)
                else lm_head_weight
            )
            raw_w = getattr(inner_mod, "weight", None)
            if isinstance(raw_w, torch.Tensor):
                h_in = (
                    h_2d
                    if _skip_zero_anchor
                    else _attach_fsdp2_zero_anchor(
                        h_2d, inner_mod, precomputed_anchor=_precomputed_zero_anchor
                    )
                )
                w_t = raw_w
                mod_b = getattr(inner_mod, "bias", None)
                b_t = mod_b if mod_b is not None else lm_head_bias
            else:
                use_fast_fn = False
                logps_1d, ent_1d = _chunked_logps_module_fallback(
                    h_2d,
                    lm_head_weight,
                    y_1d,
                    lm_head_bias=lm_head_bias,
                    chunk_size=eff_chunk,
                    temperature=float(temperature),
                    compute_entropy=bool(compute_entropy),
                    ignore_index=int(ignore_index),
                    logit_softcapping=None
                    if logit_softcapping is None
                    else float(logit_softcapping),
                )
        else:
            h_in = h_2d
            w_t = lm_head_weight
            b_t = lm_head_bias
        if use_fast_fn:
            logps_1d, ent_1d = _ChunkedLogpsEntropyFn.apply(
                h_in,
                w_t,
                b_t,
                y_1d,
                eff_chunk,
                float(temperature),
                bool(compute_entropy),
                int(ignore_index),
                None if logit_softcapping is None else float(logit_softcapping),
            )
    except BaseException:
        if unsharded:
            _fsdp2_reshard_submodules(unsharded)
        raise
    logps_2d = logps_1d.reshape(bsz, keep_len)
    ent_2d = ent_1d.reshape(bsz, keep_len) if (compute_entropy and ent_1d is not None) else None
    if unsharded and isinstance(lm_head_weight, nn.Module):
        out_t = (logps_2d, ent_2d) if ent_2d is not None else (logps_2d,)
        if torch.is_grad_enabled() and any(t.requires_grad for t in out_t):
            _bind_standalone_fsdp2_release(lm_head_weight, unsharded, out_t)
        else:
            _fsdp2_reshard_submodules(unsharded)
    return logps_2d, ent_2d


class ZipSRFSDP2LMHead(nn.Module):
    """Lightweight wrapper around plain or FSDP2-wrapped `lm_head` for chunked loss/logps.

    - On plain `nn.Linear`: zero-overhead passthrough to `chunked_linear_cross_entropy` and
      `chunked_per_token_logps_and_entropy`.
    - On FSDP2-wrapped modules: sets `set_reshard_after_forward(False)` and calls `unshard()`
      once across forward + backward, then reshards and restores prior `reshard_after_forward`
      deterministically at the end of backward (via autograd `queue_callback` for standalone
      calls, or on context exit when using `with head.unsharded_context():`).
    """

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
    def _reduce_deferred_fsdp2_grads(
        self, saved_grads: list[tuple[Any, str, torch.Tensor]]
    ) -> None:
        """Reduce-scatter unsharded grads captured prior to `sub.reshard()` onto sharded `DTensor`s."""
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            for sub, pname, g in saved_grads:
                p = dict(sub.named_parameters(recurse=False)).get(pname)
                if p is not None:
                    p.grad = g if p.grad is None else (p.grad + g)
            return
        try:
            from torch.distributed.tensor import DTensor
        except ImportError:
            return
        for sub, pname, g in saved_grads:
            p = dict(sub.named_parameters(recurse=False)).get(pname)
            if p is None:
                continue
            if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
                p.grad = g if p.grad is None else (p.grad + g)
                continue
            pls = p.placements
            mesh = p.device_mesh
            shard_dims = [
                (i, int(pl.dim)) for i, pl in enumerate(pls) if type(pl).__name__ == "Shard"
            ]
            if len(shard_dims) != 1 or shard_dims[0][1] != 0 or g.shape != p.shape:
                continue
            sh_m_dim = shard_dims[0][0]
            g_work = g.clone()
            for m_dim in range(int(getattr(mesh, "ndim", 1))):
                if int(mesh.size(m_dim)) > 1:
                    dist.all_reduce(g_work, op=dist.ReduceOp.AVG, group=mesh.get_group(m_dim))
            ws = int(mesh.size(sh_m_dim))
            rk = int(mesh.get_local_rank(sh_m_dim))
            local_g = torch.tensor_split(g_work, ws, dim=0)[rk].contiguous()
            dt_g = DTensor.from_local(
                local_g,
                device_mesh=mesh,
                placements=pls,
                run_check=False,
                shape=p.shape,
                stride=p.stride(),
            )
            p.grad = dt_g if p.grad is None else (p.grad + dt_g)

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
            saved_grads: list[tuple[Any, str, torch.Tensor]] = []
            if saw_bwd:
                for sub, _prev_raf in entries:
                    for pname, p in sub.named_parameters(recurse=False):
                        g = p.grad
                        if isinstance(g, torch.Tensor) and not (
                            hasattr(g, "device_mesh") and hasattr(g, "placements")
                        ):
                            saved_grads.append((sub, pname, g.detach()))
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
