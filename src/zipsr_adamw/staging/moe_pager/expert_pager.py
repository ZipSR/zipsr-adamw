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
"""Expert-granular pinned-host pager extending `CPUOffloadZipSR` for 30B-80B MoE SFT.

Design invariants:
  - For 3D `[E, O, I]` and 4D `[E, 2, F, D]` grouped-expert parameters, stores per-expert
    4-bit states `[E, blocks_per_expert, 64]` + scales `[E, blocks_per_expert]` + `expert_steps[E]`
    in (pinned) host RAM (wrapped as CPU-mirror `DTensor`s on FSDP2 parameters) and skips
    H2D/D2H completely for cold experts (`active_expert_mask[e] == 0`).
  - Uses the inherited 4096-byte aligned contiguous `_AlignedSlabPool` with ring-buffered async
    D2H writeback (no per-parameter blocking `ev_d2h.synchronize()`).
  - Fail-closed `MemoryError` check if persistent host bytes + staging slabs exceed
    `host_ram_budget_gb` and `nvme_spill_dir is None`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable
from typing import Any, Literal

import torch

from ...core.primitives import is_accelerator_tensor
from ...core.primitives import unwrap_local as _unwrap_local
from ...core.runtime_hooks import clear_host_weight, clear_logical_shape, get_logical_shape
from ...distributed.pager import CPUOffloadZipSR
from ...optim import ZipSRAdamW
from .expert_pager_step import (
    _check_host_ram_budget_impl,
    _ensure_moe_host_state_impl,
    _step_moe_param_paged_impl,
    step_impl,
)
from .moe_weight_hooks import ExpertLRUCache, attach_dual_paged_moe_hooks
from .moe_weight_ops import estimate_moe_host_ram_bytes

PageMode = Literal["states_only", "weights_and_states"]


class ExpertPagedZipSR(CPUOffloadZipSR):
    """Per-expert pinned-host pager extending `CPUOffloadZipSR` for 30B-80B MoE SFT.

    Skips H2D/D2H transfers and optimizer updates completely for cold experts
    (`active_expert_mask[e] == 0`) while isolating block-128 scales per expert.

    Note: `hot_cache_experts` is a **global** LRU slot budget shared across all
    wrapped `(layer_id, param_idx, expert_id)` entries (for example,
    `8 layers x 2 tensors x 4 active experts = 64` entries).
    """

    def __init__(
        self,
        params_or_optimizer: Iterable[torch.Tensor] | Iterable[dict[str, Any]] | ZipSRAdamW,
        *,
        page_mode: PageMode = "states_only",
        model: torch.nn.Module | None = None,
        cold_weight_dtype: str = "bf16",
        hot_cache_experts: int = 0,
        hot_cache_mb: int = 0,
        grad_accum: int = 1,
        host_ram_budget_gb: float = 112.0,
        nvme_spill_dir: str | None = None,
        prefetch_depth: int = 2,
        pin_memory: bool = True,
        lazy_expert_step: bool = True,
        lazy_skip_cold_experts: bool | None = None,
        strict_ram_budget: bool = True,
        defer_hook_attach: bool = False,
        **optimizer_kwargs: Any,
    ) -> None:
        if page_mode not in ("states_only", "weights_and_states"):
            raise ValueError(
                f"page_mode must be 'states_only' or 'weights_and_states', got {page_mode!r}"
            )
        norm_cold_dtype = str(cold_weight_dtype).lower()
        if norm_cold_dtype == "bfloat16":
            norm_cold_dtype = "bf16"
        if norm_cold_dtype != "bf16":
            warnings.warn(
                "ExpertPagedZipSR(cold_weight_dtype=...) placeholder parameter is deprecated and will be removed in v0.4; only 'bf16' is supported.",
                FutureWarning,
                stacklevel=2,
            )
            raise ValueError(
                f"cold_weight_dtype={cold_weight_dtype!r} is intentionally blocked as a masterless-SR "
                "safety guardrail: BF16 cold weights preserve exact theta_t == q_t updates "
                "(MiniCPM5-15B ~44.1-45.9 GB, Qwen3-30B-A3B ~91.9-93.5 GB inside 128 GB RAM). "
                "For FP8/MXFP8 GEMM acceleration, use the M3.1 single-pass read-only epilogue cache "
                "(zipsr_adamw.runtime.fp8_cache) instead."
            )
        if nvme_spill_dir is not None:
            warnings.warn(
                "ExpertPagedZipSR(nvme_spill_dir=...) placeholder parameter is deprecated and will be removed in v0.4; NVMe spill is an explicit non-goal.",
                FutureWarning,
                stacklevel=2,
            )
            raise ValueError(
                "ExpertPagedZipSR nvme_spill_dir offloading is an explicit low-priority non-goal "
                "(3.0625 B/p already fits 50B models in 143.8 GiB RAM and Qwen3-30B-A3B in 93.5 GB); "
                "pass nvme_spill_dir=None."
            )
        if float(host_ram_budget_gb) <= 0.0:
            raise ValueError(f"host_ram_budget_gb must be > 0, got {host_ram_budget_gb}")
        if int(prefetch_depth) < 1:
            raise ValueError(f"prefetch_depth must be >= 1, got {prefetch_depth}")
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if bool(optimizer_kwargs.get("capturable", False)) or (
            isinstance(params_or_optimizer, ZipSRAdamW)
            and (
                bool(params_or_optimizer.capturable)
                or any(bool(g.get("capturable", False)) for g in params_or_optimizer.param_groups)
            )
        ):
            raise ValueError(
                "capturable=True is not supported on ExpertPagedZipSR while host paging is active; "
                "pass capturable=False."
            )

        if model is None and isinstance(params_or_optimizer, torch.nn.Module):
            model = params_or_optimizer
        if page_mode == "weights_and_states" and model is None and not defer_hook_attach:
            raise ValueError(
                "ExpertPagedZipSR(page_mode='weights_and_states') requires model=<nn.Module> "
                "(or pass defer_hook_attach=True to attach dual-paged hooks later)."
            )

        is_pre_built_opt = isinstance(params_or_optimizer, ZipSRAdamW)
        if not is_pre_built_opt:
            optimizer_kwargs.setdefault("expert_chunked_3d", True)
        super().__init__(
            params_or_optimizer,
            pin_memory=pin_memory,
            double_buffer=(int(prefetch_depth) >= 2),
            prefetch_depth=int(prefetch_depth),
            **optimizer_kwargs,
        )
        self.page_mode: PageMode = page_mode
        self.cold_weight_dtype: str = norm_cold_dtype
        self.grad_accum: int = int(grad_accum)
        self.host_ram_budget_gb = float(host_ram_budget_gb)
        self.nvme_spill_dir = nvme_spill_dir
        self.lazy_expert_step = bool(
            lazy_expert_step if lazy_skip_cold_experts is None else lazy_skip_cold_experts
        )
        self.lazy_skip_cold_experts = self.lazy_expert_step
        self.strict_ram_budget = bool(strict_ram_budget)
        self._next_sib_slot: int = 0

        # Dual-paging state (`page_mode="weights_and_states"`).
        self.host_weights: dict[torch.Tensor, torch.Tensor] = {}
        self._host_weight_raws: dict[torch.Tensor, torch.Tensor] = {}
        self._host_weight_pinned: dict[torch.Tensor, bool] = {}
        self._lru_cache = ExpertLRUCache(max_experts=hot_cache_experts, max_mb=hot_cache_mb)
        self._ckpt_layers: set[int] = set()
        self._fwd_seen_layers: set[int] = set()
        self._bwd_weight_pin: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._layer_micro_step: dict[int, int] = {}
        self._grad_accum_bufs: dict[int, dict[int, torch.Tensor]] = {}
        self._pending_sparse_grads: dict[torch.Tensor, dict[int, torch.Tensor]] = {}
        self._pending_sparse_meta: dict[torch.Tensor, tuple[int, int]] = {}
        self._staged_sparse_grads: dict[
            torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, int, int]]
        ] = {}
        self.max_pinned_layers_seen: int = 0
        self.bwd_pin_hits: int = 0
        self.weight_bytes_transferred: int = 0
        self.weight_bytes_skipped: int = 0
        self.moe_hook_handle: Any | None = None
        self._closed: bool = False

        if not bool(self.base_optimizer.expert_chunked_3d):
            warnings.warn(
                "ExpertPagedZipSR received an optimizer with expert_chunked_3d=False; "
                "per-expert lazy paging is inactive (falling back to whole-tensor offload). "
                "Pass expert_chunked_3d=True when constructing ZipSRAdamW.",
                UserWarning,
                stacklevel=2,
            )
        else:
            n_moe_matched = sum(
                1
                for g in self.base_optimizer.param_groups
                for p in g["params"]
                if self._is_moe_grouped_param(p, g)
            )
            if n_moe_matched == 0:
                warnings.warn(
                    "ExpertPagedZipSR matched 0 grouped 3D/4D MoE parameters; per-expert lazy "
                    "paging is inactive (falling back to whole-tensor offload). Check parameter "
                    "names or group metadata ('is_moe_grouped').",
                    UserWarning,
                    stacklevel=2,
                )

        # Cumulative paging accounting telemetry.
        self.experts_total_seen: int = 0
        self.experts_active_transferred: int = 0
        self.experts_cold_skipped: int = 0
        self.bytes_transferred_estimate: int = 0
        self.bytes_skipped_estimate: int = 0

        if self.strict_ram_budget:
            self._check_host_ram_budget()

        if self.page_mode == "weights_and_states" and model is not None:
            self.moe_hook_handle = attach_dual_paged_moe_hooks(model, self)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register a param group while rejecting `capturable=True` and enforcing RAM budget."""
        if bool(param_group.get("capturable", False)):
            raise ValueError(
                "capturable=True is not supported on ExpertPagedZipSR while host paging is active; "
                "pass capturable=False."
            )
        super().add_param_group(param_group)
        if self.strict_ram_budget:
            try:
                self._check_host_ram_budget()
            except MemoryError:
                self.base_optimizer.param_groups.pop()
                self.base_optimizer._rebuild_param_index_cache()
                self.base_optimizer._fp32_state_decision_cache.clear()
                self.base_optimizer._mt_cache.clear()
                raise

    def _param_logical_shape(self, p: torch.Tensor) -> tuple[int, ...]:
        if p in self.host_weights:
            return tuple(int(d) for d in self.host_weights[p].shape)
        ls = get_logical_shape(p)
        if ls is not None:
            return tuple(int(d) for d in ls)
        return tuple(int(d) for d in _unwrap_local(p).shape)

    def detach_moe_hooks(self) -> None:
        if self.moe_hook_handle is not None:
            self.moe_hook_handle.detach()
            self.moe_hook_handle = None

    def close(self) -> None:
        """Idempotently flush DMA, detach MoE hooks, restore weights safely, and release slab pools."""
        if self._closed:
            return
        self._closed = True
        try:
            self.flush_async()
        finally:
            try:
                self.detach_moe_hooks()
                # Preserve any live weights when defer_hook_attach=True left host_weights populated.
                from .moe_weight_hooks import _safe_restore_param

                for p, hw in list(self.host_weights.items()):
                    _safe_restore_param(p, hw)
                    clear_logical_shape(p)
                    clear_host_weight(p)
            finally:
                self._bwd_weight_pin.clear()
                self._ckpt_layers.clear()
                self._fwd_seen_layers.clear()
                self._lru_cache.clear()
                self._grad_accum_bufs.clear()
                self._layer_micro_step.clear()
                self._pending_sparse_grads.clear()
                self._pending_sparse_meta.clear()
                self._staged_sparse_grads.clear()
                self.host_weights.clear()
                self._host_weight_raws.clear()
                self._host_weight_pinned.clear()
                self._slab_pool.close()
                self.base_optimizer._mt_cache.clear()

    def __enter__(self) -> ExpertPagedZipSR:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def _is_moe_grouped_param(self, p: torch.Tensor, group: dict[str, Any]) -> bool:
        if not self.base_optimizer.expert_chunked_3d:
            return False
        flag = group.get("is_moe_grouped", None)
        if flag is False:
            return False
        sh = self._param_logical_shape(p)
        if len(sh) not in (3, 4):
            return False
        if math.prod(sh[1:]) < self.base_optimizer.block_size:
            return False
        return True

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        self._grad_accum_bufs.clear()
        self._layer_micro_step.clear()
        self._pending_sparse_grads.clear()
        self._pending_sparse_meta.clear()
        self._staged_sparse_grads.clear()
        self._ckpt_layers.clear()
        self._fwd_seen_layers.clear()
        self._bwd_weight_pin.clear()

    def _check_host_ram_budget(self, *args: Any, **kwargs: Any) -> Any:
        return _check_host_ram_budget_impl(self, *args, **kwargs)

    def _ensure_moe_host_state(self, *args: Any, **kwargs: Any) -> Any:
        return _ensure_moe_host_state_impl(self, *args, **kwargs)

    def _step_moe_param_paged(self, *args: Any, **kwargs: Any) -> Any:
        return _step_moe_param_paged_impl(self, *args, **kwargs)

    def step(
        self,
        closure: Callable[[], Any] | None = None,
        *,
        active_expert_masks: dict[int, torch.Tensor] | None = None,
        lr_scale: torch.Tensor | float | None = 1.0,
    ) -> Any:
        return step_impl(
            self,
            closure=closure,
            active_expert_masks=active_expert_masks,
            lr_scale=lr_scale,
        )

    def report_device_vs_host_bytes(self) -> dict[str, int]:
        """Extend byte accounting with dual-paged `host_weights` and device `_lru_cache`."""
        rep = super().report_device_vs_host_bytes()
        host_wt_bytes = sum(int(t.numel() * t.element_size()) for t in self.host_weights.values())
        host_wt_pinned = sum(
            int(t.numel() * t.element_size()) for t in self.host_weights.values() if t.is_pinned()
        )
        lru_dev_bytes = int(self._lru_cache.cur_bytes)
        rep["host_weight_bytes"] = int(host_wt_bytes)
        rep["device_lru_bytes"] = int(lru_dev_bytes)
        rep["param_host_bytes"] = int(rep["param_host_bytes"]) + int(host_wt_bytes)
        rep["state_device_bytes"] = int(rep["state_device_bytes"]) + lru_dev_bytes
        rep["persistent_state_device_bytes"] = (
            int(rep["persistent_state_device_bytes"]) + lru_dev_bytes
        )
        rep["state_pinned_host_bytes"] = int(rep["state_pinned_host_bytes"]) + int(host_wt_pinned)
        rep["device_total_bytes"] = int(rep["param_device_bytes"]) + int(rep["state_device_bytes"])
        rep["host_total_bytes"] = int(rep["param_host_bytes"]) + int(rep["state_host_bytes"])
        rep["total_bytes"] = int(rep["device_total_bytes"]) + int(rep["host_total_bytes"])
        return rep

    def step_single_param(
        self,
        param: torch.Tensor,
        *,
        grad_override: torch.Tensor | None = None,
        lr_scale: torch.Tensor | None = None,
    ) -> None:
        """Update a single param (routing MoE3D params through ring-buffered `_step_moe_param_paged`)."""
        info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            self.base_optimizer._rebuild_param_index_cache()
            info = self.base_optimizer._param_index_cache.get(id(param))
        if info is None:
            return
        group, local_idx, global_idx = info
        g = (
            grad_override
            if grad_override is not None
            else self._transient_grad_overrides.get(id(param), param.grad)
        )
        if g is None and param not in self._pending_sparse_grads:
            return
        with torch.no_grad():
            if param in self._pending_sparse_grads and self._pending_sparse_grads[param]:
                from .moe_weight_hooks import commit_pending_sparse_grad

                commit_pending_sparse_grad(self, param, lr_scale=lr_scale)
                return
            if g is None:
                return
            if self._is_moe_grouped_param(param, group):
                s_idx = self._next_sib_slot
                self._next_sib_slot = (s_idx + 1) % self._slab_pool.n_slots
                self._step_moe_param_paged(
                    param,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=grad_override,
                    lr_scale=lr_scale,
                    slot_idx=s_idx,
                )
            elif is_accelerator_tensor(_unwrap_local(param)):
                self._step_params_device(
                    [(group, local_idx, global_idx, param, grad_override, lr_scale)]
                )
            else:
                self._step_param_cpu(
                    param,
                    group,
                    local_idx,
                    global_idx,
                    grad_override=grad_override,
                    lr_scale=lr_scale,
                )

    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Compute global L2 norm across live `p.grad` and `_pending_sparse_grads`, clipping in-place."""
        mn = float(max_norm)
        grads: list[torch.Tensor] = []
        seen_ids: set[int] = set()
        for g in self.base_optimizer.param_groups:
            for p in g["params"]:
                pid = id(p)
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                sp_map = self._pending_sparse_grads.get(p)
                if sp_map:
                    for gt in sp_map.values():
                        grads.append(gt)
                else:
                    live_g = self._transient_grad_overrides.get(pid, p.grad)
                    if live_g is not None:
                        grads.append(live_g)
        if not grads:
            return torch.tensor(0.0, dtype=torch.float32)
        sq_sums = torch.stack([(t.detach().float().norm(2) ** 2).to(device="cpu") for t in grads])
        total_norm = torch.sqrt(sq_sums.sum())
        if bool(torch.isfinite(total_norm).item()) and float(total_norm.item()) > mn:
            coef = mn / (float(total_norm.item()) + 1e-6)
            for t in grads:
                t.mul_(coef)
        return total_norm

    def switch_mode(self, mode: str) -> dict[str, Any]:
        """Hot-switch mode on host-paged MoE experts and check host RAM budget on Kahan growth."""
        rep = super().switch_mode(mode)
        if mode == "bf16_int8_kahan" and rep.get("kahan_allocated", 0) > 0:
            self._check_host_ram_budget()
        return rep

    def report_expert_paging_stats(self) -> dict[str, Any]:
        """Return cumulative active-vs-cold expert transfer and PCIe savings statistics."""
        total = max(1, self.experts_total_seen)
        lru_total = self._lru_cache.hits + self._lru_cache.misses
        host_wt_bytes = sum(int(t.numel() * t.element_size()) for t in self.host_weights.values())
        return {
            "page_mode": self.page_mode,
            "lazy_expert_step": self.lazy_expert_step,
            "experts_total_seen": self.experts_total_seen,
            "experts_active_transferred": self.experts_active_transferred,
            "experts_cold_skipped": self.experts_cold_skipped,
            "cold_skip_fraction": float(self.experts_cold_skipped) / float(total)
            if self.experts_total_seen
            else 0.0,
            "bytes_transferred_estimate": self.bytes_transferred_estimate,
            "bytes_skipped_estimate": self.bytes_skipped_estimate,
            "device_slab_bytes": int(self._slab_pool.device_bytes()),
            "host_slab_bytes": int(self._slab_pool.host_bytes()),
            "lru_hits": int(self._lru_cache.hits),
            "lru_misses": int(self._lru_cache.misses),
            "lru_hit_rate": float(self._lru_cache.hits) / float(lru_total) if lru_total else 0.0,
            "weight_bytes_transferred": int(self.weight_bytes_transferred),
            "weight_bytes_skipped": int(self.weight_bytes_skipped),
            "host_weight_bytes": int(host_wt_bytes),
            "device_lru_bytes": int(self._lru_cache.cur_bytes),
            "max_pinned_layers_seen": int(self.max_pinned_layers_seen),
            "bwd_pin_hits": int(self.bwd_pin_hits),
        }


__all__ = [
    "ExpertPagedZipSR",
    "estimate_moe_host_ram_bytes",
]
