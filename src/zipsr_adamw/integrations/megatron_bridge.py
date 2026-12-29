# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-invasion Megatron-Core `DistributedOptimizer` / `ParamAndGradBuffer` adapter."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch

from ..core.grad_source import clear_main_grads, resolve_param_grad
from ..core.primitives import unwrap_local

MEGATRON_ALIGN_BYTES: int = 16
ZIPSR_BLOCK_SIZE: int = 128


def validate_megatron_shard_contract(
    param: torch.Tensor,
    *,
    block_size: int = ZIPSR_BLOCK_SIZE,
    align_bytes: int = MEGATRON_ALIGN_BYTES,
) -> torch.Tensor:
    """Validate `p.main_grad` 16-byte alignment (`TE#3838`) and block-128 shard alignment."""
    mg = resolve_param_grad(param, use_main_grad=True)
    if mg is None:
        raise ValueError("Megatron bridge requires persistent param.main_grad tensor.")
    mg_loc = unwrap_local(mg)
    p_loc = unwrap_local(param)
    if mg_loc.data_ptr() % int(align_bytes) != 0:
        raise ValueError(
            f"param.main_grad data_ptr {mg_loc.data_ptr()} violates {align_bytes}-byte alignment."
        )
    if p_loc.numel() % int(block_size) != 0:
        raise ValueError(
            f"Megatron shard numel={p_loc.numel()} is not divisible by block_size={block_size}."
        )
    return mg_loc


class ZipSRMegatronDistributedOptimizer:
    """Lightweight Megatron-Core bridge keeping `fp32_master_bytes == 0`.

    Connects directly to `ParamAndGradBuffer` persistent `param.main_grad`, turns
    model<->main FP32 master parameter copies into explicit no-ops, rejects
    `reuse_grad_buf_for_mxfp8_param_ag=True`, and dispatches per-bucket ready steps.
    """

    def __init__(
        self,
        param_groups: Sequence[dict[str, Any]],
        *,
        step_single_param_fn: Callable[[torch.Tensor, torch.Tensor], None],
        reuse_grad_buf_for_mxfp8_param_ag: bool = False,
        block_size: int = ZIPSR_BLOCK_SIZE,
        align_bytes: int = MEGATRON_ALIGN_BYTES,
        megatron_module_name: str = "megatron.core.optimizer.distrib_optimizer",
    ) -> None:
        if reuse_grad_buf_for_mxfp8_param_ag:
            raise ValueError(
                "reuse_grad_buf_for_mxfp8_param_ag=True is incompatible with zero-master-weight "
                "ZipSRMegatronDistributedOptimizer; pass False."
            )
        self.param_groups: list[dict[str, Any]] = list(param_groups)
        self._step_single_param_fn = step_single_param_fn
        self.reuse_grad_buf_for_mxfp8_param_ag = False
        self.block_size = int(block_size)
        self.align_bytes = int(align_bytes)
        self.megatron_module_name = str(megatron_module_name)
        self.fp32_master_bytes = 0
        self.main_param_copy_calls = 0
        self.stepped_param_count = 0

    @staticmethod
    def has_megatron_core() -> bool:
        """Return True iff `megatron.core` is importable without forcing a hard dependency."""
        import importlib.util

        return importlib.util.find_spec("megatron.core") is not None

    def _copy_model_grads_to_main_grads_by_run(self) -> None:
        """No-op: grads are read directly from persistent `param.main_grad`."""

    def _copy_model_params_to_main_params(self) -> None:
        """No-op: zero FP32 master parameter shadow (`fp32_master_bytes == 0`)."""
        self.main_param_copy_calls += 0

    def _copy_main_params_to_model_params(self) -> None:
        """No-op: weights are updated in-place on local BF16 shards."""
        self.main_param_copy_calls += 0

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Zero persistent `p.main_grad` buffers in-place without breaking slab pointers."""
        clear_main_grads(self.param_groups, set_to_none=set_to_none)

    def _step_bucket_params(self, params: Iterable[torch.Tensor]) -> int:
        count = 0
        for p in params:
            mg = validate_megatron_shard_contract(
                p, block_size=self.block_size, align_bytes=self.align_bytes
            )
            self._step_single_param_fn(p, mg)
            count += 1
        return count

    @torch.no_grad()
    def step_with_ready_grads(
        self,
        ready_buckets: Iterable[Any] | None = None,
        *,
        all_gather_fn: Callable[[], None] | None = None,
    ) -> int:
        """Step each ready `ParamAndGradBuffer` bucket directly from `param.main_grad`."""
        total = 0
        if ready_buckets is None:
            for g in self.param_groups:
                total += self._step_bucket_params(g.get("params", ()))
        else:
            for bucket in ready_buckets:
                params = getattr(bucket, "params_list", None)
                if params is None:
                    params = getattr(bucket, "params", bucket)
                total += self._step_bucket_params(params)
        if all_gather_fn is not None:
            all_gather_fn()
        self.stepped_param_count += total
        return total


__all__ = [
    "MEGATRON_ALIGN_BYTES",
    "ZIPSR_BLOCK_SIZE",
    "ZipSRMegatronDistributedOptimizer",
    "validate_megatron_shard_contract",
]
