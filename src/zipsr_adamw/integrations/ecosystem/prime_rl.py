# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-snapshot `EPILOGUE=4` & FSDP2 ZipSR adapter for `prime-rl v0.13.0`."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import torch
import torch.nn as nn

from ...core.primitives import DELTA_MODE_SIGNED_ULP_MOD16
from ...kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
    allocate_delta_buffers,
    launch_zipsr_delta_epilogue_step,
)
from ...quant import WEIGHT_MODE_BF16_SR_NOECO
from ...runtime.builder import build_zipsr_adamw
from ...sync.branch_table import WeightBranchTable
from ...sync.delta_math import SparseTensorDelta
from ..miles.rdma_delta_bridge import pack_bf16_delta_from_buffers, pack_split_mxfp8_delta
from ..split_mxfp8 import SplitMXFP8Tensor

PRIME_RL_TARGET_VERSION: str = "0.13.0"
_VALID_STAGING_MODES: frozenset[str] = frozenset({"IN_PLACE", "COPY_TO_DEVICE", "COPY_TO_HOST"})
_VALID_PRECISIONS: frozenset[str] = frozenset({"bf16", "split_mxfp8"})
_VALID_ADAPTER_DELTA_MODES: frozenset[int] = frozenset(
    {DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16, DELTA_MODE_SIGNED_ULP_MOD16}
)


def _validate_staging_mode(staging_mode: str, *, require_zero_host_snapshot: bool) -> str:
    norm = str(staging_mode).strip().upper()
    if norm not in _VALID_STAGING_MODES:
        raise ValueError(
            f"Unsupported prime-rl staging_mode={staging_mode!r}; "
            f"expected one of {sorted(_VALID_STAGING_MODES)}."
        )
    if norm == "COPY_TO_HOST" and require_zero_host_snapshot:
        raise ValueError(
            "COPY_TO_HOST_VIOLATES_ZERO_SNAPSHOT: staging_mode='COPY_TO_HOST' allocates ~2.2 B/p "
            "host snapshots; use 'IN_PLACE' or pass require_zero_host_snapshot=False."
        )
    return norm


def _validate_port(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 65535):
        raise ValueError(f"{name} must be an integer port in [1, 65535], got {value!r}.")
    return int(value)


def _fold_sorted_pages(indices: torch.Tensor, *, elem_bytes: int, page_size_bytes: int) -> list[int]:
    if isinstance(page_size_bytes, bool) or int(page_size_bytes) <= 0:
        raise ValueError(f"page_size_bytes must be a positive int, got {page_size_bytes!r}.")
    if indices.numel() == 0:
        return []
    pages = torch.div(indices.to(dtype=torch.int64) * int(elem_bytes), int(page_size_bytes), rounding_mode="floor")
    uniq = torch.unique(pages, sorted=True)
    return [int(v) for v in uniq.tolist()]


def _allocate_bf16_delta_map(model: nn.Module, *, delta_mode: int) -> dict[str, DeltaBuffers]:
    bufs: dict[str, DeltaBuffers] = {}
    for name, param in model.named_parameters():
        if param.requires_grad and param.dtype == torch.bfloat16 and param.is_contiguous():
            cap = max(1, int(param.numel()))
            bufs[str(name)] = allocate_delta_buffers(cap, param.device, delta_mode=delta_mode)
    return bufs


def build_prime_rl_zipsr_optimizer(
    model: nn.Module,
    *,
    optimizer_kind: Literal["adamw", "muon"] = "adamw",
    lr: float = 1e-5,
    weight_decay: float = 0.01,
    enable_delta_epilogue: bool = True,
    **kwargs: Any,
) -> torch.optim.Optimizer:
    """Build FSDP2-ready `ZipSRAdamW` (`3.0625 B/p`) or `ZipSRMuon` (`3.008 B/p`) for `prime-rl`."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
    kind = str(optimizer_kind).strip().lower()
    extra = dict(kwargs)
    if kind == "adamw":
        extra.setdefault("create_step_controller", False)
        opt: torch.optim.Optimizer = build_zipsr_adamw(
            model, lr=float(lr), weight_decay=float(weight_decay), **extra
        ).optimizer
    elif kind == "muon":
        from ..muon import MuonWithZipSRAux

        extra.setdefault("muon_momentum_mode", "int8_block128")
        extra.setdefault("muon_weight_mode", "bf16_sr")
        opt = MuonWithZipSRAux(
            model, muon_lr=float(lr), aux_lr=float(lr), weight_decay=float(weight_decay), **extra
        )
    else:
        raise ValueError(f"Unsupported optimizer_kind={optimizer_kind!r}; expected 'adamw' or 'muon'.")
    if enable_delta_epilogue:
        opt_any: Any = opt
        opt_any.prime_rl_delta_buffers = _allocate_bf16_delta_map(model, delta_mode=DELTA_MODE_OVERWRITE_U16)
    return opt


def step_prime_rl_delta_epilogue(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    delta_buffers: DeltaBuffers,
    *,
    lr: float,
    weight_decay: float = 0.01,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    use_triton: bool = True,
    **kwargs: Any,
) -> str:
    """Run one `EPILOGUE=4` online carry-flip step directly into `delta_buffers` (`0 B/p` host snapshot)."""
    if int(delta_mode) == DELTA_MODE_SIGNED_ULP_MOD16:
        raise ValueError(
            "EPILOGUE=4 does not accept DELTA_MODE_SIGNED_ULP_MOD16 (3); "
            "use PrimeRLModelExpressDeltaAdapter.emit_reversible_branch_delta()."
        )
    with torch.no_grad():
        return launch_zipsr_delta_epilogue_step(
            param,
            grad,
            state,
            delta_buffers,
            lr=float(lr),
            weight_decay=float(weight_decay),
            weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
            delta_mode=int(delta_mode),
            use_triton=bool(use_triton),
            **kwargs,
        )


def build_prime_rl_broadcast_config(
    *,
    port: int = 8001,
    metadata_port: int = 5655,
    manifest_port: int = 6555,
    staging_mode: Literal["IN_PLACE", "COPY_TO_DEVICE", "COPY_TO_HOST"] = "IN_PLACE",
    staging_buffer_bytes: int = 4 * 1024**3,
    staging_buffers_count: int = 2,
    require_zero_host_snapshot: bool = True,
) -> dict[str, Any]:
    """Build a `prime-rl v0.13.0` `WeightBroadcastSection` config enforcing zero host snapshots."""
    norm_stage = _validate_staging_mode(staging_mode, require_zero_host_snapshot=require_zero_host_snapshot)
    if isinstance(staging_buffer_bytes, bool) or int(staging_buffer_bytes) <= 0:
        raise ValueError(f"staging_buffer_bytes must be > 0, got {staging_buffer_bytes!r}.")
    if isinstance(staging_buffers_count, bool) or int(staging_buffers_count) < 1:
        raise ValueError(f"staging_buffers_count must be >= 1, got {staging_buffers_count!r}.")
    return {
        "target_version": PRIME_RL_TARGET_VERSION,
        "transport": "modelexpress",
        "port": _validate_port("port", port),
        "metadata_port": _validate_port("metadata_port", metadata_port),
        "manifest_port": _validate_port("manifest_port", manifest_port),
        "staging_mode": norm_stage,
        "staging_buffer_bytes": int(staging_buffer_bytes),
        "staging_buffers_count": int(staging_buffers_count),
        "host_snapshot_bytes": 0 if norm_stage != "COPY_TO_HOST" else int(staging_buffer_bytes),
        "zero_host_snapshot": norm_stage != "COPY_TO_HOST",
    }


def _dispatch_transport(transport: Any, epoch: int, name: str, payload: dict[str, Any], packet: Any) -> None:
    if transport is None:
        return
    send_pages = getattr(transport, "send_page_changes", None)
    if callable(send_pages):
        send_pages(epoch, name, payload)
        return
    send_pkt = getattr(transport, "send_sparse_packet", None)
    if callable(send_pkt):
        send_pkt(epoch, name, packet)


class PrimeRLModelExpressDeltaAdapter:
    """Fold `EPILOGUE=4` or `SplitMXFP8` carry-flips into `prime-rl` `PageChanges` with `0 B/p` snapshot."""

    def __init__(
        self,
        transport: Any,
        *,
        precision: Literal["bf16", "split_mxfp8"] = "bf16",
        delta_mode: int = DELTA_MODE_OVERWRITE_U16,
        staging_mode: str = "IN_PLACE",
        require_zero_host_snapshot: bool = True,
        branch_table: WeightBranchTable | None = None,
    ) -> None:
        if precision not in _VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision={precision!r}; expected {sorted(_VALID_PRECISIONS)}.")
        if isinstance(delta_mode, bool) or int(delta_mode) not in _VALID_ADAPTER_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={delta_mode!r}.")
        self.staging_mode = _validate_staging_mode(
            staging_mode, require_zero_host_snapshot=require_zero_host_snapshot
        )
        self.transport = transport
        self.precision = str(precision)
        self.delta_mode = int(delta_mode)
        self.branch_table = branch_table
        self.host_snapshot_bytes: int = 0

    def emit_page_changes(
        self,
        epoch: int,
        name: str,
        shape: tuple[int, ...],
        delta_buffers: DeltaBuffers,
        *,
        page_size_bytes: int = 4096,
        delta_mode: int | None = None,
    ) -> dict[str, Any] | None:
        """Pack `EPILOGUE=4` `DeltaBuffers` into ascending deduplicated `PageChanges`."""
        eff_mode = self.delta_mode if delta_mode is None else int(delta_mode)
        if eff_mode == DELTA_MODE_SIGNED_ULP_MOD16:
            raise ValueError(
                "EPILOGUE=4 emit_page_changes does not support DELTA_MODE_SIGNED_ULP_MOD16 (3); "
                "call emit_reversible_branch_delta() via WeightBranchTable instead."
            )
        pkt = pack_bf16_delta_from_buffers(name, shape, delta_buffers, delta_mode=eff_mode)
        if pkt is None:
            return None
        pages = _fold_sorted_pages(pkt.indices_i64, elem_bytes=2, page_size_bytes=page_size_bytes)
        out: dict[str, Any] = {
            "epoch": int(epoch),
            "name": str(name),
            "shape": tuple(int(d) for d in shape),
            "page_size_bytes": int(page_size_bytes),
            "page_indices": pages,
            "dirty_entries": int(pkt.indices_i64.numel()),
            "payload_bytes": pkt.payload_bytes(),
            "host_snapshot_bytes": 0,
            "delta_mode": eff_mode,
            "packet": pkt,
        }
        _dispatch_transport(self.transport, int(epoch), str(name), out, pkt)
        return out

    def emit_mxfp8_page_changes(
        self,
        epoch: int,
        name: str,
        tensor: SplitMXFP8Tensor,
        data_dirty_mask: torch.Tensor,
        scale_dirty_mask: torch.Tensor,
        *,
        page_size_bytes: int = 4096,
        fp8_dtype_tag: str = "e4m3fn",
    ) -> dict[str, Any] | None:
        """Pack linear `1x32 vec32` `SplitMXFP8Tensor` dirty masks into `PageChanges`."""
        pkt = pack_split_mxfp8_delta(
            name, tensor, data_dirty_mask, scale_dirty_mask, fp8_dtype_tag=fp8_dtype_tag
        )
        if pkt is None:
            return None
        pages = _fold_sorted_pages(pkt.data_indices, elem_bytes=1, page_size_bytes=page_size_bytes)
        out: dict[str, Any] = {
            "epoch": int(epoch),
            "name": str(name),
            "shape": pkt.shape,
            "page_size_bytes": int(page_size_bytes),
            "page_indices": pages,
            "scale_dirty_entries": int(pkt.scale_indices.numel()),
            "payload_bytes": pkt.payload_bytes(),
            "host_snapshot_bytes": 0,
            "packet": pkt,
        }
        _dispatch_transport(self.transport, int(epoch), str(name), out, pkt)
        return out

    def emit_reversible_branch_delta(
        self,
        branch_tag: str,
        from_ref: Any,
        to_ref: Any,
        *,
        target_params: Mapping[str, torch.Tensor] | None = None,
        backend: str = "cpu",
    ) -> list[SparseTensorDelta]:
        """Delegate `DELTA_MODE=3` (`Z/65536Z`) branch checkout strictly to Layer-2 `WeightBranchTable`."""
        if self.branch_table is None:
            raise ValueError("branch_table is required for emit_reversible_branch_delta (DELTA_MODE=3).")
        if str(branch_tag) not in self.branch_table.list_branches():
            raise KeyError(f"Unknown branch_tag {branch_tag!r} in WeightBranchTable.")
        telemetry = self.branch_table.checkout_delta(
            from_ref, to_ref, target_params=target_params, backend=backend
        )
        return list(telemetry.result.patches)


__all__ = [
    "PRIME_RL_TARGET_VERSION",
    "PrimeRLModelExpressDeltaAdapter",
    "build_prime_rl_broadcast_config",
    "build_prime_rl_zipsr_optimizer",
    "step_prime_rl_delta_epilogue",
]
