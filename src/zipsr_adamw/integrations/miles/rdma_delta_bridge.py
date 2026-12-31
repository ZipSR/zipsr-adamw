# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Transport-agnostic `0 B` snapshot RDMA/P2P sparse delta bridge for Miles + SGLang."""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ...kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
)
from ...sync.branch_table import format_vllm_cache_salt
from ...sync.bridges import (
    WeightChecksumProvider,
    notify_post_inplace_sync,
    resolve_weight_checksum_provider,
)
from ...sync.split_mxfp8_delta import (
    SplitMXFP8CarryDelta,
    apply_split_mxfp8_carry_delta,
    validate_fp8_dtype_tag,
)
from ..split_mxfp8 import SplitMXFP8Tensor
from ..split_mxfp8_bridge import emit_split_mxfp8_delta_from_masks
from .config_and_guards import validate_sync_epoch_and_digest

_SCALE_REFRESH_BACKENDS = frozenset({"flashinfer_cutlass", "flashinfer_cutedsl", "deep_gemm", "halops"})


class AnchorFullSyncRequired(RuntimeError):
    """Raised when `DeltaBuffers` overflows and sparse delta emission cannot be trusted."""


class MilesDeltaTransportCallback(Protocol):
    """Transport callback abstracting NCCL, NIXL RDMA, or local loopback scatter."""

    def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None: ...

    def commit_epoch(self, epoch: int, manifest_sha256: str) -> None: ...


@dataclass(frozen=True)
class MilesBF16SparseDelta:
    """Zero-snapshot BF16 carry-flip sparse delta emitted by `EPILOGUE=4`."""

    name: str
    shape: tuple[int, ...]
    indices_i64: torch.Tensor
    values_u16: torch.Tensor
    delta_mode: int
    total_numel: int
    host_snapshot_bytes: int = 0

    def payload_bytes(self) -> int:
        return int(self.indices_i64.numel() * 8 + self.values_u16.numel() * 2)


def pack_bf16_delta_from_buffers(
    name: str,
    shape: tuple[int, ...],
    delta_buffers: DeltaBuffers,
    *,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
) -> MilesBF16SparseDelta | None:
    """Pack `DeltaBuffers` into a sparse payload, refusing overflow and short-circuiting `0 B`."""
    if int(delta_mode) not in (DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16):
        raise ValueError(f"Unsupported delta_mode={delta_mode}.")
    count, overflow = delta_buffers.read_count_and_overflow()
    if overflow:
        raise AnchorFullSyncRequired(f"DeltaBuffers overflow for {name!r}; full dense sync required.")
    if count < 0 or count > int(delta_buffers.max_entries):
        raise AnchorFullSyncRequired(f"DeltaBuffers invalid count={count} > cap={delta_buffers.max_entries} for {name!r}.")
    if count == 0:
        return None
    idx64 = delta_buffers.idx_i32[:count].to(dtype=torch.int64).contiguous()
    vals = delta_buffers.val_u16[:count].contiguous()
    total_n = 1
    for d in shape:
        total_n *= int(d)
    return MilesBF16SparseDelta(str(name), tuple(int(d) for d in shape), idx64, vals, int(delta_mode), total_n)


def pack_bf16_delta_or_dense_fallback(
    name: str,
    weight: torch.Tensor,
    delta_buffers: DeltaBuffers,
    *,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    allow_dense_fallback: bool = False,
) -> tuple[str, Any]:
    """Return `('sparse', packet)` / `('empty', None)` or `('dense', weight)` on overflow."""
    try:
        pkt = pack_bf16_delta_from_buffers(name, tuple(weight.shape), delta_buffers, delta_mode=delta_mode)
    except AnchorFullSyncRequired:
        if not allow_dense_fallback:
            raise
        return "dense", weight.detach().contiguous().clone()
    return ("empty", None) if pkt is None else ("sparse", pkt)


def apply_bf16_sparse_delta_inplace(
    dst_weight: torch.Tensor,
    delta: MilesBF16SparseDelta,
    *,
    weight_version: int | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> None:
    """Apply `MilesBF16SparseDelta` strictly in-place preserving `dst_weight.data_ptr()`."""
    if dst_weight.dtype != torch.bfloat16 or not dst_weight.is_contiguous():
        raise ValueError("BF16 sparse scatter requires contiguous bfloat16 destination weight.")
    if tuple(int(d) for d in dst_weight.shape) != delta.shape:
        raise ValueError(f"Destination shape {tuple(dst_weight.shape)} != delta shape {delta.shape}.")
    ptr_before = int(dst_weight.data_ptr())
    flat_i16 = dst_weight.view(torch.int16).reshape(-1)
    idx = delta.indices_i64.to(device=dst_weight.device, dtype=torch.int64)
    vals_i16 = delta.values_u16.to(device=dst_weight.device, dtype=torch.uint16).view(torch.int16)
    if delta.delta_mode == DELTA_MODE_XOR_U16:
        cur = flat_i16.index_select(0, idx)
        flat_i16.index_copy_(0, idx, cur ^ vals_i16)
    elif delta.delta_mode == DELTA_MODE_OVERWRITE_U16:
        flat_i16.index_copy_(0, idx, vals_i16)
    else:
        raise ValueError(f"Unsupported delta_mode={delta.delta_mode}.")
    if int(dst_weight.data_ptr()) != ptr_before:
        raise RuntimeError("Destination weight data_ptr shifted during in-place BF16 scatter.")
    notify_post_inplace_sync(post_inplace_sync_hooks, weight_version, {delta.name: dst_weight})


def pack_split_mxfp8_delta(
    name: str,
    tensor: SplitMXFP8Tensor,
    data_dirty_mask: torch.Tensor,
    scale_dirty_mask: torch.Tensor,
    *,
    fp8_dtype_tag: str = "e4m3fn",
) -> SplitMXFP8CarryDelta | None:
    """Reuse `emit_split_mxfp8_delta_from_masks` (`32x32 -> 1x32`) with `0 B` empty short-circuit."""
    validate_fp8_dtype_tag(fp8_dtype_tag)
    delta = emit_split_mxfp8_delta_from_masks(name, tensor, data_dirty_mask, scale_dirty_mask, fp8_dtype_tag=fp8_dtype_tag)
    if delta.data_indices.numel() == 0 and delta.scale_indices.numel() == 0:
        return None
    return delta


def apply_split_mxfp8_delta_inplace(
    layer: Any,
    delta: SplitMXFP8CarryDelta,
    *,
    mxfp8_backend: str = "triton",
    weight_version: int | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> bool:
    """Apply `SplitMXFP8CarryDelta` in-place; refresh derived scale iff `scale_indices` non-empty."""
    bk = str(mxfp8_backend).strip().lower()
    if bk == "flashinfer_trtllm" or hasattr(layer, "weight_scale_inv_shuffled"):
        raise ValueError("Refusing in-place MXFP8 scatter on flashinfer_trtllm / shuffled scale layout.")
    w = getattr(layer, "weight", None)
    sc = getattr(layer, "weight_scale_inv", None)
    if not isinstance(w, torch.Tensor) or not isinstance(sc, torch.Tensor):
        raise ValueError("MXFP8 destination layer must expose tensor weight and weight_scale_inv.")
    if not w.is_contiguous() or not sc.is_contiguous():
        raise ValueError("MXFP8 destination weight and weight_scale_inv must be contiguous for zero-copy scatter.")
    w_ptr, s_ptr = int(w.data_ptr()), int(sc.data_ptr())
    apply_split_mxfp8_carry_delta(
        w, sc, delta, weight_version=weight_version, post_inplace_sync_hooks=post_inplace_sync_hooks
    )
    if int(w.data_ptr()) != w_ptr or int(sc.data_ptr()) != s_ptr:
        raise RuntimeError("Destination MXFP8 data_ptr shifted during in-place scatter.")
    if bk in _SCALE_REFRESH_BACKENDS and delta.scale_indices.numel() > 0:
        q_meth = getattr(layer, "quant_method", None)
        proc = getattr(q_meth, "_process_mxfp8_linear_weight_scale", None)
        if not callable(proc):
            raise ValueError(f"mxfp8_backend={bk!r} requires callable quant_method._process_mxfp8_linear_weight_scale.")
        proc(layer)
        return True
    return False


class MilesDeltaBridge:
    """Lifecycle manager implementing monotonic epochs, SHA-256/BLAKE3 checks, and post-sync hooks."""

    def __init__(
        self,
        transport: MilesDeltaTransportCallback,
        *,
        verify_weights_sha256: bool = True,
        on_finalize_checksum_probe: Callable[[int, str, str], None] | None = None,
        on_logprob_error_bound_probe: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
        audit_every_n_steps: int = 0,
        max_commit_retries: int = 2,
        retry_backoff_s: float = 0.01,
        checksum_provider: WeightChecksumProvider | None = None,
        branch_tag: str = "main",
        layout_sig_u64: int = 0,
        post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
    ) -> None:
        self.transport = transport
        self.verify_weights_sha256 = bool(verify_weights_sha256)
        self.on_finalize_checksum_probe = on_finalize_checksum_probe
        self.on_logprob_error_bound_probe = on_logprob_error_bound_probe
        self.audit_every_n_steps = max(0, int(audit_every_n_steps))
        self.max_commit_retries = max(0, int(max_commit_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self.checksum_provider = resolve_weight_checksum_provider(transport, provider=checksum_provider)
        self.branch_tag = str(branch_tag).strip()
        self.layout_sig_u64 = int(layout_sig_u64)
        self.post_inplace_sync_hooks: list[Callable[[int, Mapping[str, torch.Tensor]], None]] = list(
            post_inplace_sync_hooks or ()
        )
        self.host_snapshot_bytes: int = 0
        self.last_applied_epoch: int = 0
        self.last_weight_version: int = -1
        self.invalidated: bool = False
        self.quarantined: bool = False
        self.bytes_sent_total: int = 0
        self.empty_short_circuits: int = 0
        self.ignored_stale_versions: int = 0
        self.commit_retry_count: int = 0
        self._active_epoch: int | None = None

    def telemetry_snapshot(self) -> dict[str, Any]:
        return {
            "host_snapshot_bytes": int(self.host_snapshot_bytes),
            "checksum_algorithm": self.checksum_provider.algorithm,
            "cache_salt": format_vllm_cache_salt(self.branch_tag, max(0, self.last_weight_version), self.layout_sig_u64),
            "last_applied_epoch": self.last_applied_epoch,
            "last_weight_version": self.last_weight_version,
            "bytes_sent_total": self.bytes_sent_total,
            "quarantined": self.quarantined,
        }

    def _require_not_quarantined(self) -> None:
        if self.quarantined or self.invalidated:
            raise RuntimeError("worker is quarantined/invalidated; full reload required")

    def reset_after_full_reload(self) -> None:
        """Clear quarantine/invalidation state after an out-of-band full weight reload."""
        self.invalidated = False
        self.quarantined = False
        self._active_epoch = None

    def begin_weight_update(self, sync_epoch: int | None) -> int:
        self._require_not_quarantined()
        epoch = validate_sync_epoch_and_digest(sync_epoch, self.last_applied_epoch, require_sha256=False)
        self._active_epoch = epoch
        return epoch

    def send_bf16_from_buffers(
        self,
        name: str,
        shape: tuple[int, ...],
        delta_buffers: DeltaBuffers,
        *,
        delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    ) -> int:
        self._require_not_quarantined()
        if self._active_epoch is None:
            raise RuntimeError("Call begin_weight_update(sync_epoch) before sending deltas.")
        pkt = pack_bf16_delta_from_buffers(name, shape, delta_buffers, delta_mode=delta_mode)
        if pkt is None:
            self.empty_short_circuits += 1
            return 0
        self.transport.send_sparse_packet(self._active_epoch, name, pkt)
        nb = pkt.payload_bytes()
        self.bytes_sent_total += nb
        return nb

    def send_split_mxfp8_from_masks(
        self,
        name: str,
        tensor: SplitMXFP8Tensor,
        data_dirty_mask: torch.Tensor,
        scale_dirty_mask: torch.Tensor,
        *,
        fp8_dtype_tag: str = "e4m3fn",
    ) -> int:
        self._require_not_quarantined()
        if self._active_epoch is None:
            raise RuntimeError("Call begin_weight_update(sync_epoch) before sending deltas.")
        pkt = pack_split_mxfp8_delta(name, tensor, data_dirty_mask, scale_dirty_mask, fp8_dtype_tag=fp8_dtype_tag)
        if pkt is None:
            self.empty_short_circuits += 1
            return 0
        self.transport.send_sparse_packet(self._active_epoch, name, pkt)
        nb = pkt.payload_bytes()
        self.bytes_sent_total += nb
        return nb

    def _commit_with_backoff(self, epoch: int, digest: str) -> None:
        for attempt in range(self.max_commit_retries + 1):
            try:
                self.transport.commit_epoch(epoch, digest)
                return
            except Exception:
                if attempt >= self.max_commit_retries:
                    raise
                self.commit_retry_count += 1
                if self.retry_backoff_s > 0.0:
                    time.sleep(self.retry_backoff_s * (2**attempt))

    def audit_rollout_weights_sha256(
        self,
        step_num: int,
        train_weights: Mapping[str, torch.Tensor],
        rollout_weights: Mapping[str, torch.Tensor],
        *,
        force: bool = False,
    ) -> bool:
        """Periodic fail-closed rollout checksum patrol; quarantines bridge on mismatch."""
        if not force and (self.audit_every_n_steps <= 0 or (int(step_num) % self.audit_every_n_steps) != 0):
            return True
        exp_sha = self.checksum_provider.compute_digest(train_weights)
        act_sha = self.checksum_provider.compute_digest(rollout_weights)
        if exp_sha != act_sha:
            self.invalidated = True
            self.quarantined = True
            raise RuntimeError(
                f"Rollout weights_sha256 audit mismatch at step {step_num}: "
                f"{exp_sha[:16]} != {act_sha[:16]} (worker quarantined)."
            )
        return True

    def finish_weight_update(
        self,
        train_weights: Mapping[str, torch.Tensor] | None = None,
        infer_weights: Mapping[str, torch.Tensor] | None = None,
        *,
        weight_version: int | None = None,
        expected_sha256: str | None = None,
        actual_sha256: str | None = None,
        train_logprobs: torch.Tensor | None = None,
        rollout_logprobs: torch.Tensor | None = None,
    ) -> int:
        """Alias delegating to idempotent `end_weight_update(weight_version=...)`."""
        return self.end_weight_update(
            train_weights, infer_weights, weight_version=weight_version,
            expected_sha256=expected_sha256, actual_sha256=actual_sha256,
            train_logprobs=train_logprobs, rollout_logprobs=rollout_logprobs,
        )

    def end_weight_update(
        self,
        train_weights: Mapping[str, torch.Tensor] | None = None,
        infer_weights: Mapping[str, torch.Tensor] | None = None,
        *,
        weight_version: int | None = None,
        expected_sha256: str | None = None,
        actual_sha256: str | None = None,
        train_logprobs: torch.Tensor | None = None,
        rollout_logprobs: torch.Tensor | None = None,
    ) -> int:
        self._require_not_quarantined()
        if weight_version is not None:
            if isinstance(weight_version, bool) or int(weight_version) < 0:
                raise ValueError(f"weight_version must be a non-negative int, got {weight_version!r}.")
            wv = int(weight_version)
            if wv < self.last_weight_version:
                self.ignored_stale_versions += 1
                return self.last_weight_version
            if wv == self.last_weight_version and self._active_epoch is None:
                self.ignored_stale_versions += 1
                return self.last_weight_version
        if self._active_epoch is None:
            raise RuntimeError("No active weight update epoch to finalize.")
        epoch = self._active_epoch
        exp_sha = expected_sha256 if expected_sha256 is not None else (
            self.checksum_provider.compute_digest(train_weights) if train_weights is not None else None
        )
        act_sha = actual_sha256 if actual_sha256 is not None else (
            self.checksum_provider.compute_digest(infer_weights) if infer_weights is not None else None
        )
        try:
            validate_sync_epoch_and_digest(
                epoch, self.last_applied_epoch,
                expected_sha256=exp_sha, actual_sha256=act_sha,
                require_sha256=self.verify_weights_sha256,
            )
        except Exception:
            self.invalidated = True
            self.quarantined = True
            self._active_epoch = None
            raise
        if self.on_finalize_checksum_probe is not None and exp_sha is not None and act_sha is not None:
            self.on_finalize_checksum_probe(epoch, exp_sha, act_sha)
        if self.on_logprob_error_bound_probe is not None and train_logprobs is not None and rollout_logprobs is not None:
            self.on_logprob_error_bound_probe(epoch, train_logprobs, rollout_logprobs)
        self._commit_with_backoff(epoch, str(exp_sha or ""))
        self.last_applied_epoch = epoch
        self.last_weight_version = max(self.last_weight_version, int(weight_version) if weight_version is not None else epoch)
        self._active_epoch = None
        notify_post_inplace_sync(self.post_inplace_sync_hooks, self.last_weight_version, infer_weights or {})
        return epoch


def build_miles_delta_protocol(transport: MilesDeltaTransportCallback, **kwargs: Any) -> MilesDeltaBridge:
    """Entrypoint factory referenced by `--custom-weight-transfer-protocol-path`."""
    return MilesDeltaBridge(transport, **kwargs)
