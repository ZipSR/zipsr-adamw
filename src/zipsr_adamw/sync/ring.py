# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Versioned delta ring buffer and CTRL-EPLB `SliceGuardTable` fencing."""
from __future__ import annotations
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any
import torch
from .delta_math import (
    _VALID_DELTA_MODES,
    CHECKPOINT_LAYOUT,
    DELTA_MODE_SIGNED_ULP_MOD16,
    AnchorFullSyncRequired,
    CoalescedSignedDeltaResult,
    DeltaRecord,
    SparseTensorDelta,
    _validate_index_bounds,
    _validate_sparse_pair,
    _validate_target_bf16_contig,
    apply_signed_ulp_delta_inplace,
    apply_xor_delta_inplace,
    check_sparse_plannable,
    coalesce_signed_delta_patches,
    invert_sparse_delta,
)
from .ring_slice_table import (
    ExpertSliceGuard,  # noqa: F401
    SliceGuardTable,  # noqa: F401
    _LockedSliceApplyContext,  # noqa: F401
)

class VersionedDeltaRing:
    """Bounded FIFO delta ring enforcing `AsyncDeltaSync.tla` contiguity and anchor fallback."""
    def __init__(self, capacity: int) -> None:
        cap = int(capacity)
        if cap <= 0:
            raise ValueError(f"ring capacity must be >= 1, got {capacity}")
        self.capacity = cap
        self.train_ver: int = 0
        self._ring: deque[DeltaRecord] = deque()
    def push(
        self,
        patches: Iterable[SparseTensorDelta],
        *,
        overflow: bool = False,
        from_ver: int | None = None,
        to_ver: int | None = None,
        clone: bool = True,
        layout_signature: Mapping[str, Any] | None = None,
    ) -> DeltaRecord:
        """Append `[train_ver -> train_ver + 1]` and evict records outside `capacity`."""
        fv = self.train_ver if from_ver is None else int(from_ver)
        tv = (fv + 1) if to_ver is None else int(to_ver)
        if fv != self.train_ver or tv != fv + 1:
            raise ValueError(
                f"Non-contiguous trainer delta push [{fv} -> {tv}] at train_ver={self.train_ver}."
            )
        stored: list[SparseTensorDelta] = []
        for p in patches:
            if p.delta_mode not in _VALID_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={p.delta_mode} for {p.name!r}")
            _validate_sparse_pair(
                p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16
            )
            idx_s = p.indices_i32.detach().clone() if clone else p.indices_i32.detach()
            val_s = p.values_u16.detach().clone() if clone else p.values_u16.detach()
            stored.append(SparseTensorDelta(p.name, idx_s, val_s, int(p.delta_mode)))
        sig_copy = dict(layout_signature) if layout_signature is not None else None
        rec = DeltaRecord(
            from_ver=fv,
            to_ver=tv,
            patches=tuple(stored),
            overflow=bool(overflow),
            layout_signature=sig_copy,
        )
        self.train_ver = tv
        self._ring.append(rec)
        # Retain records with d.from_ver + capacity >= train_ver (AsyncDeltaSync.tla L67).
        while self._ring and (self._ring[0].from_ver + self.capacity) < self.train_ver:
            self._ring.popleft()
        return rec
    def retained_records(self) -> tuple[DeltaRecord, ...]:
        return tuple(self._ring)
    def plan_sync(
        self,
        worker_ver: int,
        *,
        layout: str = CHECKPOINT_LAYOUT,
        moe_backend: str | None = None,
        is_moe: bool = False,
        use_load_plan: bool = True,
        model: Any | None = None,
    ) -> tuple[str, tuple[DeltaRecord, ...]]:
        """Return `("noop" | "sparse_deltas" | "anchor_full_sync", records)`."""
        wv = int(worker_ver)
        if wv > self.train_ver:
            return "anchor_full_sync", ()
        if wv == self.train_ver:
            return "noop", ()
        ok, _reason = check_sparse_plannable(
            moe_backend,
            is_moe=is_moe,
            layout=layout,
            use_load_plan=use_load_plan,
            model=model,
        )
        if not ok:
            return "anchor_full_sync", ()
        if not self._ring or self._ring[0].from_ver > wv:
            return "anchor_full_sync", ()
        seq: list[DeltaRecord] = []
        cursor = wv
        for rec in self._ring:
            if rec.from_ver < cursor:
                continue
            if rec.from_ver != cursor or rec.overflow:
                return "anchor_full_sync", ()
            seq.append(rec)
            cursor = rec.to_ver
        if cursor != self.train_ver:
            return "anchor_full_sync", ()
        return "sparse_deltas", tuple(seq)
    def _collect_contiguous_span(self, v_from: int, v_to: int) -> tuple[DeltaRecord, ...]:
        vf = int(v_from)
        vt = int(v_to)
        if vf < 0 or vt < 0 or vf > vt or vt > self.train_ver:
            raise ValueError(
                f"Invalid delta ring version span [{vf}, {vt}] for train_ver={self.train_ver}."
            )
        if vf == vt:
            return ()
        if not self._ring or self._ring[0].from_ver > vf:
            raise AnchorFullSyncRequired("ring_evicted", worker_ver=vf, target_ver=vt)
        seq: list[DeltaRecord] = []
        cursor = vf
        for rec in self._ring:
            if rec.from_ver < cursor:
                continue
            if rec.to_ver > vt:
                break
            if rec.from_ver != cursor or rec.overflow:
                raise AnchorFullSyncRequired(
                    "ring_gap_or_overflow", worker_ver=cursor, target_ver=vt
                )
            seq.append(rec)
            cursor = rec.to_ver
        if cursor != vt:
            raise AnchorFullSyncRequired("ring_incomplete", worker_ver=cursor, target_ver=vt)
        return tuple(seq)
    def rollback_to(
        self,
        target_version: int,
        *,
        current_version: int | None = None,
        target_params: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[SparseTensorDelta, ...]:
        """Return reverse-ordered inverse patches rolling `current_version -> target_version`."""
        cur_v = self.train_ver if current_version is None else int(current_version)
        tgt_v = int(target_version)
        if tgt_v < 0 or cur_v < 0 or tgt_v > cur_v or cur_v > self.train_ver:
            raise ValueError(
                f"Invalid rollback request [{cur_v} -> {tgt_v}] for train_ver={self.train_ver}."
            )
        if tgt_v == cur_v:
            return ()
        span = self._collect_contiguous_span(tgt_v, cur_v)
        inv_patches: list[SparseTensorDelta] = []
        for rec in reversed(span):
            for p in reversed(rec.patches):
                inv_patches.append(invert_sparse_delta(p))
        if target_params is not None:
            for p in inv_patches:
                if p.name not in target_params:
                    raise KeyError(f"Missing target parameter {p.name!r} for rollback.")
                _validate_target_bf16_contig(target_params[p.name], p.name)
                _validate_index_bounds(p.indices_i32, target_params[p.name].numel(), p.name)
            for p in inv_patches:
                tgt = target_params[p.name]
                if p.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
                    apply_signed_ulp_delta_inplace(tgt, p)
                else:
                    apply_xor_delta_inplace(tgt, p)
        return tuple(inv_patches)
    def rollback(
        self,
        k: int,
        *,
        current_version: int | None = None,
        target_params: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[SparseTensorDelta, ...]:
        """Rollback `k` steps via `rollback_to(cur_v - k)` without mutating `_ring`."""
        steps = int(k)
        cur_v = self.train_ver if current_version is None else int(current_version)
        if steps < 0 or steps > cur_v:
            raise ValueError(f"Invalid rollback steps k={steps} for current_version={cur_v}.")
        return self.rollback_to(cur_v - steps, current_version=cur_v, target_params=target_params)
    def coalesce_signed_deltas(self, v_from: int, v_to: int) -> CoalescedSignedDeltaResult:
        """Merge contiguous signed Z/65536Z deltas `[v_from, v_to]` without `W_old`."""
        span = self._collect_contiguous_span(v_from, v_to)
        all_patches = [p for rec in span for p in rec.patches]
        return coalesce_signed_delta_patches(all_patches, from_ver=v_from, to_ver=v_to)
