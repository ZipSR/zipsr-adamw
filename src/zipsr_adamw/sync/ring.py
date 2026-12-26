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
"""Versioned delta ring buffer and CTRL-EPLB `SliceGuardTable` fencing."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from .delta_math import (
    _VALID_DELTA_MODES,
    CHECKPOINT_LAYOUT,
    DELTA_MODE_SIGNED_ULP_MOD16,
    SCHEMA_VER_ZDR_V3,
    SLICE_GUARD_FENCED,
    SLICE_GUARD_OPEN,
    AnchorFullSyncRequired,
    CoalescedSignedDeltaResult,
    DeltaRecord,
    SparseTensorDelta,
    _fnv1a64_hex,
    _validate_index_bounds,
    _validate_sparse_pair,
    _validate_target_bf16_contig,
    apply_signed_ulp_delta_inplace,
    apply_xor_delta_inplace,
    check_sparse_plannable,
    coalesce_signed_delta_patches,
    compute_layout_signature,
    invert_sparse_delta,
)


@dataclass(frozen=True)
class ExpertSliceGuard:
    """Immutable per-slice CTRL-EPLB guard matching `formal/AsyncDeltaSync.tla` (`LSI`)."""

    slice_key: str
    layer_name: str
    logical_expert_id: int
    physical_slot_id: int
    slice_offset: int
    slice_numel: int
    epoch_token: int
    data_ptr: int
    state: str = SLICE_GUARD_OPEN

    def __post_init__(self) -> None:
        if self.state not in (SLICE_GUARD_OPEN, SLICE_GUARD_FENCED):
            raise ValueError(
                f"Invalid slice guard state {self.state!r}; expected 'open' or 'fenced'."
            )
        if int(self.epoch_token) < 0:
            raise ValueError(f"epoch_token must be >= 0, got {self.epoch_token}.")
        if int(self.physical_slot_id) < 0:
            raise ValueError(f"physical_slot_id must be >= 0, got {self.physical_slot_id}.")
        if int(self.data_ptr) < 0:
            raise ValueError(f"data_ptr must be >= 0, got {self.data_ptr}.")
        if int(self.slice_offset) < 0 or int(self.slice_numel) < 0:
            raise ValueError(
                f"slice_offset/slice_numel must be >= 0, got ({self.slice_offset}, {self.slice_numel})."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_key": str(self.slice_key),
            "layer_name": str(self.layer_name),
            "logical_expert_id": int(self.logical_expert_id),
            "physical_slot_id": int(self.physical_slot_id),
            "slice_offset": int(self.slice_offset),
            "slice_numel": int(self.slice_numel),
            "epoch_token": int(self.epoch_token),
            "data_ptr": int(self.data_ptr),
            "state": str(self.state),
        }


class _LockedSliceApplyContext:
    """Atomic validate-then-apply context manager holding `SliceGuardTable._lock`."""

    def __init__(
        self,
        table: SliceGuardTable,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
    ) -> None:
        self._table = table
        self._slice_key = str(slice_key)
        self._epoch_token = int(epoch_token)
        self._physical_slot_id = int(physical_slot_id)
        self._data_ptr = int(data_ptr)
        self._from_ver = int(from_ver)
        self._to_ver = int(to_ver)
        self._guard: ExpertSliceGuard | None = None

    def __enter__(self) -> ExpertSliceGuard:
        self._table._lock.acquire()
        try:
            self._guard = self._table.validate_slice_delta(
                self._slice_key,
                epoch_token=self._epoch_token,
                physical_slot_id=self._physical_slot_id,
                data_ptr=self._data_ptr,
                from_ver=self._from_ver,
                to_ver=self._to_ver,
                advance=False,
            )
            return self._guard
        except BaseException:
            self._table._lock.release()
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self._table._slice_vers[self._slice_key] = self._to_ver
        finally:
            self._table._lock.release()


class SliceGuardTable:
    """Thread-safe per-slice EPLB fence & epoch registry (`SetGuard` / `LinearizableSliceInvariant`).

    Caller-lock contract: for atomic validate-then-apply on a live tensor buffer, wrap
    the mutation inside `with table.locked_slice_apply(...):` so `_lock` spans both the
    guard check and the in-place write before `_slice_vers` advances.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._guards: dict[str, ExpertSliceGuard] = {}
        self._slice_vers: dict[str, int] = {}

    def _assert_disjoint_locked(
        self, slice_key: str, *, physical_slot_id: int, data_ptr: int
    ) -> None:
        ver = self._slice_vers.get(slice_key, 0)
        for other_key, other in self._guards.items():
            if other_key == slice_key:
                continue
            if physical_slot_id == other.physical_slot_id:
                raise AnchorFullSyncRequired(
                    f"physical_slot_collision:{slice_key}={physical_slot_id}=={other_key}",
                    worker_ver=ver,
                    target_ver=ver,
                )
            if data_ptr != 0 and data_ptr == other.data_ptr:
                raise AnchorFullSyncRequired(
                    f"data_ptr_collision:{slice_key}={data_ptr}=={other_key}",
                    worker_ver=ver,
                    target_ver=ver,
                )

    def register_slice(
        self,
        slice_key: str,
        *,
        layer_name: str,
        logical_expert_id: int,
        physical_slot_id: int,
        slice_offset: int,
        slice_numel: int,
        epoch_token: int = 0,
        data_ptr: int = 0,
        state: str = SLICE_GUARD_OPEN,
        slice_ver: int = 0,
    ) -> ExpertSliceGuard:
        """Register a new per-slice guard descriptor (fail-closed if already registered)."""
        guard = ExpertSliceGuard(
            slice_key=str(slice_key),
            layer_name=str(layer_name),
            logical_expert_id=int(logical_expert_id),
            physical_slot_id=int(physical_slot_id),
            slice_offset=int(slice_offset),
            slice_numel=int(slice_numel),
            epoch_token=int(epoch_token),
            data_ptr=int(data_ptr),
            state=str(state),
        )
        if int(slice_ver) < 0:
            raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
        with self._lock:
            if guard.slice_key in self._guards:
                raise ValueError(
                    f"Slice guard {guard.slice_key!r} is already registered; "
                    "use set_guard() with a strictly higher epoch_token to mutate."
                )
            self._assert_disjoint_locked(
                guard.slice_key,
                physical_slot_id=guard.physical_slot_id,
                data_ptr=guard.data_ptr,
            )
            self._guards[guard.slice_key] = guard
            self._slice_vers[guard.slice_key] = int(slice_ver)
            return guard

    def get_guard(self, slice_key: str) -> ExpertSliceGuard | None:
        with self._lock:
            return self._guards.get(str(slice_key))

    def get_slice_ver(self, slice_key: str) -> int | None:
        with self._lock:
            return self._slice_vers.get(str(slice_key))

    def snapshot_guards(self) -> tuple[ExpertSliceGuard, ...]:
        with self._lock:
            return tuple(self._guards[k] for k in sorted(self._guards))

    def set_guard(
        self,
        slice_key: str,
        epoch_token: int,
        *,
        physical_slot_id: int,
        data_ptr: int,
        fenced: bool = True,
        layer_name: str | None = None,
        logical_expert_id: int | None = None,
        slice_offset: int | None = None,
        slice_numel: int | None = None,
        slice_ver: int | None = None,
    ) -> ExpertSliceGuard:
        """Install/bump a per-slice guard (`SetGuard(slice_key, epoch_token)`), fail-closed on replay."""
        key = str(slice_key)
        tok = int(epoch_token)
        slot_id = int(physical_slot_id)
        ptr = int(data_ptr)
        if tok < 0:
            raise ValueError(f"epoch_token must be >= 0, got {epoch_token}.")
        if slot_id < 0:
            raise ValueError(f"physical_slot_id must be >= 0, got {physical_slot_id}.")
        if ptr < 0:
            raise ValueError(f"data_ptr must be >= 0, got {data_ptr}.")
        if slice_ver is not None and int(slice_ver) < 0:
            raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
        with self._lock:
            prev = self._guards.get(key)
            cur_ver = self._slice_vers.get(key, 0)
            if prev is not None and tok < prev.epoch_token:
                raise AnchorFullSyncRequired(
                    f"stale_epoch_token:{key}:{tok}<{prev.epoch_token}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if prev is not None and prev.state == SLICE_GUARD_FENCED and not fenced:
                raise AnchorFullSyncRequired(
                    f"cannot_reopen_fenced_via_set_guard:{key};use_release_guard",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and (slot_id != prev.physical_slot_id or ptr != prev.data_ptr)
                and tok <= prev.epoch_token
            ):
                raise AnchorFullSyncRequired(
                    f"replayed_epoch_token_mutation:{key}:{tok}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and prev.state == SLICE_GUARD_OPEN
                and fenced
                and tok <= prev.epoch_token
            ):
                raise AnchorFullSyncRequired(
                    f"replayed_epoch_token_on_fence:{key}:{tok}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and (slot_id != prev.physical_slot_id or ptr != prev.data_ptr)
                and not fenced
            ):
                raise AnchorFullSyncRequired(
                    f"unfence_slot_mutation_forbidden:{key}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if (
                prev is not None
                and slice_ver is not None
                and int(slice_ver) < cur_ver
                and tok <= prev.epoch_token
            ):
                raise AnchorFullSyncRequired(
                    f"slice_ver_rewind:{key}:{slice_ver}<{cur_ver}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            self._assert_disjoint_locked(key, physical_slot_id=slot_id, data_ptr=ptr)
            ln = (
                str(layer_name)
                if layer_name is not None
                else (prev.layer_name if prev is not None else key)
            )
            le = (
                int(logical_expert_id)
                if logical_expert_id is not None
                else (prev.logical_expert_id if prev is not None else 0)
            )
            so = (
                int(slice_offset)
                if slice_offset is not None
                else (prev.slice_offset if prev is not None else 0)
            )
            sn = (
                int(slice_numel)
                if slice_numel is not None
                else (prev.slice_numel if prev is not None else 0)
            )
            guard = ExpertSliceGuard(
                slice_key=key,
                layer_name=ln,
                logical_expert_id=le,
                physical_slot_id=slot_id,
                slice_offset=so,
                slice_numel=sn,
                epoch_token=tok,
                data_ptr=ptr,
                state=SLICE_GUARD_FENCED if fenced else SLICE_GUARD_OPEN,
            )
            self._guards[key] = guard
            if slice_ver is not None:
                self._slice_vers[key] = int(slice_ver)
            elif key not in self._slice_vers:
                self._slice_vers[key] = 0
            return guard

    def release_guard(
        self,
        slice_key: str,
        epoch_token: int,
        *,
        physical_slot_id: int | None = None,
        data_ptr: int | None = None,
        slice_ver: int | None = None,
    ) -> ExpertSliceGuard:
        """Open a fenced slice guard after authoritative resync matching `epoch_token`."""
        key = str(slice_key)
        tok = int(epoch_token)
        with self._lock:
            prev = self._guards.get(key)
            if prev is None:
                raise AnchorFullSyncRequired(f"unknown_slice_guard:{key}")
            cur_ver = self._slice_vers.get(key, 0)
            if prev.state != SLICE_GUARD_FENCED:
                raise AnchorFullSyncRequired(
                    f"slice_not_fenced:{key}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if tok != prev.epoch_token:
                raise AnchorFullSyncRequired(
                    f"epoch_token_mismatch_on_release:{key}:{tok}!={prev.epoch_token}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if physical_slot_id is not None and int(physical_slot_id) != prev.physical_slot_id:
                raise AnchorFullSyncRequired(
                    f"slot_mutation_on_release_forbidden:{key}:{physical_slot_id}!={prev.physical_slot_id}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if data_ptr is not None and int(data_ptr) != prev.data_ptr:
                raise AnchorFullSyncRequired(
                    f"data_ptr_mutation_on_release_forbidden:{key}:{data_ptr}!={prev.data_ptr}",
                    worker_ver=cur_ver,
                    target_ver=cur_ver,
                )
            if slice_ver is not None:
                sv = int(slice_ver)
                if sv < 0:
                    raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
                if sv < cur_ver:
                    raise AnchorFullSyncRequired(
                        f"slice_ver_rewind_on_release:{key}:{sv}<{cur_ver}",
                        worker_ver=cur_ver,
                        target_ver=cur_ver,
                    )
            slot_id = prev.physical_slot_id
            ptr = prev.data_ptr
            self._assert_disjoint_locked(key, physical_slot_id=slot_id, data_ptr=ptr)
            guard = ExpertSliceGuard(
                slice_key=key,
                layer_name=prev.layer_name,
                logical_expert_id=prev.logical_expert_id,
                physical_slot_id=slot_id,
                slice_offset=prev.slice_offset,
                slice_numel=prev.slice_numel,
                epoch_token=prev.epoch_token,
                data_ptr=ptr,
                state=SLICE_GUARD_OPEN,
            )
            self._guards[key] = guard
            if slice_ver is not None:
                self._slice_vers[key] = int(slice_ver)
            return guard

    def compute_layout_signature_v3(
        self,
        layer_names: Iterable[str] | None = None,
        *,
        moe_backend: str | None = None,
        w13_layout_tag: str = "canonical_gate_up",
        process_weights_applied: bool = False,
        slice_keys: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Compute backward-compatible `zdr_layout_v3` signature with per-slice EPLB guards."""
        with self._lock:
            if slice_keys is None:
                keys = sorted(self._guards)
            else:
                keys = sorted({str(k) for k in slice_keys})
                missing = [k for k in keys if k not in self._guards]
                if missing:
                    raise AnchorFullSyncRequired(f"missing_slice_guard:{missing[0]}")
            guard_entries = [self._guards[k].to_dict() for k in keys]
            names = (
                layer_names if layer_names is not None else (g["layer_name"] for g in guard_entries)
            )
            base_sig = compute_layout_signature(
                names,
                moe_backend=moe_backend,
                w13_layout_tag=w13_layout_tag,
                process_weights_applied=process_weights_applied,
            )
            slice_digest_items = [
                (
                    f"{g['slice_key']}:{g['layer_name']}:{g['logical_expert_id']}:"
                    f"{g['physical_slot_id']}:{g['slice_offset']}:{g['slice_numel']}:"
                    f"{g['epoch_token']}:{g['data_ptr']}:{g['state']}"
                )
                for g in guard_entries
            ]
            base_sig["schema_ver"] = SCHEMA_VER_ZDR_V3
            base_sig["slice_guards"] = guard_entries
            base_sig["slice_table_hash"] = _fnv1a64_hex(slice_digest_items)
            return base_sig

    def validate_slice_delta(
        self,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
        advance: bool = True,
    ) -> ExpertSliceGuard:
        """Validate a per-slice delta BEFORE mutation; raises `AnchorFullSyncRequired` on violation."""
        key = str(slice_key)
        tok = int(epoch_token)
        slot_id = int(physical_slot_id)
        ptr = int(data_ptr)
        fv = int(from_ver)
        tv = int(to_ver)
        with self._lock:
            guard = self._guards.get(key)
            if guard is None:
                raise AnchorFullSyncRequired(
                    f"missing_slice_guard:{key}", worker_ver=fv, target_ver=tv
                )
            cur_ver = self._slice_vers.get(key, 0)
            if guard.state != SLICE_GUARD_OPEN:
                raise AnchorFullSyncRequired(
                    f"slice_fenced:{key}", worker_ver=cur_ver, target_ver=tv
                )
            if tok != guard.epoch_token:
                reason = (
                    f"stale_epoch:{key}:{tok}<{guard.epoch_token}"
                    if tok < guard.epoch_token
                    else f"future_epoch:{key}:{tok}>{guard.epoch_token}"
                )
                raise AnchorFullSyncRequired(reason, worker_ver=cur_ver, target_ver=tv)
            if slot_id != guard.physical_slot_id:
                raise AnchorFullSyncRequired(
                    f"physical_slot_drift:{key}:{slot_id}!={guard.physical_slot_id}",
                    worker_ver=cur_ver,
                    target_ver=tv,
                )
            if ptr != guard.data_ptr:
                raise AnchorFullSyncRequired(
                    f"data_ptr_drift:{key}:{ptr}!={guard.data_ptr}",
                    worker_ver=cur_ver,
                    target_ver=tv,
                )
            if fv != cur_ver or tv <= fv:
                raise AnchorFullSyncRequired(
                    f"non_contiguous_slice_ver:{key}:from={fv},to={tv},cur={cur_ver}",
                    worker_ver=cur_ver,
                    target_ver=tv,
                )
            if advance:
                self._slice_vers[key] = tv
            return guard

    def locked_slice_apply(
        self,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
    ) -> _LockedSliceApplyContext:
        """Return a context manager holding `_lock` across validate, mutation, and version advance."""
        return _LockedSliceApplyContext(
            self,
            slice_key,
            epoch_token=epoch_token,
            physical_slot_id=physical_slot_id,
            data_ptr=data_ptr,
            from_ver=from_ver,
            to_ver=to_ver,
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
