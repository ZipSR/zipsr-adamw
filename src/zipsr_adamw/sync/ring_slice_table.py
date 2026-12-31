# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Versioned delta ring buffer and CTRL-EPLB `SliceGuardTable` fencing."""
from __future__ import annotations
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from .delta_math import (
    SCHEMA_VER_ZDR_V3,
    SLICE_GUARD_FENCED,
    SLICE_GUARD_OPEN,
    AnchorFullSyncRequired,
    _fnv1a64_hex,
    compute_layout_signature,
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
    storage_ptr: int = 0
    byte_offset: int = 0
    byte_len: int = 0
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
        if int(self.storage_ptr) < 0 or int(self.byte_offset) < 0 or int(self.byte_len) < 0:
            raise ValueError(
                f"storage_ptr/byte_offset/byte_len must be >= 0, got ({self.storage_ptr}, {self.byte_offset}, {self.byte_len})."
            )
    def to_dict(self) -> dict[str, Any]:
        out = {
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
        if self.storage_ptr != 0 or self.byte_len != 0:
            out["storage_ptr"] = int(self.storage_ptr)
            out["byte_offset"] = int(self.byte_offset)
            out["byte_len"] = int(self.byte_len)
        return out
def _ranges_overlap(off_a: int, len_a: int, off_b: int, len_b: int) -> bool:
    if len_a == 0 or len_b == 0:
        return True
    return max(off_a, off_b) < min(off_a + len_a, off_b + len_b)
def _record_device_event(sync_device: Any, record_event_fn: Callable[[], Any] | None) -> Any | None:
    if record_event_fn is not None:
        return record_event_fn()
    if sync_device is None:
        return None
    import torch

    from ..core.primitives import get_device_module

    dev = torch.device(sync_device)
    if (dev.type == "cuda" and torch.cuda.is_available()) or (
        dev.type == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available()
    ):
        get_device_module(dev).current_stream(dev).synchronize()
    return None
class _LockedSliceApplyContext:
    """Atomic validate-then-apply context manager holding non-reentrant `SliceGuardTable._lock`."""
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
        sync_device: Any = None,
        record_event_fn: Callable[[], Any] | None = None,
        defer_sync: bool = False,
    ) -> None:
        self._table = table
        self._slice_key = str(slice_key)
        self._epoch_token = int(epoch_token)
        self._physical_slot_id = int(physical_slot_id)
        self._data_ptr = int(data_ptr)
        self._from_ver = int(from_ver)
        self._to_ver = int(to_ver)
        self._sync_device = sync_device
        self._record_event_fn = record_event_fn
        self._defer_sync = bool(defer_sync)
        self._guard: ExpertSliceGuard | None = None
    def __enter__(self) -> ExpertSliceGuard:
        self._table._assert_not_reentrant_apply("locked_slice_apply")
        self._table._lock.acquire()
        self._table._apply_owner_tid = threading.get_ident()
        try:
            self._guard = self._table._validate_slice_delta_locked(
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
            self._table._apply_owner_tid = None
            self._table._lock.release()
            raise
    def _commit_exit_locked(self) -> None:
        cur = self._table._guards.get(self._slice_key)
        if cur is None or cur.state != SLICE_GUARD_OPEN or cur.epoch_token != self._epoch_token or cur.physical_slot_id != self._physical_slot_id or cur.data_ptr != self._data_ptr:
            return
        ev = _record_device_event(self._sync_device, self._record_event_fn)
        synced = True
        if ev is not None:
            if self._defer_sync:
                synced = False
            elif callable(getattr(ev, "synchronize", None)):
                ev.synchronize()
            self._table._pending_events[self._slice_key] = (ev, synced)
        self._table._slice_vers[self._slice_key] = self._to_ver
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self._commit_exit_locked()
            else:
                self._table._fence_on_apply_error_locked(self._slice_key)
        finally:
            self._table._apply_owner_tid = None
            self._table._lock.release()
class SliceGuardTable:
    """Thread-safe per-slice EPLB fence & epoch registry (`SetGuard` / `LinearizableSlice..."""
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._apply_owner_tid: int | None = None
        self._pending_events: dict[str, tuple[Any, bool]] = {}
        self._guards: dict[str, ExpertSliceGuard] = {}
        self._slice_vers: dict[str, int] = {}
    def _assert_not_reentrant_apply(self, op: str) -> None:
        if self._apply_owner_tid is not None and self._apply_owner_tid == threading.get_ident():
            raise AnchorFullSyncRequired(f"reentrant_guard_mutation_during_apply:{op}")
    def get_pending_event(self, slice_key: str) -> Any | None:
        with self._lock:
            ent = self._pending_events.get(str(slice_key))
            return None if ent is None else ent[0]
    def wait_slice_event(self, slice_key: str) -> None:
        key = str(slice_key)
        with self._lock:
            ent = self._pending_events.get(key)
            if ent is None:
                return
            ev, synced = ent
            if not synced and callable(getattr(ev, "synchronize", None)):
                ev.synchronize()
            self._pending_events[key] = (ev, True)
    def assert_slice_event_synced(self, slice_key: str) -> None:
        key = str(slice_key)
        with self._lock:
            ent = self._pending_events.get(key)
            if ent is not None and not ent[1]:
                raise AnchorFullSyncRequired(f"slice_event_unsynchronized:{key}")
    def _fence_on_apply_error_locked(self, slice_key: str) -> None:
        prev = self._guards.get(slice_key)
        if prev is None or prev.state == SLICE_GUARD_FENCED:
            return
        self._guards[slice_key] = ExpertSliceGuard(
            slice_key=prev.slice_key,
            layer_name=prev.layer_name,
            logical_expert_id=prev.logical_expert_id,
            physical_slot_id=prev.physical_slot_id,
            slice_offset=prev.slice_offset,
            slice_numel=prev.slice_numel,
            epoch_token=prev.epoch_token + 1,
            data_ptr=prev.data_ptr,
            state=SLICE_GUARD_FENCED,
            storage_ptr=prev.storage_ptr,
            byte_offset=prev.byte_offset,
            byte_len=prev.byte_len,
        )
    def _assert_disjoint_locked(
        self,
        slice_key: str,
        *,
        layer_name: str,
        physical_slot_id: int,
        data_ptr: int,
        slice_offset: int = 0,
        slice_numel: int = 0,
        storage_ptr: int = 0,
        byte_offset: int = 0,
        byte_len: int = 0,
    ) -> None:
        ver = self._slice_vers.get(slice_key, 0)
        for other_key, other in self._guards.items():
            if other_key == slice_key:
                continue
            if layer_name == other.layer_name and physical_slot_id == other.physical_slot_id:
                raise AnchorFullSyncRequired(f"physical_slot_collision:{slice_key}={physical_slot_id}=={other_key}", worker_ver=ver, target_ver=ver)
            if storage_ptr != 0 and other.storage_ptr != 0 and storage_ptr == other.storage_ptr:
                if _ranges_overlap(byte_offset, byte_len, other.byte_offset, other.byte_len):
                    raise AnchorFullSyncRequired(f"storage_range_overlap:{slice_key}=={other_key}", worker_ver=ver, target_ver=ver)
            elif data_ptr != 0 and data_ptr == other.data_ptr and _ranges_overlap(slice_offset, slice_numel, other.slice_offset, other.slice_numel):
                raise AnchorFullSyncRequired(f"data_ptr_collision:{slice_key}={data_ptr}=={other_key}", worker_ver=ver, target_ver=ver)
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
        storage_ptr: int = 0,
        byte_offset: int = 0,
        byte_len: int = 0,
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
            storage_ptr=int(storage_ptr),
            byte_offset=int(byte_offset),
            byte_len=int(byte_len),
        )
        if int(slice_ver) < 0:
            raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
        self._assert_not_reentrant_apply("register_slice")
        with self._lock:
            if guard.slice_key in self._guards:
                raise ValueError(
                    f"Slice guard {guard.slice_key!r} is already registered; "
                    "use set_guard() with a strictly higher epoch_token to mutate."
                )
            self._assert_disjoint_locked(
                guard.slice_key,
                layer_name=guard.layer_name,
                physical_slot_id=guard.physical_slot_id,
                data_ptr=guard.data_ptr,
                slice_offset=guard.slice_offset,
                slice_numel=guard.slice_numel,
                storage_ptr=guard.storage_ptr,
                byte_offset=guard.byte_offset,
                byte_len=guard.byte_len,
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
        storage_ptr: int | None = None,
        byte_offset: int | None = None,
        byte_len: int | None = None,
    ) -> ExpertSliceGuard:
        """Install/bump a per-slice guard (`SetGuard(slice_key, epoch_token)`), fail-closed on replay."""
        key, tok, slot_id, ptr = str(slice_key), int(epoch_token), int(physical_slot_id), int(data_ptr)
        if tok < 0 or slot_id < 0 or ptr < 0:
            raise ValueError(f"epoch_token/physical_slot_id/data_ptr must be >= 0, got ({tok}, {slot_id}, {ptr}).")
        if slice_ver is not None and int(slice_ver) < 0:
            raise ValueError(f"slice_ver must be >= 0, got {slice_ver}.")
        self._assert_not_reentrant_apply("set_guard")
        with self._lock:
            prev, cur_ver = self._guards.get(key), self._slice_vers.get(key, 0)
            self._check_set_guard_rules(key, prev, cur_ver, tok, slot_id, ptr, fenced, slice_ver)
            guard = ExpertSliceGuard(
                slice_key=key,
                layer_name=str(layer_name) if layer_name is not None else (prev.layer_name if prev is not None else key),
                logical_expert_id=int(logical_expert_id) if logical_expert_id is not None else (prev.logical_expert_id if prev is not None else 0),
                physical_slot_id=slot_id,
                slice_offset=int(slice_offset) if slice_offset is not None else (prev.slice_offset if prev is not None else 0),
                slice_numel=int(slice_numel) if slice_numel is not None else (prev.slice_numel if prev is not None else 0),
                epoch_token=tok,
                data_ptr=ptr,
                state=SLICE_GUARD_FENCED if fenced else SLICE_GUARD_OPEN,
                storage_ptr=int(storage_ptr) if storage_ptr is not None else (prev.storage_ptr if prev is not None else 0),
                byte_offset=int(byte_offset) if byte_offset is not None else (prev.byte_offset if prev is not None else 0),
                byte_len=int(byte_len) if byte_len is not None else (prev.byte_len if prev is not None else 0),
            )
            self._assert_disjoint_locked(key, layer_name=guard.layer_name, physical_slot_id=slot_id, data_ptr=ptr, slice_offset=guard.slice_offset, slice_numel=guard.slice_numel, storage_ptr=guard.storage_ptr, byte_offset=guard.byte_offset, byte_len=guard.byte_len)
            self._guards[key] = guard
            if slice_ver is not None:
                self._slice_vers[key] = int(slice_ver)
            elif key not in self._slice_vers:
                self._slice_vers[key] = 0
            return guard
    def _check_set_guard_rules(
        self, key: str, prev: ExpertSliceGuard | None, cur_ver: int,
        tok: int, slot_id: int, ptr: int, fenced: bool, slice_ver: int | None,
    ) -> None:
        if prev is None:
            return
        if tok < prev.epoch_token:
            raise AnchorFullSyncRequired(f"stale_epoch_token:{key}:{tok}<{prev.epoch_token}", worker_ver=cur_ver, target_ver=cur_ver)
        if prev.state == SLICE_GUARD_FENCED and not fenced:
            raise AnchorFullSyncRequired(f"cannot_reopen_fenced_via_set_guard:{key};use_release_guard", worker_ver=cur_ver, target_ver=cur_ver)
        if (slot_id != prev.physical_slot_id or ptr != prev.data_ptr) and tok <= prev.epoch_token:
            raise AnchorFullSyncRequired(f"replayed_epoch_token_mutation:{key}:{tok}", worker_ver=cur_ver, target_ver=cur_ver)
        if prev.state == SLICE_GUARD_OPEN and fenced and tok <= prev.epoch_token:
            raise AnchorFullSyncRequired(f"replayed_epoch_token_on_fence:{key}:{tok}", worker_ver=cur_ver, target_ver=cur_ver)
        if (slot_id != prev.physical_slot_id or ptr != prev.data_ptr) and not fenced:
            raise AnchorFullSyncRequired(f"unfence_slot_mutation_forbidden:{key}", worker_ver=cur_ver, target_ver=cur_ver)
        if slice_ver is not None and int(slice_ver) < cur_ver and tok <= prev.epoch_token:
            raise AnchorFullSyncRequired(f"slice_ver_rewind:{key}:{slice_ver}<{cur_ver}", worker_ver=cur_ver, target_ver=cur_ver)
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
        self._assert_not_reentrant_apply("release_guard")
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
            self._assert_disjoint_locked(key, layer_name=prev.layer_name, physical_slot_id=slot_id, data_ptr=ptr, slice_offset=prev.slice_offset, slice_numel=prev.slice_numel, storage_ptr=prev.storage_ptr, byte_offset=prev.byte_offset, byte_len=prev.byte_len)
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
                storage_ptr=prev.storage_ptr,
                byte_offset=prev.byte_offset,
                byte_len=prev.byte_len,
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
    def _validate_slice_delta_locked(
        self,
        key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
        advance: bool = True,
    ) -> ExpertSliceGuard:
        guard = self._guards.get(key)
        if guard is None:
            raise AnchorFullSyncRequired(f"missing_slice_guard:{key}", worker_ver=from_ver, target_ver=to_ver)
        cur_ver = self._slice_vers.get(key, 0)
        if guard.state != SLICE_GUARD_OPEN:
            raise AnchorFullSyncRequired(f"slice_fenced:{key}", worker_ver=cur_ver, target_ver=to_ver)
        if epoch_token != guard.epoch_token:
            reason = f"stale_epoch:{key}:{epoch_token}<{guard.epoch_token}" if epoch_token < guard.epoch_token else f"future_epoch:{key}:{epoch_token}>{guard.epoch_token}"
            raise AnchorFullSyncRequired(reason, worker_ver=cur_ver, target_ver=to_ver)
        if physical_slot_id != guard.physical_slot_id:
            raise AnchorFullSyncRequired(f"physical_slot_drift:{key}:{physical_slot_id}!={guard.physical_slot_id}", worker_ver=cur_ver, target_ver=to_ver)
        if data_ptr != guard.data_ptr:
            raise AnchorFullSyncRequired(f"data_ptr_drift:{key}:{data_ptr}!={guard.data_ptr}", worker_ver=cur_ver, target_ver=to_ver)
        if from_ver != cur_ver or to_ver <= from_ver:
            raise AnchorFullSyncRequired(f"non_contiguous_slice_ver:{key}:from={from_ver},to={to_ver},cur={cur_ver}", worker_ver=cur_ver, target_ver=to_ver)
        if advance:
            self._slice_vers[key] = to_ver
        return guard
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
        with self._lock:
            return self._validate_slice_delta_locked(
                str(slice_key),
                epoch_token=int(epoch_token),
                physical_slot_id=int(physical_slot_id),
                data_ptr=int(data_ptr),
                from_ver=int(from_ver),
                to_ver=int(to_ver),
                advance=advance,
            )
    def locked_slice_apply(
        self,
        slice_key: str,
        *,
        epoch_token: int,
        physical_slot_id: int,
        data_ptr: int,
        from_ver: int,
        to_ver: int,
        sync_device: Any = None,
        record_event_fn: Callable[[], Any] | None = None,
        defer_sync: bool = False,
    ) -> _LockedSliceApplyContext:
        """Return a context manager holding `_lock` across validate, mutation, event sync, and version advance."""
        return _LockedSliceApplyContext(
            self,
            slice_key,
            epoch_token=epoch_token,
            physical_slot_id=physical_slot_id,
            data_ptr=data_ptr,
            from_ver=from_ver,
            to_ver=to_ver,
            sync_device=sync_device,
            record_event_fn=record_event_fn,
            defer_sync=defer_sync,
        )
