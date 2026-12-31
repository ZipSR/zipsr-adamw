# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Sidecar zero-`W_old` weight branch ledger and `+1/-1` ULP cancellation telemetry."""
from __future__ import annotations
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import torch
from zipsr_adamw.core.primitives import bf16_to_mono_u16
from zipsr_adamw.sync.delta_math import (
    DELTA_MODE_SIGNED_ULP_MOD16,
    AnchorFullSyncRequired,
    CoalescedSignedDeltaResult,
    DeltaRecord,
    SparseTensorDelta,
    _validate_index_bounds,
    _validate_sparse_pair,
    _validate_target_bf16_contig,
    invert_sparse_delta,
    mono_u16_to_bf16_u16,
)
from zipsr_adamw.sync.ring import VersionedDeltaRing
_MOD16_MASK: int = 0xFFFF
_UNIT_POS_U16: int = 1
_UNIT_NEG_U16: int = 0xFFFF
_VALID_COALESCE_BACKENDS: frozenset[str] = frozenset({"cpu", "auto", "gpu"})
BranchRef = int | str | tuple[str, int]
@dataclass(frozen=True)
class SignedCoalesceTelemetry:
    """Signed Z/65536Z coalescing result enriched with exact `+1/-1` ULP telemetry."""
    result: CoalescedSignedDeltaResult
    exact_plus1_minus1_cancels: int
    unit_step_entries: int
    unit_pair_cancels: int
    exact_plus1_minus1_cancel_rate: float
def _group_signed_patches(
    patches: Iterable[SparseTensorDelta],
) -> dict[str, list[SparseTensorDelta]]:
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for p in patches:
        if p.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
            raise ValueError(
                "coalesce_signed_deltas_with_telemetry requires "
                f"DELTA_MODE_SIGNED_ULP_MOD16, got {p.delta_mode}."
            )
        _validate_sparse_pair(
            p.indices_i32,
            p.values_u16,
            name=p.name,
            expected_val_dtype=torch.uint16,
        )
        grouped.setdefault(p.name, []).append(p)
    return grouped
def _concat_tensor_entries(
    name: str, grp: Sequence[SparseTensorDelta]
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = grp[-1].indices_i32.device
    all_idx = torch.cat(
        [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in grp],
        dim=0,
    )
    all_du = torch.cat(
        [p.values_u16.detach().to(device=dev, dtype=torch.uint16).to(torch.int64) for p in grp],
        dim=0,
    )
    if all_idx.numel() > 0 and int(all_idx.min().item()) < 0:
        raise ValueError(f"Negative index in signed delta patch for {name!r}.")
    return all_idx, all_du
def _count_unit_cancellations(
    n_uniq: int,
    inv: torch.Tensor,
    all_du: torch.Tensor,
    nz: torch.Tensor,
) -> tuple[int, int, int]:
    dev = all_du.device
    is_p1 = all_du == _UNIT_POS_U16
    is_m1 = all_du == _UNIT_NEG_U16
    unit_entries = int((is_p1 | is_m1).sum().item())
    c_p1 = torch.zeros(n_uniq, dtype=torch.int64, device=dev).scatter_add_(
        0, inv, is_p1.to(torch.int64)
    )
    c_m1 = torch.zeros(n_uniq, dtype=torch.int64, device=dev).scatter_add_(
        0, inv, is_m1.to(torch.int64)
    )
    c_other = torch.zeros(n_uniq, dtype=torch.int64, device=dev).scatter_add_(
        0, inv, (~(is_p1 | is_m1)).to(torch.int64)
    )
    pure_zero = (~nz) & (c_other == 0) & (c_p1 > 0) & (c_m1 > 0)
    exact_p1m1 = int(pure_zero.sum().item())
    unit_pairs = int(torch.minimum(c_p1, c_m1).sum().item())
    return exact_p1m1, unit_entries, unit_pairs
def _build_surviving_patch(
    name: str,
    uniq_idx: torch.Tensor,
    net: torch.Tensor,
    nz: torch.Tensor,
) -> tuple[SparseTensorDelta | None, int]:
    surv_idx = uniq_idx[nz].to(torch.int32)
    n_s = int(surv_idx.numel())
    if n_s == 0:
        return None, 0
    surv_du = net[nz].to(torch.uint16)
    return SparseTensorDelta(name, surv_idx, surv_du, DELTA_MODE_SIGNED_ULP_MOD16), n_s
def _validate_coalesce_backend(backend: str) -> str:
    if backend not in _VALID_COALESCE_BACKENDS:
        raise ValueError(
            f"Unsupported coalesce backend {backend!r}; expected one of "
            f"{sorted(_VALID_COALESCE_BACKENDS)}."
        )
    return backend
def _coalesce_single_tensor_gpu(
    name: str, grp: Sequence[SparseTensorDelta]
) -> tuple[SparseTensorDelta | None, tuple[int, int, int, int, int, int]]:
    from .signed_delta_coalesce import gpu_coalesce_signed_ulp_u16
    dev = grp[-1].indices_i32.device
    all_idx = torch.cat(
        [p.indices_i32.detach().to(device=dev, dtype=torch.int32) for p in grp],
        dim=0,
    )
    all_du = torch.cat(
        [p.values_u16.detach().to(device=dev, dtype=torch.uint16) for p in grp],
        dim=0,
    )
    n_in = int(all_idx.numel())
    if n_in == 0:
        return None, (0, 0, 0, 0, 0, 0)
    res = gpu_coalesce_signed_ulp_u16(all_idx, all_du)
    n_s = int(res[0].numel())
    patch = (
        SparseTensorDelta(name, res[0], res[1], DELTA_MODE_SIGNED_ULP_MOD16) if n_s > 0 else None
    )
    return patch, (n_in, res[2], n_s, res[3], res[4], res[5])
def _coalesce_single_tensor(
    name: str, grp: Sequence[SparseTensorDelta]
) -> tuple[SparseTensorDelta | None, tuple[int, int, int, int, int, int]]:
    all_idx, all_du = _concat_tensor_entries(name, grp)
    if all_idx.numel() == 0:
        return None, (0, 0, 0, 0, 0, 0)
    uniq_idx, inv = torch.unique(all_idx, sorted=True, return_inverse=True)
    n_u = int(uniq_idx.numel())
    net = (
        torch.zeros(n_u, dtype=torch.int64, device=all_du.device).scatter_add_(0, inv, all_du)
        & _MOD16_MASK
    )
    nz = net != 0
    u_stats = _count_unit_cancellations(n_u, inv, all_du, nz)
    patch, n_s = _build_surviving_patch(name, uniq_idx, net, nz)
    return patch, (int(all_idx.numel()), n_u, n_s, u_stats[0], u_stats[1], u_stats[2])
def _dispatch_coalesce_tensor(
    name: str, grp: Sequence[SparseTensorDelta], backend: str
) -> tuple[SparseTensorDelta | None, tuple[int, int, int, int, int, int]]:
    if backend == "gpu" or (backend == "auto" and any(p.indices_i32.is_cuda for p in grp)):
        return _coalesce_single_tensor_gpu(name, grp)
    return _coalesce_single_tensor(name, grp)
def _accumulate_stats(totals: list[int], stats: tuple[int, int, int, int, int, int]) -> None:
    for idx in range(6):
        totals[idx] += stats[idx]
def coalesce_signed_deltas_with_telemetry(
    patches: Iterable[SparseTensorDelta],
    *,
    from_ver: int = 0,
    to_ver: int = 0,
    backend: str = "cpu",
) -> SignedCoalesceTelemetry:
    """Single-pass Z/65536Z coalescing with exact `+1/-1` ULP cancellation telemetry."""
    resolved_backend = _validate_coalesce_backend(backend)
    grouped = _group_signed_patches(patches)
    merged: list[SparseTensorDelta] = []
    totals = [0, 0, 0, 0, 0, 0]
    for name, grp in grouped.items():
        patch, stats = _dispatch_coalesce_tensor(name, grp, resolved_backend)
        if patch is not None:
            merged.append(patch)
        _accumulate_stats(totals, stats)
    canc = totals[1] - totals[2]
    base = CoalescedSignedDeltaResult(
        from_ver=int(from_ver),
        to_ver=int(to_ver),
        patches=tuple(merged),
        input_entries=totals[0],
        unique_entries=totals[1],
        cancelled_count=canc,
        surviving_count=totals[2],
        cancellation_rate=(canc / totals[1]) if totals[1] > 0 else 0.0,
    )
    return SignedCoalesceTelemetry(
        result=base,
        exact_plus1_minus1_cancels=totals[3],
        unit_step_entries=totals[4],
        unit_pair_cancels=totals[5],
        exact_plus1_minus1_cancel_rate=(totals[3] / totals[1]) if totals[1] > 0 else 0.0,
    )
def _apply_unique_signed_ulp_inplace(target: torch.Tensor, patch: SparseTensorDelta) -> int:
    """Apply a coalesced unique-index signed-ULP patch in-place without re-sorting."""
    if patch.indices_i32.numel() == 0:
        return 0
    with torch.no_grad():
        idx64 = patch.indices_i32.to(device=target.device, dtype=torch.int64)
        du_i32 = patch.values_u16.to(device=target.device, dtype=torch.uint16).to(torch.int32)
        flat_i16 = target.view(-1).view(torch.int16)
        old_u16 = flat_i16.index_select(0, idx64).view(torch.uint16)
        new_mono = (bf16_to_mono_u16(old_u16) + du_i32) & _MOD16_MASK
        new_i16 = mono_u16_to_bf16_u16(new_mono).view(torch.int16)
        flat_i16.index_copy_(0, idx64, new_i16)
    return int(idx64.numel())
def _apply_checkout_patches(
    patches: Sequence[SparseTensorDelta],
    target_params: Mapping[str, torch.Tensor],
) -> None:
    for p in patches:
        if p.name not in target_params:
            raise KeyError(f"Missing target parameter {p.name!r} for checkout.")
        _validate_target_bf16_contig(target_params[p.name], p.name)
        _validate_index_bounds(p.indices_i32, target_params[p.name].numel(), p.name)
    for p in patches:
        _apply_unique_signed_ulp_inplace(target_params[p.name], p)
@dataclass
class _BranchEntry:
    tag: str
    parent_tag: str | None
    fork_ver: int
    head_ver: int
    records: list[DeltaRecord]
class WeightBranchTable:
    """Sidecar zero-`W_old` weight branch ledger anchored on a `VersionedDeltaRing`."""
    TRUNK: str = "main"
    def __init__(self, ring: VersionedDeltaRing) -> None:
        self._ring = ring
        self._branches: dict[str, _BranchEntry] = {}
    @property
    def ring(self) -> VersionedDeltaRing:
        return self._ring
    def list_branches(self) -> tuple[str, ...]:
        return (self.TRUNK, *sorted(self._branches.keys()))
    def branch_head(self, tag: str) -> int:
        if tag == self.TRUNK:
            return self._ring.train_ver
        if tag not in self._branches:
            raise KeyError(f"Unknown branch tag {tag!r}.")
        return self._branches[tag].head_ver
    def branch(
        self, tag: str, *, version: int | None = None, parent: str = "main"
    ) -> tuple[str, int]:
        """Create named branch `tag` forked at `(parent, version)` with zero `W_old`."""
        clean = str(tag).strip()
        if not clean or clean == self.TRUNK or clean in self._branches:
            raise ValueError(f"Invalid or duplicate branch tag {tag!r}.")
        fv = self.branch_head(parent) if version is None else int(version)
        lo = 0 if parent == self.TRUNK else self._branches[parent].fork_ver
        hi = self.branch_head(parent)
        if fv < lo or fv > hi:
            raise ValueError(f"Fork version {fv} out of parent {parent!r} span [{lo}, {hi}].")
        self._branches[clean] = _BranchEntry(clean, parent, fv, fv, [])
        return clean, fv
    def append_branch_step(
        self, tag: str, patches: Sequence[SparseTensorDelta], *, clone: bool = True
    ) -> DeltaRecord:
        """Append one signed-ULP delta step onto sidecar branch `tag` without mutating `_ring`."""
        if tag == self.TRUNK:
            return self._ring.push(patches, clone=clone)
        if tag not in self._branches:
            raise KeyError(f"Unknown branch tag {tag!r}.")
        entry = self._branches[tag]
        stored: list[SparseTensorDelta] = []
        for p in patches:
            if p.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
                raise ValueError(
                    f"WeightBranchTable requires DELTA_MODE_SIGNED_ULP_MOD16, got {p.delta_mode}."
                )
            _validate_sparse_pair(
                p.indices_i32,
                p.values_u16,
                name=p.name,
                expected_val_dtype=torch.uint16,
            )
            idx_s = p.indices_i32.detach().clone() if clone else p.indices_i32.detach()
            val_s = p.values_u16.detach().clone() if clone else p.values_u16.detach()
            stored.append(SparseTensorDelta(p.name, idx_s, val_s, DELTA_MODE_SIGNED_ULP_MOD16))
        fv = entry.head_ver
        rec = DeltaRecord(from_ver=fv, to_ver=fv + 1, patches=tuple(stored), overflow=False)
        entry.records.append(rec)
        entry.head_ver = fv + 1
        return rec
    def _resolve_ref(self, ref: BranchRef) -> tuple[str, int]:
        if isinstance(ref, int):
            tag, v = self.TRUNK, int(ref)
        elif isinstance(ref, str):
            return ref, self.branch_head(ref)
        else:
            tag, v = ref[0], int(ref[1])
        lo = 0 if tag == self.TRUNK else self._branches[tag].fork_ver
        hi = self.branch_head(tag)
        if v < lo or v > hi:
            raise ValueError(f"Version {v} outside branch {tag!r} span [{lo}, {hi}].")
        return tag, v
    def _lineage(self, tag: str, ver: int) -> list[tuple[str, int, int]]:
        chain: list[tuple[str, int, int]] = []
        cur_tag, cur_v = tag, ver
        while cur_tag != self.TRUNK:
            entry = self._branches[cur_tag]
            chain.append((cur_tag, entry.fork_ver, cur_v))
            if entry.parent_tag is None:
                break
            cur_tag, cur_v = entry.parent_tag, entry.fork_ver
        chain.append((self.TRUNK, 0, cur_v))
        chain.reverse()
        return chain
    def lca(self, from_ref: BranchRef, to_ref: BranchRef) -> tuple[str, int]:
        """Return exact lowest common ancestor `(branch_tag, version)` of two refs."""
        a_chain = self._lineage(*self._resolve_ref(from_ref))
        b_chain = self._lineage(*self._resolve_ref(to_ref))
        lca_tag, lca_ver = self.TRUNK, 0
        for seg_a, seg_b in zip(a_chain, b_chain, strict=False):
            if seg_a[0] != seg_b[0]:
                break
            lca_tag = seg_a[0]
            lca_ver = min(seg_a[2], seg_b[2])
            if seg_a[2] != seg_b[2]:
                break
        return lca_tag, lca_ver
    def _span_records(self, tag: str, v_from: int, v_to: int) -> tuple[DeltaRecord, ...]:
        if v_from == v_to:
            return ()
        if tag == self.TRUNK:
            return self._ring._collect_contiguous_span(v_from, v_to)
        out = [r for r in self._branches[tag].records if v_from <= r.from_ver and r.to_ver <= v_to]
        if len(out) != (v_to - v_from):
            raise AnchorFullSyncRequired(
                "branch_span_incomplete", worker_ver=v_from, target_ver=v_to
            )
        return tuple(out)
    def _path_from_lca(
        self,
        lca_tag: str,
        lca_ver: int,
        target_tag: str,
        target_ver: int,
    ) -> list[SparseTensorDelta]:
        patches: list[SparseTensorDelta] = []
        started = False
        for seg_tag, seg_start, seg_end in self._lineage(target_tag, target_ver):
            if not started and seg_tag != lca_tag:
                continue
            start_v = lca_ver if not started else seg_start
            started = True
            for rec in self._span_records(seg_tag, start_v, seg_end):
                patches.extend(rec.patches)
        return patches
    def coalesce_signed_deltas_telemetry(
        self, v_from: int, v_to: int, *, tag: str = "main", backend: str = "cpu"
    ) -> SignedCoalesceTelemetry:
        """Coalesce contiguous signed deltas `[v_from, v_to]` on `tag` with `+1/-1` telemetry."""
        span = self._span_records(tag, int(v_from), int(v_to))
        return coalesce_signed_deltas_with_telemetry(
            (p for rec in span for p in rec.patches),
            from_ver=v_from,
            to_ver=v_to,
            backend=backend,
        )
    def checkout_delta(
        self,
        from_ver: BranchRef,
        to_ref: BranchRef,
        *,
        target_params: Mapping[str, torch.Tensor] | None = None,
        backend: str = "cpu",
    ) -> SignedCoalesceTelemetry:
        """Compute (and optionally apply) exact mod-65536 coalesced delta `from_ver -> to_ref`."""
        src = self._resolve_ref(from_ver)
        dst = self._resolve_ref(to_ref)
        lca_node = self.lca(src, dst)
        up_raw = self._path_from_lca(lca_node[0], lca_node[1], src[0], src[1])
        inv_up = [invert_sparse_delta(p) for p in reversed(up_raw)]
        down = self._path_from_lca(lca_node[0], lca_node[1], dst[0], dst[1])
        telemetry = coalesce_signed_deltas_with_telemetry(
            (*inv_up, *down), from_ver=src[1], to_ver=dst[1], backend=backend
        )
        if target_params is not None:
            _apply_checkout_patches(telemetry.result.patches, target_params)
        return telemetry
    def host_memory_bytes(self) -> int:
        """Exact byte footprint of sparse delta indices and u16 values across trunk and branches."""
        recs = list(self._ring.retained_records())
        for entry in self._branches.values():
            recs.extend(entry.records)
        return sum(
            p.indices_i32.numel() * 4 + p.values_u16.numel() * 2 for r in recs for p in r.patches
        )
    def cache_salt_for(self, tag: str = "main", *, layout_sig_u64: int = 0) -> str:
        """Return deterministic vLLM/SGLang prefix `cache_salt` bound to `(tag, head_ver, layout)`."""
        return format_vllm_cache_salt(tag, self.branch_head(tag), layout_sig_u64)


def format_vllm_cache_salt(branch_tag: str, head_ver: int, layout_sig_u64: int) -> str:
    """Format request-level `cache_salt` isolating prefix KV caches across branches/versions."""
    clean = str(branch_tag).strip()
    if not clean or any(c.isspace() or c == ":" for c in clean):
        raise ValueError(f"branch_tag must be a non-empty token without ':' or whitespace, got {branch_tag!r}.")
    if isinstance(head_ver, bool) or int(head_ver) < 0:
        raise ValueError(f"head_ver must be a non-negative int, got {head_ver!r}.")
    if isinstance(layout_sig_u64, bool) or int(layout_sig_u64) < 0 or int(layout_sig_u64) >= (1 << 64):
        raise ValueError(f"layout_sig_u64 must be an unsigned 64-bit int, got {layout_sig_u64!r}.")
    return f"zipsr:v1:{clean}:v{int(head_ver)}:{int(layout_sig_u64):016x}"


__all__ = [
    "BranchRef",
    "SignedCoalesceTelemetry",
    "WeightBranchTable",
    "coalesce_signed_deltas_with_telemetry",
    "format_vllm_cache_salt",
]
