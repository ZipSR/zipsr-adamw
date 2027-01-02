# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lossless BF16 ULP/mod-16 delta math, layout signatures, and sparse patch dataclasses."""
from __future__ import annotations
import shutil as shutil
import subprocess as subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar
import torch
from ..core.primitives import DELTA_MODE_SIGNED_ULP_MOD16, bf16_to_mono_u16
from ..kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16
from .delta_codec_guards import (
    CHECKPOINT_LAYOUT as CHECKPOINT_LAYOUT, REPACKED_MOE_BACKENDS as REPACKED_MOE_BACKENDS, REPACKED_MOE_LAYOUT as REPACKED_MOE_LAYOUT,
    _ALLOWED_MOE_BACKENDS as _ALLOWED_MOE_BACKENDS, _BLOCKED_BACKEND_EXACT_TOKENS as _BLOCKED_BACKEND_EXACT_TOKENS,
    _BLOCKED_BACKEND_SUBSTRS as _BLOCKED_BACKEND_SUBSTRS, _UNSAFE_REPACKED_MOE_BACKENDS as _UNSAFE_REPACKED_MOE_BACKENDS,
    _check_vllm_sparse_plannable as _check_vllm_sparse_plannable, _decompress_zstd_cli as _decompress_zstd_cli,
    _inspect_static_buffer_pool_node as _inspect_static_buffer_pool_node, _is_blocked_moe_backend,
    _norm_moe_backend, _read_stream_bounded as _read_stream_bounded,
    assert_vllm_static_buffer_pool_safe as assert_vllm_static_buffer_pool_safe, check_sparse_plannable as check_sparse_plannable,
    compress_delta_zstd1 as compress_delta_zstd1, decompress_delta_zstd1 as decompress_delta_zstd1,
    detect_vllm_static_buffer_pool_offload as detect_vllm_static_buffer_pool_offload,
)
from .expert_slot_guard import ExpertSlotSyncGuard, validate_expert_slot_sync_header  # noqa: F401
from .zdr_guards import (
    check_slice_guard_eplb_epoch, check_zdr_v3_header_versions,
    detect_shared_storage_aliases,  # noqa: F401
    validate_stacked_shard_completeness,  # noqa: F401
)
SCHEMA_VER_ZDR_V3: str = "zdr_layout_v3"
SLICE_GUARD_OPEN: str = "open"
SLICE_GUARD_FENCED: str = "fenced"
SGLANG_SPARSE_IDX_SUFFIX: str = "__zipsr_idx"
SGLANG_SPARSE_VAL_XOR_SUFFIX: str = "__zipsr_val_xor"
SGLANG_SPARSE_VAL_OW_SUFFIX: str = "__zipsr_val_ow"
_MOD16_MASK: int = 0xFFFF
_DeltaValT = TypeVar("_DeltaValT", int, torch.Tensor)
_SGLANG_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})
_VALID_DELTA_MODES: frozenset[int] = frozenset(
    {DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16, DELTA_MODE_SIGNED_ULP_MOD16}
)
def mono_u16_to_bf16_u16(ordinals: torch.Tensor) -> torch.Tensor:
    """Exact inverse mapping `[0, 65535]` ordinals back to BF16 `uint16` bit patterns."""
    m = ordinals.to(torch.int32) & _MOD16_MASK
    return torch.where(m >= 0x8000, m ^ 0x8000, m ^ _MOD16_MASK).to(torch.uint16)
def invert_signed_delta_mod16(du_mod16: _DeltaValT) -> _DeltaValT:
    """Additive inverse in the Abelian group Z/65536Z (`(-du) & 0xFFFF`)."""
    if isinstance(du_mod16, torch.Tensor):
        return ((-du_mod16.to(torch.int64)) & _MOD16_MASK).to(torch.uint16)
    return (-int(du_mod16)) & _MOD16_MASK
def _validate_index_bounds(idx_i32: torch.Tensor, numel: int, name: str) -> None:
    if idx_i32.numel() == 0:
        return
    if numel <= 0:
        raise ValueError(f"Sparse patch for {name!r} targets empty tensor (numel={numel}).")
    min_i = int(idx_i32.min().item())
    max_i = int(idx_i32.max().item())
    if min_i < 0 or max_i >= numel:
        raise ValueError(
            f"Sparse patch index out of bounds for {name!r}: min={min_i}, max={max_i}, numel={numel}."
        )
def compute_signed_ulp_delta(
    name: str, w_old: torch.Tensor, w_new: torch.Tensor
) -> SparseTensorDelta:
    """Build a reversible `DELTA_MODE_SIGNED_ULP_MOD16` sparse delta from BF16 `(w_old, w_new)`."""
    _validate_target_bf16_contig(w_old, name)
    _validate_target_bf16_contig(w_new, name)
    if w_old.shape != w_new.shape:
        raise ValueError(
            f"Shape mismatch for {name!r}: {tuple(w_old.shape)} vs {tuple(w_new.shape)}."
        )
    if w_old.numel() > (1 << 31) - 1:
        raise ValueError(
            f"compute_signed_ulp_delta requires numel <= 2^31 - 1 for int32 indices, got {w_old.numel()} for {name!r}."
        )
    with torch.no_grad():
        old_u16 = w_old.view(-1).view(torch.uint16)
        new_u16 = w_new.view(-1).view(torch.uint16)
        du_i32 = (bf16_to_mono_u16(new_u16) - bf16_to_mono_u16(old_u16)) & _MOD16_MASK
        idx = torch.nonzero(du_i32 != 0, as_tuple=False).flatten().to(torch.int32)
        vals = du_i32.index_select(0, idx.to(torch.int64)).to(torch.uint16)
    return SparseTensorDelta(name, idx, vals, DELTA_MODE_SIGNED_ULP_MOD16)
def apply_signed_ulp_delta_inplace(target: torch.Tensor, patch: SparseTensorDelta) -> int:
    """Apply a `DELTA_MODE_SIGNED_ULP_MOD16` patch in-place onto a BF16 tensor (0-ULP exact)."""
    if patch.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
        raise ValueError(
            f"Expected delta_mode={DELTA_MODE_SIGNED_ULP_MOD16}, got {patch.delta_mode}."
        )
    _validate_target_bf16_contig(target, patch.name)
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.indices_i32.numel() == 0:
        return 0
    _validate_index_bounds(patch.indices_i32, target.numel(), patch.name)
    with torch.no_grad():
        idx64 = patch.indices_i32.to(device=target.device, dtype=torch.int64)
        du_i32 = patch.values_u16.to(device=target.device, dtype=torch.uint16).to(torch.int32)
        n_in = int(idx64.numel())
        uniq_idx, inv = torch.unique(idx64, sorted=True, return_inverse=True)
        if int(uniq_idx.numel()) != n_in:
            acc = torch.zeros(uniq_idx.numel(), dtype=torch.int64, device=target.device)
            acc.scatter_add_(0, inv, du_i32.to(torch.int64))
            idx64 = uniq_idx
            du_i32 = (acc & _MOD16_MASK).to(torch.int32)
        flat_i16 = target.view(-1).view(torch.int16)
        old_u16 = flat_i16.index_select(0, idx64).view(torch.uint16)
        new_i16 = mono_u16_to_bf16_u16((bf16_to_mono_u16(old_u16) + du_i32) & _MOD16_MASK).view(
            torch.int16
        )
        flat_i16.index_copy_(0, idx64, new_i16)
    return n_in
def invert_sparse_delta(patch: SparseTensorDelta) -> SparseTensorDelta:
    """Return the exact inverse patch (fail-closed on non-invertible `OVERWRITE_U16`)."""
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
        return SparseTensorDelta(
            patch.name,
            patch.indices_i32.detach().clone(),
            invert_signed_delta_mod16(patch.values_u16.detach()),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
    if patch.delta_mode == DELTA_MODE_XOR_U16:
        return SparseTensorDelta(
            patch.name,
            patch.indices_i32.detach().clone(),
            patch.values_u16.detach().clone(),
            DELTA_MODE_XOR_U16,
        )
    raise ValueError(
        f"Cannot invert non-reversible delta_mode={patch.delta_mode} for {patch.name!r}."
    )
@dataclass(frozen=True)
class CoalescedSignedDeltaResult:
    """Result of W_old-free signed Z/65536Z delta coalescing over `[from_ver, to_ver]`."""
    from_ver: int
    to_ver: int
    patches: tuple[SparseTensorDelta, ...]
    input_entries: int
    unique_entries: int
    cancelled_count: int
    surviving_count: int
    cancellation_rate: float
def _coalesce_one_signed_group(name: str, grp: list[SparseTensorDelta]) -> tuple[SparseTensorDelta | None, int, int, int]:
    dev = grp[-1].indices_i32.device
    all_idx = torch.cat([p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in grp], dim=0)
    if all_idx.numel() == 0:
        return None, 0, 0, 0
    if int(all_idx.min().item()) < 0:
        raise ValueError(f"Negative index in signed delta patch for {name!r}: min={int(all_idx.min().item())}.")
    uniq_idx, inv = torch.unique(all_idx, sorted=True, return_inverse=True)
    acc = torch.zeros(int(uniq_idx.numel()), dtype=torch.int64, device=dev)
    acc.scatter_add_(0, inv, torch.cat([p.values_u16.detach().to(device=dev, dtype=torch.uint16).to(torch.int64) for p in grp], dim=0))
    net = acc & _MOD16_MASK
    nz = net != 0
    return (SparseTensorDelta(name, uniq_idx[nz].to(torch.int32), net[nz].to(torch.uint16), DELTA_MODE_SIGNED_ULP_MOD16) if (uniq_idx[nz]).numel() > 0 else None), int(all_idx.numel()), int(uniq_idx.numel()), int((uniq_idx[nz]).numel())
def _merge_signed_groups(grouped: dict[str, list[SparseTensorDelta]]) -> tuple[list[SparseTensorDelta], int, int, int]:
    merged, n_in, n_uniq, n_surv = [], 0, 0, 0
    for name, grp in grouped.items():
        patch, di, du, ds = _coalesce_one_signed_group(name, grp)
        n_in, n_uniq, n_surv = n_in + di, n_uniq + du, n_surv + ds
        if patch is not None:
            merged.append(patch)
    return merged, n_in, n_uniq, n_surv
def coalesce_signed_delta_patches(patches: Iterable[SparseTensorDelta], *, from_ver: int = 0, to_ver: int = 0) -> CoalescedSignedDeltaResult:
    """Accumulate `DELTA_MODE_SIGNED_ULP_MOD16` patches mod 65536 and drop zero cancellations."""
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for p in patches:
        if p.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
            raise ValueError(f"coalesce_signed_delta_patches requires DELTA_MODE_SIGNED_ULP_MOD16 ({DELTA_MODE_SIGNED_ULP_MOD16}), got {p.delta_mode} for {p.name!r}.")
        _validate_sparse_pair(p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16)
        grouped.setdefault(p.name, []).append(p)
    merged, n_in, n_uniq, n_surv = _merge_signed_groups(grouped)
    return CoalescedSignedDeltaResult(int(from_ver), int(to_ver), tuple(merged), n_in, n_uniq, n_uniq - n_surv, n_surv, ((n_uniq - n_surv) / n_uniq) if n_uniq > 0 else 0.0)
def _fnv1a64_hex(items: Iterable[str]) -> str:
    """Pure-Python deterministic FNV-1a-64 hex digest over sorted unique layer names."""
    h = 0xCBF29CE484222325
    payload = "\n".join(sorted({str(x) for x in items})).encode("utf-8")
    for b in payload:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"
def compute_layout_signature(
    layer_names: Iterable[str],
    *,
    moe_backend: str | None = None,
    w13_layout_tag: str = "canonical_gate_up",
    process_weights_applied: bool = False,
) -> dict[str, Any]:
    """Compute a JSON-safe MoE weight-layout signature for sparse delta headers (F1)."""
    norm_be = _norm_moe_backend(moe_backend) or None
    norm_tag = str(w13_layout_tag).strip() or "canonical_gate_up"
    return {
        "layer_set_hash": _fnv1a64_hex(layer_names),
        "moe_backend": norm_be,
        "w13_layout_tag": norm_tag,
        "process_weights_applied": bool(process_weights_applied),
    }
def _validate_zdr_v3_slice_guards(
    header_sig: Mapping[str, Any],
    *,
    expected_eplb_epoch: int | None = None,
    target_tp_topology_hash: str | None = None,
) -> None:
    check_zdr_v3_header_versions(
        header_sig,
        expected_eplb_epoch=expected_eplb_epoch,
        target_tp_topology_hash=target_tp_topology_hash,
        error_cls=AnchorFullSyncRequired,
    )
    guards = header_sig.get("slice_guards")
    if not isinstance(guards, list):
        raise ValueError("Invalid zdr_layout_v3 sparse delta header: missing or non-list 'slice_guards'.")
    seen_slots: set[tuple[str, int]] = set()
    digest_items: list[str] = []
    for g in guards:
        if not isinstance(g, Mapping) or g.get("state") != SLICE_GUARD_OPEN:
            sk = g.get("slice_key") if isinstance(g, Mapping) else None
            st = g.get("state") if isinstance(g, Mapping) else type(g).__name__
            raise ValueError(f"Sparse delta header references non-open slice guard {sk!r} (state={st!r}); wait for EPLB rebalance release or enable allow_repack_reload=True.")
        check_slice_guard_eplb_epoch(g, expected_eplb_epoch=expected_eplb_epoch, error_cls=AnchorFullSyncRequired)
        slot_key = (str(g.get("layer_name", "")), int(g.get("physical_slot_id", -1)))
        if slot_key in seen_slots:
            raise ValueError(f"Duplicate physical_slot_id in zdr_layout_v3 slice_guards: {slot_key!r}.")
        seen_slots.add(slot_key)
        digest_items.append(f"{g['slice_key']}:{g['layer_name']}:{g['logical_expert_id']}:{g['physical_slot_id']}:{g['slice_offset']}:{g['slice_numel']}:{g['epoch_token']}:{g['data_ptr']}:{g['state']}")
    exp_sth, hdr_sth = _fnv1a64_hex(digest_items), header_sig.get("slice_table_hash")
    if hdr_sth is not None and hdr_sth != exp_sth:
        raise ValueError(f"zdr_layout_v3 slice_table_hash mismatch: header={hdr_sth!r} vs computed={exp_sth!r}.")
def validate_sparse_delta_layout(
    header_sig: Mapping[str, Any] | None,
    *,
    target_moe_backend: str | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
    expected_layer_set_hash: str | None = None,
    target_layer_names: Iterable[str] | None = None,
    expected_eplb_epoch: int | None = None,
    target_tp_topology_hash: str | None = None,
) -> bool:
    """Fail-closed MoE expert layout guard against silent `w13` corruption (NeMo-RL #5846..."""
    tgt_be = _norm_moe_backend(target_moe_backend)
    if _is_blocked_moe_backend(tgt_be) and not allow_repack_reload:
        raise ValueError(f"Unsafe repacked MoE backend {tgt_be!r} for sparse delta sync (NeMo-RL #5846/#5885: ~4.6% silent w13 expert layout corruption risk). Use 'TRITON'/'BATCHED_TRITON' or enable canonical reload (allow_repack_reload=True).")
    if header_sig is None:
        return True
    if not isinstance(header_sig, Mapping):
        raise ValueError(f"Invalid sparse delta layout header_sig type: {type(header_sig).__name__}; expected Mapping or None.")
    hdr_be = _norm_moe_backend(header_sig.get("moe_backend"))
    if _is_blocked_moe_backend(hdr_be) and not allow_repack_reload:
        raise ValueError(f"Sparse delta header references unsafe repacked MoE backend {hdr_be!r} (NeMo-RL #5846/#5885: ~4.6% silent w13 expert layout corruption risk). Use 'TRITON'/'BATCHED_TRITON' or enable canonical reload (allow_repack_reload=True).")
    exp_hash = expected_layer_set_hash if expected_layer_set_hash is not None else (_fnv1a64_hex(target_layer_names) if target_layer_names is not None else None)
    if exp_hash is not None and header_sig.get("layer_set_hash") != exp_hash:
        raise ValueError(f"Sparse delta layer_set_hash mismatch: header={header_sig.get('layer_set_hash')!r} vs target={exp_hash!r} (NeMo-RL #5846/#5885: refusing misaligned update).")
    tgt_tag, hdr_tag = str(target_w13_layout_tag).strip() or "canonical_gate_up", header_sig.get("w13_layout_tag")
    if hdr_tag is not None and str(hdr_tag) != tgt_tag:
        raise ValueError(f"Sparse delta w13_layout_tag mismatch: header={hdr_tag!r} vs target={tgt_tag!r} (NeMo-RL #5846/#5885: use 'TRITON'/'BATCHED_TRITON' or canonical reload).")
    if header_sig.get("process_weights_applied") and not allow_repack_reload:
        raise ValueError("Sparse delta header has process_weights_applied=True; refusing unsafe delta sync without canonical reload (allow_repack_reload=True).")
    hdr_schema = header_sig.get("schema_ver")
    if hdr_schema is not None and hdr_schema != SCHEMA_VER_ZDR_V3:
        raise ValueError(f"Unrecognized sparse delta header schema_ver: {hdr_schema!r}.")
    if hdr_schema == SCHEMA_VER_ZDR_V3 and not allow_repack_reload:
        _validate_zdr_v3_slice_guards(
            header_sig,
            expected_eplb_epoch=expected_eplb_epoch,
            target_tp_topology_hash=target_tp_topology_hash,
        )
    return True
class AnchorFullSyncRequired(RuntimeError):
    """Raised when sparse delta sync must fall back to a full checkpoint anchor."""
    def __init__(self, reason: str, *, worker_ver: int = 0, target_ver: int = 0) -> None:
        super().__init__(
            f"AnchorFullSync required ({reason}; worker_ver={worker_ver}, target_ver={target_ver})"
        )
        self.reason = reason
        self.worker_ver = int(worker_ver)
        self.target_ver = int(target_ver)
@dataclass(frozen=True)
class SparseTensorDelta:
    """Sparse BF16 parameter patch emitted by `EPILOGUE_DIRTY_XOR_DELTA = 4`."""
    name: str
    indices_i32: torch.Tensor
    values_u16: torch.Tensor
    delta_mode: int = DELTA_MODE_OVERWRITE_U16
@dataclass(frozen=True)
class DeltaRecord:
    """Versioned trainer step delta `[from_ver -> to_ver]` in `VersionedDeltaRing`."""
    from_ver: int
    to_ver: int
    patches: tuple[SparseTensorDelta, ...]
    overflow: bool = False
    layout_signature: dict[str, Any] | None = None
    dirty_names: frozenset[str] = field(init=False)
    def __post_init__(self) -> None:
        object.__setattr__(self, "dirty_names", frozenset(p.name for p in self.patches))
@dataclass(frozen=True)
class ZipSRSparseWeightPatch:
    """Duck-typed mirror of vLLM `SparseWeightPatch(name, indices, values, full_shape)`."""
    name: str
    indices: torch.Tensor
    values: torch.Tensor
    full_shape: tuple[int, ...]
def extract_dirty_block_ids_from_bitmap(dirty_bitmap: torch.Tensor, n_blocks: int) -> torch.Tensor:
    """Extract sorted int64 block IDs whose bit is set in a uint32 inline ZDR2 dirty bitmap."""
    nb = int(n_blocks)
    if nb <= 0 or dirty_bitmap.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=dirty_bitmap.device)
    if dirty_bitmap.dtype != torch.uint32:
        raise TypeError(f"dirty_bitmap must be uint32, got {dirty_bitmap.dtype}.")
    n_words = (nb + 31) // 32
    words = dirty_bitmap.reshape(-1)[:n_words].detach().to(device="cpu", dtype=torch.int64)
    bits = ((words.unsqueeze(1) >> torch.arange(32, dtype=torch.int64)) & 1).reshape(-1)[:nb]
    return torch.nonzero(bits, as_tuple=False).reshape(-1).to(device=dirty_bitmap.device, dtype=torch.int64)
def reset_dirty_bitmap(dirty_bitmap: torch.Tensor) -> None:
    """Idempotently zero an inline ZDR2 uint32 dirty-block bitmap after sync consumption."""
    dirty_bitmap.zero_()
def _validate_target_bf16_contig(target: torch.Tensor, name: str) -> None:
    if target.dtype != torch.bfloat16:
        raise TypeError(f"Expected bfloat16 target {name!r}, got {target.dtype}.")
    if not target.is_contiguous():
        raise ValueError(f"Target tensor {name!r} must be contiguous for flat sparse indexing.")
def _validate_sparse_pair(
    idx: torch.Tensor,
    vals: torch.Tensor,
    *,
    name: str,
    expected_val_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if idx.dtype != torch.int32:
        raise TypeError(f"Patch {name!r} indices must be int32, got {idx.dtype}.")
    if vals.dtype != expected_val_dtype:
        raise TypeError(f"Patch {name!r} values must be {expected_val_dtype}, got {vals.dtype}.")
    if idx.ndim != 1 or vals.ndim != 1:
        raise ValueError(
            f"Patch {name!r} indices/values must be 1D, got {tuple(idx.shape)} / {tuple(vals.shape)}."
        )
    if idx.numel() != vals.numel():
        raise ValueError(f"Patch {name!r} length mismatch: idx={idx.numel()} vs val={vals.numel()}")
    return idx, vals
@torch.no_grad()
def apply_xor_delta_inplace(target: torch.Tensor, patch: SparseTensorDelta) -> int:
    """Apply `XOR_U16` or `OVERWRITE_U16` sparse patch directly onto a BF16 tensor in-place."""
    if patch.delta_mode not in _SGLANG_DELTA_MODES:
        raise ValueError(f"Unsupported delta_mode={patch.delta_mode}")
    _validate_target_bf16_contig(target, patch.name)
    _validate_sparse_pair(
        patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16
    )
    if patch.indices_i32.numel() == 0:
        return 0
    _validate_index_bounds(patch.indices_i32, target.numel(), patch.name)
    idx64 = patch.indices_i32.to(device=target.device, dtype=torch.int64)
    vals_i16 = patch.values_u16.to(device=target.device, dtype=torch.uint16).view(torch.int16)
    # View as int16 because CUDA/ROCm ATen lacks index/index_copy kernels for uint16.
    flat_i16 = target.view(-1).view(torch.int16)
    if patch.delta_mode == DELTA_MODE_XOR_U16:
        if int(torch.unique(idx64).numel()) != int(idx64.numel()):
            for ii, vv in zip(idx64.tolist(), vals_i16.tolist(), strict=True):
                flat_i16[ii] = flat_i16[ii] ^ vv
        else:
            flat_i16.index_copy_(0, idx64, flat_i16.index_select(0, idx64) ^ vals_i16)
    else:
        flat_i16.index_copy_(0, idx64, vals_i16)
    return int(idx64.numel())
