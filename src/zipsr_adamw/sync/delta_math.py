# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lossless BF16 ULP/mod-16 delta math, layout guards, dataclasses, and zstd1 codecs."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

import torch

from ..core.primitives import DELTA_MODE_SIGNED_ULP_MOD16, bf16_to_mono_u16
from ..kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
)
from .expert_slot_guard import ExpertSlotSyncGuard, validate_expert_slot_sync_header  # noqa: F401
from .zdr_guards import (
    check_model_eplb_and_aliases,
    check_offload_map_and_draft_lock,
    check_slice_guard_eplb_epoch,
    check_zdr_v3_header_versions,
    detect_shared_storage_aliases,  # noqa: F401
    validate_stacked_shard_completeness,  # noqa: F401
)

CHECKPOINT_LAYOUT: str = "checkpoint_layout"
REPACKED_MOE_LAYOUT: str = "repacked_moe"
SCHEMA_VER_ZDR_V3: str = "zdr_layout_v3"
SLICE_GUARD_OPEN: str = "open"
SLICE_GUARD_FENCED: str = "fenced"
SGLANG_SPARSE_IDX_SUFFIX: str = "__zipsr_idx"
SGLANG_SPARSE_VAL_XOR_SUFFIX: str = "__zipsr_val_xor"
SGLANG_SPARSE_VAL_OW_SUFFIX: str = "__zipsr_val_ow"
_ALLOWED_MOE_BACKENDS: frozenset[str] = frozenset(
    {"TRITON", "BATCHED_TRITON", "CHECKPOINT_LAYOUT", "UNFUSED"}
)
_BLOCKED_BACKEND_SUBSTRS: tuple[str, ...] = (
    "CUTEDSL",
    "TRTLLM",
    "CUTLASS",
    "MARLIN",
    "DEEPGEMM",
    "DEEP_GEMM",
    "FLASHINFER",
    "REPACK",
    "AITER",
    "EPLB",
    "ONLINE_QUANT",
    "HUMMING",
    "FLYDSL",
    "MOONEP",
    "VLLM_CUTLASS",
    "ROCM_AITER",
)
_BLOCKED_BACKEND_EXACT_TOKENS: frozenset[str] = frozenset({"CPU", "XPU", "OOT", "HPC", "MONE"})
REPACKED_MOE_BACKENDS: frozenset[str] = frozenset(
    {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_MOE_EP_CUTEDSL",
        "FLASHINFER_TRTLLM",
        "FLASHINFER_CUTLASS",
        "CUTLASS_REPACKED",
        "VLLM_CUTLASS",
        "MARLIN",
        "MARLIN_FP8",
        "DEEPGEMM",
        "DEEPGEMM_FP8",
        "DEEP_GEMM",
        "HOPPER_CUTEDSL",
        "HUMMING",
        "FLYDSL",
        "MOONEP",
        "HPC",
        "MONE",
        "ROCM_AITER",
        "AITER_MEGA_MOE",
        "AITER_FLYDSL_MXFP4_BF16",
        "CPU",
        "XPU",
        "OOT",
    }
)
_UNSAFE_REPACKED_MOE_BACKENDS: frozenset[str] = frozenset(
    {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_CUTLASS",
        "FLASHINFER_TRTLLM",
        "AITER",
    }
)
def _norm_moe_backend(val: Any) -> str:
    """Normalize MoE backend names (strip, upper, collapse delimiters to underscores)."""
    if val is None:
        return ""
    s = str(val).strip().upper()
    if not s:
        return ""
    return re.sub(r"[\s./:\\-]+", "_", s)
def _is_blocked_moe_backend(norm: str) -> bool:
    """Return True if a normalized MoE backend is repacked or unsafe for sparse delta sync."""
    if not norm:
        return False
    return (
        norm in _UNSAFE_REPACKED_MOE_BACKENDS
        or norm in REPACKED_MOE_BACKENDS
        or any(tok in norm for tok in _BLOCKED_BACKEND_SUBSTRS)
        or bool(set(norm.split("_")) & _BLOCKED_BACKEND_EXACT_TOKENS)
    )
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
    all_du = torch.cat([p.values_u16.detach().to(device=dev, dtype=torch.uint16).to(torch.int64) for p in grp], dim=0)
    uniq_idx, inv = torch.unique(all_idx, sorted=True, return_inverse=True)
    acc = torch.zeros(int(uniq_idx.numel()), dtype=torch.int64, device=dev)
    acc.scatter_add_(0, inv, all_du)
    net = acc & _MOD16_MASK
    nz = net != 0
    surv_idx = uniq_idx[nz].to(torch.int32)
    patch = SparseTensorDelta(name, surv_idx, net[nz].to(torch.uint16), DELTA_MODE_SIGNED_ULP_MOD16) if surv_idx.numel() > 0 else None
    return patch, int(all_idx.numel()), int(uniq_idx.numel()), int(surv_idx.numel())
def coalesce_signed_delta_patches(patches: Iterable[SparseTensorDelta], *, from_ver: int = 0, to_ver: int = 0) -> CoalescedSignedDeltaResult:
    """Accumulate `DELTA_MODE_SIGNED_ULP_MOD16` patches mod 65536 and drop zero cancellations."""
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for p in patches:
        if p.delta_mode != DELTA_MODE_SIGNED_ULP_MOD16:
            raise ValueError(f"coalesce_signed_delta_patches requires DELTA_MODE_SIGNED_ULP_MOD16 ({DELTA_MODE_SIGNED_ULP_MOD16}), got {p.delta_mode} for {p.name!r}.")
        _validate_sparse_pair(p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16)
        grouped.setdefault(p.name, []).append(p)
    merged, n_in, n_uniq, n_surv = [], 0, 0, 0
    for name, grp in grouped.items():
        patch, di, du, ds = _coalesce_one_signed_group(name, grp)
        n_in, n_uniq, n_surv = n_in + di, n_uniq + du, n_surv + ds
        if patch is not None:
            merged.append(patch)
    cancelled = n_uniq - n_surv
    return CoalescedSignedDeltaResult(int(from_ver), int(to_ver), tuple(merged), n_in, n_uniq, cancelled, n_surv, (cancelled / n_uniq) if n_uniq > 0 else 0.0)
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
def _inspect_static_buffer_pool_node(label: str, obj: Any) -> str:
    cname = type(obj).__name__
    if "StaticBufferPool" in cname:
        return f"{label}:type={cname}"
    og = getattr(obj, "offload_group_size", None)
    if isinstance(og, int) and not isinstance(og, bool) and og > 0:
        return f"{label}.offload_group_size={og}"
    extra_hit = check_offload_map_and_draft_lock(label, obj)
    if extra_hit:
        return extra_hit
    for attr in ("pool", "buffer_pool", "static_buffer_pool"):
        sub = getattr(obj, attr, None)
        if sub is not None and "StaticBufferPool" in type(sub).__name__:
            return f"{label}.{attr}:type={type(sub).__name__}"
    if callable(getattr(obj, "named_parameters", None)):
        for _pn, p in obj.named_parameters():
            p_og = getattr(p, "offload_group_size", 0)
            if p_og and int(p_og) > 0:
                return f"{label}.param.offload_group_size={int(p_og)}"
            if getattr(p, "_cpu_storage", None) is not None:
                return f"{label}.param._cpu_storage"
            pool_h = getattr(p, "_static_buffer_pool", None) or getattr(p, "_prefetch_pool", None)
            if pool_h is not None or "StaticBufferPool" in type(getattr(p, "_offload_pool", None)).__name__:
                return f"{label}.param:StaticBufferPool"
    return ""
def detect_vllm_static_buffer_pool_offload(
    engine: Any = None, model: Any | None = None
) -> tuple[bool, str]:
    """Detect vLLM StaticBufferPool / offload_group_size > 0 prefetch offload via reflection."""
    cfg_attrs = ("vllm_config", "offload_config", "cache_config", "model_config", "parallel_config", "engine_args", "model_runner", "model_executor", "driver_worker", "offloader", "weight_offloader", "model")
    seen: set[int] = set()
    stack: list[tuple[str, Any]] = []
    if engine is not None:
        stack.append(("engine", engine))
        if (eng_inner := getattr(engine, "llm_engine", None)) is not None:
            stack.append(("llm_engine", eng_inner))
    if model is not None:
        stack.append(("model", model))
    while stack:
        label, obj = stack.pop()
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, torch.Tensor)) or id(obj) in seen:
            continue
        seen.add(id(obj))
        if (hit := _inspect_static_buffer_pool_node(label, obj)):
            return True, hit
        for attr in cfg_attrs:
            child = getattr(obj, attr, None)
            if child is not None and id(child) not in seen:
                stack.append((f"{label}.{attr}", child))
    return False, ""
def assert_vllm_static_buffer_pool_safe(
    engine: Any = None, model: Any | None = None, *, context: str = "ZipSRWeightSync"
) -> None:
    """Unconditionally fail closed on vLLM StaticBufferPool / offload_group_size > 0 offload."""
    bad, detail = detect_vllm_static_buffer_pool_offload(engine, model)
    if bad:
        raise RuntimeError(
            f"{context} refused unsafe vLLM StaticBufferPool prefetch offload ({detail}): "
            "in-place reload risks stale prefetch slots, process_weights_after_loading layout "
            "reordering mismatches, and ring-slot aliasing; bare CPU-storage writes are forbidden. "
            "Use --cpu-offload-gb (with offload_group_size=0) for online RLVR weight sync and "
            "verify step-0 reload parity via numdiff-kit weights_sha256."
        )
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
def check_sparse_plannable(
    moe_backend: str | None = None,
    *,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
    engine: Any | None = None,
) -> tuple[bool, str]:
    """Fail-closed vLLM/SGLang `SparsePlan` layout guard matching `formal/AsyncDeltaSync.tla`."""
    if layout != CHECKPOINT_LAYOUT:
        return False, f"unsupported_layout:{layout}"
    norm = _norm_moe_backend(moe_backend)
    if _is_blocked_moe_backend(norm):
        return False, f"repacked_moe_backend:{norm}"
    if is_moe and not use_load_plan:
        return False, "use_load_plan_required_for_moe"
    if is_moe and norm not in _ALLOWED_MOE_BACKENDS:
        return False, f"unverified_moe_backend:{norm or 'NONE'}"
    off_bad, off_detail = detect_vllm_static_buffer_pool_offload(engine, model)
    if off_bad:
        return False, f"vllm_static_buffer_pool_offload:{off_detail}"
    if model is None:
        return True, "ok"
    bad_reason = check_model_eplb_and_aliases(model, use_load_plan=use_load_plan)
    if bad_reason:
        return False, bad_reason
    return _check_vllm_sparse_plannable(model)
def _check_vllm_sparse_plannable(model: Any) -> tuple[bool, str]:
    try:
        from vllm.model_executor.model_loader.reload.plan import check_sparse_plannable as _vllm_chk
    except ImportError:
        return True, "ok"
    if not callable(_vllm_chk):
        return True, "ok"
    try:
        res = _vllm_chk(model)
    except Exception as exc:
        return False, f"vllm_check_sparse_plannable_error:{type(exc).__name__}"
    if isinstance(res, tuple) and len(res) == 2 and not bool(res[0]):
        return False, f"vllm_check_sparse_plannable:{res[1]}"
    if not isinstance(res, tuple) and res is not None and not bool(res):
        return False, "vllm_check_sparse_plannable:false"
    return True, "ok"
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
def compress_delta_zstd1(raw_bytes: bytes) -> bytes:
    """Compress raw delta stream using `zstd -1` (optional `zstandard` pkg or system `zstd` CLI)."""
    try:
        zstd_mod = __import__("zstandard")
        return bytes(zstd_mod.ZstdCompressor(level=1).compress(raw_bytes))
    except ImportError as exc:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available.") from exc
        res = subprocess.run(
            [zstd_bin, "-1", "-q", "-c", f"--stream-size={len(raw_bytes)}"],
            input=raw_bytes,
            capture_output=True,
            check=True,
            timeout=30.0,
        )
        return res.stdout
def _read_stream_bounded(stream: Any, limit: int, deadline: float, timeout_s: float, label: str, on_abort: Any = None) -> bytes:
    out = bytearray()
    while True:
        if time.monotonic() > deadline:
            if on_abort is not None:
                on_abort()
            raise TimeoutError(f"{label} decompression exceeded {timeout_s}s timeout.")
        chunk = stream.read(65536)
        if not chunk:
            return bytes(out)
        if len(out) + len(chunk) > limit:
            if on_abort is not None:
                on_abort()
            raise ValueError(f"{label} output exceeded max_output_bytes={limit}.")
        out.extend(chunk)
def _decompress_zstd_cli(blob: bytes, limit: int, deadline: float, timeout_s: float, exc: ImportError) -> bytes:
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise RuntimeError("Neither python 'zstandard' nor 'zstd' CLI is available.") from exc
    proc = subprocess.Popen([zstd_bin, "-d", "-q", "-c"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    def _feed() -> None:
        try:
            assert proc.stdin is not None
            proc.stdin.write(blob)
        except BrokenPipeError:
            pass
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
    writer = threading.Thread(target=_feed, daemon=True)
    writer.start()
    try:
        assert proc.stdout is not None
        data = _read_stream_bounded(proc.stdout, limit, deadline, timeout_s, "zstd CLI", proc.kill)
        rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        if rc != 0:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            raise RuntimeError(f"zstd CLI failed (rc={rc}): {err.strip()}")
        return data
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        writer.join(timeout=2.0)
def decompress_delta_zstd1(blob: bytes, *, max_output_bytes: int = 256 * 1024 * 1024, timeout_s: float = 30.0) -> bytes:
    """Bounded `zstd -1` decompression protecting against zip-bombs and hung CLI pipes."""
    limit = int(max_output_bytes)
    if limit <= 0:
        raise ValueError(f"max_output_bytes must be > 0, got {max_output_bytes}")
    deadline = time.monotonic() + float(timeout_s)
    try:
        zstd_mod = __import__("zstandard")
    except ImportError as exc:
        return _decompress_zstd_cli(blob, limit, deadline, timeout_s, exc)
    import io
    with zstd_mod.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as reader:
        return _read_stream_bounded(reader, limit, deadline, timeout_s, "zstd")
