# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""vLLM V1 / SGLang sparse delta bridges, flattened buckets, Philox-7 SR cast, MoE & FSDP helpers."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

import torch
import torch.nn as nn

from .branch_table import format_vllm_cache_salt
from .safetensors_stream import compute_canonical_weights_sha256

from .delta_math import (
    _MOD16_MASK,
    _SGLANG_DELTA_MODES,
    _VALID_DELTA_MODES,
    CHECKPOINT_LAYOUT,
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_SIGNED_ULP_MOD16,
    DELTA_MODE_XOR_U16,
    SGLANG_SPARSE_IDX_SUFFIX,
    SGLANG_SPARSE_VAL_OW_SUFFIX,
    SGLANG_SPARSE_VAL_XOR_SUFFIX,
    AnchorFullSyncRequired,
    SparseTensorDelta,
    ZipSRSparseWeightPatch,
    _validate_index_bounds,
    _validate_sparse_pair,
    _validate_target_bf16_contig,
    apply_xor_delta_inplace,
    assert_vllm_static_buffer_pool_safe,
    bf16_to_mono_u16,
    check_sparse_plannable,
    detect_shared_storage_aliases,
    mono_u16_to_bf16_u16,
    validate_sparse_delta_layout,
    validate_stacked_shard_completeness,
)


def _apply_signed_ulp_to_cur(cur: torch.Tensor, p_inv: torch.Tensor, vals_i16: torch.Tensor, ln: int) -> None:
    p_uniq, sub_inv = torch.unique(p_inv, sorted=True, return_inverse=True)
    du_i32 = vals_i16.view(torch.uint16).to(torch.int32)
    if int(p_uniq.numel()) != ln:
        acc = torch.zeros(p_uniq.numel(), dtype=torch.int64, device=cur.device)
        acc.scatter_add_(0, sub_inv, du_i32.to(torch.int64))
        p_inv, du_i32 = p_uniq, (acc & _MOD16_MASK).to(torch.int32)
    cur_u16 = cur.index_select(0, p_inv).view(torch.uint16)
    nxt = mono_u16_to_bf16_u16((bf16_to_mono_u16(cur_u16) + du_i32) & _MOD16_MASK).view(torch.int16)
    cur.index_copy_(0, p_inv, nxt)
def _apply_xor_to_cur(cur: torch.Tensor, p_inv: torch.Tensor, vals_i16: torch.Tensor, ln: int) -> None:
    if int(torch.unique(p_inv).numel()) != ln:
        for i_pos, v_val in zip(p_inv.tolist(), vals_i16.tolist(), strict=True):
            cur[i_pos] = cur[i_pos] ^ v_val
    else:
        cur.index_copy_(0, p_inv, cur.index_select(0, p_inv) ^ vals_i16)
def _concat_patch_indices(group: list[SparseTensorDelta], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]] | None:
    idx_parts = [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in group]
    lengths = [int(t.numel()) for t in idx_parts]
    if sum(lengths) == 0:
        return None
    uniq_idx, all_inv = torch.unique(torch.cat(idx_parts, dim=0), sorted=True, return_inverse=True)
    return uniq_idx, all_inv, lengths
def _apply_coalesce_group(cur: torch.Tensor, dev: torch.device, group: list[SparseTensorDelta], all_inv: torch.Tensor, lengths: list[int]) -> None:
    pos = 0
    for p, ln in zip(group, lengths, strict=True):
        if ln == 0:
            continue
        p_inv, pos = all_inv[pos : pos + ln], pos + ln
        vals_i16 = p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16)
        if p.delta_mode == DELTA_MODE_OVERWRITE_U16:
            cur.index_copy_(0, p_inv, vals_i16)
        elif p.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
            _apply_signed_ulp_to_cur(cur, p_inv, vals_i16, ln)
        else:
            _apply_xor_to_cur(cur, p_inv, vals_i16, ln)
def _coalesce_on_base(bw: torch.Tensor, group: list[SparseTensorDelta], name: str) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_target_bf16_contig(bw, name)
    bw_i16 = bw.view(-1).view(torch.int16)
    packed = _concat_patch_indices(group, bw_i16.device)
    if packed is None:
        return torch.empty(0, dtype=torch.int32, device=bw_i16.device), torch.empty(0, dtype=torch.bfloat16, device=bw_i16.device)
    cur = bw_i16.index_select(0, packed[0]).clone()
    _apply_coalesce_group(cur, bw_i16.device, group, packed[1], packed[2])
    return packed[0].to(torch.int32), cur.view(torch.bfloat16)
def _coalesce_overwrite_no_base(group: list[SparseTensorDelta]) -> tuple[torch.Tensor, torch.Tensor]:
    if len(group) == 1:
        return group[0].indices_i32, group[0].values_u16.view(torch.bfloat16)
    dev = group[-1].indices_i32.device
    packed = _concat_patch_indices(group, dev)
    if packed is None:
        return torch.empty(0, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.bfloat16, device=dev)
    cur, pos = torch.empty(packed[0].numel(), dtype=torch.int16, device=dev), 0
    for p, ln in zip(group, packed[2], strict=True):
        if ln > 0:
            cur.index_copy_(0, packed[1][pos : pos + ln], p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16))
            pos += ln
    return packed[0].to(torch.int32), cur.view(torch.bfloat16)
def _coalesce_name_patches(
    name: str, group: list[SparseTensorDelta], *, base_weights: Mapping[str, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    modes = {int(p.delta_mode) for p in group}
    has_base = base_weights is not None and name in base_weights
    if len(modes) > 1 and not has_base:
        raise ValueError(f"Mixed delta_mode patches for {name!r} require base_weights.")
    if has_base:
        assert base_weights is not None
        return _coalesce_on_base(base_weights[name], group, name)
    if (mode := next(iter(modes))) != DELTA_MODE_OVERWRITE_U16:
        raise ValueError(f"Relative delta patch {name!r} (mode={mode}) requires base_weights.")
    return _coalesce_overwrite_no_base(group)
def build_vllm_sparse_patch_payload(
    patches: Iterable[SparseTensorDelta],
    *,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
    engine: Any | None = None,
    stacked_shard_groups: Mapping[str, Iterable[str]] | None = None,
    loaded_shard_counts: Mapping[str, int] | None = None,
    expected_shard_counts: Mapping[str, int] | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build vLLM `SparseNCCLWeightTransferEngine` payload: `{name: (idx_i32, values_bf16)}`."""
    _reject_removed_vllm_kernels(model, engine)
    ok, reason = check_sparse_plannable(
        moe_backend, is_moe=is_moe, layout=layout, use_load_plan=use_load_plan, model=model, engine=engine
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    if use_load_plan and base_weights is not None:
        alias_bad, alias_detail = detect_shared_storage_aliases(base_weights)
        if alias_bad:
            raise AnchorFullSyncRequired(alias_detail)
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for patch in patches:
        if patch.delta_mode not in _VALID_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={patch.delta_mode} for {patch.name!r}")
        _validate_sparse_pair(patch.indices_i32, patch.values_u16, name=patch.name, expected_val_dtype=torch.uint16)
        grouped.setdefault(patch.name, []).append(patch)
    validate_stacked_shard_completeness(
        grouped.keys(),
        stacked_shard_groups=stacked_shard_groups,
        loaded_shard_counts=loaded_shard_counts,
        expected_shard_counts=expected_shard_counts,
    )
    return {name: _coalesce_name_patches(name, grp, base_weights=base_weights) for name, grp in grouped.items()}
def build_vllm_sparse_weight_patches(
    patches: Iterable[SparseTensorDelta],
    full_shapes: Mapping[str, tuple[int, ...] | torch.Size],
    *,
    base_weights: Mapping[str, torch.Tensor] | None = None,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
) -> list[Any]:
    """Build vLLM `SparseWeightPatch(name, indices, values, full_shape)` objects."""
    payload = build_vllm_sparse_patch_payload(
        patches, base_weights=base_weights, moe_backend=moe_backend, is_moe=is_moe,
        layout=layout, use_load_plan=use_load_plan, model=model,
    )
    patch_cls: type[Any] = ZipSRSparseWeightPatch
    try:
        from vllm.distributed.weight_transfer.sparse_nccl_engine import (
            SparseWeightPatch as _VLLMSparseWeightPatch,
        )
        patch_cls = _VLLMSparseWeightPatch
    except ImportError:
        pass
    return [
        patch_cls(name=name, indices=idx_i32, values=vals_bf16, full_shape=_validate_patch_shape(name, full_shapes, idx_i32))
        for name, (idx_i32, vals_bf16) in payload.items()
    ]
def _validate_patch_shape(name: str, full_shapes: Mapping[str, tuple[int, ...] | torch.Size], idx_i32: torch.Tensor) -> tuple[int, ...]:
    if name not in full_shapes:
        raise KeyError(f"Missing full_shape for sparse weight patch {name!r}.")
    shape_t = tuple(int(d) for d in full_shapes[name])
    if any(d < 0 for d in shape_t):
        raise ValueError(f"Negative dimension in full_shape {shape_t} for {name!r}.")
    total = math.prod(shape_t)
    if idx_i32.numel() > 0:
        if total == 0:
            raise ValueError(f"Non-empty indices ({idx_i32.numel()}) for zero-element {name!r}.")
        lo, hi = int(idx_i32.min().item()), int(idx_i32.max().item())
        if lo < 0 or hi >= total:
            raise ValueError(f"Index out of bounds [{lo}, {hi}] for {name!r} (numel={total}).")
    return shape_t
@torch.no_grad()
def apply_vllm_sparse_patch(
    target_params: Mapping[str, torch.Tensor],
    payload: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    model: Any | None = None,
    engine: Any | None = None,
    header_sig: Mapping[str, Any] | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
    weight_version: int | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> int:
    """Single-GPU / test helper applying `(indices_i32, values_bf16)` OVERWRITE patches."""
    _reject_removed_vllm_kernels(model, engine)
    assert_vllm_static_buffer_pool_safe(engine, model, context="apply_vllm_sparse_patch")
    for tgt in target_params.values():
        if int(getattr(tgt, "offload_group_size", 0) or 0) > 0 or getattr(tgt, "_static_buffer_pool", None) is not None:
            assert_vllm_static_buffer_pool_safe(tgt, context="apply_vllm_sparse_patch")
    if header_sig is not None:
        validate_sparse_delta_layout(
            header_sig, target_moe_backend=moe_backend, target_w13_layout_tag=target_w13_layout_tag,
            allow_repack_reload=allow_repack_reload, target_layer_names=target_params.keys(),
        )
    ok, reason = check_sparse_plannable(moe_backend, is_moe=is_moe, layout=layout, use_load_plan=use_load_plan, model=model, engine=engine)
    if not ok:
        raise AnchorFullSyncRequired(reason)
    validated: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for name, (idx_i32, vals_bf16) in payload.items():
        if name not in target_params:
            raise KeyError(f"Missing target parameter {name!r} for sparse patch apply.")
        tgt = target_params[name]
        _validate_target_bf16_contig(tgt, name)
        _validate_sparse_pair(idx_i32, vals_bf16, name=name, expected_val_dtype=torch.bfloat16)
        _validate_index_bounds(idx_i32, tgt.numel(), name)
        validated.append((tgt, idx_i32, vals_bf16))
    applied = 0
    for tgt, idx_i32, vals_bf16 in validated:
        if idx_i32.numel() > 0:
            idx64 = idx_i32.to(device=tgt.device, dtype=torch.int64)
            tgt.view(-1).index_copy_(0, idx64, vals_bf16.to(device=tgt.device, dtype=torch.bfloat16))
            applied += int(idx64.numel())
    notify_post_inplace_sync(post_inplace_sync_hooks, weight_version, target_params)
    return applied
def encode_sglang_sparse_named_tensors(
    patches: Iterable[SparseTensorDelta],
) -> list[tuple[str, torch.Tensor]]:
    """Encode sparse deltas as plain `(name, torch.Tensor)` pairs for SGLang `_unwrap_tensor`."""
    out: list[tuple[str, torch.Tensor]] = []
    for p in patches:
        if p.delta_mode not in _SGLANG_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={p.delta_mode} for {p.name!r}")
        _validate_sparse_pair(p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16)
        suf = SGLANG_SPARSE_VAL_XOR_SUFFIX if p.delta_mode == DELTA_MODE_XOR_U16 else SGLANG_SPARSE_VAL_OW_SUFFIX
        out.append((f"{p.name}{SGLANG_SPARSE_IDX_SUFFIX}", p.indices_i32))
        out.append((f"{p.name}{suf}", p.values_u16))
    return out
def _coerce_sparse_vals_u16(vals: torch.Tensor, name: str) -> torch.Tensor:
    if vals.dtype == torch.bfloat16:
        return vals.view(torch.uint16)
    if vals.dtype == torch.uint16:
        return vals
    raise TypeError(f"Patch {name!r} values must be uint16 or bfloat16, got {vals.dtype}.")
def _register_sglang_suffix(
    name: str,
    item: Any,
    pending_idx: dict[str, torch.Tensor],
    pending_val: dict[str, tuple[torch.Tensor, int]],
    pair_order: list[str],
    seen: set[str],
) -> bool:
    if name.endswith(SGLANG_SPARSE_IDX_SUFFIX):
        base = name[: -len(SGLANG_SPARSE_IDX_SUFFIX)]
        if not base or not isinstance(item, torch.Tensor):
            raise ValueError(f"Invalid sparse index entry {name!r}.")
        if base in pending_idx:
            raise ValueError(f"Duplicate sparse index tensor for {base!r}: {name!r}.")
        pending_idx[base] = item
        if base not in seen:
            seen.add(base)
            pair_order.append(base)
        return True
    for suffix, mode in (
        (SGLANG_SPARSE_VAL_XOR_SUFFIX, DELTA_MODE_XOR_U16),
        (SGLANG_SPARSE_VAL_OW_SUFFIX, DELTA_MODE_OVERWRITE_U16),
    ):
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            if not base or not isinstance(item, torch.Tensor):
                raise ValueError(f"Invalid sparse value entry {name!r}.")
            if base in pending_val:
                raise ValueError(f"Duplicate or conflicting sparse value tensor for {base!r}: {name!r}.")
            pending_val[base] = (item, mode)
            if base not in seen:
                seen.add(base)
                pair_order.append(base)
            return True
    return False
def _collect_sglang_plan(named_tensors: Iterable[tuple[str, Any]], targets: Mapping[str, torch.Tensor]) -> list[tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]]:
    plan: list[tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]] = []
    p_idx: dict[str, torch.Tensor] = {}
    p_val: dict[str, tuple[torch.Tensor, int]] = {}
    pair_order: list[str] = []
    seen: set[str] = set()
    for name, item in named_tensors:
        if not _register_sglang_suffix(name, item, p_idx, p_val, pair_order, seen):
            plan.append(_resolve_sglang_direct_item(name, item, targets))
    _append_sglang_pairs(plan, pair_order, p_idx, p_val, targets)
    return plan
@torch.no_grad()
def sglang_zipsr_sparse_weight_loader(
    model: nn.Module, named_tensors: Iterable[tuple[str, Any]], *,
    moe_backend: str | None = None, is_moe: bool = False, layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True, header_sig: Mapping[str, Any] | None = None,
    target_w13_layout_tag: str = "canonical_gate_up", allow_repack_reload: bool = False,
    weight_version: int | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> int:
    """Zero-fork SGLang `--custom-weight-loader` accepting tensor pairs, dense tensors, or deltas."""
    if header_sig is not None:
        validate_sparse_delta_layout(
            header_sig, target_moe_backend=moe_backend, target_w13_layout_tag=target_w13_layout_tag,
            allow_repack_reload=allow_repack_reload, target_layer_names=(n for n, _p in model.named_parameters()),
        )
    ok, reason = check_sparse_plannable(moe_backend, is_moe=is_moe, layout=layout, use_load_plan=use_load_plan)
    if not ok:
        raise AnchorFullSyncRequired(reason)
    for flag in ("enable_eplb", "quantizes_on_load", "allow_rocm_bf16x3_router_gemm"):
        if bool(getattr(model, flag, False)):
            raise AnchorFullSyncRequired(f"model_{flag}")
    targets = {**dict(model.named_buffers()), **dict(model.named_parameters())}
    plan = _collect_sglang_plan(named_tensors, targets)
    for tgt, payload in plan:
        apply_xor_delta_inplace(tgt, payload) if isinstance(payload, SparseTensorDelta) else tgt.copy_(payload.to(device=tgt.device, dtype=tgt.dtype))
    notify_post_inplace_sync(post_inplace_sync_hooks, weight_version, targets)
    return len(plan)
def _resolve_sglang_direct_item(name: str, item: Any, targets: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]:
    tgt = targets.get(name)
    if tgt is None:
        raise KeyError(f"Parameter/buffer {name!r} not found in model.")
    if isinstance(item, SparseTensorDelta):
        if item.delta_mode not in _SGLANG_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={item.delta_mode} for {name!r}")
        _validate_target_bf16_contig(tgt, name)
        _validate_sparse_pair(item.indices_i32, item.values_u16, name=name, expected_val_dtype=torch.uint16)
        _validate_index_bounds(item.indices_i32, tgt.numel(), name)
        return tgt, item
    if isinstance(item, tuple) and len(item) in (2, 3):
        mode = int(item[2]) if len(item) == 3 else DELTA_MODE_OVERWRITE_U16
        if mode not in _SGLANG_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={mode} for {name!r}")
        _validate_target_bf16_contig(tgt, name)
        if not isinstance(item[0], torch.Tensor) or not isinstance(item[1], torch.Tensor):
            raise TypeError(f"Sparse tuple for {name!r} must contain Tensor elements.")
        vals_u16 = _coerce_sparse_vals_u16(item[1], name)
        _validate_sparse_pair(item[0], vals_u16, name=name, expected_val_dtype=torch.uint16)
        _validate_index_bounds(item[0], tgt.numel(), name)
        return tgt, SparseTensorDelta(name, item[0], vals_u16, mode)
    if isinstance(item, torch.Tensor):
        if item.shape != tgt.shape:
            raise ValueError(f"Dense weight shape mismatch for {name!r}: {tuple(item.shape)} vs {tuple(tgt.shape)}")
        return tgt, item
    raise TypeError(f"Unsupported SGLang weight payload for {name!r}: {type(item).__name__}")
def _append_sglang_pairs(plan: list[tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]], pair_order: list[str], p_idx: dict[str, torch.Tensor], p_val: dict[str, tuple[torch.Tensor, int]], targets: Mapping[str, torch.Tensor]) -> None:
    if orphan_idx := sorted(set(p_idx) - set(p_val)):
        raise ValueError(f"Orphan {SGLANG_SPARSE_IDX_SUFFIX} tensor(s) without values: {orphan_idx}")
    if orphan_val := sorted(set(p_val) - set(p_idx)):
        raise ValueError(f"Orphan sparse value tensor(s) without {SGLANG_SPARSE_IDX_SUFFIX}: {orphan_val}")
    for base in pair_order:
        tgt = targets.get(base)
        if tgt is None:
            raise KeyError(f"Parameter/buffer {base!r} not found in model.")
        _validate_target_bf16_contig(tgt, base)
        vals_u16 = _coerce_sparse_vals_u16(p_val[base][0], base)
        _validate_sparse_pair(p_idx[base], vals_u16, name=base, expected_val_dtype=torch.uint16)
        _validate_index_bounds(p_idx[base], tgt.numel(), base)
        plan.append((tgt, SparseTensorDelta(base, p_idx[base], vals_u16, p_val[base][1])))
_REMOVED_VLLM_V036_KERNELS: frozenset[str] = frozenset({"gptq_gemm", "exllamalinearkernel", "exllama_linear_kernel"})


def _norm_kernel_token(val: Any) -> str:
    return str(val).strip().lower().replace("-", "_").replace(" ", "_")


def is_removed_vllm_quant_kernel(obj: Any) -> bool:
    """Return True if `obj` references removed vLLM v0.36.0+ `gptq_gemm` / `ExllamaLinearKernel`."""
    if obj is None:
        return False
    if isinstance(obj, str):
        tok = _norm_kernel_token(obj)
        return any(rem in tok for rem in _REMOVED_VLLM_V036_KERNELS)
    cname = _norm_kernel_token(type(obj).__name__)
    if any(rem in cname for rem in _REMOVED_VLLM_V036_KERNELS):
        return True
    for attr in ("quant_kernel", "linear_kernel", "quant_method", "linear_method", "kernel_name"):
        sub = getattr(obj, attr, None)
        if sub is not None and sub is not obj and is_removed_vllm_quant_kernel(sub):
            return True
    return False


def _reject_removed_vllm_kernels(model: Any, engine: Any) -> None:
    if is_removed_vllm_quant_kernel(model) or is_removed_vllm_quant_kernel(engine):
        raise AnchorFullSyncRequired("removed_vllm_v036_quant_kernel")
    if model is not None and callable(getattr(model, "modules", None)):
        for mod in model.modules():
            if is_removed_vllm_quant_kernel(mod):
                raise AnchorFullSyncRequired(f"removed_vllm_v036_quant_kernel:{type(mod).__name__}")


class WeightChecksumProvider(Protocol):
    """Pluggable full-tensor weight checksum provider (256-bit minimum, never 64KB sampled)."""

    algorithm: str
    digest_bits: int
    is_sampled: bool

    def compute_digest(self, weights: Mapping[str, torch.Tensor]) -> str: ...


class FullTensorSHA256ChecksumProvider:
    """Default zero-NumPy full-tensor canonical SHA-256 weight checksum provider."""

    algorithm: str = "sha256_full_tensor"
    digest_bits: int = 256
    is_sampled: bool = False

    def compute_digest(self, weights: Mapping[str, torch.Tensor]) -> str:
        return compute_canonical_weights_sha256(weights)


class DeviceBlake3ChecksumProvider:
    """Device-native 32-byte BLAKE3-256 checksum adapter (zero full-tensor D2H copy)."""

    algorithm: str = "blake3_256_device"
    digest_bits: int = 256
    is_sampled: bool = False

    def __init__(self, blake3_fn: Callable[[Mapping[str, torch.Tensor]], bytes | bytearray | str]) -> None:
        if not callable(blake3_fn):
            raise TypeError("blake3_fn must be callable.")
        self._blake3_fn = blake3_fn

    def compute_digest(self, weights: Mapping[str, torch.Tensor]) -> str:
        raw = self._blake3_fn(weights)
        if isinstance(raw, (bytes, bytearray)):
            if len(raw) != 32:
                raise ValueError(f"BLAKE3-256 device digest must be 32 bytes, got {len(raw)}.")
            return raw.hex()
        hex_str = str(raw).strip().lower()
        if len(hex_str) != 64:
            raise ValueError(f"BLAKE3-256 hex digest must be 64 chars (32 bytes), got {len(hex_str)}.")
        return hex_str


def resolve_weight_checksum_provider(
    engine: Any = None, *, provider: WeightChecksumProvider | None = None
) -> WeightChecksumProvider:
    """Resolve full-tensor checksum provider; reject sampled / <256-bit hashes; detect native BLAKE3-256."""
    if provider is not None:
        if bool(getattr(provider, "is_sampled", False)) or int(getattr(provider, "digest_bits", 256)) < 256:
            raise ValueError("Refusing sampled or <256-bit weight checksum provider; full-tensor >=256-bit required.")
        return provider
    if engine is not None:
        for attr in ("compute_weights_blake3_256", "blake3_256_weights"):
            fn = getattr(engine, attr, None)
            if callable(fn):
                return DeviceBlake3ChecksumProvider(fn)
    return FullTensorSHA256ChecksumProvider()


def verify_weights_checksum(
    train_weights: Mapping[str, torch.Tensor],
    rollout_weights: Mapping[str, torch.Tensor],
    *,
    provider: WeightChecksumProvider | None = None,
    engine: Any = None,
) -> tuple[str, str]:
    """Verify full-tensor parity across train/rollout weights; fail closed on any 1-byte tamper."""
    prov = resolve_weight_checksum_provider(engine, provider=provider)
    exp_hex, act_hex = prov.compute_digest(train_weights), prov.compute_digest(rollout_weights)
    if exp_hex != act_hex:
        raise AnchorFullSyncRequired(f"weight_checksum_mismatch:{prov.algorithm}:{exp_hex[:16]}!={act_hex[:16]}")
    return exp_hex, act_hex


def notify_post_inplace_sync(
    hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None,
    weight_version: int | None,
    synced_weights: Mapping[str, torch.Tensor],
) -> None:
    """Invoke post-in-place-sync callbacks so derived packed caches refresh even when `data_ptr()` is unchanged."""
    if not hooks:
        return
    ver = 0 if weight_version is None else int(weight_version)
    for hook in hooks:
        hook(ver, synced_weights)


class DerivedPackedWeightCache:
    """Derived packed-weight cache keyed strictly by `(weight_version, data_ptr)` (never `data_ptr` alone)."""

    def __init__(self, pack_fn: Callable[[torch.Tensor], Any]) -> None:
        self._pack_fn = pack_fn
        self._entries: dict[str, tuple[int, int, Any]] = {}
        self.repack_count: int = 0
        self.current_version: int = 0

    def get_packed(self, name: str, weight: torch.Tensor, *, weight_version: int | None = None) -> Any:
        ver = self.current_version if weight_version is None else int(weight_version)
        ptr = int(weight.data_ptr())
        hit = self._entries.get(name)
        if hit is not None and hit[0] == ver and hit[1] == ptr:
            return hit[2]
        packed = self._pack_fn(weight)
        self._entries[name] = (ver, ptr, packed)
        self.repack_count += 1
        return packed

    def on_inplace_sync(self, weight_version: int, synced_weights: Mapping[str, torch.Tensor]) -> None:
        ver = int(weight_version)
        self.current_version = max(self.current_version, ver)
        for name, weight in synced_weights.items():
            if name in self._entries:
                self._entries[name] = (ver, int(weight.data_ptr()), self._pack_fn(weight))
                self.repack_count += 1


class SGLangImmutableVersionSession:
    """Per-request frozen `(branch_tag, head_ver)` session preventing mid-request streaming UAF."""

    __slots__ = ("_branch_tag", "_head_ver", "_layout_sig_u64", "_cache_salt", "_closed", "_frozen")
    _branch_tag: str
    _head_ver: int
    _layout_sig_u64: int
    _cache_salt: str
    _closed: bool
    _frozen: bool

    def __init__(self, branch_tag: str, head_ver: int, *, layout_sig_u64: int = 0) -> None:
        salt = format_vllm_cache_salt(branch_tag, head_ver, layout_sig_u64)
        object.__setattr__(self, "_branch_tag", str(branch_tag).strip())
        object.__setattr__(self, "_head_ver", int(head_ver))
        object.__setattr__(self, "_layout_sig_u64", int(layout_sig_u64))
        object.__setattr__(self, "_cache_salt", salt)
        object.__setattr__(self, "_closed", False)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise RuntimeError(f"SGLangImmutableVersionSession is immutable during request lifetime; cannot set {name!r}.")
        object.__setattr__(self, name, value)

    @property
    def branch_tag(self) -> str:
        return str(self._branch_tag)

    @property
    def head_ver(self) -> int:
        return int(self._head_ver)

    @property
    def cache_salt(self) -> str:
        return str(self._cache_salt)

    def assert_version(self, branch_tag: str, head_ver: int) -> None:
        if str(branch_tag).strip() != self._branch_tag or int(head_ver) != self._head_ver:
            raise RuntimeError(
                f"Cannot mutate SGLang request version mid-session: pinned ({self._branch_tag!r}, {self._head_ver}), "
                f"got ({branch_tag!r}, {head_ver}); open a new request."
            )

    @staticmethod
    def require_flexkv_safe(*, flexkv_enabled: bool = False, namespace_isolated: bool = False) -> None:
        if flexkv_enabled and not namespace_isolated:
            raise AnchorFullSyncRequired("flexkv_cross_namespace_flush_radix_required")


_VALID_BACKENDS: tuple[str, ...] = ("vllm_v1", "sglang")
_VALID_TRANSPORTS: tuple[str, ...] = ("auto", "colocate_ipc", "nccl_bucketed")
_VALID_CAST_MODES: tuple[str, ...] = ("sr", "rtn")
__all__ = [
    "DerivedPackedWeightCache",
    "DeviceBlake3ChecksumProvider",
    "FlattenedTensorMetadata",
    "FullTensorSHA256ChecksumProvider",
    "SGLangImmutableVersionSession",
    "WeightChecksumProvider",
    "ZipSRFlattenedTensorBucket",
    "_ipc_shareable_allocations",
    "apply_vllm_sparse_patch",
    "build_vllm_sparse_patch_payload",
    "build_vllm_sparse_weight_patches",
    "default_moe_weight_mapper",
    "encode_sglang_sparse_named_tensors",
    "format_vllm_cache_salt",
    "is_removed_vllm_quant_kernel",
    "notify_post_inplace_sync",
    "pack_flattened_bucket_payloads",
    "resolve_sglang_bucket_primitives",
    "resolve_weight_checksum_provider",
    "sglang_zipsr_sparse_weight_loader",
    "sr_cast_fp32_to_bf16",
    "verify_weights_checksum",
]

from .bridges_buckets import (
    FlattenedTensorMetadata,  # noqa: F401
    ZipSRFlattenedTensorBucket,  # noqa: F401
    _dtype_elem_size,  # noqa: F401
    _group_bucket_by_dtype,  # noqa: F401
    _ipc_shareable_allocations,  # noqa: F401
    _is_fsdp_duck,  # noqa: F401
    _iter_fsdp_scopes,  # noqa: F401
    _maybe_unshard_module,  # noqa: F401
    _pack_named_bucket,  # noqa: F401
    _pack_step_shard_counter,  # noqa: F401
    _sr_cast_fp32_to_bf16_triton_kernel,  # noqa: F401
    _storage_ptr,  # noqa: F401
    _sync_accelerator_stream,  # noqa: F401
    _unwrap_global,  # noqa: F401
    _validate_raw_bucket,  # noqa: F401
    default_moe_weight_mapper,  # noqa: F401
    pack_flattened_bucket_payloads,  # noqa: F401
    resolve_sglang_bucket_primitives,  # noqa: F401
    sr_cast_fp32_to_bf16,  # noqa: F401
)
