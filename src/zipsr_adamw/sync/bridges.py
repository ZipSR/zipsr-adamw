# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""vLLM V1 / SGLang sparse delta bridges, flattened buckets, Philox-7 SR cast, MoE & FSDP helpers."""
from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.primitives import to_signed_i64
from ..core.primitives import unwrap_local as _unwrap_local
from ..kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    tl,
    triton,
    triton_launch_kwargs,
)
from ..kernels.triton_v3 import _fp32_to_bf16_sr_u16_triton, _philox4x32_scalar_hi
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32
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
def _coalesce_on_base(bw: torch.Tensor, group: list[SparseTensorDelta], name: str) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_target_bf16_contig(bw, name)
    bw_i16 = bw.view(-1).view(torch.int16)
    packed = _concat_patch_indices(group, bw_i16.device)
    if packed is None:
        return torch.empty(0, dtype=torch.int32, device=bw_i16.device), torch.empty(0, dtype=torch.bfloat16, device=bw_i16.device)
    uniq_idx, all_inv, lengths = packed
    cur, pos = bw_i16.index_select(0, uniq_idx).clone(), 0
    for p, ln in zip(group, lengths, strict=True):
        if ln == 0:
            continue
        p_inv, pos = all_inv[pos : pos + ln], pos + ln
        vals_i16 = p.values_u16.detach().to(device=bw_i16.device, dtype=torch.uint16).view(torch.int16)
        if p.delta_mode == DELTA_MODE_OVERWRITE_U16:
            cur.index_copy_(0, p_inv, vals_i16)
        elif p.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
            _apply_signed_ulp_to_cur(cur, p_inv, vals_i16, ln)
        else:
            _apply_xor_to_cur(cur, p_inv, vals_i16, ln)
    return uniq_idx.to(torch.int32), cur.view(torch.bfloat16)
def _coalesce_name_patches(
    name: str,
    group: list[SparseTensorDelta],
    *,
    base_weights: Mapping[str, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    modes = {int(p.delta_mode) for p in group}
    has_base = base_weights is not None and name in base_weights
    if len(modes) > 1 and not has_base:
        raise ValueError(f"Mixed delta_mode patches for {name!r} require base_weights.")
    if has_base:
        assert base_weights is not None
        return _coalesce_on_base(base_weights[name], group, name)
    mode = next(iter(modes))
    if mode != DELTA_MODE_OVERWRITE_U16:
        raise ValueError(f"Relative delta patch {name!r} (mode={mode}) requires base_weights.")
    if len(group) == 1:
        return group[0].indices_i32, group[0].values_u16.view(torch.bfloat16)
    dev = group[-1].indices_i32.device
    packed = _concat_patch_indices(group, dev)
    if packed is None:
        return torch.empty(0, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.bfloat16, device=dev)
    uniq_idx, all_inv, lengths = packed
    cur, pos = torch.empty(uniq_idx.numel(), dtype=torch.int16, device=dev), 0
    for p, ln in zip(group, lengths, strict=True):
        if ln > 0:
            cur.index_copy_(0, all_inv[pos : pos + ln], p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16))
            pos += ln
    return uniq_idx.to(torch.int32), cur.view(torch.bfloat16)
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
) -> int:
    """Single-GPU / test helper applying `(indices_i32, values_bf16)` OVERWRITE patches."""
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
@torch.no_grad()
def sglang_zipsr_sparse_weight_loader(
    model: nn.Module,
    named_tensors: Iterable[tuple[str, Any]],
    *,
    moe_backend: str | None = None,
    is_moe: bool = False,
    layout: str = CHECKPOINT_LAYOUT,
    use_load_plan: bool = True,
    header_sig: Mapping[str, Any] | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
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
    plan: list[tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]] = []
    p_idx: dict[str, torch.Tensor] = {}
    p_val: dict[str, tuple[torch.Tensor, int]] = {}
    pair_order: list[str] = []
    seen: set[str] = set()
    for name, item in named_tensors:
        if not _register_sglang_suffix(name, item, p_idx, p_val, pair_order, seen):
            plan.append(_resolve_sglang_direct_item(name, item, targets))
    _append_sglang_pairs(plan, pair_order, p_idx, p_val, targets)
    for tgt, payload in plan:
        if isinstance(payload, SparseTensorDelta):
            apply_xor_delta_inplace(tgt, payload)
        else:
            tgt.copy_(payload.to(device=tgt.device, dtype=tgt.dtype))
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
_VALID_BACKENDS: tuple[str, ...] = ("vllm_v1", "sglang")
_VALID_TRANSPORTS: tuple[str, ...] = ("auto", "colocate_ipc", "nccl_bucketed")
_VALID_CAST_MODES: tuple[str, ...] = ("sr", "rtn")
_SR_CAST_BLOCK: int = 1024
_MOE_GATE_UP_RE = re.compile(r"^(?P<prefix>.*?)(?:\.experts)?\.(?:gate_up_proj|w13(?:_weight|\.weight)?)$")
_MOE_DOWN_RE = re.compile(r"^(?P<prefix>.*?)(?:\.experts)?\.(?:down_proj|w2(?:_weight|\.weight)?)$")
@_triton_jit
def _sr_cast_fp32_to_bf16_triton_kernel(
    in_ptr, out_ptr, numel_i64, base_seed_i64, step_counter_i64,
    N_ROUNDS: tl.constexpr, BLOCK: tl.constexpr = 1024,
):
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs_i64 = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs_i64 < numel_i64.to(tl.int64)
    seed_u64 = tl.full((), base_seed_i64, dtype=tl.int64).to(tl.uint64)
    step_u64 = tl.full((), step_counter_i64, dtype=tl.int64).to(tl.uint64)
    c2_s = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_s = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    x_f32 = tl.load(in_ptr + offs_i64, mask=mask, other=0.0).to(tl.float32)
    c0_vec = (offs_i64 & 0xFFFFFFFF).to(tl.uint32)
    c1_s = ((tile_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    ctr0, _c1, _c2, _c3 = _philox4x32_scalar_hi(
        seed_u64, c0_vec, c1_s, c2_s, c3_s, N_ROUNDS=N_ROUNDS, VEC_LEN=BLOCK
    )
    tl.store(out_ptr + offs_i64, _fp32_to_bf16_sr_u16_triton(x_f32, ctr0 & 0xFFFF), mask=mask)
def _pack_step_shard_counter(step: int, shard_index: int) -> int:
    return ((int(step) & 0xFFFFFFFF) << 32) | (int(shard_index) & 0xFFFFFFFF)
def sr_cast_fp32_to_bf16(
    tensor: torch.Tensor,
    *,
    seed: int = 0,
    step: int = 0,
    shard_index: int = 0,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_fused_triton: bool = True,
) -> torch.Tensor:
    """Unbiased deterministic Philox-4x32-7 FP32 -> BF16 stochastic rounding cast."""
    if tensor.dtype == torch.bfloat16:
        return tensor
    x = tensor.detach().to(dtype=torch.float32).contiguous()
    numel = x.numel()
    if numel == 0:
        return torch.empty(tensor.shape, dtype=torch.bfloat16, device=tensor.device)
    step_counter = _pack_step_shard_counter(step, shard_index)
    if use_fused_triton and TRITON_ZIPSR_AVAILABLE and x.device.type in ("cuda", "xpu"):
        out = torch.empty(tensor.shape, dtype=torch.bfloat16, device=x.device)
        lk = triton_launch_kwargs(x.device, kernel_fn=_sr_cast_fp32_to_bf16_triton_kernel)
        _sr_cast_fp32_to_bf16_triton_kernel[(triton.cdiv(numel, _SR_CAST_BLOCK),)](
            x, out, int(numel), to_signed_i64(int(seed)), to_signed_i64(step_counter),
            N_ROUNDS=int(philox_rounds), BLOCK=_SR_CAST_BLOCK, **lk,
        )
        return out
    offsets = torch.arange(numel, dtype=torch.int64, device=x.device)
    ctr0, _c1, _c2, _c3 = philox4x32(int(seed), offsets, step_counter=step_counter, n_rounds=int(philox_rounds))
    return fp32_to_bf16_sr_u16(x.reshape(-1), ctr0 & 0xFFFF).view(tensor.shape)
def default_moe_weight_mapper(
    name: str, tensor: torch.Tensor, *, target_layout: Literal["fused", "per_expert"] = "fused"
) -> list[tuple[str, torch.Tensor]]:
    """Map 3D (`[E, 2F, D]` / `[E, D, F]`) or 4D (`[E, 2, F, D]`) grouped MoE tensors."""
    if target_layout not in ("fused", "per_expert"):
        raise ValueError(f"target_layout must be 'fused' or 'per_expert', got {target_layout!r}")
    if tensor.ndim not in (3, 4):
        return [(name, tensor)]
    m_gu = _MOE_GATE_UP_RE.match(name)
    if m_gu is not None:
        base = f"{m_gu.group('prefix')}.experts" if m_gu.group("prefix") else "experts"
        if tensor.ndim == 4:
            if tensor.shape[1] != 2:
                raise ValueError(f"Expected 4D gate_up dim 1 == 2 for {name!r}, got {tuple(tensor.shape)}")
            if target_layout == "fused":
                return [(f"{base}.w13_weight", tensor.reshape(tensor.shape[0], 2 * tensor.shape[2], tensor.shape[3]))]
            return [(k, v) for e in range(tensor.shape[0]) for k, v in ((f"{base}.{e}.gate_proj.weight", tensor[e, 0]), (f"{base}.{e}.up_proj.weight", tensor[e, 1]))]
        if target_layout == "fused":
            return [(f"{base}.w13_weight", tensor)]
        if tensor.shape[1] % 2 != 0:
            raise ValueError(f"Expected even fused gate_up dim 1 for {name!r}, got {tuple(tensor.shape)}")
        half = tensor.shape[1] // 2
        return [(k, v) for e in range(tensor.shape[0]) for k, v in ((f"{base}.{e}.gate_proj.weight", tensor[e, :half]), (f"{base}.{e}.up_proj.weight", tensor[e, half:]))]
    m_dn = _MOE_DOWN_RE.match(name)
    if m_dn is not None:
        if tensor.ndim == 4:
            raise ValueError(f"Expected 3D down_proj/w2 for {name!r}, got 4D {tuple(tensor.shape)}")
        base = f"{m_dn.group('prefix')}.experts" if m_dn.group("prefix") else "experts"
        if target_layout == "fused":
            return [(f"{base}.w2_weight", tensor)]
        return [(f"{base}.{e}.down_proj.weight", tensor[e]) for e in range(tensor.shape[0])]
    return [(name, tensor)]
@contextlib.contextmanager
def _maybe_unshard_module(module: nn.Module) -> Iterator[None]:
    unshard, reshard = getattr(module, "unshard", None), getattr(module, "reshard", None)
    if callable(unshard) and callable(reshard):
        unshard()
        try:
            yield
        finally:
            reshard()
    else:
        yield
def _storage_ptr(t: torch.Tensor) -> int:
    tl_loc = _unwrap_local(t)
    return int(tl_loc.untyped_storage().data_ptr()) + int(tl_loc.storage_offset() * tl_loc.element_size())
def _is_fsdp_duck(module: nn.Module) -> bool:
    return callable(getattr(module, "unshard", None)) and callable(getattr(module, "reshard", None))
def _unwrap_global(t: torch.Tensor) -> torch.Tensor:
    return t.full_tensor() if hasattr(t, "full_tensor") else t
def _sync_accelerator_stream() -> None:
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()
    elif hasattr(torch, "accelerator") and callable(getattr(torch.accelerator, "is_available", None)):
        try:
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
        except Exception:
            pass
def _iter_fsdp_scopes(
    model: nn.Module, *, fsdp2_layerwise_unshard: bool
) -> Iterator[tuple[bool, list[tuple[str, torch.Tensor]]]]:
    if not fsdp2_layerwise_unshard:
        yield False, list(model.named_parameters())
        return
    fsdp_layers = [
        (m_name, mod)
        for m_name, mod in model.named_modules()
        if _is_fsdp_duck(mod) and not any(c is not mod and _is_fsdp_duck(c) for c in mod.modules())
    ]
    if not fsdp_layers:
        yield False, list(model.named_parameters())
        return
    covered: set[str] = set()
    for m_name, mod in fsdp_layers:
        with _maybe_unshard_module(mod):
            items = [(f"{m_name}.{pn}" if m_name else pn, p) for pn, p in mod.named_parameters()]
            covered.update(n for n, _ in items)
            yield True, items
    rem: list[tuple[str, torch.Tensor]] = [(n, p) for n, p in model.named_parameters() if n not in covered]
    if rem:
        yield False, rem
def _dtype_elem_size(dtype: torch.dtype) -> int:
    try:
        return max(1, int(torch.empty((), dtype=dtype).element_size()))
    except Exception:
        return 1
@dataclass(frozen=True)
class FlattenedTensorMetadata:
    """Per-tensor slice metadata matching SGLang `FlattenedTensorMetadata`."""
    name: str
    shape: torch.Size
    dtype: torch.dtype
    start_idx: int
    end_idx: int
    numel: int
class ZipSRFlattenedTensorBucket:
    """Pure-PyTorch multi-dtype aligned flattened uint8 tensor bucket."""
    supports_multi_dtypes: bool = True
    def __init__(self, named_tensors: Sequence[tuple[str, torch.Tensor]] | Iterable[tuple[str, torch.Tensor]] | None = None, flattened_tensor: torch.Tensor | None = None, metadata: list[FlattenedTensorMetadata] | None = None, *, sglang_byte_numel: bool = False) -> None:
        self._sglang_byte_numel = bool(sglang_byte_numel)
        if named_tensors is not None:
            self._flattened_tensor, self._metadata = _pack_named_bucket(list(named_tensors), self._sglang_byte_numel)
            return
        if flattened_tensor is None or metadata is None:
            raise ValueError("ZipSRFlattenedTensorBucket requires either named_tensors or both flattened_tensor and metadata.")
        self._flattened_tensor = _validate_raw_bucket(flattened_tensor, metadata, self._sglang_byte_numel)
        self._metadata = list(metadata)
    def get_flattened_tensor(self) -> torch.Tensor:
        return self._flattened_tensor
    def get_metadata(self) -> list[FlattenedTensorMetadata]:
        return list(self._metadata)
    def to_sglang_metadata(self) -> list[FlattenedTensorMetadata]:
        return [FlattenedTensorMetadata(m.name, m.shape, m.dtype, m.start_idx, m.end_idx, int(m.end_idx - m.start_idx)) for m in self._metadata]
    def reconstruct_tensors(self) -> list[tuple[str, torch.Tensor]]:
        dev = self._flattened_tensor.device
        return [
            (m.name, torch.empty(m.shape, dtype=m.dtype, device=dev) if m.end_idx == m.start_idx else self._flattened_tensor[m.start_idx : m.end_idx].view(m.dtype).reshape(m.shape))
            for m in self._metadata
        ]
    @classmethod
    def empty(
        cls,
        names: Sequence[str],
        dtypes: Sequence[torch.dtype],
        shapes: Sequence[tuple[int, ...] | torch.Size],
        device: torch.device | str,
        *,
        sglang_byte_numel: bool = False,
    ) -> ZipSRFlattenedTensorBucket:
        if not (len(names) == len(dtypes) == len(shapes)) or not names:
            raise ValueError("names, dtypes, and shapes must be non-empty and equal length")
        offset = 0
        meta_out: list[FlattenedTensorMetadata] = []
        for name, dt, sh in zip(names, dtypes, shapes, strict=True):
            shape_t = torch.Size(tuple(int(d) for d in sh))
            if any(d < 0 for d in shape_t):
                raise ValueError(f"Negative dimension in shape {tuple(shape_t)} for {name!r}")
            cnt = math.prod(shape_t)
            esz = _dtype_elem_size(dt)
            offset += (esz - (offset % esz)) % esz
            nb = cnt * esz if cnt > 0 else 0
            meta_out.append(FlattenedTensorMetadata(str(name), shape_t, dt, offset, offset + nb, nb if sglang_byte_numel else cnt))
            offset += nb
        return cls(flattened_tensor=torch.empty(offset, dtype=torch.uint8, device=device), metadata=meta_out, sglang_byte_numel=sglang_byte_numel)
@contextlib.contextmanager
def _ipc_shareable_allocations() -> Iterator[None]:
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if not callable(getter) or not callable(setter):
        yield
        return
    try:
        orig = str(getter())
    except Exception:
        yield
        return
    if "expandable_segments:True" not in orig:
        yield
        return
    try:
        setter(orig.replace("expandable_segments:True", "expandable_segments:False"))
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            setter(orig)
        except Exception:
            pass
def resolve_sglang_bucket_primitives() -> tuple[Any | None, Any | None]:
    bucket_cls: Any | None = None
    for mod_path in ("sglang.srt.weight_sync.tensor_bucket", "sglang.srt.model_executor.model_runner"):
        try:
            mod = __import__(mod_path, fromlist=["FlattenedTensorBucket"])
            bucket_cls = getattr(mod, "FlattenedTensorBucket", None)
            if bucket_cls is not None:
                break
        except Exception:
            continue
    try:
        from sglang.srt.utils import MultiprocessingSerializer as _SGSerializer
        return bucket_cls, _SGSerializer
    except Exception:
        return bucket_cls, None
def _pack_named_bucket(items: list[tuple[str, torch.Tensor]], sglang_byte_numel: bool) -> tuple[torch.Tensor, list[FlattenedTensorMetadata]]:
    if not items:
        raise ValueError("Cannot create empty tensor bucket")
    dev = items[0][1].device
    chunks: list[torch.Tensor] = []
    meta_out: list[FlattenedTensorMetadata] = []
    offset = 0
    for name, raw_t in items:
        if raw_t.device != dev:
            raise ValueError(f"Mixed devices in bucket: {dev} and {raw_t.device} ({name!r})")
        t_c = raw_t.detach().contiguous()
        esz = _dtype_elem_size(t_c.dtype)
        pad = (esz - (offset % esz)) % esz
        if pad > 0:
            chunks.append(torch.zeros(pad, dtype=torch.uint8, device=dev))
            offset += pad
        nb = int(t_c.numel()) * esz
        if nb > 0:
            chunks.append(t_c.reshape(-1).view(torch.uint8))
        meta_out.append(FlattenedTensorMetadata(str(name), torch.Size(t_c.shape), t_c.dtype, offset, offset + nb, nb if sglang_byte_numel else int(t_c.numel())))
        offset += nb
    return (torch.cat(chunks, dim=0) if chunks else torch.empty(0, dtype=torch.uint8, device=dev)), meta_out
def _validate_raw_bucket(flattened_tensor: torch.Tensor, metadata: list[FlattenedTensorMetadata], sglang_byte_numel: bool) -> torch.Tensor:
    buf = flattened_tensor.reshape(-1)
    if buf.dtype != torch.uint8:
        raise ValueError(f"flattened_tensor must be torch.uint8, got {buf.dtype}")
    for m in metadata:
        esz = _dtype_elem_size(m.dtype)
        if m.start_idx < 0 or m.end_idx < m.start_idx or m.end_idx > buf.numel():
            raise ValueError(f"Invalid slice bounds [{m.start_idx}, {m.end_idx}) for {m.name!r}")
        span = m.end_idx - m.start_idx
        if m.numel > 0:
            if m.start_idx % esz != 0:
                raise ValueError(f"Unaligned start_idx={m.start_idx} for {m.dtype} on {m.name!r}")
            exp = m.numel if sglang_byte_numel else m.numel * esz
            if span != exp or (sglang_byte_numel and span % esz != 0):
                raise ValueError(f"Invalid sglang byte numel / span {span} for {m.name!r} (expected {exp})")
    return buf
def _group_bucket_by_dtype(items: list[tuple[str, torch.Tensor]], b_cls: type[Any]) -> list[list[tuple[str, torch.Tensor]]]:
    if getattr(b_cls, "supports_multi_dtypes", False):
        return [items]
    by_dt: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    for nm, t in items:
        by_dt.setdefault(t.dtype, []).append((nm, t))
    return list(by_dt.values())
def pack_flattened_bucket_payloads(named_tensors: Sequence[tuple[str, torch.Tensor]] | Iterable[tuple[str, torch.Tensor]], *, prefer_sglang: bool = True, serialize: bool = True, num_ranks: int = 1, per_rank_list: bool = False) -> tuple[list[Any], list[dict[str, Any]], bool]:
    ranks, items = int(num_ranks), list(named_tensors)
    if ranks < 1:
        raise ValueError(f"num_ranks must be >= 1, got {num_ranks}")
    if not items:
        raise ValueError("Cannot create empty tensor bucket")
    sg_b, sg_s = resolve_sglang_bucket_primitives() if prefer_sglang else (None, None)
    b_cls: type[Any] = sg_b if sg_b is not None else ZipSRFlattenedTensorBucket
    per_rank, use_ser = bool(per_rank_list) or ranks > 1, bool(prefer_sglang and serialize and sg_s is not None)
    payloads: list[Any] = []
    keep_alive: list[dict[str, Any]] = []
    with _ipc_shareable_allocations():
        for grp in _group_bucket_by_dtype(items, b_cls):
            b = b_cls(named_tensors=grp)
            data = {"flattened_tensor": b.get_flattened_tensor(), "metadata": b.get_metadata()}
            keep_alive.append(data)
            if per_rank:
                payloads.append([sg_s.serialize(data, output_str=True) if (use_ser and sg_s is not None) else data for _ in range(ranks)])
            else:
                payloads.append(sg_s.serialize(data, output_str=True) if (use_ser and sg_s is not None) else data)
    return payloads, keep_alive, sg_b is not None
__all__ = [
    "FlattenedTensorMetadata",
    "ZipSRFlattenedTensorBucket",
    "_ipc_shareable_allocations",
    "apply_vllm_sparse_patch",
    "build_vllm_sparse_patch_payload",
    "build_vllm_sparse_weight_patches",
    "default_moe_weight_mapper",
    "encode_sglang_sparse_named_tensors",
    "pack_flattened_bucket_payloads",
    "resolve_sglang_bucket_primitives",
    "sglang_zipsr_sparse_weight_loader",
    "sr_cast_fp32_to_bf16",
]
