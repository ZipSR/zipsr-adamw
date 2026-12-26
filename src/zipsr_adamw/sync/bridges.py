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
"""vLLM V1 / SGLang sparse delta bridges, Philox-7 SR cast, MoE mapping, and FSDP helpers."""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.primitives import derive_hsdp_sr_seed, to_signed_i64
from ..core.primitives import unwrap_local as _unwrap_local
from ..core.runtime_hooks import get_logical_shape
from ..kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    tl,
    triton,
    triton_launch_kwargs,
)
from ..kernels.triton_v3 import (
    _fp32_to_bf16_sr_u16_triton,
    _philox4x32_scalar_hi,
)
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32
from .delta_math import (
    AnchorFullSyncRequired,
    CHECKPOINT_LAYOUT,
    DELTA_MODE_OVERWRITE_U16,
    _VALID_DELTA_MODES,
    validate_sparse_delta_layout,
    DELTA_MODE_SIGNED_ULP_MOD16,
    DELTA_MODE_XOR_U16,
    SGLANG_SPARSE_IDX_SUFFIX,
    SGLANG_SPARSE_VAL_OW_SUFFIX,
    SGLANG_SPARSE_VAL_XOR_SUFFIX,
    SparseTensorDelta,
    ZipSRSparseWeightPatch,
    _MOD16_MASK,
    _SGLANG_DELTA_MODES,
    _validate_index_bounds,
    _validate_sparse_pair,
    _validate_target_bf16_contig,
    apply_signed_ulp_delta_inplace,
    apply_xor_delta_inplace,
    bf16_to_mono_u16,
    check_sparse_plannable,
    mono_u16_to_bf16_u16,
)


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
        bw = base_weights[name]
        _validate_target_bf16_contig(bw, name)
        bw_i16 = bw.view(-1).view(torch.int16)
        dev = bw_i16.device
        idx_parts = [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in group]
        lengths = [int(t.numel()) for t in idx_parts]
        total = sum(lengths)
        if total == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=dev),
                torch.empty(0, dtype=torch.bfloat16, device=dev),
            )
        all_idx = torch.cat(idx_parts, dim=0)
        uniq_idx, all_inv = torch.unique(all_idx, sorted=True, return_inverse=True)
        cur = bw_i16.index_select(0, uniq_idx).clone()
        pos = 0
        for p, ln in zip(group, lengths, strict=True):
            if ln == 0:
                continue
            p_inv = all_inv[pos : pos + ln]
            pos += ln
            vals_i16 = p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16)
            if p.delta_mode == DELTA_MODE_OVERWRITE_U16:
                cur.index_copy_(0, p_inv, vals_i16)
            elif p.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16:
                p_uniq, sub_inv = torch.unique(p_inv, sorted=True, return_inverse=True)
                du_i32 = vals_i16.view(torch.uint16).to(torch.int32)
                if int(p_uniq.numel()) != ln:
                    acc = torch.zeros(p_uniq.numel(), dtype=torch.int64, device=dev)
                    acc.scatter_add_(0, sub_inv, du_i32.to(torch.int64))
                    p_inv_eff = p_uniq
                    du_i32 = (acc & _MOD16_MASK).to(torch.int32)
                else:
                    p_inv_eff = p_inv
                cur_u16 = cur.index_select(0, p_inv_eff).view(torch.uint16)
                nxt_i16 = mono_u16_to_bf16_u16(
                    (bf16_to_mono_u16(cur_u16) + du_i32) & _MOD16_MASK
                ).view(torch.int16)
                cur.index_copy_(0, p_inv_eff, nxt_i16)
            else:
                if int(torch.unique(p_inv).numel()) != ln:
                    for i_pos, v_val in zip(p_inv.tolist(), vals_i16.tolist(), strict=True):
                        cur[i_pos] = cur[i_pos] ^ v_val
                else:
                    cur.index_copy_(0, p_inv, cur.index_select(0, p_inv) ^ vals_i16)
        return uniq_idx.to(torch.int32), cur.view(torch.bfloat16)
    # Pure OVERWRITE_U16 without base_weights: union + last-write-wins (zero host sync).
    mode = next(iter(modes))
    if mode != DELTA_MODE_OVERWRITE_U16:
        raise ValueError(
            f"Relative delta patch {name!r} (mode={mode}) requires base_weights to materialize OVERWRITE values."
        )
    if len(group) == 1:
        p0 = group[0]
        return p0.indices_i32, p0.values_u16.view(torch.bfloat16)
    dev = group[-1].indices_i32.device
    idx_parts = [p.indices_i32.detach().to(device=dev, dtype=torch.int64) for p in group]
    lengths = [int(t.numel()) for t in idx_parts]
    if sum(lengths) == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.bfloat16, device=dev),
        )
    all_idx = torch.cat(idx_parts, dim=0)
    uniq_idx, all_inv = torch.unique(all_idx, sorted=True, return_inverse=True)
    cur = torch.empty(uniq_idx.numel(), dtype=torch.int16, device=dev)
    pos = 0
    for p, ln in zip(group, lengths, strict=True):
        if ln == 0:
            continue
        p_inv = all_inv[pos : pos + ln]
        pos += ln
        vals_i16 = p.values_u16.detach().to(device=dev, dtype=torch.uint16).view(torch.int16)
        cur.index_copy_(0, p_inv, vals_i16)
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
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build vLLM `SparseNCCLWeightTransferEngine` payload: `{name: (idx_i32, values_bf16)}`."""
    ok, reason = check_sparse_plannable(
        moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
        model=model,
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    grouped: dict[str, list[SparseTensorDelta]] = {}
    for patch in patches:
        if patch.delta_mode not in _VALID_DELTA_MODES:
            raise ValueError(f"Unsupported delta_mode={patch.delta_mode} for {patch.name!r}")
        _validate_sparse_pair(
            patch.indices_i32,
            patch.values_u16,
            name=patch.name,
            expected_val_dtype=torch.uint16,
        )
        grouped.setdefault(patch.name, []).append(patch)
    return {
        name: _coalesce_name_patches(name, grp, base_weights=base_weights)
        for name, grp in grouped.items()
    }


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
    """Build vLLM `SparseWeightPatch(name, indices, values, full_shape)` objects.

    Uses native `vllm.distributed.weight_transfer.sparse_nccl_engine.SparseWeightPatch`
    when importable, falling back to `ZipSRSparseWeightPatch`.
    """
    payload = build_vllm_sparse_patch_payload(
        patches,
        base_weights=base_weights,
        moe_backend=moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
        model=model,
    )
    patch_cls: type[Any] = ZipSRSparseWeightPatch
    try:
        from vllm.distributed.weight_transfer.sparse_nccl_engine import (
            SparseWeightPatch as _VLLMSparseWeightPatch,
        )

        patch_cls = _VLLMSparseWeightPatch
    except ImportError:
        pass
    out: list[Any] = []
    for name, (idx_i32, vals_bf16) in payload.items():
        if name not in full_shapes:
            raise KeyError(f"Missing full_shape for sparse weight patch {name!r}.")
        shape_t = tuple(int(d) for d in full_shapes[name])
        if any(d < 0 for d in shape_t):
            raise ValueError(f"Negative dimension in full_shape {shape_t} for {name!r}.")
        total = math.prod(shape_t)
        if idx_i32.numel() > 0:
            if total == 0:
                raise ValueError(
                    f"Non-empty indices ({idx_i32.numel()}) for zero-element full_shape {shape_t} on {name!r}."
                )
            lo = int(idx_i32.min().item())
            hi = int(idx_i32.max().item())
            if lo < 0 or hi >= total:
                raise ValueError(
                    f"Index out of bounds [{lo}, {hi}] for full_shape {shape_t} (numel={total}) on {name!r}."
                )
        out.append(patch_cls(name=name, indices=idx_i32, values=vals_bf16, full_shape=shape_t))
    return out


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
    header_sig: Mapping[str, Any] | None = None,
    target_w13_layout_tag: str = "canonical_gate_up",
    allow_repack_reload: bool = False,
) -> int:
    """Single-GPU / test helper applying `(indices_i32, values_bf16)` OVERWRITE patches.

    For multi-GPU TP/EP production sync in vLLM `> v0.36.0` (including `#73265`;
    `v0.35.0` and `v0.36.0` GA still raise `ValueError` on `use_load_plan=True`),
    emit patches via `build_vllm_sparse_weight_patches(...)` and send through
    `SparseNCCLTrainerWeightTransferEngine` with `use_load_plan=True`.
    """
    if header_sig is not None:
        validate_sparse_delta_layout(
            header_sig,
            target_moe_backend=moe_backend,
            target_w13_layout_tag=target_w13_layout_tag,
            allow_repack_reload=allow_repack_reload,
            target_layer_names=target_params.keys(),
        )
    ok, reason = check_sparse_plannable(
        moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
        model=model,
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    # Read-only pre-validation pass before mutating any parameter (RTB1-P1-9).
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
            vals = vals_bf16.to(device=tgt.device, dtype=torch.bfloat16)
            tgt.view(-1).index_copy_(0, idx64, vals)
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
        _validate_sparse_pair(
            p.indices_i32, p.values_u16, name=p.name, expected_val_dtype=torch.uint16
        )
        val_suffix = (
            SGLANG_SPARSE_VAL_XOR_SUFFIX
            if p.delta_mode == DELTA_MODE_XOR_U16
            else SGLANG_SPARSE_VAL_OW_SUFFIX
        )
        out.append((f"{p.name}{SGLANG_SPARSE_IDX_SUFFIX}", p.indices_i32))
        out.append((f"{p.name}{val_suffix}", p.values_u16))
    return out


def _coerce_sparse_vals_u16(vals: torch.Tensor, name: str) -> torch.Tensor:
    if vals.dtype == torch.bfloat16:
        return vals.view(torch.uint16)
    if vals.dtype == torch.uint16:
        return vals
    raise TypeError(f"Patch {name!r} values must be uint16 or bfloat16, got {vals.dtype}.")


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
            header_sig,
            target_moe_backend=moe_backend,
            target_w13_layout_tag=target_w13_layout_tag,
            allow_repack_reload=allow_repack_reload,
            target_layer_names=(n for n, _p in model.named_parameters()),
        )
    ok, reason = check_sparse_plannable(
        moe_backend,
        is_moe=is_moe,
        layout=layout,
        use_load_plan=use_load_plan,
    )
    if not ok:
        raise AnchorFullSyncRequired(reason)
    if bool(getattr(model, "enable_eplb", False)):
        raise AnchorFullSyncRequired("model_enable_eplb")
    if bool(getattr(model, "quantizes_on_load", False)):
        raise AnchorFullSyncRequired("model_quantizes_on_load")
    if bool(getattr(model, "allow_rocm_bf16x3_router_gemm", False)):
        raise AnchorFullSyncRequired("model_allow_rocm_bf16x3_router_gemm")
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    items = list(named_tensors)
    # Read-only pre-validation pass before mutating any model weight (RTB1-P1-9).
    plan: list[tuple[torch.Tensor, SparseTensorDelta | torch.Tensor]] = []
    pending_idx: dict[str, torch.Tensor] = {}
    pending_val: dict[str, tuple[torch.Tensor, int]] = {}
    pair_order: list[str] = []
    seen_pair_base: set[str] = set()
    for name, item in items:
        if name.endswith(SGLANG_SPARSE_IDX_SUFFIX):
            base = name[: -len(SGLANG_SPARSE_IDX_SUFFIX)]
            if not base:
                raise ValueError(f"Empty base parameter name for suffix tensor {name!r}.")
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"Sparse index entry {name!r} must be a torch.Tensor.")
            if base in pending_idx:
                raise ValueError(f"Duplicate sparse index tensor for {base!r}: {name!r}.")
            pending_idx[base] = item
            if base not in seen_pair_base:
                seen_pair_base.add(base)
                pair_order.append(base)
            continue
        if name.endswith(SGLANG_SPARSE_VAL_XOR_SUFFIX) or name.endswith(
            SGLANG_SPARSE_VAL_OW_SUFFIX
        ):
            is_xor = name.endswith(SGLANG_SPARSE_VAL_XOR_SUFFIX)
            suffix = SGLANG_SPARSE_VAL_XOR_SUFFIX if is_xor else SGLANG_SPARSE_VAL_OW_SUFFIX
            mode = DELTA_MODE_XOR_U16 if is_xor else DELTA_MODE_OVERWRITE_U16
            base = name[: -len(suffix)]
            if not base:
                raise ValueError(f"Empty base parameter name for suffix tensor {name!r}.")
            if not isinstance(item, torch.Tensor):
                raise TypeError(f"Sparse value entry {name!r} must be a torch.Tensor.")
            if base in pending_val:
                raise ValueError(
                    f"Duplicate or conflicting xor/ow sparse value tensor for {base!r}: {name!r}."
                )
            pending_val[base] = (item, mode)
            if base not in seen_pair_base:
                seen_pair_base.add(base)
                pair_order.append(base)
            continue
        tgt = params.get(name, buffers.get(name))
        if tgt is None:
            raise KeyError(f"Parameter/buffer {name!r} not found in model.")
        if isinstance(item, SparseTensorDelta):
            if item.delta_mode not in _SGLANG_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={item.delta_mode} for {name!r}")
            _validate_target_bf16_contig(tgt, name)
            _validate_sparse_pair(
                item.indices_i32, item.values_u16, name=name, expected_val_dtype=torch.uint16
            )
            _validate_index_bounds(item.indices_i32, tgt.numel(), name)
            plan.append((tgt, item))
        elif isinstance(item, tuple) and len(item) in (2, 3):
            idx_i32, vals = item[0], item[1]
            mode = int(item[2]) if len(item) == 3 else DELTA_MODE_OVERWRITE_U16
            if mode not in _SGLANG_DELTA_MODES:
                raise ValueError(f"Unsupported delta_mode={mode} for {name!r}")
            _validate_target_bf16_contig(tgt, name)
            if not isinstance(idx_i32, torch.Tensor) or not isinstance(vals, torch.Tensor):
                raise TypeError(f"Sparse tuple for {name!r} must contain Tensor elements.")
            vals_u16 = _coerce_sparse_vals_u16(vals, name)
            _validate_sparse_pair(idx_i32, vals_u16, name=name, expected_val_dtype=torch.uint16)
            _validate_index_bounds(idx_i32, tgt.numel(), name)
            plan.append((tgt, SparseTensorDelta(name, idx_i32, vals_u16, mode)))
        elif isinstance(item, torch.Tensor):
            if item.shape != tgt.shape:
                raise ValueError(
                    f"Dense weight shape mismatch for {name!r}: {tuple(item.shape)} vs {tuple(tgt.shape)}"
                )
            plan.append((tgt, item))
        else:
            raise TypeError(
                f"Unsupported SGLang weight payload for {name!r}: {type(item).__name__}"
            )
    orphan_idx = sorted(set(pending_idx) - set(pending_val))
    if orphan_idx:
        raise ValueError(
            f"Orphan {SGLANG_SPARSE_IDX_SUFFIX} tensor(s) without values: {orphan_idx}"
        )
    orphan_val = sorted(set(pending_val) - set(pending_idx))
    if orphan_val:
        raise ValueError(
            f"Orphan sparse value tensor(s) without {SGLANG_SPARSE_IDX_SUFFIX}: {orphan_val}"
        )
    for base in pair_order:
        tgt = params.get(base, buffers.get(base))
        if tgt is None:
            raise KeyError(f"Parameter/buffer {base!r} not found in model.")
        _validate_target_bf16_contig(tgt, base)
        idx_i32 = pending_idx[base]
        vals, mode = pending_val[base]
        vals_u16 = _coerce_sparse_vals_u16(vals, base)
        _validate_sparse_pair(idx_i32, vals_u16, name=base, expected_val_dtype=torch.uint16)
        _validate_index_bounds(idx_i32, tgt.numel(), base)
        plan.append((tgt, SparseTensorDelta(base, idx_i32, vals_u16, mode)))
    for tgt, payload in plan:
        if isinstance(payload, SparseTensorDelta):
            apply_xor_delta_inplace(tgt, payload)
        else:
            tgt.copy_(payload.to(device=tgt.device, dtype=tgt.dtype))
    return len(plan)


_VALID_BACKENDS: tuple[str, ...] = ("vllm_v1", "sglang")
_VALID_TRANSPORTS: tuple[str, ...] = ("auto", "colocate_ipc", "nccl_bucketed")
_VALID_CAST_MODES: tuple[str, ...] = ("sr", "rtn")
_SR_CAST_BLOCK: int = 1024

_MOE_GATE_UP_RE = re.compile(
    r"^(?P<prefix>.*?)(?:\.experts)?\.(?:gate_up_proj|w13(?:_weight|\.weight)?)$"
)
_MOE_DOWN_RE = re.compile(r"^(?P<prefix>.*?)(?:\.experts)?\.(?:down_proj|w2(?:_weight|\.weight)?)$")


@_triton_jit
def _sr_cast_fp32_to_bf16_triton_kernel(
    in_ptr,
    out_ptr,
    numel_i64,
    base_seed_i64,
    step_counter_i64,
    N_ROUNDS: tl.constexpr,
    BLOCK: tl.constexpr = 1024,
):
    """Single-pass zero-temp-buffer fused FP32 -> BF16 Philox-4x32 SR cast (64-bit offsets)."""
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs_i64 = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs_i64 < numel_i64.to(tl.int64)
    seed_u64 = tl.full((), base_seed_i64, dtype=tl.int64).to(tl.uint64)
    step_u64 = tl.full((), step_counter_i64, dtype=tl.int64).to(tl.uint64)
    c2_scalar = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_scalar = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    x_f32 = tl.load(in_ptr + offs_i64, mask=mask, other=0.0).to(tl.float32)
    c0_vec = (offs_i64 & 0xFFFFFFFF).to(tl.uint32)
    c1_scalar = ((tile_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    ctr0, _c1, _c2, _c3 = _philox4x32_scalar_hi(
        seed_u64,
        c0_vec,
        c1_scalar,
        c2_scalar,
        c3_scalar,
        N_ROUNDS=N_ROUNDS,
        VEC_LEN=BLOCK,
    )
    r16 = ctr0 & 0xFFFF
    y_bf16 = _fp32_to_bf16_sr_u16_triton(x_f32, r16)
    tl.store(out_ptr + offs_i64, y_bf16, mask=mask)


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
    """Unbiased deterministic Philox-4x32-7 FP32 -> BF16 stochastic rounding cast.

    Packs `(step, shard_index)` into the 64-bit counter `((step & 0xFFFFFFFF) << 32) | (shard_index & 0xFFFFFFFF)`.
    Uses a single-pass zero-temp-buffer fused Triton kernel on CUDA/ROCm/XPU when available,
    falling back to a bit-identical pure-PyTorch reference on CPU or when `use_fused_triton=False`.
    """
    if tensor.dtype == torch.bfloat16:
        return tensor
    x = tensor.detach().to(dtype=torch.float32).contiguous()
    numel = x.numel()
    if numel == 0:
        return torch.empty(tensor.shape, dtype=torch.bfloat16, device=tensor.device)
    step_counter = _pack_step_shard_counter(step, shard_index)
    if use_fused_triton and TRITON_ZIPSR_AVAILABLE and x.device.type in ("cuda", "xpu"):
        out = torch.empty(tensor.shape, dtype=torch.bfloat16, device=x.device)
        grid = (triton.cdiv(numel, _SR_CAST_BLOCK),)
        lk = triton_launch_kwargs(x.device, kernel_fn=_sr_cast_fp32_to_bf16_triton_kernel)
        _sr_cast_fp32_to_bf16_triton_kernel[grid](
            x,
            out,
            int(numel),
            to_signed_i64(int(seed)),
            to_signed_i64(step_counter),
            N_ROUNDS=int(philox_rounds),
            BLOCK=_SR_CAST_BLOCK,
            **lk,
        )
        return out
    offsets = torch.arange(numel, dtype=torch.int64, device=x.device)
    ctr0, _c1, _c2, _c3 = philox4x32(
        int(seed),
        offsets,
        step_counter=step_counter,
        n_rounds=int(philox_rounds),
    )
    r16 = ctr0 & 0xFFFF
    return fp32_to_bf16_sr_u16(x.reshape(-1), r16).view(tensor.shape)


def default_moe_weight_mapper(
    name: str,
    tensor: torch.Tensor,
    *,
    target_layout: Literal["fused", "per_expert"] = "fused",
) -> list[tuple[str, torch.Tensor]]:
    """Map 3D (`[E, 2F, D]` / `[E, D, F]`) or 4D (`[E, 2, F, D]`) grouped MoE tensors."""
    if target_layout not in ("fused", "per_expert"):
        raise ValueError(f"target_layout must be 'fused' or 'per_expert', got {target_layout!r}")
    if tensor.ndim not in (3, 4):
        return [(name, tensor)]

    m_gu = _MOE_GATE_UP_RE.match(name)
    if m_gu is not None:
        prefix = m_gu.group("prefix")
        base = f"{prefix}.experts" if prefix else "experts"
        if tensor.ndim == 4:
            if tensor.shape[1] != 2:
                raise ValueError(
                    f"Expected 4D gate_up dim 1 == 2 for {name!r}, got shape {tuple(tensor.shape)}"
                )
            if target_layout == "fused":
                flat_gu = tensor.reshape(tensor.shape[0], 2 * tensor.shape[2], tensor.shape[3])
                return [(f"{base}.w13_weight", flat_gu)]
            out4: list[tuple[str, torch.Tensor]] = []
            for e in range(tensor.shape[0]):
                out4.append((f"{base}.{e}.gate_proj.weight", tensor[e, 0]))
                out4.append((f"{base}.{e}.up_proj.weight", tensor[e, 1]))
            return out4
        if target_layout == "fused":
            return [(f"{base}.w13_weight", tensor)]
        num_e = tensor.shape[0]
        two_f = tensor.shape[1]
        if two_f % 2 != 0:
            raise ValueError(
                f"Expected even fused gate_up dim 1 for {name!r}, got shape {tuple(tensor.shape)}"
            )
        half = two_f // 2
        out: list[tuple[str, torch.Tensor]] = []
        for e in range(num_e):
            out.append((f"{base}.{e}.gate_proj.weight", tensor[e, :half]))
            out.append((f"{base}.{e}.up_proj.weight", tensor[e, half:]))
        return out

    m_dn = _MOE_DOWN_RE.match(name)
    if m_dn is not None:
        if tensor.ndim == 4:
            raise ValueError(
                f"Expected 3D down_proj/w2 tensor for {name!r}, got invalid 4D shape {tuple(tensor.shape)}"
            )
        prefix = m_dn.group("prefix")
        base = f"{prefix}.experts" if prefix else "experts"
        if target_layout == "fused":
            return [(f"{base}.w2_weight", tensor)]
        num_e = tensor.shape[0]
        return [(f"{base}.{e}.down_proj.weight", tensor[e]) for e in range(num_e)]

    return [(name, tensor)]


@contextlib.contextmanager
def _maybe_unshard_module(module: nn.Module) -> Iterator[None]:
    unshard = getattr(module, "unshard", None)
    reshard = getattr(module, "reshard", None)
    if callable(unshard) and callable(reshard):
        unshard()
        try:
            yield
        finally:
            reshard()
    else:
        yield


def _storage_ptr(t: torch.Tensor) -> int:
    tl = _unwrap_local(t)
    return int(tl.untyped_storage().data_ptr()) + int(tl.storage_offset() * tl.element_size())


def _is_fsdp_duck(module: nn.Module) -> bool:
    return callable(getattr(module, "unshard", None)) and callable(getattr(module, "reshard", None))


def _unwrap_global(t: torch.Tensor) -> torch.Tensor:
    if hasattr(t, "full_tensor"):
        return t.full_tensor()
    return t


def _sync_accelerator_stream() -> None:
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()
    elif hasattr(torch, "accelerator") and callable(
        getattr(torch.accelerator, "is_available", None)
    ):
        try:
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
        except Exception:
            pass


def _iter_fsdp_scopes(
    model: nn.Module,
    *,
    fsdp2_layerwise_unshard: bool,
) -> Iterator[tuple[bool, list[tuple[str, torch.Tensor]]]]:
    """Yield `(in_fsdp_layer, named_params)` keeping each child FSDP2 layer unsharded across the body.

    Tracks covered parameters by canonical FQN (`covered_names`) rather than ephemeral
    `id(p_unsharded)` because PyTorch FSDP2 swaps parameter identities back on `reshard()`.
    """
    if not fsdp2_layerwise_unshard:
        yield False, list(model.named_parameters())
        return

    # Collect leaf-most FSDP modules (avoid double-wrapping nested root+child simultaneously).
    fsdp_layers: list[tuple[str, nn.Module]] = []
    for m_name, mod in model.named_modules():
        if not _is_fsdp_duck(mod):
            continue
        has_fsdp_child = any(child is not mod and _is_fsdp_duck(child) for child in mod.modules())
        if not has_fsdp_child:
            fsdp_layers.append((m_name, mod))

    if not fsdp_layers:
        yield False, list(model.named_parameters())
        return

    covered_names: set[str] = set()
    for m_name, mod in fsdp_layers:
        with _maybe_unshard_module(mod):
            scope_items: list[tuple[str, torch.Tensor]] = []
            for p_name, p in mod.named_parameters():
                full_name = f"{m_name}.{p_name}" if m_name else p_name
                covered_names.add(full_name)
                scope_items.append((full_name, p))
            yield True, scope_items

    # Emit remaining root / non-FSDP parameters strictly excluding already-pushed leaf FQNs.
    rem: list[tuple[str, torch.Tensor]] = [
        (full_name, p)
        for full_name, p in model.named_parameters()
        if full_name not in covered_names
    ]
    if rem:
        yield False, rem
