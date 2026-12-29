# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork ZeRO-3 partition bridge closing `WBF-Z3-01..03` and Gap A/B/C."""
from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.distributed as dist

from ...core.primitives import derive_hsdp_sr_seed
from ...core.step_cpu import step_quant_cpu_or_eager
from ...kernels.triton_v3 import TRITON_ZIPSR_AVAILABLE, launch_zipsr_single_step
from .version_guards import assert_zero_copy_alias

BLOCK_SIZE = 128


def classify_zero3_param(
    name: str,
    orig_shape: tuple[int, ...],
    ds_numel: int,
    world_size: int,
    *,
    min_numel: int = 4096,
    emb_state_mode: str = "4bit",
) -> str:
    """Route ZeRO-3 param to `'trunk_4bit'`, `'emb_rowv'`, or `'fp32_island'`."""
    low = name.lower()
    if len(orig_shape) < 2 or "norm" in low or "bias" in low or "router" in low:
        return "fp32_island"
    if ("embed" in low or "lm_head" in low or "wte" in low) and emb_state_mode == "row_v_int8_m":
        vocab = int(orig_shape[0])
        if vocab % max(1, int(world_size)) == 0:
            return "emb_rowv"
        warnings.warn(
            f"ZeRO-3 emb_rowv param {name!r} has vocab={vocab} not divisible by W={world_size}; falling back.",
            UserWarning,
            stacklevel=2,
        )
    align_unit = BLOCK_SIZE * max(1, int(world_size))
    if int(ds_numel) >= int(min_numel) and int(ds_numel) % align_unit == 0:
        return "trunk_4bit"
    warnings.warn(
        f"ZeRO-3 param {name!r} (numel={ds_numel}) not divisible by {align_unit}; routing to fp32_island.",
        UserWarning,
        stacklevel=2,
    )
    return "fp32_island"


def wrap_partition_view_2d(
    ds_tensor: torch.Tensor,
    valid_numel: int,
    *,
    block_size: int = BLOCK_SIZE,
    emb_rowv_cols: int | None = None,
) -> torch.Tensor:
    """Zero-copy 2D view of 1D `p.ds_tensor` (`WBF-Z3-01`) asserting unchanged `data_ptr()`."""
    n = int(valid_numel)
    if n <= 0 or n > int(ds_tensor.numel()):
        raise ValueError(f"Invalid valid_numel={n} for ds_tensor numel={ds_tensor.numel()}.")
    base_ptr = int(ds_tensor.data_ptr())
    sliced = ds_tensor[:n]
    if emb_rowv_cols is not None:
        cols = int(emb_rowv_cols)
        if cols <= 0 or n % cols != 0:
            raise ValueError(f"emb_rowv view requires valid_numel % {cols} == 0, got {n}.")
        view = sliced.view(n // cols, cols)
    else:
        if n % int(block_size) != 0:
            raise ValueError(f"4-bit 2D view requires valid_numel % {block_size} == 0, got {n}.")
        view = sliced.view(-1, int(block_size))
    if int(view.data_ptr()) != base_ptr:
        raise RuntimeError("WBF-Z3-01: zero-copy 2D view unexpectedly changed data_ptr().")
    return view


def _alloc_4bit_state(numel: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    n_blk = numel // BLOCK_SIZE
    return {
        "step": 0,
        "m_q": torch.zeros((numel // 2,), dtype=torch.uint8, device=device),
        "m_scale": torch.zeros((n_blk,), dtype=torch.float32, device=device),
        "v_q": torch.zeros((numel // 2,), dtype=torch.uint8, device=device),
        "v_scale": torch.zeros((n_blk,), dtype=torch.float32, device=device),
        "kahan_i8": None,
        "weight_dtype": dtype,
    }


def _reduce_cautious_scalar(local_active: int, process_group: Any) -> int:
    if process_group is None or not (dist.is_available() and dist.is_initialized()):
        return int(local_active)
    buf = torch.tensor([int(local_active)], dtype=torch.int64)
    dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=process_group)
    return int(buf.item())


def _step_triton_direct(
    p_view: torch.Tensor, g_view: torch.Tensor, st: dict[str, Any], *,
    lr: float, b1: float, b2: float, eps: float, wd: float, seed: int,
    step_int: int, global_elem_offset: int, use_cautious: bool,
) -> None:
    bc1 = 1.0 - (b1 ** step_int)
    bc2 = 1.0 - (b2 ** step_int)
    launch_zipsr_single_step(
        p_view, g_view, st["m_q"], st["m_scale"], st["v_q"], st["v_scale"], st["kahan_i8"],
        lr=float(lr), beta1=float(b1), beta2=float(b2),
        inv_bc1=1.0 / bc1, bc1=bc1, inv_sqrt_bc2=1.0 / (bc2 ** 0.5),
        eps=float(eps), weight_decay=float(wd), eco_ef_gain=0.0, eco_ef_cap=0.0,
        base_seed=seed, step_counter=step_int, is_first_step=(step_int == 1),
        use_cautious=use_cautious, global_elem_offset=global_elem_offset,
    )
    st["step"] = step_int


def step_zero3_partition(
    p_ds: torch.Tensor, g_fp32: torch.Tensor, st: dict[str, Any], *,
    param_name: str, rank: int, partition_numel: int, valid_numel: int,
    global_seed: int, step_int: int, lr: float, b1: float = 0.9, b2: float = 0.999,
    eps: float = 1e-8, wd: float = 0.0, use_cautious: bool = False,
    use_triton: bool = False, process_group: Any = None,
) -> tuple[int, int]:
    """Step one 4-bit ZeRO-3 shard via explicit `global_elem_offset` (`WBF-Z3-02`)."""
    p_view = wrap_partition_view_2d(p_ds, valid_numel, block_size=BLOCK_SIZE)
    g_view = wrap_partition_view_2d(g_fp32, valid_numel, block_size=BLOCK_SIZE)
    g_off = int(rank) * int(partition_numel)
    seed_u64 = derive_hsdp_sr_seed(
        int(global_seed), int(step_int), param_name, (int(rank),), use_global_block_offset=True
    )
    if use_triton and p_view.device.type == "cuda" and TRITON_ZIPSR_AVAILABLE:
        _step_triton_direct(
            p_view, g_view, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, seed=seed_u64,
            step_int=step_int, global_elem_offset=g_off, use_cautious=use_cautious,
        )
    else:
        step_quant_cpu_or_eager(
            p_view, g_view, st, lr=float(lr), b1=float(b1), b2=float(b2), eps=float(eps),
            wd=float(wd), base_seed=seed_u64, capturable=False, use_cautious=use_cautious,
            eff_mode=1, state_format="packed", block_size=BLOCK_SIZE, philox_rounds=7,
            m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.0, global_elem_offset=g_off,
        )
    active = _reduce_cautious_scalar(int((g_view != 0).sum().item()), process_group) if use_cautious else 0
    return g_off, active


def capture_fp32_grad_view(
    z3_optimizer: Any,
    sub_group_idx: int,
    *,
    slice_offset: int = 0,
    slice_numel: int | None = None,
    preserve_fp32: bool = True,
) -> torch.Tensor:
    """Capture raw FP32 gradient view before `stage3.py:2935` truncation (`WBF-Z3-03`)."""
    flat_bufs = getattr(z3_optimizer, "grad_partitions_flat_buffers", None)
    grad_t: torch.Tensor | None = None
    if isinstance(flat_bufs, dict) and torch.float32 in flat_bufs:
        grad_t = flat_bufs[torch.float32]
    else:
        avg_map = getattr(z3_optimizer, "averaged_gradients", None)
        if avg_map is not None and sub_group_idx in avg_map:
            entry = avg_map[sub_group_idx]
            grad_t = entry[0] if isinstance(entry, (list, tuple)) else entry
    if grad_t is None:
        raise RuntimeError(f"WBF-Z3-03: no gradient buffer found for subgroup {sub_group_idx}.")
    if preserve_fp32 and grad_t.dtype != torch.float32:
        raise RuntimeError(
            f"WBF-Z3-03: expected un-truncated FP32 grad buffer, got {grad_t.dtype}."
        )
    end = None if slice_numel is None else int(slice_offset) + int(slice_numel)
    return grad_t[int(slice_offset) : end]


class ZipSRDeepSpeedZero3Bridge:
    """Zero-fork bridge handling Gap A FP32 island aliasing, Gap B FP32 grads, and Gap C shards."""

    def __init__(self, *, global_seed: int = 0, min_numel: int = 4096) -> None:
        self.global_seed = int(global_seed)
        self.min_numel = int(min_numel)
        self.states: dict[str, dict[str, Any]] = {}
        self.captured_fp32_grads: dict[int, torch.Tensor] = {}
        self.step_count: int = 0

    def attach(self, z3_optimizer: Any) -> int:
        """Close Gap A (keep FP32 island subgroups aliased) and assert zero-copy pointers."""
        fp16_list = getattr(z3_optimizer, "fp16_partitioned_groups_flat", [])
        fp32_list = getattr(z3_optimizer, "fp32_partitioned_groups_flat", [])
        aliased = getattr(z3_optimizer, "aliased_fp32_sub_groups", None)
        for idx, p16 in enumerate(fp16_list):
            if p16 is not None and p16.dtype == torch.float32 and idx < len(fp32_list):
                fp32_list[idx] = p16
                if isinstance(aliased, set):
                    aliased.add(idx)
                elif isinstance(aliased, list) and idx not in aliased:
                    aliased.append(idx)
        return assert_zero_copy_alias(z3_optimizer)

    def capture_pre_prepare_grads(self, z3_optimizer: Any, sub_group_idx: int) -> torch.Tensor:
        """Hook target invoked BEFORE `stage3.py:2935` `_prepare_fp32_grad_for_sub_group`."""
        view = capture_fp32_grad_view(z3_optimizer, sub_group_idx, preserve_fp32=True)
        self.captured_fp32_grads[int(sub_group_idx)] = view
        return view

    def get_or_init_4bit_state(self, param_name: str, valid_numel: int, p_ds: torch.Tensor) -> dict[str, Any]:
        st = self.states.get(param_name)
        if st is None:
            st = _alloc_4bit_state(int(valid_numel), p_ds.device, p_ds.dtype)
            self.states[param_name] = st
        return st


__all__ = [
    "BLOCK_SIZE",
    "ZipSRDeepSpeedZero3Bridge",
    "capture_fp32_grad_view",
    "classify_zero3_param",
    "step_zero3_partition",
    "wrap_partition_view_2d",
]
