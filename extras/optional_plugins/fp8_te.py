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
"""TransformerEngine block-scaled MXFP8 epilogue cache registration."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

from ..core.primitives import unwrap_local
from ..kernels.epilogue_fp8 import (
    MXFP8_BLOCK_SIZE,
    validate_fp8_epilogue_shape,
)
from .fp8_cache import (
    _TE_SUPPORTED_MODES,
    _TE_WEIGHT_INDEX_RE,
    FP8EpilogueHandle,
    FP8EpilogueTarget,
    _as_fp8_view,
    _bind_optimizer_fp8_registry,
    _current_param_step,
    _maybe_warn_small_mxfp8_dim,
    _rebind_target_if_assigned,
    _require_fp8_dtype,
    _warn_te_once,
    _weak_or_ref,
)


def _iter_te_weight_specs(mod: nn.Module) -> list[tuple[str, str]]:
    """Return `(param_attr, ws_key)` specs for supported TE modules; empty when `is_fsdp2=True`."""
    if getattr(mod, "is_fsdp2", False):
        return []
    cls_name = mod.__class__.__name__
    raw_names = dict.fromkeys((*getattr(mod, "_parameters", {}).keys(), *vars(mod).keys()))
    indexed: list[tuple[int, str]] = []
    for name in raw_names:
        m = _TE_WEIGHT_INDEX_RE.match(name)
        if m is not None and isinstance(getattr(mod, name, None), torch.Tensor):
            indexed.append((int(m.group(1)), name))
    indexed.sort()
    if cls_name == "LayerNormMLP":
        return [
            (k, k)
            for k in ("fc1_weight", "fc2_weight")
            if isinstance(getattr(mod, k, None), torch.Tensor)
        ]
    if cls_name == "GroupedLinear":
        if indexed:
            return [(name, name) for _idx, name in indexed]
        if isinstance(getattr(mod, "weight", None), torch.Tensor):
            return [("weight", "weight")]
        return []
    ws_map = getattr(mod, "_fp8_workspaces", None)
    ws_dict = ws_map if isinstance(ws_map, dict) else None
    has_ws = bool(ws_dict)
    if isinstance(getattr(mod, "weight", None), torch.Tensor) and (
        not has_ws or (ws_dict is not None and "weight" in ws_dict)
    ):
        return [("weight", "weight")]
    cands = [
        k for k in ("fc1_weight", "fc2_weight") if isinstance(getattr(mod, k, None), torch.Tensor)
    ] + [name for _idx, name in indexed]
    return [(k, k) for k in cands if (not has_ws or (ws_dict is not None and k in ws_dict))]


def _default_te_predicate(module: nn.Module) -> bool:
    if getattr(module, "is_fsdp2", False):
        return False
    if not _iter_te_weight_specs(module):
        return False
    if hasattr(module, "_fp8_workspaces"):
        return True
    cls_name = module.__class__.__name__
    return cls_name in ("Linear", "GroupedLinear", "LayerNormLinear", "LayerNormMLP")


def _unbind_target(target: FP8EpilogueTarget) -> None:
    target.row_data = None
    target.row_scale = None
    target.col_data = None
    target.col_scale = None
    target.swizzle_32_4_4 = False
    target._te_unswizzle_ws = None
    target.invalidate()


def _swizzled_numel(rows: int, cols: int) -> int:
    return ((rows + 127) // 128) * ((cols + 3) // 4) * 512


def _unswizzle_te_workspace(t: FP8EpilogueTarget, _step: int) -> None:
    ws_ref = t._te_unswizzle_ws
    if ws_ref is None:
        return
    ws = ws_ref() if isinstance(ws_ref, weakref.ReferenceType) else ws_ref
    if ws is not None and bool(getattr(ws, "_with_gemm_swizzled_scales", False)):
        ws._with_gemm_swizzled_scales = False


def _is_te_2d32_compact_workspace(ws: Any) -> tuple[bool, bool]:
    """Inspect whether a TE workspace uses `2D 32x32` quantization and compact unswizzled scales."""
    is_2d = bool(getattr(getattr(ws, "_quantizer", None), "with_2d_quantization", False))
    is_compact = not bool(getattr(ws, "_with_gemm_swizzled_scales", False))
    return is_2d, is_compact


def _bind_te_workspace(
    mod: nn.Module,
    target: FP8EpilogueTarget,
    *,
    unswizzle_te_scales: bool = False,
    swizzle_te_scales: bool = False,
    allow_pad_zero: bool = True,
) -> bool:
    if swizzle_te_scales and unswizzle_te_scales:
        raise ValueError("Cannot pass both swizzle_te_scales=True and unswizzle_te_scales=True.")
    if getattr(mod, "is_fsdp2", False):
        _unbind_target(target)
        _warn_te_once(
            "is_fsdp2",
            "TransformerEngine module has is_fsdp2=True; refusing to bind FP8 workspace (fail-closed).",
        )
        return False
    ws_map = getattr(mod, "_fp8_workspaces", None)
    if not isinstance(ws_map, dict):
        _unbind_target(target)
        return False
    ws = ws_map.get(target.te_workspace_key)
    if ws is None:
        _unbind_target(target)
        return False
    is_2d, is_compact = _is_te_2d32_compact_workspace(ws)
    if is_2d:
        _unbind_target(target)
        layout = "compact unswizzled" if is_compact else "gemm swizzled"
        _warn_te_once(
            "with_2d_quantization",
            f"TransformerEngine workspace uses with_2d_quantization=True ({layout} 2D 32x32); "
            "refusing to bind FP8 workspace until 2D tile-scale writeback is explicitly enabled.",
        )
        return False
    is_swizzled = bool(getattr(ws, "_with_gemm_swizzled_scales", False))
    use_swizzle = is_swizzled and swizzle_te_scales
    if is_swizzled and not unswizzle_te_scales and not swizzle_te_scales:
        _unbind_target(target)
        _warn_te_once(
            "gemm_swizzled_scales",
            "TransformerEngine workspace has _with_gemm_swizzled_scales=True; refusing to bind linear "
            "MXFP8 scales (pass unswizzle_te_scales=True or swizzle_te_scales=True).",
        )
        return False
    fp8_dt = _require_fp8_dtype()
    shape = tuple(int(d) for d in unwrap_local(target.param).shape)
    try:
        validate_fp8_epilogue_shape(target.mode, shape)
    except ValueError:
        _unbind_target(target)
        return False
    rows, cols = shape
    had_bound = target.row_data is not None
    old_swizzle = target.swizzle_32_4_4
    old_ptrs = (
        target.row_data.data_ptr() if target.row_data is not None else 0,
        target.row_scale.data_ptr() if target.row_scale is not None else 0,
        target.col_data.data_ptr() if target.col_data is not None else 0,
        target.col_scale.data_ptr() if target.col_scale is not None else 0,
    )
    if target.mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        r_d = _as_fp8_view(getattr(ws, "_rowwise_data", None), fp8_dt)
        r_s = getattr(ws, "_rowwise_scale_inv", None)
        row_blocks = cols // MXFP8_BLOCK_SIZE
        if (
            r_d is None
            or r_d.ndim != 2
            or tuple(int(d) for d in r_d.shape) != (rows, cols)
            or not isinstance(r_s, torch.Tensor)
            or r_s.dtype != torch.uint8
            or not r_s.is_contiguous()
        ):
            _unbind_target(target)
            return False
        if use_swizzle:
            exp_r_shape = (((rows + 127) // 128) * 128, ((row_blocks + 3) // 4) * 4)
            if r_s.ndim != 2 or tuple(int(d) for d in r_s.shape) != exp_r_shape:
                _unbind_target(target)
                return False
            r_s_view = r_s
        elif r_s.ndim != 2 or int(r_s.shape[0]) < rows or int(r_s.shape[1]) != row_blocks:
            _unbind_target(target)
            return False
        else:
            r_s_view = r_s[:rows, :]
        if target.mode == "mxfp8_ue8m0_rowwise":
            target.row_data = r_d
            target.row_scale = r_s_view
            target.col_data = None
            target.col_scale = None
        else:
            c_d = _as_fp8_view(getattr(ws, "_columnwise_data", None), fp8_dt)
            c_s = getattr(ws, "_columnwise_scale_inv", None)
            if (
                c_d is None
                or c_d.ndim != 2
                or not isinstance(c_s, torch.Tensor)
                or c_s.dtype != torch.uint8
                or not c_s.is_contiguous()
            ):
                _unbind_target(target)
                return False
            c_d_shape = tuple(int(d) for d in c_d.shape)
            col_blocks = rows // MXFP8_BLOCK_SIZE
            if use_swizzle:
                c_nrb, c_ncb = (cols + 127) // 128, (col_blocks + 3) // 4
                c_s_shape = tuple(int(d) for d in c_s.shape) if c_s.ndim == 2 else ()
                if c_d_shape == (rows, cols) and c_s_shape == (c_ncb * 4, c_nrb * 128):
                    target.col_transposed = False
                    target.col_data = c_d
                    target.col_scale = c_s
                elif c_d_shape == (cols, rows) and c_s_shape == (c_nrb * 128, c_ncb * 4):
                    target.col_transposed = True
                    target.col_data = c_d
                    target.col_scale = c_s
                else:
                    _unbind_target(target)
                    return False
            elif c_s.ndim != 2:
                _unbind_target(target)
                return False
            else:
                c_s_rows, c_s_cols = int(c_s.shape[0]), int(c_s.shape[1])
                if c_d_shape == (rows, cols) and c_s_rows >= col_blocks and c_s_cols == cols:
                    target.col_transposed = False
                    target.col_data = c_d
                    target.col_scale = c_s[:col_blocks, :]
                elif c_d_shape == (cols, rows) and (c_s_rows, c_s_cols) == (cols, col_blocks):
                    target.col_transposed = True
                    target.col_data = c_d
                    target.col_scale = c_s
                else:
                    _unbind_target(target)
                    return False
            target.row_data = r_d
            target.row_scale = r_s_view
    else:
        d = _as_fp8_view(getattr(ws, "_data", None), fp8_dt)
        s = getattr(ws, "_scale_inv", None)
        if d is None or not isinstance(s, torch.Tensor):
            _unbind_target(target)
            return False
        target.row_data = d
        target.row_scale = s
    new_ptrs = (
        target.row_data.data_ptr() if target.row_data is not None else 0,
        target.row_scale.data_ptr() if target.row_scale is not None else 0,
        target.col_data.data_ptr() if target.col_data is not None else 0,
        target.col_scale.data_ptr() if target.col_scale is not None else 0,
    )
    target.swizzle_32_4_4 = bool(use_swizzle and target.mode in _TE_SUPPORTED_MODES)
    if had_bound and (new_ptrs != old_ptrs or old_swizzle != target.swizzle_32_4_4):
        target.invalidate()
    if target.swizzle_32_4_4:
        row_blocks = cols // MXFP8_BLOCK_SIZE
        if (
            allow_pad_zero
            and (
                not had_bound
                or not old_swizzle
                or new_ptrs[1] != old_ptrs[1]
                or target.fresh_step < 0
            )
            and target.row_scale is not None
            and (rows % 128 != 0 or row_blocks % 4 != 0)
        ):
            target.row_scale.zero_()
        if target.mode == "mxfp8_ue8m0_dual" and target.col_scale is not None:
            col_blocks = rows // MXFP8_BLOCK_SIZE
            if (
                allow_pad_zero
                and (
                    not had_bound
                    or not old_swizzle
                    or new_ptrs[3] != old_ptrs[3]
                    or target.fresh_step < 0
                )
                and (cols % 128 != 0 or col_blocks % 4 != 0)
            ):
                target.col_scale.zero_()
        target._te_unswizzle_ws = None
        target._on_fresh[:] = [cb for cb in target._on_fresh if cb is not _unswizzle_te_workspace]
    elif unswizzle_te_scales:
        target._te_unswizzle_ws = _weak_or_ref(ws)
        if _unswizzle_te_workspace not in target._on_fresh:
            target._on_fresh.append(_unswizzle_te_workspace)
    else:
        target._te_unswizzle_ws = None
        target._on_fresh[:] = [cb for cb in target._on_fresh if cb is not _unswizzle_te_workspace]
    return True


def invalidate_te_fp8_targets(handle: FP8EpilogueHandle) -> None:
    """Reset TE epilogue cache tags (call after `reset_fp8_meta_tensors()` or checkpoint load)."""
    handle.invalidate_all()


def attach_te_fp8_epilogue(
    model: nn.Module,
    optimizer: Any,
    *,
    mode: str = "mxfp8_ue8m0_dual",
    scale_is_inv: bool = True,
    module_predicate: Callable[[nn.Module], bool] | None = None,
    unswizzle_te_scales: bool = False,
    swizzle_te_scales: bool = False,
    warn_small_dim: bool = True,
) -> FP8EpilogueHandle:
    """Attach warmup-aware zero-fork `TransformerEngine` MXFP8 workspace cache hooks.

    Restricted in `v0.2.1` to exact per-step block-scaled `mxfp8_ue8m0_*` modes (`RT030-03`).
    Delayed-scale `fp8_rowwise` / `fp8_tensorwise` fail closed with `ValueError` so TE's
    `fp8_meta["scaling_fwd"]` `amax_history` / `_scale_inv` are never silently frozen.
    """
    if swizzle_te_scales and unswizzle_te_scales:
        raise ValueError("Cannot pass both swizzle_te_scales=True and unswizzle_te_scales=True.")
    from ..core.config import validate_config_matrix

    validate_config_matrix(
        m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), fp8_epilogue=True
    )
    if mode not in _TE_SUPPORTED_MODES:
        raise ValueError(
            f"attach_te_fp8_epilogue supports exact block-scaled modes {_TE_SUPPORTED_MODES} only "
            f"(got mode={mode!r}; delayed-scale FP8 is rejected to avoid freezing TE amax_history/_scale_inv)."
        )
    pred = module_predicate if module_predicate is not None else _default_te_predicate

    # Validate all matched module weight specs BEFORE mutating optimizer._fp8_epilogue_targets.
    matched: list[tuple[nn.Module, list[tuple[str, str, torch.Tensor]]]] = []
    for mod in model.modules():
        if not pred(mod):
            continue
        specs = _iter_te_weight_specs(mod)
        if not specs:
            continue
        mod_entries: list[tuple[str, str, torch.Tensor]] = []
        for param_attr, ws_key in specs:
            w = getattr(mod, param_attr, None)
            if not isinstance(w, torch.Tensor):
                continue
            validate_fp8_epilogue_shape(mode, tuple(int(d) for d in unwrap_local(w).shape))
            mod_entries.append((param_attr, ws_key, w))
        if mod_entries:
            matched.append((mod, mod_entries))

    _maybe_warn_small_mxfp8_dim(
        mode,
        [
            tuple(int(d) for d in unwrap_local(w).shape)
            for _, entries in matched
            for _, _, w in entries
        ],
        warn_small_dim=warn_small_dim,
    )

    reg = _bind_optimizer_fp8_registry(optimizer)
    targets: list[FP8EpilogueTarget] = []
    hook_handles: list[Any] = []

    for mod, mod_entries in matched:
        mod_targets: list[FP8EpilogueTarget] = []
        for param_attr, ws_key, w in mod_entries:
            tgt = FP8EpilogueTarget(
                param=w,
                mode=mode,
                scale_is_inv=bool(scale_is_inv),
                fresh_step=-1,
                delayed_scale_update=False,
                te_workspace_key=ws_key,
                te_param_attr=param_attr,
            )
            _bind_te_workspace(
                mod,
                tgt,
                unswizzle_te_scales=unswizzle_te_scales,
                swizzle_te_scales=swizzle_te_scales,
            )
            reg[id(w)] = tgt
            targets.append(tgt)
            mod_targets.append(tgt)

        mod_targets_t = tuple(mod_targets)

        def _te_pre_hook(
            m: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            mod_ts: tuple[FP8EpilogueTarget, ...] = mod_targets_t,
            opt: Any = optimizer,
            registry: dict[int, FP8EpilogueTarget] = reg,
            unswizzle: bool = unswizzle_te_scales,
            swizzle: bool = swizzle_te_scales,
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            all_bound = True
            all_fresh = True
            for t in mod_ts:
                _rebind_target_if_assigned(
                    m, t, registry, invalidate_on_change=True, param_attr=t.te_param_attr
                )
                ok = _bind_te_workspace(
                    m,
                    t,
                    unswizzle_te_scales=unswizzle,
                    swizzle_te_scales=swizzle,
                    allow_pad_zero=(kwargs.get("is_first_microbatch") is not False),
                )
                if not ok:
                    all_bound = False
                    all_fresh = False
                    continue
                cur_step = _current_param_step(opt, t.param)
                if not (cur_step >= 1 and t.is_fresh(cur_step)):
                    all_fresh = False
            if getattr(m, "fuse_wgrad_accumulation", False):
                return args, kwargs
            if all_bound and all_fresh:
                new_kw = dict(kwargs)
                new_kw["is_first_microbatch"] = False
                return args, new_kw
            return args, kwargs

        def _te_post_hook(
            m: nn.Module,
            _args: tuple[Any, ...],
            _output: Any,
            mod_ts: tuple[FP8EpilogueTarget, ...] = mod_targets_t,
            registry: dict[int, FP8EpilogueTarget] = reg,
            unswizzle: bool = unswizzle_te_scales,
            swizzle: bool = swizzle_te_scales,
        ) -> None:
            for t in mod_ts:
                _rebind_target_if_assigned(
                    m, t, registry, invalidate_on_change=False, param_attr=t.te_param_attr
                )
                if t.row_data is None:
                    _bind_te_workspace(
                        m,
                        t,
                        unswizzle_te_scales=unswizzle,
                        swizzle_te_scales=swizzle,
                        allow_pad_zero=False,
                    )

        def _te_load_post(
            m: nn.Module,
            _incompatible: Any,
            mod_ts: tuple[FP8EpilogueTarget, ...] = mod_targets_t,
            registry: dict[int, FP8EpilogueTarget] = reg,
        ) -> None:
            for t in mod_ts:
                _rebind_target_if_assigned(
                    m, t, registry, invalidate_on_change=True, param_attr=t.te_param_attr
                )
                t.invalidate()

        hook_handles.append(mod.register_forward_pre_hook(_te_pre_hook, with_kwargs=True))
        hook_handles.append(mod.register_forward_hook(_te_post_hook))
        hook_handles.append(mod.register_load_state_dict_post_hook(_te_load_post))

    return FP8EpilogueHandle(optimizer, targets, hook_handles)


__all__ = [
    "attach_te_fp8_epilogue",
    "invalidate_te_fp8_targets",
]
