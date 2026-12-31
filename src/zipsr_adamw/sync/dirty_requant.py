# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork SGLang BF16 -> MXFP8 / NVFP4 dirty-block incremental requantization."""
from __future__ import annotations
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import Any
import torch
import torch.nn as nn
from .delta_math import AnchorFullSyncRequired
from .dirty_requant_layouts import (  # fmt: skip
    E8M0_MIN_SCALE, F32_MIN_NORMAL, F32_POW2_127, FORBIDDEN_UNPROBED_LAYOUTS,
    FP4_E2M1_MAX, FP8_E4M3FN_MAX, HYSTERESIS_MAX, HYSTERESIS_MIN,
    MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE, NVFP4_MAX, SUPPORTED_LAYOUT_KINDS,
    DirtyBlockMaskResult, DirtyRequantTelemetry, LayerRequantSpec, NVFP4HysteresisState,
    ProbeVerificationResult, QuantLayoutKind, RequantFormat, assert_finite_blocks,
    check_layout_supported, copy_1byte_scale_bits_, decode_block_ids, derive_dirty_block_ids,
    get_tma_aligned_size, init_nvfp4_hysteresis_state, materialize_dirty_block_mask,
    pack_4xe8m0_to_u32_mn_major, patch_deepgemm_ue8m0_bytes_, quantize_mxfp8_block32_ref,
    quantize_mxfp8_full_ref, quantize_nvfp4_block16_ref, quantize_nvfp4_full_ref,
    require_fp8_e4m3fn, run_layout_index_probe, swizzle_128x4_5d_tensor,
    swizzle_128x4_flat_index, swizzle_128x4_flat_indices, unswizzle_128x4_flat_index,
    validate_logical_shape,
)
from .dirty_requant_triton import (  # fmt: skip
    LAYOUT_DEEPGEMM_MN_U32, LAYOUT_FLASHINFER_5D, LAYOUT_ROW_MAJOR,
    launch_dirty_requant_mxfp8_triton, launch_dirty_requant_nvfp4_triton,
    resolve_fp8_requant_cap, triton_dirty_requant_available,
)
__all__ = [
    "AnchorFullSyncRequired", "DirtyBlockMaskResult", "DirtyRequantTelemetry",
    "E8M0_MIN_SCALE", "F32_MIN_NORMAL", "F32_POW2_127", "FORBIDDEN_UNPROBED_LAYOUTS",
    "FP4_E2M1_MAX", "FP8_E4M3FN_MAX", "HYSTERESIS_MAX", "HYSTERESIS_MIN",
    "LayerRequantSpec", "MXFP8_BLOCK_SIZE", "NVFP4HysteresisState", "NVFP4_BLOCK_SIZE",
    "NVFP4_MAX", "ProbeVerificationResult", "QuantLayoutKind", "RequantFormat",
    "SUPPORTED_LAYOUT_KINDS", "derive_dirty_block_ids", "dirty_requant_mxfp8_inplace_",
    "dirty_requant_nvfp4_inplace_", "get_tma_aligned_size", "init_nvfp4_hysteresis_state",
    "make_sglang_dirty_requant_custom_loader", "materialize_dirty_block_mask",
    "pack_4xe8m0_to_u32_mn_major", "patch_deepgemm_ue8m0_bytes_",
    "quantize_mxfp8_block32_ref", "quantize_mxfp8_full_ref",
    "quantize_nvfp4_block16_ref", "quantize_nvfp4_full_ref", "run_layout_index_probe",
    "swizzle_128x4_5d_tensor", "swizzle_128x4_flat_index", "swizzle_128x4_flat_indices",
    "unswizzle_128x4_flat_index",
]  # fmt: skip
_LAYOUT_TO_TRITON_ID = {
    "row_major": LAYOUT_ROW_MAJOR,
    "flashinfer_128x4_5d": LAYOUT_FLASHINFER_5D,
    "deepgemm_mn_major_u32": LAYOUT_DEEPGEMM_MN_U32,
}
def _acquire_slice_guard(
    slice_guard_table: Any | None,
    slice_key: str | None,
    expected_epoch: int | None,
    data_ptr: int,
    *,
    expected_from_ver: int | None = None,
    target_to_ver: int | None = None,
    expected_physical_slot_id: int | None = None,
    sync_device: torch.device | None = None,
) -> Any:
    if slice_guard_table is None:
        return nullcontext()
    if slice_key is None or expected_epoch is None or expected_from_ver is None or target_to_ver is None or expected_physical_slot_id is None:
        raise AnchorFullSyncRequired("slice_guard_incomplete_args")
    kw: dict[str, Any] = {"epoch_token": int(expected_epoch), "physical_slot_id": int(expected_physical_slot_id), "data_ptr": int(data_ptr), "from_ver": int(expected_from_ver), "to_ver": int(target_to_ver)}
    if sync_device is not None:
        kw["sync_device"] = sync_device
    return slice_guard_table.locked_slice_apply(slice_key, **kw)
def _validate_scale_buffer(
    target_s: torch.Tensor,
    layout_kind: QuantLayoutKind,
    dims: tuple[int, int, int],
    device: torch.device,
) -> None:
    if target_s.device != device:
        raise ValueError("target scale buffer must reside on the same device as target weight")
    b, m, k_s = dims
    if layout_kind == "deepgemm_mn_major_u32":
        if target_s.dtype != torch.int32 or target_s.ndim not in (2, 3):
            raise ValueError("deepgemm_mn_major_u32 scale buffer must be 2D/3D int32")
        v3 = target_s.unsqueeze(0) if target_s.ndim == 2 else target_s
        if v3.stride(-2) != 1 or tuple(v3.shape) != (b, m, (k_s + 3) // 4):
            raise ValueError(
                f"deepgemm_mn_major_u32 scale shape/stride mismatch: {tuple(v3.shape)}"
            )
        return
    allowed_1b = {dt for dt in (torch.uint8, getattr(torch, "float8_e8m0fnu", None), getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e4m3fnuz", None)) if dt is not None}
    if not target_s.is_contiguous() or target_s.element_size() != 1 or target_s.dtype not in allowed_1b:
        raise ValueError(f"{layout_kind} scale buffer must be contiguous uint8/fp8/e8m0 1-byte dtype, got {target_s.dtype}")
    if layout_kind == "row_major":
        exp = b * m * k_s
        if target_s.numel() != exp:
            raise ValueError(f"row_major scale numel {target_s.numel()} != expected {exp}")
        return
    pad_m = ((m + 127) // 128) * 128
    pad_k = ((k_s + 3) // 4) * 4
    exp_swz = b * pad_m * pad_k
    if target_s.numel() != exp_swz:
        raise ValueError(
            f"flashinfer_128x4_5d scale numel {target_s.numel()} != expected {exp_swz}"
        )
def _check_probe_gate(layout_kind: str, probe_result: ProbeVerificationResult | None) -> None:
    check_layout_supported(layout_kind)
    if probe_result is not None and (
        not probe_result.ok or probe_result.layout_kind != layout_kind
    ):
        raise AnchorFullSyncRequired(
            f"index_probe_failed:{probe_result.reason}:mismatches={probe_result.mismatches}"
        )
def _patch_deepgemm_mxfp8_scales_(
    target_scale_buf: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    new_exp: torch.Tensor,
) -> tuple[int, int]:
    b_ids, r_ids, k_ids = coords
    v3 = target_scale_buf.unsqueeze(0) if target_scale_buf.ndim == 2 else target_scale_buf
    words = v3[b_ids, r_ids, torch.div(k_ids, 4, rounding_mode="floor")]
    unch = (((words.to(torch.int64) >> ((k_ids % 4) * 8)) & 0xFF).to(torch.uint8)) == new_exp
    chg = ~unch
    written = (
        patch_deepgemm_ue8m0_bytes_(
            target_scale_buf, b_ids[chg], r_ids[chg], k_ids[chg], new_exp[chg]
        )
        if bool(chg.any().item())
        else 0
    )
    return int(unch.sum().item()), written
def _patch_mxfp8_scales_(
    layout_kind: QuantLayoutKind,
    target_scale_buf: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    new_exp: torch.Tensor,
    dims: tuple[int, int, int],
) -> tuple[int, int]:
    if layout_kind == "deepgemm_mn_major_u32":
        return _patch_deepgemm_mxfp8_scales_(target_scale_buf, coords, new_exp)
    if layout_kind == "row_major":
        s3 = target_scale_buf.view(torch.uint8).view(*dims)
        unch = s3[coords] == new_exp
        chg = ~unch
        if bool(chg.any().item()):
            s3[coords[0][chg], coords[1][chg], coords[2][chg]] = new_exp[chg]
        return int(unch.sum().item()), int(chg.sum().item())
    flat_phys = swizzle_128x4_flat_indices(coords[0], coords[1], coords[2], dims[1], dims[2])
    s_flat = target_scale_buf.view(torch.uint8).view(-1)
    unch = s_flat[flat_phys] == new_exp
    chg = ~unch
    if bool(chg.any().item()):
        s_flat[flat_phys[chg]] = new_exp[chg]
    return int(unch.sum().item()), int(chg.sum().item())
def _empty_telemetry(
    fmt: RequantFormat, layout_kind: QuantLayoutKind, n_total: int
) -> DirtyRequantTelemetry:
    return DirtyRequantTelemetry(fmt, layout_kind, n_total, 0, 0, 1.0, False, 0)
def _exec_mxfp8_dirty_blocks_(
    w_bf16_new: torch.Tensor,
    dm: DirtyBlockMaskResult,
    target_q_fp8: torch.Tensor,
    target_scale_buf: torch.Tensor,
    layout_kind: QuantLayoutKind,
    dims: tuple[int, int, int],
    canonical_scale_u8: torch.Tensor | None,
    use_triton: bool,
) -> DirtyRequantTelemetry:
    if (
        use_triton
        and w_bf16_new.device.type in ("cuda", "xpu")
        and canonical_scale_u8 is None
        and triton_dirty_requant_available(w_bf16_new.device)
        and resolve_fp8_requant_cap(w_bf16_new.device, target_q_fp8.dtype, "mxfp8")[0]
    ):
        try:
            launch_dirty_requant_mxfp8_triton(
                w_bf16_new,
                dm.dirty_block_ids,
                target_q_fp8,
                target_scale_buf,
                layout_id=_LAYOUT_TO_TRITON_ID[layout_kind],
                m_rows=dims[1],
                k_s=dims[2],
            )
            return DirtyRequantTelemetry(
                "mxfp8",
                layout_kind,
                dm.n_total_blocks,
                dm.n_dirty_blocks,
                0,
                dm.clean_skip_ratio,
                False,
                dm.n_dirty_blocks * (MXFP8_BLOCK_SIZE + 1),
            )
        except Exception:
            if w_bf16_new.device.type != "xpu":
                raise
    coords = decode_block_ids(dm.dirty_block_ids, dims[1], dims[2])
    new_q, new_exp = quantize_mxfp8_block32_ref(
        w_bf16_new.view(*dims, MXFP8_BLOCK_SIZE)[coords].to(torch.float32),
        fp8_dtype=target_q_fp8.dtype,
    )
    target_q_fp8.view(*dims, MXFP8_BLOCK_SIZE)[coords] = new_q
    n_unch, s_bytes = _patch_mxfp8_scales_(layout_kind, target_scale_buf, coords, new_exp, dims)
    if canonical_scale_u8 is not None:
        canonical_scale_u8.view(*dims)[coords] = new_exp
    return DirtyRequantTelemetry(
        "mxfp8",
        layout_kind,
        dm.n_total_blocks,
        dm.n_dirty_blocks,
        n_unch,
        dm.clean_skip_ratio,
        False,
        int(new_q.numel()) + s_bytes,
    )
def dirty_requant_mxfp8_inplace_(
    w_bf16_new: torch.Tensor,
    changed_flat_indices: torch.Tensor,
    target_q_fp8: torch.Tensor,
    target_scale_buf: torch.Tensor,
    *,
    layout_kind: QuantLayoutKind = "flashinfer_128x4_5d",
    canonical_scale_u8: torch.Tensor | None = None,
    probe_result: ProbeVerificationResult | None = None,
    slice_guard_table: Any | None = None,
    slice_key: str | None = None,
    expected_epoch: int | None = None,
    expected_from_ver: int | None = None,
    target_to_ver: int | None = None,
    expected_physical_slot_id: int | None = None,
    use_triton: bool = False,
) -> DirtyRequantTelemetry:
    """In-place dirty-block BF16 -> MXFP8 requantization preserving all buffer data_ptr()s."""
    _check_probe_gate(layout_kind, probe_result)
    b, m, k = validate_logical_shape(tuple(w_bf16_new.shape), MXFP8_BLOCK_SIZE)
    if target_q_fp8.dtype not in (require_fp8_e4m3fn(), getattr(torch, "float8_e4m3fnuz", None)) or tuple(target_q_fp8.shape) != tuple(w_bf16_new.shape):  # fmt: skip
        raise ValueError("target_q_fp8 must match w_bf16_new shape with dtype float8_e4m3fn or float8_e4m3fnuz")  # fmt: skip
    dims = (b, m, k // MXFP8_BLOCK_SIZE)
    if not w_bf16_new.is_contiguous() or not target_q_fp8.is_contiguous() or w_bf16_new.device != target_q_fp8.device:  # fmt: skip
        raise ValueError("w_bf16_new and target_q_fp8 must be contiguous and on the same device")
    _validate_scale_buffer(target_scale_buf, layout_kind, dims, target_q_fp8.device)
    if canonical_scale_u8 is not None and (
        canonical_scale_u8.dtype != torch.uint8
        or not canonical_scale_u8.is_contiguous()
        or canonical_scale_u8.device != target_q_fp8.device
        or canonical_scale_u8.numel() != dims[0] * dims[1] * dims[2]
    ):
        raise ValueError("canonical_scale_u8 shape/dtype/device/contiguity mismatch")
    dm = derive_dirty_block_ids(changed_flat_indices, tuple(w_bf16_new.shape), MXFP8_BLOCK_SIZE)
    if dm.n_dirty_blocks > 0:
        assert_finite_blocks(w_bf16_new.view(*dims, MXFP8_BLOCK_SIZE)[decode_block_ids(dm.dirty_block_ids, dims[1], dims[2])], "w_dirty")
    guard_ctx = _acquire_slice_guard(slice_guard_table, slice_key, expected_epoch, int(target_q_fp8.data_ptr()), expected_from_ver=expected_from_ver, target_to_ver=target_to_ver, expected_physical_slot_id=expected_physical_slot_id, sync_device=target_q_fp8.device)
    with guard_ctx:
        if dm.n_dirty_blocks == 0:
            return _empty_telemetry("mxfp8", layout_kind, dm.n_total_blocks)
        return _exec_mxfp8_dirty_blocks_(
            w_bf16_new, dm, target_q_fp8, target_scale_buf, layout_kind,
            dims, canonical_scale_u8, use_triton,
        )
def _refresh_nvfp4_alphas_(
    new_s2: float,
    input_scale_2: float | None,
    target_weight_scale_2: torch.Tensor | None,
    target_alpha: torch.Tensor | None,
    moe_alphas: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (
        None,
        None,
        None,
    ),
    expert_idx: int | None = None,
    up_weight_scale_2: float | None = None,
) -> None:
    if target_weight_scale_2 is not None:
        if (
            expert_idx is not None
            and target_weight_scale_2.ndim >= 1
            and target_weight_scale_2.numel() > 1
        ):
            target_weight_scale_2.data[expert_idx].fill_(float(new_s2))
        else:
            target_weight_scale_2.data.fill_(float(new_s2))
    if input_scale_2 is None:
        return
    alpha_val = float(input_scale_2) * float(new_s2)
    if target_alpha is not None:
        if expert_idx is not None:
            if target_alpha.ndim == 0:
                raise ValueError("target_alpha must have ndim >= 1 when expert_idx is specified")
            target_alpha.data[expert_idx].fill_(alpha_val)
        else:
            target_alpha.data.fill_(alpha_val)
    g1_a, g1_up_a, g2_a = moe_alphas
    if expert_idx is not None:
        if g1_a is not None:
            g1_a.data[expert_idx].fill_(alpha_val)
        if g1_up_a is not None:
            up_s2 = float(new_s2 if up_weight_scale_2 is None else up_weight_scale_2)
            g1_up_a.data[expert_idx].fill_(float(input_scale_2) * up_s2)
        if g2_a is not None:
            g2_a.data[expert_idx].fill_(alpha_val)
def _apply_nvfp4_full_rescale_(
    w_bf16_new: torch.Tensor,
    target_q_u8: torch.Tensor,
    target_scale_swizzled: torch.Tensor,
    hyst_state: NVFP4HysteresisState,
    *,
    layout_kind: QuantLayoutKind,
    target_weight_scale_2: torch.Tensor | None,
    target_alpha: torch.Tensor | None,
    input_scale_2: float | None,
    moe_alphas: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    expert_idx: int | None,
    up_weight_scale_2: float | None,
) -> int:
    assert_finite_blocks(w_bf16_new, "w_bf16_new")
    full_amax = float(w_bf16_new.to(torch.float32).abs().amax().item())
    hyst_state.amax_ref = full_amax
    if full_amax > 0.0:
        hyst_state.amax_cap = hyst_state.headroom_factor * full_amax
        hyst_state.weight_scale_2 = float(hyst_state.amax_cap / NVFP4_MAX)
    else:
        hyst_state.amax_cap = 0.0
        hyst_state.weight_scale_2 = 1.0
    hyst_state.steps_since_refresh = 0
    hyst_state.full_fallback_count += 1
    q_full, s_full = quantize_nvfp4_full_ref(w_bf16_new, hyst_state.weight_scale_2)
    target_q_u8.copy_(q_full)
    copy_1byte_scale_bits_(target_scale_swizzled, swizzle_128x4_5d_tensor(s_full) if layout_kind == "flashinfer_128x4_5d" else s_full)
    _refresh_nvfp4_alphas_(hyst_state.weight_scale_2, input_scale_2, target_weight_scale_2, target_alpha, moe_alphas, expert_idx, up_weight_scale_2)
    return int(q_full.numel() + target_scale_swizzled.numel())
def _patch_nvfp4_scales_(
    layout_kind: QuantLayoutKind,
    target_scale_swizzled: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    new_s_u8: torch.Tensor,
    dims: tuple[int, int, int],
) -> tuple[int, int]:
    if layout_kind == "flashinfer_128x4_5d":
        flat_phys = swizzle_128x4_flat_indices(coords[0], coords[1], coords[2], dims[1], dims[2])
        s_flat = target_scale_swizzled.view(-1).view(torch.uint8)
        unch = s_flat[flat_phys] == new_s_u8
        chg = ~unch
        if bool(chg.any().item()):
            s_flat[flat_phys[chg]] = new_s_u8[chg]
        return int(unch.sum().item()), int(chg.sum().item())
    s3 = target_scale_swizzled.view(*dims).view(torch.uint8)
    unch = s3[coords] == new_s_u8
    chg = ~unch
    if bool(chg.any().item()):
        s3[coords[0][chg], coords[1][chg], coords[2][chg]] = new_s_u8[chg]
    return int(unch.sum().item()), int(chg.sum().item())
def _should_trigger_full_rescale(
    w_bf16_new: torch.Tensor, dirty_amax: float, hyst_state: NVFP4HysteresisState
) -> bool:
    if dirty_amax > hyst_state.amax_cap:
        return True
    if hyst_state.max_steps_without_refresh > 0 and (
        hyst_state.steps_since_refresh + 1 >= hyst_state.max_steps_without_refresh
    ):
        full_amax = float(w_bf16_new.to(torch.float32).abs().amax().item())
        return full_amax < hyst_state.shrink_ratio * hyst_state.amax_ref
    return False
def _exec_nvfp4_in_band_(
    w_bf16_new: torch.Tensor,
    dm: DirtyBlockMaskResult,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    dirty_f32: torch.Tensor,
    target_q_u8: torch.Tensor,
    target_scale_swizzled: torch.Tensor,
    hyst_state: NVFP4HysteresisState,
    layout_kind: QuantLayoutKind,
    dims: tuple[int, int, int],
    use_triton: bool,
) -> DirtyRequantTelemetry:
    if (
        use_triton
        and w_bf16_new.device.type in ("cuda", "xpu")
        and triton_dirty_requant_available(w_bf16_new.device)
        and resolve_fp8_requant_cap(w_bf16_new.device, None, "nvfp4")[0]
    ):
        try:
            launch_dirty_requant_nvfp4_triton(
                w_bf16_new,
                dm.dirty_block_ids,
                target_q_u8,
                target_scale_swizzled,
                weight_scale_2=hyst_state.weight_scale_2,
                layout_id=_LAYOUT_TO_TRITON_ID[layout_kind],
                m_rows=dims[1],
                k_s=dims[2],
            )
            hyst_state.steps_since_refresh += 1
            return DirtyRequantTelemetry(
                "nvfp4",
                layout_kind,
                dm.n_total_blocks,
                dm.n_dirty_blocks,
                0,
                dm.clean_skip_ratio,
                False,
                dm.n_dirty_blocks * 9,
            )
        except Exception:
            if w_bf16_new.device.type != "xpu":
                raise
    new_packed, new_s_fp8 = quantize_nvfp4_block16_ref(dirty_f32, hyst_state.weight_scale_2)
    target_q_u8.view(*dims, 8)[coords] = new_packed
    n_unch, s_bytes = _patch_nvfp4_scales_(
        layout_kind, target_scale_swizzled, coords, new_s_fp8.view(torch.uint8), dims
    )
    hyst_state.steps_since_refresh += 1
    return DirtyRequantTelemetry(
        "nvfp4",
        layout_kind,
        dm.n_total_blocks,
        dm.n_dirty_blocks,
        n_unch,
        dm.clean_skip_ratio,
        False,
        int(new_packed.numel()) + s_bytes,
    )
def _run_nvfp4_guarded_(
    w_bf16_new: torch.Tensor,
    dm: DirtyBlockMaskResult,
    target_q_u8: torch.Tensor,
    target_scale_swizzled: torch.Tensor,
    hyst_state: NVFP4HysteresisState,
    layout_kind: QuantLayoutKind,
    dims: tuple[int, int, int],
    opts: dict[str, Any],
) -> DirtyRequantTelemetry:
    if dm.n_dirty_blocks == 0:
        return _empty_telemetry("nvfp4", layout_kind, dm.n_total_blocks)
    coords = decode_block_ids(dm.dirty_block_ids, dims[1], dims[2])
    dirty_f32 = w_bf16_new.view(*dims, NVFP4_BLOCK_SIZE)[coords].to(torch.float32)
    if _should_trigger_full_rescale(w_bf16_new, float(dirty_f32.abs().amax().item()), hyst_state):
        written = _apply_nvfp4_full_rescale_(
            w_bf16_new,
            target_q_u8,
            target_scale_swizzled,
            hyst_state,
            layout_kind=layout_kind,
            target_weight_scale_2=opts["ws2"],
            target_alpha=opts["alpha"],
            input_scale_2=opts["in_s2"],
            moe_alphas=opts["moe_alphas"],
            expert_idx=opts["expert_idx"],
            up_weight_scale_2=opts["up_s2"],
        )
        return DirtyRequantTelemetry(
            "nvfp4",
            layout_kind,
            dm.n_total_blocks,
            dm.n_dirty_blocks,
            0,
            dm.clean_skip_ratio,
            True,
            written,
        )
    return _exec_nvfp4_in_band_(
        w_bf16_new,
        dm,
        coords,
        dirty_f32,
        target_q_u8,
        target_scale_swizzled,
        hyst_state,
        layout_kind,
        dims,
        opts["use_triton"],
    )
def dirty_requant_nvfp4_inplace_(
    w_bf16_new: torch.Tensor,
    changed_flat_indices: torch.Tensor,
    target_q_u8: torch.Tensor,
    target_scale_swizzled: torch.Tensor,
    hyst_state: NVFP4HysteresisState,
    *,
    layout_kind: QuantLayoutKind = "flashinfer_128x4_5d",
    target_weight_scale_2: torch.Tensor | None = None,
    target_alpha: torch.Tensor | None = None,
    input_scale_2: float | None = None,
    moe_alphas: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None),
    expert_idx: int | None = None,
    up_weight_scale_2: float | None = None,
    probe_result: ProbeVerificationResult | None = None,
    slice_guard_table: Any | None = None,
    slice_key: str | None = None,
    expected_epoch: int | None = None,
    expected_from_ver: int | None = None,
    target_to_ver: int | None = None,
    expected_physical_slot_id: int | None = None,
    use_triton: bool = False,
) -> DirtyRequantTelemetry:
    """In-place dirty-block BF16 -> NVFP4 requantization with hysteresis + alpha refresh."""
    _check_probe_gate(layout_kind, probe_result)
    if layout_kind not in ("flashinfer_128x4_5d", "row_major"):
        raise AnchorFullSyncRequired(f"unsupported_nvfp4_layout:{layout_kind}")
    b, m, k = validate_logical_shape(tuple(w_bf16_new.shape), NVFP4_BLOCK_SIZE)
    if target_q_u8.dtype != torch.uint8 or tuple(target_q_u8.shape) != (w_bf16_new.shape[:-1] + (k // 2,)):
        raise ValueError(f"target_q_u8 must have dtype uint8 and shape {w_bf16_new.shape[:-1] + (k // 2,)}")
    dims = (b, m, k // NVFP4_BLOCK_SIZE)
    if not w_bf16_new.is_contiguous() or not target_q_u8.is_contiguous() or w_bf16_new.device != target_q_u8.device:  # fmt: skip
        raise ValueError("w_bf16_new and target_q_u8 must be contiguous and on the same device")
    _validate_scale_buffer(target_scale_swizzled, layout_kind, dims, target_q_u8.device)
    dm = derive_dirty_block_ids(changed_flat_indices, tuple(w_bf16_new.shape), NVFP4_BLOCK_SIZE)
    if dm.n_dirty_blocks > 0:
        assert_finite_blocks(w_bf16_new.view(*dims, NVFP4_BLOCK_SIZE)[decode_block_ids(dm.dirty_block_ids, dims[1], dims[2])], "w_dirty")
    opts = {"ws2": target_weight_scale_2, "alpha": target_alpha, "in_s2": input_scale_2, "moe_alphas": moe_alphas, "expert_idx": expert_idx, "up_s2": up_weight_scale_2, "use_triton": use_triton}
    guard_ctx = _acquire_slice_guard(slice_guard_table, slice_key, expected_epoch, int(target_q_u8.data_ptr()), expected_from_ver=expected_from_ver, target_to_ver=target_to_ver, expected_physical_slot_id=expected_physical_slot_id, sync_device=target_q_u8.device)
    with guard_ctx:
        return _run_nvfp4_guarded_(
            w_bf16_new, dm, target_q_u8, target_scale_swizzled,
            hyst_state, layout_kind, dims, opts,
        )
def _resolve_opt_attr(model: nn.Module, dotted: str | None) -> torch.Tensor | None:
    if dotted is None:
        return None
    cur: Any = model
    for seg in dotted.split("."):
        cur = getattr(cur, seg)
    return cur
def _resolve_parent_and_attr(model: nn.Module, dotted: str) -> tuple[nn.Module, str]:
    parts = dotted.split(".")
    cur: nn.Module = model
    for seg in parts[:-1]:
        cur = getattr(cur, seg)
    return cur, parts[-1]
def _apply_spec_for_layer(
    model: nn.Module, name: str, spec: LayerRequantSpec, tensors_map: dict[str, torch.Tensor]
) -> None:
    if spec.changed_indices_key not in tensors_map:
        raise KeyError(f"Missing changed indices tensor {spec.changed_indices_key!r} for {name!r}")
    wm, wa = _resolve_parent_and_attr(model, spec.weight_attr)
    if bool(getattr(wm, "_interleave_for_swiglu_fusion", False)):
        raise AnchorFullSyncRequired(f"swiglu_interleaved_weight_unsupported:{name}")
    sm, sa = _resolve_parent_and_attr(model, spec.scale_attr)
    target_q, target_s = getattr(wm, wa), getattr(sm, sa)
    w_new, c_idx = tensors_map[name], tensors_map[spec.changed_indices_key]
    guard_kw: dict[str, Any] = {
        "probe_result": spec.probe_result,
        "slice_guard_table": spec.slice_guard_table,
        "slice_key": spec.slice_key,
        "expected_epoch": spec.expected_epoch,
        "expected_from_ver": getattr(spec, "expected_from_ver", None),
        "target_to_ver": getattr(spec, "target_to_ver", None),
        "expected_physical_slot_id": getattr(spec, "expected_physical_slot_id", None),
        "use_triton": spec.use_triton,
    }
    if spec.fmt == "mxfp8":
        dirty_requant_mxfp8_inplace_(
            w_new, c_idx, target_q, target_s, layout_kind=spec.layout_kind,
            canonical_scale_u8=_resolve_opt_attr(model, spec.canonical_scale_attr), **guard_kw,
        )
        return
    if spec.fmt == "nvfp4":
        if spec.hyst_state is None:
            raise ValueError(f"NVFP4 LayerRequantSpec for {name!r} requires hyst_state")
        moe_alphas = (
            _resolve_opt_attr(model, spec.g1_alphas_attr),
            _resolve_opt_attr(model, spec.g1_alphas_up_attr),
            _resolve_opt_attr(model, spec.g2_alphas_attr),
        )
        dirty_requant_nvfp4_inplace_(
            w_new, c_idx, target_q, target_s, spec.hyst_state, layout_kind=spec.layout_kind,
            target_weight_scale_2=_resolve_opt_attr(model, spec.weight_scale_2_attr),
            target_alpha=_resolve_opt_attr(model, spec.alpha_attr), input_scale_2=spec.input_scale_2,
            moe_alphas=moe_alphas, expert_idx=spec.expert_idx,
            up_weight_scale_2=spec.up_weight_scale_2, **guard_kw,
        )
        return
    raise ValueError(f"Unknown RequantFormat: {spec.fmt!r}")
def make_sglang_dirty_requant_custom_loader(
    registry: Mapping[str, LayerRequantSpec],
) -> Callable[[nn.Module, list[tuple[str, torch.Tensor]]], int]:
    """Return a zero-fork SGLang --custom-weight-loader callable (model, named_tensors) -> int."""
    def _custom_loader(model: nn.Module, named_tensors: list[tuple[str, torch.Tensor]]) -> int:
        tensors_map = dict(named_tensors)
        updated = 0
        for name, spec in registry.items():
            if name in tensors_map:
                _apply_spec_for_layer(model, name, spec, tensors_map)
                updated += 1
        return updated
    return _custom_loader
