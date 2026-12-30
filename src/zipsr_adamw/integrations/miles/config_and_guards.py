# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Configuration, capability probing, fail-closed guards, and KV-cache math for Miles."""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import Any

import torch

from ...sync.split_mxfp8_delta import validate_fp8_dtype_tag

MILES_NATIVE_BPP: float = 14.00
ZIPSR_PURE_VRAM_BPP_EXACT: float = 3.0625
ZIPSR_PURE_VRAM_BPP_DISPLAY: float = 3.06
SAVED_BPP_EXACT: float = MILES_NATIVE_BPP - ZIPSR_PURE_VRAM_BPP_EXACT
SAVED_BPP_DISPLAY: float = 10.94
SAVED_PCT_DISPLAY: float = 78.1
_GIB: float = float(1024 ** 3)
_DEFAULT_EXCLUDE: tuple[str, ...] = ("*.gate.weight", "gate.weight", "router", "embed", "norm", "lm_head")
_VALID_BACKENDS = frozenset({"megatron", "fsdp2", "torchtitan"})
_VALID_PRECISIONS = frozenset({"bf16", "split_mxfp8"})
_BAD_MXFP8_BACKENDS = frozenset({"flashinfer_trtllm"})
_PROTOCOL_PATH = "zipsr_adamw.integrations.miles.rdma_delta_bridge:build_miles_delta_protocol"


@dataclass(frozen=True)
class MilesZipSRConfig:
    """Validated config for zero-fork Miles + SGLang ZipSR sparse delta sync."""

    backend: str = "megatron"
    precision: str = "bf16"
    params_per_gpu_billions: float = 3.5
    colocate: bool = False
    update_weight_transfer_mode: str = "custom"
    mxfp8_backend: str = "triton"
    fp8_dtype_tag: str = "e4m3fn"
    true_on_policy: bool = False
    train_forward_mxfp8: bool = False
    allow_top_downgrade: bool = False
    top_mode: str = "native"
    enable_delta_epilogue: bool = True
    exclude_modules: tuple[str, ...] = _DEFAULT_EXCLUDE
    lr: float = 1e-4
    weight_decay: float = 0.01
    use_triton: bool = True
    verify_weights_sha256: bool = True
    protocol_path: str = _PROTOCOL_PATH

    def to_miles_args(self) -> dict[str, Any]:
        return {
            "update_weight_transfer_mode": self.update_weight_transfer_mode,
            "custom_weight_transfer_protocol_path": self.protocol_path,
            "offload_train": False,
            "optimizer_cpu_offload": False,
            "stream_optimizer_state_to_disk": False,
            "exclude_modules": list(self.exclude_modules),
            "precision": self.precision,
            "top_mode": self.top_mode,
        }


def estimate_miles_kv_cache_savings(params_per_gpu_billions: float) -> dict[str, Any]:
    """Estimate pure VRAM released per GPU (rejects bool, non-finite, and `<= 0.0`)."""
    if isinstance(params_per_gpu_billions, bool) or not isinstance(params_per_gpu_billions, (int, float)):
        raise ValueError(f"params_per_gpu_billions must be a positive finite number, got {params_per_gpu_billions!r}.")
    p_b = float(params_per_gpu_billions)
    if not math.isfinite(p_b) or p_b <= 0.0:
        raise ValueError(f"params_per_gpu_billions must be finite and > 0.0, got {params_per_gpu_billions!r}.")
    released_exact = p_b * 1e9 * SAVED_BPP_EXACT / _GIB
    released_disp = p_b * 1e9 * SAVED_BPP_DISPLAY / _GIB
    return {
        "params_per_gpu_billions": p_b, "native_bpp": MILES_NATIVE_BPP,
        "zipsr_bpp_exact": ZIPSR_PURE_VRAM_BPP_EXACT, "zipsr_bpp_display": ZIPSR_PURE_VRAM_BPP_DISPLAY,
        "saved_bpp_exact": SAVED_BPP_EXACT, "saved_bpp_display": SAVED_BPP_DISPLAY,
        "saved_pct": SAVED_PCT_DISPLAY, "released_gib_exact": round(released_exact, 4),
        "released_gib_display": round(released_disp, 2),
        "assumption_note": "Linear scaling assumption: ~3.5B-4.0B trainable params/GPU shard yields +35.7-40.8 GiB/GPU.",
        "verification_status": "ESTIMATE_PENDING_SILICON",
    }


def _check_offload_and_precision(
    optimizer_cpu_offload: bool, stream_optimizer_state_to_disk: bool, fsdp_cpu_offload: bool,
    host_adamw: bool, offload_train_target: str, colocate_sleep_wake_compat: bool,
    fp16: bool, grad_scaler_enabled: bool, reuse_grad_buf_for_mxfp8_param_ag: bool,
) -> None:
    if optimizer_cpu_offload or stream_optimizer_state_to_disk or fsdp_cpu_offload or host_adamw:
        raise ValueError("CPU/NVMe optimizer offload is incompatible with pure-VRAM ZipSR Miles plugin.")
    if str(offload_train_target).lower() == "disk" and not colocate_sleep_wake_compat:
        raise ValueError("offload_train_target='disk' requires explicit colocate_sleep_wake_compat=True.")
    if fp16 or grad_scaler_enabled:
        raise ValueError("FP16 / GradScaler is unsupported; use BF16-SR or Split-MXFP8.")
    if reuse_grad_buf_for_mxfp8_param_ag:
        raise ValueError("reuse_grad_buf_for_mxfp8_param_ag=True conflicts with zero-master-weight ZipSR.")


def _check_sglang_layout(
    mxfp8_backend: str, fp8_dtype_tag: str, has_weight_scale_inv_shuffled: bool,
    convert_mxfp8_to_block: bool, aiter_bpreshuffled: bool, deepgemm_hc_prenorm: bool,
    hpc_bf16xfp32_gemm: bool, load_rejection: str,
) -> None:
    validate_fp8_dtype_tag(fp8_dtype_tag)
    if str(mxfp8_backend).strip().lower() in _BAD_MXFP8_BACKENDS or has_weight_scale_inv_shuffled:
        raise ValueError("flashinfer_trtllm / weight_scale_inv_shuffled cannot use in-place MXFP8 delta scatter.")
    if convert_mxfp8_to_block or aiter_bpreshuffled or deepgemm_hc_prenorm or hpc_bf16xfp32_gemm:
        raise ValueError("Swizzled/repacked SGLang kernel layout cannot use in-place sparse delta scatter.")
    if str(load_rejection).strip():
        raise ValueError(f"SGLang weight_updater rejected in-place load: {load_rejection}.")


def _resolve_top_mode(
    precision: str, true_on_policy: bool, train_forward_mxfp8: bool, allow_top_downgrade: bool
) -> str:
    if not true_on_policy:
        return "disabled"
    if precision == "bf16" or train_forward_mxfp8:
        return "native"
    if not allow_top_downgrade:
        raise ValueError(
            "TOP_INCOMPATIBLE: Split-MXFP8 with true_on_policy=True requires train_forward_mxfp8=True "
            "(pass allow_top_downgrade=True to opt into non-TOP/TIS mode)."
        )
    return "downgraded_non_top_tis"


def build_miles_zipsr_config(
    *,
    backend: str = "megatron", precision: str = "bf16", params_per_gpu_billions: float = 3.5,
    colocate: bool = False, update_weight_transfer_mode: str = "custom",
    upstream_colocate_custom_enabled: bool = False, mxfp8_backend: str = "triton",
    fp8_dtype_tag: str = "e4m3fn", has_weight_scale_inv_shuffled: bool = False,
    convert_mxfp8_to_block: bool = False, aiter_bpreshuffled: bool = False,
    deepgemm_hc_prenorm: bool = False, hpc_bf16xfp32_gemm: bool = False, load_rejection: str = "",
    optimizer_cpu_offload: bool = False, stream_optimizer_state_to_disk: bool = False,
    fsdp_cpu_offload: bool = False, host_adamw: bool = False, offload_train_target: str = "none",
    colocate_sleep_wake_compat: bool = False, fp16: bool = False, grad_scaler_enabled: bool = False,
    reuse_grad_buf_for_mxfp8_param_ag: bool = False, true_on_policy: bool = False,
    train_forward_mxfp8: bool = False, allow_top_downgrade: bool = False,
    enable_delta_epilogue: bool = True, exclude_modules: tuple[str, ...] = _DEFAULT_EXCLUDE,
    lr: float = 1e-4, weight_decay: float = 0.01, use_triton: bool = True,
    verify_weights_sha256: bool = True,
) -> MilesZipSRConfig:
    """Build and fail-closed validate a `MilesZipSRConfig`."""
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported Miles backend={backend!r}; expected {sorted(_VALID_BACKENDS)}.")
    if precision not in _VALID_PRECISIONS:
        raise ValueError(f"Unsupported precision={precision!r}; expected {sorted(_VALID_PRECISIONS)}.")
    estimate_miles_kv_cache_savings(params_per_gpu_billions)
    _check_offload_and_precision(
        optimizer_cpu_offload, stream_optimizer_state_to_disk, fsdp_cpu_offload, host_adamw,
        offload_train_target, colocate_sleep_wake_compat, fp16, grad_scaler_enabled,
        reuse_grad_buf_for_mxfp8_param_ag,
    )
    _check_sglang_layout(
        mxfp8_backend, fp8_dtype_tag, has_weight_scale_inv_shuffled, convert_mxfp8_to_block,
        aiter_bpreshuffled, deepgemm_hc_prenorm, hpc_bf16xfp32_gemm, load_rejection,
    )
    if colocate and update_weight_transfer_mode == "custom" and not upstream_colocate_custom_enabled:
        raise ValueError("colocate=True with update_weight_transfer_mode='custom' requires upstream IPC hook or custom_weight_loaders.")
    top_mode = _resolve_top_mode(precision, true_on_policy, train_forward_mxfp8, allow_top_downgrade)
    norm_excl = tuple(dict.fromkeys(("*.gate.weight", "gate.weight", *exclude_modules)))
    return MilesZipSRConfig(
        backend=backend, precision=precision, params_per_gpu_billions=float(params_per_gpu_billions),
        colocate=bool(colocate), update_weight_transfer_mode=str(update_weight_transfer_mode),
        mxfp8_backend=str(mxfp8_backend).strip().lower(), fp8_dtype_tag=validate_fp8_dtype_tag(fp8_dtype_tag),
        true_on_policy=bool(true_on_policy), train_forward_mxfp8=bool(train_forward_mxfp8),
        allow_top_downgrade=bool(allow_top_downgrade), top_mode=top_mode,
        enable_delta_epilogue=bool(enable_delta_epilogue), exclude_modules=norm_excl,
        lr=float(lr), weight_decay=float(weight_decay), use_triton=bool(use_triton),
        verify_weights_sha256=bool(verify_weights_sha256),
    )


def validate_sync_epoch_and_digest(
    sync_epoch: int | None, last_applied_epoch: int, *,
    expected_sha256: str | None = None, actual_sha256: str | None = None,
    require_sha256: bool = True,
) -> int:
    """Enforce strictly monotonic `sync_epoch` and optional SHA-256 integrity."""
    if isinstance(sync_epoch, bool) or not isinstance(sync_epoch, int):
        raise ValueError(f"sync_epoch must be a strictly monotonic int, got {sync_epoch!r}.")
    if sync_epoch <= int(last_applied_epoch):
        raise ValueError(f"Stale or duplicate sync_epoch={sync_epoch} <= last_applied_epoch={last_applied_epoch}.")
    if require_sha256:
        if not expected_sha256 or not actual_sha256:
            raise ValueError("weights_sha256 is required when verify_weights_sha256=True.")
        if str(expected_sha256) != str(actual_sha256):
            raise RuntimeError(f"weights_sha256 mismatch at epoch {sync_epoch}: {expected_sha256!r} != {actual_sha256!r}.")
    return int(sync_epoch)


def assert_colocate_state_device_homogeneous(optimizer: Any) -> None:
    """Verify every `optimizer.state` tensor (incl. tensor `step`) resides on its param device."""
    state = getattr(optimizer, "state", None)
    if not isinstance(state, dict):
        return
    for param, st in state.items():
        if not isinstance(param, torch.Tensor) or not isinstance(st, dict):
            continue
        p_dev = param.device
        for key, val in st.items():
            if isinstance(val, torch.Tensor) and val.device != p_dev:
                raise ValueError(f"Colocate device mismatch in optimizer.state[{key!r}]: {val.device} != {p_dev}.")


def probe_sglang_capabilities(
    *,
    bucket_cls: Any | None = None,
    router_routes: Any | None = None,
    runner: Any | None = None,
) -> dict[str, bool]:
    """Lazily probe Miles/SGLang/Ray/NIXL availability and dynamic runtime capabilities."""
    caps: dict[str, bool] = {
        mod: importlib.util.find_spec(mod) is not None for mod in ("miles", "sglang", "ray", "nixl")
    }
    caps["flattened_bucket_multi_dtypes"] = bool(
        getattr(bucket_cls, "supports_multi_dtypes", False)
    ) if bucket_cls is not None else False
    if router_routes is None:
        caps["plugin_weight_update_route"] = False
    elif isinstance(router_routes, dict):
        caps["plugin_weight_update_route"] = "/plugin_weight_update" in router_routes
    else:
        caps["plugin_weight_update_route"] = any("/plugin_weight_update" in str(r) for r in router_routes)
    updater = getattr(runner, "weight_updater", None) if runner is not None else None
    caps["weight_updater_load_rejection"] = bool(
        updater is not None and hasattr(updater, "load_rejection")
    )
    return caps


def probe_miles_optimizer_hooks(miles_target: Any | None = None) -> dict[str, bool]:
    """Reflectively probe optional Miles optimizer hook attributes without importing `miles`."""
    if miles_target is None:
        return {
            "custom_optimizer_path": False,
            "manages_bf16_stochastic_rounding": False,
            "supports_colocate_ipc": False,
        }
    return {
        "custom_optimizer_path": hasattr(miles_target, "custom_optimizer_path"),
        "manages_bf16_stochastic_rounding": bool(
            getattr(miles_target, "manages_bf16_stochastic_rounding", False)
        ),
        "supports_colocate_ipc": bool(getattr(miles_target, "supports_colocate_ipc", False)),
    }
