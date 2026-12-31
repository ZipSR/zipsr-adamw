# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Version, zero-copy alias, ROCm no-JIT, and 8-check fail-closed guards for ZeRO-3."""
from __future__ import annotations

import inspect
import os
import re
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

MIN_DEEPSPEED_VERSION: tuple[int, int, int] = (0, 20, 2)
CERTIFIED_PHASE_B_MAX_VERSION: tuple[int, int, int] = (0, 20, 5)
CERTIFIED_MAX_DEEPSPEED_VERSION: tuple[int, int, int] = (0, 20, 9999)
GINV13_BF16_GRAD_WARN_GA: int = 16
GINV13_BF16_GRAD_ERROR_GA: int = 32


def validate_bf16_grad_swamping_guard(
    *,
    allow_bf16_grads: bool,
    gradient_accumulation_steps: int,
    ack_bf16_grad_swamping: bool = False,
) -> None:
    """Enforce `GINV-13`: warn at `ga>=16` and fail-closed at `ga>=32` under `allow_bf16_grads=True`."""
    if not allow_bf16_grads:
        return
    ga = int(gradient_accumulation_steps)
    if ga >= GINV13_BF16_GRAD_ERROR_GA and not ack_bf16_grad_swamping:
        raise ValueError(
            f"GINV-13: allow_bf16_grads=True with gradient_accumulation_steps={ga} (>= {GINV13_BF16_GRAD_ERROR_GA}) "
            "risks BF16 gradient swamping; pass ack_bf16_grad_swamping=True to override."
        )
    if ga >= GINV13_BF16_GRAD_WARN_GA:
        warnings.warn(
            f"GINV-13: allow_bf16_grads=True with gradient_accumulation_steps={ga} (>= {GINV13_BF16_GRAD_WARN_GA}) "
            "may suffer BF16 gradient swamping.",
            UserWarning,
            stacklevel=2,
        )


def parse_deepspeed_version(version_str: str) -> tuple[int, int, int]:
    """Parse leading numeric `MAJOR.MINOR.PATCH` tuple from a DeepSpeed version string."""
    match = re.match(r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?", str(version_str))
    if match is None:
        raise ValueError(f"Unparseable DeepSpeed version string: {version_str!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def validate_deepspeed_version(version_str: str | None = None) -> tuple[int, int, int]:
    """Reject `DeepSpeed < 0.20.2` (blocks `0.18.6`/`0.19.7` `+2 B/p` clone bug)."""
    raw = version_str
    if raw is None:
        import importlib.metadata as meta

        raw = str(meta.version("deepspeed"))
    parsed = parse_deepspeed_version(raw)
    if parsed < MIN_DEEPSPEED_VERSION:
        raise ValueError(
            f"DeepSpeed {raw} unsupported; requires >= 0.20.2 "
            "(0.18.6/0.19.7 silently clone +2 B/p due to torch.device == str bug; "
            "<= 0.17 lacks bf16_master_weights_and_grads)."
        )
    return parsed


def _is_enabled_offload(section: Any) -> bool:
    if not isinstance(section, Mapping):
        return False
    dev = str(section.get("device", "none") or "none").strip().lower()
    return dev != "none"


def _has_enabled_scaler(ds_config: Mapping[str, Any], scaler: Any) -> bool:
    if scaler is not None:
        chk = getattr(scaler, "is_enabled", None)
        if bool(chk()) if callable(chk) else bool(scaler):
            return True
    fp16_cfg = ds_config.get("fp16")
    return isinstance(fp16_cfg, Mapping) and bool(fp16_cfg.get("enabled", False))


def _check_zero_opt_flags(zero_cfg: Mapping[str, Any]) -> None:
    if _is_enabled_offload(zero_cfg.get("offload_optimizer")):
        raise ValueError("ZeRO-3 ZipSR forbids offload_optimizer != 'none'.")
    if _is_enabled_offload(zero_cfg.get("offload_param")):
        raise ValueError("ZeRO-3 ZipSR forbids offload_param != 'none'.")
    if bool(zero_cfg.get("zero_quantized_weights", False)) or bool(
        zero_cfg.get("zero_quantized_nontrainable_weights", False)
    ):
        raise ValueError("ZeRO-3 ZipSR forbids zero_quantized_weights / zero_quantized_nontrainable_weights.")
    hpz = zero_cfg.get("zero_hpz_partition_size", 1)
    if int(hpz) > 1:
        raise ValueError(f"ZeRO-3 ZipSR forbids zero_hpz_partition_size > 1 (got {hpz}).")


def _check_forbidden_extensions(ds_config: Mapping[str, Any], zero_cfg: Mapping[str, Any]) -> None:
    for ext_key in ("zenflow", "super_offload", "reflow"):
        top_val = ds_config.get(ext_key)
        sub_val = zero_cfg.get(ext_key)
        top_on = bool(top_val.get("enabled", True)) if isinstance(top_val, Mapping) else bool(top_val)
        sub_on = bool(sub_val.get("enabled", True)) if isinstance(sub_val, Mapping) else bool(sub_val)
        if top_on or sub_on:
            raise ValueError(f"ZeRO-3 ZipSR forbids incompatible extension {ext_key!r}.")


def validate_communication_data_type_guard(
    ds_config: Mapping[str, Any],
    *,
    ack_bf16_grad_swamping: bool = False,
) -> str:
    """Guard `communication_data_type` against DeepSpeed `#8913` BF16 reduce-scatter swamping."""
    raw_comm = ds_config.get("communication_data_type")
    comm = str(raw_comm or "").strip().lower()
    if comm in ("fp16", "float16"):
        raise ValueError(f"ZeRO-3 ZipSR forbids communication_data_type={raw_comm!r}.")
    ga = int(ds_config.get("gradient_accumulation_steps", 1) or 1)
    dt_cfg = ds_config.get("data_types")
    ga_dt = str(dt_cfg.get("grad_accum_dtype", "")).strip().lower() if isinstance(dt_cfg, Mapping) else ""
    if ga >= GINV13_BF16_GRAD_ERROR_GA and comm != "fp32" and not ack_bf16_grad_swamping:
        raise ValueError(
            f"GINV-13 / DeepSpeed #8913: gradient_accumulation_steps={ga} (>= {GINV13_BF16_GRAD_ERROR_GA}) "
            f"requires communication_data_type='fp32' (got {raw_comm!r}) to prevent BF16 reduce-scatter swamping; "
            "pass ack_bf16_grad_swamping=True to override."
        )
    if ga >= GINV13_BF16_GRAD_WARN_GA and comm != "fp32":
        warnings.warn(
            f"GINV-13 / DeepSpeed #8913: gradient_accumulation_steps={ga} with communication_data_type={raw_comm!r} "
            "may suffer BF16 reduce-scatter swamping; set communication_data_type='fp32'.",
            UserWarning,
            stacklevel=2,
        )
    elif ga_dt == "fp32" and comm == "bf16":
        warnings.warn(
            "DeepSpeed #8913: grad_accum_dtype='fp32' with communication_data_type='bf16' "
            "rounds gradients to BF16 during reduce-scatter before FP32 accumulation.",
            UserWarning,
            stacklevel=2,
        )
    return comm or "unspecified"


def validate_reduce_scatter_grad_dtype(
    observed_dtype: str,
    *,
    gradient_accumulation_steps: int,
    ack_bf16_grad_swamping: bool = False,
) -> None:
    """Fail closed when `GAS >= 32` observes BF16 reduce-scatter grads (`DeepSpeed #8913`)."""
    ga = int(gradient_accumulation_steps)
    if ga >= GINV13_BF16_GRAD_ERROR_GA and observed_dtype == "bf16" and not ack_bf16_grad_swamping:
        raise ValueError(
            f"GINV-13 / DeepSpeed #8913: observed reduce_scatter_grad_dtype='bf16' at "
            f"gradient_accumulation_steps={ga} (>= {GINV13_BF16_GRAD_ERROR_GA}); "
            "set communication_data_type='fp32' or pass ack_bf16_grad_swamping=True."
        )


def validate_zero3_ds_config(
    ds_config: Mapping[str, Any],
    *,
    deepspeed_version: str | None = None,
    step_in_backward: bool = False,
    scaler: Any = None,
    allow_bf16_grads: bool = False,
    ack_bf16_grad_swamping: bool = False,
    z3_optimizer: Any = None,
) -> None:
    """Enforce all 8 fail-closed ZeRO-3 compatibility guards + `GINV-13` + `>=0.21` alias probe."""
    if deepspeed_version is not None:
        validate_deepspeed_version(deepspeed_version)
    if _has_enabled_scaler(ds_config, scaler):
        raise ValueError("ZeRO-3 ZipSR forbids fp16 / GradScaler / LossScaler.")
    if step_in_backward:
        raise ValueError("ZeRO-3 ZipSR forbids step_in_backward=True.")
    zero_cfg = ds_config.get("zero_optimization")
    if not isinstance(zero_cfg, Mapping):
        zero_cfg = {}
    _check_zero_opt_flags(zero_cfg)
    _check_forbidden_extensions(ds_config, zero_cfg)
    validate_bf16_grad_swamping_guard(
        allow_bf16_grads=bool(allow_bf16_grads),
        gradient_accumulation_steps=int(ds_config.get("gradient_accumulation_steps", 1) or 1),
        ack_bf16_grad_swamping=bool(ack_bf16_grad_swamping),
    )
    validate_communication_data_type_guard(
        ds_config,
        ack_bf16_grad_swamping=bool(ack_bf16_grad_swamping),
    )
    if z3_optimizer is not None and deepspeed_version is not None:
        probe_unverified_deepspeed_alias(z3_optimizer, deepspeed_version=deepspeed_version)
    stage = int(zero_cfg.get("stage", 0) or 0)
    bf16_cfg = ds_config.get("bf16")
    if isinstance(bf16_cfg, Mapping) and "bf16_master_weights_and_gradients" in bf16_cfg:
        raise ValueError(
            "Use 'bf16_master_weights_and_grads' (not 'bf16_master_weights_and_gradients') "
            "in ds_config['bf16']; DeepSpeed 0.20.x Pydantic schema forbids the long key."
        )
    dt_cfg = ds_config.get("data_types")
    bf16_on = isinstance(bf16_cfg, Mapping) and bool(bf16_cfg.get("enabled", False))
    fp32_ga = isinstance(dt_cfg, Mapping) and str(dt_cfg.get("grad_accum_dtype", "")).lower() == "fp32"
    if stage == 1 and bf16_on and fp32_ga:
        warnings.warn(
            "zero_stage=1 + bf16 + grad_accum_dtype='fp32' silently routes to BF16_Optimizer (+4 B/p FP32 master).",
            RuntimeWarning,
            stacklevel=2,
        )


def assert_zero_copy_alias(z3_optimizer: Any) -> int:
    """Verify `fp32_partitioned_groups_flat[i].data_ptr() == fp16_partitioned_groups_flat[i].data_ptr()`."""
    fp32_list = getattr(z3_optimizer, "fp32_partitioned_groups_flat", None)
    fp16_list = getattr(z3_optimizer, "fp16_partitioned_groups_flat", None)
    if fp32_list is None or fp16_list is None or len(fp32_list) != len(fp16_list):
        raise RuntimeError("KS-Z3-ALIAS: missing or mismatched ZeRO-3 partitioned flat groups.")
    checked = 0
    for idx, (p32, p16) in enumerate(zip(fp32_list, fp16_list, strict=True)):
        if p32 is None or p16 is None or int(p16.numel()) == 0:
            continue
        if int(p32.data_ptr()) != int(p16.data_ptr()):
            raise RuntimeError(
                f"KS-Z3-ALIAS: subgroup {idx} broke zero-copy aliasing "
                f"(fp32 ptr={int(p32.data_ptr())} != fp16 ptr={int(p16.data_ptr())})."
            )
        checked += 1
    return checked


def validate_rocm_no_jit(
    ds_config: Mapping[str, Any],
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Verify ROCm `DS_BUILD_OPS=0` zero-JIT configuration (no optimizer/offload/aio/quant)."""
    src_env = os.environ if env is None else env
    if str(src_env.get("DS_BUILD_OPS", "")).strip() != "0":
        raise ValueError("ROCm ZeRO-3 zero-JIT requires DS_BUILD_OPS=0.")
    if "optimizer" in ds_config:
        raise ValueError("ROCm ZeRO-3 zero-JIT forbids declaring ds_config['optimizer'].")
    if ds_config.get("aio"):
        raise ValueError("ROCm ZeRO-3 zero-JIT forbids NVMe 'aio' config.")
    validate_zero3_ds_config(ds_config)
    return True


def probe_unverified_deepspeed_alias(
    z3_optimizer: Any,
    *,
    deepspeed_version: str | None = None,
) -> int:
    """For uncertified `DeepSpeed >= 0.21`, fail-closed probe `data_ptr()` aliasing and `dtype` match."""
    raw = deepspeed_version if deepspeed_version is not None else getattr(z3_optimizer, "deepspeed_version", None)
    if raw is None:
        ds_mod = sys.modules.get("deepspeed")
        raw = getattr(ds_mod, "__version__", None) if ds_mod is not None else None
    if raw is None:
        return 0
    parsed = parse_deepspeed_version(str(raw))
    if parsed <= CERTIFIED_MAX_DEEPSPEED_VERSION:
        return 0
    import torch

    checked = assert_zero_copy_alias(z3_optimizer)
    fp32_list = getattr(z3_optimizer, "fp32_partitioned_groups_flat", ())
    fp16_list = getattr(z3_optimizer, "fp16_partitioned_groups_flat", ())
    for idx, (p32, p16) in enumerate(zip(fp32_list, fp16_list, strict=True)):
        if p32 is None or p16 is None or int(p16.numel()) == 0:
            continue
        if p32.dtype != p16.dtype or p16.dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError(
                f"KS-Z3-DS021-PROBE: DeepSpeed {raw} subgroup {idx} dtype mismatch "
                f"(fp32={p32.dtype}, fp16={p16.dtype})."
            )
    return checked


def _resolve_ds_ver(z3_optimizer: Any, deepspeed_version: str | None) -> str | None:
    raw = deepspeed_version if deepspeed_version is not None else getattr(z3_optimizer, "deepspeed_version", None)
    if raw is None:
        ds_mod = sys.modules.get("deepspeed")
        raw = getattr(ds_mod, "__version__", None) if ds_mod is not None else None
    return None if raw is None else str(raw)
def detect_assert_ints_arity(fn: Any) -> int:
    """Return `1` (DS `0.20.2-0.20.4`) or `2` (`0.20.5+` adding `ds_process_group`) via reflection."""
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind != inspect.Parameter.VAR_KEYWORD]
    return 2 if len(params) >= 2 else 1
def probe_split_mxfp8_phase_a_hooks(
    z3_optimizer: Any, params: Sequence[Any], *, deepspeed_version: str | None = None,
    ag_handle_cls: Any = None, multi_handle_cls: Any = None, status_enum: Any = None,
) -> dict[str, Any]:
    """Enforce `0.20.2-0.20.5` certified arity or all 5 `>= 0.21.0` Phase A structural probes."""
    raw = _resolve_ds_ver(z3_optimizer, deepspeed_version)
    if raw is None:
        return {"mode": "no_version_metadata", "assert_ints_arity": 1}
    parsed = validate_deepspeed_version(raw)
    ai_fn = getattr(z3_optimizer, "assert_ints_same_as_other_ranks", None)
    arity = detect_assert_ints_arity(ai_fn) if callable(ai_fn) else (2 if parsed >= (0, 20, 5) else 1)
    if parsed <= CERTIFIED_MAX_DEEPSPEED_VERSION:
        return {"mode": "certified_0.20.x", "version": raw, "assert_ints_arity": arity}
    if not params or not callable(getattr(params[0], "all_gather_coalesced", None)):
        raise RuntimeError(f"SMX-DS021-PROBE: DeepSpeed {raw} missing param.all_gather_coalesced.")
    agc_p = inspect.signature(params[0].all_gather_coalesced).parameters
    if not {"params", "safe_mode", "quantize"}.issubset(agc_p):
        raise RuntimeError(f"SMX-DS021-PROBE: DeepSpeed {raw} all_gather_coalesced signature drift: {list(agc_p)}.")
    if ag_handle_cls is None or "handle_dependency" not in inspect.signature(ag_handle_cls.wait).parameters:
        raise RuntimeError(f"SMX-DS021-PROBE: DeepSpeed {raw} AllGatherCoalescedHandle.wait missing handle_dependency.")
    if multi_handle_cls is None or not callable(getattr(multi_handle_cls, "wait", None)):
        raise RuntimeError(f"SMX-DS021-PROBE: DeepSpeed {raw} MultipleAllGatherHandles.wait not callable.")
    if status_enum is None or not all(hasattr(status_enum, k) for k in ("AVAILABLE", "NOT_AVAILABLE", "INFLIGHT")):
        raise RuntimeError(f"SMX-DS021-PROBE: DeepSpeed {raw} ZeroParamStatus missing required enum members.")
    probe_unverified_deepspeed_alias(z3_optimizer, deepspeed_version=raw)
    return {"mode": "probed_0.21+", "version": raw, "assert_ints_arity": arity}
def probe_split_mxfp8_phase_b_hooks(z3_optimizer: Any, *, deepspeed_version: str | None = None) -> tuple[bool, str]:
    """Verify `_prepare_sub_group` & `_reassign_or_swap_out_partitioned_parameters` for Phase B."""
    raw = _resolve_ds_ver(z3_optimizer, deepspeed_version)
    if raw is None:
        return False, "missing_deepspeed_version"
    parsed = parse_deepspeed_version(raw)
    if parsed < MIN_DEEPSPEED_VERSION:
        return False, f"unsupported_version_{raw}"
    prep = getattr(z3_optimizer, "_prepare_sub_group", None)
    reas = getattr(z3_optimizer, "_reassign_or_swap_out_partitioned_parameters", None)
    if not callable(prep) or not callable(reas):
        return False, "missing_phase_b_hooks"
    if parsed <= CERTIFIED_PHASE_B_MAX_VERSION:
        return True, f"certified_{raw}"
    p_sig, r_sig = list(inspect.signature(prep).parameters), list(inspect.signature(reas).parameters)
    if len(p_sig) != 1 or len(r_sig) != 1:
        return False, f"signature_drift_{raw}"
    return True, f"probed_{raw}"
__all__ = [
    "CERTIFIED_MAX_DEEPSPEED_VERSION",
    "CERTIFIED_PHASE_B_MAX_VERSION",
    "GINV13_BF16_GRAD_ERROR_GA",
    "GINV13_BF16_GRAD_WARN_GA",
    "MIN_DEEPSPEED_VERSION",
    "assert_zero_copy_alias",
    "detect_assert_ints_arity",
    "parse_deepspeed_version",
    "probe_split_mxfp8_phase_a_hooks",
    "probe_split_mxfp8_phase_b_hooks",
    "probe_unverified_deepspeed_alias",
    "validate_bf16_grad_swamping_guard",
    "validate_communication_data_type_guard",
    "validate_deepspeed_version",
    "validate_reduce_scatter_grad_dtype",
    "validate_rocm_no_jit",
    "validate_zero3_ds_config",
]
