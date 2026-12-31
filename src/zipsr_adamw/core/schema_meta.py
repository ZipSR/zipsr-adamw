# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Schema v2 constants, metadata builders, and group-hyperparameter validators."""
from __future__ import annotations
import dataclasses
import math
import warnings
from typing import Any
import torch
import torch.distributed as dist
from ..quant import (
    WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_FP32_MASTER, validate_m_codebook_meta,
)
from .primitives import is_xla_device, unwrap_local
from .runtime_hooks import get_logical_shape
ZIPSR_STATE_SCHEMA_VERSION: int = 2
SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)
MODE_TO_INT: dict[str, int] = {
    "fp32_master": WEIGHT_MODE_FP32_MASTER,
    "bf16_sr_noeco": WEIGHT_MODE_BF16_SR_NOECO,
    "bf16_int8_kahan": WEIGHT_MODE_BF16_INT8_KAHAN,
    "bf16_rtn_eco050": WEIGHT_MODE_BF16_RTN_ECO050,
}
REQUIRED_META_KEYS: tuple[str, ...] = (
    "schema_version",
    "mode",
    "block_size",
    "philox_rounds",
    "use_l1_lut",
    "use_cautious",
    "cautious_2d_only",
    "m_nf4_sr",
    "emb_state_fp32",
)
STATE_KEY_EXPECTED_DTYPES: dict[str, torch.dtype] = {
    "m_q": torch.uint8,
    "v_q": torch.uint8,
    "m_scale": torch.float32,
    "v_scale": torch.float32,
    "kahan_i8": torch.int8,
    "v_row": torch.float32,
    "m_q_i8": torch.int8,
    "m_scale_i8": torch.float32,
    "exp_avg": torch.float32,
    "exp_avg_sq": torch.float32,
    "ema_grad_norm": torch.float32,
    "ema_norm_step": torch.int64,
    "expert_steps": torch.int64,
    "expert_log_decay_acc": torch.float32,
}
def validate_group_hparams(group: dict[str, Any]) -> None:
    """Validate optimizer hyperparameters for a single param group."""
    lr = group["lr"]
    if isinstance(lr, torch.Tensor):
        if lr.numel() != 1:
            raise ValueError(f"Tensor lr must be scalar (0-D/1-elem), got shape={tuple(lr.shape)}")
        if not bool(group.get("capturable", False)) and not is_xla_device(lr.device):
            lr_val = float(lr.item())
            if not math.isfinite(lr_val) or lr_val < 0.0:
                raise ValueError(f"Invalid learning rate: {lr_val}")
    else:
        lr_val = float(lr)
        if not math.isfinite(lr_val) or lr_val < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
    b1, b2 = float(group["betas"][0]), float(group["betas"][1])
    if not (math.isfinite(b1) and 0.0 <= b1 < 1.0):
        raise ValueError(f"Invalid beta parameter at index 0: {group['betas'][0]}")
    if not (math.isfinite(b2) and 0.0 <= b2 < 1.0):
        raise ValueError(f"Invalid beta parameter at index 1: {group['betas'][1]}")
    eps_val = float(group["eps"])
    if not (math.isfinite(eps_val) and eps_val >= 0.0):
        raise ValueError(f"Invalid epsilon value: {group['eps']}")
    wd_val = float(group["weight_decay"])
    if not (math.isfinite(wd_val) and wd_val >= 0.0):
        raise ValueError(f"Invalid weight_decay value: {group['weight_decay']}")
    for bad_key in ("maximize", "amsgrad", "differentiable", "fused"):
        if group.get(bad_key):
            raise ValueError(f"Unsupported ZipSRAdamW param group option {bad_key}=True.")
    if "mode" in group and group["mode"] is not None and str(group["mode"]) not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported per-group mode={group['mode']!r}; expected one of {SUPPORTED_MODES}"
        )
def warn_weight_mode_risks(
    param_groups: list[dict[str, Any]], default_mode: str, seen: set[str],
) -> None:
    """Emit one-time `UserWarning`s for RTN/experimental weight modes (CORE-11/15/16)."""
    def _once(key: str, msg: str) -> None:
        if key not in seen:
            seen.add(key)
            warnings.warn(msg, UserWarning, stacklevel=3)
    if default_mode == "bf16_rtn_eco050":
        _once("eco050", "mode='bf16_rtn_eco050' is experimental and can overshoot or drift in sub-half-ULP LR regimes; prefer 'bf16_sr_noeco' or 'bf16_int8_kahan'.")
    for g in param_groups:
        gm = str(g["mode"]) if g.get("mode") is not None else default_mode
        if gm == "bf16_rtn_eco050":
            _once("eco050", "mode='bf16_rtn_eco050' is experimental and can overshoot or drift in sub-half-ULP LR regimes; prefer 'bf16_sr_noeco' or 'bf16_int8_kahan'.")
        for p in g.get("params", ()):
            dt = unwrap_local(p).dtype
            if dt == torch.float16:
                _once("fp16_rtn", "torch.float16 parameter detected in masterless RTN path (no FP32 master copy); updates may stall. Prefer bfloat16+SR or float32 with GradScaler.")
            elif gm == "fp32_master" and dt == torch.bfloat16:
                _once("fp32m_bf16", "mode='fp32_master' with bfloat16 parameter keeps no FP32 master copy (RTN path); use 'bf16_sr_noeco' or 'bf16_int8_kahan' for bfloat16 weights.")
def resolve_logical_param_shape(p: torch.Tensor) -> tuple[int, ...]:
    """Resolve local logical shape, honoring sentinel logical-shape registry metadata."""
    p_local = unwrap_local(p)
    raw_log_sh = get_logical_shape(p)
    if p_local.numel() == 0 and raw_log_sh:
        return tuple(int(d) for d in raw_log_sh)
    return tuple(int(d) for d in p_local.shape)
def build_state_meta(
    *, mode: str, block_size: int, philox_rounds: int, use_l1_lut: bool, use_cautious: bool,
    cautious_2d_only: bool, m_nf4_sr: bool, emb_state_fp32: bool,
    triton_kernel_version: str = "v3", expert_chunked_3d: bool = False,
    ema_world_size: int | None = None, emb_state_mode: str = "4bit", m_codebook: str = "nf4",
    cautious_max_scale: float | None = None, fp32_island_cautious: bool | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Construct canonical Schema v2 `zipsr_meta` header."""
    ws = (int(dist.get_world_size()) if (dist.is_available() and dist.is_initialized()) else 1) if ema_world_size is None else int(ema_world_size)  # fmt: skip
    return {
        "schema_version": ZIPSR_STATE_SCHEMA_VERSION, "mode": mode, "block_size": int(block_size),
        "philox_rounds": int(philox_rounds), "use_l1_lut": bool(use_l1_lut),
        "use_cautious": bool(use_cautious), "cautious_2d_only": bool(cautious_2d_only),
        "m_nf4_sr": bool(m_nf4_sr), "emb_state_fp32": bool(emb_state_fp32),
        "emb_state_mode": str(emb_state_mode), "triton_kernel_version": str(triton_kernel_version),
        "expert_chunked_3d": bool(expert_chunked_3d), "ema_world_size": ws,
        **({"m_codebook": str(m_codebook)} if str(m_codebook) != "nf4" else {}),
        **({"cautious_max_scale": float(cautious_max_scale)} if cautious_max_scale is not None else {}),
        **({"fp32_island_cautious": bool(fp32_island_cautious)} if fp32_island_cautious is not None else {}),
    }  # fmt: skip
def validate_state_meta(
    meta: dict[str, Any],
    expected: dict[str, Any],
    *,
    expert_chunked_3d: bool | None = None,
) -> None:
    """Fail closed if checkpoint `zipsr_meta` disagrees with live optimizer configuration."""
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Checkpoint zipsr_meta missing required keys: {missing}")
    for key in REQUIRED_META_KEYS:
        if meta[key] != expected[key]:
            raise ValueError(
                f"Checkpoint zipsr_meta mismatch on {key!r}: "
                f"checkpoint={meta[key]!r} vs optimizer={expected[key]!r}"
            )
    exp_moe = expected.get("expert_chunked_3d") if expert_chunked_3d is None else expert_chunked_3d
    if (
        "expert_chunked_3d" in meta
        and exp_moe is not None
        and bool(meta["expert_chunked_3d"]) != bool(exp_moe)
    ):
        raise ValueError(
            f"Checkpoint zipsr_meta mismatch on 'expert_chunked_3d': "
            f"checkpoint={meta['expert_chunked_3d']!r} vs optimizer={exp_moe!r}"
        )
    if "emb_state_mode" in meta and "emb_state_mode" in expected:
        if str(meta["emb_state_mode"]) != str(expected["emb_state_mode"]):
            raise ValueError(
                f"Checkpoint zipsr_meta mismatch on 'emb_state_mode': "
                f"checkpoint={meta['emb_state_mode']!r} vs optimizer={expected['emb_state_mode']!r}"
            )
    validate_m_codebook_meta(meta, expected)
    if meta.get("cautious_max_scale") != expected.get("cautious_max_scale"):
        raise ValueError(
            "Checkpoint zipsr_meta mismatch on 'cautious_max_scale': "
            f"checkpoint={meta.get('cautious_max_scale')!r} "
            f"vs optimizer={expected.get('cautious_max_scale')!r}"
        )
    if meta.get("fp32_island_cautious") != expected.get("fp32_island_cautious"):
        raise ValueError(
            "Checkpoint zipsr_meta mismatch on 'fp32_island_cautious': "
            f"checkpoint={meta.get('fp32_island_cautious')!r} "
            f"vs optimizer={expected.get('fp32_island_cautious')!r}"
        )
def _assert_no_dataclasses(obj: Any, ctx: str) -> None:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        raise ValueError(f"Custom dataclass {type(obj).__name__} forbidden inside {ctx}.")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_dataclasses(v, f"{ctx}[{k!r}]")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_no_dataclasses(v, f"{ctx}[{i}]")
