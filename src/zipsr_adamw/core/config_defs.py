# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Immutable ZipSR config dataclasses, `PROFILE_SPECS`, and startup/MPS helpers."""
from __future__ import annotations
import logging
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
import torch
import torch.distributed as dist
from ..quant import ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL, DEFAULT_PHILOX_ROUNDS
from .primitives import unwrap_local
_STARTUP_LOGGER = logging.getLogger("zipsr_adamw")
_SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)
_VALID_HW_SR: tuple[Any, ...] = ("auto", True, False)
@dataclass(frozen=True, slots=True)
class PrecisionConfig:
    """Immutable precision config (instance attr only; never inside optimizer state/meta).
    `cautious_max_scale`: optional cap on the per-block cautious rescale factor
    `block_size / max(sum(m*g > 0), 1)`. `None` (default) preserves unbounded
    Cautious AdamW bit-exact parity. For sparse/RL/noisy fine-tuning, `4.0`
    (exact `2^-2` floor, ~2.08e-9 false-clip rate at p=0.50; `8.0` optional;
    avoid `2.0` which clips ~46.5% of healthy blocks) is recommended.
    """
    mode: str = "bf16_sr_noeco"
    m_codebook: str = "nf4"
    m_nf4_sr: bool = False
    emb_state_mode: str = "4bit"
    use_cautious: bool = True
    cautious_2d_only: bool = True
    cautious_max_scale: float | None = None
    fp32_island_cautious: bool | None = None
    eco_ef_gain: float | None = None
    eco_ef_cap: float = 0.15
    block_size: int = ADAMW4BIT_BLOCK_SIZE
    min_numel: int = ADAMW4BIT_MIN_NUMEL
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS
@dataclass(frozen=True, slots=True)
class KernelConfig:
    """Immutable kernel execution config (instance attr only; never inside state/meta)."""
    backend: str | None = "triton"
    use_triton: bool = True
    use_l1_lut: bool = True
    capturable: bool = False
    num_warps: int | None = None
    num_stages: int | None = None
    maxnreg: int | None = None
    waves_per_eu: int | None = None
    blocks_per_program: int | None = None
    mt_max_numel: int | None = None
    mt_cache_max_entries: int = 128
    use_hw_bf16_sr: str | bool = "auto"
@dataclass(frozen=True, slots=True)
class MoEConfig:
    """Immutable grouped-3D MoE config (instance attr only; never inside state/meta)."""
    expert_chunked_3d: bool = False
    lazy_expert_step: bool = False
    cold_wd_policy: str = "lazy_exact"
PROFILE_SPECS: dict[str, dict[str, Any]] = {
    "llm_pretrain": {
        "mode": "bf16_sr_noeco",
        "m_codebook": "nf4",
        "emb_state_mode": "fp32",
        "use_cautious": True,
        "cautious_2d_only": True,
        "philox_rounds": 7,
    },
    "llm_sft": {
        "mode": "bf16_sr_noeco",
        "emb_state_mode": "fp32",
        "use_cautious": True,
        "cautious_2d_only": True,
        "philox_rounds": 7,
    },
    "vla_continuous": {
        "mode": "bf16_int8_kahan",
        "use_cautious": True,
        "cautious_2d_only": True,
        "emb_state_mode": "4bit",
        "default_weight_decay": 0.01,
        "philox_rounds": 7,
    },
    "rlvr_colocated": {
        "mode": "bf16_sr_noeco",
        "m_codebook": "nf4",
        "emb_state_mode": "fp32",
        "use_cautious": False,
        "default_weight_decay": 0.0,
        "philox_rounds": 7,
    },
    "moe_sparse": {
        "mode": "bf16_sr_noeco",
        "m_codebook": "nf4",
        "emb_state_mode": "fp32",
        "use_cautious": True,
        "cautious_2d_only": True,
        "expert_chunked_3d": True,
        "lazy_expert_step": True,
        "cold_wd_policy": "lazy_exact",
        "philox_rounds": 7,
    },
}
def _validate_cautious_max_scale(val: float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"cautious_max_scale must be finite and >= 1.0 or None, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 1.0:
        raise ValueError(f"cautious_max_scale must be finite and >= 1.0, got {val!r}")
    return fval
def _validate_fp32_island_cautious(val: Any) -> bool | None:
    if val is None:
        return None
    if not isinstance(val, bool):
        raise ValueError(f"fp32_island_cautious must be bool or None, got {val!r}")
    return val
def resolve_fp32_island_cautious(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    group: Mapping[str, Any],
) -> bool:
    """Resolve cautious masking for FP32-state islands (`True` overrides auto `cautious_exempt`)."""
    isl_c = getattr(optimizer, "fp32_island_cautious", None)
    if isl_c is False:
        return False
    if isl_c is True:
        return bool(
            optimizer.use_cautious
            and p_local.ndim >= 2
            and id(p) not in optimizer.exempt_cautious_param_ids
        )
    return bool(optimizer._should_apply_cautious(p, group))
def _pick(
    name: str,
    flat: Any,
    cfg_val: Any,
    prof_val: Any,
    default: Any,
    *,
    has_cfg: bool,
    has_flat: bool,
) -> Any:
    if has_flat and has_cfg and flat != cfg_val:
        raise ValueError(f"Conflicting {name}: flat kwarg={flat!r} vs config field={cfg_val!r}")
    return (
        flat
        if has_flat
        else (cfg_val if has_cfg else (prof_val if prof_val is not None else default))
    )
_NULLABLE_UNSET_KEYS: frozenset[str] = frozenset({"cautious_max_scale", "fp32_island_cautious"})
def _is_fp32_state_readonly(opt: Any, p: torch.Tensor, g: dict[str, Any]) -> bool:
    pl = unwrap_local(p)
    if (
        bool(g.get("fp32_state", False))
        or (
            (opt.emb_state_fp32 or opt.emb_state_mode == "row_v_int8_m")
            and bool(g.get("zipsr_emb", False))
            and not bool(g.get("emb_row_v_int8_m", False))
        )
        or pl.ndim < 2
        or int(p.numel()) == 0
    ):
        return True
    if opt._should_use_moe3d(p, g) and int(p.numel()) >= opt.min_numel:
        return False
    return int(p.numel()) < opt.min_numel or (int(pl.numel()) % opt.block_size != 0)
def emit_startup_summary(
    optimizer: Any, *, profile_name: str | None, quiet: bool = False, max_ratio: float = 0.05
) -> tuple[str, str, str] | None:
    if (
        quiet
        or int(getattr(optimizer, "rank", 0)) != 0
        or (dist.is_available() and dist.is_initialized() and int(dist.get_rank()) != 0)
    ):
        return None
    from .config import format_startup_summary
    lines = format_startup_summary(optimizer, profile_name=profile_name, max_ratio=max_ratio)
    for ln in lines:
        _STARTUP_LOGGER.info(ln)
    return lines
def warn_mps_fallback_once(optimizer: Any) -> bool:
    """Warn once per optimizer if any param sits on Apple MPS (redirecting to `zipsr-mlx`)."""
    if getattr(optimizer, "_warned_mps_fallback", False):
        return False
    if any(
        unwrap_local(p).device.type == "mps" for g in optimizer.param_groups for p in g["params"]
    ):
        optimizer._warned_mps_fallback = True
        warnings.warn(
            "ZipSRAdamW: Triton v3 does not support Apple MPS; falling back to PyTorch eager. "
            "Install native Metal 3.1 kernels via `pip install zipsr-mlx`.",
            UserWarning,
            stacklevel=3,
        )
        return True
    return False
