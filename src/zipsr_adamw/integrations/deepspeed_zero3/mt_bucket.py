# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Homogeneous cross-offset MT bucketing & `WBF-Z3-03` grad guards for ZeRO-3 (`OPT-1`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from ...core.primitives import derive_hsdp_sr_seed, to_signed_i64
from ...kernels.backend import WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_FP32_MASTER
from ...kernels.dispatch_mt import build_or_get_mt_bucket
from ...kernels.triton_v3 import TRITON_ZIPSR_AVAILABLE, launch_zipsr_multitensor_step

BLOCK_SIZE = 128


def check_allow_bf16_bool(value: Any, *, ctx: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{ctx}: allow_bf16_grads must be a bool, got {type(value).__name__}.")
    return value


def validate_grad_dtype(t: torch.Tensor, *, allow_bf16_grads: bool, ctx: str) -> None:
    """Enforce `WBF-Z3-03`: FP32 only by default; FP32/BF16 when opt-in; always reject FP16."""
    allowed = (torch.float32, torch.bfloat16) if allow_bf16_grads else (torch.float32,)
    if t.dtype not in allowed:
        raise RuntimeError(
            f"WBF-Z3-03: {ctx} grad dtype {t.dtype} rejected (allow_bf16_grads={allow_bf16_grads})."
        )


def scale_grad_fp32(g_raw: torch.Tensor, valid_n: int, scale: float) -> torch.Tensor:
    """Single-parameter boundary FP32 slice promotion (bounded `<= 0.53 GiB` on 32B)."""
    g_sl = g_raw[:valid_n]
    if scale == 1.0:
        return g_sl if g_sl.dtype == torch.float32 else g_sl.to(dtype=torch.float32)
    return (g_sl.to(dtype=torch.float64) / scale).to(dtype=torch.float32)


def group_zero3_mt_buckets(
    candidates: Sequence[dict[str, Any]],
) -> dict[tuple[int, torch.dtype, torch.dtype, int], list[dict[str, Any]]]:
    """Group eligible 4-bit shards by homogeneous `(step_int, p_dtype, g_dtype, weight_mode)`."""
    grouped: dict[tuple[int, torch.dtype, torch.dtype, int], list[dict[str, Any]]] = {}
    for cand in candidates:
        p_view, g_view = cand["p_local"], cand["g_local"]
        w_mode = int(cand.get("weight_mode", WEIGHT_MODE_BF16_SR_NOECO if p_view.dtype == torch.bfloat16 else WEIGHT_MODE_FP32_MASTER))
        key = (int(cand["step_int"]), p_view.dtype, g_view.dtype, w_mode)
        grouped.setdefault(key, []).append({**cand, "weight_mode": w_mode})
    return grouped


def _to_mt_item(cand: dict[str, Any]) -> dict[str, Any]:
    st = cand["st"]
    return {
        "p_local": cand["p_local"], "g_local": cand["g_local"],
        "m_q": st["m_q"], "m_scale": st["m_scale"],
        "v_q": st["v_q"], "v_scale": st["v_scale"],
        "kahan": st.get("kahan_i8"), "n_blk": int(cand["valid_n"]) // BLOCK_SIZE,
        "seed_i64": to_signed_i64(int(cand["seed_u64"])), "wd": float(cand["wd"]),
        "elem_offset": int(cand["elem_offset"]), "capturable": False,
    }


def _launch_one_mt_group(
    key: tuple[int, torch.dtype, torch.dtype, int],
    group_cands: list[dict[str, Any]],
    opts: Mapping[str, float],
    mt_cache: OrderedDict[Any, Any],
    mt_cache_max: int,
) -> int:
    items = [_to_mt_item(c) for c in group_cands]
    topo_key = ("zero3_mt", str(items[0]["p_local"].device), key[1], key[2], key[3], len(items))
    bucket, _new = build_or_get_mt_bucket(mt_cache, mt_cache_max, topo_key, items)
    bc1 = 1.0 - (opts["b1"] ** key[0])
    bc2 = 1.0 - (opts["b2"] ** key[0])
    launch_zipsr_multitensor_step(
        bucket, lr=opts["lr"], beta1=opts["b1"], beta2=opts["b2"],
        inv_bc1=1.0 / bc1, bc1=bc1, inv_sqrt_bc2=1.0 / (bc2 ** 0.5),
        eps=opts["eps"], eco_ef_gain=0.0, eco_ef_cap=0.0,
        step_counter=key[0], is_first_step=(key[0] == 1),
        weight_mode=key[3], use_cautious=False, m_stochastic=False,
    )
    for c in group_cands:
        c["st"]["step"] = key[0]
    return key[0]


def dispatch_zero3_mt_candidates(
    candidates: Sequence[dict[str, Any]], *, lr: float, b1: float, b2: float, eps: float,
    mt_cache: OrderedDict[Any, Any], mt_cache_max: int = 32,
) -> tuple[int, int]:
    """Launch homogeneous cross-offset MT buckets; returns `(n_buckets, max_step_int)`."""
    if not candidates or not TRITON_ZIPSR_AVAILABLE:
        return 0, 0
    opts = {"lr": float(lr), "b1": float(b1), "b2": float(b2), "eps": float(eps)}
    grouped, max_step = group_zero3_mt_buckets(candidates), 0
    for key, group_cands in grouped.items():
        max_step = max(max_step, _launch_one_mt_group(key, group_cands, opts, mt_cache, mt_cache_max))
    return len(grouped), max_step


def try_collect_zero3_mt_cand(
    bridge: Any, p: Any, meta: tuple[str, tuple[int, ...], int], g_raw: torch.Tensor,
    opts: Mapping[str, Any], *, classify_fn: Any, rank_world_fn: Any, wrap_view_fn: Any,
) -> dict[str, Any] | None:
    """Return homogeneous MT bucket entry if eligible; else None triggers per-param fallback."""
    if not (opts["use_triton"] and not opts["use_cautious"] and TRITON_ZIPSR_AVAILABLE):
        return None
    z3_opt = bridge._z3_optimizer
    pg = z3_opt._get_param_partition_group(p) if hasattr(z3_opt, "_get_param_partition_group") else getattr(z3_opt, "dp_process_group", None)  # fmt: skip
    rank, world = rank_world_fn(pg, z3_opt)
    p_ds = getattr(p, "ds_tensor", p)
    valid_n = max(0, min(int(p_ds.numel()), meta[2] - rank * int(p_ds.numel())))
    if p_ds.device.type != "cuda" or valid_n <= 0 or (valid_n % BLOCK_SIZE) != 0:
        return None
    if classify_fn(meta[0], meta[1], meta[2], world, min_numel=bridge.min_numel) == "fp32_island":
        return None
    scale = float(bridge._active_combined_scale)
    if g_raw.dtype == torch.bfloat16 and scale != 1.0:
        return None
    validate_grad_dtype(g_raw, allow_bf16_grads=bridge.allow_bf16_grads, ctx=meta[0])
    g_local = (g_raw[:valid_n] if (g_raw.dtype == torch.bfloat16 and scale == 1.0) else scale_grad_fp32(g_raw, valid_n, scale)).view(-1, BLOCK_SIZE)  # fmt: skip
    st = bridge.get_or_init_4bit_state(meta[0], valid_n, p_ds)
    return {
        "p_local": wrap_view_fn(p_ds, valid_n), "g_local": g_local, "st": st, "valid_n": valid_n,
        "step_int": int(st["step"]) + 1, "wd": float(opts["wd"]), "elem_offset": rank * int(p_ds.numel()),
        "seed_u64": derive_hsdp_sr_seed(bridge.global_seed, int(st["step"]) + 1, meta[0], (rank,), use_global_block_offset=True),
    }


__all__ = [
    "BLOCK_SIZE", "check_allow_bf16_bool", "dispatch_zero3_mt_candidates",
    "group_zero3_mt_buckets", "scale_grad_fp32", "try_collect_zero3_mt_cand", "validate_grad_dtype",
]
