# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Homogeneous cross-offset MT bucketing & `WBF-Z3-03` grad guards for ZeRO-3 (`OPT-1`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import hashlib
import struct
from typing import Any

import torch
import torch.distributed as dist

from ...core.primitives import derive_hsdp_sr_seed, is_triton_device, to_signed_i64
from ...kernels.backend import WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_FP32_MASTER
from ...kernels.dispatch_mt import build_or_get_mt_bucket
from ...kernels.triton_v3 import TRITON_ZIPSR_AVAILABLE, launch_zipsr_multitensor_step

BLOCK_SIZE = 128
MAX_MT_SCALED_BUCKET_BYTES = 256 * 1024 * 1024
BucketKey = tuple[int, torch.dtype, torch.dtype, int, bool, float]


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
) -> dict[BucketKey, list[dict[str, Any]]]:
    """Group eligible 4-bit shards by `(step, p_dtype, g_dtype, weight_mode, use_cautious, cautious_max_scale)`."""
    grouped: dict[BucketKey, list[dict[str, Any]]] = {}
    for cand in candidates:
        p_view, g_view = cand["p_local"], cand["g_local"]
        valid_n = int(cand.get("valid_n", p_view.numel()))
        if valid_n <= 0 or (valid_n % BLOCK_SIZE) != 0:
            raise ValueError(f"GUARD-V31Z3-02: valid_n={valid_n} must be positive and divisible by {BLOCK_SIZE}.")
        w_mode = int(cand.get("weight_mode", WEIGHT_MODE_BF16_SR_NOECO if p_view.dtype == torch.bfloat16 else WEIGHT_MODE_FP32_MASTER))
        key: BucketKey = (
            int(cand["step_int"]), p_view.dtype, g_view.dtype, w_mode,
            bool(cand.get("use_cautious", False)), float(cand.get("cautious_max_scale", 0.0)),
        )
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


def _chunk_scaled_micro_buckets(
    group_cands: list[dict[str, Any]], *, max_bytes: int = MAX_MT_SCALED_BUCKET_BYTES,
) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_b = 0
    for c in group_cands:
        est_b = int(c["g_local"].numel() * c["g_local"].element_size()) if c.get("scaled_promoted", False) else 0
        if cur and est_b > 0 and cur_b + est_b > max_bytes:
            chunks.append(cur)
            cur, cur_b = [], 0
        cur.append(c)
        cur_b += est_b
    if cur:
        chunks.append(cur)
    return chunks


def _launch_one_mt_group(
    key: BucketKey,
    group_cands: list[dict[str, Any]],
    opts: Mapping[str, float],
    mt_cache: OrderedDict[Any, Any],
    mt_cache_max: int,
) -> int:
    items = [_to_mt_item(c) for c in group_cands]
    topo_key = ("zero3_mt", str(items[0]["p_local"].device), key[1], key[2], key[3], key[4], key[5], len(items))
    bucket, _new = build_or_get_mt_bucket(mt_cache, mt_cache_max, topo_key, items)
    bc1 = 1.0 - (opts["b1"] ** key[0])
    bc2 = 1.0 - (opts["b2"] ** key[0])
    c_max = key[5] if key[5] > 0.0 else None
    launch_zipsr_multitensor_step(
        bucket, lr=opts["lr"], beta1=opts["b1"], beta2=opts["b2"],
        inv_bc1=1.0 / bc1, bc1=bc1, inv_sqrt_bc2=1.0 / (bc2 ** 0.5),
        eps=opts["eps"], eco_ef_gain=0.0, eco_ef_cap=0.0,
        step_counter=key[0], is_first_step=(key[0] == 1),
        weight_mode=key[3], use_cautious=key[4], m_stochastic=False,
        cautious_max_scale=c_max,
    )
    for c in group_cands:
        c["st"]["step"] = key[0]
    return key[0]


def dispatch_zero3_mt_candidates(
    candidates: Sequence[dict[str, Any]], *, lr: float, b1: float, b2: float, eps: float,
    mt_cache: OrderedDict[Any, Any], mt_cache_max: int = 32,
) -> tuple[int, int]:
    """Launch homogeneous cross-offset MT micro-buckets (`<=256 MiB`); returns `(n_buckets, max_step)`."""
    if not candidates or not TRITON_ZIPSR_AVAILABLE:
        return 0, 0
    opts = {"lr": float(lr), "b1": float(b1), "b2": float(b2), "eps": float(eps)}
    grouped, max_step, launched = group_zero3_mt_buckets(candidates), 0, 0
    for key, group_cands in grouped.items():
        for chunk in _chunk_scaled_micro_buckets(group_cands):
            max_step = max(max_step, _launch_one_mt_group(key, chunk, opts, mt_cache, mt_cache_max))
            launched += 1
    return launched, max_step


def _cand_seed_and_grad(
    bridge: Any, meta_name: str, g_raw: torch.Tensor, valid_n: int, next_step: int, rank: int, step_hash: Any,
) -> tuple[torch.Tensor, int, bool]:
    scale = float(bridge._active_combined_scale)
    validate_grad_dtype(g_raw, allow_bf16_grads=bridge.allow_bf16_grads, ctx=meta_name)
    zc_bf16 = g_raw.dtype == torch.bfloat16 and scale == 1.0
    g_local = (g_raw[:valid_n] if zc_bf16 else scale_grad_fp32(g_raw, valid_n, scale)).view(-1, BLOCK_SIZE)  # fmt: skip
    seed = (
        bridge._derive_sr_seed_fast(meta_name, next_step, step_hash)
        if hasattr(bridge, "_derive_sr_seed_fast")
        else derive_hsdp_sr_seed(bridge.global_seed, next_step, meta_name, (rank,), use_global_block_offset=True)
    )
    return g_local, seed, (not zc_bf16 and scale != 1.0)


def try_collect_zero3_mt_cand(
    bridge: Any, p: Any, meta: tuple[str, tuple[int, ...], int], g_raw: torch.Tensor,
    opts: Mapping[str, Any], *, classify_fn: Any, rank_world_fn: Any, wrap_view_fn: Any,
    step_hash: Any = None,
) -> dict[str, Any] | None:
    """Return homogeneous MT bucket entry if eligible (supports `scale!=1.0` via FP64->FP32 & cautious)."""
    if not (opts["use_triton"] and TRITON_ZIPSR_AVAILABLE):
        return None
    z3_opt = bridge._z3_optimizer
    pg = z3_opt._get_param_partition_group(p) if hasattr(z3_opt, "_get_param_partition_group") else getattr(z3_opt, "dp_process_group", None)  # fmt: skip
    rank, world = rank_world_fn(pg, z3_opt)
    p_ds = getattr(p, "ds_tensor", p)
    valid_n = max(0, min(int(p_ds.numel()), meta[2] - rank * int(p_ds.numel())))
    if not is_triton_device(p_ds.device) or valid_n <= 0 or (valid_n % BLOCK_SIZE) != 0:
        return None
    if classify_fn(meta[0], meta[1], meta[2], world, min_numel=bridge.min_numel) == "fp32_island":
        return None
    st = bridge.get_or_init_4bit_state(meta[0], valid_n, p_ds)
    g_local, seed_u64, promoted = _cand_seed_and_grad(bridge, meta[0], g_raw, valid_n, int(st["step"]) + 1, rank, step_hash)
    return {
        "p_local": wrap_view_fn(p_ds, valid_n), "g_local": g_local, "st": st, "valid_n": valid_n,
        "step_int": int(st["step"]) + 1, "wd": float(opts["wd"]), "elem_offset": rank * int(p_ds.numel()),
        "seed_u64": seed_u64, "use_cautious": bool(opts["use_cautious"]),
        "cautious_max_scale": float(opts.get("cautious_max_scale", 0.0)), "scaled_promoted": promoted,
    }


def build_param_sr_tail(canonical_fqn: str) -> bytes:
    """Precompute immutable FQN + empty-coord tail matching `derive_hsdp_sr_seed` `0-bit`."""
    fqn_b = str(canonical_fqn).encode("utf-8")
    return struct.pack("<I", len(fqn_b)) + fqn_b + struct.pack("<I", 0)


def new_step_sr_hash(global_seed: int, step_int: int) -> Any:
    """Build one per-step `blake2b` prefix object reused via C-level `.copy()` per param."""
    h = hashlib.blake2b(digest_size=8, person=b"zipsr-hsdp-v1")
    h.update(struct.pack("<qq", int(global_seed), int(step_int)))
    return h


def derive_sr_seed_from_hash(step_h: Any, param_tail: bytes) -> int:
    """Derive 64-bit HSDP SR seed from `step_h.copy()` + precomputed `param_tail` (`0-bit` exact)."""
    h = step_h.copy()
    h.update(param_tail)
    return int(struct.unpack("<Q", h.digest())[0])


def _reduce_one_pg_counts(pg: Any, items: list[tuple[int, torch.Tensor]]) -> tuple[dict[int, int], int]:
    dev = items[0][1].device
    counts = torch.stack([(g != 0).sum().to(device=dev, dtype=torch.int64) for _, g in items])
    did_ar = 0
    if pg is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM, group=pg)
        did_ar = 1
    return {pid: int(cnt) for (pid, _), cnt in zip(items, counts.tolist(), strict=True)}, did_ar


def vectorized_cautious_all_reduce(
    z3_optimizer: Any, pending: list[tuple[Any, torch.Tensor]],
) -> tuple[dict[int, int], int]:
    """Single vectorized `all_reduce` per process group for cautious active counts."""
    if not pending:
        return {}, 0
    by_pg: dict[int, tuple[Any, list[tuple[int, torch.Tensor]]]] = {}
    for p, g_raw in pending:
        pg = z3_optimizer._get_param_partition_group(p) if hasattr(z3_optimizer, "_get_param_partition_group") else getattr(z3_optimizer, "dp_process_group", None)  # fmt: skip
        by_pg.setdefault(id(pg), (pg, []))[1].append((id(p), g_raw))
    reduced: dict[int, int] = {}
    ar_calls = 0
    for pg, items in by_pg.values():
        part, did_ar = _reduce_one_pg_counts(pg, items)
        reduced.update(part)
        ar_calls += did_ar
    return reduced, ar_calls


__all__ = [
    "BLOCK_SIZE", "MAX_MT_SCALED_BUCKET_BYTES", "build_param_sr_tail", "check_allow_bf16_bool",
    "derive_sr_seed_from_hash", "dispatch_zero3_mt_candidates", "group_zero3_mt_buckets",
    "new_step_sr_hash", "scale_grad_fp32", "try_collect_zero3_mt_cand", "validate_grad_dtype",
    "vectorized_cautious_all_reduce",
]
