# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Homogeneous cross-offset MT bucketing & `WBF-Z3-03` grad guards for ZeRO-3 (`OPT-1`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
import hashlib
import math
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
BucketKey = tuple[int, torch.dtype, torch.dtype, int, bool, float, float]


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


def inv_grad_scale_fp32(scale: float) -> float:
    """Validate `scale > 0` finite and return exact IEEE FP32 scalar `1.0 / scale`."""
    sc = float(scale)
    if not math.isfinite(sc) or sc <= 0.0:
        raise ValueError(f"GUARD-V31Z3-02: invalid grad scale={scale!r}.")
    inv = struct.unpack("<f", struct.pack("<f", 1.0 / sc))[0]
    if not math.isfinite(inv) or inv <= 0.0:
        raise ValueError(f"GUARD-V31Z3-02: invalid inv_grad_scale={inv!r} for scale={scale!r}.")
    return inv


def scale_grad_inv_fp32(g_raw: torch.Tensor, valid_n: int, scale: float) -> torch.Tensor:
    """FP32 multiply by `float32(1.0 / scale)` matching in-kernel `HAS_GRAD_SCALE` `0-bit`."""
    g_sl = g_raw[:valid_n]
    g_f = g_sl if g_sl.dtype == torch.float32 else g_sl.to(dtype=torch.float32)
    return g_f if scale == 1.0 else (g_f * inv_grad_scale_fp32(scale))


def release_mt_bucket_grad_refs(bucket: Mapping[str, Any]) -> None:
    """Clear strong references to transient `g_local` tensors after MT launch."""
    for entry in bucket.get("entries", ()):
        entry["g"] = None


def count_stale_mt_grad_refs(mt_cache: Mapping[Any, Any]) -> int:
    """Count non-None `entry['g']` references retained across cached MT buckets."""
    return sum(
        1 for bkt in mt_cache.values() for ent in bkt.get("entries", ()) if ent.get("g") is not None
    )


def _cand_g_dtype(cand: Mapping[str, Any]) -> torch.dtype:
    if "g_dtype_eff" in cand:
        return cand["g_dtype_eff"]
    if "g_local" in cand:
        return cand["g_local"].dtype
    g_raw = cand["g_raw"]
    return torch.bfloat16 if (g_raw.dtype == torch.bfloat16 and float(cand.get("scale", 1.0)) == 1.0) else torch.float32


def group_zero3_mt_buckets(
    candidates: Sequence[dict[str, Any]],
) -> dict[BucketKey, list[dict[str, Any]]]:
    """Group eligible 4-bit shards by `(step, p_dtype, g_dtype, weight_mode, use_cautious, cautious_max_scale)`."""
    grouped: dict[BucketKey, list[dict[str, Any]]] = {}
    for cand in candidates:
        p_view = cand["p_local"]
        valid_n = int(cand.get("valid_n", p_view.numel()))
        if valid_n <= 0 or (valid_n % BLOCK_SIZE) != 0:
            raise ValueError(f"GUARD-V31Z3-02: valid_n={valid_n} must be positive and divisible by {BLOCK_SIZE}.")
        w_mode = int(cand.get("weight_mode", WEIGHT_MODE_BF16_SR_NOECO if p_view.dtype == torch.bfloat16 else WEIGHT_MODE_FP32_MASTER))
        key: BucketKey = (
            int(cand["step_int"]), p_view.dtype, _cand_g_dtype(cand), w_mode,
            bool(cand.get("use_cautious", False)), float(cand.get("cautious_max_scale", 0.0)),
            float(cand.get("inv_grad_scale", 1.0)),
        )
        grouped.setdefault(key, []).append({**cand, "weight_mode": w_mode})
    return grouped


def _materialize_mt_cand(cand: dict[str, Any]) -> dict[str, Any]:
    if "g_local" in cand:
        return cand
    g_raw, valid_n, scale = cand["g_raw"], int(cand["valid_n"]), float(cand.get("scale", 1.0))
    zc_in_kernel = cand.get("inv_grad_scale", 1.0) != 1.0 or (g_raw.dtype == torch.bfloat16 and scale == 1.0)
    g_local = (g_raw[:valid_n] if zc_in_kernel else scale_grad_fp32(g_raw, valid_n, scale)).view(-1, BLOCK_SIZE)
    return {**cand, "g_local": g_local}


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


def _est_scaled_bytes(cand: Mapping[str, Any]) -> int:
    if not cand.get("scaled_promoted", False):
        return 0
    if "g_local" in cand:
        return int(cand["g_local"].numel() * cand["g_local"].element_size())
    return int(cand["valid_n"]) * 4


def _chunk_scaled_micro_buckets(
    group_cands: list[dict[str, Any]], *, max_bytes: int = MAX_MT_SCALED_BUCKET_BYTES,
) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_b = 0
    for c in group_cands:
        est_b = _est_scaled_bytes(c)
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
    *,
    chunk_idx: int = 0,
    stats: dict[str, int] | None = None,
) -> int:
    ready = [_materialize_mt_cand(c) for c in group_cands]
    items = [_to_mt_item(c) for c in ready]
    topo_key = (
        "zero3_mt", str(items[0]["p_local"].device), key[1], key[2], key[3], key[4], key[5],
        key[6], int(chunk_idx), len(items),
    )
    bucket, is_new = build_or_get_mt_bucket(mt_cache, mt_cache_max, topo_key, items)
    if stats is not None:
        stats["hits"] += int(not is_new)
        stats["misses"] += int(is_new)
    bc1 = 1.0 - (opts["b1"] ** key[0])
    bc2 = 1.0 - (opts["b2"] ** key[0])
    c_max = key[5] if key[5] > 0.0 else None
    launch_zipsr_multitensor_step(
        bucket, lr=opts["lr"], beta1=opts["b1"], beta2=opts["b2"],
        inv_bc1=1.0 / bc1, bc1=bc1, inv_sqrt_bc2=1.0 / (bc2 ** 0.5),
        eps=opts["eps"], eco_ef_gain=0.0, eco_ef_cap=0.0,
        step_counter=key[0], is_first_step=(key[0] == 1),
        weight_mode=key[3], use_cautious=key[4], m_stochastic=False,
        cautious_max_scale=c_max, inv_grad_scale=key[6],
    )
    release_mt_bucket_grad_refs(bucket)
    del ready, items
    for c in group_cands:
        c["st"]["step"] = key[0]
    return key[0]


def dispatch_zero3_mt_candidates(
    candidates: Sequence[dict[str, Any]], *, lr: float, b1: float, b2: float, eps: float,
    mt_cache: OrderedDict[Any, Any], mt_cache_max: int = 32,
    stats: dict[str, int] | None = None,
) -> tuple[int, int]:
    """Stream homogeneous cross-offset MT micro-buckets (`<=256 MiB`); returns `(n_buckets, max_step)`."""
    if not candidates or not TRITON_ZIPSR_AVAILABLE:
        return 0, 0
    plan = [
        (k, ch)
        for k, gc in group_zero3_mt_buckets(candidates).items()
        for ch in _chunk_scaled_micro_buckets(gc)
    ]
    max_step = 0
    for c_idx, (key, chunk) in enumerate(plan):
        max_step = max(
            max_step,
            _launch_one_mt_group(
                key, chunk, {"lr": float(lr), "b1": float(b1), "b2": float(b2), "eps": float(eps)},
                mt_cache, max(int(mt_cache_max), len(plan) * 2), chunk_idx=c_idx, stats=stats,
            ),
        )
    return len(plan), max_step


def _cand_seed_and_meta(
    bridge: Any, meta_name: str, g_raw: torch.Tensor, next_step: int, rank: int, step_hash: Any, use_triton: bool,
) -> tuple[int, float, bool, torch.dtype, float]:
    scale = float(bridge._active_combined_scale)
    validate_grad_dtype(g_raw, allow_bf16_grads=bridge.allow_bf16_grads, ctx=meta_name)
    inv_gs = inv_grad_scale_fp32(scale) if (use_triton and scale != 1.0) else 1.0
    zc_in = (g_raw.dtype == torch.bfloat16 and scale == 1.0) or (use_triton and scale != 1.0)
    seed = (
        bridge._derive_sr_seed_fast(meta_name, next_step, step_hash)
        if hasattr(bridge, "_derive_sr_seed_fast")
        else derive_hsdp_sr_seed(bridge.global_seed, next_step, meta_name, (rank,), use_global_block_offset=True)
    )
    eff_dt = g_raw.dtype if (use_triton and scale != 1.0) else (torch.bfloat16 if zc_in else torch.float32)
    return seed, scale, (not zc_in and scale != 1.0), eff_dt, inv_gs


def try_collect_zero3_mt_cand(
    bridge: Any, p: Any, meta: tuple[str, tuple[int, ...], int], g_raw: torch.Tensor,
    opts: Mapping[str, Any], *, classify_fn: Any, rank_world_fn: Any, wrap_view_fn: Any,
    step_hash: Any = None,
) -> dict[str, Any] | None:
    """Return lightweight MT bucket entry (zero pre-bucket grad copy; streamed at dispatch)."""
    if not (opts["use_triton"] and TRITON_ZIPSR_AVAILABLE):
        return None
    pg = bridge._z3_optimizer._get_param_partition_group(p) if hasattr(bridge._z3_optimizer, "_get_param_partition_group") else getattr(bridge._z3_optimizer, "dp_process_group", None)  # fmt: skip
    rank, world = rank_world_fn(pg, bridge._z3_optimizer)
    p_ds = getattr(p, "ds_tensor", p)
    valid_n = max(0, min(int(p_ds.numel()), meta[2] - rank * int(p_ds.numel())))
    if not is_triton_device(p_ds.device) or valid_n <= 0 or (valid_n % BLOCK_SIZE) != 0:
        return None
    if classify_fn(meta[0], meta[1], meta[2], world, min_numel=bridge.min_numel) == "fp32_island":
        return None
    st = bridge.get_or_init_4bit_state(meta[0], valid_n, p_ds)
    sm = _cand_seed_and_meta(bridge, meta[0], g_raw, int(st["step"]) + 1, rank, step_hash, True)
    return {
        "p_local": wrap_view_fn(p_ds, valid_n), "g_raw": g_raw, "scale": sm[1], "g_dtype_eff": sm[3],
        "st": st, "valid_n": valid_n, "step_int": int(st["step"]) + 1, "wd": float(opts["wd"]),
        "elem_offset": rank * int(p_ds.numel()), "seed_u64": sm[0], "inv_grad_scale": sm[4],
        "use_cautious": bool(opts["use_cautious"]),
        "cautious_max_scale": float(opts.get("cautious_max_scale", 0.0)), "scaled_promoted": sm[2],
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


def format_zero3_telemetry(bridge: Any) -> dict[str, Any]:
    """Return zero-sync read-only telemetry snapshot for `EXP-1` attribution."""
    return {
        "opt_ms": bridge.last_opt_ms,
        "combined_scale": bridge.last_combined_scale,
        "use_cautious": bridge.last_use_cautious,
        "mt_cache_hits": bridge.mt_cache_hits,
        "mt_cache_misses": bridge.mt_cache_misses,
        "ds_prepare_sub_group_ms": bridge.last_ds_prepare_sub_group_ms,
        "ds_post_step_ms": bridge.last_ds_post_step_ms,
        "cautious_ar_calls_last_step": bridge.cautious_all_reduces_last_step,
        "stale_g_refs_after_step": bridge.last_stale_g_refs,
        "reduce_scatter_grad_dtype": bridge.last_reduce_scatter_grad_dtype,
    }


def collect_zero3_step_split(
    bridge: Any,
    pairs: list[tuple[Any, Any, torch.Tensor]],
    opts: Mapping[str, Any],
    *,
    classify_fn: Any,
    rank_world_fn: Any,
    wrap_view_fn: Any,
) -> tuple[list[dict[str, Any]], list[tuple[Any, Any, torch.Tensor]]]:
    """Split subgroup params into zero-alloc MT candidates and non-MT fallback pairs."""
    step_hashes: dict[int, Any] = {}
    mt_cands: list[dict[str, Any]] = []
    non_mt: list[tuple[Any, Any, torch.Tensor]] = []
    for p, meta, g_raw in pairs:
        bridge.bf16_grad_steps += int(g_raw.dtype == torch.bfloat16)
        st_cur = bridge.states.get(meta[0])
        nxt = (int(st_cur["step"]) + 1) if st_cur is not None else 1
        sh = step_hashes.setdefault(nxt, new_step_sr_hash(bridge.global_seed, nxt))
        cand = try_collect_zero3_mt_cand(
            bridge, p, meta, g_raw, opts,
            classify_fn=classify_fn, rank_world_fn=rank_world_fn, wrap_view_fn=wrap_view_fn, step_hash=sh,
        )
        mt_cands.append(cand) if cand is not None else non_mt.append((p, meta, g_raw))
    return mt_cands, non_mt


def execute_zero3_active_subgroup(
    bridge: Any,
    pairs: list[tuple[Any, Any, torch.Tensor]],
    opts: Mapping[str, Any],
    *,
    classify_fn: Any,
    rank_world_fn: Any,
    wrap_view_fn: Any,
    step_one_fn: Any,
) -> int:
    """Split subgroup params, run cautious AR once on non-MT only, and stream MT micro-buckets."""
    mt_cands, non_mt = collect_zero3_step_split(
        bridge, pairs, opts, classify_fn=classify_fn, rank_world_fn=rank_world_fn, wrap_view_fn=wrap_view_fn,
    )
    reduced, ar_calls = (
        vectorized_cautious_all_reduce(bridge._z3_optimizer, [(it[0], it[2]) for it in non_mt])
        if (opts["use_cautious"] and non_mt)
        else ({}, 0)
    )
    for item in non_mt:
        step_one_fn(item[0], item[1], item[2], opts, precomputed_active=reduced.get(id(item[0]), 0))
    st_mt = {"hits": 0, "misses": 0}
    nb_mstep = dispatch_zero3_mt_candidates(
        mt_cands, lr=opts["lr"], b1=opts["b1"], b2=opts["b2"], eps=opts["eps"],
        mt_cache=bridge._mt_cache, stats=st_mt,
    )
    bridge.cautious_all_reduces_last_step = ar_calls
    bridge.mt_buckets_launched += nb_mstep[0]
    bridge.mt_cache_hits += st_mt["hits"]
    bridge.mt_cache_misses += st_mt["misses"]
    bridge.step_count = max(bridge.step_count, nb_mstep[1])
    bridge.last_reduce_scatter_grad_dtype = (
        "bf16" if any(t[2].dtype == torch.bfloat16 for t in pairs) else ("fp32" if pairs else "none")
    )
    return bridge.step_count


__all__ = [
    "BLOCK_SIZE", "MAX_MT_SCALED_BUCKET_BYTES", "build_param_sr_tail", "check_allow_bf16_bool",
    "collect_zero3_step_split", "count_stale_mt_grad_refs", "derive_sr_seed_from_hash",
    "dispatch_zero3_mt_candidates", "execute_zero3_active_subgroup", "format_zero3_telemetry",
    "group_zero3_mt_buckets", "inv_grad_scale_fp32", "new_step_sr_hash",
    "release_mt_bucket_grad_refs", "scale_grad_fp32", "scale_grad_inv_fp32",
    "try_collect_zero3_mt_cand", "validate_grad_dtype", "vectorized_cautious_all_reduce",
]
