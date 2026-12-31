# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Block-128 lossless elastic `N -> N-k` DCP planners and deterministic L2 clip reduction."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..core.primitives import unwrap_local
from ..core.state_subclass import ZipSRState4Bit, allow_unaligned_dim0_reshard
from ..quant import ADAMW4BIT_BLOCK_SIZE


def block128_row_step(shape: tuple[int, ...] | torch.Size, block_size: int = ADAMW4BIT_BLOCK_SIZE) -> int:
    """Smallest `dim=0` row increment preserving exact `block_size` quantization alignment."""
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be positive, got {bs}")
    row_stride = math.prod(int(d) for d in shape[1:]) if len(shape) > 1 else 1
    return bs // math.gcd(bs, max(1, row_stride))


def compute_block128_dim0_chunks(
    shape: tuple[int, ...] | torch.Size,
    world_size: int,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> list[tuple[int, int]]:
    """Partition `dim=0` into `world_size` contiguous block-aligned `(start_row, end_row)` slices."""
    ws = int(world_size)
    if ws <= 0:
        raise ValueError(f"world_size must be >= 1, got {ws}")
    dim0 = int(shape[0])
    step_rows = block128_row_step(shape, block_size=block_size)
    if dim0 % step_rows != 0:
        raise ValueError(
            f"shape={tuple(shape)} dim=0 ({dim0}) is not divisible by block-aligned step_rows={step_rows}"
        )
    base, rem = divmod(dim0 // step_rows, ws)
    chunks: list[tuple[int, int]] = []
    cur = 0
    for r in range(ws):
        span = (base + (1 if r < rem else 0)) * step_rows
        chunks.append((cur, cur + span))
        cur += span
    return chunks


def compute_philox_block_counters(
    global_elem_offset: int,
    numel: int,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> list[int]:
    """Return topology-invariant Philox block counters `global_offset // block_size`."""
    off, ne, bs = int(global_elem_offset), int(numel), int(block_size)
    if off < 0 or ne < 0 or bs <= 0:
        raise ValueError(f"Invalid Philox counter args: offset={off}, numel={ne}, block_size={bs}")
    if off % bs != 0 or ne % bs != 0:
        raise ValueError(
            f"Philox block counter requires offset ({off}) and numel ({ne}) divisible by block_size={bs}"
        )
    return [(off // bs) + i for i in range(ne // bs)]


def _slice_packed_shard(
    ref: ZipSRState4Bit,
    full_codes: torch.Tensor,
    full_scale: torch.Tensor,
    row_range: tuple[int, int],
    block_size: int,
) -> ZipSRState4Bit:
    st_r, en_r = row_range
    row_stride = math.prod(int(d) for d in ref._shape[1:]) if len(ref._shape) > 1 else 1
    c0, c1 = (st_r * row_stride) // 2, (en_r * row_stride) // 2
    s0, s1 = (st_r * row_stride) // block_size, (en_r * row_stride) // block_size
    sh_shape = (en_r - st_r,) + tuple(int(d) for d in ref._shape[1:])
    return ZipSRState4Bit(
        full_codes[c0:c1].contiguous(),
        full_scale[s0:s1].contiguous(),
        kind=ref.kind,
        shape=sh_shape,
        block_size=block_size,
        dtype=ref.dtype,
    )


def reshard_state4bit_dim0(
    src_shards: list[ZipSRState4Bit],
    dst_world_size: int,
    *,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> list[ZipSRState4Bit]:
    """Losslessly reshard packed 4-bit `dim=0` shards (`N -> N-k`) without splitting blocks."""
    if not src_shards:
        raise ValueError("src_shards must be non-empty.")
    ref = src_shards[0]
    row_stride = math.prod(int(d) for d in ref._shape[1:]) if len(ref._shape) > 1 else 1
    for sh in src_shards:
        if not isinstance(sh, ZipSRState4Bit):
            raise TypeError(f"Expected ZipSRState4Bit shard, got {type(sh).__name__}")
        if (sh._shape[0] * row_stride) % block_size != 0:
            raise ValueError(f"Source shard shape={tuple(sh._shape)} violates block_size={block_size} alignment")
    full_codes = torch.cat([s.codes for s in src_shards], dim=0)
    full_scale = torch.cat([s.scale for s in src_shards], dim=0)
    full_shape = (sum(int(s._shape[0]) for s in src_shards),) + tuple(int(d) for d in ref._shape[1:])
    chunks = compute_block128_dim0_chunks(full_shape, dst_world_size, block_size=block_size)
    return [_slice_packed_shard(ref, full_codes, full_scale, rr, block_size) for rr in chunks]


def validate_chunk_alignment(
    shape: tuple[int, ...],
    offsets: tuple[int, ...],
    sizes: tuple[int, ...],
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> None:
    """Reject any DCP chunk slicing `dim=0` across a `block_size` boundary."""
    if not shape or not offsets or not sizes:
        return
    step_rows = block128_row_step(shape, block_size=block_size)
    st, sz = int(offsets[0]), int(sizes[0])
    if st % step_rows != 0 or sz % step_rows != 0:
        raise ValueError(
            f"DCP chunk [{st}:{st + sz}] for shape={tuple(shape)} splits block_size={block_size} "
            f"(required row step={step_rows})"
        )


def make_block128_dcp_planners(block_size: int = ADAMW4BIT_BLOCK_SIZE) -> tuple[type[Any], type[Any]]:
    """Lazily construct `Block128SavePlanner` / `Block128LoadPlanner` subclassing PyTorch DCP."""
    from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, DefaultSavePlanner

    class Block128SavePlanner(DefaultSavePlanner):
        def create_local_plan(self) -> Any:
            plan = super().create_local_plan()
            for item in getattr(plan, "items", ()):
                td = getattr(item, "tensor_data", None)
                if isinstance(td, ZipSRState4Bit):
                    validate_chunk_alignment(
                        tuple(td._shape), tuple(item.storage_data.offset), tuple(item.storage_data.size), block_size
                    )
            return plan

    class Block128LoadPlanner(DefaultLoadPlanner):
        def __init__(self, *args: Any, allow_unaligned_reshard: bool = False, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.allow_unaligned_reshard = bool(allow_unaligned_reshard)

        def resolve_data(self, read_item: Any) -> Any:
            with allow_unaligned_dim0_reshard(self.allow_unaligned_reshard):
                return super().resolve_data(read_item)  # type: ignore[misc]

    return Block128SavePlanner, Block128LoadPlanner


@dataclass(frozen=True)
class ElasticBundleMeta:
    """Lossless elastic `N -> N-k` bundle metadata (`expert_steps`, EMA, Philox offsets)."""

    world_size: int
    block_size: int
    philox_block_offsets: dict[str, int]
    has_ema: bool


def pack_elastic_dcp_bundle(
    *,
    state4bit: Mapping[str, ZipSRState4Bit],
    expert_steps: torch.Tensor | None,
    ema_shadow: Mapping[str, torch.Tensor] | None,
    global_elem_offsets: Mapping[str, int],
    world_size: int,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
) -> dict[str, Any]:
    """Serialize packed 4-bit state shards, `expert_steps[E]`, `HostPolyakEMA`, and Philox offsets."""
    philox_offs: dict[str, int] = {}
    packed_states: dict[str, dict[str, Any]] = {}
    for name, st in sorted(state4bit.items()):
        off = int(global_elem_offsets[name])
        if off % block_size != 0:
            raise ValueError(f"global_elem_offset for {name!r} ({off}) not divisible by {block_size}")
        philox_offs[name] = off // block_size
        packed_states[name] = {
            "codes": st.codes.detach().cpu().contiguous(),
            "scale": st.scale.detach().cpu().contiguous(),
            "kind": st.kind,
            "shape": tuple(int(d) for d in st._shape),
            "block_size": int(st.block_size),
            "dtype": str(st.dtype),
        }
    return {
        "meta": {
            "world_size": int(world_size),
            "block_size": int(block_size),
            "philox_block_offsets": philox_offs,
            "has_ema": ema_shadow is not None,
        },
        "state4bit": packed_states,
        "expert_steps": expert_steps.detach().cpu().contiguous().clone() if expert_steps is not None else None,
        "ema_shadow": {k: v.detach().cpu().contiguous().clone() for k, v in sorted((ema_shadow or {}).items())},
    }


def _parse_torch_dtype(name: str) -> torch.dtype:
    dt = getattr(torch, name.replace("torch.", ""), None)
    if not isinstance(dt, torch.dtype):
        raise ValueError(f"Unsupported serialized dtype: {name!r}")
    return dt


def _load_sorted_shards(src_bundles: list[dict[str, Any]], nm: str) -> list[tuple[int, ZipSRState4Bit]]:
    bs = int(src_bundles[0]["meta"]["block_size"])
    pairs: list[tuple[int, ZipSRState4Bit]] = []
    for b in src_bundles:
        raw = b["state4bit"][nm]
        st = ZipSRState4Bit(
            raw["codes"], raw["scale"], kind=raw["kind"], shape=raw["shape"],
            block_size=raw["block_size"], dtype=_parse_torch_dtype(raw["dtype"]),
        )
        pairs.append((int(b["meta"]["philox_block_offsets"][nm]), st))
    pairs.sort(key=lambda item: item[0])
    if pairs[0][0] != 0:
        raise ValueError(f"Shard {nm!r} must start at global block offset 0, got {pairs[0][0]}.")
    for idx in range(len(pairs) - 1):
        end_elem = pairs[idx][0] * bs + math.prod(pairs[idx][1]._shape)
        next_elem = pairs[idx + 1][0] * bs
        if end_elem != next_elem:
            raise ValueError(
                f"Shard {nm!r} gap/overlap between index {idx} and {idx + 1}: "
                f"expected next elem offset {end_elem}, got {next_elem}."
            )
    return pairs


def _reshard_named_entry(
    src_bundles: list[dict[str, Any]],
    nm: str,
    dst_world_size: int,
    bs: int,
) -> tuple[list[tuple[int, ZipSRState4Bit]], list[int]]:
    pairs = _load_sorted_shards(src_bundles, nm)
    new_shards = reshard_state4bit_dim0([p[1] for p in pairs], dst_world_size, block_size=bs)
    cur_off = pairs[0][0] * bs
    out_pairs: list[tuple[int, ZipSRState4Bit]] = []
    counters: list[int] = []
    for sh in new_shards:
        ne = math.prod(sh._shape)
        out_pairs.append((cur_off, sh))
        counters.extend(compute_philox_block_counters(cur_off, ne, block_size=bs))
        cur_off += ne
    return out_pairs, counters


def _validate_ema_parts(
    src_bundles: list[dict[str, Any]],
    order: list[int],
    parts: list[torch.Tensor],
    k: str,
    is_sharded_state: bool,
) -> int:
    if not is_sharded_state:
        if any(pt.ndim == 0 or pt.shape[1:] != parts[0].shape[1:] or pt.dtype != parts[0].dtype for pt in parts):
            raise ValueError(f"ema_shadow[{k!r}] inconsistent shard shapes across source bundles.")
        return sum(int(pt.shape[0]) for pt in parts)
    exp_rows = 0
    for i, pt in zip(order, parts, strict=True):
        st_sh = tuple(int(d) for d in src_bundles[i]["state4bit"][k]["shape"])
        if tuple(int(d) for d in pt.shape) != st_sh:
            raise ValueError(f"ema_shadow[{k!r}] shard shape {tuple(pt.shape)} != state4bit shape {st_sh}.")
        exp_rows += st_sh[0]
    return exp_rows


def _reshard_ema_key(src_bundles: list[dict[str, Any]], k: str, ws: int, bs: int, is_sharded: bool) -> list[torch.Tensor]:
    if not all(k in (b.get("ema_shadow") or {}) for b in src_bundles):
        raise ValueError(f"ema_shadow key {k!r} missing from one or more source DCP bundles.")
    first = src_bundles[0]["ema_shadow"][k]
    if not is_sharded and all(
        b["ema_shadow"][k].shape == first.shape and b["ema_shadow"][k].dtype == first.dtype and torch.equal(b["ema_shadow"][k], first)
        for b in src_bundles[1:]
    ):
        return [first for _ in range(ws)]
    order = sorted(range(len(src_bundles)), key=lambda i: int(src_bundles[i]["meta"]["philox_block_offsets"][k])) if is_sharded else list(range(len(src_bundles)))
    parts = [src_bundles[i]["ema_shadow"][k].detach().cpu().contiguous() for i in order]
    exp_rows = _validate_ema_parts(src_bundles, order, parts, k, is_sharded)
    full_ema = torch.cat(parts, dim=0)
    if int(full_ema.shape[0]) != exp_rows:
        raise ValueError(f"ema_shadow[{k!r}] total rows {full_ema.shape[0]} != expected {exp_rows}.")
    return [full_ema[a:b].contiguous() for a, b in compute_block128_dim0_chunks(full_ema.shape, ws, block_size=bs)]


def _reshard_ema_per_rank(src_bundles: list[dict[str, Any]], ws: int, bs: int) -> Sequence[dict[str, torch.Tensor] | None]:
    src0 = src_bundles[0]
    if not bool(src0["meta"]["has_ema"]):
        return [None] * ws
    st_keys = set(src0["state4bit"].keys())
    ema_keys = sorted((src0.get("ema_shadow") or {}).keys())
    if any(sorted((b.get("ema_shadow") or {}).keys()) != ema_keys for b in src_bundles[1:]):
        raise ValueError("DCP bundle ema_shadow keys mismatch across ranks.")
    out: list[dict[str, torch.Tensor]] = [{} for _ in range(ws)]
    for k in ema_keys:
        for r, sl in enumerate(_reshard_ema_key(src_bundles, k, ws, bs, k in st_keys)):
            out[r][k] = sl
    return out


def _build_rank_bundles(
    rank_st: list[dict[str, ZipSRState4Bit]],
    rank_off: list[dict[str, int]],
    src_bundles: list[dict[str, Any]],
    ws: int,
) -> list[dict[str, Any]]:
    src0 = src_bundles[0]
    bs = int(src0["meta"]["block_size"])
    exp_steps = src0.get("expert_steps")
    ema_list = _reshard_ema_per_rank(src_bundles, ws, bs)
    return [
        pack_elastic_dcp_bundle(
            state4bit=rank_st[r], expert_steps=exp_steps, ema_shadow=ema_list[r],
            global_elem_offsets=rank_off[r], world_size=ws, block_size=bs,
        )
        for r in range(ws)
    ]


def _validate_elastic_dcp_bundles(src_bundles: list[dict[str, Any]]) -> tuple[int, list[str]]:
    if not src_bundles:
        raise ValueError("src_bundles must be non-empty.")
    meta0 = src_bundles[0]["meta"]
    expected_ws, expected_bs = int(meta0["world_size"]), int(meta0["block_size"])
    expected_keys = sorted(src_bundles[0]["state4bit"].keys())
    if len(src_bundles) != expected_ws:
        raise ValueError(f"Incomplete/duplicate DCP bundles: got {len(src_bundles)}, expected world_size={expected_ws}.")
    for idx, b in enumerate(src_bundles):
        bm = b["meta"]
        if int(bm["world_size"]) != expected_ws or int(bm["block_size"]) != expected_bs:
            raise ValueError(f"DCP bundle {idx} metadata mismatch (world_size/block_size).")
        if sorted(b["state4bit"].keys()) != expected_keys:
            raise ValueError(f"DCP bundle {idx} state4bit keys mismatch.")
    return expected_bs, expected_keys


def reshard_elastic_dcp_bundles(
    src_bundles: list[dict[str, Any]],
    dst_world_size: int,
) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    """Reshard `N` rank bundles onto `dst_world_size` (`N -> N-k`) with zero block splits."""
    ws = int(dst_world_size)
    rank_st: list[dict[str, ZipSRState4Bit]] = [{} for _ in range(ws)]
    rank_off: list[dict[str, int]] = [{} for _ in range(ws)]
    philox_map: dict[str, list[int]] = {}
    for nm in _validate_elastic_dcp_bundles(src_bundles)[1]:
        entries, philox_map[nm] = _reshard_named_entry(src_bundles, nm, ws, int(src_bundles[0]["meta"]["block_size"]))
        for r, (off, sh) in enumerate(entries):
            rank_st[r][nm], rank_off[r][nm] = sh, off
    return _build_rank_bundles(rank_st, rank_off, src_bundles, ws), philox_map


def _resolve_tile_elems(
    shape: tuple[int, ...] | torch.Size,
    chunk_elems: int | None,
    block_size: int,
) -> int:
    if chunk_elems is not None:
        return int(chunk_elems)
    row_stride = math.prod(int(d) for d in shape[1:]) if len(shape) > 1 else 1
    return block128_row_step(shape, block_size=block_size) * max(1, row_stride)


def _collect_tensor_l2_tiles(g_loc: torch.Tensor, tile_elems: int, g_off: int) -> tuple[int, torch.Tensor]:
    """Compute per-tile FP64 squared sums on-device with zero per-tile `.item()` calls."""
    flat_sq = g_loc.detach().reshape(-1).to(dtype=torch.float64).square()
    n_el, t0 = int(flat_sq.numel()), g_off // tile_elems
    n_t = ((g_off + n_el - 1) // tile_elems) - t0 + 1
    if g_off % tile_elems == 0 and n_el % tile_elems == 0:
        return t0, flat_sq.view(n_t, tile_elems).sum(dim=1)
    out = torch.zeros(n_t, dtype=torch.float64, device=g_loc.device)
    head_take = min(tile_elems - (g_off % tile_elems), n_el) if (g_off % tile_elems) else 0
    if head_take:
        out[0] = flat_sq[:head_take].sum()
    n_mid = (n_el - head_take) // tile_elems
    if n_mid > 0:
        out[int(head_take > 0) : int(head_take > 0) + n_mid] = flat_sq[head_take : head_take + n_mid * tile_elems].view(n_mid, tile_elems).sum(dim=1)
    if head_take + n_mid * tile_elems < n_el:
        out[-1] = flat_sq[head_take + n_mid * tile_elems :].sum()
    return t0, out


def _resolve_l2_group(group: Any | None) -> Any | None:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return None
    return dist.group.WORLD if group is None else group


def _merge_tile_entry(prev: tuple[int, torch.Tensor], cur: tuple[int, torch.Tensor]) -> tuple[int, torch.Tensor]:
    lo = min(prev[0], cur[0])
    hi = max(prev[0] + int(prev[1].numel()), cur[0] + int(cur[1].numel()))
    merged = torch.zeros(hi - lo, dtype=torch.float64, device=cur[1].device)
    merged[prev[0] - lo : prev[0] - lo + prev[1].numel()].add_(prev[1].to(device=cur[1].device))
    merged[cur[0] - lo : cur[0] - lo + cur[1].numel()].add_(cur[1])
    return lo, merged


def _collect_local_tile_map(
    items: list[tuple[str, torch.Tensor]],
    chunk_elems: int | None,
    block_size: int,
    global_elem_offsets: Mapping[str, int] | None,
) -> dict[str, tuple[int, torch.Tensor]]:
    tile_map: dict[str, tuple[int, torch.Tensor]] = {}
    for raw_name, grad in items:
        g_loc = unwrap_local(grad)
        if g_loc is None or g_loc.numel() == 0:
            continue
        nm = str(raw_name)
        g_off = int(global_elem_offsets.get(nm, 0)) if global_elem_offsets is not None else 0
        entry = _collect_tensor_l2_tiles(g_loc, _resolve_tile_elems(g_loc.shape, chunk_elems, block_size), g_off)
        tile_map[nm] = _merge_tile_entry(tile_map[nm], entry) if nm in tile_map else entry
    return tile_map


def _sum_tile_vec_ordered(vec: torch.Tensor) -> float:
    acc = 0.0
    for val in vec.detach().cpu().tolist():
        acc += val
    return math.sqrt(acc)


def _reduce_l2_norm_collective(tile_map: dict[str, tuple[int, torch.Tensor]], group: Any | None) -> float:
    import torch.distributed as dist

    eff_group, names = _resolve_l2_group(group), sorted(tile_map)
    if not names:
        return 0.0
    if eff_group is None or dist.get_world_size(group=eff_group) <= 1:
        return _sum_tile_vec_ordered(torch.cat([tile_map[nm][1].cpu() for nm in names], dim=0))
    cdev = tile_map[names[0]][1].device
    max_t = torch.tensor([tile_map[nm][0] + int(tile_map[nm][1].numel()) for nm in names], dtype=torch.int64, device=cdev)
    dist.all_reduce(max_t, op=dist.ReduceOp.MAX, group=eff_group)
    counts = [int(c) for c in max_t.cpu().tolist()]
    global_tiles, off = torch.zeros(sum(counts), dtype=torch.float64, device=cdev), 0
    for nm, cnt in zip(names, counts, strict=True):
        global_tiles[off + tile_map[nm][0] : off + tile_map[nm][0] + int(tile_map[nm][1].numel())].add_(tile_map[nm][1].to(device=cdev))
        off += cnt
    dist.all_reduce(global_tiles, op=dist.ReduceOp.SUM, group=eff_group)
    return _sum_tile_vec_ordered(global_tiles)


def _apply_clip_inplace(items: list[tuple[str, torch.Tensor]], clip_coef: torch.Tensor) -> None:
    for _nm, grad in items:
        g_loc = unwrap_local(grad)
        if g_loc is not None and g_loc.numel() > 0:
            g_loc.mul_(clip_coef.to(device=g_loc.device, dtype=g_loc.dtype))


def ordered_l2_clip_grad_norm(
    named_grads: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    max_norm: float,
    *,
    chunk_elems: int | None = None,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    global_elem_offsets: Mapping[str, int] | None = None,
    group: Any | None = None,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Topology-invariant L2 clipping via canonical row-tile FP64 sums (`arXiv:2612.01222v2`).

    When ``chunk_elems`` is ``None`` (default), partitions each tensor into
    block-aligned logical row tiles ``step_rows = block_size // gcd(block_size, row_stride)``
    and sums tensor-reduced FP64 tile sums in canonical tile order ``0 .. N_tiles - 1``.
    """
    if chunk_elems is not None and int(chunk_elems) <= 0:
        raise ValueError(f"chunk_elems must be > 0, got {chunk_elems}")
    items = list(named_grads.items()) if isinstance(named_grads, Mapping) else list(named_grads)
    eff_chunk = None if chunk_elems is None else int(chunk_elems)
    tile_map = _collect_local_tile_map(items, eff_chunk, int(block_size), global_elem_offsets)
    total_norm = torch.tensor(_reduce_l2_norm_collective(tile_map, group), dtype=torch.float32)
    if error_if_nonfinite and not bool(torch.isfinite(total_norm).item()):
        raise RuntimeError("ordered_l2_clip_grad_norm encountered non-finite total norm.")
    _apply_clip_inplace(items, torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0))
    return total_norm


__all__ = [
    "ElasticBundleMeta",
    "block128_row_step",
    "compute_block128_dim0_chunks",
    "compute_philox_block_counters",
    "make_block128_dcp_planners",
    "ordered_l2_clip_grad_norm",
    "pack_elastic_dcp_bundle",
    "reshard_elastic_dcp_bundles",
    "reshard_state4bit_dim0",
    "validate_chunk_alignment",
]
