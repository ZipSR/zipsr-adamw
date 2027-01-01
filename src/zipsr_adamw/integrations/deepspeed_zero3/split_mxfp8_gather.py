# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork ZeRO-3 Split-MXFP8 half-bandwidth AllGather (`EXP-2` Phase A, `<= 340 L`)."""
from __future__ import annotations
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
from typing import Any
import torch
import torch.distributed as dist
from ...sync.safetensors_stream import (
    atomic_stream_write, guard_safetensors_path, resolve_st_dtype,
    stream_tensor_to_file, tensor_nbytes,
)
from ..split_mxfp8 import (
    MXFP8_E8M0_NAN, MXFP8_S4_SCALE_DEFAULT, MXFP8_S4_SCALE_LEGACY, MXFP8_TILE_DIM, SplitMXFP8Tensor,
    _validate_no_e4m3_nan, _validate_no_e8m0_nan, dequantize_split_mxfp8, quantize_split_mxfp8,
)
from .version_guards import probe_split_mxfp8_phase_a_hooks

SMX_CKPT_SCHEMA: str = "zipsr_zero3_split_mxfp8_v1"
MAX_BF16_FLOOR_PARAM_FRACTION: float = 0.10
MAX_BF16_FLOOR_DELTA_BPP: float = 0.05
DEFAULT_CREST_PROBE_STEPS: int = 50
_SENSITIVE_SEGS: tuple[str, ...] = ("embed", "lm_head", "wte", "o_proj", "down_proj", "norm", "bias", "router")
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
_TIER1_TOKEN_RE = re.compile(
    r"(?:^|[._])(?:(?:rms|layer|group|batch|qk|q|k)_?norm|norm|ln_[0-9]+|ln_f|bias|router|shared_expert_gate|gate(?!_proj)|embed|lm_head|wte)(?:$|[._])"
)
_ENDPOINT_PROJ_RE = re.compile(r"(?:^|[._])(?:o_proj|down_proj)(?:$|[._])")


@dataclass(frozen=True)
class ThreeTierFloorSelection:
    """Three-tier `<= 10%` (`<= +0.05 B/p`) BF16 floor selection persisted in `zipsr_meta`."""

    tier1_names: tuple[str, ...]
    tier2_names: tuple[str, ...]
    tier3_names: tuple[str, ...]
    bf16_floor_names: frozenset[str]
    smx_eligible_names: frozenset[str]
    bf16_floor_params: int
    total_params: int
    bf16_floor_fraction: float
    delta_persist_bpp: float

    def to_zipsr_meta(self) -> dict[str, Any]:
        return {
            "policy": "tiered_a2",
            "tier1_names": list(self.tier1_names),
            "tier2_names": list(self.tier2_names),
            "tier3_names": list(self.tier3_names),
            "bf16_floor_params": int(self.bf16_floor_params),
            "total_params": int(self.total_params),
            "bf16_floor_fraction": float(self.bf16_floor_fraction),
            "delta_persist_bpp": float(self.delta_persist_bpp),
        }


def is_tier1_bf16_floor_param(name: str, full_shape: tuple[int, ...]) -> bool:
    """Tier 1 (`< 0.2%`): norm, qk_norm, bias, router, gate, shared_expert_gate, embed/lm_head."""
    return len(full_shape) < 2 or _TIER1_TOKEN_RE.search(name.lower()) is not None


def is_tier2_endpoint_proj(name: str, num_layers: int | None) -> bool:
    """Tier 2: layer `0` and layer `L-1` `o_proj`/`down_proj` only (no global middle exclusion)."""
    low = name.lower()
    if _ENDPOINT_PROJ_RE.search(low) is None:
        return False
    match = _LAYER_IDX_RE.search(low)
    if match is None:
        return False
    idx = int(match.group(1))
    return idx == 0 or (num_layers is not None and idx == int(num_layers) - 1)


def compute_block32_crest_factor(x: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Device-side zero-sync mean 32-element block Crest Factor `max(|x|) / (rms(x) + eps)`."""
    flat = x.detach().to(dtype=torch.float32).reshape(-1)
    rem = flat.numel() % MXFP8_TILE_DIM
    if rem != 0:
        flat = torch.nn.functional.pad(flat, (0, MXFP8_TILE_DIM - rem))
    blocks = flat.view(-1, MXFP8_TILE_DIM)
    amax = blocks.abs().amax(dim=-1)
    rms = torch.sqrt(blocks.square().mean(dim=-1))
    return (amax / (rms + float(eps))).mean()


def _partition_floor_tiers(
    named_shapes: Sequence[tuple[str, tuple[int, ...]]],
    num_layers: int | None,
    budget_p: int,
) -> tuple[list[str], list[str], list[tuple[str, int]], int]:
    t1: list[str] = []
    t2: list[str] = []
    rest: list[tuple[str, int]] = []
    used = 0
    for name, sh in named_shapes:
        n_el = math.prod(int(d) for d in sh)
        if is_tier1_bf16_floor_param(name, sh):
            t1.append(name)
            used += n_el
        elif is_tier2_endpoint_proj(name, num_layers) and used + n_el <= budget_p:
            t2.append(name)
            used += n_el
        else:
            rest.append((name, n_el))
    return t1, t2, rest, used


def _pick_tier3_names(
    rest: list[tuple[str, int]],
    crest_scores: Mapping[str, float] | None,
    used: int,
    budget_p: int,
) -> tuple[list[str], int]:
    score_map = crest_scores or {}
    cands = [(float(score_map.get(name, 0.0)), name, n_el) for name, n_el in rest]
    picked: list[str] = []
    for sc, name, n_el in sorted(cands, key=lambda it: (-it[0], it[1])):
        if sc > 0.0 and used + n_el <= budget_p:
            picked.append(name)
            used += n_el
    return picked, used


def _build_floor_selection(
    named_shapes: Sequence[tuple[str, tuple[int, ...]]],
    tiers: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    used: int,
    total_p: int,
) -> ThreeTierFloorSelection:
    floor_set = frozenset(tiers[0] + tiers[1] + tiers[2])
    frac = (float(used) / float(total_p)) if total_p > 0 else 0.0
    return ThreeTierFloorSelection(
        tiers[0], tiers[1], tiers[2], floor_set,
        frozenset(name for name, _ in named_shapes if name not in floor_set),
        int(used), int(total_p), frac, frac * 0.50,
    )


def _select_tiers_with_budget(
    named_shapes: Sequence[tuple[str, tuple[int, ...]]],
    num_layers: int | None,
    crest_scores: Mapping[str, float] | None,
    budget_p: int,
) -> tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], int]:
    t1, t2, rest, used = _partition_floor_tiers(named_shapes, num_layers, budget_p)
    t3, used = _pick_tier3_names(rest, crest_scores, used, budget_p)
    return (tuple(t1), tuple(t2), tuple(t3)), used


def select_three_tier_bf16_floor(
    named_shapes: Sequence[tuple[str, tuple[int, ...]]],
    *,
    num_layers: int | None = None,
    crest_scores: Mapping[str, float] | None = None,
    max_param_fraction: float = MAX_BF16_FLOOR_PARAM_FRACTION,
) -> ThreeTierFloorSelection:
    """Select Tier-1/2/3 BF16 floor strictly bounded by `<= 10%` params (`<= +0.05 B/p`)."""
    total_p = sum(math.prod(int(d) for d in sh) for _, sh in named_shapes)
    budget_p = int(math.floor(total_p * min(MAX_BF16_FLOOR_PARAM_FRACTION, max(0.0, float(max_param_fraction)))))
    tiers, used = _select_tiers_with_budget(named_shapes, num_layers, crest_scores, budget_p)
    return _build_floor_selection(named_shapes, tiers, used, total_p)


class CrestFactorFloorProbe:
    """50-step device-scalar Crest Factor probe (`< 16 KB`); releases accumulators on freeze."""

    def __init__(self, *, probe_steps: int = DEFAULT_CREST_PROBE_STEPS) -> None:
        self.probe_steps = max(1, int(probe_steps))
        self.steps_recorded: int = 0
        self.frozen: bool = False
        self._accum: dict[str, torch.Tensor] = {}
        self._counts: dict[str, int] = {}

    def observe(self, name: str, tensor: torch.Tensor) -> None:
        if self.frozen or tensor.numel() == 0:
            return
        cf = compute_block32_crest_factor(tensor)
        cur = self._accum.get(name)
        self._accum[name] = cf if cur is None else (cur + cf)
        self._counts[name] = self._counts.get(name, 0) + 1

    def step_complete(self) -> bool:
        if not self.frozen:
            self.steps_recorded += 1
        return self.steps_recorded >= self.probe_steps

    def finalize_and_freeze(
        self,
        named_shapes: Sequence[tuple[str, tuple[int, ...]]],
        *,
        num_layers: int | None = None,
        process_group: Any = None,
        max_param_fraction: float = MAX_BF16_FLOOR_PARAM_FRACTION,
    ) -> ThreeTierFloorSelection:
        scores: dict[str, float] = {}
        names = sorted(self._accum)
        if names:
            vec = torch.stack([self._accum[k] / float(max(1, self._counts[k])) for k in names])
            if dist.is_available() and dist.is_initialized() and dist.get_world_size(process_group) > 1:
                dist.all_reduce(vec, op=dist.ReduceOp.MAX, group=process_group)
            scores = {k: float(v) for k, v in zip(names, vec.detach().cpu().tolist(), strict=True)}
        self._accum.clear()
        self._counts.clear()
        self.frozen = True
        return select_three_tier_bf16_floor(
            named_shapes, num_layers=num_layers, crest_scores=scores,
            max_param_fraction=max_param_fraction,
        )
class _FallbackStatus:
    NOT_AVAILABLE, INFLIGHT, AVAILABLE = 0, 1, 2
class _FallbackMultiHandle:
    def __init__(self, handles: Sequence[Any]) -> None:
        self.handles = list(handles)
    def wait(self, handle_dependency: bool = True) -> None:
        for h in self.handles:
            h.wait(handle_dependency=handle_dependency)
@dataclass
class SplitMXFP8Shard:
    """Per-rank persistent isotropic `32x32` Split-MXFP8 shard stored strictly outside `param`."""
    e4m3_u8: torch.Tensor
    ue8m0_u8: torch.Tensor
    s4_packed_u8: torch.Tensor
    orig_shard_shape: tuple[int, int]
    full_shape: tuple[int, int]
    world_size: int
    rank: int
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT
    def wire_bytes(self) -> int:
        return int(self.e4m3_u8.numel() + self.ue8m0_u8.numel())
    def persistent_bytes(self) -> int:
        return int(self.e4m3_u8.numel() + self.ue8m0_u8.numel() + self.s4_packed_u8.numel())

def _is_sensitive_name(name: str, num_layers: int | None) -> bool:
    low = name.lower()
    if any(seg in low for seg in _SENSITIVE_SEGS):
        return True
    match = _LAYER_IDX_RE.search(low)
    if match is None:
        return False
    idx = int(match.group(1))
    return idx == 0 or (num_layers is not None and idx == int(num_layers) - 1)

def is_split_mxfp8_eligible(
    name: str, full_shape: tuple[int, ...], world_size: int,
    *, num_layers: int | None = None, partition_numel: int | None = None,
    sensitivity_policy: str = "legacy",
    bf16_floor_names: Collection[str] | None = None,
) -> bool:
    """Double-alignment admission: non-sensitive 2D, `R%(32*W)==0`, `C%32==0`, `part%128==0`."""
    w = int(world_size)
    if len(full_shape) != 2 or w <= 0:
        return False
    if bf16_floor_names is not None and name in bf16_floor_names:
        return False
    if sensitivity_policy == "tiered_a2":
        if is_tier1_bf16_floor_param(name, full_shape) or is_tier2_endpoint_proj(name, num_layers):
            return False
    elif sensitivity_policy == "legacy":
        if _is_sensitive_name(name, num_layers):
            return False
    else:
        raise ValueError(f"Unsupported sensitivity_policy={sensitivity_policy!r}; expected 'legacy' or 'tiered_a2'.")
    r, c = int(full_shape[0]), int(full_shape[1])
    if r <= 0 or c <= 0 or (r % (MXFP8_TILE_DIM * w)) != 0 or (c % MXFP8_TILE_DIM) != 0:
        return False
    part = (r * c) // w if partition_numel is None else int(partition_numel)
    return part > 0 and (part % 128) == 0

def dequantize_e4m3_ue8m0(
    e4m3_u8: torch.Tensor, ue8m0_u8: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Materialize wire payload `E4M3 * 2^(UE8M0-127)` without `s4`, rejecting NaN bytes."""
    _validate_no_e8m0_nan(ue8m0_u8)
    _validate_no_e4m3_nan(e4m3_u8)
    td, (rows, cols) = MXFP8_TILE_DIM, (int(e4m3_u8.shape[0]), int(e4m3_u8.shape[1]))
    eff = torch.ldexp(torch.ones_like(ue8m0_u8, dtype=torch.float32), ue8m0_u8.to(dtype=torch.int32) - 127)
    e4_f = e4m3_u8.view(torch.float8_e4m3fn).to(dtype=torch.float32)
    tiled = e4_f.view(rows // td, td, cols // td, td).permute(0, 2, 1, 3) * eff.unsqueeze(-1).unsqueeze(-1)
    return tiled.permute(0, 2, 1, 3).reshape(rows, cols).to(dtype=out_dtype)

def _write_param_from_parts(p: Any, e4_u8: torch.Tensor, ue_u8: torch.Tensor, status_enum: Any) -> None:
    if getattr(p, "ds_status", None) != status_enum.INFLIGHT:
        raise RuntimeError(f"SMX-AG: param ds_id={getattr(p, 'ds_id', None)} not INFLIGHT during wait().")
    p.data = dequantize_e4m3_ue8m0(e4_u8, ue_u8, out_dtype=p.dtype).reshape(tuple(p.ds_shape))
    p.ds_status = status_enum.AVAILABLE

class SplitMXFP8LocalHandle:
    """`W == 1` handle bypassing `_no_gather_coalesced` so `s4` never leaks into forward."""
    def __init__(self, smx_params: Sequence[Any], registry: SplitMXFP8AllGatherRegistry, status_enum: Any) -> None:
        self.smx_params, self.registry, self.status_enum = list(smx_params), registry, status_enum
        self.data_buffer: list[torch.Tensor] = []
        self.complete = False
    def wait(self, handle_dependency: bool = True) -> None:
        if self.complete:
            return
        for p in self.smx_params:
            sh = self.registry.shards[int(p.ds_id)]
            _write_param_from_parts(p, sh.e4m3_u8, sh.ue8m0_u8, self.status_enum)
        self.complete = True

class SplitMXFP8AllGatherHandle:
    """Idempotent `W > 1` handle unpacking single coalesced `uint8` `E4M3+UE8M0` buffer."""
    def __init__(
        self, smx_params: Sequence[Any], flat_u8: torch.Tensor, layouts: Sequence[tuple[int, int, int]],
        world_size: int, allgather_handle: Any, status_enum: Any,
    ) -> None:
        self.smx_params, self.layouts = list(smx_params), list(layouts)
        self.flat_u8: torch.Tensor | None = flat_u8
        self.world_size, self.allgather_handle, self.status_enum = int(world_size), allgather_handle, status_enum
        self.data_buffer: list[torch.Tensor] = []
        self.complete = False
    def wait(self, handle_dependency: bool = True) -> None:
        if self.complete:
            return
        if self.allgather_handle is not None:
            self.allgather_handle.wait()
        assert self.flat_u8 is not None
        ranks, cursor = self.flat_u8.view(self.world_size, -1), 0
        for p, (n_e4, n_ue, r_loc) in zip(self.smx_params, self.layouts, strict=True):
            cols = n_e4 // r_loc
            e4 = ranks[:, cursor : cursor + n_e4].reshape(self.world_size * r_loc, cols)
            ue = ranks[:, cursor + n_e4 : cursor + n_e4 + n_ue].reshape((self.world_size * r_loc) // 32, cols // 32)
            _write_param_from_parts(p, e4, ue, self.status_enum)
            cursor += n_e4 + n_ue
        if handle_dependency and self.flat_u8.is_cuda:
            self.flat_u8.record_stream(torch.cuda.current_stream(self.flat_u8.device))
        elif not handle_dependency:
            self.data_buffer.append(self.flat_u8)
        self.flat_u8, self.complete = None, True

def _check_conflicts(z3_opt: Any, params: Sequence[Any], ds_config: Mapping[str, Any] | None) -> None:
    zcfg = ds_config.get("zero_optimization", {}) if isinstance(ds_config, Mapping) else {}
    zcfg = zcfg if isinstance(zcfg, Mapping) else {}
    for flag in ("zero_quantized_weights", "zero_quantized_nontrainable_weights", "use_all_reduce_for_fetch_params", "allgather_sequential"):
        if bool(zcfg.get(flag, False)) or bool(getattr(z3_opt, flag, False)):
            raise RuntimeError(f"SMX-CONFLICT: incompatible option {flag}=True.")
    off_p = zcfg.get("offload_param", getattr(z3_opt, "offload_param", None))
    off_dev = str(off_p.get("device", "none") if isinstance(off_p, Mapping) else (off_p or "none")).strip().lower()
    if off_dev != "none":
        raise RuntimeError(f"SMX-CONFLICT: offload_param={off_dev!r} forbidden.")
    hpz = int(zcfg.get("zero_hpz_partition_size", getattr(z3_opt, "zero_hpz_partition_size", 1)) or 1)
    if hpz > 1:
        raise RuntimeError(f"SMX-CONFLICT: zero_hpz_partition_size={hpz} > 1 forbidden.")
    for p in params:
        if hasattr(p, "ds_quant_scale") or hasattr(p, "ds_secondary_tensor"):
            raise RuntimeError(f"SMX-CONFLICT: param ds_id={getattr(p, 'ds_id', None)} has quant/hpZ shadow attr.")

def _default_allgather(local_view: torch.Tensor, flat_u8: torch.Tensor, pg: Any) -> Any:
    if hasattr(dist, "all_gather_into_tensor"):
        return dist.all_gather_into_tensor(flat_u8, local_view, group=pg, async_op=True)
    return dist.all_gather(list(flat_u8.chunk(dist.get_world_size(pg))), local_view, group=pg, async_op=True)

def _fill_smx_flat_u8(parts: Sequence[SplitMXFP8Shard], layouts: Sequence[tuple[int, int, int]]) -> tuple[torch.Tensor, torch.Tensor, int]:
    chunk_b = sum(a + b for a, b, _ in layouts)
    flat_u8 = torch.empty(chunk_b * parts[0].world_size, dtype=torch.uint8, device=parts[0].e4m3_u8.device)
    loc, cur = flat_u8.view(parts[0].world_size, -1)[parts[0].rank], 0
    for s, (n_e4, n_ue, _) in zip(parts, layouts, strict=True):
        loc[cur : cur + n_e4].copy_(s.e4m3_u8.reshape(-1))
        loc[cur + n_e4 : cur + n_e4 + n_ue].copy_(s.ue8m0_u8.reshape(-1))
        cur += n_e4 + n_ue
    return loc, flat_u8, chunk_b

def _pack_smx_group(
    smx_params: Sequence[Any], registry: SplitMXFP8AllGatherRegistry, dist_fn: Any, status_enum: Any,
) -> Any:
    for p in smx_params:
        if getattr(p, "ds_status", None) != status_enum.NOT_AVAILABLE:
            raise RuntimeError(f"SMX-AG: param ds_id={p.ds_id} status must be NOT_AVAILABLE.")
        p.ds_status = status_enum.INFLIGHT
    parts = [registry.shards[int(p.ds_id)] for p in smx_params]
    if parts[0].world_size == 1:
        return SplitMXFP8LocalHandle(smx_params, registry, status_enum)
    layouts = [(int(s.e4m3_u8.numel()), int(s.ue8m0_u8.numel()), int(s.orig_shard_shape[0])) for s in parts]
    loc, flat_u8, chunk_b = _fill_smx_flat_u8(parts, layouts)
    registry.wire_bytes_sent += chunk_b
    registry.bf16_equiv_wire_bytes += sum(int(s.e4m3_u8.numel()) * 2 for s in parts)
    handle = dist_fn(loc, flat_u8, getattr(smx_params[0], "ds_process_group", None))
    return SplitMXFP8AllGatherHandle(smx_params, flat_u8, layouts, parts[0].world_size, handle, status_enum)

def _quantize_local_shard(
    p: Any, full_shape: tuple[int, int], world: int, rank: int, *, s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
) -> SplitMXFP8Shard:
    r_loc = full_shape[0] // world
    q = quantize_split_mxfp8(
        p.ds_tensor.reshape(r_loc, full_shape[1]),
        global_elem_offset=rank * r_loc * full_shape[1],
        s4_scale=s4_scale,
    )
    return SplitMXFP8Shard(
        q.e4m3_data.view(torch.uint8).contiguous(), q.shared_ue8m0.contiguous(),
        q.s4_residual.contiguous(), (r_loc, full_shape[1]), full_shape, world, rank, q.s4_scale,
    )

def _register_pairs(
    reg: SplitMXFP8AllGatherRegistry, pairs: Sequence[tuple[str, Any]],
    ws: int, rk: int, num_layers: int | None,
    *, sensitivity_policy: str = "legacy", bf16_floor_names: Collection[str] | None = None,
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
) -> None:
    for name, p in pairs:
        pid = int(p.ds_id)
        reg.param_refs[pid], reg.param_names[pid], reg.orig_fns[pid] = p, name, p.all_gather_coalesced
        fsh = tuple(int(d) for d in getattr(p, "ds_shape", p.shape))
        if is_split_mxfp8_eligible(
            name, fsh, ws, num_layers=num_layers, partition_numel=int(p.ds_tensor.numel()),
            sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
        ):
            reg.shards[pid] = _quantize_local_shard(p, (fsh[0], fsh[1]), ws, rk, s4_scale=s4_scale)

class SplitMXFP8AllGatherRegistry:
    """External state registry attaching one shared pure closure to all ZeRO-3 params."""
    def __init__(self) -> None:
        self.shards: dict[int, SplitMXFP8Shard] = {}
        self.orig_fns: dict[int, Callable[..., Any]] = {}
        self.param_refs: dict[int, Any] = {}
        self.param_names: dict[int, str] = {}
        self.bf16_floor_meta: dict[str, Any] | None = None
        self.wire_bytes_sent = self.bf16_equiv_wire_bytes = self.s4_bytes_on_wire = 0
        self.installed = False
    def uninstall(self) -> int:
        restored = 0
        for pid, orig in list(self.orig_fns.items()):
            if pid in self.param_refs:
                self.param_refs[pid].all_gather_coalesced = orig
                restored += 1
        self.orig_fns.clear()
        self.installed = False
        return restored
    def _make_closure(self, z3_opt: Any, ds_config: Any, ag_fn: Any, st_enum: Any, mh_cls: Any) -> Callable[..., Any]:
        def _zipsr_all_gather_coalesced(params: Sequence[Any], safe_mode: bool = False, quantize: bool = False) -> Any:
            try:
                _check_conflicts(z3_opt, params, ds_config)
            except Exception:
                self.uninstall()
                raise
            ordered = sorted(params, key=lambda p: int(p.ds_id))
            smx = [p for p in ordered if int(p.ds_id) in self.shards]
            plain = [p for p in ordered if int(p.ds_id) not in self.shards]
            if not smx:
                return self.orig_fns[int(plain[0].ds_id)](plain, safe_mode=safe_mode, quantize=quantize)
            h_smx = _pack_smx_group(smx, self, ag_fn, st_enum)
            return h_smx if not plain else mh_cls([h_smx, self.orig_fns[int(plain[0].ds_id)](plain, safe_mode=safe_mode, quantize=quantize)])
        return _zipsr_all_gather_coalesced
    def install(
        self, model: Any, z3_opt: Any, *, named_params: Iterable[tuple[str, Any]] | None = None,
        world_size: int | None = None, rank: int | None = None, dist_allgather_fn: Any = None,
        multi_handle_cls: Any = None, status_enum: Any = None, ag_handle_cls: Any = None,
        deepspeed_version: str | None = None, ds_config: Mapping[str, Any] | None = None,
        num_layers: int | None = None, sensitivity_policy: str = "legacy",
        bf16_floor_names: Collection[str] | None = None,
        bf16_floor_meta: Mapping[str, Any] | None = None, s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
    ) -> int:
        pairs = list(named_params) if named_params is not None else list(model.named_parameters())
        st_enum = _FallbackStatus if status_enum is None else status_enum
        mh_cls = _FallbackMultiHandle if multi_handle_cls is None else multi_handle_cls
        ag_fn = _default_allgather if dist_allgather_fn is None else dist_allgather_fn
        try:
            _check_conflicts(z3_opt, [p for _, p in pairs], ds_config)
            probe_split_mxfp8_phase_a_hooks(
                z3_opt, [p for _, p in pairs], deepspeed_version=deepspeed_version,
                ag_handle_cls=ag_handle_cls, multi_handle_cls=mh_cls, status_enum=st_enum,
            )
            ws = int(world_size if world_size is not None else getattr(z3_opt, "dp_world_size", 1))
            rk = int(rank if rank is not None else getattr(z3_opt, "dp_rank", 0))
            _register_pairs(
                self, pairs, ws, rk, num_layers,
                sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names, s4_scale=s4_scale,
            )
            self.bf16_floor_meta = dict(bf16_floor_meta) if bf16_floor_meta is not None else None
        except Exception:
            self.uninstall()
            raise
        closure = self._make_closure(z3_opt, ds_config, ag_fn, st_enum, mh_cls)
        for _, p in pairs:
            p.all_gather_coalesced = closure
        self.installed = True
        return len(self.shards)

def export_split_mxfp8_ckpt(registry: SplitMXFP8AllGatherRegistry) -> dict[str, Any]:
    """Serialize local shards under `zipsr_zero3_split_mxfp8_v1` for `0-bit` resharding."""
    items = {
        registry.param_names[pid]: {
            "e4m3_u8": s.e4m3_u8.clone(), "ue8m0_u8": s.ue8m0_u8.clone(),
            "s4_packed_u8": s.s4_packed_u8.clone(), "orig_shard_shape": s.orig_shard_shape,
            "full_shape": s.full_shape, "s4_scale": float(s.s4_scale),
        }
        for pid, s in registry.shards.items()
    }
    out: dict[str, Any] = {"schema": SMX_CKPT_SCHEMA, "shards": items}
    if registry.bf16_floor_meta is not None:
        out["zipsr_meta"] = dict(registry.bf16_floor_meta)
    return out

def _slice_one_param_ckpt(
    rank_ckpts: Sequence[Mapping[str, Any]], name: str, shape: tuple[int, int], old_w: int, new_w: int,
) -> list[dict[str, Any]]:
    r, c, r_new = shape[0], shape[1], shape[0] // new_w
    e4 = torch.cat([ck["shards"][name]["e4m3_u8"] for ck in rank_ckpts], dim=0)
    ue = torch.cat([ck["shards"][name]["ue8m0_u8"] for ck in rank_ckpts], dim=0)
    s4 = torch.cat([ck["shards"][name]["s4_packed_u8"].reshape(r // old_w, -1) for ck in rank_ckpts], dim=0)
    return [
        {
            "e4m3_u8": e4[nr * r_new : (nr + 1) * r_new].clone(),
            "ue8m0_u8": ue[(nr * r_new) // 32 : ((nr + 1) * r_new) // 32].clone(),
            "s4_packed_u8": s4[nr * r_new : (nr + 1) * r_new].reshape(-1).clone(),
            "orig_shard_shape": (r_new, c), "full_shape": (r, c),
            "s4_scale": float(rank_ckpts[0]["shards"][name].get("s4_scale", MXFP8_S4_SCALE_LEGACY)),
        }
        for nr in range(new_w)
    ]

def reshard_split_mxfp8_ckpt(
    rank_ckpts: Sequence[Mapping[str, Any]], *, full_shape: tuple[int, int], old_world: int, new_world: int,
) -> list[dict[str, dict[str, Any]]]:
    """Exact `32`-row tile slice reshard (`0-bit` lossless across `W=4 -> W=2 / W=1`)."""
    r, c = int(full_shape[0]), int(full_shape[1])
    if len(rank_ckpts) != old_world or r % (32 * old_world) != 0 or r % (32 * new_world) != 0:
        raise ValueError(f"Non-tile-aligned Split-MXFP8 reshard: shape={full_shape}, {old_world}->{new_world}.")
    out: list[dict[str, dict[str, Any]]] = [{} for _ in range(new_world)]
    for name in sorted(rank_ckpts[0]["shards"].keys()):
        for nr, row in enumerate(_slice_one_param_ckpt(rank_ckpts, name, (r, c), old_world, new_world)):
            out[nr][name] = row
    return out

def _shard_from_entry(entry: SplitMXFP8Shard | Mapping[str, Any]) -> SplitMXFP8Shard:
    if isinstance(entry, SplitMXFP8Shard):
        return entry
    return SplitMXFP8Shard(
        entry["e4m3_u8"], entry["ue8m0_u8"], entry["s4_packed_u8"],
        tuple(entry["orig_shard_shape"]), tuple(entry["full_shape"]), 1, 0,
        float(entry.get("s4_scale", MXFP8_S4_SCALE_LEGACY)),
    )

def _build_export_tensors(shards_by_name: Mapping[str, SplitMXFP8Shard | Mapping[str, Any]], mode: str) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for name, raw in sorted(shards_by_name.items()):
        s = _shard_from_entry(raw)
        if mode == "e4m3_ue8m0":
            tensors[f"{name}.e4m3"], tensors[f"{name}.ue8m0"] = s.e4m3_u8, s.ue8m0_u8
        else:
            smx = SplitMXFP8Tensor(s.e4m3_u8.view(torch.float8_e4m3fn), s.ue8m0_u8, s.s4_packed_u8, s.orig_shard_shape, s.orig_shard_shape, s4_scale=s.s4_scale)
            tensors[name] = dequantize_split_mxfp8(smx, dtype=torch.bfloat16)
    return tensors

def export_split_mxfp8_safetensors(
    shards_by_name: Mapping[str, SplitMXFP8Shard | Mapping[str, Any]], out_path: Path,
    *, mode: str = "e4m3_ue8m0", base_dir: Path | None = None,
) -> dict[str, Any]:
    """Zero-numpy `8 MiB` streaming dual-mode exporter guarded by CVE-2026-65920 checks."""
    if mode not in ("e4m3_ue8m0", "bf16_with_s4"):
        raise ValueError(f"Unsupported export mode={mode!r}; expected 'e4m3_ue8m0' or 'bf16_with_s4'.")
    safe_out, tensors, header, cur = guard_safetensors_path(Path(out_path), "output", base_dir=base_dir), _build_export_tensors(shards_by_name, mode), {}, 0
    for k in sorted(tensors):
        nb = tensor_nbytes(tensors[k])
        header[k] = {"dtype": resolve_st_dtype(k, tensors[k].dtype), "shape": [int(d) for d in tensors[k].shape], "data_offsets": [cur, cur + nb]}
        cur += nb
    hdr = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    def _emit(fh: Any) -> None:
        fh.write(struct.pack("<Q", len(hdr)) + hdr)
        for k in sorted(tensors):
            stream_tensor_to_file(fh, tensors[k])
    atomic_stream_write(safe_out, _emit, prefix=f".{safe_out.name}.tmp.")
    return {"out_path": str(safe_out), "mode": mode, "tensor_count": len(tensors), "zero_numpy": True}
__all__ = [
    "CrestFactorFloorProbe", "DEFAULT_CREST_PROBE_STEPS", "MAX_BF16_FLOOR_DELTA_BPP",
    "MAX_BF16_FLOOR_PARAM_FRACTION", "MXFP8_E8M0_NAN", "SMX_CKPT_SCHEMA",
    "SplitMXFP8AllGatherHandle", "SplitMXFP8AllGatherRegistry", "SplitMXFP8LocalHandle",
    "SplitMXFP8Shard", "ThreeTierFloorSelection", "compute_block32_crest_factor",
    "dequantize_e4m3_ue8m0", "export_split_mxfp8_ckpt", "export_split_mxfp8_safetensors",
    "is_split_mxfp8_eligible", "is_tier1_bf16_floor_param", "is_tier2_endpoint_proj",
    "reshard_split_mxfp8_ckpt", "select_three_tier_bf16_floor",
]
