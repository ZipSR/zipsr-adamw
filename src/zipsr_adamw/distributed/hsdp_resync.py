# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""HSDP BF16-SR periodic cross-replica bit-hash inspection and Rank-0 resync self-healing."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.distributed as dist

from ..core.primitives import is_xpu_available, unwrap_local
from ..core.state_subclass import ZipSRState4Bit


def compute_tensor_bit_hash_u64(tensor: torch.Tensor) -> int:
    """Return a deterministic unsigned 64-bit blake2b digest over exact raw tensor bytes."""
    loc = unwrap_local(tensor)
    h = hashlib.blake2b(digest_size=8, person=b"zipsr-hsdp-chk")
    if isinstance(loc, ZipSRState4Bit):
        h.update(b"4bit")
        h.update(loc.codes.detach().cpu().contiguous().numpy().tobytes())
        h.update(loc.scale.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return int.from_bytes(h.digest(), "little", signed=False)
    h.update(str(loc.dtype).encode("utf-8"))
    h.update(str(tuple(int(d) for d in loc.shape)).encode("utf-8"))
    h.update(loc.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return int.from_bytes(h.digest(), "little", signed=False)


def _u64_to_i64(val: int) -> int:
    v = int(val) & 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def _broadcast_param_inplace(p: torch.Tensor, *, src_rank: int, group: Any) -> None:
    grp_ranks = dist.get_process_group_ranks(group) if group is not None else None
    global_src = int(src_rank)
    if grp_ranks and global_src not in grp_ranks:
        if not (0 <= global_src < len(grp_ranks)):
            raise ValueError(f"src_rank={src_rank} out of bounds for group ranks {grp_ranks}")
        global_src = int(grp_ranks[global_src])
    loc = unwrap_local(p)
    if isinstance(loc, ZipSRState4Bit):
        dist.broadcast(loc.codes, src=global_src, group=group)
        dist.broadcast(loc.scale, src=global_src, group=group)
        return
    dist.broadcast(loc.data, src=global_src, group=group)


def _resolve_hash_gather_device(tensors: list[torch.Tensor], backend: str) -> torch.device:
    low = backend.lower()
    is_cuda_pg = any(tag in low for tag in ("nccl", "rccl"))
    is_xpu_pg = "xccl" in low or low == "ccl" or "oneccl" in low or low.startswith("ccl:")
    if is_cuda_pg or is_xpu_pg:
        accel_dev = next((unwrap_local(t).device for t in tensors if unwrap_local(t).device.type in ("cuda", "xpu")), None)
        if accel_dev is not None:
            return accel_dev
        if is_xpu_pg and is_xpu_available():
            return torch.device("xpu", torch.xpu.current_device())
        if is_cuda_pg and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _gather_hash_matrix(tensors: list[torch.Tensor], ws: int, group: Any) -> list[torch.Tensor]:
    if not tensors:
        return []
    try:
        backend = str(dist.get_backend(group)).lower()
    except Exception:
        backend = ""
    dev = _resolve_hash_gather_device(tensors, backend)
    local_h = torch.tensor([_u64_to_i64(compute_tensor_bit_hash_u64(t)) for t in tensors], dtype=torch.int64, device=dev)
    gathered = [torch.zeros_like(local_h) for _ in range(ws)]
    dist.all_gather(gathered, local_h, group=group)
    return [g.cpu() for g in gathered] if dev.type != "cpu" else gathered


def _find_drifted(
    named: list[tuple[str, torch.Tensor]], ws: int, group: Any
) -> list[tuple[str, torch.Tensor]]:
    if not named:
        return []
    gathered = _gather_hash_matrix([p for _n, p in named], ws, group)
    return [(nm, p) for i, (nm, p) in enumerate(named) if len({int(g[i].item()) for g in gathered}) > 1]


def _resync_and_verify(
    drifted: list[tuple[str, torch.Tensor]], ws: int, src_rank: int, group: Any
) -> bool:
    for _nm, p in drifted:
        _broadcast_param_inplace(p, src_rank=src_rank, group=group)
    post_g = _gather_hash_matrix([p for _n, p in drifted], ws, group)
    return all(len({int(g[i].item()) for g in post_g}) == 1 for i in range(len(drifted)))


@dataclass(frozen=True)
class HSDPResyncReport:
    """Outcome of a single periodic HSDP replica checksum inspection."""

    step: int
    checked: bool
    world_size: int
    drift_detected: bool
    drifted_params: tuple[str, ...]
    resynced: bool
    post_resync_hashes_match: bool


class HSDPReplicaHashGuard:
    """Periodic cross-replica bit-exact hash monitor with automatic Rank-0 resync (`SYS-7`)."""

    def __init__(self, *, check_every: int = 100, src_rank: int = 0) -> None:
        if int(check_every) < 1:
            raise ValueError(f"check_every must be >= 1, got {check_every}")
        if int(src_rank) < 0:
            raise ValueError(f"src_rank must be >= 0, got {src_rank}")
        self.check_every = int(check_every)
        self.src_rank = int(src_rank)
        self.total_checks = 0
        self.total_resyncs = 0

    def _collect_named(
        self, params_or_named: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]] | Iterable[torch.Tensor]
    ) -> list[tuple[str, torch.Tensor]]:
        if isinstance(params_or_named, Mapping):
            return [(str(k), v) for k, v in sorted(params_or_named.items())]
        items = list(params_or_named)
        if items and isinstance(items[0], tuple) and len(items[0]) == 2:
            return sorted(((str(k), v) for k, v in cast(list[tuple[str, torch.Tensor]], items)), key=lambda pair: pair[0])
        return [(f"param_{i}", p) for i, p in enumerate(cast(list[torch.Tensor], items))]

    @torch.no_grad()
    def check_and_resync(
        self,
        params_or_named: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]] | Iterable[torch.Tensor],
        replicate_group: Any | None = None,
        *,
        step: int = 0,
        monitor: Any | None = None,
        force: bool = False,
    ) -> HSDPResyncReport:
        """All-gather per-parameter 64-bit hashes across replicas; broadcast Rank-0 on drift."""
        st_i = int(step)
        if not force and (st_i % self.check_every != 0):
            return HSDPResyncReport(st_i, False, 1, False, (), False, True)
        if not (dist.is_available() and dist.is_initialized()):
            return HSDPResyncReport(st_i, True, 1, False, (), False, True)
        ws = int(dist.get_world_size(group=replicate_group))
        if ws <= 1:
            return HSDPResyncReport(st_i, True, ws, False, (), False, True)
        named = self._collect_named(params_or_named)
        self.total_checks += 1
        drifted = _find_drifted(named, ws, replicate_group)
        if not drifted:
            return HSDPResyncReport(st_i, True, ws, False, (), False, True)
        if monitor is not None and hasattr(monitor, "record_metrics"):
            monitor.record_metrics(step=st_i, hsdp_hash_drift_flag=1.0)
        self.total_resyncs += 1
        all_match = _resync_and_verify(drifted, ws, self.src_rank, replicate_group)
        return HSDPResyncReport(st_i, True, ws, True, tuple(nm for nm, _p in drifted), True, all_match)


__all__ = ["HSDPReplicaHashGuard", "HSDPResyncReport", "compute_tensor_bit_hash_u64"]
