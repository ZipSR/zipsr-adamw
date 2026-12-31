# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Integration tests for Block-128 DCP reshard, vectorized L2 clip, HSDP resync, and Mesh-DDP."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.distributed.dcp_block128 import (
    _collect_tensor_l2_tiles,
    compute_block128_dim0_chunks,
    ordered_l2_clip_grad_norm,
    pack_elastic_dcp_bundle,
    reshard_elastic_dcp_bundles,
)
from zipsr_adamw.distributed.hsdp_resync import _broadcast_param_inplace, compute_tensor_bit_hash_u64
from zipsr_adamw.distributed.mesh_ddp import LocalStepsZDR2Wrapper

SEED_BASE = 4201


def _gloo_default_world_l2_worker(rank: int, world_size: int, init_file: str, out_q: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        g_val = 2.0 if rank == 0 else 4.0
        g_loc = torch.full((4, 8), g_val, dtype=torch.float32)  # rank0=11.314, rank1=22.627, world=25.298
        orig_ago = dist.all_gather_object
        ago_calls: list[int] = []

        def _forbid_ago(*_a: Any, **_kw: Any) -> Any:
            ago_calls.append(1)
            raise AssertionError("all_gather_object must not be called by ordered_l2_clip_grad_norm")

        dist.all_gather_object = _forbid_ago  # type: ignore[assignment]
        try:
            n_none = ordered_l2_clip_grad_norm({"w": g_loc.clone()}, max_norm=100.0, group=None)
            n_world = ordered_l2_clip_grad_norm({"w": g_loc.clone()}, max_norm=100.0, group=dist.group.WORLD)
        finally:
            dist.all_gather_object = orig_ago  # type: ignore[assignment]
        out_q.put((rank, float(n_none.item()), float(n_world.item()), len(ago_calls)))
    finally:
        dist.destroy_process_group()


def test_ordered_l2_group_none_defaults_to_world_and_zero_all_gather_object(tmp_path: Path) -> None:
    # Single-process uninitialized fallback returns local norm.
    local_only = ordered_l2_clip_grad_norm({"w": torch.full((4, 8), 2.0)}, max_norm=100.0, group=None)
    assert math.isclose(float(local_only.item()), math.sqrt(32.0 * 4.0), rel_tol=1e-6)

    init_f = str(tmp_path / "gloo_world_l2")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_default_world_l2_worker, args=(2, init_f, q), nprocs=2, join=True)
    recs = {r[0]: r for r in [q.get() for _ in range(2)]}
    expected = math.sqrt(32.0 * (4.0 + 16.0))
    for r in (0, 1):
        assert math.isclose(recs[r][1], recs[r][2], rel_tol=1e-6)
        assert math.isclose(recs[r][1], expected, rel_tol=1e-5)
        assert recs[r][3] == 0


def test_vectorized_l2_tiles_zero_item_calls_and_ema_reshard_4_to_3() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    g = torch.randn((48, 96), generator=gen, dtype=torch.float32)
    orig_item = torch.Tensor.item
    item_calls: list[int] = []

    def _spy_item(self: torch.Tensor) -> Any:
        item_calls.append(1)
        return orig_item(self)

    torch.Tensor.item = _spy_item  # type: ignore[method-assign]
    try:
        t0, vec = _collect_tensor_l2_tiles(g, 384, 0)
        assert t0 == 0 and int(vec.numel()) == 12
        t0_p, vec_p = _collect_tensor_l2_tiles(g.reshape(-1)[100:900], 384, 100)
        assert t0_p == 0 and int(vec_p.numel()) == 3
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
    assert len(item_calls) == 0

    # DISTSYNC-13: 4->3 reshard splits sharded ema_shadow identically to state4bit (6 rows x 4 -> 8 rows x 3).
    full_w = torch.randn((24, 128), generator=gen, dtype=torch.float32)
    full_ema = torch.randn((24, 128), generator=gen, dtype=torch.float32)
    full_4b = ZipSRState4Bit.from_float(full_w, kind="nf4", block_size=128)
    c4 = compute_block128_dim0_chunks((24, 128), 4, block_size=128)
    b4 = [
        pack_elastic_dcp_bundle(
            state4bit={"w": full_4b[a:b]},
            expert_steps=None,
            ema_shadow={"w": full_ema[a:b]},
            global_elem_offsets={"w": a * 128},
            world_size=4,
            block_size=128,
        )
        for a, b in c4
    ]
    b3, _ = reshard_elastic_dcp_bundles(b4, 3)
    assert [tuple(b["ema_shadow"]["w"].shape) for b in b3] == [(8, 128), (8, 128), (8, 128)]
    assert torch.equal(torch.cat([b["ema_shadow"]["w"] for b in b3], dim=0), full_ema)

    # Negative control: truncated ema_shadow shard raises ValueError.
    b4_bad = [dict(b, ema_shadow={"w": b["ema_shadow"]["w"][:4].clone()}) if i == 2 else b for i, b in enumerate(b4)]
    with pytest.raises(ValueError, match="ema_shadow"):
        reshard_elastic_dcp_bundles(b4_bad, 3)


def test_hsdp_0d_scalar_hash_determinism() -> None:
    s1 = torch.tensor(3.14, dtype=torch.float32)
    s2 = torch.tensor(3.14, dtype=torch.float32)
    s3 = torch.tensor(2.71, dtype=torch.float32)
    assert compute_tensor_bit_hash_u64(s1) == compute_tensor_bit_hash_u64(s2)
    assert compute_tensor_bit_hash_u64(s1) != compute_tensor_bit_hash_u64(s3)


def _gloo_src_rank_worker(rank: int, init_file: str, out_q: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4)
    try:
        grp_02 = dist.new_group([0, 2])
        grp_13 = dist.new_group([1, 3])
        if rank in (0, 2):
            t_ok = torch.full((4,), float(rank + 10), dtype=torch.float32)
            _broadcast_param_inplace(t_ok, src_rank=0, group=grp_02)
            bad_raised = False
            try:
                _broadcast_param_inplace(t_ok.clone(), src_rank=1, group=grp_02)
            except ValueError:
                bad_raised = True
            out_q.put((rank, float(t_ok[0].item()), bad_raised))
        else:
            t_ok = torch.full((4,), float(rank + 20), dtype=torch.float32)
            _broadcast_param_inplace(t_ok, src_rank=1, group=grp_13)
            out_q.put((rank, float(t_ok[0].item()), True))
    finally:
        dist.destroy_process_group()


def test_hsdp_broadcast_rejects_out_of_group_src_rank(tmp_path: Path) -> None:
    init_f = str(tmp_path / "gloo_src_rank")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_src_rank_worker, args=(init_f, q), nprocs=4, join=True)
    recs = {r[0]: r for r in [q.get() for _ in range(4)]}
    assert recs[0][1] == 10.0 and recs[2][1] == 10.0
    assert recs[0][2] is True and recs[2][2] is True
    assert recs[1][1] == 21.0 and recs[3][1] == 21.0


class _NoSyncModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
        self.no_sync_entries = 0

    def no_sync(self) -> Any:
        outer = self

        class _Ctx:
            def __enter__(self) -> None:
                outer.no_sync_entries += 1

            def __exit__(self, *_exc: Any) -> None:
                return None

        return _Ctx()


def test_local_steps_wrapper_uses_no_sync_on_all_local_steps() -> None:
    m = _NoSyncModel()
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    wrap = LocalStepsZDR2Wrapper(m, opt, local_steps=4, outer_lr=0.7, outer_momentum=0.9)
    for expected in (1, 2, 3, 4):
        with wrap.sync_context():
            pass
        assert m.no_sync_entries == expected
        wrap.step()
    assert wrap.local_step == 0 and wrap.outer_step == 1
