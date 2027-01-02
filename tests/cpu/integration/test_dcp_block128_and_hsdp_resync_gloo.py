# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_dcp_block128_and_hsdp_resync_gloo, test_dcp_block128_and_mesh_ddp)."""
from __future__ import annotations

# --- consolidated from test_dcp_block128_and_hsdp_resync_gloo.py ---
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from zipsr_adamw.core.state_subclass import ZipSRState4Bit, allow_unaligned_dim0_reshard
from zipsr_adamw.distributed.dcp_block128 import (
    block128_row_step,
    compute_block128_dim0_chunks,
    compute_philox_block_counters,
    make_block128_dcp_planners,
    ordered_l2_clip_grad_norm,
    pack_elastic_dcp_bundle,
    reshard_elastic_dcp_bundles,
    reshard_state4bit_dim0,
    validate_chunk_alignment,
)
from zipsr_adamw.distributed.hsdp_resync import HSDPReplicaHashGuard, compute_tensor_bit_hash_u64
from zipsr_adamw.monitor import CallbackSink, ZipSRMonitor
from zipsr_adamw.quant import philox4x32


def test_state4bit_unflatten_outer_size_and_unaligned_dim0_context() -> None:
    st = ZipSRState4Bit.from_float(torch.randn(12, 32), kind="nf4", block_size=128)
    data_d, attrs = st.__tensor_flatten__()
    td = {"codes": st.codes, "scale": st.scale}
    rebuilt = ZipSRState4Bit.__tensor_unflatten__(td, attrs, outer_size=(6, 64))
    assert tuple(rebuilt._shape) == (6, 64)
    assert torch.equal(rebuilt.codes, st.codes) and torch.equal(rebuilt.scale, st.scale)
    with pytest.raises(ValueError, match="numel mismatch"):
        ZipSRState4Bit.__tensor_unflatten__(td, attrs, outer_size=(5, 64))

    # row_stride=32 -> row 0..1 is 64 elems (unaligned to 128).
    assert block128_row_step((12, 32), 128) == 4
    with pytest.raises(ValueError, match="not aligned"):
        _ = st[0:2]
    with allow_unaligned_dim0_reshard(True):
        sub = st[0:2]
    assert tuple(sub.shape) == (2, 32)
    with pytest.raises(ValueError, match="splits block_size=128"):
        validate_chunk_alignment((12, 32), (0, 0), (2, 32), block_size=128)
    save_cls, load_cls = make_block128_dcp_planners(128)
    assert save_cls is not None and load_cls is not None


def test_lossless_4_to_3_reshard_and_philox_counters() -> None:
    gen = torch.Generator().manual_seed(2026)
    full_t = torch.randn((48, 64), generator=gen, dtype=torch.float32)
    # 48 rows * 64 cols = 3072 elems = 24 blocks; step_rows = 2; 4 ranks -> 12 rows/rank; 3 ranks -> 16 rows/rank.
    c4 = compute_block128_dim0_chunks((48, 64), 4, block_size=128)
    assert c4 == [(0, 12), (12, 24), (24, 36), (36, 48)]
    full_4bit = ZipSRState4Bit.from_float(full_t, kind="nf4", block_size=128)
    src_shards = [full_4bit[st:en] for st, en in c4]
    dst_shards = reshard_state4bit_dim0(src_shards, 3, block_size=128)
    assert [tuple(s._shape) for s in dst_shards] == [(16, 64), (16, 64), (16, 64)]
    assert torch.equal(torch.cat([s.codes for s in dst_shards], dim=0), full_4bit.codes)
    assert torch.equal(torch.cat([s.scale for s in dst_shards], dim=0), full_4bit.scale)

    # Full bundle roundtrip preserves expert_steps[E], HostPolyakEMA, and global_offset // 128 counters.
    exp_steps = torch.tensor([1, 5, 0, 12], dtype=torch.int64)
    ema = {"layer0.weight": torch.randn((4, 4), generator=gen)}
    bundles_4 = [
        pack_elastic_dcp_bundle(
            state4bit={"w": src_shards[r]},
            expert_steps=exp_steps,
            ema_shadow=ema,
            global_elem_offsets={"w": c4[r][0] * 64},
            world_size=4,
        )
        for r in range(4)
    ]
    bundles_3, p_map = reshard_elastic_dcp_bundles(bundles_4, 3)
    assert len(bundles_3) == 3
    assert p_map["w"] == compute_philox_block_counters(0, 48 * 64, block_size=128)
    assert torch.equal(bundles_3[2]["expert_steps"], exp_steps)
    assert torch.equal(bundles_3[1]["ema_shadow"]["layer0.weight"], ema["layer0.weight"])
    assert [b["meta"]["philox_block_offsets"]["w"] for b in bundles_3] == [0, 8, 16]

    # Philox RNG draws stay bit-exact across 4->3 reshard (zero rank salt in base_seed).
    base_seed = 0xCAFEBABE12345678
    draws_4 = [
        philox4x32(
            base_seed,
            torch.tensor(
                compute_philox_block_counters(c4[r][0] * 64, (c4[r][1] - c4[r][0]) * 64, block_size=128),
                dtype=torch.int64,
            ),
            step_counter=7,
        )[0]
        for r in range(4)
    ]
    draws_3 = [
        philox4x32(
            base_seed,
            torch.tensor(
                compute_philox_block_counters(
                    b["meta"]["philox_block_offsets"]["w"] * 128,
                    math.prod(b["state4bit"]["w"]["shape"]),
                    block_size=128,
                ),
                dtype=torch.int64,
            ),
            step_counter=7,
        )[0]
        for b in bundles_3
    ]
    assert torch.equal(torch.cat(draws_4, dim=0), torch.cat(draws_3, dim=0))


def _gloo_l2_worker(rank: int, world_size: int, init_file: str, out_file: str, full_g: torch.Tensor) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        chunks = compute_block128_dim0_chunks(full_g.shape, world_size, block_size=128)
        st, en = chunks[rank]
        row_stride = int(full_g.shape[1])
        g_local = full_g[st:en].clone()
        n = ordered_l2_clip_grad_norm(
            {"w": g_local},
            max_norm=1.0,
            global_elem_offsets={"w": st * row_stride},
            group=dist.group.WORLD,
        )
        gathered: list[torch.Tensor] = [torch.empty_like(full_g[a:b]) for a, b in chunks]
        dist.all_gather(gathered, g_local)
        if rank == 0:
            torch.save((float(n.item()), torch.cat(gathered, dim=0).cpu()), out_file)
    finally:
        dist.destroy_process_group()


def test_gloo_ordered_l2_clip_bit_exact_4_vs_3_ranks(tmp_path: Path) -> None:
    """Real multi-rank gloo subprocesses: 4-rank and 3-rank canonical row-tile L2 clip match 0-ULP."""
    gen = torch.Generator().manual_seed(9991)
    # row_stride=96 -> step_rows = 128 // gcd(128, 96) = 4 -> tile_elems = 384 (12 canonical tiles).
    assert block128_row_step((48, 96), 128) == 4
    full_g = torch.randn((48, 96), generator=gen, dtype=torch.float32)
    full_g[0, 0] = 1e6
    full_g[25, 13] = 1e-2
    results: dict[int, tuple[float, torch.Tensor]] = {}
    for ws in (4, 3):
        init_f = str(tmp_path / f"gloo_l2_{ws}")
        out_f = str(tmp_path / f"gloo_l2_out_{ws}.pt")
        mp.spawn(_gloo_l2_worker, args=(ws, init_f, out_f, full_g), nprocs=ws, join=True)
        results[ws] = torch.load(out_f, weights_only=True)
    assert results[4][0] == results[3][0]
    assert torch.equal(results[4][1].view(torch.int32), results[3][1].view(torch.int32))


def _gloo_hsdp_worker(rank: int, init_file: str, base_w: torch.Tensor, base_4bit_codes: torch.Tensor, base_4bit_scale: torch.Tensor, out_q: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # 2x2 HSDP topology: replicate groups (0, 2) and (1, 3); shard groups (0, 1) and (2, 3).
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=4)
    try:
        rep_grp_02 = dist.new_group([0, 2])
        rep_grp_13 = dist.new_group([1, 3])
        rep_grp = rep_grp_02 if rank in (0, 2) else rep_grp_13
        w = base_w.clone()
        st4 = ZipSRState4Bit(base_4bit_codes.clone(), base_4bit_scale.clone(), kind="nf4", shape=(4, 64), block_size=128)
        rows: list[tuple[int, dict[str, float]]] = []
        mon = ZipSRMonitor(device="cpu", ring_capacity=256, sinks=[CallbackSink(lambda r, step: rows.append((step, r)))])
        guard = HSDPReplicaHashGuard(check_every=10, src_rank=0 if rank in (0, 2) else 1)

        rep_clean = guard.check_and_resync({"w": w, "s": st4}, rep_grp, step=10, monitor=mon)
        # Inject 1-bit flip into replica rank 2 (BF16 weight AND packed 4-bit code byte).
        if rank == 2:
            w.view(torch.int16)[0, 0] = w.view(torch.int16)[0, 0] ^ 1
            st4.codes[0] = st4.codes[0] ^ 1
        mon.begin_step(20)
        rep_heal = guard.check_and_resync({"w": w, "s": st4}, rep_grp, step=20, monitor=mon)
        mon.drain()
        out_q.put((
            rank,
            rep_clean.drift_detected,
            rep_heal.drift_detected,
            rep_heal.drifted_params,
            rep_heal.resynced,
            rep_heal.post_resync_hashes_match,
            compute_tensor_bit_hash_u64(w),
            compute_tensor_bit_hash_u64(st4),
            rows[0][1]["zipsr/hsdp_hash_drift_flag"] if rows else 0.0,
        ))
    finally:
        dist.destroy_process_group()


def test_gloo_2x2_hsdp_1bit_drift_auto_resync(tmp_path: Path) -> None:
    """Real 4-rank 2x2 gloo HSDP: 1-bit flip in replica triggers Rank-0 resync & monitor flag."""
    gen = torch.Generator().manual_seed(4242)
    base_w = torch.randn((8, 8), generator=gen, dtype=torch.bfloat16)
    base_st4 = ZipSRState4Bit.from_float(torch.randn((4, 64), generator=gen), kind="nf4", block_size=128)
    init_f = str(tmp_path / "gloo_hsdp_2x2")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_gloo_hsdp_worker, args=(init_f, base_w, base_st4.codes, base_st4.scale, q), nprocs=4, join=True)
    recs = {r[0]: r for r in [q.get() for _ in range(4)]}
    for r in (0, 2):
        assert recs[r][1] is False  # clean step
        assert recs[r][2] is True   # drift detected
        assert recs[r][3] == ("s", "w")
        assert recs[r][4] is True   # resynced
        assert recs[r][5] is True   # post-resync hashes match
        assert recs[r][8] == 1.0    # monitor hsdp_hash_drift_flag recorded
    assert recs[0][6] == recs[2][6] and recs[0][7] == recs[2][7]
    # Unaffected replicate group (1, 3) stays clean.
    for r in (1, 3):
        assert recs[r][1] is False and recs[r][2] is False and (math.isnan(recs[r][8]) or recs[r][8] == 0.0)

# --- consolidated from test_dcp_block128_and_mesh_ddp.py ---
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
