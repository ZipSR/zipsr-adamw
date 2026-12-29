# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU gloo multi-rank tests for Block-128 DCP (4->3), L2 clip order, and HSDP resync."""
from __future__ import annotations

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
