# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Real CPU `4-rank gloo` simulation asserting `0-ULP` parity vs single-rank ZeRO-3 ZipSR."""
from __future__ import annotations

import socket
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from zipsr_adamw.integrations.deepspeed_zero3 import ZipSRDeepSpeedOptimizer


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_zero3_worker(rank: int, port: int, out_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
    )
    try:
        full_p = torch.load(Path(out_dir) / "init_p.pt", map_location="cpu", weights_only=True)
        full_g = torch.load(Path(out_dir) / "init_g.pt", map_location="cpu", weights_only=True)
        part_n = full_p.numel() // 4
        lo = rank * part_n
        hi = lo + part_n
        p_loc = full_p[lo:hi].clone()
        g_loc = full_g[lo:hi].clone()
        opt = ZipSRDeepSpeedOptimizer(lr=1e-2, weight_decay=0.01, global_seed=19, use_cautious=False)
        off = opt.step_shard(
            p_loc,
            g_loc,
            param_name="layers.0.mlp.weight",
            rank=rank,
            partition_numel=part_n,
            valid_numel=part_n,
            process_group=dist.group.WORLD,
        )
        assert off == lo
        gathered = [torch.empty_like(p_loc) for _ in range(4)]
        dist.all_gather(gathered, p_loc)
        if rank == 0:
            torch.save(torch.cat(gathered, dim=0), Path(out_dir) / "w4_p.pt")
    finally:
        dist.destroy_process_group()


def test_zero3_4rank_gloo_0ulp_parity_vs_single_rank() -> None:
    torch.manual_seed(0)
    total_numel = 4 * 512
    init_p = torch.randn(total_numel, dtype=torch.bfloat16) * 0.25
    init_g = torch.randn(total_numel, dtype=torch.float32) * 0.05

    ref_p = init_p.clone()
    ref_opt = ZipSRDeepSpeedOptimizer(lr=1e-2, weight_decay=0.01, global_seed=19, use_cautious=False)
    ref_off = ref_opt.step_shard(
        ref_p,
        init_g.clone(),
        param_name="layers.0.mlp.weight",
        rank=0,
        partition_numel=total_numel,
        valid_numel=total_numel,
    )
    assert ref_off == 0

    port = _find_free_port()
    with tempfile.TemporaryDirectory() as td:
        torch.save(init_p, Path(td) / "init_p.pt")
        torch.save(init_g, Path(td) / "init_g.pt")
        mp.spawn(_gloo_zero3_worker, args=(port, td), nprocs=4, join=True)
        w4_p = torch.load(Path(td) / "w4_p.pt", map_location="cpu", weights_only=True)
        assert torch.equal(w4_p, ref_p), (
            f"Expected 0-bit parity between W=4 gloo and W=1; max diff={(w4_p.float() - ref_p.float()).abs().max().item()}"
        )
