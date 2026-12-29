# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Integration tests for zero-`.item()` Muon overlap and 4-rank gloo sharded low-bit Dion."""
from __future__ import annotations

import ast
import os
import socket
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests._helpers.sync_guard import forbid_tensor_item
from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.dion_ops import (
    dequant_m_perp_block,
    dion_step_single_tensor,
    init_dion_param_state,
)
from zipsr_adamw.integrations.dion_sharded import (
    ShardedLowbitDionConfig,
    _resolve_shard_sr_seed,
    dion_sharded_step,
    quantize_and_gather_split_mxfp8_weights,
)
from zipsr_adamw.integrations.muon_async_overlap import (
    MuonCommOverlapChannel,
    attach_post_optim_event,
)
from zipsr_adamw.integrations.muon_ortho import (
    global_grad_present_mask_tensor,
    ortho_batch_polar_express,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _assert_zero_item_calls(rel: str) -> None:
    tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
    item_hits = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert not item_hits, f"Unexpected .item() in {rel}: {item_hits}"


def test_muon_async_zero_item_and_five_point_event_order() -> None:
    _assert_zero_item_calls("src/zipsr_adamw/integrations/muon_async_overlap.py")
    _assert_zero_item_calls("src/zipsr_adamw/integrations/dion_sharded.py")
    dion_ops_lines = len(
        (REPO_ROOT / "src/zipsr_adamw/integrations/dion_ops.py").read_text(encoding="utf-8").splitlines()
    )
    assert dion_ops_lines <= 584

    torch.manual_seed(11)
    p = torch.randn((16, 16), dtype=torch.bfloat16)
    g = torch.randn((16, 16), dtype=torch.bfloat16)
    rms_t_out: dict[int, torch.Tensor] = {}
    with forbid_tensor_item():
        out = ortho_batch_polar_express(
            [(p, g)], variant="nanochat_prebaked_1p02", steps=3,
            work_dtype=torch.bfloat16, use_normuon=False,
            max_bucket_bytes=1024 * 1024, max_batch=4, rms_tensor_out=rms_t_out,
        )
        flag_t = global_grad_present_mask_tensor(True, p)
    assert id(p) in out and id(p) in rms_t_out and rms_t_out[id(p)].ndim == 0
    assert flag_t.dtype == torch.int32 and flag_t.ndim == 0

    ch = MuonCommOverlapChannel("cpu")
    assert ch.run_overlapped(lambda: 42) == 42
    assert ch.event_order_log == [
        "ev_prep_done", "wait_prep", "record_comm", "comm_op",
        "ev_comm_done", "wait_comm", "record_compute",
    ]
    ch.close()

    recorded: list[Any] = []

    class _PostOptHookTarget:
        def set_post_optim_event(self, ev: Any) -> None:
            recorded.append(ev)

    marker = object()
    assert attach_post_optim_event(_PostOptHookTarget(), marker) is True
    assert recorded == [marker]
    assert attach_post_optim_event(object(), marker) is False


def _compare_sharded_vs_ref(rank: int, ws: int, g_rows: int, g_cols: int, d_rank: int) -> None:
    torch.manual_seed(900 + g_rows)
    w_ref = torch.randn((g_rows, g_cols), dtype=torch.bfloat16)
    grads = (torch.randn((g_rows, g_cols), dtype=torch.bfloat16), torch.randn((g_rows, g_cols), dtype=torch.bfloat16))
    st_ref = init_dion_param_state(w_ref, d_rank)
    shard_rows = [g_rows // ws] * ws
    r0, r1 = rank * (g_rows // ws), (rank + 1) * (g_rows // ws)
    w_loc = w_ref[r0:r1].clone().contiguous()
    st_sh = {
        "P_prev": st_ref["P_prev"][r0:r1].clone().contiguous(),
        "R_prev": st_ref["R_prev"].clone().contiguous(),
        "m_perp_e8m0": st_ref["m_perp_e8m0"][r0:r1].clone().contiguous(),
        "m_perp_q": st_ref["m_perp_q"][r0:r1].clone().contiguous(),
    }
    for step_num, g_full in enumerate(grads, start=1):
        dion_step_single_tensor(
            w_ref, g_full, st_ref, lr=0.01, weight_decay=0.01, momentum=0.95,
            rank=d_rank, step_num=step_num, seed=23, philox_rounds=7,
            colnorm_eps=1e-8, gamma_perp=1.0, use_triton=False,
        )
        cfg = ShardedLowbitDionConfig(
            lr=0.01, weight_decay=0.01, momentum=0.95, rank=d_rank,
            step_num=step_num, seed=23, philox_rounds=7, colnorm_eps=1e-8,
            gamma_perp=1.0, use_triton=False,
        )
        scaled_lr = dion_sharded_step(
            w_loc, g_full[r0:r1].clone().contiguous(), st_sh,
            global_shape=(g_rows, g_cols), shard_rows=shard_rows, row_start=r0,
            cfg=cfg, process_group=dist.group.WORLD,
        )
        assert scaled_lr == pytest.approx(0.01 * ((g_rows / g_cols) ** 0.5), rel=1e-12)
    assert torch.allclose(st_sh["P_prev"].float(), st_ref["P_prev"][r0:r1].float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(st_sh["R_prev"].float(), st_ref["R_prev"].float(), atol=5e-2, rtol=5e-2)
    if ws == 1:
        assert torch.equal(st_sh["m_perp_e8m0"], st_ref["m_perp_e8m0"][r0:r1])
    else:
        e8_diff = (st_sh["m_perp_e8m0"].to(torch.int32) - st_ref["m_perp_e8m0"][r0:r1].to(torch.int32)).abs().max().item()
        assert int(e8_diff) <= 1
    m_sh_deq = dequant_m_perp_block(st_sh["m_perp_q"], st_sh["m_perp_e8m0"])
    m_ref_deq = dequant_m_perp_block(st_ref["m_perp_q"][r0:r1], st_ref["m_perp_e8m0"][r0:r1])
    assert torch.allclose(m_sh_deq, m_ref_deq, atol=5e-2, rtol=5e-2)
    assert torch.allclose(w_loc.float(), w_ref[r0:r1].float(), atol=5e-2, rtol=5e-2)


def _dion_gloo_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=4)
    try:
        _compare_sharded_vs_ref(rank, 4, 64, 32, 8)
        _compare_sharded_vs_ref(rank, 4, 32, 64, 8)
        torch.manual_seed(700 + rank)
        w_shard = torch.randn((32, 32), dtype=torch.bfloat16)
        full_w, low_b, bf16_b = quantize_and_gather_split_mxfp8_weights(
            w_shard, process_group=dist.group.WORLD, base_seed=5, step_counter=1
        )
        assert full_w.shape == (128, 32) and low_b <= int(bf16_b * 0.52)
        assert torch.isfinite(full_w).all()
    finally:
        dist.destroy_process_group()


def test_dion_sharded_seed_decorrelation_by_row_start() -> None:
    cfg = ShardedLowbitDionConfig(seed=23, step_num=1)
    assert _resolve_shard_sr_seed(cfg, 1, 0, (64, 32), "layers.0.w") == 23
    seeds = [_resolve_shard_sr_seed(cfg, 4, r0, (64, 32), "layers.0.w") for r0 in (0, 16, 32, 48)]
    assert len(set(seeds)) == 4
    assert _resolve_shard_sr_seed(cfg, 1, 16, (64, 32), "layers.0.w") != 23


def test_dion_sharded_lowbit_4rank_gloo_tall_and_wide() -> None:
    port = _find_free_port()
    assert port > 0
    mp.spawn(_dion_gloo_worker, args=(port,), nprocs=4, join=True)
