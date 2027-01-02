# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Integration tests for real 2-rank gloo FSDP2 ZipSRFSDP2LMHead and zero-sync AGC."""

from __future__ import annotations
from tests.conftest import require_optional_module

import os
import socket
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from tests._helpers.sync_guard import forbid_tensor_item
from zipsr_adamw.distributed.fsdp2_controller import ZeroSyncInBackwardClipper

def _find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])

def _fsdp2_lm_head_gloo_worker(rank: int, world_size: int, port: int, done_dir: str) -> None:
    torch.set_num_threads(1)
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    from zipsr_adamw.losses import ZipSRFSDP2LMHead as WorkerHead
    from zipsr_adamw.losses import chunked_ce as chunked_ce_mod

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        orig_fallback = chunked_ce_mod._chunked_module_fallback
        for dtype in (torch.float32, torch.bfloat16):
            atol = 1e-4 if dtype == torch.float32 else 5e-2
            rtol = 1e-4 if dtype == torch.float32 else 5e-2
            for raf in (False, True):
                for hidden_req_grad in (True, False):
                    if raf and not hidden_req_grad:
                        continue
                    torch.manual_seed(0)
                    ref = nn.Linear(16, 32, bias=True).to(dtype)
                    lin = nn.Linear(16, 32, bias=True).to(dtype)
                    lin.load_state_dict(ref.state_dict())
                    fully_shard(lin, reshard_after_forward=raf)
                    head = WorkerHead(lin, default_chunk_size=5)
                    pg = lin._get_fsdp_state()._fsdp_param_group

                    # 1. chunked_loss(shift_labels=True): fast path (0 fallback), non-None DTensor grads, RAF preserved.
                    torch.manual_seed(10 + rank)
                    h = torch.randn(2, 12, 16, dtype=dtype, requires_grad=hidden_req_grad)
                    y = torch.randint(0, 32, (2, 12))
                    h_ref = h.detach().clone().requires_grad_(hidden_req_grad)
                    ref.zero_grad()
                    logits_ref = F.linear(h_ref[:, :-1, :], ref.weight, ref.bias).float()
                    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 32), y[:, 1:].reshape(-1))
                    loss_ref.backward()
                    dist.all_reduce(ref.weight.grad, op=dist.ReduceOp.AVG)
                    dist.all_reduce(ref.bias.grad, op=dist.ReduceOp.AVG)

                    fb_calls = [0]

                    def _counting_fallback(*args: Any, _calls: list[int] = fb_calls, **kwargs: Any) -> torch.Tensor:
                        _calls[0] += 1
                        return orig_fallback(*args, **kwargs)

                    chunked_ce_mod._chunked_module_fallback = _counting_fallback  # type: ignore[assignment]
                    try:
                        loss = head.chunked_loss(h, y, shift_labels=True)
                    finally:
                        chunked_ce_mod._chunked_module_fallback = orig_fallback  # type: ignore[assignment]
                    assert fb_calls[0] == 0, f"Expected fast path, got {fb_calls[0]} fallback calls"
                    assert torch.allclose(loss.float(), loss_ref.float(), atol=atol, rtol=rtol)
                    loss.backward()

                    assert isinstance(lin.weight.grad, DTensor)
                    assert isinstance(lin.bias.grad, DTensor)
                    w_full = lin.weight.grad.full_tensor()
                    b_full = lin.bias.grad.full_tensor()
                    assert torch.allclose(w_full.float(), ref.weight.grad.float(), atol=atol, rtol=rtol)
                    assert torch.allclose(b_full.float(), ref.bias.grad.float(), atol=atol, rtol=rtol)
                    if hidden_req_grad:
                        assert h.grad is not None
                        assert torch.allclose(h.grad.float(), h_ref.grad.float(), atol=atol, rtol=rtol)
                    else:
                        assert h.grad is None
                    assert (pg.post_forward_mesh_info is not None) is raf
                    lin.zero_grad()

                    # 2. chunked_logps_and_entropy(logits_to_keep=8, compute_entropy=True).
                    torch.manual_seed(30 + rank)
                    h2 = torch.randn(2, 12, 16, dtype=dtype, requires_grad=hidden_req_grad)
                    y2 = torch.randint(0, 32, (2, 12))
                    h2_ref = h2.detach().clone().requires_grad_(hidden_req_grad)
                    ref.zero_grad()
                    z_ref = F.linear(h2_ref[:, -9:-1, :], ref.weight, ref.bias).float()
                    lp_all = F.log_softmax(z_ref, dim=-1)
                    lp_ref = lp_all.gather(-1, y2[:, -8:].unsqueeze(-1)).squeeze(-1)
                    ent_ref = -(lp_all.exp() * lp_all).sum(dim=-1)
                    (lp_ref.mean() + 0.25 * ent_ref.mean()).backward()
                    dist.all_reduce(ref.weight.grad, op=dist.ReduceOp.AVG)
                    dist.all_reduce(ref.bias.grad, op=dist.ReduceOp.AVG)

                    lp, ent = head.chunked_logps_and_entropy(
                        h2, y2, logits_to_keep=8, shift_inputs=True, compute_entropy=True
                    )
                    assert ent is not None
                    assert torch.allclose(lp.float(), lp_ref.float(), atol=atol, rtol=rtol)
                    assert torch.allclose(ent.float(), ent_ref.float(), atol=atol, rtol=rtol)
                    (lp.mean() + 0.25 * ent.mean()).backward()

                    assert isinstance(lin.weight.grad, DTensor)
                    assert isinstance(lin.bias.grad, DTensor)
                    w2_full = lin.weight.grad.full_tensor()
                    b2_full = lin.bias.grad.full_tensor()
                    assert torch.allclose(w2_full.float(), ref.weight.grad.float(), atol=atol, rtol=rtol)
                    assert torch.allclose(b2_full.float(), ref.bias.grad.float(), atol=atol, rtol=rtol)
                    if hidden_req_grad:
                        assert h2.grad is not None
                        assert torch.allclose(h2.grad.float(), h2_ref.grad.float(), atol=atol, rtol=rtol)
                    else:
                        assert h2.grad is None
                    assert (pg.post_forward_mesh_info is not None) is raf
                    lin.zero_grad()
        from pathlib import Path

        (Path(done_dir) / f"rank_{rank}.ok").write_text("ok", encoding="utf-8")
    finally:
        dist.destroy_process_group()

def test_fsdp2_lmhead_defects_abc_two_rank_gloo(tmp_path) -> None:
    require_optional_module("torch.distributed.fsdp")
    mp.spawn(
        _fsdp2_lm_head_gloo_worker,
        args=(2, _find_free_tcp_port(), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert (tmp_path / "rank_0.ok").read_text(encoding="utf-8") == "ok"
    assert (tmp_path / "rank_1.ok").read_text(encoding="utf-8") == "ok"

def test_agc_row_shard0_invariance_even_and_uneven_zero_sync() -> None:
    clipper = ZeroSyncInBackwardClipper(clip_mode="agc_row", agc_clip_factor=0.02, agc_eps=1e-3)
    with forbid_tensor_item("ZeroSyncInBackwardClipper called .item()!"):
        for rows in (192, 191):
            split = 96
            torch.manual_seed(7)
            w = torch.randn(rows, 128, dtype=torch.float32)
            g = torch.randn(rows, 128, dtype=torch.float32) * 5.0
            full_c, fin_full = clipper.clip(w, g)
            s0_c, fin0 = clipper.clip(w[:split], g[:split])
            s1_c, fin1 = clipper.clip(w[split:], g[split:])
            cat_c = torch.cat([s0_c, s1_c], dim=0)
            assert torch.equal(full_c, cat_c), f"max_diff={(full_c - cat_c).abs().max()}"
            assert fin_full.dtype == torch.bool and fin0.dtype == torch.bool and fin1.dtype == torch.bool
def _local_steps_zdr2_worker(rank: int, world_size: int, port: int, done_dir: str) -> None:
    torch.set_num_threads(1)
    from pathlib import Path
    from zipsr_adamw.distributed import LocalStepsZDR2Wrapper
    from zipsr_adamw.optim import ZipSRAdamW
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        for sp_thr, expect_sp in ((1.0, True), (0.0, False)):
            torch.manual_seed(0)
            m = nn.Sequential(nn.Linear(32, 32, bias=True)).to(torch.bfloat16)
            m.register_parameter("fp32_scale", nn.Parameter(torch.ones(32, dtype=torch.float32)))
            opt = ZipSRAdamW(m, lr=2e-3, weight_decay=0.0, use_triton=False, warn_untagged_params=False)
            wrap = LocalStepsZDR2Wrapper(m, opt, local_steps=4, outer_lr=0.7, outer_momentum=0.9, sparse_threshold=sp_thr, sync_seed=17)
            for out_i in range(3):
                for ls in range(4):
                    torch.manual_seed(1000 * rank + 10 * out_i + ls)
                    x = torch.randn(2, 32, dtype=torch.bfloat16)
                    with wrap.sync_context():
                        ((m[0](x).float() * m.fp32_scale).square().mean()).backward()
                    wrap.step()
                    opt.zero_grad()
                if expect_sp:
                    assert wrap.last_sync_report["sparse_params"] >= 1
                else:
                    assert wrap.last_sync_report["dense_params"] >= 1
            for p in m.parameters():
                p_ref = p.detach().clone()
                dist.broadcast(p_ref, src=0)
                assert torch.equal(p.detach().view(torch.uint8), p_ref.view(torch.uint8))
            sd = wrap.state_dict()
            wrap.load_state_dict(sd)
            assert wrap.outer_step == 3 and wrap.local_step == 0
        # Real FSDP2 Cut 2A on_step_post guard: stepped==0 no-op, stepped>0 dispatches has_nonfinite.
        from torch.distributed.fsdp import fully_shard
        from zipsr_adamw.core.runtime_hooks import ZipSRPlugin
        from zipsr_adamw.distributed.fsdp2_controller import FSDP2StepInBackwardController
        fm = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
        fully_shard(fm)
        fopt = ZipSRAdamW(fm, lr=1e-3, use_triton=False, state_format="subclass", warn_untagged_params=False)
        calls: list[tuple[int, bool]] = []
        class _Plug(ZipSRPlugin):
            name = "cut2a_obs"
            def on_step_post(self, _o: Any, ctx: Any) -> None:
                calls.append((int(ctx.step), bool(ctx.has_nonfinite)))
        fopt.register_plugin(_Plug())
        fctl = FSDP2StepInBackwardController(fm, fopt)
        fctl._dispatch_post_optim_plugins(0, 0, [])
        assert calls == []
        fctl._dispatch_post_optim_plugins(2, 1, [])
        assert len(calls) == 1 and calls[0][1] is True
        (Path(done_dir) / f"ls_{rank}.ok").write_text("ok", encoding="utf-8")
    finally:
        dist.destroy_process_group()
def test_s3_small_cluster_preset_and_local_steps_zdr2_gloo_2rank(tmp_path) -> None:
    from zipsr_adamw import build_zipsr_preset
    m = nn.Sequential(nn.Embedding(64, 16), nn.Linear(16, 16))
    b = build_zipsr_preset(m, "small_cluster_fsdp2", use_triton=False)
    assert b.optimizer.mode == "bf16_sr_noeco" and b.optimizer.emb_state_mode == "row_v_int8_m" and b.optimizer.state_format == "subclass"
    mp.spawn(_local_steps_zdr2_worker, args=(2, _find_free_tcp_port(), str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ls_0.ok").read_text(encoding="utf-8") == "ok"
    assert (tmp_path / "ls_1.ok").read_text(encoding="utf-8") == "ok"
