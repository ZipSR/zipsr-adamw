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
"""Regression tests for LocalStepsZDR2Wrapper FP32 value-space Nesterov and uint8 dense fallback."""

from __future__ import annotations

import os
import socket
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw.distributed import LocalStepsZDR2Wrapper


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_zero_crossing_nesterov_value_space_bounded_both_paths() -> None:
    """Crossing zero (-0.00104 -> +0.001) must never explode in ordinal space."""
    for sp_thr, expect_sp in ((1.0, True), (0.0, False)):
        m = nn.Linear(8, 4, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            m.weight.fill_(-0.00104)
        opt = torch.optim.SGD(m.parameters(), lr=0.0)
        wrap = LocalStepsZDR2Wrapper(
            m, opt, local_steps=1, outer_lr=0.7, outer_momentum=0.9, sparse_threshold=sp_thr, sync_seed=42
        )
        for step_i in range(4):
            target = 0.001 if step_i % 2 == 0 else -0.00104
            with torch.no_grad():
                m.weight.fill_(target)
            rep = wrap.sync_now()
            assert torch.isfinite(m.weight).all()
            max_abs = float(m.weight.float().abs().max().item())
            assert max_abs < 0.01, f"Exploded across zero at step {step_i}: max_abs={max_abs}"
            if expect_sp:
                assert rep["sparse_params"] == 1
            else:
                assert rep["dense_params"] == 1


def _gloo_dense_uint8_and_zero_crossing_worker(rank: int, world_size: int, port: int, done_dir: str) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        m = nn.Linear(32, 16, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            m.weight.fill_(-0.00104)
        opt = torch.optim.SGD(m.parameters(), lr=0.0)
        wrap = LocalStepsZDR2Wrapper(
            m, opt, local_steps=1, outer_lr=0.7, outer_momentum=0.9, sparse_threshold=0.0, sync_seed=42
        )
        n_el = int(m.weight.numel())
        gather_calls: list[tuple[torch.dtype, int]] = []
        reduce_calls: list[tuple[torch.dtype, int]] = []
        orig_ag = dist.all_gather
        orig_ar = dist.all_reduce

        def _spy_ag(tensor_list: list[torch.Tensor], tensor: torch.Tensor, group: Any = None, async_op: bool = False) -> Any:
            gather_calls.append((tensor.dtype, int(tensor.numel() * tensor.element_size())))
            assert tensor.dtype not in (torch.int64, torch.int16), f"Forbidden dense collective dtype: {tensor.dtype}"
            return orig_ag(tensor_list, tensor, group=group, async_op=async_op)

        def _spy_ar(tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None, async_op: bool = False) -> Any:
            reduce_calls.append((tensor.dtype, int(tensor.numel() * tensor.element_size())))
            if int(tensor.numel()) > 1:
                assert tensor.dtype not in (torch.int64, torch.int16), f"Forbidden dense all_reduce dtype: {tensor.dtype}"
            return orig_ar(tensor, op=op, group=group, async_op=async_op)

        dist.all_gather = _spy_ag  # type: ignore[assignment]
        dist.all_reduce = _spy_ar  # type: ignore[assignment]
        try:
            for step_i in range(3):
                with torch.no_grad():
                    m.weight.fill_(0.001 if (rank + step_i) % 2 == 0 else -0.00104)
                rep = wrap.sync_now()
                assert rep["dense_params"] == 1
                assert torch.isfinite(m.weight).all()
                assert float(m.weight.float().abs().max().item()) < 0.01
        finally:
            dist.all_gather = orig_ag  # type: ignore[assignment]
            dist.all_reduce = orig_ar  # type: ignore[assignment]

        # Dense fallback must send exact 2 * numel uint8 bytes per rank (4.0x smaller than int64).
        assert len(gather_calls) == 3
        for dt, nbytes in gather_calls:
            assert dt == torch.uint8, f"Expected uint8 dense gather, got {dt}"
            assert nbytes == 2 * n_el, f"Expected {2 * n_el} bytes/rank, got {nbytes}"
        # Only the 1-element float32 density probe calls all_reduce.
        for dt, nbytes in reduce_calls:
            assert dt == torch.float32 and nbytes == 4

        ref = m.weight.detach().clone()
        dist.broadcast(ref, src=0)
        assert torch.equal(m.weight.detach().view(torch.uint8), ref.view(torch.uint8))
        (Path(done_dir) / f"rank_{rank}.ok").write_text("ok", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def test_w2_gloo_dense_uint8_bytes_parity_and_neg_ctrl(tmp_path: Path) -> None:
    port = _free_port()
    mp.spawn(_gloo_dense_uint8_and_zero_crossing_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "rank_0.ok").read_text(encoding="utf-8") == "ok"
    assert (tmp_path / "rank_1.ok").read_text(encoding="utf-8") == "ok"
