# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""GPU verification tests for `MoeExpertPager` (`U1`) and RX 7800 XT `< 11.18 GiB` budget."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.distributed import MoeExpertPager
from zipsr_adamw.optim import ZipSRAdamW


class _GpuSparseMoE(nn.Module):
    def __init__(self, num_layers: int = 4, num_experts: int = 32, dim: int = 128) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict({"experts": nn.ParameterList([nn.Parameter(torch.randn(num_experts, dim, dim, dtype=torch.bfloat16) * 0.05)])})
                for _ in range(num_layers)
            ]
        )

    def expert_weight(self, idx: int) -> nn.Parameter:
        md = self.layers[idx]
        assert isinstance(md, nn.ModuleDict)
        pl = md["experts"]
        assert isinstance(pl, nn.ParameterList)
        return pl[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
def test_moe_expert_pager_gpu_split_pass_and_accum() -> None:
    torch.cuda.reset_peak_memory_stats()
    model = _GpuSparseMoE(num_layers=4, num_experts=32, dim=128)
    init_w0 = model.expert_weight(0).detach().clone()
    opt = ZipSRAdamW(
        model, lr=5e-3, weight_decay=0.0, expert_chunked_3d=True,
        lazy_expert_step=True, global_seed=42, use_triton=False, quiet_startup_summary=True,
    )
    params = [(f"layers.{i}.experts", model.expert_weight(i)) for i in range(4)]
    pager = MoeExpertPager(
        model, moe_params=params, hot_expert_slots_per_layer=8,
        grad_accum_steps=4, device="cuda", use_pinned_mem=True,
    )
    try:
        tk = torch.tensor([[1, 9], [3, 12], [9, 17], [1, 3]], dtype=torch.int64, device="cuda")
        tw = torch.full((4, 2), 0.5, dtype=torch.bfloat16, device="cuda")
        pager.begin_accum_window(4)
        for _ in range(4):
            h = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            for li in range(4):
                h = pager.forward_layer(li, h, tk, tw)
            assert bool(torch.isfinite(h).all())
            h.float().sum().backward()
        pager.end_accum_window(writeback=False)
        updated = pager.step_experts(opt)
        assert updated == 4 * 5
        hw0 = pager.host_weights[model.expert_weight(0)]
        assert not torch.equal(hw0[1], init_w0[1])  # hot hit updated
        assert not torch.equal(hw0[17], init_w0[17])  # non-hot miss updated
        assert torch.equal(hw0[20], init_w0[20])  # cold untouched
        assert torch.equal(pager.layers[0]["hot_pool"][1].cpu(), hw0[1])
        tel = pager.report_transfer_telemetry()
        assert tel["prefetch_hit_rate"] == 100.0
        assert tel["prefetch_misses"] == 0
        assert torch.cuda.max_memory_allocated() < int(11.18 * (1024**3))
    finally:
        pager.close()
