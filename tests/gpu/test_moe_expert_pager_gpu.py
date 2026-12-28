# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""GPU verification tests for `MoeExpertPager` (`U1`) and RX 7800 XT `< 11.18 GiB` budget."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.distributed import MoeExpertPager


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
        pager.end_accum_window(writeback=True)
        tel = pager.report_transfer_telemetry()
        assert tel["prefetch_hit_rate"] == 100.0
        assert tel["prefetch_misses"] == 0
        assert torch.cuda.max_memory_allocated() < int(11.18 * (1024**3))
    finally:
        pager.close()
