# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Lightweight (< 4.0 GiB VRAM) GPU tests for Decoupled ZipSR-Dion ColNorm."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations import ZipSRDionWithAux, compute_dion_rho_perp
from zipsr_adamw.integrations.dion_ops import DION_EXACT_STATE_KEYS
from zipsr_adamw.integrations.muon_int8_triton import (
    _muon_bf16_sr_writeback_kernel,
    _muon_int8_momentum_prepare_kernel,
)
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


class _TinyGpuTrunk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(32, 128)
        self.tall = nn.Linear(128, 256, bias=False)
        self.wide = nn.Linear(256, 128, bias=False)
        self.norm = nn.LayerNorm(128)
        self.lm_head = nn.Linear(128, 32, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids).to(dtype=torch.bfloat16)
        h = self.wide(self.tall(h))
        h = self.norm(h.float())
        return self.lm_head(h)


def test_decoupled_zipsr_dion_gpu_parity_resume_and_zero_spills(
    gpu_device: torch.device,
    assert_kernel_spills,
) -> None:
    torch.manual_seed(31)
    m_cont = _TinyGpuTrunk().to(device=gpu_device)
    m_res = _TinyGpuTrunk().to(device=gpu_device)
    m_res.load_state_dict(m_cont.state_dict())
    torch.cuda.reset_peak_memory_stats(gpu_device)

    opt_cont = ZipSRDionWithAux(
        m_cont, rank_fraction=0.125, global_seed=19, use_triton=True, emb_state_mode="row_v_int8_m", allow_narrow_width=True
    )
    inputs = [torch.randint(0, 32, (2, 8), device=gpu_device) for _ in range(10)]
    for ids in inputs[:5]:
        m_cont(ids).pow(2).mean().backward()
        opt_cont.step()
        opt_cont.zero_grad(set_to_none=True)
    torch.cuda.synchronize(gpu_device)

    for p in opt_cont._dion_groups[0]["params"]:
        st = opt_cont.dion_state[p]
        assert tuple(sorted(st.keys())) == DION_EXACT_STATE_KEYS
        assert torch.isfinite(p.float()).all()
        rho = compute_dion_rho_perp(st["P_prev"], st["R_prev"], st["m_perp_q"], st["m_perp_e8m0"])
        assert 0.0 <= rho <= 1.0

    opt_cont.synchronize_for_checkpoint()
    sd = opt_cont.state_dict()
    saved_w = {k: v.detach().clone() for k, v in m_cont.state_dict().items()}

    for ids in inputs[5:]:
        m_cont(ids).pow(2).mean().backward()
        opt_cont.step()
        opt_cont.zero_grad(set_to_none=True)
    torch.cuda.synchronize(gpu_device)

    opt_res = ZipSRDionWithAux(
        m_res, rank_fraction=0.125, global_seed=777, use_triton=True, emb_state_mode="row_v_int8_m", allow_narrow_width=True
    )
    m_res.load_state_dict(saved_w)
    opt_res.load_state_dict(sd, strict_meta=True)
    for ids in inputs[5:]:
        m_res(ids).pow(2).mean().backward()
        opt_res.step()
        opt_res.zero_grad(set_to_none=True)
    torch.cuda.synchronize(gpu_device)

    for (n1, p1), (n2, p2) in zip(m_cont.named_parameters(), m_res.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.isfinite(p1.float()).all()
        v1 = p1.view(torch.uint8) if p1.dtype == torch.bfloat16 else p1
        v2 = p2.view(torch.uint8) if p2.dtype == torch.bfloat16 else p2
        assert torch.equal(v1, v2), n1

    peak_gib = float(torch.cuda.max_memory_allocated(gpu_device)) / float(1024**3)
    assert peak_gib < 4.0, f"GPU test VRAM {peak_gib:.3f} GiB exceeded 4.0 GiB cap"
    assert_kernel_spills(
        (_muon_int8_momentum_prepare_kernel, _muon_bf16_sr_writeback_kernel),
        "decoupled_zipsr_dion_gpu",
    )
