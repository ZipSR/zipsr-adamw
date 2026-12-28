# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Integration tests for Split-Pass async dual-stream `MoeExpertPager` (`U1`)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.runtime_hooks import clear_layer_pager, set_layer_pager
from zipsr_adamw.distributed import ColdMmapExpertStore, MoeExpertPager, SlotFence
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.sync.expert_slot_guard import validate_expert_slot_sync_header


class _TwoLayerMoE(nn.Module):
    def __init__(self, num_experts: int = 8, dim: int = 16) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict({"experts": nn.ParameterList([nn.Parameter(torch.randn(num_experts, dim, dim) * 0.1)])})
                for _ in range(2)
            ]
        )

    def expert_weight(self, idx: int) -> nn.Parameter:
        md = self.layers[idx]
        assert isinstance(md, nn.ModuleDict)
        pl = md["experts"]
        assert isinstance(pl, nn.ParameterList)
        return pl[0]


def _eager_moe_linear(x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y = torch.zeros((x.shape[0], w.shape[1]), dtype=x.dtype, device=x.device)
    for k in range(topk_ids.shape[1]):
        yk = torch.zeros_like(y)
        for e in range(w.shape[0]):
            toks = torch.nonzero(topk_ids[:, k] == e, as_tuple=False).reshape(-1)
            if toks.numel() > 0:
                yk.index_copy_(0, toks, x.index_select(0, toks) @ w[e].t())
        y = y + topk_w[:, k : k + 1] * yk
    return y


def test_slot_fence_mutual_exclusion_and_layer_pager_conflict() -> None:
    fence = SlotFence(0)
    fence.acquire_h2d(0)
    with pytest.raises(AssertionError, match="conflict"):
        fence.acquire_h2d(1)
    with pytest.raises(AssertionError, match="conflict"):
        fence.transition_to_compute(1)
    fence.transition_to_compute(0)
    fence.release()
    fence.acquire_h2d(1)

    with pytest.raises(NotImplementedError, match="reserved"):
        ColdMmapExpertStore("/tmp/unused.mmap")

    model = _TwoLayerMoE()
    sentinel = object()
    set_layer_pager(model, sentinel)
    try:
        with pytest.raises(ValueError, match="LayerPagedZipSR"):
            MoeExpertPager(model)
    finally:
        clear_layer_pager(model, expected=sentinel)


def test_split_pass_exact_parity_prefetch_and_grad_accum_reduction() -> None:
    torch.manual_seed(7)
    model = _TwoLayerMoE(num_experts=16, dim=16)
    params = [(f"layers.{i}.experts", model.expert_weight(i)) for i in range(2)]
    pager = MoeExpertPager(model, moe_params=params, hot_expert_slots_per_layer=2, grad_accum_steps=1)
    try:
        x = torch.randn(4, 16, requires_grad=True)
        tk0 = torch.tensor([[0, 5], [2, 6], [5, 7], [0, 2]], dtype=torch.int64)
        tw0 = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.8, 0.2]], dtype=torch.float32)
        y_paged = pager.forward_layer(1, pager.forward_layer(0, x, tk0, tw0), tk0, tw0)
        y_ref = _eager_moe_linear(
            _eager_moe_linear(x, tk0, tw0, model.expert_weight(0)), tk0, tw0, model.expert_weight(1)
        )
        assert torch.allclose(y_paged, y_ref, atol=1e-6, rtol=0.0)
        y_paged.sum().backward()
        tel1 = pager.report_transfer_telemetry()
        assert tel1["prefetch_hit_rate"] == 100.0
        assert tel1["prefetch_misses"] == 0
        assert tel1["cold_skipped"] > 0

        # Naive grad_accum=1 repeated 4 microbatches vs wide accum window (grad_accum=4)
        m_naive = _TwoLayerMoE(16, 16)
        m_wide = _TwoLayerMoE(16, 16)
        m_wide.load_state_dict(m_naive.state_dict())
        opt_naive = ZipSRAdamW(m_naive, lr=1e-2, weight_decay=0.0, expert_chunked_3d=True, lazy_expert_step=True, use_triton=False, quiet_startup_summary=True)
        opt_wide = ZipSRAdamW(m_wide, lr=1e-2, weight_decay=0.0, expert_chunked_3d=True, lazy_expert_step=True, use_triton=False, quiet_startup_summary=True)
        pager_naive = MoeExpertPager(m_naive, hot_expert_slots_per_layer=0, grad_accum_steps=1)
        pager_wide = MoeExpertPager(m_wide, hot_expert_slots_per_layer=0, grad_accum_steps=4)
        try:
            for _ in range(4):
                xm = torch.randn(4, 16, requires_grad=True)
                pager_naive.forward_layer(1, pager_naive.forward_layer(0, xm, tk0, tw0), tk0, tw0).sum().backward()
                pager_naive.step_experts(opt_naive)
            pager_wide.begin_accum_window(4)
            for _ in range(4):
                xm = torch.randn(4, 16, requires_grad=True)
                pager_wide.forward_layer(1, pager_wide.forward_layer(0, xm, tk0, tw0), tk0, tw0).sum().backward()
            pager_wide.end_accum_window(writeback=False)
            pager_wide.step_experts(opt_wide)
            b_naive = pager_naive.report_transfer_telemetry()["total_transfer_bytes"]
            b_wide = pager_wide.report_transfer_telemetry()["total_transfer_bytes"]
            assert b_naive / max(1, b_wide) >= 3.0
        finally:
            pager_naive.close()
            pager_wide.close()

        # End-to-end U4 expert slot sync guard + U2 host-slab lazy flush idempotency
        pager.step_lazy_schedule(0, [0, 2, 5], lr=1e-2, wd=0.1)
        assert pager.has_pending_lazy_experts()
        with pytest.raises(ValueError, match="Refusing unsynced lazy experts"):
            validate_expert_slot_sync_header(pager.export_slot_sync_guards())
        flushed = pager.flush_lazy_experts()
        assert flushed > 0
        snap = pager.host_weights[model.expert_weight(0)].clone()
        assert pager.flush_lazy_experts() == 0
        assert torch.equal(pager.host_weights[model.expert_weight(0)], snap)
        meta = validate_expert_slot_sync_header(pager.export_slot_sync_guards())
        assert "expert_slot_table_hash" in meta
    finally:
        pager.close()


@pytest.mark.parametrize("grad_accum", [1, 4])
def test_moe_expert_pager_multistep_zipsr_adamw_parity(grad_accum: int) -> None:
    torch.manual_seed(19)
    m_paged = _TwoLayerMoE(num_experts=16, dim=16)
    m_ref = _TwoLayerMoE(num_experts=16, dim=16)
    m_ref.load_state_dict(m_paged.state_dict())
    init_ws = [m_paged.expert_weight(li).detach().clone() for li in range(2)]
    opt_p = ZipSRAdamW(
        m_paged, lr=5e-3, weight_decay=0.0, expert_chunked_3d=True,
        lazy_expert_step=True, global_seed=42, use_triton=False, quiet_startup_summary=True,
    )
    opt_r = ZipSRAdamW(
        m_ref, lr=5e-3, weight_decay=0.0, expert_chunked_3d=True,
        lazy_expert_step=True, global_seed=42, use_triton=False, quiet_startup_summary=True,
    )
    # Hot slots=2 (experts 0, 1); active={0 (hit), 2, 5, 6, 7 (misses)}; cold={1, 3, 4, 8..15}
    pager = MoeExpertPager(m_paged, hot_expert_slots_per_layer=2, grad_accum_steps=grad_accum)
    try:
        tk = torch.tensor([[0, 5], [2, 6], [5, 7], [0, 2]], dtype=torch.int64)
        tw = torch.tensor([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3], [0.8, 0.2]], dtype=torch.float32)
        active_ids = [0, 2, 5, 6, 7]
        cold_ids = [1, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15]
        for _step in range(2):
            if grad_accum > 1:
                pager.begin_accum_window(grad_accum)
            opt_r.zero_grad(set_to_none=True)
            for _mb in range(grad_accum):
                x = torch.randn(4, 16)
                yp = pager.forward_layer(1, pager.forward_layer(0, x.clone().requires_grad_(True), tk, tw), tk, tw)
                yp.sum().backward()
                yr = _eager_moe_linear(_eager_moe_linear(x, tk, tw, m_ref.expert_weight(0)), tk, tw, m_ref.expert_weight(1))
                yr.sum().backward()
            if grad_accum > 1:
                pager.end_accum_window(writeback=False)
            updated = pager.step_experts(opt_p)
            assert updated == 2 * len(active_ids)
            opt_r.step()
        tel = pager.report_transfer_telemetry()
        assert tel["prefetch_hit_rate"] == 100.0 and tel["prefetch_misses"] == 0
        for li in range(2):
            hw = pager.host_weights[m_paged.expert_weight(li)]
            assert torch.allclose(hw, m_ref.expert_weight(li).detach(), atol=1e-6, rtol=0.0)
            for e in active_ids:
                assert not torch.equal(hw[e], init_ws[li][e])
            assert torch.allclose(pager.layers[li]["hot_pool"][0], hw[0], atol=0.0, rtol=0.0)
            for e in cold_ids:
                assert torch.equal(hw[e], init_ws[li][e])
    finally:
        pager.close()
