# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Integration tests for MoeExpertPager and LayerPagedZipSR lifecycle, safety, and parity."""
from __future__ import annotations

import functools
import gc
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from zipsr_adamw.distributed import LayerPagedZipSR, MoeExpertPager
from zipsr_adamw.distributed.layer_pager import estimate_megatrain_vs_zipsr_host_ram
from zipsr_adamw.distributed.layer_pager_hooks import _assert_no_ddp, _state_dict_to_host

SEED_BASE = 4201


class _TwoLayerMoE(nn.Module):
    def __init__(self, num_experts: int = 8, dim: int = 16, *, share: bool = False) -> None:
        super().__init__()
        w0 = nn.Parameter(torch.randn(num_experts, dim, dim) * 0.1)
        w1 = w0 if share else nn.Parameter(torch.randn(num_experts, dim, dim) * 0.1)
        self.layers = nn.ModuleList(
            [nn.ModuleDict({"experts": nn.ParameterList([w0])}), nn.ModuleDict({"experts": nn.ParameterList([w1])})]
        )

    def expert_weight(self, idx: int) -> nn.Parameter:
        md = self.layers[idx]
        assert isinstance(md, nn.ModuleDict)
        pl = md["experts"]
        assert isinstance(pl, nn.ParameterList)
        return pl[0]


class _TinyBlock(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.proj_in = nn.Linear(d, d, bias=False)
        self.proj_out = nn.Linear(d, d, bias=False)
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj_out(F.silu(self.proj_in(x)))


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d) for _ in range(n_layers)])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(idx)
        for layer in self.layers:
            x = layer(x)
        return x


def test_pager01_forward_error_resets_fence_and_recovers() -> None:
    torch.manual_seed(SEED_BASE)
    model = _TwoLayerMoE(num_experts=8, dim=16)
    pager = MoeExpertPager(model, hot_expert_slots_per_layer=0, use_pinned_mem=False)
    try:
        tk = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)
        tw = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        with pytest.raises((RuntimeError, ValueError)):
            pager.forward_layer(0, torch.randn(2, 999, requires_grad=True), tk, tw)
        assert all(f.state != "compute_read" for f in pager.fences)
        x = torch.randn(2, 16, requires_grad=True)
        pager.forward_layer(0, x, tk, tw).sum().backward()
        assert all(f.state == "idle" for f in pager.fences)
    finally:
        pager.close()


def test_pager02_shared_expert_param_accumulates_grads() -> None:
    torch.manual_seed(SEED_BASE + 1)
    model = _TwoLayerMoE(num_experts=4, dim=8, share=True)
    w_shared = model.expert_weight(0)
    pager = MoeExpertPager(
        model,
        moe_params=[("layers.0.experts", w_shared), ("layers.1.experts", w_shared)],
        hot_expert_slots_per_layer=0,
        use_pinned_mem=False,
    )
    try:
        x = torch.randn(2, 8, requires_grad=True)
        tk = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
        tw = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32)
        h = pager.forward_layer(0, x, tk, tw)
        y = pager.forward_layer(1, h, tk, tw)
        y.sum().backward()
        g0 = pager.layers[0]["window_grads"][0]
        g1 = pager.layers[1]["window_grads"][0]
        out = pager.materialize_expert_grads()
        assert torch.allclose(out[w_shared][0], g0 + g1, atol=1e-6, rtol=0.0)
        assert not torch.allclose(out[w_shared][0], g1, atol=1e-6, rtol=0.0)
    finally:
        pager.close()


def test_pager03_mutual_exclusion_between_pagers() -> None:
    torch.manual_seed(SEED_BASE + 2)
    m_moe = _TwoLayerMoE(num_experts=4, dim=16)
    orig_shape = tuple(m_moe.expert_weight(0).shape)
    mp = MoeExpertPager(m_moe, hot_expert_slots_per_layer=0, use_pinned_mem=False)
    try:
        with pytest.raises(RuntimeError, match="already has an active pager|owned"):
            LayerPagedZipSR(m_moe, layers=m_moe.layers, min_numel=128, pin_memory=False, use_triton=False)
        assert tuple(m_moe.expert_weight(0).shape) == orig_shape
    finally:
        mp.close()

    m_lm = _TinyLM(vocab=16, d=32, n_layers=2)
    lp = LayerPagedZipSR(m_lm, min_numel=128, pin_memory=False, use_triton=False)
    try:
        with pytest.raises(RuntimeError, match="already has an active pager"):
            LayerPagedZipSR(m_lm, min_numel=128, pin_memory=False, use_triton=False)
    finally:
        lp.close()


def test_pager04_05_nograd_eval_and_nonreentrant_checkpoint_no_leak() -> None:
    torch.manual_seed(SEED_BASE + 3)
    model = _TwoLayerMoE(num_experts=8, dim=16)
    pager = MoeExpertPager(model, hot_expert_slots_per_layer=0, use_pinned_mem=False)
    try:
        tk = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
        tw = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        with torch.no_grad():
            for _ in range(3):
                pager.forward_layer(0, torch.randn(2, 16), tk, tw)
        assert len(pager.layers[0]["active_stack"]) == 0
        assert all(f.state == "idle" for f in pager.fences)

        x_tr = torch.randn(2, 16, requires_grad=True)
        pager.forward_layer(0, x_tr, tk, tw).sum().backward()
        assert sorted(pager.layers[0]["window_grads"].keys()) == [0, 1]
        assert len(pager.layers[0]["active_stack"]) == 0

        for _ in range(5):
            xc = torch.randn(2, 16, requires_grad=True)
            out = checkpoint(lambda inp: pager.forward_layer(0, inp, tk, tw), xc, use_reentrant=False)
            out.sum().backward()
            gc.collect()
            assert len(pager.layers[0]["active_stack"]) == 0
    finally:
        pager.close()


def test_pager06_07_08_hf_gc_restore_host_ram_and_finite_budgets(tmp_path: Path) -> None:
    torch.manual_seed(SEED_BASE + 4)
    for orig_flag in (True, False):
        m = _TinyLM(vocab=16, d=32, n_layers=2)
        orig_funcs = []
        for lyr in m.layers:
            lyr.gradient_checkpointing = orig_flag
            orig_funcs.append(lyr._gradient_checkpointing_func)
        lp = LayerPagedZipSR(m, min_numel=128, pin_memory=False, use_triton=False)
        lp.close()
        for lyr, fn_ref in zip(m.layers, orig_funcs, strict=True):
            assert lyr.gradient_checkpointing is orig_flag
            assert lyr._gradient_checkpointing_func is fn_ref

    # PAGER-07: small embedding + large linear stack passes with emb_state_mode='fp32'.
    class _BigLinearSmallEmb(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(8, 16)
            self.layers = nn.ModuleList([nn.Linear(256, 256, bias=False) for _ in range(2)])

    mem_ok = tmp_path / "meminfo_tight"
    # Linear weights = 2*65536=131072 params * (2+1.0625)=401408 B; if mischarged 8 B/p = 1.31 MB.
    mem_ok.write_text("MemTotal:       1024 kB\nMemAvailable:   600 kB\n", encoding="utf-8")
    m_fit = _BigLinearSmallEmb()
    lp_fit = LayerPagedZipSR.for_consumer_gpu(
        m_fit, vram_gb=16.0, mode="bf16_sr_noeco", emb_state_mode="fp32",
        check_host_ram=True, meminfo_path=str(mem_ok), pin_memory=False, use_triton=False,
    )
    lp_fit.close()

    mem_bad = tmp_path / "meminfo_tiny"
    mem_bad.write_text("MemTotal:       1024 kB\nMemAvailable:   64 kB\n", encoding="utf-8")
    with pytest.raises(MemoryError, match="85%"):
        LayerPagedZipSR.for_consumer_gpu(
            _BigLinearSmallEmb(), vram_gb=16.0, mode="bf16_sr_noeco", emb_state_mode="fp32",
            check_host_ram=True, meminfo_path=str(mem_bad), pin_memory=False, use_triton=False,
        )

    # PAGER-08: NaN / +Inf / negative budgets rejected.
    for bad in (float("nan"), float("inf"), -1.0, 0.0):
        with pytest.raises(ValueError):
            estimate_megatrain_vs_zipsr_host_ram(bad)
        with pytest.raises(ValueError):
            estimate_megatrain_vs_zipsr_host_ram(1.0, host_ram_gb=bad)


def test_pager09_10_11_12_13_guards_reuse_slots_events_and_dirty_mask() -> None:
    torch.manual_seed(SEED_BASE + 5)
    # PAGER-09: DataParallel blocked by _assert_no_ddp.
    dp_cls = nn.DataParallel
    orig_dp = dp_cls.__init__

    class _FakeDP(dp_cls):  # type: ignore[misc]
        def __init__(self, mod: nn.Module) -> None:
            nn.Module.__init__(self)
            self.module = mod

    del orig_dp
    with pytest.raises(RuntimeError, match="DataParallel|_FakeDP"):
        _assert_no_ddp(_FakeDP(_TinyLM()))

    # PAGER-10: _state_dict_to_host reuses existing buffer pointer on matching shape/dtype.
    existing = {"exp_avg": torch.zeros(16, dtype=torch.float32)}
    ptr0 = int(existing["exp_avg"].data_ptr())
    reused = _state_dict_to_host({"exp_avg": torch.ones(16, dtype=torch.float32)}, use_pin_memory=False, existing=existing)
    assert int(reused["exp_avg"].data_ptr()) == ptr0
    grown = _state_dict_to_host({"exp_avg": torch.ones(32, dtype=torch.float32)}, use_pin_memory=False, existing=reused)
    assert int(grown["exp_avg"].numel()) == 32

    # PAGER-11: distinct staging slot indices per param inside a layer; O(1) slot cache + _orig_meta cleared on close.
    m_lp = _TinyLM(vocab=16, d=32, n_layers=2)
    lp = LayerPagedZipSR(m_lp, prefetch_depth=2, min_numel=128, pin_memory=False, use_triton=False)
    assert lp._slab_stride == 2
    assert lp._slab_pool.n_slots >= 4
    p0 = lp._layer_records[0].unique_params[0]
    assert lp._find_param_slot(p0) is not None
    lp.close()
    assert len(lp._orig_meta) == 0 and len(lp._param_slot_cache) == 0

    # PAGER-12 & PAGER-13: event sync before write_expert, dirty_mask cleared after flush, _closed guard.
    events: list[str] = []
    m_moe = _TwoLayerMoE(num_experts=4, dim=8)
    pager = MoeExpertPager(m_moe, hot_expert_slots_per_layer=0, use_pinned_mem=False)
    orig_write = pager.layers[0]["store"].write_expert

    class _SyncRec:
        def synchronize(self) -> None:
            events.append("sync")

    def _rec_write(e_id: int, data: torch.Tensor) -> None:
        events.append(f"write:{e_id}")
        orig_write(e_id, data)

    pager.layers[0]["store"].write_expert = _rec_write
    tk = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    tw = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    pager.forward_layer(0, torch.randn(2, 8, requires_grad=True), tk, tw).sum().backward()
    pager.layers[0]["prefetch_event"] = _SyncRec()
    w1 = pager.flush_dirty_experts(clear_grads=False)
    assert w1 == 0 or (events and events[0] == "sync")
    # Put expert 0 in hot_pool to verify dirty_mask clears after writeback so second flush writes 0.
    pager.layers[0]["hot_pool"][0] = pager.layers[0]["store"].read_expert(0).clone()
    pager.layers[0]["dirty_mask"] = 1
    events.clear()
    pager.layers[0]["prefetch_event"] = _SyncRec()
    assert pager.flush_dirty_experts(clear_grads=False) == 1
    assert events == ["sync", "write:0"]
    assert pager.flush_dirty_experts(clear_grads=False) == 0
    pager.close()
    with pytest.raises(RuntimeError, match="closed"):
        pager.forward_layer(0, torch.randn(2, 8), tk, tw)
    with pytest.raises(RuntimeError, match="closed"):
        pager.flush_dirty_experts()
