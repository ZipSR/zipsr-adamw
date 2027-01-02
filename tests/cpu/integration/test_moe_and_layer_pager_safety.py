# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Integration tests for LayerPagedZipSR lifecycle, safety, and parity."""
from __future__ import annotations
import functools
from pathlib import Path
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from zipsr_adamw.distributed import LayerPagedZipSR
from zipsr_adamw.distributed.layer_pager import estimate_megatrain_vs_zipsr_host_ram
from zipsr_adamw.distributed.layer_pager_hooks import _assert_no_ddp, _state_dict_to_host
SEED_BASE = 4201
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
def test_pager03_mutual_exclusion_between_pagers() -> None:
    m_lm = _TinyLM(vocab=16, d=32, n_layers=2)
    lp = LayerPagedZipSR(m_lm, min_numel=128, pin_memory=False, use_triton=False)
    try:
        with pytest.raises(RuntimeError, match="already has an active pager"):
            LayerPagedZipSR(m_lm, min_numel=128, pin_memory=False, use_triton=False)
    finally:
        lp.close()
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
    for bad in (float("nan"), float("inf"), -1.0, 0.0):
        with pytest.raises(ValueError):
            estimate_megatrain_vs_zipsr_host_ram(bad)
        with pytest.raises(ValueError):
            estimate_megatrain_vs_zipsr_host_ram(1.0, host_ram_gb=bad)
def test_pager09_10_11_guards_reuse_slots_and_cleanup() -> None:
    torch.manual_seed(SEED_BASE + 5)
    class _FakeDP(nn.DataParallel):  # type: ignore[misc]
        def __init__(self, mod: nn.Module) -> None:
            nn.Module.__init__(self)
            self.module = mod
    with pytest.raises(RuntimeError, match="DataParallel|_FakeDP"):
        _assert_no_ddp(_FakeDP(_TinyLM()))
    existing = {"exp_avg": torch.zeros(16, dtype=torch.float32)}
    ptr0 = int(existing["exp_avg"].data_ptr())
    reused = _state_dict_to_host({"exp_avg": torch.ones(16, dtype=torch.float32)}, use_pin_memory=False, existing=existing)
    assert int(reused["exp_avg"].data_ptr()) == ptr0
    grown = _state_dict_to_host({"exp_avg": torch.ones(32, dtype=torch.float32)}, use_pin_memory=False, existing=reused)
    assert int(grown["exp_avg"].numel()) == 32
    m_lp = _TinyLM(vocab=16, d=32, n_layers=2)
    lp = LayerPagedZipSR(m_lp, prefetch_depth=2, min_numel=128, pin_memory=False, use_triton=False)
    assert lp._slab_stride == 2 and lp._slab_pool.n_slots >= 4
    p0 = lp._layer_records[0].unique_params[0]
    assert lp._find_param_slot(p0) is not None
    lp.close()
    assert len(lp._orig_meta) == 0 and len(lp._param_slot_cache) == 0
