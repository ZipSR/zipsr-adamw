# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative regression tests for runtime presets, host DMA leases, unfreeze boundaries, and planner dtype accuracy."""
from __future__ import annotations

import gc
import warnings
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw import build_zipsr_adamw, build_zipsr_preset, enable_fast_full_ft
from zipsr_adamw.runtime.builder import unfreeze_module_for_zipsr
from zipsr_adamw.runtime.host_dma import HostMemoryBudget, allocate_aligned_host_tensor
from zipsr_adamw.runtime.memory_planner import plan_memory

SEED_BASE = 4201


class _MultiLayerNet(nn.Module):
    def __init__(self, n_layers: int = 12, dim: int = 32) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _PlannerToyLM(nn.Module):
    def __init__(self, *, dtype: torch.dtype, vocab: int = 256, dim: int = 128) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim).to(dtype=dtype)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm": nn.LayerNorm(dim).to(dtype=dtype),
                        "proj1": nn.Linear(dim, dim, bias=True).to(dtype=dtype),
                        "proj2": nn.Linear(dim, dim, bias=False).to(dtype=dtype),
                    }
                )
                for _ in range(2)
            ]
        )
        self.final_norm = nn.LayerNorm(dim).to(dtype=dtype)
        self.lm_head = nn.Linear(dim, vocab, bias=False).to(dtype=dtype)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(ids)
        for blk in self.layers:
            assert isinstance(blk, nn.ModuleDict)
            x = x + blk["proj2"](blk["proj1"](blk["norm"](x)))
        return self.lm_head(self.final_norm(x))


def _actual_weight_bytes(model: nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += int(p.numel() * p.element_size())
    return total


def _actual_state_bytes(state_map: dict[Any, Any]) -> int:
    seen: set[int] = set()
    total = 0
    for entry in state_map.values():
        if not isinstance(entry, dict):
            continue
        for val in entry.values():
            if isinstance(val, torch.Tensor) and id(val) not in seen:
                seen.add(id(val))
                total += int(val.numel() * val.element_size())
    return total


def test_enable_fast_full_ft_anchor_decay_override_and_conflict() -> None:
    """RUNTIME-02: explicit anchor_decay overrides preset default; conflicting anchor_kwargs fails closed."""
    torch.manual_seed(SEED_BASE)
    for preset_name in ("sft_low_forget", "moe_agent_posttrain"):
        m = nn.Sequential(nn.Linear(32, 32, bias=False))
        bundle = enable_fast_full_ft(
            m,
            lr=1e-3,
            preset=preset_name,
            anchor_decay=0.123,
            use_liger=False,
            pin_memory=False,
            use_triton=False,
            log_grouping_summary=False,
        )
        try:
            assert bundle.anchor is not None
            assert bundle.anchor.anchor_decay == pytest.approx(0.123)
        finally:
            bundle.detach()

    # Preset default remains 0.01 when anchor_decay is omitted on moe_agent_posttrain.
    m_def = nn.Sequential(nn.Linear(32, 32, bias=False))
    b_def = enable_fast_full_ft(
        m_def,
        lr=1e-3,
        preset="moe_agent_posttrain",
        use_liger=False,
        pin_memory=False,
        use_triton=False,
        log_grouping_summary=False,
    )
    try:
        assert b_def.anchor is not None
        assert b_def.anchor.anchor_decay == pytest.approx(0.01)
    finally:
        b_def.detach()

    # Negative: conflicting anchor_decay and anchor_kwargs["anchor_decay"] must raise ValueError.
    m_bad = nn.Sequential(nn.Linear(32, 32, bias=False))
    with pytest.raises(ValueError, match="Conflicting anchor_decay"):
        enable_fast_full_ft(
            m_bad,
            lr=1e-3,
            anchor_decay=0.1,
            anchor_kwargs={"anchor_decay": 0.2},
            use_liger=False,
            pin_memory=False,
            use_triton=False,
            log_grouping_summary=False,
        )


def test_allocate_aligned_host_tensor_auto_releases_budget_and_enforces_cap() -> None:
    """RUNTIME-03: weakref finalizer releases leases across raw+aligned; live holders still enforce cap."""
    torch.manual_seed(SEED_BASE + 1)
    budget = HostMemoryBudget(hard_limit_bytes=12000)
    src = torch.randn(32, 32, dtype=torch.float32)  # 4096 B -> alloc_bytes = 8192 B

    # Positive: 10 sequential allocate + del + gc cycles stay within 12000 B and drain to 0.
    for _ in range(10):
        aligned, raw = allocate_aligned_host_tensor(src, budget=budget, owner="cycle")
        assert aligned.data_ptr() % 4096 == 0
        assert budget.live_bytes == 8192
        del raw
        gc.collect()
        # Dropping raw while aligned view still lives must keep budget reserved.
        assert budget.live_bytes == 8192
        del aligned
        gc.collect()
        assert budget.live_bytes == 0
        assert budget.snapshot()["active_leases"] == 0

    # Negative: holding two live tensors simultaneously (> 12000 B) raises MemoryError with 0 leak.
    held_a, held_raw = allocate_aligned_host_tensor(src, budget=budget, owner="live")
    assert budget.live_bytes == 8192
    with pytest.raises(MemoryError, match="HostMemoryBudget refused"):
        allocate_aligned_host_tensor(src, budget=budget, owner="overflow")
    assert budget.live_bytes == 8192
    assert budget.snapshot()["active_leases"] == 1
    del held_a, held_raw
    gc.collect()
    assert budget.live_bytes == 0
    assert budget.snapshot()["active_leases"] == 0


def test_unfreeze_module_prefix_enforces_dot_boundary() -> None:
    """RUNTIME-04: 'layers.1' only unfreezes layers.1.*, never layers.10 or layers.11."""
    torch.manual_seed(SEED_BASE + 2)
    model = _MultiLayerNet(n_layers=12, dim=32)
    for p in model.parameters():
        p.requires_grad_(False)
    model.layers[0].weight.requires_grad_(True)
    bundle = build_zipsr_adamw(
        model, lr=1e-3, cast_2d_to_bf16=False, use_triton=False, log_grouping_summary=False
    )

    appended = unfreeze_module_for_zipsr(model, "layers.1", bundle.optimizer, cast_2d_to_bf16=False)
    assert len(appended) == 1
    assert model.layers[1].weight.requires_grad is True
    # Negative: layers.10 and layers.11 must remain frozen and outside optimizer param_groups.
    opt_param_ids = {id(p) for g in bundle.optimizer.param_groups for p in g["params"]}
    assert id(model.layers[1].weight) in opt_param_ids
    for idx in (10, 11):
        assert model.layers[idx].weight.requires_grad is False
        assert id(model.layers[idx].weight) not in opt_param_ids

    # Trailing-dot prefix still unfreezes exact submodule only.
    appended2 = unfreeze_module_for_zipsr(model, "layers.2.", bundle.optimizer, cast_2d_to_bf16=False)
    assert len(appended2) == 1
    assert model.layers[2].weight.requires_grad is True
    assert model.layers[3].weight.requires_grad is False
    # Empty prefix matches nothing.
    assert unfreeze_module_for_zipsr(model, "", bundle.optimizer, cast_2d_to_bf16=False) == []


def test_presets_register_ema_plugin_consistently() -> None:
    """RUNTIME-12: diffusion_flow and resident enable_fast_full_ft register EMA as optimizer plugin."""
    torch.manual_seed(SEED_BASE + 3)
    m = nn.Sequential(nn.Linear(32, 32, bias=False))
    bundle = build_zipsr_preset(
        m,
        "diffusion_flow",
        lr=1e-2,
        cast_2d_to_bf16=False,
        ema_kwargs={"update_every": 1, "async_cpu_thread": False},
        use_triton=False,
        log_grouping_summary=False,
    )
    try:
        assert bundle.ema is not None
        assert bundle.ema.name in bundle.optimizer._plugins
        before = {k: v.clone() for k, v in bundle.ema._shadows.items()}
        x = torch.randn(4, 32)
        m(x).pow(2).mean().backward()
        bundle.optimizer.step()
        bundle.ema.wait()
        assert bundle.ema.call_count == 1
        assert bundle.ema.num_updates == 1
        assert any(not torch.equal(before[k], bundle.ema._shadows[k]) for k in before)
    finally:
        if bundle.ema is not None:
            bundle.ema.close()

    # Negative: enable_ema=False leaves bundle.ema as None and registers no EMA plugin.
    m_off = nn.Sequential(nn.Linear(32, 32, bias=False))
    b_off = build_zipsr_preset(
        m_off,
        "diffusion_flow",
        lr=1e-2,
        enable_ema=False,
        cast_2d_to_bf16=False,
        use_triton=False,
        log_grouping_summary=False,
    )
    assert b_off.ema is None
    assert "host_polyak_ema" not in b_off.optimizer._plugins


def test_memory_planner_matches_post_build_dtypes_for_bf16_and_fp32_models() -> None:
    """RUNTIME-15/16: planner accounts for cast_2d_to_bf16 and promote_dtypes within < 2% error."""
    torch.manual_seed(SEED_BASE + 4)
    for init_dt in (torch.bfloat16, torch.float32):
        for mode in ("bf16_sr_noeco", "bf16_int8_kahan"):
            model = _PlannerToyLM(dtype=init_dt)
            plan = plan_memory(
                model,
                optimizer="zipsr_adamw",
                mode=mode,
                cast_2d_to_bf16=True,
                promote_dtypes=True,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                bundle = build_zipsr_adamw(
                    model,
                    lr=1e-3,
                    mode=mode,
                    cast_2d_to_bf16=True,
                    use_triton=False,
                    log_grouping_summary=False,
                )
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            bundle.optimizer.step()
            act_w = _actual_weight_bytes(model)
            act_s = _actual_state_bytes(bundle.optimizer.state)
            w_err = abs(plan.static_weight_bytes - act_w) / float(act_w)
            s_err = abs(plan.static_optimizer_state_bytes - act_s) / float(act_s)
            assert w_err < 0.02, f"{init_dt}/{mode}: weight pred={plan.static_weight_bytes} vs act={act_w}"
            assert s_err < 0.02, f"{init_dt}/{mode}: state pred={plan.static_optimizer_state_bytes} vs act={act_s}"

    # Positive (auto_plan wiring): enable_fast_full_ft(auto_plan=True) passes post-build dtype policy.
    m_auto = _PlannerToyLM(dtype=torch.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ft_b = enable_fast_full_ft(
            m_auto,
            lr=1e-3,
            auto_plan=True,
            use_liger=False,
            auto_chunked_ce=False,
            use_triton=False,
            log_grouping_summary=False,
        )
    assert ft_b.memory_plan is not None
    assert abs(ft_b.memory_plan.static_weight_bytes - _actual_weight_bytes(m_auto)) / float(_actual_weight_bytes(m_auto)) < 0.02
    ft_b.detach()

    # Negative: cast_2d_to_bf16=False keeps FP32 2D weights at 4 B/param (strictly larger than BF16 cast).
    m_fp32_cast = _PlannerToyLM(dtype=torch.float32)
    m_fp32_keep = _PlannerToyLM(dtype=torch.float32)
    p_cast = plan_memory(m_fp32_cast, mode="bf16_sr_noeco", cast_2d_to_bf16=True, promote_dtypes=True)
    p_keep = plan_memory(m_fp32_keep, mode="bf16_sr_noeco", cast_2d_to_bf16=False, promote_dtypes=True)
    assert p_keep.static_weight_bytes > p_cast.static_weight_bytes
    b_keep = build_zipsr_adamw(
        m_fp32_keep, lr=1e-3, mode="bf16_sr_noeco",
        cast_2d_to_bf16=False, use_triton=False, log_grouping_summary=False,
    )
    assert p_keep.static_weight_bytes == _actual_weight_bytes(m_fp32_keep)
    assert b_keep.optimizer is not None


def test_readme_documents_build_zipsr_adamw_bf16_cast_contract() -> None:
    """INFRA-03: README warns about default BF16 cast; autocast and cast_2d_to_bf16=False both forward."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "torch.amp.autocast" in readme
    assert "cast_2d_to_bf16=False" in readme

    torch.manual_seed(SEED_BASE + 5)
    m_auto = _PlannerToyLM(dtype=torch.float32)
    with pytest.warns(UserWarning, match="cast_2d_to_bf16=False"):
        build_zipsr_adamw(m_auto, lr=1e-3, use_triton=False, log_grouping_summary=False)
    ids = torch.randint(0, 256, (2, 8))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_auto = m_auto(ids)
    assert torch.isfinite(out_auto).all()

    m_fp32 = _PlannerToyLM(dtype=torch.float32)
    build_zipsr_adamw(
        m_fp32, lr=1e-3, cast_2d_to_bf16=False, use_triton=False, log_grouping_summary=False
    )
    out_fp32 = m_fp32(ids)
    assert torch.isfinite(out_fp32).all()
