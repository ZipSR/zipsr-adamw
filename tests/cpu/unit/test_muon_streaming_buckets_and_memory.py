# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""CPU unit tests for streaming bucketed Muon orthogonalization and memory estimates."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.grad_source import resolve_param_grad
from zipsr_adamw.core.primitives import unwrap_local
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory


class _MultiBlockNet(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 64)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(64, 128, bias=False).to(dtype=dtype),
                    nn.Linear(128, 64, bias=False).to(dtype=dtype),
                )
                for _ in range(4)
            ]
        )
        self.norm = nn.LayerNorm(64)


def _assign_grads(model: nn.Module, seed: int, *, use_main_grad: bool = False) -> None:
    gen = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        g = (torch.randn(p.shape, generator=gen) * 0.05).to(dtype=p.dtype)
        if use_main_grad:
            p.main_grad = g  # type: ignore[attr-defined]
            p.grad = None
        else:
            p.grad = g


@torch.no_grad()
def _run_legacy_full_materialized_step(opt: MuonWithZipSRAux) -> None:
    prepared: list[tuple[Any, ...]] = []
    for g in opt._muon_groups:
        lr, wd = float(g["lr"]), float(g.get("weight_decay", 0.0))
        mom, nesterov = float(g.get("momentum", 0.95)), bool(g.get("nesterov", True))
        for idx, p in enumerate(g["params"]):
            grad = resolve_param_grad(p, use_main_grad=opt.use_main_grad)
            if grad is None or (lr == 0.0 and wd == 0.0):
                continue
            p_loc, g_loc = unwrap_local(p), unwrap_local(grad.detach())
            eff_lr = opt._compute_eff_lr(lr, int(p.shape[0]), int(p.shape[1]))
            upd_in, step_num = (
                opt._prepare_int8_momentum(p, g_loc, mom, nesterov)
                if opt.muon_momentum_mode == "int8_block128"
                else opt._prepare_fp32_momentum(p, g_loc, mom, nesterov)
            )
            prepared.append((g, idx, p, p_loc, upd_in, step_num, lr, wd, eff_lr))
    opt._asm.begin_step(opt._muon_groups, prepared)
    prepared = opt._ortho_and_normuon(prepared)
    opt._asm.zero_written_slots(prepared)
    for item in prepared:
        opt._writeback_entry(*item)
    opt._asm.sync_all_reduce()
    if opt.aux_optimizer is not None:
        opt.aux_optimizer.step()


@pytest.mark.parametrize("ortho_method", ["polar_express", "ns5"])
@pytest.mark.parametrize("momentum_mode", ["int8_block128", "fp32"])
@pytest.mark.parametrize("use_asm", [False, True])
def test_streaming_buckets_bit_exact_with_full_materialized_ref(
    ortho_method: str, momentum_mode: str, use_asm: bool
) -> None:
    torch.manual_seed(17)
    m_ref, m_big, m_stream = _MultiBlockNet(), _MultiBlockNet(), _MultiBlockNet()
    m_big.load_state_dict(m_ref.state_dict())
    m_stream.load_state_dict(m_ref.state_dict())

    kw = dict(
        muon_lr=0.02,
        aux_lr=1e-3,
        muon_momentum_mode=momentum_mode,
        muon_weight_mode="bf16_sr",
        ortho_method=ortho_method,
        use_triton=False,
    )
    opt_ref = MuonWithZipSRAux(m_ref, max_ortho_bucket_bytes=16 * 1024, max_ortho_batch=2, **kw)
    opt_big = MuonWithZipSRAux(m_big, max_ortho_bucket_bytes=128 * 1024 * 1024, max_ortho_batch=16, **kw)
    opt_str = MuonWithZipSRAux(m_stream, max_ortho_bucket_bytes=16 * 1024, max_ortho_batch=2, **kw)
    if use_asm:
        for opt in (opt_ref, opt_big, opt_str):
            opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)

    for step_idx in range(3):
        seed = 100 + step_idx
        for m in (m_ref, m_big, m_stream):
            _assign_grads(m, seed)
        _run_legacy_full_materialized_step(opt_ref)
        opt_big.step()
        opt_str.step()

    for (_, pr), (_, pb), (_, ps) in zip(
        m_ref.named_parameters(), m_big.named_parameters(), m_stream.named_parameters(), strict=True
    ):
        assert torch.equal(pr, ps)
        if ortho_method == "ns5":
            assert torch.equal(pb, ps)


def test_streaming_asm_single_all_reduce_and_step_num_per_step() -> None:
    torch.manual_seed(29)
    net = _MultiBlockNet()
    opt = MuonWithZipSRAux(
        net,
        muon_lr=0.02,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        ortho_method="polar_express",
        max_ortho_bucket_bytes=16 * 1024,
        max_ortho_batch=1,
        use_triton=False,
    )
    opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
    sync_calls = 0
    orig_sync = opt._asm.sync_all_reduce

    def _counted_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1
        orig_sync()

    opt._asm.sync_all_reduce = _counted_sync  # type: ignore[method-assign]

    bucket_calls = 0
    orig_bucket = opt._step_muon_bucket

    def _counted_bucket(chunk: list[tuple[Any, ...]]) -> None:
        nonlocal bucket_calls
        bucket_calls += 1
        orig_bucket(chunk)

    opt._step_muon_bucket = _counted_bucket  # type: ignore[method-assign]

    # Step 1 (cold start): refresh_stale syncs once + final sync once; step_num == 1.
    _assign_grads(net, 201)
    opt.step()
    assert bucket_calls == 8
    assert opt._asm.step_num == 1
    assert sync_calls == 2

    # Warm steps: strictly 1 all_reduce and +1 step_num despite 8 streaming buckets.
    for s in (2, 3):
        sync_calls = 0
        bucket_calls = 0
        _assign_grads(net, 200 + s)
        opt.step()
        assert bucket_calls == 8
        assert opt._asm.step_num == s
        assert sync_calls == 1


def test_free_grad_in_step_default_and_use_main_grad_exemption() -> None:
    torch.manual_seed(37)
    m_def, m_free, m_mg = _MultiBlockNet(), _MultiBlockNet(), _MultiBlockNet()
    m_free.load_state_dict(m_def.state_dict())
    m_mg.load_state_dict(m_def.state_dict())

    opt_def = MuonWithZipSRAux(m_def, muon_lr=0.02, muon_weight_mode="bf16_sr", use_triton=False)
    opt_free = MuonWithZipSRAux(
        m_free,
        muon_lr=0.02,
        muon_weight_mode="bf16_sr",
        use_triton=False,
        aux_kwargs={"free_grad_in_step": True},
    )
    opt_mg = MuonWithZipSRAux(
        m_mg,
        muon_lr=0.02,
        muon_weight_mode="bf16_sr",
        use_triton=False,
        aux_kwargs={"use_main_grad": True, "free_grad_in_step": True},
    )
    assert opt_def.free_grad_in_step is False
    assert opt_free.free_grad_in_step is True
    assert opt_mg.use_main_grad is True and opt_mg.free_grad_in_step is True

    _assign_grads(m_def, 301)
    _assign_grads(m_free, 301)
    _assign_grads(m_mg, 301, use_main_grad=True)
    mg_saved = {id(p): p.main_grad.clone() for p in m_mg.parameters()}  # type: ignore[attr-defined]

    opt_def.step()
    opt_free.step()
    opt_mg.step()

    muon_ids_def = {id(p) for g in opt_def._muon_groups for p in g["params"]}
    muon_ids_free = {id(p) for g in opt_free._muon_groups for p in g["params"]}
    muon_ids_mg = {id(p) for g in opt_mg._muon_groups for p in g["params"]}
    assert all(p.grad is not None for p in m_def.parameters() if id(p) in muon_ids_def)
    assert all(p.grad is None for p in m_free.parameters() if id(p) in muon_ids_free)
    for p in m_mg.parameters():
        if id(p) in muon_ids_mg:
            assert p.main_grad is not None and torch.equal(p.main_grad, mg_saved[id(p)])  # type: ignore[attr-defined]
            assert p.grad is None

    for (_, pd), (_, pf), (_, pm) in zip(
        m_def.named_parameters(), m_free.named_parameters(), m_mg.named_parameters(), strict=True
    ):
        assert torch.equal(pd, pf)
        assert torch.equal(pd, pm)

    with pytest.raises(TypeError, match="free_grad_in_step"):
        MuonWithZipSRAux(_MultiBlockNet(), aux_kwargs={"free_grad_in_step": "yes"}, use_triton=False)


def test_plan_memory_muon_streaming_transient_estimate_capped() -> None:
    # ~6.25B 2D trunk params (32 layers * ~195.3M params) -> ~12.5 GiB full BF16 buffer
    entries = [
        TensorMemoryEntry("model.embed_tokens.weight", (128256, 4096), "bfloat16", "emb"),
    ]
    for i in range(32):
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.mlp.gate_proj.weight", (14336, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        )
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.mlp.up_proj.weight", (14336, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        )
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.mlp.down_proj.weight", (4096, 14336), "bfloat16", "trunk_2d", layer_idx=i)
        )
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.self_attn.q_proj.weight", (4096, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        )
    spec_7b = ModelMemorySpec(entries=tuple(entries), num_layers=32, hidden_size=4096, vocab_size=128256, label="7b")
    plan_def = plan_memory(spec_7b, optimizer="muon", muon_momentum_mode="int8_block128", muon_scale_dtype="e8m0")
    assert plan_def.breakdown["muon_ortho_transient"] == 128 * 1024 * 1024
    assert plan_def.breakdown["muon_ortho_transient"] <= 0.25 * (1024**3)

    plan_256 = plan_memory(
        spec_7b, optimizer="muon", muon_momentum_mode="int8_block128", max_ortho_bucket_bytes=256 * 1024 * 1024
    )
    assert plan_256.breakdown["muon_ortho_transient"] == 256 * 1024 * 1024

    # Tiny model uses total_2d_bf16_bytes (< bucket cap).
    tiny_spec = ModelMemorySpec(
        entries=(TensorMemoryEntry("layers.0.proj.weight", (64, 128), "bfloat16", "trunk_2d", layer_idx=0),),
        num_layers=1, hidden_size=128, vocab_size=32, label="tiny",
    )
    plan_tiny = plan_memory(tiny_spec, optimizer="muon")
    assert plan_tiny.breakdown["muon_ortho_transient"] == 64 * 128 * 2
