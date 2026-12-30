# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Regression tests for Dual-Engram B8 (step-0 grad/saddle) and B9 (worker-thread checkpoint)."""
from __future__ import annotations

import math
import threading
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from zipsr_adamw.integrations.engram.dual_engram import DualEngramTable
from zipsr_adamw.integrations.engram.dual_hooks import (
    DualEndEngramGate,
    EngramStepState,
    _active_hook_context,
    _resolve_engram_vec,
    _sanitize_neg_zero,
    attach_dual_engram_hooks,
    current_engram_context,
    engram_step_context,
)
from zipsr_adamw.integrations.engram.hash_slots import (
    build_nfkc_vocab_map,
    compute_engram_slots,
    dedup_engram_slots,
)


def test_b8_negzero_grad_step0_identity_and_nonzero_table_init() -> None:
    torch.manual_seed(42)

    # B8(b): IEEE-754 `t + 0.0` normalizes -0.0 -> +0.0 while keeping unit gradient at 0.0.
    t = torch.tensor([-0.0, 0.0, 1.5], dtype=torch.float32, requires_grad=True)
    y = _sanitize_neg_zero(t)
    assert math.copysign(1.0, float(y[0].item())) > 0.0
    assert not bool(torch.signbit(y[0]).item())
    y.sum().backward()
    assert t.grad is not None and torch.equal(t.grad, torch.ones_like(t))
    # Pre-fix negative control: torch.where zeroes out gradient at t == 0.0.
    t_old = torch.tensor([-0.0, 0.0, 1.5], dtype=torch.float32, requires_grad=True)
    torch.where(t_old == 0.0, torch.zeros_like(t_old), t_old).sum().backward()
    assert t_old.grad is not None and torch.equal(t_old.grad, torch.tensor([0.0, 0.0, 1.0]))

    # B8(a): Training step-0 gate_w==0 preserves exact +0.0 identity AND keeps gate_w autograd alive.
    gate = DualEndEngramGate(hidden_dim=16, engram_dim=8, dtype=torch.float32)
    h = torch.tensor([[-0.0, 1.5] + [0.25] * 14], dtype=torch.float32, requires_grad=True)
    e = torch.randn(1, 8, dtype=torch.float32)
    gate.train()
    out_tr = gate(h, e)
    assert torch.equal(out_tr, h)
    assert not bool(torch.signbit(out_tr[0, 0]).item())
    (out_tr * torch.linspace(1.0, 2.0, 16)).sum().backward()
    assert gate.gate_w.grad is not None and float(gate.gate_w.grad.abs().sum().item()) > 0.0

    # Eval / no_grad still short-circuits cleanly.
    gate.eval()
    assert gate(h.detach(), e) is not None and torch.equal(gate(h.detach(), e), h.detach())
    gate.train()
    with torch.no_grad():
        assert gate(h.detach(), e) is not None and torch.equal(gate(h.detach(), e), h.detach())

    # Backward compatibility: default init_std=0.0 stays exact zero; init_std>0.0 matches init_nonzero().
    t_zero = DualEngramTable(32, 8, optim_mode="lazy_row_v_nomom", slab_bytes=4096)
    assert float(t_zero.table.float().abs().sum().item()) == 0.0
    t_init_arg = DualEngramTable(32, 8, optim_mode="lazy_row_v_nomom", slab_bytes=4096, init_std=0.02, init_seed=42)
    t_init_fn = DualEngramTable(32, 8, optim_mode="lazy_row_v_nomom", slab_bytes=4096)
    t_init_fn.init_nonzero(seed=42, std=0.02, chunk_rows=10)
    assert float(t_init_arg.table.float().abs().sum().item()) > 0.0
    assert torch.equal(t_init_arg.table, t_init_fn.table)
    with pytest.raises(ValueError, match="init_std"):
        DualEngramTable(8, 8, slab_bytes=4096, init_std=-0.01)
    with pytest.raises(ValueError, match="std > 0.0"):
        t_zero.init_nonzero(seed=42, std=0.0)

    # Multi-step frozen-trunk training breaks the double-zero saddle point from step 0.
    in_g = DualEndEngramGate(16, 64, dtype=torch.float32)
    out_g = DualEndEngramGate(16, 64, dtype=torch.float32)
    opt = torch.optim.SGD([*in_g.parameters(), *out_g.parameters()], lr=0.1)
    nfkc = build_nfkc_vocab_map(["a", "b", "c", "d"], pad_to=16)
    seeds = torch.randint(-(1 << 60), (1 << 60), (8, 4), dtype=torch.int64)
    slots, valid = compute_engram_slots(torch.tensor([0, 1, 2, 3]), nfkc_map=nfkc, head_seeds=seeds)
    uniq, inv = dedup_engram_slots(slots, valid)
    tbl = DualEngramTable(int(uniq.max().item()) + 16, 8, slab_bytes=4096, init_std=0.02, init_seed=42)
    trunk = nn.Linear(16, 16, bias=False)
    for p in trunk.parameters():
        p.requires_grad_(False)
    before_tbl = tbl.table[uniq].clone()
    x = torch.randn(4, 16)
    target = torch.randn(4, 16)
    for _step in range(3):
        opt.zero_grad(set_to_none=True)
        pref = tbl.issue_prefetch(uniq)
        pref.requires_grad_(True)
        tbl._pending_gpu = pref
        _, rows = tbl.wait_prefetch()
        inv_d = inv.to(dtype=torch.int64)
        vec = (rows.index_select(0, inv_d.clamp_min(0).reshape(-1)).view(*inv_d.shape, rows.shape[-1]) * (inv_d >= 0).unsqueeze(-1)).reshape(4, -1)
        y_pred = out_g(trunk(in_g(x, vec)), vec)
        loss = torch.nn.functional.mse_loss(y_pred, target)
        loss.backward()
        if _step == 0:
            # At step 0 gate_w==0: dL/d(gate_w) is nonzero (unfreezing the gate) while dL/d(table)==0.
            assert in_g.gate_w.grad is not None and float(in_g.gate_w.grad.abs().sum().item()) > 0.0
            assert out_g.gate_w.grad is not None and float(out_g.gate_w.grad.abs().sum().item()) > 0.0
        else:
            assert pref.grad is not None and float(pref.grad.abs().sum().item()) > 0.0
        opt.step()
        if pref.grad is not None and float(pref.grad.abs().sum().item()) > 0.0:
            tbl.step_sparse_rows(uniq, pref.grad.float(), lr=0.05, wd=0.0, global_seed=42)
    assert float(in_g.gate_w.abs().sum().item()) > 0.0
    assert float(out_g.gate_w.abs().sum().item()) > 0.0
    assert not torch.equal(tbl.table[uniq], before_tbl)


def test_b9_worker_thread_checkpoint_recompute_0ulp_and_no_leak() -> None:
    torch.manual_seed(42)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _Mini(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(), _Block()])

    nfkc = build_nfkc_vocab_map(["a", "b", "c", "d"], pad_to=16)
    seeds = torch.randint(-(1 << 60), (1 << 60), (8, 4), dtype=torch.int64)
    slots, valid = compute_engram_slots(torch.tensor([0, 1, 2, 3]), nfkc_map=nfkc, head_seeds=seeds)
    uniq, inv = dedup_engram_slots(slots, valid)
    tbl = DualEngramTable(int(uniq.max().item()) + 16, 8, slab_bytes=4096, init_std=0.02, init_seed=42)

    model = _Mini()
    in_g = DualEndEngramGate(16, 64, dtype=torch.float32)
    out_g = DualEndEngramGate(16, 64, dtype=torch.float32)
    with torch.no_grad():
        in_g.gate_w.fill_(0.25)
        out_g.gate_w.fill_(0.25)

    handles = attach_dual_engram_hooks(model, in_g, out_g, in_layer_idx=0, out_layer_idx=1)
    try:
        # 1) Single-thread non-checkpointed reference run.
        x_ref = torch.randn(4, 16, requires_grad=True)
        pref_ref = tbl.issue_prefetch(uniq)
        pref_ref.requires_grad_(True)
        tbl._pending_gpu = pref_ref
        with engram_step_context(EngramStepState(engram_table=tbl, inv_map=inv)):
            y_ref = model.layers[1](model.layers[0](x_ref))
            y_ref.sum().backward()
        gx_ref = x_ref.grad.clone()  # type: ignore[union-attr]
        gt_ref = pref_ref.grad.clone()  # type: ignore[union-attr]
        gin_ref = in_g.gate_w.grad.clone()  # type: ignore[union-attr]
        gout_ref = out_g.gate_w.grad.clone()  # type: ignore[union-attr]

        # 2) Worker-thread recompute with ContextVar absent (simulates PyTorch CUDA autograd worker).
        model.zero_grad(set_to_none=True)
        in_g.zero_grad(set_to_none=True)
        out_g.zero_grad(set_to_none=True)
        x_wk = x_ref.detach().clone().requires_grad_(True)
        pref_wk = tbl.issue_prefetch(uniq)
        pref_wk.requires_grad_(True)
        tbl._pending_gpu = pref_wk
        obs: dict[str, Any] = {}
        err_box: list[BaseException] = []

        state = EngramStepState(engram_table=tbl, inv_map=inv)
        with engram_step_context(state):
            def _fwd(inp: torch.Tensor) -> torch.Tensor:
                return model.layers[1](model.layers[0](inp))

            y_wk = ckpt.checkpoint(_fwd, x_wk, use_reentrant=False)
            assert torch.equal(y_wk.detach(), y_ref.detach())

            # Sentinel check: grad-enabled reuse_cache MUST bypass `_resolved_vec`; no_grad reuses it.
            sentinel = torch.full((4, 64), 12345.0, dtype=torch.float32)
            state._resolved_vec = sentinel
            state.step_token_seq = 4
            with torch.no_grad():
                got_ng = _resolve_engram_vec(state, torch.device("cpu"), reuse_cache=True)
            assert got_ng is sentinel
            got_tr = _resolve_engram_vec(state, torch.device("cpu"), reuse_cache=True)
            assert got_tr is not sentinel

            def _worker_backward() -> None:
                try:
                    obs["ctxvar_is_none"] = current_engram_context() is None
                    obs["fallback_visible_grad_on"] = _active_hook_context() is state
                    with torch.no_grad():
                        obs["fallback_hidden_no_grad"] = _active_hook_context() is None
                    y_wk.sum().backward()
                except BaseException as exc:
                    err_box.append(exc)

            th = threading.Thread(target=_worker_backward)
            th.start()
            th.join(timeout=10.0)
            assert not th.is_alive()

        assert not err_box, f"Worker-thread checkpoint backward failed: {err_box[0]!r}"
        assert obs["ctxvar_is_none"] is True
        assert obs["fallback_visible_grad_on"] is True
        assert obs["fallback_hidden_no_grad"] is True
        assert torch.equal(x_wk.grad, gx_ref)  # type: ignore[arg-type]
        assert torch.equal(pref_wk.grad, gt_ref)  # type: ignore[arg-type]
        assert torch.equal(in_g.gate_w.grad, gin_ref)  # type: ignore[arg-type]
        assert torch.equal(out_g.gate_w.grad, gout_ref)  # type: ignore[arg-type]

        # 3) Pre-fix negative control: disabling worker fallback triggers CheckpointError in worker thread.
        import zipsr_adamw.integrations.engram.dual_hooks as dh_mod

        orig_peek = dh_mod._peek_fallback_context
        dh_mod._peek_fallback_context = lambda: None
        try:
            x_bad = x_ref.detach().clone().requires_grad_(True)
            pref_bad = tbl.issue_prefetch(uniq)
            pref_bad.requires_grad_(True)
            tbl._pending_gpu = pref_bad
            bad_err: list[BaseException] = []
            with engram_step_context(EngramStepState(engram_table=tbl, inv_map=inv)):
                y_bad = ckpt.checkpoint(lambda inp: model.layers[1](model.layers[0](inp)), x_bad, use_reentrant=False)

                def _worker_bad() -> None:
                    try:
                        y_bad.sum().backward()
                    except BaseException as exc:
                        bad_err.append(exc)

                th_bad = threading.Thread(target=_worker_bad)
                th_bad.start()
                th_bad.join(timeout=10.0)
            assert bad_err and isinstance(bad_err[0], ckpt.CheckpointError), f"Expected CheckpointError, got {bad_err!r}"
        finally:
            dh_mod._peek_fallback_context = orig_peek

        # 4) Zero leak after context exit: worker thread with grad enabled sees None.
        leak_obs: dict[str, bool] = {}

        def _after_exit() -> None:
            leak_obs["after_exit_none"] = _active_hook_context() is None

        th2 = threading.Thread(target=_after_exit)
        th2.start()
        th2.join(timeout=5.0)
        assert leak_obs["after_exit_none"] is True
    finally:
        for hd in handles:
            hd.remove()
