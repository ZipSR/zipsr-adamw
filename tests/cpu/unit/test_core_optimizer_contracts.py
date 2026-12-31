# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Semantic CPU regression tests for core optimizer contracts (`CORE-02..04,08,10,11,15,16`)."""
from __future__ import annotations

import copy
import warnings

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core import step_cpu_common
from zipsr_adamw.grouping import tag_zipsr_param_groups

SEED_BASE = 4201


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("key", ["lr", "eps", "weight_decay"])
def test_nonfinite_hparams_rejected_at_init_and_add_group(bad: float, key: str) -> None:
    p1 = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    kw: dict[str, object] = {"lr": 1e-3, "eps": 1e-8, "weight_decay": 0.0, "use_triton": False}
    kw[key] = bad
    with pytest.raises(ValueError):
        ZipSRAdamW([p1], **kw)  # type: ignore[arg-type]

    p2 = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p2], lr=1e-3, use_triton=False, warn_untagged_params=False)
    p3 = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    grp: dict[str, object] = {"params": [p3]}
    grp[key] = bad
    with pytest.raises(ValueError):
        opt.add_param_group(grp)


@pytest.mark.parametrize("bad_beta", [float("nan"), float("inf"), -0.1, 1.0])
def test_nonfinite_or_oob_betas_rejected(bad_beta: float) -> None:
    p = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        ZipSRAdamW([p], lr=1e-3, betas=(bad_beta, 0.999), use_triton=False)
    with pytest.raises(ValueError):
        ZipSRAdamW([p], lr=1e-3, betas=(0.9, bad_beta), use_triton=False)


def test_runtime_invalid_lr_warns_and_preserves_weights() -> None:
    prev = step_cpu_common._WARNED_INVALID_CPU_LR
    step_cpu_common._WARNED_INVALID_CPU_LR = False
    try:
        p = nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
        opt = ZipSRAdamW([p], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False)
        p.grad = torch.ones_like(p)
        before = p.detach().clone()
        opt.param_groups[0]["lr"] = float("nan")
        with pytest.warns(RuntimeWarning, match="invalid"):
            opt.step()
        assert torch.equal(p, before)
    finally:
        step_cpu_common._WARNED_INVALID_CPU_LR = prev


def test_non_capturable_tensor_lr_nonfinite_rejected() -> None:
    p = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        ZipSRAdamW([p], lr=torch.tensor(float("nan")), capturable=False, use_triton=False)


@pytest.mark.parametrize("unsupported", ["maximize", "amsgrad", "differentiable", "fused"])
def test_unsupported_adamw_group_options_rejected(unsupported: str) -> None:
    p = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    opt_ok = ZipSRAdamW([{"params": [p], unsupported: False}], lr=1e-3, use_triton=False, warn_untagged_params=False)
    assert len(opt_ok.param_groups) == 1
    with pytest.raises(ValueError, match=unsupported):
        ZipSRAdamW([{"params": [p], unsupported: True}], lr=1e-3, use_triton=False)
    p2 = nn.Parameter(torch.ones(8, 16, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match=unsupported):
        opt_ok.add_param_group({"params": [p2], unsupported: True})


def test_lazy_slot_table_state_dict_roundtrip_and_tamper_rejected() -> None:
    torch.manual_seed(SEED_BASE)
    w_init = torch.randn(8, 16, dtype=torch.float32)

    p_cont = nn.Parameter(w_init.clone())
    opt_cont = ZipSRAdamW([p_cont], lr=1e-2, use_triton=False, warn_untagged_params=False)
    e_cont = opt_cont.register_lazy_slot_table(p_cont, 8, policy="momentum_decay_only")

    p_res = nn.Parameter(w_init.clone())
    opt_res = ZipSRAdamW([p_res], lr=1e-2, use_triton=False, warn_untagged_params=False)
    opt_res.register_lazy_slot_table(p_res, 8, policy="momentum_decay_only")

    steps = [
        (torch.tensor([0, 3]), torch.randn(2, 16)),
        (torch.tensor([2, 3]), torch.randn(2, 16)),
        (torch.tensor([0, 5]), torch.randn(2, 16)),
        (torch.tensor([1, 3]), torch.randn(2, 16)),
    ]
    for _s_idx, (ids, gs) in enumerate(steps[:3]):
        opt_cont.step_sparse_slots(p_cont, ids, gs, lr=1e-2, wd=0.05)
        opt_res.step_sparse_slots(p_res, ids, gs, lr=1e-2, wd=0.05)
    sd = opt_res.state_dict()
    assert "zipsr_slot_tables" in sd
    opt_cont.flush_lazy_experts()
    opt_cont.step_sparse_slots(p_cont, steps[3][0], steps[3][1], lr=1e-2, wd=0.05)

    p_new = nn.Parameter(p_res.detach().clone())
    opt_new = ZipSRAdamW([p_new], lr=1e-2, use_triton=False, warn_untagged_params=False)
    e_new = opt_new.register_lazy_slot_table(p_new, 8, policy="momentum_decay_only")
    opt_new.load_state_dict(sd)
    assert float(e_new["m_state"].norm()) > 0.0
    opt_new.step_sparse_slots(p_new, steps[3][0], steps[3][1], lr=1e-2, wd=0.05)

    assert torch.equal(e_new["m_state"], e_cont["m_state"])
    assert torch.equal(e_new["v_state"], e_cont["v_state"])
    assert torch.equal(p_new, p_cont)

    bad_sd = copy.deepcopy(sd)
    bad_sd["zipsr_slot_tables"]["0"]["num_slots"] = 99
    m_before = e_new["m_state"].clone()
    with pytest.raises(ValueError, match="num_slots"):
        opt_new.load_state_dict(bad_sd)
    assert torch.equal(e_new["m_state"], m_before)


def test_load_state_dict_pre_and_post_hooks_order_and_error_skip() -> None:
    p = nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p], lr=1e-2, min_numel=128, use_triton=False, warn_untagged_params=False)
    p.grad = torch.ones_like(p)
    opt.step()
    sd = opt.state_dict()

    events: list[str] = []

    def _pre(_opt: object, cur_sd: dict[str, object]) -> dict[str, object]:
        events.append("pre")
        out = copy.deepcopy(cur_sd)
        pgs = out["param_groups"]
        assert isinstance(pgs, list)
        pgs[0]["lr"] = 5e-3
        return out

    def _post(_opt: object) -> None:
        events.append("post")

    opt.register_load_state_dict_pre_hook(_pre)
    opt.register_load_state_dict_post_hook(_post)
    opt.load_state_dict(sd)
    assert events == ["pre", "post"]
    assert opt.param_groups[0]["lr"] == pytest.approx(5e-3)

    events.clear()
    bad_sd = copy.deepcopy(sd)
    bad_sd["zipsr_meta"]["block_size"] = 999
    with pytest.raises(ValueError):
        opt.load_state_dict(bad_sd)
    assert events == ["pre"]


def test_tag_zipsr_param_groups_inherits_optimizer_defaults() -> None:
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.LayerNorm(16))
    tagged_inherit = tag_zipsr_param_groups(model, [{"params": list(model.parameters())}])
    opt_inh = ZipSRAdamW(tagged_inherit, lr=5e-4, weight_decay=0.1, use_triton=False)
    lin_g = next(g for g in opt_inh.param_groups if any(p is model[0].weight for p in g["params"]))
    norm_g = next(g for g in opt_inh.param_groups if any(p is model[1].weight for p in g["params"]))
    assert lin_g["lr"] == pytest.approx(5e-4)
    assert lin_g["weight_decay"] == pytest.approx(0.1)
    assert norm_g["weight_decay"] == pytest.approx(0.0)

    tagged_exp = tag_zipsr_param_groups(model, [{"params": list(model.parameters()), "lr": 2e-4}])
    opt_exp = ZipSRAdamW(tagged_exp, lr=5e-4, weight_decay=0.1, use_triton=False)
    lin_ge = next(g for g in opt_exp.param_groups if any(p is model[0].weight for p in g["params"]))
    assert lin_ge["lr"] == pytest.approx(2e-4)
    assert lin_ge["weight_decay"] == pytest.approx(0.1)


def test_fp16_and_fp32_master_and_eco050_mode_warnings() -> None:
    p_f16 = nn.Parameter(torch.ones(16, 16, dtype=torch.float16))
    with pytest.warns(UserWarning, match="float16"):
        ZipSRAdamW([p_f16], lr=1e-3, use_triton=False, warn_untagged_params=False)

    p_bf16 = nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    with pytest.warns(UserWarning, match="fp32_master"):
        ZipSRAdamW([p_bf16], lr=1e-3, mode="fp32_master", use_triton=False, warn_untagged_params=False)

    p_f32 = nn.Parameter(torch.ones(16, 16, dtype=torch.float32))
    with warnings.catch_warnings(record=True) as rec_f32:
        warnings.simplefilter("always")
        ZipSRAdamW([p_f32], lr=1e-3, mode="fp32_master", use_triton=False, warn_untagged_params=False)
    assert not any("fp32_master" in str(w.message) or "float16" in str(w.message) for w in rec_f32)

    with pytest.warns(UserWarning, match="experimental"):
        ZipSRAdamW([p_bf16], lr=1e-3, mode="bf16_rtn_eco050", use_triton=False, warn_untagged_params=False)

    opt_sw = ZipSRAdamW([p_bf16], lr=1e-3, mode="bf16_sr_noeco", use_triton=False, warn_untagged_params=False)
    with pytest.raises(ValueError, match="bf16_sr_noeco"):
        opt_sw.switch_mode("bf16_rtn_eco050")


def test_noisy_grad_drift_sr_and_kahan_vs_fp32_adamw() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    w0 = torch.ones(32, 32, dtype=torch.float32)
    grads = [torch.randn(32, 32, generator=gen) * 0.5 + 0.1 for _ in range(400)]

    p_ref = nn.Parameter(w0.clone())
    opt_ref = torch.optim.AdamW([p_ref], lr=1e-4, weight_decay=0.0)
    for g in grads:
        p_ref.grad = g.clone()
        opt_ref.step()
    ref_drift = float((p_ref.detach() - w0).mean())

    for mode in ("bf16_sr_noeco", "bf16_int8_kahan"):
        p_m = nn.Parameter(w0.to(torch.bfloat16).clone())
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            opt_m = ZipSRAdamW([p_m], lr=1e-4, weight_decay=0.0, mode=mode, use_cautious=False, min_numel=128, use_triton=False, warn_untagged_params=False)
        assert not any("experimental" in str(w.message) for w in rec)
        for g in grads:
            p_m.grad = g.to(torch.bfloat16)
            opt_m.step()
        drift = float((p_m.detach().float() - w0).mean())
        rel_err = abs(drift - ref_drift) / max(abs(ref_drift), 1e-6)
        assert rel_err < 0.15, f"{mode}: drift={drift} vs ref={ref_drift}, rel_err={rel_err}"
