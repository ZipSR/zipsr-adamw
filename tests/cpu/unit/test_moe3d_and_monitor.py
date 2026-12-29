# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for MoE3D lazy Kahan/WD, ZipSRMonitor ring buffers, and kw-MT bridge."""

from __future__ import annotations

from tests.conftest import REPO_ROOT

import math
import torch
import torch.nn as nn
from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.step_cpu import init_moe3d_expert_state, step_moe3d_cpu_ref
from zipsr_adamw.kernels.plugin_api import adapt_kw_multitensor_backend
from typing import Any
import pytest
from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_FP32_MASTER
from zipsr_adamw.kernels.dispatch import flush_mt_buckets, try_launch_triton_single
from zipsr_adamw.kernels.triton_adamw.quant_helpers import EPILOGUE_MONITOR
from zipsr_adamw.monitor import ZipSRMonitor

def test_moe3d_negative_and_overflow_tensor_lr_do_not_advance_state() -> None:
    p = torch.randn(4, 16, 16, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    st = init_moe3d_expert_state(p)
    assert "log_decay_acc" in st and "expert_log_decay_acc" in st
    p0 = p.clone()
    for bad_val in (-1e-3, float("inf"), float("nan"), 3.5e38):
        step_moe3d_cpu_ref(
            p,
            g,
            st,
            lr=torch.tensor(bad_val, dtype=torch.float32),
            weight_decay=0.1,
            capturable=True,
            lazy_expert_step=True,
        )
    assert int(st["expert_steps"].sum().item()) == 0
    assert float(st["log_decay_acc"].item()) == 0.0
    assert float(st["expert_log_decay_acc"].abs().sum().item()) == 0.0
    assert torch.equal(p, p0)

def test_moe3d_state_dict_auto_flushes_lazy_exact_wd() -> None:
    class _MoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts_w13 = nn.Parameter(torch.ones(2, 64, 64, dtype=torch.bfloat16))

    m = _MoE()
    opt = ZipSRAdamW(
        m,
        lr=1e-2,
        weight_decay=0.1,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        use_triton=False,
        quiet_startup_summary=True,
    )
    g = torch.zeros_like(m.experts_w13)
    g[0] = 0.5  # Expert 1 stays cold
    m.experts_w13.grad = g
    opt.step()
    opt.step()
    st = opt.state[m.experts_w13]
    assert float(st["log_decay_acc"].item()) < 0.0
    assert float(st["expert_log_decay_acc"][1].item()) == 0.0

    # Calling state_dict() must automatically flush pending lazy WD on cold expert 1.
    _sd = opt.state_dict()
    assert math.isclose(
        float(st["expert_log_decay_acc"][1].item()),
        float(st["log_decay_acc"].item()),
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

def test_kw_multitensor_bridge_forwards_kahan_and_keys_cache() -> None:
    calls: list[dict[str, object]] = []

    class _KwPluginProbe:
        name = "fake_kw_mt"
        priority = 10
        min_mt = 1

        def supports(self, **kw: object) -> bool:
            return True

        def step_single(self, **kw: object) -> None:
            pass

        def prepare_multi(
            self,
            *,
            params: list[torch.Tensor],
            grads: list[torch.Tensor],
            m_qs: list[torch.Tensor],
            v_qs: list[torch.Tensor],
            m_scales: list[torch.Tensor],
            v_scales: list[torch.Tensor],
            kahan_i8s: list[torch.Tensor | None],
            param_ids: list[int],
            weight_mode: int | None,
            use_cautious: bool,
        ) -> dict[str, object]:
            rec = {
                "has_kahan": kahan_i8s[0] is not None,
                "weight_mode": weight_mode,
                "use_cautious": use_cautious,
            }
            calls.append(rec)
            return rec

        def step_multi(self, **kw: object) -> None:
            pass

    wrapped = adapt_kw_multitensor_backend(_KwPluginProbe())
    p = torch.randn(128, dtype=torch.bfloat16)
    g = torch.randn_like(p)
    k = torch.zeros(128, dtype=torch.int8)
    st = {
        "m_q": torch.zeros(64, dtype=torch.uint8),
        "v_q": torch.zeros(64, dtype=torch.uint8),
        "m_scale": torch.ones(1, dtype=torch.float32),
        "v_scale": torch.ones(1, dtype=torch.float32),
        "kahan_i8": k,
    }
    h = wrapped.prepare_multi([p], [st], device="cpu", grads=[g], param_ids=[0])
    sc = (
        torch.tensor(1e-3),
        torch.tensor(1.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
    )
    wrapped.step_multi(
        h,
        [g],
        lr_t=sc[0],
        inv_bc1_t=sc[1],
        inv_bc2_t=sc[2],
        step_t=sc[3],
        weight_mode=2,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        wds=[0.0],
        seeds_u64=[1],
        use_cautious=True,
    )
    wrapped.step_multi(
        h,
        [g],
        lr_t=sc[0],
        inv_bc1_t=sc[1],
        inv_bc2_t=sc[2],
        step_t=sc[3],
        weight_mode=1,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        wds=[0.0],
        seeds_u64=[1],
        use_cautious=False,
    )
    assert len(calls) == 2
    assert calls[0] == {"has_kahan": True, "weight_mode": 2, "use_cautious": True}
    assert calls[1] == {"has_kahan": True, "weight_mode": 1, "use_cautious": False}

def test_f3_zero_scan_active_mask_lazy_exact_and_flush() -> None:
    with pytest.raises(ValueError, match="cold_wd_policy"):
        ZipSRAdamW([nn.Parameter(torch.ones(128))], cold_wd_policy="bogus", use_triton=False)

    # 1. Zero-scan tokens_per_expert skips detect_active_expert_mask completely.
    p_tok = nn.Parameter(torch.ones(4, 32, 32, dtype=torch.float32))
    opt_tok = ZipSRAdamW(
        [{"params": [p_tok], "tokens_per_expert": torch.tensor([2, 0, 5, 0])}],
        lr=1e-2,
        weight_decay=0.1,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        use_triton=False,
        warn_untagged_params=False,
    )
    p_tok.grad = torch.ones_like(p_tok)
    opt_tok.step()
    assert opt_tok.state[p_tok]["expert_steps"].tolist() == [1, 0, 1, 0]

    # 2. set_active_expert_mask + lazy_exact matches exact closed-form WD + standalone t_e=1 wake (FP32)
    # and matches dense AdamW g=0 cold experts on flush_lazy_expert_decay().
    torch.manual_seed(0)
    w0 = torch.randn(4, 32, 32, dtype=torch.float32)
    lr, wd = 0.05, 0.2
    p_lazy = nn.Parameter(w0.clone())
    p_dense = nn.Parameter(w0.clone())
    p_wake_ref = nn.Parameter(w0.clone())
    with torch.no_grad():
        p_wake_ref[1].mul_((1.0 - lr * wd) ** 3)
    opt_lazy = ZipSRAdamW(
        [p_lazy],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_dense = ZipSRAdamW(
        [p_dense],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=False,
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_wake_ref = ZipSRAdamW(
        [p_wake_ref],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        use_triton=False,
        warn_untagged_params=False,
    )
    g_wake = torch.randn(32, 32, dtype=torch.float32)
    # Experts 1 & 2 stay cold for 3 steps, then expert 1 wakes on step 4 (per-expert t_e=1).
    for s in range(4):
        g = torch.zeros_like(w0)
        g[0] = torch.randn(32, 32)
        active = torch.tensor([True, False, False, False])
        if s == 3:
            g[1] = g_wake
            active[1] = True
        opt_lazy.set_active_expert_mask(p_lazy, active)
        p_lazy.grad = g.clone()
        p_dense.grad = g.clone()
        opt_lazy.step()
        opt_dense.step()
        if s < 3:
            # Cold experts untouched in HBM before wake-up / flush.
            assert torch.equal(p_lazy[1], w0[1])
            assert torch.equal(p_lazy[2], w0[2])
    g_solo = torch.zeros_like(w0)
    g_solo[1] = g_wake
    p_wake_ref.grad = g_solo
    opt_wake_ref.step()
    assert torch.allclose(p_lazy[1], p_wake_ref[1], atol=1e-6, rtol=1e-6)
    # Expert 2 still cold until flush_lazy_expert_decay(), then matches dense g=0 exactly.
    assert torch.equal(p_lazy[2], w0[2])
    flushed = opt_lazy.flush_lazy_expert_decay()
    assert flushed == 2
    assert torch.allclose(p_lazy[2], p_dense[2], atol=1e-6, rtol=1e-6)
    assert opt_lazy.flush_lazy_expert_decay() == 0

    # 3. BF16 Kahan lazy_exact matches dense (g=0 cold) + Kahan-preserving wake ref (atol <= 1e-3).
    from zipsr_adamw.core.step_cpu import _apply_lazy_wd_to_row, flush_lazy_expert_decay_state

    w0_bf = torch.randn(4, 32, 32, dtype=torch.bfloat16)
    st_kl = init_moe3d_expert_state(w0_bf, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st_kd = init_moe3d_expert_state(w0_bf, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st_kr = init_moe3d_expert_state(w0_bf, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    p_kl, p_kd, p_kr = w0_bf.clone(), w0_bf.clone(), w0_bf.clone()
    _apply_lazy_wd_to_row(p_kr[1].view(-1), (1.0 - lr * wd) ** 3, st_kr["kahan_i8"][1])
    for s in range(4):
        g = torch.zeros_like(w0_bf)
        g[0] = torch.randn(32, 32, dtype=torch.bfloat16)
        if s == 3:
            g[1] = g_wake.to(torch.bfloat16)
        step_moe3d_cpu_ref(
            p_kl,
            g,
            st_kl,
            lr=lr,
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=True,
            cold_wd_policy="lazy_exact",
            capturable=True,
        )
        step_moe3d_cpu_ref(
            p_kd,
            g,
            st_kd,
            lr=lr,
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=False,
            capturable=True,
        )
    g_solo_bf = torch.zeros_like(w0_bf)
    g_solo_bf[1] = g_wake.to(torch.bfloat16)
    step_moe3d_cpu_ref(
        p_kr,
        g_solo_bf,
        st_kr,
        lr=lr,
        weight_decay=wd,
        weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        capturable=True,
    )
    assert float((p_kl[1].float() - p_kr[1].float()).abs().max().item()) <= 1e-3
    assert flush_lazy_expert_decay_state(p_kl, st_kl) == 2
    assert float((p_kl[2].float() - p_kd[2].float()).abs().max().item()) <= 1e-3
    assert math.isclose(float(st_kl["log_decay_acc"].item()), 4.0 * math.log1p(-lr * wd), rel_tol=1e-5)

    # 4. cold_wd_policy="skip" leaves cold experts untouched across cold steps and wake-up.
    p_skip = nn.Parameter(w0.clone())
    opt_skip = ZipSRAdamW(
        [p_skip],
        lr=lr,
        weight_decay=wd,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cold_wd_policy="skip",
        use_triton=False,
        warn_untagged_params=False,
    )
    for _s in range(3):
        g = torch.zeros_like(w0)
        g[0] = 1.0
        p_skip.grad = g
        opt_skip.step()
    assert opt_skip.flush_lazy_expert_decay() == 0
    assert torch.equal(p_skip[1:], w0[1:])

    # Sanity check direct FP32 step_moe3d_cpu_ref parity.
    p_ref_a, p_ref_b = w0.clone(), w0.clone()
    st_a = init_moe3d_expert_state(p_ref_a, weight_mode=WEIGHT_MODE_FP32_MASTER)
    st_b = init_moe3d_expert_state(p_ref_b, weight_mode=WEIGHT_MODE_FP32_MASTER)
    g0 = torch.zeros_like(w0)
    g0[0] = 0.5
    step_moe3d_cpu_ref(
        p_ref_a,
        g0,
        st_a,
        lr=0.01,
        weight_decay=0.1,
        weight_mode=WEIGHT_MODE_FP32_MASTER,
        lazy_expert_step=True,
    )
    step_moe3d_cpu_ref(
        p_ref_b,
        g0,
        st_b,
        lr=0.01,
        weight_decay=0.1,
        weight_mode=WEIGHT_MODE_FP32_MASTER,
        lazy_expert_step=False,
    )
    assert torch.equal(p_ref_a[1], w0[1])
    assert not torch.equal(p_ref_b[1], w0[1])

def test_f3_lazy_exact_overflow_skip_does_not_double_decay() -> None:
    """Skipped overflow steps (lr_scale=0/inf) must not apply catch-up or mutate e_acc."""
    torch.manual_seed(7)
    lr = 0.01
    wd = 0.1
    w0 = torch.ones((2, 8, 16), dtype=torch.bfloat16)
    p = w0.clone()
    st = init_moe3d_expert_state(p, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN)
    st["step"] = torch.tensor(0.0, dtype=torch.float32)

    g_hot0 = torch.zeros_like(w0)
    g_hot0[0] = 0.5
    # Two valid steps where expert 1 stays cold -> log_decay_acc accumulates 2 steps.
    for _ in range(2):
        step_moe3d_cpu_ref(
            p,
            g_hot0,
            st,
            lr=torch.tensor(lr, dtype=torch.float32),
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=True,
            cold_wd_policy="lazy_exact",
            capturable=True,
            lr_scale=torch.tensor(1.0, dtype=torch.float32),
        )
    expected_ld = 2.0 * math.log1p(-lr * wd)
    assert math.isclose(float(st["log_decay_acc"].item()), expected_ld, rel_tol=1e-5)
    assert float(st["expert_log_decay_acc"][1].item()) == 0.0
    p1_before_skip = p[1].clone()

    # Skipped overflow steps (lr_scale=0.0 and inf) with expert 1 marked active.
    g_hot1 = torch.zeros_like(w0)
    g_hot1[1] = 0.25
    for bad_scale in (0.0, float("inf")):
        step_moe3d_cpu_ref(
            p,
            g_hot1,
            st,
            lr=torch.tensor(lr, dtype=torch.float32),
            weight_decay=wd,
            weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
            lazy_expert_step=True,
            cold_wd_policy="lazy_exact",
            capturable=True,
            lr_scale=torch.tensor(bad_scale, dtype=torch.float32),
        )
        assert torch.equal(p[1], p1_before_skip)
        assert float(st["expert_log_decay_acc"][1].item()) == 0.0
        assert math.isclose(float(st["log_decay_acc"].item()), expected_ld, rel_tol=1e-5)

    # Next valid step catches up exactly once (3 steps total decay, not 5).
    step_moe3d_cpu_ref(
        p,
        g_hot1,
        st,
        lr=torch.tensor(lr, dtype=torch.float32),
        weight_decay=wd,
        weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        lazy_expert_step=True,
        cold_wd_policy="lazy_exact",
        capturable=True,
        lr_scale=torch.tensor(1.0, dtype=torch.float32),
    )
    assert math.isclose(
        float(st["expert_log_decay_acc"][1].item()),
        3.0 * math.log1p(-lr * wd),
        rel_tol=1e-5,
    )
    assert math.isclose(
        float(st["log_decay_acc"].item()),
        3.0 * math.log1p(-lr * wd),
        rel_tol=1e-5,
    )

    # Verify the Triton launch path guards catchup_t with eff_sc_ok / lr_ok_f.
    moe_src = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "triton_moe3d.py").read_text(encoding="utf-8")
    assert "torch.where(\n                eff_sc_ok," in moe_src
    assert "if lr_ok_f else torch.ones_like(e_acc)" in moe_src

def _make_dense_opt(params: list[torch.nn.Parameter], **kw: Any) -> ZipSRAdamW:
    return ZipSRAdamW(
        params,
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        warn_untagged_params=False,
        **kw,
    )

def test_try_launch_triton_single_monitor_dispatch_and_omission() -> None:
    p = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p.grad = torch.randn_like(p) * 0.1
    mon = ZipSRMonitor(device="cpu", ring_capacity=8, flush_every=100)
    mon.begin_step(1)
    opt = _make_dense_opt([p], monitor=mon)
    st = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=False, capturable=False)
    opt.state[p] = st

    calls: list[dict[str, Any]] = []

    def _rec_single(*args: Any, **kwargs: Any) -> None:
        del args
        calls.append(dict(kwargs))

    ok = try_launch_triton_single(
        opt,
        p,
        p,
        p.grad,
        st,
        lr=1e-2,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=1,
        capturable=False,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
        triton_available=True,
        is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=lambda _p, _g, strict=False: True,
        launch_single_fn=_rec_single,
    )
    assert ok is True and len(calls) == 1
    assert calls[0]["epilogue"] == EPILOGUE_MONITOR
    assert calls[0]["monitor_row"].data_ptr() == mon.ring[1].data_ptr()
    assert calls[0]["monitor_cnt"].data_ptr() == mon.counts[1].data_ptr()

    calls.clear()
    mon.enabled = False
    ok = try_launch_triton_single(
        opt,
        p,
        p,
        p.grad,
        st,
        lr=1e-2,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=1,
        capturable=False,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
        triton_available=True,
        is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=lambda _p, _g, strict=False: True,
        launch_single_fn=_rec_single,
    )
    assert ok is True and "epilogue" not in calls[0] and "monitor_row" not in calls[0]

    calls.clear()
    mon.enabled = True
    st_cap = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=False, capturable=True)
    ok = try_launch_triton_single(
        opt,
        p,
        p,
        p.grad,
        st_cap,
        lr=torch.tensor(1e-2),
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=1,
        capturable=True,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
        triton_available=True,
        is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=lambda _p, _g, strict=False: True,
        launch_single_fn=_rec_single,
    )
    assert ok is True and "epilogue" not in calls[0] and "monitor_row" not in calls[0]

def test_flush_mt_buckets_single_and_multi_monitor_dispatch() -> None:
    p1 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p3 = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    for p in (p1, p2, p3):
        p.grad = torch.randn_like(p) * 0.1
    mon = ZipSRMonitor(device="cpu", ring_capacity=8, flush_every=100)
    mon.begin_step(2)
    opt = _make_dense_opt([p1, p2, p3], monitor=mon)

    def _item(p: nn.Parameter, *, capturable: bool = False) -> dict[str, Any]:
        st = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=False, capturable=capturable)
        return {
            "p": p,
            "p_local": p,
            "g_local": p.grad,
            "st": st,
            "m_q": st["m_q"],
            "m_scale": st["m_scale"],
            "v_q": st["v_q"],
            "v_scale": st["v_scale"],
            "kahan": None,
            "n_blk": p.numel() // 128,
            "seed_i64": 7,
            "wd": 0.0,
            "lr_f": 1e-2,
            "lr_t": torch.tensor(1e-2) if capturable else None,
            "step_t": st["step"] if capturable else None,
            "capturable": capturable,
            "b1": 0.9,
            "b2": 0.999,
            "eps": 1e-8,
            "is_first": True,
            "eff_mode": 1,
            "use_cautious": True,
            "step_next": 1,
            "group_key": 0,
            "global_idx": 0,
        }

    single_calls: list[dict[str, Any]] = []
    mt_calls: list[dict[str, Any]] = []
    buckets = {("b1",): [_item(p1)], ("b2",): [_item(p2), _item(p3)]}
    flush_mt_buckets(
        opt,
        buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=lambda *a, **kw: single_calls.append(dict(kw)),
        launch_mt_fn=lambda *a, **kw: mt_calls.append(dict(kw)),
    )
    assert len(single_calls) == 1 and len(mt_calls) == 1
    for c in (single_calls[0], mt_calls[0]):
        assert c["epilogue"] == EPILOGUE_MONITOR
        assert c["monitor_row"].data_ptr() == mon.ring[2].data_ptr()
        assert c["monitor_cnt"].data_ptr() == mon.counts[2].data_ptr()

    single_calls.clear()
    mt_calls.clear()
    mon.enabled = False
    flush_mt_buckets(
        opt,
        buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=lambda *a, **kw: single_calls.append(dict(kw)),
        launch_mt_fn=lambda *a, **kw: mt_calls.append(dict(kw)),
    )
    assert "epilogue" not in single_calls[0] and "epilogue" not in mt_calls[0]

    single_calls.clear()
    mt_calls.clear()
    mon.enabled = True
    cap_buckets = {
        ("c1",): [_item(p1, capturable=True)],
        ("c2",): [_item(p2, capturable=True), _item(p3, capturable=True)],
    }
    flush_mt_buckets(
        opt,
        cap_buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=lambda *a, **kw: single_calls.append(dict(kw)),
        launch_mt_fn=lambda *a, **kw: mt_calls.append(dict(kw)),
    )
    assert "epilogue" not in single_calls[0] and "epilogue" not in mt_calls[0]
