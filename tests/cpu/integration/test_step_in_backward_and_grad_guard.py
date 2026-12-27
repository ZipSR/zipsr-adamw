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
"""Integration tests for step_in_backward, lagged global clip, GA2-4 transient FP32, and NaN hold."""

from __future__ import annotations

import warnings
from typing import Any
from tests._helpers.sync_guard import forbid_tensor_item
import pytest
import torch
import torch.nn as nn
from zipsr_adamw import (
    DEFAULT_TRANSIENT_FP32_MIN_GA, ZipSRAdamW, ZipsrEmb32StepController, ZipSRFSDP2LMHead, build_zipsr_adamw,
)

class _MiniMoELM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 8, d_model, dtype=torch.bfloat16))
        self.norm1 = nn.LayerNorm(d_model)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d_model, 4, bias=False)
        self.mlp.gate_proj = nn.Linear(d_model, 128, bias=False)
        self.mlp.down_proj = nn.Linear(128, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

def _find_group_for(opt: ZipSRAdamW, target: torch.Tensor) -> dict[str, Any]:
    for g in opt.param_groups:
        if any(p is target for p in g["params"]):
            return g
    raise AssertionError("Parameter not found in optimizer.param_groups")

def test_item2_direct_module_and_named_params_autogroup_no_mutation() -> None:
    m = _MiniMoELM().to(dtype=torch.bfloat16)
    orig_dtypes = {name: p.dtype for name, p in m.named_parameters()}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt = ZipSRAdamW(m, lr=1e-3, weight_decay=0.1, emb_state_fp32=False, use_triton=False)

    assert not [w for w in caught if issubclass(w.category, UserWarning)]
    assert {name: p.dtype for name, p in m.named_parameters()} == orig_dtypes

    g_emb = _find_group_for(opt, m.embed_tokens.weight)
    assert g_emb["zipsr_emb"] is True and g_emb["cautious_exempt"] is True
    assert g_emb["fp32_state"] is False and g_emb["weight_decay"] == pytest.approx(0.1)

    g_pos = _find_group_for(opt, m.pos_embed)
    assert g_pos["zipsr_emb"] is True and g_pos["zipsr_norm"] is False

    g_norm_w = _find_group_for(opt, m.norm1.weight)
    g_norm_b = _find_group_for(opt, m.norm1.bias)
    assert g_norm_w["zipsr_norm"] is True and g_norm_w["fp32_state"] is True and g_norm_w["weight_decay"] == 0.0
    assert g_norm_b["zipsr_norm"] is True and g_norm_b["fp32_state"] is True and g_norm_b["weight_decay"] == 0.0

    g_head = _find_group_for(opt, m.lm_head.weight)
    assert g_head["zipsr_emb"] is False and g_head["cautious_exempt"] is True
    assert g_head["weight_decay"] == pytest.approx(0.1)

    g_router = _find_group_for(opt, m.mlp.gate.weight)
    g_swiglu = _find_group_for(opt, m.mlp.gate_proj.weight)
    assert g_router["cautious_exempt"] is True
    assert g_swiglu["cautious_exempt"] is False

    # named_parameters() path with emb_state_fp32=True and tensor lr (capturable=True).
    lr_t = torch.tensor(5e-4, dtype=torch.float32)
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        opt_np = ZipSRAdamW(
            m.named_parameters(),
            lr=lr_t,
            weight_decay=0.05,
            emb_state_fp32=True,
            capturable=True,
            use_triton=False,
        )
    assert not [w for w in caught2 if issubclass(w.category, UserWarning)]
    assert {name: p.dtype for name, p in m.named_parameters()} == orig_dtypes
    g_emb_np = _find_group_for(opt_np, m.embed_tokens.weight)
    assert g_emb_np["zipsr_emb"] is True and g_emb_np["fp32_state"] is True
    assert isinstance(g_emb_np["lr"], torch.Tensor)
    assert _find_group_for(opt_np, m.norm1.weight)["zipsr_norm"] is True
    assert _find_group_for(opt_np, m.lm_head.weight)["zipsr_emb"] is False
    assert _find_group_for(opt_np, m.lm_head.weight)["cautious_exempt"] is True
    assert _find_group_for(opt_np, m.mlp.gate.weight)["cautious_exempt"] is True
    assert _find_group_for(opt_np, m.mlp.gate_proj.weight)["cautious_exempt"] is False

def test_item2_untagged_warning_and_single_tensor_silence() -> None:
    m = _MiniMoELM().to(dtype=torch.bfloat16)
    with pytest.warns(UserWarning, match=r"ZipSRAdamW\(model\).*build_zipsr_adamw"):
        ZipSRAdamW(m.parameters(), lr=1e-3, use_triton=False)

    with warnings.catch_warnings(record=True) as caught_off:
        warnings.simplefilter("always")
        ZipSRAdamW(m.parameters(), lr=1e-3, warn_untagged_params=False, use_triton=False)
    assert not [w for w in caught_off if issubclass(w.category, UserWarning)]

    with warnings.catch_warnings(record=True) as caught_one:
        warnings.simplefilter("always")
        ZipSRAdamW([nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))], lr=1e-3, use_triton=False)
    assert not [w for w in caught_one if issubclass(w.category, UserWarning)]

    vocab_only = nn.Parameter(torch.randn(16384, 16, dtype=torch.bfloat16))
    with pytest.warns(UserWarning, match="untagged"):
        ZipSRAdamW([vocab_only], lr=1e-3, use_triton=False)

def test_item3_lagged_global_clip_guards_zero_sync_spike_nan_ema_and_reset() -> None:
    class _TwoParamNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(64, 64, bias=False)
            self.lin.weight.data = self.lin.weight.data.to(dtype=torch.bfloat16)
            self.norm = nn.LayerNorm(64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.norm(self.lin(x).float())

    torch.manual_seed(0)
    m = _TwoParamNet()
    opt = ZipSRAdamW(m, lr=1e-2, weight_decay=0.0, use_triton=False)

    # Incompatible global clip still fails closed without lagged_global_clip=True.
    with pytest.raises(ValueError, match="max_grad_norm"):
        ZipsrEmb32StepController(m, opt, step_in_backward=True, max_grad_norm=1.0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        ZipsrEmb32StepController(m, opt, step_in_backward=True, lagged_global_clip=True)
    with pytest.raises(ValueError, match="max_grad_norm"):
        ZipsrEmb32StepController(m, opt, step_in_backward=True, max_grad_norm=0.0, lagged_global_clip=True)
    with pytest.raises(ValueError, match="lagged_clip_ema_beta"):
        ZipsrEmb32StepController(
            m,
            opt,
            step_in_backward=True,
            max_grad_norm=1.0,
            lagged_global_clip=True,
            lagged_clip_ema_beta=1.0,
        )

    ctl = ZipsrEmb32StepController(
        m,
        opt,
        step_in_backward=True,
        max_grad_norm=1.0,
        lagged_global_clip=True,
        lagged_clip_ema_beta=0.0,
    )

    seen_scales: list[float] = []
    orig_ssp = opt.step_single_param

    def _spy_ssp(param: torch.Tensor, *, grad_override: Any = None, lr_scale: Any = None) -> None:
        assert isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0
        seen_scales.append(float(lr_scale.detach().clone().tolist()))
        orig_ssp(param, grad_override=grad_override, lr_scale=lr_scale)

    # Verify ZERO .item() calls across forward/backward/step (spy uses .tolist(), not .item()).
    opt.step_single_param = _spy_ssp  # type: ignore[method-assign]
    try:
        with forbid_tensor_item("unexpected .item() host sync"):
            # Step 0: spike gradient -> applied scale is 1.0, next step scale shrinks.
            x = torch.randn(4, 64, dtype=torch.bfloat16)
            with ctl.microstep_context(0):
                loss0 = (m(x) * 20.0).pow(2).sum()
                loss0.backward()
            res0 = ctl.step(set_to_none=True)
            assert res0["step_in_backward"] is True and res0["grad_norm"] is None
            assert len(seen_scales) == 3
            assert all(abs(s - 1.0) < 1e-6 for s in seen_scales)

            # Verify step 1 receives lagged clipped scale < 1.0 and step counter still advances by 1.0.
            seen_scales.clear()
            with ctl.microstep_context(0):
                loss1 = m(x).pow(2).sum()
                loss1.backward()
            res1 = ctl.step(set_to_none=True)
            assert res1["grad_norm_tensor"] is not None

    finally:
        opt.step_single_param = orig_ssp  # type: ignore[method-assign]

    norm0 = float(res0["grad_norm_tensor"].tolist())
    expected_scale1 = min(1.0, 1.0 / (norm0 + 1e-6))
    assert norm0 > 1.0 and expected_scale1 < 0.5
    assert all(abs(s - expected_scale1) < 1e-5 for s in seen_scales)
    assert float(opt.state[m.lin.weight]["step"].tolist()) == 2.0
    assert float(opt.state[m.norm.weight]["step"].tolist()) == 2.0
    assert float(ctl._accum_sq_norm_t.tolist()) == 0.0  # type: ignore[union-attr]

    # NaN fuse: NaN on lin.weight skips lin.weight (scale=0.0) without poisoning norm.weight or prev_norm.
    w_before = m.lin.weight.detach().clone()
    step_before = float(opt.state[m.lin.weight]["step"].tolist())
    norm_before = m.norm.weight.detach().clone()
    m.lin.weight.grad = torch.full_like(m.lin.weight, float("nan"))
    m.norm.weight.grad = torch.full_like(m.norm.weight, 0.25)
    ctl._accum_and_get_lagged_lr_scale(m.lin.weight.grad)  # verify direct helper ignores NaN
    m.lin.weight.grad = None
    m.norm.weight.grad = None
    ctl._reset_lagged_accum()

    with ctl.microstep_context(0):
        # Drive NaN solely into lin.weight via custom hook-compatible backward.
        g_bad = torch.full_like(m.lin.weight, float("nan"))
        g_good = torch.full_like(m.norm.weight, 0.1)
        sc_bad = ctl._accum_and_get_lagged_lr_scale(g_bad)
        sc_good = ctl._accum_and_get_lagged_lr_scale(g_good)
        assert sc_bad is not None and float(sc_bad.tolist()) == 0.0
        assert sc_good is not None and float(sc_good.tolist()) > 0.0
        opt.step_single_param(m.lin.weight, grad_override=g_bad, lr_scale=sc_bad)
        opt.step_single_param(m.norm.weight, grad_override=g_good, lr_scale=sc_good)
    res_nan = ctl.step(set_to_none=True)
    assert torch.equal(m.lin.weight.detach(), w_before)
    assert float(opt.state[m.lin.weight]["step"].tolist()) == step_before
    assert torch.isfinite(m.norm.weight).all() and not torch.equal(m.norm.weight.detach(), norm_before)
    assert torch.isfinite(res_nan["grad_norm_tensor"]).all()
    assert torch.isfinite(res_nan["lagged_lr_scale_tensor"]).all()

    # Exception reset inside microstep_context clears _accum_sq_norm_t.
    ctl._accum_and_get_lagged_lr_scale(torch.ones(64))
    assert float(ctl._accum_sq_norm_t.tolist()) > 0.0  # type: ignore[union-attr]
    with pytest.raises(RuntimeError, match="boom"):
        with ctl.microstep_context(0):
            raise RuntimeError("boom")
    assert float(ctl._accum_sq_norm_t.tolist()) == 0.0  # type: ignore[union-attr]

    # EMA smoothing check: beta=0.5 blends step 0 (10.0) and step 1 (2.0) -> 6.0.
    m_ema = nn.Linear(64, 64, bias=False)
    m_ema.weight.data = m_ema.weight.data.to(dtype=torch.bfloat16)
    opt_ema = ZipSRAdamW(m_ema, lr=1e-3, warn_untagged_params=False, use_triton=False)
    ctl_ema = ZipsrEmb32StepController(
        m_ema,
        opt_ema,
        step_in_backward=True,
        max_grad_norm=1.0,
        lagged_global_clip=True,
        lagged_clip_ema_beta=0.5,
    )
    g10 = torch.zeros_like(m_ema.weight, dtype=torch.float32)
    g10[0, 0] = 10.0
    ctl_ema._accum_and_get_lagged_lr_scale(g10)
    r_ema0 = ctl_ema.step(set_to_none=True)
    assert float(r_ema0["grad_norm_tensor"].tolist()) == pytest.approx(10.0, rel=1e-5)
    g2 = torch.zeros_like(m_ema.weight, dtype=torch.float32)
    g2[0, 0] = 2.0
    ctl_ema._accum_and_get_lagged_lr_scale(g2)
    r_ema1 = ctl_ema.step(set_to_none=True)
    assert float(r_ema1["grad_norm_tensor"].tolist()) == pytest.approx(6.0, rel=1e-5)
    assert float(r_ema1["lagged_lr_scale_tensor"].tolist()) == pytest.approx(1.0 / (6.0 + 1e-6), rel=1e-5)

    # Triton dispatch check via build_zipsr_adamw(..., lagged_global_clip=True).
    m_tr = nn.Linear(64, 64, bias=False)
    m_tr.weight.data = m_tr.weight.data.to(dtype=torch.bfloat16)
    b_tr = build_zipsr_adamw(
        m_tr,
        lr=1e-3,
        step_in_backward=True,
        max_grad_norm=1.0,
        lagged_global_clip=True,
        use_triton=True,
    )
    assert b_tr.controller is not None and b_tr.controller.lagged_global_clip is True
    with b_tr.controller.microstep_context(0):
        m_tr(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).sum().backward()
    res_tr = b_tr.controller.step(set_to_none=True)
    assert res_tr["grad_norm_tensor"] is not None

def test_item4_ga2_to_4_guidance_and_one_time_scale_warning() -> None:
    assert DEFAULT_TRANSIENT_FP32_MIN_GA == 5
    m_auto = nn.Linear(64, 64, bias=False)
    b_auto = build_zipsr_adamw(m_auto, lr=1e-3, grad_accum=3, use_transient_fp32_grad="auto", use_triton=False)
    assert b_auto.controller is not None and b_auto.controller.use_transient_fp32_grad is False

    # Opt-in ga=2..4 with min_ga=2 and scale_grads_by_inv_ga=False emits one-time notice.
    for ga in (2, 3, 4):
        m = nn.Linear(64, 64, bias=False)
        m.weight.data = m.weight.data.to(dtype=torch.bfloat16)
        b = build_zipsr_adamw(
            m,
            lr=1e-3,
            grad_accum=ga,
            transient_fp32_min_grad_accum=2,
            scale_grads_by_inv_ga=False,
            use_triton=False,
        )
        assert b.controller is not None and b.controller.use_transient_fp32_grad is True
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _step in range(2):
                for micro in range(ga):
                    with b.controller.microstep_context(micro):
                        loss = m(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).sum() / float(ga)
                        loss.backward()
                b.controller.step(set_to_none=True)
        ga_warns = [
            w for w in caught if "scale_grads_by_inv_ga=False" in str(w.message) and "pre-divided" in str(w.message)
        ]
        assert len(ga_warns) == 1

    # scale_grads_by_inv_ga=True emits one-time UNSCALED reminder with zero .item() syncs.
    m_true = nn.Linear(64, 64, bias=False)
    m_true.weight.data = m_true.weight.data.to(dtype=torch.bfloat16)
    b_true = build_zipsr_adamw(
        m_true,
        lr=1e-3,
        grad_accum=2,
        use_transient_fp32_grad=True,
        scale_grads_by_inv_ga=True,
        use_triton=False,
    )
    assert b_true.controller is not None
    with warnings.catch_warnings(record=True) as caught_t, forbid_tensor_item("unexpected .item() sync"):
        warnings.simplefilter("always")
        for micro in range(2):
            with b_true.controller.microstep_context(micro):
                m_true(torch.randn(2, 64, dtype=torch.bfloat16)).pow(2).sum().backward()
        b_true.controller.step(set_to_none=True)
    true_warns = [
        w for w in caught_t if "scale_grads_by_inv_ga=True" in str(w.message) and "UNSCALED" in str(w.message)
    ]
    assert len(true_warns) == 1

    # Transient FP32 accumulation preserves tiny microstep grad lost in BF16 in-place addition.
    w_base = torch.ones(64, 64, dtype=torch.bfloat16)
    p_fp32 = nn.Parameter(w_base.clone())
    p_bf16 = nn.Parameter(w_base.clone())
    opt_p = ZipSRAdamW([p_fp32], lr=1e-3, use_triton=False, warn_untagged_params=False)
    ctl_p = ZipsrEmb32StepController(
        nn.ModuleList(),
        opt_p,
        grad_accum=2,
        transient_fp32_min_grad_accum=2,
        scale_grads_by_inv_ga=False,
    )
    ctl_p._params = [p_fp32]
    ctl_p._params_by_id = {id(p_fp32): p_fp32}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        p_fp32.grad = torch.full_like(w_base, 1.0)
        ctl_p.accumulate_from_native_grads()
        p_fp32.grad = torch.full_like(w_base, 1e-4)
        ctl_p.accumulate_from_native_grads()
        p_bf16.grad = torch.full_like(w_base, 1.0) + torch.full_like(w_base, 1e-4)
    assert float(ctl_p.get_transient_grad(p_fp32)[0, 0].item()) > float(p_bf16.grad[0, 0].item())

def test_sm120_fsdp2_lm_head_compile_fullgraph_and_lagged_nan_norm_hold() -> None:
    # Change 1: plain nn.Linear wrapped by ZipSRFSDP2LMHead compiles under fullgraph=True with 0 graph breaks.
    torch.manual_seed(0)
    lin = nn.Linear(16, 32, bias=True)
    head = ZipSRFSDP2LMHead(lin, default_chunk_size=8)

    def _fwd(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return head.chunked_loss(h, y, shift_labels=True)

    if hasattr(torch, "compile"):
        compiled_fwd = torch.compile(_fwd, backend="eager", fullgraph=True)
        hc = torch.randn(2, 6, 16, requires_grad=True)
        yc = torch.randint(0, 32, (2, 6))
        lc = compiled_fwd(hc, yc)
        assert torch.isfinite(lc)
        lc.backward()
        assert hc.grad is not None and torch.isfinite(hc.grad).all()

    # Change 2: NaN gradient step holds conservative _prev_norm_t and _lagged_lr_scale_t with 0 .item() syncs.
    p_a = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p_b = nn.Parameter(torch.randn(64, dtype=torch.float32))
    mod = nn.Module()
    mod.p_a = p_a
    mod.p_b = p_b
    opt = ZipSRAdamW(mod, lr=1e-2, weight_decay=0.0, use_triton=False)
    ctl = ZipsrEmb32StepController(mod, opt, step_in_backward=True, max_grad_norm=1.0, lagged_global_clip=True)

    with forbid_tensor_item("unexpected .item() host sync"):
        g_big = torch.zeros_like(p_a, dtype=torch.float32)
        g_big[0, 0] = 20.0
        sc0 = ctl._accum_and_get_lagged_lr_scale(g_big)
        assert sc0 is not None
        opt.step_single_param(p_a, grad_override=g_big, lr_scale=sc0)
        ctl.step(set_to_none=True)
        prev_norm_after_0 = ctl._prev_norm_t.clone()  # type: ignore[union-attr]
        scale_after_0 = ctl._lagged_lr_scale_t.clone()  # type: ignore[union-attr]

        pa_before = p_a.detach().clone()
        g_nan = torch.full_like(p_a, float("nan"))
        g_tiny = torch.zeros_like(p_b)
        g_tiny[0] = 0.01
        sc_a = ctl._accum_and_get_lagged_lr_scale(g_nan)
        sc_b = ctl._accum_and_get_lagged_lr_scale(g_tiny)
        assert sc_a is not None and sc_b is not None
        opt.step_single_param(p_a, grad_override=g_nan, lr_scale=sc_a)
        opt.step_single_param(p_b, grad_override=g_tiny, lr_scale=sc_b)
        ctl.step(set_to_none=True)

        assert torch.equal(p_a.detach(), pa_before) and torch.isfinite(p_a).all()
        assert torch.equal(ctl._prev_norm_t, prev_norm_after_0)  # type: ignore[arg-type]
        assert torch.equal(ctl._lagged_lr_scale_t, scale_after_0)  # type: ignore[arg-type]

        g_ok = torch.zeros_like(p_b)
        g_ok[0] = 0.5
        sc2 = ctl._accum_and_get_lagged_lr_scale(g_ok)
        assert sc2 is not None
        opt.step_single_param(p_b, grad_override=g_ok, lr_scale=sc2)
        ctl.step(set_to_none=True)

    assert float(ctl._prev_norm_t.tolist()) == pytest.approx(0.5, rel=1e-5)  # type: ignore[union-attr]
    assert float(ctl._lagged_lr_scale_t.tolist()) == pytest.approx(1.0, rel=1e-5)  # type: ignore[union-attr]
def test_s1_zdr2_rollback_mixed_bf16_and_fp32_atomic() -> None:
    from zipsr_adamw.core.runtime_hooks import ZipSRPlugin
    from zipsr_adamw.runtime.grad_pipeline import NonFiniteGradGuard
    torch.manual_seed(11)
    p_bf = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p_f32 = nn.Parameter(torch.randn(64, dtype=torch.float32))
    p_bad = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    mod = nn.Module(); mod.p_bf, mod.p_f32, mod.p_bad = p_bf, p_f32, p_bad
    opt = ZipSRAdamW(mod, lr=1e-2, weight_decay=0.0, use_triton=False)
    seen_nf: list[bool] = []
    class _Obs(ZipSRPlugin):
        name = "test_obs"
        def on_step_post(self, _o: Any, ctx: Any) -> None:
            seen_nf.append(bool(ctx.has_nonfinite))
    opt.register_plugin(NonFiniteGradGuard(step_in_backward_mode="zdr2_rollback"))
    opt.register_plugin(_Obs())
    ctl = ZipsrEmb32StepController(mod, opt, step_in_backward=True)
    ctl.install_backward_hooks()
    # Warm 1 clean step so BF16/FP32 optimizer state is initialized.
    for p in (p_bf, p_f32, p_bad):
        p.grad = torch.ones_like(p) * 0.05
    ctl._step_param_from_hook(p_bf, p_bf, id(p_bf))
    ctl._step_param_from_hook(p_f32, p_f32, id(p_f32))
    ctl._step_param_from_hook(p_bad, p_bad, id(p_bad))
    r0 = ctl.step()
    assert r0["nonfinite_detected"] is False and seen_nf == [False]
    bf0, f32_0, bad0 = p_bf.detach().clone(), p_f32.detach().clone(), p_bad.detach().clone()
    st_bf0 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in opt.state[p_bf].items()}
    # Mixed BF16 + FP32 step where p_bad hits NaN AFTER p_bf already stepped.
    p_bf.grad = torch.full_like(p_bf, 0.2)
    p_f32.grad = torch.full_like(p_f32, 0.2)
    p_bad.grad = torch.full_like(p_bad, float("nan"))
    ctl._step_param_from_hook(p_bf, p_bf, id(p_bf))
    ctl._step_param_from_hook(p_f32, p_f32, id(p_f32))
    ctl._step_param_from_hook(p_bad, p_bad, id(p_bad))
    r1 = ctl.step()
    assert r1["nonfinite_detected"] is True and seen_nf == [False, True]
    assert torch.equal(p_bf.detach().view(torch.uint16), bf0.view(torch.uint16))
    assert torch.equal(p_f32.detach(), f32_0)
    assert torch.equal(p_bad.detach().view(torch.uint16), bad0.view(torch.uint16))
    for k, v0 in st_bf0.items():
        cur = opt.state[p_bf][k]
        assert torch.equal(cur, v0) if isinstance(v0, torch.Tensor) else cur == v0
