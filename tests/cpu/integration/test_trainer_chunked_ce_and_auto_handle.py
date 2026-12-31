# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired pos/neg tests for INTEG-02/03/05/06/07/08/11/12/13."""
from __future__ import annotations

from typing import Any, ClassVar

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.integrations.auto_config import ZipSRAutoHandle, auto_zipsr
from zipsr_adamw.integrations.rlvr import ZipSRTRLConfig, _create_zipsr_optimizer_for_trainer
from zipsr_adamw.integrations.trainers import (
    ZipSRAxolotlPlugin,
    ZipSRTrainerMixin,
    _parse_axolotl_zipsr_config,
    attach_zipsr_fullft,
    compute_chunked_ce_loss,
    make_zipsr_factory,
    resolve_base_and_lm_head,
)
from zipsr_adamw.losses import chunked_linear_cross_entropy, chunked_per_token_logps_and_entropy
from zipsr_adamw.losses.chunked_ce_impl import _chunked_logps_module_fallback
from zipsr_adamw.optim import ZipSRAdamW

_SEED_BASE = 4201


class _Cfg:
    """Plain attribute container for trainer/model configs in CPU unit tests."""

    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


class _HiddenOut:
    def __init__(self, last_hidden_state: torch.Tensor) -> None:
        self.last_hidden_state = last_hidden_state


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.lin = nn.Linear(dim, dim, bias=False)

    def forward(self, input_ids: torch.Tensor, **_kw: Any) -> _HiddenOut:
        return _HiddenOut(self.lin(self.embed(input_ids)))


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, config: Any = None, *, custom_head: bool = False) -> None:
        super().__init__()
        self.model = _TinyBackbone(vocab, dim)
        self.lm_head: nn.Module = _CustomLinear(dim, vocab) if custom_head else nn.Linear(dim, vocab, bias=False)
        self.config = config
        self.std_calls = 0

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_kw: Any) -> dict[str, torch.Tensor]:
        self.std_calls += 1
        h = self.model(input_ids).last_hidden_state
        logits = self.lm_head(h)
        loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1)) if labels is not None else logits.sum() * 0.0
        return {"loss": loss, "logits": logits}


class _CustomLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * 1.5


def test_integ06_moe_nested_softcap_and_output_embeddings_guards() -> None:
    torch.manual_seed(_SEED_BASE)
    dense = _TinyCausalLM(config=_Cfg())
    assert resolve_base_and_lm_head(dense) is not None

    # INTEG-06.1: MoE aux loss configs fail closed and preserve aux loss.
    for bad_cfg in (
        _Cfg(output_router_logits=True),
        _Cfg(router_aux_loss_coef=0.01),
        _Cfg(num_local_experts=8),
        _Cfg(num_experts=4),
    ):
        assert resolve_base_and_lm_head(_TinyCausalLM(config=bad_cfg)) is None
    inp = torch.randint(0, 32, (2, 6))
    assert compute_chunked_ce_loss(dense, {"input_ids": inp, "labels": inp, "output_router_logits": True}) is None

    # INTEG-06.2: nested text_config softcap / non-unit logit_scale fail closed.
    for nested_cfg in (
        _Cfg(text_config=_Cfg(final_logit_softcapping=30.0)),
        _Cfg(llm_config=_Cfg(attn_logit_softcapping=50.0)),
        _Cfg(language_config=_Cfg(logit_scale=2.0)),
        _Cfg(logits_scaling=0.5),
    ):
        assert resolve_base_and_lm_head(_TinyCausalLM(config=nested_cfg)) is None

    # INTEG-06.3: get_output_embeddings() works; custom nn.Linear subclass rejected.
    class _AltHeadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = _TinyBackbone()
            self._out = nn.Linear(16, 32, bias=False)

        def get_output_embeddings(self) -> nn.Module:
            return self._out

    res_alt = resolve_base_and_lm_head(_AltHeadModel())
    assert res_alt is not None and isinstance(res_alt[1], nn.Linear)
    assert resolve_base_and_lm_head(_TinyCausalLM(config=_Cfg(), custom_head=True)) is None


def test_integ02_08_axolotl_config_parsing_yaml_and_callable_factory() -> None:
    torch.manual_seed(_SEED_BASE + 1)
    cfg = _Cfg(
        learning_rate=3e-5,
        weight_decay=0.02,
        gradient_accumulation_steps=4,
        adam_beta1=0.85,
        adam_beta2=0.98,
        adam_epsilon=1e-7,
        zipsr_chunked_ce=True,
        zipsr_chunk_size=1024,
        zipsr_weight_mode="bf16_int8_kahan",
        zipsr_use_cautious=False,
        zipsr_state_format="packed",
        zipsr_cpu_offload=False,
        optimizer_kwargs={"use_triton": False, "emb_state_fp32": True},
    )
    opt_kw, tcfg = _parse_axolotl_zipsr_config(cfg)
    assert opt_kw["mode"] == "bf16_int8_kahan" and opt_kw["use_cautious"] is False
    assert opt_kw["state_format"] == "packed" and opt_kw["emb_state_fp32"] is True
    assert opt_kw["betas"] == (0.85, 0.98) and opt_kw["eps"] == 1e-7
    assert tcfg["chunked_ce"] is True and tcfg["chunk_size"] == 1024

    with pytest.raises(ValueError, match="Unknown Axolotl zipsr_"):
        _parse_axolotl_zipsr_config(_Cfg(zipsr_chunkd_ce=True))
    with pytest.raises(ValueError, match="deprecated"):
        _parse_axolotl_zipsr_config(_Cfg(zipsr_cpu_offload=True))

    # Both shipped YAML configs parse with zero unknown zipsr_* keys.
    yaml_mod = pytest.importorskip("yaml")
    for rel in ("examples/axolotl_zipsr_config.yaml", "examples/recipes/zipsr_fullft_7b.yaml"):
        parsed = yaml_mod.safe_load((REPO_ROOT / rel).read_text(encoding="utf-8"))
        _parse_axolotl_zipsr_config(parsed)

    # INTEG-08: get_optimizer_cls_and_kwargs returns a callable factory, never an instance.
    plugin = ZipSRAxolotlPlugin(use_triton=False)
    m = nn.Linear(16, 16)
    cls_or_fn, kw = plugin.get_optimizer_cls_and_kwargs(cfg, model=m)
    assert callable(cls_or_fn) and not isinstance(cls_or_fn, torch.optim.Optimizer)
    built = cls_or_fn(m.parameters(), **kw)
    assert isinstance(built, ZipSRAdamW) and built.mode == "bf16_int8_kahan"

    cls_none, _kw_none = plugin.get_optimizer_cls_and_kwargs(cfg, model=None)
    assert cls_none is ZipSRAdamW


def test_integ03_07_softcap_before_temp_and_ce_validation() -> None:
    torch.manual_seed(_SEED_BASE + 2)
    h = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
    b = torch.randn(32, dtype=torch.float32, requires_grad=True)
    t = torch.randint(0, 32, (2, 5), dtype=torch.long)
    softcap, temp = 30.0, 2.0

    # Reference: softcap(z) / T
    z_raw = F.linear(h[:, :-1, :].reshape(-1, 16), w, b)
    z_ok = (softcap * torch.tanh(z_raw / softcap)) / temp
    lp_all = F.log_softmax(z_ok, dim=-1)
    probs = torch.exp(lp_all)
    tgt = t[:, 1:].reshape(-1)
    ref_lp = lp_all.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).reshape(2, 4)
    ref_ent = -(probs * lp_all).sum(dim=-1).reshape(2, 4)
    g_lp, g_ent = torch.randn_like(ref_lp), torch.randn_like(ref_ent)
    ((ref_lp * g_lp).sum() + (ref_ent * g_ent).sum()).backward()
    ref_gh, ref_gw, ref_gb = h.grad.detach().clone(), w.grad.detach().clone(), b.grad.detach().clone()

    # Wrong order: softcap(z / T) must differ > 1.0 when logits are scaled aggressively.
    h_big = h.detach().clone() * 20.0
    z_big = F.linear(h_big[:, :-1, :].reshape(-1, 16), w.detach(), b.detach())
    lp_ref_big = F.log_softmax((softcap * torch.tanh(z_big / softcap)) / temp, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lp_bad_big = F.log_softmax(softcap * torch.tanh((z_big / temp) / softcap), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    assert float((lp_ref_big - lp_bad_big).abs().max().item()) > 1.0

    h2, w2, b2 = h.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
    got_lp, got_ent = chunked_per_token_logps_and_entropy(h2, w2, t, lm_head_bias=b2, temperature=temp, compute_entropy=True, logit_softcapping=softcap, chunk_size=3)
    assert got_ent is not None
    assert float((got_lp - ref_lp.detach()).abs().max().item()) <= 1e-5
    assert float((got_ent - ref_ent.detach()).abs().max().item()) <= 1e-5
    ((got_lp * g_lp).sum() + (got_ent * g_ent).sum()).backward()
    assert float((h2.grad - ref_gh).abs().max().item()) <= 1e-5
    assert float((w2.grad - ref_gw).abs().max().item()) <= 1e-5
    assert float((b2.grad - ref_gb).abs().max().item()) <= 1e-5

    # Fallback path matches softcap(z) / T as well.
    lin = nn.Linear(16, 32, bias=True)
    with torch.no_grad():
        lin.weight.copy_(w.detach())
        lin.bias.copy_(b.detach())
    fb_lp, fb_ent = _chunked_logps_module_fallback(
        h.detach()[:, :-1, :].reshape(-1, 16), lin, tgt, lm_head_bias=None,
        chunk_size=3, temperature=temp, compute_entropy=True, ignore_index=-100, logit_softcapping=softcap,
    )
    assert fb_ent is not None and float((fb_lp.reshape(2, 4) - ref_lp.detach()).abs().max().item()) <= 1e-5

    # INTEG-07: strict logit_scale_divide & reduction='sum' + n_items validation.
    h3 = torch.randn(4, 16)
    lbl = torch.randint(0, 32, (4,))
    ref_ce = F.cross_entropy(lin(h3) / 2.0, lbl)
    got_ce = chunked_linear_cross_entropy(h3, lin.weight, lbl, bias=lin.bias, logit_scale_divide=2.0)
    assert float((ref_ce - got_ce).abs().item()) <= 1e-5
    for bad_div in (0.0, -2.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="logit_scale_divide"):
            chunked_linear_cross_entropy(h3, lin.weight, lbl, logit_scale_divide=bad_div)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_items"):
        chunked_linear_cross_entropy(h3, lin.weight, lbl, reduction="sum", n_items=10)
    assert float(chunked_linear_cross_entropy(h3, lin.weight, torch.full_like(lbl, -100)).item()) == 0.0


def test_integ05_11_12_13_trainer_wiring_amp_controller_and_auto_handle() -> None:
    torch.manual_seed(_SEED_BASE + 3)
    # INTEG-05: attach_zipsr_fullft wires compute_loss when use_chunked_ce=True.
    calls: list[int] = []
    class _HostTrainer:
        def __init__(self) -> None:
            self.model = _TinyCausalLM(config=_Cfg())
            self.args = _Cfg(learning_rate=1e-4, weight_decay=0.01, gradient_accumulation_steps=1, bf16=False, fp16=False)
            self.optimizer = None
            self.callbacks: list[Any] = []
        def add_callback(self, cb: Any) -> None:
            self.callbacks.append(cb)
        def compute_loss(self, model: nn.Module, inputs: dict[str, Any], return_outputs: bool = False, num_items_in_batch: Any = None) -> Any:
            calls.append(1)
            return model(**inputs)["loss"]

    tr_on = _HostTrainer()
    b_on = attach_zipsr_fullft(tr_on, vram_budget_gb=16.0, use_chunked_ce=True, use_liger=False, pin_memory=False)
    try:
        x = torch.randint(0, 32, (2, 6))
        loss_c = tr_on.compute_loss(tr_on.model, {"input_ids": x, "labels": x})
        assert torch.isfinite(loss_c) and tr_on.model.std_calls == 0 and calls == []
    finally:
        b_on.detach()

    tr_off = _HostTrainer()
    b_off = attach_zipsr_fullft(tr_off, vram_budget_gb=16.0, use_chunked_ce=False, use_liger=False, pin_memory=False)
    try:
        x = torch.randint(0, 32, (2, 6))
        tr_off.compute_loss(tr_off.model, {"input_ids": x, "labels": x})
        assert tr_off.model.std_calls == 1 and len(calls) == 1
    finally:
        b_off.detach()

    # INTEG-11: TrainerMixin without bf16/fp16 defaults cast_2d_to_bf16=False (FP32 forward succeeds).
    class _Base:
        def __init__(self, m: nn.Module, bf16: bool) -> None:
            self.model = m
            self.args = _Cfg(learning_rate=1e-4, weight_decay=0.01, gradient_accumulation_steps=1, bf16=bf16, fp16=False)
            self.optimizer = None
    class _Mixed(ZipSRTrainerMixin, _Base):
        zipsr_optimizer_overrides: ClassVar[dict[str, Any]] = {"use_triton": False}
    m_fp32 = _TinyCausalLM(config=_Cfg())
    tr_fp32 = _Mixed(m_fp32, bf16=False)
    with pytest.warns(UserWarning, match="cast_2d_to_bf16=False"):
        tr_fp32.create_optimizer()
    assert m_fp32.model.lin.weight.dtype == torch.float32
    assert torch.isfinite(m_fp32(torch.randint(0, 32, (2, 6)))["loss"])

    # INTEG-12: grad_accum=8 enables ZipsrEmb32StepController; conflict raises ValueError.
    opt_ga = make_zipsr_factory(_TinyCausalLM(), grad_accum=8, use_transient_fp32_grad=True, use_triton=False)
    assert isinstance(opt_ga, ZipSRAdamW) and isinstance(getattr(opt_ga, "step_controller", None), ZipsrEmb32StepController)
    with pytest.raises(ValueError, match="create_step_controller=True"):
        make_zipsr_factory(_TinyCausalLM(), grad_accum=8, use_transient_fp32_grad=True, create_step_controller=False, use_triton=False)
    trl_tr = _Cfg(model=_TinyCausalLM(), args=_Cfg(learning_rate=1e-4, weight_decay=0.01, gradient_accumulation_steps=8, bf16=False, fp16=False), optimizer=None)
    _create_zipsr_optimizer_for_trainer(trl_tr, ZipSRTRLConfig(zipsr_kwargs={"use_triton": False, "use_transient_fp32_grad": True}))
    assert isinstance(getattr(trl_tr, "zipsr_controller", None), ZipsrEmb32StepController)

    # INTEG-13: ZipSRAutoHandle unified interface + exclude_modules propagation.
    m_auto = nn.Sequential(nn.Embedding(32, 64), nn.Linear(64, 64, bias=False))
    h_res = auto_zipsr(m_auto, backend="cpu", vram_budget_gb=12.0, exclude_modules=("0",))
    assert isinstance(h_res, ZipSRAutoHandle) and h_res.tier == "resident" and h_res.optimizer is not None and h_res.backend == "cpu"
    h_res.close()
    h_z3 = auto_zipsr(m_auto, backend="cpu", deepspeed_zero3=True, exclude_modules=("custom_mod",))
    assert isinstance(h_z3, ZipSRAutoHandle) and h_z3.tier == "deepspeed_zero3" and h_z3.optimizer is h_z3.raw
    assert h_z3.raw.bridge.exclude_modules == ("custom_mod",)
    h_z3.close()
    class _LayeredModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(512, 512, bias=False) for _ in range(16)])

    m_lp = _LayeredModel()
    lp_budget = 0.015
    plan_lp = auto_zipsr(m_lp, backend="cpu", vram_budget_gb=lp_budget, dry_run=True)
    if plan_lp.recommended_tier != "layer_pager":
        for cand in (0.01, 0.012, 0.018, 0.02, 0.025, 0.03):
            p_cand = auto_zipsr(m_lp, backend="cpu", vram_budget_gb=cand, dry_run=True)
            if p_cand.recommended_tier == "layer_pager":
                lp_budget, plan_lp = cand, p_cand
                break
    assert plan_lp.recommended_tier == "layer_pager"
    with pytest.raises(NotImplementedError, match="exclude_modules"):
        auto_zipsr(m_lp, backend="cpu", vram_budget_gb=lp_budget, exclude_modules=("custom_mod",))
