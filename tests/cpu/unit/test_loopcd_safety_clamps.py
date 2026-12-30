# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for cleanroom `LoopCD`, adapters, and `WBF-ENG-03/04` safety clamps."""
from __future__ import annotations

import pytest
import torch

from zipsr_adamw.integrations.engram.loopcd import (
    Dory2Adapter,
    HuginnAdapter,
    OuroAdapter,
    detect_hard_tokens,
    extract_last_token_2d,
    loopcd_apple_hidden,
    loopcd_apple_logits,
    loopcd_postech_logits,
)
from zipsr_adamw.integrations.engram.loopcd_guards import (
    ThinkLoopWatchdog,
    audit_and_patch_dory2_chat_template,
    clamp_delta_tv_fp32,
    gate_alpha_by_precision_tier,
)


def test_loopcd_postech_and_apple_operators() -> None:
    z_e = torch.tensor([[1.0, 2.0, -3.0, 0.5]])
    z_l = torch.tensor([[1.2, 4.0, -2.0, 0.1]])
    for lam in (0.1, 0.2, 0.3):
        s = loopcd_postech_logits(z_e, z_l, lam=lam, alpha=0.1)
        assert s.dtype == torch.float32 and bool(torch.isfinite(s[0, 1]))
        assert bool(torch.isneginf(s[0, 2]))  # masked outside V_head

    # Hard-token detection (d >= 1.5).
    z0 = torch.tensor([[5.0, 1.0, 0.0]])  # margin = +4.0
    z1 = torch.tensor([[2.0, 1.5, 0.0]])  # margin = +0.5 -> d = 3.5 >= 1.5
    d, hard = detect_hard_tokens([z0, z1], margin_threshold=1.5)
    assert float(d.item()) == pytest.approx(3.5) and bool(hard.item()) is True

    # LoopCD-Apple hidden & logits + omega > 0.6 rejection.
    h_e, h_l = torch.zeros(2, 4), torch.ones(2, 4)
    assert torch.allclose(loopcd_apple_hidden(h_e, h_l, omega=0.25), torch.full((2, 4), 1.25))
    with pytest.raises(ValueError, match="omega"):
        loopcd_apple_hidden(h_e, h_l, omega=0.7)
    with pytest.raises(ValueError, match="omega"):
        loopcd_apple_logits(z_e, z_l, omega=0.65)
    z_ad, w_eff = loopcd_apple_logits(z_e, z_l, adaptive=True, omega_max=0.8)
    assert z_ad.shape == z_l.shape and 0.0 <= float(w_eff.item()) <= 0.8


def test_wbf_eng_03_high_entropy_delta_tv_fallback_and_2d_cu_seqlens() -> None:
    # High-entropy tail case: V_head holds top-1 token while uniform tail holds > 0.25 probability mass!
    # Hard -inf tail mask would force Delta_TV >> 0.025 even at alpha_cd -> 0+; must revert to z_R!
    v = 100
    z_e = torch.zeros(1, v)
    z_e[0, 0] = 3.0  # p_e[0] ~ 0.168, threshold 0.1*p_e[0] -> other tokens ~0.0084 < 0.0168 masked!
    z_l = torch.zeros(1, v)
    z_l[0, 0] = 1.0
    q_diff = torch.full((1, v), 1.0 / v)
    z_out, a_eff, dtv, bypassed = clamp_delta_tv_fp32(
        z_e, z_l, alpha_cd=0.25, alpha_plaus=0.1, max_delta_tv=0.025, bypass_tv=0.0, q_probs=q_diff
    )
    assert bypassed is True and a_eff == 0.0 and dtv == 0.0
    assert torch.equal(z_out, z_l.to(torch.float32))

    # Fast bypass when TV(q, p_R) < 0.05 and argmax matches.
    _, a_bp, dtv_bp, is_bp = clamp_delta_tv_fp32(z_e, z_l, alpha_cd=0.2, bypass_tv=0.05)
    assert is_bp is True and a_bp == 0.0 and dtv_bp == 0.0

    # Adapter hook & WBF-ENG-03 2D cu_seqlens unpacking checks.
    dory = Dory2Adapter()
    assert dory.resolve_hook_targets() == ("model.state_update", "model.loop_seam.exit_gate")
    with pytest.raises(ValueError, match="uncalibrated_lens"):
        dory.readout_logits(lambda x: x, torch.zeros(4, 8), mode="uncalibrated_lens")
    h2d = torch.arange(10 * 4, dtype=torch.float32).view(10, 4)
    with pytest.raises(ValueError, match="cu_seqlens"):
        extract_last_token_2d(h2d, batch_size=2, cu_seqlens=None)
    unpacked = extract_last_token_2d(h2d, batch_size=2, cu_seqlens=torch.tensor([0, 4, 10]))
    assert torch.equal(unpacked, h2d[[3, 9]])
    assert torch.equal(dory.readout_logits(lambda x: x, h2d, mode="cached_draft_logits", z_draft_1=z_l), z_l)

    ouro = OuroAdapter()
    assert ouro.resolve_hook_targets() == ("model.norm", "early_exit_gate")
    huginn = HuginnAdapter()
    with pytest.warns(UserWarning, match="burn-in"):
        assert huginn.resolve_early_loop(1) == 6


def test_precision_tiers_watchdog_and_wbf_eng_04_jinja_patch() -> None:
    assert gate_alpha_by_precision_tier(0.8, tier="bf16", loop_draft=False) == 0.50
    assert gate_alpha_by_precision_tier(0.8, tier="bf16", loop_draft=True) == 0.30
    assert gate_alpha_by_precision_tier(0.4, tier="loopsafe_v3_protected", lar=0.9, gdp_attn_v_protected=True, kld=0.1) == 0.25
    with pytest.warns(RuntimeWarning, match="fail-closed"):
        assert gate_alpha_by_precision_tier(0.3, tier="unprotected_lowbit") == 0.0
    with pytest.warns(RuntimeWarning, match="gate failed"):
        assert gate_alpha_by_precision_tier(0.3, tier="loopsafe_v3_protected", lar=1.1, gdp_attn_v_protected=True) == 0.0

    # ThinkLoopWatchdog repetition trip + cooldown.
    wd = ThinkLoopWatchdog(window=64, cooldown_tokens=32)
    assert wd.observe(1, 0.5, token_text="<think>") == 0.20  # halved & capped at 0.20
    tripped_at = None
    for step in range(8):
        val = wd.observe(42, 0.5)
        if val == 0.0 and wd.loopcd_watchdog_tripped:
            tripped_at = step
            break
    assert tripped_at is not None and wd.observe(99, 0.5) == 0.0  # cooldown active

    # Low-entropy collapse watchdog.
    wd_ent = ThinkLoopWatchdog(window=64, cooldown_tokens=4)
    wd_ent.observe(10, 0.4, token_text="<think>", h_cd=0.01, h_base=0.5)
    for i in range(15):
        res = wd_ent.observe(100 + i, 0.4, h_cd=0.01, h_base=0.5)
    assert res == 0.0 and wd_ent.loopcd_watchdog_tripped is True

    # Jinja bool/null patch preserves mapping/iterable branches (WBF-ENG-04(2)).
    raw_tpl = (
        "{% if args_value is mapping %}{{ args_value | tojson }}"
        "{% elif args_value is iterable and args_value is not string %}{{ args_value | tojson }}"
        "{% else %}{{ args_value | string }}{% endif %}"
    )
    patched, rep = audit_and_patch_dory2_chat_template(raw_tpl)
    assert rep["patched"] is True and rep["mapping_branch_preserved"] is True and rep["iterable_branch_preserved"] is True
    assert "args_value is mapping" in patched and "args_value is iterable" in patched
    assert "tojson | safe" in patched and rep["unquoted_null_xml_ambiguity_noted"] is True
