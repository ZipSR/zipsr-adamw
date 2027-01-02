# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_masterless_2p5bp_optin_guard, test_masterless_default_guardrail)."""
from __future__ import annotations

# --- consolidated from test_masterless_2p5bp_optin_guard.py ---
import json
import warnings

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.auto_config import auto_zipsr
from zipsr_adamw.integrations.fsdp2_split_mxfp8 import pack_fsdp2_split_mxfp8_model
from zipsr_adamw.integrations.masterless_2p5bp import (
    QUALIFICATION_STATUS,
    enable_masterless_2p5bp_adamw,
    enable_masterless_2p5bp_muon,
    reset_masterless_2p5bp_warnings,
)
from zipsr_adamw.runtime.builder import build_zipsr_adamw

SEED_BASE = 4201


def test_masterless_2p5bp_optin_and_fsdp2_workload_guards() -> None:
    """Positive `pretrain+w_rec` passes directly; Negative `pretrain+e4m3` fails closed on all 3 entrypoints."""
    torch.manual_seed(SEED_BASE)
    reset_masterless_2p5bp_warnings()
    assert QUALIFICATION_STATUS == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"

    w = torch.randn(128, 64, dtype=torch.bfloat16) * 0.1
    named = [("layers.2.self_attn.q_proj.weight", w)]

    # Negative: workload="pretrain" + forward_materialize="e4m3" fails closed across all 3 entrypoints.
    with pytest.raises(ValueError, match=r"\+0\.003247 nats"):
        enable_masterless_2p5bp_muon(
            None, named_params=named, world_size=4, workload="pretrain", forward_materialize="e4m3"
        )
    with pytest.raises(ValueError, match=r"\+0\.003247 nats"):
        enable_masterless_2p5bp_adamw(
            None, named_params=named, world_size=4, workload="pretrain", forward_materialize="e4m3"
        )
    with pytest.raises(ValueError, match=r"\+0\.003247 nats"):
        pack_fsdp2_split_mxfp8_model(
            named, world_size=4, rank=0, num_layers=8, workload="pretrain", forward_materialize="e4m3"
        )

    # Negative: invalid workload / forward_materialize / non-bool allow flag fail closed.
    with pytest.raises(ValueError, match="Unsupported workload"):
        pack_fsdp2_split_mxfp8_model(named, world_size=4, rank=0, num_layers=8, workload="eval")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported forward_materialize"):
        enable_masterless_2p5bp_adamw(
            None, named_params=named, world_size=4, workload="pretrain", forward_materialize="fp8"  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="bool"):
        enable_masterless_2p5bp_adamw(
            None, named_params=named, world_size=4,
            workload="pretrain", allow_experimental_pretrain="yes",  # type: ignore[arg-type]
        )

    # Positive: workload="pretrain" with default forward_materialize="w_rec" passes without secondary flag.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b_muon = enable_masterless_2p5bp_muon(None, named_params=named, world_size=4, workload="pretrain")
        enable_masterless_2p5bp_muon(None, named_params=named, world_size=4, workload="pretrain")
        b_adam = enable_masterless_2p5bp_adamw(None, named_params=named, world_size=4, workload="pretrain")
        layers, _reg = pack_fsdp2_split_mxfp8_model(named, world_size=4, rank=0, num_layers=8, workload="pretrain")
    assert b_muon.qualification_status == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"
    assert b_adam.qualification_status == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"
    assert b_muon.forward_materialize == "w_rec" and b_adam.forward_materialize == "w_rec"
    assert layers["layers.2.self_attn.q_proj.weight"].qualification_status == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"
    assert layers["layers.2.self_attn.q_proj.weight"].forward_materialize == "w_rec"
    msgs = [str(x.message) for x in caught if issubclass(x.category, UserWarning)]
    assert len(msgs) == 3
    assert all("PRETRAIN_QUALIFIED_WITH_WREC_EXPORT" in m for m in msgs)

    # Positive: explicit allow_experimental_pretrain=True unlocks opt-in pure e4m3 pretrain experimentation.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        layers_pt, _ = pack_fsdp2_split_mxfp8_model(
            named, world_size=4, rank=0, num_layers=8,
            workload="pretrain", forward_materialize="e4m3", allow_experimental_pretrain=True,
        )
    assert layers_pt["layers.2.self_attn.q_proj.weight"].forward_materialize == "e4m3"


def test_default_entrypoints_and_public_abi_never_expose_split_mxfp8() -> None:
    """Negative: `auto_zipsr(preset='max_memory')` & `build_zipsr_adamw()` stay on `3.0625 B/p` path; `pretrain_2p5bp` is explicit."""
    torch.manual_seed(SEED_BASE + 1)
    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    plan = auto_zipsr(model, preset="max_memory", backend="cpu", dry_run=True)
    assert plan.mode == "bf16_sr_noeco"
    bundle = build_zipsr_adamw(model, use_triton=False)
    assert bundle.optimizer.mode == "bf16_sr_noeco"

    # Layer-3 explicit preset="pretrain_2p5bp" plans Split-MXFP8 bytes and fails closed on layer_pager / e4m3.
    plan_2p5 = auto_zipsr(model, preset="pretrain_2p5bp", backend="cpu", dry_run=True)
    assert plan_2p5.mode == "split_mxfp8_wrec"
    assert "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT" in plan_2p5.reason
    assert plan_2p5.static_weight_bytes <= plan.static_weight_bytes
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        h_2p5 = auto_zipsr(model, preset="pretrain_2p5bp", backend="cpu", dry_run=False)
    assert h_2p5.tier == "split_mxfp8"
    assert h_2p5.raw.forward_materialize == "w_rec"
    with pytest.raises(ValueError, match=r"\+0\.003247 nats"):
        auto_zipsr(model, preset="pretrain_2p5bp", backend="cpu", forward_materialize="e4m3", dry_run=False)
    with pytest.raises(MemoryError, match="infeasible"):
        auto_zipsr(model, preset="pretrain_2p5bp", backend="cpu", vram_budget_gb=0.00001, dry_run=False)
    layered = nn.Module()
    layered.layers = nn.ModuleList([nn.Linear(256, 256, bias=False) for _ in range(8)])
    lp_budget = 0.002
    lp_plan = auto_zipsr(layered, preset="pretrain_2p5bp", backend="cpu", vram_budget_gb=lp_budget, dry_run=True)
    if lp_plan.recommended_tier != "layer_pager":
        lp_budget = float(lp_plan.estimated_total_peak_bytes) / float(1024**3) * 0.65
        lp_plan = auto_zipsr(layered, preset="pretrain_2p5bp", backend="cpu", vram_budget_gb=lp_budget, dry_run=True)
    assert lp_plan.recommended_tier == "layer_pager", lp_plan.reason
    with pytest.raises(NotImplementedError, match="layer_pager"):
        auto_zipsr(layered, preset="pretrain_2p5bp", backend="cpu", vram_budget_gb=lp_budget, dry_run=False)

    for sym in ("enable_masterless_2p5bp_muon", "enable_masterless_2p5bp_adamw", "pack_fsdp2_split_mxfp8_model"):
        assert sym not in zipsr_adamw.__all__
        assert not hasattr(zipsr_adamw, sym)
    abi = json.loads((REPO_ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    for sym in ("enable_masterless_2p5bp_muon", "enable_masterless_2p5bp_adamw", "pack_fsdp2_split_mxfp8_model"):
        assert sym not in abi["top_level_exports"]

# --- consolidated from test_masterless_default_guardrail.py ---
import re

import torch
from torch import nn

import zipsr_adamw
from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations import masterless_2p5bp
from zipsr_adamw.integrations.auto_config import auto_zipsr
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime.builder import build_zipsr_adamw
from zipsr_adamw.runtime.presets import PRESET_CONFIGS

_SEED_BASE = 4201
_GUARDED_DOCS: tuple[str, ...] = (
    "README.md",
    "llms.txt",
    "docs/llms.txt",
    "docs/architecture.md",
    "docs/FAQ.md",
)
_FORBIDDEN_DEFAULT_RE = re.compile(
    r"(?:default(?:s)?\s+(?:from[- ]scratch\s+)?pretrain(?:ing)?\s+(?:uses?|is)\s+`?2\.5\s*B/p"
    r"|2\.5\s*B/p`?\s+is\s+the\s+default\s+(?:from[- ]scratch\s+)?pretrain)",
    flags=re.IGNORECASE,
)


def _check_masterless_doc_guardrail(text: str, rel: str) -> list[str]:
    errs: list[str] = []
    if "3.06 B/p" not in text and "3.0625 B/p" not in text and "3.0625" not in text:
        errs.append(f"{rel}:missing_default_3p06_bp_disclosure")
    if _FORBIDDEN_DEFAULT_RE.search(text):
        errs.append(f"{rel}:claims_2p5bp_is_default_pretrain")
    if "enable_masterless_2p5bp_" in text and "opt-in" not in text.lower():
        errs.append(f"{rel}:mentions_2p5bp_without_opt_in_qualifier")
    return errs


def test_default_optimizers_and_presets_keep_3p06_masterless_path() -> None:
    """Positive: defaults use `bf16_sr_noeco` (`3.0625 B/p`) and never auto-enable `2.5 B/p`."""
    torch.manual_seed(_SEED_BASE)
    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    opt = ZipSRAdamW(model.parameters())
    assert opt.mode == "bf16_sr_noeco"
    assert not hasattr(opt, "split_mxfp8_registry")

    bundle = build_zipsr_adamw(model)
    assert bundle.optimizer.mode == "bf16_sr_noeco"

    plan = auto_zipsr(model, backend="cpu", dry_run=True)
    assert plan.mode == "bf16_sr_noeco"

    for name, cfg in PRESET_CONFIGS.items():
        mode = cfg.get("mode") if isinstance(cfg, dict) else getattr(cfg, "mode", None)
        assert mode in ("bf16_sr_noeco", "bf16_int8_kahan"), f"unexpected preset mode for {name}: {mode!r}"
        assert "enable_masterless_2p5bp" not in repr(cfg)
        assert "split_mxfp8" not in repr(cfg).lower()

    assert "enable_masterless_2p5bp_muon" not in zipsr_adamw.__all__
    assert "enable_masterless_2p5bp_adamw" not in zipsr_adamw.__all__
    assert masterless_2p5bp.QUALIFICATION_STATUS == "PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"


def test_masterless_default_guardrail_docs_and_negative_control() -> None:
    """Positive on 5 guarded docs; negative control catches false `2.5 B/p` default claims."""
    all_errors: list[str] = []
    for rel in _GUARDED_DOCS:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        all_errors.extend(_check_masterless_doc_guardrail(txt, rel))
    assert not all_errors, f"EXT-GAP-3 doc guardrail failures: {all_errors}"

    bad_claim = "The default from-scratch pretraining uses 2.5 B/p with enable_masterless_2p5bp_adamw."
    bad_errs = _check_masterless_doc_guardrail(bad_claim, "synthetic.md")
    assert "synthetic.md:missing_default_3p06_bp_disclosure" in bad_errs
    assert "synthetic.md:claims_2p5bp_is_default_pretrain" in bad_errs
    assert "synthetic.md:mentions_2p5bp_without_opt_in_qualifier" in bad_errs
