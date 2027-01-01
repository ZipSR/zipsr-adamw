# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract guardrail locking `3.06 B/p` (`3.0625 B/p`) default pretraining path (`EXT-GAP-3`)."""
from __future__ import annotations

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
