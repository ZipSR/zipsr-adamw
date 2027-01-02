# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract guardrail keeping default pretraining on `bf16_sr_noeco` (`3.0625 B/p`)."""
from __future__ import annotations
import json
import re
import torch
from torch import nn
import zipsr_adamw
from tests.conftest import REPO_ROOT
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
    """Defaults use `bf16_sr_noeco` (`3.0625 B/p`) and never expose stripped 2.5bp wrappers."""
    torch.manual_seed(_SEED_BASE)
    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    opt = ZipSRAdamW(model.parameters())
    assert opt.mode == "bf16_sr_noeco" and not hasattr(opt, "split_mxfp8_registry")
    assert build_zipsr_adamw(model, use_triton=False).optimizer.mode == "bf16_sr_noeco"
    assert auto_zipsr(model, backend="cpu", dry_run=True).mode == "bf16_sr_noeco"
    for name, cfg in PRESET_CONFIGS.items():
        mode = cfg.get("mode") if isinstance(cfg, dict) else getattr(cfg, "mode", None)
        assert mode in ("bf16_sr_noeco", "bf16_int8_kahan"), f"unexpected preset mode for {name}: {mode!r}"
        assert "enable_masterless_2p5bp" not in repr(cfg) and "split_mxfp8" not in repr(cfg).lower()
    abi = json.loads((REPO_ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    for sym in ("enable_masterless_2p5bp_muon", "enable_masterless_2p5bp_adamw", "pack_fsdp2_split_mxfp8_model"):
        assert sym not in zipsr_adamw.__all__ and not hasattr(zipsr_adamw, sym)
        assert sym not in abi["top_level_exports"]
def test_masterless_default_guardrail_docs_and_negative_control() -> None:
    """Positive on 5 guarded docs; negative control catches false `2.5 B/p` default claims."""
    all_errors: list[str] = []
    for rel in _GUARDED_DOCS:
        all_errors.extend(_check_masterless_doc_guardrail((REPO_ROOT / rel).read_text(encoding="utf-8"), rel))
    assert not all_errors, f"EXT-GAP-3 doc guardrail failures: {all_errors}"
    bad_errs = _check_masterless_doc_guardrail(
        "The default from-scratch pretraining uses 2.5 B/p with enable_masterless_2p5bp_adamw.", "synthetic.md"
    )
    assert "synthetic.md:missing_default_3p06_bp_disclosure" in bad_errs
    assert "synthetic.md:claims_2p5bp_is_default_pretrain" in bad_errs
    assert "synthetic.md:mentions_2p5bp_without_opt_in_qualifier" in bad_errs
