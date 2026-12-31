# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract guards for `masterless_2p5bp` & `fsdp2_split_mxfp8` opt-in `pretrain` blocking (`G1-G6`)."""
from __future__ import annotations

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
    """Positive `sft_rlvr` warns once; Negative `workload='pretrain'` fails closed across all 3 entrypoints."""
    torch.manual_seed(SEED_BASE)
    reset_masterless_2p5bp_warnings()
    assert QUALIFICATION_STATUS == "EXPERIMENTAL_SFT_RLVR_PREFERRED"

    w = torch.randn(128, 64, dtype=torch.bfloat16) * 0.1
    named = [("layers.2.self_attn.q_proj.weight", w)]

    # Negative: workload="pretrain" fails closed by default on all 3 entrypoints.
    with pytest.raises(ValueError, match="EXPERIMENTAL_SFT_RLVR_PREFERRED"):
        enable_masterless_2p5bp_muon(None, named_params=named, world_size=4, workload="pretrain")
    with pytest.raises(ValueError, match="EXPERIMENTAL_SFT_RLVR_PREFERRED"):
        enable_masterless_2p5bp_adamw(None, named_params=named, world_size=4, workload="pretrain")
    with pytest.raises(ValueError, match="EXPERIMENTAL_SFT_RLVR_PREFERRED"):
        pack_fsdp2_split_mxfp8_model(named, world_size=4, rank=0, num_layers=8, workload="pretrain")

    # Negative: invalid workload / non-bool allow flag fail closed.
    with pytest.raises(ValueError, match="Unsupported workload"):
        pack_fsdp2_split_mxfp8_model(named, world_size=4, rank=0, num_layers=8, workload="eval")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        enable_masterless_2p5bp_adamw(
            None, named_params=named, world_size=4,
            workload="pretrain", allow_experimental_pretrain="yes",  # type: ignore[arg-type]
        )

    # Positive: default workload="sft_rlvr" works and emits one-shot UserWarning per entrypoint.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b_muon = enable_masterless_2p5bp_muon(None, named_params=named, world_size=4, workload="sft_rlvr")
        enable_masterless_2p5bp_muon(None, named_params=named, world_size=4, workload="sft_rlvr")
        b_adam = enable_masterless_2p5bp_adamw(None, named_params=named, world_size=4, workload="sft_rlvr")
        layers, _reg = pack_fsdp2_split_mxfp8_model(named, world_size=4, rank=0, num_layers=8, workload="sft_rlvr")
    assert b_muon.qualification_status == "EXPERIMENTAL_SFT_RLVR_PREFERRED"
    assert b_adam.qualification_status == "EXPERIMENTAL_SFT_RLVR_PREFERRED"
    assert layers["layers.2.self_attn.q_proj.weight"].qualification_status == "EXPERIMENTAL_SFT_RLVR_PREFERRED"
    msgs = [str(x.message) for x in caught if issubclass(x.category, UserWarning)]
    assert len(msgs) == 3
    assert all("EXPERIMENTAL_SFT_RLVR_PREFERRED" in m for m in msgs)

    # Positive: explicit allow_experimental_pretrain=True unlocks opt-in pretrain experimentation.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        layers_pt, _ = pack_fsdp2_split_mxfp8_model(
            named, world_size=4, rank=0, num_layers=8,
            workload="pretrain", allow_experimental_pretrain=True,
        )
    assert "layers.2.self_attn.q_proj.weight" in layers_pt


def test_default_entrypoints_and_public_abi_never_expose_split_mxfp8() -> None:
    """Negative: `auto_zipsr(preset='max_memory')` & `build_zipsr_adamw()` stay on `3.0625 B/p` path."""
    torch.manual_seed(SEED_BASE + 1)
    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    plan = auto_zipsr(model, preset="max_memory", backend="cpu", dry_run=True)
    assert plan.mode == "bf16_sr_noeco"
    bundle = build_zipsr_adamw(model, use_triton=False)
    assert bundle.optimizer.mode == "bf16_sr_noeco"

    for sym in ("enable_masterless_2p5bp_muon", "enable_masterless_2p5bp_adamw", "pack_fsdp2_split_mxfp8_model"):
        assert sym not in zipsr_adamw.__all__
        assert not hasattr(zipsr_adamw, sym)
    abi = json.loads((REPO_ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    for sym in ("enable_masterless_2p5bp_muon", "enable_masterless_2p5bp_adamw", "pack_fsdp2_split_mxfp8_model"):
        assert sym not in abi["top_level_exports"]
