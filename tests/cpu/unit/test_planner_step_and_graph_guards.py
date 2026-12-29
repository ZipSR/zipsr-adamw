# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU regression guards for step init, Dion planner parity, graph launch, int64 coalescing, and CLI symlinks."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from tests.conftest import REPO_ROOT
from zipsr_adamw.cli.plan_memory import main as plan_memory_main
from zipsr_adamw.integrations.dion_ops import compute_dion_trunk_bytes_per_param, resolve_dion_rank
from zipsr_adamw.kernels.backend import advance_step_and_validate_lr
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory


def test_advance_step_empty_state_no_keyerror() -> None:
    st: dict[str, object] = {}
    adv = advance_step_and_validate_lr(
        st, lr=1e-3, beta1=0.9, beta2=0.95, step_counter=None,
        is_first_step=None, capturable=False, dev=torch.device("cpu"),
    )
    assert adv.ok is True
    assert adv.step_int == 1
    assert adv.is_first is True
    assert st["step"] == 1


def test_memory_planner_dion_default_matches_resolve_dion_rank() -> None:
    spec = ModelMemorySpec(
        (TensorMemoryEntry("layers.0.mlp.w", (500, 500), "bfloat16", "trunk_2d", layer_idx=0),),
        num_layers=1, hidden_size=500, vocab_size=0, label="dion_rank_check",
    )
    mp = plan_memory(spec, optimizer="dion")
    r_expected = resolve_dion_rank(500, 500)
    assert r_expected == 63
    expected_opt_b = int(compute_dion_trunk_bytes_per_param(500, 500, r_expected)["opt_bytes"])
    assert mp.static_optimizer_state_bytes == expected_opt_b


def test_plan_memory_cli_rejects_symlink_config(tmp_path: Path) -> None:
    real_cfg = tmp_path / "cfg.json"
    real_cfg.write_text('{"hidden_size": 64, "num_hidden_layers": 1, "vocab_size": 128}', encoding="utf-8")
    link_cfg = tmp_path / "cfg_link.json"
    link_cfg.symlink_to(real_cfg)
    with pytest.raises(ValueError, match="symlink"):
        plan_memory_main(["--config", str(link_cfg), "--json"])


def test_muon_wrap_launch_and_signed_coalesce_int64() -> None:
    mg_src = (REPO_ROOT / "src/zipsr_adamw/integrations/muon_graph_ops.py").read_text(encoding="utf-8")
    assert "_wrap_launch(kernel_fn)[(rows, n_blk)]" in mg_src
    assert "_wrap_launch(kernel_fn)[(n_blocks,)]" in mg_src
    assert "kernel_fn[(" not in mg_src

    mt_src = (REPO_ROOT / "src/zipsr_adamw/integrations/muon_int8_triton.py").read_text(encoding="utf-8")
    assert "register_fake" in mt_src and "_muon_prepare_fake" in mt_src and "_muon_wb_fake" in mt_src

    sc_src = (REPO_ROOT / "src/zipsr_adamw/sync/signed_delta_coalesce.py").read_text(encoding="utf-8")
    assert sc_src.count("tl.program_id(0).to(tl.int64)") == 4
    tree = ast.parse(sc_src)
    assert tree is not None
