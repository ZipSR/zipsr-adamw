# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_axolotl_llamafactory_adapters, test_torchtitan_and_trainer_setup)."""
from __future__ import annotations

# --- consolidated from test_axolotl_llamafactory_adapters.py ---
import ast
import subprocess
import sys

from tests.conftest import REPO_ROOT

def test_examples_rlvr_parse_cleanly() -> None:
    examples_dir = REPO_ROOT / "examples"
    assert examples_dir.is_dir()
    py_examples = sorted(examples_dir.glob("*.py"))
    assert py_examples, "Expected at least one example script under examples/"
    for ex in py_examples:
        ast.parse(ex.read_text(encoding="utf-8"), filename=ex.name)

def test_integrations_trainers_lazy_import_without_optional_frameworks() -> None:
    probe = (
        "import sys\n"
        "sys.path[:0] = [sys.argv[1]]\n"
        "for mod in ('axolotl', 'llamafactory', 'trl', 'transformers'):\n"
        "    sys.modules[mod] = None\n"
        "import zipsr_adamw.integrations as integ\n"
        "assert hasattr(integ, 'ZipSRTailSwitchCallback')\n"
        "assert hasattr(integ, 'ZipSRWeightSync')\n"
        "print('ADAPTER_LAZY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ADAPTER_LAZY_OK" in proc.stdout

# --- consolidated from test_torchtitan_and_trainer_setup.py ---
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.torchtitan_adapter import (
    ZipSRTorchTitanConfig,
    ZipSRTorchTitanContainer,
    build_zipsr_torchtitan_optimizers,
    guard_no_cpu_dtensor_from_local,
)
from zipsr_adamw.integrations.trainer_setup import (
    detect_activation_checkpointing_api,
    enable_model_checkpointing,
    make_trl_zipsr_optimizer,
    setup_zipsr_optimizer,
)

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


class _NewCheckpointModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 32)
        self.fc = nn.Linear(32, 32, bias=False)
        self.is_activation_checkpointing = False
        self.last_kwargs: dict[str, Any] = {}

    def activation_checkpointing_enable(self, **kwargs: Any) -> None:
        self.is_activation_checkpointing = True
        self.last_kwargs = dict(kwargs)

    def activation_checkpointing_disable(self) -> None:
        self.is_activation_checkpointing = False


class _LegacyCheckpointModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(32, 32, bias=False)
        self.is_gradient_checkpointing = False

    def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
        self.is_gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.is_gradient_checkpointing = False


class _EnabledScaler:
    def is_enabled(self) -> bool:
        return True


class _GpuDeviceMeshSpec:
    device_type = "cuda"


@dataclass
class _TitanOptCfg:
    lr: float = 1e-4
    weight_decay: float = 0.01
    eps: float = 1e-8
    early_step_in_backward: bool = False
    max_norm: float = 0.0
    grad_accum: int = 1


@dataclass
class _TRLArgs:
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    fp16: bool = False
    activation_checkpointing: bool = True


def test_torchtitan_container_init_state_hooks_meta_and_toml() -> None:
    part = nn.Sequential(nn.Linear(64, 64, bias=False).to(dtype=torch.bfloat16))
    cfg = ZipSRTorchTitanConfig(lr=1e-4, use_triton=False, state_format="subclass")
    cont = ZipSRTorchTitanContainer([part], cfg)
    assert len(cont) == 1
    events: list[str] = []
    cont.register_step_pre_hook(lambda _c, _a, _k: events.append("pre"))
    cont.register_step_post_hook(lambda _c, _a, _k: events.append("post"))
    cont.register_state_dict_post_hook(lambda _c, _sd: events.append("sd"))

    for opt in cont:
        for grp in opt.param_groups:
            assert "param_names" in grp and "capturable" in grp

    cont.init_state()
    assert cont.max_recorded_step() == 0
    sd = cont.state_dict()
    assert sd["state_format"] == "subclass"
    assert sd["zipsr_meta"]
    assert "sd" in events
    cont.load_state_dict(sd)

    part[0].weight.grad = torch.ones_like(part[0].weight) * 0.01
    cont.step()
    assert cont.max_recorded_step() == 1
    assert events == ["sd", "pre", "post"]
    cont.zero_grad()
    assert part[0].weight.grad is None

    era_a = build_zipsr_torchtitan_optimizers([part], _TitanOptCfg(), use_triton=False)
    assert isinstance(era_a, ZipSRTorchTitanContainer)

    with pytest.raises(ValueError, match="early_step_in_backward"):
        ZipSRTorchTitanContainer([part], ZipSRTorchTitanConfig(early_step_in_backward=True, max_norm=1.0, use_triton=False))
    with pytest.raises(ValueError, match="DTensor"):
        ZipSRTorchTitanContainer([part], ZipSRTorchTitanConfig(expect_dtensor=True, use_triton=False))
    with pytest.raises(ValueError, match="DTensor.from_local"):
        guard_no_cpu_dtensor_from_local(torch.zeros(4), _GpuDeviceMeshSpec())

    toml_path = REPO_ROOT / "examples" / "torchtitan_zipsr_config.toml"
    parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    for section in ("job", "model", "optimizer", "lr_scheduler", "training", "parallelism", "checkpoint", "activation_checkpoint"):
        assert section in parsed
    assert parsed["optimizer"]["early_step_in_backward"] is False


def test_trainer_setup_six_guards_and_trl_tuple() -> None:
    m_new = _NewCheckpointModel()
    m_new.eval()
    assert detect_activation_checkpointing_api(m_new)["api_family"] == "activation"
    with pytest.warns(UserWarning, match=r"\.eval\(\)"):
        opt, sched = make_trl_zipsr_optimizer(m_new, _TRLArgs(), use_triton=False)
    assert opt is not None and sched is None
    assert m_new.training is True
    assert m_new.is_activation_checkpointing is True
    assert "activation_checkpointing_kwargs" in m_new.last_kwargs

    m_old = _LegacyCheckpointModel()
    assert enable_model_checkpointing(m_old) == "gradient"
    assert m_old.is_gradient_checkpointing is True

    with pytest.raises(ValueError, match="max_grad_norm=0.0"):
        setup_zipsr_optimizer(m_old, allow_layer_pager=True, max_grad_norm=1.0, use_triton=False)
    with pytest.raises(ValueError, match="GRADSCALER_BF16_CONFLICT"):
        setup_zipsr_optimizer(m_old, scaler=_EnabledScaler(), use_triton=False)
    with pytest.raises(ValueError, match="GRADSCALER_BF16_CONFLICT"):
        setup_zipsr_optimizer(m_old, fp16=True, use_triton=False)
    with pytest.raises(ValueError, match="max_grad_norm=0.0"):
        setup_zipsr_optimizer(m_old, step_in_backward=True, max_grad_norm=1.0, use_triton=False)
    with pytest.raises(ValueError, match="automatic_optimization=False"):
        setup_zipsr_optimizer(m_old, step_in_backward=True, max_grad_norm=0.0, lightning_auto_opt=True, use_triton=False)

    m_bad_bf16 = _NewCheckpointModel()
    m_bad_bf16.embed.to(dtype=torch.bfloat16)
    with pytest.warns(UserWarning, match="bf16-true"), pytest.raises(ValueError, match="Emb32/LN32 downcast"):
        setup_zipsr_optimizer(m_bad_bf16, precision="bf16-true", use_triton=False)
