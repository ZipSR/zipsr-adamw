# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU contract & negative-control tests (`NC-6..NC-8`) for LastKV, trainers, and lazy imports."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.conftest import REPO_ROOT, SRC_ROOT
from zipsr_adamw.integrations.ecosystem import (
    LASTKV_UPSTREAM_KNOWN_BUGS,
    LASTKV_ZERO_WD_PATTERNS,
    assert_lastkv_zero_weight_decay,
    build_lastkv_zipsr_param_overrides,
    build_lastkv_zipsr_surgery_bundle,
)
from zipsr_adamw.integrations.trainers import ZipSRAxolotlPlugin
from zipsr_adamw.optim import ZipSRAdamW

_BLOCKED_OPTIONAL_DEPS: tuple[str, ...] = (
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes", "trl", "verl", "torchao",
    "infinity", "megatrain", "wandb", "opentelemetry", "prometheus_client",
    "transformer_engine", "torchtitan", "diffusers", "lerobot", "draccus", "swift",
    "llamafactory", "zstandard", "peft", "liger_kernel", "numpy",
)


class _ToyLastKVBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.blend_gates = nn.Parameter(torch.zeros(dim))
        self.lastkv_alpha_k = nn.Parameter(torch.ones(dim))
        self.lastkv_alpha_v = nn.Parameter(torch.ones(dim))
        self.blend_params = nn.ParameterDict({"mv": nn.Parameter(torch.zeros(dim))})
        self.adapters = nn.ModuleDict({"m_k": nn.Linear(dim, dim, bias=False)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        gate = torch.sigmoid(self.blend_gates).to(dtype=h.dtype)
        ad = self.adapters["m_k"](h.float()).to(dtype=h.dtype)
        mix = (self.lastkv_alpha_k + self.lastkv_alpha_v + self.blend_params["mv"]).to(dtype=h.dtype)
        return h + gate * ad + 0.01 * mix


class _ToyLastKVModel(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_ToyLastKVBlock(dim), _ToyLastKVBlock(dim)])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids).to(dtype=self.layers[0].proj.weight.dtype)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h.float()).to(dtype=self.lm_head.weight.dtype)


@dataclass
class _AxolotlTrainerBox:
    model: nn.Module | None


@dataclass
class _AxolotlObjCfg:
    optimizer: str = "zipsr_adamw_4bit"
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    bf16: bool = True
    zipsr_weight_mode: str = "bf16_sr_noeco"


@dataclass
class _TrainingArgsBox:
    learning_rate: float = 1.5e-5
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    bf16: bool = True
    fp16: bool = False


@dataclass
class _FinetuningArgsBox:
    additional_target_lr: float = 4e-5


def _load_example_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lastkv_surgery_bundle_and_nc6_nonzero_wd_guard() -> None:
    """Positive 2L LastKV x ZipSR + chunked_ce step & NC-6 fail-closed zero-WD / FP32 guard."""
    torch.manual_seed(201)
    rules = build_lastkv_zipsr_param_overrides()
    assert len(rules) == len(LASTKV_ZERO_WD_PATTERNS)
    assert all(r.weight_decay == 0.0 and r.fp32_state is True and r.mode == "fp32_master" for r in rules)

    model = _ToyLastKVModel()
    # Pre-cast one adapter weight to BF16 to verify automatic FP32 island promotion.
    model.layers[0].adapters["m_k"].weight.data = model.layers[0].adapters["m_k"].weight.data.to(torch.bfloat16)

    surgery = build_lastkv_zipsr_surgery_bundle(
        model, lr=1e-4, weight_decay=0.01, chunk_size=32, use_triton=False
    )
    assert surgery["zero_vllm_dependency"] is True
    assert "LastKV_PR2_hf_retrofit_donor_history_truncation_unmerged" in surgery["upstream_known_bugs"]
    assert surgery["upstream_known_bugs"] == LASTKV_UPSTREAM_KNOWN_BUGS
    assert surgery["lastkv_audit"]["matched_params"] == 10
    assert surgery["lastkv_audit"]["fp32_protected_params"] == 10

    opt: ZipSRAdamW = surgery["optimizer"]
    ids = torch.randint(0, 128, (2, 12))
    loss = surgery["chunked_ce"](model.forward_hidden(ids), model.lm_head.weight, ids)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert assert_lastkv_zero_weight_decay(model, opt)["matched_params"] == 10

    # Dual-subspace O(S^2) cliff fail-closed unless explicitly acknowledged.
    with pytest.raises(ValueError, match="LASTKV_DUAL_SUBSPACE_DENSE_CLIFF"):
        build_lastkv_zipsr_surgery_bundle(_ToyLastKVModel(), use_dual_subspace=True, use_triton=False)
    ds_ok = build_lastkv_zipsr_surgery_bundle(
        _ToyLastKVModel(),
        use_dual_subspace=True,
        allow_dense_dual_subspace_fallback=True,
        use_triton=False,
    )
    assert ds_ok["dual_subspace_dense_fallback_acknowledged"] is True

    # NC-6: Deliberately violating weight_decay == 0.0 on blend_gates or lastkv_alpha_k fails closed.
    bad_opt = torch.optim.AdamW([{"params": [model.layers[0].blend_gates], "lr": 1e-4, "weight_decay": 0.01}])
    with pytest.raises(ValueError, match="LASTKV_GATE_NONZERO_WEIGHT_DECAY"):
        assert_lastkv_zero_weight_decay(model, bad_opt)

    bad_alpha_opt = torch.optim.AdamW([{"params": [model.layers[0].lastkv_alpha_k], "lr": 1e-4, "weight_decay": 0.01}])
    with pytest.raises(ValueError, match="LASTKV_GATE_NONZERO_WEIGHT_DECAY"):
        assert_lastkv_zero_weight_decay(model, bad_alpha_opt)

    bf16_gate = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    tiny = nn.Module()
    tiny.register_parameter("blend_gates", bf16_gate)
    bf16_opt = torch.optim.AdamW([{"params": [bf16_gate], "lr": 1e-4, "weight_decay": 0.0}])
    with pytest.raises(ValueError, match="LASTKV_GATE_NON_FP32_MASTER"):
        assert_lastkv_zero_weight_decay(tiny, bf16_opt)


def test_axolotl_create_optimizer_nc7_antihijack_and_llamafactory_hook() -> None:
    """Positive Axolotl dict/obj create_optimizer, NC-7 anti-hijack, and LlamaFactory 0.9.5 hook."""
    torch.manual_seed(202)
    plugin = ZipSRAxolotlPlugin(use_triton=False)
    trainer = _AxolotlTrainerBox(model=nn.Sequential(nn.Linear(128, 128, bias=False)))

    # Dict config + object config both construct ZipSRAdamW cleanly.
    opt_dict = plugin.create_optimizer(
        {"optimizer": "zipsr_adamw_4bit", "learning_rate": 2e-5, "bf16": True}, trainer
    )
    assert isinstance(opt_dict, ZipSRAdamW)

    opt_obj = plugin.create_optimizer(_AxolotlObjCfg(), _AxolotlTrainerBox(model=nn.Linear(128, 128, bias=False)))
    assert isinstance(opt_obj, ZipSRAdamW)

    # Missing trainer.model fails closed with ValueError.
    with pytest.raises(ValueError, match="trainer.model"):
        plugin.create_optimizer(_AxolotlObjCfg(), _AxolotlTrainerBox(model=None))

    # NC-7: Non-ZipSR optimizer configs (both dict and object) and None MUST return None.
    assert plugin.create_optimizer({"optimizer": "adamw_torch"}, trainer) is None
    assert plugin.create_optimizer(_AxolotlObjCfg(optimizer="adamw_torch"), trainer) is None
    assert plugin.create_optimizer(None, trainer) is None

    # Declarative axolotl.plugins entry point present in pyproject.toml.
    pyproj_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '[project.entry-points."axolotl.plugins"]' in pyproj_text
    assert 'zipsr_adamw = "zipsr_adamw.integrations.trainers:ZipSRAxolotlPlugin"' in pyproj_text

    # LlamaFactory 0.9.5 create_llamafactory_custom_optimizer + legacy exports preserved.
    lf_mod = _load_example_module(REPO_ROOT / "examples" / "llamafactory_zipsr_hook.py", "lf_hook_test")
    assert hasattr(lf_mod, "ZipSRTrainerMixin")
    assert hasattr(lf_mod, "build_llamafactory_zipsr_optimizer")
    assert hasattr(lf_mod, "register_llamafactory_v1_plugin")
    lf_opt = lf_mod.create_llamafactory_custom_optimizer(
        nn.Linear(128, 128, bias=False),
        _TrainingArgsBox(),
        _FinetuningArgsBox(),
        use_triton=False,
    )
    assert isinstance(lf_opt, ZipSRAdamW)
    assert lf_opt.param_groups[0]["lr"] == pytest.approx(4e-5)


def test_nc8_isolated_zero_numpy_zero_entry_points_and_public_abi_ast_guard() -> None:
    """NC-8: isolated import triggers 0 entry_points() & 0 numpy/optional deps; PUBLIC_ABI & AST stay clean."""
    probe = r"""
import importlib.abc
import importlib.metadata
import json
import sys

src_dir = sys.argv[1]
blocked = set(json.loads(sys.argv[2]))
ep_calls = []

def _fail_ep(*args, **kwargs):
    ep_calls.append((args, kwargs))
    raise AssertionError("entry_points() must not be called on import")

importlib.metadata.entry_points = _fail_ep

class _DepBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in blocked:
            raise ImportError(f"blocked optional dep: {fullname}")
        return None

sys.meta_path[:0] = [_DepBlocker()]
sys.path[:0] = [src_dir]

import zipsr_adamw
import zipsr_adamw.integrations.ecosystem as eco

assert len(ep_calls) == 0, f"entry_points called: {ep_calls}"
assert "numpy" not in sys.modules
assert "PrimeRLModelExpressDeltaAdapter" in eco.__all__
loaded_eco = sorted(m for m in sys.modules if m.startswith("zipsr_adamw.integrations.ecosystem."))
assert loaded_eco == [], f"Unexpected eager ecosystem submodule import: {loaded_eco}"
print("ISOLATED_ECOSYSTEM_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(SRC_ROOT.parent), json.dumps(list(_BLOCKED_OPTIONAL_DEPS))],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ISOLATED_ECOSYSTEM_OK" in proc.stdout

    # PUBLIC_ABI snapshot 0-diff + namespace __init__.py <= 40 LOC + ecosystem AST zero numpy/optional imports.
    snap = json.loads((REPO_ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    pkg = importlib.import_module("zipsr_adamw")
    assert sorted(pkg.__all__) == snap["top_level_all"]
    assert len((SRC_ROOT / "integrations" / "__init__.py").read_text(encoding="utf-8").splitlines()) <= 40
    assert len((SRC_ROOT / "integrations" / "ecosystem" / "__init__.py").read_text(encoding="utf-8").splitlines()) <= 40

    eco_dir = SRC_ROOT / "integrations" / "ecosystem"
    eco_files = sorted(p for p in eco_dir.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(eco_files) == 7
    blocked_set = set(_BLOCKED_OPTIONAL_DEPS)
    for py_file in eco_files:
        text = py_file.read_text(encoding="utf-8")
        assert "Apache License, Version 2.0" in text[:600], f"Missing Apache-2.0 header: {py_file}"
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in blocked_set, f"{py_file}: import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in blocked_set, f"{py_file}: from {node.module}"
