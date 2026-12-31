# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative regression tests for zipsr-convert regrouping, Kahan BF16 warning, path safety, fuzzing, and packaging."""
from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.quant import bf16_half_ulp_f32

SEED_BASE = 4201


class _ConvertStdLM(nn.Module):
    def __init__(self, vocab: int = 128, dim: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim, bias=True)
        self.fc2 = nn.Linear(dim, dim, bias=False)
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.ln1(self.embed(ids))
        x = x + self.fc2(torch.relu(self.fc1(x)))
        return self.lm_head(self.final_norm(x))


def _load_fuzz_module() -> object:
    path = REPO_ROOT / "fuzz" / "fuzz_schema.py"
    spec = importlib.util.spec_from_file_location("fuzz_schema_contract_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_from_adamw_default_regroup_loads_into_zipsr_and_builder(tmp_path: Path) -> None:
    """RUNTIME-01: default --model-state regrouping loads directly into ZipSRAdamW and build_zipsr_adamw."""
    torch.manual_seed(SEED_BASE + 10)
    model = _ConvertStdLM()
    # Exercise both 1-group and HF-style 2-group (2D decay + 1D no-decay) AdamW checkpoints.
    decay_p = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.endswith(".bias")]
    nodecay_p = [p for n, p in model.named_parameters() if p.ndim < 2 or n.endswith(".bias")]
    for label, param_cfg in (
        ("one_group", model.parameters()),
        ("two_group_hf", [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}]),
    ):
        opt_a = torch.optim.AdamW(param_cfg, lr=1e-3, weight_decay=0.1)
        for _ in range(3):
            ids = torch.randint(0, 128, (2, 8))
            model(ids).pow(2).mean().backward()
            opt_a.step()
            opt_a.zero_grad()

        am_pt = tmp_path / f"{label}_adamw.pt"
        ms_pt = tmp_path / f"{label}_model.pt"
        zs_pt = tmp_path / f"{label}_zipsr.pt"
        torch.save(opt_a.state_dict(), am_pt)
        torch.save(model.state_dict(), ms_pt)

        # Positive: default regrouping (no --regroup-zipsr flag needed) loads into both APIs.
        assert convert_main(["from-adamw", "--in", str(am_pt), "--out", str(zs_pt), "--model-state", str(ms_pt), "--verify"]) == 0
        z_sd = torch.load(zs_pt, map_location="cpu", weights_only=False)

        m_direct = _ConvertStdLM()
        m_direct.load_state_dict(model.state_dict())
        opt_direct = ZipSRAdamW(m_direct, lr=1e-3, weight_decay=0.1, use_triton=False)
        opt_direct.load_state_dict(z_sd, strict_meta=True)
        assert len(opt_direct.state) == len(opt_a.state)

        m_built = _ConvertStdLM()
        m_built.load_state_dict(model.state_dict())
        opt_built = build_zipsr_adamw(
            m_built, lr=1e-3, weight_decay=0.1, cast_2d_to_bf16=False, use_triton=False, log_grouping_summary=False
        ).optimizer
        opt_built.load_state_dict(z_sd, strict_meta=True)
        assert len(opt_built.state) == len(opt_a.state)

    # Negative 1: omitting --model-state preserves flat group count and fails closed on load_state_dict.
    flat_pt = tmp_path / "flat_zipsr.pt"
    assert convert_main(["from-adamw", "--in", str(tmp_path / "one_group_adamw.pt"), "--out", str(flat_pt), "--verify"]) == 0
    flat_sd = torch.load(flat_pt, map_location="cpu", weights_only=False)
    m_fail = _ConvertStdLM()
    opt_fail = ZipSRAdamW(m_fail, lr=1e-3, weight_decay=0.1, use_triton=False)
    with pytest.raises(ValueError, match="param groups"):
        opt_fail.load_state_dict(flat_sd, strict_meta=True)

    # Negative 2: combining --regroup-zipsr and --preserve-groups raises ValueError.
    with pytest.raises(ValueError, match="Cannot combine"):
        convert_main(
            [
                "from-adamw",
                "--in", str(tmp_path / "one_group_adamw.pt"),
                "--out", str(tmp_path / "conflict.pt"),
                "--model-state", str(tmp_path / "one_group_model.pt"),
                "--regroup-zipsr",
                "--preserve-groups",
            ]
        )


def test_export_hf_kahan_bf16_warns_and_fp32_preserves_residual(tmp_path: Path) -> None:
    """RUNTIME-05: export-hf --kahan-opt --dtype fp32 keeps +half_ulp silently; --dtype bf16 warns."""
    torch.manual_seed(SEED_BASE + 11)
    w_bf16 = torch.ones((16, 16), dtype=torch.bfloat16)
    kahan_i8 = torch.full((256,), 127, dtype=torch.int8)
    expected_val = float((1.0 + bf16_half_ulp_f32(torch.tensor(1.0))).item())  # 1.00390625

    model_pt = tmp_path / "kahan_model.pt"
    kopt_pt = tmp_path / "kahan_opt.pt"
    torch.save({"proj.weight": w_bf16}, model_pt)
    torch.save(
        {
            "state": {0: {"step": 1, "kahan_i8": kahan_i8}},
            "param_groups": [{"params": [0], "param_names": ["proj.weight"]}],
        },
        kopt_pt,
    )

    # Positive: --dtype fp32 preserves 1.00390625 without UserWarning.
    out_fp32 = tmp_path / "hf_fp32"
    with warnings.catch_warnings(record=True) as caught_fp32:
        warnings.simplefilter("always")
        rc = convert_main(
            [
                "export-hf", "--in", str(model_pt), "--out", str(out_fp32),
                "--kahan-opt", str(kopt_pt), "--dtype", "fp32", "--export-format", "pt", "--verify",
            ]
        )
    assert rc == 0
    assert not [w for w in caught_fp32 if issubclass(w.category, UserWarning)]
    exported_fp32 = torch.load(out_fp32 / "model.pt", map_location="cpu", weights_only=True)
    assert float(exported_fp32["proj.weight"][0, 0].item()) == pytest.approx(expected_val, rel=1e-6)

    # Negative: --dtype bf16 emits UserWarning noting sub-half-ULP truncation and recommending --dtype fp32.
    out_bf16 = tmp_path / "hf_bf16"
    with pytest.warns(UserWarning, match="--dtype fp32"):
        rc_bf16 = convert_main(
            [
                "export-hf", "--in", str(model_pt), "--out", str(out_bf16),
                "--kahan-opt", str(kopt_pt), "--dtype", "bf16", "--export-format", "pt", "--verify",
            ]
        )
    assert rc_bf16 == 0
    exported_bf16 = torch.load(out_bf16 / "model.pt", map_location="cpu", weights_only=True)
    assert float(exported_bf16["proj.weight"][0, 0].item()) == pytest.approx(1.0)


def test_convert_cli_rejects_parent_traversal_and_symlink_parents(tmp_path: Path) -> None:
    """F-P2-04(b)(c): from-adamw, to-adamw, and export-hf reject '..' and symlinked parent dirs."""
    torch.manual_seed(SEED_BASE + 12)
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir, target_is_directory=True)

    m = nn.Linear(16, 16, bias=False)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    m(torch.randn(2, 16)).pow(2).mean().backward()
    opt.step()

    am_pt = real_dir / "adamw.pt"
    z_pt = real_dir / "zipsr.pt"
    ms_pt = real_dir / "model.pt"
    torch.save(opt.state_dict(), am_pt)
    torch.save(m.state_dict(), ms_pt)

    # Positive: clean real paths succeed.
    assert convert_main(["from-adamw", "--in", str(am_pt), "--out", str(z_pt), "--verify"]) == 0
    assert convert_main(["to-adamw", "--in", str(z_pt), "--out", str(real_dir / "back.pt"), "--verify"]) == 0
    assert convert_main(["export-hf", "--in", str(ms_pt), "--out", str(real_dir / "hf_ok"), "--export-format", "pt", "--verify"]) == 0

    # Negative: '..' traversal and symlinked parent directory all raise ValueError.
    traversal_in = str(real_dir / ".." / "real_dir" / "adamw.pt")
    traversal_out = str(real_dir / ".." / "real_dir" / "out.pt")
    for argv in (
        ["from-adamw", "--in", traversal_in, "--out", str(real_dir / "x.pt")],
        ["from-adamw", "--in", str(am_pt), "--out", traversal_out],
        ["from-adamw", "--in", str(link_dir / "adamw.pt"), "--out", str(real_dir / "x2.pt")],
        ["from-adamw", "--in", str(am_pt), "--out", str(link_dir / "x3.pt")],
        ["to-adamw", "--in", str(link_dir / "zipsr.pt"), "--out", str(real_dir / "b1.pt")],
        ["to-adamw", "--in", str(z_pt), "--out", str(link_dir / "b2.pt")],
        ["export-hf", "--in", str(link_dir / "model.pt"), "--out", str(real_dir / "hf1"), "--export-format", "pt"],
        ["export-hf", "--in", str(ms_pt), "--out", str(link_dir / "hf2"), "--export-format", "pt"],
        ["export-hf", "--in", str(ms_pt), "--out", str(real_dir / ".." / "hf3"), "--export-format", "pt"],
    ):
        with pytest.raises(ValueError, match="Refusing"):
            convert_main(argv)


def test_fuzz_schema_narrow_excepts_synthetic_state_and_require_atheris() -> None:
    """INFRA-12: fuzz_schema exercises synthetic state, never swallows RecursionError/RuntimeError, and honors --require-atheris."""
    fuzz_path = REPO_ROOT / "fuzz" / "fuzz_schema.py"
    tree = ast.parse(fuzz_path.read_text(encoding="utf-8"), filename=str(fuzz_path))
    swallowed: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is not None:
            names = [n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)]
            for forbidden in ("RecursionError", "RuntimeError"):
                if forbidden in names:
                    swallowed.append(f"line {node.lineno}: {forbidden}")
    assert swallowed == [], f"fuzz_schema.py must not swallow {swallowed}"

    mod = _load_fuzz_module()
    assert mod._make_synthetic_state(0, 0) != {}  # type: ignore[attr-defined]
    assert mod._make_synthetic_state(1, 0) != {}  # type: ignore[attr-defined]
    assert mod._make_synthetic_state(2, 0) != {}  # type: ignore[attr-defined]

    # Positive: --smoke succeeds with exit code 0.
    proc_smoke = subprocess.run(
        [sys.executable, "-B", str(fuzz_path), "--smoke"],
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_smoke.returncode == 0, proc_smoke.stderr
    assert "FUZZ_SCHEMA_SMOKE_OK" in proc_smoke.stdout

    # Negative: --require-atheris fails non-zero when atheris is not installed.
    if importlib.util.find_spec("atheris") is None:
        proc_req = subprocess.run(
            [sys.executable, "-B", str(fuzz_path), "--require-atheris"],
            cwd=str(REPO_ROOT),
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_req.returncode != 0
        assert "--require-atheris" in proc_req.stderr

    cifuzz = (REPO_ROOT / ".github" / "workflows" / "cifuzz.yml").read_text(encoding="utf-8")
    assert "--require-atheris" in cifuzz


def test_packaging_ci_wheel_isolation_and_changelog_ologan_ack() -> None:
    """INFRA-07 & INFRA-15: detached wheel CI test, torch-only dep, and Ologan attribution in CHANGELOG."""
    ci_pkg = (REPO_ROOT / ".github" / "workflows" / "ci-package-and-triton.yml").read_text(encoding="utf-8")
    assert 'data/skill/SKILL.md' in ci_pkg
    assert "-o pythonpath=" in ci_pkg
    assert "site-packages" in ci_pkg

    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"data/skill/*.md"' in pyproj

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.3.2]" in changelog
    assert "Ologan" in changelog


def test_from_adamw_strips_unsupported_adamw_group_options(tmp_path: Path) -> None:
    """BUG-T1-02: from-adamw strips maximize/amsgrad/differentiable/fused even without --model-state."""
    torch.manual_seed(SEED_BASE + 13)
    model = nn.Linear(16, 16, bias=False)
    opt_a = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    model(torch.randn(2, 16)).pow(2).mean().backward()
    opt_a.step()

    sd = opt_a.state_dict()
    for bad_key in ("maximize", "amsgrad", "differentiable", "fused"):
        sd["param_groups"][0][bad_key] = True

    am_pt = tmp_path / "adamw_opts.pt"
    z_pt = tmp_path / "zipsr_opts.pt"
    torch.save(sd, am_pt)

    assert convert_main(["from-adamw", "--in", str(am_pt), "--out", str(z_pt), "--mode", "bf16_sr_noeco", "--verify"]) == 0
    z_sd = torch.load(z_pt, map_location="cpu", weights_only=True)
    for bad_key in ("maximize", "amsgrad", "differentiable", "fused"):
        assert bad_key not in z_sd["param_groups"][0]

    # Positive: load_state_dict succeeds cleanly into matching 1-group ZipSRAdamW.
    opt_z = ZipSRAdamW([model.weight], lr=1e-3, weight_decay=0.1, mode="bf16_sr_noeco", min_numel=128, use_triton=False)
    opt_z.load_state_dict(z_sd)

    # Negative control: schema validation still rejects unsupported option if present.
    z_sd_bad = {"state": z_sd["state"], "param_groups": [{**z_sd["param_groups"][0], "fused": True}], "zipsr_meta": z_sd["zipsr_meta"]}
    with pytest.raises(ValueError, match="fused=True"):
        opt_z.load_state_dict(z_sd_bad)
