# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_cli_doctor_bench_and_plan_json, test_scripts_imports)."""
from __future__ import annotations
import json
import os
from pathlib import Path
import pytest
from zipsr_adamw import __version__
from zipsr_adamw.cli.bench import main as bench_main
from zipsr_adamw.cli.doctor import main as doctor_main
from zipsr_adamw.cli.main import main as zipsr_main
from zipsr_adamw.cli.plan_memory import main as plan_main
from zipsr_adamw.runtime.memory_planner import plan_memory
from zipsr_adamw.sync.checkpoint_io import _validate_safe_path
_COMMON_KEYS = frozenset(
    {
        "schema_version",
        "command",
        "zipsr_version",
        "ok",
        "status",
        "findings",
        "capabilities",
    }
)
def _assert_no_privacy_leaks(raw_json: str) -> None:
    home_dir = str(Path.home())
    if home_dir and len(home_dir) > 1:
        assert home_dir not in raw_json
    assert "site-packages" not in raw_json
    secret_marker = os.environ.get("ZIPSR_TEST_ENV_CANARY", "")
    if secret_marker:
        assert secret_marker not in raw_json
def test_doctor_json_envelope_and_privacy_isolation(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ZIPSR_TEST_ENV_CANARY", "DO_NOT_LEAK_TOKEN_987654")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    rc = zipsr_main(["doctor", "--cpu-only", "--json"])
    assert rc == 0
    raw = capsys.readouterr().out
    _assert_no_privacy_leaks(raw)
    data = json.loads(raw)
    assert _COMMON_KEYS <= set(data.keys())
    assert data["schema_version"] == "1.0"
    assert data["command"] == "zipsr-doctor"
    assert data["zipsr_version"] == __version__
    assert data["ok"] is True
    assert data["devices"] == []
    assert data["smoke_step_ok"] is True
    assert "executable" not in data["environment"]
    assert "env" not in data["environment"]
    rc_direct = doctor_main(["--cpu-only", "--json"])
    assert rc_direct == 0
    direct_data = json.loads(capsys.readouterr().out)
    assert direct_data["command"] == "zipsr-doctor"
def test_doctor_cpu_smoke_no_global_rng_side_effects() -> None:
    import torch
    from zipsr_adamw.cli.doctor import _run_cpu_smoke_step
    def _forbid_seed(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("must not call global manual_seed")
    rng_before = torch.get_rng_state()
    prev_seed = torch.manual_seed
    torch.manual_seed = _forbid_seed  # type: ignore[assignment]
    try:
        ok, findings = _run_cpu_smoke_step()
    finally:
        torch.manual_seed = prev_seed  # type: ignore[assignment]
    assert ok is True and findings == []
    assert torch.equal(rng_before, torch.get_rng_state())
def test_doctor_cpu_smoke_exc_location_redacted() -> None:
    import zipsr_adamw.optim as optim_mod
    from zipsr_adamw.cli.doctor import _run_cpu_smoke_step
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise ValueError("/fake_root/canary_user/secret_token_xyz")
    prev_opt = optim_mod.ZipSRAdamW
    optim_mod.ZipSRAdamW = _boom  # type: ignore[misc]
    try:
        ok, findings = _run_cpu_smoke_step()
    finally:
        optim_mod.ZipSRAdamW = prev_opt  # type: ignore[misc]
    assert ok is False and len(findings) == 1 and findings[0]["code"] == "SMOKE_STEP_FAIL"
    detail = findings[0]["detail"]
    assert "ValueError at " in detail
    assert ".py:" in detail
    assert "(" in detail and ")" in detail
    assert "secret_token_xyz" not in detail
    assert "canary_user" not in detail
    assert "/" not in detail
def test_bench_cpu_json_markdown_and_warmup_guard(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    rc_bad = bench_main(["--cpu-only", "--warmup-ms", "50", "--json"])
    assert rc_bad == 2
    bad_io = capsys.readouterr()
    assert bad_io.out == ""
    assert "warmup-ms" in bad_io.err
    rc = zipsr_main(
        [
            "bench",
            "--cpu-only",
            "--size",
            "64x64",
            "--warmup-ms",
            "105",
            "--iters",
            "3",
            "--no-l2-flush",
            "--json",
            "--markdown",
        ]
    )
    assert rc == 0
    io_out = capsys.readouterr()
    _assert_no_privacy_leaks(io_out.out)
    data = json.loads(io_out.out)
    assert _COMMON_KEYS <= set(data.keys())
    assert data["command"] == "zipsr-bench"
    assert data["l2_flush"] is False
    assert data["warmup_ms"] >= 100.0
    for key in (
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "driver_peak_bytes",
        "driver_peak_null_reason",
        "host_rss_peak_bytes",
    ):
        assert key in data
    row = data["results"][0]
    assert row["compiled"] is False
    assert row["weight_dtype"] == "bfloat16"
    assert row["master_weight_bytes_per_param"] == 0.0
    assert row["optimizer_state_bytes_per_param"] > 0.0
    assert row["step_ms_p90"] >= row["step_ms_p50"]
    assert "| Arm |" in io_out.err
def test_plan_memory_json_preserves_legacy_17_keys(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = {
        "hidden_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "vocab_size": 4096,
        "intermediate_size": 1024,
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    expected_all = set(plan_memory(cfg, vram_budget_gb=12.0).to_dict().keys())
    added_bounds_keys = {"theoretical_alloc_gib", "safe_reserved_upper_bound_gib"}
    assert added_bounds_keys <= expected_all
    expected_legacy = expected_all - added_bounds_keys
    assert len(expected_legacy) == 17
    assert len(expected_all) == 19
    rc = plan_main(["--config", str(cfg_path), "--vram-budget-gb", "12", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert expected_legacy <= set(payload.keys())
    assert _COMMON_KEYS <= set(payload.keys())
    assert payload["schema_version"] == "1.0"
    assert payload["command"] == "zipsr-plan-memory"
    assert payload["ok"] is True
def test_validate_safe_path_rejects_traversal_absolute_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    root.mkdir()
    good = root / "model.safetensors"
    good.write_bytes(b"ok")
    assert _validate_safe_path(Path("model.safetensors"), "shard", base_dir=root) == good.resolve()
    with pytest.raises(ValueError, match="traversal"):
        _validate_safe_path(Path("../outside.safetensors"), "shard", base_dir=root)
    with pytest.raises(ValueError, match="absolute"):
        _validate_safe_path(good.resolve(), "shard", base_dir=root)
    outside = tmp_path / "secret.bin"
    outside.write_bytes(b"x")
    sym = root / "escape.safetensors"
    sym.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        _validate_safe_path(Path("escape.safetensors"), "shard", base_dir=root)
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(root)
    with pytest.raises(ValueError, match="symlink"):
        _validate_safe_path(sym_dir / "model.safetensors", "input")
import ast
import importlib
REPO_ROOT = Path(__file__).resolve().parents[3]
def test_scripts_zipsr_adamw_imports_resolve() -> None:
    scripts_dir = REPO_ROOT / "scripts"
    py_files = sorted(scripts_dir.glob("*.py"))
    assert py_files, f"No scripts found under {scripts_dir}"
    checked = 0
    broken: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if not node.module or not node.module.startswith("zipsr_adamw"):
                continue
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                checked += 1
                if not hasattr(mod, alias.name):
                    broken.append(f"{path.name}:{node.lineno}: {node.module}.{alias.name}")
    assert checked > 0
    assert not broken, "Broken zipsr_adamw imports in scripts/: " + ", ".join(broken)
def _collect_broken_zipsr_imports(root: Path) -> tuple[int, list[str]]:
    checked = 0
    broken: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module or not node.module.startswith("zipsr_adamw"):
                continue
            mod = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                checked += 1
                if not hasattr(mod, alias.name):
                    broken.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {node.module}.{alias.name}")
    return checked, broken
def test_gpu_bench_examples_zipsr_adamw_imports_resolve() -> None:
    total_checked = 0
    broken: list[str] = []
    for subdir in ("tests/gpu", "benchmarks", "examples"):
        c, b = _collect_broken_zipsr_imports(REPO_ROOT / subdir)
        total_checked += c
        broken.extend(b)
    assert total_checked > 0
    assert not broken, "Broken zipsr_adamw imports: " + ", ".join(broken)
