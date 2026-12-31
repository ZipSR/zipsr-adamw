# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Offline tests for `zipsr skill` CLI, path/symlink guards, `sm_75` hints, and skip summary."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT
from zipsr_adamw import __version__
from zipsr_adamw.cli.doctor import _build_sm75_finding
from zipsr_adamw.cli.main import main as cli_main
from zipsr_adamw.cli.skill import export_skill_bundle, print_skill_markdown
from zipsr_adamw.integrations.auto_config import _sm75_throughput_notice


def test_zipsr_skill_print_and_export_safe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["skill", "--print"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out == print_skill_markdown()
    assert "name: zipsr-adamw" in out
    assert f'version: "{__version__}"' in out

    dest = tmp_path / "exported_skill"
    written = export_skill_bundle(dest)
    assert len(written) >= 4
    assert (dest / "SKILL.md").read_bytes() == (REPO_ROOT / "skills" / "zipsr-adamw" / "SKILL.md").read_bytes()
    assert (dest / "references" / "cli_json_schema.md").is_file()

    rc_exp = cli_main(["skill", "--export", str(tmp_path / "exported_cli")])
    assert rc_exp == 0
    assert (tmp_path / "exported_cli" / "SKILL.md").is_file()


def test_zipsr_skill_export_rejects_traversal_nul_and_symlink(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty or whitespace"):
        export_skill_bundle("")
    with pytest.raises(ValueError, match="empty or whitespace"):
        export_skill_bundle("   \t ")
    with pytest.raises(ValueError, match="parent traversal"):
        export_skill_bundle(tmp_path / ".." / "escape")
    with pytest.raises(ValueError, match="NUL byte"):
        export_skill_bundle(str(tmp_path / "ok") + "\x00bad")

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "sym_link"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        export_skill_bundle(link_dir)

    pre = tmp_path / "prefilled"
    pre.mkdir()
    target_file = tmp_path / "outside.md"
    target_file.write_text("do-not-overwrite", encoding="utf-8")
    (pre / "SKILL.md").symlink_to(target_file)
    with pytest.raises(ValueError, match="symlink"):
        export_skill_bundle(pre)
    assert target_file.read_text(encoding="utf-8") == "do-not-overwrite"


def test_sm75_throughput_hints_doctor_and_auto_config() -> None:
    assert _build_sm75_finding((8, 0)) == []
    findings = _build_sm75_finding((7, 5))
    assert len(findings) == 1
    assert findings[0]["code"] == "SM75_THROUGHPUT_NOTE"
    assert "2.3x-4.8x" in findings[0]["detail"]
    assert "2x decode" in findings[0]["detail"]

    assert _sm75_throughput_notice("cpu", capability=(7, 5)) == ""
    assert _sm75_throughput_notice("cuda", capability=(8, 9)) == ""
    with pytest.warns(UserWarning, match=r"2\.3x-4\.8x"):
        note = _sm75_throughput_notice("cuda", capability=(7, 5))
    assert "sm_75" in note
    assert "2x decode" in note


def test_summarize_pytest_skips_categories() -> None:
    spec = importlib.util.spec_from_file_location("summarize_pytest_skips", REPO_ROOT / "scripts" / "summarize_pytest_skips.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sample = "\n".join(
        [
            "SKIPPED [1] tests/gpu/a.py:10: CUDA device not available",
            "SKIPPED [2] tests/cpu/b.py:20: triton not installed",
            "SKIPPED [1] tests/cpu/c.py:30: unsupported platform darwin",
            "SKIPPED [1] tests/cpu/d.py:40: manual opt-in disabled",
        ]
    )
    summary = mod.summarize_skip_text(sample)
    assert summary["total_skipped"] == 5
    assert summary["categories"] == {"no_gpu": 1, "optional_dep": 2, "other": 1, "platform": 1}
