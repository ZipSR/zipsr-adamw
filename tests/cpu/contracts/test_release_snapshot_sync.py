# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract tests for `scripts/check_release_snapshot_sync.py` (`EXT-GAP-4`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.conftest import REPO_ROOT

SCRIPT_PATH = REPO_ROOT / "scripts" / "check_release_snapshot_sync.py"
SEED_BASE = 4201


def _write_clean_repo(root: Path, *, version: str = "0.3.2") -> Path:
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "zipsr-adamw"\nversion = "{version}"\ndependencies = ["torch>=2.4"]\n',
        encoding="utf-8",
    )
    llms_body = (
        f"# ZipSR-AdamW\n\n"
        f"- Base: `pip install -U zipsr-adamw=={version}`\n\n"
        f"## Architecture & Governance (`v{version}`)\n"
        f"- Governance metrics (Integrated-Head `deadbeef1234`): "
        f"`core_non_kernels_loc=7238` (`< 8000`), `core_total_loc=15092` (`<= 16000`), "
        f"`pytest tests/cpu/` `640 passed, 10 skipped`, `mypy 2.5.0` `0/173`, `PUBLIC_ABI_DIFF=0`.\n"
    )
    (root / "llms.txt").write_text(llms_body, encoding="utf-8")
    (root / "docs" / "llms.txt").write_text(llms_body, encoding="utf-8")
    (root / "docs" / "architecture.md").write_text(
        f"# ZipSR-AdamW v{version} Architecture & Layer Specification\n\n"
        f"### Governance & Static-Budget Metrics (Integrated-Head `deadbeef1234`)\n"
        f"- **`core_non_kernels_loc`:** `7,238` (hard ceiling `< 8,000`)\n"
        f"- **`core_total_loc`:** `15,092` (hard ceiling `<= 16,000`)\n"
        f"- **CI/Formal gates:** `pytest tests/cpu/` `640 passed, 10 skipped`, `mypy 2.5.0` `0/173` source files.\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        f"# ZipSR-AdamW\n\n### At a Glance (`v{version}`)\n\n"
        f"```bash\npip install zipsr-adamw=={version}\n```\n",
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text(
        f"# Changelog\n\n## [{version}] - 2026-12-31\n- Release {version}.\n",
        encoding="utf-8",
    )
    metrics_path = root / "live_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "core_non_kernels_loc": 7238,
                "core_total_loc": 15092,
                "mypy_files": 173,
                "pytest_passed": 640,
            }
        ),
        encoding="utf-8",
    )
    return metrics_path


def _run_checker(root: Path, metrics_path: Path | None = None) -> tuple[int, dict[str, object]]:
    cmd = [sys.executable, "-B", str(SCRIPT_PATH), "--repo-root", str(root)]
    if metrics_path is not None:
        cmd.extend(["--live-metrics-json", str(metrics_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    data = json.loads(proc.stdout)
    return proc.returncode, data


def test_release_snapshot_sync_passes_on_consistent_repo(tmp_path: Path) -> None:
    """Positive: consistent docs, identical llms.txt/docs/llms.txt, and matching live metrics exit 0."""
    metrics_p = _write_clean_repo(tmp_path, version="0.3.2")
    rc, report = _run_checker(tmp_path, metrics_p)
    assert rc == 0, report
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["version"] == "0.3.2"


def test_release_snapshot_sync_catches_stale_markers_llms_drift_and_metric_mismatch(tmp_path: Path) -> None:
    """Negative: stale v0.3.0 markers, llms.txt drift, version mismatch, and live metric drift all fail loudly."""
    # Case 1: inject stale v0.3.0 markers into docs/architecture.md.
    r1 = tmp_path / "stale_case"
    m1 = _write_clean_repo(r1)
    arch = r1 / "docs" / "architecture.md"
    arch.write_text(
        arch.read_text(encoding="utf-8") + "\nRef 942e1c987f57: 572 passed, mypy 2.5.0 0/165\n",
        encoding="utf-8",
    )
    rc1, rep1 = _run_checker(r1, m1)
    assert rc1 == 1 and rep1["ok"] is False
    errs1 = rep1["errors"]
    assert isinstance(errs1, list)
    assert any("docs/architecture.md:stale_marker:942e1c987f57" in e for e in errs1)
    assert any("docs/architecture.md:stale_marker:572 passed" in e for e in errs1)
    assert any("docs/architecture.md:stale_marker:0/165" in e for e in errs1)

    # Case 2: byte drift between llms.txt and docs/llms.txt.
    r2 = tmp_path / "llms_drift"
    m2 = _write_clean_repo(r2)
    (r2 / "docs" / "llms.txt").write_text((r2 / "llms.txt").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    rc2, rep2 = _run_checker(r2, m2)
    assert rc2 == 1 and rep2["ok"] is False
    assert any("docs/llms.txt:byte_mismatch_with_llms.txt" in e for e in rep2["errors"])  # type: ignore[operator]

    # Case 3: live metric mismatch (core_non_kernels_loc / pytest_passed / mypy_files).
    r3 = tmp_path / "metric_drift"
    m3 = _write_clean_repo(r3)
    m3.write_text(
        json.dumps({"core_non_kernels_loc": 7300, "core_total_loc": 15200, "mypy_files": 180, "pytest_passed": 700}),
        encoding="utf-8",
    )
    rc3, rep3 = _run_checker(r3, m3)
    assert rc3 == 1 and rep3["ok"] is False
    errs3 = rep3["errors"]
    assert isinstance(errs3, list)
    assert any("docs/architecture.md:core_non_kernels_loc_mismatch" in e for e in errs3)
    assert any("llms.txt:core_total_loc_mismatch" in e for e in errs3)
    assert any("llms.txt:mypy_files_mismatch" in e for e in errs3)
    assert any("llms.txt:pytest_passed_mismatch" in e for e in errs3)

    # Case 4: version mismatch in README.md and CHANGELOG.md.
    r4 = tmp_path / "ver_drift"
    m4 = _write_clean_repo(r4, version="0.3.2")
    (r4 / "README.md").write_text("### At a Glance (`v0.3.1`)\npip install zipsr-adamw==0.3.1\n", encoding="utf-8")
    (r4 / "CHANGELOG.md").write_text("# Changelog\n\n## [0.3.1]\n", encoding="utf-8")
    rc4, rep4 = _run_checker(r4, m4)
    assert rc4 == 1 and rep4["ok"] is False
    errs4 = rep4["errors"]
    assert isinstance(errs4, list)
    assert any("README.md:at_a_glance_version_mismatch" in e for e in errs4)
    assert any("CHANGELOG.md:missing_section_header:[0.3.2]" in e for e in errs4)


def test_repo_llms_parity_and_ci_wiring() -> None:
    """Repo llms.txt matches docs/llms.txt byte-for-byte and CI wires check_release_snapshot_sync.py."""
    assert (REPO_ROOT / "llms.txt").read_bytes() == (REPO_ROOT / "docs" / "llms.txt").read_bytes()
    ci_pkg = (REPO_ROOT / ".github" / "workflows" / "ci-package-and-triton.yml").read_text(encoding="utf-8")
    assert "scripts/check_release_snapshot_sync.py" in ci_pkg
