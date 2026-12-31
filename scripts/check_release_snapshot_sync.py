#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Verify release documentation snapshot sync (`llms.txt`, `docs/architecture.md`, `README.md`, `CHANGELOG.md`)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
_CORE_TOP_LEVEL_FILES = frozenset({"grouping.py", "optim.py", "quant.py"})
_STALE_MARKERS: tuple[str, ...] = ("942e1c987f57", "572 passed", "0/165")
_STALE_SCAN_DOCS: tuple[str, ...] = (
    "llms.txt",
    "docs/llms.txt",
    "docs/architecture.md",
    "README.md",
)
_METRICS_DOCS: tuple[str, ...] = ("llms.txt", "docs/llms.txt", "docs/architecture.md")


def measure_live_loc(repo_root: Path) -> dict[str, int]:
    """Measure live `core_non_kernels_loc`, `core_total_loc`, and `src_py_files` using stdlib only."""
    src_root = repo_root / "src" / "zipsr_adamw"
    core_non_kernels = 0
    core_total = 0
    src_py_files = 0
    if not src_root.is_dir():
        return {"core_non_kernels_loc": 0, "core_total_loc": 0, "src_py_files": 0}
    for path in sorted(p for p in src_root.rglob("*.py") if "__pycache__" not in p.parts):
        src_py_files += 1
        rel = path.relative_to(src_root).as_posix()
        if rel == "__init__.py":
            continue
        if rel.startswith(("core/", "kernels/")) or rel in _CORE_TOP_LEVEL_FILES:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            core_total += n_lines
            if not rel.startswith("kernels/"):
                core_non_kernels += n_lines
    return {
        "core_non_kernels_loc": core_non_kernels,
        "core_total_loc": core_total,
        "src_py_files": src_py_files,
    }


def _read_pyproject_version(repo_root: Path) -> str | None:
    p = repo_root / "pyproject.toml"
    if not p.is_file():
        return None
    m = re.search(r'^version\s*=\s*"([^"]+)"', p.read_text(encoding="utf-8"), flags=re.MULTILINE)
    return m.group(1) if m is not None else None


def _check_llms_parity(repo_root: Path, errors: list[str]) -> None:
    root_llms = repo_root / "llms.txt"
    docs_llms = repo_root / "docs" / "llms.txt"
    if not root_llms.is_file():
        errors.append("llms.txt:missing_file")
        return
    if not docs_llms.is_file():
        errors.append("docs/llms.txt:missing_file")
        return
    if root_llms.read_bytes() != docs_llms.read_bytes():
        errors.append("docs/llms.txt:byte_mismatch_with_llms.txt")


def _check_stale_markers(repo_root: Path, errors: list[str]) -> None:
    for rel in _STALE_SCAN_DOCS:
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"{rel}:missing_file")
            continue
        txt = p.read_text(encoding="utf-8")
        for marker in _STALE_MARKERS:
            if marker in txt:
                errors.append(f"{rel}:stale_marker:{marker}")


def _check_version_headers(repo_root: Path, version: str, errors: list[str]) -> None:
    checks: tuple[tuple[str, str, str], ...] = (
        ("llms.txt", r"##\s+Architecture\s*&\s*Governance\s*\(`v([^`]+)`\)", "governance_header_version"),
        ("llms.txt", r"pip install -U zipsr-adamw==([0-9][^\s`]+)", "install_pin_version"),
        ("docs/llms.txt", r"##\s+Architecture\s*&\s*Governance\s*\(`v([^`]+)`\)", "governance_header_version"),
        ("docs/architecture.md", r"^#\s+ZipSR-AdamW\s+v([0-9][^\s]+)\s+Architecture", "title_version"),
        ("README.md", r"###\s+At a Glance\s*\(`v([^`]+)`\)", "at_a_glance_version"),
        ("README.md", r"pip install zipsr-adamw==([0-9][^\s#]+)", "quickstart_pin_version"),
    )
    for rel, pat, field_name in checks:
        p = repo_root / rel
        if not p.is_file():
            continue
        m = re.search(pat, p.read_text(encoding="utf-8"), flags=re.MULTILINE)
        if m is None:
            errors.append(f"{rel}:missing_{field_name}")
        elif m.group(1) != version:
            errors.append(f"{rel}:{field_name}_mismatch:found={m.group(1)},expected={version}")
    changelog = repo_root / "CHANGELOG.md"
    if not changelog.is_file():
        errors.append("CHANGELOG.md:missing_file")
    elif not re.search(rf"^##\s+\[{re.escape(version)}\]", changelog.read_text(encoding="utf-8"), flags=re.MULTILINE):
        errors.append(f"CHANGELOG.md:missing_section_header:[{version}]")


def _parse_int_match(raw: str) -> int:
    return int(raw.replace(",", "").strip())


def _check_doc_live_metrics(rel: str, txt: str, live: dict[str, Any], errors: list[str]) -> None:
    patterns: tuple[tuple[str, str], ...] = (
        ("core_non_kernels_loc", r"core_non_kernels_loc[`*:\s=]+([0-9][0-9,]*)"),
        ("core_total_loc", r"core_total_loc[`*:\s=]+([0-9][0-9,]*)"),
        ("mypy_files", r"mypy(?:\s+[0-9.]+)?`?\s+`?0/([0-9]+)"),
        ("pytest_passed", r"pytest tests/cpu/`?\s+`?([0-9][0-9,]*)\s+passed"),
    )
    for key, pat in patterns:
        if key not in live or live[key] is None:
            continue
        expected = int(live[key])
        for m in re.finditer(pat, txt):
            found = _parse_int_match(m.group(1))
            if found != expected:
                errors.append(f"{rel}:{key}_mismatch:found={found},expected={expected}")


def _check_live_metrics(repo_root: Path, live: dict[str, Any], errors: list[str]) -> None:
    cnk = live.get("core_non_kernels_loc")
    ctot = live.get("core_total_loc")
    if cnk is not None and int(cnk) >= 8000:
        errors.append(f"live_metrics:core_non_kernels_loc_ceiling_exceeded:{int(cnk)}>=8000")
    if ctot is not None and int(ctot) > 16000:
        errors.append(f"live_metrics:core_total_loc_ceiling_exceeded:{int(ctot)}>16000")
    for rel in _METRICS_DOCS:
        p = repo_root / rel
        if p.is_file():
            _check_doc_live_metrics(rel, p.read_text(encoding="utf-8"), live, errors)


def check_release_snapshot_sync(
    repo_root: Path, *, live_metrics: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Run all release snapshot synchronization checks and return a structured report."""
    errors: list[str] = []
    version = _read_pyproject_version(repo_root)
    if version is None:
        errors.append("pyproject.toml:missing_version")
    _check_llms_parity(repo_root, errors)
    _check_stale_markers(repo_root, errors)
    if version is not None:
        _check_version_headers(repo_root, version, errors)
    if live_metrics is not None:
        _check_live_metrics(repo_root, live_metrics, errors)
    return {
        "ok": len(errors) == 0,
        "version": version,
        "errors": errors,
        "live_metrics": live_metrics,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Verify release snapshot sync across repo docs.")
    p.add_argument("--repo-root", type=Path, default=ROOT, help="Repository root directory.")
    p.add_argument(
        "--live-metrics-json",
        type=Path,
        default=None,
        help="Optional JSON file with live pytest/mypy/LOC metrics.",
    )
    p.add_argument(
        "--measure-loc",
        action="store_true",
        help="Measure live core LOC from --repo-root and merge into live metrics.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    live: dict[str, Any] | None = None
    if args.measure_loc:
        live = dict(measure_live_loc(args.repo_root))
    if args.live_metrics_json is not None:
        loaded = json.loads(args.live_metrics_json.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("--live-metrics-json must contain a JSON object.")
        live = {**(live or {}), **loaded}
    report = check_release_snapshot_sync(args.repo_root, live_metrics=live)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
