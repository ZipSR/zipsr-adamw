#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors
# Licensed under the Apache License, Version 2.0 (the "License"); see LICENSE for details.
"""Verify version consistency across manifests, landing page/SVGs, and bundled skill copy."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("pyproject", "pyproject.toml", r'^version\s*=\s*"([^"]+)"'),
    ("init", "src/zipsr_adamw/__init__.py", r'^__version__\s*=\s*"([^"]+)"'),
    ("calc_init", "tools/zipsr_calc/zipsr_calc/__init__.py", r'^__version__\s*=\s*"([^"]+)"'),
    ("calc_spec", "tools/zipsr_calc/zipsr_calc/calc_spec.py", r'^ZIPSR_VERSION\s*=\s*"([^"]+)"'),
    ("calc_pyproject", "tools/zipsr_calc/pyproject.toml", r'^version\s*=\s*"([^"]+)"'),
    ("citation", "CITATION.cff", r'^version:\s*"([^"]+)"'),
    ("skill", "skills/zipsr-adamw/SKILL.md", r'^\s*version:\s*"([^"]+)"'),
    ("bundled_skill", "src/zipsr_adamw/data/skill/SKILL.md", r'^\s*version:\s*"([^"]+)"'),
    ("docs_index_jsonld", "docs/index.html", r'"version"\s*:\s*"([^"]+)"'),
    ("docs_index_title", "docs/index.html", r'<title>zipsr-adamw\s+v([0-9][^\s<—]*)'),
    ("docs_index_og", "docs/index.html", r'property="og:title"\s+content="zipsr-adamw\s+v([0-9][^\s—"]*)'),
    ("docs_index_pypi", "docs/index.html", r'PyPI\s+\(v([0-9][^)]*)\)'),
    ("docs_hero_svg", "docs/assets/hero-mechanism.svg", r'ZIPSR-ADAMW\s+v([0-9][^\s<]*)'),
    ("assets_hero_svg", "assets/hero-mechanism.svg", r'ZIPSR-ADAMW\s+v([0-9][^\s<]*)'),
    ("assets_banner_svg", "assets/banner.svg", r'^\s*v([0-9]+\.[0-9]+\.[0-9]+[^\s<]*)\s+·'),
    ("assets_social_svg", "assets/social-preview-1280x640.svg", r'ZipSR-AdamW\s+v([0-9][^\s<(]*)'),
)


def _check_skill_bundle_parity() -> list[str]:
    src_root = ROOT / "skills" / "zipsr-adamw"
    dst_root = ROOT / "src" / "zipsr_adamw" / "data" / "skill"
    diffs: list[str] = []
    if not src_root.is_dir():
        return [f"missing_dir:{src_root.relative_to(ROOT)}"]
    if not dst_root.is_dir():
        return [f"missing_dir:{dst_root.relative_to(ROOT)}"]
    src_files = {p.relative_to(src_root).as_posix(): p for p in src_root.rglob("*") if p.is_file()}
    dst_files = {p.relative_to(dst_root).as_posix(): p for p in dst_root.rglob("*") if p.is_file()}
    for rel in sorted(set(src_files) | set(dst_files)):
        if rel not in src_files:
            diffs.append(f"extra_in_bundle:{rel}")
        elif rel not in dst_files:
            diffs.append(f"missing_in_bundle:{rel}")
        elif src_files[rel].read_bytes() != dst_files[rel].read_bytes():
            diffs.append(f"content_mismatch:{rel}")
    return diffs


def _check_delta_artifact_dynamic_version() -> list[str]:
    da = ROOT / "src" / "zipsr_adamw" / "sync" / "delta_artifact.py"
    if not da.is_file():
        return ["missing:src/zipsr_adamw/sync/delta_artifact.py"]
    txt = da.read_text(encoding="utf-8")
    issues: list[str] = []
    if "0.2.9p1" in txt:
        issues.append("stale_version_literal:delta_artifact.py:0.2.9p1")
    if "__version__" not in txt:
        issues.append("missing_dynamic_version:delta_artifact.py:__version__")
    return issues


def main() -> int:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for key, rel, pat in _TARGETS:
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{key}:{rel}")
            continue
        txt = path.read_text(encoding="utf-8")
        m = re.search(pat, txt, flags=re.MULTILINE)
        if m is None:
            missing.append(f"{key}:{rel}")
        else:
            versions[key] = m.group(1)
    skill_diffs = _check_skill_bundle_parity()
    delta_issues = _check_delta_artifact_dynamic_version()
    if missing or skill_diffs or delta_issues:
        print(json.dumps({"ok": False, "missing": missing, "skill_diffs": skill_diffs, "delta_issues": delta_issues}))
        return 1
    ok = len(set(versions.values())) == 1
    print(json.dumps({"ok": ok, "versions": versions, "skill_bundle_parity": "ok", "delta_version_dynamic": "ok"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
