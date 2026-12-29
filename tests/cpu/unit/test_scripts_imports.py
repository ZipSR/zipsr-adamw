# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""AST regression test verifying every `from zipsr_adamw... import ...` in `scripts/*.py`."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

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
