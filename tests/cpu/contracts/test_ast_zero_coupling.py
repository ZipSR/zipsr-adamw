# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""AST and text guard asserting zero internal coupling or hard `numpy`/`triton` deps."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.conftest import REPO_ROOT, SRC_ROOT

# Assembled via concatenation so this guard file itself stays free of raw internal tokens.
_FORBIDDEN_IMPORTS = (
    "cl2_" + "2b",
    "novel_" + "arch",
    "zipsr_" + "cleanroom",
    "unified_scale_dyn_" + "adamw",
    "run_" + "rocm",
    "usl" + "_",
    "numpy",
)

_FORBIDDEN_STRINGS = (
    "setup_" + "forge",
    "scratch" + "pad",
    "loop_" + "gates",
    "rul" + "ing",
    "DDPAware" + "NovelArch",
    "Opt" + "N2b",
    "sys.path." + "insert",
    "DISC-" + "CLOUD",
    "RP-" + "R1-",
    "VAST-" + "2B-",
    "HA-" + "H2",
    "BM-" + "COLAB",
    "pending final written " + "audit",
    "HTTP " + "204",
    "reap " + "0/0",
)
# Internal ticket tags prohibited across all public documentation (src/ tests retain WBF-Z3-03 match assertions).
_FORBIDDEN_PUBLIC_DOC_STRINGS = (
    "WBF-" + "Z3",
    "WBF-" + "MILES",
    "WBF-" + "PERF",
    "R3-" + "P2-",
)
_FORBIDDEN_WORD_REGEXES = (re.compile(r"\b" + "rs" + "id" + r"\b"),)

_FORBIDDEN_TOPLEVEL_OPTIONAL_DEPS = (
    "axolotl", "vllm", "sglang", "safetensors", "bitsandbytes", "trl", "verl", "torchao", "infinity", "megatrain", "wandb",
    "opentelemetry", "prometheus_client", "transformer_engine", "torchtitan", "diffusers", "lerobot", "draccus", "swift",
    "llamafactory", "zstandard", "peft", "liger_kernel",
)

def _iter_python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)

def _iter_text_files(root: Path) -> list[Path]:
    exts = {".py", ".md", ".html", ".yaml", ".yml", ".txt"}
    return sorted(
        p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix.lower() in exts
    )

def test_core_ast_zero_forbidden_imports_or_sys_path() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in _FORBIDDEN_IMPORTS:
                        if alias.name == bad or alias.name.startswith(bad):
                            violations.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in _FORBIDDEN_IMPORTS:
                    if node.module == bad or node.module.startswith(bad):
                        violations.append(f"{path}:{node.lineno}: from {node.module}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "insert"
                    and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "path"
                ):
                    violations.append(f"{path}:{node.lineno}: forbidden path.insert call")
    assert not violations, f"Forbidden AST imports/calls: {violations}"

def test_core_ast_zero_eager_optional_framework_imports() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for stmt in tree.body:
            # Top-level imports and module-level try/except imports must stay lazy.
            nodes_to_check: list[ast.stmt] = [stmt]
            if isinstance(stmt, ast.Try):
                nodes_to_check.extend(stmt.body)
                nodes_to_check.extend(stmt.orelse)
            for node in nodes_to_check:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in _FORBIDDEN_TOPLEVEL_OPTIONAL_DEPS:
                            violations.append(f"{path}:{node.lineno}: eager top-level import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in _FORBIDDEN_TOPLEVEL_OPTIONAL_DEPS:
                        violations.append(f"{path}:{node.lineno}: eager top-level from {node.module}")
    assert not violations, f"Forbidden eager optional framework imports: {violations}"

def _check_text_forbidden(path: Path, text: str, violations: list[str], *, public_doc: bool = False) -> None:
    low = text.lower()
    tokens = (*_FORBIDDEN_STRINGS, *_FORBIDDEN_PUBLIC_DOC_STRINGS) if public_doc else _FORBIDDEN_STRINGS
    for tok in tokens:
        hit = (tok.lower() in low) if tok == ("rul" + "ing") else (tok in text)
        if hit:
            violations.append(f"{path}: contains {tok!r}")
    for rx in _FORBIDDEN_WORD_REGEXES:
        if rx.search(text):
            violations.append(f"{path}: matches {rx.pattern!r}")


def test_repo_zero_internal_tokens() -> None:
    violations: list[str] = []
    scan_roots = [
        (SRC_ROOT, False),
        (REPO_ROOT / "examples", False),
        (REPO_ROOT / "benchmarks", False),
        (REPO_ROOT / "tests", False),
        (REPO_ROOT / "docs", True),
    ]
    for root, is_pub in scan_roots:
        if not root.exists():
            continue
        for path in _iter_text_files(root):
            _check_text_forbidden(path, path.read_text(encoding="utf-8"), violations, public_doc=is_pub)
    for rel in ("README.md", "CHANGELOG.md", "llms.txt", "CITATION.cff", "skills/zipsr-adamw/SKILL.md"):
        fp = REPO_ROOT / rel
        if fp.is_file():
            _check_text_forbidden(fp, fp.read_text(encoding="utf-8"), violations, public_doc=True)
    assert not violations, f"Forbidden internal tokens: {violations}"
