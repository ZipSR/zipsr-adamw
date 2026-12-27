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
"""AST anti-mock & non-vacuity contract gate (`AM-1..AM-6` + `A2O-E05`/`A2O-E09`)."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any

def _find_repo_root() -> Path:
    cur = Path(__file__).resolve().parent
    for cand in (cur, *cur.parents):
        if (cand / "pyproject.toml").is_file():
            return cand
    raise RuntimeError(f"Could not locate pyproject.toml above {cur}")

REPO_ROOT = _find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path[:0] = [str(REPO_ROOT)]

_CHECKPATCH_PATH = REPO_ROOT / "scripts" / "a2o_checkpatch.py"
_CONFIG_PATH = REPO_ROOT / ".a2o-checkpatch.toml"

def _load_checkpatch_module() -> Any:
    spec = importlib.util.spec_from_file_location("a2o_checkpatch_mod", _CHECKPATCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

_CP = _load_checkpatch_module()

_NEGATIVE_CONTROL_SAMPLES: dict[str, tuple[str, str, str]] = {
    "AM-1": (
        "tests/cpu/unit/sample_am1.py",
        "from unittest.mock import MagicMock\n\ndef test_m() -> None:\n    x = MagicMock()\n    assert x is not None\n", "AM-1",
    ),
    "AM-2": (
        "tests/cpu/unit/sample_am2.py",
        "class _FakeFSDP2Module:\n    pass\n\ndef test_f() -> None:\n    assert _FakeFSDP2Module is not None\n", "AM-2",
    ),
    "AM-3": (
        "tests/cpu/integration/test_rlvr_sync_bridges_and_verl.py",
        "# antimock-boundary: vllm\nfrom types import SimpleNamespace\n\n"
        "def test_s() -> None:\n"
        "    a = SimpleNamespace(x=1)\n    b = SimpleNamespace(x=2)\n"
        "    c = SimpleNamespace(x=3)\n    d = SimpleNamespace(x=4)\n"
        "    assert (a.x + b.x + c.x + d.x) == 10\n",
        "AM-3",
    ),
    "AM-4": (
        "tests/cpu/unit/sample_am4.py", "def test_taut(obj) -> None:\n    obj.assert_called_once()\n", "AM-4",
    ),
    "AM-5": (
        "tests/cpu/unit/sample_am5.py", "def test_empty() -> None:\n    pass\n", "AM-5",
    ),
    "A2O-E05": (
        "tests/cpu/unit/test_v099_fake.py", "def test_ok() -> None:\n    assert 1 + 1 == 2\n", "A2O-E05",
    ),
}

def _evaluate_negative_controls() -> tuple[int, list[str]]:
    cfg = _CP.load_config(_CONFIG_PATH, REPO_ROOT)
    hits = 0
    failures: list[str] = []
    for label, (rel_path, src, expected_marker) in _NEGATIVE_CONTROL_SAMPLES.items():
        if expected_marker == "A2O-E05":
            fname = Path(rel_path).name
            if cfg.fossil_test_regex.search(fname):
                hits += 1
            else:
                failures.append(f"{label}: fossil_test_regex missed {fname}")
            continue
        tree = ast.parse(src, filename=rel_path)
        found = _CP._audit_test_ast_antimock(tree, rel_path, cfg, source=src)
        matched = [f for f in found if f.rule == "A2O-E09" and expected_marker in f.message]
        if matched:
            hits += 1
        else:
            failures.append(f"{label}: expected A2O-E09/{expected_marker}, got {found}")
    return hits, failures

def test_no_tautological_mocks_repo_clean() -> None:
    cfg = _CP.load_config(_CONFIG_PATH, REPO_ROOT)
    violations: list[str] = []
    scanned = 0
    for test_path in sorted(cfg.tests_root.rglob("test_*.py")):
        if "__pycache__" in test_path.parts or "fixtures" in test_path.parts:
            continue
        rel = test_path.relative_to(cfg.repo_root).as_posix()
        src = test_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        scanned += 1
        if cfg.fossil_test_regex.search(test_path.name):
            violations.append(f"A2O-E05 {rel}: fossil test filename")
        for finding in _CP._audit_test_ast_antimock(tree, rel, cfg, source=src):
            violations.append(f"{finding.rule} {finding.path}:{finding.line} [{finding.symbol}] {finding.message}")
    assert scanned >= 30, f"Expected >= 30 test files scanned, got {scanned}"
    assert not violations, "Anti-mock / fossil violations found:\n" + "\n".join(violations)

def test_antimock_negative_controls_all_fail() -> None:
    hits, failures = _evaluate_negative_controls()
    assert not failures, "\n".join(failures)
    assert hits == len(_NEGATIVE_CONTROL_SAMPLES) == 6

    # Also verify mid/suffix fossil regex catches escape names.
    cfg = _CP.load_config(_CONFIG_PATH, REPO_ROOT)
    for bad_name in (
        "test_m2x_parity_and_spills_gpu.py",
        "test_foo_redteam.py",
        "test_bar_wave2_extra.py",
        "test_baz_patch4.py",
        "test_qux_rc1.py",
    ):
        assert cfg.fossil_test_regex.search(bad_name), f"fossil_test_regex missed {bad_name}"

def _cli_plant_fault() -> int:
    cfg = _CP.load_config(_CONFIG_PATH, REPO_ROOT)
    with tempfile.TemporaryDirectory() as td:
        planted = Path(td) / "test_v099_fake.py"
        src = (
            "from unittest.mock import MagicMock\n"
            "class _FakeTensor:\n    pass\n"
            "def test_empty() -> None:\n    pass\n"
            "def test_taut(m) -> None:\n    m.assert_called_once()\n"
            "def test_mm() -> None:\n    x = MagicMock()\n    assert x is not None\n"
        )
        planted.write_text(src, encoding="utf-8")
        tree = ast.parse(src, filename=planted.name)
        found = _CP._audit_test_ast_antimock(tree, f"tests/cpu/unit/{planted.name}", cfg, source=src)
        fossil_hit = bool(cfg.fossil_test_regex.search(planted.name))
        hits, failures = _evaluate_negative_controls()
        ok = (
            fossil_hit
            and any("AM-1" in f.message for f in found)
            and any("AM-2" in f.message for f in found)
            and any("AM-4" in f.message for f in found)
            and any("AM-5" in f.message for f in found)
            and hits == 6
            and not failures
        )
        print(f"PLANT_FAULT_DETECTED={hits}/6 planted_findings={len(found)} fossil={fossil_hit}")
        return 1 if ok else 0

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Anti-mock AST gate self-check")
    parser.add_argument("--plant-fault", action="store_true")
    args = parser.parse_args(argv)
    if args.plant_fault:
        return _cli_plant_fault()
    test_no_tautological_mocks_repo_clean()
    test_antimock_negative_controls_all_fail()
    print("ANTIMOCK_GATE_OK=true")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
