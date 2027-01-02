# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit and negative-control tests for pure-stdlib `scripts/a2o_checkpatch.py`."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from tests.conftest import REPO_ROOT
SCRIPT = REPO_ROOT / "scripts" / "a2o_checkpatch.py"
TODAY = "2026-12-26"
def _run(root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), "--root", str(root), "--today", TODAY, *extra],
        capture_output=True,
        text=True,
        check=False,
    )
def _run_json(root: Path, *extra: str) -> tuple[int, dict[str, Any]]:
    proc = _run(root, "--format", "json", *extra)
    assert proc.stdout.strip(), f"stderr={proc.stderr}"
    return proc.returncode, json.loads(proc.stdout)
def _make_mini_repo(tmp_path: Path, *, with_abi: bool = False) -> Path:
    pkg = tmp_path / "src" / "demo"
    (pkg / "core").mkdir(parents=True)
    (pkg / "kernels").mkdir(parents=True)
    (pkg / "runtime").mkdir(parents=True)
    (pkg / "integrations").mkdir(parents=True)
    (tmp_path / "tests").mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        '__all__ = ["foo"]\n\ndef foo(x: int = 1) -> int:\n    return x\n',
        encoding="utf-8",
    )
    (pkg / "core" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "kernels" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "runtime" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "integrations" / "__init__.py").write_text("", encoding="utf-8")
    abi_line = ""
    if with_abi:
        abi_path = tmp_path / "docs" / "PUBLIC_ABI.json"
        abi_path.parent.mkdir(parents=True, exist_ok=True)
        abi_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "top_level_all": ["foo"],
                    "top_level_exports": {
                        "foo": {
                            "kind": "function",
                            "defining_module": "demo",
                            "params": [
                                {
                                    "name": "x", "kind": "POSITIONAL_OR_KEYWORD", "has_default": True,
                                    "default_canonical": "1",
                                }
                            ],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        abi_line = 'public_abi_snapshot = "docs/PUBLIC_ABI.json"\n'
    (tmp_path / ".a2o-checkpatch.toml").write_text(
        f'package_root = "src/demo"\n'
        f'tests_root = "tests"\n'
        f"{abi_line}"
        f'staging_dir = "staging"\n'
        f"generated_allowlist = []\n\n"
        f"[layers]\n"
        f'layer0_dirs = ["core"]\n'
        f"layer0_files = []\n"
        f'layer1_dirs = ["kernels"]\n'
        f"layer1_files = []\n"
        f'layer2_dirs = ["runtime", "sync", "delta"]\n'
        f"layer2_files = []\n"
        f'layer3_dirs = ["integrations", "cli"]\n'
        f"layer3_files = []\n",
        encoding="utf-8",
    )
    return tmp_path
def test_live_repo_ratchet_passes() -> None:
    proc = _run(REPO_ROOT, "--ratchet")
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
def test_e01_public_abi_drift_detected(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path, with_abi=True)
    rc, data = _run_json(root)
    assert rc == 0 and data["rule_counts"] == {}
    (root / "src" / "demo" / "__init__.py").write_text(
        '__all__ = ["foo"]\n\ndef foo(x: int = 2) -> int:\n    return x\n',
        encoding="utf-8",
    )
    rc2, data2 = _run_json(root)
    assert rc2 == 1 and data2["rule_counts"].get("A2O-E01", 0) >= 1
def test_e02_dag_violation_and_type_checking_exemption(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    (root / "src" / "demo" / "core" / "a.py").write_text(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from demo.integrations import b\n"
        "def ok() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    rc, data = _run_json(root)
    assert rc == 0 and "A2O-E02" not in data["rule_counts"]
    (root / "src" / "demo" / "core" / "a.py").write_text(
        "from demo.integrations import b\ndef bad() -> int:\n    return 1\n",
        encoding="utf-8",
    )
    rc2, data2 = _run_json(root)
    assert rc2 == 1 and data2["rule_counts"].get("A2O-E02", 0) >= 1
def test_e03_staging_import_blocked_but_init_compat_allowed(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    feat = root / "src" / "demo" / "staging" / "exp"
    feat.mkdir(parents=True)
    (feat / "STAGING_MANIFEST.md").write_text(
        "---\nowner: team\nentered_on: 2026-12-26\nsunset_date: 2027-03-26\n"
        "silicon_exit_criteria: gfx942 pass\npromotion_target: demo.runtime\n---\n",
        encoding="utf-8",
    )
    (feat / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "src" / "demo" / "__init__.py").write_text(
        "import importlib\n"
        '__all__ = ["foo"]\n'
        '_COMPAT_EXPORTS = {"Old": (".staging.exp.mod", "VALUE")}\n'
        "def foo(x: int = 1) -> int:\n    return x\n"
        "def __getattr__(name: str):\n"
        "    return importlib.import_module(_COMPAT_EXPORTS[name][0], __name__)\n",
        encoding="utf-8",
    )
    rc, data = _run_json(root)
    assert rc == 0 and "A2O-E03" not in data["rule_counts"]
    (root / "src" / "demo" / "runtime" / "bad.py").write_text(
        "from demo.staging.exp import mod\ndef f() -> int:\n    return mod.VALUE\n",
        encoding="utf-8",
    )
    rc2, data2 = _run_json(root)
    assert rc2 == 1 and data2["rule_counts"].get("A2O-E03", 0) >= 1
def test_e04_shim_detected_and_clean_namespace_init_exempt(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    (root / "src" / "demo" / "kernels" / "__init__.py").write_text(
        "from .impl import run\n__all__ = ['run']\n", encoding="utf-8"
    )
    (root / "src" / "demo" / "kernels" / "impl.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")
    rc, data = _run_json(root)
    assert rc == 0 and "A2O-E04" not in data["rule_counts"]
    (root / "src" / "demo" / "runtime" / "old_shim.py").write_text(
        "import importlib\n__all__ = []\n"
        "def __getattr__(n):\n    return getattr(importlib.import_module('demo.core'), n)\n",
        encoding="utf-8",
    )
    rc2, data2 = _run_json(root)
    assert rc2 == 1 and data2["rule_counts"].get("A2O-E04", 0) == 1
def test_e05_fossil_test_name_regex(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    (root / "tests" / "test_v028_patch.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (root / "tests" / "test_domain_behavior.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    rc, data = _run_json(root)
    assert rc == 1 and data["rule_counts"].get("A2O-E05") == 1
def test_e06_duplicate_kernels_detected(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    (root / "src" / "demo" / "core" / "kernels").mkdir(parents=True)
    rc, data = _run_json(root)
    assert rc == 1 and data["rule_counts"].get("A2O-E06") == 1
def test_e07_density_and_generated_allowlist(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    dense_line = "X = " + " + ".join(["1"] * 20) + "\n"
    (root / "src" / "demo" / "core" / "dense.py").write_text(dense_line, encoding="utf-8")
    rc, data = _run_json(root)
    assert rc == 1 and data["rule_counts"].get("A2O-E07", 0) == 1
    # Generated marker alone without allowlist must NOT exempt.
    (root / "src" / "demo" / "core" / "dense.py").write_text(
        "# a2o-checkpatch: generated\n" + dense_line, encoding="utf-8"
    )
    rc2, data2 = _run_json(root)
    assert rc2 == 1 and data2["rule_counts"].get("A2O-E07", 0) == 1
    # Adding to generated_allowlist exempts cleanly.
    cfg_path = root / ".a2o-checkpatch.toml"
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace(
            "generated_allowlist = []", 'generated_allowlist = ["core/dense.py"]'
        ),
        encoding="utf-8",
    )
    rc3, data3 = _run_json(root)
    assert rc3 == 0 and "A2O-E07" not in data3["rule_counts"]
def test_e08_staging_manifest_missing_and_expired(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    feat = root / "src" / "demo" / "staging" / "alpha"
    feat.mkdir(parents=True)
    rc, data = _run_json(root)
    assert rc == 1 and data["rule_counts"].get("A2O-E08") == 1
    (feat / "STAGING_MANIFEST.md").write_text(
        "---\nowner: team\nentered_on: 2026-01-01\nsunset_date: 2026-06-01\n"
        "silicon_exit_criteria: sm90\npromotion_target: demo.runtime\n---\n",
        encoding="utf-8",
    )
    rc2, data2 = _run_json(root)
    assert rc2 == 1 and data2["rule_counts"].get("A2O-E08") == 1
def test_w01_w02_w03_w04_and_triton_relaxations(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    # 405 simple lines in core -> W01 (soft > 400, <= 600).
    (root / "src" / "demo" / "core" / "big.py").write_text(
        "".join(f"V_{i} = {i}\n" for i in range(405)), encoding="utf-8"
    )
    # Deep nesting (depth=4) vs guard early-return + flat elif vs @triton.jit (depth=4 allowed).
    (root / "src" / "demo" / "runtime" / "flow.py").write_text(
        "def deep(x):\n"
        "    if x:\n"
        "        for i in range(3):\n"
        "            while i:\n"
        "                if i == 1:\n"
        "                    return i\n"
        "    return 0\n\n"
        "def guarded_flat(x):\n"
        "    if not x:\n        return 0\n"
        "    if x == 1:\n        return 1\n"
        "    elif x == 2:\n        return 2\n"
        "    elif x == 3:\n        return 3\n"
        "    elif x == 4:\n        return 4\n"
        "    elif x == 5:\n        return 5\n"
        "    return 6\n\n"
        "import triton\n"
        "@triton.jit\n"
        "def kern(x):\n"
        "    if x:\n"
        "        for i in range(3):\n"
        "            while i:\n"
        "                if i == 1:\n"
        "                    return i\n",
        encoding="utf-8",
    )
    rc, data = _run_json(root, "--strict")
    assert rc == 1
    assert data["rule_counts"].get("A2O-W01") == 1
    assert data["rule_counts"].get("A2O-W02") == 1  # only `deep`, not `guarded_flat` or `kern`
    assert data["rule_counts"].get("A2O-W04") == 1
def test_w03_function_length_and_locals(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    body = "".join(f"    v{i} = {i}\n" for i in range(12)) + "    return v0\n"
    (root / "src" / "demo" / "runtime" / "locals.py").write_text(f"def too_many_locals():\n{body}", encoding="utf-8")
    rc, data = _run_json(root, "--strict")
    assert rc == 1 and data["rule_counts"].get("A2O-W03") == 1
def test_fail_closed_exit_2_cases(tmp_path: Path) -> None:
    # 1) Missing config
    assert _run(tmp_path).returncode == 2
    root = _make_mini_repo(tmp_path)
    # 2) SyntaxError
    bad_py = root / "src" / "demo" / "core" / "broken.py"
    bad_py.write_text("def broken(:\n", encoding="utf-8")
    assert _run(root).returncode == 2
    bad_py.unlink()
    # 3) Bare ignore tag
    tag_py = root / "src" / "demo" / "core" / "tags.py"
    tag_py.write_text("# a2o-checkpatch: ignore=A2O-W01\nX = 1\n", encoding="utf-8")
    assert _run(root).returncode == 2
    # 4) Expired ignore tag
    tag_py.write_text(
        '# a2o-checkpatch: ignore=A2O-W01 reason="old" expires=2025-01-01\nX = 1\n',
        encoding="utf-8",
    )
    assert _run(root).returncode == 2
    # 5) Forbidden inline ignore on A2O-E01..E05, A2O-E09, and A2O-E10
    for rule in ("A2O-E01", "A2O-E02", "A2O-E03", "A2O-E04", "A2O-E05", "A2O-E09", "A2O-E10"):
        tag_py.write_text(
            f'# a2o-checkpatch: ignore={rule} reason="nope" expires=2027-01-01\nX = 1\n',
            encoding="utf-8",
        )
        assert _run(root).returncode == 2
    tag_py.unlink()
    # 6) Corrupt baseline JSON under --ratchet
    (root / ".a2o-checkpatch-baseline.json").write_text("{corrupt", encoding="utf-8")
    assert _run(root, "--ratchet").returncode == 2
    # 7) Zero-exemption rules A2O-E05 / A2O-E09 / A2O-E10 forbidden in baseline -> exit 2
    for zrule in ("A2O-E05", "A2O-E09", "A2O-E10"):
        (root / ".a2o-checkpatch-baseline.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "total_findings": 1,
                    "rule_counts": {zrule: 1},
                    "fingerprints": {f"{zrule}|tests/test_x.py|sym": 1},
                }
            ),
            encoding="utf-8",
        )
        assert _run(root, "--ratchet").returncode == 2
def test_e05_fossil_regex_catches_mid_and_suffix_tokens(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    cfg = root / ".a2o-checkpatch.toml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace(
            "fossil_test_regex = '^test_(v\\d+|m\\d{2}|rc\\d+|rt\\d+|wave\\d+|patch\\d+|pr\\d{3,}|p\\d+_|pathA|redteam)'",
            "fossil_test_regex = '(?i)(?:^test_(?:v\\d+|m\\d[\\dx]|rc\\d+|rt\\d+|wave\\d+|patch\\d+|pr\\d{3,}|p\\d+_|path[a-z]|redteam)|_(?:redteam|wave\\d+|patch\\d+|rc\\d+)(?:_|\\.py$))'",
        ),
        encoding="utf-8",
    )
    for nm in ("test_m2x_parity_gpu.py", "test_foo_redteam.py", "test_bar_wave3_check.py"):
        (root / "tests" / nm).write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    rc, data = _run_json(root)
    assert rc == 1 and data["rule_counts"].get("A2O-E05") == 3
def test_e09_blocks_mock_and_empty_test(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    (root / "tests" / "test_bad_mock.py").write_text(
        "from unittest.mock import MagicMock\n"
        "def test_empty():\n    pass\n"
        "def test_mm():\n    m = MagicMock()\n    assert m is not None\n",
        encoding="utf-8",
    )
    rc, data = _run_json(root)
    assert rc == 1 and data["rule_counts"].get("A2O-E09", 0) >= 2
def test_ratchet_detects_new_violation_and_stale_bloat(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    # Use a warning-level A2O-W03 fixture (A2O-E05/A2O-E09 have zero baseline exemption).
    body = "".join(f"    v{i} = {i}\n" for i in range(12)) + "    return v0\n"
    wfile = root / "src" / "demo" / "runtime" / "locals_a.py"
    wfile.write_text(f"def fn_a():\n{body}", encoding="utf-8")
    assert _run(root, "--write-baseline").returncode == 0
    assert _run(root, "--ratchet").returncode == 0
    # New violation -> exit 1
    wfile2 = root / "src" / "demo" / "runtime" / "locals_b.py"
    wfile2.write_text(f"def fn_b():\n{body}", encoding="utf-8")
    rc_new, d_new = _run_json(root, "--ratchet")
    assert rc_new == 1 and d_new["new_regressions"]
    # Remove both -> baseline is now bloated/stale -> exit 1
    wfile.unlink()
    wfile2.unlink()
    rc_stale, d_stale = _run_json(root, "--ratchet")
    assert rc_stale == 1 and d_stale["stale_baseline"]
def test_e10_silicon_verified_adapters_and_loc_caps(tmp_path: Path) -> None:
    root = _make_mini_repo(tmp_path)
    e2e = root / "tests" / "test_ok_adapter.py"
    e2e.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (root / "src" / "demo" / "integrations" / "ok_ad.py").write_text("X = 1\n", encoding="utf-8")
    mpath = root / "docs" / "SILICON_VERIFIED_ADAPTERS.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    base_entry = {
        "module": "integrations/ok_ad.py", "framework": "ok", "status": "SILICON_VERIFIED",
        "hardware_target": "cpu", "e2e_test_path": "tests/test_ok_adapter.py",
        "evidence_anchor": "2475f500fda1d3c1", "verified_date": "2027-01-02", "max_loc": 20,
    }
    def _write_m(entries: list[dict[str, Any]]) -> None:
        mpath.write_text(json.dumps({"schema_version": 1, "core_non_adapter_exemptions": ["integrations/__init__.py"], "verified_adapters": entries}), encoding="utf-8")
    (root / ".a2o-checkpatch.toml").write_text(
        (root / ".a2o-checkpatch.toml").read_text(encoding="utf-8")
        + '\n[thresholds]\nmax_src_total_loc = 500\nmax_tests_total_loc = 500\n'
        + '[adapter_gate]\nmanifest_path = "docs/SILICON_VERIFIED_ADAPTERS.json"\nforbidden_src_keywords = ["cloud_contracts"]\n',
        encoding="utf-8",
    )
    _write_m([base_entry])
    rc0, d0 = _run_json(root)
    assert rc0 == 0 and "A2O-E10" not in d0["rule_counts"]
    _write_m([{**base_entry, "status": "READY_PENDING_SILICON"}])
    rc1, d1 = _run_json(root)
    assert rc1 == 1 and d1["rule_counts"].get("A2O-E10", 0) == 1
    _write_m([base_entry])
    unreg = root / "src" / "demo" / "integrations" / "foo_rl.py"
    unreg.write_text("X = 1\n", encoding="utf-8")
    rc2, d2 = _run_json(root)
    assert rc2 == 1 and any("unverified_adapter:integrations/foo_rl.py" in f["symbol"] for f in d2["findings"])
    unreg.unlink()
    cc = root / "src" / "demo" / "runtime" / "cloud_contracts.py"
    cc.write_text("X = 1\n", encoding="utf-8")
    rc3, d3 = _run_json(root)
    assert rc3 == 1 and any("forbidden_src_kw:cloud_contracts" in f["symbol"] for f in d3["findings"])
