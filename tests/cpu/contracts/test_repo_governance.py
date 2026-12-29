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
"""Repository governance contracts: PEP 562 warnings, LOC budgets, PERM-REJ, CI pins, nightly bench."""

from __future__ import annotations

import pytest

import ast
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

from tests.conftest import REPO_ROOT, SRC_ROOT

_CORE_TOP_LEVEL_FILES = frozenset({"grouping.py", "optim.py", "quant.py"})

def _measure_core_loc() -> tuple[int, int]:
    core_non_kernels = 0
    core_total = 0
    for path in sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel == "__init__.py":
            continue
        if rel.startswith(("core/", "kernels/")) or rel in _CORE_TOP_LEVEL_FILES:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            core_total += n_lines
            if not rel.startswith("kernels/"):
                core_non_kernels += n_lines
    return core_non_kernels, core_total

@pytest.mark.parametrize(
    ("mod_name", "attr_name", "target_hint"),
    [
        ("zipsr_adamw", "ADAMW4BIT_BLOCK_SIZE", "zipsr_adamw.quant"),
        ("zipsr_adamw", "PRESET_CONFIGS", "zipsr_adamw.runtime.presets"),
    ],
)
def test_deprecated_shims_warn_future_and_hide_from_all_and_dir(
    mod_name: str, attr_name: str, target_hint: str
) -> None:
    probe = r"""
import importlib, sys, warnings
sys.path[:0] = [sys.argv[1]]
mod_name, attr_name, target_hint = sys.argv[2], sys.argv[3], sys.argv[4]
mod = importlib.import_module(mod_name)
assert attr_name not in getattr(mod, "__all__", []), f"{attr_name} leaked into __all__"
assert attr_name not in dir(mod), f"{attr_name} leaked into dir() before access"
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    val = getattr(mod, attr_name)
assert val is not None
fw = [w for w in caught if issubclass(w.category, FutureWarning)]
assert fw, f"Expected FutureWarning for {mod_name}.{attr_name}, got {[w.category for w in caught]}"
msg = str(fw[0].message)
assert "v0.4.0" in msg and target_hint in msg, f"Unexpected warning msg: {msg!r}"
assert attr_name not in dir(mod), f"{attr_name} leaked into dir() after access"
print("SHIM_OK")
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            probe,
            str(REPO_ROOT / "src"),
            mod_name,
            attr_name,
            target_hint,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Shim probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SHIM_OK" in proc.stdout

def test_public_ema_and_emb_rowv_config_do_not_warn() -> None:
    probe = r"""
import sys, warnings
sys.path[:0] = [sys.argv[1]]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    from zipsr_adamw.runtime.ema import HostPolyakEMA
    from zipsr_adamw.integrations import (
        FP8EpilogueTarget, SUPPORTED_FP8_EPILOGUE_MODES, SUPPORTED_TARGET_EMA_MODES, ZipSRWeightSync, quantize_mxfp8_ue8m0_dual_ref,
        quantize_mxfp8_ue8m0_rowwise_ref,
    )
    from zipsr_adamw.kernels.emb_rowv import normalize_emb_state_mode
    assert HostPolyakEMA is not None
    assert FP8EpilogueTarget is not None and ZipSRWeightSync is not None
    assert SUPPORTED_FP8_EPILOGUE_MODES and SUPPORTED_TARGET_EMA_MODES
    assert callable(quantize_mxfp8_ue8m0_dual_ref) and callable(quantize_mxfp8_ue8m0_rowwise_ref)
    assert normalize_emb_state_mode("row_v_int8_m") == ("row_v_int8_m", False)
fw = [w for w in caught if issubclass(w.category, FutureWarning)]
assert not fw, f"Unexpected FutureWarning: {[str(w.message) for w in fw]}"
print("SILENT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Silent probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SILENT_OK" in proc.stdout

def test_emb_rowv_registration_contract_isolated() -> None:
    direct_probe = r"""
import sys, torch, torch.nn as nn
sys.path[:0] = [sys.argv[1]]
from zipsr_adamw.optim import ZipSRAdamW
emb = nn.Embedding(16, 128)
opt = ZipSRAdamW(
    [{"params": [emb.weight], "zipsr_emb": True, "emb_row_v_int8_m": True}],
    lr=1e-3,
    emb_state_mode="row_v_int8_m",
    use_triton=False,
    warn_untagged_params=False,
)
emb.weight.grad = torch.ones_like(emb.weight)
try:
    opt.step()
    raise AssertionError("Expected RuntimeError when kernels.emb_rowv not imported")
except RuntimeError as exc:
    msg = str(exc)
    assert "zipsr_adamw.kernels.emb_rowv" in msg
    assert "from zipsr_adamw import ZipSRAdamW" in msg
print("UNREG_ERR_OK")
"""
    p1 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", direct_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"Unregistered probe failed:\nstdout={p1.stdout}\nstderr={p1.stderr}"
    assert "UNREG_ERR_OK" in p1.stdout

    top_probe = r"""
import sys, torch, torch.nn as nn
sys.path[:0] = [sys.argv[1]]
from zipsr_adamw import ZipSRAdamW
emb = nn.Embedding(16, 128)
opt = ZipSRAdamW(
    [{"params": [emb.weight], "zipsr_emb": True, "emb_row_v_int8_m": True}],
    lr=1e-3,
    emb_state_mode="row_v_int8_m",
    use_triton=False,
    warn_untagged_params=False,
)
emb.weight.grad = torch.ones_like(emb.weight)
opt.step()
assert "v_row" in opt.state[emb.weight]
print("AUTO_REG_OK")
"""
    p2 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", top_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"Auto-reg probe failed:\nstdout={p2.stdout}\nstderr={p2.stderr}"
    assert "AUTO_REG_OK" in p2.stdout

def test_core_loc_strictly_reduced_and_zero_core_to_runtime_imports() -> None:
    core_non_kernels, core_total = _measure_core_loc()
    assert core_non_kernels < 8000, f"core_non_kernels_loc={core_non_kernels} >= 8000"
    # Wave 2 unified single canonical `kernels/` (absorbed `runtime/kernels/*` and `muon_int8.py`).
    assert core_total <= 16000, f"core_total_loc={core_total} > 16000"
    assert not (SRC_ROOT / "kernels" / "_epilogue_launch.py").exists(), "Removed _epilogue_launch.py must not exist"

    for path in sorted((SRC_ROOT / "core").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "runtime" in node.module.split("."):
                # core/runtime_meta.py is inside core/, not runtime/.
                raise AssertionError(f"core -> runtime import in {path}:{node.lineno}: {node.module}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("zipsr_adamw.runtime"):
                        raise AssertionError(f"core -> runtime import in {path}:{node.lineno}: {alias.name}")

def test_ema_aggregators_decoupled_and_engine_loc_budget() -> None:
    agg_path = SRC_ROOT / "runtime" / "ema" / "aggregators.py"
    eng_path = SRC_ROOT / "runtime" / "ema" / "engine.py"
    agg_src = agg_path.read_text(encoding="utf-8")
    assert "HostPolyakEMA" not in agg_src, "aggregators.py must have 0 HostPolyakEMA references"
    agg_tree = ast.parse(agg_src, filename=str(agg_path))
    for node in ast.walk(agg_tree):
        if isinstance(node, ast.Name) and node.id == "HostPolyakEMA":
            raise AssertionError("HostPolyakEMA Name AST node found in aggregators.py")
        if isinstance(node, ast.Attribute) and node.attr == "HostPolyakEMA":
            raise AssertionError("HostPolyakEMA Attribute AST node found in aggregators.py")
    eng_lines = len(eng_path.read_text(encoding="utf-8").splitlines())
    assert eng_lines <= 650, f"runtime/ema/engine.py must be <= 650 LOC, got {eng_lines}"

def test_epilogue_launcher_registration_contract_isolated() -> None:
    unreg_probe = r"""
import sys
sys.path[:0] = [sys.argv[1]]
from zipsr_adamw.core.runtime_hooks import get_fp8_epilogue_launcher, get_target_ema_launcher
for fn, hint in (
    (get_fp8_epilogue_launcher, "zipsr_adamw.kernels.epilogue_fp8"),
    (get_target_ema_launcher, "zipsr_adamw.kernels.epilogue_delta_ema"),
):
    try:
        fn()
        raise AssertionError(f"Expected RuntimeError for unregistered {fn.__name__}")
    except RuntimeError as exc:
        assert hint in str(exc), str(exc)
print("EPILOGUE_UNREG_OK")
"""
    p1 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", unreg_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"stdout={p1.stdout}\nstderr={p1.stderr}"
    assert "EPILOGUE_UNREG_OK" in p1.stdout

    reg_probe = r"""
import sys
sys.path[:0] = [sys.argv[1]]
import zipsr_adamw.runtime.epilogue_plugins
import zipsr_adamw.runtime.epilogue_plugins
from zipsr_adamw.core.runtime_hooks import get_fp8_epilogue_launcher, get_target_ema_launcher
assert callable(get_fp8_epilogue_launcher())
assert callable(get_target_ema_launcher())
print("EPILOGUE_REG_OK")
"""
    p2 = subprocess.run(
        [sys.executable, "-I", "-B", "-c", reg_probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"stdout={p2.stdout}\nstderr={p2.stderr}"
    assert "EPILOGUE_REG_OK" in p2.stdout

def test_perm_rej_no_smooth_cautious_no_dion_no_staging_and_pep440_version() -> None:
    """Enforce PERM-REJ-1..3, zero staging/ in src/, and legal PEP 440 version string."""
    assert not (SRC_ROOT / "staging").exists(), "staging/ must remain archived in extras/"
    assert not (SRC_ROOT / "dion.py").exists(), "dion.py is permanently rejected (PERM-REJ)"
    for py_path in sorted(p for p in SRC_ROOT.rglob("*.py") if "__pycache__" not in p.parts):
        txt = py_path.read_text(encoding="utf-8")
        assert not re.search(r"smooth_cautious|Smooth-Cautious|SF-U3", txt, re.I), (
            f"Forbidden SF-U3 reference in {py_path.relative_to(REPO_ROOT)}"
        )
    pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    init_txt = (SRC_ROOT / "__init__.py").read_text(encoding="utf-8")
    m_pyproj = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
    m_init = re.search(r'^__version__\s*=\s*"([^"]+)"', init_txt, re.M)
    assert m_pyproj is not None and m_init is not None
    assert m_pyproj.group(1) == m_init.group(1), f"Version mismatch: {m_pyproj.group(1)} vs {m_init.group(1)}"
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?(?:(?:a|b|rc)\d+)?", m_pyproj.group(1)), f"Illegal PEP 440 version: {m_pyproj.group(1)}"
    assert 'where = ["src"]' in pyproj and 'include = ["zipsr_adamw*"]' in pyproj

def test_line_budgets_and_zero_duplicate_dtensor_defs() -> None:
    optim_lines = len((SRC_ROOT / "optim.py").read_text(encoding="utf-8").splitlines())
    triton_lines = len((SRC_ROOT / "kernels" / "triton_v3.py").read_text(encoding="utf-8").splitlines())
    assert optim_lines <= 800, f"optim.py must be <= 800 lines, got {optim_lines}"
    assert triton_lines <= 800, f"kernels/triton_v3.py must be <= 800 lines, got {triton_lines}"
    gt800 = [
        p.relative_to(SRC_ROOT).as_posix()
        for p in sorted(SRC_ROOT.rglob("*.py"))
        if "__pycache__" not in p.parts and len(p.read_text(encoding="utf-8").splitlines()) > 800
    ]
    assert not gt800, f"Source files > 800 raw lines found: {gt800}"

    dup_hits: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"def (_unwrap_local|_is_dtensor|_unwrap_plain_tensor)\b", line):
                dup_hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
    assert not dup_hits, f"Duplicate DTensor helper defs found: {dup_hits}"

_PINS_SCRIPT_PATH = REPO_ROOT / "scripts" / "check_github_actions_pins.py"

FUZZ_PATH = REPO_ROOT / "fuzz" / "fuzz_schema.py"

def _load_pins_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_accepts_40_hex_local_docker_and_block_scalar_run_forms() -> None:
    mod = _load_pins_mod(_PINS_SCRIPT_PATH, "check_github_actions_pins")
    good_yaml = """
jobs:
  test:
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - uses: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
      - uses: ./local-action
      - uses: docker://alpine@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
      - name: Ignore uses inside run block scalar with comment
        run: | # inline comment on block header
          uses: some/example@v1
      - name: Ignore uses inside run block scalar with indent indicator
        run: |2
          uses: another/example@v2
"""
    assert mod.scan_workflow_text(good_yaml, source="good.yml") == []

def test_rejects_mutable_tags_and_rt022_10_yaml_bypasses() -> None:
    mod = _load_pins_mod(_PINS_SCRIPT_PATH, "check_github_actions_pins")
    bad_yaml = """
jobs:
  test:
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@main
      - uses: actions/cache@55cc8345863c
      - uses: actions/labeler@BF12E9B00B37C5C0CA2B87B79B2DAF7891DBDA13
      - uses: docker://alpine:3.20
      - uses: actions/attest
      - uses:
          actions/checkout@v4
      - uses: >-
          actions/setup-python@main
      - { uses: pypa/gh-action-pypi-publish@unstable }
      - uses: docker://alpine:latest @sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
"""
    errors = mod.scan_workflow_text(bad_yaml, source="bad.yml")
    assert len(errors) == 10, errors

def test_all_repo_workflows_strictly_sha_pinned() -> None:
    mod = _load_pins_mod(_PINS_SCRIPT_PATH, "check_github_actions_pins")
    wf_dir = REPO_ROOT / ".github" / "workflows"
    wf_files = sorted(wf_dir.glob("*.yml"))
    assert len(wf_files) >= 9, f"Expected >= 9 workflows, got {[p.name for p in wf_files]}"
    assert mod.main([str(p) for p in wf_files]) == 0

def test_all_src_modules_carry_apache2_header() -> None:
    """Mirror `security.yml` `license-audit` Apache-2.0 header check (RT022-01)."""
    missing = []
    for p in sorted((REPO_ROOT / "src" / "zipsr_adamw").rglob("*.py")):
        head = p.read_text(encoding="utf-8")[:600]
        if "Apache License, Version 2.0" not in head:
            missing.append(str(p.relative_to(REPO_ROOT)))
    assert missing == [], f"Missing Apache-2.0 header: {missing}"

def test_fuzz_schema_handles_deeply_nested_json_without_recursion_error() -> None:
    """Verify RT022-05 recursion-bomb hardening on 560-level nested JSON."""
    mod = _load_pins_mod(FUZZ_PATH, "fuzz_schema")
    payload = b'{"a":' + (b"[" * 560) + b"0" + (b"]" * 560) + b"}"
    mod.TestOneInput(payload)
    payload_dict = (b'{"a":' * 560) + b"0" + (b"}" * 560)
    mod.TestOneInput(payload_dict)

_NIGHTLY_SCRIPT_PATH = REPO_ROOT / "scripts" / "compare_nightly_bench.py"

def _load_nightly_mod():
    spec = importlib.util.spec_from_file_location("compare_nightly_bench", _NIGHTLY_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _sample(**overrides):
    base = {
        "schema_version": 1, "backend": "cuda", "git_sha": "abcdef123456", "zipsr_median_ms": 2.0,
        "fused_adamw_median_ms": 4.0, "speedup_x": 2.0, "max_register_spills": 0, "nonfinite_params": 0,
    }
    base.update(overrides)
    return base

def test_seeds_baseline_when_absent(tmp_path: Path) -> None:
    mod = _load_nightly_mod()
    cur_p = tmp_path / "cur.json"
    out_p = tmp_path / "alert.json"
    cur_p.write_text(json.dumps(_sample()), encoding="utf-8")
    rc = mod.main(
        [
            "--current",
            str(cur_p),
            "--baseline",
            str(tmp_path / "missing.json"),
            "--out-summary",
            str(out_p),
        ]
    )
    assert rc == 0
    summary = json.loads(out_p.read_text(encoding="utf-8"))
    assert summary["baseline_seeded"] is True and summary["regressed"] is False

def test_flags_latency_spills_nonfinite_and_speedup_floor() -> None:
    mod = _load_nightly_mod()
    base = _sample(zipsr_median_ms=2.0)

    assert mod.compare_nightly_metrics(_sample(zipsr_median_ms=2.08), base)["regressed"] is False
    lat_bad = mod.compare_nightly_metrics(_sample(zipsr_median_ms=2.12), base)
    assert lat_bad["regressed"] is True and any("latency_regression" in r for r in lat_bad["reasons"])

    sp_bad = mod.compare_nightly_metrics(_sample(max_register_spills=2), base)
    assert sp_bad["regressed"] is True and "register_spills:2" in sp_bad["reasons"]

    nf_bad = mod.compare_nightly_metrics(_sample(nonfinite_params=1), base)
    assert nf_bad["regressed"] is True and "nonfinite_params:1" in nf_bad["reasons"]

    spd_bad = mod.compare_nightly_metrics(_sample(speedup_x=1.20), base)
    assert spd_bad["regressed"] is True and any("speedup_below_floor" in r for r in spd_bad["reasons"])

def test_fails_closed_on_nan_inf_negative_sentinels_and_malformed_json(tmp_path: Path) -> None:
    """Regression test for RT022-06: strict RFC-8259 output + zero fail-open bypasses."""
    mod = _load_nightly_mod()
    base = _sample(zipsr_median_ms=2.0)

    for bad_cur in (
        _sample(zipsr_median_ms=float("nan")),
        _sample(zipsr_median_ms=float("inf")),
        _sample(zipsr_median_ms=float("-inf")),
        _sample(speedup_x=float("nan")),
        _sample(speedup_x=float("inf")),
        _sample(max_register_spills=-1),
        _sample(nonfinite_params=-1),
        {"backend": "cuda"},
        ["not", "a", "dict"],
    ):
        res = mod.compare_nightly_metrics(bad_cur, base)
        assert res["regressed"] is True, f"Failed open on {bad_cur!r}: {res}"
        raw = json.dumps(res, allow_nan=False)
        assert "NaN" not in raw and "Infinity" not in raw

    cur_p = tmp_path / "nan.json"
    out_p = tmp_path / "alert_nan.json"
    cur_p.write_text(
        '{"zipsr_median_ms": NaN, "speedup_x": Infinity, "max_register_spills": -1, "nonfinite_params": -1}',
        encoding="utf-8",
    )
    rc = mod.main(
        [
            "--current",
            str(cur_p),
            "--baseline",
            str(tmp_path / "missing.json"),
            "--out-summary",
            str(out_p),
        ]
    )
    assert rc == 1
    parsed = json.loads(
        out_p.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    assert parsed["regressed"] is True
