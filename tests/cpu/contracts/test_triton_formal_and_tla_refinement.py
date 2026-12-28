# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract tests for Wave 1B Triton Z3/IR/routing verifier and read-only tla-trace-cpp runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TRITON_FORMAL_SCRIPT = REPO_ROOT / "scripts" / "verify_triton_formal.py"
TLA_TRACE_SCRIPT = REPO_ROOT / "scripts" / "verify_tla_trace_refinement.py"


def _solver_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    z3_cand = Path.home() / ".local" / "venvs" / "np-oracles-2026-11-30" / "bin" / "z3"
    if not env.get("Z3_BIN") and z3_cand.is_file():
        env["Z3_BIN"] = str(z3_cand)
        env.setdefault(
            "LD_LIBRARY_PATH",
            "/nix/store/0vqb1mcas5j8dv6bhbrshinlgsg6bvgi-gcc-15.3.0-lib/lib",
        )
    return env


def test_verify_triton_formal_all_pass_and_four_planted_faults() -> None:
    env = _solver_env()
    pos = subprocess.run(
        [sys.executable, str(TRITON_FORMAL_SCRIPT), "--all"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert pos.returncode == 0, pos.stdout + "\n" + pos.stderr
    data = json.loads(pos.stdout)
    assert data["verdict"] == "PASS"
    assert data["checks_total"] == 12
    assert data["checks_passed"] == 12

    for fault in (
        "int32_offset_overflow",
        "ptx_approx_ftz",
        "fsdp2_rank_counter",
        "router_quantized_bypass",
    ):
        neg = subprocess.run(
            [sys.executable, str(TRITON_FORMAL_SCRIPT), "--all", "--plant-fault", fault],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert neg.returncode == 10, f"{fault} expected rc=10 got {neg.returncode}: {neg.stdout}"
        nd = json.loads(neg.stdout)
        assert nd["verdict"] == "FAIL"
        assert nd["planted_fault_caught"] is True

    inc = subprocess.run(
        [sys.executable, str(TRITON_FORMAL_SCRIPT), "--all", "--require-asm"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert inc.returncode == 20, inc.stdout


def test_verify_tla_trace_refinement_readonly_bridge() -> None:
    tla_dir = Path(os.environ.get("TLA_TRACE_CPP_DIR", str(REPO_ROOT.parent / "tla-trace-cpp")))
    if not (tla_dir / "skills" / "tla-trace-cpp" / "scripts" / "verify_trace.py").is_file():
        pytest.skip("Sibling tla-trace-cpp repo absent")
    proc = subprocess.run(
        [sys.executable, str(TLA_TRACE_SCRIPT)],
        capture_output=True,
        text=True,
        env=_solver_env(),
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    data = json.loads(proc.stdout)
    assert data["verdict"] == "PASS"
    assert data["tla_trace_cpp_clean_before"] is True
    assert data["tla_trace_cpp_clean_after"] is True
    assert len(data["checks"]) == 2
    for ch in data["checks"]:
        assert ch["positive_ok"] is True
        assert ch["planted_fault_ok"] is True
        assert ch["repo_clean_after"] is True
