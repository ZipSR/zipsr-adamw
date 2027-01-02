# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Contract tests for Wave 1B Triton Z3/IR/routing verifier and read-only tla-trace-cpp runner."""

from __future__ import annotations

import ast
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
    prev = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{prev}" if prev else str(REPO_ROOT / "src")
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
    assert data["checks_total"] == 14
    assert data["checks_passed"] == 14

    for fault in (
        "int32_offset_overflow",
        "ptx_approx_ftz",
        "fsdp2_rank_counter",
        "router_quantized_bypass",
        "ttir_assert",
        "debug_true",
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
    assert len(data["checks"]) == 3
    for ch in data["checks"]:
        assert ch["positive_ok"] is True
        assert ch["planted_fault_ok"] is True
        assert ch["repo_clean_after"] is True


def test_verify_triton_formal_amd_e32_e64_detection(tmp_path: Path) -> None:
    env = _solver_env()
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "k_clean.amdgcn").write_text("v_fma_f32 v0, v1, v2, v3\n", encoding="utf-8")
    ok_res = subprocess.run(
        [sys.executable, str(TRITON_FORMAL_SCRIPT), "--all", "--asm-dir", str(clean_dir), "--require-asm"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert ok_res.returncode == 0, ok_res.stdout + "\n" + ok_res.stderr
    assert json.loads(ok_res.stdout)["verdict"] == "PASS"

    bad_dir = tmp_path / "bad_e32_e64"
    bad_dir.mkdir()
    bad_lines = (
        "v_rsq_f32_e32 v1, v0\n"
        "v_rcp_f32_e32 v2, v0\n"
        "v_rsq_f32_e64 v3, v0\n"
        "v_rcp_f32_e64 v4, v0\n"
    )
    (bad_dir / "k_bad.amdgcn").write_text(bad_lines, encoding="utf-8")
    res = subprocess.run(
        [sys.executable, str(TRITON_FORMAL_SCRIPT), "--all", "--asm-dir", str(bad_dir), "--require-asm"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert res.returncode == 10, f"expected rc=10 got {res.returncode}: {res.stdout}"
    data = json.loads(res.stdout)
    assert data["verdict"] == "FAIL"
    ptx_chk = next(c for c in data["results"] if c["check"] == "audit_ptx_and_numerics")
    for tag in ("v_rsq_f32_e32", "v_rcp_f32_e32", "v_rsq_f32_e64", "v_rcp_f32_e64"):
        assert any(tag in v for v in ptx_chk["violations"]), f"Missing {tag} in {ptx_chk['violations']}"


def _is_triton_jit_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id in ("_triton_jit", "jit")
    return isinstance(target, ast.Attribute) and target.attr == "jit"


def _scan_jit_fn_chains(rel: str, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[str], list[str]]:
    bools: list[str] = []
    cmps: list[str] = []
    for sub in ast.walk(fn):
        if isinstance(sub, ast.BoolOp) and len(sub.values) >= 3:
            bools.append(f"{rel}:{sub.lineno} ({len(sub.values)} operands)")
        if isinstance(sub, ast.Compare) and len(sub.ops) >= 2:
            cmps.append(f"{rel}:{sub.lineno} ({len(sub.ops)} ops)")
    return bools, cmps


def test_triton_jit_no_chained_boolop_or_compare() -> None:
    """Block Triton 3.2/3.3/3.4 compiler errors from chained BoolOp (>=3) or Compare (>=2)."""
    jit_count = 0
    bad_bools: list[str] = []
    bad_cmps: list[str] = []
    for path in sorted((REPO_ROOT / "src" / "zipsr_adamw").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _is_triton_jit_decorator(d) for d in node.decorator_list
            ):
                jit_count += 1
                b_hits, c_hits = _scan_jit_fn_chains(rel, node)
                bad_bools.extend(b_hits)
                bad_cmps.extend(c_hits)
    assert jit_count > 0
    assert not bad_bools, "Chained BoolOp in @triton.jit: " + ", ".join(bad_bools)
    assert not bad_cmps, "Chained Compare in @triton.jit: " + ", ".join(bad_cmps)


def _has_module_tl_binding(tree: ast.Module) -> bool:
    for node in tree.body:
        stmts = (
            [*node.body, *(h for hd in node.handlers for h in hd.body)]
            if isinstance(node, ast.Try)
            else (node.body if isinstance(node, (ast.If, ast.With)) else [node])
        )
        for st in stmts:
            if isinstance(st, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name) == "tl" for a in st.names):
                return True
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "tl" for t in st.targets):
                return True
    return False


def _has_local_tl_annotated_jit(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            _is_triton_jit_decorator(d) for d in node.decorator_list
        ):
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if arg.annotation is not None and "tl" in ast.unparse(arg.annotation):
                    return True
    return False


def test_triton_jit_no_future_annotations_with_local_tl() -> None:
    """Block Triton 3.3 NameError('tl is not defined') from postponed annotations + local tl."""
    bad: list[str] = []
    for root in ("src", "scripts", "tests/gpu"):
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            has_future = any(
                isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
                for n in tree.body
            )
            if has_future and not _has_module_tl_binding(tree) and _has_local_tl_annotated_jit(tree):
                bad.append(rel)
    assert not bad, "from __future__ import annotations with non-global tl in @triton.jit: " + ", ".join(bad)
