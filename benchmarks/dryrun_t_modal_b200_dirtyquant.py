# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Local USD 0.00 dry-run gate driver (DR-1..DR-6, REG-1..REG-6) for T-MODAL DirtyQuant-RL.

Usage:
  python3 benchmarks/dryrun_t_modal_b200_dirtyquant.py --mode cpu --contract <CONTRACT.json>
  python3 benchmarks/dryrun_t_modal_b200_dirtyquant.py --mode rocm --contract <CONTRACT.json>
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "zipsr_adamw"
BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "bench_modal_sglang_dirty_requant.py"
TEST_DIRTY = REPO_ROOT / "tests" / "cpu" / "test_dirty_block_requant.py"
TEST_OFFLINE = REPO_ROOT / "tests" / "cpu" / "test_triton_offline_compile.py"

FORBIDDEN_PATH_GLOBS = (
    "*holdout*",
    "*blind*",
    "*vault*",
    "*sealed_local_holdout*",
)
CORE_TOP_LEVEL_FILES = frozenset({"grouping.py", "optim.py", "quant.py"})
COMPOSITE_USD_PER_SEC = 0.00220444
BUDGET_CAP_USD = 2.0
LOCKED_DECORATOR_KWARGS = {
    "gpu": "B200",
    "cpu": 4.0,
    "memory": 32768,
    "timeout": 720,
    "retries": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}


def _install_p01_audithook(extra_globs: tuple[str, ...] = ()) -> None:
    patterns = FORBIDDEN_PATH_GLOBS + tuple(g.lower() for g in extra_globs)

    def _hook(event: str, args: tuple[Any, ...]) -> None:
        if event not in ("open", "os.scandir", "os.listdir"):
            return
        if not args:
            return
        target = args[0]
        if not isinstance(target, (str, bytes, Path)):
            return
        raw = target.decode("utf-8", errors="ignore") if isinstance(target, bytes) else str(target)
        low = raw.lower()
        for pat in patterns:
            if fnmatch.fnmatch(low, pat):
                raise PermissionError(f"P-01 audithook blocked {event} on forbidden path")

    sys.addaudithook(_hook)


def _measure_core_loc() -> tuple[int, int, int]:
    core_non_kernels = 0
    core_total = 0
    optim_loc = 0
    for path in sorted(p for p in SRC_DIR.rglob("*.py") if "__pycache__" not in p.parts):
        rel = path.relative_to(SRC_DIR).as_posix()
        if rel == "__init__.py":
            continue
        if rel.startswith(("core/", "kernels/")) or rel in CORE_TOP_LEVEL_FILES:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            core_total += n_lines
            if not rel.startswith("kernels/"):
                core_non_kernels += n_lines
            if rel == "optim.py":
                optim_loc = n_lines
    return core_non_kernels, core_total, optim_loc


def _chain_has_entrypoint_empty(node: ast.AST) -> bool:
    cur: ast.AST | None = node
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        if cur.func.attr == "entrypoint":
            if len(cur.args) == 1 and isinstance(cur.args[0], ast.List) and not cur.args[0].elts:
                return True
        cur = cur.func.value
    return False


def _find_from_registry_parents(tree: ast.AST) -> list[tuple[ast.Call, bool]]:
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent
    results: list[tuple[ast.Call, bool]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "from_registry"
        ):
            top: ast.AST = node
            while top in parent_map:
                par = parent_map[top]
                if isinstance(par, ast.Attribute) and par.value is top:
                    top = par
                    if top in parent_map and isinstance(parent_map[top], ast.Call):
                        top = parent_map[top]
                        continue
                break
            results.append((node, _chain_has_entrypoint_empty(top)))
    return results


def _check_dr1_static_modal_ast() -> dict[str, Any]:
    text = BENCH_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(text)
    assert "add_local_python_source" not in text, "Forbidden add_local_python_source detected"
    assert "add_local_dir" in text, "Missing add_local_dir mount"
    assert "PYTHONPATH" in text, "Missing PYTHONPATH env"
    assert "sgl-kernel" not in text, "Forbidden sgl-kernel reference detected"
    assert "20261226" not in text, "Forbidden hardcoded date seed detected"
    assert "B200+" not in text, "Forbidden B200+ GPU selector detected"
    assert "v1.0.1" not in text, "Forbidden v1.0.1 image reference detected"
    assert 720 * COMPOSITE_USD_PER_SEC <= BUDGET_CAP_USD

    reg_checks = _find_from_registry_parents(tree)
    assert len(reg_checks) == 3, f"Expected 3 static from_registry images, got {len(reg_checks)}"
    for _, has_ep in reg_checks:
        assert has_ep, "Every modal.Image.from_registry chain must call .entrypoint([])"

    expected_fns = {
        "run_b200_ab_cuda128_devel",
        "run_b200_ab_sglang_cu130",
        "run_b200_ab_sglang_cu129",
    }
    found_fns: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in expected_fns:
            found_fns.add(node.name)
            dec = next(
                (
                    d
                    for d in node.decorator_list
                    if isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Attribute)
                    and d.func.attr == "function"
                ),
                None,
            )
            assert dec is not None, f"{node.name} missing @app.function decorator"
            kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg is not None}
            for k, expected in LOCKED_DECORATOR_KWARGS.items():
                assert k in kw_map, f"{node.name} missing kwarg {k}"
                val = ast.literal_eval(kw_map[k])
                assert val == expected, f"{node.name} {k}={val!r} != {expected!r}"
    assert found_fns == expected_fns, f"Missing Modal functions: {expected_fns - found_fns}"

    no_flag = subprocess.run(
        [sys.executable, str(BENCH_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_flag.returncode != 0, "Plain python CLI invocation without flags must fail closed"
    return {"images_checked": len(reg_checks), "functions_checked": sorted(found_fns)}


def _check_reg1_to_reg6(mode: str) -> dict[str, Any]:
    from zipsr_adamw.sync import dirty_requant_triton as drt

    # REG-1: canonical sync path only.
    assert not (SRC_DIR / "kernels" / "dirty_requant_triton.py").exists()
    assert (SRC_DIR / "sync" / "dirty_requant_triton.py").is_file()

    # REG-2: _quant_e2m1_codes uses IEEE bitcast signbit and forbids x < 0.0.
    drt_text = (SRC_DIR / "sync" / "dirty_requant_triton.py").read_text(encoding="utf-8")
    drt_tree = ast.parse(drt_text)
    qfns = [
        n
        for n in ast.walk(drt_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_quant_e2m1_codes"
    ]
    assert len(qfns) == 1
    assert any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "to"
        and any(
            kw.arg == "bitcast" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in n.keywords
        )
        for n in ast.walk(qfns[0])
    )
    assert not any(
        isinstance(n, ast.Compare)
        and len(n.ops) == 1
        and isinstance(n.ops[0], ast.Lt)
        and len(n.comparators) == 1
        and isinstance(n.comparators[0], ast.Constant)
        and isinstance(n.comparators[0].value, float)
        and n.comparators[0].value == 0.0
        for n in ast.walk(qfns[0])
    )

    # REG-3: default blocks_per_cta occupancy guards.
    sig_mx = inspect.signature(drt.launch_dirty_requant_mxfp8_triton)
    sig_f4 = inspect.signature(drt.launch_dirty_requant_nvfp4_triton)
    assert sig_mx.parameters["blocks_per_cta"].default == 8
    assert sig_f4.parameters["blocks_per_cta"].default == 16

    # REG-4: resolve_fp8_requant_cap fail-closed on CPU / gfx1101.
    if mode == "rocm":
        assert drt.resolve_fp8_requant_cap("cuda", torch.float8_e4m3fn, "mxfp8")[0] is False
        assert drt.resolve_fp8_requant_cap("cuda", None, "nvfp4")[0] is False
    else:
        assert drt.resolve_fp8_requant_cap("cpu", torch.float8_e4m3fn, "mxfp8")[0] is False
        assert drt.resolve_fp8_requant_cap("cpu", None, "nvfp4")[0] is False

    # REG-5: capacity guard helper present.
    assert callable(getattr(drt, "_check_scale_buf_capacity", None))

    # REG-6: T1..T12 and offline compile cc=100 + (*i32, *i64) coverage.
    t_dirty_tree = ast.parse(TEST_DIRTY.read_text(encoding="utf-8"))
    n_tests = sum(
        1
        for n in ast.walk(t_dirty_tree)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    )
    assert n_tests >= 12, f"Expected >= 12 tests in test_dirty_block_requant.py, got {n_tests}"
    t_off_text = TEST_OFFLINE.read_text(encoding="utf-8")
    assert "def test_offline_compile_dirty_requant_kernels" in t_off_text
    assert "(89, 90, 100, 120)" in t_off_text
    assert '"*i32"' in t_off_text and '"*i64"' in t_off_text
    return {"reg_1_to_6": "PASS", "test_dirty_count": n_tests, "mode_cap_fail_closed": True}


def _check_dr2_smoke(mode: str, contract: Path) -> dict[str, Any]:
    flag = "--local-rocm-smoke" if mode == "rocm" else "--local-cpu-smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            flag,
            "--contract",
            str(contract),
            "--m",
            "128",
            "--k",
            "256",
            "--steps",
            "3",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "dirty_requant_b200_modal_v2"
    assert payload["is_dry_run"] is True
    assert payload["zero_ulp_ok"] is True
    assert payload["oob_zero_ok"] is True
    assert payload["data_ptr_invariant"] is True
    assert payload["no_pip_install_sgl_kernel"] is True
    rows = payload["paper2_table_adapter"]["pending_b200_dirtyquant"]["rows"]
    assert [r["format"] for r in rows] == [
        "NVFP4 16-elem local patch",
        "MXFP8 32-elem local patch",
    ]
    assert payload["paper2_table_adapter"]["pending_h100_scale"] is None
    assert "nvfp4_breakdown_ms" in payload["primary_4096x4096"]
    return payload


def _check_dr3_hysteresis_spike(mode: str) -> dict[str, Any]:
    from zipsr_adamw.sync.dirty_requant import (
        dirty_requant_nvfp4_inplace_,
        init_nvfp4_hysteresis_state,
        quantize_nvfp4_full_ref,
        swizzle_128x4_5d_tensor,
    )

    device = torch.device("cuda" if mode == "rocm" and torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device="cpu").manual_seed(4242)
    w = (torch.randn((128, 128), generator=gen, dtype=torch.float32) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    hyst = init_nvfp4_hysteresis_state(w, headroom_factor=1.08, shrink_ratio=0.75)
    q, s = quantize_nvfp4_full_ref(w, hyst.weight_scale_2)
    s_swz = swizzle_128x4_5d_tensor(s)
    ws2 = torch.tensor([hyst.weight_scale_2], dtype=torch.float32, device=device)
    alpha = torch.tensor([0.25 * hyst.weight_scale_2], dtype=torch.float32, device=device)
    ptrs0 = (q.data_ptr(), s_swz.data_ptr(), ws2.data_ptr(), alpha.data_ptr())

    w.view(-1)[5] = torch.tensor(float(0.5 * hyst.amax_ref), dtype=torch.bfloat16, device=device)
    tel_in = dirty_requant_nvfp4_inplace_(
        w,
        torch.tensor([5], dtype=torch.int64, device=device),
        q,
        s_swz,
        hyst,
        layout_kind="flashinfer_128x4_5d",
        target_weight_scale_2=ws2,
        target_alpha=alpha,
        input_scale_2=0.25,
        use_triton=False,
    )
    assert not tel_in.triggered_full_rescale
    w.view(-1)[17] = torch.tensor(float(1.35 * hyst.amax_cap), dtype=torch.bfloat16, device=device)
    tel_sp = dirty_requant_nvfp4_inplace_(
        w,
        torch.tensor([17], dtype=torch.int64, device=device),
        q,
        s_swz,
        hyst,
        layout_kind="flashinfer_128x4_5d",
        target_weight_scale_2=ws2,
        target_alpha=alpha,
        input_scale_2=0.25,
        use_triton=False,
    )
    assert tel_sp.triggered_full_rescale
    assert (q.data_ptr(), s_swz.data_ptr(), ws2.data_ptr(), alpha.data_ptr()) == ptrs0
    q_ref, s_ref = quantize_nvfp4_full_ref(w, hyst.weight_scale_2)
    assert torch.equal(q, q_ref)
    assert torch.equal(s_swz, swizzle_128x4_5d_tensor(s_ref))
    assert abs(float(ws2.item()) - hyst.weight_scale_2) < 1e-7
    assert abs(float(alpha.item()) - 0.25 * hyst.weight_scale_2) < 1e-7
    return {"fallback_triggered": True, "ptr_invariant": True, "zero_ulp_ok": True}


def _check_dr4_paper2_roundtrip(fill_script: Path, smoke_payload: dict[str, Any]) -> dict[str, Any]:
    if not fill_script.is_file():
        raise FileNotFoundError(f"fill_tables_from_json.py not found: {fill_script}")
    spec = importlib.util.spec_from_file_location("paper2_fill_mod", fill_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        dry_dir = td_path / "dry"
        fill_dir = td_path / "filled"
        subprocess.run(
            [sys.executable, str(fill_script), "--dry-run", "--out-dir", str(dry_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        dry_b200 = (dry_dir / "tab_pending_b200_dirtyquant.tex").read_text(encoding="utf-8")
        dry_h100 = (dry_dir / "tab_pending_h100_scale.tex").read_text(encoding="utf-8")
        assert r"\TBD{" in dry_b200 and r"\TBD{" in dry_h100

        merged = mod.synthetic_dry_run_payload()
        merged["pending_b200_dirtyquant"] = smoke_payload["paper2_table_adapter"][
            "pending_b200_dirtyquant"
        ]
        merged["pending_h100_scale"] = None
        merged_path = td_path / "merged.json"
        merged_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                str(fill_script),
                "--input",
                str(merged_path),
                "--out-dir",
                str(fill_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        filled_b200 = (fill_dir / "tab_pending_b200_dirtyquant.tex").read_text(encoding="utf-8")
        filled_h100 = (fill_dir / "tab_pending_h100_scale.tex").read_text(encoding="utf-8")
        assert r"\TBD{" not in filled_b200
        assert "NVFP4 16-elem local patch" in filled_b200
        assert "MXFP8 32-elem local patch" in filled_b200
        assert r"\TBD{" in filled_h100
    return {"dry_run_tbd_intact": True, "filled_b200_tbd_count": 0, "h100_tbd_intact": True}


def _check_dr5_core_loc(base_ref: str) -> dict[str, Any]:
    non_k, total, optim_loc = _measure_core_loc()
    diff = subprocess.run(
        [
            "git",
            "--no-optional-locks",
            "-C",
            str(REPO_ROOT),
            "diff",
            "--name-only",
            base_ref,
            "--",
            "src/zipsr_adamw/",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    changed_src = [ln for ln in diff.stdout.splitlines() if ln.strip()]
    assert not changed_src, f"src/zipsr_adamw/ must stay untouched, changed: {changed_src}"
    assert total <= 16000 and non_k <= 8000 and optim_loc == 794
    return {
        "base_ref": base_ref,
        "core_non_kernels_loc": non_k,
        "core_total_loc": total,
        "optim_py_loc": optim_loc,
        "core_total_loc_delta": 0,
        "src_changed_files": changed_src,
    }


def _check_dr6_audithook_selftest() -> dict[str, Any]:
    blocked = False
    try:
        open("/nonexistent_p01_probe/holdout_check.json", encoding="utf-8")
    except PermissionError:
        blocked = True
    assert blocked, "P-01 audithook failed to block synthetic holdout probe"
    return {"p01_audithook_blocked_synthetic_probe": True}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Local USD 0.00 dry-run gate for T-MODAL DirtyQuant-RL."
    )
    ap.add_argument("--mode", choices=("cpu", "rocm"), required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--fill-script", type=Path, default=None)
    ap.add_argument("--base-ref", type=str, default="d14be358a827")
    ap.add_argument("--extra-forbidden-glob", action="append", default=[])
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    _install_p01_audithook(tuple(args.extra_forbidden_glob))

    dr6 = _check_dr6_audithook_selftest()
    dr1 = _check_dr1_static_modal_ast()
    regs = _check_reg1_to_reg6(args.mode)
    smoke = _check_dr2_smoke(args.mode, args.contract)
    dr3 = _check_dr3_hysteresis_spike(args.mode)
    dr5 = _check_dr5_core_loc(args.base_ref)
    dr4: dict[str, Any]
    if args.fill_script is not None:
        dr4 = _check_dr4_paper2_roundtrip(args.fill_script, smoke)
    else:
        dr4 = {"skipped": True, "reason": "no --fill-script supplied"}

    report = {
        "schema": "t_modal_local_dryrun_v2",
        "mode": args.mode,
        "status": "PASS",
        "budget_usd": 0.0,
        "DR-1": dr1,
        "DR-2": {
            "schema": smoke["schema"],
            "device": smoke["device"],
            "zero_ulp_ok": smoke["zero_ulp_ok"],
            "oob_zero_ok": smoke["oob_zero_ok"],
            "data_ptr_invariant": smoke["data_ptr_invariant"],
            "nvfp4_breakdown_ms": smoke["nvfp4_breakdown_ms"],
        },
        "DR-3": dr3,
        "DR-4": dr4,
        "DR-5": dr5,
        "DR-6": dr6,
        "REG-1..6": regs,
    }
    text = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
