# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock CPU tests for one-shot XPU probe latch, doctor codes, PVC profiles, and formal TTIR guards."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import types
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.cli import doctor
from zipsr_adamw.core import primitives
from zipsr_adamw.kernels import backend, backend_profile

SEED_BASE = 4201
_REPO_ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def _env_override(**updates: str | None) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _FakeTargetDriver:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls = 0

    def get_current_target(self) -> Any:
        self.calls += 1
        raise self._exc


class _FakeDriverMod(types.ModuleType):
    def __init__(self, active: _FakeTargetDriver) -> None:
        super().__init__("triton.runtime.driver")
        self.active = active


class _FakeXPUOptions:
    grf_mode: str = "128"


def _load_formal_module() -> Any:
    script = _REPO_ROOT / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("_vtf_w2b2", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_xpu_probe_latch_one_shot_no_paths_and_strict_failfast() -> None:
    fake_drv = _FakeTargetDriver(RuntimeError("dlopen failed at /secret/host/path/libze.so"))
    fake_mod = _FakeDriverMod(fake_drv)
    prev_triton = sys.modules.get("triton")
    prev_rt = sys.modules.get("triton.runtime")
    prev_mod = sys.modules.get("triton.runtime.driver")
    triton_pkg: Any = prev_triton if prev_triton is not None else types.ModuleType("triton")
    triton_rt: Any = prev_rt if prev_rt is not None else types.ModuleType("triton.runtime")
    prev_pkg_rt = getattr(triton_pkg, "runtime", None)
    prev_attr = getattr(triton_rt, "driver", None)
    prev_warned = backend._WARNED_XPU_EAGER_FALLBACK
    primitives.reset_xpu_triton_probe_cache()
    backend._WARNED_XPU_EAGER_FALLBACK = False
    sys.modules["triton"] = triton_pkg
    sys.modules["triton.runtime"] = triton_rt
    sys.modules["triton.runtime.driver"] = fake_mod
    triton_pkg.runtime = triton_rt
    triton_rt.driver = fake_mod
    try:
        assert primitives._triton_xpu_probe_ok() is False
        assert primitives._triton_xpu_probe_ok() is False
        assert primitives._triton_xpu_probe_ok() is False
        assert fake_drv.calls == 1
        err = primitives.get_xpu_triton_probe_error()
        assert err is not None and "RuntimeError" in err
        assert "/secret/host/path" not in err

        info_stub = {"missing": ["Python.h"], "ready": False}
        with warnings.catch_warnings(record=True) as recs:
            warnings.simplefilter("always")
            backend.handle_xpu_triton_fallback(RuntimeError("fail"), probe_fn=lambda: info_stub)
            backend.handle_xpu_triton_fallback(RuntimeError("fail2"), probe_fn=lambda: info_stub)
        rt_warns = [r for r in recs if issubclass(r.category, RuntimeWarning)]
        assert len(rt_warns) == 1
        msg = str(rt_warns[0].message)
        assert "ERR_XPU_TRITON_EAGER_FALLBACK" in msg and "197.9" in msg and "/secret/host/path" not in msg

        with _env_override(ZIPSR_TRITON_FAIL_FAST="1", ZIPSR_XPU_TRITON_STRICT=None):
            with pytest.raises(RuntimeError, match="ERR_XPU_TRITON_EAGER_FALLBACK"):
                backend.handle_xpu_triton_fallback(RuntimeError("boom"), probe_fn=lambda: info_stub)
        with _env_override(ZIPSR_TRITON_FAIL_FAST=None, ZIPSR_XPU_TRITON_STRICT="1"):
            with pytest.raises(RuntimeError, match="ERR_XPU_TRITON_EAGER_FALLBACK"):
                backend.handle_xpu_triton_fallback(RuntimeError("boom"), probe_fn=lambda: info_stub)
        with _env_override(ZIPSR_TRITON_FAIL_FAST=None, ZIPSR_XPU_TRITON_STRICT=None):
            with pytest.raises(RuntimeError, match="ERR_XPU_TRITON_EAGER_FALLBACK"):
                backend.handle_xpu_triton_fallback(RuntimeError("boom"), require_triton=True, probe_fn=lambda: info_stub)
    finally:
        primitives.reset_xpu_triton_probe_cache()
        backend._WARNED_XPU_EAGER_FALLBACK = prev_warned
        if prev_attr is None:
            if hasattr(triton_rt, "driver"):
                delattr(triton_rt, "driver")
        else:
            triton_rt.driver = prev_attr
        if prev_pkg_rt is None:
            if hasattr(triton_pkg, "runtime"):
                delattr(triton_pkg, "runtime")
        else:
            triton_pkg.runtime = prev_pkg_rt
        for key, prev in (
            ("triton.runtime.driver", prev_mod),
            ("triton.runtime", prev_rt),
            ("triton", prev_triton),
        ):
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def test_doctor_structured_xpu_codes_and_native_codegen_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev = (sysconfig.get_path, shutil.which, subprocess.run, primitives._XPU_TRITON_PROBE_RESULT, primitives._XPU_TRITON_PROBE_ERROR)
    sysconfig.get_path = lambda name: str(tmp_path) if name == "include" else None  # type: ignore[assignment]
    shutil.which = lambda _cmd: None  # type: ignore[assignment]
    try:
        with _env_override(CC=None, TRITON_XPU_GEN_NATIVE_CODE="1"):
            info = backend.probe_xpu_triton_runtime(probe_driver=True)
            assert info["python_h_ok"] is False
            assert info["c_compiler_ok"] is False
            assert info["ocloc_ok"] is False
            assert info["driver_init_ok"] is False
            assert info["ready"] is False
            rc = doctor.main(["--cpu-only", "--check-xpu", "--json"])
            assert rc == 1
            payload = json.loads(capsys.readouterr().out)
            codes = {f["code"]: f["severity"] for f in payload["findings"]}
            assert codes["XPU_PYTHON_H_MISSING"] == "warn"
            assert codes["XPU_CC_MISSING"] == "warn"
            assert codes["XPU_OCLOC_MISSING"] == "fail"
            assert "XPU_TRITON_MISSING_TOOLCHAIN" in codes
            rt = payload["xpu_triton_runtime"]
            for key in ("python_h_ok", "c_compiler_ok", "ocloc_ok", "driver_init_ok"):
                assert isinstance(rt[key], bool)
    finally:
        sysconfig.get_path, shutil.which, subprocess.run, primitives._XPU_TRITON_PROBE_RESULT, primitives._XPU_TRITON_PROBE_ERROR = prev


def test_pvc_a0_a5_profiles_grf_mode_and_debug_false_guard() -> None:
    assert set(backend_profile.PVC_TUNING_ARMS.keys()) == {"A0", "A1", "A2", "A3", "A4", "A5"}
    for arm, cfg in backend_profile.PVC_TUNING_ARMS.items():
        assert cfg["debug"] is False, f"{arm} must keep debug=False"
        assert cfg["tile_rows"] in (1, 4, 8)
        assert cfg["bpp"] in (4, 8, 16, 32)
        assert cfg["num_warps"] in (4, 8, 16)

    fake_intel = types.ModuleType("triton.backends.intel.compiler")
    fake_intel.XPUOptions = _FakeXPUOptions  # type: ignore[attr-defined]
    prev_mod = sys.modules.get("triton.backends.intel.compiler")
    sys.modules["triton.backends.intel.compiler"] = fake_intel
    backend._BACKEND_PROFILE_CACHE.clear()
    try:
        with _env_override(ZIPSR_TRITON_TILE_ROWS="8", ZIPSR_TRITON_BPP="32", ZIPSR_TRITON_NUM_WARPS="16", ZIPSR_XPU_GRF_MODE="128"):
            prof = backend.resolve_backend_profile("xpu:0")
            assert (prof.tile_rows, prof.blocks_per_program, prof.num_warps, prof.grf_mode) == (8, 32, 16, "128")
            lkw = backend.triton_launch_kwargs("xpu:0", available=True)
            assert lkw["grf_mode"] == "128" and lkw["num_warps"] == 16
        with _env_override(ZIPSR_XPU_GRF_MODE="512"):
            with pytest.raises(ValueError, match="ZIPSR_XPU_GRF_MODE"):
                backend.resolve_backend_profile("xpu:0")
        with pytest.raises(ValueError, match="debug=True"):
            backend.triton_launch_kwargs("xpu:0", available=True, debug=True)
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        if prev_mod is None:
            sys.modules.pop("triton.backends.intel.compiler", None)
        else:
            sys.modules["triton.backends.intel.compiler"] = prev_mod


def test_verify_triton_formal_registers_syrk_and_blocks_ttir_assert_and_debug(tmp_path: Path) -> None:
    torch.manual_seed(SEED_BASE + 3)
    vtf = _load_formal_module()
    target_names = {p.name for p in vtf._iter_triton_source_targets()}
    assert "muon_syrk_triton.py" in target_names

    bad_ttir = tmp_path / "bad.ttir"
    bad_ttir.write_text('tt.assert %c, "bad" : i1\n', encoding="utf-8")
    res_bad = vtf._audit_ttir_and_debug_flags(tmp_path, None)
    assert res_bad["verdict"] == "FAIL" and any("bad.ttir" in v for v in res_bad["violations"])

    script = _REPO_ROOT / "scripts" / "verify_triton_formal.py"
    for fault in ("ttir_assert", "debug_true"):
        proc = subprocess.run([sys.executable, str(script), "--plant-fault", fault], capture_output=True, text=True, check=False)
        assert proc.returncode == 10, f"fault={fault} rc={proc.returncode} out={proc.stdout}"
