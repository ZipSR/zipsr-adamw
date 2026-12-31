# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Semantic CPU/mock tests for Intel XPU runtime toolchain probe and fail-fast (`EXT-GAP-2`)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

from zipsr_adamw.cli import doctor
from zipsr_adamw.kernels import backend


def test_xpu_probe_ready_and_doctor_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "Python.h").write_text("/* header */\n", encoding="utf-8")
    monkeypatch.delenv("CC", raising=False)
    prev = (sysconfig.get_path, shutil.which, subprocess.run)
    sysconfig.get_path = lambda name: str(tmp_path) if name == "include" else None  # type: ignore[assignment]
    shutil.which = lambda cmd: f"/usr/bin/{cmd}" if cmd in ("cc", "ocloc") else None  # type: ignore[assignment]
    subprocess.run = lambda *_a, **_k: subprocess.CompletedProcess(args=["ocloc", "--version"], returncode=0, stdout="ocloc 25.18.33578.95\n", stderr="")  # type: ignore[assignment]
    try:
        info = backend.probe_xpu_triton_runtime()
        assert info["ready"] is True
        assert info["python_h_ok"] is True
        assert info["c_compiler_ok"] is True
        assert info["ocloc_ok"] is True
        assert info["missing"] == []
        assert "25.18" in str(info["ocloc_version"])

        report = doctor.run_doctor(cpu_only=True, check_xpu=True)
        assert report["xpu_triton_runtime"]["ready"] is True
        assert any(f["code"] == "XPU_TRITON_READY" and "PASS" in f["detail"] for f in report["findings"])
    finally:
        sysconfig.get_path, shutil.which, subprocess.run = prev


def test_xpu_probe_missing_warns_and_strict_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.delenv("ZIPSR_XPU_TRITON_STRICT", raising=False)
    prev = (sysconfig.get_path, shutil.which, backend._WARNED_XPU_EAGER_FALLBACK)
    sysconfig.get_path = lambda name: str(tmp_path) if name == "include" else None  # type: ignore[assignment]
    shutil.which = lambda _cmd: None  # type: ignore[assignment]
    backend._WARNED_XPU_EAGER_FALLBACK = False
    try:
        info = backend.probe_xpu_triton_runtime()
        assert info["ready"] is False
        assert "Python.h" in info["missing"]
        assert "c_compiler" in info["missing"]
        assert "ocloc_25.18" in info["missing"]

        with pytest.warns(RuntimeWarning, match=r"(?s)Python\.h.*197\.9|197\.9.*Python\.h") as rec:
            backend.handle_xpu_triton_fallback(RuntimeError("triton-xpu compile failed"))
        assert "eager" in str(rec[0].message)

        monkeypatch.setenv("ZIPSR_XPU_TRITON_STRICT", "1")
        with pytest.raises(RuntimeError, match=r"Python\.h"):
            backend.handle_xpu_triton_fallback(RuntimeError("triton-xpu compile failed"))

        monkeypatch.delenv("ZIPSR_XPU_TRITON_STRICT", raising=False)
        with pytest.raises(RuntimeError, match=r"197\.9"):
            backend.handle_xpu_triton_fallback(RuntimeError("triton-xpu compile failed"), strict_xpu_triton=True)

        rc = doctor.main(["--cpu-only", "--check-xpu", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["xpu_triton_runtime"]["ready"] is False
        assert any(f["code"] == "XPU_TRITON_MISSING_TOOLCHAIN" for f in payload["findings"])
    finally:
        sysconfig.get_path, shutil.which, backend._WARNED_XPU_EAGER_FALLBACK = prev
