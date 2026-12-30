# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for SafeTensors stream guards (`R3-P2-01`) and IEEE `div_rn` AMDGCN rule (`R3-P2-03`)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from zipsr_adamw.cli.tri_silicon import _read_safetensors_stdlib

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FORMAL_SCRIPT = _REPO_ROOT / "scripts" / "verify_triton_formal.py"


def _write_raw_st(path: Path, header_obj: dict[str, object], payload: bytes) -> None:
    hdr = json.dumps(header_obj).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)


def test_r3_p2_01_safetensors_header_bounds_and_zero_length(tmp_path: Path) -> None:
    # 1. Oversized header length > 100 MiB (and > 64 MiB cap) must fail closed.
    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(struct.pack("<Q", 104_857_601) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        _read_safetensors_stdlib(oversized)

    # 2. Negative start or end < start must fail closed.
    neg_start = tmp_path / "neg_start.safetensors"
    _write_raw_st(neg_start, {"w": {"dtype": "BF16", "shape": [2], "data_offsets": [-2, 2]}}, b"\x00" * 4)
    with pytest.raises(ValueError, match="data_offsets"):
        _read_safetensors_stdlib(neg_start)

    reversed_offs = tmp_path / "rev.safetensors"
    _write_raw_st(reversed_offs, {"w": {"dtype": "BF16", "shape": [2], "data_offsets": [4, 0]}}, b"\x00" * 4)
    with pytest.raises(ValueError, match="data_offsets"):
        _read_safetensors_stdlib(reversed_offs)

    # 3. Zero-byte empty tensor (end == start) returns valid empty tensor.
    empty_st = tmp_path / "empty.safetensors"
    _write_raw_st(empty_st, {"empty": {"dtype": "BF16", "shape": [0, 4], "data_offsets": [0, 0]}}, b"")
    loaded = _read_safetensors_stdlib(empty_st)
    assert "empty" in loaded and tuple(loaded["empty"].shape) == (0, 4) and loaded["empty"].dtype == torch.bfloat16


def _run_formal_asm(tmp_path: Path, name: str, asm_text: str) -> subprocess.CompletedProcess[str]:
    d = tmp_path / name
    d.mkdir()
    (d / f"{name}.amdgcn").write_text(asm_text, encoding="utf-8")
    src_dir = str(_REPO_ROOT / "src")
    prev_pp = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": f"{src_dir}{os.pathsep}{prev_pp}" if prev_pp else src_dir}
    return subprocess.run(
        [sys.executable, str(_FORMAL_SCRIPT), "--all", "--asm-dir", str(d), "--require-asm"],
        capture_output=True, text=True, env=env, check=False,
    )


def test_r3_p2_03_llvm_ieee_div_rn_macro_allow_and_bare_rcp_reject(tmp_path: Path) -> None:
    ieee_div_rn_11 = "\n".join([
        "v_div_scale_f32 v4, vcc, v1, v1, v0",
        "v_div_scale_f32 v5, s[2:3], v0, v1, v0",
        "v_rcp_f32_e32 v6, v4",
        "v_fma_f32 v7, -v4, v6, 1.0",
        "v_fma_f32 v6, v7, v6, v6",
        "v_fma_f32 v7, -v4, v6, 1.0",
        "v_fma_f32 v6, v7, v6, v6",
        "v_mul_f32_e32 v8, v5, v6",
        "v_fma_f32 v9, -v4, v8, v5",
        "v_div_fmas_f32 v8, v9, v6, v8",
        "v_div_fixup_f32 v10, v8, v1, v0",
    ]) + "\n"
    ok = _run_formal_asm(tmp_path, "ieee_ok", ieee_div_rn_11)
    assert ok.returncode == 0, ok.stdout + "\n" + ok.stderr
    assert json.loads(ok.stdout)["verdict"] == "PASS"

    # Bare v_rcp_f32_e32 must still fail rc=10.
    bare = _run_formal_asm(tmp_path, "bare_rcp", "v_rcp_f32_e32 v2, v0\n")
    assert bare.returncode == 10 and json.loads(bare.stdout)["verdict"] == "FAIL"

    # Missing v_div_fixup_f32 must still fail rc=10.
    no_fixup = _run_formal_asm(tmp_path, "no_fixup", "v_div_scale_f32 v4, vcc, v1, v1, v0\nv_rcp_f32_e32 v6, v4\n")
    assert no_fixup.returncode == 10 and json.loads(no_fixup.stdout)["verdict"] == "FAIL"

    # Double v_rcp_f32 inside one macro block must fail rc=10.
    double_rcp = ieee_div_rn_11.replace("v_mul_f32_e32 v8, v5, v6", "v_rcp_f32_e32 v8, v5")
    dup = _run_formal_asm(tmp_path, "dup_rcp", double_rcp)
    assert dup.returncode == 10 and json.loads(dup.stdout)["verdict"] == "FAIL"

    # v_rsq_f32_e32 inside a scale..fixup block must still fail rc=10.
    with_rsq = ieee_div_rn_11.replace("v_mul_f32_e32 v8, v5, v6", "v_rsq_f32_e32 v8, v5")
    rsq = _run_formal_asm(tmp_path, "with_rsq", with_rsq)
    assert rsq.returncode == 10 and json.loads(rsq.stdout)["verdict"] == "FAIL"
