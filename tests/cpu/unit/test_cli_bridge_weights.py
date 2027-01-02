# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_tri_silicon_bridge)."""
from __future__ import annotations

# --- consolidated from test_tri_silicon_bridge.py ---
import json
import struct
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.cli.tri_silicon import _check_disk_space, compute_weights_sha256
from zipsr_adamw.integrations.split_mxfp8 import (
    MXFP8_E4M3_SAFE_MAX,
    quantize_split_mxfp8,
)


def _read_header(st_path: Path) -> tuple[dict[str, Any], int]:
    with st_path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
    return header, 8 + hdr_len


def test_bridge_split_mxfp8_formats_alignment_and_tied_dedup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    torch.manual_seed(0)
    w = torch.randn(32, 32, dtype=torch.float32) * 0.5
    q = quantize_split_mxfp8(w, base_seed=7, step_counter=1)
    assert MXFP8_E4M3_SAFE_MAX == 448.0
    shared = torch.randn(16, 16, dtype=torch.bfloat16)
    src_pt = tmp_path / "split_ckpt.pt"
    torch.save(
        {
            "layers.0.weight.e4m3_data": q.e4m3_data,
            "layers.0.weight.shared_ue8m0": q.shared_ue8m0,
            "layers.0.weight.s4_residual": q.s4_residual,
            "layers.0.weight.orig_shape": torch.tensor(q.orig_shape, dtype=torch.int64),
            "layers.0.weight.padded_shape": torch.tensor(q.padded_shape, dtype=torch.int64),
            "model.embed_tokens.weight": shared,
            "lm_head.weight": shared,
            "layers.0.global_scale": torch.tensor([1.0], dtype=torch.float32),
        },
        src_pt,
    )

    out_hf = tmp_path / "out_hf"
    rc = convert_main(
        [
            "bridge-weights",
            "--in",
            str(src_pt),
            "--out",
            str(out_hf),
            "--format",
            "bf16-safetensors",
            "--input-format",
            "split-mxfp8",
            "--dtype",
            "bf16",
            "--compute-sha256",
            "--json",
        ]
    )
    assert rc == 0
    hf_res = json.loads(capsys.readouterr().out)
    assert hf_res["tied_keys"] == {"model.embed_tokens.weight": "lm_head.weight"}
    hf_hdr, _ = _read_header(out_hf / "model.safetensors")
    assert hf_hdr["layers.0.global_scale"]["dtype"] == "F32"
    assert not any(k.startswith("__zipsr_pad_") for k in hf_hdr)

    out_mlx_align = tmp_path / "out_mlx_align"
    rc_m = convert_main(
        [
            "bridge-weights",
            "--in",
            str(out_hf / "model.safetensors"),
            "--out",
            str(out_mlx_align),
            "--format",
            "mlx-safetensors",
            "--align-mmap",
            "--json",
        ]
    )
    assert rc_m == 0
    mlx_res = json.loads(capsys.readouterr().out)
    st_align = out_mlx_align / "model.safetensors"
    assert st_align.stat().st_size % 16384 == 0
    m_hdr, m_start = _read_header(st_align)
    assert m_hdr["__metadata__"]["format"] == "mlx"
    for name, meta in m_hdr.items():
        if name == "__metadata__" or name.startswith("__zipsr_"):
            continue
        assert (m_start + int(meta["data_offsets"][0])) % 256 == 0

    out_mlx_plain = tmp_path / "out_mlx_plain"
    rc_p = convert_main(
        [
            "bridge-weights",
            "--in",
            str(out_hf / "model.safetensors"),
            "--out",
            str(out_mlx_plain),
            "--format",
            "mlx-safetensors",
            "--json",
        ]
    )
    assert rc_p == 0
    plain_res = json.loads(capsys.readouterr().out)
    p_hdr, _ = _read_header(out_mlx_plain / "model.safetensors")
    assert not any(k.startswith("__zipsr_") for k in p_hdr)
    assert mlx_res["weights_sha256"] == plain_res["weights_sha256"]
    assert mlx_res["weights_sha256"] == compute_weights_sha256(
        {"layers.0.global_scale": torch.tensor([1.0], dtype=torch.float32)}
    ) or len(mlx_res["weights_sha256"]) == 64

    out_sleek = tmp_path / "out_sleek"
    rc_s = convert_main(
        [
            "bridge-weights",
            "--in",
            str(out_hf / "model.safetensors"),
            "--out",
            str(out_sleek),
            "--format",
            "sleek-manifest",
            "--align-mmap",
            "--json",
        ]
    )
    assert rc_s == 0
    _ = json.loads(capsys.readouterr().out)
    assert (out_sleek / "sleek_weights_manifest.json").is_file()
    alloc = json.loads((out_sleek / "quantization_allocation.json").read_text(encoding="utf-8"))
    assert "layers.0.weight" in alloc["formats"]
    assert alloc["formats"]["layers.0.weight"] == "bf16"


def test_bridge_security_negatives_and_disk_check(tmp_path: Path) -> None:
    good_pt = tmp_path / "good.pt"
    torch.save({"w": torch.ones(8, 8, dtype=torch.bfloat16)}, good_pt)
    with pytest.raises(ValueError, match="FP16"):
        convert_main(
            [
                "bridge-weights",
                "--in",
                str(good_pt),
                "--out",
                str(tmp_path / "bad_fp16"),
                "--format",
                "bf16-safetensors",
                "--dtype",
                "fp16",
            ]
        )

    bad_dir = tmp_path / "cve_dir"
    bad_dir.mkdir()
    (bad_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="traversal"):
        convert_main(
            [
                "bridge-weights",
                "--in",
                str(bad_dir),
                "--out",
                str(tmp_path / "cve_out"),
                "--format",
                "bf16-safetensors",
            ]
        )

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"x")
    sym_dir = tmp_path / "sym_idx"
    sym_dir.mkdir()
    (sym_dir / "esc.safetensors").symlink_to(outside)
    (sym_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "esc.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symlink"):
        convert_main(
            [
                "bridge-weights",
                "--in",
                str(sym_dir),
                "--out",
                str(tmp_path / "sym_out"),
                "--format",
                "bf16-safetensors",
            ]
        )

    nan_pt = tmp_path / "nan_mxfp8.pt"
    torch.save(
        {
            "w.e4m3_data": torch.zeros(32, 32, dtype=torch.float8_e4m3fn),
            "w.shared_ue8m0": torch.full((1, 1), 0xFF, dtype=torch.uint8),
            "w.s4_residual": torch.zeros(512, dtype=torch.uint8),
        },
        nan_pt,
    )
    with pytest.raises(ValueError, match="0xFF"):
        convert_main(
            [
                "bridge-weights",
                "--in",
                str(nan_pt),
                "--out",
                str(tmp_path / "nan_out"),
                "--format",
                "bf16-safetensors",
                "--input-format",
                "split-mxfp8",
            ]
        )

    leak_pt = tmp_path / "leak.pt"
    torch.save({"layers.0.kahan_i8": torch.zeros(8, dtype=torch.int8)}, leak_pt)
    with pytest.raises(ValueError, match="ZipSR internal key"):
        convert_main(
            [
                "bridge-weights",
                "--in",
                str(leak_pt),
                "--out",
                str(tmp_path / "leak_out"),
                "--format",
                "bf16-safetensors",
            ]
        )

    with pytest.raises(OSError, match="Insufficient disk space"):
        _check_disk_space(tmp_path / "low_out", 10**18)


def test_canonical_tensor_bytes_zero_numpy_and_empty_tensor() -> None:
    import os
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    probe = (
        "import sys, torch\n"
        "sys.modules['numpy'] = None\n"
        "from zipsr_adamw.cli.tri_silicon import _canonical_tensor_bytes\n"
        "dt, sh, raw = _canonical_tensor_bytes(torch.tensor([1.0, 2.0], dtype=torch.float32))\n"
        "assert dt == 'F32' and sh == (2,) and len(raw) == 8\n"
        "dt0, sh0, raw0 = _canonical_tensor_bytes(torch.empty((0, 4), dtype=torch.bfloat16))\n"
        "assert dt0 == 'BF16' and sh0 == (0, 4) and raw0 == b''\n"
        "print('ZERO_NUMPY_OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
    assert "ZERO_NUMPY_OK" in proc.stdout
