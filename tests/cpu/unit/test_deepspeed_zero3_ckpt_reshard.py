# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for ZeRO-3 Phase 2 `ckpt_reshard.py` (`8->4`, `4->3`, SafeTensors, Muon/Dion)."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest
import torch

from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.integrations.deepspeed_zero3 import (
    export_zero3_bf16_safetensors,
    reshard_4bit_state,
    reshard_4bit_state_direct,
    validate_muon_dion_zero3_route,
)


def _make_shards(world: int, blks_per_rank: int, *, with_kahan: bool = True) -> list[dict[str, torch.Tensor]]:
    torch.manual_seed(7)
    shards: list[dict[str, torch.Tensor]] = []
    for _ in range(world):
        row: dict[str, torch.Tensor] = {
            "m_q": torch.randint(0, 256, (blks_per_rank * 64,), dtype=torch.uint8),
            "v_q": torch.randint(0, 256, (blks_per_rank * 64,), dtype=torch.uint8),
            "m_scale": torch.rand(blks_per_rank, dtype=torch.float32) + 0.01,
            "v_scale": torch.rand(blks_per_rank, dtype=torch.float32) + 0.01,
        }
        if with_kahan:
            row["kahan_i8"] = torch.randint(-120, 120, (blks_per_rank * 128,), dtype=torch.int8)
        shards.append(row)
    return shards


def test_reshard_8_to_4_0ulp_exact_and_aligned_4_to_3() -> None:
    shards8 = _make_shards(8, 2, with_kahan=True)
    total_numel = 8 * 2 * 128
    mode, shards4 = reshard_4bit_state(shards8, total_numel=total_numel, old_world=8, new_world=4)
    assert mode == "direct_block128_0ulp" and len(shards4) == 4
    for key in ("m_q", "v_q", "m_scale", "v_scale", "kahan_i8"):
        orig_cat = torch.cat([s[key] for s in shards8], dim=0)
        new_cat = torch.cat([s[key] for s in shards4], dim=0)
        assert torch.equal(orig_cat, new_cat), f"0-ULP mismatch on {key}"

    with pytest.raises(ValueError, match="non-divisible"):
        reshard_4bit_state_direct(shards8, total_numel=total_numel, old_world=8, new_world=3)

    # Hunk 3 alignment path: 4->3 zero-dequantization slice with tail padding.
    shards4_in = _make_shards(4, 2, with_kahan=False)
    mode_al, shards3_al = reshard_4bit_state(
        shards4_in, total_numel=4 * 2 * 128, old_world=4, new_world=3, zero_partition_alignment=128
    )
    assert mode_al == "aligned128_direct_0ulp" and len(shards3_al) == 3
    assert sum(int(s["valid_numel"]) for s in shards3_al) == 4 * 2 * 128
    assert torch.equal(
        torch.cat([s["m_scale"] for s in shards3_al])[:8],
        torch.cat([s["m_scale"] for s in shards4_in]),
    )


def test_reshard_4_to_3_default_lossless_fp32_vs_opt_in_rebin() -> None:
    shards4 = _make_shards(4, 2, with_kahan=True)
    total_numel = 4 * 2 * 128
    mode_def, out_fp32 = reshard_4bit_state(shards4, total_numel=total_numel, old_world=4, new_world=3)
    assert mode_def == "fp32_streaming_lossless" and len(out_fp32) == 3
    assert all(bool(s["fp32_state"]) for s in out_fp32)
    assert sum(int(s["valid_numel"]) for s in out_fp32) == total_numel
    assert torch.equal(
        torch.cat([s["kahan_i8"] for s in out_fp32]),
        torch.cat([s["kahan_i8"] for s in shards4]),
    )

    mode_rebin, out_rebin = reshard_4bit_state(
        shards4, total_numel=total_numel, old_world=4, new_world=3, allow_lossy_rebin=True
    )
    assert mode_rebin == "lossy_rebin_4bit" and len(out_rebin) == 3
    assert all(bool(s["lossy_rebin"]) and not bool(s["fp32_state"]) for s in out_rebin)
    assert all(s["m_q"].dtype == torch.uint8 and s["m_scale"].dtype == torch.float32 for s in out_rebin)


def test_zero_fp32_ram_safetensors_export_and_cve_guards(tmp_path: Path) -> None:
    s0, s1 = tmp_path / "r0.pt", tmp_path / "r1.pt"
    t0 = torch.randn(128, dtype=torch.bfloat16)
    t1 = torch.randn(128, dtype=torch.bfloat16)
    torch.save({"w": t0}, s0)
    torch.save({"w": t1}, s1)
    out = tmp_path / "exported.safetensors"
    rep = export_zero3_bf16_safetensors([Path("r0.pt"), Path("r1.pt")], Path("exported.safetensors"), base_dir=tmp_path)
    assert rep["tensor_count"] == 2 and rep["fp32_bytes_present"] == 0 and rep["zero_fp32_ram_cast"] is True

    # Confirm zero numpy dependency inside an isolated child interpreter.
    import os
    import subprocess
    repo_src = str(Path(__file__).resolve().parents[3] / "src")
    env = dict(os.environ, PYTHONPATH=repo_src)
    proc = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from pathlib import Path; sys.modules['numpy'] = None; "
            "from zipsr_adamw.integrations.deepspeed_zero3 import export_zero3_bf16_safetensors; "
            f"d = Path({str(tmp_path)!r}); "
            "r = export_zero3_bf16_safetensors([Path('r0.pt'), Path('r1.pt')], Path('no_np.safetensors'), base_dir=d); "
            "assert r['tensor_count'] == 2 and r['fp32_bytes_present'] == 0"
        )],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    raw = out.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw[8 + hdr_len :]
    assert hdr["shard0.w"]["dtype"] == "BF16" and hdr["shard1.w"]["dtype"] == "BF16"
    a0, b0 = hdr["shard0.w"]["data_offsets"]
    rec0 = torch.frombuffer(bytearray(payload[a0:b0]), dtype=torch.bfloat16)
    assert torch.equal(rec0, t0)

    # CVE-2026-65920 traversal + absolute + symlink rejections.
    with pytest.raises(ValueError, match="traversal"):
        export_zero3_bf16_safetensors([Path("../escape.pt")], Path("exported.safetensors"), base_dir=tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        export_zero3_bf16_safetensors([s0], out, base_dir=tmp_path)
    sym = tmp_path / "sym.pt"
    sym.symlink_to(s0)
    with pytest.raises(ValueError, match="symlink"):
        export_zero3_bf16_safetensors([Path("sym.pt")], Path("exported.safetensors"), base_dir=tmp_path)


def test_muon_dion_row_divisibility_and_cli_hook(tmp_path: Path) -> None:
    ok_d, why_d = validate_muon_dion_zero3_route((512, 256), 128 * 256, has_sharded_comm_hook=True, use_dion_sharded=True)
    assert ok_d and why_d == "dion_sharded_row_aligned"
    ok_m, why_m = validate_muon_dion_zero3_route((512, 256), 128 * 256, has_sharded_comm_hook=True)
    assert ok_m and why_m == "muon_row_aligned"
    bad_div, msg_div = validate_muon_dion_zero3_route((512, 256), 1000, has_sharded_comm_hook=True)
    assert not bad_div and "FSDP2" in msg_div
    bad_hook, msg_hook = validate_muon_dion_zero3_route((512, 256), 128 * 256, has_sharded_comm_hook=False)
    assert not bad_hook and "comm hook" in msg_hook

    # CLI hook test (`zipsr-convert reshard-zero3`).
    shards4 = _make_shards(4, 2, with_kahan=False)
    paths: list[str] = []
    for idx, sh in enumerate(shards4):
        p = tmp_path / f"in_{idx}.pt"
        torch.save(sh, p)
        paths.append(str(p))
    out_dir = tmp_path / "out2"
    rc = convert_main([
        "reshard-zero3", "--shards", *paths, "--out", str(out_dir),
        "--old-world", "4", "--new-world", "2", "--total-numel", str(4 * 2 * 128),
    ])
    assert rc == 0 and (out_dir / "shard_r0.pt").exists() and (out_dir / "shard_r1.pt").exists()
