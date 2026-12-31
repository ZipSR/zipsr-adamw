# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired pos/neg unit tests for INTEG-04, INTEG-09, INTEG-14, INTEG-DS-01, and INTEG-DS-02."""
from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import (
    _reduce_cautious_scalar,
    classify_zero3_param,
)
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_int8_helpers import (
    _muon_int8_prepare_ref,
    assert_fp32_ulp_close,
)
from zipsr_adamw.integrations.muon_ops import newton_schulz_5
from zipsr_adamw.integrations.muon_ortho import polar_express_2d

_SEED_BASE = 4201


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_integ04_muon_init_validates_ns_steps_fail_fast() -> None:
    torch.manual_seed(_SEED_BASE)
    m = nn.Sequential(nn.Linear(16, 16, bias=False))
    opt_ok = MuonWithZipSRAux(
        m, ortho_method="polar_express", polar_express_variant="nanochat_prebaked_1p02",
        ns_steps=5, use_triton=False, promote_dtypes=False,
    )
    assert opt_ok is not None
    with pytest.raises(ValueError, match="slicing 5-step"):
        MuonWithZipSRAux(
            m, ortho_method="polar_express", polar_express_variant="nanochat_prebaked_1p02",
            ns_steps=4, use_triton=False, promote_dtypes=False,
        )
    with pytest.raises(ValueError, match="positive int"):
        MuonWithZipSRAux(m, ortho_method="ns5", ns_steps=0, use_triton=False, promote_dtypes=False)


def test_integ09_unified_ortho_entry_and_norm_mode() -> None:
    torch.manual_seed(_SEED_BASE + 1)
    g = torch.randn(32, 16, dtype=torch.float32)
    o_ns = newton_schulz_5(g, steps=5, compute_dtype=torch.float32, norm_mode="frobenius")
    o_pe_frob = polar_express_2d(
        g, ortho_method="ns5", steps=5, work_dtype=torch.float32, norm_mode="frobenius"
    )
    assert float((o_ns - o_pe_frob).abs().max().item()) <= 1e-6

    o_s4 = newton_schulz_5(g, steps=1, compute_dtype=torch.float32, norm_mode="schatten4")
    o_f1 = newton_schulz_5(g, steps=1, compute_dtype=torch.float32, norm_mode="frobenius")
    sv_s4 = torch.linalg.svdvals(o_s4)
    sv_f1 = torch.linalg.svdvals(o_f1)
    assert float((sv_s4 - sv_f1).abs().max().item()) > 1e-2

    with pytest.raises(ValueError, match="norm_mode"):
        polar_express_2d(g, norm_mode="invalid")


def test_integ14_muon_int8_ulp_contract_and_helper() -> None:
    doc = _muon_int8_prepare_ref.__doc__ or ""
    assert "bit-exact" in doc and "1 ULP" in doc
    a = torch.tensor([1.0, 2.0, -3.0], dtype=torch.float32)
    b_1ulp = torch.nextafter(a, torch.full_like(a, float("inf")))
    b_2ulp = torch.nextafter(b_1ulp, torch.full_like(a, float("inf")))
    assert assert_fp32_ulp_close(a, a, max_ulp=0) == 0
    assert assert_fp32_ulp_close(b_1ulp, a, max_ulp=1) == 1
    with pytest.raises(AssertionError, match="ULP mismatch"):
        assert_fp32_ulp_close(b_2ulp, a, max_ulp=1)


def test_integ_ds01_token_boundary_classification_and_exclude_modules() -> None:
    assert classify_zero3_param("layers.0.input_layernorm.weight", (256,), 256, 1) == "fp32_island"
    assert classify_zero3_param("layers.0.q_proj.bias", (256,), 256, 1) == "fp32_island"
    assert classify_zero3_param("layers.0.abnormal_proj.weight", (256, 256), 65536, 1) == "trunk_4bit"
    assert classify_zero3_param("layers.0.unbiased_proj.weight", (256, 256), 65536, 1) == "trunk_4bit"
    assert classify_zero3_param(
        "layers.0.custom_head.weight", (256, 256), 65536, 1, exclude_modules=("custom_head",)
    ) == "fp32_island"


def test_integ_ds02_reduce_cautious_scalar_defaults_to_world(tmp_path: Path) -> None:
    # Uninitialized dist returns rank-local scalar cleanly.
    assert _reduce_cautious_scalar(7, torch.device("cpu"), None) == 7

    worker = tmp_path / "ds02_gloo_worker.py"
    worker.write_text(
        "import os, sys, torch, torch.distributed as dist, torch.multiprocessing as mp\n"
        "from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import _reduce_cautious_scalar\n"
        "def run(rank, port):\n"
        "    os.environ['MASTER_ADDR'] = '127.0.0.1'\n"
        "    os.environ['MASTER_PORT'] = str(port)\n"
        "    dist.init_process_group('gloo', rank=rank, world_size=2)\n"
        "    try:\n"
        "        local = rank + 1\n"
        "        got_none = _reduce_cautious_scalar(local, torch.device('cpu'), None)\n"
        "        got_world = _reduce_cautious_scalar(local, torch.device('cpu'), dist.group.WORLD)\n"
        "        assert got_none == 3 and got_world == 3, (rank, got_none, got_world)\n"
        "    finally:\n"
        "        dist.destroy_process_group()\n"
        "if __name__ == '__main__':\n"
        "    mp.spawn(run, args=(int(sys.argv[1]),), nprocs=2, join=True)\n",
        encoding="utf-8",
    )
    env = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "GLOO_SOCKET_IFNAME": "lo", "PYTHONPATH": str(REPO_ROOT / "src")}
    cp = subprocess.run([sys.executable, "-B", str(worker), str(_free_port())], env=env, capture_output=True, text=True, timeout=60, check=False)
    assert cp.returncode == 0, f"stdout={cp.stdout}\nstderr={cp.stderr}"
