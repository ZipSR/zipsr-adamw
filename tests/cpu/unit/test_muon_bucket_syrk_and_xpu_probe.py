# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU zero-mock regression tests for Muon auto-bucketing, CDNA3/4 SYRK dispatch, and XPU runtime probes."""
from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.cli import doctor
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_ortho import (
    DEFAULT_MAX_BUCKET_BATCH,
    build_ortho_buckets,
    build_ortho_spec_buckets,
    ortho_batch_polar_express,
    resolve_effective_ortho_batch,
)
from zipsr_adamw.integrations.muon_syrk_triton import (
    SYRK_CROSSOVER_MIN_S_BY_FAMILY,
    _detect_silicon_family,
    should_use_triton_syrk,
    syrk_ref_symmetric,
    zipsr_syrk_batched_varlen,
)
from zipsr_adamw.kernels import backend
from zipsr_adamw.runtime.memory_bounds import (
    DEFAULT_MUON_ORTHO_BUCKET_BYTES,
    GIB,
    MAX_AUTO_MUON_ORTHO_BUCKET_BYTES,
    MIB,
    resolve_max_ortho_bucket_bytes,
)
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory

SEED_BASE = 42


def _make_14b_like_spec() -> ModelMemorySpec:
    d_model, d_ff, d_kv, n_layers, vocab = 5120, 13824, 5120, 40, 152064
    entries = [TensorMemoryEntry("embed.weight", (vocab, d_model), "bfloat16", "embedding")]
    for idx in range(n_layers):
        entries.extend(
            [
                TensorMemoryEntry(f"layers.{idx}.q.weight", (d_model, d_model), "bfloat16", "trunk_2d", layer_idx=idx),
                TensorMemoryEntry(f"layers.{idx}.k.weight", (d_kv, d_model), "bfloat16", "trunk_2d", layer_idx=idx),
                TensorMemoryEntry(f"layers.{idx}.v.weight", (d_kv, d_model), "bfloat16", "trunk_2d", layer_idx=idx),
                TensorMemoryEntry(f"layers.{idx}.o.weight", (d_model, d_model), "bfloat16", "trunk_2d", layer_idx=idx),
                TensorMemoryEntry(f"layers.{idx}.gate.weight", (d_ff, d_model), "bfloat16", "trunk_2d", layer_idx=idx),
                TensorMemoryEntry(f"layers.{idx}.up.weight", (d_ff, d_model), "bfloat16", "trunk_2d", layer_idx=idx),
                TensorMemoryEntry(f"layers.{idx}.down.weight", (d_model, d_ff), "bfloat16", "trunk_2d", layer_idx=idx),
            ]
        )
    entries.append(TensorMemoryEntry("lm_head.weight", (vocab, d_model), "bfloat16", "lm_head"))
    return ModelMemorySpec(
        entries=tuple(entries), num_layers=n_layers, hidden_size=d_model, vocab_size=vocab, label="14B"
    )


def _write_exec(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    return path


def _write_dist_metadata(site_dir: Path, dist_name: str, version: str) -> None:
    norm = dist_name.replace("-", "_")
    info_dir = site_dir / f"{norm}-{version}.dist-info"
    info_dir.mkdir(parents=True, exist_ok=True)
    (info_dir / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: {version}\n",
        encoding="utf-8",
    )


def test_muon_default_batch_64_and_dynamic_re_bucket() -> None:
    torch.manual_seed(SEED_BASE)
    net = nn.Sequential(*[nn.Linear(64, 64, bias=False) for _ in range(20)])
    opt = MuonWithZipSRAux(
        net,
        ortho_method="polar_express",
        muon_momentum_mode="fp32",
        muon_adjust_lr_mode="rms_matched",
        use_triton=False,
    )
    assert opt.max_ortho_batch == 16
    assert resolve_effective_ortho_batch("auto", opt.max_ortho_batch, 1024 * MIB) == DEFAULT_MAX_BUCKET_BATCH == 64
    assert resolve_effective_ortho_batch("auto", opt.max_ortho_batch, 256 * MIB) == 64
    assert resolve_effective_ortho_batch("auto", opt.max_ortho_batch, 128 * MIB) == 16
    assert resolve_effective_ortho_batch("auto", 4, 1024 * MIB) == 4
    assert resolve_effective_ortho_batch(1024 * MIB, 16, 1024 * MIB) == 16
    assert opt.max_ortho_bucket_bytes == DEFAULT_MUON_ORTHO_BUCKET_BYTES

    entries = [
        (opt._muon_groups[0], idx, p, p, torch.randn_like(p), 1, 0.02, 0.0, 0.02)
        for idx, p in enumerate(net.parameters())
    ]
    ortho_dyn = opt._ortho_and_normuon(entries, prestacked_x=None, free_vram_bytes=115 * GIB)
    assert len(ortho_dyn) == 20
    assert all(bool(torch.isfinite(item[4]).all().item()) for item in ortho_dyn)

    pairs = [(p, torch.randn_like(p)) for p in net.parameters()]
    pe_auto = ortho_batch_polar_express(
        pairs,
        variant="nanochat_prebaked_1p02",
        steps=5,
        work_dtype=torch.bfloat16,
        use_normuon=False,
        max_bucket_bytes="auto",
        max_batch=64,
        free_vram_bytes=115 * GIB,
    )
    assert len(pe_auto) == 20
    assert all(bool(torch.isfinite(mat).all().item()) for mat, _ in pe_auto.values())

    for p in net.parameters():
        p.grad = torch.randn_like(p) * 0.05
    opt.step()
    assert all(bool(torch.isfinite(p).all().item()) for p in net.parameters())

    big_mats = [torch.empty((2048, 2048), dtype=torch.bfloat16, device="meta") for _ in range(20)]
    cpu_auto = build_ortho_buckets(
        [(m, m) for m in big_mats],
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        steps=5,
        work_dtype=torch.bfloat16,
        max_bucket_bytes="auto",
    )
    assert len(cpu_auto[0]) == 16
    specs = [({"ns_steps": 5}, i, m, m, 0.02, 0.0, 0.95, True) for i, m in enumerate(big_mats)]
    spec_auto = build_ortho_spec_buckets(
        specs,
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        work_dtype=torch.bfloat16,
        max_bucket_bytes="auto",
    )
    assert len(spec_auto[0]) == 16


def test_planner_free_vram_override_and_env_auto_bucket_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZIPSR_MUON_MAX_AUTO_BUCKET_MIB", raising=False)
    assert MAX_AUTO_MUON_ORTHO_BUCKET_BYTES == 1024 * MIB
    spec_14b = _make_14b_like_spec()
    base_kw = dict(
        optimizer="muon",
        muon_momentum_mode="int8_block128",
        muon_scale_dtype="e8m0",
        max_ortho_bucket_bytes="auto",
        batch_size=1,
        seq_len=512,
        gradient_checkpointing=True,
    )

    unbounded_no_free = plan_memory(spec_14b, **base_kw)
    assert unbounded_no_free.breakdown["muon_ortho_transient"] == 128 * MIB
    assert unbounded_no_free.usable_vram_bytes is None
    assert unbounded_no_free.recommended_tier == "resident"

    unbounded_with_free = plan_memory(spec_14b, free_vram_bytes=115 * GIB, **base_kw)
    assert unbounded_with_free.breakdown["muon_ortho_transient"] == 1024 * MIB
    assert unbounded_with_free.usable_vram_bytes is None
    assert unbounded_with_free.recommended_tier == "resident"

    monkeypatch.setenv("ZIPSR_MUON_MAX_AUTO_BUCKET_MIB", "2048")
    assert resolve_max_ortho_bucket_bytes("auto", free_vram_bytes=115 * GIB) == 2048 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", free_vram_bytes=10 * GIB) == 128 * MIB
    plan_2g = plan_memory(spec_14b, free_vram_bytes=115 * GIB, **base_kw)
    assert plan_2g.breakdown["muon_ortho_transient"] == 2048 * MIB

    monkeypatch.setenv("ZIPSR_MUON_MAX_AUTO_BUCKET_MIB", "256")
    assert resolve_max_ortho_bucket_bytes("auto", free_vram_bytes=115 * GIB) == 256 * MIB
    assert resolve_max_ortho_bucket_bytes("auto", free_vram_bytes=40 * GIB) == 256 * MIB

    monkeypatch.setenv("ZIPSR_MUON_MAX_AUTO_BUCKET_MIB", "4096")
    assert resolve_max_ortho_bucket_bytes("auto", free_vram_bytes=115 * GIB) == 4096 * MIB

    for bad_env in ("0", "-128", "127", "4097", "1024.5", "not_an_int", "true"):
        monkeypatch.setenv("ZIPSR_MUON_MAX_AUTO_BUCKET_MIB", bad_env)
        with pytest.raises(ValueError, match="ZIPSR_MUON_MAX_AUTO_BUCKET_MIB"):
            resolve_max_ortho_bucket_bytes("auto")
        with pytest.raises(ValueError, match="ZIPSR_MUON_MAX_AUTO_BUCKET_MIB"):
            resolve_max_ortho_bucket_bytes("auto", free_vram_bytes=115 * GIB)


def test_syrk_cdna3_cdna4_crossover_aspect_guard_and_varlen_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZIPSR_MUON_SYRK_MODE", "auto")
    assert SYRK_CROSSOVER_MIN_S_BY_FAMILY["rocm"] == 2048
    assert SYRK_CROSSOVER_MIN_S_BY_FAMILY["rocm_cdna3"] == 4096
    assert SYRK_CROSSOVER_MIN_S_BY_FAMILY["rocm_cdna4"] == 4096
    assert _detect_silicon_family(torch.device("cpu")) == "cpu"
    assert _detect_silicon_family(torch.device("xpu")) == "xpu"

    small_sq = torch.empty((1, 2048, 2048), dtype=torch.bfloat16, device="meta")
    qo_4k = torch.empty((1, 4096, 4096), dtype=torch.bfloat16, device="meta")
    qo_5k = torch.empty((1, 5120, 5120), dtype=torch.bfloat16, device="meta")
    ratio_2x = torch.empty((1, 5120, 10240), dtype=torch.bfloat16, device="meta")
    ratio_over = torch.empty((1, 5120, 10241), dtype=torch.bfloat16, device="meta")
    mlp_14b = torch.empty((1, 5120, 13824), dtype=torch.bfloat16, device="meta")
    mlp_14b_tall = torch.empty((1, 13824, 5120), dtype=torch.bfloat16, device="meta")
    mlp_32b = torch.empty((1, 5120, 27648), dtype=torch.bfloat16, device="meta")

    for fam in ("rocm_cdna3", "rocm_cdna4"):
        assert should_use_triton_syrk(small_sq, force_available=True, device_family=fam) is False
        assert should_use_triton_syrk(qo_4k, force_available=True, device_family=fam) is True
        assert should_use_triton_syrk(qo_5k, force_available=True, device_family=fam) is True
        assert should_use_triton_syrk(ratio_2x, force_available=True, device_family=fam) is True
        assert should_use_triton_syrk(ratio_over, force_available=True, device_family=fam) is False
        assert should_use_triton_syrk(mlp_14b, tall=False, force_available=True, device_family=fam) is False
        assert should_use_triton_syrk(mlp_14b_tall, tall=True, force_available=True, device_family=fam) is False
        assert should_use_triton_syrk(mlp_32b, tall=False, force_available=True, device_family=fam) is False
        assert should_use_triton_syrk(mlp_14b, mode="syrk", force_available=True, device_family=fam) is True

    assert should_use_triton_syrk(small_sq, force_available=True, device_family="rocm") is True
    assert should_use_triton_syrk(mlp_14b, force_available=True, device_family="rocm") is True

    gen = torch.Generator().manual_seed(SEED_BASE)
    mats = [
        torch.randn(32, 96, generator=gen, dtype=torch.bfloat16),
        torch.randn(64, 192, generator=gen, dtype=torch.bfloat16),
    ]
    out_vl = zipsr_syrk_batched_varlen(mats, tall=False, mode="auto")
    for src, gram in zip(mats, out_vl, strict=True):
        ref = syrk_ref_symmetric(src.unsqueeze(0), tall=False).squeeze(0)
        assert torch.equal(gram, gram.transpose(-1, -2))
        assert torch.equal(gram, ref)


def test_ocloc_probe_uses_help_and_pkg_manager_never_version_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    help_ok_script = (
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        '  if [ "$arg" = "--version" ]; then\n'
        '    echo "ERROR_VERSION_FLAG_FORBIDDEN" >&2\n'
        "    exit 99\n"
        "  fi\n"
        "done\n"
        'if [ "$1" = "--help" ]; then\n'
        '  echo "Usage: ocloc <command> (OpenCL 3.0)"\n'
        "  exit 0\n"
        "fi\n"
        "exit 2\n"
    )

    bin_dpkg_ok = tmp_path / "bin_dpkg_ok"
    bin_dpkg_ok.mkdir()
    _write_exec(bin_dpkg_ok / "ocloc", help_ok_script)
    _write_exec(bin_dpkg_ok / "dpkg-query", "#!/bin/sh\necho '25.18.33578.95-1146~22.04'\n")
    _write_exec(bin_dpkg_ok / "cc", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(bin_dpkg_ok))
    monkeypatch.delenv("CC", raising=False)
    path_ok, ver_ok, is_ok = backend._probe_ocloc_25_18(2.0)
    assert path_ok == str(bin_dpkg_ok / "ocloc")
    assert ver_ok == "25.18.33578.95"
    assert is_ok is True
    rt_ok = backend.probe_xpu_triton_runtime(probe_driver=False)
    assert rt_ok["ocloc_ok"] is True
    assert "ocloc_25.18" not in rt_ok["missing"]

    bin_rpm_new = tmp_path / "bin_rpm_new"
    bin_rpm_new.mkdir()
    _write_exec(bin_rpm_new / "ocloc", help_ok_script)
    _write_exec(bin_rpm_new / "rpm", "#!/bin/sh\necho '26.04.100-1'\n")
    monkeypatch.setenv("PATH", str(bin_rpm_new))
    _, ver_rpm, ok_rpm = backend._probe_ocloc_25_18(2.0)
    assert ver_rpm == "26.04.100"
    assert ok_rpm is True

    bin_old = tmp_path / "bin_old"
    bin_old.mkdir()
    _write_exec(bin_old / "ocloc", help_ok_script)
    _write_exec(bin_old / "dpkg-query", "#!/bin/sh\necho '24.35-100'\n")
    monkeypatch.setenv("PATH", str(bin_old))
    _, ver_old, ok_old = backend._probe_ocloc_25_18(2.0)
    assert ver_old == "24.35"
    assert ok_old is False
    rep_old = doctor.run_doctor(cpu_only=True, check_xpu=True)
    ocloc_findings = [f for f in rep_old["findings"] if f["code"] == "XPU_OCLOC_MISSING"]
    assert ocloc_findings and "24.35" in ocloc_findings[0]["detail"] and ">= 25.18" in ocloc_findings[0]["detail"]

    bin_broken = tmp_path / "bin_broken"
    bin_broken.mkdir()
    _write_exec(bin_broken / "ocloc", "#!/bin/sh\necho 'error while loading shared libraries: libocloc.so' >&2\nexit 127\n")
    monkeypatch.setenv("PATH", str(bin_broken))
    _, ver_bad, ok_bad = backend._probe_ocloc_25_18(2.0)
    assert ok_bad is False
    assert ver_bad is not None and "libocloc.so" in ver_bad

    bin_unver = tmp_path / "bin_unver"
    bin_unver.mkdir()
    _write_exec(bin_unver / "ocloc", help_ok_script)
    monkeypatch.setenv("PATH", str(bin_unver))
    _, ver_unv, ok_unv = backend._probe_ocloc_25_18(2.0)
    assert ver_unv == "unversioned"
    assert ok_unv is True


def test_doctor_triton_meta_resolves_xpu_distributions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = (
        ("site_xpu_pt", [("pytorch-triton-xpu", "3.9.1")], "xpu", "3.9.1", "pytorch-triton-xpu"),
        ("site_xpu_intel", [("intel-xpu-backend-for-triton", "3.3.0")], "xpu", "3.3.0", "intel-xpu-backend-for-triton"),
        (
            "site_both_xpu",
            [("triton", "3.2.0"), ("pytorch-triton-xpu", "3.9.1")],
            "xpu",
            "3.9.1",
            "pytorch-triton-xpu",
        ),
        (
            "site_both_cuda",
            [("triton", "3.2.0"), ("pytorch-triton-xpu", "3.9.1")],
            "cuda",
            "3.2.0",
            "triton",
        ),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    for folder, dists, backend_kind, exp_ver, exp_pkg in cases:
        site_dir = tmp_path / folder
        for dist_name, dist_ver in dists:
            _write_dist_metadata(site_dir, dist_name, dist_ver)
        with monkeypatch.context() as mp:
            mp.syspath_prepend(str(site_dir))
            ok, ver, pkg = doctor._probe_triton_meta(backend_kind)
            assert (ok, ver, pkg) == (True, exp_ver, exp_pkg)
            rep = doctor.run_doctor(cpu_only=True)
            raw = json.dumps(rep)
            assert rep["environment"]["triton_available"] is True
            assert rep["environment"]["triton_version"] is not None
            assert str(Path.home()) not in raw
            assert "site-packages" not in raw
