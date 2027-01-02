# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_symmetric_syrk_and_buffer_reuse, test_muon_bucket_syrk_and_xpu_probe, test_muon_streaming_buckets_and_memory, test_muon_ortho_and_zero3_partition)."""
from __future__ import annotations

# --- consolidated from test_symmetric_syrk_and_buffer_reuse.py ---
import os
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_ortho import (
    DEFAULT_MAX_BUCKET_BATCH,
    POLAR_EXPRESS_COEFFS,
    batched_polar_express_3d,
    build_ortho_buckets,
    build_ortho_spec_buckets,
    probe_groups_free_vram_bytes,
)
from zipsr_adamw.integrations.muon_ortho_tight import (
    pe_loop_reuse_gram0,
    pe_loop_tight_gram0,
    schatten4_prenorm_and_gram0,
    streaming_frobenius_norm,
)
from zipsr_adamw.integrations.muon_syrk_triton import (
    SYRK_CROSSOVER_MIN_S_BY_FAMILY,
    decode_upper_tile,
    pack_varlen_syrk_descriptors,
    resolve_syrk_mode,
    should_use_triton_syrk,
    syrk_gram,
    syrk_ref_symmetric,
    upper_triangle_tile_count,
    zipsr_syrk_batched_varlen,
)
from zipsr_adamw.runtime.memory_bounds import GIB, MIB

SEED_BASE = 4201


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


class _PtrTensorProxy:
    def __init__(self, ptr: int, shape: tuple[int, int]) -> None:
        self._ptr = ptr
        self.shape = shape
        self.ndim = 2
        self.device = torch.device("cpu")
        self.dtype = torch.bfloat16

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self.shape[0] * self.shape[1]

    def element_size(self) -> int:
        return 2

    def storage_offset(self) -> int:
        return 0

    def untyped_storage(self) -> _PtrTensorProxy:
        return self


def test_decode_upper_tile_exhaustive_and_bounds() -> None:
    for n_tiles in range(1, 65):
        total = upper_triangle_tile_count(n_tiles)
        assert total == (n_tiles * (n_tiles + 1)) // 2
        seen: list[tuple[int, int]] = [decode_upper_tile(i, n_tiles) for i in range(total)]
        expected = [(r, c) for r in range(n_tiles) for c in range(r, n_tiles)]
        assert seen == expected
        assert len(set(seen)) == total
    with pytest.raises(ValueError, match="n_tiles"):
        decode_upper_tile(0, 0)
    with pytest.raises(ValueError, match="out of range"):
        decode_upper_tile(6, 3)
    with pytest.raises(ValueError, match="out of range"):
        decode_upper_tile(-1, 3)


def test_syrk_symmetry_polar_express_gate_and_varlen_high_bit_ptrs() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE)
    for tall in (False, True):
        shape = (2, 128, 64) if tall else (2, 64, 128)
        x = torch.randn(shape, generator=gen, dtype=torch.float32)
        g_sym = syrk_ref_symmetric(x, tall=tall)
        assert torch.equal(g_sym, g_sym.transpose(-1, -2))
        g_api = syrk_gram(x, tall=tall, mode="syrk")
        assert torch.equal(g_api, g_api.transpose(-1, -2))
        assert torch.allclose(g_api, g_sym, atol=0.0, rtol=0.0)

    x_pe = torch.randn(2, 64, 96, generator=gen, dtype=torch.float32)
    out_pe = batched_polar_express_3d(
        x_pe, ortho_method="polar_express", variant="smooth_knee_8bit_1p02", steps=5, work_dtype=torch.float32
    )
    for b in range(2):
        gram = out_pe[b] @ out_pe[b].T
        err = float(torch.linalg.matrix_norm(gram - torch.eye(64), ord=2).item())
        assert err <= 0.25, f"batch={b} ortho spectral err={err:.4f} > 0.25"

    with _env_override(ZIPSR_MUON_SYRK_MODE="matmul"):
        assert resolve_syrk_mode() == "matmul"
        assert should_use_triton_syrk(x_pe, mode=None, force_available=True, device_family="xpu") is False
    with _env_override(ZIPSR_MUON_SYRK_MODE="syrk"):
        assert resolve_syrk_mode() == "syrk"
        assert should_use_triton_syrk(x_pe, mode=None, force_available=True, device_family="xpu") is True
    with _env_override(ZIPSR_MUON_SYRK_MODE="auto"):
        mid_cuda = torch.empty((1, 1024, 128), dtype=torch.bfloat16)
        big_cuda = torch.empty((1, 2048, 128), dtype=torch.bfloat16)
        assert SYRK_CROSSOVER_MIN_S_BY_FAMILY["xpu"] == (1 << 30)
        assert SYRK_CROSSOVER_MIN_S_BY_FAMILY["xpu"] > SYRK_CROSSOVER_MIN_S_BY_FAMILY["cuda"]
        assert should_use_triton_syrk(x_pe, force_available=True, device_family="cuda") is False
        assert should_use_triton_syrk(mid_cuda, force_available=True, device_family="cuda") is False
        assert should_use_triton_syrk(big_cuda, force_available=True, device_family="cuda") is True
        ffn_wide = torch.empty((1, 4096, 14336), dtype=torch.bfloat16, device="meta")
        ffn_tall = torch.empty((1, 14336, 4096), dtype=torch.bfloat16, device="meta")
        sq_4k = torch.empty((1, 4096, 4096), dtype=torch.bfloat16, device="meta")
        assert should_use_triton_syrk(ffn_wide, tall=False, force_available=True, device_family="cuda") is False
        assert should_use_triton_syrk(ffn_tall, tall=True, force_available=True, device_family="cuda") is False
        assert should_use_triton_syrk(sq_4k, tall=False, force_available=True, device_family="cuda") is True
        assert should_use_triton_syrk(ffn_wide, tall=False, force_available=True, device_family="rocm") is True
        assert should_use_triton_syrk(torch.empty((1, 512, 128), dtype=torch.bfloat16), force_available=True, device_family="xpu") is False
        assert should_use_triton_syrk(sq_4k, tall=False, force_available=True, device_family="xpu") is False
        assert should_use_triton_syrk(sq_4k, tall=False, mode="syrk", force_available=True, device_family="xpu") is True
    with pytest.raises(ValueError, match="ZIPSR_MUON_SYRK_MODE"):
        resolve_syrk_mode("invalid_mode")

    hi_x = _PtrTensorProxy(0xFF00FFFFFFC00000, (128, 64))
    hi_g = _PtrTensorProxy(0xFF00FFFFFFD00000, (128, 128))
    desc = pack_varlen_syrk_descriptors([hi_x], [hi_g], tall=False)  # type: ignore[list-item]
    assert desc["x_ptrs_i64"].dtype == torch.int64
    assert int(desc["x_ptrs_i64"].item()) < 0
    assert (int(desc["x_ptrs_i64"].item()) & 0xFFFFFFFFFFFFFFFF) == 0xFF00FFFFFFC00000
    assert int(desc["tile_prefix"][-1].item()) == upper_triangle_tile_count(2)

    m0 = torch.randn(48, 80, generator=gen, dtype=torch.bfloat16)
    m1 = torch.randn(96, 64, generator=gen, dtype=torch.bfloat16)
    res_vl = zipsr_syrk_batched_varlen([m0, m1], tall=False)
    for g_vl in res_vl:
        assert torch.equal(g_vl, g_vl.transpose(-1, -2))


def test_four_step_buffer_reuse_aliasing_guard_and_aurora_opnorm() -> None:
    gen = torch.Generator().manual_seed(SEED_BASE + 1)
    coeffs = POLAR_EXPRESS_COEFFS["nanochat_prebaked_1p02"]
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn(3, 32, 64, generator=gen, dtype=dt)
        x_orig = x.clone()
        frob_stream = streaming_frobenius_norm(x)
        frob_ref = x.to(torch.float32).norm(dim=(-2, -1), keepdim=True)
        assert torch.allclose(frob_stream, frob_ref, atol=1e-2 if dt == torch.bfloat16 else 1e-5, rtol=1e-2)

        x0_ref, g0_ref = schatten4_prenorm_and_gram0(x, dt, is_pe=True)
        y_ref = pe_loop_tight_gram0(x0_ref, g0_ref, coeffs, dt)

        buf_x = torch.empty_like(x)
        buf_tmp = torch.empty_like(x)
        buf_g = torch.empty((3, 32, 32), dtype=dt)
        buf_b = torch.empty((3, 32, 32), dtype=dt)
        x0_r, g0_r = schatten4_prenorm_and_gram0(x, dt, is_pe=True, buf_x=buf_x, buf_g=buf_g)
        y_reuse = pe_loop_reuse_gram0(x0_r, g0_r, coeffs, dt, buf_tmp=buf_tmp, buf_g=buf_g, buf_b=buf_b)
        assert torch.equal(x, x_orig)
        diff = (y_reuse.float() - y_ref.float()).abs()
        if dt == torch.float32:
            assert float(diff.max().item()) <= 1e-4
        else:
            assert float(diff.mean().item()) <= 1e-2
            assert float(diff.max().item()) <= 8e-2
            # Verify BF16 ping-pong reuse stays numerically orthogonal within nanochat_prebaked_1p02 margin.
            for b_idx in range(3):
                spec_err = float(torch.linalg.matrix_norm(y_reuse[b_idx].float() @ y_reuse[b_idx].float().T - torch.eye(32), ord=2).item())
                ref_err = float(torch.linalg.matrix_norm(y_ref[b_idx].float() @ y_ref[b_idx].float().T - torch.eye(32), ord=2).item())
                assert abs(spec_err - ref_err) <= 0.05

    # Non-aliasing negative controls for both (buf_x, buf_tmp) and (buf_g, buf_b).
    bx = torch.randn(2, 16, 32, dtype=torch.float32)
    bg = torch.randn(2, 16, 16, dtype=torch.float32)
    with pytest.raises(ValueError, match="alias"):
        pe_loop_reuse_gram0(bx, bg, coeffs, torch.float32, buf_tmp=bx)
    with pytest.raises(ValueError, match="alias"):
        pe_loop_reuse_gram0(bx, bg, coeffs, torch.float32, buf_g=bg, buf_b=bg)
    with pytest.raises(ValueError, match="alias"):
        syrk_ref_symmetric(bx, out=bx[:, :, :16])

    # Aurora stage-2 opnorm guard stays finite and keeps spectral norm bounded without second Frobenius norm.
    xa = torch.randn(2, 32, 64, generator=gen, dtype=torch.float32)
    xa[:, 0, :] *= 10.0
    xa[:, 1, :] = 0.0
    ya = batched_polar_express_3d(xa, ortho_method="polar_express", steps=5, work_dtype=torch.float32, ortho_precond="aurora_diag")
    assert bool(torch.isfinite(ya).all().item())
    assert float(torch.linalg.matrix_norm(ya[0], ord=2).item()) <= 1.25


def test_bucket_batch_64_free_vram_plumbing_and_muon_step() -> None:
    assert DEFAULT_MAX_BUCKET_BATCH == 64
    ps = [torch.randn(64, 64, dtype=torch.bfloat16) for _ in range(40)]
    chunks_free = build_ortho_buckets(
        [(p, p) for p in ps],
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        steps=5,
        work_dtype=torch.bfloat16,
        max_bucket_bytes="auto",
        max_batch=64,
        free_vram_bytes=40 * GIB,
    )
    assert len(chunks_free) == 1 and len(chunks_free[0]) == 40
    specs = [({"ns_steps": 5}, i, p, p, 0.02, 0.0, 0.95, True) for i, p in enumerate(ps)]
    spec_chunks = build_ortho_spec_buckets(
        specs,
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        work_dtype=torch.bfloat16,
        max_bucket_bytes="auto",
        max_batch=64,
        free_vram_bytes=10 * GIB,
    )
    assert len(spec_chunks) == 1 and len(spec_chunks[0]) == 40
    assert probe_groups_free_vram_bytes([{"params": ps[:1]}]) is None

    # Verify explicit small cap still splits correctly and byte cap scales with free_vram_bytes.
    big_ps = [torch.randn(2048, 2048, dtype=torch.bfloat16) for _ in range(20)]
    tight_c = build_ortho_buckets(
        [(p, p) for p in big_ps], ortho_method="polar_express", variant="nanochat_prebaked_1p02",
        steps=5, work_dtype=torch.bfloat16, max_bucket_bytes="auto", max_batch=64, free_vram_bytes=10 * GIB,
    )
    wide_c = build_ortho_buckets(
        [(p, p) for p in big_ps], ortho_method="polar_express", variant="nanochat_prebaked_1p02",
        steps=5, work_dtype=torch.bfloat16, max_bucket_bytes="auto", max_batch=64, free_vram_bytes=115 * GIB,
    )
    assert len(tight_c[0]) == (128 * MIB) // (2048 * 2048 * 2) == 16
    assert len(wide_c[0]) == 20

    torch.manual_seed(SEED_BASE + 2)
    net = nn.Sequential(nn.Linear(64, 128, bias=False), nn.Linear(64, 128, bias=False))
    opt = MuonWithZipSRAux(
        net, muon_momentum_mode="int8_block128", muon_weight_mode="bf16_sr",
        ortho_method="polar_express", use_triton=False,
    )
    for p in net.parameters():
        p.grad = torch.randn_like(p) * 0.05
    opt.step()
    assert all(bool(torch.isfinite(p).all().item()) for p in net.parameters())

# --- consolidated from test_muon_bucket_syrk_and_xpu_probe.py ---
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

_BUCKET_SEED_BASE = 42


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
    torch.manual_seed(_BUCKET_SEED_BASE)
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

    gen = torch.Generator().manual_seed(_BUCKET_SEED_BASE)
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

# --- consolidated from test_muon_streaming_buckets_and_memory.py ---
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.grad_source import resolve_param_grad
from zipsr_adamw.core.primitives import unwrap_local
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.runtime.memory_planner import ModelMemorySpec, TensorMemoryEntry, plan_memory


class _MultiBlockNet(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 64)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(64, 128, bias=False).to(dtype=dtype),
                    nn.Linear(128, 64, bias=False).to(dtype=dtype),
                )
                for _ in range(4)
            ]
        )
        self.norm = nn.LayerNorm(64)


def _assign_grads(model: nn.Module, seed: int, *, use_main_grad: bool = False) -> None:
    gen = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        g = (torch.randn(p.shape, generator=gen) * 0.05).to(dtype=p.dtype)
        if use_main_grad:
            p.main_grad = g  # type: ignore[attr-defined]
            p.grad = None
        else:
            p.grad = g


@torch.no_grad()
def _run_legacy_full_materialized_step(opt: MuonWithZipSRAux) -> None:
    prepared: list[tuple[Any, ...]] = []
    for g in opt._muon_groups:
        lr, wd = float(g["lr"]), float(g.get("weight_decay", 0.0))
        mom, nesterov = float(g.get("momentum", 0.95)), bool(g.get("nesterov", True))
        for idx, p in enumerate(g["params"]):
            grad = resolve_param_grad(p, use_main_grad=opt.use_main_grad)
            if grad is None or (lr == 0.0 and wd == 0.0):
                continue
            p_loc, g_loc = unwrap_local(p), unwrap_local(grad.detach())
            eff_lr = opt._compute_eff_lr(lr, int(p.shape[0]), int(p.shape[1]))
            upd_in, step_num = (
                opt._prepare_int8_momentum(p, g_loc, mom, nesterov)
                if opt.muon_momentum_mode == "int8_block128"
                else opt._prepare_fp32_momentum(p, g_loc, mom, nesterov)
            )
            prepared.append((g, idx, p, p_loc, upd_in, step_num, lr, wd, eff_lr))
    opt._asm.begin_step(opt._muon_groups, prepared)
    prepared = opt._ortho_and_normuon(prepared)
    opt._asm.zero_written_slots(prepared)
    for item in prepared:
        opt._writeback_entry(*item)
    opt._asm.sync_all_reduce()
    if opt.aux_optimizer is not None:
        opt.aux_optimizer.step()


@pytest.mark.parametrize("ortho_method", ["polar_express", "ns5"])
@pytest.mark.parametrize("momentum_mode", ["int8_block128", "fp32"])
@pytest.mark.parametrize("use_asm", [False, True])
def test_streaming_buckets_bit_exact_with_full_materialized_ref(
    ortho_method: str, momentum_mode: str, use_asm: bool
) -> None:
    torch.manual_seed(17)
    m_ref, m_big, m_stream = _MultiBlockNet(), _MultiBlockNet(), _MultiBlockNet()
    m_big.load_state_dict(m_ref.state_dict())
    m_stream.load_state_dict(m_ref.state_dict())

    kw = dict(
        muon_lr=0.02,
        aux_lr=1e-3,
        muon_momentum_mode=momentum_mode,
        muon_weight_mode="bf16_sr",
        ortho_method=ortho_method,
        use_triton=False,
    )
    opt_ref = MuonWithZipSRAux(m_ref, max_ortho_bucket_bytes=16 * 1024, max_ortho_batch=2, **kw)
    opt_big = MuonWithZipSRAux(m_big, max_ortho_bucket_bytes=128 * 1024 * 1024, max_ortho_batch=16, **kw)
    opt_str = MuonWithZipSRAux(m_stream, max_ortho_bucket_bytes=16 * 1024, max_ortho_batch=2, **kw)
    if use_asm:
        for opt in (opt_ref, opt_big, opt_str):
            opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)

    for step_idx in range(3):
        seed = 100 + step_idx
        for m in (m_ref, m_big, m_stream):
            _assign_grads(m, seed)
        _run_legacy_full_materialized_step(opt_ref)
        opt_big.step()
        opt_str.step()

    for (_, pr), (_, pb), (_, ps) in zip(
        m_ref.named_parameters(), m_big.named_parameters(), m_stream.named_parameters(), strict=True
    ):
        assert torch.equal(pr, ps)
        if ortho_method == "ns5":
            assert torch.equal(pb, ps)


def test_streaming_asm_single_all_reduce_and_step_num_per_step() -> None:
    torch.manual_seed(29)
    net = _MultiBlockNet()
    opt = MuonWithZipSRAux(
        net,
        muon_lr=0.02,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        ortho_method="polar_express",
        max_ortho_bucket_bytes=16 * 1024,
        max_ortho_batch=1,
        use_triton=False,
    )
    opt.configure_asm("asm_const", theta_peak=0.01, lr_peak=0.02)
    sync_calls = 0
    orig_sync = opt._asm.sync_all_reduce

    def _counted_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1
        orig_sync()

    opt._asm.sync_all_reduce = _counted_sync  # type: ignore[method-assign]

    bucket_calls = 0
    orig_bucket = opt._step_muon_bucket

    def _counted_bucket(chunk: list[tuple[Any, ...]]) -> None:
        nonlocal bucket_calls
        bucket_calls += 1
        orig_bucket(chunk)

    opt._step_muon_bucket = _counted_bucket  # type: ignore[method-assign]

    # Step 1 (cold start): refresh_stale syncs once + final sync once; step_num == 1.
    _assign_grads(net, 201)
    opt.step()
    assert bucket_calls == 8
    assert opt._asm.step_num == 1
    assert sync_calls == 2

    # Warm steps: strictly 1 all_reduce and +1 step_num despite 8 streaming buckets.
    for s in (2, 3):
        sync_calls = 0
        bucket_calls = 0
        _assign_grads(net, 200 + s)
        opt.step()
        assert bucket_calls == 8
        assert opt._asm.step_num == s
        assert sync_calls == 1


def test_free_grad_in_step_default_and_use_main_grad_exemption() -> None:
    torch.manual_seed(37)
    m_def, m_free, m_mg = _MultiBlockNet(), _MultiBlockNet(), _MultiBlockNet()
    m_free.load_state_dict(m_def.state_dict())
    m_mg.load_state_dict(m_def.state_dict())

    opt_def = MuonWithZipSRAux(m_def, muon_lr=0.02, muon_weight_mode="bf16_sr", use_triton=False)
    opt_free = MuonWithZipSRAux(
        m_free,
        muon_lr=0.02,
        muon_weight_mode="bf16_sr",
        use_triton=False,
        aux_kwargs={"free_grad_in_step": True},
    )
    opt_mg = MuonWithZipSRAux(
        m_mg,
        muon_lr=0.02,
        muon_weight_mode="bf16_sr",
        use_triton=False,
        aux_kwargs={"use_main_grad": True, "free_grad_in_step": True},
    )
    assert opt_def.free_grad_in_step is False
    assert opt_free.free_grad_in_step is True
    assert opt_mg.use_main_grad is True and opt_mg.free_grad_in_step is True

    _assign_grads(m_def, 301)
    _assign_grads(m_free, 301)
    _assign_grads(m_mg, 301, use_main_grad=True)
    mg_saved = {id(p): p.main_grad.clone() for p in m_mg.parameters()}  # type: ignore[attr-defined]

    opt_def.step()
    opt_free.step()
    opt_mg.step()

    muon_ids_def = {id(p) for g in opt_def._muon_groups for p in g["params"]}
    muon_ids_free = {id(p) for g in opt_free._muon_groups for p in g["params"]}
    muon_ids_mg = {id(p) for g in opt_mg._muon_groups for p in g["params"]}
    assert all(p.grad is not None for p in m_def.parameters() if id(p) in muon_ids_def)
    assert all(p.grad is None for p in m_free.parameters() if id(p) in muon_ids_free)
    for p in m_mg.parameters():
        if id(p) in muon_ids_mg:
            assert p.main_grad is not None and torch.equal(p.main_grad, mg_saved[id(p)])  # type: ignore[attr-defined]
            assert p.grad is None

    for (_, pd), (_, pf), (_, pm) in zip(
        m_def.named_parameters(), m_free.named_parameters(), m_mg.named_parameters(), strict=True
    ):
        assert torch.equal(pd, pf)
        assert torch.equal(pd, pm)

    with pytest.raises(TypeError, match="free_grad_in_step"):
        MuonWithZipSRAux(_MultiBlockNet(), aux_kwargs={"free_grad_in_step": "yes"}, use_triton=False)


def test_plan_memory_muon_streaming_transient_estimate_capped() -> None:
    # ~6.25B 2D trunk params (32 layers * ~195.3M params) -> ~12.5 GiB full BF16 buffer
    entries = [
        TensorMemoryEntry("model.embed_tokens.weight", (128256, 4096), "bfloat16", "emb"),
    ]
    for i in range(32):
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.mlp.gate_proj.weight", (14336, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        )
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.mlp.up_proj.weight", (14336, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        )
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.mlp.down_proj.weight", (4096, 14336), "bfloat16", "trunk_2d", layer_idx=i)
        )
        entries.append(
            TensorMemoryEntry(f"model.layers.{i}.self_attn.q_proj.weight", (4096, 4096), "bfloat16", "trunk_2d", layer_idx=i)
        )
    spec_7b = ModelMemorySpec(entries=tuple(entries), num_layers=32, hidden_size=4096, vocab_size=128256, label="7b")
    plan_def = plan_memory(spec_7b, optimizer="muon", muon_momentum_mode="int8_block128", muon_scale_dtype="e8m0")
    assert plan_def.breakdown["muon_ortho_transient"] == 128 * 1024 * 1024
    assert plan_def.breakdown["muon_ortho_transient"] <= 0.25 * (1024**3)

    plan_256 = plan_memory(
        spec_7b, optimizer="muon", muon_momentum_mode="int8_block128", max_ortho_bucket_bytes=256 * 1024 * 1024
    )
    assert plan_256.breakdown["muon_ortho_transient"] == 256 * 1024 * 1024

    # Tiny model uses total_2d_bf16_bytes (< bucket cap).
    tiny_spec = ModelMemorySpec(
        entries=(TensorMemoryEntry("layers.0.proj.weight", (64, 128), "bfloat16", "trunk_2d", layer_idx=0),),
        num_layers=1, hidden_size=128, vocab_size=32, label="tiny",
    )
    plan_tiny = plan_memory(tiny_spec, optimizer="muon")
    assert plan_tiny.breakdown["muon_ortho_transient"] == 64 * 128 * 2

# --- consolidated from test_muon_ortho_and_zero3_partition.py ---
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
