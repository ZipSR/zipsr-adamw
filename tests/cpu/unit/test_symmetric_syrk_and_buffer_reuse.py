# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-mock CPU tests for upper-triangle symmetric SYRK, 4-step buffer reuse, and bucket VRAM plumbing."""
from __future__ import annotations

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
