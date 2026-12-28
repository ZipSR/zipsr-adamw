# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""GPU 0-bit parity tests for Wave 1B/1C Triton kernels (skip-store, bitmap, Kahan, FSDP2, UE8M0)."""

from __future__ import annotations

import ctypes
import hashlib

import pytest
import torch

from zipsr_adamw.kernels.backend import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.epilogue_delta_ema import DeltaBuffers, launch_zipsr_delta_epilogue_step
from zipsr_adamw.kernels.triton_v3 import launch_zipsr_single_step
from zipsr_adamw.quant import (
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    pack_uint4,
)
from zipsr_adamw.sync.delta_math import extract_dirty_block_ids_from_bitmap, reset_dirty_bitmap

pytestmark = pytest.mark.skipif(
    not (TRITON_ZIPSR_AVAILABLE and torch.cuda.is_available()),
    reason="Triton GPU backend unavailable",
)


def _sha256(t: torch.Tensor) -> str:
    c = t.detach().cpu().contiguous()
    return hashlib.sha256(ctypes.string_at(c.data_ptr(), c.numel() * c.element_size())).hexdigest()


def _mk_state(n_el: int, dev: torch.device) -> dict[str, torch.Tensor]:
    nb = n_el // 128
    return {
        "m_q": pack_uint4(torch.full((nb, 128), 7, dtype=torch.uint8)).to(dev),
        "v_q": pack_uint4(torch.zeros((nb, 128), dtype=torch.uint8)).to(dev),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=dev),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=dev),
    }


def _dirty_ref(before: torch.Tensor, after: torch.Tensor) -> list[int]:
    dt = torch.int32 if before.element_size() == 4 else torch.int16
    b = before.detach().cpu().reshape(-1).view(dt).view(-1, 128)
    a = after.detach().cpu().reshape(-1).view(dt).view(-1, 128)
    return torch.nonzero((a != b).any(dim=1), as_tuple=False).reshape(-1).tolist()


@pytest.mark.parametrize(
    ("mode", "dtype"),
    [
        (WEIGHT_MODE_FP32_MASTER, torch.float32),
        (WEIGHT_MODE_BF16_SR_NOECO, torch.bfloat16),
        (WEIGHT_MODE_BF16_INT8_KAHAN, torch.bfloat16),
        (WEIGHT_MODE_BF16_RTN_ECO050, torch.bfloat16),
    ],
)
def test_gpu_zero_dirty_skip_10step_0bit_and_bitmap(mode: int, dtype: torch.dtype) -> None:
    dev = torch.device("cuda")
    n_blk = 37
    n_el = n_blk * 128
    gen = torch.Generator().manual_seed(1337 + mode)
    p0 = torch.randn(n_el, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
    p_ref, p_skip = p0.clone(), p0.clone()
    st_ref, st_skip = _mk_state(n_el, dev), _mk_state(n_el, dev)
    k_ref = torch.zeros(n_el, dtype=torch.int8, device=dev) if mode == WEIGHT_MODE_BF16_INT8_KAHAN else None
    k_skip = k_ref.clone() if k_ref is not None else None
    bm = torch.zeros((n_blk + 31) // 32, dtype=torch.uint32, device=dev)
    for step in range(1, 11):
        g_cpu = torch.randn(n_el, generator=gen, dtype=torch.float32) * (1e-4 if step % 2 else 1e-2)
        if step % 3 == 0:
            g_cpu[: 4 * 128].zero_()
        g = g_cpu.to(device=dev, dtype=dtype)
        lr = 1e-4 if step % 2 else 5e-3
        bc1 = 1.0 - 0.9**step
        bc2 = 1.0 - 0.999**step
        w_before = p_skip.clone()
        reset_dirty_bitmap(bm)
        common = dict(
            lr=lr, beta1=0.9, beta2=0.999, inv_bc1=1.0 / bc1, bc1=bc1, inv_sqrt_bc2=bc2**-0.5,
            eps=1e-8, weight_decay=0.0, eco_ef_gain=0.5, eco_ef_cap=0.15, base_seed=42,
            step_counter=step, is_first_step=(step == 1), weight_mode=mode, use_cautious=True,
        )
        launch_zipsr_single_step(p_ref, g, st_ref["m_q"], st_ref["m_scale"], st_ref["v_q"], st_ref["v_scale"], k_ref, in_place_donated=True, skip_zero_dirty_store=False, **common)
        launch_zipsr_single_step(p_skip, g, st_skip["m_q"], st_skip["m_scale"], st_skip["v_q"], st_skip["v_scale"], k_skip, in_place_donated=True, skip_zero_dirty_store=True, dirty_bitmap=bm, **common)
        torch.cuda.synchronize()
        assert _sha256(p_ref) == _sha256(p_skip)
        for key in ("m_q", "v_q", "m_scale", "v_scale"):
            assert _sha256(st_ref[key]) == _sha256(st_skip[key])
        if k_ref is not None and k_skip is not None:
            assert _sha256(k_ref) == _sha256(k_skip)
        assert extract_dirty_block_ids_from_bitmap(bm, n_blk).cpu().tolist() == _dirty_ref(w_before, p_skip)


def test_gpu_fsdp2_global_offset_and_epilogue4_bitmap_and_kahan_clean_p() -> None:
    dev = torch.device("cuda")
    # 1. FSDP2 rank0 + rank1 concat == single-GPU 0-bit parity.
    n_tot, half = 512, 256
    gen = torch.Generator().manual_seed(999)
    w_all = torch.randn(n_tot, generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    g_all = (torch.randn(n_tot, generator=gen, dtype=torch.float32) * 1e-2).to(device=dev, dtype=torch.bfloat16)
    pf, p0, p1 = w_all.clone(), w_all[:half].clone(), w_all[half:].clone()
    sf, s0, s1 = _mk_state(n_tot, dev), _mk_state(half, dev), _mk_state(half, dev)
    kw = dict(lr=1e-2, beta1=0.9, beta2=0.999, inv_bc1=10.0, bc1=0.1, inv_sqrt_bc2=(0.001**-0.5), eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=777, step_counter=1, is_first_step=True, weight_mode=WEIGHT_MODE_BF16_SR_NOECO)
    launch_zipsr_single_step(pf, g_all, sf["m_q"], sf["m_scale"], sf["v_q"], sf["v_scale"], None, global_elem_offset=0, **kw)
    launch_zipsr_single_step(p0, g_all[:half], s0["m_q"], s0["m_scale"], s0["v_q"], s0["v_scale"], None, global_elem_offset=0, **kw)
    launch_zipsr_single_step(p1, g_all[half:], s1["m_q"], s1["m_scale"], s1["v_q"], s1["v_scale"], None, global_elem_offset=half, **kw)
    torch.cuda.synchronize()
    assert _sha256(pf) == _sha256(torch.cat([p0, p1], dim=0))
    for k in ("m_q", "v_q", "m_scale", "v_scale"):
        assert _sha256(sf[k]) == _sha256(torch.cat([s0[k], s1[k]], dim=0))

    # 2. Kahan sub-ULP updates k_blk even when p_blk is clean (GPU kernel).
    pk = torch.ones(256, dtype=torch.bfloat16, device=dev)
    gk = torch.full((256,), 1e-2, dtype=torch.bfloat16, device=dev)
    sk = _mk_state(256, dev)
    kk = torch.zeros(256, dtype=torch.int8, device=dev)
    bmk = torch.zeros(1, dtype=torch.uint32, device=dev)
    launch_zipsr_single_step(
        pk, gk, sk["m_q"], sk["m_scale"], sk["v_q"], sk["v_scale"], kk,
        lr=1e-4, beta1=0.9, beta2=0.999, inv_bc1=10.0, bc1=0.1, inv_sqrt_bc2=(0.001**-0.5),
        eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=7,
        step_counter=1, is_first_step=True, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN,
        in_place_donated=True, skip_zero_dirty_store=True, dirty_bitmap=bmk,
    )
    torch.cuda.synchronize()
    assert torch.equal(pk.cpu(), torch.ones(256, dtype=torch.bfloat16))
    assert extract_dirty_block_ids_from_bitmap(bmk, 2).numel() == 0
    assert bool((kk.cpu() != 0).any().item())

    # 3. EPILOGUE=4 + dirty_bitmap block alignment on GPU.
    pe = torch.ones(256, dtype=torch.bfloat16, device=dev)
    ge = torch.zeros(256, dtype=torch.bfloat16, device=dev)
    ge[128:] = 0.25
    se: dict[str, object] = {**_mk_state(256, dev), "step": 0}
    db = DeltaBuffers(
        idx_i32=torch.zeros(256, dtype=torch.int32, device=dev),
        val_u16=torch.zeros(256, dtype=torch.uint16, device=dev),
        cursor_i32=torch.zeros(1, dtype=torch.int32, device=dev),
        overflow_i32=torch.zeros(1, dtype=torch.int32, device=dev),
        max_entries=256,
    )
    bme = torch.zeros(1, dtype=torch.uint32, device=dev)
    be = launch_zipsr_delta_epilogue_step(
        pe, ge, se, db, lr=1e-2, use_triton=True, in_place_donated=True,
        skip_zero_dirty_store=True, dirty_bitmap=bme,
    )
    torch.cuda.synchronize()
    assert be == "triton"
    cnt = int(db.cursor_i32.item())
    ep4_blocks = sorted({int(x) // 128 for x in db.idx_i32[:cnt].cpu().tolist()})
    assert extract_dirty_block_ids_from_bitmap(bme, 2).cpu().tolist() == ep4_blocks == [1]
