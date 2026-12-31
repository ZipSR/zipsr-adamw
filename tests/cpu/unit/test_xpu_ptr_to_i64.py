# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Regression tests for folding unsigned 64-bit device pointers (>= 2^63) to int64."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch

from zipsr_adamw.kernels import dispatch_mt, epilogue_delta_ema

_U64_MASK = (1 << 64) - 1
_HIGH_USM_PTR = 0xFF00FFFFFFC00000
_HIGH_USM_I64 = -71776119065411584


class _PtrTensorProxy:
    """Minimal tensor proxy returning an arbitrary unsigned 64-bit data_ptr()."""

    def __init__(self, real: torch.Tensor, fake_ptr: int) -> None:
        self._real = real
        self._fake_ptr = int(fake_ptr)

    @property
    def device(self) -> torch.device:
        return self._real.device

    @property
    def dtype(self) -> torch.dtype:
        return self._real.dtype

    def data_ptr(self) -> int:
        return self._fake_ptr


def _u64(val: int | torch.Tensor) -> int:
    return int(val.item() if isinstance(val, torch.Tensor) else val) & _U64_MASK


def test_ptr_to_i64_folding_and_bounds() -> None:
    for fn in (dispatch_mt._ptr_to_i64, epilogue_delta_ema._ptr_to_i64):
        got = fn(_HIGH_USM_PTR)
        assert got == _HIGH_USM_I64
        assert (got & _U64_MASK) == _HIGH_USM_PTR
        t = torch.tensor([got], dtype=torch.int64)
        assert _u64(t[0]) == _HIGH_USM_PTR
        assert fn(0) == 0
        assert fn((1 << 63) - 1) == (1 << 63) - 1
        assert fn(1 << 63) == -(1 << 63)
        assert (fn(1 << 63) & _U64_MASK) == (1 << 63)
        assert fn(_U64_MASK) == -1
        assert (fn(_U64_MASK) & _U64_MASK) == _U64_MASK


def test_build_or_get_mt_bucket_high_bit_ptrs() -> None:
    base = 0xFF00FFFFFFC00000
    f32 = torch.zeros(4, dtype=torch.float32)
    bf16 = torch.zeros(4, dtype=torch.bfloat16)
    u8 = torch.zeros(4, dtype=torch.uint8)
    i8 = torch.zeros(4, dtype=torch.int8)
    i64s = torch.zeros(1, dtype=torch.int64)

    def _mk_item(idx: int, *, g_ptr: int, with_kahan: bool, with_step: bool) -> dict[str, Any]:
        off = idx * 0x1000
        return {
            "p_local": _PtrTensorProxy(bf16, base + off + 0x100),
            "g_local": _PtrTensorProxy(bf16, g_ptr),
            "m_q": _PtrTensorProxy(u8, base + off + 0x200),
            "m_scale": _PtrTensorProxy(f32, base + off + 0x300),
            "v_q": _PtrTensorProxy(u8, base + off + 0x400),
            "v_scale": _PtrTensorProxy(f32, base + off + 0x500),
            "kahan": _PtrTensorProxy(i8, base + off + 0x600) if with_kahan else None,
            "step_t": _PtrTensorProxy(i64s, base + off + 0x700) if with_step else None,
            "n_blk": 1,
            "wd": 0.01,
            "seed_i64": 42,
            "capturable": with_step,
        }

    # (a) Initial build with kahan non-None & None + capturable=True step_ptrs
    g0, g1 = base + 0x8000, base + 0x9000
    items = [
        _mk_item(0, g_ptr=g0, with_kahan=True, with_step=True),
        _mk_item(1, g_ptr=g1, with_kahan=False, with_step=True),
    ]
    cache: OrderedDict[Any, Any] = OrderedDict()
    topo = ("cpu", torch.bfloat16, torch.bfloat16, True, 2)
    bucket, is_new = dispatch_mt.build_or_get_mt_bucket(cache, 8, topo, items, blocks_per_program=1)
    assert is_new is True
    assert bucket["last_g_sig"] == (g0, g1)
    assert all(p >= (1 << 63) for p in bucket["last_g_sig"])
    assert bucket["static_sig"][0][0] == base + 0x100
    assert [_u64(x) for x in bucket["p_ptrs"]] == [base + 0x100, base + 0x1100]
    assert [_u64(x) for x in bucket["g_ptrs"]] == [g0, g1]
    assert [_u64(x) for x in bucket["mq_ptrs"]] == [base + 0x200, base + 0x1200]
    assert [_u64(x) for x in bucket["ms_ptrs"]] == [base + 0x300, base + 0x1300]
    assert [_u64(x) for x in bucket["vq_ptrs"]] == [base + 0x400, base + 0x1400]
    assert [_u64(x) for x in bucket["vs_ptrs"]] == [base + 0x500, base + 0x1500]
    assert [_u64(x) for x in bucket["kahan_ptrs"]] == [base + 0x600, 0]
    assert [_u64(x) for x in bucket["step_ptrs"]] == [base + 0x700, base + 0x1700]

    # (b) Cache hit with updated high-bit g_local.data_ptr() -> g_ptrs.copy_
    g0_new, g1_new = base + 0xA000, base + 0xB000
    items_hit = [
        _mk_item(0, g_ptr=g0_new, with_kahan=True, with_step=True),
        _mk_item(1, g_ptr=g1_new, with_kahan=False, with_step=True),
    ]
    bucket2, is_new2 = dispatch_mt.build_or_get_mt_bucket(
        cache, 8, topo, items_hit, blocks_per_program=1
    )
    assert is_new2 is False
    assert bucket2 is bucket
    assert bucket2["last_g_sig"] == (g0_new, g1_new)
    assert [_u64(x) for x in bucket2["g_ptrs"]] == [g0_new, g1_new]


def test_pack_delta_descriptor_high_bit_ptrs() -> None:
    base = 0xFF00FFFFFFC00000
    i32 = torch.zeros(4, dtype=torch.int32)
    u16 = torch.zeros(4, dtype=torch.uint16)
    u8 = torch.zeros(4, dtype=torch.uint8)
    bufs = epilogue_delta_ema.DeltaBuffers(
        idx_i32=_PtrTensorProxy(i32, base + 0x100),  # type: ignore[arg-type]
        val_u16=_PtrTensorProxy(u16, base + 0x200),  # type: ignore[arg-type]
        cursor_i32=_PtrTensorProxy(i32, base + 0x300),  # type: ignore[arg-type]
        overflow_i32=_PtrTensorProxy(i32, base + 0x400),  # type: ignore[arg-type]
        max_entries=12345,
    )
    bm = _PtrTensorProxy(u8, base + 0x500)
    desc = epilogue_delta_ema.pack_delta_descriptor(bufs, bm)  # type: ignore[arg-type]
    assert desc.dtype == torch.int64 and desc.shape == (6,)
    assert _u64(desc[0]) == base + 0x100
    assert _u64(desc[1]) == base + 0x200
    assert _u64(desc[2]) == base + 0x300
    assert _u64(desc[3]) == base + 0x400
    assert int(desc[4].item()) == 12345
    assert _u64(desc[5]) == base + 0x500

    desc_nobm = epilogue_delta_ema.pack_delta_descriptor(bufs, None)
    assert int(desc_nobm[4].item()) == 12345
    assert int(desc_nobm[5].item()) == 0


def test_spv_fp_fast_math_mode_mask_refinement() -> None:
    import importlib.util
    from pathlib import Path

    vf_path = Path(__file__).resolve().parents[3] / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("vf_spv_mask_test", str(vf_path))
    assert spec is not None and spec.loader is not None
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)

    assert vf._SPV_FORBIDDEN_FP_FAST_MATH_MASK == 0x2001E
    for ok_mask in (0x1, 0x10000, 0x10001):
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(fp_fast_math_mask=ok_mask), "ok.spv") == []
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(member_fast_math_mask=ok_mask), "okm.spv") == []
    for bad_mask in (0x2, 0x4, 0x8, 0x10, 0x20000, 0x10010):
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(fp_fast_math_mask=bad_mask), "bad.spv")
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(member_fast_math_mask=bad_mask), "badm.spv")
    ftz = vf._scan_spv_bytes(vf._build_synthetic_spv(denorm_ftz=True), "ftz.spv")
    assert any("4460" in h for h in ftz)


def test_verify_triton_formal_targets_include_subpackages() -> None:
    import importlib.util
    from pathlib import Path

    vf_path = Path(__file__).resolve().parents[3] / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("vf_targets_test", str(vf_path))
    assert spec is not None and spec.loader is not None
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)

    names = {p.name for p in vf._iter_triton_source_targets()}
    for required in (
        "block_step.py",
        "tile2d_step.py",
        "quant_helpers.py",
        "bridges_buckets.py",
        "dirty_requant_triton.py",
        "signed_delta_coalesce.py",
    ):
        assert required in names, f"Missing {required} in verify_triton_formal targets"
