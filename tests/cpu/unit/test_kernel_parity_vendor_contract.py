# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU cross-vendor parity invariant and strict 0-ULP contract tests."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import pytest
import torch
from tests.conftest import REPO_ROOT
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "kernel_parity"
EXPECTED_SUITES = (
    "triton_v3_single",
    "triton_v3_multitensor",
    "triton_moe3d",
    "triton_fp8_epilogue",
    "triton_target_ema",
    "emb_rowv",
)
CROSS_VENDOR_EXACT_SUITES = ("triton_fp8_epilogue", "emb_rowv")
_FP32_POS_NORMAL_MIN_BITS = 0x00800000
_FP32_POS_NORMAL_MAX_BITS = 0x7F7FFFFF
def _load_parity_helpers() -> object:
    path = REPO_ROOT / "tests" / "gpu" / "test_kernel_bitwise_parity_gpu.py"
    spec = importlib.util.spec_from_file_location("parity_vendor_contract_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def _is_suffix_key(tname: str, suffix: str) -> bool:
    return tname == suffix or tname.endswith(f"_{suffix}")
def _assert_pos_normal_fp32_bits(t: torch.Tensor, label: str) -> None:
    assert t.dtype == torch.int32, f"{label}: expected int32 bits, got {t.dtype}"
    assert not ((t < _FP32_POS_NORMAL_MIN_BITS) | (t > _FP32_POS_NORMAL_MAX_BITS)).any(), (
        f"{label}: contains non-positive-normal FP32 bits"
    )
def test_vendor_fixture_bijection_and_cross_vendor_invariants() -> None:
    """GUARD-OPTB-01(a,b): verify rocm/cuda bijection, 0-ULP discrete/BF16, and tight FP32 bounds."""
    rocm_dir = FIXTURE_DIR / "rocm"
    cuda_dir = FIXTURE_DIR / "cuda"
    assert sorted(p.stem for p in rocm_dir.glob("*.pt")) == sorted(EXPECTED_SUITES)
    assert sorted(p.stem for p in cuda_dir.glob("*.pt")) == sorted(EXPECTED_SUITES)
    for suite_name in EXPECTED_SUITES:
        ref_r = torch.load(rocm_dir / f"{suite_name}.pt", map_location="cpu", weights_only=True)
        ref_c = torch.load(cuda_dir / f"{suite_name}.pt", map_location="cpu", weights_only=True)
        assert set(ref_r.keys()) == set(ref_c.keys()), f"{suite_name}: case key mismatch"
        for case_name in sorted(ref_r.keys()):
            r_case, c_case = ref_r[case_name], ref_c[case_name]
            assert set(r_case.keys()) == set(c_case.keys()), f"{suite_name}/{case_name}: tensor keys mismatch"
            for tname in sorted(r_case.keys()):
                rt, ct = r_case[tname], c_case[tname]
                label = f"{suite_name}/{case_name}/{tname}"
                assert rt.dtype == ct.dtype, f"{label}: dtype mismatch {rt.dtype} vs {ct.dtype}"
                if tname in ("monitor_row", "monitor_cnt") and rt.ndim == ct.ndim == 1 and {rt.shape[0], ct.shape[0]} == {4, 16}:
                    rt, ct = rt[:4], ct[:4]
                assert rt.shape == ct.shape, f"{label}: shape mismatch {tuple(rt.shape)} vs {tuple(ct.shape)}"
                if suite_name in CROSS_VENDOR_EXACT_SUITES:
                    assert torch.equal(rt, ct), f"{label}: expected cross-vendor 0-ULP equality"
                    continue
                if (
                    _is_suffix_key(tname, "m_q")
                    or _is_suffix_key(tname, "v_q")
                    or (_is_suffix_key(tname, "p") and rt.dtype == torch.int16)
                    or tname in ("tgt", "expert_steps", "monitor_cnt")
                    or (tname == "monitor_row" and "single_expert" in case_name)
                ):
                    assert torch.equal(rt, ct), f"{label}: expected cross-vendor 0-ULP equality"
                elif _is_suffix_key(tname, "m_scale") or _is_suffix_key(tname, "v_scale"):
                    _assert_pos_normal_fp32_bits(rt, f"{label} (rocm)")
                    _assert_pos_normal_fp32_bits(ct, f"{label} (cuda)")
                    max_ulp = int((rt.to(torch.int64) - ct.to(torch.int64)).abs().max().item())
                    assert max_ulp <= 2, f"{label}: cross-vendor scale max_ulp={max_ulp} > 2"
                elif _is_suffix_key(tname, "kahan_i8") or tname == "tgt_kahan":
                    assert rt.dtype == torch.int8, f"{label}: expected int8, got {rt.dtype}"
                    max_lsb = int((rt.to(torch.int16) - ct.to(torch.int16)).abs().max().item())
                    assert max_lsb <= 1, f"{label}: cross-vendor residual max_lsb={max_lsb} > 1"
                elif _is_suffix_key(tname, "p") and rt.dtype == torch.int32:
                    rf, cf = rt.view(torch.float32), ct.view(torch.float32)
                    assert torch.isfinite(rf).all() and torch.isfinite(cf).all(), f"{label}: non-finite FP32 p"
                    max_abs = float((rf - cf).abs().max().item())
                    max_ulp = int((rt.to(torch.int64) - ct.to(torch.int64)).abs().max().item())
                    assert max_abs <= 1e-7, f"{label}: cross-vendor FP32 p max_abs={max_abs} > 1e-7"
                    assert max_ulp <= 32, f"{label}: cross-vendor FP32 p max_ulp={max_ulp} > 32"
                elif tname == "monitor_row" and "single_expert" not in case_name:
                    rf, cf = rt.view(torch.float32), ct.view(torch.float32)
                    assert torch.isfinite(rf).all() and torch.isfinite(cf).all(), f"{label}: non-finite monitor_row"
                    max_abs = float((rf - cf).abs().max().item())
                    assert max_abs <= 1e-6, f"{label}: cross-vendor monitor_row max_abs={max_abs} > 1e-6"
                else:
                    raise AssertionError(f"{label}: unclassified cross-vendor fixture key (dtype={rt.dtype})")
def test_same_vendor_strict_0ulp_negative_controls_and_aggregation() -> None:
    """GUARD-OPTB-01(c): strict 0-ULP rejects 1-ULP/1-LSB drift and aggregates all mismatches."""
    mod = _load_parity_helpers()
    check_eq = mod._assert_nested_bitwise_equal  # type: ignore[attr-defined]
    base = torch.tensor([1043815465, 1045994913], dtype=torch.int32)
    for strict_key, dt, base_val in (
        ("m_scale", torch.int32, 1043815465),
        ("t1_m_scale", torch.int32, 1043815465),
        ("v_scale", torch.int32, 1043815465),
        ("p", torch.int16, 100),
        ("m_q", torch.uint8, 7),
        ("kahan_i8", torch.int8, 0),
    ):
        r_t = torch.tensor([base_val], dtype=dt)
        g_t = torch.tensor([base_val + 1], dtype=dt)
        with pytest.raises(AssertionError, match="BITWISE MISMATCH"):
            check_eq({"c0": {strict_key: g_t}}, {"c0": {strict_key: r_t}}, "suite_strict")
    # Non-short-circuiting aggregation across multiple cases and tensors.
    ref = {
        "a_case": {"m_scale": base, "p": torch.tensor([1], dtype=torch.int16)},
        "z_case": {"v_scale": base, "kahan_i8": torch.tensor([0], dtype=torch.int8)},
    }
    got = {
        "a_case": {"m_scale": base + 1, "p": torch.tensor([2], dtype=torch.int16)},
        "z_case": {"v_scale": base + 1, "kahan_i8": torch.tensor([1], dtype=torch.int8)},
    }
    with pytest.raises(AssertionError) as exc_info:
        check_eq(got, ref, "suite_agg")
    msg = str(exc_info.value)
    assert "suite_agg/a_case/m_scale" in msg
    assert "suite_agg/a_case/p" in msg
    assert "suite_agg/z_case/v_scale" in msg
    assert "suite_agg/z_case/kahan_i8" in msg
def test_vendor_routing_and_missing_backend_skip(tmp_path: Path) -> None:
    """GUARD-OPTB-01(c): route rocm/cuda/xpu cleanly and skip missing non-primary backend dirs."""
    mod = _load_parity_helpers()
    detect = mod._detect_fixture_vendor  # type: ignore[attr-defined]
    resolve = mod._resolve_fixture_path  # type: ignore[attr-defined]
    assert detect("6.4.0", cuda_available=True, xpu_available=False) == "rocm"
    assert detect(None, cuda_available=True, xpu_available=False) == "cuda"
    assert detect(None, cuda_available=False, xpu_available=True) == "xpu"
    assert resolve("triton_v3_single", vendor="rocm", fixture_dir=FIXTURE_DIR) == (
        FIXTURE_DIR / "rocm" / "triton_v3_single.pt"
    )
    assert resolve("triton_v3_single", vendor="cuda", fixture_dir=FIXTURE_DIR) == (
        FIXTURE_DIR / "cuda" / "triton_v3_single.pt"
    )
    with pytest.raises(pytest.skip.Exception, match="backend 'xpu'"):
        resolve("triton_v3_single", vendor="xpu", fixture_dir=tmp_path)
    with pytest.raises(AssertionError, match="Missing frozen golden fixture"):
        resolve("triton_v3_single", vendor="cuda", fixture_dir=tmp_path)
def test_mt_collector_folds_high_bit_usm_pointers_without_overflow() -> None:
    """Fold >= 2^63 Level-Zero USM device pointers to signed int64 without overflow."""
    mod = _load_parity_helpers()
    pack_ptrs = mod._pack_ptr_tensor  # type: ignore[attr-defined]
    sync_device = mod._sync_device  # type: ignore[attr-defined]
    class _PtrStub:
        def __init__(self, addr: int) -> None:
            self._addr = addr
        def data_ptr(self) -> int:
            return self._addr
    raw_addrs = ((1 << 63) + 0x1000, 0xFFFF_FFFF_FFFF_F000, None)
    stubs = [_PtrStub(a) if a is not None else None for a in raw_addrs]
    packed = pack_ptrs(stubs, torch.device("cpu"))
    assert packed.dtype == torch.int64 and packed.shape == (3,)
    vals = [int(v) for v in packed.tolist()]
    assert vals[2] == 0
    for idx, raw in enumerate(raw_addrs):
        if raw is not None:
            assert (vals[idx] & ((1 << 64) - 1)) == raw
    sync_device(torch.device("cpu"))
_XPU_CORE_BOUNDS: dict[tuple[str, str], tuple[int, float]] = {
    ("triton_v3_single", "kahan_i8"): (0, 0.0),
    ("triton_v3_single", "m_scale"): (2, 1e-7),
    ("triton_v3_single", "v_scale"): (1, 1e-7),
    ("triton_v3_single", "p_f32"): (1, 1e-8),
    ("triton_v3_multitensor", "kahan_i8"): (0, 0.0),
    ("triton_v3_multitensor", "m_scale"): (2, 1e-7),
    ("triton_v3_multitensor", "v_scale"): (1, 1e-7),
    ("triton_v3_multitensor", "p_f32"): (4, 4e-8),
    ("triton_moe3d", "kahan_i8"): (1, 1.0),
    ("triton_moe3d", "m_scale"): (1, 1e-7),
    ("triton_moe3d", "v_scale"): (1, 1e-7),
    ("triton_moe3d", "monitor_row"): (1, 4e-6),
    ("triton_moe3d", "p_f32"): (17, 1e-8),
    ("triton_target_ema", "kahan_i8"): (0, 0.0),
    ("triton_target_ema", "tgt_kahan"): (1, 1.0),
    ("triton_target_ema", "m_scale"): (2, 1e-7),
    ("triton_target_ema", "v_scale"): (1, 1e-7),
}
def _check_xpu_emb_rowv(tx: torch.Tensor, tp: torch.Tensor, tname: str, label: str) -> None:
    if tname == "m_q_i8" or (tname == "p" and tx.dtype == torch.int16):
        assert torch.equal(tx, tp), f"{label}: expected XPU emb_rowv 0-ULP equality"
        return
    # Intel IGC SPIR-V -> GenISA mad/fma FP contraction differs slightly in FP32 while XPU same-card is 0-ULP;
    # near-zero FP32 p exhibits ULP amplification (3072 ULP @ ~4.4e-7) with max_abs <= 1.490e-8.
    ulp = int((tx.to(torch.int64) - tp.to(torch.int64)).abs().max().item())
    mabs = float((tx.view(torch.float32) - tp.view(torch.float32)).abs().max().item())
    if tname == "v_row":
        assert ulp <= 2 and mabs <= 1e-9, f"{label}: v_row ulp={ulp} abs={mabs}"
    elif tname == "m_scale_i8":
        assert torch.equal(tx == 0, tp == 0), f"{label}: m_scale_i8 zero-mask mismatch"
        nz = tx != 0
        if nz.any():
            _assert_pos_normal_fp32_bits(tx[nz], f"{label} (xpu)")
        assert ulp <= 5 and mabs <= 4e-9, f"{label}: m_scale_i8 ulp={ulp} abs={mabs:.3e}"
    elif tname == "p" and tx.dtype == torch.int32:
        assert torch.isfinite(tx.view(torch.float32)).all() and mabs <= 2e-8, f"{label}: fp32 p abs={mabs}"
    else:
        raise AssertionError(f"{label}: unclassified emb_rowv key (dtype={tx.dtype})")
def _check_xpu_core_tensor(
    suite_name: str, case_name: str, tname: str, tx: torch.Tensor, tp: torch.Tensor, peer: str,
) -> None:
    label = f"{suite_name}/{case_name}/{tname} (xpu vs {peer})"
    if (
        _is_suffix_key(tname, "m_q") or _is_suffix_key(tname, "v_q")
        or (_is_suffix_key(tname, "p") and tx.dtype == torch.int16)
        or tname in ("tgt", "expert_steps", "monitor_cnt")
        or (tname == "monitor_row" and "single_expert" in case_name)
    ):
        assert torch.equal(tx, tp), f"{label}: expected 0-ULP equality"
        return
    bucket = "p_f32" if (_is_suffix_key(tname, "p") and tx.dtype == torch.int32) else next(
        (s for s in ("m_scale", "v_scale", "kahan_i8", "tgt_kahan", "monitor_row") if _is_suffix_key(tname, s)), ""
    )
    assert (suite_name, bucket) in _XPU_CORE_BOUNDS, f"{label}: unclassified key"
    ulp_cap, abs_cap = _XPU_CORE_BOUNDS[(suite_name, bucket)]
    ulp = int((tx.to(torch.int64) - tp.to(torch.int64)).abs().max().item())
    if bucket in ("kahan_i8", "tgt_kahan"):
        assert tx.dtype == torch.int8 and ulp <= ulp_cap, f"{label}: max_lsb={ulp} > {ulp_cap}"
        return
    if bucket in ("m_scale", "v_scale"):
        _assert_pos_normal_fp32_bits(tx, label)
    mabs = float((tx.view(torch.float32) - tp.view(torch.float32)).abs().max().item())
    assert torch.isfinite(tx.view(torch.float32)).all() and ulp <= ulp_cap and mabs <= abs_cap, (
        f"{label}: ulp={ulp} (cap {ulp_cap}) abs={mabs:.3e} (cap {abs_cap:.3e})"
    )
def test_xpu_fixture_bijection_and_cross_vendor_contract() -> None:
    """Verify r15 6/6 xpu/*.pt bijection, triple 0-ULP fp8, tight core bounds, and XPU routing."""
    xpu_dir, cuda_dir, rocm_dir = FIXTURE_DIR / "xpu", FIXTURE_DIR / "cuda", FIXTURE_DIR / "rocm"
    assert sorted(p.stem for p in xpu_dir.glob("*.pt")) == sorted(EXPECTED_SUITES)
    mod = _load_parity_helpers()
    assert mod._resolve_fixture_path("triton_v3_single", vendor="xpu", fixture_dir=FIXTURE_DIR) == (  # type: ignore[attr-defined]
        xpu_dir / "triton_v3_single.pt"
    )
    for suite_name in EXPECTED_SUITES:
        rx = torch.load(xpu_dir / f"{suite_name}.pt", map_location="cpu", weights_only=True)
        peers = {
            "cuda": torch.load(cuda_dir / f"{suite_name}.pt", map_location="cpu", weights_only=True),
            "rocm": torch.load(rocm_dir / f"{suite_name}.pt", map_location="cpu", weights_only=True),
        }
        assert set(rx) == set(peers["cuda"]) == set(peers["rocm"]), f"{suite_name}: case key mismatch"
        for case_name in sorted(rx):
            for peer_name, peer_ref in peers.items():
                assert set(rx[case_name]) == set(peer_ref[case_name]), f"{suite_name}/{case_name}: keys mismatch"
                for tname in sorted(rx[case_name]):
                    tx, tp = rx[case_name][tname], peer_ref[case_name][tname]
                    assert tx.dtype == tp.dtype, f"{suite_name}/{case_name}/{tname}: dtype mismatch"
                    if tname in ("monitor_row", "monitor_cnt") and tx.ndim == tp.ndim == 1 and {tx.shape[0], tp.shape[0]} == {4, 16}:
                        tx, tp = tx[:4], tp[:4]
                    assert tx.shape == tp.shape, f"{suite_name}/{case_name}/{tname}: shape mismatch"
                    if suite_name == "triton_fp8_epilogue":
                        assert torch.equal(tx, tp), f"{suite_name}/{case_name}/{tname}: XPU != {peer_name}"
                    elif suite_name == "emb_rowv":
                        _check_xpu_emb_rowv(tx, tp, tname, f"{suite_name}/{case_name}/{tname} (xpu vs {peer_name})")
                    else:
                        _check_xpu_core_tensor(suite_name, case_name, tname, tx, tp, peer_name)
