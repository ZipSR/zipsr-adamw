# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for ZDR2 Z/65536Z 0-ULP reversible delta, coalescing, branch table, and layout signatures."""
from __future__ import annotations
from tests.conftest import REPO_ROOT
import pytest
import torch
from zipsr_adamw.sync.branch_table import WeightBranchTable, coalesce_signed_deltas_with_telemetry
from zipsr_adamw.sync.delta_math import DELTA_MODE_SIGNED_ULP_MOD16, SparseTensorDelta
from zipsr_adamw.sync.ring import VersionedDeltaRing
import unittest
from zipsr_adamw.sync import SignedCoalesceTelemetry
from zipsr_adamw.sync.delta_math import AnchorFullSyncRequired, apply_signed_ulp_delta_inplace
from typing import Any
import torch.nn as nn
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16
from zipsr_adamw.sync.bridges import (
    apply_vllm_sparse_patch, build_vllm_sparse_patch_payload, sglang_zipsr_sparse_weight_loader,
)
from zipsr_adamw.sync.delta_math import CHECKPOINT_LAYOUT, REPACKED_MOE_LAYOUT, check_sparse_plannable
import json
import subprocess
import sys
from zipsr_adamw.sync.bridges import encode_sglang_sparse_named_tensors
from zipsr_adamw.sync.delta_math import (
    bf16_to_mono_u16, coalesce_signed_delta_patches, compute_signed_ulp_delta, invert_signed_delta_mod16, invert_sparse_delta,
    mono_u16_to_bf16_u16,
)
from zipsr_adamw.sync.delta_math import (
    _UNSAFE_REPACKED_MOE_BACKENDS, compute_layout_signature, validate_sparse_delta_layout,
)
from zipsr_adamw.sync.rlvr import ZipSRWeightSync
def _step_bf16_sparse(
    params: dict[str, torch.Tensor],
    rng: torch.Generator,
    dirty_frac: float = 0.05,
    max_ulp: int = 3,
) -> list[SparseTensorDelta]:
    patches: list[SparseTensorDelta] = []
    for name, w in params.items():
        n = w.numel()
        k = max(1, int(n * dirty_frac))
        idx = torch.randperm(n, generator=rng)[:k].to(torch.int32)
        mag = torch.randint(1, max_ulp + 1, (k,), generator=rng, dtype=torch.int32)
        sgn = torch.where(
            torch.randint(0, 2, (k,), generator=rng, dtype=torch.int32) == 0,
            1,
            -1,
        )
        du = ((mag * sgn) & 0xFFFF).to(torch.uint16)
        patch = SparseTensorDelta(name, idx, du, DELTA_MODE_SIGNED_ULP_MOD16)
        apply_signed_ulp_delta_inplace(w, patch)
        patches.append(patch)
    return patches
def _clone_params(params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in params.items()}
def _assert_bit_exact(
    tc: unittest.TestCase,
    a: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
) -> None:
    tc.assertEqual(set(a.keys()), set(b.keys()))
    for k in a:
        tc.assertTrue(
            torch.equal(a[k].view(torch.uint16), b[k].view(torch.uint16)),
            f"Bit mismatch on {k}",
        )
class TestWeightBranchTable(unittest.TestCase):
    def test_ring_rollback_k_zero_ulp_edge_values(self) -> None:
        rng = torch.Generator().manual_seed(42)
        special = torch.tensor(
            [0.0, -0.0, 1e-38, -1e-38, -1.0, 1.0, 3.14, -65000.0],
            dtype=torch.bfloat16,
        )
        w = torch.cat([special, torch.randn(2040, generator=rng, dtype=torch.bfloat16)]).contiguous()
        params = {"layer0.weight": w}
        ring = VersionedDeltaRing(capacity=256)
        snaps: dict[int, dict[str, torch.Tensor]] = {0: _clone_params(params)}
        for step in range(1, 201):
            ring.push(_step_bf16_sparse(params, rng, dirty_frac=0.04, max_ulp=5))
            if step in (150, 190, 199):
                snaps[step] = _clone_params(params)
        for k in (1, 10, 50, 200):
            work = _clone_params(params)
            ring.rollback(k, target_params=work)
            _assert_bit_exact(self, work, snaps[200 - k])
    def test_parallel_branches_lca_checkout_and_ring_intact(self) -> None:
        rng = torch.Generator().manual_seed(123)
        params = {
            "w1": torch.randn(64, 64, generator=rng, dtype=torch.bfloat16).contiguous(),
            "w2": torch.randn(32, 64, generator=rng, dtype=torch.bfloat16).contiguous(),
        }
        ring = VersionedDeltaRing(capacity=128)
        table = WeightBranchTable(ring)
        snaps: dict[tuple[str, int], dict[str, torch.Tensor]] = {("main", 0): _clone_params(params)}
        for step in range(1, 21):
            ring.push(_step_bf16_sparse(params, rng, dirty_frac=0.08))
            snaps[("main", step)] = _clone_params(params)
        ring_before = tuple((r.from_ver, r.to_ver, len(r.patches)) for r in ring.retained_records())
        table.branch("branch_a", version=10)
        table.branch("branch_b", version=15)
        table.branch("branch_c", version=20)
        for tag, fv in (("branch_a", 10), ("branch_b", 15), ("branch_c", 20)):
            bp = _clone_params(snaps[("main", fv)])
            for s in range(1, 13):
                table.append_branch_step(tag, _step_bf16_sparse(bp, rng, dirty_frac=0.08))
                snaps[(tag, fv + s)] = _clone_params(bp)
        table.branch("branch_d", version=16, parent="branch_a")
        bp_d = _clone_params(snaps[("branch_a", 16)])
        for s in range(1, 9):
            table.append_branch_step("branch_d", _step_bf16_sparse(bp_d, rng, dirty_frac=0.08))
            snaps[("branch_d", 16 + s)] = _clone_params(bp_d)
        ring_after = tuple((r.from_ver, r.to_ver, len(r.patches)) for r in ring.retained_records())
        self.assertEqual(ring_before, ring_after)
        self.assertEqual(table.lca("branch_a", "branch_b"), ("main", 10))
        self.assertEqual(table.lca("branch_a", "branch_d"), ("branch_a", 16))
        self.assertEqual(table.lca("branch_d", "branch_c"), ("main", 10))
        refs = [
            ("main", 20),
            ("branch_a", 22),
            ("branch_b", 27),
            ("branch_c", 32),
            ("branch_d", 24),
            ("branch_a", 16),
            ("main", 5),
        ]
        live = _clone_params(snaps[refs[0]])
        cur = refs[0]
        for nxt in [*refs[1:], refs[0]]:
            tel = table.checkout_delta(cur, nxt, target_params=live)
            self.assertIsInstance(tel, SignedCoalesceTelemetry)
            _assert_bit_exact(self, live, snaps[nxt])
            cur = nxt
        self.assertGreater(table.host_memory_bytes(), 0)
    def test_exact_plus1_minus1_cancels_telemetry(self) -> None:
        p1 = SparseTensorDelta(
            "w",
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            torch.tensor([1, 2, 1, 1], dtype=torch.uint16),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
        p2 = SparseTensorDelta(
            "w",
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            torch.tensor([65535, 65534, 1, 65535], dtype=torch.uint16),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
        p3 = SparseTensorDelta(
            "w",
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([1], dtype=torch.uint16),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
        p4 = SparseTensorDelta(
            "w",
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([65535], dtype=torch.uint16),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
        tel = coalesce_signed_deltas_with_telemetry([p1, p2, p3, p4], from_ver=0, to_ver=4)
        self.assertEqual(tel.result.unique_entries, 4)
        self.assertEqual(tel.result.cancelled_count, 3)
        self.assertEqual(tel.result.surviving_count, 1)
        self.assertEqual(tel.exact_plus1_minus1_cancels, 2)
        self.assertEqual(tel.unit_pair_cancels, 3)
        self.assertAlmostEqual(tel.exact_plus1_minus1_cancel_rate, 0.5)
    def test_evicted_lca_fails_closed(self) -> None:
        rng = torch.Generator().manual_seed(7)
        params = {"w": torch.randn(32, dtype=torch.bfloat16).contiguous()}
        ring = VersionedDeltaRing(capacity=4)
        table = WeightBranchTable(ring)
        for _ in range(10):
            ring.push(_step_bf16_sparse(params, rng, dirty_frac=0.2))
        table.branch("old_b", version=1)
        with self.assertRaises(AnchorFullSyncRequired):
            table.checkout_delta(10, "old_b")
    def test_table_coalesce_signed_deltas_telemetry_span(self) -> None:
        ring = VersionedDeltaRing(capacity=16)
        table = WeightBranchTable(ring)
        p1 = SparseTensorDelta(
            "w",
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([1, 1], dtype=torch.uint16),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
        p2 = SparseTensorDelta(
            "w",
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([65535, 1], dtype=torch.uint16),
            DELTA_MODE_SIGNED_ULP_MOD16,
        )
        ring.push([p1])
        ring.push([p2])
        tel = table.coalesce_signed_deltas_telemetry(0, 2)
        self.assertEqual(tel.exact_plus1_minus1_cancels, 1)
        self.assertEqual(tel.result.surviving_count, 1)
if __name__ == "__main__":
    unittest.main(verbosity=2)
def _init_cpu_state(n_el: int) -> dict[str, Any]:
    return {
        "step": 0,
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32),
    }
def test_delta_ring_contiguity_eviction_overflow_and_layout_guard() -> None:
    ring = VersionedDeltaRing(capacity=2)
    p0 = SparseTensorDelta("w", torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.uint16))
    ring.push([p0])  # 0 -> 1
    ring.push([p0])  # 1 -> 2
    assert ring.plan_sync(2) == ("noop", ())
    kind, seq = ring.plan_sync(0)
    assert kind == "sparse_deltas" and [r.to_ver for r in seq] == [1, 2]
    # Push 2 -> 3 evicts 0 -> 1; worker at 0 must fall back to AnchorFullSync.
    ring.push([p0])
    assert ring.plan_sync(0) == ("anchor_full_sync", ())
    kind_ok, seq_ok = ring.plan_sync(1)
    assert kind_ok == "sparse_deltas" and [r.to_ver for r in seq_ok] == [2, 3]
    # Overflow record triggers AnchorFullSync even when version is contiguous.
    ring.push([p0], overflow=True)
    assert ring.plan_sync(3) == ("anchor_full_sync", ())
    # Repacked MoE backends fail closed (NVIDIA-NeMo/RL#5846 guard).
    ring.push([p0])  # 4 -> 5 (clean, non-overflow)
    for bk in ("FLASHINFER_CUTEDSL", "FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "MARLIN"):
        ok, _ = check_sparse_plannable(bk, is_moe=True)
        assert not ok
        assert ring.plan_sync(4, moe_backend=bk, is_moe=True) == ("anchor_full_sync", ())
    assert not check_sparse_plannable(layout=REPACKED_MOE_LAYOUT)[0]
    assert check_sparse_plannable("TRITON", is_moe=True, layout=CHECKPOINT_LAYOUT)[0]
CALC_PATH = REPO_ROOT / "tools" / "zipsr_calc" / "zipsr_calc" / "calc.py"
def _run_calc(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(CALC_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )
def test_invert_signed_delta_mod16_scalar_and_tensor() -> None:
    for val, exp in ((0, 0), (1, 0xFFFF), (0xFFFF, 1), (16, 0xFFF0), (0x8000, 0x8000)):
        assert invert_signed_delta_mod16(val) == exp
        assert ((val + invert_signed_delta_mod16(val)) & 0xFFFF) == 0
    t = torch.tensor([0, 1, 2, 16, 32768, 65535], dtype=torch.int32).to(torch.uint16)
    inv_t = invert_signed_delta_mod16(t)
    assert inv_t.dtype == torch.uint16
    assert bool((((t.to(torch.int64) + inv_t.to(torch.int64)) & 0xFFFF) == 0).all().item())
    # Full 65,536 BF16 bijection sanity.
    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    assert torch.equal(mono_u16_to_bf16_u16(bf16_to_mono_u16(all_u16)), all_u16)
def test_versioned_delta_ring_rollback_and_coalesce_signed_deltas() -> None:
    g = torch.Generator().manual_seed(12345)
    n = 2048
    u0 = torch.randint(0, 65536, (n,), generator=g, dtype=torch.int32)
    # Deterministic edge patterns including +0/-0, subnormal carry, cross-exp, Inf, NaN.
    edges = [
        (0x0000, 0x8000),
        (0x8000, 0x0000),
        (0x007F, 0x0080),
        (0x3F7F, 0x3F80),
        (0x3F80, 0x3F7F),
        (0x7F7F, 0x7F80),
        (0x7F80, 0xFF80),
        (0x7F80, 0x7FC1),
        (0x4000, 0xC000),
    ]
    m0 = bf16_to_mono_u16(u0.to(torch.uint16)).to(torch.int64)
    r1 = torch.rand((n,), generator=g)
    m1 = torch.where(r1 < 0.05, (m0 + 1) & 0xFFFF, m0)
    m1 = torch.where((r1 >= 0.05) & (r1 < 0.10), (m1 - 1) & 0xFFFF, m1)
    m1 = torch.where((r1 >= 0.10) & (r1 < 0.12), (m1 + 77) & 0xFFFF, m1)
    u1 = mono_u16_to_bf16_u16(m1.to(torch.int32)).to(torch.int32)
    m2 = torch.where(r1 < 0.05, (m1 - 1) & 0xFFFF, m1)  # exact +1/-1 cancel!
    m2 = torch.where((r1 >= 0.05) & (r1 < 0.07), (m2 + 1) & 0xFFFF, m2)
    m2 = torch.where((r1 >= 0.10) & (r1 < 0.12), (m2 - 77) & 0xFFFF, m2)  # escape cancel!
    u2 = mono_u16_to_bf16_u16(m2.to(torch.int32)).to(torch.int32)
    m3 = (m2 + torch.where(r1 > 0.98, 3, 0)) & 0xFFFF
    u3 = mono_u16_to_bf16_u16(m3.to(torch.int32)).to(torch.int32)
    for i, (a, b) in enumerate(edges):
        u0[i] = a
        u1[i] = b
        u2[i] = a  # deliberate revert in step 2
        u3[i] = a
    w0, w1, w2, w3 = [u.to(torch.uint16).view(torch.bfloat16) for u in (u0, u1, u2, u3)]
    ring = VersionedDeltaRing(capacity=4)
    p1 = compute_signed_ulp_delta("w", w0, w1)
    p2 = compute_signed_ulp_delta("w", w1, w2)
    p3 = compute_signed_ulp_delta("w", w2, w3)
    ring.push([p1])
    ring.push([p2])
    ring.push([p3])
    # Partial rollback 3 -> 1 in-place must recover exact W1 bits.
    live = w3.clone()
    inv_3_to_1 = ring.rollback_to(1, target_params={"w": live})
    assert len(inv_3_to_1) == 2
    assert torch.equal(live.view(torch.uint16), w1.view(torch.uint16))
    # Full rollback 3 -> 0 in-place must recover exact W0 bits (max|dW| == 0.0).
    live_full = w3.clone()
    inv_3_to_0 = ring.rollback_to(0, target_params={"w": live_full})
    assert len(inv_3_to_0) == 3
    assert torch.equal(live_full.view(torch.uint16), w0.view(torch.uint16))
    fin = torch.isfinite(live_full) & torch.isfinite(w0)
    assert float((live_full[fin].float() - w0[fin].float()).abs().max().item()) == 0.0
    # No-op rollback.
    assert ring.rollback_to(3) == ()
    # Coalesce [0, 3] without W_old: exact +1/-1 and escape cancellation + 0-ULP parity.
    merged = ring.coalesce_signed_deltas(0, 3)
    assert merged.from_ver == 0 and merged.to_ver == 3
    assert merged.cancelled_count >= len(edges)
    assert merged.surviving_count + merged.cancelled_count == merged.unique_entries
    assert 0.0 < merged.cancellation_rate < 1.0
    w_merged = w0.clone()
    for p in merged.patches:
        apply_signed_ulp_delta_inplace(w_merged, p)
    assert torch.equal(w_merged.view(torch.uint16), w3.view(torch.uint16))
    # Materialize signed delta with base_weights through vLLM payload helper.
    vllm_pl = build_vllm_sparse_patch_payload([p1], base_weights={"w": w0})
    w_mat = w0.clone()
    idx_v, val_v = vllm_pl["w"]
    w_mat.view(-1).index_copy_(0, idx_v.to(torch.int64), val_v)
    assert torch.equal(w_mat.view(torch.uint16), w1.view(torch.uint16))
    # SGLang suffix encoding rejects non-legacy signed mode fail-closed.
    with pytest.raises(ValueError, match="Unsupported delta_mode"):
        encode_sglang_sparse_named_tensors([p1])
    # Boundary & fail-closed checks on VersionedDeltaRing.
    with pytest.raises(ValueError):
        ring.rollback_to(-1)
    with pytest.raises(ValueError):
        ring.rollback_to(4)
    with pytest.raises(ValueError):
        ring.rollback_to(1, current_version=0)
    with pytest.raises(ValueError):
        ring.coalesce_signed_deltas(-1, 2)
    with pytest.raises(ValueError):
        ring.coalesce_signed_deltas(2, 1)
    with pytest.raises(ValueError):
        ring.coalesce_signed_deltas(0, 4)
    # Evicted and overflowed spans raise AnchorFullSyncRequired.
    tiny = VersionedDeltaRing(capacity=1)
    tiny.push([p1])
    tiny.push([p2])
    with pytest.raises(AnchorFullSyncRequired):
        tiny.rollback_to(0)
    with pytest.raises(AnchorFullSyncRequired):
        tiny.coalesce_signed_deltas(0, 2)
    ovf_ring = VersionedDeltaRing(capacity=3)
    ovf_ring.push([p1])
    ovf_ring.push([p2], overflow=True)
    with pytest.raises(AnchorFullSyncRequired):
        ovf_ring.rollback_to(0)
    with pytest.raises(AnchorFullSyncRequired):
        ovf_ring.coalesce_signed_deltas(0, 2)
    # Non-reversible OVERWRITE_U16 fails closed on invert/rollback/coalesce.
    ow = SparseTensorDelta(
        "w",
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0x3F80], dtype=torch.uint16),
        DELTA_MODE_OVERWRITE_U16,
    )
    with pytest.raises(ValueError, match="Cannot invert"):
        invert_sparse_delta(ow)
    ow_ring = VersionedDeltaRing(capacity=2)
    ow_ring.push([ow])
    with pytest.raises(ValueError, match="Cannot invert"):
        ow_ring.rollback_to(0)
    with pytest.raises(ValueError):
        coalesce_signed_delta_patches([ow])
    # XOR_U16 self-inverse check.
    xr = SparseTensorDelta(
        "w",
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0x00FF], dtype=torch.uint16),
        DELTA_MODE_XOR_U16,
    )
    inv_xr = invert_sparse_delta(xr)
    assert inv_xr.delta_mode == DELTA_MODE_XOR_U16
    assert torch.equal(inv_xr.values_u16, xr.values_u16)
    assert p1.delta_mode == DELTA_MODE_SIGNED_ULP_MOD16
def test_f1_layout_signature_determinism_and_fail_closed_backends() -> None:
    expected_unsafe = {
        "FLASHINFER_CUTEDSL",
        "FLASHINFER_CUTLASS",
        "FLASHINFER_TRTLLM",
        "AITER",
    }
    assert _UNSAFE_REPACKED_MOE_BACKENDS == expected_unsafe
    s1 = compute_layout_signature(["b.weight", "a.weight", "a.weight"], moe_backend="triton")
    s2 = compute_layout_signature(["a.weight", "b.weight"], moe_backend="TRITON")
    assert s1 == s2
    assert len(s1["layer_set_hash"]) == 16
    assert s1["moe_backend"] == "TRITON"
    assert s1["w13_layout_tag"] == "canonical_gate_up"
    assert s1["process_weights_applied"] is False
    assert json.loads(json.dumps(s1)) == s1
    for bad_be in sorted(expected_unsafe):
        with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
            validate_sparse_delta_layout(s1, target_moe_backend=bad_be.lower())
        assert validate_sparse_delta_layout(s1, target_moe_backend=bad_be, allow_repack_reload=True) is True
        hdr_bad = compute_layout_signature(["a.weight", "b.weight"], moe_backend=bad_be)
        with pytest.raises(ValueError, match=r"4\.6%"):
            validate_sparse_delta_layout(hdr_bad, target_moe_backend="TRITON")
    assert validate_sparse_delta_layout(s1, target_moe_backend="TRITON") is True
    assert validate_sparse_delta_layout(s1, target_moe_backend="BATCHED_TRITON") is True
    with pytest.raises(ValueError, match="layer_set_hash mismatch"):
        validate_sparse_delta_layout(s1, target_moe_backend="TRITON", target_layer_names=["a.weight", "c.weight"])
    with pytest.raises(ValueError, match="w13_layout_tag mismatch"):
        validate_sparse_delta_layout(s1, target_moe_backend="TRITON", target_w13_layout_tag="interleaved_gate_up")
    # Backward compatibility: legacy header_sig=None remains accepted on safe backends.
    assert validate_sparse_delta_layout(None, target_moe_backend="TRITON") is True
    with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
        validate_sparse_delta_layout(None, target_moe_backend="AITER")
def test_f1_ring_vllm_sglang_and_rlvr_sync_signature_hooks() -> None:
    w = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    sig_ok = compute_layout_signature(["w"], moe_backend="TRITON")
    ring = VersionedDeltaRing(capacity=4)
    delta = SparseTensorDelta("w", torch.tensor([0], dtype=torch.int32), torch.tensor([0x3F80], dtype=torch.uint16))
    rec = ring.push([delta], layout_signature=sig_ok)
    assert rec.layout_signature == sig_ok
    rec_legacy = ring.push([delta])
    assert rec_legacy.layout_signature is None
    # vLLM patch apply hook: mismatch fails closed, unsigned legacy works.
    payload = {"w": (torch.tensor([0], dtype=torch.int32), torch.tensor([2.0], dtype=torch.bfloat16))}
    assert apply_vllm_sparse_patch({"w": w}, payload, moe_backend="TRITON") == 1
    assert float(w[0].item()) == 2.0
    assert apply_vllm_sparse_patch({"w": w}, payload, moe_backend="TRITON", header_sig=sig_ok) == 1
    with pytest.raises(ValueError, match="layer_set_hash mismatch"):
        apply_vllm_sparse_patch(
            {"w": w},
            payload,
            moe_backend="TRITON",
            header_sig=compute_layout_signature(["other"], moe_backend="TRITON"),
        )
    # SGLang loader hook.
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
    m = _Tiny()
    assert sglang_zipsr_sparse_weight_loader(m, [("w", payload["w"])], header_sig=sig_ok) == 1
    with pytest.raises(ValueError, match="w13_layout_tag mismatch"):
        sglang_zipsr_sparse_weight_loader(
            m,
            [("w", payload["w"])],
            header_sig=sig_ok,
            target_w13_layout_tag="repacked_cutedsl",
        )
    # ZipSRWeightSync telemetry attaches JSON-safe layout_signature.
    loaded: list[tuple[str, torch.Tensor]] = []
    class _RecordingSGLangEngine:
        def update_weights_from_tensor(self, tensors: list[tuple[str, torch.Tensor]]) -> None:
            loaded.extend(tensors)
    sync = ZipSRWeightSync(
        m, _RecordingSGLangEngine(), backend="sglang", transport="colocate_ipc", moe_backend="TRITON"
    )
    stats = sync.push_weights()
    assert stats["layout_signature"]["moe_backend"] == "TRITON"
    assert stats["layout_signature"]["layer_set_hash"] == sig_ok["layer_set_hash"]
