# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-CPU tests for `VersionedDeltaRing.rollback(k)`, `WeightBranchTable`, and `+1/-1` telemetry."""

from __future__ import annotations

import unittest

import torch

from zipsr_adamw.core.primitives import DELTA_MODE_SIGNED_ULP_MOD16
from zipsr_adamw.sync import (
    SignedCoalesceTelemetry,
    VersionedDeltaRing,
    WeightBranchTable,
    coalesce_signed_deltas_with_telemetry,
)
from zipsr_adamw.sync.delta_math import (
    AnchorFullSyncRequired,
    SparseTensorDelta,
    apply_signed_ulp_delta_inplace,
)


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


class TestGitWeightBranchTable(unittest.TestCase):
    def test_ring_rollback_k_zero_ulp_edge_values(self) -> None:
        rng = torch.Generator().manual_seed(42)
        special = torch.tensor(
            [0.0, -0.0, 1e-38, -1e-38, -1.0, 1.0, 3.14, -65000.0],
            dtype=torch.bfloat16,
        )
        w = torch.cat(
            [special, torch.randn(2040, generator=rng, dtype=torch.bfloat16)]
        ).contiguous()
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
