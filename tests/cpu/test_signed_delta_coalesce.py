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
"""Pure-CPU unit tests for Layer-1 signed-ULP delta coalescing and branch_table parity."""

from __future__ import annotations

import inspect

import pytest
import torch

from zipsr_adamw.sync import signed_delta_coalesce as _sdc
from zipsr_adamw.sync.branch_table import (
    WeightBranchTable,
    coalesce_signed_deltas_with_telemetry,
)
from zipsr_adamw.sync.delta_math import DELTA_MODE_SIGNED_ULP_MOD16, SparseTensorDelta
from zipsr_adamw.sync.ring import VersionedDeltaRing
from zipsr_adamw.sync.signed_delta_coalesce import (
    get_last_fallback_reason,
    gpu_coalesce_chunked_streaming,
    gpu_coalesce_signed_ulp_u16,
    triton_signed_coalesce_available,
)


def _assert_matches_branch_table(idx: torch.Tensor, du: torch.Tensor) -> None:
    surv_idx, surv_du, n_u, exact_p1m1, unit_entries, unit_pairs = gpu_coalesce_signed_ulp_u16(
        idx, du
    )
    patch = SparseTensorDelta("w", idx, du, DELTA_MODE_SIGNED_ULP_MOD16)
    ref = coalesce_signed_deltas_with_telemetry([patch], backend="cpu")
    assert n_u == ref.result.unique_entries
    assert exact_p1m1 == ref.exact_plus1_minus1_cancels
    assert unit_entries == ref.unit_step_entries
    assert unit_pairs == ref.unit_pair_cancels
    if ref.result.patches:
        ref_patch = ref.result.patches[0]
        assert torch.equal(surv_idx, ref_patch.indices_i32)
        assert torch.equal(surv_du, ref_patch.values_u16)
    else:
        assert surv_idx.numel() == 0
        assert surv_du.numel() == 0


def test_empty_input_returns_empty_and_zero_telemetry() -> None:
    idx = torch.empty((0,), dtype=torch.int32)
    du = torch.empty((0,), dtype=torch.uint16)
    surv_idx, surv_du, n_u, exact_p1m1, unit_entries, unit_pairs = gpu_coalesce_signed_ulp_u16(
        idx, du
    )
    assert surv_idx.dtype == torch.int32 and surv_idx.numel() == 0
    assert surv_du.dtype == torch.uint16 and surv_du.numel() == 0
    assert (n_u, exact_p1m1, unit_entries, unit_pairs) == (0, 0, 0, 0)
    assert get_last_fallback_reason() is None
    assert gpu_coalesce_chunked_streaming(idx, du)[2:] == (0, 0, 0, 0)


def test_single_entry_unit_and_non_unit_telemetry() -> None:
    for val, exp_unit in ((1, 1), (65535, 1), (7, 0)):
        idx = torch.tensor([19], dtype=torch.int32)
        du = torch.tensor([val], dtype=torch.uint16)
        surv_idx, surv_du, n_u, exact_p1m1, unit_entries, unit_pairs = gpu_coalesce_signed_ulp_u16(
            idx, du
        )
        assert get_last_fallback_reason() == "non_cuda_tensor"
        assert torch.equal(surv_idx, idx)
        assert torch.equal(surv_du, du)
        assert (n_u, exact_p1m1, unit_entries, unit_pairs) == (1, 0, exp_unit, 0)
        _assert_matches_branch_table(idx, du)


def test_mod65536_wrap_and_cancel_distinguishes_pure_unit_vs_other() -> None:
    # idx 3: +1 and -1 (pure exact +1/-1 cancel)
    # idx 5: 32768 + 32768 == 0 mod 65536 (non-unit cancel, exact_p1m1 excludes it)
    # idx 7: 65530 + 10 == 4 mod 65536 (wraparound survivor)
    # idx 9: +1, -1, +2, 65534 == 0 mod 65536 (mixed unit + non-unit -> unit_pair=1, exact_p1m1=0)
    idx = torch.tensor([9, 3, 5, 7, 3, 5, 7, 9, 9, 9], dtype=torch.int32)
    du = torch.tensor([1, 1, 32768, 65530, 65535, 32768, 10, 65535, 2, 65534], dtype=torch.uint16)
    surv_idx, surv_du, n_u, exact_p1m1, unit_entries, unit_pairs = gpu_coalesce_signed_ulp_u16(
        idx, du
    )
    assert torch.equal(surv_idx, torch.tensor([7], dtype=torch.int32))
    assert torch.equal(surv_du, torch.tensor([4], dtype=torch.uint16))
    assert (n_u, exact_p1m1, unit_entries, unit_pairs) == (4, 1, 4, 2)
    _assert_matches_branch_table(idx, du)


def test_all_cancel_empty_surv() -> None:
    idx = torch.tensor([10, 2, 10, 2, 5, 5, 5], dtype=torch.int32)
    du = torch.tensor([1, 65535, 65535, 1, 65534, 1, 1], dtype=torch.uint16)
    surv_idx, surv_du, n_u, exact_p1m1, unit_entries, unit_pairs = gpu_coalesce_signed_ulp_u16(
        idx, du
    )
    assert surv_idx.numel() == 0
    assert surv_du.numel() == 0
    assert (n_u, exact_p1m1, unit_entries, unit_pairs) == (3, 2, 6, 2)
    _assert_matches_branch_table(idx, du)


def test_hot_single_index_70000_no_u16_overflow() -> None:
    n_pos = 35_001
    n_neg = 34_999
    idx = torch.full((n_pos + n_neg,), 42, dtype=torch.int32)
    du = torch.cat(
        [
            torch.ones((n_pos,), dtype=torch.uint16),
            torch.full((n_neg,), 65535, dtype=torch.uint16),
        ]
    )
    surv_idx, surv_du, n_u, exact_p1m1, unit_entries, unit_pairs = gpu_coalesce_signed_ulp_u16(
        idx, du
    )
    assert torch.equal(surv_idx, torch.tensor([42], dtype=torch.int32))
    assert torch.equal(surv_du, torch.tensor([2], dtype=torch.uint16))
    assert (n_u, exact_p1m1, unit_entries, unit_pairs) == (1, 0, 70_000, 34_999)
    _assert_matches_branch_table(idx, du)

    # Balanced 35_000 +1 and 35_000 -1 on one hot index (70_000 > 65535) must cancel cleanly.
    du_bal = torch.cat(
        [
            torch.ones((35_000,), dtype=torch.uint16),
            torch.full((35_000,), 65535, dtype=torch.uint16),
        ]
    )
    s_i, s_d, nu2, ep2, ue2, up2 = gpu_coalesce_signed_ulp_u16(idx, du_bal)
    assert s_i.numel() == 0 and s_d.numel() == 0
    assert (nu2, ep2, ue2, up2) == (1, 1, 70_000, 35_000)


def test_negative_index_and_input_validation_fail_closed() -> None:
    neg_idx = torch.tensor([0, -1, 5], dtype=torch.int32)
    du = torch.tensor([1, 1, 1], dtype=torch.uint16)
    with pytest.raises(ValueError, match="Negative index"):
        gpu_coalesce_signed_ulp_u16(neg_idx, du)
    with pytest.raises(ValueError, match="Negative index"):
        gpu_coalesce_chunked_streaming(neg_idx, du, chunk_size=2)
    with pytest.raises(ValueError, match="int32"):
        gpu_coalesce_signed_ulp_u16(torch.tensor([1], dtype=torch.int64), du[:1])
    with pytest.raises(ValueError, match="uint16"):
        gpu_coalesce_signed_ulp_u16(torch.tensor([1], dtype=torch.int32), torch.tensor([1]))
    with pytest.raises(ValueError, match="Length mismatch"):
        gpu_coalesce_signed_ulp_u16(torch.tensor([1, 2], dtype=torch.int32), du[:1])
    with pytest.raises(ValueError, match="chunk_size"):
        gpu_coalesce_chunked_streaming(torch.tensor([1], dtype=torch.int32), du[:1], chunk_size=0)


def test_cpu_fallback_chunked_and_branch_table_backend_parity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(0)
    idx = torch.randint(0, 64, (512,), generator=gen, dtype=torch.int32)
    choices = torch.tensor([1, 65535, 2, 65534, 7, 65529], dtype=torch.int32)
    du = choices[torch.randint(0, choices.numel(), (512,), generator=gen)].to(torch.uint16)

    _assert_matches_branch_table(idx, du)
    chunked = gpu_coalesce_chunked_streaming(idx, du, chunk_size=128)
    direct = gpu_coalesce_signed_ulp_u16(idx, du)
    assert torch.equal(chunked[0], direct[0])
    assert torch.equal(chunked[1], direct[1])
    assert chunked[2:] == direct[2:]

    p_a = SparseTensorDelta("w", idx[:256], du[:256], DELTA_MODE_SIGNED_ULP_MOD16)
    p_b = SparseTensorDelta("w", idx[256:], du[256:], DELTA_MODE_SIGNED_ULP_MOD16)
    tel_cpu = coalesce_signed_deltas_with_telemetry([p_a, p_b], backend="cpu")
    tel_auto = coalesce_signed_deltas_with_telemetry([p_a, p_b], backend="auto")
    tel_gpu = coalesce_signed_deltas_with_telemetry([p_a, p_b], backend="gpu")
    assert get_last_fallback_reason() == "non_cuda_tensor"
    for other in (tel_auto, tel_gpu):
        assert other.exact_plus1_minus1_cancels == tel_cpu.exact_plus1_minus1_cancels
        assert other.unit_step_entries == tel_cpu.unit_step_entries
        assert other.unit_pair_cancels == tel_cpu.unit_pair_cancels
        assert other.result.unique_entries == tel_cpu.result.unique_entries
        assert torch.equal(
            other.result.patches[0].indices_i32, tel_cpu.result.patches[0].indices_i32
        )
        assert torch.equal(other.result.patches[0].values_u16, tel_cpu.result.patches[0].values_u16)

    with pytest.raises(ValueError, match="Unsupported coalesce backend"):
        coalesce_signed_deltas_with_telemetry([p_a], backend="tpu")

    ring = VersionedDeltaRing(capacity=8)
    ring.push([p_a])
    ring.push([p_b])
    table = WeightBranchTable(ring)
    w_cpu = torch.zeros((64,), dtype=torch.bfloat16)
    w_gpu = w_cpu.clone()
    out_cpu = table.checkout_delta(0, 2, target_params={"w": w_cpu}, backend="cpu")
    out_gpu = table.checkout_delta(0, 2, target_params={"w": w_gpu}, backend="gpu")
    assert torch.equal(w_cpu.view(torch.uint16), w_gpu.view(torch.uint16))
    assert out_cpu.exact_plus1_minus1_cancels == out_gpu.exact_plus1_minus1_cancels
    assert out_cpu.unit_pair_cancels == out_gpu.unit_pair_cancels


_MOD1024_BOUNDARY_NS: tuple[int, ...] = (1, 1023, 1024, 1025, 2048, 2049)
_MOD1024_PATTERNS: tuple[str, ...] = ("uniq", "last_single", "all_same")


def _make_mod1024_case(
    n: int, pattern: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int, int, int]]:
    du = torch.ones((n,), dtype=torch.uint16)
    if pattern == "uniq":
        idx = torch.arange(n, dtype=torch.int32)
        return idx, du, idx.clone(), du.clone(), (n, 0, n, 0)
    if pattern == "last_single":
        if n == 1:
            idx = torch.zeros((1,), dtype=torch.int32)
            return idx, du, idx.clone(), du.clone(), (1, 0, 1, 0)
        idx = torch.zeros((n,), dtype=torch.int32)
        idx[-1] = 1
        exp_idx = torch.tensor([0, 1], dtype=torch.int32)
        exp_du = torch.tensor([(n - 1) & 0xFFFF, 1], dtype=torch.uint16)
        return idx, du, exp_idx, exp_du, (2, 0, n, 0)
    if pattern == "all_same":
        idx = torch.zeros((n,), dtype=torch.int32)
        exp_idx = torch.tensor([0], dtype=torch.int32)
        exp_du = torch.tensor([n & 0xFFFF], dtype=torch.uint16)
        return idx, du, exp_idx, exp_du, (1, 0, n, 0)
    raise ValueError(f"Unknown pattern: {pattern}")


@pytest.mark.parametrize("n", _MOD1024_BOUNDARY_NS)
@pytest.mark.parametrize("pattern", _MOD1024_PATTERNS)
def test_mod1024_boundary_patterns_cpu_reference(n: int, pattern: str) -> None:
    idx, du, exp_idx, exp_du, exp_tel = _make_mod1024_case(n, pattern)
    got = gpu_coalesce_signed_ulp_u16(idx, du)
    assert torch.equal(got[0], exp_idx)
    assert int((got[1].to(torch.int64) - exp_du.to(torch.int64)).abs().max().item()) == 0
    assert torch.equal(got[1], exp_du)
    assert got[2:] == exp_tel
    _assert_matches_branch_table(idx, du)


@pytest.mark.skipif(
    not triton_signed_coalesce_available(),
    reason="requires CUDA/ROCm GPU with Triton",
)
@pytest.mark.parametrize("hot_index_safe", (True, False))
@pytest.mark.parametrize("n", _MOD1024_BOUNDARY_NS)
@pytest.mark.parametrize("pattern", _MOD1024_PATTERNS)
def test_mod1024_boundary_patterns_triton_gpu(n: int, pattern: str, hot_index_safe: bool) -> None:
    idx_cpu, du_cpu, exp_idx, exp_du, exp_tel = _make_mod1024_case(n, pattern)
    ref = gpu_coalesce_signed_ulp_u16(idx_cpu, du_cpu)
    got = gpu_coalesce_signed_ulp_u16(
        idx_cpu.to(device="cuda"),
        du_cpu.to(device="cuda"),
        hot_index_safe=hot_index_safe,
    )
    assert get_last_fallback_reason() is None
    got_idx = got[0].to(device="cpu")
    got_du = got[1].to(device="cpu")
    assert torch.equal(got_idx, exp_idx)
    assert torch.equal(got_idx, ref[0])
    assert int((got_du.to(torch.int64) - exp_du.to(torch.int64)).abs().max().item()) == 0
    assert torch.equal(got_du, ref[1])
    assert got[2:] == exp_tel
    assert got[2:] == ref[2:]


def test_reduce_runs_kernel_guards_oob_mask_and_singleton_tail() -> None:
    if not _sdc._HAS_TRITON:
        pytest.skip("Triton not installed")
    src = inspect.getsource(_sdc._reduce_runs_coalesced_int_kernel.fn)
    assert "m & (sid == sid_first)" in src
    assert "valid_cnt > 1" in src
