# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""High-fidelity `Stage3` lifecycle tests for `Z3-3` (`P0-Z3-LIVE-01/02`, `P1-Z3-LIVE-04(3)`)."""
from __future__ import annotations

from typing import Any

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
)


class _ShardedParam:
    """Minimal Stage3 parameter descriptor with `ds_tensor`, `ds_shape`, and `ds_numel`."""

    def __init__(self, full: torch.Tensor, rank: int, world: int) -> None:
        self.ds_shape = tuple(int(d) for d in full.shape)
        self.ds_numel = int(full.numel())
        part = (self.ds_numel + world - 1) // world
        lo = rank * part
        hi = min(self.ds_numel, lo + part)
        pad = max(0, part - max(0, hi - lo))
        sl = full.reshape(-1)[lo:hi].clone()
        self.ds_tensor = torch.cat([sl, torch.zeros(pad, dtype=full.dtype)]) if pad > 0 else sl
        self.shape = self.ds_shape

    def numel(self) -> int:
        return 0


class _Stage3EngineOptDuck:
    """High-fidelity duck mirroring `DeepSpeedZeroOptimizer_Stage3` subgroup lifecycle."""

    def __init__(
        self,
        optimizer: ZipSRDeepSpeedOptimizer,
        fp16_groups: list[list[_ShardedParam]],
        fp16_flats: list[torch.Tensor],
        fp32_flats: list[torch.Tensor],
        *,
        dp_rank: int,
        dp_world_size: int,
        combined_scale: float = 1.0,
    ) -> None:
        self.optimizer = optimizer
        self.fp16_groups = fp16_groups
        self.fp16_partitioned_groups_flat = fp16_flats
        self.fp32_partitioned_groups_flat = fp32_flats
        self.aliased_fp32_sub_groups: set[int] = set()
        self.averaged_gradients: dict[int, list[torch.Tensor]] = {}
        self.dp_rank = dp_rank
        self.dp_world_size = dp_world_size
        self.combined_scale = combined_scale

    def _prepare_sub_group(self, sg: int) -> None:
        # Mirror stage3.py:2935 truncating averaged_gradients[sg] down to BF16!
        self.averaged_gradients[sg] = [g.to(dtype=torch.bfloat16) for g in self.averaged_gradients[sg]]

    def _optimizer_step(self, sg: int) -> None:
        # Mirror stage3.py:1370 replacing param_groups[0]['params'] with flat 1D buffer.
        self.optimizer.param_groups[0]["params"] = [self.fp32_partitioned_groups_flat[sg]]
        self.optimizer.step()

    def run_step(self, grads_by_sg: dict[int, list[torch.Tensor]]) -> None:
        for sg, g_list in grads_by_sg.items():
            self.averaged_gradients[sg] = [g.clone() for g in g_list]
            self._prepare_sub_group(sg)
            self._optimizer_step(sg)


def _make_mixed_model_tensors() -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
    torch.manual_seed(2026)
    w_trunk = (torch.randn(16, 128, dtype=torch.bfloat16) * 0.2).contiguous()  # 2048 elems (divisible by 128*4=512)
    w_norm = (torch.ones(64, dtype=torch.float32) * 0.9).contiguous()  # 1D fp32_island
    g_trunk_0 = (torch.randn(16, 128, dtype=torch.float32) * 0.05).contiguous()
    g_trunk_1 = (torch.randn(16, 128, dtype=torch.float32) * 0.05).contiguous()
    g_norm_0 = torch.full((64,), 1e-5, dtype=torch.float32)  # sub-BF16-ULP on norm
    g_norm_1 = torch.full((64,), 1e-5, dtype=torch.float32)
    return (
        [("layers.0.mlp.weight", w_trunk), ("layers.0.norm.weight", w_norm)],
        [("g0", g_trunk_0 + g_trunk_1), ("g1", g_norm_0 + g_norm_1)],
    )


def test_optimizer_subclass_and_unattached_step_fail_closed() -> None:
    assert issubclass(ZipSRDeepSpeedOptimizer, torch.optim.Optimizer)
    lin = torch.nn.Linear(8, 8)
    opt = ZipSRDeepSpeedOptimizer(lin.parameters(), lr=1e-3, weight_decay=0.05)
    assert isinstance(opt, torch.optim.Optimizer) and opt.preserve_grad_accum_dtype is True
    with pytest.raises(RuntimeError, match="bridge.attach"):
        opt.step()


def test_stage3_lifecycle_sg01_grad_accum2_combined_scale_and_w1_vs_w4_0bit() -> None:
    named_full, g_tot = _make_mixed_model_tensors()
    w_trunk_init, w_norm_init = named_full[0][1], named_full[1][1]
    g_trunk_full, g_norm_full = g_tot[0][1].reshape(-1), g_tot[1][1].reshape(-1)
    comb_scale = 2.5

    def _run_world(world: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        rank_trunks: list[torch.Tensor] = []
        rank_norms: list[torch.Tensor] = []
        all_states: dict[str, Any] = {}
        for r in range(world):
            p_t = _ShardedParam(w_trunk_init, r, world)
            p_n = _ShardedParam(w_norm_init, r, world)
            bridge = ZipSRDeepSpeedZero3Bridge(global_seed=31, min_numel=512)
            opt = ZipSRDeepSpeedOptimizer(bridge=bridge, lr=1e-2, weight_decay=0.1, use_cautious=False)
            z3 = _Stage3EngineOptDuck(
                opt, [[p_t], [p_n]], [p_t.ds_tensor, p_n.ds_tensor], [p_t.ds_tensor, p_n.ds_tensor.clone()],
                dp_rank=r, dp_world_size=world, combined_scale=comb_scale,
            )
            # Attach closes Gap A on sg=1 (fp32_island), maps names, and wraps Stage3 hooks.
            checked = bridge.attach(z3, named_params=[("layers.0.mlp.weight", p_t), ("layers.0.norm.weight", p_n)])
            assert checked == 2 and 1 in z3.aliased_fp32_sub_groups
            assert z3.fp32_partitioned_groups_flat[1].data_ptr() == p_n.ds_tensor.data_ptr()

            part_t = p_t.ds_tensor.numel()
            part_n = p_n.ds_tensor.numel()
            gt_sl = g_trunk_full[r * part_t : min(g_trunk_full.numel(), (r + 1) * part_t)].clone()
            gn_sl = g_norm_full[r * part_n : min(g_norm_full.numel(), (r + 1) * part_n)].clone()
            # Two grad_accum micro-steps accumulated into FP32 before _prepare_sub_group!
            z3.run_step({0: [gt_sl], 1: [gn_sl]})
            assert z3.averaged_gradients[0][0].dtype == torch.bfloat16  # truncated AFTER our capture
            assert z3.averaged_gradients[1][0].dtype == torch.bfloat16
            vt = max(0, min(part_t, p_t.ds_numel - r * part_t))
            vn = max(0, min(part_n, p_n.ds_numel - r * part_n))
            rank_trunks.append(p_t.ds_tensor[:vt].clone())
            rank_norms.append(p_n.ds_tensor[:vn].clone())
            if r == 0:
                all_states = bridge.states
        return torch.cat(rank_trunks, dim=0), torch.cat(rank_norms, dim=0), all_states

    t1, n1, st1 = _run_world(1)
    t4, n4, st4 = _run_world(4)
    assert torch.equal(t1, t4), "W=1 vs W=4 trunk_4bit 0-bit mismatch!"
    assert torch.equal(n1, n4), "W=1 vs W=4 fp32_island 0-bit mismatch!"
    assert "m_q" in st1["layers.0.mlp.weight"] and "m_q" in st4["layers.0.mlp.weight"]
    assert bool(st1["layers.0.norm.weight"]["fp32_island"]) is True

    # Confirm sub-BF16-ULP gradient survived stage3.py:2935 truncation + combined_scale division.
    assert not torch.equal(n1, w_norm_init), "fp32_island norm did not move under sub-BF16-ULP grad!"
    # Confirm 1D norm used wd=0.0 (exact match vs analytical AdamW step 1 with g / comb_scale).
    g_eff = g_norm_full / comb_scale
    expected_n1 = w_norm_init - 1e-2 * g_eff / (g_eff.abs() + 1e-8)
    assert torch.allclose(n1, expected_n1, atol=1e-6)

    # Confirm valid_n == 0 padded tail rank is safely skipped without allocating state.
    p_tiny = _ShardedParam(torch.ones(2, dtype=torch.float32), 3, 4)
    br_tail = ZipSRDeepSpeedZero3Bridge(global_seed=31)
    opt_tail = ZipSRDeepSpeedOptimizer(bridge=br_tail, lr=1e-2)
    z3_tail = _Stage3EngineOptDuck(opt_tail, [[p_tiny]], [p_tiny.ds_tensor], [p_tiny.ds_tensor], dp_rank=3, dp_world_size=4)
    br_tail.attach(z3_tail, named_params=[("tiny.bias", p_tiny)])
    z3_tail.run_step({0: [torch.ones_like(p_tiny.ds_tensor)]})
    assert "tiny.bias" not in br_tail.states


def test_cautious_scalar_device_and_pre_step_ordering() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_src = str(Path(__file__).resolve().parents[3] / "src")
    code = (
        "import torch, torch.distributed as dist\n"
        "from zipsr_adamw.integrations.deepspeed_zero3 import partition_bridge as pb\n"
        "events = []\n"
        "dist.is_initialized = lambda: True\n"
        "dist.all_reduce = lambda t, op=None, group=None: events.append(f'all_reduce:{t.device.type}:{t.dtype}')\n"
        "orig = pb.step_quant_cpu_or_eager\n"
        "def spy(*a, **kw):\n"
        "    events.append('kernel_step')\n"
        "    return orig(*a, **kw)\n"
        "pb.step_quant_cpu_or_eager = spy\n"
        "p = torch.ones(512, dtype=torch.bfloat16)\n"
        "g = torch.full((512,), 0.01, dtype=torch.float32)\n"
        "st = {'step': 0, 'm_q': torch.zeros(256, dtype=torch.uint8), 'm_scale': torch.zeros(4),\n"
        "      'v_q': torch.zeros(256, dtype=torch.uint8), 'v_scale': torch.zeros(4), 'kahan_i8': None}\n"
        "_off, act = pb.step_zero3_partition(p, g, st, param_name='layers.0.mlp.weight', rank=0,\n"
        "    partition_numel=512, valid_numel=512, global_seed=5, step_int=1, lr=1e-3,\n"
        "    use_cautious=True, process_group=object())\n"
        "assert act == 512 and events == ['all_reduce:cpu:torch.int64', 'kernel_step'], events\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, PYTHONPATH=repo_src),
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_bf16_island_rmsnorm_w1_w2_w4_even_and_odd_offset_0bit_parity() -> None:
    """Confirm `Z3-5` eliminates rank-1 Philox collision for BF16 1D RMSNorm (even & odd offsets)."""
    from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import step_fp32_island_partition

    torch.manual_seed(2027)
    w_init = torch.ones(512, dtype=torch.bfloat16)
    grads = [torch.randn(512, dtype=torch.float32) * 0.002 for _ in range(3)]
    param_name = "layers.0.input_layernorm.weight"

    def _run_splits(slices: list[tuple[int, int]]) -> torch.Tensor:
        out_parts: list[torch.Tensor] = []
        for rank, (lo, valid_n) in enumerate(slices):
            p_sl = w_init[lo : lo + valid_n].clone()
            st = {
                "step": 0,
                "exp_avg": torch.zeros(valid_n, dtype=torch.float32),
                "exp_avg_sq": torch.zeros(valid_n, dtype=torch.float32),
                "fp32_island": True,
            }
            for g_full in grads:
                step_fp32_island_partition(
                    p_sl, g_full[lo : lo + valid_n].clone(), st, valid_numel=valid_n,
                    lr=1e-3, wd=0.0, use_cautious=False, global_seed=41,
                    param_name=param_name, rank=rank, partition_numel=valid_n,
                    global_elem_offset=lo,
                )
            out_parts.append(p_sl)
        return torch.cat(out_parts, dim=0)

    w1 = _run_splits([(0, 512)])
    w2_even = _run_splits([(0, 256), (256, 256)])
    w4_even = _run_splits([(0, 128), (128, 128), (256, 128), (384, 128)])
    # Odd global_elem_offset boundaries (255, 257, 383) exercise hi/lo u16 pair slicing.
    w2_odd = _run_splits([(0, 255), (255, 257)])
    w4_odd = _run_splits([(0, 127), (127, 130), (257, 126), (383, 129)])

    for label, cand in (("W=2 even", w2_even), ("W=4 even", w4_even), ("W=2 odd", w2_odd), ("W=4 odd", w4_odd)):
        assert torch.equal(w1, cand), f"0-bit mismatch vs W=1 on {label} BF16 RMSNorm"

    # Negative check: rank-1 [256..511] must NOT reuse rank-0 [0..255] Philox stream.
    p_ref = w_init[256:512].clone()
    p_bug = w_init[256:512].clone()
    st_ref = {"step": 0, "exp_avg": torch.zeros(256), "exp_avg_sq": torch.zeros(256), "fp32_island": True}
    st_bug = {"step": 0, "exp_avg": torch.zeros(256), "exp_avg_sq": torch.zeros(256), "fp32_island": True}
    step_fp32_island_partition(p_ref, grads[0][256:512].clone(), st_ref, valid_numel=256, lr=1e-3, global_seed=41, param_name=param_name, rank=1, partition_numel=256, global_elem_offset=256)
    step_fp32_island_partition(p_bug, grads[0][256:512].clone(), st_bug, valid_numel=256, lr=1e-3, global_seed=41, param_name=param_name, rank=0, partition_numel=256, global_elem_offset=0)
    assert not torch.equal(p_ref, p_bug), "Expected offset=256 and offset=0 to produce distinct SR streams"
