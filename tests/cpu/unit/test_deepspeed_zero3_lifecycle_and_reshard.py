# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_deepspeed_zero3_mvp, test_deepspeed_zero3_stage3_lifecycle, test_deepspeed_zero3_ckpt_reshard)."""
from __future__ import annotations

# --- consolidated from test_deepspeed_zero3_mvp.py ---
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from zipsr_adamw.integrations.auto_config import auto_zipsr
from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
    apply_openrlhf_zipsr_ds_policy,
    assert_zero_copy_alias,
    build_zipsr_ds_config,
    classify_zero3_param,
    make_zipsr_ds_optimizer,
    route_axolotl_zipsr_ds,
    route_llamafactory_zipsr_ds,
    validate_rocm_no_jit,
    validate_zero3_ds_config,
)
from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import (
    capture_fp32_grad_view,
    wrap_partition_view_2d,
)


class _Zero3ContainerStub:
    """Lightweight duck container mirroring ZeRO-3 `fp16/fp32_partitioned_groups_flat`."""

    def __init__(self, fp16_flats: list[torch.Tensor], fp32_flats: list[torch.Tensor], grad_fp32: torch.Tensor) -> None:
        self.fp16_partitioned_groups_flat = fp16_flats
        self.fp32_partitioned_groups_flat = fp32_flats
        self.aliased_fp32_sub_groups: set[int] = set()
        self.grad_partitions_flat_buffers = {torch.float32: grad_fp32}
        self.averaged_gradients: dict[int, list[torch.Tensor]] = {0: [grad_fp32]}


class _EnabledScaler:
    def is_enabled(self) -> bool:
        return True


@dataclass
class _TrainerArgs:
    learning_rate: float = 2e-5
    weight_decay: float = 0.01


def test_eight_fail_closed_guards_and_rocm_no_jit() -> None:
    base = build_zipsr_ds_config()
    assert "optimizer" not in base
    assert base["bf16"]["bf16_master_weights_and_grads"] is True
    assert validate_rocm_no_jit(base, env={"DS_BUILD_OPS": "0"}) is True

    bad_key_cfg = build_zipsr_ds_config()
    bad_key_cfg["bf16"] = {**bad_key_cfg["bf16"], "bf16_master_weights_and_gradients": True}
    with pytest.raises(ValueError, match="bf16_master_weights_and_grads"):
        validate_zero3_ds_config(bad_key_cfg)

    for bad_ver in ("0.17.0", "0.18.6", "0.19.7"):
        with pytest.raises(ValueError, match="0.20.2"):
            validate_zero3_ds_config(base, deepspeed_version=bad_ver)

    validate_zero3_ds_config(base, deepspeed_version="0.20.2")

    fp16_cfg = build_zipsr_ds_config()
    fp16_cfg["fp16"] = {"enabled": True}
    with pytest.raises(ValueError, match="fp16"):
        validate_zero3_ds_config(fp16_cfg)
    with pytest.raises(ValueError, match="GradScaler"):
        validate_zero3_ds_config(base, scaler=_EnabledScaler())
    with pytest.raises(ValueError, match="step_in_backward"):
        validate_zero3_ds_config(base, step_in_backward=True)

    off_opt = build_zipsr_ds_config()
    off_opt["zero_optimization"]["offload_optimizer"] = {"device": "cpu"}
    with pytest.raises(ValueError, match="offload_optimizer"):
        validate_zero3_ds_config(off_opt)

    off_par = build_zipsr_ds_config()
    off_par["zero_optimization"]["offload_param"] = {"device": "nvme"}
    with pytest.raises(ValueError, match="offload_param"):
        validate_zero3_ds_config(off_par)

    q_cfg = build_zipsr_ds_config()
    q_cfg["zero_optimization"]["zero_quantized_weights"] = True
    with pytest.raises(ValueError, match="zero_quantized_weights"):
        validate_zero3_ds_config(q_cfg)

    hpz_cfg = build_zipsr_ds_config()
    hpz_cfg["zero_optimization"]["zero_hpz_partition_size"] = 2
    with pytest.raises(ValueError, match="zero_hpz_partition_size"):
        validate_zero3_ds_config(hpz_cfg)

    for ext in ("zenflow", "super_offload", "reflow"):
        ext_cfg = build_zipsr_ds_config()
        ext_cfg[ext] = True
        with pytest.raises(ValueError, match=ext):
            validate_zero3_ds_config(ext_cfg)

    with pytest.raises(ValueError, match="DS_BUILD_OPS=0"):
        validate_rocm_no_jit(base, env={"DS_BUILD_OPS": "1"})


def test_wbf_z3_01_02_03_gap_a_and_trainer_routes() -> None:
    # WBF-Z3-01: 1D ds_tensor -> 2D zero-copy view preserving data_ptr().
    ds_1d = torch.zeros(1024, dtype=torch.bfloat16)
    v2d = wrap_partition_view_2d(ds_1d, 1024, block_size=128)
    assert v2d.shape == (8, 128) and v2d.data_ptr() == ds_1d.data_ptr()
    ve = wrap_partition_view_2d(ds_1d, 1024, emb_rowv_cols=64)
    assert ve.shape == (16, 64) and ve.data_ptr() == ds_1d.data_ptr()

    # Non-divisible W=3 fallback warning.
    with pytest.warns(UserWarning, match="not divisible"):
        cls_w3 = classify_zero3_param("layers.0.q_proj.weight", (4096, 4096), 4096 * 4096, 3)
    assert cls_w3 == "fp32_island"
    assert classify_zero3_param("layers.0.mlp.weight", (4096, 4096), 4096 * 4096, 4) == "trunk_4bit"
    assert classify_zero3_param("embed_tokens.weight", (4096, 128), 4096 * 128, 4, emb_state_mode="row_v_int8_m") == "emb_rowv"

    # Gap A re-alias + WBF-Z3-03 sub-BF16-ULP FP32 gradient preservation.
    p_bf16 = torch.ones(512, dtype=torch.bfloat16)
    p_fp32_island = torch.ones(64, dtype=torch.float32)
    g_fp32 = torch.zeros(512, dtype=torch.float32)
    z3_ok = _Zero3ContainerStub([p_bf16, p_fp32_island], [p_bf16, p_fp32_island.clone()], g_fp32)
    bridge = ZipSRDeepSpeedZero3Bridge(global_seed=13)
    assert bridge.attach(z3_ok) == 2
    assert z3_ok.fp32_partitioned_groups_flat[1].data_ptr() == p_fp32_island.data_ptr()
    assert 1 in z3_ok.aliased_fp32_sub_groups

    # Sub-BF16-ULP accumulation: 100 micro-steps of 1e-5 added to 1.0 would vanish in BF16!
    g_fp32.fill_(1.0)
    g_view = bridge.capture_pre_prepare_grads(z3_ok, 0)
    for _ in range(100):
        g_view.add_(1e-5)
    assert float(g_view[0].item()) == pytest.approx(1.001, abs=5e-6)
    assert g_view.to(torch.bfloat16)[0].item() == pytest.approx(1.0)

    # Bad alias detection (KS-Z3-ALIAS) + truncated BF16 grad rejection.
    z3_bad = _Zero3ContainerStub([p_bf16], [p_bf16.clone()], torch.zeros(512, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="KS-Z3-ALIAS"):
        assert_zero_copy_alias(z3_bad)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        capture_fp32_grad_view(z3_bad, 0, preserve_fp32=True)

    # Five trainer thin routes + auto_zipsr integration + state_dict roundtrip.
    raw_cfg: dict[str, Any] = build_zipsr_ds_config()
    raw_cfg["optimizer"] = {"type": "AdamW"}
    c1, o1 = route_llamafactory_zipsr_ds(raw_cfg)
    c2, o2 = route_axolotl_zipsr_ds(raw_cfg)
    c3, o3 = apply_openrlhf_zipsr_ds_policy(raw_cfg)
    o4 = make_zipsr_ds_optimizer(torch.nn.Linear(8, 8), _TrainerArgs())
    o5 = auto_zipsr(torch.nn.Linear(64, 64), backend="cpu", deepspeed_zero3=True)
    for c in (c1, c2, c3):
        assert "optimizer" not in c and c["zero_allow_untested_optimizer"] is True
    for o in (o1, o2, o3, o4, o5):
        assert isinstance(o, ZipSRDeepSpeedOptimizer) and o.preserve_grad_accum_dtype is True
    sd = o1.state_dict()
    o2.load_state_dict(sd)
    assert o2.state_dict()["zipsr_meta"] == sd["zipsr_meta"]

# --- consolidated from test_deepspeed_zero3_stage3_lifecycle.py ---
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

# --- consolidated from test_deepspeed_zero3_ckpt_reshard.py ---
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.integrations.deepspeed_zero3 import (
    export_zero3_bf16_safetensors,
    reshard_4bit_state,
    reshard_4bit_state_direct,
    validate_muon_dion_zero3_route,
)


def _make_shards(world: int, blks_per_rank: int, *, with_kahan: bool = True) -> list[dict[str, torch.Tensor]]:
    torch.manual_seed(7)
    shards: list[dict[str, torch.Tensor]] = []
    for _ in range(world):
        row: dict[str, torch.Tensor] = {
            "m_q": torch.randint(0, 256, (blks_per_rank * 64,), dtype=torch.uint8),
            "v_q": torch.randint(0, 256, (blks_per_rank * 64,), dtype=torch.uint8),
            "m_scale": torch.rand(blks_per_rank, dtype=torch.float32) + 0.01,
            "v_scale": torch.rand(blks_per_rank, dtype=torch.float32) + 0.01,
        }
        if with_kahan:
            row["kahan_i8"] = torch.randint(-120, 120, (blks_per_rank * 128,), dtype=torch.int8)
        shards.append(row)
    return shards


def test_reshard_8_to_4_0ulp_exact_and_aligned_4_to_3() -> None:
    shards8 = _make_shards(8, 2, with_kahan=True)
    total_numel = 8 * 2 * 128
    mode, shards4 = reshard_4bit_state(shards8, total_numel=total_numel, old_world=8, new_world=4)
    assert mode == "direct_block128_0ulp" and len(shards4) == 4
    for key in ("m_q", "v_q", "m_scale", "v_scale", "kahan_i8"):
        orig_cat = torch.cat([s[key] for s in shards8], dim=0)
        new_cat = torch.cat([s[key] for s in shards4], dim=0)
        assert torch.equal(orig_cat, new_cat), f"0-ULP mismatch on {key}"

    with pytest.raises(ValueError, match="non-divisible"):
        reshard_4bit_state_direct(shards8, total_numel=total_numel, old_world=8, new_world=3)

    # Hunk 3 alignment path: 4->3 zero-dequantization slice with tail padding.
    shards4_in = _make_shards(4, 2, with_kahan=False)
    mode_al, shards3_al = reshard_4bit_state(
        shards4_in, total_numel=4 * 2 * 128, old_world=4, new_world=3, zero_partition_alignment=128
    )
    assert mode_al == "aligned128_direct_0ulp" and len(shards3_al) == 3
    assert sum(int(s["valid_numel"]) for s in shards3_al) == 4 * 2 * 128
    assert torch.equal(
        torch.cat([s["m_scale"] for s in shards3_al])[:8],
        torch.cat([s["m_scale"] for s in shards4_in]),
    )


def test_reshard_4_to_3_default_lossless_fp32_vs_opt_in_rebin() -> None:
    shards4 = _make_shards(4, 2, with_kahan=True)
    total_numel = 4 * 2 * 128
    mode_def, out_fp32 = reshard_4bit_state(shards4, total_numel=total_numel, old_world=4, new_world=3)
    assert mode_def == "fp32_streaming_lossless" and len(out_fp32) == 3
    assert all(bool(s["fp32_state"]) for s in out_fp32)
    assert sum(int(s["valid_numel"]) for s in out_fp32) == total_numel
    assert torch.equal(
        torch.cat([s["kahan_i8"] for s in out_fp32]),
        torch.cat([s["kahan_i8"] for s in shards4]),
    )

    mode_rebin, out_rebin = reshard_4bit_state(
        shards4, total_numel=total_numel, old_world=4, new_world=3, allow_lossy_rebin=True
    )
    assert mode_rebin == "lossy_rebin_4bit" and len(out_rebin) == 3
    assert all(bool(s["lossy_rebin"]) and not bool(s["fp32_state"]) for s in out_rebin)
    assert all(s["m_q"].dtype == torch.uint8 and s["m_scale"].dtype == torch.float32 for s in out_rebin)


def test_zero_fp32_ram_safetensors_export_and_cve_guards(tmp_path: Path) -> None:
    s0, s1 = tmp_path / "r0.pt", tmp_path / "r1.pt"
    t0 = torch.randn(128, dtype=torch.bfloat16)
    t1 = torch.randn(128, dtype=torch.bfloat16)
    torch.save({"w": t0}, s0)
    torch.save({"w": t1}, s1)
    out = tmp_path / "exported.safetensors"
    rep = export_zero3_bf16_safetensors([Path("r0.pt"), Path("r1.pt")], Path("exported.safetensors"), base_dir=tmp_path)
    assert rep["tensor_count"] == 2 and rep["fp32_bytes_present"] == 0 and rep["zero_fp32_ram_cast"] is True

    # Confirm zero numpy dependency inside an isolated child interpreter.
    import os
    import subprocess
    repo_src = str(Path(__file__).resolve().parents[3] / "src")
    env = dict(os.environ, PYTHONPATH=repo_src)
    proc = subprocess.run(
        [sys.executable, "-c", (
            "import sys; from pathlib import Path; sys.modules['numpy'] = None; "
            "from zipsr_adamw.integrations.deepspeed_zero3 import export_zero3_bf16_safetensors; "
            f"d = Path({str(tmp_path)!r}); "
            "r = export_zero3_bf16_safetensors([Path('r0.pt'), Path('r1.pt')], Path('no_np.safetensors'), base_dir=d); "
            "assert r['tensor_count'] == 2 and r['fp32_bytes_present'] == 0"
        )],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr

    raw = out.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw[8 + hdr_len :]
    assert hdr["shard0.w"]["dtype"] == "BF16" and hdr["shard1.w"]["dtype"] == "BF16"
    a0, b0 = hdr["shard0.w"]["data_offsets"]
    rec0 = torch.frombuffer(bytearray(payload[a0:b0]), dtype=torch.bfloat16)
    assert torch.equal(rec0, t0)

    # CVE-2026-65920 traversal + absolute + symlink rejections.
    with pytest.raises(ValueError, match="traversal"):
        export_zero3_bf16_safetensors([Path("../escape.pt")], Path("exported.safetensors"), base_dir=tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        export_zero3_bf16_safetensors([s0], out, base_dir=tmp_path)
    sym = tmp_path / "sym.pt"
    sym.symlink_to(s0)
    with pytest.raises(ValueError, match="symlink"):
        export_zero3_bf16_safetensors([Path("sym.pt")], Path("exported.safetensors"), base_dir=tmp_path)


def test_muon_dion_row_divisibility_and_cli_hook(tmp_path: Path) -> None:
    ok_d, why_d = validate_muon_dion_zero3_route((512, 256), 128 * 256, has_sharded_comm_hook=True, use_dion_sharded=True)
    assert ok_d and why_d == "dion_sharded_row_aligned"
    ok_m, why_m = validate_muon_dion_zero3_route((512, 256), 128 * 256, has_sharded_comm_hook=True)
    assert ok_m and why_m == "muon_row_aligned"
    bad_div, msg_div = validate_muon_dion_zero3_route((512, 256), 1000, has_sharded_comm_hook=True)
    assert not bad_div and "FSDP2" in msg_div
    bad_hook, msg_hook = validate_muon_dion_zero3_route((512, 256), 128 * 256, has_sharded_comm_hook=False)
    assert not bad_hook and "comm hook" in msg_hook

    # CLI hook test (`zipsr-convert reshard-zero3`).
    shards4 = _make_shards(4, 2, with_kahan=False)
    paths: list[str] = []
    for idx, sh in enumerate(shards4):
        p = tmp_path / f"in_{idx}.pt"
        torch.save(sh, p)
        paths.append(str(p))
    out_dir = tmp_path / "out2"
    rc = convert_main([
        "reshard-zero3", "--shards", *paths, "--out", str(out_dir),
        "--old-world", "4", "--new-world", "2", "--total-numel", str(4 * 2 * 128),
    ])
    assert rc == 0 and (out_dir / "shard_r0.pt").exists() and (out_dir / "shard_r1.pt").exists()
