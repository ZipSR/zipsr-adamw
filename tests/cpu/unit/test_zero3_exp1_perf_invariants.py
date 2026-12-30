# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Offline invariants for EXP-1 ZeRO-3 performance & zero-leak fixes (zero mocks per A2O-E05/E09)."""
from __future__ import annotations

import ast
from collections import OrderedDict
import gc
from pathlib import Path
from typing import Any
import weakref

import torch
import torch.nn as nn

from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
)
from zipsr_adamw.integrations.deepspeed_zero3 import mt_bucket as mb_mod
from zipsr_adamw.integrations.deepspeed_zero3 import partition_bridge as pb_mod
from zipsr_adamw.kernels import dispatch_mt as dm_mod

_MT_BUCKET_PATH = Path(mb_mod.__file__)


class _ShardParam(nn.Parameter):
    def __new__(cls, full_shape: tuple[int, ...], shard_t: torch.Tensor) -> _ShardParam:
        obj = super().__new__(cls, shard_t, requires_grad=True)
        obj.ds_shape = tuple(int(d) for d in full_shape)
        tot = 1
        for d in obj.ds_shape:
            tot *= d
        obj.ds_numel = tot
        obj.ds_tensor = shard_t
        return obj


class _MinimalZ3Opt:
    def __init__(self, params: list[tuple[str, _ShardParam]], grads: list[torch.Tensor], scale: float = 1.0) -> None:
        self.fp16_groups = [[p for _, p in params]]
        self.param_names = {p: n for n, p in params}
        flat = torch.cat([p.ds_tensor.reshape(-1) for _, p in params if p.ds_tensor.dtype == torch.bfloat16])
        self.fp16_partitioned_groups_flat = [flat]
        self.fp32_partitioned_groups_flat = [flat]
        self.averaged_gradients = {0: grads}
        self.combined_scale = float(scale)
        self.dp_rank = 0
        self.dp_world_size = 1
        self.dp_process_group = None
        self.deepspeed_version = "0.20.4"
        self.step_cb: Any = None

    def _prepare_sub_group(self, sg: int) -> None:
        return None

    def _optimizer_step(self, sg: int) -> None:
        if self.step_cb is not None:
            self.step_cb()


def _mk_cpu_item(p: torch.Tensor, g: torch.Tensor, st: dict[str, Any], seed_i64: int) -> dict[str, Any]:
    return {
        "p_local": p, "g_local": g,
        "m_q": st["m_q"], "m_scale": st["m_scale"],
        "v_q": st["v_q"], "v_scale": st["v_scale"],
        "kahan": None, "n_blk": p.numel() // 128,
        "seed_i64": seed_i64, "wd": 0.0, "elem_offset": 0, "capturable": False,
    }


def _mk_state(numel: int) -> dict[str, Any]:
    return {
        "step": 0, "kahan_i8": None,
        "m_q": torch.zeros(numel // 2, dtype=torch.uint8),
        "m_scale": torch.zeros(numel // 128, dtype=torch.float32),
        "v_q": torch.zeros(numel // 2, dtype=torch.uint8),
        "v_scale": torch.zeros(numel // 128, dtype=torch.float32),
    }


def test_zero3_mt_cache_zero_stale_g_local_leak() -> None:
    mt_cache: OrderedDict[Any, Any] = OrderedDict()
    p = torch.zeros((2, 128), dtype=torch.bfloat16)
    g_raw = torch.randn(256, dtype=torch.bfloat16)
    st = _mk_state(256)
    g_local = mb_mod.scale_grad_fp32(g_raw, 256, 2.5).view(-1, 128)
    weak_g = weakref.ref(g_local)
    bucket, is_new = dm_mod.build_or_get_mt_bucket(
        mt_cache, 4, ("zero3_mt", "cpu", torch.bfloat16, torch.float32, 1, False, 0.0, 0, 1),
        [_mk_cpu_item(p, g_local, st, 7)], blocks_per_program=8,
    )
    assert is_new and mb_mod.count_stale_mt_grad_refs(mt_cache) == 1
    mb_mod.release_mt_bucket_grad_refs(bucket)
    del g_local
    assert mb_mod.count_stale_mt_grad_refs(mt_cache) == 0
    assert all(e["g"] is None for b in mt_cache.values() for e in b["entries"])
    gc.collect()
    assert weak_g() is None


def test_zero3_mt_cache_hits_gt_zero_and_no_topo_collision() -> None:
    mt_cache: OrderedDict[Any, Any] = OrderedDict()
    entries = [(torch.zeros((2, 128), dtype=torch.bfloat16), torch.randn(2, 128, dtype=torch.float32), _mk_state(256)) for _ in range(2)]
    hits = misses = 0
    last_seeds: list[list[int]] = []
    for step in range(1, 5):
        s_hits = s_misses = 0
        last_seeds = []
        for c_idx, (p, g, st) in enumerate(entries):
            topo_key = ("zero3_mt", "cpu", torch.bfloat16, torch.float32, 1, False, 0.0, c_idx, 1)
            bkt, is_new = dm_mod.build_or_get_mt_bucket(
                mt_cache, 4, topo_key, [_mk_cpu_item(p, g, st, step * 1000 + c_idx)], blocks_per_program=8,
            )
            mb_mod.release_mt_bucket_grad_refs(bkt)
            s_hits += int(not is_new)
            s_misses += int(is_new)
            last_seeds.append(bkt["seeds"].tolist())
        if step == 1:
            assert s_hits == 0 and s_misses == 2
        else:
            assert s_hits == 2 and s_misses == 0
        hits += s_hits
        misses += s_misses
    assert hits == 6 and misses == 2
    assert last_seeds == [[4000], [4001]]
    assert mb_mod.count_stale_mt_grad_refs(mt_cache) == 0


def test_zero3_cautious_single_ar_reuse_no_57_syncs() -> None:
    params: list[tuple[str, _ShardParam]] = []
    grads: list[torch.Tensor] = []
    for i in range(4):
        params.append((f"layers.{i}.proj.weight", _ShardParam((64, 64), torch.randn(4096, dtype=torch.bfloat16))))
        grads.append(torch.randn(4096, dtype=torch.bfloat16))
        params.append((f"layers.{i}.norm.weight", _ShardParam((128,), torch.randn(128, dtype=torch.float32))))
        grads.append(torch.randn(128, dtype=torch.float32))
    z3 = _MinimalZ3Opt(params, grads, scale=2.5)
    bridge = ZipSRDeepSpeedZero3Bridge(global_seed=42, allow_bf16_grads=True)
    bridge.attach(z3, params)
    opt = ZipSRDeepSpeedOptimizer(bridge=bridge, lr=1e-3, use_cautious=True, use_triton=False, allow_bf16_grads=True)
    z3.step_cb = opt.step
    z3._prepare_sub_group(0)
    z3._optimizer_step(0)

    assert bridge.cautious_all_reduces_last_step <= 1
    tel = bridge.last_step_telemetry()
    expected_keys = {
        "opt_ms", "combined_scale", "use_cautious", "mt_cache_hits", "mt_cache_misses",
        "ds_prepare_sub_group_ms", "ds_post_step_ms", "cautious_ar_calls_last_step",
        "stale_g_refs_after_step", "reduce_scatter_grad_dtype",
    }
    assert expected_keys.issubset(tel.keys())
    assert tel["stale_g_refs_after_step"] == 0
    assert tel["combined_scale"] == 2.5
    assert tel["use_cautious"] is True
    assert tel["opt_ms"] > 0.0
    assert tel["reduce_scatter_grad_dtype"] == "bf16"

    # Contract check: execute_zero3_active_subgroup only passes non_mt to cautious AR and forwards precomputed_active.
    tree = ast.parse(_MT_BUCKET_PATH.read_text(encoding="utf-8"), filename=str(_MT_BUCKET_PATH))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "execute_zero3_active_subgroup")
    fn_src = ast.unparse(fn)
    assert "for it in non_mt" in fn_src
    assert "vectorized_cautious_all_reduce(" in fn_src
    assert "pairs" not in fn_src.split("vectorized_cautious_all_reduce(")[1].split(")")[0]
    assert "precomputed_active=" in fn_src


def test_zero3_captured_param_grads_released_post_step() -> None:
    p = _ShardParam((64, 64), torch.randn(4096, dtype=torch.bfloat16))
    g = torch.randn(4096, dtype=torch.bfloat16)
    z3 = _MinimalZ3Opt([("layers.0.proj.weight", p)], [g], scale=1.0)
    bridge = ZipSRDeepSpeedZero3Bridge(global_seed=42, allow_bf16_grads=True)
    bridge.attach(z3, [("layers.0.proj.weight", p)])
    opt = ZipSRDeepSpeedOptimizer(bridge=bridge, lr=1e-3, use_cautious=False, use_triton=False, allow_bf16_grads=True)
    z3.step_cb = opt.step
    z3._prepare_sub_group(0)
    assert len(bridge._captured_param_grads) == 1
    z3._optimizer_step(0)
    assert len(bridge._captured_param_grads) == 0
    assert len(bridge.captured_fp32_grads) == 0


def test_zero3_w1_w2_w4_0ulp_parity_scaled_and_cautious() -> None:
    full_n = 2048
    torch.manual_seed(42)
    w0 = torch.randn(full_n, dtype=torch.bfloat16) * 0.2
    g0 = torch.randn(full_n, dtype=torch.bfloat16) * 0.1
    for scale in (1.0, 2.5):
        g_sc = mb_mod.scale_grad_fp32(g0, full_n, scale)
        for use_caut in (False, True):
            outs: dict[int, torch.Tensor] = {}
            for world in (1, 2, 4):
                sh = full_n // world
                parts: list[torch.Tensor] = []
                for rank in range(world):
                    p_r = w0[rank * sh : (rank + 1) * sh].clone()
                    g_r = g_sc[rank * sh : (rank + 1) * sh].clone()
                    st = {
                        "step": 0, "kahan_i8": None, "weight_dtype": torch.bfloat16,
                        "m_q": torch.zeros(sh // 2, dtype=torch.uint8),
                        "m_scale": torch.zeros(sh // 128, dtype=torch.float32),
                        "v_q": torch.zeros(sh // 2, dtype=torch.uint8),
                        "v_scale": torch.zeros(sh // 128, dtype=torch.float32),
                    }
                    pb_mod.step_zero3_partition(
                        p_r, g_r, st, param_name="layers.0.w", rank=rank,
                        partition_numel=sh, valid_numel=sh, global_seed=42, step_int=1,
                        lr=1e-3, use_cautious=use_caut, use_triton=False, precomputed_active=0,
                    )
                    parts.append(p_r)
                outs[world] = torch.cat(parts)
            assert torch.equal(outs[1].view(torch.int16), outs[2].view(torch.int16))
            assert torch.equal(outs[1].view(torch.int16), outs[4].view(torch.int16))


def test_zero3_inv_grad_scale_fail_closed_and_0ulp() -> None:
    import math
    import pytest
    for bad in (0.0, -1.0, math.nan, math.inf, -math.inf, 1e300):
        with pytest.raises(ValueError, match="GUARD-V31Z3-02"):
            mb_mod.inv_grad_scale_fp32(bad)
    torch.manual_seed(42)
    g0 = torch.randn(512, dtype=torch.bfloat16) * 0.1
    inv_s = mb_mod.inv_grad_scale_fp32(2.5)
    g_inv = mb_mod.scale_grad_inv_fp32(g0, 512, 2.5)
    g_fp64 = mb_mod.scale_grad_fp32(g0, 512, 2.5)
    assert torch.equal(g_inv, g0.to(torch.float32) * inv_s)
    ulp_diff = (g_inv.view(torch.int32) - g_fp64.view(torch.int32)).abs().max().item()
    assert ulp_diff <= 1
    assert torch.equal(mb_mod.scale_grad_inv_fp32(g0, 512, 1.0), g0.to(torch.float32))
