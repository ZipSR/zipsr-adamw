# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_zero3_cross_offset_and_bf16_grads, test_zero3_exp1_perf_invariants, test_zero3_rl_guards_and_engram_hooks)."""
from __future__ import annotations

# --- consolidated from test_zero3_cross_offset_and_bf16_grads.py ---
import ast
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    ZipSRDeepSpeedZero3Bridge,
    make_zipsr_ds_optimizer,
)
from zipsr_adamw.integrations.deepspeed_zero3.mt_bucket import (
    group_zero3_mt_buckets,
    scale_grad_fp32,
)
from zipsr_adamw.integrations.deepspeed_zero3.partition_bridge import (
    _alloc_4bit_state,
    capture_fp32_grad_view,
    step_zero3_partition,
)
from zipsr_adamw.kernels.dispatch_mt import build_or_get_mt_bucket

_SHELLS_PATH = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "shells.py"


def _make_sharded_param(ds_tensor: torch.Tensor, ds_numel: int) -> torch.nn.Parameter:
    p = torch.nn.Parameter(ds_tensor, requires_grad=False)
    p.ds_tensor = ds_tensor  # type: ignore[attr-defined]
    p.ds_shape = (2, ds_numel // 2)  # type: ignore[attr-defined]
    p.ds_numel = ds_numel  # type: ignore[attr-defined]
    return p


class _SubgroupStateHarness:
    def __init__(self, params: list[torch.nn.Parameter], grads: list[torch.Tensor], *, scale: float = 1.0) -> None:
        self.fp16_groups = [params]
        self.fp16_partitioned_groups_flat = [torch.empty(0)]
        self.fp32_partitioned_groups_flat = [torch.empty(0)]
        self.averaged_gradients: dict[int, list[torch.Tensor]] = {0: grads}
        self.grad_partitions_flat_buffers: dict[torch.dtype, torch.Tensor] = {grads[0].dtype: grads[0]}
        self.combined_scale = scale
        self.dp_rank = 1
        self.dp_world_size = 2

    def _prepare_sub_group(self, sub_group_id: int) -> None:
        return None

    def _optimizer_step(self, sub_group_id: int) -> None:
        return None


def test_shells_has_elem_offsets_ast_dce_standalone() -> None:
    tree = ast.parse(_SHELLS_PATH.read_text(encoding="utf-8"), filename=str(_SHELLS_PATH))
    bad: list[int] = []
    found = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        if isinstance(node.test, ast.BoolOp) and any(
            isinstance(v, ast.Name) and v.id == "HAS_ELEM_OFFSETS" for v in node.test.values
        ):
            bad.append(node.lineno)
        elif isinstance(node.test, ast.Name) and node.test.id == "HAS_ELEM_OFFSETS":
            found = True
    assert not bad, f"HAS_ELEM_OFFSETS must be standalone ast.If for Triton 3.3.0 DCE: {bad}"
    assert found, "Expected standalone `if HAS_ELEM_OFFSETS:` in shells.py"


def test_dispatch_mt_static_sig_includes_elem_offset() -> None:
    torch.manual_seed(7)
    p = torch.randn(2, 128, dtype=torch.bfloat16)
    g = torch.randn(2, 128, dtype=torch.float32)
    st = _alloc_4bit_state(256, torch.device("cpu"), torch.bfloat16)
    cache: OrderedDict[Any, Any] = OrderedDict()

    def _mk(off: int) -> list[dict[str, Any]]:
        return [{
            "p_local": p, "g_local": g, "m_q": st["m_q"], "m_scale": st["m_scale"],
            "v_q": st["v_q"], "v_scale": st["v_scale"], "kahan": None,
            "n_blk": 2, "seed_i64": 17, "wd": 0.01, "elem_offset": off,
        }]

    b0, new0 = build_or_get_mt_bucket(cache, 8, ("k",), _mk(0), blocks_per_program=8)
    assert new0 and not b0["has_elem_offsets"] and b0["entries"][0]["elem_offset"] == 0
    b1, new1 = build_or_get_mt_bucket(cache, 8, ("k",), _mk(256), blocks_per_program=8)
    assert new1 and b1["has_elem_offsets"] and b1["elem_offsets"].tolist() == [256]
    assert b1["entries"][0]["elem_offset"] == 256
    _b2, new2 = build_or_get_mt_bucket(cache, 8, ("k",), _mk(256), blocks_per_program=8)
    assert not new2


def test_allow_bf16_grads_strict_bool_and_mismatch_guards() -> None:
    with pytest.raises(TypeError, match="bool"):
        ZipSRDeepSpeedZero3Bridge(allow_bf16_grads=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        ZipSRDeepSpeedOptimizer(allow_bf16_grads=None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        make_zipsr_ds_optimizer(torch.nn.Linear(4, 4), allow_bf16_grads="yes")  # type: ignore[arg-type]

    br_true = ZipSRDeepSpeedZero3Bridge(allow_bf16_grads=True)
    opt_inherit = ZipSRDeepSpeedOptimizer(bridge=br_true)
    assert opt_inherit.allow_bf16_grads is True
    with pytest.raises(ValueError, match="mismatch"):
        ZipSRDeepSpeedOptimizer(bridge=br_true, allow_bf16_grads=False)


def test_wbf_z3_03_bf16_grad_default_reject_optin_accept_and_fp16_reject() -> None:
    torch.manual_seed(31)
    n = 4096
    base = torch.randn(n, dtype=torch.bfloat16) * 0.1
    p0 = _make_sharded_param(base.clone(), n * 2)
    g_bf16 = torch.randn(n, dtype=torch.bfloat16) * 0.05
    g_fp16 = torch.randn(n, dtype=torch.float16) * 0.05

    # 1. Default allow_bf16_grads=False rejects BF16.
    eng_def = _SubgroupStateHarness([p0], [g_bf16])
    br_def = ZipSRDeepSpeedZero3Bridge(global_seed=5, min_numel=4096)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_def.capture_pre_prepare_grads(eng_def, 0)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_def._capture_subgroup_param_grads(eng_def, 0)

    # 2. Explicit opt-in allow_bf16_grads=True accepts BF16 at scale=1.0 and scale=2.0.
    for sc in (1.0, 2.0):
        p_a = _make_sharded_param(base.clone(), n * 2)
        eng_ok = _SubgroupStateHarness([p_a], [g_bf16.clone()], scale=sc)
        br_ok = ZipSRDeepSpeedZero3Bridge(global_seed=5, min_numel=4096, allow_bf16_grads=True)
        br_ok.attach(eng_ok, named_params=[("layer.0.w", p_a)])
        v = br_ok.capture_pre_prepare_grads(eng_ok, 0)
        assert v.dtype == torch.bfloat16
        opt = ZipSRDeepSpeedOptimizer(bridge=br_ok, lr=1e-3, weight_decay=0.01)
        eng_ok._prepare_sub_group(0)
        br_ok._active_sg = 0
        br_ok._active_combined_scale = sc
        opt.step()
        assert br_ok.bf16_grad_steps == 1 and "torch.bfloat16" in br_ok.grad_dtype_observed

        p_ref = base.clone()
        st_ref = _alloc_4bit_state(n, torch.device("cpu"), torch.bfloat16)
        step_zero3_partition(
            p_ref, scale_grad_fp32(g_bf16, n, sc), st_ref, param_name="layer.0.w",
            rank=1, partition_numel=n, valid_numel=n, global_seed=5, step_int=1, lr=1e-3, wd=0.01,
        )
        assert torch.equal(p_a.ds_tensor, p_ref)  # type: ignore[attr-defined]

    # 3. Even with allow_bf16_grads=True, FP16 is strictly rejected on both capture entries.
    eng_f16 = _SubgroupStateHarness([p0], [g_fp16])
    br_optin = ZipSRDeepSpeedZero3Bridge(global_seed=5, min_numel=4096, allow_bf16_grads=True)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        capture_fp32_grad_view(eng_f16, 0, preserve_fp32=False)
    with pytest.raises(RuntimeError, match="WBF-Z3-03"):
        br_optin._capture_subgroup_param_grads(eng_f16, 0)


def test_group_zero3_mt_buckets_homogeneous_key() -> None:
    p_bf = torch.zeros(1, 128, dtype=torch.bfloat16)
    g_bf = torch.zeros(1, 128, dtype=torch.bfloat16)
    g_fp = torch.zeros(1, 128, dtype=torch.float32)
    cands = [
        {"p_local": p_bf, "g_local": g_bf, "step_int": 1},
        {"p_local": p_bf, "g_local": g_bf, "step_int": 1},
        {"p_local": p_bf, "g_local": g_fp, "step_int": 1},
        {"p_local": p_bf, "g_local": g_bf, "step_int": 2},
    ]
    grouped = group_zero3_mt_buckets(cands)
    assert len(grouped) == 3 and sorted(len(v) for v in grouped.values()) == [1, 1, 2]

# --- consolidated from test_zero3_exp1_perf_invariants.py ---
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

# --- consolidated from test_zero3_rl_guards_and_engram_hooks.py ---
import ast
from typing import Any

import pytest
import torch

from tests.conftest import SRC_ROOT
from zipsr_adamw.core.primitives import derive_hsdp_sr_seed
from zipsr_adamw.core.warm_tail import WarmTailConfig, WarmTailEscalationLatch
from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    build_zipsr_ds_config,
    validate_zero3_ds_config,
)
from zipsr_adamw.integrations.deepspeed_zero3.mt_bucket import (
    build_param_sr_tail,
    derive_sr_seed_from_hash,
    group_zero3_mt_buckets,
    new_step_sr_hash,
    scale_grad_fp32,
)
from zipsr_adamw.integrations.deepspeed_zero3.version_guards import (
    probe_unverified_deepspeed_alias,
)
from zipsr_adamw.integrations.miles.config_and_guards import (
    probe_miles_optimizer_hooks,
    probe_sglang_capabilities,
)
from zipsr_adamw.integrations.miles.rdma_delta_bridge import MilesDeltaBridge
from zipsr_adamw.integrations.rlvr import (
    extract_verl_split_mxfp8_delta,
    finalize_openrlhf_weight_sync,
    validate_openrlhf_vllm_sync,
    validate_verl_vllm_sync,
    verify_verl_weights_sha256,
)
from zipsr_adamw.integrations.split_mxfp8_bridge import VLLMSplitMXFP8DeltaAdapter
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16


class _RecTransport:
    def __init__(self, fail_times: int = 0) -> None:
        self.commits: list[tuple[int, str]] = []
        self.fail_left = fail_times

    def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None:
        return None

    def commit_epoch(self, epoch: int, manifest_sha256: str) -> None:
        if self.fail_left > 0:
            self.fail_left -= 1
            raise ConnectionError("transient disconnect")
        self.commits.append((epoch, manifest_sha256))


class _VersionedEngine:
    def __init__(self, fail_times: int = 0) -> None:
        self.versions: list[int] = []
        self.fail_left = fail_times

    def finish_weight_update(self, *, weight_version: int) -> None:
        if self.fail_left > 0:
            self.fail_left -= 1
            raise ConnectionError("transient retry")
        self.versions.append(int(weight_version))


class _Zero3AliasProbeObj:
    def __init__(self, fp16_t: torch.Tensor, fp32_t: torch.Tensor, ver: str) -> None:
        self.fp16_partitioned_groups_flat = [fp16_t]
        self.fp32_partitioned_groups_flat = [fp32_t]
        self.deepspeed_version = ver


def test_zero3_ginv13_ds021_probe_and_mt_bucket_key_guards() -> None:
    cfg15 = build_zipsr_ds_config(gradient_accumulation_steps=15)
    validate_zero3_ds_config(cfg15, allow_bf16_grads=True)

    cfg16 = build_zipsr_ds_config(gradient_accumulation_steps=16)
    with pytest.warns(UserWarning, match="GINV-13"):
        validate_zero3_ds_config(cfg16, allow_bf16_grads=True)

    cfg32 = build_zipsr_ds_config(gradient_accumulation_steps=32)
    with pytest.raises(ValueError, match="GINV-13"):
        validate_zero3_ds_config(cfg32, allow_bf16_grads=True)
    with pytest.warns(UserWarning, match="GINV-13"):
        validate_zero3_ds_config(cfg32, allow_bf16_grads=True, ack_bf16_grad_swamping=True)

    # DS >= 0.21 runtime data_ptr & dtype probe fail-closed.
    base = torch.zeros(128, dtype=torch.bfloat16)
    ok_obj = _Zero3AliasProbeObj(base, base, "0.21.0")
    assert probe_unverified_deepspeed_alias(ok_obj) == 1
    bad_ptr = _Zero3AliasProbeObj(base, base.clone(), "0.21.0")
    with pytest.raises(RuntimeError, match="KS-Z3-ALIAS"):
        probe_unverified_deepspeed_alias(bad_ptr)
    bad_dt = _Zero3AliasProbeObj(base, base.view(torch.int16), "0.21.0")
    with pytest.raises(RuntimeError, match="KS-Z3-DS021-PROBE"):
        probe_unverified_deepspeed_alias(bad_dt)

    # GUARD-V31Z3-02: cached param_tail hash equals derive_hsdp_sr_seed 0-bit & fp64 scale kept.
    tail = build_param_sr_tail("layers.0.mlp.w")
    sh = new_step_sr_hash(77, 3)
    assert derive_sr_seed_from_hash(sh, tail) == derive_hsdp_sr_seed(77, 3, "layers.0.mlp.w", (1,), use_global_block_offset=True)
    g = torch.randn(128, dtype=torch.bfloat16)
    assert torch.equal(scale_grad_fp32(g, 128, 3.0), (g.to(torch.float64) / 3.0).to(torch.float32))

    # Homogeneous MT bucket key includes (use_cautious, cautious_max_scale) & validates % 128 == 0.
    p = torch.zeros(1, 128, dtype=torch.bfloat16)
    gf = torch.zeros(1, 128, dtype=torch.float32)
    grouped = group_zero3_mt_buckets(
        [
            {"p_local": p, "g_local": gf, "step_int": 1, "use_cautious": False, "cautious_max_scale": 0.0},
            {"p_local": p, "g_local": gf, "step_int": 1, "use_cautious": True, "cautious_max_scale": 0.0},
            {"p_local": p, "g_local": gf, "step_int": 1, "use_cautious": True, "cautious_max_scale": 4.0},
        ]
    )
    assert len(grouped) == 3
    with pytest.raises(ValueError, match="GUARD-V31Z3-02"):
        group_zero3_mt_buckets([{"p_local": p, "g_local": gf, "step_int": 1, "valid_n": 100}])

    opt = ZipSRDeepSpeedOptimizer(use_triton="auto")
    assert isinstance(opt.use_triton, bool)


def test_ast_no_external_xor_u16_default_and_rl_idempotency_guards() -> None:
    # AST regression guard: forbid `delta_mode = DELTA_MODE_XOR_U16` defaults across src/.
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = list(node.args.args) + list(node.args.kwonlyargs)
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(node.args.defaults) + list(node.args.kw_defaults)
            for arg, dflt in zip(args, defaults, strict=False):
                if arg.arg == "delta_mode" and isinstance(dflt, ast.Name) and dflt.id == "DELTA_MODE_XOR_U16":
                    offenders.append(f"{path.name}:{node.name}")
    assert offenders == []
    assert DELTA_MODE_OVERWRITE_U16 == 0

    # Miles dynamic probes, backoff retry, stale/dup version ignoring, and rollout SHA quarantine.
    class _Bucket:
        supports_multi_dtypes = True

    class _Runner:
        class weight_updater:
            load_rejection = ""

    class _MilesHook:
        custom_optimizer_path = "x"
        manages_bf16_stochastic_rounding = True
        supports_colocate_ipc = True

    caps = probe_sglang_capabilities(bucket_cls=_Bucket, router_routes=["/plugin_weight_update"], runner=_Runner())
    assert caps["flattened_bucket_multi_dtypes"] and caps["plugin_weight_update_route"] and caps["weight_updater_load_rejection"]
    hooks = probe_miles_optimizer_hooks(_MilesHook())
    assert all(hooks.values())

    w_a = {"w": torch.ones(4, dtype=torch.bfloat16)}
    w_bad = {"w": torch.zeros(4, dtype=torch.bfloat16)}
    tr = _RecTransport(fail_times=1)
    br = MilesDeltaBridge(tr, audit_every_n_steps=2, max_commit_retries=2, retry_backoff_s=0.0)
    br.begin_weight_update(1)
    assert br.finish_weight_update(w_a, w_a, weight_version=10) == 1
    assert br.commit_retry_count == 1
    assert br.finish_weight_update(w_a, w_a, weight_version=9) == 10
    assert br.finish_weight_update(w_a, w_a, weight_version=10) == 10
    assert br.ignored_stale_versions == 2
    assert br.audit_rollout_weights_sha256(1, w_a, w_bad) is True  # step 1 skipped
    with pytest.raises(RuntimeError, match="quarantined"):
        br.audit_rollout_weights_sha256(2, w_a, w_bad)
    assert br.quarantined is True

    # vLLM adapter retry + idempotent weight_version.
    eng = _VersionedEngine(fail_times=1)
    adapter = VLLMSplitMXFP8DeltaAdapter(eng, transport=lambda _d: None)  # type: ignore[arg-type]
    assert adapter.sync_deltas([], weight_version=5, max_retries=2, backoff_s=0.0) == 1
    assert adapter.sync_deltas([], weight_version=5) == 1
    assert adapter.sync_deltas([], weight_version=3) == 1
    assert adapter.ignored_stale_versions == 2

    # Thin OpenRLHF and veRL F-PT-06 guards.
    with pytest.raises(ValueError, match="offload_group_size"):
        validate_openrlhf_vllm_sync(offload_group_size=1)
    with pytest.raises(ValueError, match="VLLM_RELOAD_MODE"):
        validate_openrlhf_vllm_sync(env={"VLLM_RELOAD_MODE": "indirect"})
    assert finalize_openrlhf_weight_sync(_VersionedEngine(), w_a, w_a, weight_version=1, env={"VLLM_RELOAD_MODE": "direct"})
    with pytest.raises(ValueError, match="offload_group_size"):
        validate_verl_vllm_sync(offload_group_size=2)
    assert verify_verl_weights_sha256(w_a, w_a)
    d = extract_verl_split_mxfp8_delta(
        "w", torch.zeros((4, 32), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8),
        torch.zeros((4, 32), dtype=torch.bool), torch.zeros((4, 1), dtype=torch.bool),
    )
    assert d.data_indices.numel() == 0


def test_warm_tail_reset_and_calm_step_filter_guards() -> None:
    latch = WarmTailEscalationLatch(
        WarmTailConfig(min_consecutive_steps=16, ulp_snr_threshold=0.5, min_effective_grad_norm=1e-4, lazy_alloc=True, capturable=True)
    )
    for _ in range(20):
        d = latch.observe(0.1, effective_grad_norm=1e-6)
        assert not d.escalated and latch.consecutive_below == 0
    for _ in range(15):
        assert not latch.observe(0.1, effective_grad_norm=1e-2).escalated
    esc = latch.observe(0.1, effective_grad_norm=1e-2)
    assert esc.escalated and esc.allocate_residual_now is True and esc.use_prealloc_slot is False
    latch.reset_latch()
    assert latch.state == "base" and latch.consecutive_below == 0 and latch.circuit_broken is False


def test_weight_version_zero_and_inspect_signature_typeerror_propagation() -> None:
    class _LegacyZeroArgEngine:
        def __init__(self) -> None:
            self.calls = 0

        def finish_weight_update(self) -> None:
            self.calls += 1

    class _RaisingVersionedEngine:
        def finish_weight_update(self, *, weight_version: int) -> None:
            raise TypeError(f"internal_type_bug:{weight_version}")

    # VLLMSplitMXFP8DeltaAdapter: weight_version=0 works, dup ignored, negative raises ValueError.
    eng0 = _VersionedEngine()
    ad = VLLMSplitMXFP8DeltaAdapter(eng0, transport=lambda _d: None)  # type: ignore[arg-type]
    assert ad.last_weight_version == -1
    assert ad.sync_deltas([], weight_version=0) == 1
    assert ad.last_weight_version == 0 and eng0.versions == [0]
    assert ad.sync_deltas([], weight_version=0) == 1
    assert ad.ignored_stale_versions == 1
    with pytest.raises(ValueError, match="non-negative"):
        ad.sync_deltas([], weight_version=-1)

    # Legacy 0-arg engine works cleanly without catching TypeError.
    w_a = {"w": torch.ones(4, dtype=torch.bfloat16)}
    legacy_vllm = _LegacyZeroArgEngine()
    ad_leg = VLLMSplitMXFP8DeltaAdapter(legacy_vllm, transport=lambda _d: None)  # type: ignore[arg-type]
    assert ad_leg.sync_deltas([], weight_version=0) == 1 and legacy_vllm.calls == 1
    legacy_rlhf = _LegacyZeroArgEngine()
    assert finalize_openrlhf_weight_sync(legacy_rlhf, w_a, w_a, weight_version=0, env={"VLLM_RELOAD_MODE": "direct"})
    assert legacy_rlhf.calls == 1

    # Versioned engine raising internal TypeError must propagate (never swallowed).
    ad_err = VLLMSplitMXFP8DeltaAdapter(_RaisingVersionedEngine(), transport=lambda _d: None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="internal_type_bug:0"):
        ad_err.sync_deltas([], weight_version=0, max_retries=0)
    with pytest.raises(TypeError, match="internal_type_bug:0"):
        finalize_openrlhf_weight_sync(_RaisingVersionedEngine(), w_a, w_a, weight_version=0, env={"VLLM_RELOAD_MODE": "direct"})
