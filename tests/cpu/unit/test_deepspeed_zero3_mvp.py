# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit contracts for zero-fork `DeepSpeed ZeRO-3` (`WBF-Z3-01..03`, 8 guards, 5 trainers)."""
from __future__ import annotations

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
