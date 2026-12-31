# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-stub end-to-end CPU tests for Miles plugin and `0 B` snapshot RDMA delta bridge."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.miles import (
    AnchorFullSyncRequired,
    MilesDeltaBridge,
    MilesZipSRPlugin,
    apply_bf16_sparse_delta_inplace,
    apply_split_mxfp8_delta_inplace,
    assert_colocate_state_device_homogeneous,
    build_miles_zipsr_config,
    estimate_miles_kv_cache_savings,
    is_r3_router_param,
    pack_bf16_delta_from_buffers,
    pack_bf16_delta_or_dense_fallback,
)
from zipsr_adamw.integrations.split_mxfp8 import quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_bridge import split_mxfp8_to_linear_vec32
from zipsr_adamw.kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    allocate_delta_buffers,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


class _LoopbackTransport:
    def __init__(self, targets: dict[str, Any], *, mxfp8_backend: str = "triton") -> None:
        self.targets = targets
        self.mxfp8_backend = mxfp8_backend
        self.packets: list[tuple[int, str, Any]] = []
        self.commits: list[tuple[int, str]] = []
        self.scale_refreshed: list[bool] = []

    def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None:
        self.packets.append((epoch, name, packet))
        tgt = self.targets[name]
        if isinstance(tgt, torch.Tensor):
            apply_bf16_sparse_delta_inplace(tgt, packet)
        else:
            self.scale_refreshed.append(apply_split_mxfp8_delta_inplace(tgt, packet, mxfp8_backend=self.mxfp8_backend))

    def commit_epoch(self, epoch: int, manifest_sha256: str) -> None:
        self.commits.append((epoch, manifest_sha256))


class _ScaleRefreshMethod:
    def __init__(self) -> None:
        self.calls: int = 0

    def _process_mxfp8_linear_weight_scale(self, _layer: Any) -> None:
        self.calls += 1


class _MXFP8Layer:
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor) -> None:
        self.weight = weight
        self.weight_scale_inv = scale
        self.quant_method = _ScaleRefreshMethod()


def test_lazy_imports_zero_optional_framework_coupling() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, zipsr_adamw.integrations.miles as m; "
            "assert m.MILES_NATIVE_BPP == 14.0; "
            "assert all(k not in sys.modules for k in ('miles', 'sglang', 'ray', 'nixl'))",
        ],
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_kv_cache_ledger_exact_and_display_guards() -> None:
    for bad in (True, False, 0.0, -1.5, float("nan"), float("inf"), "3.5"):
        with pytest.raises(ValueError):
            estimate_miles_kv_cache_savings(bad)  # type: ignore[arg-type]
    rep = estimate_miles_kv_cache_savings(3.5)
    assert rep["zipsr_bpp_exact"] == 3.0625 and rep["zipsr_bpp_display"] == 3.06
    assert rep["saved_bpp_exact"] == 10.9375 and rep["saved_bpp_display"] == 10.94
    assert rep["saved_pct"] == 78.1 and rep["verification_status"] == "ESTIMATE_PENDING_SILICON"
    assert "3.5B-4.0B" in rep["assumption_note"] and "35.7-40.8" in rep["assumption_note"]


def test_config_fail_closed_matrix_and_top_policy() -> None:
    with pytest.raises(ValueError, match="offload"):
        build_miles_zipsr_config(optimizer_cpu_offload=True)
    with pytest.raises(ValueError, match="offload"):
        build_miles_zipsr_config(stream_optimizer_state_to_disk=True)
    with pytest.raises(ValueError, match="disk"):
        build_miles_zipsr_config(offload_train_target="disk")
    with pytest.raises(ValueError, match="FP16"):
        build_miles_zipsr_config(fp16=True)
    with pytest.raises(ValueError, match="FP16"):
        build_miles_zipsr_config(grad_scaler_enabled=True)
    with pytest.raises(ValueError, match="reuse_grad_buf"):
        build_miles_zipsr_config(reuse_grad_buf_for_mxfp8_param_ag=True)
    with pytest.raises(ValueError, match="flashinfer_trtllm"):
        build_miles_zipsr_config(mxfp8_backend="flashinfer_trtllm")
    with pytest.raises(ValueError, match="e4m3fnuz"):
        build_miles_zipsr_config(fp8_dtype_tag="e4m3fnuz")
    with pytest.raises(ValueError, match="colocate"):
        build_miles_zipsr_config(colocate=True, update_weight_transfer_mode="custom")
    with pytest.raises(ValueError, match="TOP_INCOMPATIBLE"):
        build_miles_zipsr_config(precision="split_mxfp8", true_on_policy=True, train_forward_mxfp8=False)
    downgraded = build_miles_zipsr_config(
        precision="split_mxfp8", true_on_policy=True, train_forward_mxfp8=False, allow_top_downgrade=True
    )
    assert downgraded.top_mode == "downgraded_non_top_tis"


@pytest.mark.parametrize("delta_mode", [DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16])
def test_bf16_epilogue4_scatter_0bit_empty_short_circuit_and_overflow(delta_mode: int) -> None:
    torch.manual_seed(17)
    cfg = build_miles_zipsr_config(backend="megatron", precision="bf16", lr=2e-2, use_triton=False)
    w = nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16) * 0.2, requires_grad=False)
    router = nn.Parameter(torch.randn(4, 128, dtype=torch.float32) * 0.1, requires_grad=False)
    dst_w = w.detach().clone()
    w.main_grad = torch.randn_like(w, dtype=torch.float32) * 0.1  # type: ignore[attr-defined]
    router.main_grad = torch.randn_like(router, dtype=torch.float32) * 0.1  # type: ignore[attr-defined]
    assert is_r3_router_param("layers.0.mlp.gate.weight")

    opt = MilesZipSRPlugin(cfg).build_optimizer(
        "megatron", nn.Module(), cfg, named_params=[("layers.0.w", w), ("layers.0.mlp.gate.weight", router)], delta_mode=delta_mode
    )
    assert opt.fp32_master_bytes == 0 and opt.manages_bf16_stochastic_rounding is True
    assert "layers.0.mlp.gate.weight" in opt.r3_protected_params
    assert opt.state[router]["fp32_state"] is True and opt.state[router]["cautious_exempt"] is True
    opt.step_with_ready_grads()

    ptr_before = dst_w.data_ptr()
    tr = _LoopbackTransport({"layers.0.w": dst_w})
    br = MilesDeltaBridge(tr)
    br.begin_weight_update(1)
    sent = br.send_bf16_from_buffers("layers.0.w", tuple(dst_w.shape), opt.delta_buffers["layers.0.w"], delta_mode=delta_mode)
    assert sent > 0 and dst_w.data_ptr() == ptr_before
    br.end_weight_update(train_weights={"layers.0.w": w.detach()}, infer_weights={"layers.0.w": dst_w})
    assert torch.equal(w.detach(), dst_w)

    # Empty delta short-circuits to 0 B.
    opt.delta_buffers["layers.0.w"].reset()
    br.begin_weight_update(2)
    assert br.send_bf16_from_buffers("layers.0.w", tuple(dst_w.shape), opt.delta_buffers["layers.0.w"]) == 0
    assert br.empty_short_circuits == 1

    # Overflow must fail closed with AnchorFullSyncRequired unless dense fallback enabled.
    tiny = allocate_delta_buffers(2, "cpu", delta_mode=delta_mode)
    tiny.cursor_i32.fill_(5)
    tiny.overflow_i32.fill_(1)
    with pytest.raises(AnchorFullSyncRequired):
        pack_bf16_delta_from_buffers("layers.0.w", tuple(dst_w.shape), tiny, delta_mode=delta_mode)
    mode, payload = pack_bf16_delta_or_dense_fallback("layers.0.w", w.detach(), tiny, allow_dense_fallback=True)
    assert mode == "dense" and torch.equal(payload, w.detach())


def test_split_mxfp8_delta_scale_refresh_and_stale_epoch_guards() -> None:
    torch.manual_seed(29)
    w0 = torch.randn(64, 64, dtype=torch.float32) * 0.2
    q0 = quantize_split_mxfp8(w0, base_seed=1)
    d0, s0 = split_mxfp8_to_linear_vec32(q0)
    layer = _MXFP8Layer(d0.clone(), s0.clone())
    w_ptr, s_ptr = layer.weight.data_ptr(), layer.weight_scale_inv.data_ptr()

    # Data-only carry flip must NOT refresh derived scale.
    d_mask = torch.zeros_like(d0, dtype=torch.bool)
    d_mask[0, 0] = True
    s_mask = torch.zeros_like(s0, dtype=torch.bool)
    q1 = quantize_split_mxfp8(w0 + 0.05, base_seed=2)
    d1, _s1 = split_mxfp8_to_linear_vec32(q1)
    tr = _LoopbackTransport({"mxfp8.w": layer}, mxfp8_backend="flashinfer_cutlass")
    br = MilesDeltaBridge(tr)
    br.begin_weight_update(1)
    assert br.send_split_mxfp8_from_masks("mxfp8.w", q1, d_mask, s_mask) > 0
    assert layer.weight[0, 0].item() == d1[0, 0].item()
    assert layer.quant_method.calls == 0 and layer.weight.data_ptr() == w_ptr and layer.weight_scale_inv.data_ptr() == s_ptr

    # Scale-dirty update MUST refresh derived scale once.
    s_mask[0, 0] = True
    br.send_split_mxfp8_from_masks("mxfp8.w", q1, d_mask, s_mask)
    assert layer.quant_method.calls == 1
    assert layer.weight.data_ptr() == w_ptr and layer.weight_scale_inv.data_ptr() == s_ptr

    # Stale epoch and SHA mismatch must fail closed and set invalidated=True / quarantined=True.
    with pytest.raises(RuntimeError, match="mismatch"):
        br.end_weight_update(expected_sha256="aaa", actual_sha256="bbb")
    assert br.invalidated is True and br.quarantined is True
    with pytest.raises(RuntimeError, match="quarantined/invalidated"):
        br.begin_weight_update(2)
    br.reset_after_full_reload()
    with pytest.raises(ValueError, match="Stale"):
        br.begin_weight_update(0)

    # Shuffled scale layout and non-contiguous destinations rejected.
    layer_shuf = _MXFP8Layer(d0.clone(), s0.clone())
    layer_shuf.weight_scale_inv_shuffled = s0.clone()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="flashinfer_trtllm"):
        apply_split_mxfp8_delta_inplace(layer_shuf, tr.packets[0][2], mxfp8_backend="triton")
    non_contig = _MXFP8Layer(d0.clone().t(), s0.clone())
    with pytest.raises(ValueError, match="contiguous"):
        apply_split_mxfp8_delta_inplace(non_contig, tr.packets[0][2], mxfp8_backend="triton")


def test_torchtitan_backend_device_homogeneity_and_recipe_cli() -> None:
    torch.manual_seed(37)
    cfg = build_miles_zipsr_config(backend="torchtitan", precision="bf16", use_triton=False)
    m = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    cont = MilesZipSRPlugin(cfg).build_optimizer("torchtitan", [m], cfg)
    assert len(cont) == 1
    assert_colocate_state_device_homogeneous(cont.optimizers[0])

    # Recipe script runs cleanly on pure CPU.
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "examples" / "miles_zipsr_recipe.py"), "--backend", "megatron", "--precision", "bf16"],
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"loopback_0bit_parity": true' in proc.stdout


def test_miles_bridge_quarantine_stale_epoch_safety_and_version_zero() -> None:
    w = {"w": torch.ones(4, dtype=torch.bfloat16)}
    tr = _LoopbackTransport({})
    br = MilesDeltaBridge(tr, audit_every_n_steps=1)

    # First sync with weight_version=0 succeeds; duplicate is ignored; negative raises ValueError.
    assert br.last_weight_version == -1
    br.begin_weight_update(1)
    assert br.finish_weight_update(w, w, weight_version=0) == 1
    assert br.last_weight_version == 0
    assert br.finish_weight_update(w, w, weight_version=0) == 0
    assert br.ignored_stale_versions == 1
    with pytest.raises(ValueError, match="non-negative"):
        br.finish_weight_update(w, w, weight_version=-1)

    # Advance to version 1, then send stale version 0 during active epoch 3: epoch 3 must remain intact.
    br.begin_weight_update(2)
    assert br.finish_weight_update(w, w, weight_version=1) == 2
    br.begin_weight_update(3)
    assert br.finish_weight_update(w, w, weight_version=0) == 1
    assert br._active_epoch == 3
    assert br.finish_weight_update(w, w, weight_version=2) == 3
    assert br.last_applied_epoch == 3 and br.last_weight_version == 2

    # Quarantine blocks all four lifecycle methods until reset_after_full_reload().
    w_bad = {"w": torch.zeros(4, dtype=torch.bfloat16)}
    with pytest.raises(RuntimeError, match="quarantined"):
        br.audit_rollout_weights_sha256(1, w, w_bad)
    buf = allocate_delta_buffers(2, "cpu")
    q = quantize_split_mxfp8(torch.randn(32, 32, dtype=torch.float32), base_seed=1)
    d_mask = torch.zeros((32, 32), dtype=torch.bool)
    s_mask = torch.zeros((32, 1), dtype=torch.bool)
    with pytest.raises(RuntimeError, match="quarantined/invalidated"):
        br.begin_weight_update(4)
    with pytest.raises(RuntimeError, match="quarantined/invalidated"):
        br.send_bf16_from_buffers("w", (4,), buf)
    with pytest.raises(RuntimeError, match="quarantined/invalidated"):
        br.send_split_mxfp8_from_masks("w", q, d_mask, s_mask)
    with pytest.raises(RuntimeError, match="quarantined/invalidated"):
        br.end_weight_update(w, w, weight_version=3)

    br.reset_after_full_reload()
    assert br.quarantined is False and br.invalidated is False
    br.begin_weight_update(4)
    assert br.finish_weight_update(w, w, weight_version=3) == 4
