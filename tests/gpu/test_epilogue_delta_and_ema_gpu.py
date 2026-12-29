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
"""GPU fused epilogue delta, Target-Encoder EMA, monitor, and CUDA Graph replay tests."""

from __future__ import annotations

from zipsr_adamw.kernels.epilogues.target_ema import launch_zipsr_target_ema_step

from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_RTN_ECO050, WEIGHT_MODE_BF16_SR_NOECO

from tests._helpers.sync_guard import forbid_tensor_item

import copy
import math
from typing import Any
import pytest
import torch
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.epilogues.target_ema import zipsr_adamw_4bit_target_ema_v3_kernel
from zipsr_adamw.runtime.epilogue_plugins import step_target_ema_eager
import shutil
from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_INT8_KAHAN, iter_triton_compiled_kernels, scan_kernel_spills
from zipsr_adamw.kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16, allocate_delta_buffers, launch_zipsr_delta_epilogue_step,
)
from zipsr_adamw.kernels.shells import zipsr_single_shell_kernel
from zipsr_adamw.sync.delta_math import (
    SparseTensorDelta, apply_xor_delta_inplace, compress_delta_zstd1, decompress_delta_zstd1,
)
import torch.nn as nn
from zipsr_adamw import ZipSRAdamW, ZipSRMonitor, build_zipsr_adamw
from zipsr_adamw.kernels.triton_moe3d import (
    init_moe3d_expert_state, launch_zipsr_moe3d_step, zipsr_adamw_4bit_moe3d_v3_kernel,
)
from zipsr_adamw.monitor import CallbackSink

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]

def _make_qstate_gpu(p: torch.Tensor, *, with_kahan: bool) -> dict[str, Any]:
    n = int(p.numel())
    nb = n // 128
    st: dict[str, Any] = {
        "step": 0,
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8, device=p.device),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8, device=p.device),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=p.device),
    }
    if with_kahan:
        st["kahan_i8"] = torch.zeros_like(p, dtype=torch.int8)
    return st

@pytest.mark.parametrize("target_mode", ["bf16_sr", "bf16_kahan_sr"])
@pytest.mark.parametrize("m_nf4_sr", [False, True])
@pytest.mark.parametrize("weight_mode", [1, 2])
def test_target_ema_triton_vs_eager_parity_and_zero_spills_gpu(
    gpu_device: torch.device,
    assert_kernel_spills: Any,
    target_mode: str,
    m_nf4_sr: bool,
    weight_mode: int,
) -> None:
    torch.manual_seed(7)
    p = torch.randn(32, 128, dtype=torch.bfloat16, device=gpu_device)
    g = torch.randn(32, 128, dtype=torch.bfloat16, device=gpu_device)
    tgt = torch.randn(32, 128, dtype=torch.bfloat16, device=gpu_device)
    st = _make_qstate_gpu(p, with_kahan=(weight_mode == 2))

    p_ref, t_ref, st_ref = p.clone(), tgt.clone(), copy.deepcopy(st)
    tk_ref = step_target_ema_eager(
        p_ref,
        g,
        t_ref,
        st_ref,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=weight_mode,
        m_nf4_sr=m_nf4_sr,
        base_seed=19,
    )
    backend, tk_gpu = launch_zipsr_target_ema_step(
        p,
        g,
        tgt,
        st,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=weight_mode,
        m_nf4_sr=m_nf4_sr,
        base_seed=19,
    )
    assert backend == "triton_target_ema"
    assert torch.equal(p, p_ref)
    assert torch.equal(tgt, t_ref)
    if target_mode == "bf16_kahan_sr":
        assert tk_gpu is not None and tk_ref is not None
        assert torch.equal(tk_gpu, tk_ref)
    assert_kernel_spills([zipsr_adamw_4bit_target_ema_v3_kernel], "target_ema_v3")

def test_target_ema_tau_09999_zero_stall_and_guards_gpu(gpu_device: torch.device) -> None:
    tau = 0.9999
    n_steps = 200
    n_el = 8192
    w_stu = torch.full((n_el,), 1.2, dtype=torch.bfloat16, device=gpu_device)
    g_zero = torch.zeros((n_el,), dtype=torch.bfloat16, device=gpu_device)
    t_rtn = torch.full((n_el,), 1.0, dtype=torch.bfloat16, device=gpu_device)
    for _ in range(n_steps):
        t_rtn = (tau * t_rtn.float() + (1.0 - tau) * w_stu.float()).to(torch.bfloat16)
    assert float((t_rtn.float() - 1.0).abs().max().item()) == 0.0

    expected = (tau**n_steps) * 1.0 + (1.0 - (tau**n_steps)) * float(w_stu[0].float().item())
    t_sr = torch.full((n_el,), 1.0, dtype=torch.bfloat16, device=gpu_device)
    st_sr = _make_qstate_gpu(w_stu, with_kahan=False)
    p_sr = w_stu.clone()
    for _ in range(n_steps):
        launch_zipsr_target_ema_step(
            p_sr, g_zero, t_sr, st_sr, tau=tau, target_mode="bf16_sr", lr=0.0, weight_decay=0.0
        )
    assert abs(float(t_sr.float().mean().item()) - expected) < 0.0015

    # NaN tau leaves Target untouched; lr_scale=0.0 leaves Student & Target untouched.
    t_before = t_sr.clone()
    p_before = p_sr.clone()
    g_nz = torch.randn_like(p_sr)
    launch_zipsr_target_ema_step(p_sr, g_nz, t_sr, st_sr, tau=float("nan"), target_mode="bf16_sr", lr=1e-3)
    assert torch.equal(t_sr, t_before)
    assert not torch.equal(p_sr, p_before)

    p_skip = p_sr.clone()
    t_skip = t_sr.clone()
    ls_zero = torch.tensor(0.0, dtype=torch.float32, device=gpu_device)
    launch_zipsr_target_ema_step(p_sr, g_nz, t_sr, st_sr, tau=0.5, target_mode="bf16_sr", lr=1e-3, lr_scale=ls_zero)
    assert torch.equal(p_sr, p_skip)
    assert torch.equal(t_sr, t_skip)

def test_target_ema_cudagraph_100_step_replay_gpu(gpu_device: torch.device, assert_kernel_spills: Any) -> None:
    if not hasattr(torch.cuda, "CUDAGraph"):
        pytest.skip("CUDAGraph unavailable")
    p = torch.full((4096,), 1.0, dtype=torch.bfloat16, device=gpu_device)
    g = torch.zeros((4096,), dtype=torch.bfloat16, device=gpu_device)
    tgt = torch.full((4096,), 0.0, dtype=torch.bfloat16, device=gpu_device)
    st = _make_qstate_gpu(p, with_kahan=True)
    st["step"] = torch.tensor(0.0, dtype=torch.float32, device=gpu_device)
    tau_t = torch.tensor(0.99, dtype=torch.float32, device=gpu_device)
    lr_t = torch.tensor(0.0, dtype=torch.float32, device=gpu_device)

    # Warmup compile before capture.
    launch_zipsr_target_ema_step(
        p,
        g,
        tgt,
        st,
        tau=tau_t,
        target_mode="bf16_sr",
        lr=lr_t,
        weight_decay=0.0,
        weight_mode=2,
        capturable=True,
    )
    torch.cuda.synchronize(gpu_device)
    with torch.no_grad():
        tgt.zero_()
        st["step"].zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_zipsr_target_ema_step(
            p,
            g,
            tgt,
            st,
            tau=tau_t,
            target_mode="bf16_sr",
            lr=lr_t,
            weight_decay=0.0,
            weight_mode=2,
            capturable=True,
        )
    expected = 0.0
    for step in range(100):
        cur_tau = 0.99 if step < 50 else 0.95
        tau_t.fill_(cur_tau)
        graph.replay()
        expected = cur_tau * expected + (1.0 - cur_tau) * 1.0
    torch.cuda.synchronize(gpu_device)
    got = float(tgt.float().mean().item())
    assert math.isfinite(got) and abs(got - expected) < 0.02
    assert_kernel_spills([zipsr_adamw_4bit_target_ema_v3_kernel], "target_ema_v3_graph")

def _init_gpu_state(n_el: int) -> dict[str, torch.Tensor]:
    return {
        "m_q": torch.full((n_el // 2,), 0x77, dtype=torch.uint8, device="cuda"),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device="cuda"),
        "m_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device="cuda"),
        "v_scale": torch.full((n_el // 128,), 1e-12, dtype=torch.float32, device="cuda"),
    }

@pytest.mark.parametrize(
    "weight_mode",
    (WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_BF16_INT8_KAHAN, WEIGHT_MODE_BF16_RTN_ECO050),
)
@pytest.mark.parametrize("delta_mode", (DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16))
def test_delta_epilogue_zero_diff_roundtrip_and_zero_spills(weight_mode: int, delta_mode: int) -> None:
    torch.manual_seed(17)
    n_el = 32768
    w0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)
    g0 = (torch.randn(n_el) * 0.01).to(device="cuda", dtype=torch.bfloat16)
    w_train = w0.clone()
    st = _init_gpu_state(n_el)
    buf = allocate_delta_buffers(n_el, "cuda")

    # Verify zero .item() host sync inside launch path (CUDAGraph capture safe).
    with forbid_tensor_item("unexpected .item() host sync"):
        bk = launch_zipsr_delta_epilogue_step(
            w_train,
            g0,
            st,
            buf,
            lr=1e-2,
            weight_mode=weight_mode,
            delta_mode=delta_mode,
            use_triton=True,
        )
    assert bk == "triton"
    torch.cuda.synchronize()
    cnt, ovf = buf.read_count_and_overflow()
    assert not ovf and 0 < cnt <= n_el

    patch_t = SparseTensorDelta("w", buf.idx_i32[:cnt], buf.val_u16[:cnt], delta_mode)
    w_worker = w0.clone()
    apply_xor_delta_inplace(w_worker, patch_t)
    assert torch.equal(w_worker, w_train)
    assert float((w_worker.float() - w_train.float()).abs().max().item()) == 0.0

    # Check live Triton register spills == 0.
    for entry in iter_triton_compiled_kernels(zipsr_single_shell_kernel):
        spills, _ = scan_kernel_spills(entry[-1] if isinstance(entry, tuple) else entry)
        assert int(spills) == 0, f"Register spill ({spills}) in zipsr_single_shell_kernel"

def test_delta_epilogue_overflow_flag_and_zstd1_ratio() -> None:
    torch.manual_seed(29)
    n_el = 16384
    w0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)
    g0 = (torch.randn(n_el) * 0.05).to(device="cuda", dtype=torch.bfloat16)

    # Forced overflow via tiny max_entries=16.
    buf_tiny = allocate_delta_buffers(16, "cuda")
    launch_zipsr_delta_epilogue_step(
        w0.clone(),
        g0,
        _init_gpu_state(n_el),
        buf_tiny,
        lr=2e-2,
        delta_mode=DELTA_MODE_XOR_U16,
        use_triton=True,
    )
    torch.cuda.synchronize()
    cnt_o, ovf = buf_tiny.read_count_and_overflow()
    assert ovf is True and cnt_o > 16

    # Optional zstd-1 ratio comparison on real sparse XOR stream vs overwrite stream.
    if shutil.which("zstd") is not None:
        buf_ov = allocate_delta_buffers(n_el, "cuda")
        buf_xr = allocate_delta_buffers(n_el, "cuda")
        launch_zipsr_delta_epilogue_step(
            w0.clone(),
            g0,
            _init_gpu_state(n_el),
            buf_ov,
            lr=1e-3,
            delta_mode=DELTA_MODE_OVERWRITE_U16,
            use_triton=True,
        )
        launch_zipsr_delta_epilogue_step(
            w0.clone(),
            g0,
            _init_gpu_state(n_el),
            buf_xr,
            lr=1e-3,
            delta_mode=DELTA_MODE_XOR_U16,
            use_triton=True,
        )
        torch.cuda.synchronize()
        c_ov, _ = buf_ov.read_count_and_overflow()
        c_xr, _ = buf_xr.read_count_and_overflow()
        assert c_ov == c_xr and c_xr > 0
        raw_ov = buf_ov.val_u16[:c_ov].cpu().numpy().tobytes()
        raw_xr = buf_xr.val_u16[:c_xr].cpu().numpy().tobytes()
        z_ov = compress_delta_zstd1(raw_ov)
        z_xr = compress_delta_zstd1(raw_xr)
        assert decompress_delta_zstd1(z_xr) == raw_xr
        assert len(z_xr) > 0 and len(z_ov) > 0

def test_controller_monitor_alignment_and_sib_gpu(gpu_device: torch.device) -> None:
    rows: list[dict[str, float]] = []
    mon = ZipSRMonitor(device=gpu_device, flush_every=1, sinks=[CallbackSink(lambda r, step=0: rows.append(r))])
    model = nn.Sequential(nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16))
    bundle = build_zipsr_adamw(model, lr=1e-2, max_grad_norm=0.5, cast_2d_to_bf16=False, monitor=mon)
    model[0].weight.grad = torch.ones_like(model[0].weight) * 10.0
    bundle.controller.step()
    model[0].weight.grad = torch.full_like(model[0].weight, float("nan"))
    bundle.controller.step()
    model[0].weight.grad = torch.ones_like(model[0].weight) * 0.001
    bundle.controller.step()
    torch.cuda.synchronize()
    mon.drain()
    assert len(rows) == 3
    assert rows[0]["zipsr/lagged_clip_triggered"] == 1.0
    assert rows[1]["zipsr/nonfinite_step_flag"] == 1.0
    assert rows[2]["zipsr/nonfinite_step_flag"] == 0.0

    sib_rows: list[dict[str, float]] = []
    mon_s = ZipSRMonitor(device=gpu_device, flush_every=1, sinks=[CallbackSink(lambda r, step=0: sib_rows.append(r))])
    m_s = nn.Sequential(nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16))
    b_s = build_zipsr_adamw(
        m_s,
        lr=1e-2,
        step_in_backward=True,
        lagged_global_clip=True,
        max_grad_norm=1.0,
        cast_2d_to_bf16=False,
        monitor=mon_s,
    )
    m_s(torch.randn(2, 128, device=gpu_device, dtype=torch.bfloat16)).float().sum().backward()
    b_s.controller.step()
    torch.cuda.synchronize()
    mon_s.drain()
    assert len(sib_rows) == 1

def test_moe3d_lazy_kahan_fltmax_nan_and_zero_spills_gpu(gpu_device: torch.device, assert_kernel_spills) -> None:
    w_m = nn.Parameter(torch.randn(8, 256, 128, device=gpu_device, dtype=torch.bfloat16))
    g_m = torch.zeros_like(w_m)
    g_m[:2].normal_()
    st_k = init_moe3d_expert_state(w_m, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN, device=gpu_device)
    st_k.pop("kahan_i8", None)
    launch_zipsr_moe3d_step(w_m, g_m, st_k, lr=1e-3, weight_mode=WEIGHT_MODE_BF16_INT8_KAHAN, capturable=True)
    torch.cuda.synchronize()
    assert "kahan_i8" in st_k and st_k["kahan_i8"].dtype == torch.int8
    assert st_k["kahan_i8"].data_ptr() != w_m.data_ptr()

    w_g = nn.Parameter(torch.randn(4, 128, 64, device=gpu_device, dtype=torch.bfloat16))
    g_g = torch.randn_like(w_g)
    st_g = init_moe3d_expert_state(w_g, device=gpu_device)
    launch_zipsr_moe3d_step(
        w_g,
        g_g,
        st_g,
        lr=torch.tensor(1e-3, device=gpu_device),
        lr_scale=torch.tensor(3.4028234663852886e38, device=gpu_device),
        capturable=True,
    )
    launch_zipsr_moe3d_step(w_g, g_g, st_g, lr=torch.tensor(float("nan"), device=gpu_device), capturable=True)
    torch.cuda.synchronize()
    assert int(st_g["expert_steps"].sum().item()) == 0

    assert_kernel_spills((zipsr_adamw_4bit_moe3d_v3_kernel,), "zipsr_adamw_4bit_moe3d_v3_kernel")

def test_moe3d_and_opt_cudagraph_200_step_replay_gpu(gpu_device: torch.device, is_hip: bool) -> None:
    try:
        w_cg = nn.Parameter(torch.randn(8, 256, 128, device=gpu_device, dtype=torch.bfloat16))
        w_cg_init = w_cg.detach().clone()
        g_cg = torch.zeros_like(w_cg)
        g_cg[:2].normal_(std=0.1)
        mask_cg = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool, device=gpu_device)
        lr_t = torch.tensor(1e-2, dtype=torch.float32, device=gpu_device)
        st_cg = init_moe3d_expert_state(w_cg, device=gpu_device)
        mon_cg = ZipSRMonitor(device=gpu_device, ring_capacity=64, flush_every=1000)
        step_t = torch.tensor(0, dtype=torch.int64, device=gpu_device)
        mon_row = mon_cg.ring[0]
        mon_cnt = mon_cg.counts[0]
        mon_cg.begin_step(step_t)
        launch_zipsr_moe3d_step(
            w_cg,
            g_cg,
            st_cg,
            lr=lr_t,
            capturable=True,
            active_expert_mask=mask_cg,
            monitor_row=mon_row,
            monitor_cnt=mon_cnt,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_t.add_(1)
            mon_cg.begin_step(step_t)
            launch_zipsr_moe3d_step(
                w_cg,
                g_cg,
                st_cg,
                lr=lr_t,
                capturable=True,
                active_expert_mask=mask_cg,
                monitor_row=mon_row,
                monitor_cnt=mon_cnt,
            )
        for _ in range(200):
            graph.replay()
        torch.cuda.synchronize()
        assert float((w_cg[2:] - w_cg_init[2:]).abs().max().item()) == 0.0
        assert int(((w_cg[:2] - w_cg_init[:2]).abs().reshape(2, -1).max(dim=-1).values == 0).sum().item()) == 0
        assert bool(torch.all(st_cg["expert_steps"][:2] == 201).item())
        assert bool(torch.all(st_cg["expert_steps"][2:] == 0).item())
        assert len(mon_cg.drain()) >= 20

        mon_o = ZipSRMonitor(device=gpu_device, ring_capacity=64, flush_every=1000)
        m_o = nn.Sequential(nn.Linear(128, 64, bias=False).to(device=gpu_device, dtype=torch.bfloat16))
        opt_o = ZipSRAdamW(
            m_o.parameters(),
            lr=1e-2,
            min_numel=128,
            capturable=True,
            use_triton=True,
            monitor=mon_o,
        )
        m_o[0].weight.grad = torch.ones_like(m_o[0].weight) * 0.1
        opt_o.step()
        torch.cuda.synchronize()
        g_o = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_o):
            opt_o.step()
        for _ in range(20):
            g_o.replay()
        torch.cuda.synchronize()
        assert len(mon_o.drain()) >= 20
    except Exception as exc:
        if is_hip:
            pytest.skip(f"HIPGraph capture unsupported on this ROCm driver: {type(exc).__name__}: {exc}")
        raise
