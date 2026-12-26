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
"""GPU-only tests for `row_v_int8_m` Triton kernel parity, `lr_scale` guards, and zero spills."""

from __future__ import annotations

import pytest
import torch

from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE
from zipsr_adamw.kernels.emb_rowv import (
    _emb_row_v_fp32_m_int8_kernel,
    init_emb_rowv_state,
    launch_emb_rowv_int8_m_step,
    step_emb_rowv_int8_m_eager,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]


@pytest.mark.parametrize("shape", [(17, 128), (19, 300), (32, 768)])
@pytest.mark.parametrize(
    "p_dtype,g_dtype",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ],
)
def test_emb_rowv_triton_vs_eager_parity_and_zero_spills_gpu(
    gpu_device: torch.device,
    shape: tuple[int, int],
    p_dtype: torch.dtype,
    g_dtype: torch.dtype,
    assert_kernel_spills,
) -> None:
    torch.manual_seed(123 + shape[1])
    w_t = (torch.randn(shape, device=gpu_device, dtype=torch.float32) * 0.02).to(p_dtype)
    w_r = w_t.clone()
    st_t = init_emb_rowv_state(w_t, capturable=False)
    st_r = init_emb_rowv_state(w_r, capturable=False)

    for _ in range(3):
        g = torch.randn(shape, device=gpu_device, dtype=torch.float32).to(g_dtype)
        bk = launch_emb_rowv_int8_m_step(
            w_t,
            g,
            st_t,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            use_triton=True,
        )
        assert bk == "triton_emb_rowv_int8_m"
        step_emb_rowv_int8_m_eager(
            w_r, g, st_r, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01
        )
    torch.cuda.synchronize()
    w_tol = 1e-6 if p_dtype == torch.float32 else 1e-2
    assert float((w_t.float() - w_r.float()).abs().max().item()) < w_tol
    vr_rel = (st_t["v_row"] - st_r["v_row"]).abs() / torch.clamp(st_r["v_row"].abs(), min=1e-30)
    assert float(vr_rel.max().item()) < 1e-6
    assert int((st_t["m_q_i8"] != st_r["m_q_i8"]).sum().item()) == 0
    assert_kernel_spills((_emb_row_v_fp32_m_int8_kernel,), f"emb_rowv_{shape}_{p_dtype}")


@pytest.mark.parametrize("shape", [(17, 128), (19, 300)])
def test_emb_rowv_bf16_sr_bit_exact_and_zero_spills_gpu(
    gpu_device: torch.device,
    shape: tuple[int, int],
    assert_kernel_spills,
) -> None:
    torch.manual_seed(777 + shape[1])
    w_t = (torch.randn(shape, device=gpu_device, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    w_r = w_t.clone()
    st_t = init_emb_rowv_state(w_t, capturable=False)
    st_r = init_emb_rowv_state(w_r, capturable=False)
    for step_idx in range(3):
        g = (torch.randn(shape, device=gpu_device, dtype=torch.float32) * 0.01).to(torch.bfloat16)
        bk = launch_emb_rowv_int8_m_step(
            w_t,
            g,
            st_t,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            use_triton=True,
            use_bf16_sr=True,
            base_seed=42,
        )
        assert bk == "triton_emb_rowv_int8_m"
        step_emb_rowv_int8_m_eager(
            w_r,
            g,
            st_r,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            use_bf16_sr=True,
            base_seed=42,
        )
        if step_idx == 0:
            torch.cuda.synchronize()
            assert torch.equal(w_t.view(torch.uint16), w_r.view(torch.uint16))
            assert torch.equal(st_t["m_q_i8"], st_r["m_q_i8"])
            assert torch.equal(st_t["m_scale_i8"], st_r["m_scale_i8"])
    torch.cuda.synchronize()
    w_diff = (w_t.view(torch.int32) - w_r.view(torch.int32)).abs()
    assert int(w_diff.max().item()) <= 1
    assert int((w_diff > 0).sum().item()) <= max(1, w_t.numel() // 1000)
    assert torch.equal(st_t["m_q_i8"], st_r["m_q_i8"])
    ms_rel = (st_t["m_scale_i8"] - st_r["m_scale_i8"]).abs() / torch.clamp(
        st_r["m_scale_i8"].abs(), min=1e-30
    )
    assert float(ms_rel.max().item()) < 1e-6
    assert_kernel_spills((_emb_row_v_fp32_m_int8_kernel,), f"emb_rowv_bf16sr_{shape}")


def test_emb_rowv_cold_exit_classes_a_to_d_gpu_parity(gpu_device: torch.device) -> None:
    def _mk_pair(p_init: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict, dict]:
        wt = p_init.to(device=gpu_device).clone()
        wr = p_init.to(device=gpu_device).clone()
        return (
            wt,
            wr,
            init_emb_rowv_state(wt, capturable=False),
            init_emb_rowv_state(wr, capturable=False),
        )

    # Class A: g^2 underflows to 0.0 in FP32 while g != 0.
    wt, wr, stt, str_ = _mk_pair(torch.full((1, 128), 1e-18, dtype=torch.bfloat16))
    ga = torch.full((1, 128), 2e-23, device=gpu_device, dtype=torch.bfloat16)
    launch_emb_rowv_int8_m_step(
        wt,
        ga,
        stt,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=True,
        base_seed=42,
        use_triton=True,
    )
    step_emb_rowv_int8_m_eager(
        wr,
        ga,
        str_,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=True,
        base_seed=42,
    )
    assert torch.equal(wt.view(torch.uint16), wr.view(torch.uint16))
    assert torch.equal(stt["m_q_i8"], str_["m_q_i8"])

    # Class B: step-1 v_1 underflows to 0.0 with default betas=(0.9, 0.999), step-2 g=0 decays m.
    wt, wr, stt, str_ = _mk_pair(torch.full((1, 128), 1e-18, dtype=torch.bfloat16))
    gb = torch.full((1, 128), 5e-22, device=gpu_device, dtype=torch.bfloat16)
    gz = torch.zeros_like(gb)
    for g in (gb, gz):
        launch_emb_rowv_int8_m_step(
            wt,
            g,
            stt,
            lr=0.01,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.0,
            use_bf16_sr=True,
            base_seed=42,
            use_triton=True,
        )
        step_emb_rowv_int8_m_eager(
            wr,
            g,
            str_,
            lr=0.01,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.0,
            use_bf16_sr=True,
            base_seed=42,
        )
    assert torch.equal(wt.view(torch.uint16), wr.view(torch.uint16))
    assert torch.equal(stt["m_scale_i8"], str_["m_scale_i8"])

    # Class C: loaded state with v_row == 0.0 and m_scale_i8 > 0.0.
    wt, wr, stt, str_ = _mk_pair(torch.ones((1, 128), dtype=torch.bfloat16))
    for st in (stt, str_):
        st["step"] = 10
        st["v_row"].zero_()
        st["m_q_i8"].fill_(127)
        st["m_scale_i8"].fill_(1e-4)
    launch_emb_rowv_int8_m_step(
        wt,
        gz,
        stt,
        lr=0.01,
        beta1=0.99,
        beta2=0.5,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
        use_triton=True,
    )
    step_emb_rowv_int8_m_eager(
        wr,
        gz,
        str_,
        lr=0.01,
        beta1=0.99,
        beta2=0.5,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
    )
    assert torch.equal(wt.view(torch.uint16), wr.view(torch.uint16))

    # Class D: negative zero (-0.0 / 0x8000) and eps == 0.0 parity.
    neg_z = torch.zeros((1, 128), dtype=torch.int16).fill_(-32768).view(torch.bfloat16)
    wt, wr, stt, str_ = _mk_pair(neg_z)
    launch_emb_rowv_int8_m_step(
        wt,
        gz,
        stt,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
        use_triton=True,
    )
    step_emb_rowv_int8_m_eager(
        wr,
        gz,
        str_,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
    )
    assert torch.equal(wt.view(torch.uint16), wr.view(torch.uint16))

    wt, wr, stt, str_ = _mk_pair(torch.ones((1, 128), dtype=torch.bfloat16))
    launch_emb_rowv_int8_m_step(
        wt,
        gz,
        stt,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=0.0,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
        use_triton=True,
    )
    step_emb_rowv_int8_m_eager(
        wr,
        gz,
        str_,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=0.0,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
    )
    assert torch.equal(torch.isnan(wt), torch.isnan(wr))


@pytest.mark.parametrize("bad_lr", [-1e-3, float("nan"), float("inf")])
def test_emb_rowv_gpu_illegal_scalar_lr_no_step_increment(
    gpu_device: torch.device, bad_lr: float
) -> None:
    p = torch.randn(17, 128, device=gpu_device, dtype=torch.bfloat16)
    st = init_emb_rowv_state(p, capturable=False)
    p_ref = p.clone()
    launch_emb_rowv_int8_m_step(
        p,
        torch.randn_like(p),
        st,
        lr=bad_lr,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        use_triton=True,
    )
    torch.cuda.synchronize()
    assert int(st["step"]) == 0
    assert torch.equal(p, p_ref)


@pytest.mark.parametrize("bad_scale", [0.0, float("nan"), float("inf"), -1.0])
def test_emb_rowv_gpu_lr_scale_guard(gpu_device: torch.device, bad_scale: float) -> None:
    p = torch.randn(17, 128, device=gpu_device, dtype=torch.float32)
    st = init_emb_rowv_state(p, capturable=False)
    launch_emb_rowv_int8_m_step(
        p,
        torch.randn_like(p),
        st,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        use_triton=True,
    )
    torch.cuda.synchronize()
    p_ref = p.clone()
    v_ref = st["v_row"].clone()
    m_ref = st["m_q_i8"].clone()
    s_ref = st["m_scale_i8"].clone()
    launch_emb_rowv_int8_m_step(
        p,
        torch.full_like(p, float("nan")),
        st,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.01,
        use_triton=True,
        lr_scale=torch.tensor(bad_scale, device=gpu_device, dtype=torch.float32),
    )
    torch.cuda.synchronize()
    assert torch.equal(p, p_ref)
    assert torch.equal(st["v_row"], v_ref)
    assert torch.equal(st["m_q_i8"], m_ref)
    assert torch.equal(st["m_scale_i8"], s_ref)
