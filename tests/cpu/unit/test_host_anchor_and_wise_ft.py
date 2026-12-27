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
"""Unit tests for HostAnchorW0 (0 B GPU persistent), WiSE-FT blend, SLERP, and sft_low_forget."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import HostAnchorW0, ZipSRAdamW, build_zipsr_preset, wise_ft_blend
from zipsr_adamw.runtime.presets import PRESET_CONFIGS

def test_sft_low_forget_preset_and_anchor_zero_vram() -> None:
    cfg = PRESET_CONFIGS["sft_low_forget"]
    assert cfg["mode"] == "bf16_int8_kahan"
    assert cfg["use_cautious"] is False
    assert cfg["emb_state_mode"] == "row_v_int8_m"
    assert cfg["weight_decay"] == 0.0
    assert cfg["lr"] == pytest.approx(1e-5)
    assert cfg["anchor_config"]["anchor_decay"] == pytest.approx(0.01)

    model = nn.Sequential(nn.Linear(128, 128, bias=False).to(torch.bfloat16))
    bundle = build_zipsr_preset(model, "low_forget", enable_anchor=True, use_triton=False)
    assert bundle.anchor is not None
    assert bundle.anchor.gpu_persistent_bytes() == 0
    assert bundle.optimizer.param_groups[0]["weight_decay"] == 0.0
    assert bundle.optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)
    model[0].weight.grad = torch.randn_like(model[0].weight) * 0.01
    bundle.optimizer.step()
    res = bundle.anchor.apply_pull(bundle.optimizer, force=True)
    assert res["pulled"] is True and res["nonfinite_skipped"] == 0
    assert torch.isfinite(model[0].weight).all()
    bundle.anchor.detach()

def test_host_anchor_pull_convergence_and_nan_skip() -> None:
    torch.manual_seed(3)
    w0_data = torch.randn(64, 64, dtype=torch.bfloat16)
    model = nn.Sequential(nn.Linear(64, 64, bias=False).to(torch.bfloat16))
    with torch.no_grad():
        model[0].weight.copy_(w0_data)
    opt = ZipSRAdamW(model, lr=1e-3, use_triton=False)
    anchor = HostAnchorW0(model, anchor_decay=0.5, pull_every=1, storage_dtype="bf16")
    assert anchor.gpu_persistent_bytes() == 0
    with torch.no_grad():
        model[0].weight.add_(2.0)
    dist_before = (model[0].weight.float() - w0_data.float()).norm().item()
    res = anchor.apply_pull(opt, force=True)
    dist_after = (model[0].weight.float() - w0_data.float()).norm().item()
    assert res["pulled"] is True and dist_after < dist_before

    # NaN entries must be skipped safely without poisoning weight.
    with torch.no_grad():
        model[0].weight[0, 0] = float("nan")
    res_nan = anchor.apply_pull(opt, force=True)
    assert res_nan["nonfinite_skipped"] >= 1
    assert torch.isnan(model[0].weight[0, 0])
    assert torch.isfinite(model[0].weight[1:]).all()
    anchor.detach()

def test_wise_ft_blend_linear_and_slerp() -> None:
    torch.manual_seed(11)
    w0 = torch.randn(32, 32, dtype=torch.float32)
    w_ft = torch.randn(32, 32, dtype=torch.float32)
    base = {"0.weight": w0.clone()}
    m = nn.Sequential(nn.Linear(32, 32, bias=False))
    with torch.no_grad():
        m[0].weight.copy_(w_ft)
    wise_ft_blend(m, base, alpha=0.0, mode="linear")
    assert torch.allclose(m[0].weight, w0)
    with torch.no_grad():
        m[0].weight.copy_(w_ft)
    wise_ft_blend(m, base, alpha=1.0, mode="linear")
    assert torch.allclose(m[0].weight, w_ft)
    with torch.no_grad():
        m[0].weight.copy_(w_ft)
    wise_ft_blend(m, base, alpha=0.5, mode="linear")
    assert torch.allclose(m[0].weight, 0.5 * (w0 + w_ft), atol=1e-6)
    with torch.no_grad():
        m[0].weight.copy_(w_ft)
    wise_ft_blend(m, base, alpha=0.5, mode="slerp")
    assert math.isfinite(float(m[0].weight.norm().item()))
