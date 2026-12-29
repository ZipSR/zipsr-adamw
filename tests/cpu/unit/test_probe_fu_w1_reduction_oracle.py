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
"""Pure-CPU tests for `probe_fu_w1_nv_noftz_l4.py` wave32 / wave64 reduction oracles."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.conftest import REPO_ROOT


def _load_probe_module() -> Any:
    path = Path(REPO_ROOT) / "scripts" / "probe_fu_w1_nv_noftz_l4.py"
    spec = importlib.util.spec_from_file_location("probe_fu_w1_nv_noftz_l4", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _u32_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint32)


def test_resolve_wave_size_auto_and_override() -> None:
    mod = _load_probe_module()
    assert mod._resolve_wave_size("gfx942", None) == 64
    assert mod._resolve_wave_size("gfx940", None) == 64
    assert mod._resolve_wave_size("gfx950", None) == 64
    assert mod._resolve_wave_size("hip_wave64", None) == 64
    assert mod._resolve_wave_size("gfx1101", None) == 32
    assert mod._resolve_wave_size("sm_89", None) == 32
    assert mod._resolve_wave_size("sm_89", 64) == 64
    assert mod._resolve_wave_size("gfx942", 32) == 32
    with pytest.raises(ValueError, match="Unsupported wave_size"):
        mod._resolve_wave_size("sm_89", 16)


def test_c4_oracle_wave32_exact_match_and_wave64_reduction_tree() -> None:
    mod = _load_probe_module()
    gen = torch.Generator(device="cpu").manual_seed(2026)
    w = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.02
    g = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.1
    # Construct values where wave32 ((w0+w2)+(w1+w3)) vs wave64 (shfl_xor 32,16,8,4,2,1; w0+w1)
    # strictly differentiate non-associative FP32 addition order by 1 exact ULP at 1.0 (ulp=2^-23):
    #   wave32: ws = [1.0, 2^-24, 0.0, 2^-24] -> (1+0)+(2^-24+2^-24) = 1.0 + 2^-23
    #   wave64: ws64 = [fl(1+2^-24)=1.0, fl(0+2^-24)=2^-24] -> fl(1.0+2^-24) = 1.0 (tie to even)
    g[1, :] = 0.0
    g[1, 0] = 1.0
    g[1, 32] = 2.0**-12
    g[1, 64] = 0.0
    g[1, 96] = 2.0**-12

    lr, beta1, beta2, eps, wd = 1e-3, 0.0, 0.999, 1e-8, 0.01
    out_def = mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd)
    out_32 = mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32)
    out_64 = mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=64)

    for key in out_def:
        assert torch.equal(_u32_bits(out_def[key]) if out_def[key].dtype == torch.float32 else out_def[key],
                           _u32_bits(out_32[key]) if out_32[key].dtype == torch.float32 else out_32[key])

    # Manual independent reference for wave32 vs wave64 on row 1:
    g_row1 = g[1].to(torch.float32)
    acc = torch.zeros((128,), dtype=torch.float32)
    for b in range(2):
        gv = g_row1[b * 128 : (b + 1) * 128]
        acc = mod._fma_rn_f32(gv, gv, acc)
    ws32 = []
    for wi in range(4):
        s = acc[wi * 32 : (wi + 1) * 32].clone()
        for off in (16, 8, 4, 2, 1):
            s = s + s[torch.arange(32) ^ off]
        ws32.append(s[0])
    v32_ref = mod._f32_s(1.0 - beta2) * (((ws32[0] + ws32[2]) + (ws32[1] + ws32[3])) * mod._f32_s(1.0 / 256.0))
    ws64 = []
    for wi in range(2):
        s = acc[wi * 64 : (wi + 1) * 64].clone()
        for off in (32, 16, 8, 4, 2, 1):
            s = s + s[torch.arange(64) ^ off]
        ws64.append(s[0])
    v64_ref = mod._f32_s(1.0 - beta2) * ((ws64[0] + ws64[1]) * mod._f32_s(1.0 / 256.0))

    assert torch.equal(_u32_bits(out_32["v_row"][1:2]), _u32_bits(v32_ref.reshape(1)))
    assert torch.equal(_u32_bits(out_64["v_row"][1:2]), _u32_bits(v64_ref.reshape(1)))
    assert not torch.equal(_u32_bits(out_32["v_row"][1:2]), _u32_bits(out_64["v_row"][1:2]))
    assert float(out_32["v_row"][1].item()) > float(out_64["v_row"][1].item())

    with pytest.raises(ValueError, match="Unsupported reduction_width"):
        mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=16)
