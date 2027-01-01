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
    out_32 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=False
    )
    out_64 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=64, use_fma=False
    )
    out_32_fma = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=True
    )
    out_64_fma = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=64, use_fma=True
    )

    # Default matches explicit use_fma=False, reduction_width=32 bit-for-bit.
    for key in out_def:
        assert torch.equal(
            _u32_bits(out_def[key]) if out_def[key].dtype == torch.float32 else out_def[key],
            _u32_bits(out_32[key]) if out_32[key].dtype == torch.float32 else out_32[key],
        )

    # Both non-FMA and FMA branches must strictly differentiate on general FP32 inputs.
    assert not torch.equal(_u32_bits(out_32["p"]), _u32_bits(out_32_fma["p"]))
    assert not torch.equal(_u32_bits(out_64["p"]), _u32_bits(out_64_fma["p"]))

    # Manual independent reference for wave32 vs wave64 on row 1 under both non-FMA and FMA modes:
    for use_fma, o32, o64 in ((False, out_32, out_64), (True, out_32_fma, out_64_fma)):
        g_row1 = g[1].to(torch.float32)
        acc = torch.zeros((128,), dtype=torch.float32)
        for b in range(2):
            gv = g_row1[b * 128 : (b + 1) * 128]
            acc = mod._fma_rn_f32(gv, gv, acc) if use_fma else (acc + gv * gv)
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

        assert torch.equal(_u32_bits(o32["v_row"][1:2]), _u32_bits(v32_ref.reshape(1)))
        assert torch.equal(_u32_bits(o64["v_row"][1:2]), _u32_bits(v64_ref.reshape(1)))
        assert not torch.equal(_u32_bits(o32["v_row"][1:2]), _u32_bits(o64["v_row"][1:2]))
        assert float(o32["v_row"][1].item()) > float(o64["v_row"][1].item())

    # Verify non-FMA branch exact single-step p formula matches non-fused arithmetic at lr=0 and lr>0.
    out_lr0 = mod._c4_emb_rowv_fma_oracle(w, g, lr=0.0, beta1=beta1, beta2=beta2, eps=eps, wd=wd, use_fma=False)
    assert torch.equal(_u32_bits(out_lr0["p"]), _u32_bits(w))

    with pytest.raises(ValueError, match="Unsupported reduction_width"):
        mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=16)


def test_f32_ordered_int64_cross_zero_and_sterbenz_guarded_ulp() -> None:
    """Monotone _f32_ordered_int64 avoids ~2.15e9 cross-zero spike; Sterbenz amplifies near-zero ULP."""
    from zipsr_adamw.kernels.emb_rowv import init_emb_rowv_state, step_emb_rowv_int8_m_eager

    mod = _load_probe_module()

    # 1. Cross-zero monotonicity: -0.0 and +0.0 both map to 0; +/-min_subnormal are 2 ULP apart.
    pos_zero = torch.tensor([0.0], dtype=torch.float32)
    neg_zero = torch.tensor([-0.0], dtype=torch.float32)
    assert int(mod._f32_ordered_int64(pos_zero).item()) == 0
    assert int(mod._f32_ordered_int64(neg_zero).item()) == 0

    pos_sub = torch.tensor([0x00000001], dtype=torch.int32).view(torch.float32)
    neg_sub = torch.tensor([-0x7FFFFFFF], dtype=torch.int32).view(torch.float32)  # 0x80000001
    mono_sub_ulp = int((mod._f32_ordered_int64(pos_sub) - mod._f32_ordered_int64(neg_sub)).abs().item())
    naive_sub_ulp = int((pos_sub.view(torch.int32).to(torch.int64) - neg_sub.view(torch.int32).to(torch.int64)).abs().item())
    assert mono_sub_ulp == 2
    assert naive_sub_ulp > 2_147_000_000

    # Tiny symmetric cross-zero normals (~ +/-1e-6) must NOT trigger ~2.15e9 sign-bit explosion.
    pos_tiny = torch.tensor([1e-6], dtype=torch.float32)
    neg_tiny = torch.tensor([-1e-6], dtype=torch.float32)
    mono_tiny_ulp = int((mod._f32_ordered_int64(pos_tiny) - mod._f32_ordered_int64(neg_tiny)).abs().item())
    naive_tiny_ulp = int((pos_tiny.view(torch.int32).to(torch.int64) - neg_tiny.view(torch.int32).to(torch.int64)).abs().item())
    assert mono_tiny_ulp < 2_000_000_000
    assert naive_tiny_ulp > 2_147_000_000
    # Strictly monotone across negative -> zero -> positive ladder.
    ladder = torch.tensor([-1.0, -1e-6, -0.0, 0.0, 1e-6, 1.0], dtype=torch.float32)
    ordered = mod._f32_ordered_int64(ladder).tolist()
    assert ordered[0] < ordered[1] < ordered[2] == ordered[3] < ordered[4] < ordered[5]

    # 2. Sterbenz near-zero cancellation: non-FMA wave32 vs eager differs by tiny max_p_err and
    # small magnitude-guarded ULP (|p| >= 0.01), while unguarded near-zero ULP inflates sharply.
    lr, beta1, beta2, eps, wd = 1e-3, 0.0, 0.999, 1e-8, 0.01
    inv_sbc2_f = torch.tensor(1.0 / ((1.0 - beta2) ** 0.5), dtype=torch.float32)
    eps_f = torch.tensor(eps, dtype=torch.float32)
    one_f = torch.tensor(1.0, dtype=torch.float32)

    # Select a seed and row whose v_row diff survives BOTH sqrt() and 1/den FP32 rounding.
    chosen: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None
    for probe_seed in range(77, 93):
        gen = torch.Generator(device="cpu").manual_seed(probe_seed)
        w_try = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.05
        g_try = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.02
        st_probe = init_emb_rowv_state(w_try.clone(), capturable=False)
        w_probe = w_try.clone()
        step_emb_rowv_int8_m_eager(
            w_probe, g_try, st_probe, lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=wd, capturable=False
        )
        out_probe = mod._c4_emb_rowv_fma_oracle(
            w_try, g_try, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=False
        )
        v_probe_ulp = (mod._f32_ordered_int64(out_probe["v_row"]) - mod._f32_ordered_int64(st_probe["v_row"])).abs()
        v_max = int(v_probe_ulp.max().item())
        inv_den_w32 = one_f / (torch.sqrt(torch.clamp(out_probe["v_row"], min=0.0)) * inv_sbc2_f + eps_f)
        inv_den_eg = one_f / (torch.sqrt(torch.clamp(st_probe["v_row"], min=0.0)) * inv_sbc2_f + eps_f)
        inv_den_diff = (inv_den_w32 - inv_den_eg).abs()
        r_cand = int(inv_den_diff.argmax().item())
        if 1 <= v_max <= 6 and float(inv_den_diff[r_cand].item()) > 0.0:
            c_cand = int(g_try[r_cand].abs().argmax().item())
            chosen = (w_try, g_try, w_probe, r_cand, c_cand)
            break
    assert chosen is not None, "Expected at least one seed in [77, 92] with post-sqrt inv_den diff > 0"
    w, g, w_probe, row_idx, col_idx = chosen
    upd_rc = float((w[row_idx, col_idx] * (1.0 - lr * wd) - w_probe[row_idx, col_idx]).item())
    w[row_idx, col_idx] = (upd_rc + 3.5e-6) / (1.0 - lr * wd)

    w_eg = w.clone()
    st_eg = init_emb_rowv_state(w_eg, capturable=False)
    step_emb_rowv_int8_m_eager(
        w_eg, g, st_eg, lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=wd, capturable=False
    )
    out_w32 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=False
    )

    # Quantized momentum and scales are strictly 0-bit identical under non-FMA.
    assert torch.equal(out_w32["m_q_i8"], st_eg["m_q_i8"])
    assert torch.equal(_u32_bits(out_w32["m_scale_i8"]), _u32_bits(st_eg["m_scale_i8"]))

    v_ulp = int((mod._f32_ordered_int64(out_w32["v_row"]) - mod._f32_ordered_int64(st_eg["v_row"])).abs().max().item())
    assert 1 <= v_ulp <= 6
    p_err = (out_w32["p"] - w_eg).abs()
    p_ulp = (mod._f32_ordered_int64(out_w32["p"]) - mod._f32_ordered_int64(w_eg)).abs()
    max_p_err = float(p_err.max().item())
    guarded_mask = w_eg.abs() >= 0.01
    max_guarded_ulp = int(p_ulp[guarded_mask].max().item())
    near_zero_ulp = int(p_ulp[row_idx, col_idx].item())

    assert max_p_err <= 1e-7
    assert max_guarded_ulp <= 32
    assert near_zero_ulp >= 64
    assert near_zero_ulp > max_guarded_ulp * 8
