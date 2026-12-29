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
"""Unit tests for HostPolyakEMA, tail-weighted SWA, EDM2 multi-EMA, and Target-Encoder EMA."""
from __future__ import annotations
from tests.conftest import REPO_ROOT
import math
import time
import warnings
from collections import deque
import pytest
import torch
import torch.nn as nn
import zipsr_adamw.runtime.ema.aggregators as ema_mod
from zipsr_adamw.runtime.ema import HostEDM2MultiEMA, HostPolyakEMA
import copy
import json
from pathlib import Path
from typing import Any
import zipsr_adamw
from zipsr_adamw import (
    TargetEMAEpilogueHandle, ZipSRAdamW, attach_target_encoder_ema_epilogue, edm2_exp_to_std, edm2_std_to_exp,
)
from zipsr_adamw.kernels.epilogues.target_ema import launch_zipsr_target_ema_step
from zipsr_adamw.runtime.epilogue_plugins import step_target_ema_eager
from zipsr_adamw.runtime.ema import EDM2_MAX_SIGMA_REL
def test_polyak_window_incremental_parity_drift_reset_chunked_nan_and_legacy_ckpt() -> None:
    torch.manual_seed(42)
    win = 4
    model = nn.Sequential(nn.Linear(8, 16, bias=False), nn.Linear(16, 4, bias=True))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.0)
    ema = HostPolyakEMA(
        model,
        mode="polyak_window",
        window_size=win,
        update_every=1,
        async_cpu_thread=False,
    )
    ref_dq: dict[str, deque[torch.Tensor]] = {n: deque(maxlen=win) for n, _ in model.named_parameters()}
    total_updates = win * 4 + 2
    for u in range(1, total_updates + 1):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if u == 7 and n == "0.weight":
                    p.fill_(float("nan"))
                else:
                    p.copy_(torch.randn_like(p) + float(u) * 0.25)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ran = ema.update(step=u)
        assert ran is True
        if u == 7:
            assert any("non-finite" in str(w.message) for w in caught)
            for n, p in model.named_parameters():
                if n != "0.weight":
                    ref_dq[n].append(p.detach().clone())
        else:
            for n, p in model.named_parameters():
                ref_dq[n].append(p.detach().clone())
        for n in ref_dq:
            ref_mean = torch.stack([t.float() for t in ref_dq[n]], dim=0).mean(dim=0)
            assert torch.allclose(ema.get_shadow(n), ref_mean, atol=1e-5, rtol=1e-5)
    snap_bytes = sum(t.numel() * t.element_size() for dq in ema._window_bufs.values() for t in dq)
    wsum_bytes = sum(t.numel() * t.element_size() for t in ema._window_sums.values())
    assert wsum_bytes > 0
    mem = ema.report_memory_bytes()
    assert mem["host_window_bytes"] == snap_bytes + wsum_bytes
    assert mem["gpu_persistent_bytes"] == 0
    sd = ema.state_dict()
    assert "_window_sums" not in sd
    sd_nc = dict(sd)
    sd_nc["window_bufs"] = {
        k: [t.t().contiguous().t() if t.ndim == 2 else t for t in v] for k, v in sd["window_bufs"].items()
    }
    if sd_nc["window_bufs"]["0.weight"]:
        assert not sd_nc["window_bufs"]["0.weight"][0].is_contiguous()
    ema2 = HostPolyakEMA(model, mode="polyak_window", window_size=win, update_every=1, async_cpu_thread=False)
    ema2.load_state_dict(sd_nc)
    assert set(ema2._window_sums.keys()) == set(ema._window_bufs.keys())
    assert all(v == 0 for v in ema2._window_inc_steps.values())
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(torch.randn_like(p) + 99.0)
            ref_dq[n].append(p.detach().clone())
    assert ema2.update(step=total_updates + 1) is True
    for n in ref_dq:
        ref_mean = torch.stack([t.float() for t in ref_dq[n]], dim=0).mean(dim=0)
        assert torch.allclose(ema2.get_shadow(n), ref_mean, atol=1e-5, rtol=1e-5)
    dcp_sd = ema2.as_dcp_stateful().state_dict()
    ema3 = HostPolyakEMA(model, mode="polyak_window", window_size=win, update_every=1, async_cpu_thread=False)
    ema3.as_dcp_stateful().load_state_dict(dcp_sd)
    for n in ref_dq:
        assert torch.equal(ema3.get_shadow(n), ema2.get_shadow(n))
    orig_max = ema_mod._MAX_SCRATCH_F32_ELEMS
    try:
        ema_mod._MAX_SCRATCH_F32_ELEMS = 17
        chunk_m = nn.Linear(8, 8, bias=False)
        ema_c = HostPolyakEMA(chunk_m, mode="polyak_window", window_size=3, update_every=1, async_cpu_thread=False)
        c_dq: deque[torch.Tensor] = deque(maxlen=3)
        for u in range(1, 10):
            t_full = torch.randn(8, 8, dtype=torch.bfloat16) + float(u)
            flat = t_full.view(-1)
            ema_c._apply_chunk_to_shadow(
                "weight",
                0,
                flat[:29],
                update_idx=u,
                is_final_chunk=False,
                full_shape=(8, 8),
                full_numel=64,
            )
            ema_c._apply_chunk_to_shadow(
                "weight",
                29,
                flat[29:],
                update_idx=u,
                is_final_chunk=True,
                full_shape=(8, 8),
                full_numel=64,
            )
            c_dq.append(t_full.float())
            ref = torch.stack(list(c_dq), dim=0).mean(dim=0)
            assert torch.allclose(ema_c.get_shadow("weight"), ref, atol=1e-5, rtol=1e-5)
        ema_c.close()
    finally:
        ema_mod._MAX_SCRATCH_F32_ELEMS = orig_max
    ema.close()
    ema2.close()
    ema3.close()
def test_polyak_window_size1_and_sub_before_add_overflow_recovery() -> None:
    m1 = nn.Linear(4, 4, bias=False)
    ema1 = HostPolyakEMA(m1, mode="polyak_window", window_size=1, update_every=1, async_cpu_thread=False)
    for val in (1e8, 1.0, 2e38, -2e38, 3.25):
        with torch.no_grad():
            m1.weight.fill_(val)
        assert ema1.update() is True
        assert torch.equal(ema1.get_shadow("weight"), torch.full((4, 4), val, dtype=torch.float32))
        assert len(ema1._window_sums) == 0
    ema1.close()
    m2 = nn.Linear(4, 4, bias=False)
    ema2 = HostPolyakEMA(m2, mode="polyak_window", window_size=2, update_every=1, async_cpu_thread=False)
    for val in (2.0e38, 1.0e38, 2.0e38):
        with torch.no_grad():
            m2.weight.fill_(val)
        assert ema2.update() is True
        assert bool(torch.isfinite(ema2.get_shadow("weight")).all())
    assert torch.allclose(ema2.get_shadow("weight"), torch.full((4, 4), 1.5e38), rtol=1e-5)
    ema2._window_sums["weight"].fill_(float("inf"))
    with torch.no_grad():
        m2.weight.fill_(4.0)
    assert ema2.update() is True
    assert ema2._window_inc_steps["weight"] == 0
    assert bool(torch.isfinite(ema2.get_shadow("weight")).all())
    assert torch.allclose(ema2.get_shadow("weight"), torch.full((4, 4), 1.0e38 + 2.0), rtol=1e-5)
    ema2.close()
@pytest.mark.parametrize("swa_weight_mode", ["uniform", "linear", "quadratic"])
def test_swa_weighted_modes_analytical_parity_and_1x_ram(swa_weight_mode: str) -> None:
    model = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    ema = HostPolyakEMA(
        model,
        mode="swa",
        swa_weight_mode=swa_weight_mode,  # type: ignore[arg-type]
        update_every=1,
        async_cpu_thread=False,
    )
    num_acc = torch.zeros_like(model.weight, dtype=torch.float32)
    den = 0.0
    for u in range(1, 10):
        val = torch.full_like(model.weight, float(u) * 0.5 + 1.0)
        with torch.no_grad():
            model.weight.copy_(val)
        assert ema.update(step=u) is True
        w = 1.0 if swa_weight_mode == "uniform" else (float(u) if swa_weight_mode == "linear" else float(u * u))
        num_acc.add_(val * w)
        den += w
        assert torch.allclose(ema.get_shadow("weight"), num_acc / den, atol=1e-5, rtol=1e-5)
    assert len(ema._window_bufs) == 0
    mem = ema.report_memory_bytes()
    assert mem["host_window_bytes"] == 0
    assert mem["gpu_persistent_bytes"] == 0
    sd = ema.state_dict()
    assert sd["swa_weight_mode"] == swa_weight_mode
    assert math.isclose(sd["swa_weight_sums"]["weight"], den, rel_tol=1e-12)
    assert sd["swa_weight_spans"]["weight"] == [[64, den]]
    ema2 = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    ema2.load_state_dict(sd)
    assert ema2.swa_weight_mode == swa_weight_mode
    dcp_sd = ema2.as_dcp_stateful().state_dict()
    ema3 = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    ema3.as_dcp_stateful().load_state_dict(dcp_sd)
    assert ema3.swa_weight_mode == swa_weight_mode
    assert ema3._swa_weight_spans["weight"] == [(64, den)]
    with torch.no_grad():
        val10 = torch.full_like(model.weight, -3.5)
        model.weight.copy_(val10)
    assert ema3.update(step=10) is True
    w10 = 1.0 if swa_weight_mode == "uniform" else (10.0 if swa_weight_mode == "linear" else 100.0)
    assert torch.allclose(ema3.get_shadow("weight"), (num_acc + val10 * w10) / (den + w10), atol=1e-5, rtol=1e-5)
    ema.close()
    ema2.close()
    ema3.close()
def test_swa_unaligned_multi_slab_spans_overflow_legacy_and_edm2_fanout() -> None:
    model = nn.Linear(8, 8, bias=False)
    with pytest.raises(ValueError, match="swa_weight_mode"):
        HostPolyakEMA(model, mode="swa", swa_weight_mode="cubic", async_cpu_thread=False)  # type: ignore[arg-type]
    for bad_mode in ("ema", "polyak_window"):
        e_nm = HostPolyakEMA(model, mode=bad_mode, update_every=1, async_cpu_thread=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mode='swa'"):
            e_nm.update(step=1, weight=2.0)
        assert e_nm.call_count == 0 and e_nm._last_step == 0 and e_nm.num_updates == 0
        e_nm.close()
    ema = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    with pytest.raises(TypeError, match="bool"):
        ema.update(step=1, weight=True)
    for bad_w in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight"):
            ema.update(step=5, weight=bad_w)
    assert ema.call_count == 0 and ema._last_step == 0 and ema.num_updates == 0
    # Overflow pre-check in update(): zero counter skew (num_updates == 1, call_count == 1).
    with torch.no_grad():
        model.weight.fill_(2.0)
    assert ema.update(step=1, weight=1e308) is True
    assert ema._swa_weight_sums["weight"] == 1e308
    # Deduplicated identical step returns False without spurious overflow.
    assert ema.update(step=1, weight=1e308) is False
    with torch.no_grad():
        model.weight.fill_(9.0)
    with pytest.raises(OverflowError, match="overflowed"):
        ema.update(step=2, weight=1e308)
    assert ema.num_updates == 1 and ema.call_count == 1 and ema._last_step == 1
    assert ema._swa_weight_sums["weight"] == 1e308
    assert ema._swa_weight_spans["weight"] == [(64, 1e308)]
    assert torch.allclose(ema.get_shadow("weight"), torch.full((8, 8), 2.0))
    ema.close()
    # Corrupt swa_weight_sums / swa_weight_spans fail closed in load_state_dict.
    ema_v = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    base_sd = ema_v.state_dict()
    for bad_ws in (123, {"weight": True}, {"weight": -1.0}, {"weight": float("inf")}):
        with pytest.raises((TypeError, ValueError)):
            ema_v.load_state_dict(dict(base_sd, swa_weight_sums=bad_ws))
    for bad_sp in (
        "bad",
        {"weight": []},
        {"weight": [[64]]},
        {"weight": [[True, 1.0]]},
        {"weight": [[32, 1.0], [32, 2.0]]},
        {"weight": [[32, 1.0]]},
        {"weight": [[64, True]]},
        {"weight": [[64, -1.0]]},
        {"weight": [[64, float("nan")]]},
    ):
        with pytest.raises((TypeError, ValueError)):
            ema_v.load_state_dict(dict(base_sd, swa_weight_spans=bad_sp))
    ema_v.close()
    # Legacy SWA checkpoint missing BOTH swa_weight_sums and swa_weight_spans with num_updates > 0.
    ema_leg = HostPolyakEMA(model, mode="swa", update_every=1, async_cpu_thread=False)
    ema_leg.load_state_dict(
        {
            "mode": "swa",
            "decay": 0.999,
            "update_every": 1,
            "warmup_steps": 0,
            "window_size": 16,
            "num_updates": 4,
            "call_count": 4,
            "last_step": 4,
            "shadows": {"weight": torch.full((8, 8), 3.0, dtype=torch.float32)},
            "window_bufs": {},
        }
    )
    with torch.no_grad():
        model.weight.fill_(8.0)
    assert ema_leg.update(step=5) is True
    assert ema_leg._swa_weight_sums["weight"] == 5.0
    assert ema_leg._swa_weight_spans["weight"] == [(64, 5.0)]
    assert torch.allclose(ema_leg.get_shadow("weight"), torch.full((8, 8), 4.0), atol=1e-5)
    ema_leg.close()
    # Unaligned multi-slab SWA (0:20+20:64 and 0:29+29:64 with step_elems=32, initial shadow=100.0).
    orig_max = ema_mod._MAX_SCRATCH_F32_ELEMS
    try:
        ema_mod._MAX_SCRATCH_F32_ELEMS = 32
        for split in (20, 29):
            m_u = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                m_u.weight.fill_(100.0)
            ema_u = HostPolyakEMA(m_u, mode="swa", update_every=1, async_cpu_thread=False)
            for u, val in ((1, 1.0), (2, 5.0)):
                t = torch.full((64,), val)
                ema_u._apply_chunk_to_shadow(
                    "weight",
                    0,
                    t[:split],
                    update_idx=u,
                    is_final_chunk=False,
                    full_shape=(8, 8),
                    full_numel=64,
                )
                ema_u._apply_chunk_to_shadow(
                    "weight",
                    split,
                    t[split:],
                    update_idx=u,
                    is_final_chunk=True,
                    full_shape=(8, 8),
                    full_numel=64,
                )
            assert ema_u._swa_weight_sums["weight"] == 2.0
            assert ema_u._swa_weight_spans["weight"] == [(64, 2.0)]
            assert torch.allclose(ema_u.get_shadow("weight"), torch.full((8, 8), 3.0), atol=1e-6)
            ema_u.close()
        # Mixed finite + NaN across unaligned slabs (0:20 finite, 20:64 contains NaN at 25).
        m_m = nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            m_m.weight.fill_(100.0)
        ema_m = HostPolyakEMA(m_m, mode="swa", update_every=1, async_cpu_thread=False)
        t1 = torch.full((64,), 1.0)
        t2 = torch.full((64,), 5.0)
        t2[25] = float("nan")
        t3 = torch.full((64,), 9.0)
        for u, t, w in ((1, t1, 2.0), (2, t2, 6.0), (3, t3, 2.0)):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                ema_m._apply_chunk_to_shadow(
                    "weight",
                    0,
                    t[:20],
                    update_idx=u,
                    is_final_chunk=False,
                    full_shape=(8, 8),
                    full_numel=64,
                    sample_weight=w,
                )
                ema_m._apply_chunk_to_shadow(
                    "weight",
                    20,
                    t[20:],
                    update_idx=u,
                    is_final_chunk=True,
                    full_shape=(8, 8),
                    full_numel=64,
                    sample_weight=w,
                )
        sh = ema_m.get_shadow("weight").view(-1)
        assert ema_m._swa_weight_sums["weight"] == 10.0
        assert ema_m._swa_weight_spans["weight"] == [(20, 10.0), (52, 4.0), (64, 10.0)]
        assert torch.allclose(sh[:20], torch.full((20,), (1.0 * 2.0 + 5.0 * 6.0 + 9.0 * 2.0) / 10.0), atol=1e-5)
        assert torch.allclose(sh[20:52], torch.full((32,), (1.0 * 2.0 + 9.0 * 2.0) / 4.0), atol=1e-5)
        assert torch.allclose(sh[52:], torch.full((12,), (1.0 * 2.0 + 5.0 * 6.0 + 9.0 * 2.0) / 10.0), atol=1e-5)
        sd_m = ema_m.state_dict()
        ema_m2 = HostPolyakEMA(m_m, mode="swa", update_every=1, async_cpu_thread=False)
        ema_m2.load_state_dict(sd_m)
        assert ema_m2._swa_weight_spans["weight"] == [(20, 10.0), (52, 4.0), (64, 10.0)]
        ema_m.close()
        ema_m2.close()
    finally:
        ema_mod._MAX_SCRATCH_F32_ELEMS = orig_max
    # HostEDM2MultiEMA round-trip covering _fanout_process_slab.
    m_e = nn.Linear(8, 8, bias=False)
    multi = HostEDM2MultiEMA(m_e, stds=(0.05, 0.10), update_every=1, async_cpu_thread=False)
    for u in range(1, 5):
        with torch.no_grad():
            m_e.weight.fill_(float(u))
        assert multi.update(step=u) is True
    sd_multi = multi.state_dict()
    multi2 = HostEDM2MultiEMA(m_e, stds=(0.05, 0.10), update_every=1, async_cpu_thread=False)
    multi2.load_state_dict(sd_multi)
    for s in (0.05, 0.10):
        assert torch.equal(multi2.get_ema(s).get_shadow("weight"), multi.get_ema(s).get_shadow("weight"))
    multi.close()
    multi2.close()
def test_report_memory_bytes_waits_under_async_thread() -> None:
    m = nn.Linear(64, 64, bias=False)
    ema = HostPolyakEMA(m, mode="polyak_window", window_size=4, update_every=1, async_cpu_thread=True)
    for u in range(1, 6):
        with torch.no_grad():
            m.weight.copy_(torch.randn_like(m.weight))
        ema.update(step=u)
        mem = ema.report_memory_bytes()
        assert mem["gpu_persistent_bytes"] == 0
        assert mem["host_window_bytes"] >= 64 * 64 * 4 * 2
    ema.close()
def test_polyak_window_incremental_scaling_regression() -> None:
    torch.manual_seed(0)
    m_small = nn.Linear(128, 128, bias=False)
    m_large = nn.Linear(128, 128, bias=False)
    ema_w4 = HostPolyakEMA(m_small, mode="polyak_window", window_size=4, update_every=1, async_cpu_thread=False)
    ema_w64 = HostPolyakEMA(m_large, mode="polyak_window", window_size=64, update_every=1, async_cpu_thread=False)
    for u in range(1, 66):
        with torch.no_grad():
            m_small.weight.fill_(float(u))
            m_large.weight.fill_(float(u))
        ema_w4.update(step=u)
        ema_w64.update(step=u)
    ema_w4._window_inc_steps["weight"] = 0
    ema_w64._window_inc_steps["weight"] = 0
    t0 = time.perf_counter()
    for u in range(66, 98):
        with torch.no_grad():
            m_small.weight.fill_(float(u))
        ema_w4.update(step=u)
        if ema_w4._window_inc_steps["weight"] >= 3:
            ema_w4._window_inc_steps["weight"] = 0
    dt_w4 = max(time.perf_counter() - t0, 1e-6)
    t1 = time.perf_counter()
    for u in range(66, 98):
        with torch.no_grad():
            m_large.weight.fill_(float(u))
        ema_w64.update(step=u)
    dt_w64 = time.perf_counter() - t1
    assert dt_w64 < dt_w4 * 10.0, f"W=64 ({dt_w64:.4f}s) scaled linearly vs W=4 ({dt_w4:.4f}s)"
    ema_w4.close()
    ema_w64.close()
def test_tail_uniform_poly_suffix_and_inv_lr_exact_online_equivalence() -> None:
    vals = [1.0, 2.0, 4.0, 8.0, 16.0]
    progs = [0.2, 0.5, 0.75, 0.9, 1.0]
    lrs = [1.0, 0.5, 0.25, 0.1, 0.0]
    lr_max = 1.0
    # 1. tail_uniform: only u >= 0.75 (indices 2, 3, 4 -> mean of 4, 8, 16 = 28/3)
    m1 = nn.Linear(4, 2, bias=False)
    ema1 = HostPolyakEMA(m1, mode="swa", swa_weight_mode="tail_uniform", update_every=1, async_cpu_thread=False)
    with torch.no_grad():
        for v, u in zip(vals, progs, strict=True):
            m1.weight.fill_(v)
            ema1.update(progress=u)
    assert torch.allclose(ema1.get_shadow("weight"), torch.full((2, 4), 28.0 / 3.0), atol=1e-5)
    assert ema1.report_memory_bytes()["host_window_bytes"] == 0
    ema1.close()
    # 2. poly_suffix: w = u^4
    m2 = nn.Linear(4, 2, bias=False)
    ema2 = HostPolyakEMA(m2, mode="swa", swa_weight_mode="poly_suffix", update_every=1, async_cpu_thread=False)
    with torch.no_grad():
        for v, u in zip(vals, progs, strict=True):
            m2.weight.fill_(v)
            ema2.update(progress=u)
    ws = [u**4 for u in progs]
    exp2 = sum(w * v for w, v in zip(ws, vals, strict=True)) / sum(ws)
    assert torch.allclose(ema2.get_shadow("weight"), torch.full((2, 4), exp2), atol=1e-5)
    assert ema2.report_memory_bytes()["host_window_bytes"] == 0
    ema2.close()
    # 3. inv_lr: u >= 0.50, w = 1 / (lr + 0.05 * lr_max)
    m3 = nn.Linear(4, 2, bias=False)
    ema3 = HostPolyakEMA(m3, mode="swa", swa_weight_mode="inv_lr", update_every=1, async_cpu_thread=False)
    with torch.no_grad():
        for v, u, lr in zip(vals, progs, lrs, strict=True):
            m3.weight.fill_(v)
            ema3.update(progress=u, lr=lr, lr_max=lr_max)
    pairs = [(v, 1.0 / (lr + 0.05 * lr_max)) for v, u, lr in zip(vals, progs, lrs, strict=True) if u >= 0.50]
    exp3 = sum(w * v for v, w in pairs) / sum(w for _, w in pairs)
    assert torch.allclose(ema3.get_shadow("weight"), torch.full((2, 4), exp3), atol=1e-4)
    assert ema3.report_memory_bytes()["host_window_bytes"] == 0
    ema3.close()
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
def _make_qstate(p: torch.Tensor, *, with_kahan: bool = False) -> dict[str, Any]:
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
def test_wave2_exports_and_edm2_cubic_accuracy() -> None:
    assert set(zipsr_adamw.__all__) == {"__version__", *zipsr_adamw._PUBLIC_EXPORTS}
    for sym in (
        "HostEDM2MultiEMA",
        "attach_target_encoder_ema_epilogue",
        "TargetEMAEpilogueHandle",
        "edm2_exp_to_std",
        "edm2_std_to_exp",
    ):
        assert sym in zipsr_adamw._COMPAT_EXPORTS
        assert hasattr(zipsr_adamw, sym)
    for s_rel in (0.01, 0.05, 0.10, 0.20, 12.0**-0.5):
        gamma = edm2_std_to_exp(s_rel)
        s_rt = edm2_exp_to_std(gamma)
        assert abs(s_rt - s_rel) < 1e-13, f"s_rel={s_rel} gamma={gamma} roundtrip={s_rt}"
    assert abs(edm2_std_to_exp(0.10) - 6.94) < 0.02
    assert abs(edm2_std_to_exp(0.05) - 16.97) < 0.02
    with pytest.raises(ValueError, match="sigma_rel"):
        edm2_std_to_exp(0.0)
    with pytest.raises(ValueError, match="sigma_rel"):
        edm2_std_to_exp(EDM2_MAX_SIGMA_REL + 0.01)
    with pytest.raises(ValueError, match="gamma"):
        edm2_exp_to_std(-0.1)
def test_edm2_power_diffusers_power_and_update_after_step() -> None:
    m = nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    # Inconsistent sigma_rel + gamma fails closed.
    with pytest.raises(ValueError, match="Inconsistent EDM2"):
        HostPolyakEMA(m, mode="edm2_power", sigma_rel=0.05, gamma=6.94, async_cpu_thread=False)
    # update_every > 1 matches discrete formula (1 - t_delta / t_next) ** (gamma + 1).
    gamma = edm2_std_to_exp(0.10)
    ema = HostPolyakEMA(
        m,
        mode="edm2_power",
        sigma_rel=0.10,
        update_every=4,
        update_after_step=2,
        async_cpu_thread=False,
    )
    expected = 1.0
    for step in range(1, 21):
        with torch.no_grad():
            m.weight.fill_(float(step) * 0.5 + 1.0)
        ran = ema.update(step=step)
        assert ran == (step % 4 == 0)
        if ran:
            if step <= 2:
                d = 0.0
            else:
                t_next = float(max(1, step - 2))
                t_delta = float(min(4, max(1, step - 2)))
                d = (1.0 - t_delta / t_next) ** (gamma + 1.0)
            expected = d * expected + (1.0 - d) * (float(step) * 0.5 + 1.0)
            got = float(ema.get_shadow("weight")[0, 0].item())
            assert abs(got - expected) < 1e-5, f"step={step} got={got} expected={expected}"
    ema.close()
    # diffusers_power + update_after_step + min_decay clamping.
    with torch.no_grad():
        m.weight.fill_(0.0)
    ema_d = HostPolyakEMA(
        m,
        mode="ema",
        decay=0.9,
        decay_schedule="diffusers_power",
        inv_gamma=1.0,
        power=0.75,
        min_decay=0.1,
        update_after_step=3,
        update_every=1,
        async_cpu_thread=False,
    )
    assert ema_d._effective_ema_decay(1, step_count=2) == 0.0
    assert ema_d._effective_ema_decay(4, step_count=4) == pytest.approx(0.1)  # s=0 -> 0 clamped to min_decay
    d_s10 = ema_d._effective_ema_decay(10, step_count=10)
    ref_s10 = max(0.1, min(0.9, 1.0 - (1.0 + 6.0 / 1.0) ** (-0.75)))
    assert abs(d_s10 - ref_s10) < 1e-12
    ema_d.close()
    # fixed schedule ignores warmup_steps.
    ema_f = HostPolyakEMA(
        m,
        mode="ema",
        decay=0.85,
        decay_schedule="fixed",
        warmup_steps=100,
        update_every=1,
        async_cpu_thread=False,
    )
    assert ema_f._effective_ema_decay(1, step_count=1) == pytest.approx(0.85)
    ema_f.close()
def test_host_edm2_multi_ema_and_legacy_golden_compat(tmp_path: Path) -> None:
    m = nn.Sequential(nn.Linear(16, 16, bias=False))
    with torch.no_grad():
        m[0].weight.fill_(1.0)
    multi = HostEDM2MultiEMA(m, stds=(0.05, 0.10), update_every=2, async_cpu_thread=False)
    mem = multi.report_memory_bytes()
    assert mem["gpu_persistent_bytes"] == 0
    assert mem["gpu_scratch_bytes"] == 0
    assert mem["num_profiles"] == 2
    for step in range(1, 11):
        with torch.no_grad():
            m[0].weight.fill_(1.0 + 0.25 * step)
        multi.update(step=step)
    s05 = float(multi.get_ema(0.05).get_shadow("0.weight")[0, 0].item())
    s10 = float(multi.get_ema(0.10).get_shadow("0.weight")[0, 0].item())
    # Smaller sigma_rel -> larger gamma -> smaller decay -> tracks newer values faster.
    assert s05 > s10
    # Pure JSON-safe primitive state_dict round-trip under weights_only=True.
    sd = multi.state_dict()
    sd_path = tmp_path / "multi_ema.pt"
    torch.save(sd, sd_path)
    loaded_sd = torch.load(sd_path, map_location="cpu", weights_only=True)
    multi2 = HostEDM2MultiEMA(m, stds=(0.05, 0.10), update_every=2, async_cpu_thread=False)
    multi2.load_state_dict(loaded_sd)
    assert abs(float(multi2.get_ema(0.05).get_shadow("0.weight")[0, 0].item()) - s05) == 0.0
    assert abs(float(multi2.get_ema(0.10).get_shadow("0.weight")[0, 0].item()) - s10) == 0.0
    # Hot-unfreeze registration works cleanly.
    extra = nn.Linear(8, 8, bias=False)
    added = multi2.register_module(extra, prefix="extra")
    assert added == ["extra.weight"]
    with multi2.swap_for_eval(0.10):
        assert float(m[0].weight[0, 0].item()) == pytest.approx(s10, abs=1e-6)
    multi2.close()
    multi.close()
    # Legacy v0.2.2 EMA dict missing new EDM2 keys loads with 0.0 diff.
    raw_golden = json.loads((FIXTURES_DIR / "golden_v021_full.json").read_text(encoding="utf-8"))
    ema_meta = raw_golden["ema"]
    assert "sigma_rel" not in ema_meta and "decay_schedule" not in ema_meta
    tiny = nn.Linear(4, 4, bias=False)
    ema_leg = HostPolyakEMA(tiny, mode="ema", decay=0.5, update_every=1, async_cpu_thread=False)
    legacy_sd = {
        "mode": "ema",
        "decay": 0.5,
        "update_every": 1,
        "warmup_steps": 0,
        "window_size": 16,
        "num_updates": 3,
        "call_count": 3,
        "last_step": 3,
        "restore_row_rms": False,
        "shadows": {"weight": torch.full((4, 4), 2.5, dtype=torch.float32)},
        "window_bufs": {},
    }
    ema_leg.load_state_dict(legacy_sd)
    assert ema_leg.decay_schedule == "linear_warmup"
    assert ema_leg.sigma_rel is None
    assert ema_leg.gamma is None
    assert ema_leg.update_after_step == 0
    assert float((ema_leg.get_shadow("weight") - 2.5).abs().max().item()) == 0.0
    ema_leg.close()
@pytest.mark.parametrize("target_mode", ["bf16_sr", "bf16_kahan_sr"])
@pytest.mark.parametrize("m_nf4_sr", [False, True])
def test_target_ema_eager_parity_and_guards(target_mode: str, m_nf4_sr: bool) -> None:
    torch.manual_seed(123)
    p = torch.randn(16, 32, dtype=torch.bfloat16)
    g = torch.randn(16, 32, dtype=torch.bfloat16)
    tgt = torch.randn(16, 32, dtype=torch.bfloat16)
    st = _make_qstate(p, with_kahan=True)
    p_ref, t_ref, st_ref = p.clone(), tgt.clone(), copy.deepcopy(st)
    tk_ref = step_target_ema_eager(
        p_ref,
        g,
        t_ref,
        st_ref,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=2,
        m_nf4_sr=m_nf4_sr,
        base_seed=42,
    )
    backend, tk_out = launch_zipsr_target_ema_step(
        p,
        g,
        tgt,
        st,
        tau=0.996,
        target_mode=target_mode,
        lr=1e-3,
        weight_mode=2,
        m_nf4_sr=m_nf4_sr,
        base_seed=42,
        use_triton=False,
    )
    assert backend == "cpu_ref_target_ema"
    assert torch.equal(p, p_ref)
    assert torch.equal(tgt, t_ref)
    if target_mode == "bf16_kahan_sr":
        assert tk_out is not None and tk_ref is not None
        assert torch.equal(tk_out, tk_ref)
    else:
        assert tk_out is None
    # Invalid tau (NaN / Inf / < 0 / > 1): Student updates, Target untouched.
    for bad_tau in (float("nan"), float("inf"), -0.1, 1.1):
        p_b, t_b, st_b = p.clone(), tgt.clone(), copy.deepcopy(st)
        tk_b = tk_out.clone() if tk_out is not None else None
        p_before = p_b.clone()
        t_before = t_b.clone()
        step_target_ema_eager(
            p_b,
            g,
            t_b,
            st_b,
            tau=bad_tau,
            target_mode=target_mode,
            tgt_kahan=tk_b,
            lr=1e-3,
            weight_mode=2,
            m_nf4_sr=m_nf4_sr,
            base_seed=42,
        )
        assert not torch.equal(p_b, p_before)
        assert torch.equal(t_b, t_before)
        if tk_b is not None and tk_out is not None:
            assert torch.equal(tk_b, tk_out)
    # Skipped / non-finite lr_scale=0.0, NaN, Inf, -1.0 and bad lr: BOTH Student, state, Target untouched.
    for bad_ls in (0.0, float("nan"), float("inf"), -1.0):
        p_s, t_s, st_s = p.clone(), tgt.clone(), copy.deepcopy(st)
        tk_s = tk_out.clone() if tk_out is not None else None
        ls_t = torch.tensor(bad_ls, dtype=torch.float32)
        step_target_ema_eager(
            p_s,
            g,
            t_s,
            st_s,
            tau=0.996,
            target_mode=target_mode,
            tgt_kahan=tk_s,
            lr=1e-3,
            weight_mode=2,
            m_nf4_sr=m_nf4_sr,
            lr_scale=ls_t,
            base_seed=42,
        )
        assert torch.equal(p_s, p)
        assert torch.equal(t_s, tgt)
        assert st_s["step"] == st["step"]
        if tk_s is not None and tk_out is not None:
            assert torch.equal(tk_s, tk_out)
    for bad_lr in (float("nan"), float("inf"), -1e-3):
        p_s, t_s, st_s = p.clone(), tgt.clone(), copy.deepcopy(st)
        step_target_ema_eager(
            p_s,
            g,
            t_s,
            st_s,
            tau=0.996,
            target_mode=target_mode,
            lr=bad_lr,
            weight_mode=2,
            m_nf4_sr=m_nf4_sr,
            base_seed=42,
        )
        assert torch.equal(p_s, p)
        assert torch.equal(t_s, tgt)
        assert st_s["step"] == st["step"]
def test_target_ema_tau_09999_zero_stall_vs_bf16_rtn() -> None:
    tau = 0.9999
    n_steps = 200
    n_el = 8192
    w_stu = torch.full((n_el,), 1.2, dtype=torch.bfloat16)
    g_zero = torch.zeros((n_el,), dtype=torch.bfloat16)
    exact_expected = (tau**n_steps) * 1.0 + (1.0 - (tau**n_steps)) * float(w_stu[0].float().item())
    # Naive BF16-RTN freezes 100% at tau=0.9999.
    t_rtn = torch.full((n_el,), 1.0, dtype=torch.bfloat16)
    for _ in range(n_steps):
        t_rtn = (tau * t_rtn.float() + (1.0 - tau) * w_stu.float()).to(torch.bfloat16)
    assert float((t_rtn.float() - 1.0).abs().max().item()) == 0.0
    # Target BF16-SR and BF16-Kahan-SR both track unbiased mean with zero stall.
    t_sr = torch.full((n_el,), 1.0, dtype=torch.bfloat16)
    st_sr = _make_qstate(w_stu.clone(), with_kahan=False)
    t_kh = torch.full((n_el,), 1.0, dtype=torch.bfloat16)
    st_kh = _make_qstate(w_stu.clone(), with_kahan=True)
    tk_kh: torch.Tensor | None = torch.zeros((n_el,), dtype=torch.int8)
    p_sr = w_stu.clone()
    p_kh = w_stu.clone()
    for _ in range(n_steps):
        step_target_ema_eager(
            p_sr,
            g_zero,
            t_sr,
            st_sr,
            tau=tau,
            target_mode="bf16_sr",
            lr=0.0,
            weight_decay=0.0,
            weight_mode=1,
            base_seed=777,
        )
        tk_kh = step_target_ema_eager(
            p_kh,
            g_zero,
            t_kh,
            st_kh,
            tau=tau,
            target_mode="bf16_kahan_sr",
            tgt_kahan=tk_kh,
            lr=0.0,
            weight_decay=0.0,
            weight_mode=2,
            base_seed=777,
        )
    assert tk_kh is not None
    sr_mean = float(t_sr.float().mean().item())
    kh_eff = t_kh.float() + (tk_kh.float() / 127.0) * (2.0**-8)
    kh_mean = float(kh_eff.mean().item())
    assert abs(sr_mean - exact_expected) < 0.0015, f"sr_mean={sr_mean} expected={exact_expected}"
    assert abs(kh_mean - exact_expected) < 0.0001, f"kh_mean={kh_mean} expected={exact_expected}"
    assert sr_mean > 1.002 and kh_mean > 1.002
    sr_rms = math.sqrt(float(((t_sr.float() - exact_expected) ** 2).mean().item()))
    kh_rms = math.sqrt(float(((kh_eff - exact_expected) ** 2).mean().item()))
    assert kh_rms < sr_rms * 0.05
def test_attach_target_encoder_ema_integration_and_guards() -> None:
    class _Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
            self.norm = nn.LayerNorm(64).to(torch.float32)
            self.register_buffer("step_buf", torch.zeros(1, dtype=torch.int64))
    class _Wrapped(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner
    stu_inner = _Encoder()
    tgt_inner = copy.deepcopy(stu_inner)
    for p in tgt_inner.parameters():
        p.requires_grad_(False)
    predictor = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    # Validation guards before mutation.
    opt_bad = ZipSRAdamW(stu_inner.parameters(), lr=1e-3, min_numel=128)
    tgt_trainable = copy.deepcopy(stu_inner)
    with pytest.raises(ValueError, match="requires_grad=False"):
        attach_target_encoder_ema_epilogue(stu_inner, tgt_trainable, opt_bad)
    assert not opt_bad._target_ema_targets
    with pytest.raises(ValueError, match="data_ptr"):
        tgt_alias = copy.deepcopy(stu_inner)
        for p in tgt_alias.parameters():
            p.requires_grad_(False)
        tgt_alias.proj.weight = nn.Parameter(stu_inner.proj.weight, requires_grad=False)
        attach_target_encoder_ema_epilogue(stu_inner, tgt_alias, opt_bad)
    assert not opt_bad._target_ema_targets
    tgt_extra = copy.deepcopy(stu_inner)
    for p in tgt_extra.parameters():
        p.requires_grad_(False)
    tgt_extra.extra = nn.Parameter(torch.zeros(4), requires_grad=False)
    with pytest.raises(ValueError, match="strict_pairs=True"):
        attach_target_encoder_ema_epilogue(stu_inner, tgt_extra, opt_bad, strict_pairs=True)
    assert not opt_bad._target_ema_targets
    # Wrapper prefix stripping + unmatched predictor + 1D FP32 norm at tau=0.9999.
    with torch.no_grad():
        stu_inner.proj.weight.fill_(1.0)
        tgt_inner.proj.weight.fill_(0.0)
        stu_inner.norm.weight.fill_(1.0)
        tgt_inner.norm.weight.fill_(0.0)
        stu_inner.step_buf.fill_(7)
    opt = ZipSRAdamW(
        list(stu_inner.parameters()) + list(predictor.parameters()),
        lr=0.0,
        weight_decay=0.0,
        min_numel=128,
        mode="bf16_sr_noeco",
    )
    stu_wrap = _Wrapped(stu_inner)
    handle = attach_target_encoder_ema_epilogue(stu_wrap, tgt_inner, opt, tau=0.9999, target_mode="bf16_sr")
    assert isinstance(handle, TargetEMAEpilogueHandle)
    assert set(handle.paired_names) == {"proj.weight", "norm.weight", "norm.bias"}
    assert id(predictor.weight) not in opt._target_ema_targets
    tau_ptr_before = handle.tau_tensor.data_ptr()
    handle.set_tau(0.9999)
    assert handle.tau_tensor.data_ptr() == tau_ptr_before
    assert handle.get_tau() == pytest.approx(0.9999)
    for _ in range(5):
        stu_inner.proj.weight.grad = torch.zeros_like(stu_inner.proj.weight)
        stu_inner.norm.weight.grad = torch.zeros_like(stu_inner.norm.weight)
        stu_inner.norm.bias.grad = torch.zeros_like(stu_inner.norm.bias)
        predictor.weight.grad = torch.randn_like(predictor.weight)
        opt.step()
    # Step 1 initializes optimizer state and returns early when lr=0.0; steps 2..5 run 4 EMA updates.
    expected_norm = 1.0 - (0.9999**4)
    assert float(tgt_inner.norm.weight[0].item()) == pytest.approx(expected_norm, abs=1e-6)
    assert handle.sync_frozen_buffers() == 1
    assert int(tgt_inner.step_buf.item()) == 7
    handle.detach()
    handle.detach()  # idempotent
    assert not opt._target_ema_targets
def test_quantize_nf4_block128_chunked_parity_and_bounded_rss() -> None:
    import gc
    from zipsr_adamw.anchor import HostAnchorW0
    from zipsr_adamw.quant import _quantize_nf4_blocks_f32, quantize_nf4_block128
    def _rss_mib() -> float:
        for line in open("/proc/self/status", encoding="utf-8"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
        return 0.0
    gen = torch.Generator().manual_seed(77)
    n_blk_t = 8192 + 5
    numel = n_blk_t * 128 + 37  # crosses chunk boundary with non-multiple tail
    x = torch.randn(numel, generator=gen, dtype=torch.bfloat16)
    u = torch.rand(numel, generator=gen, dtype=torch.float32)
    pk_c, sc_c = quantize_nf4_block128(x, block_size=128)
    pk_r, sc_r = _quantize_nf4_blocks_f32(x.float(), None, n_blk_t + 1, 128)
    assert torch.equal(pk_c, pk_r) and torch.equal(sc_c, sc_r)
    pk_cs, sc_cs = quantize_nf4_block128(x, u_rand=u, block_size=128)
    pk_rs, sc_rs = _quantize_nf4_blocks_f32(x.float(), u, n_blk_t + 1, 128)
    assert torch.equal(pk_cs, pk_rs) and torch.equal(sc_cs, sc_rs)
    del x, u, pk_c, sc_c, pk_r, sc_r, pk_cs, sc_cs, pk_rs, sc_rs
    gc.collect()
    emb = nn.Embedding(16384, 1024, dtype=torch.float32)
    rss0 = _rss_mib()
    anc = HostAnchorW0(emb, storage_dtype="nf4_block128", anchor_2d_only=True)
    rss_delta = _rss_mib() - rss0
    assert anc.gpu_persistent_bytes() == 0 and anc.host_bytes() < emb.weight.numel()
    assert rss_delta < 256.0, f"HostAnchorW0 nf4_block128 RSS delta={rss_delta:.1f} MiB >= 256 MiB"
    anc.close()
