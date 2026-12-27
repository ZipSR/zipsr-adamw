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
"""Pure CPU unit tests for SF-U2 (Slot-11/KKT/hysteresis), [FIX-U2-1], and SF-U5 guards."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.muon_ortho import POLAR_EXPRESS_COEFFS
from zipsr_adamw.monitor import MONITOR_METRIC_KEYS
from zipsr_adamw.runtime.ema import (
    HostPolyakEMA,
    solve_dual_regime_kkt,
    solve_dual_regime_weights,
)
from zipsr_adamw.runtime.ema.schedules import swa_effective_weight


def test_sf_u2_monitor_slot11_key_and_legacy_slots() -> None:
    assert MONITOR_METRIC_KEYS[11] == "zipsr/update_ulp_snr_rho"
    assert MONITOR_METRIC_KEYS[0] == "zipsr/sub_ulp_update_ratio"
    assert MONITOR_METRIC_KEYS[1] == "zipsr/cautious_active_rate"
    assert MONITOR_METRIC_KEYS[8] == "zipsr/step_weight_flip_ratio"
    assert MONITOR_METRIC_KEYS[12] == "zipsr/reserved_slot_12"


def test_sf_u2_kkt_100_step_cosine_oracle() -> None:
    etas = [0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * t / 100.0)) for t in range(100)]

    w_sgd, c_sgd = solve_dual_regime_kkt(etas, lambda_sr=0.0, kappa_d=1.0, bisection_iters=40)
    assert math.isclose(sum(w_sgd), 1.0, abs_tol=1e-12)
    assert math.isclose(c_sgd, 17.6059, abs_tol=0.005)
    supp_sgd = sum(1 for w in w_sgd if w > 0.0)
    neff_sgd = 1.0 / sum(w * w for w in w_sgd)
    assert supp_sgd == 37
    assert math.isclose(neff_sgd, 15.54, abs_tol=0.05)
    assert math.isclose(w_sgd[-1], 0.1015, abs_tol=0.001)

    t0 = time.perf_counter()
    for _ in range(20):
        w_dr, c_dr = solve_dual_regime_kkt(etas, lambda_sr=0.04, kappa_d=1.0, bisection_iters=40)
    avg_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0
    assert avg_ms < 2.0, f"KKT solver too slow: {avg_ms:.3f} ms"

    assert math.isclose(sum(w_dr), 1.0, abs_tol=1e-12)
    assert math.isclose(c_dr, 7.9646, abs_tol=0.005)
    supp_dr = sum(1 for w in w_dr if w > 0.0)
    neff_dr = 1.0 / sum(w * w for w in w_dr)
    assert supp_dr == 53
    assert all(w == 0.0 for w in w_dr[:47])
    assert math.isclose(neff_dr, 33.18, abs_tol=0.05)
    assert math.isclose(w_dr[-1], 0.0414, abs_tol=0.001)
    assert (neff_dr / neff_sgd) >= 2.10

    w_only = solve_dual_regime_weights(etas, rhos=[0.5] * 100, lambda_sr=0.04, kappa_d=1.0)
    assert all(
        math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(w_only, w_dr, strict=True)
    )

    with pytest.raises(ValueError):
        solve_dual_regime_weights([])
    with pytest.raises(ValueError):
        solve_dual_regime_weights([0.0])
    with pytest.raises(ValueError):
        solve_dual_regime_weights([1.0], rhos=[0.5, 0.5])
    with pytest.raises(ValueError):
        solve_dual_regime_weights([1.0], lambda_sr=-0.01)
    with pytest.raises(ValueError):
        solve_dual_regime_weights([1.0], kappa_d=0.0)
    with pytest.raises(ValueError):
        solve_dual_regime_weights([1.0], bisection_iters=10)


def test_sf_u2_hysteresis_auto_tail_switch_and_zero_vram() -> None:
    model = nn.Linear(16, 16, bias=False)
    ema = HostPolyakEMA(
        model,
        mode="swa",
        swa_weight_mode="dual_regime_sr",
        update_every=1,
        async_cpu_thread=False,
    ).enable_auto_tail_switch()
    try:
        assert ema.tail_state == "IDLE"
        assert ema.tail_active is False
        for s in range(1, 6):
            assert ema.update(step=s, lr=1e-3, lr_max=1e-3, rho_t=2.0, sub_ulp_ratio=0.1) is False
        assert ema.tail_state == "IDLE"
        assert ema.num_updates == 0

        step = 6
        while ema.tail_state == "IDLE" and step < 40:
            ema.update(step=step, lr=1e-4, lr_max=1e-3, rho_t=0.2, sub_ulp_ratio=0.7)
            step += 1
        assert ema.tail_state == "TAIL_ACTIVE"
        assert ema.num_updates >= 1

        ema2 = HostPolyakEMA(
            model,
            mode="swa",
            swa_weight_mode="dual_regime_sr",
            update_every=1,
            async_cpu_thread=False,
        ).enable_auto_tail_switch()
        try:
            assert ema2.update(step=1, lr=1e-4, lr_max=1e-3, rho_t=0.4, sub_ulp_ratio=0.6) is False
            assert ema2.update(step=2, lr=1e-4, lr_max=1e-3, rho_t=0.4, sub_ulp_ratio=0.6) is False
            assert ema2.update(step=3, lr=1e-4, lr_max=1e-3, rho_t=0.4, sub_ulp_ratio=0.6) is True
            assert ema2.tail_state == "TAIL_ACTIVE"
            assert ema2.observe_tail_telemetry(0.60, 0.30, step=4) == "TAIL_ACTIVE"
            st = "TAIL_ACTIVE"
            for s in range(5, 25):
                st = ema2.observe_tail_telemetry(1.5, 0.05, step=s)
                if st == "IDLE":
                    break
            assert st == "IDLE"
            assert ema2.num_updates == 0
            assert ema2.report_memory_bytes()["gpu_persistent_bytes"] == 0
            assert ema2.report_memory_bytes()["gpu_scratch_bytes"] == 0
            with pytest.raises(ValueError, match="dual_regime_sr"):
                ema2.on_attach(object())
        finally:
            ema2.close()
    finally:
        ema.close()

    w_low = swa_effective_weight("dual_regime_sr", 1, None, lr=1e-4, lr_max=1e-3, rho_t=0.2)
    w_hi = swa_effective_weight("dual_regime_sr", 1, None, lr=1e-3, lr_max=1e-3, rho_t=0.2)
    assert w_low > w_hi > 0.0


def test_fix_u2_1_ema_mode_resets_shadow_on_idle_to_tail_active() -> None:
    """[FIX-U2-1]: IDLE -> TAIL_ACTIVE must invoke on_reset() so step-0 theta_0 cannot leak."""
    layer = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        layer.weight.fill_(100.0)
    ema = HostPolyakEMA(
        layer,
        mode="ema",
        decay=0.9,
        update_every=1,
        update_after_step=0,
        async_cpu_thread=False,
    ).enable_auto_tail_switch()
    try:
        with torch.no_grad():
            layer.weight.fill_(1.0)
        assert ema.update(step=1, rho_t=0.4, sub_ulp_ratio=0.6) is False
        assert ema.update(step=2, rho_t=0.4, sub_ulp_ratio=0.6) is False
        assert ema.tail_state == "IDLE"
        assert ema.update(step=3, rho_t=0.4, sub_ulp_ratio=0.6) is True
        assert ema.tail_state == "TAIL_ACTIVE"
        assert ema.num_updates == 1
        val = float(ema.get_shadow("weight").mean().item())
        assert math.isclose(val, 1.0, abs_tol=1e-6), f"Expected 1.0000 after reset, got {val:.4f}"
    finally:
        ema.close()


def test_sf_u5_pseudo_smoothing_kill_switches_and_sf_u3_stripped() -> None:
    for bad in ("softmuon", "spectra"):
        assert bad not in {k.lower() for k in POLAR_EXPRESS_COEFFS}

    repo_root = Path(__file__).resolve().parents[2]
    src_dev = (repo_root / "src" / "zipsr_adamw" / "kernels" / "step_device.py").read_text(
        encoding="utf-8"
    )
    wm1_block = src_dev.split("elif WEIGHT_MODE == 1:", 1)[1].split("elif WEIGHT_MODE == 2:", 1)[0]
    assert "_fp32_to_bf16_sr_u16_triton" in wm1_block
    assert "USE_SMOOTH_CAUTIOUS" not in src_dev
    assert "cautious_tau" not in src_dev
    assert "deadzone" not in src_dev.lower() and "sigma_delta" not in src_dev.lower()
    src_opt = (repo_root / "src" / "zipsr_adamw" / "optim.py").read_text(encoding="utf-8")
    assert "deadzone" not in src_opt.lower() and "sigma_delta" not in src_opt.lower()
    assert not (repo_root / "src" / "zipsr_adamw" / "core" / "smooth_cautious.py").exists()
