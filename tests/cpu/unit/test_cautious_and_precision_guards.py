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
"""Unit tests for SF-U2 smoothing, cautious_max_scale clamping, and precision guards."""

from __future__ import annotations

from tests.conftest import REPO_ROOT, SRC_ROOT

import math
import time
import pytest
import torch
import torch.nn as nn
from zipsr_adamw.integrations.muon_ortho import POLAR_EXPRESS_COEFFS
from zipsr_adamw.monitor import MONITOR_METRIC_KEYS
from zipsr_adamw.runtime.ema import HostPolyakEMA, solve_dual_regime_kkt, solve_dual_regime_weights
from zipsr_adamw.runtime.ema.schedules import swa_effective_weight
import ast
import json
from typing import Any
from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.config import PrecisionConfig, validate_config_matrix
from zipsr_adamw.core.schema import build_state_meta, validate_state_meta
from zipsr_adamw.core.step_cpu import apply_cautious_block128, step_fp32_state_param, step_quant_cpu_or_eager
from zipsr_adamw.core.step_moe_cpu import init_moe3d_expert_state, step_moe3d_cpu_ref
from zipsr_adamw.kernels.backend import normalize_cautious_max_scale
from zipsr_adamw.runtime.epilogue_plugins import step_target_ema_eager
from zipsr_adamw.kernels.epilogue_fp8 import step_fp8_epilogue_cpu_ref
from zipsr_adamw.quant import GUARDED_ABSMAX_EPS, WEIGHT_MODE_BF16_SR_NOECO, WEIGHT_MODE_FP32_MASTER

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
    assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(w_only, w_dr, strict=True))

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

    repo_root = REPO_ROOT
    src_dev = (repo_root / "src" / "zipsr_adamw" / "kernels" / "triton_adamw" / "block_step.py").read_text(encoding="utf-8")
    wm1_block = src_dev.split("elif WEIGHT_MODE == 1:", 1)[1].split("elif WEIGHT_MODE == 2:", 1)[0]
    assert "_fp32_to_bf16_sr_u16_triton" in wm1_block
    assert "USE_SMOOTH_CAUTIOUS" not in src_dev
    assert "cautious_tau" not in src_dev
    assert "deadzone" not in src_dev.lower() and "sigma_delta" not in src_dev.lower()
    src_opt = (repo_root / "src" / "zipsr_adamw" / "optim.py").read_text(encoding="utf-8")
    assert "deadzone" not in src_opt.lower() and "sigma_delta" not in src_opt.lower()
    assert not (repo_root / "src" / "zipsr_adamw" / "core" / "smooth_cautious.py").exists()

def _make_sparse_block_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a 128-element block with exactly s_m=1 sign-agreeing element."""
    upd = torch.ones(128, dtype=torch.float32)
    m_new = torch.full((128,), -1.0, dtype=torch.float32)
    g = torch.ones(128, dtype=torch.float32)
    m_new[0] = 1.0
    return upd, m_new, g

def _init_quant_state(numel: int = 128) -> dict[str, Any]:
    n_blk = numel // 128
    return {
        "step": 0,
        "m_q": torch.full((numel // 2,), 0x77, dtype=torch.uint8),
        "m_scale": torch.full((n_blk,), GUARDED_ABSMAX_EPS, dtype=torch.float32),
        "v_q": torch.zeros(numel // 2, dtype=torch.uint8),
        "v_scale": torch.full((n_blk,), GUARDED_ABSMAX_EPS, dtype=torch.float32),
    }

def _seed_sparse_grad_two_steps(
    shape: tuple[int, ...], *, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step-1 gradient sets negative m; step-2 gradient flips only index 0 to agree."""
    g1 = torch.full(shape, -1.0, dtype=dtype)
    g1.reshape(-1)[0] = 1.0
    g2 = torch.full(shape, 0.05, dtype=dtype)
    g2.reshape(-1)[0] = 1.0
    return g1, g2

def test_cautious_max_scale_default_none_golden_and_schema() -> None:
    p = nn.Parameter(torch.zeros(16, 16, dtype=torch.bfloat16))
    opt_default = ZipSRAdamW([p], quiet_startup_summary=True)
    assert opt_default.cautious_max_scale is None
    assert PrecisionConfig().cautious_max_scale is None
    meta_default = opt_default._build_meta()
    assert "cautious_max_scale" not in meta_default

    meta_cap4 = build_state_meta(
        mode="bf16_sr_noeco",
        block_size=128,
        philox_rounds=7,
        use_l1_lut=True,
        use_cautious=True,
        cautious_2d_only=True,
        m_nf4_sr=False,
        emb_state_fp32=False,
        cautious_max_scale=4.0,
    )
    assert meta_cap4["cautious_max_scale"] == 4.0

    # Fail closed on cautious_max_scale mismatch; succeed when matching.
    validate_state_meta(dict(meta_cap4), dict(meta_cap4))
    with pytest.raises(ValueError, match="cautious_max_scale"):
        validate_state_meta(meta_cap4, meta_default)
    with pytest.raises(ValueError, match="cautious_max_scale"):
        validate_state_meta(meta_default, meta_cap4)
    meta_cap8 = dict(meta_cap4)
    meta_cap8["cautious_max_scale"] = 8.0
    with pytest.raises(ValueError, match="cautious_max_scale"):
        validate_state_meta(meta_cap4, meta_cap8)

    # All 4 frozen golden checkpoints validate cleanly against default cautious_max_scale=None.
    def _decode_meta(obj: Any) -> Any:
        if isinstance(obj, dict):
            if obj.get("__zipsr_dict__"):
                return {_decode_meta(k): _decode_meta(v) for k, v in obj["items"]}
            if obj.get("__zipsr_tuple__"):
                return tuple(_decode_meta(x) for x in obj["items"])
            return {k: _decode_meta(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_decode_meta(x) for x in obj]
        return obj

    manifest = json.loads(((REPO_ROOT / "tests" / "fixtures") / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["fixtures"]) == 4
    for entry in manifest["fixtures"]:
        raw = json.loads(((REPO_ROOT / "tests" / "fixtures") / entry["filename"]).read_text(encoding="utf-8"))
        saved_opt = _decode_meta(raw["optimizer"])
        saved_meta = saved_opt["zipsr_meta"]
        assert "cautious_max_scale" not in saved_meta
        expected = build_state_meta(
            mode=saved_meta["mode"],
            block_size=saved_meta["block_size"],
            philox_rounds=saved_meta["philox_rounds"],
            use_l1_lut=saved_meta["use_l1_lut"],
            use_cautious=saved_meta["use_cautious"],
            cautious_2d_only=saved_meta["cautious_2d_only"],
            m_nf4_sr=saved_meta["m_nf4_sr"],
            emb_state_fp32=saved_meta["emb_state_fp32"],
            expert_chunked_3d=bool(saved_meta.get("expert_chunked_3d", False)),
            emb_state_mode=str(saved_meta.get("emb_state_mode", "4bit")),
            m_codebook=str(saved_meta.get("m_codebook", "nf4")),
            cautious_max_scale=None,
        )
        validate_state_meta(saved_meta, expected)
        expected_cap4 = dict(expected)
        expected_cap4["cautious_max_scale"] = 4.0
        with pytest.raises(ValueError, match="cautious_max_scale"):
            validate_state_meta(saved_meta, expected_cap4)

def test_cautious_max_scale_exact_clamping_all_cpu_paths() -> None:
    upd, m_new, g = _make_sparse_block_inputs()
    out_none = apply_cautious_block128(upd, m_new, g, cautious_max_scale=None)
    out_4 = apply_cautious_block128(upd, m_new, g, cautious_max_scale=4.0)
    out_8 = apply_cautious_block128(upd, m_new, g, cautious_max_scale=8.0)
    assert out_none[0].item() == pytest.approx(128.0)
    assert out_4[0].item() == pytest.approx(4.0)
    assert out_8[0].item() == pytest.approx(8.0)
    assert torch.all(out_4[1:] == 0.0) and torch.all(out_8[1:] == 0.0)

    g1, g2 = _seed_sparse_grad_two_steps((1, 128), dtype=torch.float32)

    # 1) step_fp32_state_param exact clamping
    deltas_fp32: dict[float | None, float] = {}
    for cap in (None, 4.0, 8.0):
        p_t = torch.zeros(1, 128, dtype=torch.float32)
        st_t = {
            "step": 0, "exp_avg": torch.zeros_like(p_t), "exp_avg_sq": torch.zeros_like(p_t),
        }
        for g_step in (g1, g2):
            step_fp32_state_param(
                p_t,
                g_step,
                st_t,
                lr=1e-3,
                b1=0.9,
                b2=0.999,
                eps=1e-8,
                wd=0.0,
                capturable=False,
                use_cautious=True,
                eff_mode=WEIGHT_MODE_FP32_MASTER,
                block_size=128,
                philox_rounds=7,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
                cautious_max_scale=cap,
            )
        deltas_fp32[cap] = float(p_t[0, 0].item())
    # Step 1 has all 128 active (scale=1.0); step 2 has 1 active (scale=128 vs 4 vs 8).
    step1_delta = -1e-3
    d2_none = deltas_fp32[None] - step1_delta
    d2_4 = deltas_fp32[4.0] - step1_delta
    d2_8 = deltas_fp32[8.0] - step1_delta
    assert (d2_none / d2_4) == pytest.approx(32.0, rel=1e-4)
    assert (d2_none / d2_8) == pytest.approx(16.0, rel=1e-4)

    # 2) step_quant_cpu_or_eager exact clamping (FP32 master mode for exact ratio check)
    deltas_q: dict[float | None, float] = {}
    for cap in (None, 4.0, 8.0):
        p_q = torch.zeros(1, 128, dtype=torch.float32)
        st_q = _init_quant_state(128)
        for g_step in (g1, g2):
            step_quant_cpu_or_eager(
                p_q,
                g_step,
                st_q,
                lr=1e-3,
                b1=0.9,
                b2=0.999,
                eps=1e-8,
                wd=0.0,
                base_seed=17,
                capturable=False,
                use_cautious=True,
                eff_mode=WEIGHT_MODE_FP32_MASTER,
                state_format="packed",
                block_size=128,
                philox_rounds=7,
                m_nf4_sr=False,
                eco_ef_gain=0.0,
                eco_ef_cap=0.15,
                cautious_max_scale=cap,
            )
        deltas_q[cap] = float(p_q[0, 0].item())
    assert ((deltas_q[None] - step1_delta) / (deltas_q[4.0] - step1_delta)) == pytest.approx(32.0, rel=1e-4)
    assert ((deltas_q[None] - step1_delta) / (deltas_q[8.0] - step1_delta)) == pytest.approx(16.0, rel=1e-4)

    # 3) step_moe3d_cpu_ref exact clamping on [2, 1, 128]
    g1_m, g2_m = _seed_sparse_grad_two_steps((2, 1, 128), dtype=torch.float32)
    deltas_m: dict[float | None, float] = {}
    for cap in (None, 4.0, 8.0):
        p_m = torch.zeros(2, 1, 128, dtype=torch.float32)
        st_m = init_moe3d_expert_state(p_m, weight_mode=WEIGHT_MODE_FP32_MASTER)
        for g_step in (g1_m, g2_m):
            step_moe3d_cpu_ref(
                p_m,
                g_step,
                st_m,
                lr=1e-3,
                beta1=0.9,
                beta2=0.999,
                eps=1e-8,
                weight_decay=0.0,
                base_seed=17,
                weight_mode=WEIGHT_MODE_FP32_MASTER,
                use_cautious=True,
                cautious_max_scale=cap,
            )
        deltas_m[cap] = float(p_m[0, 0, 0].item())
    assert ((deltas_m[None] - step1_delta) / (deltas_m[4.0] - step1_delta)) == pytest.approx(32.0, rel=1e-4)
    assert ((deltas_m[None] - step1_delta) / (deltas_m[8.0] - step1_delta)) == pytest.approx(16.0, rel=1e-4)

    # 4) ZipSRAdamW flat kwarg vs PrecisionConfig parity and conflict rejection
    p_flat = nn.Parameter(torch.zeros(1, 128, dtype=torch.float32))
    p_cfg = nn.Parameter(torch.zeros(1, 128, dtype=torch.float32))
    opt_flat = ZipSRAdamW(
        [p_flat],
        lr=1e-3,
        weight_decay=0.0,
        mode="fp32_master",
        min_numel=128,
        cautious_max_scale=4.0,
        quiet_startup_summary=True,
    )
    opt_cfg = ZipSRAdamW(
        [p_cfg],
        lr=1e-3,
        weight_decay=0.0,
        precision=PrecisionConfig(mode="fp32_master", min_numel=128, cautious_max_scale=4.0),
        quiet_startup_summary=True,
    )
    for g_step in (g1, g2):
        p_flat.grad = g_step.clone()
        p_cfg.grad = g_step.clone()
        opt_flat.step()
        opt_cfg.step()
    assert torch.equal(p_flat, p_cfg)
    assert float(p_flat[0, 0].item()) == pytest.approx(deltas_q[4.0], rel=1e-6)
    with pytest.raises(ValueError, match="Conflicting cautious_max_scale"):
        ZipSRAdamW(
            [nn.Parameter(torch.zeros(1, 128))],
            precision=PrecisionConfig(cautious_max_scale=4.0),
            cautious_max_scale=8.0,
            quiet_startup_summary=True,
        )

    # 5) Epilogue CPU refs (FP8 + Target EMA) forward cautious_max_scale cleanly
    p_e = torch.zeros(1, 128, dtype=torch.bfloat16)
    st_e = _init_quant_state(128)
    step_fp8_epilogue_cpu_ref(
        p_e,
        g1.to(torch.bfloat16),
        st_e,
        mode="mxfp8_ue8m0_rowwise",
        use_cautious=True,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        cautious_max_scale=4.0,
    )
    tgt_e = torch.zeros_like(p_e)
    step_target_ema_eager(
        p_e,
        g2.to(torch.bfloat16),
        tgt_e,
        st_e,
        tau=0.99,
        use_cautious=True,
        weight_mode=WEIGHT_MODE_BF16_SR_NOECO,
        cautious_max_scale=4.0,
    )

@pytest.mark.parametrize(
    "bad_val",
    [0.5, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_cautious_max_scale_rejects_invalid_values(bad_val: Any) -> None:
    with pytest.raises(ValueError, match="cautious_max_scale"):
        validate_config_matrix(cautious_max_scale=bad_val)
    with pytest.raises(ValueError, match="cautious_max_scale"):
        normalize_cautious_max_scale(bad_val)
    with pytest.raises(ValueError, match="cautious_max_scale"):
        ZipSRAdamW(
            [nn.Parameter(torch.zeros(16, 16, dtype=torch.bfloat16))],
            cautious_max_scale=bad_val,
            quiet_startup_summary=True,
        )
    assert normalize_cautious_max_scale(None) == 0.0
    assert normalize_cautious_max_scale(4.0) == 4.0
    assert normalize_cautious_max_scale(1) == 1.0
    assert math.isfinite(normalize_cautious_max_scale(8.0))

def test_cautious_max_scale_rlvr_colocated_use_cautious_false_noop() -> None:
    g1, g2 = _seed_sparse_grad_two_steps((16, 16), dtype=torch.bfloat16)
    p_a = nn.Parameter(torch.zeros(16, 16, dtype=torch.bfloat16))
    p_b = nn.Parameter(torch.zeros(16, 16, dtype=torch.bfloat16))
    opt_a = ZipSRAdamW(
        [p_a],
        profile="rlvr_colocated",
        min_numel=128,
        cautious_max_scale=None,
        quiet_startup_summary=True,
    )
    opt_b = ZipSRAdamW(
        [p_b],
        profile="rlvr_colocated",
        min_numel=128,
        cautious_max_scale=4.0,
        quiet_startup_summary=True,
    )
    assert opt_a.use_cautious is False and opt_b.use_cautious is False
    assert opt_b.cautious_max_scale == 4.0
    for g_step in (g1, g2):
        p_a.grad = g_step.clone()
        p_b.grad = g_step.clone()
        opt_a.step()
        opt_b.step()
    assert torch.equal(p_a, p_b)

def test_triton_core_and_shells_have_constexpr_cautious_max_scale() -> None:
    sd_src = (SRC_ROOT / "kernels" / "triton_adamw" / "block_step.py").read_text(encoding="utf-8")
    sh_src = (SRC_ROOT / "kernels" / "shells.py").read_text(encoding="utf-8")
    sd_tree = ast.parse(sd_src)
    sh_tree = ast.parse(sh_src)

    core_fns = {
        n.name: [a.arg for a in n.args.args + n.args.kwonlyargs]
        for n in ast.walk(sd_tree)
        if isinstance(n, ast.FunctionDef)
    }
    assert "CAUTIOUS_MAX_SCALE" in core_fns["_zipsr_adamw_block_step_device"]
    assert "tl.minimum(c_scale, CAUTIOUS_MAX_SCALE)" in sd_src

    shell_fns = {
        n.name: [a.arg for a in n.args.args + n.args.kwonlyargs]
        for n in ast.walk(sh_tree)
        if isinstance(n, ast.FunctionDef)
    }
    for name in (
        "zipsr_single_shell_kernel",
        "zipsr_multitensor_shell_kernel",
        "zipsr_moe3d_shell_kernel",
        "zipsr_mxfp8_dual_shell_kernel",
    ):
        assert "CAUTIOUS_MAX_SCALE" in shell_fns[name], name
    for impl_name in (
        "_step_single_impl",
        "_step_single_captured_impl",
        "_step_moe3d_captured_impl",
    ):
        assert "cautious_max_scale" in shell_fns[impl_name], impl_name
