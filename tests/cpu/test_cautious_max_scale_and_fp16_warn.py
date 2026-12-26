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
"""CPU regression tests for `cautious_max_scale` and single-instance FP16 Triton fallback warning."""

from __future__ import annotations

import ast
import json
import math
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.core.config import PrecisionConfig, validate_config_matrix
from zipsr_adamw.core.schema import build_state_meta, validate_state_meta
from zipsr_adamw.core.step_cpu import (
    apply_cautious_block128,
    step_fp32_state_param,
    step_quant_cpu_or_eager,
)
from zipsr_adamw.core.step_moe_cpu import init_moe3d_expert_state, step_moe3d_cpu_ref
from zipsr_adamw.kernels import dispatch as dispatch_mod
from zipsr_adamw.kernels import dispatch_epilogue as dispatch_ep_mod
from zipsr_adamw.kernels.backend import (
    normalize_cautious_max_scale,
    warn_triton_dtype_fallback_once,
)
from zipsr_adamw.kernels.epilogue_delta_ema import step_target_ema_eager
from zipsr_adamw.kernels.epilogue_fp8 import step_fp8_epilogue_cpu_ref
from zipsr_adamw.quant import (
    GUARDED_ABSMAX_EPS,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"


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

    manifest = json.loads((FIXTURES_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["fixtures"]) == 4
    for entry in manifest["fixtures"]:
        raw = json.loads((FIXTURES_DIR / entry["filename"]).read_text(encoding="utf-8"))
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
            "step": 0,
            "exp_avg": torch.zeros_like(p_t),
            "exp_avg_sq": torch.zeros_like(p_t),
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
    assert ((deltas_q[None] - step1_delta) / (deltas_q[4.0] - step1_delta)) == pytest.approx(
        32.0, rel=1e-4
    )
    assert ((deltas_q[None] - step1_delta) / (deltas_q[8.0] - step1_delta)) == pytest.approx(
        16.0, rel=1e-4
    )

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
    assert ((deltas_m[None] - step1_delta) / (deltas_m[4.0] - step1_delta)) == pytest.approx(
        32.0, rel=1e-4
    )
    assert ((deltas_m[None] - step1_delta) / (deltas_m[8.0] - step1_delta)) == pytest.approx(
        16.0, rel=1e-4
    )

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


def test_warn_triton_dtype_fallback_once_dense_and_moe3d(monkeypatch: pytest.MonkeyPatch) -> None:
    import zipsr_adamw.optim as optim_mod

    # Direct helper check: 1 warning per optimizer instance, independent across instances.
    class _DummyOpt:
        _warned_dtype_fallback = False

    t16 = torch.zeros(16, 16, dtype=torch.float16)
    o1, o2 = _DummyOpt(), _DummyOpt()
    with warnings.catch_warnings(record=True) as w_direct:
        warnings.simplefilter("always")
        warn_triton_dtype_fallback_once(o1, t16, t16)
        warn_triton_dtype_fallback_once(o1, t16, t16)
        warn_triton_dtype_fallback_once(o2, t16, t16)
    assert len(w_direct) == 2
    assert "torch.float16" in str(w_direct[0].message)
    assert "torch.bfloat16" in str(w_direct[0].message)
    assert "torch.float32" in str(w_direct[0].message)

    # Simulate GPU Triton eligibility on CPU tensors without requiring any GPU.
    monkeypatch.setattr(optim_mod, "TRITON_ZIPSR_AVAILABLE", True)
    monkeypatch.setattr(optim_mod, "is_triton_device", lambda _dev: True)
    monkeypatch.setattr(dispatch_mod, "TRITON_ZIPSR_AVAILABLE", True)
    monkeypatch.setattr(dispatch_mod, "is_triton_device", lambda _dev: True)
    monkeypatch.setattr(
        dispatch_ep_mod, "warn_triton_dtype_fallback_once", warn_triton_dtype_fallback_once
    )

    # Dense: 3 float16 tensors x 2 steps -> exactly 1 UserWarning for opt1, and 1 for opt2.
    params1 = [nn.Parameter(torch.ones(16, 16, dtype=torch.float16)) for _ in range(3)]
    opt1 = ZipSRAdamW(
        params1,
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as w_opt1:
        warnings.simplefilter("always")
        for _ in range(2):
            for p in params1:
                p.grad = torch.ones_like(p)
            opt1.step()
    fp16_msgs1 = [str(w.message) for w in w_opt1 if "torch.float16" in str(w.message)]
    assert len(fp16_msgs1) == 1
    assert "torch.bfloat16" in fp16_msgs1[0] and "torch.float32" in fp16_msgs1[0]

    params2 = [nn.Parameter(torch.ones(16, 16, dtype=torch.float16)) for _ in range(2)]
    opt2 = ZipSRAdamW(
        params2,
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as w_opt2:
        warnings.simplefilter("always")
        for p in params2:
            p.grad = torch.ones_like(p)
        opt2.step()
    fp16_msgs2 = [str(w.message) for w in w_opt2 if "torch.float16" in str(w.message)]
    assert len(fp16_msgs2) == 1

    # use_triton=False -> 0 dtype fallback warnings.
    p_notriton = nn.Parameter(torch.ones(16, 16, dtype=torch.float16))
    opt_nt = ZipSRAdamW(
        [p_notriton],
        lr=1e-2,
        min_numel=128,
        use_triton=False,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as w_nt:
        warnings.simplefilter("always")
        p_notriton.grad = torch.ones_like(p_notriton)
        opt_nt.step()
    assert not any("torch.float16" in str(w.message) for w in w_nt)

    # MoE3D: 2 float16 3D tensors x 2 steps -> exactly 1 warning per optimizer instance.
    moe_params1 = [nn.Parameter(torch.ones(2, 16, 16, dtype=torch.float16)) for _ in range(2)]
    opt_moe1 = ZipSRAdamW(
        moe_params1,
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        expert_chunked_3d=True,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as w_moe1:
        warnings.simplefilter("always")
        for _ in range(2):
            for p in moe_params1:
                p.grad = torch.ones_like(p)
            opt_moe1.step()
    moe_msgs1 = [str(w.message) for w in w_moe1 if "torch.float16" in str(w.message)]
    assert len(moe_msgs1) == 1
    assert not any("launch_zipsr_moe3d_step falling back" in str(w.message) for w in w_moe1)

    moe_params2 = [nn.Parameter(torch.ones(2, 16, 16, dtype=torch.float16))]
    opt_moe2 = ZipSRAdamW(
        moe_params2,
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        expert_chunked_3d=True,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as w_moe2:
        warnings.simplefilter("always")
        moe_params2[0].grad = torch.ones_like(moe_params2[0])
        opt_moe2.step()
    moe_msgs2 = [str(w.message) for w in w_moe2 if "torch.float16" in str(w.message)]
    assert len(moe_msgs2) == 1


def test_triton_core_and_shells_have_constexpr_cautious_max_scale() -> None:
    sd_src = (SRC_ROOT / "kernels" / "step_device.py").read_text(encoding="utf-8")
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


def test_triton_offline_compile_cautious_max_scale_zero_spills() -> None:
    from zipsr_adamw.kernels.backend import TRITON_ZIPSR_AVAILABLE, scan_kernel_spills
    from zipsr_adamw.kernels.shells import zipsr_single_shell_kernel

    if not TRITON_ZIPSR_AVAILABLE:
        pytest.skip("triton not installed")
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    targets: list[Any] = []
    if "amd" in tb.backends:
        targets.append(GPUTarget("hip", "gfx1101", 32))
    if "nvidia" in tb.backends:
        tgt = GPUTarget("cuda", 89, 32)
        if tb.backends["nvidia"].compiler.supports_target(tgt):
            targets.append(tgt)
    if not targets:
        pytest.skip("No offline Triton GPU backend available.")

    sig = {
        "p_ptr": "*bf16",
        "g_ptr": "*bf16",
        "m_q_ptr": "*u8",
        "m_scale_ptr": "*fp32",
        "v_q_ptr": "*u8",
        "v_scale_ptr": "*fp32",
        "kahan_ptr": "*i8",
        "packed_tbl_ptr": "*u32",
        "sqrt_pair_u64_ptr": "*u64",
        "n_elements": "i64",
        "lr": "fp32",
        "lr_ptr": "*fp32",
        "step_ptr": "*fp32",
        "lr_scale_ptr": "*fp32",
        "step_counter": "i64",
        "beta1": "fp32",
        "beta2": "fp32",
        "inv_bc1": "fp32",
        "bc1": "fp32",
        "inv_sqrt_bc2": "fp32",
        "eps": "fp32",
        "weight_decay": "fp32",
        "eco_ef_gain": "fp32",
        "eco_ef_cap": "fp32",
        "base_seed": "i64",
        "fp8_row_data_ptr": "*u8",
        "fp8_row_scale_ptr": "*u8",
        "amax_out_ptr": "*fp32",
        "n_cols": "i64",
        "tgt_ptr": "*bf16",
        "tgt_kahan_ptr": "*i8",
        "tau": "fp32",
        "tau_ptr": "*fp32",
        "monitor_row_ptr": "*fp32",
        "monitor_cnt_ptr": "*fp32",
        "delta_idx_ptr": "*i32",
        "delta_val_ptr": "*u16",
        "delta_cursor_ptr": "*i32",
        "delta_ovf_ptr": "*i32",
        "delta_max_entries": "i32",
    }
    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"
        for cap in (0.0, 4.0):
            src = ASTSource(
                fn=zipsr_single_shell_kernel,
                signature=sig,
                constexprs={
                    "BLOCKS_PER_PROGRAM": 1,
                    "IS_FIRST_STEP": False,
                    "WEIGHT_MODE": 2,
                    "USE_CAUTIOUS": True,
                    "M_STOCHASTIC": False,
                    "USE_L1_LUT": True,
                    "PHILOX_ROUNDS": 7,
                    "CAPTURED_TENSORS": True,
                    "HAS_LR_PTR": True,
                    "HAS_LR_SCALE": True,
                    "CAPTURED_STEP": False,
                    "LUT_CACHE_MOD": cache_mod,
                    "EPILOGUE": 0,
                    "FP8_SUBMODE": 0,
                    "SCALE_IS_INV": False,
                    "HAS_AMAX_OUT": False,
                    "TARGET_MODE": 0,
                    "M_CODEBOOK": 0,
                    "DELTA_MODE": 0,
                    "SWIZZLE_32_4_4": False,
                    "CAUTIOUS_MAX_SCALE": cap,
                },
            )
            comp = triton.compile(src, target=target, options={"num_warps": 2, "num_stages": 1})
            spills, issues = scan_kernel_spills(comp)
            assert spills == 0 and not issues, f"cap={cap}@{target}: spills={spills} {issues}"


def test_plugin_backend_fallback_and_triton_backend_step_single_cautious_max_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADAMW-P1-05: plugin backends fall back when cautious_max_scale is set; Triton backend forwards it."""
    import zipsr_adamw.kernels.dispatch_mt as dispatch_mt_mod
    import zipsr_adamw.kernels.plugin_api as plugin_api_mod
    import zipsr_adamw.kernels.triton_v3 as triton_v3_mod

    resolve_calls: list[int] = []

    class _FakeShared:
        def _resolve_plugin_for_call(self, *_a: Any, **_kw: Any) -> Any:
            resolve_calls.append(1)
            return None

    monkeypatch.setattr(dispatch_ep_mod, "_mt_shared", lambda: _FakeShared())
    monkeypatch.setattr(dispatch_mt_mod, "_mt_shared", lambda: _FakeShared())

    p = nn.Parameter(torch.zeros(16, 16, dtype=torch.bfloat16))
    g = torch.ones_like(p)
    opt = ZipSRAdamW(
        [p], lr=1e-3, min_numel=128, cautious_max_scale=4.0, quiet_startup_summary=True
    )
    opt._plugin_backend_active = True

    # Single-tensor plugin path MUST fall back immediately when use_cautious=True & cap is set.
    ok_single = dispatch_ep_mod.try_launch_plugin_single(
        opt,
        p,
        p,
        g,
        {},
        lr=1e-3,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=0,
        capturable=False,
        eff_mode=1,
        use_cautious=True,
        lr_scale=None,
    )
    assert ok_single is False and len(resolve_calls) == 0

    # Multi-tensor plugin path MUST likewise fall back without resolving external plugins.
    m_item = {"p_local": p, "g_local": g, "eff_mode": 1, "use_cautious": True}
    ok_mt = dispatch_mt_mod._try_dispatch_plugin_mt(
        opt, [m_item], is_cap=False, dev=p.device, stream_key=0
    )
    assert ok_mt is False and len(resolve_calls) == 0

    # When use_cautious=False, plugin resolution proceeds normally.
    dispatch_ep_mod.try_launch_plugin_single(
        opt,
        p,
        p,
        g,
        {},
        lr=1e-3,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        base_seed=0,
        capturable=False,
        eff_mode=1,
        use_cautious=False,
        lr_scale=None,
    )
    assert len(resolve_calls) == 1

    # TritonZipSRKernelBackend.step_single forwards cautious_max_scale on both normal & delta paths.
    seen_single: list[float | None] = []
    seen_delta: list[float | None] = []
    monkeypatch.setattr(
        triton_v3_mod,
        "launch_zipsr_single_step",
        lambda *_a, **kw: seen_single.append(kw.get("cautious_max_scale")),
    )
    monkeypatch.setattr(
        "zipsr_adamw.core.runtime_hooks.get_delta_epilogue_launcher",
        lambda: lambda *_a, **kw: seen_delta.append(kw.get("cautious_max_scale")),
    )
    bk = plugin_api_mod.TritonZipSRKernelBackend()
    z_u8 = torch.zeros(128, dtype=torch.uint8)
    z_f32 = torch.ones(2, dtype=torch.float32)
    s0 = torch.tensor(1.0, dtype=torch.float32)
    bk.step_single(
        param=p,
        grad=g,
        m_q=z_u8,
        v_q=z_u8,
        m_scale=z_f32,
        v_scale=z_f32,
        kahan_i8=None,
        lr_t=s0,
        inv_bc1_t=s0,
        inv_bc2_t=s0,
        wd=0.0,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        seed_u64=1,
        step_t=s0,
        param_id=0,
        weight_mode=1,
        epilogue=0,
        epilogue_buffers=None,
        stream=None,
        use_cautious=True,
        m_nf4_sr=False,
        cautious_max_scale=4.0,
    )
    bk.step_single(
        param=p,
        grad=g,
        m_q=z_u8,
        v_q=z_u8,
        m_scale=z_f32,
        v_scale=z_f32,
        kahan_i8=None,
        lr_t=s0,
        inv_bc1_t=s0,
        inv_bc2_t=s0,
        wd=0.0,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        seed_u64=1,
        step_t=s0,
        param_id=0,
        weight_mode=1,
        epilogue=plugin_api_mod.EPILOGUE_DIRTY_XOR_DELTA,
        epilogue_buffers=object(),
        stream=None,
        use_cautious=True,
        m_nf4_sr=False,
        cautious_max_scale=8.0,
    )
    assert seen_single == [4.0]
    assert seen_delta == [8.0]


def test_moe_pager_and_dual_paged_handle_forward_cautious_max_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADAMW-P1-06: ExpertPagedZipSR (CPU/GPU) and DualPagedMoEHandle pass cautious_max_scale."""
    import ast
    from pathlib import Path

    from zipsr_adamw.staging.moe_pager import ExpertPagedZipSR
    from zipsr_adamw.staging.moe_pager import expert_pager_step as eps_mod
    from zipsr_adamw.staging.moe_pager import moe_weight_ops as mwo_mod

    # Behavioral check on ExpertPagedZipSR CPU step.
    seen_caps: list[float | None] = []
    orig_moe = eps_mod.launch_zipsr_moe3d_step

    def _spy_moe(*args: Any, **kwargs: Any) -> Any:
        seen_caps.append(kwargs.get("cautious_max_scale"))
        return orig_moe(*args, **kwargs)

    monkeypatch.setattr(eps_mod, "launch_zipsr_moe3d_step", _spy_moe)

    class _TinyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.experts = nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16) * 0.05)

    model = _TinyMoE()
    base_opt = ZipSRAdamW(
        [{"params": [model.experts], "moe_3d": True}],
        lr=1e-2,
        min_numel=128,
        expert_chunked_3d=True,
        lazy_expert_step=True,
        cautious_max_scale=4.0,
        use_triton=False,
        quiet_startup_summary=True,
    )
    pager = ExpertPagedZipSR(base_opt, use_pin_memory=False)
    model.experts.grad = torch.ones_like(model.experts)
    pager.step()
    assert seen_caps == [4.0]

    # AST verification across all 3 launch_zipsr_moe3d_step call sites in staging/moe_pager.
    for mod in (eps_mod, mwo_mod):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "launch_zipsr_moe3d_step"
        ]
        assert calls, f"No launch_zipsr_moe3d_step call in {mod.__name__}"
        for call in calls:
            kw_names = {kw.arg for kw in call.keywords}
            assert "cautious_max_scale" in kw_names


def test_builder_preset_fast_full_ft_and_nullable_config_conflict() -> None:
    """ADAMW-P1-07 & ADAMW-P2-01: builder/preset/enable_fast_full_ft passthrough & None conflict."""
    from zipsr_adamw import build_zipsr_adamw, build_zipsr_preset, enable_fast_full_ft

    def _tiny_model() -> nn.Module:
        return nn.Sequential(nn.Linear(128, 128, bias=False))

    b_plain = build_zipsr_adamw(
        _tiny_model(), cautious_max_scale=4.0, log_grouping_summary=False, use_triton=False
    )
    assert b_plain.optimizer.cautious_max_scale == 4.0

    b_prof = build_zipsr_adamw(
        _tiny_model(),
        profile="llm_sft",
        cautious_max_scale=4.0,
        log_grouping_summary=False,
        use_triton=False,
    )
    assert b_prof.optimizer.cautious_max_scale == 4.0

    b_preset = build_zipsr_preset(
        _tiny_model(),
        "sft_low_forget",
        cautious_max_scale=8.0,
        log_grouping_summary=False,
        use_triton=False,
    )
    assert b_preset.optimizer.cautious_max_scale == 8.0

    b_ft = enable_fast_full_ft(
        _tiny_model(),
        preset="sft_low_forget",
        use_liger=False,
        cautious_max_scale=4.0,
        log_grouping_summary=False,
        use_triton=False,
    )
    assert b_ft.optimizer.cautious_max_scale == 4.0

    # ADAMW-P2-01: explicit cautious_max_scale=None MUST conflict with PrecisionConfig(4.0).
    p = nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="Conflicting cautious_max_scale"):
        ZipSRAdamW(
            [p],
            precision=PrecisionConfig(cautious_max_scale=4.0),
            cautious_max_scale=None,
            quiet_startup_summary=True,
        )
    with pytest.raises(ValueError, match="Conflicting cautious_max_scale"):
        build_zipsr_adamw(
            _tiny_model(),
            precision=PrecisionConfig(cautious_max_scale=4.0),
            cautious_max_scale=None,
            log_grouping_summary=False,
        )
    # Omitting cautious_max_scale inherits PrecisionConfig(4.0); matching None succeeds.
    opt_inherit = ZipSRAdamW(
        [p], precision=PrecisionConfig(cautious_max_scale=4.0), quiet_startup_summary=True
    )
    assert opt_inherit.cautious_max_scale == 4.0
    opt_both_none = ZipSRAdamW(
        [p],
        precision=PrecisionConfig(cautious_max_scale=None),
        cautious_max_scale=None,
        quiet_startup_summary=True,
    )
    assert opt_both_none.cautious_max_scale is None


def test_fp16_fallback_warning_single_instance_and_caller_stacklevel_all_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ADAMW-P2-02: single-instance float16 warning & user caller stacklevel across dense/MoE/FP8/EMA."""
    import types
    from pathlib import Path

    import zipsr_adamw.kernels.epilogue_delta_ema as ema_mod
    import zipsr_adamw.kernels.epilogue_fp8 as fp8_mod
    import zipsr_adamw.optim as optim_mod

    this_file = Path(__file__).name
    monkeypatch.setattr(optim_mod, "TRITON_ZIPSR_AVAILABLE", True)
    monkeypatch.setattr(optim_mod, "is_triton_device", lambda _dev: True)
    monkeypatch.setattr(dispatch_mod, "TRITON_ZIPSR_AVAILABLE", True)
    monkeypatch.setattr(dispatch_mod, "is_triton_device", lambda _dev: True)
    monkeypatch.setattr(ema_mod, "is_triton_device", lambda _dev: True)

    # 1. Dense path points directly at caller (this test file), not optim.py.
    p_d = nn.Parameter(torch.ones(16, 16, dtype=torch.float16))
    opt_d = ZipSRAdamW(
        [p_d],
        lr=1e-2,
        min_numel=128,
        use_triton=True,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as wd:
        warnings.simplefilter("always")
        p_d.grad = torch.ones_like(p_d)
        opt_d.step()
    fp16_d = [w for w in wd if "torch.float16" in str(w.message)]
    assert len(fp16_d) == 1 and Path(fp16_d[0].filename).name == this_file

    # 2. MoE 3D path points directly at caller (this test file), not optim.py.
    p_m = nn.Parameter(torch.ones(2, 16, 16, dtype=torch.float16))
    opt_m = ZipSRAdamW(
        [{"params": [p_m], "moe_3d": True}],
        lr=1e-2,
        min_numel=128,
        expert_chunked_3d=True,
        use_triton=True,
        warn_untagged_params=False,
        quiet_startup_summary=True,
    )
    with warnings.catch_warnings(record=True) as wm:
        warnings.simplefilter("always")
        p_m.grad = torch.ones_like(p_m)
        opt_m.step()
    fp16_m = [w for w in wm if "torch.float16" in str(w.message)]
    assert len(fp16_m) == 1 and Path(fp16_m[0].filename).name == this_file

    # 3. Target-EMA epilogue: two independent optimizer instances each warn once & point at caller.
    for _ in range(2):
        p_e = nn.Parameter(torch.ones(16, 16, dtype=torch.float16))
        t_e = nn.Parameter(torch.ones(16, 16, dtype=torch.float16))
        opt_e = ZipSRAdamW(
            [p_e],
            lr=1e-2,
            min_numel=128,
            use_triton=True,
            warn_untagged_params=False,
            quiet_startup_summary=True,
        )
        opt_e._target_ema_targets[id(p_e)] = types.SimpleNamespace(
            target_param=t_e,
            tau_buf=torch.tensor(0.996),
            target_mode="bf16_sr",
            ensure_tgt_kahan=lambda: None,
            fresh_step=0,
        )
        with warnings.catch_warnings(record=True) as we:
            warnings.simplefilter("always")
            for _s in range(2):
                p_e.grad = torch.ones_like(p_e)
                opt_e.step()
        fp16_e = [w for w in we if "torch.float16" in str(w.message)]
        assert len(fp16_e) == 1 and Path(fp16_e[0].filename).name == this_file

    # 4. FP8 epilogue: direct optimizer-scoped float16 warning fires once per instance (not module-global).
    fake_dev = types.SimpleNamespace(type="cuda")
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is not None:
        p_f = torch.ones(2, 128, dtype=torch.float16)
        g_f = torch.ones(2, 128, dtype=torch.float16)
        row_d = torch.zeros(2, 128, dtype=fp8_dt)
        row_s = torch.ones(2, dtype=torch.float32)

        class _FakeCudaTensor:
            def __init__(self, t: torch.Tensor) -> None:
                self._t = t
                self.device = fake_dev

            def __getattr__(self, item: str) -> Any:
                return getattr(self._t, item)

        monkeypatch.setattr(fp8_mod, "step_fp8_epilogue_cpu_ref", lambda *_a, **_kw: None)
        for _ in range(2):
            o_fp8 = types.SimpleNamespace(_warned_dtype_fallback=False)
            with warnings.catch_warnings(record=True) as wf:
                warnings.simplefilter("always")
                for _s in range(2):
                    fp8_mod.launch_zipsr_fp8_epilogue_step(
                        _FakeCudaTensor(p_f),  # type: ignore[arg-type]
                        _FakeCudaTensor(g_f),  # type: ignore[arg-type]
                        {},
                        mode="fp8_rowwise",
                        row_data=row_d,
                        row_scale=row_s,
                        use_triton=True,
                        optimizer=o_fp8,
                    )
            fp16_f = [w for w in wf if "torch.float16" in str(w.message)]
            assert len(fp16_f) == 1
