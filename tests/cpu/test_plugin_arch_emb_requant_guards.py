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
"""CPU verification suite for `ZipSR-AdamW v0.2.8.8` Wave 1 (`W1..W7`)."""

from __future__ import annotations

import re
import struct
import types
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.controller import ZipsrEmb32StepController
from zipsr_adamw.core.config import PrecisionConfig
from zipsr_adamw.integrations import trainers
from zipsr_adamw.kernels import backend, dispatch_epilogue, dispatch_mt, plugin_api
from zipsr_adamw.kernels.emb_rowv import init_emb_rowv_state, step_emb_rowv_int8_m_eager
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime.grad_pipeline import NonFiniteGradGuard, attach_nonfinite_grad_guard
from zipsr_adamw.runtime.presets import build_zipsr_preset
from zipsr_adamw.sync import dirty_requant_triton as drt

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# W1: Plugin cautious_max_scale + cautious_min_phi passthrough & warn-once
# ---------------------------------------------------------------------------


def test_plugin_v2_capabilities_and_filter_opt_kwargs() -> None:
    builtin = plugin_api.TritonZipSRKernelBackend()
    assert builtin.supports_cautious_max_scale is True
    caps = plugin_api.get_backend_v2_capabilities(builtin)
    assert caps["supports_cautious_max_scale"] is True

    assert plugin_api.cautious_scale_to_min_phi(None) == 0.0
    assert plugin_api.cautious_scale_to_min_phi(4.0) == pytest.approx(0.25)
    for bad in (0.5, 0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="cautious_max_scale"):
            plugin_api.cautious_scale_to_min_phi(bad)  # type: ignore[arg-type]

    class _LegacyPlugin:
        name = "legacy_v1"
        priority = 10

        def supports(self, **kw: Any) -> bool:
            return True

        def step_single(self, *, param: Any, grad: Any, m_q: Any) -> None:
            return None

    lp = _LegacyPlugin()
    assert plugin_api.get_backend_v2_capabilities(lp)["supports_cautious_max_scale"] is False
    filtered = plugin_api.filter_opt_kwargs(
        lp,
        "step_single",
        {
            "param": 1,
            "grad": 2,
            "m_q": 3,
            "use_cautious": True,
            "m_nf4_sr": False,
            "cautious_max_scale": 4.0,
            "cautious_min_phi": 0.25,
        },
    )
    assert filtered == {"param": 1, "grad": 2, "m_q": 3}


def test_plugin_cautious_passthrough_single_and_mt() -> None:
    seen_single: list[dict[str, Any]] = []
    seen_mt: list[dict[str, Any]] = []
    seen_arena: list[list[dict[str, Any]]] = []

    class _CapableSingle:
        name = "cap_single"
        priority = 20
        supports_cautious_max_scale = True
        supports_negative_lr_skip = True

        def supports(self, **kw: Any) -> bool:
            return True

        def step_single(self, **kw: Any) -> None:
            seen_single.append(kw)

    class _CapableMT(_CapableSingle):
        name = "cap_mt"
        min_mt = 2

        def prepare_multi(self, *args: Any, **kw: Any) -> Any:
            return ("h", len(args))

        def step_multi(self, handle: Any, grads: Any, **kw: Any) -> None:
            seen_mt.append(kw)

    class _CapableArena(_CapableSingle):
        name = "cap_arena"
        supports_pdl = False
        scalar_abi = "plugin_0d"

        def prepare_flat_arena(self, items: Any, **kw: Any) -> tuple[Any, ...]:
            seen_arena.append(list(items))
            return (None, None, None, None, None)

        def step_flat_arena(self, *args: Any, **kw: Any) -> None:
            return None

    def _make_opt(bk: Any) -> tuple[ZipSRAdamW, torch.Tensor, dict[str, Any]]:
        p = nn.Parameter(torch.randn(128))
        opt = ZipSRAdamW(
            [p],
            lr=1e-3,
            cautious_max_scale=4.0,
            kernel_backend=bk,
            quiet_startup_summary=True,
        )
        p.grad = torch.randn(128)
        st = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=False, capturable=False)
        return opt, p, st

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bk_s = _CapableSingle()
        opt_s, p_s, st_s = _make_opt(bk_s)
        with (
            patch.object(
                dispatch_epilogue._mt_shared(), "_resolve_plugin_for_call", return_value=bk_s
            ),
            patch.object(
                dispatch_epilogue._mt_shared(),
                "_fill_plugin_scalars",
                return_value=(
                    torch.tensor(1e-3),
                    torch.tensor(1.0),
                    torch.tensor(1.0),
                    torch.tensor(0.0),
                    torch.tensor(True),
                ),
            ),
        ):
            ok = dispatch_epilogue.try_launch_plugin_single(
                opt_s,
                p_s,
                p_s,
                p_s.grad,
                st_s,
                lr=1e-3,
                b1=0.9,
                b2=0.999,
                eps=1e-8,
                wd=0.0,
                base_seed=1,
                capturable=False,
                eff_mode=1,
                use_cautious=True,
                lr_scale=None,
            )
        assert ok is True
        assert seen_single[0]["cautious_max_scale"] == 4.0
        assert seen_single[0]["cautious_min_phi"] == pytest.approx(0.25)

        bk_mt = _CapableMT()
        opt_m, p_m, st_m = _make_opt(bk_mt)
        buckets: dict[Any, list[dict[str, Any]]] = {}
        enq_ok = dispatch_mt.enqueue_mt_if_eligible(
            opt_m,
            buckets,
            p_m,
            p_m,
            p_m.grad,
            opt_m.param_groups[0],
            st_m,
            0,
            0,
            lr=1e-3,
            b1=0.9,
            b2=0.999,
            eps=1e-8,
            wd=0.0,
            triton_available=False,
            is_triton_device_fn=lambda _d: False,
            validate_dtypes_fn=lambda *_a, **_k: True,
            capturable=False,
        )
        assert enq_ok is True
        m_items = next(iter(buckets.values()))
        assert m_items[0]["cautious_max_scale"] == 4.0
        assert m_items[0]["cautious_min_phi"] == pytest.approx(0.25)
        m_items2 = [dict(m_items[0]), dict(m_items[0])]
        with (
            patch.object(dispatch_mt._mt_shared(), "_resolve_plugin_for_call", return_value=bk_mt),
            patch.object(
                dispatch_mt._mt_shared(),
                "_fill_plugin_scalars",
                return_value=(
                    torch.tensor(1e-3),
                    torch.tensor(1.0),
                    torch.tensor(1.0),
                    torch.tensor(0.0),
                    torch.tensor(True),
                ),
            ),
        ):
            assert dispatch_mt._try_dispatch_plugin_mt(
                opt_m, m_items2, is_cap=False, dev=torch.device("cpu"), stream_key=0
            )
        assert seen_mt[0]["cautious_max_scale"] == 4.0
        assert seen_mt[0]["cautious_min_phi"] == pytest.approx(0.25)

        bk_ar = _CapableArena()
        opt_a, _p_a, _st_a = _make_opt(bk_ar)
        with patch.object(dispatch_mt._mt_shared(), "_resolve_plugin_for_call", return_value=bk_ar):
            assert dispatch_mt._try_dispatch_plugin_mt(
                opt_a, m_items, is_cap=False, dev=torch.device("cpu"), stream_key=0
            )
        assert seen_arena[0][0]["cautious_max_scale"] == 4.0
        assert seen_arena[0][0]["cautious_min_phi"] == pytest.approx(0.25)
    assert not [w for w in caught if "supports_cautious_max_scale" in str(w.message)]


def test_plugin_cautious_legacy_loud_warn_once() -> None:
    class _OldA:
        name = "old_a"
        priority = 10

    class _OldB:
        name = "old_b"
        priority = 10

    opt = types.SimpleNamespace()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert plugin_api.check_plugin_cautious_or_warn(opt, _OldA(), True, 4.0) is False
        assert plugin_api.check_plugin_cautious_or_warn(opt, _OldA(), True, 4.0) is False
        assert plugin_api.check_plugin_cautious_or_warn(opt, _OldB(), True, 4.0) is False
    msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert len(msgs) == 2
    assert "old_a" in msgs[0] and "2.4x" in msgs[0] and "4.0" in msgs[0]
    assert "old_b" in msgs[1]


# ---------------------------------------------------------------------------
# W2: BackendProfile arch matrix, cvt.rs guard (no sm_120a), launch_pdl gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dev_str", "hip_ver", "cap", "gcn", "expected_family", "expected_stages", "expected_bpp"),
    [
        ("cuda:0", None, (10, 0), "", "cuda_sm100", 1, 8),
        ("cuda:0", None, (12, 0), "", "cuda_sm120", 1, 8),
        ("cuda:0", None, (9, 0), "", "cuda_sm90", 2, 8),
        ("cuda:0", None, (8, 9), "", "cuda_sm89", 2, 8),
        ("cuda:0", None, (8, 0), "", "cuda_sm80", 2, 8),
        ("cuda:0", None, (7, 5), "", "cuda_legacy", 2, 4),
        ("cuda:0", "6.4.0", (9, 4), "gfx942", "cdna3", 1, 4),
        ("cuda:0", "6.4.0", (9, 5), "gfx950", "cdna4", 1, 4),
        ("cuda:0", "6.4.0", (11, 0), "gfx1101", "rdna34", 1, 8),
        ("xpu:0", None, (0, 0), "", "xpu", 1, 4),
        ("cpu", None, (0, 0), "", "cpu", 1, 4),
    ],
)
def test_backend_profile_full_arch_matrix(
    monkeypatch: pytest.MonkeyPatch,
    dev_str: str,
    hip_ver: str | None,
    cap: tuple[int, int],
    gcn: str,
    expected_family: str,
    expected_stages: int,
    expected_bpp: int,
) -> None:
    saved = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        monkeypatch.setattr(torch.version, "hip", hip_ver, raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: cap)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _d: types.SimpleNamespace(gcnArchName=gcn),
        )
        backend._BACKEND_PROFILE_CACHE.clear()
        prof = backend.resolve_backend_profile(dev_str)
        assert prof.family == expected_family
        assert prof.tile_rows == 1
        assert prof.num_stages == expected_stages
        assert prof.blocks_per_program == expected_bpp
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved)


def test_cvt_rs_guard_excludes_sm120a(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    for minor in (0, 3, 7):
        assert (
            backend.supports_cvt_rs_bf16x2("cuda:0", capability=(10, minor), ptx_version=(8, 7))
            is True
        )
    assert backend.supports_cvt_rs_bf16x2("cuda:0", capability=(10, 0), ptx_version=(8, 6)) is False
    assert backend.supports_cvt_rs_bf16x2("cuda:0", capability=(12, 0), ptx_version=(8, 7)) is False
    assert backend.supports_cvt_rs_bf16x2("cuda:0", capability=(12, 1), ptx_version=(9, 0)) is False
    assert backend.supports_cvt_rs_bf16x2("cuda:0", capability=(9, 0), ptx_version=(8, 7)) is False
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    assert backend.supports_cvt_rs_bf16x2("cuda:0", capability=(10, 0), ptx_version=(8, 7)) is False


def test_launch_pdl_safety_gate_and_non_cuda_strip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setenv("ZIPSR_DISABLE_TRITON_PDL", "1")
    assert backend.is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0") is False
    monkeypatch.delenv("ZIPSR_DISABLE_TRITON_PDL", raising=False)
    assert (
        backend.is_triton_pdl_safe(
            "cuda", capability=(9, 0), triton_version="3.8.0", has_gdc_pair=False
        )
        is False
    )
    kw_xpu = backend.triton_launch_kwargs("xpu:0", launch_pdl=True, has_gdc_pair=True)
    assert "launch_pdl" not in kw_xpu
    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    kw_hip = backend.triton_launch_kwargs("cuda:0", launch_pdl=True, has_gdc_pair=True)
    assert "launch_pdl" not in kw_hip
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    kw_no_gdc = backend.triton_launch_kwargs("cuda:0", launch_pdl=True, has_gdc_pair=False)
    assert "launch_pdl" not in kw_no_gdc


# ---------------------------------------------------------------------------
# W3: emb_rowv Philox BF16-SR & strict 4-way cold-row guard
# ---------------------------------------------------------------------------


def test_emb_rowv_bf16_sr_parity_and_sub_ulp_escape() -> None:
    torch.manual_seed(0)
    p_base = torch.ones((4, 131), dtype=torch.bfloat16)
    g = torch.full((4, 131), 1e-4, dtype=torch.bfloat16)

    p_rtn = p_base.clone()
    st_rtn = init_emb_rowv_state(p_rtn)
    step_emb_rowv_int8_m_eager(
        p_rtn,
        g,
        st_rtn,
        lr=5e-4,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=False,
    )
    assert torch.equal(p_rtn, p_base)

    p_sr1 = p_base.clone()
    st_sr1 = init_emb_rowv_state(p_sr1)
    step_emb_rowv_int8_m_eager(
        p_sr1,
        g,
        st_sr1,
        lr=5e-4,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        base_seed=12345,
        use_bf16_sr=True,
    )
    p_sr2 = p_base.clone()
    st_sr2 = init_emb_rowv_state(p_sr2)
    step_emb_rowv_int8_m_eager(
        p_sr2,
        g,
        st_sr2,
        lr=5e-4,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        base_seed=12345,
        use_bf16_sr=True,
    )
    assert torch.equal(p_sr1, p_sr2)
    assert not torch.equal(p_sr1, p_base)


def test_emb_rowv_early_exit_exact_4way_guard() -> None:
    p = torch.ones((4, 128), dtype=torch.float32)
    st = init_emb_rowv_state(p)
    assert torch.all(st["m_scale_i8"] == 0.0)
    # Row 0: cold (g=0, wd=0, m=0, v=0); Row 2: m!=0, v>0; Row 3: m=0, v>0
    st["v_row"][2] = 1.0
    st["m_q_i8"][2].fill_(10)
    st["m_scale_i8"][2].fill_(0.01)
    st["v_row"][3] = 2.0
    st["step"] = 1
    g = torch.zeros_like(p)
    step_emb_rowv_int8_m_eager(p, g, st, lr=1e-2, beta1=0.9, beta2=0.99, eps=1e-8, weight_decay=0.0)
    assert torch.equal(p[0], torch.ones(128)) and st["v_row"][0].item() == 0.0
    assert st["m_scale_i8"][0].item() == 0.0
    assert st["m_scale_i8"][2].item() > 0.0 and not torch.equal(p[2], torch.ones(128))
    assert st["v_row"][3].item() == pytest.approx(2.0 * 0.99)

    # wd > 0 must decay cold row
    p_wd = torch.ones((1, 128), dtype=torch.float32)
    st_wd = init_emb_rowv_state(p_wd)
    step_emb_rowv_int8_m_eager(
        p_wd,
        torch.zeros_like(p_wd),
        st_wd,
        lr=1e-2,
        beta1=0.9,
        beta2=0.99,
        eps=1e-8,
        weight_decay=0.5,
    )
    assert torch.allclose(p_wd, torch.full_like(p_wd, 1.0 - 0.005))

    # Class A: g^2 underflows to 0.0 while g != 0 (must NOT cold-exit)
    pa = torch.full((1, 128), 1e-18, dtype=torch.bfloat16)
    sta = init_emb_rowv_state(pa)
    step_emb_rowv_int8_m_eager(
        pa,
        torch.full((1, 128), 2e-23, dtype=torch.bfloat16),
        sta,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=True,
        base_seed=42,
    )
    assert int(sta["m_q_i8"][0, 0]) == 127 and float(sta["m_scale_i8"][0, 0]) > 0.0

    # Class B: step-1 v_1 underflows to 0.0; step-2 g=0 must still decay m_scale_i8
    pb = torch.full((1, 128), 1e-18, dtype=torch.bfloat16)
    stb = init_emb_rowv_state(pb)
    step_emb_rowv_int8_m_eager(
        pb,
        torch.full((1, 128), 5e-22, dtype=torch.bfloat16),
        stb,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=True,
        base_seed=42,
    )
    s1 = float(stb["m_scale_i8"][0, 0])
    step_emb_rowv_int8_m_eager(
        pb,
        torch.zeros_like(pb),
        stb,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=True,
        base_seed=42,
    )
    assert float(stb["v_row"][0]) == 0.0 and float(stb["m_scale_i8"][0, 0]) < s1

    # Class C: loaded state v_row == 0.0, m_scale_i8 > 0.0 must still apply momentum step
    pc = torch.ones((1, 128), dtype=torch.bfloat16)
    stc = init_emb_rowv_state(pc)
    stc["step"] = 5
    stc["m_q_i8"].fill_(127)
    stc["m_scale_i8"].fill_(1e-4)
    step_emb_rowv_int8_m_eager(
        pc,
        torch.zeros_like(pc),
        stc,
        lr=0.01,
        beta1=0.99,
        beta2=0.5,
        eps=1e-8,
        weight_decay=0.0,
        use_bf16_sr=False,
        base_seed=42,
    )
    assert not torch.equal(pc, torch.ones_like(pc))

    # Class D: -0.0 (0x8000) cold row preserved; eps == 0.0 yields NaN instead of silent no-op
    neg_z = torch.full((1, 128), -32768, dtype=torch.int16).view(torch.bfloat16)
    st_neg = init_emb_rowv_state(neg_z)
    step_emb_rowv_int8_m_eager(
        neg_z,
        torch.zeros_like(neg_z),
        st_neg,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0.0,
    )
    assert torch.all(neg_z.view(torch.uint16) == 0x8000)
    pe = torch.ones((1, 128), dtype=torch.bfloat16)
    ste = init_emb_rowv_state(pe)
    step_emb_rowv_int8_m_eager(
        pe, torch.zeros_like(pe), ste, lr=0.01, beta1=0.9, beta2=0.999, eps=0.0, weight_decay=0.0
    )
    assert torch.all(torch.isnan(pe))

    # Illegal scalar lr must NOT increment st["step"]
    from zipsr_adamw.kernels.emb_rowv import launch_emb_rowv_int8_m_step

    for bad_lr in (-1e-3, float("nan"), float("inf")):
        pl = torch.ones((2, 128), dtype=torch.bfloat16)
        stl = init_emb_rowv_state(pl)
        launch_emb_rowv_int8_m_step(
            pl,
            torch.ones_like(pl),
            stl,
            lr=bad_lr,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.0,
            use_triton=False,
        )
        assert int(stl["step"]) == 0


# ---------------------------------------------------------------------------
# W4: XPU probe, gfx942 vs gfx950 FP8 cap matrix, no pytorch-triton-xpu dep
# ---------------------------------------------------------------------------


def test_dirty_requant_fp8_cap_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    fn_dt = getattr(torch, "float8_e4m3fn", None)
    fnuz_dt = getattr(torch, "float8_e4m3fnuz", None)
    if fn_dt is None or fnuz_dt is None:
        pytest.skip("FP8 dtypes unavailable")

    monkeypatch.setattr(torch.version, "hip", "6.4.0", raising=False)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _d: types.SimpleNamespace(gcnArchName="gfx942")
    )
    assert drt.resolve_fp8_requant_cap("cuda:0", fnuz_dt, "mxfp8") == (
        True,
        "float8e4b8",
        240.0,
        True,
    )
    assert drt.resolve_fp8_requant_cap("cuda:0", fn_dt, "mxfp8")[0] is False
    assert drt.resolve_fp8_requant_cap("cuda:0", None, "nvfp4")[0] is False

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _d: types.SimpleNamespace(gcnArchName="gfx950")
    )
    assert drt.resolve_fp8_requant_cap("cuda:0", fn_dt, "mxfp8") == (
        True,
        "float8e4nv",
        448.0,
        False,
    )
    assert drt.resolve_fp8_requant_cap("cuda:0", fnuz_dt, "mxfp8")[0] is False
    assert drt.resolve_fp8_requant_cap("cuda:0", None, "nvfp4")[0] is True

    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _d: types.SimpleNamespace(gcnArchName="gfx1101")
    )
    assert drt.resolve_fp8_requant_cap("cuda:0", fn_dt, "mxfp8")[0] is False
    assert drt.resolve_fp8_requant_cap("cuda:0", None, "nvfp4")[0] is False

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 0))
    assert drt.resolve_fp8_requant_cap("cuda:0", fn_dt, "mxfp8")[0] is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 9))
    assert drt.resolve_fp8_requant_cap("cuda:0", fn_dt, "mxfp8") == (
        True,
        "float8e4nv",
        448.0,
        False,
    )

    assert drt.resolve_fp8_requant_cap("xpu:0", fn_dt, "mxfp8")[0] is True
    assert drt.resolve_fp8_requant_cap("xpu:0", fnuz_dt, "mxfp8")[0] is False
    assert drt.resolve_fp8_requant_cap("cuda:0", fn_dt, "unknown_fmt")[0] is False
    assert "pytorch-triton-xpu" not in (REPO_ROOT / "pyproject.toml").read_text("utf-8")

    # P1-1 + P2-2: float8_e4m3fnuz eager fallback (fp8_max=240.0) & scale buf capacity check
    from zipsr_adamw.sync.dirty_requant import dirty_requant_mxfp8_inplace_
    from zipsr_adamw.sync.dirty_requant_layouts import quantize_mxfp8_block32_ref

    w = torch.full((4, 32), 240.0, dtype=torch.bfloat16)
    q_fnuz = torch.zeros_like(w, dtype=fnuz_dt)
    s_u8 = torch.zeros((4, 1), dtype=torch.uint8)
    dirty_requant_mxfp8_inplace_(
        w, torch.arange(w.numel()), q_fnuz, s_u8, layout_kind="row_major", use_triton=False
    )
    q_ref, s_ref = quantize_mxfp8_block32_ref(w, fp8_dtype=fnuz_dt)
    assert torch.equal(q_fnuz.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s_u8.reshape(-1), s_ref.reshape(-1))
    assert int(s_u8[0, 0]) == 127  # 240.0 / 240.0 = 1.0 -> E8M0 exp 127
    with pytest.raises(ValueError, match="capacity"):
        drt._check_scale_buf_capacity(torch.zeros(2, dtype=torch.uint8), 8, require_contig=True)
    with pytest.raises(ValueError, match="contiguous"):
        drt._check_scale_buf_capacity(torch.zeros(4, 4)[::2], 2, require_contig=True)


# ---------------------------------------------------------------------------
# W5: HostAnchorW0 + step_in_backward & per_tensor NonFiniteGradGuard
# ---------------------------------------------------------------------------


def test_presets_host_anchor_with_step_in_backward_no_double_pull() -> None:
    from zipsr_adamw.core.runtime_hooks import StepContext
    from zipsr_adamw.runtime.presets import enable_fast_full_ft

    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    bundle = build_zipsr_preset(
        model,
        preset="sft_low_forget",
        lr=1e-3,
        step_in_backward=True,
        enable_anchor=True,
        anchor_kwargs={"pull_every": 1, "anchor_decay": 0.1},
    )
    assert bundle.anchor is not None
    assert bundle.controller is not None
    pulls = 0
    orig_pull = bundle.anchor.apply_pull

    def _wrapped_pull(*args: Any, **kwargs: Any) -> Any:
        nonlocal pulls
        pulls += 1
        return orig_pull(*args, **kwargs)

    bundle.anchor.apply_pull = _wrapped_pull  # type: ignore[method-assign]
    x = torch.randn(4, 128, dtype=model[0].weight.dtype)
    model(x).pow(2).mean().backward()
    bundle.controller.step()
    assert pulls == 1
    # Non-finite step must skip apply_pull
    bundle.anchor.on_step_post(
        bundle.optimizer,
        StepContext(step=2, has_nonfinite=True, metadata={"step_in_backward": True}),
    )
    assert pulls == 1
    # detach() must unregister plugin from optimizer._plugins
    assert bundle.anchor.name in bundle.optimizer._plugins
    bundle.anchor.detach()
    assert bundle.anchor.name not in bundle.optimizer._plugins
    bundle.controller.remove_hooks()

    # enable_fast_full_ft must retain preset anchor_config (nf4_block128 for moe_agent_posttrain)
    m2 = nn.Sequential(nn.Linear(128, 128, bias=False))
    ft = enable_fast_full_ft(m2, preset="moe_agent_posttrain", step_in_backward=True, lr=1e-4)
    assert ft.anchor is not None and ft.anchor.storage_dtype == "nf4_block128"
    ft.controller.remove_hooks()


def test_nonfinite_guard_step_in_backward_default_reject_and_per_tensor_mode() -> None:
    from zipsr_adamw.anchor import HostAnchorW0
    from zipsr_adamw.distributed.fsdp2_controller import FSDP2StepInBackwardController
    from zipsr_adamw.distributed.pager import CPUOffloadZipSR
    from zipsr_adamw.runtime.grad_pipeline import _check_not_capturable

    model = nn.Sequential(nn.Linear(128, 128, bias=False), nn.Linear(128, 128, bias=False))
    opt = ZipSRAdamW(model.parameters(), lr=1e-2, quiet_startup_summary=True)
    ctrl = ZipsrEmb32StepController(model, opt, step_in_backward=True)
    opt._step_controller = ctrl

    with pytest.raises(ValueError, match="step_in_backward"):
        attach_nonfinite_grad_guard(opt)

    ctrl.scaler = object()  # type: ignore[assignment]
    with pytest.raises(ValueError, match="GradScaler"):
        attach_nonfinite_grad_guard(opt, step_in_backward_mode="per_tensor")
    ctrl.scaler = None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        guard = attach_nonfinite_grad_guard(
            opt, step_in_backward_mode="per_tensor", max_consecutive_skips=2
        )
    assert any("irreversible" in str(w.message) for w in caught)

    w0_before = model[0].weight.detach().clone()
    w1_before = model[1].weight.detach().clone()

    def _inject_nan(g: torch.Tensor) -> torch.Tensor:
        out = g.clone()
        out.view(-1)[0] = float("nan")
        return out

    h = model[0].weight.register_hook(_inject_nan)
    x = torch.randn(4, 128, dtype=model[0].weight.dtype)
    model(x).pow(2).mean().backward()
    h.remove()
    res = ctrl.step()
    assert res["nonfinite_detected"] is True
    assert torch.equal(model[0].weight.detach(), w0_before)
    assert not torch.equal(model[1].weight.detach(), w1_before)
    assert guard.nonfinite_tensors_skipped >= 1
    assert guard.skipped_steps == 1

    # 2nd consecutive NaN must raise FloatingPointError and reset _monitor_step_begun
    h2 = model[0].weight.register_hook(_inject_nan)
    model(x).pow(2).mean().backward()
    h2.remove()
    with pytest.raises(FloatingPointError):
        ctrl.step()
    assert opt._monitor_step_begun is False

    sd = guard.state_dict()
    g2 = NonFiniteGradGuard()
    g2.load_state_dict(sd)
    assert g2.step_in_backward_mode == "per_tensor"
    assert g2.nonfinite_tensors_skipped == guard.nonfinite_tensors_skipped
    ctrl.remove_hooks()

    # Mount-order symmetry: optimizer._grad_scaler rejected before controller attachment
    m_sc = nn.Linear(16, 16, bias=False)
    o_sc = ZipSRAdamW(m_sc.parameters(), lr=1e-3, quiet_startup_summary=True)
    o_sc._grad_scaler = object()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="GradScaler"):
        ZipsrEmb32StepController(m_sc, o_sc, step_in_backward=True)

    # P0-2: CPUOffloadZipSR + multi-param step_in_backward + NonFiniteGradGuard(per_tensor)
    m_off = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False))
    o_off = ZipSRAdamW(m_off.parameters(), lr=1e-2, quiet_startup_summary=True)
    g_off = NonFiniteGradGuard(max_consecutive_skips=2, step_in_backward_mode="per_tensor")
    o_off.register_plugin(g_off)
    w_off0 = m_off[0].weight.detach().clone()
    off = CPUOffloadZipSR(o_off)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        c_off = ZipsrEmb32StepController(m_off, off, grad_accum=1, step_in_backward=True)
    with c_off.microstep_context(0):
        (m_off(torch.randn(2, 16)).sum() * float("nan")).backward()
    r_off = c_off.step()
    assert r_off["nonfinite_detected"] is True
    assert not bool(torch.isnan(m_off[0].weight).any())
    assert torch.equal(m_off[0].weight.detach(), w_off0)
    assert g_off.skipped_steps == 1
    c_off.remove_hooks()
    off.close()

    # P1-7: FSDP2StepInBackwardController & _check_not_capturable reject unsupported plugins
    class _DummyFSDP2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(16, 16))

        def set_requires_gradient_sync(self, flag: bool) -> None:
            del flag

        def set_post_optim_event(self, ev: Any) -> None:
            del ev

    dm = _DummyFSDP2()
    for bad_pl in (
        NonFiniteGradGuard(step_in_backward_mode="per_tensor"),
        HostAnchorW0(dm, storage_dtype="bf16"),
    ):
        o_f = ZipSRAdamW(dm.parameters(), lr=1e-3, quiet_startup_summary=True)
        o_f.register_plugin(bad_pl)
        with pytest.raises(ValueError, match="FSDP2StepInBackwardController"):
            FSDP2StepInBackwardController(dm, o_f, install_hooks_now=False)

    o_fc = ZipSRAdamW(dm.parameters(), lr=1e-3, quiet_startup_summary=True)
    o_fc._step_controller = types.SimpleNamespace(
        _backend=types.SimpleNamespace(),
        step_in_backward=True,
    )  # fake generic object -> verify exact class check below

    class FSDP2StepInBackwardControllerStub:  # noqa: N801
        pass

    FSDP2StepInBackwardControllerStub.__name__ = "FSDP2StepInBackwardController"
    o_fc._step_controller = types.SimpleNamespace(_backend=FSDP2StepInBackwardControllerStub())
    with pytest.raises(ValueError, match="FSDP2StepInBackwardController"):
        _check_not_capturable(o_fc, allow_step_in_backward=True)


# ---------------------------------------------------------------------------
# W6: Monitor -> TailSwitch, fp32_island_cautious, MPS warning
# ---------------------------------------------------------------------------


def test_tail_switch_callback_monitor_patience_and_warmup_guard() -> None:
    import math

    from zipsr_adamw.monitor import ZipSRMonitor

    # Real ZipSRMonitor emits NaN for zero-sample columns -> never false-triggers flip ratio
    mon_real = ZipSRMonitor(device="cpu", flush_every=1)
    assert mon_real.last_flushed_row is None
    mon_real.begin_step(50)
    mon_real.record_metrics(step=50, metrics={"sub_ulp_update_ratio": 0.1})
    mon_real.maybe_flush(50, force=True)
    assert mon_real.last_flushed_row is not None
    assert math.isnan(mon_real.last_flushed_row["zipsr/step_weight_flip_ratio"])
    mon_real.reset()
    assert mon_real.last_flushed_row is None

    switched: list[str] = []
    mon = types.SimpleNamespace(last_flushed_row=None)
    opt = types.SimpleNamespace(
        mode="bf16_sr_noeco",
        monitor=mon,
        switch_mode=lambda m: (switched.append(m), {"to": m})[1],
    )
    cb = trainers.ZipSRTailSwitchCallback(
        "bf16_int8_kahan",
        switch_at_fraction=None,
        switch_at_sub_ulp_ratio=0.7,
        switch_at_flip_ratio_below=0.05,
        min_switch_fraction=0.25,
        monitor_patience=3,
    )
    # Zero-sample NaN flip ratio must not trigger
    mon.last_flushed_row = {"step": 50.0, "zipsr/step_weight_flip_ratio": float("nan")}
    for s in (50, 51, 52):
        cb.on_step_end(
            None, types.SimpleNamespace(global_step=s, max_steps=100), None, optimizer=opt
        )
    assert not switched
    # max_steps <= 0 and early row["step"] guard block trigger
    mon.last_flushed_row = {"step": 10.0, "zipsr/sub_ulp_update_ratio": 0.9}
    cb.on_step_end(None, types.SimpleNamespace(global_step=30, max_steps=0), None, optimizer=opt)
    cb.on_step_end(None, types.SimpleNamespace(global_step=30, max_steps=100), None, optimizer=opt)
    assert not switched

    for s in (30, 31, 32):
        mon.last_flushed_row = {"step": float(s), "zipsr/sub_ulp_update_ratio": 0.85}
        cb.on_step_end(
            None, types.SimpleNamespace(global_step=s, max_steps=100), None, optimizer=opt
        )
    assert switched == ["bf16_int8_kahan"]


def test_fp32_island_cautious_tristate_routing() -> None:
    from zipsr_adamw.core.schema import validate_state_meta
    from zipsr_adamw.core.step_cpu import apply_cautious_block128
    from zipsr_adamw.kernels.dispatch import enqueue_fp32_step_item
    from zipsr_adamw.runtime.builder import build_zipsr_adamw

    # Strict bool | None validation
    for bad in (0, 1, "false"):
        with pytest.raises(ValueError, match="fp32_island_cautious"):
            ZipSRAdamW(
                [nn.Parameter(torch.randn(10, 13))],
                lr=1e-3,
                fp32_island_cautious=bad,
                quiet_startup_summary=True,
            )  # type: ignore[arg-type]

    for val, want_foreach in ((False, True), (True, False)):
        p = nn.Parameter(torch.randn(10, 13))  # non-multiple of 128 -> FP32 island
        opt = ZipSRAdamW(
            [{"params": [p], "cautious_exempt": True}],
            lr=1e-3,
            precision=PrecisionConfig(fp32_island_cautious=val),
            quiet_startup_summary=True,
        )
        p.grad = torch.randn_like(p)
        st = opt._init_param_state(p, opt.param_groups[0], use_fp32_state=True, capturable=False)
        fb: list[dict[str, Any]] = []
        fe: dict[Any, list[dict[str, Any]]] = {}
        enqueue_fp32_step_item(
            opt,
            fe,
            fb,
            p,
            p,
            p.grad,
            opt.param_groups[0],
            st,
            0,
            0,
            lr=1e-3,
            b1=0.9,
            b2=0.999,
            eps=1e-8,
            wd=0.0,
        )
        assert (len(fe) == 1) is want_foreach
        assert (len(fb) == 1) is (not want_foreach)
        if val is True:
            assert fb[0]["use_cautious"] is True  # overrides auto cautious_exempt=True

    # _step_one_param honors fp32_island_cautious=True on odd-dim 2D island & meta roundtrip
    m_odd = nn.Linear(13, 10, bias=False)
    b_t = build_zipsr_adamw(m_odd, lr=1e-2, fp32_island_cautious=True, log_grouping_summary=False)
    b_f = build_zipsr_adamw(m_odd, lr=1e-2, fp32_island_cautious=False, log_grouping_summary=False)
    assert b_t.optimizer._build_meta()["fp32_island_cautious"] is True
    assert b_f.optimizer._build_meta()["fp32_island_cautious"] is False
    with pytest.raises(ValueError, match="fp32_island_cautious"):
        validate_state_meta(b_t.optimizer._build_meta(), b_f.optimizer._build_meta())
    # Tail-safe cautious scaling: rem=2 block with 1 positive agreement -> scale=2.0 (not 128.0)
    u = torch.ones(130)
    m = torch.ones(130)
    g = torch.ones(130)
    g[-1] = -1.0
    out = apply_cautious_block128(u, m, g)
    assert float(out[-2].item()) == pytest.approx(2.0) and float(out[-1].item()) == 0.0
    # Exercise _step_one_param difference (2 steps: step-1 m_1 has same sign as g_1; step-2 triggers masking)
    torch.manual_seed(0)
    w_t = m_odd.weight.detach().clone()
    w_f = w_t.clone()
    g1 = torch.ones_like(w_t)
    g2 = g1.clone()
    g2[0, :5] = -0.1
    o_t = ZipSRAdamW(
        [nn.Parameter(w_t)], lr=1e-2, fp32_island_cautious=True, quiet_startup_summary=True
    )
    o_f = ZipSRAdamW(
        [nn.Parameter(w_f)], lr=1e-2, fp32_island_cautious=False, quiet_startup_summary=True
    )
    p_t = o_t.param_groups[0]["params"][0]
    p_f = o_f.param_groups[0]["params"][0]
    for g_step in (g1, g2):
        p_t.grad, p_f.grad = g_step.clone(), g_step.clone()
        o_t.step_single_param(p_t)
        o_f.step_single_param(p_f)
    assert not torch.equal(p_t.detach(), p_f.detach())


def test_mps_warning_emits_once_and_mentions_zipsr_mlx() -> None:
    class _FakeDev:
        type = "mps"

    fake_p = nn.Parameter(torch.randn(16))
    with patch.object(torch.Tensor, "device", property(lambda _s: _FakeDev())):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            opt = ZipSRAdamW([fake_p], lr=1e-3, quiet_startup_summary=True)
            opt.add_param_group({"params": [nn.Parameter(torch.randn(16))]})
    mps_msgs = [str(w.message) for w in caught if "zipsr-mlx" in str(w.message)]
    assert len(mps_msgs) == 1
    assert "pip install zipsr-mlx" in mps_msgs[0]

    trainers_src = (REPO_ROOT / "src" / "zipsr_adamw" / "integrations" / "trainers.py").read_text(
        "utf-8"
    )
    assert "pip install zipsr-mlx" in trainers_src


# ---------------------------------------------------------------------------
# W7: Brand SVGs, exact 1280x640 PNG, 4-layer README layout & hygiene
# ---------------------------------------------------------------------------


def test_w7_brand_svgs_png_and_readme_governance() -> None:
    ver = f"v{zipsr_adamw.__version__}"
    assert ver == "v0.2.8.8"
    assets = REPO_ROOT / "assets"
    for old in (
        "zipsr-hero-dark.svg",
        "zipsr-hero-light.svg",
        "zipsr-icon.svg",
        "zipsr-icon-1024.png",
    ):
        assert not (assets / old).exists()
        assert not (REPO_ROOT / "docs" / "assets" / old).exists()
    for name in ("banner.svg", "hero-mechanism.svg", "social-preview-1280x640.svg", "icon.svg"):
        txt = (assets / name).read_text("utf-8")
        if name != "icon.svg":
            assert ver in txt, f"{name} missing {ver}"
        assert "v0.2.8.7" not in txt
        assert "MI300X" not in txt
        assert "2.65-&gt;6.18x" not in txt and "2.65->6.18" not in txt
        assert "kunit" not in txt.lower()
        assert not re.search(r"/home/|/Users/", txt)

    png_bytes = (assets / "social-preview-1280x640.png").read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", png_bytes[16:24])
    assert (w, h) == (1280, 640)
    pos = 8
    while pos < len(png_bytes):
        ln = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8].decode("ascii", "replace")
        assert ctype not in ("tEXt", "iTXt", "zTXt", "eXIf"), f"metadata chunk {ctype}"
        pos += 12 + ln

    readme = (REPO_ROOT / "README.md").read_text("utf-8")
    assert "ZIPSR MASTERLESS OPTIMIZER MATRIX" not in readme
    assert "12/12" in readme and "9/9" not in readme.split("Latest Release")[0]
    i_ban = readme.index(
        "https://raw.githubusercontent.com/a2o-labs/zipsr-adamw/main/assets/banner.svg"
    )
    i_badge = readme.index("img.shields.io/pypi/v/zipsr-adamw")
    i_h1 = readme.index("# ZipSR-AdamW")
    i_hero = readme.index(
        "https://raw.githubusercontent.com/a2o-labs/zipsr-adamw/main/assets/hero-mechanism.svg"
    )
    assert i_ban < i_badge < i_h1 < i_hero
    assert 'width="780"' in readme and 'width="840"' in readme
    assert "zipsr-mlx" in readme and "zipsr-silicon" in readme

    index_html = (REPO_ROOT / "docs" / "index.html").read_text("utf-8")
    assert "zipsr-hero-dark.svg" not in index_html
    assert "checkpatch 604" in index_html
    for rel_src in re.findall(r'src="(\./[^"]+)"', index_html):
        target = REPO_ROOT / "docs" / rel_src.removeprefix("./")
        assert target.exists(), f"docs/index.html broken image ref: {rel_src}"
    assert (REPO_ROOT / "docs" / "assets" / "hero-mechanism.svg").read_bytes() == (
        assets / "hero-mechanism.svg"
    ).read_bytes()
    assert "v0.2.8.8" in (REPO_ROOT / "llms.txt").read_text("utf-8").splitlines()[19]
    assert "check_version_sync.py" in (
        REPO_ROOT / ".github" / "workflows" / "ci-cpu.yml"
    ).read_text("utf-8")
    assert "zipsr_calc.calc --check-html-sync" in (REPO_ROOT / ".pre-commit-config.yaml").read_text(
        "utf-8"
    )
