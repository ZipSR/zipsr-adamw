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
"""Unit tests for ZipSRKernelBackend ABI, conformance mutants, PDL gate, HIP/Blackwell profiles."""

from __future__ import annotations

# antimock-boundary: entry_points
from tests.conftest import REPO_ROOT
from tests._helpers.sync_guard import forbid_tensor_item

import os
import subprocess
import sys
from typing import Any
from unittest.mock import patch
import pytest
import torch
from tests._helpers.backend_conformance import verify_backend_conformance
from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
from zipsr_adamw.kernels.backend import WEIGHT_MODE_BF16_SR_NOECO
from zipsr_adamw.kernels.plugin_api import (
    ENV_KERNEL_BACKEND, ZipSRKernelBackend, discover_kernel_backends, register_kernel_backend, reset_kernel_backend_discovery,
    resolve_kernel_backend, unregister_kernel_backend,
)
from zipsr_adamw.kernels.triton_adamw.quant_helpers import EPILOGUE_NONE
from zipsr_adamw.quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from zipsr_adamw.kernels.plugin_api import STATE_LAYOUT_CONTRACT, ZipSRMultiTensorKernelBackend, make_step_scalars_0d
from zipsr_adamw.sync.bridges import build_vllm_sparse_patch_payload
from zipsr_adamw.sync.delta_math import (
    DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16, SparseTensorDelta, compress_delta_zstd1,
)
from zipsr_adamw.kernels.backend import is_triton_pdl_safe
from zipsr_adamw.kernels.plugin_api import (
    SUPPORTED_SCALAR_ABIS, TritonZipSRKernelBackend, ZipSRFlatArenaKernelBackend, get_backend_v2_capabilities,
)

class _RefBackendImpl:
    """Valid CPU plugin using independent PRNG salt (tests statistical, not bitwise, parity)."""

    def __init__(self, name: str = "mock_good", priority: int = 50, bias: float = 0.0) -> None:
        self.name = name
        self.priority = priority
        self.bias = bias

    def supports(
        self,
        *,
        device: torch.device | str,
        cc: tuple[int, int] | None,
        weight_mode: int,
        epilogue: int,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        m_codebook: str = "nf4",
    ) -> bool:
        del cc, m_codebook
        return (
            torch.device(device).type == "cpu"
            and int(weight_mode) == WEIGHT_MODE_BF16_SR_NOECO
            and int(epilogue) == EPILOGUE_NONE
            and param_dtype == torch.bfloat16
            and grad_dtype == torch.bfloat16
        )

    def step_single(
        self,
        *,
        param: torch.Tensor,
        grad: torch.Tensor,
        m_q: torch.Tensor,
        v_q: torch.Tensor,
        m_scale: torch.Tensor,
        v_scale: torch.Tensor,
        kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: torch.Tensor,
        param_id: int,
        weight_mode: int,
        epilogue: int,
        epilogue_buffers: Any | None,
        stream: Any | None,
    ) -> None:
        del inv_bc1_t, inv_bc2_t, epilogue, epilogue_buffers, stream
        if param.numel() % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError("numel must be divisible by 128")
        st: dict[str, Any] = {
            "step": step_t.clone(), "m_q": m_q, "v_q": v_q, "m_scale": m_scale, "v_scale": v_scale,
        }
        if kahan_i8 is not None:
            st["kahan_i8"] = kahan_i8
        step_quant_cpu_or_eager(
            param,
            grad,
            st,
            lr=lr_t,
            b1=beta1,
            b2=beta2,
            eps=eps,
            wd=wd,
            base_seed=(int(seed_u64) + int(param_id) * 17) ^ 0xA5A5,
            capturable=True,
            use_cautious=True,
            eff_mode=weight_mode,
            state_format="packed",
            block_size=ADAMW4BIT_BLOCK_SIZE,
            philox_rounds=DEFAULT_PHILOX_ROUNDS,
            m_nf4_sr=False,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
        )
        if self.bias != 0.0:
            param.add_(self.bias)

def test_bare_import_triggers_zero_entry_points_calls() -> None:
    code = (
        "import importlib.metadata\n"
        "calls = 0\n"
        "orig = importlib.metadata.entry_points\n"
        "def spy(*a, **kw):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    return orig(*a, **kw)\n"
        "importlib.metadata.entry_points = spy\n"
        "import zipsr_adamw\n"
        "assert calls == 0, f'entry_points called {calls}x on import zipsr_adamw'\n"
        "print('ZERO_EP_ON_IMPORT=OK')\n"
    )
    sub_env = dict(os.environ)
    src_dir = str(REPO_ROOT / "src")
    sub_env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{sub_env['PYTHONPATH']}" if sub_env.get("PYTHONPATH") else src_dir
    res = subprocess.run([sys.executable, "-c", code], env=sub_env, capture_output=True, text=True, check=True)
    assert "ZERO_EP_ON_IMPORT=OK" in res.stdout

def test_priority_env_gating_fault_isolation_and_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_kernel_backend_discovery()
    low = _RefBackendImpl(name="mock_low", priority=10)
    high = _RefBackendImpl(name="mock_high", priority=100)
    register_kernel_backend(low)
    register_kernel_backend(high)
    try:
        assert isinstance(low, ZipSRKernelBackend)
        monkeypatch.delenv(ENV_KERNEL_BACKEND, raising=False)
        picked = resolve_kernel_backend(device="cpu")
        assert picked is high

        # Env var gating: "none" disables; explicit name picks exact backend.
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "none")
        assert resolve_kernel_backend(device="cpu") is None
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "mock_low")
        assert resolve_kernel_backend(device="cpu") is low
        monkeypatch.setenv(ENV_KERNEL_BACKEND, "nonexistent_backend")
        assert resolve_kernel_backend(device="cpu") is None
        with pytest.raises(LookupError):
            resolve_kernel_backend(device="cpu", strict=True)

        # Broken entry point is isolated via warning without crashing discovery.
        probe = (
            "import importlib.metadata, sys, warnings\n"
            "sys.path[:0] = [sys.argv[1]]\n"
            "from zipsr_adamw.kernels.plugin_api import discover_kernel_backends, reset_kernel_backend_discovery\n"
            "class _BrokenEP:\n"
            "    name = 'broken_plugin'\n"
            "    def load(self):\n"
            "        raise RuntimeError('kaboom')\n"
            "orig_ep = importlib.metadata.entry_points\n"
            "importlib.metadata.entry_points = lambda *a, **kw: [_BrokenEP()]\n"
            "try:\n"
            "    reset_kernel_backend_discovery()\n"
            "    with warnings.catch_warnings(record=True) as ws:\n"
            "        warnings.simplefilter('always')\n"
            "        discover_kernel_backends(force_rescan=True)\n"
            "    assert any('Ignoring broken ZipSR kernel backend' in str(w.message) for w in ws), ws\n"
            "finally:\n"
            "    importlib.metadata.entry_points = orig_ep\n"
            "print('BROKEN_EP_OK')\n"
        )
        ep_proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ep_proc.returncode == 0 and "BROKEN_EP_OK" in ep_proc.stdout, ep_proc.stderr
        found = discover_kernel_backends(force_rescan=True)
        assert [b.name for b in found[:2]] == ["mock_high", "mock_low"]
    finally:
        unregister_kernel_backend("mock_low")
        unregister_kernel_backend("mock_high")
        reset_kernel_backend_discovery()

def test_conformance_accepts_valid_statistical_plugin_and_rejects_biased_plugin() -> None:
    good = _RefBackendImpl(name="stat_good", priority=20, bias=0.0)
    rep_ok = verify_backend_conformance(good, device="cpu", n_elements=2048, n_steps=3, n_trials=20)
    assert rep_ok.passed, f"Expected pass, got failures={rep_ok.failures} metrics={rep_ok.metrics}"
    assert rep_ok.checks["zero_host_sync"] is True
    assert rep_ok.checks["ieee754_edges"] is True
    assert rep_ok.checks["non128_tail"] is True

    bad = _RefBackendImpl(name="stat_biased", priority=20, bias=0.05)
    rep_bad = verify_backend_conformance(bad, device="cpu", n_elements=2048, n_steps=3, n_trials=12)
    assert not rep_bad.passed
    assert not rep_bad.checks["statistical_unbiasedness"]

class _RefPlugin:
    """CPU reference plugin conforming to `ZipSRKernelBackend` + optional mutant knobs."""

    priority: int = 50

    def __init__(
        self,
        name: str = "ref_plugin",
        *,
        force_no_cautious: bool = False,
        swap_nibbles: bool = False,
        sqrt_v_scale: bool = False,
    ) -> None:
        self.name = name
        self._force_no_cautious = force_no_cautious
        self._swap_nibbles = swap_nibbles
        self._sqrt_v_scale = sqrt_v_scale

    def supports(
        self,
        *,
        device: torch.device | str,
        cc: tuple[int, int] | None,
        weight_mode: int,
        epilogue: int,
        param_dtype: torch.dtype,
        grad_dtype: torch.dtype,
        m_codebook: str = "nf4",
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
    ) -> bool:
        del cc, use_cautious, m_nf4_sr
        return (
            torch.device(device).type == "cpu"
            and weight_mode == WEIGHT_MODE_BF16_SR_NOECO
            and epilogue == 0
            and param_dtype == torch.bfloat16
            and grad_dtype == torch.bfloat16
            and m_codebook == "nf4"
        )

    def step_single(
        self,
        *,
        param: torch.Tensor,
        grad: torch.Tensor,
        m_q: torch.Tensor,
        v_q: torch.Tensor,
        m_scale: torch.Tensor,
        v_scale: torch.Tensor,
        kahan_i8: torch.Tensor | None,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        wd: float,
        beta1: float,
        beta2: float,
        eps: float,
        seed_u64: int,
        step_t: torch.Tensor,
        param_id: int,
        weight_mode: int,
        epilogue: int,
        epilogue_buffers: Any | None,
        stream: Any | None,
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
    ) -> None:
        del inv_bc1_t, inv_bc2_t, epilogue, epilogue_buffers, stream
        if param.numel() % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(f"Expected param.numel() % {ADAMW4BIT_BLOCK_SIZE} == 0, got {param.numel()}")
        eff_caut = False if self._force_no_cautious else bool(use_cautious)
        st = {
            "step": int(step_t.item()), "m_q": m_q, "v_q": v_q, "m_scale": m_scale, "v_scale": v_scale,
            "kahan_i8": kahan_i8,
        }
        step_quant_cpu_or_eager(
            param,
            grad,
            st,
            lr=float(lr_t.item()),
            b1=beta1,
            b2=beta2,
            eps=eps,
            wd=wd,
            base_seed=int(seed_u64) + int(param_id),
            capturable=False,
            use_cautious=eff_caut,
            eff_mode=weight_mode,
            state_format="packed",
            block_size=ADAMW4BIT_BLOCK_SIZE,
            philox_rounds=DEFAULT_PHILOX_ROUNDS,
            m_nf4_sr=bool(m_nf4_sr),
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
        )
        if self._swap_nibbles:
            lo = m_q & 0x0F
            hi = (m_q >> 4) & 0x0F
            m_q.copy_((lo << 4) | hi)
        if self._sqrt_v_scale:
            v_scale.copy_(v_scale.clamp(min=0.0).sqrt())

class _MultiTensorRefPlugin(_RefPlugin):
    min_mt: int = 1

    def prepare_multi(
        self,
        params: list[torch.Tensor],
        states: list[dict[str, torch.Tensor]],
        *,
        device: torch.device | str,
    ) -> Any:
        del device
        return list(zip(params, states, strict=True))

    def step_multi(
        self,
        handle: Any,
        grads: list[torch.Tensor],
        *,
        lr_t: torch.Tensor,
        inv_bc1_t: torch.Tensor,
        inv_bc2_t: torch.Tensor,
        step_t: torch.Tensor,
        weight_mode: int,
        beta1: float,
        beta2: float,
        eps: float,
        wds: list[float],
        seeds_u64: list[int],
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
        stream: Any | None = None,
    ) -> None:
        for i, ((p, st), g) in enumerate(zip(handle, grads, strict=True)):
            self.step_single(
                param=p,
                grad=g,
                m_q=st["m_q"],
                v_q=st["v_q"],
                m_scale=st["m_scale"],
                v_scale=st["v_scale"],
                kahan_i8=st.get("kahan_i8"),
                lr_t=lr_t,
                inv_bc1_t=inv_bc1_t,
                inv_bc2_t=inv_bc2_t,
                wd=wds[i],
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                seed_u64=seeds_u64[i],
                step_t=step_t,
                param_id=0,
                weight_mode=weight_mode,
                epilogue=0,
                epilogue_buffers=None,
                stream=stream,
                use_cautious=use_cautious,
                m_nf4_sr=m_nf4_sr,
            )

def test_state_layout_contract_and_cautious_conformance_mutants() -> None:
    assert STATE_LAYOUT_CONTRACT == {
        "block_size": 128, "nibble_order": "lo_even_hi_odd", "v_scale_domain": "v",
    }

    # 1. Valid plugin passes both use_cautious=True and False.
    good = _RefPlugin("good")
    assert isinstance(good, ZipSRKernelBackend)
    rep_t = verify_backend_conformance(good, device="cpu", check_zero_sync=False, use_cautious=True)
    assert rep_t.passed, rep_t.failures
    assert rep_t.checks["cautious_semantics"] is True
    assert rep_t.checks["state_layout_contract"] is True

    # 2. Plugin ignoring use_cautious MUST fail True and PASS False.
    no_caut = _RefPlugin("no_caut", force_no_cautious=True)
    rep_bad_c = verify_backend_conformance(no_caut, device="cpu", check_zero_sync=False, use_cautious=True)
    assert not rep_bad_c.passed
    assert rep_bad_c.checks["cautious_semantics"] is False

    rep_ok_nc = verify_backend_conformance(no_caut, device="cpu", check_zero_sync=False, use_cautious=False)
    assert rep_ok_nc.passed, rep_ok_nc.failures
    assert rep_ok_nc.checks["cautious_semantics"] is True

    # 3. Nibble-swap mutant MUST fail state_layout_contract.
    rep_nib = verify_backend_conformance(
        _RefPlugin("nib_swap", swap_nibbles=True),
        device="cpu",
        check_zero_sync=False,
    )
    assert not rep_nib.passed
    assert rep_nib.checks["state_layout_contract"] is False

    # 4. sqrt(v) scale mutant MUST fail state_layout_contract.
    rep_sv = verify_backend_conformance(
        _RefPlugin("sqrt_v", sqrt_v_scale=True),
        device="cpu",
        check_zero_sync=False,
    )
    assert not rep_sv.passed
    assert rep_sv.checks["state_layout_contract"] is False

def test_multitensor_protocol_n1_n4_conformance() -> None:
    mt = _MultiTensorRefPlugin("mt_ref")
    assert isinstance(mt, ZipSRMultiTensorKernelBackend)
    rep = verify_backend_conformance(mt, device="cpu", check_zero_sync=False)
    assert rep.passed, rep.failures
    assert rep.checks["multitensor_n1_n4"] is True
    # Confirm 0-based 0-D int64 step_t helper contract (BUG-T1-01).
    _, _, _, st0 = make_step_scalars_0d("cpu", lr=1e-3, step=1, beta1=0.9, beta2=0.999)
    assert st0.dtype == torch.int64 and st0.ndim == 0 and int(st0.item()) == 0

def test_delta_sync_vectorized_coalesce_zero_item_and_zstd_timeout() -> None:
    base_w = torch.arange(0, 64, dtype=torch.float32).to(torch.bfloat16)
    base_i16 = base_w.view(torch.int16).clone()

    idx1 = torch.tensor([1, 5, 10, 5], dtype=torch.int32)
    val1_ov = torch.tensor([0x3F80, 0x4000, 0x4040, 0x4080], dtype=torch.int16).view(torch.uint16)
    idx2 = torch.tensor([5, 10, 20], dtype=torch.int32)
    xor2 = torch.tensor([0x0003, 0x000F, 0x0011], dtype=torch.int16).view(torch.uint16)

    # Compute exact reference before patching .item().
    expected = base_i16.clone()
    for ii, vv in zip(idx1.tolist(), val1_ov.view(torch.int16).tolist(), strict=True):
        expected[ii] = vv
    for ii, vv in zip(idx2.tolist(), xor2.view(torch.int16).tolist(), strict=True):
        expected[ii] = expected[ii] ^ vv

    p1 = SparseTensorDelta("w", idx1, val1_ov, DELTA_MODE_OVERWRITE_U16)
    p2 = SparseTensorDelta("w", idx2, xor2, DELTA_MODE_XOR_U16)
    with forbid_tensor_item(".item() must not be called in _coalesce_name_patches"):
        payload = build_vllm_sparse_patch_payload([p1, p2], base_weights={"w": base_w})
    out_idx, out_val = payload["w"]
    assert torch.equal(out_idx, torch.tensor([1, 5, 10, 20], dtype=torch.int32))
    assert torch.equal(
        out_val.view(torch.int16),
        expected.index_select(0, out_idx.to(torch.int64)),
    )

    # Also confirm pure-OVERWRITE multi-patch coalesce avoids .item().
    p3 = SparseTensorDelta("w", idx2, xor2, DELTA_MODE_OVERWRITE_U16)
    with forbid_tensor_item(".item() must not be called in OVERWRITE coalesce"):
        ov_payload = build_vllm_sparse_patch_payload([p1, p3])
    ov_idx, ov_val = ov_payload["w"]
    assert torch.equal(ov_idx, torch.tensor([1, 5, 10, 20], dtype=torch.int32))
    ref_ov = torch.zeros(64, dtype=torch.int16)
    for ii, vv in zip(idx1.tolist(), val1_ov.view(torch.int16).tolist(), strict=True):
        ref_ov[ii] = vv
    for ii, vv in zip(idx2.tolist(), xor2.view(torch.int16).tolist(), strict=True):
        ref_ov[ii] = vv
    assert torch.equal(
        ov_val.view(torch.int16),
        ref_ov.index_select(0, ov_idx.to(torch.int64)),
    )

    # Verify CLI subprocess fallback passes explicit timeout=30.0.
    captured: dict[str, Any] = {}

    class _FakeRes:
        stdout = b"compressed"

    def _fake_run(*args: Any, **kwargs: Any) -> _FakeRes:
        captured["kwargs"] = kwargs
        return _FakeRes()

    import builtins

    real_import = builtins.__import__

    def _no_zstd(name: str, *a: Any, **kw: Any) -> Any:
        if name == "zstandard":
            raise ImportError("mock no zstandard")
        return real_import(name, *a, **kw)

    with (
        patch("builtins.__import__", side_effect=_no_zstd),
        patch("zipsr_adamw.sync.delta_math.shutil.which", return_value="/usr/bin/zstd"),
        patch("zipsr_adamw.sync.delta_math.subprocess.run", side_effect=_fake_run),
    ):
        assert compress_delta_zstd1(b"abc") == b"compressed"
    assert captured["kwargs"].get("timeout") == 30.0
    _ = subprocess

def test_f4_pdl_safety_gate_and_v2_flat_arena_protocol() -> None:
    assert is_triton_pdl_safe("cpu", capability=(9, 0), triton_version="3.8.0") is False
    assert is_triton_pdl_safe("cuda", capability=(8, 9), triton_version="3.8.0") is False
    assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.7.9") is False
    assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="dev") is False
    assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0", warp_specialize=True) is False
    _saved_hip = getattr(torch.version, "hip", None)
    try:
        torch.version.hip = "6.4.43484"
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0") is False
        torch.version.hip = None
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0", has_gdc_pair=True) is True
        assert is_triton_pdl_safe("cuda", capability=(10, 0), triton_version="3.8.0+git", has_gdc_pair=True) is True
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.10.1", has_gdc_pair=True) is True
        assert is_triton_pdl_safe("cuda", capability=(9, 0), triton_version="3.8.0", has_gdc_pair=False) is False
    finally:
        torch.version.hip = _saved_hip

    assert "plugin_0d" in SUPPORTED_SCALAR_ABIS and "sleek" in SUPPORTED_SCALAR_ABIS
    builtin = TritonZipSRKernelBackend()
    assert builtin.supports_pdl is False
    assert builtin.scalar_abi == "plugin_0d"
    assert isinstance(builtin, ZipSRKernelBackend)
    assert not isinstance(builtin, ZipSRFlatArenaKernelBackend)

    class _V1Plugin:
        name = "mock_v1"
        priority = 1

        def supports(self, **kw: Any) -> bool:
            return True

        def step_single(self, **kw: Any) -> None:
            pass

    v1 = _V1Plugin()
    assert isinstance(v1, ZipSRKernelBackend)
    assert not isinstance(v1, ZipSRFlatArenaKernelBackend)
    assert get_backend_v2_capabilities(v1) == {
        "supports_pdl": False, "scalar_abi": "plugin_0d", "scalar_abi_known": True, "supports_flat_arena": False,
        "supports_prepare_flat_arena": False, "supports_cautious_max_scale": False,
    }

    calls: list[dict[str, Any]] = []

    class _V2ArenaPlugin(_V1Plugin):
        name = "mock_v2"
        supports_pdl = False
        scalar_abi = "sleek"

        def prepare_flat_arena(
            self,
            m_items: list[dict[str, Any]],
            *,
            device: torch.device | str,
            is_cap: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any | None]:
            del m_items, is_cap
            return (
                torch.zeros(4, dtype=torch.int64, device=device),
                torch.zeros(8, dtype=torch.float32, device=device),
                None,
                None,
                None,
            )

        def step_flat_arena(
            self,
            descriptor_buf: torch.Tensor,
            scalar_arena_buf: torch.Tensor,
            n_tensors: int,
            *,
            seed_ptr_0d: torch.Tensor | None = None,
            active_mask_buf: torch.Tensor | None = None,
            launch_pdl: bool = False,
            fused_epilogue_spec: Any | None = None,
        ) -> None:
            calls.append(
                {
                    "n_tensors": n_tensors, "has_seed": seed_ptr_0d is not None,
                    "has_mask": active_mask_buf is not None, "launch_pdl": launch_pdl, "spec": fused_epilogue_spec,
                }
            )

    v2 = _V2ArenaPlugin()
    assert isinstance(v2, ZipSRKernelBackend)
    assert isinstance(v2, ZipSRFlatArenaKernelBackend)
    assert get_backend_v2_capabilities(v2) == {
        "supports_pdl": False, "scalar_abi": "sleek", "scalar_abi_known": True, "supports_flat_arena": True,
        "supports_prepare_flat_arena": True, "supports_cautious_max_scale": False,
    }
    v2.step_flat_arena(
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(8, dtype=torch.float32),
        2,
        seed_ptr_0d=torch.zeros((), dtype=torch.int64),
        active_mask_buf=torch.ones(2, dtype=torch.uint8),
        launch_pdl=False,
        fused_epilogue_spec={"kind": "none"},
    )
    assert calls == [
        {
            "n_tensors": 2,
            "has_seed": True,
            "has_mask": True,
            "launch_pdl": False,
            "spec": {"kind": "none"},
        }
    ]

    # Ensure zero unauthorized inline PTX / gdc_wait / getattr reflection across kernels/, integrations/, sync/.
    import ast

    pkg_root = REPO_ROOT / "src" / "zipsr_adamw"
    zero_tol_dirs = (pkg_root / "kernels", pkg_root / "integrations", pkg_root / "sync")
    for zdir in zero_tol_dirs:
        for kf in sorted(p for p in zdir.rglob("*.py") if "__pycache__" not in p.parts):
            src = kf.read_text(encoding="utf-8")
            if zdir.name == "kernels" and kf.name == "nv_noftz_math.py":
                _audit_nv_noftz_math_ast(src)
                continue
            tree = ast.parse(src, filename=str(kf.relative_to(REPO_ROOT)))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    assert node.attr not in ("inline_asm_elementwise", "gdc_wait"), kf.name
                if isinstance(node, ast.Name):
                    assert node.id not in ("inline_asm_elementwise", "gdc_wait"), kf.name
    for pyf in sorted(pkg_root.rglob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf.relative_to(REPO_ROOT)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    assert node.args[1].value not in ("inline_asm_elementwise", "gdc_wait"), pyf.name


_ALLOWED_NV_NOFTZ_PTX: dict[str, str] = {
    "div.rn.f32 $0, $1, $2;": "=f,f,f",
    "sqrt.rn.f32 $0, $1;": "=f,f",
    "cvt.rmi.f32.f32 $0, $1;": "=f,f",
    "cvt.rpi.f32.f32 $0, $1;": "=f,f",
    "mul.rn.f32 $0, $1, $2;": "=f,f,f",
    "add.rn.f32 $0, $1, $2;": "=f,f,f",
    "sub.rn.f32 $0, $1, $2;": "=f,f,f",
}


def _audit_nv_noftz_math_ast(source: str) -> None:
    import ast
    import re

    assert len(source.splitlines()) <= 60, f"nv_noftz_math.py exceeded 60 LOC: {len(source.splitlines())}"
    tree = ast.parse(source, filename="nv_noftz_math.py")
    bad_approx_ftz = re.compile(r"\.(approx|ftz)\b")
    bad_ops = re.compile(
        r"\b(bar|membar|fence|ld\.|st\.|atom|red\.|shfl|vote|griddepcontrol|mma|wgmma|cp\.async)\b"
    )
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    asm_calls: list[ast.Call] = []
    seen_templates: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr != "gdc_wait", "gdc_wait forbidden in nv_noftz_math.py"
        if isinstance(node, ast.Name):
            assert node.id != "gdc_wait", "gdc_wait forbidden in nv_noftz_math.py"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                assert node.args[1].value not in ("inline_asm_elementwise", "gdc_wait")
        if isinstance(node, ast.Call):
            fn_name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            if fn_name == "inline_asm_elementwise":
                asm_calls.append(node)
    assert len(asm_calls) == 7, f"Expected exactly 7 inline_asm_elementwise calls, got {len(asm_calls)}"
    for call in asm_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        asm_node = call.args[0] if len(call.args) >= 1 else kw.get("asm")
        assert isinstance(asm_node, ast.Constant) and isinstance(asm_node.value, str), "asm must be literal str"
        tmpl = asm_node.value
        assert bad_approx_ftz.search(tmpl) is None, f"Forbidden .approx/.ftz in {tmpl!r}"
        assert bad_ops.search(tmpl) is None, f"Forbidden side-effect op in {tmpl!r}"
        assert tmpl in _ALLOWED_NV_NOFTZ_PTX, f"Unauthorized PTX template: {tmpl!r}"
        seen_templates.add(tmpl)
        cst_node = call.args[1] if len(call.args) >= 2 else kw.get("constraints")
        assert isinstance(cst_node, ast.Constant) and isinstance(cst_node.value, str), "constraints must be literal str"
        assert cst_node.value == _ALLOWED_NV_NOFTZ_PTX[tmpl], f"Constraint mismatch for {tmpl!r}: {cst_node.value!r}"
        pure_node = kw.get("is_pure")
        pack_node = kw.get("pack")
        assert isinstance(pure_node, ast.Constant) and pure_node.value is True, "is_pure=True required"
        assert isinstance(pack_node, ast.Constant) and pack_node.value == 1 and not isinstance(pack_node.value, bool), "pack=1 required"
        in_gate = False
        in_default_false_fn = False
        cur: ast.AST = call
        while cur in parents:
            par = parents[cur]
            if isinstance(par, ast.If) and isinstance(par.test, ast.Name) and par.test.id == "NV_NOFTZ_PTX":
                if any(cur is stmt or cur in ast.walk(stmt) for stmt in par.body):
                    in_gate = True
            if isinstance(par, ast.FunctionDef):
                all_args = list(par.args.args) + list(par.args.kwonlyargs)
                defaults = [None] * (len(par.args.args) - len(par.args.defaults)) + list(par.args.defaults)
                kw_defaults = list(par.args.kw_defaults)
                for a, d in zip(all_args, defaults + kw_defaults, strict=True):
                    if a.arg == "NV_NOFTZ_PTX" and isinstance(d, ast.Constant) and d.value is False:
                        in_default_false_fn = True
            cur = par
        assert in_gate, f"inline_asm_elementwise({tmpl!r}) missing `if NV_NOFTZ_PTX:` gate"
        assert in_default_false_fn, f"inline_asm_elementwise({tmpl!r}) missing NV_NOFTZ_PTX default False param"
    assert seen_templates == set(_ALLOWED_NV_NOFTZ_PTX), f"Template coverage mismatch: {seen_templates}"


def test_nv_noftz_math_ast_guard_rejects_violations() -> None:
    base = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "nv_noftz_math.py").read_text(encoding="utf-8")
    _audit_nv_noftz_math_ast(base)
    bad_cases = [
        ("ftz", base.replace("div.rn.f32 $0, $1, $2;", "div.rn.ftz.f32 $0, $1, $2;")),
        ("approx", base.replace("sqrt.rn.f32 $0, $1;", "sqrt.approx.f32 $0, $1;")),
        ("bar_sync", base.replace("cvt.rpi.f32.f32 $0, $1;", "bar.sync 0;")),
        ("fstring", base.replace('"div.rn.f32 $0, $1, $2;"', 'f"div.rn.f32 $0, $1, $2;"')),
        ("impure", base.replace("is_pure=True", "is_pure=False", 1)),
        ("no_gate", base.replace("    if NV_NOFTZ_PTX:\n        a_b, b_b =", "    if True:\n        a_b, b_b =")),
    ]
    rejected = 0
    for label, mutant in bad_cases:
        with pytest.raises(AssertionError):
            _audit_nv_noftz_math_ast(mutant)
        rejected += 1
        assert label != ""
    assert rejected == 6


def test_nv_noftz_dual_tier_routing_and_hip_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from zipsr_adamw.kernels import backend

    class _NoReflectOpts:
        pass

    class _WithReflectOpts:
        enable_reflect_ftz: bool = True

    fake_mod = types.ModuleType("triton.backends.nvidia.compiler")
    saved_hip = getattr(torch.version, "hip", None)
    saved_mod = sys.modules.get("triton.backends.nvidia.compiler")
    saved_cache = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        # Tier 1: non-HIP CUDA with Triton >= 3.8 exposing enable_reflect_ftz
        monkeypatch.delenv("ZIPSR_NV_NOFTZ_PTX", raising=False)
        torch.version.hip = None
        fake_mod.CUDAOptions = _WithReflectOpts  # type: ignore[attr-defined]
        sys.modules["triton.backends.nvidia.compiler"] = fake_mod
        assert backend.supports_cuda_reflect_ftz(available=True) is True
        assert backend.should_disable_reflect_ftz("cuda", available=True) is True
        assert backend.needs_nv_noftz_ptx("cuda", available=True) is False
        assert backend.cuda_noftz_launch_kw("cuda", available=True) == {"enable_reflect_ftz": False}
        assert backend.triton_launch_kwargs("cuda", available=True)["enable_reflect_ftz"] is False
        monkeypatch.setenv("ZIPSR_NV_NOFTZ_PTX", "1")
        assert backend.needs_nv_noftz_ptx("cuda", available=True) is True
        monkeypatch.setenv("ZIPSR_NV_NOFTZ_PTX", "0")
        assert backend.needs_nv_noftz_ptx("cuda", available=True) is False

        # Tier 2: non-HIP CUDA with Triton < 3.8 lacking enable_reflect_ftz
        monkeypatch.delenv("ZIPSR_NV_NOFTZ_PTX", raising=False)
        fake_mod.CUDAOptions = _NoReflectOpts  # type: ignore[attr-defined]
        assert backend.supports_cuda_reflect_ftz(available=True) is False
        assert backend.should_disable_reflect_ftz("cuda", available=True) is False
        assert backend.needs_nv_noftz_ptx("cuda", available=True) is True
        assert backend.cuda_noftz_launch_kw("cuda", available=True) == {}
        assert "enable_reflect_ftz" not in backend.triton_launch_kwargs("cuda", available=True)
        monkeypatch.setenv("ZIPSR_NV_NOFTZ_PTX", "0")
        assert backend.needs_nv_noftz_ptx("cuda", available=True) is False

        # ROCm/HIP hard isolation: ALWAYS False even when ZIPSR_NV_NOFTZ_PTX=1
        torch.version.hip = "6.4.43484"
        fake_mod.CUDAOptions = _WithReflectOpts  # type: ignore[attr-defined]
        monkeypatch.setenv("ZIPSR_NV_NOFTZ_PTX", "1")
        assert backend.supports_cuda_reflect_ftz(available=True) is False
        assert backend.should_disable_reflect_ftz("cuda", available=True) is False
        assert backend.needs_nv_noftz_ptx("cuda", available=True) is False
        assert backend.cuda_noftz_launch_kw("cuda", available=True) == {}
        assert "enable_reflect_ftz" not in backend.triton_launch_kwargs("cuda", available=True)

        # CPU backend hard isolation
        torch.version.hip = None
        assert backend.should_disable_reflect_ftz("cpu", available=True) is False
        assert backend.needs_nv_noftz_ptx("cpu", available=True) is False
        assert backend.cuda_noftz_launch_kw("cpu", available=True) == {}
        assert "enable_reflect_ftz" not in backend.triton_launch_kwargs("cpu", available=True)
    finally:
        torch.version.hip = saved_hip
        if saved_mod is None:
            sys.modules.pop("triton.backends.nvidia.compiler", None)
        else:
            sys.modules["triton.backends.nvidia.compiler"] = saved_mod
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved_cache)

@pytest.mark.parametrize(
    ("arch", "family", "num_warps", "bpp", "bpp_mt"),
    [
        ("gfx1101:sramecc+:xnack-", "rdna34", 1, 8, 4),
        ("gfx942", "cdna3", 1, 4, 4),
        ("gfx90a", "cdna2", 2, 4, 4),
        ("gfx803", "hip_generic", 1, 4, 4),
    ],
)
def test_hip_family_profiles_wave32_vs_wave64(arch: str, family: str, num_warps: int, bpp: int, bpp_mt: int) -> None:
    from dataclasses import dataclass
    from zipsr_adamw.kernels import backend

    @dataclass(frozen=True)
    class _ArchProps:
        gcnArchName: str

    saved_cache = dict(backend._BACKEND_PROFILE_CACHE)
    saved_hip = getattr(torch.version, "hip", None)
    saved_props = torch.cuda.get_device_properties
    try:
        torch.version.hip = "6.4.43484"
        torch.cuda.get_device_properties = lambda _dev: _ArchProps(gcnArchName=arch)  # type: ignore[method-assign]
        backend._BACKEND_PROFILE_CACHE.clear()
        prof = backend.resolve_backend_profile("cuda:0")
        assert prof.family == family
        assert prof.num_warps == num_warps
        assert prof.num_stages == 1
        assert prof.blocks_per_program == bpp
        assert prof.blocks_per_program_mt == bpp_mt
        assert prof.waves_per_eu == 2
    finally:
        torch.version.hip = saved_hip
        torch.cuda.get_device_properties = saved_props  # type: ignore[method-assign]
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved_cache)

@pytest.mark.parametrize(
    ("cap", "expected_nw", "expected_tr", "expected_stages", "expected_bpp"),
    [((8, 0), 1, 1, 2, 8), ((8, 9), 1, 1, 2, 8), ((9, 0), 4, 4, 2, 16), ((10, 0), 4, 4, 2, 16), ((12, 0), 4, 4, 2, 16)],
)
def test_resolve_backend_profile_blackwell_num_stages(
    cap: tuple[int, int], expected_nw: int, expected_tr: int, expected_stages: int, expected_bpp: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zipsr_adamw.kernels import backend

    saved_cache = dict(backend._BACKEND_PROFILE_CACHE)
    saved_hip = getattr(torch.version, "hip", None)
    saved_cap = torch.cuda.get_device_capability
    try:
        torch.version.hip = None
        torch.cuda.get_device_capability = lambda _dev: cap  # type: ignore[method-assign]
        backend._BACKEND_PROFILE_CACHE.clear()
        prof = backend.resolve_backend_profile("cuda:0")
        assert prof.family == f"cuda_sm{cap[0]}{cap[1]}"
        assert (prof.num_warps, prof.tile_rows, prof.num_stages, prof.blocks_per_program, prof.blocks_per_program_mt) == (
            expected_nw, expected_tr, expected_stages, expected_bpp, expected_bpp
        )
        assert prof.launch_pdl is False
        assert backend.resolve_effective_tile_rows(prof, expected_bpp, expected_nw, 0) == (expected_tr, expected_nw)
        assert backend.resolve_effective_tile_rows(prof, expected_bpp, expected_nw, 1) == (1, 1)
        assert backend.resolve_effective_tile_rows(prof, expected_bpp, expected_nw, 4) == (1, 1)
        assert backend.resolve_effective_tile_rows(prof, 6, expected_nw, 0) == (1, 1)
        assert backend.resolve_effective_tile_rows(prof, expected_bpp, 1, 0) == (1, 1)
        monkeypatch.setenv("ZIPSR_TRITON_TILE_ROWS", "2")
        with pytest.raises(ValueError, match="ZIPSR_TRITON_TILE_ROWS"):
            backend.resolve_backend_profile("cuda:0")
    finally:
        torch.version.hip = saved_hip
        torch.cuda.get_device_capability = saved_cap  # type: ignore[method-assign]
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved_cache)


def test_rocm_cta_launch_chunk_planner_and_int64_cta_starts() -> None:
    from collections import OrderedDict
    from zipsr_adamw.kernels.rocm_launch import (
        ROCM_MAX_CTAS_PER_LAUNCH,
        ROCM_MAX_GRID_THREADS,
        max_ctas_per_rocm_launch,
        plan_cta_launch_chunks,
    )
    from zipsr_adamw.kernels.dispatch_mt import build_or_get_mt_bucket

    for nw in (1, 2, 4, 8):
        cap = max_ctas_per_rocm_launch(nw, warp_size=64)
        assert 1 <= cap <= ROCM_MAX_CTAS_PER_LAUNCH
        assert cap * nw * 64 <= ROCM_MAX_GRID_THREADS

    # Exact 32B scale CTA count that overflowed HSA uint32 grid_size_x (63,432,970 * 128 = 8.12B).
    total_32b = 63_432_970
    assert plan_cta_launch_chunks(total_32b, is_hip=False, num_warps=2) == [(0, total_32b)]
    assert plan_cta_launch_chunks(4096, is_hip=True, num_warps=2) == [(0, 4096)]
    chunks = plan_cta_launch_chunks(total_32b, is_hip=True, num_warps=2, warp_size=64)
    assert len(chunks) >= 8
    cur = 0
    for off, cnt in chunks:
        assert off == cur and cnt > 0
        assert cnt * 2 * 64 <= ROCM_MAX_GRID_THREADS
        cur += cnt
    assert cur == total_32b

    # Verify build_or_get_mt_bucket emits int64 cta_starts (matching int64 n_blks).
    p = torch.zeros(128, dtype=torch.bfloat16)
    g = torch.zeros(128, dtype=torch.bfloat16)
    mq = torch.zeros(64, dtype=torch.uint8)
    ms = torch.zeros(1, dtype=torch.float32)
    item = {
        "p_local": p, "g_local": g, "m_q": mq, "m_scale": ms,
        "v_q": mq.clone(), "v_scale": ms.clone(), "kahan": None,
        "n_blk": 1, "seed_i64": 7, "wd": 0.0,
    }
    bucket, created = build_or_get_mt_bucket(OrderedDict(), 8, ("cpu", 0), [item], blocks_per_program=4)
    assert created is True
    assert bucket["cta_starts"].dtype == torch.int64
    assert bucket["n_blks"].dtype == torch.int64


def test_pack_delta_descriptor_layout_and_cache() -> None:
    from zipsr_adamw.kernels.epilogue_delta_ema import allocate_delta_buffers, pack_delta_descriptor

    db = allocate_delta_buffers(64, device="cpu")
    d0 = pack_delta_descriptor(db, dirty_bitmap=None)
    assert d0.dtype == torch.int64 and tuple(d0.shape) == (6,)
    assert d0.tolist() == [
        int(db.idx_i32.data_ptr()),
        int(db.val_u16.data_ptr()),
        int(db.cursor_i32.data_ptr()),
        int(db.overflow_i32.data_ptr()),
        64,
        0,
    ]
    assert pack_delta_descriptor(db, dirty_bitmap=None) is d0

    bm = torch.zeros(4, dtype=torch.uint32)
    d1 = pack_delta_descriptor(db, dirty_bitmap=bm)
    assert d1 is not d0
    assert int(d1[5].item()) == int(bm.data_ptr())
    assert pack_delta_descriptor(db, dirty_bitmap=bm) is d1
