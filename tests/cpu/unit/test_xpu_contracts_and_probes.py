# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_xpu_fourth_silicon_contracts, test_xpu_probe_latch_and_pvc_profile, test_xpu_ptr_to_i64, test_xpu_runtime_probe_and_failfast)."""
from __future__ import annotations

# --- consolidated from test_xpu_fourth_silicon_contracts.py ---
import importlib.util
import os
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from zipsr_adamw.cli.bench import _resolve_bench_device, _vram_metrics
from zipsr_adamw.cli import doctor as doctor_mod
from zipsr_adamw.cli.doctor import (
    _classify_xpu_arch,
    _collect_environment,
    _detect_backend,
    _env_disables_gpu,
    _probe_devices,
)
from zipsr_adamw.core.primitives import is_triton_device
from zipsr_adamw.distributed.hsdp_resync import _resolve_hash_gather_device
from zipsr_adamw.integrations.auto_config import _resolve_backend, auto_zipsr
from zipsr_adamw.integrations.split_mxfp8 import _no_cuda_mxfp8_error
from zipsr_adamw.integrations.telemetry_callbacks import _is_graph_capturing, _sample_vram_counters
from zipsr_adamw.kernels.backend import resolve_backend_profile, scan_kernel_spills
from zipsr_adamw.sync.signed_delta_coalesce import get_last_fallback_reason, gpu_coalesce_signed_ulp_u16

_REPO_ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def _temp_env(**updates: str | None) -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@dataclass(frozen=True)
class _CompiledXpuArtifact:
    n_spills: int = 0
    asm: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _XpuDeviceMeta:
    name: str
    total_memory: int


@dataclass(frozen=True)
class _XpuMemStats:
    alloc: int
    max_alloc: int
    reserved: int
    max_reserved: int

    def memory_allocated(self, _device: torch.device) -> int:
        return self.alloc

    def max_memory_allocated(self, _device: torch.device) -> int:
        return self.max_alloc

    def memory_reserved(self, _device: torch.device) -> int:
        return self.reserved

    def max_memory_reserved(self, _device: torch.device) -> int:
        return self.max_reserved


@dataclass(frozen=True)
class _TensorDeviceHolder:
    device: torch.device


def _load_formal_script() -> Any:
    path = _REPO_ROOT / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("_verify_triton_formal_modb", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_xpu_backend_profile_conservative_defaults() -> None:
    prof = resolve_backend_profile("xpu:0")
    assert prof.family == "xpu"
    assert (prof.num_warps, prof.num_stages) == (4, 1)
    assert (prof.blocks_per_program, prof.blocks_per_program_mt) == (4, 4)
    assert prof.use_l1_lut is True and prof.lut_cache_mod == ".ca"
    assert prof.waves_per_eu is None and prof.allow_maxnreg is False
    assert prof.tile_rows == 1 and prof.launch_pdl is False
    assert resolve_backend_profile(torch.device("xpu")) == prof
    assert is_triton_device("xpu:0") is False


def test_scan_kernel_spills_skips_spv_bytes_and_parses_zebin() -> None:
    spv_bytes = struct.pack("<5I", 0x07230203, 0x00010500, 0, 8, 0)
    assert scan_kernel_spills(_CompiledXpuArtifact(asm={"spv": spv_bytes, "zebin": b"\x7fELFclean"})) == (0, [])
    spilled_bytes = b"\x7fELFheader\nspill_size: 64\n"
    cnt, issues = scan_kernel_spills(_CompiledXpuArtifact(asm={"spv": spv_bytes, "zebin": spilled_bytes}))
    assert cnt == 64 and "zebin_spill_size=64" in issues
    cnt_dict, issues_dict = scan_kernel_spills(_CompiledXpuArtifact(asm={"ze_info": {"spill_size": 16}}))
    assert cnt_dict == 16 and "zebin_spill_size=16" in issues_dict
    assert scan_kernel_spills(_CompiledXpuArtifact(asm={"ze_info": "spill_size: 0"})) == (0, [])


def test_doctor_xpu_detection_dict_capability_and_env_selectors() -> None:
    kind, ver, findings = _detect_backend(hip_version=None, cuda_version=None, xpu_available=True)
    assert kind == "xpu" and ver is not None
    xpu_f = [f for f in findings if f["code"] == "XPU_BACKEND_DETECTED"]
    assert len(xpu_f) == 1
    assert "until live XPU hardware validation" not in xpu_f[0]["remediation"]
    for tok in ("python3.10-dev", "intel-ocloc", "oneCCL"):
        assert tok in xpu_f[0]["remediation"]
    fam, cap_s, cvt_rs, route, cap_f = _classify_xpu_arch(0, {"arch": "pvc", "name": "Max 1550"})
    assert (fam, cap_s, cvt_rs, route) == ("xpu_intel", "pvc", False, "unsupported_xpu")
    assert cap_f[0]["code"] == "XPU_CAPABILITY_GUARD"
    assert _classify_xpu_arch(1, (12, 60))[1] == "xpu_12_60"
    meta = _XpuDeviceMeta(name="Intel Data Center GPU Max 1100", total_memory=48 * 1024**3)
    with _temp_env(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES=None, ROCR_VISIBLE_DEVICES=None, ZE_AFFINITY_MASK=None, ONEAPI_DEVICE_SELECTOR=None):
        assert _env_disables_gpu("cuda") is True
        assert _env_disables_gpu("xpu") is False
        devs, dev_f = _probe_devices(False, backend_kind="xpu", xpu_probe_entries=[{"cap": {"arch": "pvc"}, "props": meta, "bf16_supported": True}])
        assert len(devs) == 1 and devs[0]["arch_family"] == "xpu_intel" and devs[0]["bf16_supported"] is True
        assert devs[0]["cvt_rs_bf16x2_supported"] is False and dev_f[0]["code"] == "XPU_CAPABILITY_GUARD"
    with _temp_env(ZE_AFFINITY_MASK=""):
        assert _env_disables_gpu() is True
        assert _env_disables_gpu("xpu") is True
    with _temp_env(ZE_AFFINITY_MASK=None, ONEAPI_DEVICE_SELECTOR=""):
        assert _env_disables_gpu() is True
        assert _env_disables_gpu("xpu") is True
    orig_xpu_avail = doctor_mod.is_xpu_available
    try:
        doctor_mod.is_xpu_available = lambda: (_ for _ in ()).throw(AssertionError("xpu probed under cpu_only"))
        env_cpu, _ = _collect_environment(cpu_only=True)
        assert env_cpu["backend_kind"] in ("cpu", "cuda", "rocm")
    finally:
        doctor_mod.is_xpu_available = orig_xpu_avail


def test_auto_config_bench_telemetry_and_mxfp8_xpu_routes() -> None:
    torch.manual_seed(42)
    assert _resolve_backend("auto", cuda_available=False, xpu_available=True) == "xpu"
    assert _resolve_backend("auto", cuda_available=False, xpu_available=False) == "cpu"
    assert _resolve_backend("xpu") == "xpu"
    model = nn.Sequential(nn.Linear(128, 128, bias=False))
    plan = auto_zipsr(model, backend="xpu", dry_run=True)
    assert plan.backend == "xpu" and plan.use_triton is False
    dev, use_triton = _resolve_bench_device(cpu_only=False, cuda_available=False, xpu_available=True, env_disabled=False)
    assert dev == torch.device("xpu:0") and use_triton is False
    stats = _XpuMemStats(alloc=128, max_alloc=256, reserved=512, max_reserved=1024)
    vm = _vram_metrics(torch.device("xpu:0"), mod=stats)
    assert vm["peak_allocated_bytes"] == 256 and vm["peak_reserved_bytes"] == 1024
    assert vm["driver_peak_null_reason"] == "not_queried_without_xpu_telemetry"
    assert _is_graph_capturing(torch.device("xpu:0")) is False
    tm = _sample_vram_counters(torch.device("xpu:0"), mod=stats)
    assert tm["zipsr/vram_allocated_bytes"] == 128.0 and tm["zipsr/vram_max_reserved_bytes"] == 1024.0
    assert "Intel XPU" in str(_no_cuda_mxfp8_error(xpu_available=True))
    assert "no CUDA device" in str(_no_cuda_mxfp8_error(xpu_available=False))


def test_hsdp_resync_xccl_and_signed_delta_fallback_contract() -> None:
    xpu_t = [_TensorDeviceHolder(torch.device("xpu", 0))]
    cuda_t = [_TensorDeviceHolder(torch.device("cuda", 1))]
    assert _resolve_hash_gather_device(xpu_t, "xccl") == torch.device("xpu", 0)  # type: ignore[arg-type]
    assert _resolve_hash_gather_device(xpu_t, "ccl") == torch.device("xpu", 0)  # type: ignore[arg-type]
    assert _resolve_hash_gather_device(cuda_t, "rccl") == torch.device("cuda", 1)  # type: ignore[arg-type]
    assert _resolve_hash_gather_device([], "nccl") == torch.device("cpu")
    idx = torch.tensor([0, 1, 0], dtype=torch.int32)
    du = torch.tensor([1, 2, 3], dtype=torch.uint16)
    out = gpu_coalesce_signed_ulp_u16(idx, du)
    assert int(out[0].numel()) == 2 and get_last_fallback_reason() == "non_cuda_tensor"


def test_verify_triton_formal_binary_spv_and_text_ir(tmp_path: Path) -> None:
    vf = _load_formal_script()
    # Khronos spec: DenormPreserve=4459 and RoundingModeRTE=4462 MUST pass (only 4460 is FTZ).
    clean_spv = vf._build_synthetic_spv(exec_mode=4462)
    preserve_spv = vf._build_synthetic_spv(exec_mode=4459)
    zero_fm_spv = struct.pack("<9I", 0x07230203, 0x00010500, 0, 8, 0, (4 << 16) | 71, 2, 40, 0)
    assert vf._scan_spv_bytes(clean_spv, "rte.spv") == []
    assert vf._scan_spv_bytes(preserve_spv, "preserve.spv") == []
    assert vf._scan_spv_bytes(zero_fm_spv, "zero_fm.spv") == []
    ftz_hits = vf._scan_spv_bytes(vf._build_synthetic_spv(denorm_ftz=True), "ftz.spv")
    assert any("DenormFlushToZero(4460)" in h for h in ftz_hits)
    for ok_mask in (0x1, 0x10000, 0x10001):
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(fp_fast_math_mask=ok_mask), "ok.spv") == []
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(member_fast_math_mask=ok_mask), "okm.spv") == []
    fm_hits = vf._scan_spv_bytes(vf._build_synthetic_spv(fp_fast_math_mask=0x10), "fm.spv")
    assert any("OpDecorate FPFastMathMode(40)" in h for h in fm_hits)
    mfm_hits = vf._scan_spv_bytes(vf._build_synthetic_spv(member_fast_math_mask=0x2), "mfm.spv")
    assert any("OpMemberDecorate FPFastMathMode(40)" in h for h in mfm_hits)
    trunc_hits = vf._scan_spv_bytes(struct.pack("<6I", 0x07230203, 0x00010500, 0, 8, 0, (4 << 16) | 16), "bad.spv")
    assert any("truncated" in h for h in trunc_hits)
    (tmp_path / "clean.spv").write_bytes(clean_spv)
    assert vf._audit_ptx_and_numerics(tmp_path, True, None)["verdict"] == "PASS"
    planted = vf._audit_ptx_and_numerics(None, True, "spv_denorm_ftz")
    assert planted["verdict"] == "FAIL" and any("DenormFlushToZero(4460)" in v for v in planted["violations"])
    bad_spvasm = tmp_path / "bad.spvasm"
    bad_spvasm.write_text("OpExecutionMode %main DenormFlushToZero 32\n", encoding="utf-8")
    res_txt = vf._audit_ptx_and_numerics(tmp_path, True, None)
    assert res_txt["verdict"] == "FAIL" and any("bad.spvasm" in v for v in res_txt["violations"])
    bad_spvasm.unlink()
    bad_ttgir = tmp_path / "bad.ttgir"
    bad_ttgir.write_text("%1 = arith.addf %a, %b fastmath<fast> : f32\n", encoding="utf-8")
    res_ttg = vf._audit_ptx_and_numerics(tmp_path, True, None)
    assert res_ttg["verdict"] == "FAIL" and any("bad.ttgir" in v for v in res_ttg["violations"])

# --- consolidated from test_xpu_probe_latch_and_pvc_profile.py ---
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import types
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.cli import doctor
from zipsr_adamw.core import primitives
from zipsr_adamw.kernels import backend, backend_profile

SEED_BASE = 4201
_PROBE_REPO_ROOT = Path(__file__).resolve().parents[3]


@contextmanager
def _env_override(**updates: str | None) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _FakeTargetDriver:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls = 0

    def get_current_target(self) -> Any:
        self.calls += 1
        raise self._exc


class _FakeDriverMod(types.ModuleType):
    def __init__(self, active: _FakeTargetDriver) -> None:
        super().__init__("triton.runtime.driver")
        self.active = active


class _FakeXPUOptions:
    grf_mode: str = "128"


def _load_formal_module() -> Any:
    script = _PROBE_REPO_ROOT / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("_vtf_w2b2", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_xpu_probe_latch_one_shot_no_paths_and_strict_failfast() -> None:
    fake_drv = _FakeTargetDriver(RuntimeError("dlopen failed at /secret/host/path/libze.so"))
    fake_mod = _FakeDriverMod(fake_drv)
    prev_triton = sys.modules.get("triton")
    prev_rt = sys.modules.get("triton.runtime")
    prev_mod = sys.modules.get("triton.runtime.driver")
    triton_pkg: Any = prev_triton if prev_triton is not None else types.ModuleType("triton")
    triton_rt: Any = prev_rt if prev_rt is not None else types.ModuleType("triton.runtime")
    prev_pkg_rt = getattr(triton_pkg, "runtime", None)
    prev_attr = getattr(triton_rt, "driver", None)
    prev_warned = backend._WARNED_XPU_EAGER_FALLBACK
    primitives.reset_xpu_triton_probe_cache()
    backend._WARNED_XPU_EAGER_FALLBACK = False
    sys.modules["triton"] = triton_pkg
    sys.modules["triton.runtime"] = triton_rt
    sys.modules["triton.runtime.driver"] = fake_mod
    triton_pkg.runtime = triton_rt
    triton_rt.driver = fake_mod
    try:
        assert primitives._triton_xpu_probe_ok() is False
        assert primitives._triton_xpu_probe_ok() is False
        assert primitives._triton_xpu_probe_ok() is False
        assert fake_drv.calls == 1
        err = primitives.get_xpu_triton_probe_error()
        assert err is not None and "RuntimeError" in err
        assert "/secret/host/path" not in err

        info_stub = {"missing": ["Python.h"], "ready": False}
        with warnings.catch_warnings(record=True) as recs:
            warnings.simplefilter("always")
            backend.handle_xpu_triton_fallback(RuntimeError("fail"), probe_fn=lambda: info_stub)
            backend.handle_xpu_triton_fallback(RuntimeError("fail2"), probe_fn=lambda: info_stub)
        rt_warns = [r for r in recs if issubclass(r.category, RuntimeWarning)]
        assert len(rt_warns) == 1
        msg = str(rt_warns[0].message)
        assert "ERR_XPU_TRITON_EAGER_FALLBACK" in msg and "197.9" in msg and "/secret/host/path" not in msg

        with _env_override(ZIPSR_TRITON_FAIL_FAST="1", ZIPSR_XPU_TRITON_STRICT=None):
            with pytest.raises(RuntimeError, match="ERR_XPU_TRITON_EAGER_FALLBACK"):
                backend.handle_xpu_triton_fallback(RuntimeError("boom"), probe_fn=lambda: info_stub)
        with _env_override(ZIPSR_TRITON_FAIL_FAST=None, ZIPSR_XPU_TRITON_STRICT="1"):
            with pytest.raises(RuntimeError, match="ERR_XPU_TRITON_EAGER_FALLBACK"):
                backend.handle_xpu_triton_fallback(RuntimeError("boom"), probe_fn=lambda: info_stub)
        with _env_override(ZIPSR_TRITON_FAIL_FAST=None, ZIPSR_XPU_TRITON_STRICT=None):
            with pytest.raises(RuntimeError, match="ERR_XPU_TRITON_EAGER_FALLBACK"):
                backend.handle_xpu_triton_fallback(RuntimeError("boom"), require_triton=True, probe_fn=lambda: info_stub)
    finally:
        primitives.reset_xpu_triton_probe_cache()
        backend._WARNED_XPU_EAGER_FALLBACK = prev_warned
        if prev_attr is None:
            if hasattr(triton_rt, "driver"):
                delattr(triton_rt, "driver")
        else:
            triton_rt.driver = prev_attr
        if prev_pkg_rt is None:
            if hasattr(triton_pkg, "runtime"):
                delattr(triton_pkg, "runtime")
        else:
            triton_pkg.runtime = prev_pkg_rt
        for key, prev in (
            ("triton.runtime.driver", prev_mod),
            ("triton.runtime", prev_rt),
            ("triton", prev_triton),
        ):
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def test_doctor_structured_xpu_codes_and_native_codegen_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prev = (sysconfig.get_path, shutil.which, subprocess.run, primitives._XPU_TRITON_PROBE_RESULT, primitives._XPU_TRITON_PROBE_ERROR)
    sysconfig.get_path = lambda name: str(tmp_path) if name == "include" else None  # type: ignore[assignment]
    shutil.which = lambda _cmd: None  # type: ignore[assignment]
    try:
        with _env_override(CC=None, TRITON_XPU_GEN_NATIVE_CODE="1"):
            info = backend.probe_xpu_triton_runtime(probe_driver=True)
            assert info["python_h_ok"] is False
            assert info["c_compiler_ok"] is False
            assert info["ocloc_ok"] is False
            assert info["driver_init_ok"] is False
            assert info["ready"] is False
            rc = doctor.main(["--cpu-only", "--check-xpu", "--json"])
            assert rc == 1
            payload = json.loads(capsys.readouterr().out)
            codes = {f["code"]: f["severity"] for f in payload["findings"]}
            assert codes["XPU_PYTHON_H_MISSING"] == "warn"
            assert codes["XPU_CC_MISSING"] == "warn"
            assert codes["XPU_OCLOC_MISSING"] == "fail"
            assert "XPU_TRITON_MISSING_TOOLCHAIN" in codes
            rt = payload["xpu_triton_runtime"]
            for key in ("python_h_ok", "c_compiler_ok", "ocloc_ok", "driver_init_ok"):
                assert isinstance(rt[key], bool)
    finally:
        sysconfig.get_path, shutil.which, subprocess.run, primitives._XPU_TRITON_PROBE_RESULT, primitives._XPU_TRITON_PROBE_ERROR = prev


def test_pvc_a0_a5_profiles_grf_mode_and_debug_false_guard() -> None:
    assert set(backend_profile.PVC_TUNING_ARMS.keys()) == {"A0", "A1", "A2", "A3", "A4", "A5"}
    for arm, cfg in backend_profile.PVC_TUNING_ARMS.items():
        assert cfg["debug"] is False, f"{arm} must keep debug=False"
        assert cfg["tile_rows"] in (1, 4, 8)
        assert cfg["bpp"] in (4, 8, 16, 32)
        assert cfg["num_warps"] in (4, 8, 16)

    fake_intel = types.ModuleType("triton.backends.intel.compiler")
    fake_intel.XPUOptions = _FakeXPUOptions  # type: ignore[attr-defined]
    prev_mod = sys.modules.get("triton.backends.intel.compiler")
    sys.modules["triton.backends.intel.compiler"] = fake_intel
    backend._BACKEND_PROFILE_CACHE.clear()
    try:
        with _env_override(ZIPSR_TRITON_TILE_ROWS="8", ZIPSR_TRITON_BPP="32", ZIPSR_TRITON_NUM_WARPS="16", ZIPSR_XPU_GRF_MODE="128"):
            prof = backend.resolve_backend_profile("xpu:0")
            assert (prof.tile_rows, prof.blocks_per_program, prof.num_warps, prof.grf_mode) == (8, 32, 16, "128")
            lkw = backend.triton_launch_kwargs("xpu:0", available=True)
            assert lkw["grf_mode"] == "128" and lkw["num_warps"] == 16
        with _env_override(ZIPSR_XPU_GRF_MODE="512"):
            with pytest.raises(ValueError, match="ZIPSR_XPU_GRF_MODE"):
                backend.resolve_backend_profile("xpu:0")
        with pytest.raises(ValueError, match="debug=True"):
            backend.triton_launch_kwargs("xpu:0", available=True, debug=True)
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        if prev_mod is None:
            sys.modules.pop("triton.backends.intel.compiler", None)
        else:
            sys.modules["triton.backends.intel.compiler"] = prev_mod


def test_verify_triton_formal_registers_syrk_and_blocks_ttir_assert_and_debug(tmp_path: Path) -> None:
    torch.manual_seed(SEED_BASE + 3)
    vtf = _load_formal_module()
    target_names = {p.name for p in vtf._iter_triton_source_targets()}
    assert "muon_syrk_triton.py" in target_names

    bad_ttir = tmp_path / "bad.ttir"
    bad_ttir.write_text('tt.assert %c, "bad" : i1\n', encoding="utf-8")
    res_bad = vtf._audit_ttir_and_debug_flags(tmp_path, None)
    assert res_bad["verdict"] == "FAIL" and any("bad.ttir" in v for v in res_bad["violations"])

    script = _PROBE_REPO_ROOT / "scripts" / "verify_triton_formal.py"
    for fault in ("ttir_assert", "debug_true"):
        proc = subprocess.run([sys.executable, str(script), "--plant-fault", fault], capture_output=True, text=True, check=False)
        assert proc.returncode == 10, f"fault={fault} rc={proc.returncode} out={proc.stdout}"

# --- consolidated from test_xpu_ptr_to_i64.py ---
from collections import OrderedDict
from typing import Any

import torch

from zipsr_adamw.kernels import dispatch_mt, epilogue_delta_ema

_U64_MASK = (1 << 64) - 1
_HIGH_USM_PTR = 0xFF00FFFFFFC00000
_HIGH_USM_I64 = -71776119065411584


class _PtrTensorProxy:
    """Minimal tensor proxy returning an arbitrary unsigned 64-bit data_ptr()."""

    def __init__(self, real: torch.Tensor, fake_ptr: int) -> None:
        self._real = real
        self._fake_ptr = int(fake_ptr)

    @property
    def device(self) -> torch.device:
        return self._real.device

    @property
    def dtype(self) -> torch.dtype:
        return self._real.dtype

    def data_ptr(self) -> int:
        return self._fake_ptr


def _u64(val: int | torch.Tensor) -> int:
    return int(val.item() if isinstance(val, torch.Tensor) else val) & _U64_MASK


def test_ptr_to_i64_folding_and_bounds() -> None:
    for fn in (dispatch_mt._ptr_to_i64, epilogue_delta_ema._ptr_to_i64):
        got = fn(_HIGH_USM_PTR)
        assert got == _HIGH_USM_I64
        assert (got & _U64_MASK) == _HIGH_USM_PTR
        t = torch.tensor([got], dtype=torch.int64)
        assert _u64(t[0]) == _HIGH_USM_PTR
        assert fn(0) == 0
        assert fn((1 << 63) - 1) == (1 << 63) - 1
        assert fn(1 << 63) == -(1 << 63)
        assert (fn(1 << 63) & _U64_MASK) == (1 << 63)
        assert fn(_U64_MASK) == -1
        assert (fn(_U64_MASK) & _U64_MASK) == _U64_MASK


def test_build_or_get_mt_bucket_high_bit_ptrs() -> None:
    base = 0xFF00FFFFFFC00000
    f32 = torch.zeros(4, dtype=torch.float32)
    bf16 = torch.zeros(4, dtype=torch.bfloat16)
    u8 = torch.zeros(4, dtype=torch.uint8)
    i8 = torch.zeros(4, dtype=torch.int8)
    i64s = torch.zeros(1, dtype=torch.int64)

    def _mk_item(idx: int, *, g_ptr: int, with_kahan: bool, with_step: bool) -> dict[str, Any]:
        off = idx * 0x1000
        return {
            "p_local": _PtrTensorProxy(bf16, base + off + 0x100),
            "g_local": _PtrTensorProxy(bf16, g_ptr),
            "m_q": _PtrTensorProxy(u8, base + off + 0x200),
            "m_scale": _PtrTensorProxy(f32, base + off + 0x300),
            "v_q": _PtrTensorProxy(u8, base + off + 0x400),
            "v_scale": _PtrTensorProxy(f32, base + off + 0x500),
            "kahan": _PtrTensorProxy(i8, base + off + 0x600) if with_kahan else None,
            "step_t": _PtrTensorProxy(i64s, base + off + 0x700) if with_step else None,
            "n_blk": 1,
            "wd": 0.01,
            "seed_i64": 42,
            "capturable": with_step,
        }

    # (a) Initial build with kahan non-None & None + capturable=True step_ptrs
    g0, g1 = base + 0x8000, base + 0x9000
    items = [
        _mk_item(0, g_ptr=g0, with_kahan=True, with_step=True),
        _mk_item(1, g_ptr=g1, with_kahan=False, with_step=True),
    ]
    cache: OrderedDict[Any, Any] = OrderedDict()
    topo = ("cpu", torch.bfloat16, torch.bfloat16, True, 2)
    bucket, is_new = dispatch_mt.build_or_get_mt_bucket(cache, 8, topo, items, blocks_per_program=1)
    assert is_new is True
    assert bucket["last_g_sig"] == (g0, g1)
    assert all(p >= (1 << 63) for p in bucket["last_g_sig"])
    assert bucket["static_sig"][0][0] == base + 0x100
    assert [_u64(x) for x in bucket["p_ptrs"]] == [base + 0x100, base + 0x1100]
    assert [_u64(x) for x in bucket["g_ptrs"]] == [g0, g1]
    assert [_u64(x) for x in bucket["mq_ptrs"]] == [base + 0x200, base + 0x1200]
    assert [_u64(x) for x in bucket["ms_ptrs"]] == [base + 0x300, base + 0x1300]
    assert [_u64(x) for x in bucket["vq_ptrs"]] == [base + 0x400, base + 0x1400]
    assert [_u64(x) for x in bucket["vs_ptrs"]] == [base + 0x500, base + 0x1500]
    assert [_u64(x) for x in bucket["kahan_ptrs"]] == [base + 0x600, 0]
    assert [_u64(x) for x in bucket["step_ptrs"]] == [base + 0x700, base + 0x1700]

    # (b) Cache hit with updated high-bit g_local.data_ptr() -> g_ptrs.copy_
    g0_new, g1_new = base + 0xA000, base + 0xB000
    items_hit = [
        _mk_item(0, g_ptr=g0_new, with_kahan=True, with_step=True),
        _mk_item(1, g_ptr=g1_new, with_kahan=False, with_step=True),
    ]
    bucket2, is_new2 = dispatch_mt.build_or_get_mt_bucket(
        cache, 8, topo, items_hit, blocks_per_program=1
    )
    assert is_new2 is False
    assert bucket2 is bucket
    assert bucket2["last_g_sig"] == (g0_new, g1_new)
    assert [_u64(x) for x in bucket2["g_ptrs"]] == [g0_new, g1_new]


def test_pack_delta_descriptor_high_bit_ptrs() -> None:
    base = 0xFF00FFFFFFC00000
    i32 = torch.zeros(4, dtype=torch.int32)
    u16 = torch.zeros(4, dtype=torch.uint16)
    u8 = torch.zeros(4, dtype=torch.uint8)
    bufs = epilogue_delta_ema.DeltaBuffers(
        idx_i32=_PtrTensorProxy(i32, base + 0x100),  # type: ignore[arg-type]
        val_u16=_PtrTensorProxy(u16, base + 0x200),  # type: ignore[arg-type]
        cursor_i32=_PtrTensorProxy(i32, base + 0x300),  # type: ignore[arg-type]
        overflow_i32=_PtrTensorProxy(i32, base + 0x400),  # type: ignore[arg-type]
        max_entries=12345,
    )
    bm = _PtrTensorProxy(u8, base + 0x500)
    desc = epilogue_delta_ema.pack_delta_descriptor(bufs, bm)  # type: ignore[arg-type]
    assert desc.dtype == torch.int64 and desc.shape == (6,)
    assert _u64(desc[0]) == base + 0x100
    assert _u64(desc[1]) == base + 0x200
    assert _u64(desc[2]) == base + 0x300
    assert _u64(desc[3]) == base + 0x400
    assert int(desc[4].item()) == 12345
    assert _u64(desc[5]) == base + 0x500

    desc_nobm = epilogue_delta_ema.pack_delta_descriptor(bufs, None)
    assert int(desc_nobm[4].item()) == 12345
    assert int(desc_nobm[5].item()) == 0


def test_spv_fp_fast_math_mode_mask_refinement() -> None:
    import importlib.util
    from pathlib import Path

    vf_path = Path(__file__).resolve().parents[3] / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("vf_spv_mask_test", str(vf_path))
    assert spec is not None and spec.loader is not None
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)

    assert vf._SPV_FORBIDDEN_FP_FAST_MATH_MASK == 0x2001E
    for ok_mask in (0x1, 0x10000, 0x10001):
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(fp_fast_math_mask=ok_mask), "ok.spv") == []
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(member_fast_math_mask=ok_mask), "okm.spv") == []
    for bad_mask in (0x2, 0x4, 0x8, 0x10, 0x20000, 0x10010):
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(fp_fast_math_mask=bad_mask), "bad.spv")
        assert vf._scan_spv_bytes(vf._build_synthetic_spv(member_fast_math_mask=bad_mask), "badm.spv")
    ftz = vf._scan_spv_bytes(vf._build_synthetic_spv(denorm_ftz=True), "ftz.spv")
    assert any("4460" in h for h in ftz)


def test_verify_triton_formal_targets_include_subpackages() -> None:
    import importlib.util
    from pathlib import Path

    vf_path = Path(__file__).resolve().parents[3] / "scripts" / "verify_triton_formal.py"
    spec = importlib.util.spec_from_file_location("vf_targets_test", str(vf_path))
    assert spec is not None and spec.loader is not None
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)

    names = {p.name for p in vf._iter_triton_source_targets()}
    for required in (
        "block_step.py",
        "tile2d_step.py",
        "quant_helpers.py",
        "bridges_buckets.py",
        "dirty_requant_triton.py",
        "signed_delta_coalesce.py",
    ):
        assert required in names, f"Missing {required} in verify_triton_formal targets"

# --- consolidated from test_xpu_runtime_probe_and_failfast.py ---
import json
import shutil
import subprocess
import sysconfig
from pathlib import Path

import pytest

from zipsr_adamw.cli import doctor
from zipsr_adamw.kernels import backend


def test_xpu_probe_ready_and_doctor_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "Python.h").write_text("/* header */\n", encoding="utf-8")
    monkeypatch.delenv("CC", raising=False)
    prev = (sysconfig.get_path, shutil.which, subprocess.run)
    sysconfig.get_path = lambda name: str(tmp_path) if name == "include" else None  # type: ignore[assignment]
    shutil.which = lambda cmd: f"/usr/bin/{cmd}" if cmd in ("cc", "ocloc") else None  # type: ignore[assignment]
    subprocess.run = lambda *_a, **_k: subprocess.CompletedProcess(args=["ocloc", "--version"], returncode=0, stdout="ocloc 25.18.33578.95\n", stderr="")  # type: ignore[assignment]
    try:
        info = backend.probe_xpu_triton_runtime()
        assert info["ready"] is True
        assert info["python_h_ok"] is True
        assert info["c_compiler_ok"] is True
        assert info["ocloc_ok"] is True
        assert info["missing"] == []
        assert "25.18" in str(info["ocloc_version"])

        report = doctor.run_doctor(cpu_only=True, check_xpu=True)
        assert report["xpu_triton_runtime"]["ready"] is True
        assert any(f["code"] == "XPU_TRITON_READY" and "PASS" in f["detail"] for f in report["findings"])
    finally:
        sysconfig.get_path, shutil.which, subprocess.run = prev


def test_xpu_probe_missing_warns_and_strict_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.delenv("ZIPSR_XPU_TRITON_STRICT", raising=False)
    prev = (sysconfig.get_path, shutil.which, backend._WARNED_XPU_EAGER_FALLBACK)
    sysconfig.get_path = lambda name: str(tmp_path) if name == "include" else None  # type: ignore[assignment]
    shutil.which = lambda _cmd: None  # type: ignore[assignment]
    backend._WARNED_XPU_EAGER_FALLBACK = False
    try:
        info = backend.probe_xpu_triton_runtime()
        assert info["ready"] is False
        assert "Python.h" in info["missing"]
        assert "c_compiler" in info["missing"]
        assert "ocloc_25.18" in info["missing"]

        with pytest.warns(RuntimeWarning, match=r"(?s)Python\.h.*197\.9|197\.9.*Python\.h") as rec:
            backend.handle_xpu_triton_fallback(RuntimeError("triton-xpu compile failed"))
        assert "eager" in str(rec[0].message)

        monkeypatch.setenv("ZIPSR_XPU_TRITON_STRICT", "1")
        with pytest.raises(RuntimeError, match=r"Python\.h"):
            backend.handle_xpu_triton_fallback(RuntimeError("triton-xpu compile failed"))

        monkeypatch.delenv("ZIPSR_XPU_TRITON_STRICT", raising=False)
        with pytest.raises(RuntimeError, match=r"197\.9"):
            backend.handle_xpu_triton_fallback(RuntimeError("triton-xpu compile failed"), strict_xpu_triton=True)

        rc = doctor.main(["--cpu-only", "--check-xpu", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["xpu_triton_runtime"]["ready"] is False
        assert any(f["code"] == "XPU_TRITON_MISSING_TOOLCHAIN" for f in payload["findings"])
    finally:
        sysconfig.get_path, shutil.which, backend._WARNED_XPU_EAGER_FALLBACK = prev
