# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU zero-mock contracts for Module B Intel XPU seams and SPIR-V formal guards."""
from __future__ import annotations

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
