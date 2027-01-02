# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Triton availability probe, backend hardware profiles, and launch guards."""
from __future__ import annotations
import inspect
import math
import os
import re
import shutil
import subprocess
import sysconfig
import warnings
from dataclasses import replace
from typing import Any, NamedTuple
import torch
from ..core.primitives import get_xpu_triton_probe_error, is_xla_device, is_xpu_available, unwrap_local
from ..quant import DYN_SIGNED_LEVELS_TUPLE as DYN_SIGNED_LEVELS_TUPLE
from ..quant import DYN_SIGNED_MIDS_TUPLE as DYN_SIGNED_MIDS_TUPLE
from ..quant import FP32_MAX
from ..quant import M_CODEBOOKS as M_CODEBOOKS
from ..quant import WEIGHT_MODE_BF16_INT8_KAHAN as WEIGHT_MODE_BF16_INT8_KAHAN
from ..quant import WEIGHT_MODE_BF16_RTN_ECO050 as WEIGHT_MODE_BF16_RTN_ECO050
from ..quant import WEIGHT_MODE_BF16_SR_NOECO as WEIGHT_MODE_BF16_SR_NOECO
from ..quant import WEIGHT_MODE_FP32_MASTER as WEIGHT_MODE_FP32_MASTER
from ..quant import m_codebook_id as m_codebook_id
from ..quant import m_codebook_levels as m_codebook_levels
from ..quant import quantize_m_rtn_codes as quantize_m_rtn_codes
from ..quant import quantize_m_sr_codes as quantize_m_sr_codes
from ..quant import validate_m_codebook as validate_m_codebook
from ..quant import validate_m_codebook_meta as validate_m_codebook_meta
from .backend_profile import (
    BackendProfile, PVC_TUNING_ARMS as PVC_TUNING_ARMS, _ALLOWED_GRAD_DTYPES as _ALLOWED_GRAD_DTYPES, _ALLOWED_PARAM_DTYPES as _ALLOWED_PARAM_DTYPES,
    _L1_TABLE_CACHE as _L1_TABLE_CACHE, _detect_hip_family, _is_compiling as _is_compiling,
    _parse_positive_int_env as _parse_positive_int_env, _read_triton_env, _read_widevec_env, _validate_tile_rows as _validate_tile_rows,
    _validate_widevec_elems as _validate_widevec_elems, _validate_xpu_grf_mode, build_zipsr_v3_l1_tables, extract_and_validate_4bit_state as extract_and_validate_4bit_state,
    is_triton_pdl_safe, normalize_cautious_max_scale as normalize_cautious_max_scale,
    resolve_effective_tile_rows as resolve_effective_tile_rows, scan_zebin_spills, supports_cvt_rs_bf16x2 as supports_cvt_rs_bf16x2,
    validate_triton_kernel_dtypes as validate_triton_kernel_dtypes, warn_triton_dtype_fallback_once as warn_triton_dtype_fallback_once,
)
try:
    import triton
    import triton.language as tl
    from triton.language import random as tl_random
    _triton_jit = triton.jit
    TRITON_ZIPSR_AVAILABLE = True
except ImportError:
    TRITON_ZIPSR_AVAILABLE = False
    class _TritonStub:
        @staticmethod
        def jit(fn: Any) -> Any:
            return fn
        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b
    class _TlStub:
        constexpr = Any
    triton = _TritonStub()
    tl = _TlStub()
    tl_random = None
    _triton_jit = triton.jit
DEFAULT_BLOCKS_PER_PROGRAM: int = 8
_WARNED_MAXNREG_DEVICES: set[str] = set()
_WARNED_CUDA_WIDEVEC_CLAMP: set[str] = set()
_BACKEND_PROFILE_CACHE: dict[
    tuple[Any, ...],
    BackendProfile,
] = {}
def _clamp_cuda_widevec_elems(dev: torch.device, hip_ver: str | None, elems: int) -> int:
    if dev.type == "cuda" and hip_ver is None and elems > 2048:
        tag = f"{dev.type}:{dev.index}"
        if tag not in _WARNED_CUDA_WIDEVEC_CLAMP:
            _WARNED_CUDA_WIDEVEC_CLAMP.add(tag)
            warnings.warn(
                f"Clamping widevec_block_elems={elems} to 2048 on non-HIP CUDA device {dev} (GUARD-R102-04).",
                UserWarning,
                stacklevel=3,
            )
        return 2048
    return elems
def _resolve_cuda_profile(dev: torch.device) -> BackendProfile:
    try:
        major, minor = (int(x) for x in torch.cuda.get_device_capability(dev)[:2])
    except Exception:
        return BackendProfile("cuda", 1, 2, 8, 8, True, ".ca", -1, None, True, 1, False)
    if major >= 12:
        fam, nw, ns, bpp, tr = "cuda_sm120", 4, 2, 16, 4
    elif major == 10:
        fam, nw, ns, bpp, tr = "cuda_sm100", 4, 2, 16, 4
    elif major == 9:
        fam, nw, ns, bpp, tr = "cuda_sm90", 4, 2, 16, 4
    elif (major, minor) == (8, 9):
        fam, nw, ns, bpp, tr = "cuda_sm89", 1, 2, 8, 1
    elif major == 8:
        fam, nw, ns, bpp, tr = "cuda_sm80", 1, 2, 8, 1
    else:
        fam, nw, ns, bpp, tr = "cuda_legacy", 1, 2, 4, 1
    pdl = is_triton_pdl_safe(dev, capability=(major, minor)) if major >= 9 else False
    return BackendProfile(fam, nw, ns, bpp, bpp, True, ".ca", -1, None, True, tr, pdl)
def resolve_backend_profile(device: torch.device | str) -> BackendProfile:
    """Resolve and cache hardware-tuned Triton v3 defaults (`ZIPSR_TRITON_{NUM_WARPS,NUM_STAGES,BPP,TILE_ROWS}`)."""
    dev, hip_ver = torch.device(device), getattr(torch.version, "hip", None)
    env, wenv = _read_triton_env(dev, hip_ver), _read_widevec_env()
    grf_env = _validate_xpu_grf_mode(os.environ.get("ZIPSR_XPU_GRF_MODE"))
    key = (dev.type, torch.cuda.current_device() if (dev.type == "cuda" and dev.index is None and torch.cuda.is_available()) else (torch.xpu.current_device() if (dev.type == "xpu" and dev.index is None and is_xpu_available()) else dev.index), str(hip_ver) if hip_ver is not None else None, *env, os.environ.get("ZIPSR_DISABLE_TRITON_PDL"), grf_env, *wenv)  # fmt: skip
    if (cached := _BACKEND_PROFILE_CACHE.get(key)) is not None:
        return cached
    if dev.type == "xpu":
        prof = BackendProfile("xpu", 4, 1, 4, 4, True, ".ca", -1, None, False, grf_mode=grf_env)
    elif dev.type == "cuda" and hip_ver is not None:
        fam = _detect_hip_family(dev)
        prof = BackendProfile(fam, 2 if fam in ("cdna4", "cdna2") else 1, 1, 8 if fam == "rdna34" else 4, 4, True, ".ca", -1, 2, False)  # fmt: skip
    elif dev.type == "cuda":
        prof = _resolve_cuda_profile(dev)
    else:
        prof = BackendProfile("cpu", 1, 1, 4, 4, False, "", -1, None, False)
    if any(x is not None for x in env) or (dev.type == "xpu" and grf_env is not None) or wenv[0] or wenv[1] is not None:
        prof = replace(prof, num_warps=prof.num_warps if env[0] is None else env[0], num_stages=prof.num_stages if env[1] is None else env[1], blocks_per_program=prof.blocks_per_program if env[2] is None else env[2], blocks_per_program_mt=prof.blocks_per_program_mt if env[2] is None else env[2], tile_rows=prof.tile_rows if env[3] is None else env[3], grf_mode=grf_env if dev.type == "xpu" else prof.grf_mode, widevec_block_elems=_clamp_cuda_widevec_elems(dev, hip_ver, wenv[0]), use_l1_lut=prof.use_l1_lut if wenv[1] is None else wenv[1])  # fmt: skip
    _BACKEND_PROFILE_CACHE[key] = prof
    return prof
def validate_dirty_bitmap(
    dirty_bitmap: torch.Tensor, n_el: int, dev: torch.device, block_size: int = 128,
) -> int:
    """Validate `dirty_bitmap` dtype, device, contiguity, and word capacity (fail-closed)."""
    if dirty_bitmap.dtype != torch.uint32:
        raise TypeError(f"dirty_bitmap must have dtype torch.uint32, got {dirty_bitmap.dtype}.")
    if dirty_bitmap.device != dev:
        raise ValueError(f"dirty_bitmap device mismatch: expected {dev}, got {dirty_bitmap.device}.")
    if not dirty_bitmap.is_contiguous():
        raise ValueError("dirty_bitmap must be contiguous.")
    n_blk = (int(n_el) + int(block_size) - 1) // int(block_size)
    req_words = (n_blk + 31) // 32
    if dirty_bitmap.numel() < req_words:
        raise ValueError(f"dirty_bitmap numel={dirty_bitmap.numel()} < required {req_words}.")
    return req_words
def _supports_hip_launch_kwarg(
    kernel_fn: Any,
    name: str,
    *,
    available: bool | None = None,
) -> bool:
    """Runtime probe whether a Triton HIP kernel launcher accepts `name` (e.g., `waves_per_eu`)."""
    eff_avail = TRITON_ZIPSR_AVAILABLE if available is None else bool(available)
    if getattr(torch.version, "hip", None) is None or not eff_avail or kernel_fn is None:
        return False
    for attr in ("run", "__call__"):
        fn = getattr(kernel_fn, attr, None)
        if fn is None:
            continue
        try:
            sig = inspect.signature(fn)
            if name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return True
        except (TypeError, ValueError):
            pass
    try:
        from triton.backends.amd.compiler import HIPOptions
        return name in getattr(HIPOptions, "__dataclass_fields__", {}) or hasattr(HIPOptions, name)
    except Exception:
        return False
def _supports_maxnreg(kernel_fn: Any, *, available: bool | None = None) -> bool:
    """Runtime probe whether a Triton kernel launcher accepts `maxnreg`."""
    eff_avail = TRITON_ZIPSR_AVAILABLE if available is None else bool(available)
    if not eff_avail or kernel_fn is None:
        return False
    for attr in ("run", "__call__"):
        fn = getattr(kernel_fn, attr, None)
        if fn is None:
            continue
        try:
            sig = inspect.signature(fn)
            if "maxnreg" in sig.parameters:
                return True
        except (TypeError, ValueError):
            pass
    try:
        import triton.runtime.driver as _drv
        _ = _drv
        ver = getattr(triton, "__version__", "0.0")
        major = int(str(ver).split(".")[0])
        return major >= 3
    except Exception:
        return False
def triton_launch_kwargs(
    device: torch.device | str,
    *,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    kernel_fn: Any = None,
    available: bool | None = None,
    launch_pdl: bool = False,
    has_gdc_pair: bool = False,
    grf_mode: str | None = None,
    disable_hip_fp_fusion: bool = False,
    debug: bool = False,
) -> dict[str, Any]:
    """Build backend-safe Triton kernel launch kwargs (`CUDA`, `ROCm`, `XPU`)."""
    if debug:
        raise ValueError("debug=True is forbidden by formal Triton guards.")
    dev, hip_ver = torch.device(device), getattr(torch.version, "hip", None)
    is_hip = dev.type == "cuda" and hip_ver is not None
    profile = resolve_backend_profile(dev)
    kwargs: dict[str, Any] = {
        "num_warps": profile.num_warps if num_warps is None else max(1, int(num_warps)),
        "num_stages": profile.num_stages if num_stages is None else max(1, int(num_stages)),
    }
    if is_hip:
        eff_wpe = profile.waves_per_eu if waves_per_eu is None else int(waves_per_eu)
        if eff_wpe is not None and eff_wpe > 0 and _supports_hip_launch_kwarg(kernel_fn, "waves_per_eu", available=available):
            kwargs["waves_per_eu"] = eff_wpe
    if maxnreg is not None and int(maxnreg) > 0:
        if profile.allow_maxnreg and _supports_maxnreg(kernel_fn, available=available):
            kwargs["maxnreg"] = int(maxnreg)
        else:
            _warn_ignored_maxnreg(dev, hip_ver, is_hip, maxnreg)
    _apply_backend_opt_kwargs(kwargs, dev, is_hip, int(kwargs["num_stages"]), launch_pdl, has_gdc_pair, grf_mode, profile.grf_mode, available, disable_hip_fp_fusion)
    return kwargs
def _warn_ignored_maxnreg(dev: torch.device, hip_ver: Any, is_hip: bool, maxnreg: int) -> None:
    tag = f"{dev.type}:{hip_ver}"
    if tag not in _WARNED_MAXNREG_DEVICES:
        _WARNED_MAXNREG_DEVICES.add(tag)
        reason = f"HIP/ROCm ({hip_ver})" if is_hip else f"device={dev.type!r} / unsupported Triton signature"
        warnings.warn(f"Ignoring triton_maxnreg={maxnreg} on {reason}; proceeding without maxnreg.", UserWarning, stacklevel=3)
def _apply_backend_opt_kwargs(
    kwargs: dict[str, Any], dev: torch.device, is_hip: bool, eff_stages: int,
    launch_pdl: bool, has_gdc_pair: bool, grf_mode: str | None, prof_grf: str | None, available: bool | None,
    disable_hip_fp_fusion: bool = False,
) -> None:
    if launch_pdl and not is_hip and dev.type == "cuda" and is_triton_pdl_safe(dev, num_stages=eff_stages, has_gdc_pair=has_gdc_pair) and _supports_cuda_launch_kwarg("launch_pdl", available=available):  # fmt: skip
        kwargs["launch_pdl"] = True
    if should_disable_reflect_ftz(dev, available=available):
        kwargs["enable_reflect_ftz"] = False
    if dev.type == "cuda" and not is_hip and _supports_cuda_launch_kwarg("enable_fp_fusion", available=available):
        kwargs["enable_fp_fusion"] = False
    if is_hip and disable_hip_fp_fusion and _supports_hip_option("enable_fp_fusion", available=available):
        kwargs["enable_fp_fusion"] = False
    eff_grf = _validate_xpu_grf_mode(grf_mode) if grf_mode is not None else prof_grf
    if dev.type == "xpu" and eff_grf is not None and _supports_xpu_launch_kwarg("grf_mode", available=available):
        kwargs["grf_mode"] = eff_grf
def _supports_hip_option(name: str, *, available: bool | None = None) -> bool:
    if not (TRITON_ZIPSR_AVAILABLE if available is None else bool(available)):
        return False
    try:
        from triton.backends.amd.compiler import HIPOptions
        return name in getattr(HIPOptions, "__dataclass_fields__", {}) or hasattr(HIPOptions, name)
    except Exception:
        return False
def _supports_xpu_launch_kwarg(name: str, *, available: bool | None = None) -> bool:
    if not (TRITON_ZIPSR_AVAILABLE if available is None else bool(available)):
        return False
    try:
        from triton.backends.intel.compiler import XPUOptions
        return name in getattr(XPUOptions, "__dataclass_fields__", {}) or hasattr(XPUOptions, name)
    except Exception:
        return False
def supports_cuda_fp_fusion(*, available: bool | None = None) -> bool:
    """True iff CUDA Triton exposes `CUDAOptions.enable_fp_fusion` (INFRA-09; Tier-4 sm_120 INFRA-16)."""
    return _supports_cuda_launch_kwarg("enable_fp_fusion", available=available)
_WARNED_XPU_EAGER_FALLBACK: bool = False
_OCLOC_VER_RE = re.compile(r"\b(\d{2})\.(\d{2})(?:\.\d+)*\b")
_OCLOC_PKG_CMDS: tuple[tuple[str, ...], ...] = (("dpkg-query", "-W", "-f=${Version}\n", "intel-ocloc"), ("rpm", "-q", "--qf", "%{VERSION}\n", "intel-ocloc"))
def _parse_ocloc_ver(txt: str) -> tuple[str | None, bool]:
    m = _OCLOC_VER_RE.search(txt)
    return (m.group(0), (int(m.group(1)), int(m.group(2))) >= (25, 18)) if m else (None, False)
def _query_ocloc_pkg_ver(timeout_s: float) -> tuple[str | None, bool]:
    t_lim = min(2.0, max(0.1, float(timeout_s)))
    for cmd in _OCLOC_PKG_CMDS:
        if not (exe := shutil.which(cmd[0])):
            continue
        try:
            raw = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=t_lim, check=False)
        except Exception:
            continue
        if raw.returncode == 0 and (res := _parse_ocloc_ver(f"{raw.stdout} {raw.stderr}".strip()))[0] is not None:
            return res
    return None, False
def _probe_ocloc_25_18(timeout_s: float) -> tuple[str | None, str | None, bool]:
    ocloc = shutil.which("ocloc")
    if not ocloc:
        return None, None, False
    try:
        raw = subprocess.run([ocloc, "--help"], capture_output=True, text=True, timeout=min(2.0, max(0.1, float(timeout_s))), check=False)
        txt = f"{raw.stdout} {raw.stderr}".strip()
        ver, ok = _parse_ocloc_ver(txt)
        if ver is not None:
            return ocloc, ver, ok
        if raw.returncode != 0:
            return ocloc, next(iter(txt.splitlines()), None), False
        pkg_ver, pkg_ok = _query_ocloc_pkg_ver(timeout_s)
        return (ocloc, pkg_ver, pkg_ok) if pkg_ver is not None else (ocloc, "unversioned", True)
    except Exception:
        return ocloc, None, False
def probe_xpu_triton_runtime(*, timeout_s: float = 2.0, probe_driver: bool | None = None) -> dict[str, Any]:
    """Pure-stdlib probe for Intel XPU Triton toolchain (`Python.h`, `cc`, `ocloc >= 25.18`, driver init)."""
    py_h = os.path.join(sysconfig.get_path("include") or "", "Python.h") if sysconfig.get_path("include") else ""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    ocloc, ocloc_ver, ocloc_ok = _probe_ocloc_25_18(timeout_s)
    py_h_ok, check_drv = bool(py_h and os.path.isfile(py_h)), (is_xpu_available() if probe_driver is None else bool(probe_driver))
    from ..core.primitives import _triton_xpu_probe_ok
    drv_ok = bool(_triton_xpu_probe_ok()) if check_drv else False
    missing = [*([] if py_h_ok else ["Python.h"]), *([] if cc else ["c_compiler"]), *([] if ocloc_ok else ["ocloc_25.18"]), *([] if (not check_drv or drv_ok) else ["triton_xpu_driver"])]
    return {"python_h_ok": py_h_ok, "python_h_path": py_h or None, "c_compiler": cc, "c_compiler_ok": bool(cc), "ocloc_path": ocloc, "ocloc_version": ocloc_ver, "ocloc_ok": ocloc_ok, "driver_init_checked": check_drv, "driver_init_ok": drv_ok, "driver_init_error": get_xpu_triton_probe_error() if check_drv else None, "missing": missing, "ready": not missing}
def handle_xpu_triton_fallback(
    exc: BaseException, *, strict_xpu_triton: bool | None = None,
    require_triton: bool = False, probe_fn: Any = None,
) -> dict[str, Any]:
    """Warn once (or fail fast under strict/fail-fast/require_triton) before XPU eager fallback."""
    global _WARNED_XPU_EAGER_FALLBACK
    info = probe_xpu_triton_runtime() if probe_fn is None else probe_fn()
    latched = get_xpu_triton_probe_error()
    err_tag = f", probe={latched}" if latched else ""
    msg = (f"ERR_XPU_TRITON_EAGER_FALLBACK: Triton-XPU failed ({type(exc).__name__}{err_tag}); falling back to PyTorch eager (197.9× slower risk on 1.0 B step; install python3.10-dev for Python.h, cc/gcc, and intel-ocloc 25.18 series). Missing: {', '.join(info['missing']) or 'none'}.")
    env_strict = os.environ.get("ZIPSR_XPU_TRITON_STRICT", "").strip() == "1" or os.environ.get("ZIPSR_TRITON_FAIL_FAST", "").strip() == "1"
    if bool(require_triton) or (env_strict if strict_xpu_triton is None else bool(strict_xpu_triton)):
        raise RuntimeError(msg) from exc
    if not _WARNED_XPU_EAGER_FALLBACK:
        _WARNED_XPU_EAGER_FALLBACK = True
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return info
def supports_cuda_reflect_ftz(*, available: bool | None = None) -> bool:
    """True iff CUDA Triton exposes `CUDAOptions.enable_reflect_ftz` (Triton >= 3.8)."""
    return _supports_cuda_launch_kwarg("enable_reflect_ftz", available=available)
def should_disable_reflect_ftz(device: torch.device | str, *, available: bool | None = None) -> bool:
    """Tier-1 gate: `enable_reflect_ftz=False` strictly on non-HIP CUDA with Triton >= 3.8."""
    return torch.device(device).type == "cuda" and getattr(torch.version, "hip", None) is None and supports_cuda_reflect_ftz(available=available)  # fmt: skip
def should_disable_fp_fusion(device: torch.device | str, *, available: bool | None = None) -> bool:
    """True iff non-HIP CUDA exposes `CUDAOptions.enable_fp_fusion`."""
    return torch.device(device).type == "cuda" and getattr(torch.version, "hip", None) is None and supports_cuda_fp_fusion(available=available)  # fmt: skip
def cuda_noftz_launch_kw(device: torch.device | str, *, available: bool | None = None) -> dict[str, Any]:
    """Minimal compiler-option dict for bare launchers."""
    kw: dict[str, Any] = {}
    if should_disable_reflect_ftz(device, available=available):
        kw["enable_reflect_ftz"] = False
    if should_disable_fp_fusion(device, available=available):
        kw["enable_fp_fusion"] = False
    return kw
def needs_nv_noftz_ptx(device: torch.device | str, *, available: bool | None = None) -> bool:
    """Tier-2 gate: non-HIP CUDA without `enable_reflect_ftz`; HIP/non-CUDA hard-locked False."""
    eff = TRITON_ZIPSR_AVAILABLE if available is None else bool(available)
    raw = os.environ.get("ZIPSR_NV_NOFTZ_PTX", "").strip()
    return (torch.device(device).type == "cuda" and getattr(torch.version, "hip", None) is None and eff) and ((raw == "1") if raw in ("0", "1") else (not supports_cuda_reflect_ftz(available=available)))  # fmt: skip
def _supports_cuda_launch_kwarg(name: str, *, available: bool | None = None) -> bool:
    eff_avail = TRITON_ZIPSR_AVAILABLE if available is None else bool(available)
    if getattr(torch.version, "hip", None) is not None or not eff_avail:
        return False
    try:
        from triton.backends.nvidia.compiler import CUDAOptions
        return name in getattr(CUDAOptions, "__dataclass_fields__", {}) or hasattr(
            CUDAOptions, name
        )
    except Exception:
        return False
def iter_triton_compiled_kernels(kern: Any) -> list[Any]:
    """Return compiled Triton kernel artifacts from both `device_caches` (3.5+) and legacy `cache`."""
    found: list[Any] = []
    seen_ids: set[int] = set()
    def _add(obj: Any) -> None:
        if obj is None or id(obj) in seen_ids:
            return
        if hasattr(obj, "asm") or hasattr(obj, "metadata") or hasattr(obj, "n_spills"):
            seen_ids.add(id(obj))
            found.append(obj)
    def _walk_mapping(mapping: Any) -> None:
        if not isinstance(mapping, dict):
            return
        for val in mapping.values():
            if isinstance(val, dict):
                _walk_mapping(val)
                continue
            for item in (val if isinstance(val, tuple) else (val,)):
                _walk_mapping(item) if isinstance(item, dict) else _add(item)
    dev_caches = getattr(kern, "device_caches", None)
    if isinstance(dev_caches, dict):
        for dev_entry in dev_caches.values():
            kcache = dev_entry[0] if isinstance(dev_entry, tuple) and dev_entry else dev_entry
            if isinstance(kcache, dict):
                _walk_mapping(kcache)
            else:
                _add(kcache)
    legacy_cache = getattr(kern, "cache", None)
    if isinstance(legacy_cache, dict):
        _walk_mapping(legacy_cache)
    return found
def _scan_amdgcn_spills(amdgcn: str, re_mod: Any) -> tuple[int, list[str]]:
    n_spills, issues = 0, []
    if "scratch_store" in amdgcn or "scratch_load" in amdgcn:
        n_spills = 1
        issues.append("amdgcn_scratch_op")
    for pat, name in ((r"\.vgpr_spill_count:\s*(\d+)", "vgpr"), (r"\.sgpr_spill_count:\s*(\d+)", "sgpr")):
        for m in re_mod.finditer(pat, amdgcn):
            cnt = int(m.group(1))
            if cnt > 0:
                n_spills = max(n_spills, cnt)
                issues.append(f"amdgcn_{name}_spill_count={cnt}")
    return n_spills, issues
def scan_kernel_spills(compiled: Any) -> tuple[int, list[str]]:
    """Return `(spill_count, issues)` inspecting `n_spills`, AMDGCN, PTX, and zebin `.ze_info`."""
    import re as _re
    issues: list[str] = []
    n_spills = int(getattr(getattr(compiled, "metadata", None), "n_spills", getattr(compiled, "n_spills", 0)) or 0)
    if n_spills > 0:
        issues.append(f"n_spills={n_spills}")
    asm = getattr(compiled, "asm", {}) or {}
    if isinstance(asm.get("amdgcn"), str):
        n_spills = max(n_spills, (a := _scan_amdgcn_spills(asm["amdgcn"], _re))[0])
        issues.extend(a[1])
    if isinstance(asm.get("ptx"), str):
        ptx_body = "\n".join(line for line in asm["ptx"].splitlines() if not _re.match(r"\.(?:file|loc)\b", line.lstrip()))
        if _re.search(r"(?:^|[\s,;])\.local\b|\b(?:st|ld)\.local\b", ptx_body):
            n_spills = max(n_spills, 1)
            issues.append("ptx_local_memory_spill")
    if (ze := scan_zebin_spills(asm))[0] > 0:
        n_spills = max(n_spills, ze[0])
        issues.extend(ze[1])
    return n_spills, issues
class StepAdvance(NamedTuple):
    """Result of `advance_step_and_validate_lr` (shared zero-eager launcher helper)."""
    ok: bool
    use_cap: bool
    lr_f: float
    lr_t: torch.Tensor | None
    step_dev: torch.Tensor | None
    lr_sc_dev: torch.Tensor | None
    valid_step_dev: torch.Tensor | None
    step_int: int
    is_first: bool
    inv_bc1: float
    bc1: float
    inv_sqrt_bc2: float
def _advance_step_capturable(
    st: dict[str, Any], lr: float | torch.Tensor, dev: torch.device,
    lr_scale: torch.Tensor | None, step_t: torch.Tensor | None, strict_step_t: bool,
) -> StepAdvance:
    st_step = st.get("step") if step_t is None else step_t
    if strict_step_t:
        if not isinstance(st_step, torch.Tensor) or st_step.dtype != torch.int64 or st_step.device != dev or st_step.ndim != 0:
            raise ValueError("Capturable launch requires 0-D int64 step_t on param device.")
    elif not isinstance(st_step, torch.Tensor):
        st_step = torch.tensor(int(st_step or 0), dtype=torch.int64, device=dev)
        if step_t is None:
            st["step"] = st_step
    elif st_step.device != dev or st_step.dtype != torch.int64 or st_step.ndim != 0:
        st_step = st_step.to(device=dev, dtype=torch.int64).reshape(())
        if step_t is None:
            st["step"] = st_step
    lr_t = lr.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(lr, torch.Tensor) else torch.full((), float(lr), dtype=torch.float32, device=dev)
    ok_lr = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t < FP32_MAX)
    lrs_d = unwrap_local(lr_scale).to(device=dev, dtype=torch.float32).reshape(()) if lr_scale is not None else None
    if lrs_d is not None:
        ok_lr = ok_lr & torch.isfinite(lrs_d) & (lrs_d > 0.0) & (lrs_d < FP32_MAX) & torch.isfinite(lr_t * lrs_d) & ((lr_t * lrs_d) >= 0.0) & ((lr_t * lrs_d).abs() < FP32_MAX)
    st_step.add_(ok_lr.to(dtype=st_step.dtype))
    return StepAdvance(True, True, 0.0 if isinstance(lr, torch.Tensor) else float(lr), lr_t, st_step, lrs_d, ok_lr, 0, False, 1.0, 1.0, 1.0)
def advance_step_and_validate_lr(
    st: dict[str, Any], *, lr: float | torch.Tensor, beta1: float, beta2: float,
    dev: torch.device, lr_scale: torch.Tensor | None = None, capturable: bool = False,
    step_t: torch.Tensor | None = None, step_counter: int | None = None,
    is_first_step: bool | None = None, strict_step_t: bool = False,
) -> StepAdvance:
    """Validate `lr`/`lr_scale` and advance step counter in capturable or eager mode."""
    if not isinstance(lr, torch.Tensor) and not (math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX):
        return StepAdvance(False, bool(capturable), 0.0, None, None, None, None, 0, False, 1.0, 1.0, 1.0)
    if capturable or step_t is not None or lr_scale is not None or isinstance(lr, torch.Tensor) or is_xla_device(dev):
        return _advance_step_capturable(st, lr, dev, lr_scale, step_t, strict_step_t)
    prev = (int(st_v.item()) if isinstance((st_v := st.get("step", 0)), torch.Tensor) else int(st_v)) if step_counter is None else (int(step_counter) - 1)
    step_next = prev + 1 if step_counter is None else int(step_counter)
    st["step"] = step_next
    bc1 = max(1.0 - (float(beta1) ** step_next), 1e-30)
    return StepAdvance(True, False, float(lr), None, None, None, None, step_next, (prev == 0) if is_first_step is None else bool(is_first_step), 1.0 / bc1, bc1, 1.0 / (max(1.0 - (float(beta2) ** step_next), 1e-30) ** 0.5))
def prepare_triton_launch_env(
    device: torch.device | str, *, kernel_fn: Any, blocks_per_program: int | None = None,
    use_mt_bpp: bool = False, use_l1_lut: bool = True, m_codebook: str = "nf4",
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, available: bool | None = None,
    launch_kwargs_fn: Any | None = None, l1_tables_fn: Any | None = None,
    profile_fn: Any | None = None,
) -> tuple[BackendProfile, int, bool, str, torch.Tensor, torch.Tensor, dict[str, Any], int]:  # fmt: skip
    """Resolve profile, L1 tables, launch kwargs, and codebook id for Triton launchers."""
    prof = resolve_backend_profile(device) if profile_fn is None else profile_fn(device)
    base_bpp = prof.blocks_per_program_mt if use_mt_bpp else prof.blocks_per_program
    eff_bpp = base_bpp if blocks_per_program is None else max(1, int(blocks_per_program))
    eff_lut = bool(use_l1_lut and prof.use_l1_lut)
    if l1_tables_fn is None or l1_tables_fn is build_zipsr_v3_l1_tables:
        tbl_f32, tbl_u64 = build_zipsr_v3_l1_tables(device, m_codebook=m_codebook)
    else:
        try:
            _ps = inspect.signature(l1_tables_fn).parameters
            _takes_cb = "m_codebook" in _ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _ps.values())  # fmt: skip
        except (TypeError, ValueError):
            _takes_cb = False
        if _takes_cb:
            tbl_f32, tbl_u64 = l1_tables_fn(device, m_codebook=m_codebook)
        elif m_codebook == "nf4":
            tbl_f32, tbl_u64 = l1_tables_fn(device)
        else:
            raise TypeError(f"Custom l1_tables_fn must accept m_codebook for {m_codebook!r}.")
    lkw = (
        triton_launch_kwargs(device, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu, kernel_fn=kernel_fn, available=available)
        if (launch_kwargs_fn is None or launch_kwargs_fn is triton_launch_kwargs)
        else launch_kwargs_fn(device, num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu, kernel_fn=kernel_fn)
    )  # fmt: skip
    return prof, eff_bpp, eff_lut, prof.lut_cache_mod or ".ca", tbl_f32, tbl_u64, lkw, m_codebook_id(m_codebook)  # fmt: skip
