# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-JSON environment diagnostics CLI (`zipsr-doctor`)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import traceback
from collections.abc import Sequence
from typing import Any

import torch

from .. import __version__
from ..core.primitives import is_xpu_available, is_xpu_bf16_supported

_CUDA_ENV_KEYS = ("CUDA_VISIBLE_DEVICES",)
_ROCM_ENV_KEYS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
_XPU_ENV_KEYS = ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR")
_EMPTY_GPU_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "ZE_AFFINITY_MASK",
    "ONEAPI_DEVICE_SELECTOR",
)
_UNSET: Any = object()


def _finding(code: str, severity: str, detail: str, remediation: str) -> dict[str, str]:
    return {
        "code": code,
        "severity": severity,
        "detail": detail,
        "remediation": remediation,
    }


def _env_disables_gpu(backend_kind: str | None = None) -> bool:
    if backend_kind == "xpu":
        keys: tuple[str, ...] = _XPU_ENV_KEYS
    elif backend_kind == "cuda":
        keys = _CUDA_ENV_KEYS
    elif backend_kind == "rocm":
        keys = _ROCM_ENV_KEYS
    else:
        keys = _EMPTY_GPU_ENV_KEYS
    for key in keys:
        val = os.environ.get(key)
        if val is not None and val.strip() == "":
            return True
    return False


_TRITON_DIST_NAMES_DEFAULT: tuple[str, ...] = (
    "triton",
    "pytorch-triton-xpu",
    "intel-xpu-backend-for-triton",
    "triton-xpu",
    "pytorch-triton-rocm",
)
_TRITON_DIST_NAMES_XPU: tuple[str, ...] = (
    "pytorch-triton-xpu",
    "intel-xpu-backend-for-triton",
    "triton-xpu",
    "triton",
    "pytorch-triton-rocm",
)


def _lookup_triton_dist_version(names: tuple[str, ...]) -> tuple[str | None, str | None]:
    try:
        import importlib.metadata as meta
    except Exception:
        return None, None
    for dist_name in names:
        try:
            return str(meta.version(dist_name)), dist_name
        except meta.PackageNotFoundError:
            continue
        except Exception:
            return None, None
    return None, None


def _probe_triton_meta(backend_kind: str = "cpu") -> tuple[bool, str | None, str | None]:
    names = _TRITON_DIST_NAMES_XPU if backend_kind == "xpu" else _TRITON_DIST_NAMES_DEFAULT
    ver, dist_name = _lookup_triton_dist_version(names)
    if ver is not None:
        return True, ver, dist_name
    try:
        import importlib.util

        if importlib.util.find_spec("triton") is not None:
            return True, None, None
    except Exception:
        pass
    return False, None, None


def _parse_torch_pair(version_str: str) -> tuple[int, int]:
    base = version_str.split("+", 1)[0].split("-", 1)[0]
    parts = base.split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return 0, 0


def _detect_backend(
    *,
    hip_version: Any = _UNSET,
    cuda_version: Any = _UNSET,
    xpu_available: bool | None = None,
    cpu_only: bool = False,
) -> tuple[str, str | None, list[dict[str, str]]]:
    hip_ver = getattr(torch.version, "hip", None) if hip_version is _UNSET else hip_version
    cuda_ver = getattr(torch.version, "cuda", None) if cuda_version is _UNSET else cuda_version
    if hip_ver is not None:
        return "rocm", str(hip_ver), [
            _finding(
                "TE_HIP_GUARD",
                "info",
                "ROCm/HIP build detected; NVIDIA TransformerEngine/Blackwell paths remain guarded.",
                "Use native ROCm Triton or reference paths instead of CUDA sm_10x/sm_12x routes.",
            )
        ]
    if cuda_ver is not None:
        return "cuda", str(cuda_ver), []
    probe_xpu = (not cpu_only and is_xpu_available()) if xpu_available is None else bool(xpu_available)
    if probe_xpu:
        xpu_ver = getattr(torch.version, "xpu", None)
        return "xpu", (str(xpu_ver) if xpu_ver is not None else "xpu"), [
            _finding(
                "XPU_BACKEND_DETECTED",
                "info",
                "Intel XPU build detected; CUDA/Blackwell and ROCm paths remain guarded.",
                "Install python3.10-dev, driver-matched intel-ocloc, and oneCCL (xccl) for native Triton-XPU.",
            )
        ]
    return "cpu", None, []


def _collect_environment(*, cpu_only: bool = False) -> tuple[dict[str, Any], list[dict[str, str]]]:
    backend_kind, accel_ver, findings = _detect_backend(cpu_only=cpu_only)
    triton_ok, triton_ver, triton_pkg = _probe_triton_meta(backend_kind)
    torch_ver = str(torch.__version__)
    if _parse_torch_pair(torch_ver) < (2, 4):
        findings.append(
            _finding(
                "TORCH_VERSION_LOW",
                "fail",
                f"Detected torch {torch_ver}, below minimum 2.4.",
                "Upgrade PyTorch to >= 2.4.",
            )
        )
    if not triton_ok:
        findings.append(
            _finding(
                "TRITON_MISSING",
                "warn",
                "Optional Triton package not detected; eager CPU/fallback path remains active.",
                "On Linux x86_64 CUDA install zipsr-adamw[triton]; keep bundled Triton on ROCm.",
            )
        )
    env_info = {
        "python_version": platform.python_version(),
        "torch_version": torch_ver,
        "triton_version": triton_ver,
        "triton_package": triton_pkg,
        "triton_available": bool(triton_ok),
        "backend_kind": backend_kind,
        "cuda_or_hip_version": accel_ver,
        "ze_affinity_mask_set": bool(os.environ.get("ZE_AFFINITY_MASK")),
        "oneapi_device_selector_set": bool(os.environ.get("ONEAPI_DEVICE_SELECTOR")),
        "os_system": platform.system(),
        "machine": platform.machine(),
    }
    return env_info, findings


def _build_sm75_finding(cap: tuple[int, int]) -> list[dict[str, str]]:
    if cap != (7, 5):
        return []
    return [
        _finding(
            "SM75_THROUGHPUT_NOTE",
            "info",
            "Turing sm_75 (T4) lacks hardware BF16 Tensor Cores and uses PCIe paging; "
            "expect 2.3x-4.8x slower step time vs QLoRA in exchange for full-parameter precision and 2x decode speedup.",
            "Use sm_80+ for peak BF16 throughput, or keep sm_75 for full-parameter precision-critical fine-tuning.",
        )
    ]


def _classify_gpu_arch(idx: int, props: Any, is_hip: bool) -> tuple[str, str, bool, str, list[dict[str, str]]]:
    if is_hip:
        gcn = str(getattr(props, "gcnArchName", "") or "unknown").split(":")[0]
        return "rocm_amd", gcn, False, "unsupported_rocm", [
            _finding(
                "ROCM_CAPABILITY_GUARD",
                "info",
                f"Device {idx} uses AMD architecture {gcn}; Blackwell sm_10x/sm_12x checks skipped.",
                "Keep NV_NOFTZ_PTX disabled on ROCm builds.",
            )
        ]
    maj, minr = torch.cuda.get_device_capability(idx)
    route = "tcgen05_tmem" if maj == 10 else ("mma_sync_mxf8f6f4" if maj == 12 else "unsupported")
    return "cuda_nvidia", f"sm_{maj}{minr}", maj >= 10, route, _build_sm75_finding((maj, minr))


def _probe_single_gpu(idx: int, is_hip: bool) -> tuple[dict[str, Any], list[dict[str, str]]]:
    props = torch.cuda.get_device_properties(idx)
    arch_family, cap_str, cvt_rs, mxfp8_route, findings = _classify_gpu_arch(idx, props, is_hip)
    dev_rec = {
        "index": idx,
        "arch_family": arch_family,
        "capability": cap_str,
        "total_vram_bytes": int(getattr(props, "total_memory", 0)),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if hasattr(torch.cuda, "is_bf16_supported") else False,
        "cvt_rs_bf16x2_supported": cvt_rs,
        "mxfp8_route": mxfp8_route,
        "allow_tf32": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        "cudagraph_capture_ok": None,
    }
    return dev_rec, findings


def _classify_xpu_arch(
    idx: int, cap: Any, props: Any = None
) -> tuple[str, str, bool, str, list[dict[str, str]]]:
    if isinstance(cap, dict):
        raw = cap.get("arch") or cap.get("architecture") or cap.get("name") or getattr(props, "name", "")
        cap_str = str(raw or "xpu_unknown")
    elif isinstance(cap, (tuple, list)) and len(cap) >= 2:
        cap_str = f"xpu_{int(cap[0])}_{int(cap[1])}"
    elif isinstance(cap, str) and cap.strip():
        cap_str = cap.strip()
    else:
        cap_str = str(getattr(props, "name", "") or "xpu_unknown")
    return "xpu_intel", cap_str, False, "unsupported_xpu", [
        _finding(
            "XPU_CAPABILITY_GUARD",
            "info",
            f"Device {idx} uses Intel XPU ({cap_str}); Blackwell sm_10x/sm_12x checks skipped.",
            "Keep NV_NOFTZ_PTX disabled and verify SPIR-V non-FTZ invariants.",
        )
    ]


def _probe_single_xpu(
    idx: int,
    *,
    cap: Any = _UNSET,
    props: Any = _UNSET,
    bf16_supported: bool | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    eff_props = torch.xpu.get_device_properties(idx) if props is _UNSET else props
    if cap is _UNSET:
        try:
            eff_cap = torch.xpu.get_device_capability(idx)
        except Exception:
            eff_cap = None
    else:
        eff_cap = cap
    eff_bf16 = is_xpu_bf16_supported(f"xpu:{idx}") if bf16_supported is None else bool(bf16_supported)
    arch_family, cap_str, cvt_rs, mxfp8_route, findings = _classify_xpu_arch(idx, eff_cap, eff_props)
    dev_rec = {
        "index": idx,
        "arch_family": arch_family,
        "capability": cap_str,
        "total_vram_bytes": int(getattr(eff_props, "total_memory", 0)),
        "bf16_supported": eff_bf16,
        "cvt_rs_bf16x2_supported": cvt_rs,
        "mxfp8_route": mxfp8_route,
        "allow_tf32": False,
        "cudagraph_capture_ok": None,
    }
    return dev_rec, findings


def _probe_devices(
    cpu_only: bool,
    *,
    backend_kind: str | None = None,
    xpu_probe_entries: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if cpu_only:
        return [], []
    if xpu_probe_entries is not None:
        if _env_disables_gpu("xpu"):
            return [], []
        devices: list[dict[str, Any]] = []
        findings: list[dict[str, str]] = []
        for idx, entry in enumerate(xpu_probe_entries):
            rec, dev_findings = _probe_single_xpu(
                idx,
                cap=entry.get("cap"),
                props=entry.get("props"),
                bf16_supported=entry.get("bf16_supported"),
            )
            devices.append(rec)
            findings.extend(dev_findings)
        return devices, findings
    is_hip = getattr(torch.version, "hip", None) is not None
    if backend_kind != "xpu" and not _env_disables_gpu("rocm" if is_hip else "cuda") and torch.cuda.is_available():
        count = int(torch.cuda.device_count())
        devices, findings = [], []
        for idx in range(count):
            rec, dev_findings = _probe_single_gpu(idx, is_hip)
            devices.append(rec)
            findings.extend(dev_findings)
        return devices, findings
    if backend_kind not in ("cuda", "rocm") and not _env_disables_gpu("xpu") and is_xpu_available():
        count = int(torch.xpu.device_count())
        devices, findings = [], []
        for idx in range(count):
            rec, dev_findings = _probe_single_xpu(idx)
            devices.append(rec)
            findings.extend(dev_findings)
        return devices, findings
    return [], []


def _format_smoke_exc_location(exc: BaseException) -> str:
    try:
        frames = traceback.extract_tb(exc.__traceback__)
        if not frames:
            return ""
        frame = frames[-1]
        base = os.path.basename(frame.filename) or "unknown"
        return f"{base}:{frame.lineno} ({frame.name})"
    except Exception:
        return ""


def _run_cpu_smoke_step() -> tuple[bool, list[dict[str, str]]]:
    try:
        from ..optim import ZipSRAdamW

        gen = torch.Generator(device="cpu").manual_seed(0)
        weight = torch.nn.Parameter(
            torch.randn((10, 10), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        )
        opt = ZipSRAdamW(
            [weight],
            lr=1e-3,
            mode="bf16_sr_noeco",
            min_numel=64,
            use_triton=False,
            warn_untagged_params=False,
        )
        weight.grad = torch.full_like(weight, 0.01)
        opt.step()
        if not bool(torch.isfinite(weight).all()):
            raise RuntimeError("Non-finite weight after CPU smoke step.")
        return True, []
    except Exception as exc:
        loc = _format_smoke_exc_location(exc)
        detail = (
            f"CPU ZipSRAdamW smoke step failed: {type(exc).__name__} at {loc}."
            if loc
            else f"CPU ZipSRAdamW smoke step failed: {type(exc).__name__}."
        )
        return False, [
            _finding(
                "SMOKE_STEP_FAIL",
                "fail",
                detail,
                "Inspect installation integrity and PyTorch CPU compatibility.",
            )
        ]


def _check_xpu_runtime_toolchain(
    *, backend_kind: str, check_xpu: bool,
) -> tuple[dict[str, Any] | None, list[dict[str, str]]]:
    if not check_xpu and backend_kind != "xpu":
        return None, []
    from ..kernels.backend import probe_xpu_triton_runtime
    info = probe_xpu_triton_runtime()
    if info["ready"]:
        return info, [_finding(
            "XPU_TRITON_READY", "info",
            f"XPU Triton runtime toolchain PASS (Python.h, C compiler, ocloc {info.get('ocloc_version') or 'ok'}).",
            "Native Triton-XPU compilation prerequisites are satisfied.",
        )]
    gen_native = os.environ.get("TRITON_XPU_GEN_NATIVE_CODE", "").strip() == "1"
    out: list[dict[str, str]] = []
    if not info.get("python_h_ok"):
        out.append(_finding(
            "XPU_PYTHON_H_MISSING", "warn",
            "Python.h header missing; triton-xpu silently falls back to eager (197.9x slowdown risk).",
            "Install python3.10-dev (or matching python3-dev).",
        ))
    if not info.get("c_compiler_ok"):
        out.append(_finding(
            "XPU_CC_MISSING", "warn",
            "C compiler (cc/gcc) missing; Triton-XPU cannot compile launcher stubs.",
            "Install build-essential or set CC to a valid host C compiler.",
        ))
    if not info.get("ocloc_ok"):
        out.append(_finding(
            "XPU_OCLOC_MISSING", "fail" if gen_native else "warn",
            f"intel-ocloc (>= 25.18 series) missing or mismatched (detected={info.get('ocloc_version') or 'none'}).",
            "Install driver-matched intel-ocloc (>= 25.18 series) for .zebin native codegen.",
        ))
    if info.get("driver_init_checked") and not info.get("driver_init_ok"):
        out.append(_finding(
            "XPU_TRITON_DRIVER_INIT_FAIL", "warn",
            f"Triton-XPU driver initialization failed ({info.get('driver_init_error') or 'unavailable'}).",
            "Verify Level-Zero runtime, oneAPI libraries, and pytorch-triton-xpu (or intel-xpu-backend-for-triton).",
        ))
    out.append(_finding(
        "XPU_TRITON_MISSING_TOOLCHAIN", "warn",
        f"Missing XPU Triton toolchain items: {', '.join(info['missing'])}; missing Python.h causes silent eager fallback (197.9x slowdown risk).",
        "Install python3.10-dev, cc/gcc, and driver-matched intel-ocloc (>= 25.18 series); set ZIPSR_XPU_TRITON_STRICT=1 or ZIPSR_TRITON_FAIL_FAST=1 to fail fast.",
    ))
    return info, out


def _build_doctor_report(
    env_info: dict[str, Any],
    findings: list[dict[str, str]],
    devices: list[dict[str, Any]],
    smoke_ok: bool,
    cpu_only: bool,
    xpu_rt: dict[str, Any] | None,
) -> dict[str, Any]:
    severities = {f["severity"] for f in findings}
    status, ok = ("fail", False) if "fail" in severities else (("warn", True) if "warn" in severities else ("pass", True))
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "command": "zipsr-doctor",
        "zipsr_version": __version__,
        "ok": ok,
        "status": status,
        "findings": findings,
        "capabilities": {
            "cpu_only_mode": bool(cpu_only or _env_disables_gpu(str(env_info["backend_kind"]))),
            "triton_available": bool(env_info["triton_available"]),
            "gpu_count": len(devices),
            "bf16_cpu_smoke": bool(smoke_ok),
        },
        "environment": env_info,
        "devices": devices,
        "smoke_step_ok": bool(smoke_ok),
    }
    if xpu_rt is not None:
        report["xpu_triton_runtime"] = xpu_rt
    return report


def run_doctor(*, cpu_only: bool = False, check_xpu: bool = False) -> dict[str, Any]:
    """Run privacy-safe diagnostics and return the RFC 8259 JSON report dict."""
    env_info, findings = _collect_environment(cpu_only=cpu_only)
    devices, dev_findings = _probe_devices(cpu_only=cpu_only, backend_kind=str(env_info["backend_kind"]))
    findings.extend(dev_findings)
    xpu_rt: dict[str, Any] | None = None
    if check_xpu or env_info["backend_kind"] == "xpu":
        xpu_rt, xpu_findings = _check_xpu_runtime_toolchain(backend_kind=str(env_info["backend_kind"]), check_xpu=check_xpu)
        if xpu_rt is not None:
            xpu_rt["triton_package"] = env_info.get("triton_package")
        findings.extend(xpu_findings)
    smoke_ok, smoke_findings = _run_cpu_smoke_step()
    findings.extend(smoke_findings)
    return _build_doctor_report(env_info, findings, devices, smoke_ok, cpu_only, xpu_rt)


def _render_text(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        f"zipsr-doctor v{report['zipsr_version']} status={report['status']} ok={report['ok']}",
        f"backend={env['backend_kind']} torch={env['torch_version']} triton={env['triton_version']}",
        f"devices={len(report['devices'])} smoke_step_ok={report['smoke_step_ok']}",
    ]
    for item in report["findings"]:
        lines.append(f"[{item['severity'].upper()}] {item['code']}: {item['detail']}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-doctor",
        description="Inspect ZipSR-AdamW runtime compatibility without leaking host paths or env vars.",
    )
    parser.add_argument("--cpu-only", action="store_true", help="Never probe CUDA/ROCm devices.")
    parser.add_argument("--check-xpu", action="store_true", help="Probe Intel XPU Triton-XPU toolchain (Python.h, cc, ocloc 25.18).")
    parser.add_argument("--json", action="store_true", help="Emit strict JSON report to stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    report = run_doctor(cpu_only=bool(args.cpu_only), check_xpu=bool(args.check_xpu))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(_render_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
