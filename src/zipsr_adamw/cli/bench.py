# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Anti-distortion optimizer microbenchmark CLI (`zipsr-bench`)."""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from .. import __version__
from ..core.primitives import get_device_module, is_triton_device, is_xpu_available
from ..runtime.host_dma import create_device_event

_MIN_WARMUP_MS = 100.0
_EMPTY_GPU_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "ZE_AFFINITY_MASK",
    "ONEAPI_DEVICE_SELECTOR",
)


def _env_disables_gpu() -> bool:
    for key in _EMPTY_GPU_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None and val.strip() == "":
            return True
    return False


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _parse_shape(raw: str) -> tuple[int, int]:
    parts = raw.lower().replace(" ", "").split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --size {raw!r}; expected ROWS x COLS (e.g. 256x256).")
    rows, cols = int(parts[0]), int(parts[1])
    if rows < 1 or cols < 1:
        raise ValueError(f"Matrix dimensions must be >= 1, got {rows}x{cols}.")
    return rows, cols


def _host_rss_peak_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss * 1024 if sys.platform != "darwin" else rss


def _resolve_bench_device(
    *,
    cpu_only: bool,
    cuda_available: bool | None = None,
    xpu_available: bool | None = None,
    env_disabled: bool | None = None,
) -> tuple[torch.device, bool]:
    disabled = _env_disables_gpu() if env_disabled is None else bool(env_disabled)
    if cpu_only or disabled:
        return torch.device("cpu"), False
    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    if has_cuda:
        return torch.device("cuda:0"), True
    has_xpu = is_xpu_available() if xpu_available is None else bool(xpu_available)
    if has_xpu:
        dev = torch.device("xpu:0")
        return dev, is_triton_device(dev)
    return torch.device("cpu"), False


def _vram_metrics(device: torch.device, *, mod: Any = None) -> dict[str, int | str | None]:
    dev_mod = mod
    if dev_mod is None:
        if device.type == "cuda" and torch.cuda.is_available():
            dev_mod = torch.cuda
        elif device.type == "xpu" and is_xpu_available():
            dev_mod = get_device_module(device)
    if dev_mod is not None:
        reason = (
            "not_queried_without_nvml_or_rocmsmi"
            if device.type == "cuda"
            else "not_queried_without_xpu_telemetry"
        )
        return {
            "peak_allocated_bytes": int(dev_mod.max_memory_allocated(device)),
            "peak_reserved_bytes": int(dev_mod.max_memory_reserved(device)),
            "driver_peak_bytes": None,
            "driver_peak_null_reason": reason,
            "host_rss_peak_bytes": _host_rss_peak_bytes(),
        }
    return {
        "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0,
        "driver_peak_bytes": None,
        "driver_peak_null_reason": "cpu_only_mode",
        "host_rss_peak_bytes": _host_rss_peak_bytes(),
    }


def _time_iterations(
    step_fn: Callable[[], None],
    *,
    device: torch.device,
    warmup_ms: float,
    iters: int,
    l2_flush: bool,
) -> list[float]:
    is_accel = device.type in ("cuda", "xpu")
    dev_mod = get_device_module(device) if is_accel else None
    flush_buf = (
        torch.empty((8 * 1024 * 1024,), dtype=torch.int32, device=device)
        if (l2_flush and is_accel)
        else None
    )
    t_start = time.perf_counter_ns()
    while (time.perf_counter_ns() - t_start) * 1e-6 < warmup_ms:
        step_fn()
    if dev_mod is not None:
        dev_mod.synchronize(device)
        dev_mod.reset_peak_memory_stats(device)

    samples_ms: list[float] = []
    for _ in range(iters):
        if flush_buf is not None and dev_mod is not None:
            flush_buf.zero_()
            dev_mod.synchronize(device)
        if dev_mod is not None:
            ev0 = create_device_event(device, enable_timing=True)
            ev1 = create_device_event(device, enable_timing=True)
            ev0.record()
            step_fn()
            ev1.record()
            dev_mod.synchronize(device)
            samples_ms.append(float(ev0.elapsed_time(ev1)))
        else:
            t0 = time.perf_counter_ns()
            step_fn()
            samples_ms.append(float((time.perf_counter_ns() - t0) * 1e-6))
    return sorted(samples_ms)


def _measure_zipsr_arm(
    rows: int,
    cols: int,
    *,
    mode: str,
    device: torch.device,
    warmup_ms: float,
    iters: int,
    l2_flush: bool,
    use_triton: bool,
) -> dict[str, Any]:
    from ..optim import ZipSRAdamW

    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn((rows, cols), dtype=torch.bfloat16, device=device) * 0.02)
    g = torch.randn((rows, cols), dtype=torch.bfloat16, device=device) * 0.01
    opt = ZipSRAdamW(
        [w],
        lr=1e-4,
        mode=mode,
        use_triton=use_triton,
        warn_untagged_params=False,
    )

    def _run_step() -> None:
        w.grad = g
        opt.step()

    samples = _time_iterations(_run_step, device=device, warmup_ms=warmup_ms, iters=iters, l2_flush=l2_flush)
    n_el = rows * cols
    state_bpp = 3.0625 - 2.0 if mode == "bf16_sr_noeco" else 4.0625 - 2.0
    if mode == "bf16_sr_noeco" and n_el % 128 == 0:
        state_bpp = 136.0 / 128.0
    elif mode == "bf16_int8_kahan" and n_el % 128 == 0:
        state_bpp = 264.0 / 128.0
    row = {
        "arm": f"zipsr_{mode}",
        "compiled": False,
        "weight_dtype": "bfloat16",
        "master_weight_bytes_per_param": 0.0,
        "optimizer_state_bytes_per_param": round(state_bpp, 6),
        "step_ms_p20": round(_percentile(samples, 20.0), 4),
        "step_ms_p50": round(_percentile(samples, 50.0), 4),
        "step_ms_p80": round(_percentile(samples, 80.0), 4),
        "step_ms_p90": round(_percentile(samples, 90.0), 4),
    }
    row.update(_vram_metrics(device))
    return row


def _format_markdown(report: dict[str, Any]) -> str:
    header = (
        "| Arm | Compiled | Dtype | Master B/p | State B/p | p50 (ms) | p90 (ms) | "
        "Peak Alloc (B) | Peak Resv (B) | RSS Peak (B) | L2 Flush |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    )
    rows = [header]
    for res in report["results"]:
        rows.append(
            f"| {res['arm']} | {res['compiled']} | {res['weight_dtype']} | "
            f"{res['master_weight_bytes_per_param']:.2f} | {res['optimizer_state_bytes_per_param']:.4f} | "
            f"{res['step_ms_p50']:.4f} | {res['step_ms_p90']:.4f} | "
            f"{res['peak_allocated_bytes']} | {res['peak_reserved_bytes']} | "
            f"{res['host_rss_peak_bytes']} | {report['l2_flush']} |"
        )
    return "\n".join(rows)


def run_bench(
    *,
    size: tuple[int, int] = (256, 256),
    mode: str = "bf16_sr_noeco",
    warmup_ms: float = 150.0,
    iters: int = 30,
    l2_flush: bool = False,
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Run anti-distortion ZipSR optimizer microbenchmark and return structured report."""
    if warmup_ms < _MIN_WARMUP_MS:
        raise ValueError(f"--warmup-ms must be >= {_MIN_WARMUP_MS:.0f}, got {warmup_ms}.")
    if iters < 1:
        raise ValueError(f"--iters must be >= 1, got {iters}.")
    device, use_triton = _resolve_bench_device(cpu_only=cpu_only)
    arm_row = _measure_zipsr_arm(
        size[0],
        size[1],
        mode=mode,
        device=device,
        warmup_ms=float(warmup_ms),
        iters=int(iters),
        l2_flush=bool(l2_flush),
        use_triton=use_triton,
    )
    return {
        "schema_version": "1.0",
        "command": "zipsr-bench",
        "zipsr_version": __version__,
        "ok": True,
        "status": "pass",
        "findings": [],
        "capabilities": {
            "device_type": device.type,
            "use_triton": use_triton,
            "l2_flush_supported": device.type in ("cuda", "xpu"),
        },
        "size": [int(size[0]), int(size[1])],
        "warmup_ms": float(warmup_ms),
        "iters": int(iters),
        "l2_flush": bool(l2_flush),
        "peak_allocated_bytes": arm_row["peak_allocated_bytes"],
        "peak_reserved_bytes": arm_row["peak_reserved_bytes"],
        "driver_peak_bytes": arm_row["driver_peak_bytes"],
        "driver_peak_null_reason": arm_row["driver_peak_null_reason"],
        "host_rss_peak_bytes": arm_row["host_rss_peak_bytes"],
        "results": [arm_row],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-bench",
        description="Anti-distortion microbenchmark for ZipSR-AdamW with 4-metric VRAM reporting.",
    )
    parser.add_argument("--size", default="256x256", help="Matrix shape ROWSxCOLS (default: 256x256).")
    parser.add_argument("--mode", default="bf16_sr_noeco", help="ZipSR weight/state mode.")
    parser.add_argument("--warmup-ms", type=float, default=150.0, help="Warmup duration in ms (>= 100).")
    parser.add_argument("--iters", type=int, default=30, help="Timed iteration count (default: 30).")
    flush_grp = parser.add_mutually_exclusive_group()
    flush_grp.add_argument("--l2-flush", dest="l2_flush", action="store_true", help="Flush L2 before each iter.")
    flush_grp.add_argument("--no-l2-flush", dest="l2_flush", action="store_false", help="Disable L2 flush.")
    parser.set_defaults(l2_flush=False)
    parser.add_argument("--cpu-only", action="store_true", help="Benchmark on CPU without probing GPUs.")
    parser.add_argument("--json", action="store_true", help="Emit strict RFC 8259 JSON to stdout.")
    parser.add_argument("--markdown", action="store_true", help="Emit a PR-ready Markdown table.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        shape = _parse_shape(args.size)
        if float(args.warmup_ms) < _MIN_WARMUP_MS:
            raise ValueError(f"--warmup-ms must be >= {_MIN_WARMUP_MS:.0f}, got {args.warmup_ms}.")
        report = run_bench(
            size=shape,
            mode=args.mode,
            warmup_ms=float(args.warmup_ms),
            iters=int(args.iters),
            l2_flush=bool(args.l2_flush),
            cpu_only=bool(args.cpu_only),
        )
    except ValueError as exc:
        print(f"zipsr-bench error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        if args.markdown:
            print(_format_markdown(report), file=sys.stderr)
    elif args.markdown:
        print(_format_markdown(report))
    else:
        r0 = report["results"][0]
        print(
            f"arm={r0['arm']} p50={r0['step_ms_p50']:.4f}ms p90={r0['step_ms_p90']:.4f}ms "
            f"l2_flush={report['l2_flush']} rss_peak={report['host_rss_peak_bytes']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
