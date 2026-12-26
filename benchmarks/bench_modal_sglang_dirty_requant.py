# Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).
"""Modal 60-second Blackwell (1x B200) A/B benchmark for DirtyQuant-RL (Job C).

Uses official prebuilt `lmsysorg/sglang` Blackwell containers — NEVER runs
`pip install sgl-kernel` (PyPI `sgl-kernel` is frozen at 0.3.21 and lacks modern
Blackwell sm_100 kernels; building from source on B200 takes 10-20 min and blows
the <= USD 2.00 budget).

Container image selection (verified 2026-12-26 against Docker Hub / Registry v2):
  - cu130 (default, CUDA >= 13.0): lmsysorg/sglang:v1.0.0-cu130-runtime
      (sglang-kernel==0.4.11, flashinfer_python==0.7.4, v1.0 WeightUpdater + alpha path)
  - cu129 (CUDA 12.9 host driver): lmsysorg/sglang:v0.5.19-cu129-runtime
      (sglang-kernel==0.4.6.post1, flashinfer_python==0.6.18)
  - cu128 (strict CUDA 12.8 fallback): lmsysorg/sglang:v0.5.3rc1-cu128-b200
      (CUDA 12.8.1 BUILD_TYPE=blackwell; note cu128 line stopped 2025-09-19 and lacks
       modern v1.0 WeightUpdater alpha hooks)
  - cu134 (host driver >= 610 only): lmsysorg/sglang:v1.0.1

Usage:
  # Zero-cost local CPU smoke test (validates A/B harness & JSON schema, USD 0.00):
  python3 benchmarks/bench_modal_sglang_dirty_requant.py --local-cpu-smoke

  # Paid Modal 1x B200 run (ONLY when operator explicitly approves <= USD 2.00):
  modal run benchmarks/bench_modal_sglang_dirty_requant.py --image-tier cu130
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import torch

from zipsr_adamw.sync.dirty_requant import (
    dirty_requant_mxfp8_inplace_,
    dirty_requant_nvfp4_inplace_,
    init_nvfp4_hysteresis_state,
    quantize_mxfp8_full_ref,
    quantize_nvfp4_full_ref,
    swizzle_128x4_5d_tensor,
)

PREBUILT_SGLANG_IMAGES: dict[str, str] = {
    "cu130": "lmsysorg/sglang:v1.0.0-cu130-runtime",
    "cu129": "lmsysorg/sglang:v0.5.19-cu129-runtime",
    "cu128": "lmsysorg/sglang:v0.5.3rc1-cu128-b200",
    "cu134": "lmsysorg/sglang:v1.0.1",
}

MAX_BENCH_SECONDS = 60.0
MODAL_B200_USD_PER_SEC = 0.002081
HARD_BUDGET_CAP_USD = 2.00


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_ab_benchmark(
    *,
    device_str: str = "cuda",
    m: int = 4096,
    k: int = 4096,
    flip_rate: float = 0.0076,
    steps: int = 40,
    max_seconds: float = MAX_BENCH_SECONDS,
    use_triton: bool = True,
) -> dict[str, Any]:
    """Compare Arm C0 (full requant + 5D swizzle) vs Arm C2 (DirtyQuant-RL in-place)."""
    if max_seconds > MAX_BENCH_SECONDS:
        raise ValueError(f"max_seconds={max_seconds} exceeds hard cap {MAX_BENCH_SECONDS}s")
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(20261226)
    w_base = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )

    q_mx, s_mx = quantize_mxfp8_full_ref(w_base)
    s_mx_swz = swizzle_128x4_5d_tensor(s_mx)

    hyst = init_nvfp4_hysteresis_state(
        w_base, headroom_factor=1.08, shrink_ratio=0.75, max_steps_without_refresh=20
    )
    q_fp4, s_fp4 = quantize_nvfp4_full_ref(w_base, hyst.weight_scale_2)
    s_fp4_swz = swizzle_128x4_5d_tensor(s_fp4)
    ws2_buf = torch.tensor([hyst.weight_scale_2], dtype=torch.float32, device=device)
    alpha_buf = torch.tensor([0.25 * hyst.weight_scale_2], dtype=torch.float32, device=device)

    n_flips = max(1, int(round(flip_rate * m * k)))
    w_cur = w_base.clone()
    flat_w = w_cur.view(-1)

    t_mx_full: list[float] = []
    t_mx_dirty: list[float] = []
    t_fp4_full: list[float] = []
    t_fp4_dirty: list[float] = []
    mx_skip_sum = 0.0
    fp4_skip_sum = 0.0

    t_wall0 = time.perf_counter()
    done_steps = 0
    for step in range(steps):
        if time.perf_counter() - t_wall0 >= max_seconds:
            break
        idx = torch.randint(0, m * k, (n_flips,), generator=gen, dtype=torch.int64).to(device)
        delta = (torch.randn((n_flips,), generator=gen, dtype=torch.float32) * 0.01).to(
            device=device, dtype=torch.bfloat16
        )
        flat_w[idx] = torch.clamp(
            flat_w[idx].to(torch.float32) + delta.to(torch.float32), -hyst.amax_ref, hyst.amax_ref
        ).to(torch.bfloat16)

        _sync_device(device)
        t0 = time.perf_counter()
        qf, sf = quantize_mxfp8_full_ref(w_cur)
        _ = swizzle_128x4_5d_tensor(sf)
        _sync_device(device)
        t_mx_full.append((time.perf_counter() - t0) * 1000.0)

        _sync_device(device)
        t0 = time.perf_counter()
        tel_mx = dirty_requant_mxfp8_inplace_(
            w_cur, idx, q_mx, s_mx_swz, layout_kind="flashinfer_128x4_5d", use_triton=use_triton
        )
        _sync_device(device)
        t_mx_dirty.append((time.perf_counter() - t0) * 1000.0)
        mx_skip_sum += tel_mx.clean_skip_ratio

        _sync_device(device)
        t0 = time.perf_counter()
        q4f, s4f = quantize_nvfp4_full_ref(w_cur, hyst.weight_scale_2)
        _ = swizzle_128x4_5d_tensor(s4f)
        _sync_device(device)
        t_fp4_full.append((time.perf_counter() - t0) * 1000.0)

        _sync_device(device)
        t0 = time.perf_counter()
        tel_fp4 = dirty_requant_nvfp4_inplace_(
            w_cur,
            idx,
            q_fp4,
            s_fp4_swz,
            hyst,
            layout_kind="flashinfer_128x4_5d",
            target_weight_scale_2=ws2_buf,
            target_alpha=alpha_buf,
            input_scale_2=0.25,
            use_triton=use_triton,
        )
        _sync_device(device)
        t_fp4_dirty.append((time.perf_counter() - t0) * 1000.0)
        fp4_skip_sum += tel_fp4.clean_skip_ratio
        done_steps = step + 1

    wall_s = time.perf_counter() - t_wall0
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0.0  # noqa: E731
    mx_full_ms, mx_dirty_ms = med(t_mx_full), med(t_mx_dirty)
    fp4_full_ms, fp4_dirty_ms = med(t_fp4_full), med(t_fp4_dirty)
    return {
        "schema": "dirtyquant_rl_ab_v1",
        "device": device_str,
        "shape": [m, k],
        "flip_rate": flip_rate,
        "steps_completed": done_steps,
        "wall_s": round(wall_s, 3),
        "mxfp8": {
            "arm_c0_full_ms": round(mx_full_ms, 3),
            "arm_c2_dirty_ms": round(mx_dirty_ms, 3),
            "speedup_c0_over_c2": round(mx_full_ms / max(mx_dirty_ms, 1e-6), 3),
            "mean_clean_skip_ratio": round(mx_skip_sum / max(1, done_steps), 4),
        },
        "nvfp4": {
            "arm_c0_full_ms": round(fp4_full_ms, 3),
            "arm_c2_dirty_ms": round(fp4_dirty_ms, 3),
            "speedup_c0_over_c2": round(fp4_full_ms / max(fp4_dirty_ms, 1e-6), 3),
            "mean_clean_skip_ratio": round(fp4_skip_sum / max(1, done_steps), 4),
            "full_fallback_count": hyst.full_fallback_count,
            "fallback_rate": round(hyst.full_fallback_count / max(1, done_steps), 4),
        },
        "sglang_prebuilt_images": PREBUILT_SGLANG_IMAGES,
        "no_pip_install_sgl_kernel": True,
    }


def _build_modal_app() -> Any:
    import modal  # type: ignore[import-not-found]

    tier = os.environ.get("ZIPSR_SGLANG_IMAGE_TIER", "cu130")
    if tier not in PREBUILT_SGLANG_IMAGES:
        raise ValueError(f"Unknown ZIPSR_SGLANG_IMAGE_TIER={tier!r}")
    image = modal.Image.from_registry(PREBUILT_SGLANG_IMAGES[tier]).add_local_python_source(
        "zipsr_adamw"
    )
    app = modal.App("zipsr-dirtyquant-rl-b200-ab")

    @app.function(gpu="B200", image=image, timeout=180)
    def run_b200_ab(m: int = 4096, k: int = 4096, steps: int = 40) -> dict[str, Any]:
        return run_ab_benchmark(
            device_str="cuda",
            m=m,
            k=k,
            steps=steps,
            max_seconds=MAX_BENCH_SECONDS,
            use_triton=True,
        )

    return app, run_b200_ab


def main() -> None:
    ap = argparse.ArgumentParser(description="DirtyQuant-RL 60s Blackwell A/B harness.")
    ap.add_argument("--local-cpu-smoke", action="store_true", help="Run USD 0.00 CPU smoke check.")
    ap.add_argument("--image-tier", choices=tuple(PREBUILT_SGLANG_IMAGES), default="cu130")
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--steps", type=int, default=5)
    args = ap.parse_args()
    if args.local_cpu_smoke:
        out = run_ab_benchmark(
            device_str="cpu",
            m=args.m,
            k=args.k,
            steps=args.steps,
            max_seconds=MAX_BENCH_SECONDS,
            use_triton=False,
        )
        out["selected_image"] = PREBUILT_SGLANG_IMAGES[args.image_tier]
        out["estimated_b200_150s_usd"] = round(150.0 * MODAL_B200_USD_PER_SEC, 2)
        print(json.dumps(out, indent=2))
        return
    raise SystemExit(
        "Refusing accidental Modal spend from plain python CLI. "
        "Pass --local-cpu-smoke for USD 0.00 verification, or invoke via `modal run` "
        f"with explicit operator budget approval (<= USD {HARD_BUDGET_CAP_USD:.2f})."
    )


if __name__ == "__main__":
    main()
