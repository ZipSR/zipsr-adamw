# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Modal Blackwell (1x B200) A/B benchmark for dirty-block MXFP8/NVFP4 requantization.

Uses top-level static Modal images with explicit `.entrypoint([])` and `.add_local_dir(...)`
pointing at `src/zipsr_adamw` (no PyPI or source installation of the kernel wheel).

Container image tiers (declared statically at import time so Modal selects cleanly):
  - cuda128_devel (default primary): nvidia/cuda:12.8.1-devel-ubuntu24.04 + Python 3.12 + cu128
  - cu130 (fallback): lmsysorg/sglang:v1.0.0-cu130-runtime
  - cu129 (fallback): lmsysorg/sglang:v0.5.19-cu129-runtime

Usage:
  # Local CPU smoke test (requires --contract or explicit --seed):
  python3 benchmarks/bench_modal_sglang_dirty_requant.py --local-cpu-smoke --contract <path>

  # Remote Modal 1x B200 run (gated by contract SHA16 and dual 16-hex signoff tokens):
  modal run benchmarks/bench_modal_sglang_dirty_requant.py \
    --image-tier cuda128_devel \
    --contract <path> \
    --dryrun-receipt-sha16 <16-hex> \
    --approval-signoff-sha16 <16-hex> \
    --output-json <out.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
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
from zipsr_adamw.sync.dirty_requant_layouts import (
    MXFP8_BLOCK_SIZE,
    NVFP4_BLOCK_SIZE,
    decode_block_ids,
    derive_dirty_block_ids,
    quantize_nvfp4_block16_ref,
    swizzle_128x4_flat_indices,
)
from zipsr_adamw.sync.dirty_requant_triton import (
    LAYOUT_FLASHINFER_5D,
    launch_dirty_requant_mxfp8_triton,
    launch_dirty_requant_nvfp4_triton,
    resolve_fp8_requant_cap,
    triton_dirty_requant_available,
)

try:
    import modal  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local environments without modal installed
    modal = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "zipsr_adamw"

MODAL_IMAGE_TIERS: dict[str, str] = {
    "cuda128_devel": "nvidia/cuda:12.8.1-devel-ubuntu24.04",
    "cu130": "lmsysorg/sglang:v1.0.0-cu130-runtime",
    "cu129": "lmsysorg/sglang:v0.5.19-cu129-runtime",
}

CONTRACT_REQUIRED_SHA16 = "af47f8e911f1a0e2"
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")

# Composite Modal pricing (1x B200 + 4 CPU cores + 32 GiB RAM, USD/s).
B200_USD_PER_SEC = 0.002081
CPU_CORE_USD_PER_SEC = 0.0000131
RAM_GIB_USD_PER_SEC = 0.00000222
MODAL_CPU_CORES = 4.0
MODAL_MEMORY_MIB = 32768
MODAL_TIMEOUT_S = 720
MODAL_RETRIES = 0
MODAL_MAX_CONTAINERS = 1
MODAL_SCALEDOWN_WINDOW_S = 2
BUDGET_CAP_USD = 2.0
COMPOSITE_USD_PER_SEC = (
    B200_USD_PER_SEC + MODAL_CPU_CORES * CPU_CORE_USD_PER_SEC + 32.0 * RAM_GIB_USD_PER_SEC
)

MAX_BENCH_SECONDS = 60.0
PRIMARY_SHAPE = (4096, 4096)
SECONDARY_MLP_SHAPES = ((4096, 14336), (14336, 4096))
PRIMARY_FLIP_RATE = 0.0076
SENSITIVITY_FLIP_RATES = (0.0025, 0.0076, 0.02)
PRIMARY_STEPS_PER_SEED = 40
WARMUP_STEPS = 5
CUDAGRAPH_REPLAY_STEPS = 20
NVFP4_FALLBACK_RATE_MAX = 0.05


def _sha16_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _load_contract(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Contract file not found: {path}")
    sha16 = _sha16_file(path)
    return json.loads(path.read_text(encoding="utf-8")), sha16


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_call_ms(device: torch.device, fn: Any) -> tuple[float, Any]:
    if device.type == "cuda":
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        out = fn()
        ev1.record()
        ev1.synchronize()
        return float(ev0.elapsed_time(ev1)), out
    t0 = time.perf_counter()
    out = fn()
    return (time.perf_counter() - t0) * 1000.0, out


def _find_ptxas_path() -> str | None:
    found = shutil.which("ptxas")
    if found:
        return found
    cuda_ptxas = Path("/usr/local/cuda/bin/ptxas")
    if cuda_ptxas.is_file():
        return str(cuda_ptxas)
    try:
        import triton  # type: ignore[import-not-found]

        bundled = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin" / "ptxas"
        if bundled.is_file():
            return str(bundled)
    except Exception:
        return None
    return None


def _collect_preflight(device_str: str, image_tier: str, image_ref: str) -> dict[str, Any]:
    triton_ver = ""
    try:
        import triton  # type: ignore[import-not-found]

        triton_ver = str(getattr(triton, "__version__", ""))
    except Exception:
        triton_ver = ""
    driver = ""
    cap: list[int] | None = None
    device_name = device_str
    mx_ok = False
    nv_ok = False
    triton_ok = triton_dirty_requant_available(device_str)
    if device_str == "cuda" and torch.cuda.is_available():
        try:
            smi = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if smi.returncode == 0:
                driver = smi.stdout.strip().splitlines()[0].strip() if smi.stdout.strip() else ""
        except Exception:
            driver = ""
        try:
            c0, c1 = torch.cuda.get_device_capability(0)
            cap = [int(c0), int(c1)]
        except Exception:
            cap = None
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except Exception:
            device_name = "cuda:0"
        mx_ok = bool(resolve_fp8_requant_cap("cuda", torch.float8_e4m3fn, "mxfp8")[0])
        nv_ok = bool(resolve_fp8_requant_cap("cuda", None, "nvfp4")[0])
    else:
        mx_ok = bool(resolve_fp8_requant_cap(device_str, torch.float8_e4m3fn, "mxfp8")[0])
        nv_ok = bool(resolve_fp8_requant_cap(device_str, None, "nvfp4")[0])
    return {
        "driver": driver,
        "cuda": str(torch.version.cuda or ""),
        "hip": str(getattr(torch.version, "hip", None) or ""),
        "pytorch": str(torch.__version__),
        "triton": triton_ver,
        "gcc": shutil.which("gcc"),
        "ptxas": _find_ptxas_path(),
        "compute_capability": cap,
        "device_name": device_name,
        "image_tier": image_tier,
        "image_ref": image_ref,
        "triton_dirty_requant_available": bool(triton_ok),
        "mxfp8_cap_ok": mx_ok,
        "nvfp4_cap_ok": nv_ok,
    }


def _verify_b200_preflight_or_abort(preflight: dict[str, Any]) -> None:
    reasons: list[str] = []
    if not torch.cuda.is_available():
        reasons.append("cuda_unavailable")
    if preflight.get("compute_capability") != [10, 0]:
        reasons.append(f"unexpected_cc:{preflight.get('compute_capability')}")
    if not preflight.get("gcc"):
        reasons.append("missing_gcc")
    if not preflight.get("ptxas"):
        reasons.append("missing_ptxas")
    if not preflight.get("triton_dirty_requant_available"):
        reasons.append("triton_unavailable")
    if not preflight.get("mxfp8_cap_ok"):
        reasons.append("mxfp8_cap_false")
    if not preflight.get("nvfp4_cap_ok"):
        reasons.append("nvfp4_cap_false")
    if reasons:
        diag = {
            "kill_switch": "KS-TM-PREFLIGHT-ABORT",
            "reasons": reasons,
            "preflight": preflight,
            "measurement_requests_sent": 0,
        }
        print(json.dumps(diag, indent=2), flush=True)
        raise SystemExit(2)


def _oob_zero_ok_128x4(scale_swz: torch.Tensor, m_rows: int, k_s: int) -> bool:
    nrb = (m_rows + 127) // 128
    ncb = (k_s + 3) // 4
    total = nrb * ncb * 512
    flat = scale_swz.view(-1).view(torch.uint8)
    if flat.numel() != total:
        return False
    if m_rows % 128 == 0 and k_s % 4 == 0:
        return True
    dev = flat.device
    r_grid, k_grid = torch.meshgrid(
        torch.arange(m_rows, device=dev, dtype=torch.int64),
        torch.arange(k_s, device=dev, dtype=torch.int64),
        indexing="ij",
    )
    b_zeros = torch.zeros_like(r_grid).reshape(-1)
    valid_phys = swizzle_128x4_flat_indices(
        b_zeros, r_grid.reshape(-1), k_grid.reshape(-1), m_rows, k_s
    )
    is_oob = torch.ones((total,), dtype=torch.bool, device=dev)
    is_oob[valid_phys] = False
    return bool((flat[is_oob] == 0).all().item())


def _run_unaligned_oob_probe(device: torch.device, seed: int, use_triton: bool) -> bool:
    m_p, k_p = 130, 160
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    w_p = (torch.randn((m_p, k_p), generator=gen, dtype=torch.float32) * 0.3).to(
        device=device, dtype=torch.bfloat16
    )
    q_mx, s_mx = quantize_mxfp8_full_ref(w_p)
    s_mx_swz = swizzle_128x4_5d_tensor(s_mx)
    hyst = init_nvfp4_hysteresis_state(w_p, headroom_factor=1.08, shrink_ratio=0.75)
    q_f4, s_f4 = quantize_nvfp4_full_ref(w_p, hyst.weight_scale_2)
    s_f4_swz = swizzle_128x4_5d_tensor(s_f4)
    idx = torch.tensor([0, 33, 129 * k_p + 159], dtype=torch.int64, device=device)
    w_p.view(-1)[idx] = torch.tensor([0.25, -0.25, 0.125], dtype=torch.bfloat16, device=device)
    dirty_requant_mxfp8_inplace_(
        w_p, idx, q_mx, s_mx_swz, layout_kind="flashinfer_128x4_5d", use_triton=use_triton
    )
    dirty_requant_nvfp4_inplace_(
        w_p, idx, q_f4, s_f4_swz, hyst, layout_kind="flashinfer_128x4_5d", use_triton=use_triton
    )
    mx_oob = _oob_zero_ok_128x4(s_mx_swz, m_p, k_p // MXFP8_BLOCK_SIZE)
    f4_oob = _oob_zero_ok_128x4(s_f4_swz, m_p, k_p // NVFP4_BLOCK_SIZE)
    return bool(mx_oob and f4_oob)


def _snapshot_ptrs(tensors: tuple[torch.Tensor, ...]) -> tuple[int, ...]:
    return tuple(int(t.data_ptr()) for t in tensors)


def _run_cudagraph_check(
    device: torch.device,
    m: int,
    k: int,
    seed: int,
    use_triton: bool,
) -> dict[str, Any]:
    if device.type != "cuda" or not use_triton:
        return {
            "cudagraph_replays_ok": 0,
            "cudagraph_fallback_seen": 0,
            "cudagraph_zero_ulp_ok": False,
            "cudagraph_note": "skipped_non_cuda_or_non_triton",
        }
    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    w_cur = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )
    q_mx, s_mx = quantize_mxfp8_full_ref(w_cur)
    s_mx_swz = swizzle_128x4_5d_tensor(s_mx)
    hyst = init_nvfp4_hysteresis_state(
        w_cur, headroom_factor=1.08, shrink_ratio=0.75, max_steps_without_refresh=20
    )
    q_f4, s_f4 = quantize_nvfp4_full_ref(w_cur, hyst.weight_scale_2)
    s_f4_swz = swizzle_128x4_5d_tensor(s_f4)
    ws2_buf = torch.tensor([hyst.weight_scale_2], dtype=torch.float32, device=device)
    alpha_buf = torch.tensor([0.25 * hyst.weight_scale_2], dtype=torch.float32, device=device)
    out_buf = torch.zeros((1,), dtype=torch.float32, device=device)
    ptrs0 = _snapshot_ptrs((q_mx, s_mx_swz, q_f4, s_f4_swz, ws2_buf, alpha_buf))

    def _consume() -> None:
        val = (
            (q_f4[:16, :16].to(torch.float32) * ws2_buf + alpha_buf).sum()
            + q_mx[:16, :16].to(torch.float32).sum()
            + s_mx_swz.view(-1)[:16].to(torch.float32).sum()
            + s_f4_swz.view(-1)[:16].to(torch.float32).sum()
        )
        out_buf.copy_(val.reshape(1))

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        for _ in range(3):
            _consume()
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _consume()

    replays_ok = 0
    zero_ulp_ok = True
    ptr_ok = True
    fb0 = hyst.full_fallback_count
    n_flips = max(1, int(round(0.0025 * m * k)))
    for step in range(CUDAGRAPH_REPLAY_STEPS):
        idx = torch.randint(0, m * k, (n_flips,), generator=gen, dtype=torch.int64).to(device)
        if step == CUDAGRAPH_REPLAY_STEPS // 2:
            spike_val = float(1.30 * max(hyst.amax_cap, 1.0))
            w_cur.view(-1)[idx[0]] = torch.tensor(spike_val, dtype=torch.bfloat16, device=device)
        else:
            delta = (torch.randn((n_flips,), generator=gen, dtype=torch.float32) * 0.005).to(
                device=device, dtype=torch.bfloat16
            )
            w_cur.view(-1)[idx] = torch.clamp(
                w_cur.view(-1)[idx].to(torch.float32) + delta.to(torch.float32),
                -hyst.amax_ref,
                hyst.amax_ref,
            ).to(torch.bfloat16)
        dirty_requant_mxfp8_inplace_(
            w_cur, idx, q_mx, s_mx_swz, layout_kind="flashinfer_128x4_5d", use_triton=True
        )
        dirty_requant_nvfp4_inplace_(
            w_cur,
            idx,
            q_f4,
            s_f4_swz,
            hyst,
            layout_kind="flashinfer_128x4_5d",
            target_weight_scale_2=ws2_buf,
            target_alpha=alpha_buf,
            input_scale_2=0.25,
            use_triton=True,
        )
        if _snapshot_ptrs((q_mx, s_mx_swz, q_f4, s_f4_swz, ws2_buf, alpha_buf)) != ptrs0:
            ptr_ok = False
            break
        graph.replay()
        torch.cuda.synchronize(device)
        ref_val = (
            (q_f4[:16, :16].to(torch.float32) * ws2_buf + alpha_buf).sum()
            + q_mx[:16, :16].to(torch.float32).sum()
            + s_mx_swz.view(-1)[:16].to(torch.float32).sum()
            + s_f4_swz.view(-1)[:16].to(torch.float32).sum()
        ).reshape(1)
        if not torch.equal(out_buf, ref_val):
            zero_ulp_ok = False
            break
        replays_ok += 1

    fb_seen = hyst.full_fallback_count - fb0
    return {
        "cudagraph_replays_ok": replays_ok,
        "cudagraph_fallback_seen": fb_seen,
        "cudagraph_zero_ulp_ok": bool(zero_ulp_ok and ptr_ok and fb_seen >= 1),
        "cudagraph_ptr_invariant": ptr_ok,
    }


def _measure_single_seed(
    *,
    device: torch.device,
    m: int,
    k: int,
    flip_rate: float,
    steps: int,
    seed: int,
    use_triton: bool,
    warmup_steps: int,
    t_wall0: float,
    max_seconds: float,
    collect_breakdown: bool,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_base = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )
    q_mx, s_mx = quantize_mxfp8_full_ref(w_base)
    s_mx_swz = swizzle_128x4_5d_tensor(s_mx)
    q_mx_b0, s_mx_b0 = q_mx.clone(), s_mx_swz.clone()
    q_mx_stage, s_mx_stage = q_mx.clone(), s_mx_swz.clone()

    hyst = init_nvfp4_hysteresis_state(
        w_base, headroom_factor=1.08, shrink_ratio=0.75, max_steps_without_refresh=20
    )
    q_f4, s_f4 = quantize_nvfp4_full_ref(w_base, hyst.weight_scale_2)
    s_f4_swz = swizzle_128x4_5d_tensor(s_f4)
    q_f4_b0, s_f4_b0 = q_f4.clone(), s_f4_swz.clone()
    q_f4_stage, s_f4_stage = q_f4.clone(), s_f4_swz.clone()
    q_f4_brk, s_f4_brk = q_f4.clone(), s_f4_swz.clone()
    ws2_buf = torch.tensor([hyst.weight_scale_2], dtype=torch.float32, device=device)
    alpha_buf = torch.tensor([0.25 * hyst.weight_scale_2], dtype=torch.float32, device=device)

    all_mx_ids = torch.arange(m * (k // MXFP8_BLOCK_SIZE), device=device, dtype=torch.int64)
    all_f4_ids = torch.arange(m * (k // NVFP4_BLOCK_SIZE), device=device, dtype=torch.int64)
    mx_k_s = k // MXFP8_BLOCK_SIZE
    f4_k_s = k // NVFP4_BLOCK_SIZE

    ptrs0 = _snapshot_ptrs((q_mx, s_mx_swz, q_f4, s_f4_swz, ws2_buf, alpha_buf))
    n_flips = max(1, int(round(flip_rate * m * k)))
    w_cur = w_base.clone()
    flat_w = w_cur.view(-1)

    t_mx_b0: list[float] = []
    t_mx_b1: list[float] = []
    t_mx_dirty: list[float] = []
    t_f4_b0: list[float] = []
    t_f4_b1: list[float] = []
    t_f4_dirty: list[float] = []
    t_brk_derive: list[float] = []
    t_brk_amax: list[float] = []
    t_brk_kern: list[float] = []
    mx_skip_sum = 0.0
    f4_skip_sum = 0.0
    ptr_ok = True
    zero_ulp_ok = True
    oob_ok = True
    done_steps = 0

    total_iters = warmup_steps + steps
    for it in range(total_iters):
        is_warmup = it < warmup_steps
        if not is_warmup and (time.perf_counter() - t_wall0 >= max_seconds):
            break
        idx = torch.randint(0, m * k, (n_flips,), generator=gen, dtype=torch.int64).to(device)
        delta = (torch.randn((n_flips,), generator=gen, dtype=torch.float32) * 0.01).to(
            device=device, dtype=torch.bfloat16
        )
        flat_w[idx] = torch.clamp(
            flat_w[idx].to(torch.float32) + delta.to(torch.float32), -hyst.amax_ref, hyst.amax_ref
        ).to(torch.bfloat16)

        def _mx_b0_op() -> None:
            launch_dirty_requant_mxfp8_triton(
                w_cur,
                all_mx_ids,
                q_mx_stage,
                s_mx_stage,
                layout_id=LAYOUT_FLASHINFER_5D,
                m_rows=m,
                k_s=mx_k_s,
            )
            q_mx_b0.copy_(q_mx_stage)
            s_mx_b0.copy_(s_mx_stage)

        def _mx_b1_op() -> tuple[torch.Tensor, torch.Tensor]:
            qf, sf = quantize_mxfp8_full_ref(w_cur)
            return qf, swizzle_128x4_5d_tensor(sf)

        def _mx_dirty_op(_idx: torch.Tensor = idx) -> Any:
            return dirty_requant_mxfp8_inplace_(
                w_cur,
                _idx,
                q_mx,
                s_mx_swz,
                layout_kind="flashinfer_128x4_5d",
                use_triton=use_triton,
            )

        def _f4_b0_op() -> None:
            launch_dirty_requant_nvfp4_triton(
                w_cur,
                all_f4_ids,
                q_f4_stage,
                s_f4_stage,
                weight_scale_2=hyst.weight_scale_2,
                layout_id=LAYOUT_FLASHINFER_5D,
                m_rows=m,
                k_s=f4_k_s,
            )
            q_f4_b0.copy_(q_f4_stage)
            s_f4_b0.copy_(s_f4_stage)

        def _f4_b1_op() -> tuple[torch.Tensor, torch.Tensor]:
            q4f, s4f = quantize_nvfp4_full_ref(w_cur, hyst.weight_scale_2)
            return q4f, swizzle_128x4_5d_tensor(s4f)

        def _f4_dirty_op(_idx: torch.Tensor = idx) -> Any:
            return dirty_requant_nvfp4_inplace_(
                w_cur,
                _idx,
                q_f4,
                s_f4_swz,
                hyst,
                layout_kind="flashinfer_128x4_5d",
                target_weight_scale_2=ws2_buf,
                target_alpha=alpha_buf,
                input_scale_2=0.25,
                use_triton=use_triton,
            )

        if is_warmup:
            if use_triton:
                _mx_b0_op()
                _f4_b0_op()
            _mx_b1_op()
            _mx_dirty_op()
            _f4_b1_op()
            _f4_dirty_op()
            _sync_device(device)
            continue

        ms_mx_b1, (qf_ref, sf_ref) = _time_call_ms(device, _mx_b1_op)
        if use_triton:
            ms_mx_b0, _ = _time_call_ms(device, _mx_b0_op)
        else:
            ms_mx_b0 = ms_mx_b1
        ms_mx_d, tel_mx = _time_call_ms(device, _mx_dirty_op)

        ms_f4_b1, (q4f_ref, s4f_ref) = _time_call_ms(device, _f4_b1_op)
        if use_triton:
            ms_f4_b0, _ = _time_call_ms(device, _f4_b0_op)
        else:
            ms_f4_b0 = ms_f4_b1
        ms_f4_d, tel_f4 = _time_call_ms(device, _f4_dirty_op)

        if collect_breakdown:
            ms_der, dm = _time_call_ms(
                device, lambda _idx=idx: derive_dirty_block_ids(_idx, (m, k), NVFP4_BLOCK_SIZE)
            )

            def _amax_probe(_dm: Any = dm) -> float:
                coords = decode_block_ids(_dm.dirty_block_ids, m, f4_k_s)
                dirty_f32 = w_cur.view(1, m, f4_k_s, NVFP4_BLOCK_SIZE)[coords].to(torch.float32)
                return float(dirty_f32.abs().amax().item())

            ms_amx, _ = _time_call_ms(device, _amax_probe)
            if use_triton:
                ms_krn, _ = _time_call_ms(
                    device,
                    lambda _dm=dm: launch_dirty_requant_nvfp4_triton(
                        w_cur,
                        _dm.dirty_block_ids,
                        q_f4_brk,
                        s_f4_brk,
                        weight_scale_2=hyst.weight_scale_2,
                        layout_id=LAYOUT_FLASHINFER_5D,
                        m_rows=m,
                        k_s=f4_k_s,
                    ),
                )
            else:

                def _cpu_kern_proxy(_dm: Any = dm) -> None:
                    coords = decode_block_ids(_dm.dirty_block_ids, m, f4_k_s)
                    dirty_f32 = w_cur.view(1, m, f4_k_s, NVFP4_BLOCK_SIZE)[coords].to(torch.float32)
                    quantize_nvfp4_block16_ref(dirty_f32, hyst.weight_scale_2)

                ms_krn, _ = _time_call_ms(device, _cpu_kern_proxy)
            t_brk_derive.append(ms_der)
            t_brk_amax.append(ms_amx)
            t_brk_kern.append(ms_krn)

        if _snapshot_ptrs((q_mx, s_mx_swz, q_f4, s_f4_swz, ws2_buf, alpha_buf)) != ptrs0:
            ptr_ok = False
        if not torch.equal(q_mx.view(torch.uint8), qf_ref.view(torch.uint8)):
            zero_ulp_ok = False
        if not torch.equal(s_mx_swz.view(torch.uint8), sf_ref.view(torch.uint8)):
            zero_ulp_ok = False
        if not tel_f4.triggered_full_rescale:
            if not torch.equal(q_f4.view(torch.uint8), q4f_ref.view(torch.uint8)):
                zero_ulp_ok = False
            if not torch.equal(s_f4_swz.view(torch.uint8), s4f_ref.view(torch.uint8)):
                zero_ulp_ok = False
        if not _oob_zero_ok_128x4(s_mx_swz, m, mx_k_s):
            oob_ok = False
        if not _oob_zero_ok_128x4(s_f4_swz, m, f4_k_s):
            oob_ok = False

        t_mx_b0.append(ms_mx_b0)
        t_mx_b1.append(ms_mx_b1)
        t_mx_dirty.append(ms_mx_d)
        t_f4_b0.append(ms_f4_b0)
        t_f4_b1.append(ms_f4_b1)
        t_f4_dirty.append(ms_f4_d)
        mx_skip_sum += tel_mx.clean_skip_ratio
        f4_skip_sum += tel_f4.clean_skip_ratio
        done_steps += 1

    mx_b0_ms, mx_b1_ms, mx_d_ms = _median(t_mx_b0), _median(t_mx_b1), _median(t_mx_dirty)
    f4_b0_ms, f4_b1_ms, f4_d_ms = _median(t_f4_b0), _median(t_f4_b1), _median(t_f4_dirty)
    mx_reload_ms = min(mx_b0_ms, mx_b1_ms)
    f4_reload_ms = min(f4_b0_ms, f4_b1_ms)
    return {
        "seed_index_only": True,
        "shape": [m, k],
        "flip_rate": flip_rate,
        "steps_completed": done_steps,
        "arm_b0_mode": "full_triton_reload" if use_triton else "cpu_ref_proxy",
        "mxfp8": {
            "arm_b0_full_triton_reload_ms": round(mx_b0_ms, 4),
            "arm_b1_ref_reload_ms": round(mx_b1_ms, 4),
            "reload_ms": round(mx_reload_ms, 4),
            "patch_ms": round(mx_d_ms, 4),
            "speedup_x": round(mx_reload_ms / max(mx_d_ms, 1e-6), 4),
            "mean_clean_skip_ratio": round(mx_skip_sum / max(1, done_steps), 4),
        },
        "nvfp4": {
            "arm_b0_full_triton_reload_ms": round(f4_b0_ms, 4),
            "arm_b1_ref_reload_ms": round(f4_b1_ms, 4),
            "reload_ms": round(f4_reload_ms, 4),
            "patch_ms": round(f4_d_ms, 4),
            "speedup_x": round(f4_reload_ms / max(f4_d_ms, 1e-6), 4),
            "mean_clean_skip_ratio": round(f4_skip_sum / max(1, done_steps), 4),
            "full_fallback_count": hyst.full_fallback_count,
            "fallback_rate": round(hyst.full_fallback_count / max(1, done_steps), 4),
        },
        "nvfp4_breakdown_ms": {
            "derive_ids_ms": round(_median(t_brk_derive), 4),
            "amax_probe_ms": round(_median(t_brk_amax), 4),
            "triton_kernel_ms": round(_median(t_brk_kern), 4),
            "kernel_backend": "triton" if use_triton else "cpu_ref_proxy",
        },
        "data_ptr_invariant": ptr_ok,
        "zero_ulp_ok": zero_ulp_ok,
        "oob_zero_ok": oob_ok,
    }


def run_ab_benchmark(
    *,
    device_str: str = "cuda",
    seeds: list[int],
    m: int = PRIMARY_SHAPE[0],
    k: int = PRIMARY_SHAPE[1],
    flip_rate: float = PRIMARY_FLIP_RATE,
    steps: int = PRIMARY_STEPS_PER_SEED,
    max_seconds: float = MAX_BENCH_SECONDS,
    use_triton: bool = True,
    is_dry_run: bool = False,
    contract_sha16: str = "",
    image_tier: str = "cuda128_devel",
    image_ref: str = MODAL_IMAGE_TIERS["cuda128_devel"],
    run_secondary_and_sweeps: bool = False,
    enforce_b200_preflight: bool = False,
    warmup_steps: int = 0,
) -> dict[str, Any]:
    """Run dirty-block MXFP8/NVFP4 A/B harness and emit dirty_requant_b200_modal_v2 JSON."""
    if max_seconds > MAX_BENCH_SECONDS:
        raise ValueError(f"max_seconds={max_seconds} exceeds hard cap {MAX_BENCH_SECONDS}s")
    if not seeds:
        raise ValueError("seeds must be non-empty (supply --contract or explicit --seed)")
    preflight = _collect_preflight(device_str, image_tier, image_ref)
    if enforce_b200_preflight:
        _verify_b200_preflight_or_abort(preflight)

    device = torch.device(device_str)
    t_wall0 = time.perf_counter()
    measurement_requests_sent = 0
    try:
        measurement_requests_sent = 1
        per_seed: list[dict[str, Any]] = []
        for s_val in seeds:
            if time.perf_counter() - t_wall0 >= max_seconds:
                break
            per_seed.append(
                _measure_single_seed(
                    device=device,
                    m=m,
                    k=k,
                    flip_rate=flip_rate,
                    steps=steps,
                    seed=int(s_val),
                    use_triton=use_triton,
                    warmup_steps=warmup_steps,
                    t_wall0=t_wall0,
                    max_seconds=max_seconds,
                    collect_breakdown=True,
                )
            )
            measurement_requests_sent += 1

        unaligned_oob_ok = _run_unaligned_oob_probe(device, int(seeds[0]), use_triton=use_triton)
        cg_res = _run_cudagraph_check(device, m, k, int(seeds[0]), use_triton=use_triton)

        secondary_shapes: list[dict[str, Any]] = []
        flip_sweep: list[dict[str, Any]] = []
        if run_secondary_and_sweeps:
            for sm, sk in SECONDARY_MLP_SHAPES:
                if time.perf_counter() - t_wall0 >= max_seconds:
                    break
                secondary_shapes.append(
                    _measure_single_seed(
                        device=device,
                        m=sm,
                        k=sk,
                        flip_rate=flip_rate,
                        steps=min(steps, 10),
                        seed=int(seeds[0]),
                        use_triton=use_triton,
                        warmup_steps=min(warmup_steps, 3),
                        t_wall0=t_wall0,
                        max_seconds=max_seconds,
                        collect_breakdown=True,
                    )
                )
            for fr in SENSITIVITY_FLIP_RATES:
                if time.perf_counter() - t_wall0 >= max_seconds:
                    break
                flip_sweep.append(
                    _measure_single_seed(
                        device=device,
                        m=m,
                        k=k,
                        flip_rate=fr,
                        steps=min(steps, 10),
                        seed=int(seeds[0]),
                        use_triton=use_triton,
                        warmup_steps=min(warmup_steps, 2),
                        t_wall0=t_wall0,
                        max_seconds=max_seconds,
                        collect_breakdown=True,
                    )
                )
    except Exception as exc:
        if enforce_b200_preflight:
            print(
                json.dumps(
                    {
                        "kill_switch": "KS-TM-NO-PAID-RETRY",
                        "measurement_requests_sent": measurement_requests_sent,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    indent=2,
                ),
                flush=True,
            )
            raise SystemExit(3) from exc
        raise

    wall_s = time.perf_counter() - t_wall0
    mx_patch_ms = _median([r["mxfp8"]["patch_ms"] for r in per_seed])
    mx_reload_ms = _median([r["mxfp8"]["reload_ms"] for r in per_seed])
    mx_speedup_x = _median([r["mxfp8"]["speedup_x"] for r in per_seed])
    f4_patch_ms = _median([r["nvfp4"]["patch_ms"] for r in per_seed])
    f4_reload_ms = _median([r["nvfp4"]["reload_ms"] for r in per_seed])
    f4_speedup_x = _median([r["nvfp4"]["speedup_x"] for r in per_seed])
    fb_rate = _median([r["nvfp4"]["fallback_rate"] for r in per_seed])
    brk_derive = _median([r["nvfp4_breakdown_ms"]["derive_ids_ms"] for r in per_seed])
    brk_amax = _median([r["nvfp4_breakdown_ms"]["amax_probe_ms"] for r in per_seed])
    brk_kern = _median([r["nvfp4_breakdown_ms"]["triton_kernel_ms"] for r in per_seed])
    zero_ulp_ok = all(r["zero_ulp_ok"] for r in per_seed)
    oob_ok = unaligned_oob_ok and all(r["oob_zero_ok"] for r in per_seed)
    ptr_ok = all(r["data_ptr_invariant"] for r in per_seed)
    if device.type == "cuda" and use_triton:
        zero_ulp_ok = bool(zero_ulp_ok and cg_res["cudagraph_zero_ulp_ok"])
        ptr_ok = bool(ptr_ok and cg_res["cudagraph_ptr_invariant"])

    total_steps = sum(int(r["steps_completed"]) for r in per_seed)
    est_usd = 0.0 if is_dry_run else round((wall_s + 90.0) * COMPOSITE_USD_PER_SEC, 6)

    primary_summary = {
        "shape": [m, k],
        "flip_rate": flip_rate,
        "seed_count": len(per_seed),
        "steps_completed": total_steps,
        "mxfp8": {
            "patch_ms": round(mx_patch_ms, 4),
            "reload_ms": round(mx_reload_ms, 4),
            "speedup_x": round(mx_speedup_x, 4),
        },
        "nvfp4": {
            "patch_ms": round(f4_patch_ms, 4),
            "reload_ms": round(f4_reload_ms, 4),
            "speedup_x": round(f4_speedup_x, 4),
            "fallback_rate": round(fb_rate, 4),
        },
        "nvfp4_breakdown_ms": {
            "derive_ids_ms": round(brk_derive, 4),
            "amax_probe_ms": round(brk_amax, 4),
            "triton_kernel_ms": round(brk_kern, 4),
            "kernel_backend": "triton" if use_triton else "cpu_ref_proxy",
        },
        "per_seed": per_seed,
    }

    return {
        "schema": "dirty_requant_b200_modal_v2",
        "is_dry_run": bool(is_dry_run),
        "device": device_str,
        "contract_sha16": contract_sha16,
        "image_tier": image_tier,
        "image_ref": image_ref,
        "modal_image_tiers": MODAL_IMAGE_TIERS,
        "no_pip_install_sgl_kernel": True,
        "composite_usd_per_sec": COMPOSITE_USD_PER_SEC,
        "max_bench_seconds": MAX_BENCH_SECONDS,
        "modal_timeout_s": MODAL_TIMEOUT_S,
        "estimated_usd": est_usd,
        "measurement_requests_sent": measurement_requests_sent,
        "preflight": preflight,
        "steps_completed": total_steps,
        "wall_s": round(wall_s, 3),
        "primary_4096x4096": primary_summary,
        "secondary_shapes_and_sweeps": {
            "secondary_shapes": secondary_shapes,
            "flip_rate_sweep": flip_sweep,
        },
        "nvfp4_breakdown_ms": primary_summary["nvfp4_breakdown_ms"],
        "zero_ulp_ok": bool(zero_ulp_ok),
        "oob_zero_ok": bool(oob_ok),
        "data_ptr_invariant": bool(ptr_ok),
        "cudagraph_replays_ok": int(cg_res["cudagraph_replays_ok"]),
        "cudagraph_detail": cg_res,
        "fallback_rate": round(fb_rate, 4),
        "mxfp8_speedup_median_x": round(mx_speedup_x, 4),
        "nvfp4_speedup_median_x": round(f4_speedup_x, 4),
        "paper2_table_adapter": {
            "pending_b200_dirtyquant": {
                "rows": [
                    {
                        "format": "NVFP4 16-elem local patch",
                        "patch_ms": round(f4_patch_ms, 4),
                        "reload_ms": round(f4_reload_ms, 4),
                        "speedup_x": round(f4_speedup_x, 4),
                        "ptr_invariant": "YES" if ptr_ok else "NO",
                    },
                    {
                        "format": "MXFP8 32-elem local patch",
                        "patch_ms": round(mx_patch_ms, 4),
                        "reload_ms": round(mx_reload_ms, 4),
                        "speedup_x": round(mx_speedup_x, 4),
                        "ptr_invariant": "YES" if ptr_ok else "NO",
                    },
                ]
            },
            "pending_h100_scale": None,
        },
    }


def _validate_live_launch_args(
    *,
    image_tier: str,
    contract: str,
    dryrun_receipt_sha16: str,
    approval_signoff_sha16: str,
    output_json: str,
) -> tuple[list[int], str]:
    if image_tier not in MODAL_IMAGE_TIERS:
        raise ValueError(f"Unknown --image-tier {image_tier!r}")
    if not contract:
        raise ValueError("Missing required --contract path")
    c_path = Path(contract)
    c_data, c_sha16 = _load_contract(c_path)
    if c_sha16 != CONTRACT_REQUIRED_SHA16:
        raise ValueError(
            f"Contract sha16 mismatch: got {c_sha16}, expected {CONTRACT_REQUIRED_SHA16}"
        )
    if not HEX16_RE.match(dryrun_receipt_sha16):
        raise ValueError("Invalid --dryrun-receipt-sha16 (expected 16 lowercase hex chars)")
    if not HEX16_RE.match(approval_signoff_sha16):
        raise ValueError("Invalid --approval-signoff-sha16 (expected 16 lowercase hex chars)")
    if not output_json:
        raise ValueError("Missing required --output-json path")
    if MODAL_TIMEOUT_S * COMPOSITE_USD_PER_SEC > BUDGET_CAP_USD:
        raise ValueError("Modal timeout worst-case spend exceeds BUDGET_CAP_USD")
    raw_seeds = c_data.get("preregistered_seeds", {}).get("b200_primary_seeds")
    if not isinstance(raw_seeds, list) or len(raw_seeds) != 3:
        raise ValueError("Contract preregistered_seeds.b200_primary_seeds must contain 3 ints")
    return [int(x) for x in raw_seeds], c_sha16


def _run_remote_b200(
    *,
    seeds: list[int],
    contract_sha16: str,
    dryrun_receipt_sha16: str,
    approval_signoff_sha16: str,
    image_tier: str,
) -> dict[str, Any]:
    out = run_ab_benchmark(
        device_str="cuda",
        seeds=seeds,
        m=PRIMARY_SHAPE[0],
        k=PRIMARY_SHAPE[1],
        flip_rate=PRIMARY_FLIP_RATE,
        steps=PRIMARY_STEPS_PER_SEED,
        max_seconds=MAX_BENCH_SECONDS,
        use_triton=True,
        is_dry_run=False,
        contract_sha16=contract_sha16,
        image_tier=image_tier,
        image_ref=MODAL_IMAGE_TIERS[image_tier],
        run_secondary_and_sweeps=True,
        enforce_b200_preflight=True,
        warmup_steps=WARMUP_STEPS,
    )
    out["dryrun_receipt_sha16"] = dryrun_receipt_sha16
    out["approval_signoff_sha16"] = approval_signoff_sha16
    return out


_MODAL_TIER_DISPATCH: dict[str, Any] = {}

if modal is not None:
    app = modal.App("zipsr-dirty-requant-b200-ab")

    IMG_CUDA128_DEVEL = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
        .entrypoint([])
        .pip_install("torch", index_url="https://download.pytorch.org/whl/cu128")
        .add_local_dir(str(SRC_DIR), remote_path="/root/zipsr_adamw")
        .env({"PYTHONPATH": "/root"})
    )
    IMG_SGLANG_CU130 = (
        modal.Image.from_registry("lmsysorg/sglang:v1.0.0-cu130-runtime")
        .entrypoint([])
        .add_local_dir(str(SRC_DIR), remote_path="/root/zipsr_adamw")
        .env({"PYTHONPATH": "/root"})
    )
    IMG_SGLANG_CU129 = (
        modal.Image.from_registry("lmsysorg/sglang:v0.5.19-cu129-runtime")
        .entrypoint([])
        .add_local_dir(str(SRC_DIR), remote_path="/root/zipsr_adamw")
        .env({"PYTHONPATH": "/root"})
    )

    @app.function(
        gpu="B200",
        cpu=4.0,
        memory=32768,
        image=IMG_CUDA128_DEVEL,
        timeout=720,
        retries=0,
        max_containers=1,
        scaledown_window=2,
    )
    def run_b200_ab_cuda128_devel(
        seeds: list[int],
        contract_sha16: str,
        dryrun_receipt_sha16: str,
        approval_signoff_sha16: str,
    ) -> dict[str, Any]:
        return _run_remote_b200(
            seeds=seeds,
            contract_sha16=contract_sha16,
            dryrun_receipt_sha16=dryrun_receipt_sha16,
            approval_signoff_sha16=approval_signoff_sha16,
            image_tier="cuda128_devel",
        )

    @app.function(
        gpu="B200",
        cpu=4.0,
        memory=32768,
        image=IMG_SGLANG_CU130,
        timeout=720,
        retries=0,
        max_containers=1,
        scaledown_window=2,
    )
    def run_b200_ab_sglang_cu130(
        seeds: list[int],
        contract_sha16: str,
        dryrun_receipt_sha16: str,
        approval_signoff_sha16: str,
    ) -> dict[str, Any]:
        return _run_remote_b200(
            seeds=seeds,
            contract_sha16=contract_sha16,
            dryrun_receipt_sha16=dryrun_receipt_sha16,
            approval_signoff_sha16=approval_signoff_sha16,
            image_tier="cu130",
        )

    @app.function(
        gpu="B200",
        cpu=4.0,
        memory=32768,
        image=IMG_SGLANG_CU129,
        timeout=720,
        retries=0,
        max_containers=1,
        scaledown_window=2,
    )
    def run_b200_ab_sglang_cu129(
        seeds: list[int],
        contract_sha16: str,
        dryrun_receipt_sha16: str,
        approval_signoff_sha16: str,
    ) -> dict[str, Any]:
        return _run_remote_b200(
            seeds=seeds,
            contract_sha16=contract_sha16,
            dryrun_receipt_sha16=dryrun_receipt_sha16,
            approval_signoff_sha16=approval_signoff_sha16,
            image_tier="cu129",
        )

    _MODAL_TIER_DISPATCH = {
        "cuda128_devel": run_b200_ab_cuda128_devel,
        "cu130": run_b200_ab_sglang_cu130,
        "cu129": run_b200_ab_sglang_cu129,
    }

    @app.local_entrypoint()
    def modal_main(
        image_tier: str = "cuda128_devel",
        contract: str = "",
        dryrun_receipt_sha16: str = "",
        approval_signoff_sha16: str = "",
        output_json: str = "",
    ) -> None:
        try:
            seeds, c_sha16 = _validate_live_launch_args(
                image_tier=image_tier,
                contract=contract,
                dryrun_receipt_sha16=dryrun_receipt_sha16,
                approval_signoff_sha16=approval_signoff_sha16,
                output_json=output_json,
            )
        except Exception as exc:
            print(json.dumps({"error": f"preflight_arg_reject: {exc}"}), file=sys.stderr)
            raise SystemExit(1) from exc
        fn = _MODAL_TIER_DISPATCH[image_tier]
        result = fn.remote(
            seeds=seeds,
            contract_sha16=c_sha16,
            dryrun_receipt_sha16=dryrun_receipt_sha16,
            approval_signoff_sha16=approval_signoff_sha16,
        )
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
else:
    app = None


def _resolve_local_smoke_seed(contract: str, seed: int | None) -> tuple[list[int], str]:
    if contract:
        c_data, c_sha16 = _load_contract(Path(contract))
        raw_seed = c_data.get("preregistered_seeds", {}).get("local_dryrun_seed")
        if raw_seed is None:
            raise ValueError("Contract missing preregistered_seeds.local_dryrun_seed")
        return [int(raw_seed)], c_sha16
    if seed is not None:
        return [int(seed)], ""
    raise ValueError("Local smoke requires --contract <path> or explicit --seed <int>")


def main() -> None:
    ap = argparse.ArgumentParser(description="Dirty-block MXFP8/NVFP4 Blackwell A/B harness.")
    ap.add_argument("--local-cpu-smoke", action="store_true", help="Run local CPU smoke check.")
    ap.add_argument("--local-rocm-smoke", action="store_true", help="Run local ROCm smoke check.")
    ap.add_argument("--image-tier", choices=tuple(MODAL_IMAGE_TIERS), default="cuda128_devel")
    ap.add_argument("--contract", type=str, default="", help="Path to CONTRACT JSON.")
    ap.add_argument("--seed", type=int, default=None, help="Explicit smoke seed (local only).")
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if args.local_cpu_smoke and args.local_rocm_smoke:
        print("Specify at most one of --local-cpu-smoke or --local-rocm-smoke.", file=sys.stderr)
        raise SystemExit(1)

    if args.local_cpu_smoke or args.local_rocm_smoke:
        try:
            seeds, c_sha16 = _resolve_local_smoke_seed(args.contract, args.seed)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        if args.local_rocm_smoke:
            dev_str = "cuda" if torch.cuda.is_available() else "cpu"
            use_triton = bool(
                dev_str == "cuda"
                and triton_dirty_requant_available("cuda")
                and resolve_fp8_requant_cap("cuda", torch.float8_e4m3fn, "mxfp8")[0]
                and resolve_fp8_requant_cap("cuda", None, "nvfp4")[0]
            )
        else:
            dev_str = "cpu"
            use_triton = False
        out = run_ab_benchmark(
            device_str=dev_str,
            seeds=seeds,
            m=args.m,
            k=args.k,
            steps=args.steps,
            max_seconds=MAX_BENCH_SECONDS,
            use_triton=use_triton,
            is_dry_run=True,
            contract_sha16=c_sha16,
            image_tier=args.image_tier,
            image_ref=MODAL_IMAGE_TIERS[args.image_tier],
            run_secondary_and_sweeps=False,
            enforce_b200_preflight=False,
            warmup_steps=0,
        )
        text = json.dumps(out, indent=2)
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    print(
        "Refusing accidental Modal launch from plain python CLI. "
        "Pass --local-cpu-smoke or --local-rocm-smoke with --contract/--seed, "
        "or invoke via `modal run`.",
        file=sys.stderr,
    )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
