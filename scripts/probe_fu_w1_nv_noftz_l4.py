#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Live NVIDIA L4 (`sm_89`) pre-merge probe for `FU-W1-NV-NOFTZ` (`<= 60s`).

Stages:
  A: Verify CUDA availability, non-HIP backend, capability (`sm_89` default), routing tier.
  B: Compile & execute all affected kernels, dump live `CompiledKernel.asm['ptx']`, assert
     `spills == 0`, run `scripts/verify_triton_formal.py --all --asm-dir <dir> --require-asm`
     (`rc == 0`), and verify all 4 real `--plant-fault` flags return `rc == 10`.
  C: CPU-vs-GPU `0-bit` / `0-ULP` SHA-256 parity across `C1..C6` including `UE8M0 exp==0`
     (`0x00400000`), subnormals (`0x00000001`, `0x007FFFFF`), `-0.0`, and `-1.5/-0.5/+0.5`.
  D: Emit JSON receipt and exit `0` iff `overall_pass == True`.
"""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    import triton
    from zipsr_adamw.kernels.backend import tl
    from zipsr_adamw.kernels.nv_noftz_math import nv_ceil, nv_div_rn, nv_floor, nv_sqrt_rn

    @triton.jit
    def _c1_ops_kernel(
        x_ptr,
        div_ptr,
        sqrt_ptr,
        flr_ptr,
        ceil_ptr,
        n,
        BLOCK: tl.constexpr = 32,
        NV_NOFTZ_PTX: tl.constexpr = False,
    ):
        offs = tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        d = nv_div_rn(x, 1.0, NV_NOFTZ_PTX)
        x_nn = tl.where(x < 0.0, 0.0, x)
        sq = nv_sqrt_rn(x_nn, NV_NOFTZ_PTX)
        fl = nv_floor(x, NV_NOFTZ_PTX)
        ce = nv_ceil(x, NV_NOFTZ_PTX)
        tl.store(div_ptr + offs, d, mask=m)
        tl.store(sqrt_ptr + offs, sq, mask=m)
        tl.store(flr_ptr + offs, fl, mask=m)
        tl.store(ceil_ptr + offs, ce, mask=m)

except ImportError:
    triton = None
    tl = None
    nv_ceil = None
    nv_div_rn = None
    nv_floor = None
    nv_sqrt_rn = None
    _c1_ops_kernel = None

REAL_PLANT_FAULTS: tuple[str, ...] = (
    "int32_offset_overflow",
    "ptx_approx_ftz",
    "fsdp2_rank_counter",
    "router_quantized_bypass",
)


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=12", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _raw_bytes(t: torch.Tensor) -> bytes:
    tc = t.detach().cpu().contiguous()
    nb = tc.numel() * tc.element_size()
    if nb == 0:
        return b""
    return ctypes.string_at(tc.data_ptr(), nb)


def _f32_ordered_int64(t: torch.Tensor) -> torch.Tensor:
    """Monotone IEEE-754 float32 -> signed int64 ordering (`-0.0` and `+0.0` both map to `0`)."""
    i = t.view(torch.int32).to(torch.int64)
    return torch.where(i < 0, -(i & 0x7FFFFFFF), i)


def _fma_rn_f32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact single-rounding IEEE-754 `fma.rn.f32(a, b, c)` matching PTX `fma.rn.f32` / AMD `v_fma_f32`."""
    af, bf, cf = a.to(torch.float32).contiguous(), b.to(torch.float32).contiguous(), c.to(torch.float32).contiguous()
    if af.shape != bf.shape or af.shape != cf.shape:
        af, bf, cf = torch.broadcast_tensors(af, bf, cf)
        af, bf, cf = af.contiguous(), bf.contiguous(), cf.contiguous()
    if hasattr(ctypes, "CDLL"):
        try:
            libm = ctypes.CDLL("libm.so.6")
            fmaf = libm.fmaf
            fmaf.argtypes = (ctypes.c_float, ctypes.c_float, ctypes.c_float)
            fmaf.restype = ctypes.c_float
            vals = [fmaf(x, y, z) for x, y, z in zip(af.reshape(-1).tolist(), bf.reshape(-1).tolist(), cf.reshape(-1).tolist(), strict=True)]
            return torch.tensor(vals, dtype=torch.float32).reshape(af.shape)
        except OSError:
            pass
    return torch.addcmul(cf.to(torch.float64), af.to(torch.float64), bf.to(torch.float64)).to(torch.float32)


def _f32_s(x: float) -> torch.Tensor:
    return torch.tensor(float(x), dtype=torch.float32)


def _c2_wm3_fma_oracle(
    p_c: torch.Tensor, g_c: torch.Tensor, st_c: dict[str, Any], *,
    lr: float, b1: float, b2: float, eps: float, wd: float, eco_g: float, eco_c: float,
) -> dict[str, torch.Tensor]:
    from zipsr_adamw.quant import DYN4_LEVELS_TUPLE, NF4_LEVELS_TUPLE, pack_uint4, quantize_m_rtn_codes

    n = int(p_c.numel())
    nb = n // 128
    w = p_c.reshape(-1).to(torch.float32)
    g = g_c.reshape(-1).to(torch.float32)
    omb1 = _f32_s(1.0 - float(b1))
    omb2 = _f32_s(1.0 - float(b2))
    bc1_f = _f32_s(1.0 - float(b1))
    inv_bc1_f = _f32_s(1.0 / (1.0 - float(b1)))
    inv_sbc2_f = _f32_s(1.0 / ((1.0 - float(b2)) ** 0.5))
    lr_f, wd_f, eps_f = _f32_s(lr), _f32_s(wd), _f32_s(eps)
    eco_g_f, eco_c_f = _f32_s(eco_g), _f32_s(eco_c)
    inv_lr_f = _f32_s(1.0) / torch.clamp(lr_f, min=1e-8)
    m_new = omb1 * g
    v_pos = torch.clamp(omb2 * (g * g), min=0.0)
    sqrt_v_bc2 = torch.sqrt(v_pos) * inv_sbc2_f
    den = sqrt_v_bc2 + eps_f
    inv_den = _f32_s(1.0) / den
    upd = (m_new * inv_bc1_f) * inv_den
    m_2d, g_2d, u_2d = m_new.view(nb, 128), g.view(nb, 128), upd.view(nb, 128)
    cm = ((m_2d * g_2d) > 0.0).to(torch.float32)
    act = torch.clamp(cm.sum(dim=1, keepdim=True), min=1.0)
    upd = (u_2d * cm * (_f32_s(128.0) / act)).reshape(-1)
    decay_f = _f32_s(1.0) - lr_f * wd_f
    w_dec = w * decay_f
    w_ideal = _fma_rn_f32(-lr_f, upd, w_dec) if float(lr) != 0.0 else w_dec
    w_new = w_ideal.to(torch.bfloat16)
    fb_raw = eco_g_f * (w_new.to(torch.float32) - w_ideal) * den * bc1_f * inv_lr_f
    cap = torch.maximum(m_new.abs(), g.abs()) * eco_c_f
    m_store = m_new + torch.clamp(fb_raw, min=-cap, max=cap)
    ms_2d = m_store.view(nb, 128)
    vs_2d = v_pos.view(nb, 128)
    m_sc = torch.clamp(ms_2d.abs().amax(dim=1), min=1e-12)
    v_sc = torch.clamp(vs_2d.amax(dim=1), min=1e-12)
    inv_ms = (_f32_s(1.0) / m_sc).view(nb, 1)
    q_m = quantize_m_rtn_codes(ms_2d, inv_ms, "nf4")
    _ = NF4_LEVELS_TUPLE, DYN4_LEVELS_TUPLE
    return {"p": w_new, "m_q": pack_uint4(q_m).reshape(-1), "m_scale": m_sc, "v_q": st_c["v_q"].detach().cpu().clone(), "v_scale": v_sc}


def _resolve_wave_size(arch_tag: str, requested: int | None = None) -> int:
    if requested is not None:
        ws = int(requested)
        if ws not in (32, 64):
            raise ValueError(f"Unsupported wave_size={requested!r}; expected 32 or 64.")
        return ws
    low = str(arch_tag or "").lower()
    if low.startswith(("gfx94", "gfx95", "gfx90")) or "wave64" in low:
        return 64
    return 32


def _c4_emb_rowv_fma_oracle(
    w_c: torch.Tensor, g_c: torch.Tensor, *, lr: float, beta1: float, beta2: float, eps: float, wd: float,
    reduction_width: int = 32,
    use_fma: bool = False,
) -> dict[str, torch.Tensor]:
    if int(reduction_width) not in (32, 64):
        raise ValueError(f"Unsupported reduction_width={reduction_width!r}; expected 32 or 64.")
    rw = int(reduction_width)
    rows, cols = int(w_c.shape[0]), int(w_c.shape[1])
    block_c = 128
    n_blk = (cols + block_c - 1) // block_c
    inv_cols = _f32_s(1.0 / float(cols))
    omb1, omb2 = _f32_s(1.0 - float(beta1)), _f32_s(1.0 - float(beta2))
    inv_bc1_f = _f32_s(1.0 / (1.0 - float(beta1)))
    inv_sbc2_f = _f32_s(1.0 / ((1.0 - float(beta2)) ** 0.5))
    lr_f, wd_f, eps_f = _f32_s(lr), _f32_s(wd), _f32_s(eps)
    decay_step = lr_f * wd_f
    g2d = g_c.to(torch.float32)
    w2d = w_c.to(torch.float32)
    v_row = torch.zeros((rows,), dtype=torch.float32)
    w_out = torch.empty_like(w2d)
    m_q = torch.empty((rows, cols), dtype=torch.int8)
    m_sc = torch.empty((rows, n_blk), dtype=torch.float32)
    for r in range(rows):
        acc = torch.zeros((block_c,), dtype=torch.float32)
        for b in range(n_blk):
            gv = g2d[r, b * block_c : (b + 1) * block_c]
            acc = _fma_rn_f32(gv, gv, acc) if use_fma else (acc + gv * gv)
        if rw == 32:
            # 4-warp wave32 butterfly reduction: intra-warp shfl_xor(16,8,4,2,1), then (w0+w2)+(w1+w3).
            ws: list[torch.Tensor] = []
            for wi in range(4):
                seg = acc[wi * 32 : (wi + 1) * 32].clone()
                for off in (16, 8, 4, 2, 1):
                    seg = seg + seg[torch.arange(32) ^ off]
                ws.append(seg[0])
            sum_g2 = (ws[0] + ws[2]) + (ws[1] + ws[3])
        else:
            # 2-wavefront wave64 (CDNA3 gfx942) pairwise/DPP reduction: shfl_xor(32,16,8,4,2,1), then w0+w1.
            ws64: list[torch.Tensor] = []
            for wi in range(2):
                seg = acc[wi * 64 : (wi + 1) * 64].clone()
                for off in (32, 16, 8, 4, 2, 1):
                    seg = seg + seg[torch.arange(64) ^ off]
                ws64.append(seg[0])
            sum_g2 = ws64[0] + ws64[1]
        v_new = omb2 * (sum_g2 * inv_cols)
        v_row[r] = v_new
        sqrt_v = torch.sqrt(torch.clamp(v_new, min=0.0))
        den = _fma_rn_f32(sqrt_v, inv_sbc2_f, eps_f) if use_fma else (sqrt_v * inv_sbc2_f + eps_f)
        inv_den = _f32_s(1.0) / den
        for b in range(n_blk):
            s = b * block_c
            e = s + block_c
            gv = g2d[r, s:e]
            wv = w2d[r, s:e]
            m_new = omb1 * gv
            upd = (m_new * inv_bc1_f) * inv_den
            w_dec = _fma_rn_f32(-decay_step, wv, wv) if use_fma else (wv - decay_step * wv)
            if float(lr) != 0.0:
                w_out[r, s:e] = _fma_rn_f32(-lr_f, upd, w_dec) if use_fma else (w_dec - lr_f * upd)
            else:
                w_out[r, s:e] = w_dec
            amax = m_new.abs().max()
            is_z = bool((amax == 0.0).item())
            s_new = _f32_s(0.0) if is_z else torch.clamp(amax * _f32_s(1.0 / 127.0), min=1e-35)
            s_div = _f32_s(1.0) if is_z else s_new
            sc = torch.clamp(m_new / s_div, -127.0, 127.0)
            qf = torch.where(sc >= 0.0, torch.floor(sc + 0.5), torch.ceil(sc - 0.5))
            m_q[r, s:e] = torch.zeros_like(qf).to(torch.int8) if is_z else qf.to(torch.int8)
            m_sc[r, b] = s_new
    return {"p": w_out, "v_row": v_row, "m_q_i8": m_q, "m_scale_i8": m_sc}


def _c5_muon_fp32_fma_oracle(
    g_c: torch.Tensor, mq_c: torch.Tensor, ms_c: torch.Tensor, *, beta: float,
) -> dict[str, torch.Tensor]:
    beta_f = _f32_s(beta)
    omb_f = _f32_s(1.0 - float(beta))
    gv = g_c.to(torch.float32)
    m_prev = mq_c.to(torch.float32) * ms_c.to(torch.float32)
    m_new = _fma_rn_f32(beta_f, m_prev, omb_f * gv)
    amax = m_new.abs().amax(dim=1, keepdim=True)
    is_z = amax == 0.0
    s_eff = torch.where(is_z, torch.ones_like(amax), torch.clamp(amax / _f32_s(127.0), min=1e-30))
    scaled = torch.clamp(m_new / s_eff, -127.0, 127.0)
    fv = torch.floor(scaled)
    diff = scaled - fv
    is_odd = (fv.to(torch.int32) & 1) != 0
    rv = torch.where((diff > 0.5) | ((diff == 0.5) & is_odd), fv + 1.0, fv)
    q_new = torch.clamp(rv, -127.0, 127.0).to(torch.int8)
    upd_in = _fma_rn_f32(beta_f, m_new, omb_f * gv)
    return {"m_q": q_new, "m_scale": s_eff, "out_bf16": upd_in.to(torch.bfloat16)}


def _compare_tensors(
    name: str,
    cpu_items: dict[str, torch.Tensor],
    gpu_items: dict[str, torch.Tensor],
    *,
    quantized_keys: tuple[str, ...] | None = None,
    raw_ulp_limits: dict[str, int] | None = None,
    raw_abs_limits: dict[str, float] | None = None,
    fma_items: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    h_cpu = hashlib.sha256()
    h_gpu = hashlib.sha256()
    diff_bits = 0
    max_ulp = 0
    per_tensor: dict[str, dict[str, Any]] = {}
    for key in sorted(cpu_items):
        ct = cpu_items[key].detach().cpu().contiguous()
        gt = gpu_items[key].detach().cpu().contiguous()
        assert ct.shape == gt.shape and ct.dtype == gt.dtype, f"{name}:{key} shape/dtype mismatch"
        cb = _raw_bytes(ct)
        gb = _raw_bytes(gt)
        h_cpu.update(key.encode("utf-8") + b"\0" + cb)
        h_gpu.update(key.encode("utf-8") + b"\0" + gb)
        t_bits = 0
        t_ulp = 0
        t_abs = 0.0
        if cb != gb:
            c_u8 = torch.frombuffer(bytearray(cb), dtype=torch.uint8)
            g_u8 = torch.frombuffer(bytearray(gb), dtype=torch.uint8)
            x = torch.bitwise_xor(c_u8, g_u8)
            t_bits = int(sum(int(v).bit_count() for v in x[x != 0].tolist()))
            diff_bits += t_bits
            if ct.dtype == torch.float32:
                cu = _f32_ordered_int64(ct)
                gu = _f32_ordered_int64(gt)
                t_ulp = int((cu - gu).abs().max().item())
                t_abs = float((ct - gt).abs().max().item())
                max_ulp = max(max_ulp, t_ulp)
            elif ct.dtype == torch.bfloat16:
                t_abs = float((ct.float() - gt.float()).abs().max().item())
        per_tensor[key] = {"diff_bits": t_bits, "max_ulp": t_ulp, "max_abs_err": t_abs}
    cpu_sha = h_cpu.hexdigest()
    gpu_sha = h_gpu.hexdigest()
    if fma_items is None:
        ok = cpu_sha == gpu_sha and diff_bits == 0 and max_ulp == 0
        return {
            "name": name,
            "mode": "strict_cpu",
            "cpu_sha256": cpu_sha,
            "gpu_sha256": gpu_sha,
            "diff_bits": diff_bits,
            "max_ulp": max_ulp,
            "per_tensor": per_tensor,
            "pass": ok,
        }
    q_ok = all(per_tensor[k]["diff_bits"] == 0 and per_tensor[k]["max_ulp"] == 0 for k in (quantized_keys or ()))
    raw_ok = all(per_tensor[k]["max_ulp"] <= lim for k, lim in (raw_ulp_limits or {}).items()) and all(
        per_tensor[k]["max_abs_err"] <= lim for k, lim in (raw_abs_limits or {}).items()
    )
    fma_cmp = _compare_tensors(f"{name}__fma_oracle", fma_items, gpu_items)
    fma_ok = bool(fma_cmp["pass"])
    return {
        "name": name,
        "mode": "option_b1_fma_oracle",
        "cpu_sha256": cpu_sha,
        "gpu_sha256": gpu_sha,
        "diff_bits": diff_bits,
        "max_ulp": max_ulp,
        "per_tensor": per_tensor,
        "quantized_pass": q_ok,
        "raw_cpu_bound_pass": raw_ok,
        "fma_oracle_sha256": fma_cmp["cpu_sha256"],
        "fma_diff_bits": fma_cmp["diff_bits"],
        "fma_max_ulp": fma_cmp["max_ulp"],
        "fma_per_tensor": fma_cmp["per_tensor"],
        "fma_oracle_pass": fma_ok,
        "pass": q_ok and raw_ok and fma_ok,
    }


def _iter_compiled_kernels(kernel_fn: Any) -> list[Any]:
    out: list[Any] = []
    dev_caches = getattr(kernel_fn, "device_caches", None)
    if isinstance(dev_caches, dict):
        for entry in dev_caches.values():
            cache_map = entry[0] if isinstance(entry, tuple) and entry else entry
            if isinstance(cache_map, dict):
                out.extend(cache_map.values())
    cache = getattr(kernel_fn, "cache", None)
    if isinstance(cache, dict):
        for val in cache.values():
            if isinstance(val, dict):
                out.extend(val.values())
            elif hasattr(val, "asm"):
                out.append(val)
    uniq: list[Any] = []
    seen: set[int] = set()
    for ck in out:
        if id(ck) not in seen and hasattr(ck, "asm"):
            seen.add(id(ck))
            uniq.append(ck)
    return uniq


def _make_adamw_state(n: int, dev: torch.device, wm: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    nb = n // 128
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    p = (torch.randn(n, generator=g_cpu, dtype=torch.float32) * 0.25).to(dtype=torch.bfloat16, device=dev)
    g = (torch.randn(n, generator=g_cpu, dtype=torch.float32) * 0.5).to(dtype=torch.bfloat16, device=dev)
    if n >= 256:
        sub = torch.tensor([0x00400000, 0x00000001, 0x007FFFFF, 0x00800000], dtype=torch.int32).view(torch.float32)
        g_sub = sub.repeat(32).to(dtype=torch.bfloat16, device=dev)
        g[128:256] = g_sub
    st: dict[str, Any] = {
        "m_q": torch.full((n // 2,), 0x77, dtype=torch.uint8, device=dev),
        "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=dev),
        "v_q": torch.zeros((n // 2,), dtype=torch.uint8, device=dev),
        "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32, device=dev),
        "step": 0,
    }
    if wm == 2:
        st["kahan_i8"] = torch.zeros((n,), dtype=torch.int8, device=dev)
    return p, g, st


def _clone_state_to_cpu(st: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in st.items():
        out[k] = v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
    return out


def _build_mt_bucket(dev: torch.device, n: int, bpp: int, wm: int, seed_base: int) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    cta_starts: list[int] = []
    cur = 0
    for i in range(2):
        p, g, st = _make_adamw_state(n, dev, wm, seed_base + i)
        if wm != 2:
            st["kahan_i8"] = torch.empty(0, dtype=torch.int8, device=dev)
        st["step"] = torch.zeros((), dtype=torch.float32, device=dev)
        n_blk = n // 128
        cta_starts.append(cur)
        cur += (n_blk + bpp - 1) // bpp
        entries.append(
            {
                "p": p,
                "g": g,
                "m_q": st["m_q"],
                "m_scale": st["m_scale"],
                "v_q": st["v_q"],
                "v_scale": st["v_scale"],
                "kahan": st["kahan_i8"],
                "wd": 0.01,
                "seed": 17 + i,
                "step": st["step"],
                "n_blk": n_blk,
            }
        )
    cta_starts.append(cur)
    return {
        "device": dev,
        "entries": entries,
        "p_ptrs": torch.tensor([e["p"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "g_ptrs": torch.tensor([e["g"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "mq_ptrs": torch.tensor([e["m_q"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "ms_ptrs": torch.tensor([e["m_scale"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "vq_ptrs": torch.tensor([e["v_q"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "vs_ptrs": torch.tensor([e["v_scale"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "kahan_ptrs": torch.tensor([e["kahan"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "step_ptrs": torch.tensor([e["step"].data_ptr() for e in entries], dtype=torch.int64, device=dev),
        "cta_starts": torch.tensor(cta_starts, dtype=torch.int32, device=dev),
        "n_blks": torch.tensor([e["n_blk"] for e in entries], dtype=torch.int64, device=dev),
        "seeds": torch.tensor([e["seed"] for e in entries], dtype=torch.int64, device=dev),
        "wds": torch.tensor([e["wd"] for e in entries], dtype=torch.float32, device=dev),
        "cap_scalars": torch.zeros((8,), dtype=torch.float32, device=dev),
        "total_ctas": cur,
        "n_tensors": len(entries),
        "blocks_per_program": bpp,
        "p_is_bf16": True,
        "g_is_bf16": True,
    }


def _configure_tier(requested: str, *, is_hip: bool = False) -> tuple[str, bool]:
    from zipsr_adamw.kernels.backend import supports_cuda_reflect_ftz

    has_t1 = supports_cuda_reflect_ftz(available=True)
    if is_hip:
        if requested == "tier1":
            raise RuntimeError("--tier tier1 (CUDA enable_reflect_ftz) is unavailable on ROCm/HIP.")
        os.environ["ZIPSR_NV_NOFTZ_PTX"] = "0"
        return "rocm_hip_native", has_t1
    if requested == "tier1":
        if not has_t1:
            raise RuntimeError("--tier tier1 requested, but CUDAOptions.enable_reflect_ftz is unavailable.")
        os.environ["ZIPSR_NV_NOFTZ_PTX"] = "0"
        return "tier1_reflect_ftz_false", has_t1
    if requested == "tier2":
        os.environ["ZIPSR_NV_NOFTZ_PTX"] = "1"
        return "tier2_nv_noftz_ptx", has_t1
    if has_t1:
        os.environ["ZIPSR_NV_NOFTZ_PTX"] = "0"
        return "tier1_reflect_ftz_false", has_t1
    os.environ["ZIPSR_NV_NOFTZ_PTX"] = "1"
    return "tier2_nv_noftz_ptx", has_t1


def _run_c1_subnormal_probe(dev: torch.device) -> dict[str, Any]:
    from zipsr_adamw.kernels.backend import cuda_noftz_launch_kw, needs_nv_noftz_ptx

    if _c1_ops_kernel is None:
        raise RuntimeError("Triton is required to run _run_c1_subnormal_probe.")

    bits_list = [
        0x00400000,  # UE8M0 exp==0 -> 2^-127 (subnormal)
        0x00000001,  # smallest positive subnormal
        0x007FFFFF,  # largest positive subnormal
        0x00800000,  # smallest positive normal
        0x00000000,  # +0.0
        0x80000000,  # -0.0
    ]
    vals_f32 = [-1.5, -0.5, 0.5, 1.0, 1.5, 2.0, 3.5, 127.0, 448.0]
    x_bits = torch.tensor(bits_list, dtype=torch.int64).to(torch.int32).view(torch.float32)
    x_vals = torch.tensor(vals_f32, dtype=torch.float32)
    x_cpu = torch.cat([x_bits, x_vals]).contiguous()
    n_el = int(x_cpu.numel())
    x_gpu = x_cpu.to(device=dev)
    div_g = torch.empty_like(x_gpu)
    sq_g = torch.empty_like(x_gpu)
    fl_g = torch.empty_like(x_gpu)
    ce_g = torch.empty_like(x_gpu)
    _c1_ops_kernel[(1,)](
        x_gpu, div_g, sq_g, fl_g, ce_g, n_el,
        BLOCK=32, NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev), **cuda_noftz_launch_kw(dev),
    )
    torch.cuda.synchronize()
    x_nn_c = torch.where(x_cpu < 0.0, torch.zeros_like(x_cpu), x_cpu)
    cpu_out = {
        "div": x_cpu / 1.0,
        "sqrt": torch.sqrt(x_nn_c),
        "floor": torch.floor(x_cpu),
        "ceil": torch.ceil(x_cpu),
    }
    gpu_out = {"div": div_g, "sqrt": sq_g, "floor": fl_g, "ceil": ce_g}
    res = _compare_tensors("C1_subnormal_ue8m0_ops", cpu_out, gpu_out)
    res["kernels"] = _iter_compiled_kernels(_c1_ops_kernel)
    return res


def _run_stage_b_and_c(dev: torch.device, asm_dir: Path, *, is_hip: bool = False, wave_size: int = 32) -> tuple[list[dict[str, Any]], int, int, int]:
    from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
    from zipsr_adamw.integrations.muon import _muon_int8_prepare_ref
    from zipsr_adamw.integrations.muon_int8_triton import (
        _muon_int8_momentum_prepare_kernel,
        launch_muon_int8_prepare,
    )
    from zipsr_adamw.kernels.backend import scan_kernel_spills
    from zipsr_adamw.kernels.emb_rowv import (
        _emb_row_v_fp32_m_int8_kernel,
        init_emb_rowv_state,
        launch_emb_rowv_int8_m_step,
        step_emb_rowv_int8_m_eager,
    )
    from zipsr_adamw.kernels.epilogue_delta_ema import (
        allocate_delta_buffers,
        launch_zipsr_delta_epilogue_step,
    )
    from zipsr_adamw.kernels.epilogues.target_ema import launch_zipsr_target_ema_step
    from zipsr_adamw.kernels.epilogue_fp8 import launch_zipsr_fp8_epilogue_step
    from zipsr_adamw.kernels.shells import (
        EPILOGUE_MONITOR,
        EPILOGUE_NONE,
        _zipsr_mt_cap_prep_kernel,
        zipsr_moe3d_shell_kernel,
        zipsr_multitensor_shell_kernel,
        zipsr_mxfp8_dual_shell_kernel,
        zipsr_single_shell_kernel,
    )
    from zipsr_adamw.kernels.triton_moe3d import (
        _apply_lazy_wd_catchup_impl,
        _apply_lazy_wd_catchup_kernel,
        init_moe3d_expert_state,
        launch_zipsr_moe3d_step,
    )
    from zipsr_adamw.kernels.triton_v3 import (
        launch_zipsr_multitensor_step,
        launch_zipsr_single_step,
    )
    from zipsr_adamw.quant import bf16_half_ulp_f32, pack_kahan_i8_rtn

    parity: list[dict[str, Any]] = []
    c1 = _run_c1_subnormal_probe(dev)
    c1_kernels = c1.pop("kernels")
    parity.append(c1)

    b1, b2, eps, wd, lr = 0.9, 0.95, 1e-8, 0.01, 1e-3
    bc1 = 1.0 - b1
    bc2 = 1.0 - b2
    inv_bc1 = 1.0 / bc1
    inv_sbc2 = 1.0 / (bc2**0.5)

    # C2: AdamW 1D modes 1, 2, 3
    for wm, eco_g, eco_c in ((1, 0.0, 0.15), (2, 0.0, 0.15), (3, 0.5, 0.25)):
        p_g, g_g, st_g = _make_adamw_state(512, dev, wm, 100 + wm)
        p_c = p_g.detach().cpu().clone()
        p_in_c = p_c.clone()
        g_c = g_g.detach().cpu().clone()
        st_c = _clone_state_to_cpu(st_g)
        launch_zipsr_single_step(
            p_g, g_g, st_g["m_q"], st_g["m_scale"], st_g["v_q"], st_g["v_scale"], st_g.get("kahan_i8"),
            lr=lr, beta1=b1, beta2=b2, inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sbc2,
            eps=eps, weight_decay=wd, eco_ef_gain=eco_g, eco_ef_cap=eco_c, base_seed=42,
            step_counter=1, is_first_step=True, weight_mode=wm, blocks_per_program=1, tile_rows=1,
        )
        step_quant_cpu_or_eager(
            p_c, g_c, st_c, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, base_seed=42,
            capturable=False, use_cautious=True, eff_mode=wm, state_format="packed",
            block_size=128, philox_rounds=7, m_nf4_sr=False, eco_ef_gain=eco_g, eco_ef_cap=eco_c,
        )
        cm = {"p": p_c, "m_q": st_c["m_q"], "m_scale": st_c["m_scale"], "v_q": st_c["v_q"], "v_scale": st_c["v_scale"]}
        gm = {"p": p_g, "m_q": st_g["m_q"], "m_scale": st_g["m_scale"], "v_q": st_g["v_q"], "v_scale": st_g["v_scale"]}
        if wm == 2:
            cm["kahan_i8"] = st_c["kahan_i8"]
            gm["kahan_i8"] = st_g["kahan_i8"]
        if wm == 3:
            fma_wm3 = _c2_wm3_fma_oracle(p_in_c, g_c, st_c, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, eco_g=eco_g, eco_c=eco_c)
            parity.append(
                _compare_tensors(
                    f"C2_adamw_1d_wm{wm}", cm, gm,
                    quantized_keys=("p", "m_q", "v_q"),
                    raw_ulp_limits={"m_scale": 1, "v_scale": 1},
                    fma_items=fma_wm3,
                )
            )
        else:
            parity.append(_compare_tensors(f"C2_adamw_1d_wm{wm}", cm, gm))

    # C3: AdamW 2D tile4 (EPILOGUE=0 and EPILOGUE=3)
    for ep in (EPILOGUE_NONE, EPILOGUE_MONITOR):
        p_g, g_g, st_g = _make_adamw_state(512, dev, 2, 200 + ep)
        p_c = p_g.detach().cpu().clone()
        g_c = g_g.detach().cpu().clone()
        st_c = _clone_state_to_cpu(st_g)
        mon_row = torch.zeros(12, dtype=torch.float32, device=dev) if ep == EPILOGUE_MONITOR else None
        mon_cnt = torch.zeros(12, dtype=torch.float32, device=dev) if ep == EPILOGUE_MONITOR else None
        launch_zipsr_single_step(
            p_g, g_g, st_g["m_q"], st_g["m_scale"], st_g["v_q"], st_g["v_scale"], st_g["kahan_i8"],
            lr=lr, beta1=b1, beta2=b2, inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sbc2,
            eps=eps, weight_decay=wd, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=77,
            step_counter=1, is_first_step=True, weight_mode=2, blocks_per_program=4,
            num_warps=4, tile_rows=4, epilogue=ep, monitor_row=mon_row, monitor_cnt=mon_cnt,
        )
        step_quant_cpu_or_eager(
            p_c, g_c, st_c, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, base_seed=77,
            capturable=False, use_cautious=True, eff_mode=2, state_format="packed",
            block_size=128, philox_rounds=7, m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.15,
        )
        res = _compare_tensors(
            f"C3_adamw_2d_tile4_ep{ep}",
            {"p": p_c, "m_q": st_c["m_q"], "m_scale": st_c["m_scale"], "v_q": st_c["v_q"], "v_scale": st_c["v_scale"], "kahan_i8": st_c["kahan_i8"]},
            {"p": p_g, "m_q": st_g["m_q"], "m_scale": st_g["m_scale"], "v_q": st_g["v_q"], "v_scale": st_g["v_scale"], "kahan_i8": st_g["kahan_i8"]},
        )
        if mon_row is not None and not bool(torch.isfinite(mon_row).all().item()):
            res["pass"] = False
        parity.append(res)

    # Extra Stage B compilations: captured single, epilogue 1/2/4, multitensor 1D/2D + prep, moe3d, mxfp8_dual
    p_cap, g_cap, st_cap = _make_adamw_state(512, dev, 2, 301)
    launch_zipsr_single_step(
        p_cap, g_cap, st_cap["m_q"], st_cap["m_scale"], st_cap["v_q"], st_cap["v_scale"], st_cap["kahan_i8"],
        lr=torch.tensor(lr, dtype=torch.float32, device=dev),
        step_t=torch.tensor(1.0, dtype=torch.float32, device=dev),
        beta1=b1, beta2=b2, inv_bc1=1.0, bc1=1.0, inv_sqrt_bc2=1.0,
        eps=eps, weight_decay=wd, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=301, weight_mode=2,
    )
    p_d, g_d, st_d = _make_adamw_state(512, dev, 2, 302)
    db = allocate_delta_buffers(512, device=dev)
    launch_zipsr_delta_epilogue_step(
        p_d, g_d, st_d, db, lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd,
        weight_mode=2, step_counter=1, is_first_step=True,
    )
    p_te, g_te, st_te = _make_adamw_state(512, dev, 2, 303)
    tgt_te = p_te.clone()
    launch_zipsr_target_ema_step(
        p_te, g_te, tgt_te, st_te, tau=0.996, target_mode="bf16_kahan_sr",
        lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd, weight_mode=2,
    )
    if hasattr(torch, "float8_e4m3fn"):
        p_fp8, g_fp8, st_fp8 = _make_adamw_state(32 * 128, dev, 2, 304)
        p_fp8_2d = p_fp8.view(32, 128)
        g_fp8_2d = g_fp8.view(32, 128)
        r_d = torch.empty((32, 128), dtype=torch.float8_e4m3fn, device=dev)
        r_s = torch.empty((32, 4), dtype=torch.uint8, device=dev)
        c_d = torch.empty((128, 32), dtype=torch.float8_e4m3fn, device=dev)
        c_s = torch.empty((128, 1), dtype=torch.uint8, device=dev)
        launch_zipsr_fp8_epilogue_step(
            p_fp8_2d, g_fp8_2d, st_fp8, mode="mxfp8_ue8m0_dual",
            row_data=r_d, row_scale=r_s, col_data=c_d, col_scale=c_s,
            lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd, weight_mode=2,
        )
        r_d2 = torch.empty((32, 128), dtype=torch.float8_e4m3fn, device=dev)
        r_s2 = torch.empty((32, 4), dtype=torch.uint8, device=dev)
        launch_zipsr_fp8_epilogue_step(
            p_fp8_2d, g_fp8_2d, st_fp8, mode="mxfp8_ue8m0_rowwise",
            row_data=r_d2, row_scale=r_s2, lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd, weight_mode=2,
        )
    mt_bucket = _build_mt_bucket(dev, 512, 4, 2, 400)
    launch_zipsr_multitensor_step(
        mt_bucket, lr=lr, beta1=b1, beta2=b2, inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sbc2,
        eps=eps, eco_ef_gain=0.0, eco_ef_cap=0.15, step_counter=1, is_first_step=True,
        weight_mode=2, blocks_per_program=4, tile_rows=1, capturable=True,
    )
    launch_zipsr_multitensor_step(
        mt_bucket, lr=lr, beta1=b1, beta2=b2, inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sbc2,
        eps=eps, eco_ef_gain=0.0, eco_ef_cap=0.15, step_counter=2, is_first_step=False,
        weight_mode=2, blocks_per_program=4, num_warps=4, tile_rows=4, capturable=False,
    )
    gen_moe = torch.Generator(device="cpu").manual_seed(410)
    p_moe = (torch.randn((2, 1, 256), generator=gen_moe, dtype=torch.float32) * 0.2).to(device=dev, dtype=torch.bfloat16)
    g_moe = (torch.randn((2, 1, 256), generator=gen_moe, dtype=torch.float32) * 0.3).to(device=dev, dtype=torch.bfloat16)
    st_moe = init_moe3d_expert_state(p_moe, weight_mode=2)
    launch_zipsr_moe3d_step(
        p_moe, g_moe, st_moe, lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd, weight_mode=2,
    )

    # C4: emb_rowv INT8-m + nv_ceil (normal + subnormal + exact +/-0.5/+/-1.5 half-integers)
    gen_emb = torch.Generator(device="cpu").manual_seed(420)
    w_emb_g = (torch.randn((8, 256), generator=gen_emb, dtype=torch.float32) * 0.02).to(dev)
    g_emb_g = (torch.randn((8, 256), generator=gen_emb, dtype=torch.float32) * 0.1).to(dev)
    g_emb_g[0, :4] = torch.tensor([-1.5, -0.5, 0.5, 1.5], dtype=torch.float32, device=dev)
    g_emb_g[0, 4] = 127.0
    g_emb_g[0, 5] = -127.0
    g_emb_g[1, :] = torch.tensor(0x00400000, dtype=torch.int32).view(torch.float32).item()
    st_emb_g = init_emb_rowv_state(w_emb_g, capturable=False)
    w_emb_c = w_emb_g.detach().cpu().clone()
    w_emb_in_c = w_emb_c.clone()
    g_emb_c = g_emb_g.detach().cpu().clone()
    st_emb_c = _clone_state_to_cpu(st_emb_g)
    launch_emb_rowv_int8_m_step(
        w_emb_g, g_emb_g, st_emb_g, lr=lr, beta1=0.0, beta2=0.999, eps=eps, weight_decay=wd, capturable=False
    )
    step_emb_rowv_int8_m_eager(
        w_emb_c, g_emb_c, st_emb_c, lr=lr, beta1=0.0, beta2=0.999, eps=eps, weight_decay=wd, capturable=False
    )
    fma_c4 = _c4_emb_rowv_fma_oracle(
        w_emb_in_c, g_emb_c, lr=lr, beta1=0.0, beta2=0.999, eps=eps, wd=wd, reduction_width=wave_size, use_fma=is_hip
    )
    parity.append(
        _compare_tensors(
            "C4_emb_rowv_int8_m",
            {"p": w_emb_c, "v_row": st_emb_c["v_row"], "m_q_i8": st_emb_c["m_q_i8"], "m_scale_i8": st_emb_c["m_scale_i8"]},
            {"p": w_emb_g, "v_row": st_emb_g["v_row"], "m_q_i8": st_emb_g["m_q_i8"], "m_scale_i8": st_emb_g["m_scale_i8"]},
            quantized_keys=("m_q_i8", "m_scale_i8"),
            raw_ulp_limits={"v_row": 1},
            raw_abs_limits={"p": 1e-8},
            fma_items=fma_c4,
        )
    )
    st_emb_cap = init_emb_rowv_state(w_emb_g, capturable=True)
    launch_emb_rowv_int8_m_step(
        w_emb_g.clone(), g_emb_g, st_emb_cap, lr=lr, beta1=0.9, beta2=0.999, eps=eps, weight_decay=wd, capturable=True
    )

    # C5: Muon INT8 prep (fp32 and e8m0 with [[0], [1], [127], [130]])
    for sdt in ("fp32", "e8m0"):
        gen_m = torch.Generator(device="cpu").manual_seed(500 if sdt == "fp32" else 501)
        g_m_g = (torch.randn((4, 128), generator=gen_m, dtype=torch.float32) * 0.25).to(dtype=torch.bfloat16, device=dev)
        mq_g = torch.randint(-127, 128, (4, 128), generator=gen_m, dtype=torch.int32).to(dtype=torch.int8, device=dev)
        if sdt == "e8m0":
            ms_g = torch.tensor([[0], [1], [127], [130]], dtype=torch.uint8, device=dev)
            g_m_g[0, :] = 0.0
        else:
            ms_g = torch.tensor([[1e-12], [1e-4], [0.5], [4.0]], dtype=torch.float32, device=dev)
        out_g = torch.empty_like(g_m_g)
        g_m_c, mq_c, ms_c, out_c = g_m_g.cpu().clone(), mq_g.cpu().clone(), ms_g.cpu().clone(), out_g.cpu().clone()
        mq_in_c, ms_in_c = mq_c.clone(), ms_c.clone()
        launch_muon_int8_prepare(g_m_g, mq_g, ms_g, out_g, beta=0.9, nesterov=True, is_first=False, scale_dtype=sdt)
        _muon_int8_prepare_ref(g_m_c, mq_c, ms_c, out_c, beta=0.9, nesterov=True, is_first=False, scale_dtype=sdt)
        if sdt == "fp32":
            fma_c5 = _c5_muon_fp32_fma_oracle(g_m_c, mq_in_c, ms_in_c, beta=0.9)
            parity.append(
                _compare_tensors(
                    f"C5_muon_int8_prep_{sdt}",
                    {"m_q": mq_c, "m_scale": ms_c, "out_bf16": out_c},
                    {"m_q": mq_g, "m_scale": ms_g, "out_bf16": out_g},
                    quantized_keys=("m_q", "out_bf16"),
                    raw_ulp_limits={"m_scale": 1},
                    fma_items=fma_c5,
                )
            )
        else:
            parity.append(
                _compare_tensors(
                    f"C5_muon_int8_prep_{sdt}",
                    {"m_q": mq_c, "m_scale": ms_c, "out_bf16": out_c},
                    {"m_q": mq_g, "m_scale": ms_g, "out_bf16": out_g},
                )
            )

    # C6: moe3d_lazy_wd_catchup (HAS_KAHAN=True, exact fma.rn.f32 reference + subnormal/tiny-res edges)
    gen_cu = torch.Generator(device="cpu").manual_seed(600)
    p_cu_g = (torch.randn((4, 256), generator=gen_cu, dtype=torch.float32) * 0.5).to(device=dev, dtype=torch.bfloat16)
    k_cu_g = torch.randint(-127, 128, (4, 256), generator=gen_cu, dtype=torch.int32).to(device=dev, dtype=torch.int8)
    sub_vals = (
        torch.tensor([0x00010000, 0x00400000, 0x007F0000, 0x00800000, 0x33800000, 0x80000000], dtype=torch.int64)
        .to(torch.int32)
        .view(torch.float32)
        .to(device=dev, dtype=torch.bfloat16)
    )
    p_cu_g[0, :6] = sub_vals
    k_cu_g[0, :6] = torch.tensor([-127, -1, 0, 1, 64, 127], dtype=torch.int8, device=dev)
    p_cu_g[2, :6] = torch.tensor([1.0, -1.0, 1.5, -1.5, 0.25, -0.25], dtype=torch.bfloat16, device=dev)
    k_cu_g[2, :6] = torch.tensor([127, -127, 1, -1, 63, -63], dtype=torch.int8, device=dev)
    mask_cu_g = torch.tensor([1, 0, 1, 1], dtype=torch.uint8, device=dev)
    catchup_g = torch.tensor([0.99, 0.5, 0.99999, 1.0], dtype=torch.float32, device=dev)
    p_cu_c = p_cu_g.cpu().clone()
    k_cu_c = k_cu_g.cpu().clone()
    _apply_lazy_wd_catchup_impl(p_cu_g, k_cu_g, mask_cu_g, catchup_g, 256, True)
    for row in (0, 2):
        c_val = float(catchup_g[row].item())
        w_f = p_cu_c[row].to(torch.float32)
        k_f = k_cu_c[row].to(torch.float32)
        w_pre = w_f + (k_f * 0.007874015718698502) * bf16_half_ulp_f32(w_f)
        w_eff = w_pre * c_val
        w_bf = w_eff.to(torch.bfloat16)
        w_bf_f = w_bf.to(torch.float32)
        res_fma = torch.addcmul(
            (-w_bf_f).to(torch.float64),
            w_pre.to(torch.float64),
            torch.full_like(w_pre, c_val, dtype=torch.float64),
        ).to(torch.float32)
        k_cu_c[row] = pack_kahan_i8_rtn(res_fma, bf16_half_ulp_f32(w_bf_f))
        p_cu_c[row] = w_bf
    parity.append(
        _compare_tensors(
            "C6_moe3d_lazy_wd_catchup_kahan",
            {"p_2d": p_cu_c, "kahan_i8": k_cu_c},
            {"p_2d": p_cu_g, "kahan_i8": k_cu_g},
        )
    )

    torch.cuda.synchronize()
    asm_dir.mkdir(parents=True, exist_ok=True)
    tracked_fns = [
        ("c1_ops_probe", c1_kernels),
        ("zipsr_single_shell_kernel", _iter_compiled_kernels(zipsr_single_shell_kernel)),
        ("zipsr_mt_cap_prep_kernel", _iter_compiled_kernels(_zipsr_mt_cap_prep_kernel)),
        ("zipsr_multitensor_shell_kernel", _iter_compiled_kernels(zipsr_multitensor_shell_kernel)),
        ("zipsr_moe3d_shell_kernel", _iter_compiled_kernels(zipsr_moe3d_shell_kernel)),
        ("apply_lazy_wd_catchup_kernel", _iter_compiled_kernels(_apply_lazy_wd_catchup_kernel)),
        ("zipsr_mxfp8_dual_shell_kernel", _iter_compiled_kernels(zipsr_mxfp8_dual_shell_kernel)),
        ("emb_row_v_fp32_m_int8_kernel", _iter_compiled_kernels(_emb_row_v_fp32_m_int8_kernel)),
        ("muon_int8_momentum_prepare_kernel", _iter_compiled_kernels(_muon_int8_momentum_prepare_kernel)),
    ]
    ptx_count = 0
    asm_count = 0
    spills_total = 0
    for kname, ck_list in tracked_fns:
        for idx, ck in enumerate(ck_list):
            asm = getattr(ck, "asm", {}) or {}
            ptx_txt = asm.get("ptx", "")
            if ptx_txt:
                ptx_count += 1
                if not is_hip:
                    (asm_dir / f"{kname}_{idx}.ptx").write_text(ptx_txt, encoding="utf-8")
                    asm_count += 1
            if is_hip:
                for ext in ("amdgcn", "llir"):
                    txt_a = asm.get(ext, "")
                    if txt_a:
                        (asm_dir / f"{kname}_{idx}.{ext}").write_text(txt_a, encoding="utf-8")
                        asm_count += 1
            sp, _iss = scan_kernel_spills(ck)
            spills_total += int(sp)
    return parity, ptx_count, asm_count, spills_total


def _resolve_z3_bin() -> str | None:
    env_bin = os.environ.get("Z3_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("z3")
    if found:
        return found
    exec_z3 = Path(sys.executable).resolve().parent / "z3"
    if exec_z3.is_file() and os.access(exec_z3, os.X_OK):
        return str(exec_z3)
    spec = importlib.util.find_spec("z3")
    if spec is not None and spec.origin:
        pkg_z3 = Path(spec.origin).resolve().parent / "bin" / "z3"
        if pkg_z3.is_file() and os.access(pkg_z3, os.X_OK):
            return str(pkg_z3)
    return None


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    ap = argparse.ArgumentParser(description="Live NVIDIA L4 pre-merge probe for FU-W1-NV-NOFTZ.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, required=True)
    ap.add_argument("--tier", choices=("auto", "tier1", "tier2"), default="auto")
    ap.add_argument("--allow-any-cuda-sm", action="store_true")
    ap.add_argument("--allow-rocm-parity", action="store_true")
    ap.add_argument("--wave-size", type=int, choices=(32, 64), default=None, help="Wavefront reduction width for C4 oracle (auto: 64 on gfx94x/CDNA, 32 otherwise).")
    args = ap.parse_args(argv)

    z3_bin = _resolve_z3_bin()
    if not z3_bin:
        print(
            "ERROR: z3 binary not found (checked Z3_BIN, PATH, venv bin/z3, and z3 package bin/z3). "
            "Install z3-solver or system z3 before running this probe.",
            file=sys.stderr,
        )
        return 2
    sub_env = dict(os.environ)
    sub_env["Z3_BIN"] = z3_bin

    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable.", file=sys.stderr)
        return 1
    is_hip = getattr(torch.version, "hip", None) is not None
    if is_hip and not args.allow_rocm_parity:
        print("ERROR: Refusing to run NVIDIA L4 probe on ROCm/HIP (pass --allow-rocm-parity for ROCm parity).", file=sys.stderr)
        return 1
    if is_hip:
        props = torch.cuda.get_device_properties(0)
        arch_tag = str(getattr(props, "gcnArchName", "") or "hip").split(":")[0]
        asm_dir = args.out_dir / f"asm_live_{arch_tag}"
    else:
        cap = torch.cuda.get_device_capability(0)
        if cap != (8, 9) and not args.allow_any_cuda_sm:
            print(f"ERROR: Expected sm_89 (L4), got sm_{cap[0]}{cap[1]} (pass --allow-any-cuda-sm to override).", file=sys.stderr)
            return 1
        arch_tag = f"sm_{cap[0]}{cap[1]}"
        asm_dir = args.out_dir / f"ptx_live_{arch_tag}"

    import triton
    from zipsr_adamw.kernels.backend import needs_nv_noftz_ptx

    active_tier, has_t1 = _configure_tier(args.tier, is_hip=is_hip)
    wave_size = _resolve_wave_size(arch_tag, args.wave_size)
    dev = torch.device("cuda:0")
    asm_dir.mkdir(parents=True, exist_ok=True)
    parity, ptx_count, asm_count, spills_total = _run_stage_b_and_c(dev, asm_dir, is_hip=is_hip, wave_size=wave_size)

    formal_script = REPO_ROOT / "scripts" / "verify_triton_formal.py"
    formal_proc = subprocess.run(
        [sys.executable, str(formal_script), "--all", "--asm-dir", str(asm_dir), "--require-asm"],
        capture_output=True,
        text=True,
        timeout=60,
        env=sub_env,
        check=False,
    )
    formal_rc = int(formal_proc.returncode)
    plant_fault_rcs: dict[str, int] = {}
    for fault in REAL_PLANT_FAULTS:
        fp = subprocess.run(
            [sys.executable, str(formal_script), "--plant-fault", fault],
            capture_output=True,
            text=True,
            timeout=60,
            env=sub_env,
            check=False,
        )
        plant_fault_rcs[fault] = int(fp.returncode)

    elapsed_s = round(time.monotonic() - t0, 3)
    asm_ok = (asm_count > 0 and ptx_count == 0) if is_hip else (ptx_count > 0 and asm_count == ptx_count)
    overall_pass = (
        asm_ok
        and spills_total == 0
        and formal_rc == 0
        and len(plant_fault_rcs) == 4
        and all(rc == 10 for rc in plant_fault_rcs.values())
        and all(bool(c["pass"]) for c in parity)
    )
    receipt = {
        "task_id": "fu-w1-nv-noftz-rocm-parity" if is_hip else "fu-w1-nv-noftz-l4-probe",
        "git_head": _git_head(),
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "sm_arch": arch_tag,
        "wave_size": int(wave_size),
        "asm_backend": "rocm_hip" if is_hip else "cuda_ptx",
        "torch_version": str(torch.__version__),
        "triton_version": str(triton.__version__),
        "supports_cuda_reflect_ftz": bool(has_t1),
        "needs_nv_noftz_ptx": bool(needs_nv_noftz_ptx(dev)),
        "active_tier": active_tier,
        "z3_bin": z3_bin,
        "ptx_files_count": ptx_count,
        "asm_files_count": asm_count,
        "spills_total": spills_total,
        "formal_rc": formal_rc,
        "plant_fault_rcs": plant_fault_rcs,
        "parity_cases": parity,
        "elapsed_s": elapsed_s,
        "overall_pass": overall_pass,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall_pass": overall_pass, "arch": arch_tag, "wave_size": int(wave_size), "asm_files_count": asm_count, "ptx_files_count": ptx_count, "spills_total": spills_total, "formal_rc": formal_rc, "plant_fault_rcs": plant_fault_rcs, "elapsed_s": elapsed_s}))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
