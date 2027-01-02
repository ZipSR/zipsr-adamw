# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Thin launcher & compatibility shim over the unified single Triton device core (`R1`).
All GPU step math lives strictly in `zipsr_adamw.kernels.step_device` and the
addressing shells live in `zipsr_adamw.kernels.shells`.
"""
from __future__ import annotations

import math
import struct
from typing import Any

import torch

from ..core.primitives import to_signed_i64, validate_fsdp2_global_offset_layout
from ..core.primitives import unwrap_local as _unwrap_plain_tensor
from ..quant import ADAMW4BIT_BLOCK_SIZE
from . import backend as _backend
from .backend import (
    _ALLOWED_GRAD_DTYPES,
    _ALLOWED_PARAM_DTYPES,
    _BACKEND_PROFILE_CACHE,
    _L1_TABLE_CACHE,
    _WARNED_MAXNREG_DEVICES,
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_RTN_ECO050,
    WEIGHT_MODE_BF16_SR_NOECO,
    WEIGHT_MODE_FP32_MASTER,
    BackendProfile,
    _detect_hip_family,
    _is_compiling,
    _triton_jit,
    build_zipsr_v3_l1_tables,
    cuda_noftz_launch_kw,
    needs_nv_noftz_ptx,
    normalize_cautious_max_scale,
    prepare_triton_launch_env,
    resolve_backend_profile,
    resolve_effective_tile_rows,
    tl,
    tl_random,
    triton,
    validate_dirty_bitmap,
    validate_triton_kernel_dtypes,
)  # fmt: skip
from .rocm_launch import iter_rocm_cta_chunks
from .shell_helpers import can_use_widevec_step
from .shells import (
    _TRITON_OP_MODE,
    _step_single_captured_impl,
    _step_single_impl,
    _zipsr_mt_cap_prep_kernel,
    check_epilogue_supported,
)
from .shells import (
    zipsr_multitensor_shell_kernel as zipsr_adamw_4bit_multitensor_v3_kernel,
)
from .shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_single_v3_kernel,
)
from .triton_adamw.quant_helpers import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_MONITOR,
    EPILOGUE_NONE,
    _bf16_half_ulp_f32,
    _dequant_dyn4_reg,
    _dequant_inv_dsqrt_dyn4_reg,
    _dequant_nf4_reg,
    _dequant_sqrt_dyn4_reg,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
    _quant_nf4_rtn_reg_mul,
    _quant_nf4_sr_l1_mul,
    _quant_nf4_sr_reg_mul,
    _quant_zipsr_dyn4_l1_nodiv,
    _quant_zipsr_dyn4_reg_nodiv,
)
from .triton_adamw.block_step import _zipsr_adamw_block_step_device as _zipsr_v3_tile_update

__all__ = [
    "BackendProfile", "DEFAULT_BLOCKS_PER_PROGRAM", "TRITON_ZIPSR_AVAILABLE",
    "WEIGHT_MODE_BF16_INT8_KAHAN", "WEIGHT_MODE_BF16_RTN_ECO050", "WEIGHT_MODE_BF16_SR_NOECO",
    "WEIGHT_MODE_FP32_MASTER", "_ALLOWED_GRAD_DTYPES", "_ALLOWED_PARAM_DTYPES",
    "_BACKEND_PROFILE_CACHE", "_L1_TABLE_CACHE", "_WARNED_MAXNREG_DEVICES",
    "_bf16_half_ulp_f32", "_dequant_dyn4_reg", "_dequant_inv_dsqrt_dyn4_reg",
    "_dequant_nf4_reg", "_dequant_sqrt_dyn4_reg", "_detect_hip_family",
    "_fp32_to_bf16_sr_u16_triton", "_is_compiling", "_pack_kahan_i8_rtn_triton",
    "_philox4x32_scalar_hi", "_quant_nf4_rtn_reg_mul", "_quant_nf4_sr_l1_mul",
    "_quant_nf4_sr_reg_mul", "_quant_zipsr_dyn4_l1_nodiv", "_quant_zipsr_dyn4_reg_nodiv",
    "_supports_hip_launch_kwarg", "_supports_maxnreg", "_triton_jit", "_unwrap_plain_tensor",
    "_zipsr_v3_tile_update", "build_zipsr_v3_l1_tables", "launch_zipsr_multitensor_step",
    "launch_zipsr_single_step", "resolve_backend_profile", "tl", "tl_random", "triton",
    "triton_launch_kwargs", "validate_triton_kernel_dtypes",
    "zipsr_adamw_4bit_multitensor_v3_kernel", "zipsr_adamw_4bit_single_v3_kernel",
]  # fmt: skip
def _supports_hip_launch_kwarg(kernel_fn: Any, name: str) -> bool:
    return _backend._supports_hip_launch_kwarg(kernel_fn, name, available=TRITON_ZIPSR_AVAILABLE)
def _supports_maxnreg(kernel_fn: Any) -> bool:
    return _backend._supports_maxnreg(kernel_fn, available=TRITON_ZIPSR_AVAILABLE)
def triton_launch_kwargs(
    device: torch.device | str,
    *,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    kernel_fn: Any = None,
) -> dict[str, Any]:
    return _backend.triton_launch_kwargs(
        device,
        num_warps=num_warps,
        num_stages=num_stages,
        maxnreg=maxnreg,
        waves_per_eu=waves_per_eu,
        kernel_fn=kernel_fn,
        available=TRITON_ZIPSR_AVAILABLE,
    )
def _check_single_numels(pl: tuple[torch.Tensor, ...], n_el: int, kahan_raw: Any) -> torch.Tensor:
    if pl[1].numel() != n_el:
        raise ValueError(f"Gradient numel mismatch: expected {n_el}, got {pl[1].numel()}.")
    if pl[2].numel() != n_el // 2 or pl[4].numel() != n_el // 2:
        raise ValueError(f"Quantized code buffer numel mismatch: expected {n_el // 2}, got m_q={pl[2].numel()}, v_q={pl[4].numel()}.")
    if pl[3].numel() != n_el // ADAMW4BIT_BLOCK_SIZE or pl[5].numel() != n_el // ADAMW4BIT_BLOCK_SIZE:
        raise ValueError(f"Scale buffer numel mismatch: expected {n_el // ADAMW4BIT_BLOCK_SIZE}, got m_scale={pl[3].numel()}, v_scale={pl[5].numel()}.")
    k_pl = torch.empty(0, dtype=torch.int8, device=pl[0].device) if kahan_raw is None else _unwrap_plain_tensor(kahan_raw)
    if kahan_raw is not None:
        if k_pl.device != pl[0].device or not k_pl.is_contiguous():
            raise ValueError(f"kahan must be contiguous on {pl[0].device}, got device={k_pl.device}, contiguous={k_pl.is_contiguous()}.")
        if k_pl.numel() != n_el:
            raise ValueError(f"Kahan buffer numel mismatch: expected {n_el}, got {k_pl.numel()}.")
    return k_pl


def _validate_single_inputs(
    tensors: tuple[Any, ...], kw: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    pl = tuple(_unwrap_plain_tensor(t) for t in tensors[:6])
    validate_triton_kernel_dtypes(pl[0], pl[1], strict=True)
    for _nm, _t in zip(("p", "g", "m_q", "m_scale", "v_q", "v_scale"), pl, strict=True):
        if _t.device != pl[0].device or not _t.is_contiguous():
            raise ValueError(f"{_nm} must be contiguous on {pl[0].device}, got device={_t.device}, contiguous={_t.is_contiguous()}.")
    n_el = pl[0].numel()
    g_blk_off = validate_fsdp2_global_offset_layout(pl[0], kw["g_off"], block_size=ADAMW4BIT_BLOCK_SIZE) if int(kw["g_off"]) != 0 else 0
    if kw["dirty"] is not None:
        validate_dirty_bitmap(kw["dirty"], n_el, pl[0].device, ADAMW4BIT_BLOCK_SIZE)
    if n_el == 0 or (n_el % ADAMW4BIT_BLOCK_SIZE) != 0:
        raise ValueError(f"launch_zipsr_single_step requires non-empty numel divisible by {ADAMW4BIT_BLOCK_SIZE}, got {n_el}.")
    return pl[0], pl[1], pl[2], pl[3], pl[4], pl[5], _check_single_numels(pl, n_el, tensors[6]), n_el, g_blk_off


def _validate_monitor_bufs(
    dev: torch.device,
    mon_row: Any,
    mon_cnt: Any,
    is_cap: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mon_row is None or mon_cnt is None:
        raise ValueError("EPILOGUE_MONITOR requires non-None monitor_row and monitor_cnt buffers.")
    if is_cap:
        raise ValueError("EPILOGUE_MONITOR is not supported with capturable/Tensor-lr launch.")
    m_row = _unwrap_plain_tensor(mon_row)
    m_cnt = _unwrap_plain_tensor(mon_cnt)
    for buf in (m_row, m_cnt):
        if buf.dtype is not torch.float32 or buf.device != dev or not buf.is_contiguous() or buf.numel() < 12:
            raise ValueError(
                "EPILOGUE_MONITOR requires contiguous float32 monitor_row/monitor_cnt "
                "with numel >= 12 on param device."
            )
    return m_row, m_cnt


def _dispatch_single_captured(
    vt: tuple[Any, ...],
    env: tuple[Any, ...],
    eff_tr: int,
    lr_sc_t: torch.Tensor,
    non_tile2d: bool,
    kw: dict[str, Any],
) -> None:
    if non_tile2d:
        raise ValueError(
            "Capturable single-step launch does not support global_elem_offset, "
            "dirty_bitmap, skip_zero_dirty_store, or in_place_donated=False."
        )
    if kw["step_t"] is None:
        raise ValueError(
            "Capturable Triton launch with Tensor lr/bias-correction requires 0-D Tensor step_t "
            "(avoids float(0-D Tensor) host synchronization)."
        )
    lr_t = (
        kw["lr"].to(device=vt[0].device, dtype=torch.float32).reshape(())
        if isinstance(kw["lr"], torch.Tensor)
        else torch.full((), float(kw["lr"]), dtype=torch.float32, device=vt[0].device)
    )
    fn = (
        torch.ops.zipsr_adamw.step_single_captured
        if _TRITON_OP_MODE in ("triton_op", "custom_op")
        else _step_single_captured_impl
    )
    fn(
        vt[0], vt[1], vt[2], vt[3], vt[4], vt[5], vt[6],
        lr_sc_t, env[4], env[5], lr_t,
        kw["step_t"].to(device=vt[0].device, dtype=torch.int64).reshape(()),
        float(kw["b1"]), float(kw["b2"]), float(kw["eps"]), float(kw["wd"]),
        float(kw["eco_g"]), float(kw["eco_c"]), to_signed_i64(int(kw["seed"])),
        env[1], int(kw["w_mode"]), bool(kw["cautious"]), bool(kw["m_sr"]),
        bool(env[2]), int(kw["rounds"]), kw["lr_scale"] is not None,
        int(env[6]["num_warps"]), int(env[6]["num_stages"]),
        int(env[6]["maxnreg"]) if "maxnreg" in env[6] else -1, env[3],
        int(env[6]["waves_per_eu"]) if "waves_per_eu" in env[6] else -1,
        env[7], normalize_cautious_max_scale(kw["c_max"]), eff_tr,
    )


def _dispatch_single_direct(
    vt: tuple[Any, ...],
    env: tuple[Any, ...],
    eff_tr: int,
    eff_wide: int,
    lr_sc_t: torch.Tensor,
    mon: tuple[Any, Any],
    kw: dict[str, Any],
) -> None:
    bm_arg = kw["dirty"] if kw["dirty"] is not None else vt[3]
    total_ctas = triton.cdiv(vt[7] // ADAMW4BIT_BLOCK_SIZE, env[1])
    for c_off, c_ctas in iter_rocm_cta_chunks(vt[0].device, total_ctas, int(env[6]["num_warps"])):
        zipsr_adamw_4bit_single_v3_kernel[(c_ctas,)](
            vt[0], vt[1], vt[2], vt[3], vt[4], vt[5], vt[6], env[4], env[5],
            vt[7], float(kw["lr"]), vt[0], vt[0], lr_sc_t, int(kw["step"]),
            float(kw["b1"]), float(kw["b2"]), float(kw["ib1"]), float(kw["bc1"]),
            float(kw["ib2"]), float(kw["eps"]), float(kw["wd"]),
            float(kw["eco_g"]), float(kw["eco_c"]), to_signed_i64(int(kw["seed"])),
            monitor_row_ptr=(mon[0] if mon[0] is not None else vt[3]),
            monitor_cnt_ptr=(mon[1] if mon[1] is not None else vt[3]),
            BLOCKS_PER_PROGRAM=env[1], IS_FIRST_STEP=bool(kw["is_first"]),
            WEIGHT_MODE=int(kw["w_mode"]), USE_CAUTIOUS=bool(kw["cautious"]),
            M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=bool(env[2]),
            PHILOX_ROUNDS=int(kw["rounds"]), CAPTURED_TENSORS=False,
            HAS_LR_SCALE=(kw["lr_scale"] is not None), LUT_CACHE_MOD=env[3],
            EPILOGUE=int(kw["ep"]), M_CODEBOOK=env[7],
            CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
            TILE_ROWS=eff_tr, IN_PLACE_DONATED=bool(kw["in_place"]),
            SKIP_ZERO_DIRTY_STORE=bool(kw["skip_zd"]),
            HAS_DIRTY_BITMAP=(kw["dirty"] is not None), dirty_bitmap_ptr=bm_arg,
            HAS_GLOBAL_BLOCK_OFFSET=(vt[8] != 0), global_block_offset=vt[8],
            HAS_CTA_OFFSET=(c_off > 0), cta_offset=c_off,
            NV_NOFTZ_PTX=needs_nv_noftz_ptx(vt[0].device),
            one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]),
            WIDE_BLOCK_ELEMS=eff_wide, **env[6],
        )


def _dispatch_single_step(
    vt: tuple[Any, ...],
    env: tuple[Any, ...],
    eff_tr: int,
    eff_wide: int,
    non_tile2d: bool,
    kw: dict[str, Any],
) -> None:
    lr_sc_t = (
        kw["lr_scale"].to(device=vt[0].device, dtype=torch.float32).reshape(())
        if kw["lr_scale"] is not None
        else torch.empty(0, dtype=torch.float32, device=vt[0].device)
    )
    is_cap = any(
        isinstance(x, torch.Tensor)
        for x in (kw["lr"], kw["step_t"], kw["ib1"], kw["bc1"], kw["ib2"])
    )
    mon = (
        _validate_monitor_bufs(vt[0].device, kw["mon_row"], kw["mon_cnt"], is_cap)
        if int(kw["ep"]) == EPILOGUE_MONITOR
        else (kw["mon_row"], kw["mon_cnt"])
    )
    if is_cap:
        _dispatch_single_captured(vt, env, eff_tr, lr_sc_t, non_tile2d, kw)
        return
    if int(kw["ep"]) == EPILOGUE_MONITOR or non_tile2d or eff_wide > 0:
        _dispatch_single_direct(vt, env, eff_tr, eff_wide, lr_sc_t, mon, kw)
        return
    run_fn = (
        torch.ops.zipsr_adamw.step_single
        if _TRITON_OP_MODE in ("triton_op", "custom_op")
        else _step_single_impl
    )
    run_fn(
        vt[0], vt[1], vt[2], vt[3], vt[4], vt[5], vt[6], lr_sc_t, env[4], env[5],
        float(kw["lr"]), int(kw["step"]), float(kw["b1"]), float(kw["b2"]),
        float(kw["ib1"]), float(kw["bc1"]), float(kw["ib2"]), float(kw["eps"]),
        float(kw["wd"]), float(kw["eco_g"]), float(kw["eco_c"]),
        to_signed_i64(int(kw["seed"])), env[1], bool(kw["is_first"]),
        int(kw["w_mode"]), bool(kw["cautious"]), bool(kw["m_sr"]),
        bool(env[2]), int(kw["rounds"]), kw["lr_scale"] is not None,
        int(env[6]["num_warps"]), int(env[6]["num_stages"]),
        int(env[6]["maxnreg"]) if "maxnreg" in env[6] else -1, env[3],
        int(env[6]["waves_per_eu"]) if "waves_per_eu" in env[6] else -1,
        env[7], normalize_cautious_max_scale(kw["c_max"]), eff_tr,
    )


def launch_zipsr_single_step(
    p: torch.Tensor, g: torch.Tensor, m_q: torch.Tensor, m_scale: torch.Tensor,
    v_q: torch.Tensor, v_scale: torch.Tensor, kahan: torch.Tensor | None, *,
    lr: float | torch.Tensor, beta1: float, beta2: float, inv_bc1: float | torch.Tensor,
    bc1: float | torch.Tensor, inv_sqrt_bc2: float | torch.Tensor, eps: float, weight_decay: float,
    eco_ef_gain: float, eco_ef_cap: float, base_seed: int, step_t: torch.Tensor | None = None,
    step_counter: int = 0, blocks_per_program: int | None = None, is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO, use_cautious: bool = True,
    m_stochastic: bool = False, use_l1_lut: bool = True, philox_rounds: int = 7,
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, lr_scale: torch.Tensor | None = None,
    epilogue: int = EPILOGUE_NONE, monitor_row: torch.Tensor | None = None,
    monitor_cnt: torch.Tensor | None = None, m_codebook: str = "nf4",
    cautious_max_scale: float | None = None, tile_rows: int | None = None,
    in_place_donated: bool = True, skip_zero_dirty_store: bool = False,
    dirty_bitmap: torch.Tensor | None = None, global_elem_offset: int = 0,
) -> None:
    """Launch the single-tensor Triton shell with strict validation and backend guards."""
    if not in_place_donated and skip_zero_dirty_store:
        raise ValueError("skip_zero_dirty_store=True requires in_place_donated=True.")
    check_epilogue_supported(epilogue)
    eff_ep = EPILOGUE_NONE if (int(epilogue) == EPILOGUE_MONITOR and _is_compiling()) else int(epilogue)
    if eff_ep == EPILOGUE_DIRTY_XOR_DELTA:
        raise NotImplementedError("Use kernels.epilogue_delta_ema.launch_zipsr_delta_epilogue_step for EPILOGUE_DIRTY_XOR_DELTA (4).")
    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    kw = {
        "lr": lr, "b1": beta1, "b2": beta2, "ib1": inv_bc1, "bc1": bc1, "ib2": inv_sqrt_bc2,
        "eps": eps, "wd": weight_decay, "eco_g": eco_ef_gain, "eco_c": eco_ef_cap,
        "seed": base_seed, "step_t": step_t, "step": step_counter, "is_first": is_first_step,
        "w_mode": weight_mode, "cautious": use_cautious, "m_sr": m_stochastic, "rounds": philox_rounds,
        "lr_scale": lr_scale, "ep": eff_ep, "mon_row": monitor_row, "mon_cnt": monitor_cnt,
        "c_max": cautious_max_scale, "in_place": in_place_donated,
        "skip_zd": skip_zero_dirty_store, "dirty": dirty_bitmap, "g_off": global_elem_offset,
    }
    vt = _validate_single_inputs((p, g, m_q, m_scale, v_q, v_scale, kahan), kw)
    env = prepare_triton_launch_env(
        vt[0].device, kernel_fn=zipsr_adamw_4bit_single_v3_kernel,
        blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut, m_codebook=m_codebook,
        num_warps=num_warps, num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu,
        available=TRITON_ZIPSR_AVAILABLE, launch_kwargs_fn=triton_launch_kwargs,
        l1_tables_fn=build_zipsr_v3_l1_tables, profile_fn=resolve_backend_profile,
    )
    non_tile2d = (vt[8] != 0) or (not in_place_donated) or bool(skip_zero_dirty_store) or (dirty_bitmap is not None)
    wv = env[0].widevec_block_elems
    eff_wide = wv if (not non_tile2d and can_use_widevec_step(wv, vt[7] // ADAMW4BIT_BLOCK_SIZE, env[1], eff_ep, (vt[0], vt[1], vt[2], vt[4]), (vt[3], vt[5]))) else 0
    eff_tr, env[6]["num_warps"] = resolve_effective_tile_rows(env[0], env[1], int(env[6]["num_warps"]), eff_ep, requested_tile_rows=(1 if non_tile2d else tile_rows))
    _dispatch_single_step(vt, env, eff_tr, eff_wide, non_tile2d, kw)


def _mt_compile_fallback(bucket: dict[str, Any], eff_offs: list[int], inv_gs: float, kw: dict[str, Any]) -> None:
    for idx, entry in enumerate(bucket["entries"]):
        g_arg = entry["g"] if inv_gs == 1.0 else (entry["g"].to(torch.float32) * inv_gs)
        launch_zipsr_single_step(
            entry["p"], g_arg, entry["m_q"], entry["m_scale"], entry["v_q"], entry["v_scale"],
            entry.get("kahan"), lr=kw["lr"], beta1=kw["b1"], beta2=kw["b2"], inv_bc1=kw["ib1"],
            bc1=kw["bc1"], inv_sqrt_bc2=kw["ib2"], eps=kw["eps"], weight_decay=entry["wd"],
            eco_ef_gain=kw["eco_g"], eco_ef_cap=kw["eco_c"], base_seed=entry["seed"],
            step_counter=kw["step"], blocks_per_program=kw["bpp"], is_first_step=kw["is_first"],
            weight_mode=kw["w_mode"], use_cautious=kw["cautious"], m_stochastic=kw["m_sr"],
            use_l1_lut=kw["lut"], philox_rounds=kw["rounds"], num_warps=kw["nw"],
            num_stages=kw["ns"], maxnreg=kw["maxnreg"], waves_per_eu=kw["wpe"],
            epilogue=EPILOGUE_NONE, m_codebook=kw["cb"], cautious_max_scale=kw["c_max"],
            tile_rows=kw["tile_rows"], global_elem_offset=eff_offs[idx],
        )


def _mt_prep_scalars(
    bucket: dict[str, Any], device: torch.device, n_t: int, env_tbl: torch.Tensor, kw: dict[str, Any]
) -> tuple[torch.Tensor, tuple[float, int, float, float, float, bool]]:
    if not kw["cap"]:
        return env_tbl, (float(kw["lr"]), int(kw["step"]), float(kw["ib1"]), float(kw["bc1"]), float(kw["ib2"]), bool(kw["is_first"]))
    cap_ptr = bucket["cap_scalars"]
    lr_is_t = isinstance(kw["lr"], torch.Tensor)
    lr_dev, lr_val = (kw["lr"].to(device=device, dtype=torch.float32).reshape(()), 0.0) if lr_is_t else (cap_ptr, float(kw["lr"]))
    _zipsr_mt_cap_prep_kernel[(1,)](
        bucket["step_ptrs"], n_t, lr_dev, lr_val, float(kw["b1"]), float(kw["b2"]), cap_ptr,
        LR_FROM_PTR=lr_is_t, BLOCK=128, NV_NOFTZ_PTX=needs_nv_noftz_ptx(device), **cuda_noftz_launch_kw(device),
    )
    return cap_ptr, (0.0, 0, 1.0, 1.0, 1.0, False)


def _resolve_mt_tile_rows(
    env: tuple[Any, ...], has_elem_offsets: bool, tile_rows: int | None, ep: int
) -> tuple[int, int]:
    req_tr = 1 if has_elem_offsets else tile_rows
    return resolve_effective_tile_rows(
        env[0], env[1], int(env[6]["num_warps"]), ep, requested_tile_rows=req_tr
    )


def _mt_launch_bucket(
    bucket: dict[str, Any], eff_offs: list[int], has_offs: bool, inv_gs: float, kw: dict[str, Any]
) -> None:
    if not kw["cap"] and any(isinstance(x, torch.Tensor) for x in (kw["lr"], kw["ib1"], kw["bc1"], kw["ib2"])):
        raise ValueError("launch_zipsr_multitensor_step requires scalar float hparams unless capturable=True.")
    env = prepare_triton_launch_env(
        bucket["device"], kernel_fn=zipsr_adamw_4bit_multitensor_v3_kernel, blocks_per_program=kw["bpp"],
        use_mt_bpp=True, use_l1_lut=kw["lut"], m_codebook=kw["cb"], num_warps=kw["nw"],
        num_stages=kw["ns"], maxnreg=kw["maxnreg"], waves_per_eu=kw["wpe"],
        available=TRITON_ZIPSR_AVAILABLE, launch_kwargs_fn=triton_launch_kwargs,
        l1_tables_fn=build_zipsr_v3_l1_tables, profile_fn=resolve_backend_profile,
    )
    if "blocks_per_program" in bucket and env[1] != int(bucket["blocks_per_program"]):
        raise ValueError(f"Multi-tensor bucket built with blocks_per_program={bucket['blocks_per_program']}, got {env[1]}.")
    eff_wide = env[0].widevec_block_elems if (env[0].widevec_block_elems > 0 and all(can_use_widevec_step(env[0].widevec_block_elems, int(e["p"].numel()) // ADAMW4BIT_BLOCK_SIZE, env[1], int(kw["ep"]), (e["p"], e["g"], e["m_q"], e["v_q"]), (e["m_scale"], e["v_scale"]), has_elem_offsets=has_offs) for e in bucket["entries"])) else 0
    eff_tr, env[6]["num_warps"] = _resolve_mt_tile_rows(env, has_offs, kw["tile_rows"], int(kw["ep"]))
    offs_dev = (torch.tensor(eff_offs, dtype=torch.int64, device=bucket["device"]) if kw["elem_offs"] is not None else bucket["elem_offsets"]) if has_offs else bucket["n_blks"]
    cap_ptr, sc = _mt_prep_scalars(bucket, bucket["device"], int(bucket["n_tensors"]), env[4], kw)
    for c_off, c_ctas in iter_rocm_cta_chunks(bucket["device"], int(bucket["total_ctas"]), int(env[6]["num_warps"])):
        zipsr_adamw_4bit_multitensor_v3_kernel[(c_ctas,)](
            bucket["p_ptrs"], bucket["g_ptrs"], bucket["mq_ptrs"], bucket["ms_ptrs"],
            bucket["vq_ptrs"], bucket["vs_ptrs"], bucket["kahan_ptrs"],
            bucket["cta_starts"], bucket["n_blks"], bucket["seeds"], bucket["wds"],
            env[4], env[5], int(bucket["n_tensors"]), sc[0], sc[1], float(kw["b1"]), float(kw["b2"]), sc[2], sc[3], sc[4],
            float(kw["eps"]), float(kw["eco_g"]), float(kw["eco_c"]),
            monitor_row_ptr=kw["mon_row"] if kw["mon_row"] is not None else env[4],
            monitor_cnt_ptr=kw["mon_cnt"] if kw["mon_cnt"] is not None else env[4],
            cap_scalars_ptr=cap_ptr, BLOCKS_PER_PROGRAM=env[1], LOG2_T=max(1, int(bucket["n_tensors"]).bit_length()),
            P_IS_BF16=bool(bucket["p_is_bf16"]), G_IS_BF16=bool(bucket["g_is_bf16"]),
            IS_FIRST_STEP=sc[5], WEIGHT_MODE=int(kw["w_mode"]), USE_CAUTIOUS=bool(kw["cautious"]),
            M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=bool(env[2]), PHILOX_ROUNDS=int(kw["rounds"]),
            LUT_CACHE_MOD=env[3], EPILOGUE=int(kw["ep"]), M_CODEBOOK=env[7],
            CAPTURED_SCALARS=bool(kw["cap"]), UNIFORM_CTAS_PER_TENSOR=int(bucket.get("uniform_ctas_per_tensor", 0)),
            CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]), TILE_ROWS=eff_tr,
            HAS_CTA_OFFSET=(c_off > 0), cta_offset=c_off, NV_NOFTZ_PTX=needs_nv_noftz_ptx(bucket["device"]),
            one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]),
            HAS_ELEM_OFFSETS=has_offs, elem_offsets_ptr=offs_dev,
            HAS_GRAD_SCALE=(inv_gs != 1.0), inv_grad_scale=inv_gs, WIDE_BLOCK_ELEMS=eff_wide, **env[6],
        )


def launch_zipsr_multitensor_step(
    bucket: dict[str, Any], *, lr: float | torch.Tensor, beta1: float, beta2: float,
    inv_bc1: float | torch.Tensor, bc1: float | torch.Tensor, inv_sqrt_bc2: float | torch.Tensor,
    eps: float, eco_ef_gain: float, eco_ef_cap: float, step_counter: int = 0,
    blocks_per_program: int | None = None, is_first_step: bool = False,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO, use_cautious: bool = True,
    m_stochastic: bool = False, use_l1_lut: bool = True, philox_rounds: int = 7,
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, epilogue: int = EPILOGUE_NONE,
    monitor_row: torch.Tensor | None = None, monitor_cnt: torch.Tensor | None = None,
    m_codebook: str = "nf4", capturable: bool = False, cautious_max_scale: float | None = None,
    tile_rows: int | None = None, elem_offsets: tuple[int, ...] | list[int] | None = None,
    inv_grad_scale: float = 1.0,
) -> None:
    """Launch batched multi-tensor shell in eager mode, or single-tensor `triton_op` if compiling."""
    inv_gs = float(inv_grad_scale)
    if not math.isfinite(inv_gs) or inv_gs <= 0.0:
        raise ValueError(f"inv_grad_scale must be finite and > 0, got {inv_grad_scale!r}.")
    inv_gs = struct.unpack("<f", struct.pack("<f", inv_gs))[0]
    check_epilogue_supported(epilogue)
    eff_ep = EPILOGUE_NONE if (int(epilogue) == EPILOGUE_MONITOR and _is_compiling()) else int(epilogue)
    if eff_ep == EPILOGUE_DIRTY_XOR_DELTA:
        raise NotImplementedError("Use kernels.epilogue_delta_ema.launch_zipsr_multitensor_delta_epilogue_step for EPILOGUE_DIRTY_XOR_DELTA (4).")
    if elem_offsets is not None and len(elem_offsets) != len(bucket["entries"]):
        raise ValueError(f"elem_offsets length {len(elem_offsets)} != n_tensors {len(bucket['entries'])}.")
    eff_offs = [int(elem_offsets[i]) if elem_offsets is not None else int(e.get("elem_offset", 0)) for i, e in enumerate(bucket["entries"])]
    has_offs = any(o != 0 for o in eff_offs)
    for e, off in zip(bucket["entries"], eff_offs, strict=True):
        if has_offs and off != 0:
            validate_fsdp2_global_offset_layout(e["p"], off, block_size=ADAMW4BIT_BLOCK_SIZE)
    kw = {
        "lr": lr, "b1": beta1, "b2": beta2, "ib1": inv_bc1, "bc1": bc1, "ib2": inv_sqrt_bc2,
        "eps": eps, "eco_g": eco_ef_gain, "eco_c": eco_ef_cap, "step": step_counter,
        "bpp": blocks_per_program, "is_first": is_first_step, "w_mode": weight_mode,
        "cautious": use_cautious, "m_sr": m_stochastic, "lut": use_l1_lut, "rounds": philox_rounds,
        "nw": num_warps, "ns": num_stages, "maxnreg": maxnreg, "wpe": waves_per_eu,
        "ep": eff_ep, "mon_row": monitor_row, "mon_cnt": monitor_cnt, "cb": m_codebook,
        "cap": capturable, "c_max": cautious_max_scale, "tile_rows": tile_rows, "elem_offs": elem_offsets,
    }
    if _is_compiling():
        _mt_compile_fallback(bucket, eff_offs, inv_gs, kw)
        return
    if not TRITON_ZIPSR_AVAILABLE:
        raise RuntimeError("Triton is not installed; use the PyTorch CPU/eager fallback.")
    if eff_ep == EPILOGUE_MONITOR and (monitor_row is None or monitor_cnt is None):
        raise ValueError("EPILOGUE_MONITOR requires non-None monitor_row and monitor_cnt buffers.")
    _mt_launch_bucket(bucket, eff_offs, has_offs, inv_gs, kw)
