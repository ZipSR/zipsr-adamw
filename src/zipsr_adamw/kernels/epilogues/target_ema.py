# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unified single-pass delta (`EPILOGUE=4`) and Target-EMA (`EPILOGUE=3`) epilogue launchers."""
from __future__ import annotations

import warnings
from typing import Any

import torch

from ...core.primitives import (
    is_triton_device,
    to_signed_i64,
)
from ...core.runtime_hooks import register_target_ema_launcher
from ...quant import (
    ADAMW4BIT_BLOCK_SIZE,
)
from ..backend import (
    TRITON_ZIPSR_AVAILABLE,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    extract_and_validate_4bit_state,
    needs_nv_noftz_ptx,
    normalize_cautious_max_scale,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
    warn_triton_dtype_fallback_once,
)
from ..shells import (
    check_epilogue_supported,
)
from ..shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_target_ema_v3_kernel,
)
from ..triton_adamw.quant_helpers import (
    EPILOGUE_TARGET_EMA,
)

DELTA_MODE_OVERWRITE_U16: int = 0
DELTA_MODE_XOR_U16: int = 1
DELTA_MODE_MONO_TRIT_1ULP: int = 2
_I32_MAX: int = (1 << 31) - 1
_VALID_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})
from ..epilogue_delta_ema import (
    SUPPORTED_TARGET_EMA_MODES,
    _TARGET_MODE_TO_INT,
    _WARNED_TARGET_EMA_FALLBACK,
)

def validate_target_ema_mode(target_mode: str) -> int:
    if target_mode not in _TARGET_MODE_TO_INT:
        raise ValueError(
            f"Unsupported target_mode={target_mode!r}; expected one of {SUPPORTED_TARGET_EMA_MODES}."
        )
    return _TARGET_MODE_TO_INT[target_mode]
def _warn_target_ema_fallback(
    dev: torch.device,
    target_mode: str,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    optimizer: Any | None,
) -> None:
    if optimizer is not None and not validate_triton_kernel_dtypes(p_local, g_local, strict=False):
        warn_triton_dtype_fallback_once(optimizer, p_local, g_local, stacklevel=10)
        return
    tag = f"{dev.type}:{target_mode}:{p_local.dtype}"
    if tag not in _WARNED_TARGET_EMA_FALLBACK:
        _WARNED_TARGET_EMA_FALLBACK.add(tag)
        warnings.warn(
            f"Target EMA epilogue falling back to eager reference on {dev} "
            f"(dtype={p_local.dtype}, numel={p_local.numel()}).",
            UserWarning,
            stacklevel=3,
        )
def _target_ema_can_triton(
    p_local: torch.Tensor, g_local: torch.Tensor, tgt_local: torch.Tensor,
    kw: dict[str, Any],
) -> bool:
    dev, ls, tau = p_local.device, kw["lr_scale"], kw["tau"]
    ls_ok = ls is None or (isinstance(ls, torch.Tensor) and ls.ndim == 0 and ls.device == dev)
    tau_ok = (not isinstance(tau, torch.Tensor)) or (tau.ndim == 0 and tau.device == dev)
    return (
        bool(kw["use_triton"]) and TRITON_ZIPSR_AVAILABLE and is_triton_device(dev)
        and ls_ok and tau_ok and p_local.dtype == torch.bfloat16 and tgt_local.dtype == torch.bfloat16
        and p_local.is_contiguous() and g_local.is_contiguous() and tgt_local.is_contiguous()
        and p_local.numel() >= kw["bs"] and (p_local.numel() % kw["bs"] == 0)
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
    )


def _dispatch_target_ema_triton(
    p_local: torch.Tensor, g_local: torch.Tensor, tgt_local: torch.Tensor,
    st: dict[str, Any], tgt_kahan: torch.Tensor | None, kw: dict[str, Any],
) -> tuple[str, torch.Tensor | None]:
    dev = p_local.device
    qs = extract_and_validate_4bit_state(
        st, kw["fmt"], p_local, weight_mode=kw["w_mode"], alloc_kahan_shape=tuple(p_local.shape)
    )
    sa = advance_step_and_validate_lr(
        st, lr=kw["lr"], beta1=kw["b1"], beta2=kw["b2"], dev=dev, lr_scale=kw["lr_scale"],
        capturable=bool(kw["cap"] or isinstance(kw["tau"], torch.Tensor)),
    )
    if not sa.ok:
        return "skipped_invalid_lr", tgt_kahan
    has_lr_ptr, has_ls = isinstance(kw["lr"], torch.Tensor), kw["lr_scale"] is not None
    if sa.use_cap:
        tau_t = kw["tau"].to(device=dev, dtype=torch.float32).reshape(()) if isinstance(kw["tau"], torch.Tensor) else torch.tensor(float(kw["tau"]), dtype=torch.float32, device=dev)
        sc = (0.0 if has_lr_ptr else float(kw["lr"]), sa.lr_t if has_lr_ptr else p_local, sa.step_dev, 1, 1.0, 1.0, 1.0, False, 0.0, tau_t)
    else:
        sc = (sa.lr_f, p_local, p_local, sa.step_int, sa.inv_bc1, sa.bc1, sa.inv_sqrt_bc2, sa.is_first, float(kw["tau"]), p_local)
    env = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_adamw_4bit_target_ema_v3_kernel, blocks_per_program=kw["bpp"],
        use_l1_lut=kw["lut"], num_warps=kw["nw"], num_stages=kw["ns"],
        available=TRITON_ZIPSR_AVAILABLE, launch_kwargs_fn=triton_launch_kwargs,
        l1_tables_fn=build_zipsr_v3_l1_tables, profile_fn=resolve_backend_profile,
    )
    zipsr_adamw_4bit_target_ema_v3_kernel[(triton.cdiv(p_local.numel() // kw["bs"], env[1]),)](
        p_local, g_local, qs[0], qs[1], qs[2], qs[3], qs[4] if qs[4] is not None else p_local,
        env[4], env[5], p_local.numel(), sc[0], sc[1], sc[2],
        kw["lr_scale"] if has_ls else p_local, sc[3], float(kw["b1"]), float(kw["b2"]),
        sc[4], sc[5], sc[6], float(kw["eps"]), float(kw["wd"]), float(kw["eco_g"]), float(kw["eco_c"]),
        to_signed_i64(kw["seed"]),
        fp8_row_data_ptr=p_local, fp8_row_scale_ptr=qs[1], amax_out_ptr=qs[1], n_cols=1,
        tgt_ptr=tgt_local, tgt_kahan_ptr=tgt_kahan if tgt_kahan is not None else p_local,
        tau=sc[8], tau_ptr=sc[9], monitor_row_ptr=qs[1], monitor_cnt_ptr=qs[1],
        BLOCKS_PER_PROGRAM=env[1], IS_FIRST_STEP=sc[7], WEIGHT_MODE=int(kw["w_mode"]),
        USE_CAUTIOUS=bool(kw["cautious"]), M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=env[2],
        PHILOX_ROUNDS=int(kw["rounds"]), CAPTURED_TENSORS=sa.use_cap,
        HAS_LR_PTR=has_lr_ptr, HAS_LR_SCALE=has_ls, CAPTURED_STEP=sa.use_cap,
        LUT_CACHE_MOD=env[0].lut_cache_mod, EPILOGUE=EPILOGUE_TARGET_EMA,
        TARGET_MODE=kw["t_mode"], CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
        one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]), **env[6],
    )
    return "triton_target_ema", tgt_kahan


def launch_zipsr_target_ema_step(
    p_local: torch.Tensor, g_local: torch.Tensor, tgt_local: torch.Tensor, st: dict[str, Any], *,
    tau: float | torch.Tensor = 0.996, target_mode: str = "bf16_sr", tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    weight_decay: float = 0.01, base_seed: int = 0, capturable: bool = False, use_cautious: bool = False,
    weight_mode: int = 1, state_format: str = "packed", block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7, m_nf4_sr: bool = False, use_l1_lut: bool = True, eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25, blocks_per_program: int | None = None, num_warps: int | None = None,
    num_stages: int | None = None, use_triton: bool = True, lr_scale: torch.Tensor | None = None,
    cautious_max_scale: float | None = None, optimizer: Any | None = None,
) -> tuple[str, torch.Tensor | None]:
    """Launch fused single-pass Target-EMA epilogue shell (or CPU/eager fallback)."""
    check_epilogue_supported(EPILOGUE_TARGET_EMA)
    t_mode_int = validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}")
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)
    kw = {
        "tau": tau, "t_mode": t_mode_int, "lr": lr, "b1": beta1, "b2": beta2, "eps": eps,
        "wd": weight_decay, "seed": base_seed, "cap": capturable, "cautious": use_cautious,
        "w_mode": weight_mode, "fmt": state_format, "bs": block_size, "rounds": philox_rounds,
        "m_sr": m_nf4_sr, "lut": use_l1_lut, "eco_g": eco_ef_gain, "eco_c": eco_ef_cap,
        "bpp": blocks_per_program, "nw": num_warps, "ns": num_stages,
        "use_triton": use_triton, "lr_scale": lr_scale, "c_max": cautious_max_scale,
    }
    if _target_ema_can_triton(p_local, g_local, tgt_local, kw):
        return _dispatch_target_ema_triton(p_local, g_local, tgt_local, st, tgt_kahan, kw)
    if is_triton_device(p_local.device) and bool(use_triton):
        _warn_target_ema_fallback(p_local.device, target_mode, p_local, g_local, optimizer)
    from ...core.runtime_hooks import get_target_ema_cpu_ref
    tk_out = get_target_ema_cpu_ref()(
        p_local, g_local, tgt_local, st, tau=tau, target_mode=target_mode,
        tgt_kahan=tgt_kahan, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
        weight_decay=weight_decay, base_seed=base_seed, capturable=capturable,
        use_cautious=use_cautious, weight_mode=weight_mode, state_format=state_format,
        block_size=block_size, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr,
        eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale,
        cautious_max_scale=cautious_max_scale,
    )
    return "cpu_ref_target_ema", tk_out
def _dispatch_target_ema_epilogue(*args: Any, **kwargs: Any) -> tuple[str, torch.Tensor | None]:
    return launch_zipsr_target_ema_step(*args, **kwargs)
register_target_ema_launcher(_dispatch_target_ema_epilogue)
