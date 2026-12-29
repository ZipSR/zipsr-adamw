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
def launch_zipsr_target_ema_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    use_l1_lut: bool = True,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    blocks_per_program: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    use_triton: bool = True,
    lr_scale: torch.Tensor | None = None,
    cautious_max_scale: float | None = None,
    optimizer: Any | None = None,
) -> tuple[str, torch.Tensor | None]:
    """Launch fused single-pass Target-EMA epilogue shell (or CPU/eager fallback)."""
    check_epilogue_supported(EPILOGUE_TARGET_EMA)
    t_mode_int = validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)
    lr_scale_ok = lr_scale is None or (
        isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
    )
    tau_is_tensor = isinstance(tau, torch.Tensor)
    tau_ok = (not isinstance(tau, torch.Tensor)) or (tau.ndim == 0 and tau.device == dev)
    can_triton = (
        bool(use_triton)
        and TRITON_ZIPSR_AVAILABLE
        and is_triton_device(dev)
        and lr_scale_ok
        and tau_ok
        and p_local.dtype == torch.bfloat16
        and tgt_local.dtype == torch.bfloat16
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and tgt_local.is_contiguous()
        and p_local.numel() >= block_size
        and (p_local.numel() % block_size == 0)
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
    )
    if not can_triton:
        if is_triton_device(dev) and bool(use_triton):
            _warn_target_ema_fallback(dev, target_mode, p_local, g_local, optimizer)
        from ...core.runtime_hooks import get_target_ema_cpu_ref
        tk_out = get_target_ema_cpu_ref()(
            p_local, g_local, tgt_local, st, tau=tau, target_mode=target_mode,
            tgt_kahan=tgt_kahan, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
            weight_decay=weight_decay, base_seed=base_seed, capturable=capturable,
            use_cautious=use_cautious, weight_mode=weight_mode, state_format=state_format,
            block_size=block_size, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr,
            eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale,
            cautious_max_scale=cautious_max_scale,
        )  # fmt: skip
        return "cpu_ref_target_ema", tk_out
    m_q, m_scale, v_q, v_scale, k_raw = extract_and_validate_4bit_state(
        st, state_format, p_local, weight_mode=weight_mode, alloc_kahan_shape=tuple(p_local.shape)
    )
    kahan_ptr = k_raw if k_raw is not None else p_local
    tk_ptr = tgt_kahan if tgt_kahan is not None else p_local
    has_lr_scale = lr_scale is not None
    has_lr_ptr = isinstance(lr, torch.Tensor)
    sa = advance_step_and_validate_lr(
        st, lr=lr, beta1=beta1, beta2=beta2, dev=dev, lr_scale=lr_scale,
        capturable=bool(capturable or tau_is_tensor),
    )  # fmt: skip
    if not sa.ok:
        return "skipped_invalid_lr", tgt_kahan
    use_captured = sa.use_cap
    if use_captured:
        tau_t = tau.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), dtype=torch.float32, device=dev)  # fmt: skip
        lr_val, lr_ptr_arg = (0.0 if has_lr_ptr else float(lr)), (sa.lr_t if has_lr_ptr else p_local)  # fmt: skip
        step_t, step_next, inv_bc1, bc1, inv_sqrt_bc2, is_first_step, tau_val = sa.step_dev, 1, 1.0, 1.0, 1.0, False, 0.0  # fmt: skip
    else:
        step_t, step_next, inv_bc1, bc1, inv_sqrt_bc2, is_first_step = p_local, sa.step_int, sa.inv_bc1, sa.bc1, sa.inv_sqrt_bc2, sa.is_first  # fmt: skip
        tau_t, lr_val, lr_ptr_arg, tau_val = p_local, sa.lr_f, p_local, float(tau)
    prof, bpp, eff_l1, _cm, tbl_f32, tbl_u64, lk, _cb = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_adamw_4bit_target_ema_v3_kernel,
        blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut,
        num_warps=num_warps, num_stages=num_stages, available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    lr_scale_ptr = lr_scale if has_lr_scale else p_local
    zipsr_adamw_4bit_target_ema_v3_kernel[(triton.cdiv(p_local.numel() // block_size, bpp),)](
        p_local, g_local, m_q, m_scale, v_q, v_scale, kahan_ptr,
        tbl_f32, tbl_u64, p_local.numel(), lr_val, lr_ptr_arg, step_t, lr_scale_ptr,
        step_next, float(beta1), float(beta2), inv_bc1, bc1, inv_sqrt_bc2,
        float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap),
        to_signed_i64(base_seed),
        fp8_row_data_ptr=p_local, fp8_row_scale_ptr=m_scale, amax_out_ptr=m_scale, n_cols=1,
        tgt_ptr=tgt_local, tgt_kahan_ptr=tk_ptr, tau=tau_val, tau_ptr=tau_t,
        monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale,
        BLOCKS_PER_PROGRAM=bpp, IS_FIRST_STEP=is_first_step, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr), USE_L1_LUT=eff_l1,
        PHILOX_ROUNDS=int(philox_rounds), CAPTURED_TENSORS=use_captured,
        HAS_LR_PTR=has_lr_ptr, HAS_LR_SCALE=has_lr_scale, CAPTURED_STEP=use_captured,
        LUT_CACHE_MOD=prof.lut_cache_mod, EPILOGUE=EPILOGUE_TARGET_EMA,
        TARGET_MODE=t_mode_int,
        CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(cautious_max_scale),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
        one_m_beta1=1.0 - float(beta1), one_m_beta2=1.0 - float(beta2), **lk,
    )  # fmt: skip
    return "triton_target_ema", tgt_kahan
def _dispatch_target_ema_epilogue(*args: Any, **kwargs: Any) -> tuple[str, torch.Tensor | None]:
    return launch_zipsr_target_ema_step(*args, **kwargs)
register_target_ema_launcher(_dispatch_target_ema_epilogue)
