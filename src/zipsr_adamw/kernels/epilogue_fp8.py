# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Single-pass BF16-SR + FP8 / MXFP8 epilogue launcher over the unified Triton core (`R1`).
All GPU step math delegates to `core/kernels/shells.py` (`zipsr_single_shell_kernel` with
`EPILOGUE=EPILOGUE_FP8_MXFP8` and `zipsr_mxfp8_dual_shell_kernel`).
"""
from __future__ import annotations
import warnings
from typing import Any
import torch
from ..core.primitives import to_signed_i64
from ..core.runtime_hooks import register_fp8_epilogue_launcher
from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import ADAMW4BIT_BLOCK_SIZE
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    needs_nv_noftz_ptx,
    extract_and_validate_4bit_state,
    normalize_cautious_max_scale,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
    warn_triton_dtype_fallback_once,
)
from .shells import (
    check_epilogue_supported,
)
from .shells import (
    zipsr_mxfp8_dual_shell_kernel as zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)
from .shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
)
from .triton_adamw.quant_helpers import (
    EPILOGUE_FP8_MXFP8,
    FP8_SUBMODE_FP8_ROWWISE,
    FP8_SUBMODE_FP8_TENSORWISE,
    FP8_SUBMODE_MXFP8_ROWWISE,
    _f32_to_e8m0_rceil_triton,
)
SUPPORTED_FP8_EPILOGUE_MODES: tuple[str, ...] = (
    "mxfp8_ue8m0_rowwise",
    "mxfp8_ue8m0_dual",
    "fp8_rowwise",
    "fp8_tensorwise",
)
FP8_E4M3FN_MAX: float = 448.0
MXFP8_BLOCK_SIZE: int = 32
E8M0_BIAS: int = 127
E8M0_MAX_BIASED_EXP: int = 254
_MODE_TO_EPILOGUE_INT: dict[str, int] = {
    "mxfp8_ue8m0_rowwise": FP8_SUBMODE_MXFP8_ROWWISE,
    "fp8_rowwise": FP8_SUBMODE_FP8_ROWWISE,
    "fp8_tensorwise": FP8_SUBMODE_FP8_TENSORWISE,
}
_WARNED_FP8_FALLBACK_KEYS: set[str] = set()
_FP8_E4M3FN_DTYPE = getattr(torch, "float8_e4m3fn", None)
def _require_fp8_e4m3fn() -> torch.dtype:
    if _FP8_E4M3FN_DTYPE is None:
        raise RuntimeError("This PyTorch build does not expose torch.float8_e4m3fn.")
    return _FP8_E4M3FN_DTYPE
def _e8m0_u8_to_rcp_fp32_ref(e8m0_u8: torch.Tensor) -> torch.Tensor:
    """Return exact IEEE-754 float32 reciprocal `2^(127 - e8m0)` for `e8m0 in [0, 254]`."""
    e_i32 = e8m0_u8.to(dtype=torch.int32)
    rcp_bits = torch.where(
        e_i32 == E8M0_MAX_BIASED_EXP,
        torch.full_like(e_i32, 0x00400000),
        (E8M0_MAX_BIASED_EXP - e_i32) << 23,
    )
    return rcp_bits.view(torch.float32)
def f32_to_e8m0_rceil_ref(
    amax: torch.Tensor, *, max_finite: float = FP8_E4M3FN_MAX
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert non-negative FP32 `amax` to round-up UE8M0 `(e8m0_u8, rcp_fp32)`."""
    a = amax.to(dtype=torch.float32)
    is_special_zero = torch.isnan(a) | (a <= 0.0)
    is_pos_inf = torch.isposinf(a)
    u = torch.where(is_special_zero | is_pos_inf, torch.ones_like(a), a / float(max_finite)).view(torch.int32)
    exp_bits = (u >> 23) & 0xFF
    raw_e = torch.where(
        exp_bits == 0,
        (u > 0x00400000).to(dtype=torch.int32),
        exp_bits + ((u & 0x7FFFFF) != 0).to(dtype=torch.int32),
    )
    raw_e = torch.clamp(raw_e, min=0, max=E8M0_MAX_BIASED_EXP)
    raw_e = torch.where(is_pos_inf, torch.full_like(raw_e, E8M0_MAX_BIASED_EXP), raw_e)
    e8m0_u8 = torch.where(is_special_zero, torch.full_like(raw_e, E8M0_BIAS), raw_e).to(dtype=torch.uint8)
    return e8m0_u8, _e8m0_u8_to_rcp_fp32_ref(e8m0_u8)
def validate_fp8_epilogue_shape(mode: str, shape: tuple[int, ...]) -> None:
    """Validate parameter shape against epilogue mode alignment rules (fail-closed)."""
    if mode not in SUPPORTED_FP8_EPILOGUE_MODES:
        raise ValueError(
            f"Unsupported fp8 epilogue mode {mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}"
        )
    if mode == "fp8_tensorwise":
        if len(shape) == 0 or any(d <= 0 for d in shape):
            raise ValueError(f"fp8_tensorwise requires non-empty tensor shape, got {shape}")
        return
    if len(shape) != 2:
        raise ValueError(f"EPILOGUE mode={mode!r} requires a 2D tensor [R, C], got shape={shape}")
    rows, cols = int(shape[0]), int(shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"EPILOGUE mode={mode!r} requires positive [R, C], got shape={shape}")
    if mode in ("mxfp8_ue8m0_rowwise", "fp8_rowwise"):
        if cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(f"{mode} requires C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}")
    elif mode == "mxfp8_ue8m0_dual":
        if rows % MXFP8_BLOCK_SIZE != 0 or cols % ADAMW4BIT_BLOCK_SIZE != 0:
            raise ValueError(
                f"mxfp8_ue8m0_dual requires R % {MXFP8_BLOCK_SIZE} == 0 and "
                f"C % {ADAMW4BIT_BLOCK_SIZE} == 0, got shape={shape}"
            )
def _apply_valid_mask_f32(w_f32: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        return w_f32
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must be bool, got {valid_mask.dtype}")
    return torch.where(valid_mask.to(device=w_f32.device).expand_as(w_f32), w_f32, torch.zeros_like(w_f32))
def quantize_mxfp8_ue8m0_rowwise_ref(w_bf16: torch.Tensor, *, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., C]` (`C % 32 == 0`) BF16/FP32 tensor to MXFP8 `(float8_e4m3fn, uint8)`."""
    fp8_dt = _require_fp8_e4m3fn()
    if w_bf16.ndim < 1 or w_bf16.shape[-1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"quantize_mxfp8_ue8m0_rowwise_ref requires last dim % {MXFP8_BLOCK_SIZE} == 0, "
            f"got shape={tuple(w_bf16.shape)}"
        )
    w_f32 = _apply_valid_mask_f32(w_bf16.to(dtype=torch.float32), valid_mask)
    orig_shape = w_f32.shape
    w_blk = w_f32.reshape(*orig_shape[:-1], orig_shape[-1] // MXFP8_BLOCK_SIZE, MXFP8_BLOCK_SIZE)
    e8m0_u8, rcp_fp32 = f32_to_e8m0_rceil_ref(w_blk.abs().amax(dim=-1))
    q_f32 = torch.clamp(w_blk * rcp_fp32.unsqueeze(-1), min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.reshape(orig_shape).to(dtype=fp8_dt).contiguous(), e8m0_u8.contiguous()
def _validate_fp8_buffer_dtype(name: str, buf: torch.Tensor | None, fp8_dt: torch.dtype) -> None:
    if buf is not None and buf.dtype != fp8_dt:
        raise TypeError(
            f"{name} must have dtype {fp8_dt}, got {buf.dtype} "
            f"(reinterpret raw uint8 buffers with .view({fp8_dt}) before dispatch)."
        )
def quantize_mxfp8_ue8m0_dual_ref(
    w_bf16: torch.Tensor, *, col_transposed: bool = True, valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` (`R % 32 == 0`, `C % 128 == 0`) to rowwise & colwise MXFP8."""
    validate_fp8_epilogue_shape("mxfp8_ue8m0_dual", tuple(int(d) for d in w_bf16.shape))
    row_data, row_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16, valid_mask=valid_mask)
    cm = valid_mask.to(device=w_bf16.device).expand_as(w_bf16).transpose(0, 1).contiguous() if valid_mask is not None else None
    col_data, col_scale = quantize_mxfp8_ue8m0_rowwise_ref(w_bf16.transpose(0, 1).contiguous(), valid_mask=cm)
    if not col_transposed:
        return (
            row_data,
            row_scale,
            col_data.transpose(0, 1).contiguous(),
            col_scale.transpose(0, 1).contiguous(),
        )
    return row_data, row_scale, col_data, col_scale
def quantize_fp8_rowwise_ref(
    w_bf16: torch.Tensor, scale: torch.Tensor, *, scale_is_inv: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[R, C]` using per-row `scale[R]` (delayed-scale); return `(qdata, row_amax)`."""
    fp8_dt = _require_fp8_e4m3fn()
    if w_bf16.ndim != 2:
        raise ValueError(f"quantize_fp8_rowwise_ref requires 2D tensor, got {tuple(w_bf16.shape)}")
    sc = scale.to(device=w_bf16.device, dtype=torch.float32).reshape(int(w_bf16.shape[0]))
    mul = (1.0 / torch.clamp(sc, min=1e-30)) if scale_is_inv else sc
    w_f32 = w_bf16.to(dtype=torch.float32)
    q_f32 = torch.clamp(w_f32 * mul.unsqueeze(1), min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.to(dtype=fp8_dt).contiguous(), w_f32.abs().amax(dim=1).contiguous()
def quantize_fp8_tensorwise_ref(
    w_bf16: torch.Tensor, scale: torch.Tensor, *, scale_is_inv: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor using scalar `scale[1]` (delayed-scale); return `(qdata, tensor_amax[1])`."""
    fp8_dt = _require_fp8_e4m3fn()
    sc = scale.to(device=w_bf16.device, dtype=torch.float32).reshape(1)
    mul = (1.0 / torch.clamp(sc, min=1e-30)) if scale_is_inv else sc
    w_f32 = w_bf16.to(dtype=torch.float32)
    q_f32 = torch.clamp(w_f32 * mul, min=-FP8_E4M3FN_MAX, max=FP8_E4M3FN_MAX)
    return q_f32.to(dtype=fp8_dt).contiguous(), w_f32.abs().amax().reshape(1).contiguous()
def _mxfp8_swizzled_numel(rows: int, cols: int) -> int:
    return ((rows + 127) // 128) * ((cols + 3) // 4) * 512
def swizzle_mxfp8_scales_32_4_4_ref(scales: torch.Tensor) -> torch.Tensor:
    """Pack logical 2D `[M, K_s]` UE8M0 scales into cuBLAS/TE `(NRB*128, NCB*4)` `SWIZZLE_32_4_4`."""
    if scales.ndim != 2 or scales.dtype != torch.uint8 or scales.shape[0] <= 0 or scales.shape[1] <= 0:  # fmt: skip
        raise ValueError(f"Expected non-empty 2D uint8 scales, got shape={tuple(scales.shape)} dtype={scales.dtype}")  # fmt: skip
    m, ks = int(scales.shape[0]), int(scales.shape[1])
    nrb, ncb = (m + 127) // 128, (ks + 3) // 4
    pad = torch.zeros((nrb * 128, ncb * 4), dtype=torch.uint8, device=scales.device)
    pad[:m, :ks].copy_(scales)
    return pad.view(nrb, 4, 32, ncb, 4).permute(0, 3, 2, 1, 4).contiguous().view(nrb * 128, ncb * 4)  # fmt: skip
def unswizzle_mxfp8_scales_32_4_4_ref(swizzled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Unpack cuBLAS/TE `SWIZZLE_32_4_4` uint8 buffer back to logical 2D `[rows, cols]` scales."""
    r, c = int(rows), int(cols)
    if r <= 0 or c <= 0 or swizzled.dtype != torch.uint8:
        raise ValueError(f"Invalid unswizzle args: shape=({r}, {c}) dtype={swizzled.dtype}")
    nrb, ncb = (r + 127) // 128, (c + 3) // 4
    if swizzled.numel() != nrb * ncb * 512:
        raise ValueError(f"Expected numel={nrb * ncb * 512} for ({r}, {c}), got {swizzled.numel()}")  # fmt: skip
    return swizzled.contiguous().view(nrb, ncb, 32, 4, 4).permute(0, 3, 2, 1, 4).contiguous().view(nrb * 128, ncb * 4)[:r, :c].contiguous()  # fmt: skip
def _write_mxfp8_scale(dst: torch.Tensor | None, src: torch.Tensor, swizzle: bool) -> None:
    if dst is not None:
        dst.fill_(0).view(-1).copy_(swizzle_mxfp8_scales_32_4_4_ref(src).reshape(-1)) if swizzle else dst.copy_(src)  # fmt: skip
def _validate_swizzled_scales(
    mode: str, shape: tuple[int, ...], r_s: torch.Tensor | None, c_s: torch.Tensor | None
) -> None:  # fmt: skip
    if mode not in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        raise ValueError(f"swizzle_32_4_4=True unsupported for mode={mode!r}; requires MXFP8.")
    r, c = int(shape[0]), int(shape[1])
    for name, buf, bm, bk in (("row_scale", r_s, r, c // MXFP8_BLOCK_SIZE), ("col_scale", c_s if mode == "mxfp8_ue8m0_dual" else None, c, r // MXFP8_BLOCK_SIZE)):  # fmt: skip
        if buf is None:
            continue
        exp = _mxfp8_swizzled_numel(bm, bk)
        if buf.dtype != torch.uint8 or not buf.is_contiguous() or buf.numel() != exp:
            raise ValueError(f"{name} must be contiguous uint8 with numel={exp}, got dtype={buf.dtype} numel={buf.numel()} contig={buf.is_contiguous()}")  # fmt: skip
def _emit_fp8_epilogue_from_bf16(
    p_local: torch.Tensor, *, mode: str, scale_is_inv: bool, row_data: torch.Tensor | None,
    row_scale: torch.Tensor | None, col_data: torch.Tensor | None = None,
    col_scale: torch.Tensor | None = None, amax_buf: torch.Tensor | None = None,
    col_transposed: bool = True, swizzle_32_4_4: bool = False,
) -> None:  # fmt: skip
    if row_data is not None or (mode == "mxfp8_ue8m0_dual" and col_data is not None):
        fp8_dt = _require_fp8_e4m3fn()
        _validate_fp8_buffer_dtype("row_data", row_data, fp8_dt)
        if mode == "mxfp8_ue8m0_dual":
            _validate_fp8_buffer_dtype("col_data", col_data, fp8_dt)
    if swizzle_32_4_4:
        _validate_swizzled_scales(mode, tuple(p_local.shape), row_scale, col_scale)
    if mode == "mxfp8_ue8m0_rowwise":
        q_r, s_r = quantize_mxfp8_ue8m0_rowwise_ref(p_local)
        if row_data is not None:
            row_data.copy_(q_r)
        _write_mxfp8_scale(row_scale, s_r, swizzle_32_4_4)
    elif mode == "mxfp8_ue8m0_dual":
        q_r, s_r, q_c, s_c = quantize_mxfp8_ue8m0_dual_ref(p_local, col_transposed=col_transposed)
        if row_data is not None:
            row_data.copy_(q_r)
        _write_mxfp8_scale(row_scale, s_r, swizzle_32_4_4)
        if col_data is not None:
            col_data.copy_(q_c)
        _write_mxfp8_scale(col_scale, s_c if (col_transposed or not swizzle_32_4_4) else s_c.t().contiguous(), swizzle_32_4_4)  # fmt: skip
    elif mode == "fp8_rowwise":
        if row_scale is None:
            raise ValueError("fp8_rowwise requires row_scale buffer")
        q_r, r_amax = quantize_fp8_rowwise_ref(p_local, row_scale, scale_is_inv=scale_is_inv)
        if row_data is not None:
            row_data.copy_(q_r)
        if amax_buf is not None:
            amax_buf.copy_(r_amax)
    elif mode == "fp8_tensorwise":
        if row_scale is None:
            raise ValueError("fp8_tensorwise requires row_scale scalar buffer")
        q_r, t_amax = quantize_fp8_tensorwise_ref(p_local, row_scale, scale_is_inv=scale_is_inv)
        if row_data is not None:
            row_data.copy_(q_r)
        if amax_buf is not None:
            amax_buf.copy_(t_amax)
    else:
        raise ValueError(f"Unsupported fp8 epilogue mode: {mode!r}")
def _read_step_val(st: dict[str, Any]) -> float:
    raw = st.get("step", 0)
    return float(raw.item()) if isinstance(raw, torch.Tensor) else float(raw)


def step_fp8_epilogue_cpu_ref(
    p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
    mode: str, row_data: torch.Tensor | None = None, row_scale: torch.Tensor | None = None,
    col_data: torch.Tensor | None = None, col_scale: torch.Tensor | None = None,
    amax_buf: torch.Tensor | None = None, scale_is_inv: bool = False,
    lr: float | torch.Tensor = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
    eps: float = 1e-8, weight_decay: float = 0.01, base_seed: int = 0,
    capturable: bool = False, use_cautious: bool = False, weight_mode: int = 1,
    state_format: str = "packed", block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7, m_nf4_sr: bool = False, eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25, lr_scale: torch.Tensor | None = None,
    col_transposed: bool = True, swizzle_32_4_4: bool = False,
    cautious_max_scale: float | None = None,
) -> None:
    """Reference CPU/eager ZipSR step + post-SR FP8/MXFP8 epilogue buffer update."""
    validate_fp8_epilogue_shape(mode, tuple(int(d) for d in p_local.shape))
    if swizzle_32_4_4:
        _validate_swizzled_scales(mode, tuple(p_local.shape), row_scale, col_scale)
    prev_step_val = _read_step_val(st)
    step_quant_cpu_or_eager(
        p_local, g_local, st, lr=lr, b1=float(beta1), b2=float(beta2), eps=float(eps),
        wd=float(weight_decay), base_seed=int(base_seed), capturable=bool(capturable),
        use_cautious=bool(use_cautious), eff_mode=int(weight_mode),
        state_format=str(state_format), block_size=int(block_size),
        philox_rounds=int(philox_rounds), m_nf4_sr=bool(m_nf4_sr),
        eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap), lr_scale=lr_scale,
        cautious_max_scale=cautious_max_scale,
    )
    if _read_step_val(st) == prev_step_val:
        return
    _emit_fp8_epilogue_from_bf16(
        p_local, mode=mode, scale_is_inv=bool(scale_is_inv),
        row_data=row_data, row_scale=row_scale,
        col_data=col_data, col_scale=col_scale, amax_buf=amax_buf,
        col_transposed=bool(col_transposed), swizzle_32_4_4=bool(swizzle_32_4_4),
    )
def _supports_cuda_fp8_triton(device: torch.device) -> bool:
    if not TRITON_ZIPSR_AVAILABLE or _FP8_E4M3FN_DTYPE is None:
        return False
    if device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return (major, minor) >= (8, 9)
    except Exception:
        return False
def _warn_fp8_fallback(
    dev: torch.device,
    mode: str,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    optimizer: Any | None,
) -> None:
    if optimizer is not None and not validate_triton_kernel_dtypes(p_local, g_local, strict=False):
        warn_triton_dtype_fallback_once(optimizer, p_local, g_local, stacklevel=10)
        return
    tag = f"{dev.type}:{getattr(torch.version, 'hip', None)}:{mode}"
    if tag not in _WARNED_FP8_FALLBACK_KEYS:
        _WARNED_FP8_FALLBACK_KEYS.add(tag)
        warnings.warn(
            f"FP8/MXFP8 epilogue mode={mode!r} falling back to reference path on {dev} "
            "(requires CUDA SM89+ with Triton float8e4nv).",
            UserWarning,
            stacklevel=3,
        )
def _validate_fp8_launch_inputs(
    p_local: torch.Tensor, g_local: torch.Tensor, kw: dict[str, Any]
) -> bool:
    mode = kw["mode"]
    validate_fp8_epilogue_shape(mode, tuple(int(d) for d in p_local.shape))
    if kw["swizzle"]:
        _validate_swizzled_scales(mode, tuple(p_local.shape), kw["r_sc"], kw["c_sc"])
    if kw["r_data"] is not None or (mode == "mxfp8_ue8m0_dual" and kw["c_data"] is not None):
        fp8_dt = _require_fp8_e4m3fn()
        _validate_fp8_buffer_dtype("row_data", kw["r_data"], fp8_dt)
        if mode == "mxfp8_ue8m0_dual":
            _validate_fp8_buffer_dtype("col_data", kw["c_data"], fp8_dt)
    dev, ls = p_local.device, kw["lr_scale"]
    ls_ok = ls is None or (isinstance(ls, torch.Tensor) and ls.ndim == 0 and ls.device == dev)
    ok = (
        bool(kw["use_triton"]) and _supports_cuda_fp8_triton(dev) and not kw["cap"]
        and ls_ok and not isinstance(kw["lr"], torch.Tensor)
        and p_local.is_contiguous() and g_local.is_contiguous()
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
        and kw["r_data"] is not None and kw["r_sc"] is not None
    )
    return ok and (mode != "mxfp8_ue8m0_dual" or (kw["c_data"] is not None and kw["c_sc"] is not None))


def _launch_fp8_dual_triton(
    p_local: torch.Tensor, g_local: torch.Tensor, qs: tuple[Any, ...],
    sc: tuple[Any, ...], env: tuple[Any, ...], kw: dict[str, Any],
) -> str:
    n_rows = int(p_local.shape[0]) if p_local.ndim >= 2 else 1
    n_cols = int(p_local.shape[1]) if p_local.ndim >= 2 else int(p_local.numel())
    zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel[(n_rows // 32, n_cols // 128)](
        p_local, g_local, qs[0], qs[1], qs[2], qs[3], qs[4],
        kw["r_data"], kw["r_sc"], kw["c_data"], kw["c_sc"], env[4], env[5],
        n_rows, n_cols, sc[0], sc[1], float(kw["b1"]), float(kw["b2"]),
        sc[2], sc[3], sc[4], float(kw["eps"]), float(kw["wd"]),
        float(kw["eco_g"]), float(kw["eco_c"]), to_signed_i64(kw["seed"]),
        IS_FIRST_STEP=sc[5], WEIGHT_MODE=int(kw["w_mode"]),
        USE_CAUTIOUS=bool(kw["cautious"]), M_STOCHASTIC=bool(kw["m_sr"]),
        USE_L1_LUT=env[2], PHILOX_ROUNDS=int(kw["rounds"]),
        LUT_CACHE_MOD=env[0].lut_cache_mod, lr_scale_ptr=sc[8],
        HAS_LR_SCALE=(kw["lr_scale"] is not None), step_ptr=sc[6], CAPTURED_STEP=sc[7],
        COL_TRANSPOSED=bool(kw["col_t"]), SWIZZLE_32_4_4=bool(kw["swizzle"]),
        CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(p_local.device),
        one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]), **env[6],
    )
    return "triton_fp8_epilogue"


def _launch_fp8_single_triton(
    p_local: torch.Tensor, g_local: torch.Tensor, qs: tuple[Any, ...],
    sc: tuple[Any, ...], env: tuple[Any, ...], kw: dict[str, Any],
) -> str:
    n_cols = int(p_local.shape[1]) if p_local.ndim >= 2 else int(p_local.numel())
    amax_buf, v_dev = kw["amax_buf"], sc[9]
    has_amax = amax_buf is not None and kw["mode"] in ("fp8_rowwise", "fp8_tensorwise")
    tmp_amax = torch.zeros_like(amax_buf) if (has_amax and v_dev is not None) else None
    if has_amax and tmp_amax is None and amax_buf is not None:
        amax_buf.zero_()
    amax_view = (tmp_amax if tmp_amax is not None else amax_buf).view(torch.int32) if (has_amax and amax_buf is not None) else p_local
    zipsr_adamw_4bit_fp8_epilogue_v3_kernel[(triton.cdiv(p_local.numel() // 128, env[1]),)](
        p_local, g_local, qs[0], qs[1], qs[2], qs[3], qs[4],
        env[4], env[5], p_local.numel(), sc[0], p_local, sc[6], sc[8],
        sc[1], float(kw["b1"]), float(kw["b2"]), sc[2], sc[3], sc[4],
        float(kw["eps"]), float(kw["wd"]), float(kw["eco_g"]), float(kw["eco_c"]),
        to_signed_i64(kw["seed"]),
        fp8_row_data_ptr=kw["r_data"], fp8_row_scale_ptr=kw["r_sc"], amax_out_ptr=amax_view,
        n_cols=n_cols, tgt_ptr=p_local, tgt_kahan_ptr=qs[4], tau=0.0, tau_ptr=qs[1],
        monitor_row_ptr=qs[1], monitor_cnt_ptr=qs[1],
        BLOCKS_PER_PROGRAM=env[1], IS_FIRST_STEP=sc[5], WEIGHT_MODE=int(kw["w_mode"]),
        USE_CAUTIOUS=bool(kw["cautious"]), M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=env[2],
        PHILOX_ROUNDS=int(kw["rounds"]), CAPTURED_TENSORS=False, HAS_LR_PTR=False,
        HAS_LR_SCALE=(kw["lr_scale"] is not None), CAPTURED_STEP=sc[7],
        LUT_CACHE_MOD=env[0].lut_cache_mod, EPILOGUE=EPILOGUE_FP8_MXFP8,
        FP8_SUBMODE=_MODE_TO_EPILOGUE_INT[kw["mode"]], SCALE_IS_INV=bool(kw["s_inv"]),
        HAS_AMAX_OUT=bool(has_amax), SWIZZLE_32_4_4=bool(kw["swizzle"]),
        CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(p_local.device),
        one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]), **env[6],
    )
    if tmp_amax is not None and amax_buf is not None and v_dev is not None:
        amax_buf.copy_(torch.where(v_dev, tmp_amax, amax_buf))
    return "triton_fp8_epilogue"


def _dispatch_fp8_triton(
    p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], kw: dict[str, Any]
) -> str:
    dev = p_local.device
    qs_raw = extract_and_validate_4bit_state(
        st, kw["fmt"], p_local, weight_mode=kw["w_mode"], alloc_kahan_shape=tuple(p_local.shape)
    )
    sa = advance_step_and_validate_lr(
        st, lr=kw["lr"], beta1=kw["b1"], beta2=kw["b2"], dev=dev, lr_scale=kw["lr_scale"], capturable=False
    )
    if not sa.ok:
        return "skipped_invalid_lr"
    lr_f = sa.lr_f if not sa.use_cap else (float(kw["lr"].item()) if isinstance(kw["lr"], torch.Tensor) else float(kw["lr"]))
    sc = (
        (lr_f, 1, 1.0, 1.0, 1.0, False, sa.step_dev, True) if sa.use_cap
        else (lr_f, sa.step_int, sa.inv_bc1, sa.bc1, sa.inv_sqrt_bc2, sa.is_first, p_local, False)
    ) + (kw["lr_scale"] if kw["lr_scale"] is not None else p_local, sa.valid_step_dev if kw["lr_scale"] is not None else None)
    is_dual = kw["mode"] == "mxfp8_ue8m0_dual"
    env = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel if is_dual else zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
        blocks_per_program=kw["bpp"], use_l1_lut=kw["lut"],
        num_warps=(4 if (is_dual and kw["nw"] is None) else kw["nw"]),
        num_stages=kw["ns"], available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )
    qs = (*qs_raw[:4], qs_raw[4] if qs_raw[4] is not None else p_local)
    return _launch_fp8_dual_triton(p_local, g_local, qs, sc, env, kw) if is_dual else _launch_fp8_single_triton(p_local, g_local, qs, sc, env, kw)


def launch_zipsr_fp8_epilogue_step(
    p_local: torch.Tensor, g_local: torch.Tensor, st: dict[str, Any], *,
    mode: str, row_data: torch.Tensor | None = None, row_scale: torch.Tensor | None = None,
    col_data: torch.Tensor | None = None, col_scale: torch.Tensor | None = None,
    amax_buf: torch.Tensor | None = None, scale_is_inv: bool = False,
    lr: float | torch.Tensor = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
    eps: float = 1e-8, weight_decay: float = 0.01, base_seed: int = 0,
    capturable: bool = False, use_cautious: bool = False, weight_mode: int = 1,
    state_format: str = "packed", block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7, m_nf4_sr: bool = False, use_l1_lut: bool = True,
    eco_ef_gain: float = 0.5, eco_ef_cap: float = 0.25,
    blocks_per_program: int | None = None, num_warps: int | None = None,
    num_stages: int | None = None, use_triton: bool = True,
    lr_scale: torch.Tensor | None = None, col_transposed: bool = True,
    swizzle_32_4_4: bool = False, cautious_max_scale: float | None = None,
    optimizer: Any | None = None,
) -> str:
    """Launch fused single-pass FP8/MXFP8 epilogue shell (or CPU/eager fallback)."""
    check_epilogue_supported(EPILOGUE_FP8_MXFP8)
    kw = {
        "mode": mode, "r_data": row_data, "r_sc": row_scale, "c_data": col_data, "c_sc": col_scale,
        "amax_buf": amax_buf, "s_inv": scale_is_inv, "lr": lr, "b1": beta1, "b2": beta2,
        "eps": eps, "wd": weight_decay, "seed": base_seed, "cap": capturable,
        "cautious": use_cautious, "w_mode": weight_mode, "fmt": state_format, "bs": block_size,
        "rounds": philox_rounds, "m_sr": m_nf4_sr, "lut": use_l1_lut, "eco_g": eco_ef_gain,
        "eco_c": eco_ef_cap, "bpp": blocks_per_program, "nw": num_warps, "ns": num_stages,
        "use_triton": use_triton, "lr_scale": lr_scale, "col_t": col_transposed,
        "swizzle": swizzle_32_4_4, "c_max": cautious_max_scale,
    }
    if _validate_fp8_launch_inputs(p_local, g_local, kw):
        return _dispatch_fp8_triton(p_local, g_local, st, kw)
    if p_local.device.type == "cuda" and bool(use_triton):
        _warn_fp8_fallback(p_local.device, mode, p_local, g_local, optimizer)
    step_fp8_epilogue_cpu_ref(
        p_local, g_local, st, mode=mode, row_data=row_data, row_scale=row_scale,
        col_data=col_data, col_scale=col_scale, amax_buf=amax_buf, scale_is_inv=scale_is_inv,
        lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay,
        base_seed=base_seed, capturable=capturable, use_cautious=use_cautious,
        weight_mode=weight_mode, state_format=state_format, block_size=block_size,
        philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr, eco_ef_gain=eco_ef_gain,
        eco_ef_cap=eco_ef_cap, lr_scale=lr_scale, col_transposed=bool(col_transposed),
        swizzle_32_4_4=bool(swizzle_32_4_4), cautious_max_scale=cautious_max_scale,
    )
    return "cpu_ref_fp8_epilogue"
def _dispatch_fp8_epilogue(*args: Any, **kwargs: Any) -> str:
    return launch_zipsr_fp8_epilogue_step(*args, **kwargs)
register_fp8_epilogue_launcher(_dispatch_fp8_epilogue)
__all__ = [
    "E8M0_BIAS",
    "E8M0_MAX_BIASED_EXP",
    "FP8_E4M3FN_MAX",
    "MXFP8_BLOCK_SIZE",
    "SUPPORTED_FP8_EPILOGUE_MODES",
    "_f32_to_e8m0_rceil_triton",
    "f32_to_e8m0_rceil_ref",
    "launch_zipsr_fp8_epilogue_step",
    "quantize_fp8_rowwise_ref",
    "quantize_fp8_tensorwise_ref",
    "quantize_mxfp8_ue8m0_dual_ref",
    "quantize_mxfp8_ue8m0_rowwise_ref",
    "step_fp8_epilogue_cpu_ref",
    "swizzle_mxfp8_scales_32_4_4_ref",
    "unswizzle_mxfp8_scales_32_4_4_ref",
    "validate_fp8_epilogue_shape",
    "zipsr_adamw_4bit_fp8_epilogue_v3_kernel",
    "zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel",
]
