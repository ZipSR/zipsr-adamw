# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Isotropic 32x32 Split-MXFP8 (E4M3 + UE8M0 + s4 residual) with zero weight shadows."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..core.primitives import is_xpu_available
from ..kernels.epilogue_fp8 import f32_to_e8m0_rceil_ref
from ..quant import philox4x32

MXFP8_TILE_DIM: int = 32
MXFP8_SWIZZLE_ROW_ALIGN: int = 128
MXFP8_SWIZZLE_COL_ALIGN: int = 4
MXFP8_E4M3_LEGACY_SAFE_MAX: float = 440.0
MXFP8_E4M3_SAFE_MAX: float = 448.0
MXFP8_E8M0_NAN: int = 0xFF
MXFP8_E8M0_MAX_FINITE: int = 0xFE
MXFP8_VEC32_META_OVERHEAD_PCT: float = 3.125
MXFP8_S4_SCALE_UNBIASED: float = 14.0
MXFP8_S4_SCALE_LEGACY: float = 16.0
MXFP8_S4_SCALE_DEFAULT: float = MXFP8_S4_SCALE_UNBIASED
SUPPORTED_S4_SCALES: tuple[float, ...] = (MXFP8_S4_SCALE_DEFAULT, MXFP8_S4_SCALE_LEGACY)
SUPPORTED_RHT_BLOCK_SIZES: tuple[int, ...] = (0, 32, 64)
SUPPORTED_FORWARD_MATERIALIZE_MODES: tuple[str, ...] = ("w_rec", "e4m3")


@dataclass(frozen=True)
class MXFP8HardwareRoute:
    """Blackwell MXFP8 hardware dispatch decision (fail-closed outside `sm_10x`/`sm_12x`)."""

    sm_major: int
    sm_minor: int
    backend: str
    allow_tcgen05: bool
    allow_tmem: bool
    allow_cublaslt_vec32: bool
    allow_sm10x_grouped_mxfp8: bool = False


def _no_cuda_mxfp8_error(*, xpu_available: bool | None = None) -> RuntimeError:
    if is_xpu_available() if xpu_available is None else bool(xpu_available):
        return RuntimeError("Native CUDA Blackwell MXFP8 VEC32 route is unsupported on Intel XPU.")
    return RuntimeError("Native hardware MXFP8 VEC32 requires Blackwell GPU (sm_10x or sm_12x); no CUDA device.")


def probe_mxfp8_hardware_route(
    sm_major: int | None = None,
    sm_minor: int | None = None,
) -> MXFP8HardwareRoute:
    """Route `sm_10x` (tcgen05+TMEM+grouped) vs `sm_12x` (mma.sync only) vs others (raise)."""
    if sm_major is None:
        if not torch.cuda.is_available():
            raise _no_cuda_mxfp8_error()
        if getattr(torch.version, "hip", None) is not None:
            raise RuntimeError("Native CUDA Blackwell MXFP8 VEC32 route is unsupported on AMD ROCm/HIP.")
        maj, minr = torch.cuda.get_device_capability()
    else:
        maj = int(sm_major)
        minr = int(0 if sm_minor is None else sm_minor)
    if maj < 10:
        raise RuntimeError(f"Hardware MXFP8 VEC32_UE8M0 unsupported on sm_{maj}{minr} (requires sm_10x or sm_12x).")
    if maj == 10:
        return MXFP8HardwareRoute(maj, minr, "tcgen05_tmem", True, True, True, True)
    if maj == 12:
        return MXFP8HardwareRoute(maj, minr, "mma_sync_mxf8f6f4", False, False, True, False)
    raise RuntimeError(f"Unsupported Blackwell SM major={maj} (sm_{maj}{minr}); expected 10 or 12.")


def _validate_no_e8m0_nan(shared_ue8m0: torch.Tensor) -> None:
    if bool((shared_ue8m0 == MXFP8_E8M0_NAN).any().item()):
        raise ValueError("Rejected MXFP8 scale containing reserved E8M0 NaN byte (0xFF).")


def _validate_no_e4m3_nan(e4m3_data: torch.Tensor) -> None:
    if bool(((e4m3_data.view(torch.uint8) & 0x7F) == 0x7F).any().item()):
        raise ValueError("Rejected MXFP8 payload containing reserved E4M3 NaN byte (0x7F/0xFF).")


def _pack_signed_i4(q_i8: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(q_i8.to(dtype=torch.int8), -7, 7).reshape(-1)
    if q.numel() % 2 != 0:
        q = F.pad(q, (0, 1))
    u = (q + 8).to(dtype=torch.uint8)
    return (u[0::2] | (u[1::2] << 4)).contiguous()


def _unpack_signed_i4(packed: torch.Tensor, numel: int) -> torch.Tensor:
    lo = (packed & 0x0F).to(dtype=torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(dtype=torch.int8) - 8
    return torch.stack((lo, hi), dim=-1).reshape(-1)[:numel].to(dtype=torch.float32)


def _validate_s4_scale(s4_scale: float) -> float:
    sc = float(s4_scale)
    if sc not in SUPPORTED_S4_SCALES:
        raise ValueError(f"Unsupported s4_scale={s4_scale!r}; expected one of {SUPPORTED_S4_SCALES}.")
    return sc


def _compute_tile_ue8m0(
    tiled: torch.Tensor, *, max_finite: float = MXFP8_E4M3_SAFE_MAX
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute round-up `UE8M0` scale with `[GUARD-W2-FIX-04]` `<= 0xFE` clamp before `eff` recompute."""
    cap = float(max_finite)
    amax = tiled.abs().amax(dim=(-2, -1))
    exp_u8, _rcp = f32_to_e8m0_rceil_ref(amax, max_finite=cap)
    eff = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), exp_u8.to(dtype=torch.int32) - 127)
    bump = (amax > cap * eff).to(dtype=torch.int32)
    exp_u8 = torch.clamp(exp_u8.to(dtype=torch.int32) + bump, min=0, max=MXFP8_E8M0_MAX_FINITE).to(dtype=torch.uint8)
    eff = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), exp_u8.to(dtype=torch.int32) - 127)
    return exp_u8, eff


def _sr_quant_s4(
    res: torch.Tensor,
    base_seed: int,
    step_counter: int,
    philox_rounds: int,
    *,
    global_elem_offset: int = 0,
    elem_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    if elem_offsets is not None:
        offs = elem_offsets.to(device=res.device, dtype=torch.int64).reshape(-1)
    else:
        offs = torch.arange(res.numel(), dtype=torch.int64, device=res.device) + int(global_elem_offset)
    r0 = philox4x32(int(base_seed), offs, step_counter=int(step_counter), n_rounds=int(philox_rounds))[0]
    u01 = (r0 & 0xFFFF).to(dtype=torch.float32) * (1.0 / 65536.0)
    fl = torch.floor(res)
    sr = fl + (u01 < (res - fl)).to(dtype=torch.float32)
    return torch.clamp(sr, -7.0, 7.0).to(dtype=torch.int8)


def _sub_e4m3_ulp_step(e4m3_f32: torch.Tensor) -> torch.Tensor:
    exp_val = torch.floor(torch.log2(e4m3_f32.abs().clamp_min(2.0 ** -6)))
    return torch.ldexp(torch.ones_like(e4m3_f32), (exp_val - 3.0).to(dtype=torch.int32))


@dataclass(frozen=True)
class SplitMXFP8Tensor:
    """Persistent isotropic 32x32 Split-MXFP8 storage (`0` B FP8 weight data shadow)."""

    e4m3_data: torch.Tensor
    shared_ue8m0: torch.Tensor
    s4_residual: torch.Tensor
    orig_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    tile_dim: int = MXFP8_TILE_DIM
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT

    def fp8_weight_shadow_bytes(self) -> int:
        """Strictly zero duplicate FP8 weight transpose/copy shadow buffer."""
        return 0

    def bytes_per_param(self) -> float:
        """Persistent storage bytes per logical element (`~1.5009765625` B/p when 32-aligned)."""
        total = self.e4m3_data.numel() + self.shared_ue8m0.numel() + self.s4_residual.numel()
        return float(total) / float(max(1, math.prod(self.orig_shape)))


def _tile_pad_2d(weight: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    r, c = int(weight.shape[0]), int(weight.shape[1])
    pr = ((r + MXFP8_TILE_DIM - 1) // MXFP8_TILE_DIM) * MXFP8_TILE_DIM
    pc = ((c + MXFP8_TILE_DIM - 1) // MXFP8_TILE_DIM) * MXFP8_TILE_DIM
    w_pad = F.pad(weight.detach().to(dtype=torch.float32), (0, pc - c, 0, pr - r))
    tiled = w_pad.view(pr // MXFP8_TILE_DIM, MXFP8_TILE_DIM, pc // MXFP8_TILE_DIM, MXFP8_TILE_DIM).permute(0, 2, 1, 3)
    return tiled, (r, c), (pr, pc)


def _expand_s4_2d(tensor: SplitMXFP8Tensor) -> torch.Tensor:
    pr, pc = tensor.padded_shape
    td = tensor.tile_dim
    return _unpack_signed_i4(tensor.s4_residual, pr * pc).view(pr // td, pc // td, td, td).permute(0, 2, 1, 3).reshape(pr, pc)


def _tiled_linear_offsets(padded_shape: tuple[int, int], g_off: int, device: torch.device) -> torch.Tensor:
    pr, pc = padded_shape
    td = MXFP8_TILE_DIM
    rows = torch.arange(pr, dtype=torch.int64, device=device).view(pr // td, 1, td, 1)
    cols = torch.arange(pc, dtype=torch.int64, device=device).view(1, pc // td, 1, td)
    return (rows * pc + cols + int(g_off)).reshape(-1)


def quantize_split_mxfp8(
    weight: torch.Tensor,
    *,
    base_seed: int = 0,
    step_counter: int = 0,
    philox_rounds: int = 7,
    global_elem_offset: int = 0,
    max_finite: float = MXFP8_E4M3_SAFE_MAX,
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
) -> SplitMXFP8Tensor:
    """Quantize a 2D weight tensor into isotropic 32x32 `E4M3 + UE8M0 + s4` (`448.0` unbiased cap)."""
    if weight.ndim != 2:
        raise ValueError(f"Split-MXFP8 expects a 2D tensor, got shape {tuple(weight.shape)}")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("Split-MXFP8 requires finite weights; got NaN/Inf.")
    if int(global_elem_offset) < 0:
        raise ValueError(f"global_elem_offset must be >= 0, got {int(global_elem_offset)}.")
    s4_sc = _validate_s4_scale(s4_scale)
    tiled, orig_shape, padded_shape = _tile_pad_2d(weight)
    exp_u8, eff = _compute_tile_ue8m0(tiled, max_finite=float(max_finite))
    w_norm = torch.clamp(tiled / eff.unsqueeze(-1).unsqueeze(-1), -float(max_finite), float(max_finite))
    e4_t = w_norm.to(dtype=torch.float8_e4m3fn)
    res_scaled = ((w_norm - e4_t.to(dtype=torch.float32)) / _sub_e4m3_ulp_step(e4_t.to(dtype=torch.float32))) * s4_sc
    s4_q = _sr_quant_s4(
        res_scaled.reshape(-1), base_seed, step_counter, philox_rounds,
        elem_offsets=_tiled_linear_offsets(padded_shape, global_elem_offset, weight.device),
    )
    return SplitMXFP8Tensor(
        e4_t.permute(0, 2, 1, 3).reshape(padded_shape).contiguous(),
        exp_u8.contiguous(), _pack_signed_i4(s4_q), orig_shape, padded_shape, MXFP8_TILE_DIM, s4_sc,
    )


def dequantize_split_mxfp8(
    tensor: SplitMXFP8Tensor, *, dtype: torch.dtype = torch.float32, s4_scale: float | None = None,
) -> torch.Tensor:
    """Reconstruct 2D tensor from isotropic `SplitMXFP8Tensor` (rejects `E8M0 == 0xFF`)."""
    _validate_no_e8m0_nan(tensor.shared_ue8m0)
    _validate_no_e4m3_nan(tensor.e4m3_data)
    s4_sc = _validate_s4_scale(tensor.s4_scale if s4_scale is None else s4_scale)
    pr, pc = tensor.padded_shape
    td = tensor.tile_dim
    e4_f = tensor.e4m3_data.to(dtype=torch.float32)
    w_norm = e4_f + (_expand_s4_2d(tensor) / s4_sc) * _sub_e4m3_ulp_step(e4_f)
    eff = torch.ldexp(torch.ones_like(tensor.shared_ue8m0, dtype=torch.float32), tensor.shared_ue8m0.to(dtype=torch.int32) - 127)
    w_tiled = w_norm.view(pr // td, td, pc // td, td).permute(0, 2, 1, 3) * eff.unsqueeze(-1).unsqueeze(-1)
    return w_tiled.permute(0, 2, 1, 3).reshape(pr, pc)[: tensor.orig_shape[0], : tensor.orig_shape[1]].to(dtype=dtype)


def _walsh_hadamard_matrix(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    while h.shape[0] < block_size:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h * (1.0 / math.sqrt(float(block_size)))).to(dtype=dtype)


def _rht_sign_vector(n_dim: int, *, seed: int, step_counter: int, device: torch.device) -> torch.Tensor:
    offs = torch.arange(n_dim, dtype=torch.int64, device=device)
    r0 = philox4x32(int(seed), offs, step_counter=int(step_counter), n_rounds=7)[0]
    return torch.where((r0 & 1) == 0, torch.ones(n_dim, device=device), -torch.ones(n_dim, device=device))


def _check_rht_args(x: torch.Tensor, rht_block_size: int, dim: int) -> tuple[int, int]:
    bs = int(rht_block_size)
    if bs not in SUPPORTED_RHT_BLOCK_SIZES:
        raise ValueError(f"Unsupported rht_block_size={rht_block_size!r}; expected one of {SUPPORTED_RHT_BLOCK_SIZES}.")
    d = dim if dim >= 0 else x.ndim + dim
    if bs > 0 and x.shape[d] % bs != 0:
        raise ValueError(f"Dimension {d} size {x.shape[d]} must be divisible by rht_block_size={bs}.")
    return bs, d


def apply_contraction_rht(
    x: torch.Tensor, *, rht_block_size: int = 0, seed: int = 0, step_counter: int = 0, dim: int = -1,
) -> torch.Tensor:
    """Apply transient block Walsh-Hadamard transform `x @ (D H^T)` along contraction `dim`."""
    bs, d = _check_rht_args(x, rht_block_size, dim)
    if bs == 0:
        return x
    work = x.movedim(d, -1)
    n_dim = int(work.shape[-1])
    h_mat = _walsh_hadamard_matrix(bs, work.device, torch.float32)
    signs = _rht_sign_vector(n_dim, seed=seed, step_counter=step_counter, device=work.device)
    rot = (work.to(dtype=torch.float32) * signs).reshape(*work.shape[:-1], n_dim // bs, bs)
    out = (rot @ h_mat.t()).reshape(work.shape).to(dtype=x.dtype)
    return out.movedim(-1, d)


def inverse_contraction_rht(
    x_rot: torch.Tensor, *, rht_block_size: int = 0, seed: int = 0, step_counter: int = 0, dim: int = -1,
) -> torch.Tensor:
    """Exact inverse of `apply_contraction_rht`: `(x_rot @ H) * D` (`H` symmetric orthogonal)."""
    bs, d = _check_rht_args(x_rot, rht_block_size, dim)
    if bs == 0:
        return x_rot
    work = x_rot.movedim(d, -1)
    n_dim = int(work.shape[-1])
    h_mat = _walsh_hadamard_matrix(bs, work.device, torch.float32)
    signs = _rht_sign_vector(n_dim, seed=seed, step_counter=step_counter, device=work.device)
    unrot = (work.to(dtype=torch.float32).reshape(*work.shape[:-1], n_dim // bs, bs) @ h_mat).reshape(work.shape)
    return (unrot * signs).to(dtype=x_rot.dtype).movedim(-1, d)


def _dequantize_e4m3_2d(
    e4m3_data: torch.Tensor,
    shared_ue8m0: torch.Tensor,
    orig_shape: tuple[int, int],
    padded_shape: tuple[int, int],
    tile_dim: int,
) -> torch.Tensor:
    _validate_no_e8m0_nan(shared_ue8m0)
    _validate_no_e4m3_nan(e4m3_data)
    pr, pc = padded_shape
    eff = torch.ldexp(torch.ones_like(shared_ue8m0, dtype=torch.float32), shared_ue8m0.to(dtype=torch.int32) - 127)
    w_t = (
        e4m3_data.to(dtype=torch.float32).view(pr // tile_dim, tile_dim, pc // tile_dim, tile_dim).permute(0, 2, 1, 3)
        * eff.unsqueeze(-1).unsqueeze(-1)
    )
    return w_t.permute(0, 2, 1, 3).reshape(pr, pc)[: orig_shape[0], : orig_shape[1]]


def _write_materialized_out(
    values: torch.Tensor,
    *,
    orig_shape: tuple[int, int],
    dtype: torch.dtype,
    out: torch.Tensor | None,
) -> torch.Tensor:
    casted = values if values.dtype == dtype else values.to(dtype=dtype)
    if out is None:
        return casted
    if tuple(out.shape) != orig_shape:
        raise ValueError(f"out tensor shape {tuple(out.shape)} must match weight orig_shape {orig_shape}.")
    if out.dtype != dtype:
        raise ValueError(f"out tensor dtype {out.dtype} must match requested dtype {dtype}.")
    if out.device != casted.device:
        raise ValueError(f"out tensor device {out.device} must match tensor device {casted.device}.")
    out.copy_(casted)
    return out


def materialize_split_mxfp8_forward_weight(
    tensor: SplitMXFP8Tensor,
    *,
    mode: str = "w_rec",
    dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize zero-extra-byte forward weight (`w_rec` 12-bit or `e4m3` 8-bit) with optional in-place `out`."""
    if mode not in SUPPORTED_FORWARD_MATERIALIZE_MODES:
        raise ValueError(
            f"Unsupported forward materialization mode={mode!r}; expected one of {SUPPORTED_FORWARD_MATERIALIZE_MODES}."
        )
    if mode == "w_rec":
        mat = dequantize_split_mxfp8(tensor, dtype=dtype)
    else:
        mat = _dequantize_e4m3_2d(
            tensor.e4m3_data, tensor.shared_ue8m0, tensor.orig_shape, tensor.padded_shape, tensor.tile_dim
        )
    return _write_materialized_out(mat, orig_shape=tensor.orig_shape, dtype=dtype, out=out)


def split_mxfp8_linear_forward(
    x: torch.Tensor, weight_smx: SplitMXFP8Tensor, *,
    rht_block_size: int = 0, rht_seed: int = 0, step_counter: int = 0,
) -> torch.Tensor:
    """Forward matmul using transient contraction-axis RHT; never mutates stored canonical weights."""
    w_fwd = _dequantize_e4m3_2d(
        weight_smx.e4m3_data,
        weight_smx.shared_ue8m0,
        weight_smx.orig_shape,
        weight_smx.padded_shape,
        weight_smx.tile_dim,
    )
    x_f = x.to(dtype=torch.float32)
    if int(rht_block_size) > 0:
        x_f = apply_contraction_rht(x_f, rht_block_size=rht_block_size, seed=rht_seed, step_counter=step_counter, dim=-1)
        w_fwd = apply_contraction_rht(w_fwd, rht_block_size=rht_block_size, seed=rht_seed, step_counter=step_counter, dim=-1)
    return (x_f @ w_fwd.t()).to(dtype=x.dtype)


def _swizzle_128x4_u8(scale_2d: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    rows, cols = int(scale_2d.shape[0]), int(scale_2d.shape[1])
    pr = ((rows + MXFP8_SWIZZLE_ROW_ALIGN - 1) // MXFP8_SWIZZLE_ROW_ALIGN) * MXFP8_SWIZZLE_ROW_ALIGN
    pc = ((cols + MXFP8_SWIZZLE_COL_ALIGN - 1) // MXFP8_SWIZZLE_COL_ALIGN) * MXFP8_SWIZZLE_COL_ALIGN
    padded = F.pad(scale_2d, (0, pc - cols, 0, pr - rows))
    blocks = padded.view(pr // 128, 4, 32, pc // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return blocks.reshape(pr, pc), (pr, pc)


def derive_vec32_swizzled_scales(
    tensor: SplitMXFP8Tensor,
    *,
    direction: str = "fwd",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Derive metadata-only 128x4 5D Swizzle `VEC32` scales for fwd (`X W^T`) or bwd (`dY W`)."""
    _validate_no_e8m0_nan(tensor.shared_ue8m0)
    if direction not in ("fwd", "bwd"):
        raise ValueError(f"direction must be 'fwd' or 'bwd', got {direction!r}")
    ue = tensor.shared_ue8m0
    if direction == "fwd":
        scale_2d = ue.repeat_interleave(tensor.tile_dim, dim=0)
    else:
        scale_2d = ue.transpose(0, 1).repeat_interleave(tensor.tile_dim, dim=0)
    swz, pad_shape = _swizzle_128x4_u8(scale_2d)
    meta = {
        "direction": direction,
        "logical_scale_shape": tuple(int(d) for d in scale_2d.shape),
        "swizzled_shape": pad_shape,
        "raw_meta_bytes": int(scale_2d.numel()),
        "swizzled_meta_bytes": int(swz.numel()),
        "vec32_meta_pct": MXFP8_VEC32_META_OVERHEAD_PCT,
        "fp8_weight_shadow_bytes": tensor.fp8_weight_shadow_bytes(),
    }
    return swz, meta


def apply_split_mxfp8_writeback(
    weight_smx: SplitMXFP8Tensor,
    delta_w: torch.Tensor,
    *,
    sigma: float | torch.Tensor | None = None,
    softlim_mode: str = "knee_c1",
    k: float = 3.5,
    base_seed: int = 0,
    step_counter: int = 0,
    global_elem_offset: int = 0,
    w_fwd_out: torch.Tensor | None = None,
    use_wrec_wfwd: bool = False,
) -> SplitMXFP8Tensor:
    """Apply optional writeback soft limiter (`+0 B/p`), re-quantize, and optionally refresh `w_fwd_out`."""
    from .split_mxfp8_s2 import apply_writeback_soft_limiter

    eff_delta = apply_writeback_soft_limiter(delta_w, sigma=sigma, mode=softlim_mode, k=k)
    updated = quantize_split_mxfp8(
        dequantize_split_mxfp8(weight_smx, dtype=torch.float32) + eff_delta.to(dtype=torch.float32),
        base_seed=base_seed,
        step_counter=step_counter,
        global_elem_offset=global_elem_offset,
        s4_scale=weight_smx.s4_scale,
    )
    if w_fwd_out is not None:
        fwd_mode = "w_rec" if use_wrec_wfwd else "e4m3"
        materialize_split_mxfp8_forward_weight(updated, mode=fwd_mode, dtype=w_fwd_out.dtype, out=w_fwd_out)
    return updated


__all__ = [
    "MXFP8HardwareRoute",
    "MXFP8_E4M3_LEGACY_SAFE_MAX",
    "MXFP8_E4M3_SAFE_MAX",
    "MXFP8_E8M0_MAX_FINITE",
    "MXFP8_E8M0_NAN",
    "MXFP8_S4_SCALE_DEFAULT",
    "MXFP8_S4_SCALE_LEGACY",
    "MXFP8_S4_SCALE_UNBIASED",
    "MXFP8_SWIZZLE_COL_ALIGN",
    "MXFP8_SWIZZLE_ROW_ALIGN",
    "MXFP8_TILE_DIM",
    "MXFP8_VEC32_META_OVERHEAD_PCT",
    "SUPPORTED_FORWARD_MATERIALIZE_MODES",
    "SUPPORTED_RHT_BLOCK_SIZES",
    "SUPPORTED_S4_SCALES",
    "SplitMXFP8Tensor",
    "apply_contraction_rht",
    "apply_split_mxfp8_writeback",
    "dequantize_split_mxfp8",
    "derive_vec32_swizzled_scales",
    "inverse_contraction_rht",
    "materialize_split_mxfp8_forward_weight",
    "probe_mxfp8_hardware_route",
    "quantize_split_mxfp8",
    "split_mxfp8_linear_forward",
]
