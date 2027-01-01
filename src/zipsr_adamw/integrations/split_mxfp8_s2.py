# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Writeback soft limiter (`knee_c1`/`tanh`) and 10-bit `E4M5` `s2_wrap4` residual packing."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..quant import philox4x32
from .split_mxfp8 import (
    MXFP8_E4M3_SAFE_MAX,
    MXFP8_TILE_DIM,
    SUPPORTED_FORWARD_MATERIALIZE_MODES,
    _compute_tile_ue8m0,
    _dequantize_e4m3_2d,
    _sub_e4m3_ulp_step,
    _tile_pad_2d,
    _tiled_linear_offsets,
    _validate_no_e4m3_nan,
    _validate_no_e8m0_nan,
    _write_materialized_out,
)

SOFTLIM_DEFAULT_K: float = 3.5
SUPPORTED_SOFTLIM_MODES: tuple[str, ...] = ("none", "knee_c1", "tanh")
S2_WRAP4_DIVISOR: float = 4.0
S2_ELEMS_PER_U8: int = 4
S2_ELEMS_PER_U32: int = 16
BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4: float = 1.0 + 1.0 / 1024.0 + 0.25
BPP_OPT_MUON_4BIT_UE8M0: float = 0.5 + 1.0 / 128.0
BPP_S1_S2_WRAP4_2D_TOTAL: float = BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4 + BPP_OPT_MUON_4BIT_UE8M0
RESIDUAL_TRAFFIC_REDUCTION_VS_S4_PCT: float = -50.0
SUB2BP_QUALIFICATION_STATUS: str = "EXPERIMENTAL_SUB2BP_SFT_RLVR"
SUPPORTED_S2_RESIDUAL_MODES: tuple[str, ...] = ("s2_wrap4",)
REJECTED_S3_MODES: frozenset[str] = frozenset({"s3", "s3_8_wrap", "s3_6"})


def _validate_softlim_sigma(
    sigma: float | torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    if sigma is None:
        raise ValueError(
            "Writeback soft limiter requires explicit layer-global scalar sigma = eff_lr * r_y; "
            "unclipped block-local RMS is forbidden."
        )
    if isinstance(sigma, torch.Tensor):
        if sigma.numel() != 1:
            raise ValueError("sigma must be a layer-global scalar (numel == 1), never a block-local tensor.")
        if sigma.device.type == "cpu":
            val = float(sigma.item())
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"sigma must be finite and > 0, got {val!r}.")
        return sigma.detach().to(device=device, dtype=torch.float32).reshape(())
    val = float(sigma)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"sigma must be finite and > 0, got {sigma!r}.")
    return torch.tensor(val, device=device, dtype=torch.float32)


def softlim_knee_c1(
    delta_w: torch.Tensor,
    *,
    sigma: float | torch.Tensor | None,
    k: float = SOFTLIM_DEFAULT_K,
) -> torch.Tensor:
    """Piecewise C1 knee soft limiter with exact zero shrinkage inside `|u| <= (k - 1) * sigma`."""
    k_f = float(k)
    if not (math.isfinite(k_f) and k_f > 1.0):
        raise ValueError(f"knee_c1 requires finite k > 1.0, got {k!r}.")
    sig = _validate_softlim_sigma(sigma, device=delta_w.device)
    u = delta_w.to(dtype=torch.float32)
    abs_u = u.abs()
    tau0 = (k_f - 1.0) * sig
    tail = torch.sign(u) * (tau0 + sig * torch.tanh((abs_u - tau0).clamp_min(0.0) / sig))
    return torch.where(abs_u <= tau0, u, tail).to(dtype=delta_w.dtype)


def softlim_tanh(
    delta_w: torch.Tensor,
    *,
    sigma: float | torch.Tensor | None,
    k: float = SOFTLIM_DEFAULT_K,
) -> torch.Tensor:
    """Global smooth `tanh` soft limiter (`k * sigma * tanh(u / (k * sigma))`) for ablations."""
    k_f = float(k)
    if not (math.isfinite(k_f) and k_f > 0.0):
        raise ValueError(f"tanh soft limiter requires finite k > 0.0, got {k!r}.")
    sig = _validate_softlim_sigma(sigma, device=delta_w.device)
    tau = k_f * sig
    return (tau * torch.tanh(delta_w.to(dtype=torch.float32) / tau)).to(dtype=delta_w.dtype)


def apply_writeback_soft_limiter(
    delta_w: torch.Tensor,
    *,
    sigma: float | torch.Tensor | None = None,
    mode: str = "knee_c1",
    k: float = SOFTLIM_DEFAULT_K,
) -> torch.Tensor:
    """Dispatch writeback soft limiter (`none`, `knee_c1`, or `tanh`); strictly `+0 B/p`."""
    if mode == "none":
        return delta_w
    if mode == "knee_c1":
        return softlim_knee_c1(delta_w, sigma=sigma, k=k)
    if mode == "tanh":
        return softlim_tanh(delta_w, sigma=sigma, k=k)
    raise ValueError(f"Unsupported softlim mode={mode!r}; expected one of {SUPPORTED_SOFTLIM_MODES}.")


def validate_s2_residual_spec(
    residual_mode: str = "s2_wrap4",
    residual_bits: int = 2,
) -> str:
    """Validate 2-bit `s2_wrap4` residual specification and explicitly reject `s3`."""
    mode = str(residual_mode).strip().lower()
    bits = int(residual_bits)
    if bits == 3 or mode in REJECTED_S3_MODES:
        raise ValueError(
            "s3 (3-bit / 11-bit) residual is explicitly rejected due to non-power-of-two "
            "cross-word packing penalty and Pareto dominance by s2_wrap4."
        )
    if bits != 2:
        raise ValueError(f"Unsupported residual_bits={residual_bits!r}; expected 2 for s2_wrap4.")
    if mode not in SUPPORTED_S2_RESIDUAL_MODES:
        raise ValueError(f"Unsupported residual_mode={residual_mode!r}; expected {SUPPORTED_S2_RESIDUAL_MODES}.")
    return mode


def pack_s2_u8(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack signed 2-bit codes in `[-2, 1]` at 4 elements per `uint8` (zero cross-byte split)."""
    q = torch.clamp(q_i8.to(dtype=torch.int8), -2, 1).reshape(-1)
    rem = q.numel() % S2_ELEMS_PER_U8
    if rem != 0:
        q = F.pad(q, (0, S2_ELEMS_PER_U8 - rem))
    u = (q + 2).to(dtype=torch.uint8)
    return (u[0::4] | (u[1::4] << 2) | (u[2::4] << 4) | (u[3::4] << 6)).contiguous()


def unpack_s2_u8(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack `uint8`-packed 2-bit codes back into float32 values in `[-2, 1]`."""
    p = packed.to(dtype=torch.uint8).reshape(-1)
    lanes = tuple(((p >> shift) & 0x03).to(dtype=torch.int8) - 2 for shift in (0, 2, 4, 6))
    return torch.stack(lanes, dim=-1).reshape(-1)[: int(numel)].to(dtype=torch.float32)


def pack_s2_u32(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack signed 2-bit codes at 16 elements per `uint32` word (zero cross-word split)."""
    q = torch.clamp(q_i8.to(dtype=torch.int8), -2, 1).reshape(-1)
    rem = q.numel() % S2_ELEMS_PER_U32
    if rem != 0:
        q = F.pad(q, (0, S2_ELEMS_PER_U32 - rem))
    return pack_s2_u8(q).view(torch.uint32)


def unpack_s2_u32(packed_u32: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack 16-elements-per-word `uint32`/`int32` 2-bit buffer into float32 `[-2, 1]`."""
    if packed_u32.dtype not in (torch.uint32, torch.int32):
        raise ValueError(f"Expected uint32 or int32 packed tensor, got {packed_u32.dtype}.")
    return unpack_s2_u8(packed_u32.contiguous().view(torch.uint8), numel)


@dataclass(frozen=True)
class SplitMXFP8S2Tensor:
    """Persistent 10-bit `E4M5` Split-MXFP8 storage (`E4M3 + UE8M0 + s2_wrap4`, `1.2509765625 B/p`)."""

    e4m3_data: torch.Tensor
    shared_ue8m0: torch.Tensor
    s2_residual: torch.Tensor
    orig_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    tile_dim: int = MXFP8_TILE_DIM
    residual_mode: str = "s2_wrap4"
    qualification_status: str = SUB2BP_QUALIFICATION_STATUS

    def fp8_weight_shadow_bytes(self) -> int:
        """Strictly zero duplicate FP8 weight transpose/copy shadow buffer."""
        return 0

    def s2_residual_u32(self) -> torch.Tensor:
        """Zero-copy `uint32` view (16 elements per word, zero cross-word boundary split)."""
        return self.s2_residual.contiguous().view(torch.uint32)

    def bytes_per_param(self) -> float:
        """Persistent storage bytes per logical element (`1.2509765625` B/p when 32-aligned)."""
        total = self.e4m3_data.numel() + self.shared_ue8m0.numel() + self.s2_residual.numel()
        return float(total) / float(max(1, math.prod(self.orig_shape)))


def _sr_round_s2_raw(
    w_norm: torch.Tensor,
    e4_f: torch.Tensor,
    ulp: torch.Tensor,
    base_seed: int,
    step_counter: int,
    philox_rounds: int,
    elem_offsets: torch.Tensor,
) -> torch.Tensor:
    res = (((w_norm - e4_f) / ulp) * S2_WRAP4_DIVISOR).reshape(-1)
    r0 = philox4x32(int(base_seed), elem_offsets, step_counter=int(step_counter), n_rounds=int(philox_rounds))[0]
    u01 = (r0 & 0xFFFF).to(dtype=torch.float32) * (1.0 / 65536.0)
    fl = torch.floor(res)
    return torch.clamp(fl + (u01 < (res - fl)).to(dtype=torch.float32), -2.0, 2.0).to(dtype=torch.int8)


def _carry_wrap_s2(
    e4_t: torch.Tensor,
    e4_f: torch.Tensor,
    ulp: torch.Tensor,
    s2_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_shaped = s2_raw.view(e4_t.shape)
    carry = (raw_shaped == 2) & (e4_f < MXFP8_E4M3_SAFE_MAX)
    e4_next = torch.clamp(e4_f + ulp, -MXFP8_E4M3_SAFE_MAX, MXFP8_E4M3_SAFE_MAX).to(dtype=torch.float8_e4m3fn)
    ulp_next = _sub_e4m3_ulp_step(e4_next.to(dtype=torch.float32))
    wrapped = torch.where(ulp_next > ulp, torch.full_like(raw_shaped, -1), torch.full_like(raw_shaped, -2))
    e4_out = torch.where(carry, e4_next, e4_t)
    s2_out = torch.where(carry, wrapped, raw_shaped).clamp(-2, 1)
    return e4_out, s2_out


def _quantize_tiled_s2_wrap4(
    tiled: torch.Tensor,
    padded_shape: tuple[int, int],
    *,
    base_seed: int,
    step_counter: int,
    philox_rounds: int,
    global_elem_offset: int,
    max_finite: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    exp_u8, eff = _compute_tile_ue8m0(tiled, max_finite=float(max_finite))
    w_norm = torch.clamp(tiled / eff.unsqueeze(-1).unsqueeze(-1), -float(max_finite), float(max_finite))
    e4_t = w_norm.to(dtype=torch.float8_e4m3fn)
    e4_f = e4_t.to(dtype=torch.float32)
    ulp = _sub_e4m3_ulp_step(e4_f)
    offs = _tiled_linear_offsets(padded_shape, global_elem_offset, tiled.device)
    s2_raw = _sr_round_s2_raw(w_norm, e4_f, ulp, base_seed, step_counter, philox_rounds, offs)
    e4_out, s2_out = _carry_wrap_s2(e4_t, e4_f, ulp, s2_raw)
    return e4_out.permute(0, 2, 1, 3).reshape(padded_shape).contiguous(), exp_u8.contiguous(), pack_s2_u8(s2_out)


def quantize_split_mxfp8_s2_wrap4(
    weight: torch.Tensor,
    *,
    base_seed: int = 0,
    step_counter: int = 0,
    philox_rounds: int = 7,
    global_elem_offset: int = 0,
    max_finite: float = MXFP8_E4M3_SAFE_MAX,
    residual_mode: str = "s2_wrap4",
    residual_bits: int = 2,
) -> SplitMXFP8S2Tensor:
    """Quantize a 2D weight tensor to isotropic 32x32 10-bit `E4M5` via unbiased `s2_wrap4` carry wrap."""
    mode = validate_s2_residual_spec(residual_mode, residual_bits)
    if weight.ndim != 2:
        raise ValueError(f"Split-MXFP8-S2 expects a 2D tensor, got shape {tuple(weight.shape)}")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("Split-MXFP8-S2 requires finite weights; got NaN/Inf.")
    if int(global_elem_offset) < 0:
        raise ValueError(f"global_elem_offset must be >= 0, got {int(global_elem_offset)}.")
    tiled, orig_shape, padded_shape = _tile_pad_2d(weight)
    e4_out, exp_u8, s2_packed = _quantize_tiled_s2_wrap4(
        tiled, padded_shape, base_seed=base_seed, step_counter=step_counter,
        philox_rounds=philox_rounds, global_elem_offset=global_elem_offset, max_finite=max_finite,
    )
    return SplitMXFP8S2Tensor(e4_out, exp_u8, s2_packed, orig_shape, padded_shape, MXFP8_TILE_DIM, mode)


def dequantize_split_mxfp8_s2_wrap4(
    tensor: SplitMXFP8S2Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct 2D tensor from `SplitMXFP8S2Tensor` (rejects `s3`, `E8M0 0xFF`, and `E4M3 0x7F/0xFF`)."""
    validate_s2_residual_spec(tensor.residual_mode, 2)
    _validate_no_e8m0_nan(tensor.shared_ue8m0)
    _validate_no_e4m3_nan(tensor.e4m3_data)
    pr, pc = tensor.padded_shape
    td = tensor.tile_dim
    s2_2d = unpack_s2_u8(tensor.s2_residual, pr * pc).view(pr // td, pc // td, td, td).permute(0, 2, 1, 3).reshape(pr, pc)
    e4_f = tensor.e4m3_data.to(dtype=torch.float32)
    w_norm = e4_f + (s2_2d / S2_WRAP4_DIVISOR) * _sub_e4m3_ulp_step(e4_f)
    eff = torch.ldexp(torch.ones_like(tensor.shared_ue8m0, dtype=torch.float32), tensor.shared_ue8m0.to(dtype=torch.int32) - 127)
    w_tiled = w_norm.view(pr // td, td, pc // td, td).permute(0, 2, 1, 3) * eff.unsqueeze(-1).unsqueeze(-1)
    return w_tiled.permute(0, 2, 1, 3).reshape(pr, pc)[: tensor.orig_shape[0], : tensor.orig_shape[1]].to(dtype=dtype)


def materialize_split_mxfp8_s2_forward_weight(
    tensor: SplitMXFP8S2Tensor,
    *,
    mode: str = "w_rec",
    dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Materialize zero-extra-byte 10-bit `w_rec` or 8-bit `e4m3` forward weight from `SplitMXFP8S2Tensor`."""
    if mode not in SUPPORTED_FORWARD_MATERIALIZE_MODES:
        raise ValueError(
            f"Unsupported forward materialization mode={mode!r}; expected one of {SUPPORTED_FORWARD_MATERIALIZE_MODES}."
        )
    if mode == "w_rec":
        mat = dequantize_split_mxfp8_s2_wrap4(tensor, dtype=dtype)
    else:
        validate_s2_residual_spec(tensor.residual_mode, 2)
        mat = _dequantize_e4m3_2d(
            tensor.e4m3_data, tensor.shared_ue8m0, tensor.orig_shape, tensor.padded_shape, tensor.tile_dim
        )
    return _write_materialized_out(mat, orig_shape=tensor.orig_shape, dtype=dtype, out=out)


def apply_split_mxfp8_s2_writeback(
    weight_s2: SplitMXFP8S2Tensor,
    delta_w: torch.Tensor,
    *,
    sigma: float | torch.Tensor | None = None,
    softlim_mode: str = "knee_c1",
    k: float = SOFTLIM_DEFAULT_K,
    base_seed: int = 0,
    step_counter: int = 0,
    global_elem_offset: int = 0,
    w_fwd_out: torch.Tensor | None = None,
    use_wrec_wfwd: bool = False,
) -> SplitMXFP8S2Tensor:
    """Apply writeback soft limiter (`+0 B/p`), re-quantize `s2_wrap4`, and optionally refresh `w_fwd_out`."""
    eff_delta = apply_writeback_soft_limiter(delta_w, sigma=sigma, mode=softlim_mode, k=k)
    updated = quantize_split_mxfp8_s2_wrap4(
        dequantize_split_mxfp8_s2_wrap4(weight_s2, dtype=torch.float32) + eff_delta.to(dtype=torch.float32),
        base_seed=base_seed,
        step_counter=step_counter,
        global_elem_offset=global_elem_offset,
        residual_mode=weight_s2.residual_mode,
    )
    if w_fwd_out is not None:
        fwd_mode = "w_rec" if use_wrec_wfwd else "e4m3"
        materialize_split_mxfp8_s2_forward_weight(updated, mode=fwd_mode, dtype=w_fwd_out.dtype, out=w_fwd_out)
    return updated


__all__ = [
    "BPP_OPT_MUON_4BIT_UE8M0",
    "BPP_S1_S2_WRAP4_2D_TOTAL",
    "BPP_WEIGHT_SPLIT_MXFP8_S2_WRAP4",
    "REJECTED_S3_MODES",
    "RESIDUAL_TRAFFIC_REDUCTION_VS_S4_PCT",
    "S2_ELEMS_PER_U32",
    "S2_ELEMS_PER_U8",
    "S2_WRAP4_DIVISOR",
    "SOFTLIM_DEFAULT_K",
    "SUB2BP_QUALIFICATION_STATUS",
    "SUPPORTED_S2_RESIDUAL_MODES",
    "SUPPORTED_SOFTLIM_MODES",
    "SplitMXFP8S2Tensor",
    "apply_split_mxfp8_s2_writeback",
    "apply_writeback_soft_limiter",
    "dequantize_split_mxfp8_s2_wrap4",
    "materialize_split_mxfp8_s2_forward_weight",
    "pack_s2_u32",
    "pack_s2_u8",
    "quantize_split_mxfp8_s2_wrap4",
    "softlim_knee_c1",
    "softlim_tanh",
    "unpack_s2_u32",
    "unpack_s2_u8",
    "validate_s2_residual_spec",
]
