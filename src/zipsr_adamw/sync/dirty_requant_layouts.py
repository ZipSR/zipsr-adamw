# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layout bijections, reference quantizers, probes, and types for dirty-block requantization."""
from __future__ import annotations
import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
import torch
from .delta_math import AnchorFullSyncRequired
QuantLayoutKind = Literal["row_major", "flashinfer_128x4_5d", "deepgemm_mn_major_u32"]
RequantFormat = Literal["mxfp8", "nvfp4"]
SUPPORTED_LAYOUT_KINDS: frozenset[str] = frozenset(
    {"row_major", "flashinfer_128x4_5d", "deepgemm_mn_major_u32"}
)
FORBIDDEN_UNPROBED_LAYOUTS: frozenset[str] = frozenset(
    {
        "flashinfer_trtllm",
        "mxfp8_cutedsl_moe",
        "flashinfer_cutedsl_v2_mma",
        "marlin",
        "megamoe",
        "w4a16_repacked",
    }
)
MXFP8_BLOCK_SIZE = 32
NVFP4_BLOCK_SIZE = 16
FP8_E4M3FN_MAX = 448.0
FP4_E2M1_MAX = 6.0
NVFP4_MAX = FP8_E4M3FN_MAX * FP4_E2M1_MAX
F32_MIN_NORMAL = 1.1754943508222875e-38
E8M0_MIN_SCALE = 5.877471754111438e-39
F32_POW2_127 = 1.7014118346046923e38
HYSTERESIS_MIN = 1.05
HYSTERESIS_MAX = 1.10
@dataclass(frozen=True)
class DirtyBlockMaskResult:
    block_size: int
    shape: tuple[int, ...]
    dirty_block_ids: torch.Tensor
    n_total_blocks: int
    n_dirty_blocks: int
    clean_skip_ratio: float
@dataclass
class NVFP4HysteresisState:
    amax_ref: float
    headroom_factor: float = 1.08
    amax_cap: float = 0.0
    weight_scale_2: float = 1.0
    steps_since_refresh: int = 0
    shrink_ratio: float = 0.75
    max_steps_without_refresh: int = 0
    full_fallback_count: int = 0
    def __post_init__(self) -> None:
        h = float(self.headroom_factor)
        if not math.isfinite(h) or h < HYSTERESIS_MIN or h > HYSTERESIS_MAX:
            raise ValueError(
                f"headroom_factor must be in [{HYSTERESIS_MIN}, {HYSTERESIS_MAX}], got {h}"
            )
        sr = float(self.shrink_ratio)
        if not math.isfinite(sr) or sr <= 0.0 or sr >= 1.0:
            raise ValueError(f"shrink_ratio must be in (0, 1), got {sr}")
        if int(self.max_steps_without_refresh) < 0:
            raise ValueError("max_steps_without_refresh must be >= 0")
        if self.amax_ref < 0.0 or not math.isfinite(self.amax_ref):
            raise ValueError(f"amax_ref must be finite and >= 0, got {self.amax_ref}")
        if self.amax_cap == 0.0 and self.amax_ref > 0.0:
            self.amax_cap = h * self.amax_ref
            self.weight_scale_2 = float(self.amax_cap / NVFP4_MAX)
        elif self.amax_ref == 0.0:
            self.amax_cap = 0.0
            self.weight_scale_2 = 1.0
@dataclass(frozen=True)
class ProbeVerificationResult:
    ok: bool
    layout_kind: str
    shape: tuple[int, ...]
    mismatches: int
    probe_digest: str
    reason: str = "ok"
@dataclass(frozen=True)
class DirtyRequantTelemetry:
    fmt: RequantFormat
    layout_kind: QuantLayoutKind
    n_total_blocks: int
    n_dirty_blocks: int
    n_scale_unchanged_blocks: int
    clean_skip_ratio: float
    triggered_full_rescale: bool
    bytes_written: int
@dataclass(frozen=True)
class LayerRequantSpec:
    fmt: RequantFormat
    layout_kind: QuantLayoutKind
    weight_attr: str
    scale_attr: str
    changed_indices_key: str
    canonical_scale_attr: str | None = None
    weight_scale_2_attr: str | None = None
    alpha_attr: str | None = None
    input_scale_2: float | None = None
    hyst_state: NVFP4HysteresisState | None = None
    probe_result: ProbeVerificationResult | None = None
    slice_guard_table: Any | None = None
    slice_key: str | None = None
    expected_epoch: int | None = None
    g1_alphas_attr: str | None = None
    g1_alphas_up_attr: str | None = None
    g2_alphas_attr: str | None = None
    expert_idx: int | None = None
    up_weight_scale_2: float | None = None
    use_triton: bool = False
def validate_logical_shape(shape: tuple[int, ...], block_size: int) -> tuple[int, int, int]:
    """Return canonical (B, M, K) for 2D [M, K] or 3D [E, M, K] shapes."""
    if len(shape) == 2:
        b, m, k = 1, int(shape[0]), int(shape[1])
    elif len(shape) == 3:
        b, m, k = int(shape[0]), int(shape[1]), int(shape[2])
    else:
        raise ValueError(f"Expected 2D [M, K] or 3D [E, M, K] shape, got {shape}")
    if b <= 0 or m <= 0 or k <= 0:
        raise ValueError(f"Shape dimensions must be positive, got {shape}")
    if k % block_size != 0:
        raise ValueError(f"Inner dim K={k} must be divisible by block_size={block_size}")
    return b, m, k
def require_fp8_e4m3fn() -> torch.dtype:
    dt = getattr(torch, "float8_e4m3fn", None)
    if dt is None:
        raise RuntimeError("torch.float8_e4m3fn is required for MXFP8/NVFP4 quantization")
    return dt
def require_fp8_e4m3fnuz() -> torch.dtype:
    dt = getattr(torch, "float8_e4m3fnuz", None)
    if dt is None:
        raise RuntimeError(
            "torch.float8_e4m3fnuz is required for CDNA3 (gfx94*) MXFP8 quantization"
        )
    return dt
def derive_dirty_block_ids(
    changed_flat_indices: torch.Tensor,
    shape: tuple[int, ...],
    block_size: int,
) -> DirtyBlockMaskResult:
    """Derive sorted unique dirty micro-block IDs solely from sparse flat indices (zero W_old)."""
    b, m, k = validate_logical_shape(shape, block_size)
    n_total = b * m * (k // block_size)
    idx = changed_flat_indices.reshape(-1)
    if idx.numel() == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=changed_flat_indices.device)
        return DirtyBlockMaskResult(
            block_size, tuple(int(d) for d in shape), empty, n_total, 0, 1.0
        )
    idx = idx.to(dtype=torch.int64)
    if bool((idx < 0).any().item()) or bool((idx >= b * m * k).any().item()):
        raise IndexError(
            f"changed_flat_indices out of bounds for shape {shape} (numel={b * m * k})"
        )
    dirty_ids = torch.unique(torch.div(idx, block_size, rounding_mode="floor"), sorted=True)
    n_dirty = int(dirty_ids.numel())
    return DirtyBlockMaskResult(
        block_size=block_size,
        shape=tuple(int(d) for d in shape),
        dirty_block_ids=dirty_ids,
        n_total_blocks=n_total,
        n_dirty_blocks=n_dirty,
        clean_skip_ratio=1.0 - (n_dirty / max(1, n_total)),
    )
def materialize_dirty_block_mask(result: DirtyBlockMaskResult) -> torch.Tensor:
    """Expand DirtyBlockMaskResult into a boolean mask [M, K_s] or [E, M, K_s]."""
    k_s = result.shape[-1] // result.block_size
    mask = torch.zeros(
        (result.n_total_blocks,), dtype=torch.bool, device=result.dirty_block_ids.device
    )
    if result.n_dirty_blocks > 0:
        mask[result.dirty_block_ids] = True
    return mask.view(result.shape[:-1] + (k_s,))
def decode_block_ids(
    dirty_block_ids: torch.Tensor, m: int, k_s: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_ids = dirty_block_ids % k_s
    row_all = torch.div(dirty_block_ids, k_s, rounding_mode="floor")
    return torch.div(row_all, m, rounding_mode="floor"), row_all % m, k_ids
def swizzle_128x4_flat_index(r: int, k: int, m: int, k_s: int, *, b: int = 0) -> int:
    """Exact forward closed-form bijection (b, r, k) -> flat_phys for 128x4 5D-Swizzle."""
    nrb, ncb = (m + 127) // 128, (k_s + 3) // 4
    tile_id = (r // 128) * ncb + (k // 4)
    in_tile = (r % 32) * 16 + ((r % 128) // 32) * 4 + (k % 4)
    return b * (nrb * ncb * 512) + tile_id * 512 + in_tile
def swizzle_128x4_flat_indices(
    b_ids: torch.Tensor, r_ids: torch.Tensor, k_ids: torch.Tensor, m: int, k_s: int
) -> torch.Tensor:
    """Vectorized forward bijection (b_ids, r_ids, k_ids) -> flat_phys for 128x4 5D-Swizzle."""
    nrb, ncb = (m + 127) // 128, (k_s + 3) // 4
    rb = torch.div(r_ids, 128, rounding_mode="floor")
    kb = torch.div(k_ids, 4, rounding_mode="floor")
    quad_r = torch.div(r_ids % 128, 32, rounding_mode="floor")
    in_tile = (r_ids % 32) * 16 + quad_r * 4 + (k_ids % 4)
    return b_ids * (nrb * ncb * 512) + (rb * ncb + kb) * 512 + in_tile
def unswizzle_128x4_flat_index(phys: int, m: int, k_s: int) -> tuple[int, int, int]:
    """Exact inverse closed-form bijection flat_phys -> (b, r, k) for 128x4 5D-Swizzle."""
    ncb = (k_s + 3) // 4
    b, rem_b = divmod(phys, ((m + 127) // 128) * ncb * 512)
    tile_id, in_t = divmod(rem_b, 512)
    rb, kb = divmod(tile_id, ncb)
    return b, rb * 128 + ((in_t % 16) // 4) * 32 + (in_t // 16), kb * 4 + (in_t % 4)
def swizzle_128x4_5d_tensor(scale_log: torch.Tensor) -> torch.Tensor:
    """Reference 128x4 5D-Swizzle transform for 2D [M, K_s] or 3D [B, M, K_s] tensors."""
    squeeze_out = scale_log.ndim == 2
    if scale_log.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D scale tensor, got shape={tuple(scale_log.shape)}")
    src = scale_log.unsqueeze(0) if squeeze_out else scale_log
    b, m, k_s = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    nrb, ncb = (m + 127) // 128, (k_s + 3) // 4
    pad = torch.zeros((b, nrb * 128, ncb * 4), dtype=scale_log.dtype, device=scale_log.device)
    pad[:, :m, :k_s].copy_(src)
    out = pad.view(b, nrb, 4, 32, ncb, 4).permute(0, 1, 4, 3, 2, 5).contiguous()
    out = out.view(b, nrb * 128, ncb * 4)
    return out.squeeze(0) if squeeze_out else out
def _compute_mxfp8_inv_scale(
    exp_i: torch.Tensor, is_zero: torch.Tensor, is_sub: torch.Tensor
) -> torch.Tensor:
    normal_exp = torch.clamp(exp_i, min=1, max=253)
    inv_norm = ((254 - normal_exp) << 23).to(torch.int32).view(torch.float32)
    inv_s = torch.where(exp_i == 254, torch.full_like(inv_norm, E8M0_MIN_SCALE), inv_norm)
    inv_s = torch.where(is_sub & ~is_zero, torch.full_like(inv_norm, F32_POW2_127), inv_s)
    return torch.where(is_zero, torch.zeros_like(inv_norm), inv_s)
def copy_1byte_scale_bits_(dst: torch.Tensor, src: torch.Tensor) -> None:
    """Bit-preserving copy between contiguous 1-byte scale buffers (`REQ-03`)."""
    if not dst.is_contiguous() or not src.is_contiguous():
        raise ValueError("1-byte scale buffers must be contiguous for bit-preserving copy")
    if dst.element_size() != 1 or src.element_size() != 1:
        raise TypeError(f"Expected 1-byte scale dtypes, got dst={dst.dtype}, src={src.dtype}")
    if dst.numel() != src.numel():
        raise ValueError(f"1-byte scale numel mismatch: dst={dst.numel()} != src={src.numel()}")
    dst.reshape(-1).view(torch.uint8).copy_(src.reshape(-1).view(torch.uint8))
def assert_finite_blocks(t: torch.Tensor, label: str = "w_dirty") -> None:
    """Reject NaN/Inf values before any in-place requantization mutation (`REQ-06`)."""
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{label} contains non-finite (NaN/Inf) values; refusing in-place requantization")
def _mxfp8_dtype_max(fp8_dtype: torch.dtype | None) -> tuple[torch.dtype, float]:
    fn_dt, fnuz_dt = require_fp8_e4m3fn(), getattr(torch, "float8_e4m3fnuz", None)
    if fp8_dtype is None or fp8_dtype == fn_dt:
        return fn_dt, FP8_E4M3FN_MAX
    if fnuz_dt is not None and fp8_dtype == fnuz_dt:
        return fnuz_dt, 240.0
    raise ValueError(f"Unsupported MXFP8 dtype={fp8_dtype!r}")
def quantize_mxfp8_block32_ref(
    blocks_f32: torch.Tensor,
    *,
    fp8_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FTZ-safe block-32 MXFP8 quantization returning (q_fp8[..., 32], exp_u8[...])."""
    if blocks_f32.shape[-1] != MXFP8_BLOCK_SIZE:
        raise ValueError(f"Expected last dim {MXFP8_BLOCK_SIZE}, got {blocks_f32.shape[-1]}")
    fp8_dt, fp8_max = _mxfp8_dtype_max(fp8_dtype)
    blocks_f32 = blocks_f32.to(dtype=torch.float32)
    assert_finite_blocks(blocks_f32, "mxfp8_blocks")
    amax = blocks_f32.abs().amax(dim=-1)
    is_zero, raw_s = amax == 0.0, amax / fp8_max
    is_sub = raw_s <= E8M0_MIN_SCALE
    exp_i = torch.clamp(
        (torch.clamp(raw_s, min=F32_MIN_NORMAL).view(torch.int32) + 0x7FFFFF) >> 23, min=0, max=254
    )
    exp_i = torch.where(is_zero | is_sub, torch.zeros_like(exp_i), exp_i)
    inv_s = _compute_mxfp8_inv_scale(exp_i, is_zero, is_sub)
    return torch.clamp(blocks_f32 * inv_s.unsqueeze(-1), min=-fp8_max, max=fp8_max).to(
        fp8_dt
    ), exp_i.to(dtype=torch.uint8)
def quantize_mxfp8_full_ref(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-tensor MXFP8 quantization reference returning (q_fp8, canonical_scale_u8)."""
    b, m, k = validate_logical_shape(tuple(w_bf16.shape), MXFP8_BLOCK_SIZE)
    k_s = k // MXFP8_BLOCK_SIZE
    blocks = w_bf16.to(dtype=torch.float32).reshape(b, m, k_s, MXFP8_BLOCK_SIZE)
    q_fp8, exp_u8 = quantize_mxfp8_block32_ref(blocks)
    return q_fp8.reshape(w_bf16.shape).contiguous(), exp_u8.reshape(
        w_bf16.shape[:-1] + (k_s,)
    ).contiguous()
def get_tma_aligned_size(x: int, alignment_elems: int = 4) -> int:
    return ((int(x) + alignment_elems - 1) // alignment_elems) * alignment_elems
def _pack_u8_quads_le_i32(src: torch.Tensor) -> torch.Tensor:
    b, m, k_s = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    k_quads = (k_s + 3) // 4
    pad_k = torch.zeros((b, m, k_quads * 4), dtype=torch.uint8, device=src.device)
    pad_k[:, :, :k_s].copy_(src)
    q = pad_k.view(b, m, k_quads, 4).to(dtype=torch.int64)
    return (q[..., 0] | (q[..., 1] << 8) | (q[..., 2] << 16) | (q[..., 3] << 24)).to(torch.int32)
def pack_4xe8m0_to_u32_mn_major(
    scale_u8: torch.Tensor, aligned_mn: int | None = None
) -> torch.Tensor:
    """Pack logical UE8M0 [M, K_s] or [B, M, K_s] into vllm#75835 MN-major int32 tensor."""
    if scale_u8.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 scale tensor, got {scale_u8.dtype}")
    if scale_u8.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D scale tensor, got {tuple(scale_u8.shape)}")
    src = scale_u8.unsqueeze(0) if scale_u8.ndim == 2 else scale_u8
    m = int(src.shape[1])
    amn = get_tma_aligned_size(m, 4) if aligned_mn is None else int(aligned_mn)
    if amn < m:
        raise ValueError(f"aligned_mn={amn} must be >= M={m}")
    packed = _pack_u8_quads_le_i32(src)
    storage = torch.zeros(
        (int(src.shape[0]), int(packed.shape[2]), amn), dtype=torch.int32, device=scale_u8.device
    )
    storage[:, :, :m].copy_(packed.permute(0, 2, 1))
    mn_view = storage.permute(0, 2, 1)[:, :m, :]
    return mn_view.squeeze(0) if scale_u8.ndim == 2 else mn_view
def patch_deepgemm_ue8m0_bytes_(
    packed_i32: torch.Tensor,
    b_ids: torch.Tensor,
    r_ids: torch.Tensor,
    k_ids: torch.Tensor,
    new_e8m0_u8: torch.Tensor,
) -> int:
    """In-place single-byte patch into MN-major packed int32 UE8M0 buffer."""
    if packed_i32.dtype != torch.int32:
        raise TypeError(f"Expected int32 packed scale buffer, got {packed_i32.dtype}")
    if b_ids.numel() == 0:
        return 0
    if packed_i32.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D packed_i32 buffer, got {tuple(packed_i32.shape)}")
    v3 = packed_i32.unsqueeze(0) if packed_i32.ndim == 2 else packed_i32
    if v3.stride(-2) != 1:
        raise ValueError(f"DeepGEMM MN-major buffer requires stride(-2)==1, got {v3.stride()}")
    untyped = v3.untyped_storage()
    off_b = int(v3.storage_offset()) * 4
    raw_u8 = torch.empty((), dtype=torch.uint8, device=packed_i32.device).set_(
        untyped, off_b, (int(untyped.nbytes()) - off_b,), (1,)
    )
    b_s = v3.stride(0) if packed_i32.ndim == 3 else 0
    word_offs = b_ids * b_s + torch.div(k_ids, 4, rounding_mode="floor") * v3.stride(2) + r_ids
    byte_offs = word_offs * 4 + (k_ids % 4)
    raw_u8[byte_offs] = new_e8m0_u8.to(dtype=torch.uint8)
    return int(byte_offs.numel())
def _quantize_e2m1_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    sign_bit = torch.where(
        torch.signbit(x),
        torch.full_like(x, 8, dtype=torch.uint8),
        torch.zeros_like(x, dtype=torch.uint8),
    )
    ax = torch.clamp(x.abs(), min=0.0, max=FP4_E2M1_MAX)
    mag = torch.zeros_like(ax, dtype=torch.uint8)
    for thresh, code, inclusive in (
        (0.25, 1, False),
        (0.75, 2, True),
        (1.25, 3, False),
        (1.75, 4, True),
        (2.5, 5, False),
        (3.5, 6, True),
        (5.0, 7, False),
    ):
        cond = (ax >= thresh) if inclusive else (ax > thresh)
        mag = torch.where(cond, torch.full_like(mag, code), mag)
    return sign_bit | mag
def quantize_nvfp4_block16_ref(
    blocks_f32: torch.Tensor, weight_scale_2: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize block-16 FP32 tensor into packed E2M1 uint8[..., 8] + float8_e4m3fn micro-scales."""
    if blocks_f32.shape[-1] != NVFP4_BLOCK_SIZE:
        raise ValueError(f"Expected last dim {NVFP4_BLOCK_SIZE}, got {blocks_f32.shape[-1]}")
    fp8_dt = require_fp8_e4m3fn()
    s2 = float(weight_scale_2)
    if not math.isfinite(s2) or s2 <= 0.0:
        raise ValueError(f"weight_scale_2 must be finite and > 0, got {weight_scale_2}")
    v = blocks_f32.to(dtype=torch.float32)
    assert_finite_blocks(v, "nvfp4_blocks")
    amax = v.abs().amax(dim=-1)
    s_blk = torch.clamp((amax / FP4_E2M1_MAX) / s2, min=0.0, max=FP8_E4M3FN_MAX).to(fp8_dt)
    denom = s_blk.to(dtype=torch.float32) * s2
    inv_denom = torch.where(
        denom > 0.0, 1.0 / torch.clamp(denom, min=1e-30), torch.zeros_like(denom)
    )
    codes = _quantize_e2m1_ties_to_even(v * inv_denom.unsqueeze(-1))
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(dtype=torch.uint8)
    return packed, s_blk
def quantize_nvfp4_full_ref(
    w_bf16: torch.Tensor, weight_scale_2: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-tensor NVFP4 quantization reference returning (packed_u8, canonical_scale_e4m3)."""
    b, m, k = validate_logical_shape(tuple(w_bf16.shape), NVFP4_BLOCK_SIZE)
    k_s = k // NVFP4_BLOCK_SIZE
    blocks = w_bf16.to(dtype=torch.float32).reshape(b, m, k_s, NVFP4_BLOCK_SIZE)
    packed, s_blk = quantize_nvfp4_block16_ref(blocks, weight_scale_2)
    return (
        packed.reshape(w_bf16.shape[:-1] + (k // 2,)).contiguous(),
        s_blk.reshape(w_bf16.shape[:-1] + (k_s,)).contiguous(),
    )
def init_nvfp4_hysteresis_state(
    w_bf16: torch.Tensor,
    *,
    headroom_factor: float = 1.08,
    shrink_ratio: float = 0.75,
    max_steps_without_refresh: int = 0,
) -> NVFP4HysteresisState:
    """Initialize NVFP4HysteresisState from the full initial BF16 tensor."""
    amax_ref = float(w_bf16.to(torch.float32).abs().amax().item()) if w_bf16.numel() > 0 else 0.0
    return NVFP4HysteresisState(
        amax_ref=amax_ref,
        headroom_factor=headroom_factor,
        shrink_ratio=shrink_ratio,
        max_steps_without_refresh=max_steps_without_refresh,
    )
def check_layout_supported(layout_kind: str) -> None:
    if layout_kind in FORBIDDEN_UNPROBED_LAYOUTS or layout_kind not in SUPPORTED_LAYOUT_KINDS:
        raise AnchorFullSyncRequired(f"unsupported_or_repacked_layout:{layout_kind}")
def _fail_probe(
    layout_kind: str, shape: tuple[int, ...], tag: str, reason: str
) -> ProbeVerificationResult:
    digest = hashlib.sha256(f"{tag}:{layout_kind}:{shape}".encode()).hexdigest()[:16]
    return ProbeVerificationResult(
        False, str(layout_kind), tuple(int(d) for d in shape), 1, digest, reason
    )
def _compare_probe_layout(
    layout_kind: str, probe_in: torch.Tensor, probe_log: torch.Tensor, probe_phys: torch.Tensor
) -> tuple[int, str]:
    total = int(probe_log.numel())
    if layout_kind == "row_major":
        if tuple(probe_phys.shape) != tuple(probe_in.shape):
            return total, f"shape_mismatch:{tuple(probe_phys.shape)}!={tuple(probe_in.shape)}"
        mm = int((probe_phys.reshape(-1) != probe_log.reshape(-1)).sum().item())
        return mm, ("row_major_permutation_mismatch" if mm else "ok")
    if layout_kind == "flashinfer_128x4_5d":
        exp_phys = swizzle_128x4_5d_tensor(probe_in)
        if probe_phys.numel() != exp_phys.numel():
            return total, f"numel_mismatch:{probe_phys.numel()}!={exp_phys.numel()}"
        mm = int((probe_phys.reshape(-1) != exp_phys.reshape(-1)).sum().item())
        return mm, ("swizzle_128x4_5d_mismatch" if mm else "ok")
    mm = int((probe_phys.reshape(-1) != probe_log.reshape(-1)).sum().item())
    return mm, ("deepgemm_mn_major_mismatch" if mm else "ok")
def run_layout_index_probe(
    shape: tuple[int, ...],
    layout_kind: str,
    transform_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    w13_order: Literal["gate_up", "up_gate"] = "gate_up",
) -> ProbeVerificationResult:
    """Verify physical scale-slot bijection and optional MoE w13 gate/up half ordering."""
    if layout_kind in FORBIDDEN_UNPROBED_LAYOUTS or layout_kind not in SUPPORTED_LAYOUT_KINDS:
        return _fail_probe(
            layout_kind, shape, "unsupported", f"unsupported_or_repacked_layout:{layout_kind}"
        )
    if w13_order != "gate_up":
        return _fail_probe(
            layout_kind, shape, f"w13_{w13_order}", f"w13_order_mismatch:{w13_order}"
        )
    if len(shape) not in (2, 3):
        raise ValueError(f"Expected 2D [M, K_s] or 3D [B, M, K_s] scale shape, got {shape}")
    b = 1 if len(shape) == 2 else int(shape[0])
    m, k_s = int(shape[-2]), int(shape[-1])
    probe_log = torch.arange(1, b * m * k_s + 1, dtype=torch.int64).view(b, m, k_s)
    probe_in = probe_log.squeeze(0) if len(shape) == 2 else probe_log
    probe_phys = transform_fn(probe_in)
    mm, reason = _compare_probe_layout(layout_kind, probe_in, probe_log, probe_phys)
    from .safetensors_stream import tensor_raw_bytes_view
    h = hashlib.sha256(f"{layout_kind}|{tuple(shape)}|{w13_order}|{mm}".encode())
    h.update(tensor_raw_bytes_view(probe_phys))
    return ProbeVerificationResult(
        mm == 0, str(layout_kind), tuple(int(d) for d in shape), mm, h.hexdigest()[:16], reason
    )
