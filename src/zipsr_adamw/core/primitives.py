# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-0 device, DTensor, deterministic seed, and BF16 ordinal primitives."""
from __future__ import annotations

import hashlib
import struct
import weakref
from collections.abc import Sequence
from typing import Any

import torch

from ..quant import is_xla_device as is_xla_device
from .step_dirty import validate_fsdp2_global_offset_layout, write_p_with_dirty_bitmap

DELTA_MODE_SIGNED_ULP_MOD16: int = 3
_MOD16_MASK: int = 0xFFFF
def bf16_to_mono_u16(values: torch.Tensor) -> torch.Tensor:
    """Map BF16 (or uint16 bit pattern) tensor to order-preserving ordinals in `[0, 65535]`."""
    raw = values.view(torch.int16) if values.dtype == torch.bfloat16 else values
    x = raw.to(torch.int32) & _MOD16_MASK
    return torch.where((x & 0x8000) == 0, x ^ 0x8000, x ^ _MOD16_MASK)
_XPU_TRITON_PROBE_RESULT: bool | None = None
_XPU_TRITON_PROBE_ERROR: str | None = None
_CPU_MIRROR_MESH_CACHE: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_CPU_MIRROR_MESH_FALLBACK: dict[tuple[Any, ...], Any] = {}
def contiguous_stride(shape: tuple[int, ...] | torch.Size) -> tuple[int, ...]:
    """Return row-major contiguous strides for `shape`."""
    n = len(shape)
    if n == 0:
        return ()
    st = [1] * n
    for i in range(n - 2, -1, -1):
        st[i] = st[i + 1] * int(shape[i + 1])
    return tuple(st)
def cpu_mirror_mesh(mesh: Any) -> Any:
    """Return a CPU `DeviceMesh` mirroring `mesh` (0 B accelerator VRAM) for host/DCP DTensors."""
    if mesh is None:
        return None
    if str(getattr(mesh, "device_type", "")) == "cpu":
        return mesh
    try:
        cached = _CPU_MIRROR_MESH_CACHE.get(mesh)
        if cached is not None:
            return cached
    except TypeError:
        cached = None
    mesh_t = getattr(mesh, "mesh", None)
    if mesh_t is None:
        return None
    if isinstance(mesh_t, torch.Tensor):
        mesh_cpu = mesh_t.detach().to(device="cpu")
        mesh_key = (tuple(mesh_cpu.shape), tuple(mesh_cpu.reshape(-1).tolist()))
    else:
        mesh_cpu = torch.as_tensor(mesh_t, device="cpu")
        mesh_key = (tuple(mesh_cpu.shape), tuple(mesh_cpu.reshape(-1).tolist()))
    dim_names = getattr(mesh, "mesh_dim_names", None)
    dim_key = tuple(dim_names) if dim_names is not None else None
    fb_key = (mesh_key, dim_key)
    if fb_key in _CPU_MIRROR_MESH_FALLBACK:
        return _CPU_MIRROR_MESH_FALLBACK[fb_key]
    try:
        from torch.distributed.device_mesh import DeviceMesh
        out = DeviceMesh("cpu", mesh_cpu, mesh_dim_names=dim_names)
    except Exception:
        return None
    try:
        _CPU_MIRROR_MESH_CACHE[mesh] = out
    except TypeError:
        _CPU_MIRROR_MESH_FALLBACK[fb_key] = out
    return out
def wrap_host_tensor_for_dtensor(
    local_cpu: torch.Tensor,
    ref_param: torch.Tensor,
    *,
    global_shape: tuple[int, ...] | torch.Size | None = None,
    placements: Any = None,
) -> torch.Tensor:
    """Wrap a CPU local tensor as a `0 B`-VRAM CPU `DTensor` mirroring `ref_param`."""
    mesh = getattr(ref_param, "device_mesh", None)
    pls = getattr(ref_param, "placements", None) if placements is None else placements
    if mesh is None or pls is None:
        return local_cpu
    cpu_mesh = cpu_mirror_mesh(mesh)
    if cpu_mesh is None:
        return local_cpu
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor
    if global_shape is None:
        g_shape = tuple(int(s) for s in ref_param.shape)
    else:
        g_shape = tuple(int(s) for s in global_shape)
    return DTensor.from_local(
        local_cpu,
        device_mesh=cpu_mesh,
        placements=pls,
        run_check=False,
        shape=torch.Size(g_shape),
        stride=contiguous_stride(g_shape),
    )
def is_xpu_available() -> bool:
    """Return True if `torch.xpu` exists and reports an available device."""
    xpu_mod = getattr(torch, "xpu", None)
    if xpu_mod is None or not hasattr(xpu_mod, "is_available"):
        return False
    try:
        return bool(xpu_mod.is_available())
    except Exception:
        return False
def _xpu_bf16_ok(xpu_mod: Any, device: torch.device | str | None) -> bool:
    if device is None:
        return bool(xpu_mod.is_bf16_supported())
    dev = torch.device(device)
    if dev.type == "xpu" and dev.index is not None and hasattr(xpu_mod, "device"):
        with xpu_mod.device(dev.index):
            return bool(xpu_mod.is_bf16_supported())
    return bool(xpu_mod.is_bf16_supported())
def is_xpu_bf16_supported(device: torch.device | str | None = None) -> bool:
    """Return True if `torch.xpu` supports BF16 kernels on `device` (or the active device)."""
    xpu_mod = getattr(torch, "xpu", None)
    if not is_xpu_available() or xpu_mod is None or not hasattr(xpu_mod, "is_bf16_supported"):
        return False
    try:
        return _xpu_bf16_ok(xpu_mod, device)
    except Exception:
        return False
def is_accelerator_available() -> bool:
    """Return True if CUDA/ROCm or XPU is available."""
    return bool(torch.cuda.is_available() or is_xpu_available())
def is_accelerator_tensor(t: torch.Tensor) -> bool:
    """Return True if `t` resides on a supported accelerator device (`cuda` or `xpu`)."""
    return t.device.type in ("cuda", "xpu")
def get_device_module(device: torch.device | str) -> Any:
    """Return the PyTorch device module (`torch.cuda` / `torch.xpu`) for `device`."""
    dev = torch.device(device)
    if hasattr(torch, "get_device_module"):
        try:
            return torch.get_device_module(dev)
        except Exception:
            pass
    if dev.type == "cuda":
        return torch.cuda
    if dev.type == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None:
            return xpu_mod
    raise RuntimeError(f"No accelerator device module available for device={dev!r}")
def _triton_xpu_probe_ok() -> bool:
    """One-shot check whether Triton's Intel XPU backend is usable; latches result and sanitized error."""
    global _XPU_TRITON_PROBE_RESULT, _XPU_TRITON_PROBE_ERROR
    if _XPU_TRITON_PROBE_RESULT is not None:
        return _XPU_TRITON_PROBE_RESULT
    try:
        import triton.runtime.driver as _drv
        active = getattr(_drv, "active", None)
        target_fn = getattr(active, "get_current_target", None)
        if callable(target_fn):
            tgt = target_fn()
            ok = str(getattr(tgt, "backend", "")).lower() == "xpu"
            _XPU_TRITON_PROBE_RESULT = ok
            _XPU_TRITON_PROBE_ERROR = None if ok else "triton_xpu_backend_unavailable"
            return ok
        _XPU_TRITON_PROBE_ERROR = "triton_xpu_get_current_target_missing"
    except Exception as exc:
        _XPU_TRITON_PROBE_ERROR = f"{type(exc).__name__}:triton_xpu_driver_init_failed"
    _XPU_TRITON_PROBE_RESULT = False
    return False
def get_xpu_triton_probe_error() -> str | None:
    """Return the latched sanitized XPU Triton probe error (zero host paths)."""
    return _XPU_TRITON_PROBE_ERROR
def reset_xpu_triton_probe_cache() -> None:
    """Clear the latched one-shot XPU Triton probe state (for tests)."""
    global _XPU_TRITON_PROBE_RESULT, _XPU_TRITON_PROBE_ERROR
    _XPU_TRITON_PROBE_RESULT = None
    _XPU_TRITON_PROBE_ERROR = None
def is_triton_device(device: torch.device | str) -> bool:
    """Return True when `device` supports launching ZipSR Triton v3 kernels."""
    dev = torch.device(device)
    if dev.type == "cuda":
        return True
    if dev.type == "xpu" and is_xpu_available() and _triton_xpu_probe_ok():
        return True
    return False
def pin_memory_supported(device: torch.device | str | None = None) -> bool:
    """Return True when pinned host memory allocation is supported for `device`."""
    if device is None:
        return is_accelerator_available()
    dev = torch.device(device)
    if dev.type == "cuda":
        return bool(torch.cuda.is_available())
    if dev.type == "xpu":
        return is_xpu_available()
    return False
_PIN_PROVIDER: Any = None
def _set_active_pin_provider(fn: Any) -> None:
    global _PIN_PROVIDER
    _PIN_PROVIDER = fn
def safe_pin_memory(
    t: torch.Tensor,
    *,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> torch.Tensor:
    """Delegate pinning to `runtime.host_dma` when registered (CPU-safe no-op otherwise)."""
    if not enabled or t.device.type != "cpu" or t.is_pinned():
        return t
    prov = _PIN_PROVIDER
    if prov is not None:
        return prov(t, device=device, enabled=enabled)
    if not pin_memory_supported(device):
        return t
    return t
def is_dtensor(t: Any) -> bool:
    """Return True if `t` exposes PyTorch `DTensor` mesh/placement attributes."""
    return hasattr(t, "device_mesh") and hasattr(t, "placements")
def _import_dtensor() -> Any:
    """Import `DTensor` supporting both PyTorch 2.6+ (`tensor`) and 2.4 (`_tensor`)."""
    try:
        from torch.distributed.tensor import DTensor
        return DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor as _LegacyDTensor
        return _LegacyDTensor
def is_shard_placement(pl: Any) -> bool:
    """Return True for PyTorch `Shard` or `_StridedShard` placements."""
    return type(pl).__name__ in ("Shard", "_StridedShard")
def has_non_dim0_shard(placements: Any) -> bool:
    """Return True if any shard placement splits a dimension other than `0`."""
    return any(is_shard_placement(pl) and int(pl.dim) != 0 for pl in placements)
def unwrap_local(t: torch.Tensor) -> torch.Tensor:
    """Return the rank-local tensor backing `t` (or `t` itself for plain tensors)."""
    if hasattr(t, "to_local"):
        return t.to_local()
    return t
def _contiguous_stride(shape: Sequence[int]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * int(shape[idx + 1])
    return tuple(strides)
def global_shape(t: torch.Tensor) -> tuple[int, ...]:
    """Return the canonical global tensor shape, honoring sentinel logical-shape metadata."""
    from .runtime_hooks import get_logical_shape
    raw_log = get_logical_shape(t)
    if unwrap_local(t).numel() == 0 and raw_log:
        return tuple(int(d) for d in raw_log)
    return tuple(int(d) for d in t.shape)
def wrap_like_dtensor(
    local: torch.Tensor,
    template: torch.Tensor,
    *,
    shape: Sequence[int] | torch.Size | None = None,
    stride: Sequence[int] | None = None,
    to_template_device: bool = True,
) -> torch.Tensor:
    """Wrap `local` as a `DTensor` matching `template`'s mesh/placements when applicable."""
    if not is_dtensor(template):
        return local
    DTensor = _import_dtensor()
    if shape is None:
        g_shape = torch.Size(template.shape)
        g_stride = (
            tuple(int(s) for s in template.stride())
            if stride is None
            else tuple(int(s) for s in stride)
        )
    else:
        g_shape = torch.Size(int(d) for d in shape)
        g_stride = _contiguous_stride(g_shape) if stride is None else tuple(int(s) for s in stride)
    wrapped: torch.Tensor = DTensor.from_local(
        local,
        device_mesh=template.device_mesh,  # type: ignore[attr-defined]
        placements=template.placements,  # type: ignore[attr-defined]
        run_check=False,
        shape=g_shape,
        stride=g_stride,
    )
    if to_template_device:
        wrapped = wrapped.to(template.device)
    return wrapped
def as_cpu_mirror_dtensor(t: torch.Tensor) -> torch.Tensor:
    """Return a CPU-backed tensor mirroring `t`'s DTensor mesh/placements metadata."""
    if not is_dtensor(t):
        return t.detach().cpu() if t.device.type != "cpu" else t.detach()
    local_cpu = unwrap_local(t).detach()
    if local_cpu.device.type != "cpu":
        local_cpu = local_cpu.cpu()
    DTensor = _import_dtensor()
    return DTensor.from_local(
        local_cpu,
        device_mesh=t.device_mesh,  # type: ignore[attr-defined]
        placements=t.placements,  # type: ignore[attr-defined]
        run_check=False,
        shape=t.shape,
        stride=t.stride(),
    )
_U64_MASK = 0xFFFFFFFFFFFFFFFF
_U32_MASK = 0xFFFFFFFF
def split_seed64_to_u32_pair(seed64: int) -> tuple[int, int]:
    """Split a 64-bit seed into `(seed_lo, seed_hi)` unsigned 32-bit key words."""
    s = int(seed64) & _U64_MASK
    return int(s & _U32_MASK), int((s >> 32) & _U32_MASK)
def to_signed_i64(seed64: int) -> int:
    """Reinterpret an unsigned 64-bit seed as signed `int64` for ATen / `torch.library`."""
    s = int(seed64) & _U64_MASK
    return s - (1 << 64) if s >= (1 << 63) else s
def fold_seed_to_i32(seed64: int) -> int:
    """Legacy 31-bit helper retained only for backwards API compatibility.
    WARNING: prefer full 64-bit `compute_ddp_sr_step_seed` / `derive_hsdp_sr_seed` to avoid
    birthday collisions after ~55,000 draws.
    """
    s = int(seed64) & _U64_MASK
    return int((s ^ (s >> 32)) & 0x7FFFFFFF)
def compute_ddp_sr_step_seed(
    step: int,
    param_idx: int,
    *,
    rank: int = 0,
    sharded_optimizer: bool = False,
) -> int:
    """Compute a deterministic full 64-bit stochastic-rounding seed for DDP or sharded optimizers.
    Preserves all 64 bits of entropy (`k1 = (seed >> 32)` populated) so the 50% birthday
    collision threshold is ~5.1e9 draws. When `sharded_optimizer=False`, `rank` is excluded
    so replicated optimizer states draw bit-identical Philox streams across all DDP ranks.
    """
    eff_rank = int(rank) if sharded_optimizer else 0
    payload = struct.pack("<qqq", int(step), int(param_idx), eff_rank)
    digest = hashlib.blake2b(payload, digest_size=8, person=b"zipsr-ddp-v2").digest()
    return int(struct.unpack("<Q", digest)[0])


def derive_hsdp_sr_seed(
    global_seed: int,
    step: int,
    canonical_fqn: str,
    shard_coord_tuple: Sequence[int] = (),
    *,
    use_global_block_offset: bool = False,
) -> int:
    """Derive a deterministic full 64-bit SR seed for HSDP / FSDP2 / TP / EP topologies.
    When `use_global_block_offset=True`, `shard_coord_tuple` is omitted so sharded ranks
    share parameter-level seeds and rely solely on `global_elem_offset // 128` block IDs
    for 0-bit single-GPU vs multi-GPU concatenation parity (`BG-W1-06`).
    """
    coords = () if use_global_block_offset else tuple(int(c) for c in shard_coord_tuple)
    fqn_bytes = str(canonical_fqn).encode("utf-8")
    h = hashlib.blake2b(digest_size=8, person=b"zipsr-hsdp-v1")
    h.update(struct.pack("<qqI", int(global_seed), int(step), len(fqn_bytes)))
    h.update(fqn_bytes)
    h.update(struct.pack("<I", len(coords)))
    if coords:
        h.update(struct.pack(f"<{len(coords)}q", *coords))
    return int(struct.unpack("<Q", h.digest())[0])
def extract_dtensor_shard_coord(param: Any) -> tuple[int, ...]:
    """Extract canonical mesh coordinate tuple from a `DTensor`-like parameter.
    - `Shard` (including FSDP2+TP `_StridedShard`) maps to `mesh.get_local_rank(dim)` via `is_shard()`.
    - `Replicate` maps to `0` so replicas share identical SR noise.
    - `Partial` raises `RuntimeError` because weights must be reduced before stepping.
    - Plain `torch.Tensor` parameters return `()`.
    """
    mesh = getattr(param, "device_mesh", None)
    placements = getattr(param, "placements", None)
    if mesh is None or placements is None:
        return ()
    coords: list[int] = []
    for dim_idx, placement in enumerate(placements):
        cls_name = type(placement).__name__
        is_partial = (
            bool(placement.is_partial())
            if hasattr(placement, "is_partial")
            else cls_name == "Partial"
        )
        if is_partial:
            raise RuntimeError(
                f"Cannot derive SR seed for parameter with Partial placement at mesh dim {dim_idx}"
            )
        is_shard = (
            bool(placement.is_shard())
            if hasattr(placement, "is_shard")
            else cls_name in ("Shard", "_StridedShard")
        )
        is_rep = (
            bool(placement.is_replicate())
            if hasattr(placement, "is_replicate")
            else cls_name == "Replicate"
        )
        if is_shard:
            if hasattr(mesh, "get_local_rank"):
                coords.append(int(mesh.get_local_rank(dim_idx)))
            elif hasattr(mesh, "get_coordinate"):
                coord = mesh.get_coordinate()
                coords.append(int(coord[dim_idx]) if coord is not None else 0)
            else:
                coords.append(0)
        elif is_rep:
            coords.append(0)
        else:
            coords.append(0)
    return tuple(coords)
__all__ = [
    "DELTA_MODE_SIGNED_ULP_MOD16",
    "_contiguous_stride",
    "_set_active_pin_provider",
    "as_cpu_mirror_dtensor",
    "bf16_to_mono_u16",
    "compute_ddp_sr_step_seed",
    "contiguous_stride",
    "cpu_mirror_mesh",
    "derive_hsdp_sr_seed",
    "extract_dtensor_shard_coord",
    "fold_seed_to_i32",
    "get_device_module",
    "get_xpu_triton_probe_error",
    "global_shape",
    "has_non_dim0_shard",
    "is_accelerator_available",
    "is_accelerator_tensor",
    "is_dtensor",
    "is_shard_placement",
    "is_triton_device",
    "is_xpu_available",
    "is_xpu_bf16_supported",
    "pin_memory_supported",
    "reset_xpu_triton_probe_cache",
    "safe_pin_memory",
    "split_seed64_to_u32_pair",
    "to_signed_i64",
    "unwrap_local",
    "validate_fsdp2_global_offset_layout",
    "write_p_with_dirty_bitmap",
    "wrap_host_tensor_for_dtensor",
    "wrap_like_dtensor",
]
