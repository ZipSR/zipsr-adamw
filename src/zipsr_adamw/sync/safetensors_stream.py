# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-numpy streaming SafeTensors IO & CVE-2026-65920 header guards (Layer 2)."""
from __future__ import annotations
import ctypes
import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
import torch
from .checkpoint_io import _apply_umask_mode, _fsync_dir, _reject_symlink, _validate_safe_path
STREAM_CHUNK_BYTES = 8 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024
TORCH_TO_ST: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32",
    torch.int32: "I32", torch.int64: "I64", torch.uint8: "U8", torch.int8: "I8",
}
ST_TO_TORCH: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2), "F32": (torch.float32, 4),
    "I32": (torch.int32, 4), "I64": (torch.int64, 8),
    "U64": (torch.int64, 8),  # bit-equivalent int64 for torch>=2.4 & mypy 2.5.0
    "U8": (torch.uint8, 1), "I8": (torch.int8, 1),
}
def guard_safetensors_path(path: Path, role: str, *, base_dir: Path | None = None) -> Path:
    """Reject NUL bytes, symlinks, and parent-traversal escapes (CVE-2026-65920)."""
    if "\x00" in str(path):
        raise ValueError(f"Refusing NUL byte in {role} path.")
    _reject_symlink(path, role)
    return _validate_safe_path(path, role, base_dir=base_dir)
def pad_len(offset: int, align: int) -> int:
    return 0 if align <= 1 or offset % align == 0 else (align - (offset % align))
def tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())
def resolve_st_dtype(
    key: str, dtype: torch.dtype, dtype_overrides: Mapping[str, str] | None = None
) -> str:
    if dtype_overrides is not None and key in dtype_overrides:
        return str(dtype_overrides[key])
    st_dt = TORCH_TO_ST.get(dtype)
    if st_dt is None:
        raise ValueError(f"Unsupported SafeTensors dtype {dtype} for tensor {key!r}.")
    return st_dt
def tensor_raw_bytes_view(tensor: torch.Tensor) -> memoryview:
    """Return a zero-numpy read-only byte `memoryview` over contiguous CPU storage."""
    cpu_t = tensor.detach().contiguous().reshape(-1).cpu()
    nbytes = tensor_nbytes(cpu_t)
    if nbytes == 0:
        return memoryview(b"")
    arr = (ctypes.c_ubyte * nbytes).from_address(int(cpu_t.data_ptr()))
    arr._keepalive = cpu_t  # type: ignore[attr-defined]
    return memoryview(arr).cast("B").toreadonly()
def _feed_tensor_chunks(tensor: torch.Tensor, consumer: Callable[[memoryview], None]) -> int:
    cpu_t = tensor.detach().contiguous().cpu()
    nbytes = tensor_nbytes(cpu_t)
    if nbytes == 0:
        return 0
    mv = memoryview((ctypes.c_ubyte * nbytes).from_address(int(cpu_t.data_ptr())))
    for off in range(0, nbytes, STREAM_CHUNK_BYTES):
        consumer(mv[off : min(nbytes, off + STREAM_CHUNK_BYTES)])
    return nbytes
def stream_tensor_to_file(fh: Any, tensor: torch.Tensor, file_hasher: Any | None = None) -> int:
    """Stream contiguous CPU tensor bytes in 8 MiB `memoryview` chunks (zero-byte safe)."""
    def _write(chunk: memoryview) -> None:
        fh.write(chunk)
        if file_hasher is not None:
            file_hasher.update(chunk)
    return _feed_tensor_chunks(tensor, _write)
def hash_single_tensor_stream(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    _feed_tensor_chunks(tensor, digest.update)
    return digest.hexdigest()
def canonical_tensor_bytes(
    key: str, tensor: torch.Tensor, dtype_overrides: Mapping[str, str] | None = None
) -> tuple[str, tuple[int, ...], bytes]:
    cpu_t = tensor.detach().contiguous().cpu()
    st_dt = resolve_st_dtype(key, cpu_t.dtype, dtype_overrides)
    nb = tensor_nbytes(cpu_t)
    raw = b"" if nb == 0 else bytes(memoryview((ctypes.c_ubyte * nb).from_address(int(cpu_t.data_ptr()))))
    return st_dt, tuple(int(d) for d in cpu_t.shape), raw
def compute_canonical_weights_sha256(
    tensors: Mapping[str, torch.Tensor], *, dtype_overrides: Mapping[str, str] | None = None
) -> str:
    """Layout-invariant SHA-256 over `name|dtype|shape_csv|nbytes\\n` + raw bytes."""
    digest = hashlib.sha256()
    for name in sorted(tensors.keys()):
        if name.startswith("__zipsr_") or name == "__metadata__":
            continue
        t = tensors[name]
        st_dt = resolve_st_dtype(name, t.dtype, dtype_overrides)
        shape_csv = ",".join(str(int(d)) for d in t.shape)
        digest.update(f"{name}|{st_dt}|{shape_csv}|{tensor_nbytes(t)}\n".encode())
        _feed_tensor_chunks(t, digest.update)
    return digest.hexdigest()
def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0
def _reject_json_const(tok: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {tok!r} in SafeTensors header.")
def _parse_header_entry(key: str, info: Any, payload_size: int) -> tuple[str, torch.dtype, tuple[int, ...], int, int]:
    if not isinstance(info, Mapping):
        raise ValueError(f"Malformed header entry for {key!r}.")
    dt_raw = info.get("dtype")
    if not isinstance(dt_raw, str) or dt_raw not in ST_TO_TORCH:
        raise ValueError(f"Unsupported SafeTensors dtype {dt_raw!r} for {key!r}.")
    dt_pair = ST_TO_TORCH[dt_raw]
    raw_sh, raw_off = info.get("shape"), info.get("data_offsets")
    if not isinstance(raw_sh, list) or not all(_is_nonneg_int(d) for d in raw_sh):
        raise ValueError(f"Invalid shape for {key!r}: {raw_sh!r}.")
    if not isinstance(raw_off, list) or len(raw_off) != 2 or not all(_is_nonneg_int(o) for o in raw_off):
        raise ValueError(f"Invalid data_offsets for {key!r}: {raw_off!r}.")
    shape = tuple(int(d) for d in raw_sh)
    start, end = int(raw_off[0]), int(raw_off[1])
    expected = math.prod(shape) * dt_pair[1] if shape else dt_pair[1]
    if end < start or end > payload_size or (end - start) != expected:
        raise ValueError(f"Invalid data_offsets/shape for {key!r}: ({start}, {end}) vs {expected}.")
    return key, dt_pair[0], shape, start, end
def _validate_metadata_map(header: Mapping[str, Any]) -> None:
    if "__metadata__" not in header:
        return
    md = header["__metadata__"]
    if not isinstance(md, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in md.items()):
        raise ValueError("SafeTensors __metadata__ must be a dict[str, str].")
def validate_safetensors_header(header: Mapping[str, Any], payload_size: int) -> list[tuple[str, torch.dtype, tuple[int, ...], int, int]]:
    """Validate SafeTensors JSON header strictly: metadata, shapes, no gaps/overlaps."""
    if not isinstance(header, Mapping):
        raise ValueError("SafeTensors header must be a JSON object.")
    _validate_metadata_map(header)
    all_entries = [_parse_header_entry(str(k), header[k], payload_size) for k in sorted(header) if k != "__metadata__"]
    spans = sorted((s, e, k) for k, _dt, _sh, s, e in all_entries if e > s)
    if spans and spans[0][0] != 0:
        raise ValueError(f"Leading gap in data_offsets before {spans[0][2]!r}: starts at {spans[0][0]}.")
    for prev, cur in zip(spans, spans[1:], strict=False):
        if prev[1] > cur[0]:
            raise ValueError(f"Overlapping data_offsets between {prev[2]!r} and {cur[2]!r}.")
        if prev[1] < cur[0]:
            raise ValueError(f"Gap in data_offsets between {prev[2]!r} and {cur[2]!r}.")
    last_end = spans[-1][1] if spans else 0
    if last_end != payload_size:
        raise ValueError(f"Trailing gap in data_offsets: ends at {last_end} vs payload {payload_size}.")
    return [e for e in all_entries if not e[0].startswith("__zipsr_")]
def _read_tensor_entries(fh: Any, data_base: int, entries: Sequence[tuple[str, torch.dtype, tuple[int, ...], int, int]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, dt, shape, start, end in entries:
        if start < 0 or end < start:
            raise ValueError(f"Invalid data_offsets for {key!r}: ({start}, {end}).")
        if end == start:
            out[key] = torch.empty(shape, dtype=dt)
            continue
        fh.seek(data_base + start)
        buf = bytearray(fh.read(end - start))
        if len(buf) != (end - start):
            raise ValueError(f"Short read for tensor {key!r}: got {len(buf)} vs {end - start}.")
        out[key] = torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape).clone()
    return out
def read_safetensors_stream(path: Path, *, base_dir: Path | None = None) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Validate header and read tensors safely (zero-numpy, `U64 -> int64`, CVE-2026-65920)."""
    safe_in = guard_safetensors_path(Path(path), "input", base_dir=base_dir)
    fsize = safe_in.stat().st_size
    if fsize < 8:
        raise ValueError(f"SafeTensors file too small: {fsize} B.")
    with open(safe_in, "rb") as fh:
        hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
        if hdr_len <= 0 or hdr_len > MAX_HEADER_BYTES or (8 + hdr_len) > fsize:
            raise ValueError(f"Invalid SafeTensors header length {hdr_len} for file size {fsize}.")
        try:
            header = json.loads(fh.read(hdr_len).decode("utf-8"), parse_constant=_reject_json_const)
            entries = validate_safetensors_header(header, fsize - (8 + hdr_len))
        except ValueError:
            raise
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            raise ValueError(f"Malformed SafeTensors header: {exc}") from exc
        out = _read_tensor_entries(fh, 8 + hdr_len, entries)
    return out, {k: v for k, v in header.get("__metadata__", {}).items()}
def atomic_stream_write(out_path: Path, writer: Callable[[Any], Any], *, prefix: str = ".st_") -> Any:
    """Atomically write `out_path` via `mkstemp + flush + fchmod + fsync + os.replace + dir fsync`."""
    _reject_symlink(out_path, "output")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            result = writer(fh)
            fh.flush()
            _apply_umask_mode(fh.fileno())
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
        _fsync_dir(out_path.parent)
        return result
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
def _encode_aligned_header(header: Mapping[str, Any], align: int) -> bytes:
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    return raw + (b" " * pad_len(8 + len(raw), align))
def _write_zeros(fh: Any, file_h: Any, count: int) -> int:
    if count <= 0:
        return 0
    zp = b"\x00" * count
    fh.write(zp)
    file_h.update(zp)
    return count
def _pad_header_tail(
    header: dict[str, Any], cursor: int, h_align: int, p_align: int, tail_key: str | None
) -> tuple[bytes, int]:
    hdr_bytes = _encode_aligned_header(header, h_align)
    tail_pad = 0
    if tail_key is None or p_align <= 1:
        return hdr_bytes, tail_pad
    for _ in range(3):
        rem = pad_len(8 + len(hdr_bytes) + cursor, p_align)
        if rem == 0:
            break
        cursor -= tail_pad
        tail_pad += rem
        header[tail_key] = {"dtype": "U8", "shape": [tail_pad], "data_offsets": [cursor, cursor + tail_pad]}
        cursor += tail_pad
        hdr_bytes = _encode_aligned_header(header, h_align)
    return hdr_bytes, tail_pad
def _build_stream_header(
    keys: Sequence[str], tensors: Mapping[str, torch.Tensor], meta: Mapping[str, str] | None,
    overrides: Mapping[str, str] | None, t_align: int, pad_gaps: bool,
) -> tuple[dict[str, Any], list[tuple[str, int]], int]:
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in (meta or {}).items()}}
    plan: list[tuple[str, int]] = []
    cursor = 0
    for idx, key in enumerate(keys):
        gap = pad_len(cursor, t_align)
        if gap > 0 and pad_gaps:
            header[f"__zipsr_pad_{idx}"] = {"dtype": "U8", "shape": [gap], "data_offsets": [cursor, cursor + gap]}
        cursor += gap
        header[key] = {"dtype": resolve_st_dtype(key, tensors[key].dtype, overrides), "shape": [int(d) for d in tensors[key].shape], "data_offsets": [cursor, cursor + tensor_nbytes(tensors[key])]}
        plan.append((key, gap))
        cursor += tensor_nbytes(tensors[key])
    return header, plan, cursor
def write_safetensors_stream(
    out_path: Path, keys: Sequence[str], tensors: Mapping[str, torch.Tensor], *,
    metadata: Mapping[str, str] | None = None, dtype_overrides: Mapping[str, str] | None = None,
    tensor_align: int = 1, page_align: int = 1, pad_tensor_gaps: bool = False,
    pad_header_align: bool = False, tail_pad_key: str | None = None, tmp_prefix: str = ".st_",
) -> tuple[str, int]:
    """Stream tensors to SafeTensors atomically with optional mmap/page alignment."""
    eff_pad_gaps = bool(pad_tensor_gaps or tensor_align > 1)
    eff_tail_key = tail_pad_key if tail_pad_key is not None else ("__zipsr_tail_pad__" if page_align > 1 else None)
    header, plan, cursor = _build_stream_header(keys, tensors, metadata, dtype_overrides, tensor_align, eff_pad_gaps)
    hdr_bytes, tail_pad = _pad_header_tail(header, cursor, tensor_align if pad_header_align else 1, page_align, eff_tail_key)
    file_h = hashlib.sha256()
    def _emit(fh: Any) -> tuple[str, int]:
        prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
        fh.write(prefix)
        file_h.update(prefix)
        total = len(prefix)
        for key, gap in plan:
            total += _write_zeros(fh, file_h, gap) + stream_tensor_to_file(fh, tensors[key], file_h)
        rem = tail_pad if eff_tail_key is not None else pad_len(total, page_align)
        return file_h.hexdigest(), total + _write_zeros(fh, file_h, rem)
    return atomic_stream_write(out_path, _emit, prefix=tmp_prefix)
__all__ = [
    "MAX_HEADER_BYTES", "STREAM_CHUNK_BYTES", "ST_TO_TORCH", "TORCH_TO_ST",
    "atomic_stream_write", "canonical_tensor_bytes", "compute_canonical_weights_sha256",
    "guard_safetensors_path", "hash_single_tensor_stream", "pad_len",
    "read_safetensors_stream", "resolve_st_dtype", "stream_tensor_to_file",
    "tensor_nbytes", "tensor_raw_bytes_view", "validate_safetensors_header", "write_safetensors_stream",
]
_VALID_ZDR2_ENCODINGS: frozenset[str] = frozenset({"zero", "fp32_mod32", "fp32_diff", "zdr2_sparse", "zdr2_dense"})
def _validate_delta_entries(manifest: dict[str, dict[str, Any]], dt: dict[str, torch.Tensor]) -> None:
    req_map = {
        "fp32_mod32": (".__fp32_mod32",),
        "fp32_diff": (".__fp32_diff",),
        "zdr2_sparse": (".__zdr2_idx", ".__zdr2_ulp"),
        "zdr2_dense": (".__zdr2_dense",),
    }
    for name, entry in manifest.items():
        enc = entry.get("encoding")
        if enc not in _VALID_ZDR2_ENCODINGS:
            raise ValueError(f"Unsupported ZDR2 encoding {enc!r} for {name!r}.")
        for suf in req_map.get(str(enc), ()):
            if f"{name}{suf}" not in dt:
                raise ValueError(f"Missing delta tensor {name}{suf!r} for encoding {enc!r}.")
def _collect_target_state(model_or_state: Any, include_buffers: bool) -> dict[str, torch.Tensor]:
    if not isinstance(model_or_state, torch.nn.Module):
        return model_or_state
    if not include_buffers:
        return dict(model_or_state.named_parameters())
    out: dict[str, torch.Tensor] = dict(model_or_state.named_parameters(remove_duplicate=False))
    out.update(model_or_state.named_buffers(remove_duplicate=False))
    return out
def _apply_bf16_ulp_int64_inplace(
    p_loc: torch.Tensor,
    name: str,
    idx_raw: torch.Tensor,
    du_raw: torch.Tensor,
    sign: int,
) -> None:
    from ..core.primitives import bf16_to_mono_u16
    from .delta_math import mono_u16_to_bf16_u16
    if p_loc.dtype != torch.bfloat16 or not p_loc.is_contiguous():
        raise ValueError(f"BF16 contiguous target required for {name!r}, got {p_loc.dtype}.")
    if idx_raw.dtype not in (torch.int32, torch.int64) or idx_raw.ndim != 1 or du_raw.ndim != 1:
        raise ValueError(f"Malformed ZDR2 index or value tensor for {name!r}.")
    if idx_raw.numel() != du_raw.numel():
        raise ValueError(f"ZDR2 index/value length mismatch for {name!r}.")
    if idx_raw.numel() == 0:
        return
    idx64 = idx_raw.to(device=p_loc.device, dtype=torch.int64)
    min_i, max_i = int(idx64.min().item()), int(idx64.max().item())
    if p_loc.numel() <= 0 or min_i < 0 or max_i >= p_loc.numel():
        raise ValueError(f"ZDR2 index out of bounds for {name!r}: min={min_i}, max={max_i}, numel={p_loc.numel()}.")
    du_i32 = du_raw.to(device=p_loc.device).view(torch.uint16).to(torch.int32)
    if sign < 0:
        du_i32 = (-du_i32) & 0xFFFF
    uniq, inv = torch.unique(idx64, sorted=True, return_inverse=True)
    if int(uniq.numel()) != int(idx64.numel()):
        acc = torch.zeros(uniq.numel(), dtype=torch.int64, device=p_loc.device)
        acc.scatter_add_(0, inv, du_i32.to(torch.int64))
        idx64, du_i32 = uniq, (acc & 0xFFFF).to(torch.int32)
    flat_i16 = p_loc.view(-1).view(torch.int16)
    old_u16 = flat_i16.index_select(0, idx64).view(torch.uint16)
    new_u16 = mono_u16_to_bf16_u16((bf16_to_mono_u16(old_u16) + du_i32) & 0xFFFF)
    flat_i16.index_copy_(0, idx64, new_u16.view(torch.int16))
def _snapshot_targets(
    tgt: Mapping[str, torch.Tensor],
    manifests: Sequence[dict[str, dict[str, Any]]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    from ..core.primitives import unwrap_local
    seen: set[int] = set()
    snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
    for name in (n for man in manifests for n in man if n in tgt):
        loc = unwrap_local(tgt[name])
        if id(loc) not in seen:
            seen.add(id(loc))
            snaps.append((loc, loc.detach().clone()))
    return snaps
def _restore_snapshots(snaps: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
    for loc, saved in snaps:
        loc.copy_(saved)
def _slerp_rows_local_f32(w0_f32: torch.Tensor, wft_f32: torch.Tensor, alpha: float) -> torch.Tensor:
    r0 = w0_f32.reshape(1 if w0_f32.ndim <= 1 else int(w0_f32.shape[0]), -1)
    r1 = wft_f32.reshape(1 if wft_f32.ndim <= 1 else int(wft_f32.shape[0]), -1)
    n0, n1 = torch.linalg.norm(r0, dim=1, keepdim=True), torch.linalg.norm(r1, dim=1, keepdim=True)
    u0, u1 = r0 / torch.clamp(n0, min=1e-8), r1 / torch.clamp(n1, min=1e-8)
    cos_t = torch.clamp((u0 * u1).sum(dim=1, keepdim=True), -1.0, 1.0)
    theta = torch.acos(torch.clamp(cos_t, -1.0 + 1e-7, 1.0 - 1e-7))
    sin_t = torch.clamp(torch.sin(theta), min=1e-8)
    sl = ((torch.sin((1.0 - alpha) * theta) / sin_t) * u0 + (torch.sin(alpha * theta) / sin_t) * u1) * ((1.0 - alpha) * n0 + alpha * n1)
    return torch.where((cos_t.abs() > 0.9995) | (n0 <= 1e-8) | (n1 <= 1e-8), (1.0 - alpha) * r0 + alpha * r1, sl).reshape(w0_f32.shape)
def _apply_one_zdr2_tensor(
    target: torch.Tensor,
    name: str,
    entry: dict[str, Any],
    dt: dict[str, torch.Tensor],
    *,
    sign: int,
    alpha: float,
    wise_ft_mode: str,
) -> None:
    from ..core.primitives import unwrap_local
    enc = entry["encoding"]
    if enc == "zero":
        return
    p_loc = unwrap_local(target)
    if enc == "fp32_mod32":
        d_i64 = dt[f"{name}.__fp32_mod32"].to(device=p_loc.device, dtype=torch.int64)
        w_i64 = (p_loc.view(torch.int32).to(torch.int64) + int(sign) * d_i64) & 0xFFFFFFFF
        w_ft = w_i64.to(torch.int32).view(torch.float32)
        p_loc.copy_(w_ft if float(alpha) == 1.0 else (1.0 - float(alpha)) * p_loc + float(alpha) * w_ft)
        return
    if enc == "fp32_diff":
        diff = dt[f"{name}.__fp32_diff"].to(device=p_loc.device, dtype=torch.float32)
        p_loc.copy_((p_loc.to(torch.float32) + float(sign) * float(alpha) * diff).to(dtype=p_loc.dtype))
        return
    if p_loc.dtype != torch.bfloat16:
        raise ValueError(f"BF16 ZDR2 delta for {name!r} requires bfloat16 target, got {p_loc.dtype}.")
    idx = dt[f"{name}.__zdr2_idx"] if enc == "zdr2_sparse" else torch.arange(p_loc.numel(), device=p_loc.device, dtype=torch.int64)
    du_raw = dt[f"{name}.__zdr2_ulp"] if enc == "zdr2_sparse" else dt[f"{name}.__zdr2_dense"].reshape(-1)
    if float(alpha) == 1.0:
        _apply_bf16_ulp_int64_inplace(p_loc, name, idx, du_raw, sign)
        return
    w_ft = p_loc.detach().clone()
    _apply_bf16_ulp_int64_inplace(w_ft, name, idx, du_raw, sign)
    if wise_ft_mode == "slerp":
        p_loc.copy_(_slerp_rows_local_f32(p_loc.to(torch.float32), w_ft.to(torch.float32), float(alpha)).to(dtype=torch.bfloat16))
    else:
        p_loc.copy_(((1.0 - float(alpha)) * p_loc.to(torch.float32) + float(alpha) * w_ft.to(torch.float32)).to(dtype=torch.bfloat16))
def _apply_manifest_loop(
    tgt: Mapping[str, torch.Tensor],
    manifest: dict[str, dict[str, Any]],
    dt: dict[str, torch.Tensor],
    *,
    sign: int,
    alpha: float,
    wise_ft_mode: str,
) -> int:
    from ..core.primitives import unwrap_local
    seen: set[int] = set()
    cnt = 0
    for name, entry in manifest.items():
        if name not in tgt:
            continue
        loc = unwrap_local(tgt[name])
        if id(loc) in seen:
            continue
        seen.add(id(loc))
        _apply_one_zdr2_tensor(tgt[name], name, entry, dt, sign=sign, alpha=alpha, wise_ft_mode=wise_ft_mode)
        cnt += 1
    return cnt
