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
from .checkpoint_io import _reject_symlink, _validate_safe_path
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
def _parse_header_entry(key: str, info: Any, payload_size: int) -> tuple[str, torch.dtype, tuple[int, ...], int, int]:
    if not isinstance(info, Mapping):
        raise ValueError(f"Malformed header entry for {key!r}.")
    dt_pair = ST_TO_TORCH.get(str(info.get("dtype")))
    if dt_pair is None:
        raise ValueError(f"Unsupported SafeTensors dtype {info.get('dtype')!r} for {key!r}.")
    shape = tuple(int(d) for d in info["shape"])
    start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    expected = math.prod(shape) * dt_pair[1] if shape else dt_pair[1]
    if start < 0 or end < start or end > payload_size or (end - start) != expected:
        raise ValueError(f"Invalid data_offsets/shape for {key!r}: ({start}, {end}) vs {expected}.")
    return key, dt_pair[0], shape, start, end
def validate_safetensors_header(header: Mapping[str, Any], payload_size: int) -> list[tuple[str, torch.dtype, tuple[int, ...], int, int]]:
    """Validate SafeTensors JSON header entries and forbid overlapping `data_offsets`."""
    entries = [_parse_header_entry(str(k), header[k], payload_size) for k in sorted(header) if k != "__metadata__" and not str(k).startswith("__zipsr_")]
    spans = sorted((s, e, k) for k, _dt, _sh, s, e in entries if e > s)
    for prev, cur in zip(spans, spans[1:], strict=False):
        if prev[1] > cur[0]:
            raise ValueError(f"Overlapping data_offsets between {prev[2]!r} and {cur[2]!r}.")
    return entries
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
        header = json.loads(fh.read(hdr_len).decode())
        if not isinstance(header, Mapping):
            raise ValueError("SafeTensors header must be a JSON object.")
        out = _read_tensor_entries(fh, 8 + hdr_len, validate_safetensors_header(header, fsize - (8 + hdr_len)))
    return out, {str(k): str(v) for k, v in header.get("__metadata__", {}).items()}
def atomic_stream_write(out_path: Path, writer: Callable[[Any], Any], *, prefix: str = ".st_") -> Any:
    """Atomically write `out_path` via `mkstemp + flush + fsync + os.replace`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            result = writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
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
    header, plan, cursor = _build_stream_header(keys, tensors, metadata, dtype_overrides, tensor_align, pad_tensor_gaps)
    hdr_bytes, tail_pad = _pad_header_tail(header, cursor, tensor_align if pad_header_align else 1, page_align, tail_pad_key)
    file_h = hashlib.sha256()
    def _emit(fh: Any) -> tuple[str, int]:
        prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
        fh.write(prefix)
        file_h.update(prefix)
        total = len(prefix)
        for key, gap in plan:
            total += _write_zeros(fh, file_h, gap) + stream_tensor_to_file(fh, tensors[key], file_h)
        rem = tail_pad if tail_pad_key is not None else pad_len(total, page_align)
        return file_h.hexdigest(), total + _write_zeros(fh, file_h, rem)
    return atomic_stream_write(out_path, _emit, prefix=tmp_prefix)
__all__ = [
    "MAX_HEADER_BYTES", "STREAM_CHUNK_BYTES", "ST_TO_TORCH", "TORCH_TO_ST",
    "atomic_stream_write", "canonical_tensor_bytes", "compute_canonical_weights_sha256",
    "guard_safetensors_path", "hash_single_tensor_stream", "pad_len",
    "read_safetensors_stream", "resolve_st_dtype", "stream_tensor_to_file",
    "tensor_nbytes", "tensor_raw_bytes_view", "validate_safetensors_header", "write_safetensors_stream",
]
