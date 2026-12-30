# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-numpy streaming `a2o.engram_dual_v1` SafeTensors exporter/validator (`WBF-ENG-04/06`)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ...sync.checkpoint_io import _reject_symlink, _validate_safe_path
from .hash_slots import HASH_2GRAM_EXPR, HASH_3GRAM_EXPR, HASH_ALGORITHM_ID

WIRE_FORMAT_VERSION = "a2o.engram_dual_v1"
SLEEK_MIN_VERSION = "0.2.3"
SLEEK_TESTED_PUBLIC = "0.3.0"
_DATA_ALIGN = 256
_PAGE_ALIGN = 16_384
_STREAM_CHUNK = 8 * 1024 * 1024
_MAX_HEADER_BYTES = 64 * 1024 * 1024

_GATE_KEYS = ("ctx_k_w", "ctx_q_w", "gate_w", "norm_w", "proj_w")
REQUIRED_V1_TENSORS: tuple[str, ...] = (
    "engram.head_offsets",
    "engram.head_primes",
    "engram.head_seeds",
    "engram.nfkc_vocab_map",
    "engram.table",
    *(f"engram.in_gate.{k}" for k in _GATE_KEYS),
    *(f"engram.out_gate.{k}" for k in _GATE_KEYS),
)

_TORCH_TO_ST: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.uint8: "U8",
}
_ST_TO_TORCH: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "U64": (torch.int64, 8),  # WBF-ENG-04: bit-equivalent int64 for torch>=2.4 & mypy 2.5.0
    "U8": (torch.uint8, 1),
}


def _guard_path(path: Path, role: str, *, base_dir: Path | None = None) -> Path:
    raw_s = str(path)
    if "\x00" in raw_s:
        raise ValueError(f"Refusing NUL byte in {role} path.")
    _reject_symlink(path, role)
    return _validate_safe_path(path, role, base_dir=base_dir)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def _stream_tensor_to_file(fh: Any, t: torch.Tensor, file_hasher: Any) -> None:
    cpu_t = t.detach().contiguous().cpu()
    nbytes = _tensor_nbytes(cpu_t)
    if nbytes == 0:
        return  # WBF-ENG-04: short-circuit zero-byte tensors before ctypes.from_address!
    mv = memoryview((ctypes.c_ubyte * nbytes).from_address(int(cpu_t.data_ptr())))
    for off in range(0, nbytes, _STREAM_CHUNK):
        chunk = mv[off : min(nbytes, off + _STREAM_CHUNK)]
        fh.write(chunk)
        file_hasher.update(chunk)


def _compute_canonical_weights_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    """Compute `tri_silicon`-compatible `weights_sha256` via 8 MiB `memoryview` streaming."""
    digest = hashlib.sha256()
    for name in sorted(tensors.keys()):
        if name.startswith("__zipsr_") or name == "__metadata__":
            continue
        cpu_t = tensors[name].detach().contiguous().cpu()
        st_dt = "U64" if name == "engram.head_seeds" else _TORCH_TO_ST.get(cpu_t.dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported dtype {cpu_t.dtype} for tensor {name!r}.")
        nbytes = _tensor_nbytes(cpu_t)
        shape_s = ",".join(str(int(d)) for d in cpu_t.shape)
        digest.update(f"{name}|{st_dt}|{shape_s}|{nbytes}\n".encode())
        if nbytes == 0:
            continue
        mv = memoryview((ctypes.c_ubyte * nbytes).from_address(int(cpu_t.data_ptr())))
        for off in range(0, nbytes, _STREAM_CHUNK):
            digest.update(mv[off : min(nbytes, off + _STREAM_CHUNK)])
    return digest.hexdigest()


def _hash_single_tensor(t: torch.Tensor) -> str:
    cpu_t = t.detach().contiguous().cpu()
    nbytes = _tensor_nbytes(cpu_t)
    h = hashlib.sha256()
    if nbytes == 0:
        return h.hexdigest()
    mv = memoryview((ctypes.c_ubyte * nbytes).from_address(int(cpu_t.data_ptr())))
    for off in range(0, nbytes, _STREAM_CHUNK):
        h.update(mv[off : min(nbytes, off + _STREAM_CHUNK)])
    return h.hexdigest()


def _append_header_entry(
    header: dict[str, Any], plan: list[tuple[str, torch.Tensor, int]], key: str, t: torch.Tensor, cursor: int
) -> int:
    st_dt = "U64" if key == "engram.head_seeds" else _TORCH_TO_ST.get(t.dtype)
    if st_dt is None:
        raise ValueError(f"Unsupported dtype {t.dtype} for tensor {key!r}.")
    pad = (_DATA_ALIGN - (cursor % _DATA_ALIGN)) % _DATA_ALIGN
    cursor += pad
    nb = _tensor_nbytes(t)
    header[key] = {"dtype": st_dt, "shape": [int(d) for d in t.shape], "data_offsets": [cursor, cursor + nb]}
    plan.append((key, t, pad))
    return cursor + nb


def _build_v1_header(
    tensors: Mapping[str, torch.Tensor], meta: Mapping[str, str]
) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor, int]]]:
    missing = [k for k in REQUIRED_V1_TENSORS if k not in tensors]
    if missing:
        raise ValueError(f"Missing required {WIRE_FORMAT_VERSION} tensor(s): {missing}")
    if tensors["engram.table"].dtype != torch.bfloat16:
        raise ValueError(f"engram.table must be pure BF16, got {tensors['engram.table'].dtype}.")
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in meta.items()}}
    plan: list[tuple[str, torch.Tensor, int]] = []
    cursor = 0
    for key in sorted(k for k in tensors.keys() if not k.startswith("__")):
        cursor = _append_header_entry(header, plan, key, tensors[key], cursor)
    return header, plan


def _write_pad_bytes(fh: Any, file_h: Any, n_bytes: int) -> int:
    if n_bytes <= 0:
        return 0
    zp = b"\x00" * n_bytes
    fh.write(zp)
    file_h.update(zp)
    return n_bytes


def _write_v1_body(fh: Any, hdr_bytes: bytes, plan: list[tuple[str, torch.Tensor, int]], file_h: Any) -> int:
    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    fh.write(prefix)
    file_h.update(prefix)
    total = len(prefix)
    for _key, t, pad in plan:
        total += _write_pad_bytes(fh, file_h, pad)
        _stream_tensor_to_file(fh, t, file_h)
        total += _tensor_nbytes(t)
    total += _write_pad_bytes(fh, file_h, (_PAGE_ALIGN - (total % _PAGE_ALIGN)) % _PAGE_ALIGN)
    fh.flush()
    os.fsync(fh.fileno())
    return total


def _write_v1_atomic(
    safe_out: Path, header: dict[str, Any], plan: list[tuple[str, torch.Tensor, int]]
) -> tuple[str, int]:
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".engram_", suffix=".tmp", dir=str(safe_out.parent))
    file_h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as fh:
            total = _write_v1_body(fh, hdr_bytes, plan, file_h)
        os.replace(tmp_name, safe_out)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return file_h.hexdigest(), total


def export_engram_dual_v1(
    tensors: Mapping[str, torch.Tensor],
    out_path: Path,
    *,
    manifest_path: Path | None = None,
    base_dir: Path | None = None,
    r_theta_frozen_sha256: str,
    lazy_flush_idempotent_verified: bool,
    r_theta_frozen_verified: bool,
) -> dict[str, Any]:
    """Export `a2o.engram_dual_v1` zero-copy streaming SafeTensors + manifest (`WBF-ENG-04/06`)."""
    if not lazy_flush_idempotent_verified or not r_theta_frozen_verified:
        raise RuntimeError("Export requires lazy_flush_idempotent_verified and r_theta_frozen_verified.")
    safe_out = _guard_path(Path(out_path), "output", base_dir=base_dir)
    table_sha = _hash_single_tensor(tensors["engram.table"])
    weights_sha = _compute_canonical_weights_sha256(tensors)
    meta = {
        "format": WIRE_FORMAT_VERSION,
        "hash_algorithm": HASH_ALGORITHM_ID,
        "hash_2gram_expr": HASH_2GRAM_EXPR,
        "hash_3gram_expr": HASH_3GRAM_EXPR,
        "lazy_flush_idempotent_verified": "true",
        "r_theta_frozen_verified": "true",
        "r_theta_frozen_sha256": str(r_theta_frozen_sha256),
        "table_sha256": table_sha,
        "weights_sha256": weights_sha,
        "sleek_min_version": SLEEK_MIN_VERSION,
        "sleek_tested_public": SLEEK_TESTED_PUBLIC,
    }
    header, plan = _build_v1_header(tensors, meta)
    file_sha, total_bytes = _write_v1_atomic(safe_out, header, plan)
    manifest: dict[str, Any] = {
        **meta,
        "file_path": safe_out.name,
        "file_sha256": file_sha,
        "total_bytes": total_bytes,
        "tensor_count": len(plan),
    }
    if manifest_path is not None:
        safe_m = _guard_path(Path(manifest_path), "manifest", base_dir=base_dir)
        safe_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _parse_header_entry(key: str, info: Any, payload_size: int) -> tuple[str, torch.dtype, tuple[int, ...], int, int]:
    if not isinstance(info, Mapping):
        raise ValueError(f"Malformed header entry for {key!r}.")
    dt_pair = _ST_TO_TORCH.get(str(info.get("dtype")))
    if dt_pair is None:
        raise ValueError(f"Unsupported SafeTensors dtype {info.get('dtype')!r} for {key!r}.")
    shape = tuple(int(d) for d in info["shape"])
    start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
    expected = math.prod(shape) * dt_pair[1] if shape else dt_pair[1]
    if start < 0 or end < start or end > payload_size or (end - start) != expected:
        raise ValueError(f"Invalid data_offsets/shape for {key!r}: ({start}, {end}) vs {expected}.")
    return key, dt_pair[0], shape, start, end


def _validate_header_offsets(header: Mapping[str, Any], payload_size: int) -> list[tuple[str, torch.dtype, tuple[int, ...], int, int]]:
    entries = [
        _parse_header_entry(key, header[key], payload_size)
        for key in sorted(header.keys())
        if key != "__metadata__" and not key.startswith("__zipsr_")
    ]
    spans = sorted((s, e, k) for k, _dt, _sh, s, e in entries if e > s)
    for prev, cur in zip(spans, spans[1:], strict=False):
        if prev[1] > cur[0]:
            raise ValueError(f"Overlapping data_offsets between {prev[2]!r} and {cur[2]!r}.")
    return entries


def _load_entries_from_fh(fh: Any, data_base: int, entries: list[tuple[str, torch.dtype, tuple[int, ...], int, int]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, dt, shape, start, end in entries:
        fh.seek(data_base + start)
        buf = bytearray(fh.read(end - start))
        out[key] = torch.empty(shape, dtype=dt) if not buf else torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape).clone()  # fmt: skip
    return out


def read_engram_dual_v1(path: Path, *, base_dir: Path | None = None) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Validate and load `a2o.engram_dual_v1` SafeTensors (`U64 -> int64`, CVE-2026-65920 safe)."""
    safe_in = _guard_path(Path(path), "input", base_dir=base_dir)
    fsize = safe_in.stat().st_size
    if fsize < 8:
        raise ValueError(f"SafeTensors file too small: {fsize} B.")
    with open(safe_in, "rb") as fh:
        hdr_len = int(struct.unpack("<Q", fh.read(8))[0])
        if hdr_len <= 0 or hdr_len > _MAX_HEADER_BYTES or (8 + hdr_len) > fsize:
            raise ValueError(f"Invalid SafeTensors header length {hdr_len} for file size {fsize}.")
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        entries = _validate_header_offsets(header, fsize - (8 + hdr_len))
        out = _load_entries_from_fh(fh, 8 + hdr_len, entries)
    return out, {str(k): str(v) for k, v in header.get("__metadata__", {}).items()}


__all__ = [
    "REQUIRED_V1_TENSORS", "SLEEK_MIN_VERSION", "SLEEK_TESTED_PUBLIC",
    "WIRE_FORMAT_VERSION", "export_engram_dual_v1", "read_engram_dual_v1",
]
