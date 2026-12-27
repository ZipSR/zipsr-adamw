# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure `.safetensors` zero-pickle `zipsr_delta_v1` APIs (`export/apply/swap_zipsr_delta`) + lossless `.zdelta`."""
from __future__ import annotations
import ctypes
import hashlib
import io
import json
import math
import os
import struct
import tempfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
import torch
import torch.nn as nn
from ..core.primitives import DELTA_MODE_SIGNED_ULP_MOD16, bf16_to_mono_u16, unwrap_local
from .checkpoint_io import (
    _append_tensor_raw,
    _atomic_torch_save,
    _atomic_write_bytes,
    _finalize_aligned_safetensors,
    _hash_one_tensor_fp,
    _reject_symlink,
    _save_safetensors_file,
    _write_aligned_safetensors,
    load_state_dict_source,
)
from .delta_math import SparseTensorDelta, _fnv1a64_hex, apply_signed_ulp_delta_inplace, invert_sparse_delta
ZDELTA_MAGIC: bytes = b"ZSRDELTA\x01\x00"
ZIPSR_DELTA_FORMAT: str = "zipsr_delta_v1"
_MMAP_ALIGN_BYTES: int = 16384
_MAX_HDR_BYTES: int = 64 * 1024 * 1024
_MAX_RAW_BYTES: int = 16 * 1024**3
_I32_MAX: int = (1 << 31) - 1
_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32",
    torch.int8: "int8", torch.uint8: "uint8", torch.int16: "int16",
    torch.int32: "int32", torch.int64: "int64", torch.bool: "bool",
}
_STR_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}
_PLANE_SPECS: dict[int, tuple[torch.dtype, torch.dtype, int, int, int, int]] = {
    16: (torch.int16, torch.int32, 0x8000, 0xFFFF, 15, 2),
    32: (torch.int32, torch.int64, 0x80000000, 0xFFFFFFFF, 31, 4),
}
def _load_safetensors() -> tuple[Any, Any]:
    try:
        from safetensors import safe_open
        from safetensors import torch as st_torch
    except ImportError as exc:
        raise ImportError("zipsr_delta_v1 requires optional dependency safetensors>=0.4.") from exc
    return st_torch, safe_open
def _try_zstd() -> tuple[str, Any | None]:
    try:
        import zstandard
        return "zstandard", zstandard
    except ImportError:
        pass
    try:
        from compression import zstd as stdlib_zstd
        return "compression.zstd", stdlib_zstd
    except ImportError:
        return "none", None
def _compress(data: bytes, compression: str = "auto") -> tuple[bytes, str]:
    pref = str(compression).strip().lower()
    if pref == "raw":
        return data, "raw"
    if pref in ("auto", "zstd"):
        kind, mod = _try_zstd()
        if mod is not None:
            out = mod.ZstdCompressor(level=3).compress(data) if kind == "zstandard" else mod.compress(data, level=3)
            return bytes(out), "zstd"
        if pref == "zstd":
            raise ImportError("compression='zstd' requested but no zstd backend available.")
    if pref in ("auto", "zlib"):
        return zlib.compress(data, level=6), "zlib"
    raise ValueError(f"Unsupported compression={compression!r}; expected auto/zstd/zlib/raw.")
def _decompress(payload: bytes, codec: str, expected_bytes: int) -> bytes:
    if expected_bytes < 0 or expected_bytes > _MAX_RAW_BYTES:
        raise ValueError(f".zdelta expected_bytes={expected_bytes} outside safe range.")
    if codec == "raw":
        if len(payload) != expected_bytes:
            raise ValueError(f".zdelta raw size mismatch: {len(payload)} vs {expected_bytes}.")
        return payload
    if codec == "zlib":
        dec = zlib.decompressobj()
        out = dec.decompress(payload, expected_bytes + 1)
        if len(out) != expected_bytes or not dec.eof or dec.unused_data or dec.unconsumed_tail:
            raise ValueError("Invalid, truncated, or oversized .zdelta zlib stream.")
        return out
    if codec == "zstd":
        kind, mod = _try_zstd()
        if mod is None:
            raise ImportError("Archive uses 'zstd' but no zstd backend is available.")
        if kind == "zstandard":
            with mod.ZstdDecompressor().stream_reader(io.BytesIO(payload)) as reader:
                out = bytes(reader.read(expected_bytes + 1))
            if len(out) != expected_bytes:
                raise ValueError(f".zdelta zstd size mismatch: {len(out)} vs {expected_bytes}.")
            return out
        zd = mod.ZstdDecompressor()
        out = bytes(zd.decompress(payload, max_length=expected_bytes + 1))
        if len(out) != expected_bytes or not bool(getattr(zd, "eof", True)) or bool(getattr(zd, "unused_data", b"")):
            raise ValueError("Invalid, truncated, or oversized .zdelta zstd stream.")
        return out
    raise ValueError(f"Unsupported .zdelta codec={codec!r}")
def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    cpu = t.detach().cpu().contiguous()
    if cpu.numel() == 0:
        return b""
    u8 = cpu.view(-1).view(torch.uint8)
    return bytes((ctypes.c_ubyte * int(u8.numel())).from_address(int(u8.data_ptr())))
def _bytes_to_tensor(raw: bytes, dtype: torch.dtype, shape: Sequence[int]) -> torch.Tensor:
    sh = tuple(int(d) for d in shape)
    n_el = math.prod(sh) if sh else 1
    if n_el == 0:
        return torch.empty(sh, dtype=dtype, device="cpu")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().view(dtype).reshape(sh).contiguous()
def _to_ordered_bits(t: torch.Tensor, spec: tuple[torch.dtype, torch.dtype, int, int, int, int]) -> torch.Tensor:
    b = t.detach().cpu().contiguous().view(spec[0]).to(spec[1]) & spec[3]
    return torch.where((b & spec[2]) != 0, (~b) & spec[3], b | spec[2])
def _encode_ordered_plane(w0: torch.Tensor, w_ft: torch.Tensor, *, bits: int) -> bytes:
    spec = _PLANE_SPECS[bits]
    diff = (_to_ordered_bits(w_ft, spec) - _to_ordered_bits(w0, spec)) & spec[3]
    signed = torch.where(diff >= spec[2], diff - (spec[3] + 1), diff)
    zz = ((signed << 1) ^ (signed >> spec[4])) & spec[3]
    parts = [((zz >> (8 * (spec[5] - 1 - i))) & 0xFF).to(torch.uint8).reshape(-1) for i in range(spec[5])]
    return _tensor_to_bytes(torch.cat(parts, dim=0).contiguous())
def _decode_ordered_plane(w0: torch.Tensor, raw: bytes, dtype: torch.dtype, shape: Sequence[int], *, bits: int) -> torch.Tensor:
    spec, n = _PLANE_SPECS[bits], int(w0.numel())
    planes = _bytes_to_tensor(raw, torch.uint8, (spec[5] * n,))
    zz = torch.zeros(n, dtype=spec[1])
    for i in range(spec[5]):
        zz = zz | (planes[i * n : (i + 1) * n].to(spec[1]) << (8 * (spec[5] - 1 - i)))
    o1 = (_to_ordered_bits(w0.reshape(-1), spec) + (((zz >> 1) ^ -(zz & 1)) & spec[3])) & spec[3]
    b1 = torch.where((o1 & spec[2]) != 0, o1 & (spec[2] - 1), (~o1) & spec[3])
    return b1.to(spec[0]).view(dtype).reshape(tuple(int(d) for d in shape)).contiguous()
def _encode_one_delta_entry(key: str, w0_raw: torch.Tensor, wft_raw: torch.Tensor, offset: int) -> tuple[bytes, dict[str, Any], int]:
    w0, w_ft = w0_raw.detach().cpu().contiguous(), wft_raw.detach().cpu().contiguous()
    if w0.shape != w_ft.shape or w0.dtype != w_ft.dtype:
        raise ValueError(f"Shape/dtype mismatch for key {key!r}")
    dt_str = _DTYPE_TO_STR.get(w_ft.dtype)
    if dt_str is None:
        raise ValueError(f"Unsupported dtype {w_ft.dtype} for ulp-diff key {key!r}")
    ft_raw = _tensor_to_bytes(w_ft)
    if w_ft.numel() == 0:
        pb, enc = b"", "raw_xor"
    elif w_ft.dtype in (torch.bfloat16, torch.float16):
        pb, enc = _encode_ordered_plane(w0, w_ft, bits=16), "ordered_u16_plane"
    elif w_ft.dtype == torch.float32:
        pb, enc = _encode_ordered_plane(w0, w_ft, bits=32), "ordered_u32_plane"
    else:
        pb, enc = _tensor_to_bytes(w0.view(-1).view(torch.uint8) ^ w_ft.view(-1).view(torch.uint8)), "raw_xor"
    return pb, {"key": key, "dtype": dt_str, "shape": [int(d) for d in w_ft.shape], "encoding": enc, "offset": offset, "length": len(pb), "sha256": hashlib.sha256(ft_raw).hexdigest()}, len(ft_raw)
def pack_ulp_diff_bytes(base_sd: Mapping[str, torch.Tensor], ft_sd: Mapping[str, torch.Tensor], *, compression: str = "auto") -> tuple[bytes, dict[str, Any]]:
    """Serialize lossless 0-ULP diff container (`.zdelta`) covering all matched tensor keys."""
    common_keys = sorted(k for k in ft_sd if k in base_sd)
    if not common_keys:
        raise ValueError("pack_ulp_diff_bytes found 0 matching keys between base and ft state.")
    entries, chunks, offset, raw_total = [], [], 0, 0
    for key in common_keys:
        pb, meta, nb = _encode_one_delta_entry(key, base_sd[key], ft_sd[key], offset)
        chunks.append(pb); entries.append(meta); offset += len(pb); raw_total += nb
    compressed, codec = _compress(b"".join(chunks), compression=compression)
    header = {"format": "ulp-diff", "version": 1, "codec": codec, "raw_total_bytes": raw_total, "uncompressed_plane_bytes": offset, "compressed_bytes": len(compressed), "entries": entries}
    h_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    blob = ZDELTA_MAGIC + struct.pack("<Q", len(h_bytes)) + h_bytes + compressed
    return blob, {"format": "ulp-diff", "codec": codec, "n_tensors": len(entries), "base_bytes": raw_total, "delta_bytes": len(blob), "compression_ratio": (len(blob) / raw_total) if raw_total > 0 else 1.0}
def _parse_zdelta_header(blob: bytes) -> tuple[dict[str, Any], bytes]:
    if not blob.startswith(ZDELTA_MAGIC) or len(blob) < len(ZDELTA_MAGIC) + 8:
        raise ValueError("Invalid or truncated .zdelta magic header.")
    pos = len(ZDELTA_MAGIC)
    (hdr_len,) = struct.unpack("<Q", blob[pos : pos + 8])
    pos += 8
    if hdr_len > _MAX_HDR_BYTES or len(blob) < pos + hdr_len:
        raise ValueError("Truncated or oversized .zdelta JSON header.")
    header = json.loads(blob[pos : pos + hdr_len].decode("utf-8"))
    if not isinstance(header, dict) or header.get("format") != "ulp-diff" or header.get("version") != 1:
        raise ValueError("Invalid .zdelta format/version header.")
    comp = blob[pos + hdr_len :]
    if not isinstance(header.get("entries"), list) or isinstance(header.get("compressed_bytes"), bool) or header.get("compressed_bytes") != len(comp):
        raise ValueError(".zdelta compressed_bytes or entries mismatch.")
    return header, comp
def _validate_zdelta_entries(entries: list[dict[str, Any]], base_sd: Mapping[str, torch.Tensor]) -> tuple[list[tuple[str, torch.dtype, tuple[int, ...], str, int, int, str, torch.Tensor]], int]:
    validated: list[tuple[str, torch.dtype, tuple[int, ...], str, int, int, str, torch.Tensor]] = []
    seen: set[str] = set()
    cursor = 0
    for entry in entries:
        key = str(entry["key"])
        if key in seen or key not in base_sd:
            raise ValueError(f"Duplicate or missing base key {key!r} in .zdelta.")
        seen.add(key)
        dt, sh = _STR_TO_DTYPE.get(str(entry["dtype"])), tuple(int(d) for d in entry["shape"])
        if dt is None or any(d < 0 for d in sh):
            raise ValueError(f"Unsupported dtype or negative shape dim for .zdelta key {key!r}.")
        off, ln = int(entry["offset"]), int(entry["length"])
        w0 = base_sd[key].detach().cpu().contiguous()
        if off != cursor or ln < 0 or w0.shape != sh or w0.dtype != dt:
            raise ValueError(f"Bounds or base mismatch for .zdelta key {key!r}.")
        validated.append((key, dt, sh, str(entry["encoding"]), off, ln, str(entry["sha256"]), w0))
        cursor += ln
    return validated, cursor
def _decode_one_zdelta_entry(item: tuple[str, torch.dtype, tuple[int, ...], str, int, int, str, torch.Tensor], raw_planes: bytes, verify: bool) -> torch.Tensor:
    key, dt, sh, enc, off, ln, sha, w0 = item
    seg = raw_planes[off : off + ln]
    if w0.numel() == 0:
        recon = torch.empty(sh, dtype=dt, device="cpu")
    elif enc in ("ordered_u16_plane", "ordered_u32_plane"):
        recon = _decode_ordered_plane(w0, seg, dt, sh, bits=16 if enc == "ordered_u16_plane" else 32)
    elif enc == "raw_xor":
        xb = torch.frombuffer(bytearray(seg), dtype=torch.uint8).clone()
        recon = (w0.view(-1).view(torch.uint8) ^ xb).view(dt).reshape(sh).contiguous()
    else:
        raise ValueError(f"Unsupported .zdelta encoding={enc!r}")
    if verify and hashlib.sha256(_tensor_to_bytes(recon)).hexdigest() != sha:
        raise ValueError(f".zdelta SHA-256 verification failed for key {key!r}.")
    return recon
def unpack_ulp_diff_bytes(base_sd: Mapping[str, torch.Tensor], blob: bytes, *, verify: bool = True) -> dict[str, torch.Tensor]:
    """Reconstruct exact 0-ULP tensors from `.zdelta` container bytes (bomb-guarded)."""
    header, comp_payload = _parse_zdelta_header(blob)
    validated, cursor = _validate_zdelta_entries(header["entries"], base_sd)
    if isinstance(header.get("uncompressed_plane_bytes"), bool) or header.get("uncompressed_plane_bytes") != cursor:
        raise ValueError(".zdelta uncompressed_plane_bytes mismatch.")
    raw_planes = _decompress(comp_payload, str(header.get("codec")), cursor)
    return {it[0]: _decode_one_zdelta_entry(it, raw_planes, verify) for it in validated}
def _fnv64_state_fingerprint(sd: Mapping[str, torch.Tensor]) -> str:
    return _fnv1a64_hex([_hash_one_tensor_fp(key, unwrap_local(sd[key])) for key in sorted(sd.keys())])
def _extract_state_dict(src: nn.Module | Mapping[str, torch.Tensor] | str | Path) -> dict[str, torch.Tensor]:
    if isinstance(src, nn.Module):
        return {k: unwrap_local(v).detach().cpu().contiguous() for k, v in src.named_parameters()}
    if isinstance(src, Mapping):
        return {str(k): unwrap_local(v).detach().cpu().contiguous() for k, v in src.items()}
    return {str(k): unwrap_local(v).detach().cpu().contiguous() for k, v in load_state_dict_source(src, allow_unsafe_pickle=False).items()}
def _apply_block_topk_ulp(du_i16: torch.Tensor, block_size: int, topk_frac: float) -> torch.Tensor:
    n, bs = int(du_i16.numel()), max(1, int(block_size))
    if n == 0 or topk_frac >= 1.0:
        return du_i16
    n_blk = (n + bs - 1) // bs
    vals = torch.nn.functional.pad(du_i16.to(torch.int32), (0, n_blk * bs - n)).view(n_blk, bs)
    top_idx = torch.topk(vals.abs().to(torch.float32).square().sum(dim=1), k=max(1, int(math.ceil(n_blk * max(0.0, min(1.0, float(topk_frac)))))), largest=True).indices
    mask = torch.zeros(n_blk, dtype=torch.bool).scatter_(0, top_idx, True)
    return torch.where(mask.unsqueeze(1), vals, torch.zeros_like(vals)).reshape(-1)[:n].to(torch.int16)
def _encode_bf16_zdr2_entry(name: str, w0: torch.Tensor, w1: torch.Tensor, cfg: tuple[str, int, int, float | None, float], tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    mode, min_ulp, block_size, topk_frac, sp_thr = cfg
    n_el = int(w0.numel())
    du_i16 = (((bf16_to_mono_u16(w1.view(-1).view(torch.uint16)) - bf16_to_mono_u16(w0.view(-1).view(torch.uint16))) & 0xFFFF).to(torch.uint16)).view(torch.int16)
    if min_ulp > 1:
        du_i16 = torch.where(du_i16.to(torch.int32).abs() >= min_ulp, du_i16, torch.zeros_like(du_i16))
    if mode == "zdr2_sparse_block" and topk_frac is not None:
        du_i16 = _apply_block_topk_ulp(du_i16, block_size, topk_frac)
    nz = torch.nonzero(du_i16 != 0, as_tuple=False).flatten()
    max_ulp = int(du_i16.to(torch.int32).abs().max().item()) if n_el > 0 else 0
    if nz.numel() == 0:
        return {"encoding": "zero", "orig_dtype": "bf16", "shape": [int(d) for d in w0.shape], "nnz": 0, "max_abs_ulp": 0}
    if (float(nz.numel()) / float(max(1, n_el))) <= sp_thr:
        tensors[f"{name}.__zdr2_idx"] = nz.to(dtype=(torch.int64 if n_el > _I32_MAX else torch.int32)).contiguous()
        tensors[f"{name}.__zdr2_ulp"] = du_i16.index_select(0, nz).contiguous()
        return {"encoding": "zdr2_sparse", "orig_dtype": "bf16", "shape": [int(d) for d in w0.shape], "nnz": int(nz.numel()), "max_abs_ulp": max_ulp}
    tensors[f"{name}.__zdr2_dense"] = du_i16.reshape(w0.shape).contiguous()
    return {"encoding": "zdr2_dense", "orig_dtype": "bf16", "shape": [int(d) for d in w0.shape], "nnz": int(nz.numel()), "max_abs_ulp": max_ulp}
def _encode_one_zdr2_param(
    name: str,
    w0: torch.Tensor,
    w1: torch.Tensor,
    cfg: tuple[str, int, int, float | None, float],
    include_non_bf16: bool,
    tensors: dict[str, torch.Tensor],
) -> dict[str, Any] | None:
    if w0.shape != w1.shape or w0.dtype != w1.dtype:
        raise ValueError(f"Shape/dtype mismatch for {name!r}: {w0.shape}/{w0.dtype} vs {w1.shape}/{w1.dtype}")
    if w0.dtype == torch.bfloat16:
        return _encode_bf16_zdr2_entry(name, w0, w1, cfg, tensors)
    if not (include_non_bf16 and w0.is_floating_point()):
        return None
    if w0.dtype == torch.float32 and cfg[0] == "zdr2_exact":
        d_i32 = ((w1.view(torch.int32).to(torch.int64) - w0.view(torch.int32).to(torch.int64)) & 0xFFFFFFFF).to(torch.int32).contiguous()
        nnz = int(torch.count_nonzero(d_i32).item())
        if nnz == 0:
            return None
        tensors[f"{name}.__fp32_mod32"] = d_i32
        return {"encoding": "fp32_mod32", "orig_dtype": "fp32", "shape": [int(d) for d in w0.shape], "nnz": nnz, "max_abs_ulp": 0}
    diff = (w1.to(torch.float32) - w0.to(torch.float32)).contiguous()
    nnz = int(torch.count_nonzero(diff).item())
    if nnz == 0:
        return None
    tensors[f"{name}.__fp32_diff"] = diff
    return {
        "encoding": "fp32_diff",
        "orig_dtype": _DTYPE_TO_STR.get(w0.dtype, str(w0.dtype)),
        "shape": [int(d) for d in w0.shape],
        "nnz": nnz,
        "max_abs_ulp": 0,
    }
# Streaming pure-stdlib safetensors helpers keep large-model exports O(1 tensor) in host RAM.
_StreamAcc = tuple[list[str], list[str], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]
def _build_zdr2_meta_and_save(
    base_sd: Mapping[str, torch.Tensor], ft_sd: Mapping[str, torch.Tensor], tensors: dict[str, torch.Tensor],
    manifest: dict[str, dict[str, Any]], mode: str, min_ulp: int, metadata: Mapping[str, str] | None, out_p: Path,
) -> dict[str, Any]:
    meta = _make_zdr2_meta(manifest, mode, min_ulp, _fnv64_state_fingerprint(base_sd), _fnv64_state_fingerprint(ft_sd), metadata)
    if not tensors:
        tensors["__zipsr_empty__"] = torch.zeros(1, dtype=torch.int8)
    return _zdr2_export_report(mode, out_p, _write_aligned_safetensors(tensors, meta, out_p), len(manifest), meta)
def _zdr2_export_report(
    mode: str,
    out_p: Path,
    nbytes: int,
    n_tensors: int,
    meta: dict[str, str],
) -> dict[str, Any]:
    """Assemble the canonical export summary mapping."""
    return {
        "format": ZIPSR_DELTA_FORMAT,
        "mode": mode,
        "out_path": str(out_p),
        "bytes": nbytes,
        "n_tensors": n_tensors,
        "base_fingerprint_fnv64": meta["base_fingerprint_fnv64"],
        "ft_fingerprint_fnv64": meta["ft_fingerprint_fnv64"],
    }
def _stream_export_safetensors(
    base_p: Path,
    ft_p: Path,
    out_p: Path,
    cfg: tuple[str, int, int, float | None, float],
    inc_non_bf16: bool,
    metadata: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Stream-encode a `.safetensors` pair one tensor at a time directly to disk."""
    _reject_symlink(base_p, "base")
    _reject_symlink(ft_p, "ft")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, p_tmp = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".pay", dir=str(out_p.parent))
    try:
        res = _stream_encode_all(_load_safetensors()[1], base_p, ft_p, fd, cfg, inc_non_bf16)
        meta = _make_zdr2_meta(res[3], cfg[0], cfg[1], _fnv1a64_hex(res[0]), _fnv1a64_hex(res[1]), metadata)
        return _zdr2_export_report(cfg[0], out_p, _finalize_aligned_safetensors(res[2], meta, Path(p_tmp), out_p), len(res[3]), meta)
    finally:
        if os.path.exists(p_tmp):
            os.unlink(p_tmp)
def _make_zdr2_meta(
    manifest: dict[str, dict[str, Any]],
    mode: str,
    min_ulp: int,
    base_fp: str,
    ft_fp: str,
    metadata: Mapping[str, str] | None,
) -> dict[str, str]:
    """Build the `zipsr_delta_v1` safetensors metadata header dictionary."""
    meta = {
        "format": ZIPSR_DELTA_FORMAT,
        "zipsr_version": "0.2.9p1",
        "mode": mode,
        "reversible": "true" if (mode == "zdr2_exact" and min_ulp <= 1) else "false",
        "base_fingerprint_fnv64": base_fp,
        "ft_fingerprint_fnv64": ft_fp,
        "tensor_manifest_json": json.dumps(manifest, sort_keys=True),
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    return meta
def _stream_encode_all(
    safe_open: Any,
    base_p: Path,
    ft_p: Path,
    fd: int,
    cfg: tuple[str, int, int, float | None, float],
    inc_nb: bool,
) -> _StreamAcc:
    """Iterate sorted keys across base and fine-tuned safetensors files."""
    acc: _StreamAcc = ([], [], {}, {})
    off = 0
    with (
        safe_open(str(base_p), framework="pt", device="cpu") as fb,
        safe_open(str(ft_p), framework="pt", device="cpu") as ff,
        os.fdopen(fd, "wb") as pf,
    ):
        bk, fk = set(fb.keys()), set(ff.keys())
        if not (bk & fk):
            raise ValueError("export_zipsr_delta found 0 overlapping tensor keys.")
        for k in sorted(bk | fk):
            off = _stream_one_key(fb, ff, pf, k, (k in bk, k in fk), cfg, inc_nb, acc, off)
        if not acc[2]:
            _append_tensor_raw(pf, "__zipsr_empty__", torch.zeros(1, dtype=torch.int8), acc[2], off)
    return acc
def _stream_one_key(
    fb: Any,
    ff: Any,
    pf: io.BufferedWriter,
    k: str,
    present: tuple[bool, bool],
    cfg: tuple[str, int, int, float | None, float],
    inc_nb: bool,
    acc: _StreamAcc,
    off: int,
) -> int:
    """Hash and encode a single tensor key directly into the temp payload stream."""
    w0 = fb.get_tensor(k) if present[0] else None
    w1 = ff.get_tensor(k) if present[1] else None
    if w0 is not None:
        acc[0].append(_hash_one_tensor_fp(k, w0))
    if w1 is not None:
        acc[1].append(_hash_one_tensor_fp(k, w1))
    if w0 is not None and w1 is not None:
        tmp: dict[str, torch.Tensor] = {}
        entry = _encode_one_zdr2_param(k, w0, w1, cfg, inc_nb, tmp)
        if entry is not None:
            acc[3][k] = entry
        for tk in sorted(tmp):
            off = _append_tensor_raw(pf, tk, tmp[tk], acc[2], off)
    return off
def export_zipsr_delta(
    base_source: nn.Module | Mapping[str, torch.Tensor] | str | Path,
    ft_source: nn.Module | Mapping[str, torch.Tensor] | str | Path,
    out_path: str | Path,
    *,
    mode: Literal["zdr2_exact", "zdr2_sparse_block"] = "zdr2_exact",
    min_ulp: int = 1,
    block_size: int = 128,
    topk_block_frac: float | None = None,
    sparse_density_threshold: float = 0.35,
    include_non_bf16: bool = True,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Export a pure `.safetensors` zero-pickle full-rank `zipsr_delta_v1` artifact."""
    out_p = Path(out_path)
    if mode not in ("zdr2_exact", "zdr2_sparse_block") or out_p.suffix != ".safetensors":
        raise ValueError(f"Invalid mode={mode!r} or non-.safetensors out_path={out_p!r}.")
    _reject_symlink(out_p, "output")
    cfg = (mode, int(min_ulp), int(block_size), topk_block_frac, float(sparse_density_threshold))
    if isinstance(base_source, (str, Path)) and isinstance(ft_source, (str, Path)) and Path(base_source).suffix == ".safetensors" and Path(ft_source).suffix == ".safetensors":
        return _stream_export_safetensors(Path(base_source), Path(ft_source), out_p, cfg, include_non_bf16, metadata)
    base_sd, ft_sd = _extract_state_dict(base_source), _extract_state_dict(ft_source)
    common = sorted(k for k in ft_sd if k in base_sd)
    if not common:
        raise ValueError("export_zipsr_delta found 0 overlapping tensor keys.")
    tensors: dict[str, torch.Tensor] = {}
    manifest: dict[str, dict[str, Any]] = {}
    for name in common:
        entry = _encode_one_zdr2_param(name, base_sd[name], ft_sd[name], cfg, include_non_bf16, tensors)
        if entry is not None:
            manifest[name] = entry
    return _build_zdr2_meta_and_save(base_sd, ft_sd, tensors, manifest, mode, int(min_ulp), metadata, out_p)
def _load_zipsr_delta_meta(delta_path: str | Path) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, torch.Tensor]]:
    dp = Path(delta_path)
    _reject_symlink(dp, "delta")
    if dp.suffix != ".safetensors":
        raise ValueError(f"zipsr_delta_v1 requires a .safetensors file, got {dp!r}.")
    _st_torch, safe_open = _load_safetensors()
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(dp), framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
        if meta.get("format") != ZIPSR_DELTA_FORMAT:
            raise ValueError(f"Invalid delta format={meta.get('format')!r}; expected {ZIPSR_DELTA_FORMAT!r}.")
        for k in fh.keys():
            tensors[k] = fh.get_tensor(k)
    manifest = json.loads(meta.get("tensor_manifest_json", "{}"))
    return meta, manifest, tensors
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
def _apply_one_zdr2_tensor(target: torch.Tensor, name: str, entry: dict[str, Any], dt: dict[str, torch.Tensor], *, sign: int, alpha: float, wise_ft_mode: str) -> None:
    enc = entry["encoding"]
    if enc == "zero":
        return
    p_loc = unwrap_local(target)
    if enc == "fp32_mod32":
        d_i64 = dt[f"{name}.__fp32_mod32"].to(device=p_loc.device, dtype=torch.int64)
        w_ft = ((p_loc.view(torch.int32).to(torch.int64) + int(sign) * d_i64) & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
        p_loc.copy_(w_ft if float(alpha) == 1.0 else (1.0 - float(alpha)) * p_loc + float(alpha) * w_ft)
        return
    if enc == "fp32_diff":
        diff = dt[f"{name}.__fp32_diff"].to(device=p_loc.device, dtype=torch.float32)
        p_loc.copy_((p_loc.to(torch.float32) + float(sign) * float(alpha) * diff).to(dtype=p_loc.dtype))
        return
    if p_loc.dtype != torch.bfloat16:
        raise ValueError(f"BF16 ZDR2 delta for {name!r} requires bfloat16 target, got {p_loc.dtype}.")
    if enc == "zdr2_sparse":
        idx = dt[f"{name}.__zdr2_idx"].to(device=p_loc.device, dtype=torch.int32)
        ulp_u16 = dt[f"{name}.__zdr2_ulp"].to(device=p_loc.device).view(torch.uint16)
        patch = SparseTensorDelta(name, idx, ulp_u16, DELTA_MODE_SIGNED_ULP_MOD16)
        if sign < 0:
            patch = invert_sparse_delta(patch)
        if float(alpha) == 1.0:
            apply_signed_ulp_delta_inplace(p_loc, patch)
            return
        w_ft = p_loc.detach().clone()
        apply_signed_ulp_delta_inplace(w_ft, patch)
    else:
        du_u16 = dt[f"{name}.__zdr2_dense"].to(device=p_loc.device).view(torch.uint16)
        if sign < 0:
            du_u16 = ((-du_u16.to(torch.int32)) & 0xFFFF).to(torch.uint16)
        idx = torch.arange(p_loc.numel(), device=p_loc.device, dtype=torch.int32)
        patch = SparseTensorDelta(name, idx, du_u16.reshape(-1), DELTA_MODE_SIGNED_ULP_MOD16)
        if float(alpha) == 1.0:
            apply_signed_ulp_delta_inplace(p_loc, patch)
            return
        w_ft = p_loc.detach().clone()
        apply_signed_ulp_delta_inplace(w_ft, patch)
    if wise_ft_mode == "slerp":
        p_loc.copy_(_slerp_rows_local_f32(p_loc.to(torch.float32), w_ft.to(torch.float32), float(alpha)).to(dtype=torch.bfloat16))
    else:
        p_loc.copy_(((1.0 - float(alpha)) * p_loc.to(torch.float32) + float(alpha) * w_ft.to(torch.float32)).to(dtype=torch.bfloat16))
@torch.no_grad()
def apply_zipsr_delta(
    model_or_state: nn.Module | dict[str, torch.Tensor], delta_path: str | Path, *,
    alpha: float = 1.0, inplace: bool = True, verify_base_hash: bool = True,
    wise_ft_mode: Literal["linear", "slerp"] = "linear",
) -> dict[str, Any]:
    """Apply a `.safetensors` `zipsr_delta_v1` patch (0-ULP at `alpha=1.0`, WiSE-FT otherwise)."""
    if wise_ft_mode not in ("linear", "slerp"):
        raise ValueError(f"Unsupported wise_ft_mode={wise_ft_mode!r}; expected 'linear' or 'slerp'.")
    meta, manifest, dt = _load_zipsr_delta_meta(delta_path)
    tgt = dict(model_or_state.named_parameters()) if isinstance(model_or_state, nn.Module) else model_or_state
    if not inplace:
        tgt = {k: v.detach().clone() for k, v in tgt.items()}
    if verify_base_hash and _fnv64_state_fingerprint(tgt) != meta.get("base_fingerprint_fnv64", ""):
        raise ValueError(f"Base fingerprint mismatch vs delta={meta.get('base_fingerprint_fnv64', '')}.")
    for name, entry in manifest.items():
        if name in tgt:
            _apply_one_zdr2_tensor(tgt[name], name, entry, dt, sign=1, alpha=float(alpha), wise_ft_mode=wise_ft_mode)
    out: dict[str, Any] = {"format": ZIPSR_DELTA_FORMAT, "n_applied": sum(n in tgt for n in manifest), "alpha": float(alpha), "wise_ft_mode": wise_ft_mode}
    return {**out, "state": tgt} if not inplace else out
@torch.no_grad()
def swap_zipsr_delta(
    model: nn.Module,
    active_delta_path: str | Path | None,
    next_delta_path: str | Path | None,
    *,
    verify_base_hash: bool = True,
) -> dict[str, Any]:
    """Atomically revert `active_delta_path` (0-ULP) and apply `next_delta_path` with zero base copy."""
    act = _load_zipsr_delta_meta(active_delta_path) if active_delta_path is not None else None
    nxt = _load_zipsr_delta_meta(next_delta_path) if next_delta_path is not None else None
    if act is not None and nxt is not None and act[0].get("base_fingerprint_fnv64") != nxt[0].get("base_fingerprint_fnv64"):
        raise ValueError(f"Delta base fingerprint mismatch: active={act[0].get('base_fingerprint_fnv64')} vs next={nxt[0].get('base_fingerprint_fnv64')}.")
    params = dict(model.named_parameters())
    n_rev = n_app = 0
    if act is not None:
        if act[0].get("reversible") != "true":
            raise ValueError("Cannot swap out a non-reversible sparse-block delta.")
        for name, entry in act[1].items():
            if name in params:
                _apply_one_zdr2_tensor(params[name], name, entry, act[2], sign=-1, alpha=1.0, wise_ft_mode="linear")
                n_rev += 1
    if verify_base_hash and (act is not None or nxt is not None):
        exp_fp = (nxt[0] if nxt is not None else act[0]).get("base_fingerprint_fnv64", "")  # type: ignore[index]
        live_fp = _fnv64_state_fingerprint(params)
        if live_fp != exp_fp:
            raise ValueError(f"Base fingerprint mismatch after revert: live={live_fp} vs expected={exp_fp}.")
    if nxt is not None:
        for name, entry in nxt[1].items():
            if name in params:
                _apply_one_zdr2_tensor(params[name], name, entry, nxt[2], sign=1, alpha=1.0, wise_ft_mode="linear")
                n_app += 1
    return {"format": ZIPSR_DELTA_FORMAT, "n_reverted": n_rev, "n_applied": n_app}
def export_delta(base_source: Mapping[str, torch.Tensor] | str | Path, ft_source: Mapping[str, torch.Tensor] | str | Path, out_path: str | Path, *, fmt: str = "zdr2-safetensors", compression: str = "auto", allow_unsafe_pickle: bool = False, **_legacy_kwargs: Any) -> dict[str, Any]:
    """Export `zdr2-safetensors` (default) or lossless `ulp-diff` `.zdelta`."""
    norm_fmt = str(fmt).strip().lower()
    if norm_fmt == "zdr2-safetensors":
        return export_zipsr_delta(base_source, ft_source, out_path)
    if norm_fmt != "ulp-diff":
        raise ValueError(f"Delta format {fmt!r} archived to extras/legacy_delta_codecs/; use 'zdr2-safetensors' or 'ulp-diff'.")
    out_p = Path(out_path)
    _reject_symlink(out_p, "output")
    base_sd = load_state_dict_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle)
    ft_sd = load_state_dict_source(ft_source, allow_unsafe_pickle=allow_unsafe_pickle)
    blob, stats = pack_ulp_diff_bytes(base_sd, ft_sd, compression=compression)
    _atomic_write_bytes(out_p, blob)
    stats["out_path"] = str(out_p)
    return stats
def apply_delta(base_source: Mapping[str, torch.Tensor] | str | Path, delta_path: str | Path, *, out_path: str | Path | None = None, alpha: float = 1.0, verify: bool = True, allow_unsafe_pickle: bool = False) -> dict[str, torch.Tensor]:
    """Apply a `.safetensors` `zipsr_delta_v1` or `.zdelta` `ulp-diff` artifact onto `base_source`."""
    base_sd = load_state_dict_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle)
    merged: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in base_sd.items()}
    dp = Path(delta_path)
    _reject_symlink(dp, "delta")
    if not dp.exists():
        raise FileNotFoundError(f"Delta path does not exist: {dp}")
    if dp.suffix == ".safetensors":
        apply_zipsr_delta(merged, dp, alpha=alpha, inplace=True, verify_base_hash=verify)
    elif dp.suffix == ".zdelta":
        recon = unpack_ulp_diff_bytes(base_sd, dp.read_bytes(), verify=verify)
        if float(alpha) == 1.0:
            merged.update(recon)
        else:
            for k, w_ft in recon.items():
                w0 = merged[k].to(torch.float32)
                merged[k] = (w0 + float(alpha) * (w_ft.to(torch.float32) - w0)).to(merged[k].dtype)
    else:
        raise ValueError(f"Unsupported legacy delta artifact {dp}; use .safetensors or .zdelta.")
    if out_path is not None:
        out_p = Path(out_path)
        _reject_symlink(out_p, "output")
        if out_p.suffix == ".pt":
            _atomic_torch_save(merged, out_p)
        else:
            _save_safetensors_file(merged, out_p / "model.safetensors" if out_p.suffix == "" else out_p, metadata={"format": "pt"})
    return merged
merge_delta = apply_delta
__all__ = [
    "ZDELTA_MAGIC", "ZIPSR_DELTA_FORMAT", "apply_delta", "apply_zipsr_delta",
    "export_delta", "export_zipsr_delta", "load_state_dict_source",
    "merge_delta", "pack_ulp_diff_bytes", "swap_zipsr_delta", "unpack_ulp_diff_bytes",
]
