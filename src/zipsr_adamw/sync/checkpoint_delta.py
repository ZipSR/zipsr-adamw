# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""High-level `export_delta`, `apply_delta`, and `merge_delta` APIs (lossless `ulp-di..."""
from __future__ import annotations
import hashlib
import io
import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import torch
from .checkpoint_io import (
    _atomic_torch_save,
    _atomic_write_bytes,
    _reject_symlink,
    _save_safetensors_file,
    load_state_dict_source,
)
ZDELTA_MAGIC: bytes = b"ZSRDELTA\x01\x00"
_MAX_HDR_BYTES: int = 64 * 1024 * 1024
_MAX_RAW_BYTES: int = 16 * 1024**3
_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
_STR_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}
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
            if kind == "zstandard":
                return bytes(mod.ZstdCompressor(level=3).compress(data)), "zstd"
            return bytes(mod.compress(data, level=3)), "zstd"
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
        if len(out) > expected_bytes or not dec.eof or dec.unused_data or dec.unconsumed_tail:
            raise ValueError("Invalid, truncated, or oversized .zdelta zlib stream.")
        if len(out) != expected_bytes:
            raise ValueError(f".zdelta zlib length mismatch: {len(out)} vs {expected_bytes}.")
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
    import ctypes
    cpu = t.detach().cpu().contiguous()
    if cpu.numel() == 0:
        return b""
    u8 = cpu.view(-1).view(torch.uint8)
    return bytes((ctypes.c_ubyte * int(u8.numel())).from_address(int(u8.data_ptr())))
def _bytes_to_tensor(raw: bytes, dtype: torch.dtype, shape: Sequence[int]) -> torch.Tensor:
    sh = tuple(int(d) for d in shape)
    n_el = 1
    for d in sh:
        n_el *= d
    if n_el == 0:
        return torch.empty(sh, dtype=dtype, device="cpu")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone().view(dtype).reshape(sh).contiguous()
_PLANE_SPECS: dict[int, tuple[torch.dtype, torch.dtype, int, int, int, int]] = {
    16: (torch.int16, torch.int32, 0x8000, 0xFFFF, 15, 2),
    32: (torch.int32, torch.int64, 0x80000000, 0xFFFFFFFF, 31, 4),
}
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
        chunks.append(pb)
        entries.append(meta)
        offset, raw_total = offset + len(pb), raw_total + nb
    joined = b"".join(chunks)
    compressed, codec = _compress(joined, compression=compression)
    header = {"format": "ulp-diff", "version": 1, "codec": codec, "raw_total_bytes": raw_total, "uncompressed_plane_bytes": len(joined), "compressed_bytes": len(compressed), "entries": entries}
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
    validated, seen, cursor = [], set(), 0
    for entry in entries:
        key = str(entry["key"])
        if key in seen or key not in base_sd:
            raise ValueError(f"Duplicate or missing base key {key!r} in .zdelta.")
        seen.add(key)
        dt = _STR_TO_DTYPE.get(str(entry["dtype"]))
        sh = tuple(int(d) for d in entry["shape"])
        if dt is None or any(d < 0 for d in sh):
            raise ValueError(f"Unsupported dtype or negative shape dim for .zdelta key {key!r}.")
        off, ln = int(entry["offset"]), int(entry["length"])
        if off != cursor or ln < 0:
            raise ValueError(f"Non-contiguous .zdelta entry bounds for {key!r}.")
        w0 = base_sd[key].detach().cpu().contiguous()
        if w0.shape != sh or w0.dtype != dt:
            raise ValueError(f"Base mismatch for .zdelta key {key!r}.")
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
def export_delta(
    base_source: Mapping[str, torch.Tensor] | str | Path,
    ft_source: Mapping[str, torch.Tensor] | str | Path,
    out_path: str | Path,
    *,
    fmt: str = "ulp-diff",
    compression: str = "auto",
    allow_unsafe_pickle: bool = False,
    **_legacy_kwargs: Any,
) -> dict[str, Any]:
    """Export lossless `ulp-diff` `.zdelta` (legacy LoRA/BitDelta moved to `extras/legacy_delta_codecs/`)."""
    norm_fmt = str(fmt).strip().lower()
    if norm_fmt != "ulp-diff":
        raise ValueError(
            f"Delta format {fmt!r} was archived to extras/legacy_delta_codecs/; "
            "use fmt='ulp-diff' (or Commit 4 sync/delta_artifact.py)."
        )
    out_p = Path(out_path)
    _reject_symlink(out_p, "output")
    base_sd = load_state_dict_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle)
    ft_sd = load_state_dict_source(ft_source, allow_unsafe_pickle=allow_unsafe_pickle)
    blob, stats = pack_ulp_diff_bytes(base_sd, ft_sd, compression=compression)
    _atomic_write_bytes(out_p, blob)
    stats["out_path"] = str(out_p)
    return stats
def apply_delta(
    base_source: Mapping[str, torch.Tensor] | str | Path,
    delta_path: str | Path,
    *,
    out_path: str | Path | None = None,
    alpha: float = 1.0,
    verify: bool = True,
    allow_unsafe_pickle: bool = False,
) -> dict[str, torch.Tensor]:
    """Apply a lossless `ulp-diff` `.zdelta` artifact back onto `base_source`."""
    base_sd = load_state_dict_source(base_source, allow_unsafe_pickle=allow_unsafe_pickle)
    merged: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in base_sd.items()}
    dp = Path(delta_path)
    _reject_symlink(dp, "delta")
    if not dp.exists():
        raise FileNotFoundError(f"Delta path does not exist: {dp}")
    if dp.suffix != ".zdelta":
        raise ValueError(
            f"Unsupported legacy delta artifact {dp}; legacy LoRA/BitDelta codecs were archived to extras/legacy_delta_codecs/."
        )
    recon = unpack_ulp_diff_bytes(base_sd, dp.read_bytes(), verify=verify)
    if float(alpha) == 1.0:
        merged.update(recon)
    else:
        for k, w_ft in recon.items():
            w0 = merged[k].to(torch.float32)
            merged[k] = (w0 + float(alpha) * (w_ft.to(torch.float32) - w0)).to(merged[k].dtype)
    if out_path is not None:
        out_p = Path(out_path)
        _reject_symlink(out_p, "output")
        if out_p.suffix == ".pt":
            _atomic_torch_save(merged, out_p)
        else:
            _save_safetensors_file(merged, out_p / "model.safetensors" if out_p.suffix == "" else out_p, metadata={"format": "pt"})
    return merged
merge_delta = apply_delta
__all__ = ["ZDELTA_MAGIC", "apply_delta", "export_delta", "merge_delta", "pack_ulp_diff_bytes", "unpack_ulp_diff_bytes"]
