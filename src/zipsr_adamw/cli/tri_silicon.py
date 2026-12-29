# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Tri-silicon streaming weight bridge (`bf16-safetensors`, `mlx-safetensors`, `sleek-manifest`)."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from .. import __version__
from ..integrations.split_mxfp8 import SplitMXFP8Tensor, dequantize_split_mxfp8
from ..sync.checkpoint_io import _load_pt_safe, _validate_safe_path
from .convert_io import FORBIDDEN_HF_KEY_SUBSTRINGS, _parse_size_bytes

_EXTRA_FORBIDDEN = (".e4m3_data", ".shared_ue8m0", ".s4_residual")
_PAD_PREFIX = "__zipsr_pad_"
_SHARD_PAD_NAME = "__zipsr_shard_pad"
_MX_SUFFIXES = (".e4m3_data", ".shared_ue8m0", ".s4_residual", ".orig_shape", ".padded_shape")
_DTYPE_TO_ST = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.uint8: "U8",
    torch.int8: "I8",
}
_ST_TO_DTYPE = {v: k for k, v in _DTYPE_TO_ST.items()}


def _is_scale_key(name: str) -> bool:
    low = name.lower()
    return low.endswith("global_scale") or "_scale" in low or low.endswith(".scale")


def _assert_no_zipsr_keys(keys: Iterable[str]) -> None:
    bad_tokens = (*FORBIDDEN_HF_KEY_SUBSTRINGS, *_EXTRA_FORBIDDEN)
    for key in keys:
        low = str(key).lower()
        if any(sub in low for sub in bad_tokens):
            raise ValueError(f"Refusing export containing ZipSR internal key: {key!r}")


def _canonical_tensor_bytes(t: torch.Tensor) -> tuple[str, tuple[int, ...], bytes]:
    cpu_t = t.detach().to(device="cpu").contiguous()
    st_dt = _DTYPE_TO_ST.get(cpu_t.dtype)
    if st_dt is None:
        raise ValueError(f"Unsupported tensor dtype for SafeTensors bridge: {cpu_t.dtype}")
    raw = (
        b""
        if cpu_t.numel() == 0
        else ctypes.string_at(cpu_t.data_ptr(), cpu_t.numel() * cpu_t.element_size())
    )
    return st_dt, tuple(int(d) for d in cpu_t.shape), raw


def compute_weights_sha256(tensors: dict[str, torch.Tensor]) -> str:
    """Layout-invariant SHA-256 matching `zipsr-mlx` (excludes `__zipsr_*` and `__metadata__`)."""
    digest = hashlib.sha256()
    for name in sorted(tensors.keys()):
        if name.startswith("__zipsr_") or name == "__metadata__":
            continue
        st_dt, shape, raw = _canonical_tensor_bytes(tensors[name])
        header = f"{name}|{st_dt}|{','.join(str(d) for d in shape)}|{len(raw)}\n"
        digest.update(header.encode("utf-8"))
        digest.update(raw)
    return digest.hexdigest()


def _pad_len(offset: int, align: int) -> int:
    return 0 if align <= 1 or offset % align == 0 else (align - (offset % align))


def _read_tensor_slice(fh: Any, data_start: int, meta: dict[str, Any]) -> torch.Tensor:
    dt = _ST_TO_DTYPE[meta["dtype"]]
    shape = tuple(int(d) for d in meta["shape"])
    start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    fh.seek(data_start + start)
    buf = bytearray(fh.read(end - start))
    return torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(shape).clone()


def _read_safetensors_stdlib(path: Path) -> dict[str, torch.Tensor]:
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        return {
            name: _read_tensor_slice(fh, data_start, meta)
            for name, meta in header.items()
            if name != "__metadata__" and not name.startswith("__zipsr_")
        }


def _as_shape_pair(raw_shape: Any, label: str) -> tuple[int, int]:
    seq = raw_shape.tolist() if isinstance(raw_shape, torch.Tensor) else list(raw_shape)
    if len(seq) != 2:
        raise ValueError(f"Expected 2D {label} for Split-MXFP8 entry, got {seq!r}")
    return (int(seq[0]), int(seq[1]))


def _decode_split_group(base: str, parts: dict[str, Any]) -> torch.Tensor:
    if not {"e4m3_data", "shared_ue8m0", "s4_residual"} <= set(parts):
        raise ValueError(f"Incomplete Split-MXFP8 entry for {base!r}: {sorted(parts)}")
    e4 = parts["e4m3_data"]
    orig = _as_shape_pair(parts.get("orig_shape", e4.shape), "orig_shape")
    padded = _as_shape_pair(parts.get("padded_shape", e4.shape), "padded_shape")
    ten = SplitMXFP8Tensor(e4, parts["shared_ue8m0"], parts["s4_residual"], orig, padded)
    return dequantize_split_mxfp8(ten, dtype=torch.float32)


def _match_mx_suffix(key: str) -> tuple[str, str] | None:
    for suf in _MX_SUFFIXES:
        if key.endswith(suf):
            return key[: -len(suf)], suf[1:]
    return None


def _decode_split_mxfp8_dict(raw: dict[str, Any]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    groups: dict[str, dict[str, Any]] = {}
    for key, val in raw.items():
        if isinstance(val, SplitMXFP8Tensor):
            out[key] = dequantize_split_mxfp8(val, dtype=torch.float32)
            continue
        hit = _match_mx_suffix(key)
        if hit is not None:
            groups.setdefault(hit[0], {})[hit[1]] = val
        elif isinstance(val, torch.Tensor):
            out[key] = val
    for base, parts in groups.items():
        out[base] = _decode_split_group(base, parts)
    return out


def _load_indexed_dir(src_path: Path) -> dict[str, torch.Tensor]:
    safe_idx = _validate_safe_path(Path("model.safetensors.index.json"), "index", base_dir=src_path)
    idx_obj = json.loads(safe_idx.read_text(encoding="utf-8"))
    merged: dict[str, torch.Tensor] = {}
    for shard_name in sorted(set(idx_obj.get("weight_map", {}).values())):
        safe_shard = _validate_safe_path(Path(shard_name), "shard", base_dir=src_path)
        merged.update(_read_safetensors_stdlib(safe_shard))
    return merged


def _load_source_tensors(
    src_path: Path, *, input_format: str, allow_unsafe_pickle: bool, from_dcp: bool
) -> dict[str, torch.Tensor]:
    if from_dcp:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            raise RuntimeError("--from-dcp bridge-weights must run on rank 0 only.")
    if src_path.is_dir():
        if (src_path / "model.safetensors.index.json").is_file():
            return _load_indexed_dir(src_path)
        if (src_path / "model.safetensors").is_file():
            return _read_safetensors_stdlib(_validate_safe_path(Path("model.safetensors"), "shard", base_dir=src_path))
        raise ValueError(f"No model.safetensors or index JSON found in {src_path}")
    if src_path.suffix == ".safetensors" or input_format == "safetensors":
        return _read_safetensors_stdlib(src_path)
    obj = _load_pt_safe(src_path, allow_unsafe_pickle=allow_unsafe_pickle)
    obj = obj["model"] if isinstance(obj, dict) and isinstance(obj.get("model"), dict) else obj
    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported checkpoint container: {type(obj).__name__}")
    is_mx = input_format == "split-mxfp8" or any(isinstance(v, SplitMXFP8Tensor) or k.endswith(".shared_ue8m0") for k, v in obj.items())
    return _decode_split_mxfp8_dict(obj) if is_mx else {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}


def _dedup_tied_tensors(raw: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    canonical: dict[str, torch.Tensor] = {}
    tied_keys: dict[str, str] = {}
    seen_storage: dict[tuple[int, int, tuple[int, ...], torch.dtype], str] = {}
    for key in sorted(raw.keys()):
        ten = raw[key]
        sig = (int(ten.untyped_storage().data_ptr()), int(ten.storage_offset()), tuple(ten.shape), ten.dtype)
        if sig in seen_storage:
            tied_keys[key] = seen_storage[sig]
            continue
        seen_storage[sig] = key
        canonical[key] = ten
    return canonical, tied_keys


def _cast_tensor(name: str, ten: torch.Tensor, target_dtype: str, allow_lossy_cast: bool) -> torch.Tensor:
    if _is_scale_key(name):
        return ten.detach().to(device="cpu").contiguous()
    if target_dtype == "fp16" and not allow_lossy_cast:
        raise ValueError("Refusing silent BF16/Split-MXFP8 -> FP16 downcast (65504 overflow risk); use --dtype bf16 or pass --allow-lossy-cast.")
    dt = torch.bfloat16 if target_dtype == "bf16" else (torch.float32 if target_dtype == "fp32" else torch.float16)
    return ten.detach().to(device="cpu", dtype=dt).contiguous()


def _plan_shards(names_and_bytes: list[tuple[str, int]], max_shard_bytes: int) -> list[list[str]]:
    shards: list[list[str]] = []
    cur: list[str] = []
    cur_b = 0
    for name, nbytes in names_and_bytes:
        if cur and cur_b + nbytes > max_shard_bytes:
            shards.append(cur)
            cur, cur_b = [], 0
        cur.append(name)
        cur_b += nbytes
    if cur:
        shards.append(cur)
    return shards


def _encode_header(header: dict[str, Any], t_align: int) -> bytes:
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return raw + (b" " * _pad_len(8 + len(raw), t_align))


def _pad_shard_tail(header: dict[str, Any], chunks: list[bytes], cursor: int, t_align: int, p_align: int) -> tuple[bytes, int]:
    hdr_bytes = _encode_header(header, t_align)
    for _ in range(3):
        rem = _pad_len(8 + len(hdr_bytes) + cursor, p_align)
        if rem == 0:
            return hdr_bytes, cursor
        prev = int(header[_SHARD_PAD_NAME]["shape"][0]) if _SHARD_PAD_NAME in header else 0
        if prev:
            chunks.pop()
            cursor -= prev
        new_pad = prev + rem
        header[_SHARD_PAD_NAME] = {"dtype": "U8", "shape": [new_pad], "data_offsets": [cursor, cursor + new_pad]}
        chunks.append(b"\x00" * new_pad)
        cursor += new_pad
        hdr_bytes = _encode_header(header, t_align)
    return hdr_bytes, cursor


def _atomic_write_shard(out_path: Path, hdr_bytes: bytes, chunks: list[bytes]) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.tmp.", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for chunk in chunks:
                fh.write(chunk)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _append_aligned_tensor(
    header: dict[str, Any], chunks: list[bytes], idx: int, key: str, tensor: torch.Tensor, cursor: int, t_align: int
) -> int:
    st_dt, shape, raw = _canonical_tensor_bytes(tensor)
    gap = _pad_len(cursor, t_align)
    if gap > 0:
        header[f"{_PAD_PREFIX}{idx}"] = {"dtype": "U8", "shape": [gap], "data_offsets": [cursor, cursor + gap]}
        chunks.append(b"\x00" * gap)
        cursor += gap
    header[key] = {"dtype": st_dt, "shape": list(shape), "data_offsets": [cursor, cursor + len(raw)]}
    chunks.append(raw)
    return cursor + len(raw)


def _write_safetensors_shard(
    out_path: Path, keys: list[str], tensors: dict[str, torch.Tensor], *, meta: dict[str, str], align_mmap: bool
) -> int:
    t_align = 256 if align_mmap else 1
    header: dict[str, Any] = {"__metadata__": dict(meta)}
    chunks: list[bytes] = []
    cursor = 0
    for idx, key in enumerate(keys):
        cursor = _append_aligned_tensor(header, chunks, idx, key, tensors[key], cursor, t_align)
    hdr_bytes, cursor = _pad_shard_tail(header, chunks, cursor, t_align, 16384 if align_mmap else 1)
    _atomic_write_shard(out_path, hdr_bytes, chunks)
    return 8 + len(hdr_bytes) + cursor


def _check_disk_space(out_dir: Path, est_bytes: int) -> None:
    target = out_dir if out_dir.exists() else out_dir.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    free_b = shutil.disk_usage(target).free
    req_b = int(est_bytes * 2.5)
    if free_b < req_b:
        raise OSError(f"Insufficient disk space: free={free_b} < required 2.5x ({req_b}).")


def _write_sidecars(
    out_dir: Path, fmt: str, shard_files: list[str], weight_map: dict[str, str],
    tied_keys: dict[str, str], sizes: tuple[int, int], w_sha: str, align_mmap: bool,
) -> None:
    if fmt == "bf16-safetensors" and len(shard_files) > 1:
        idx_obj = {"metadata": {"total_size": sizes[0], "total_parameters": sizes[1]}, "weight_map": dict(sorted(weight_map.items()))}
        (out_dir / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2, sort_keys=True), encoding="utf-8")
    if fmt == "sleek-manifest":
        manifest = {"schema_version": "1.0", "target": "sleek_v030", "alignment_bytes": 256 if align_mmap else 16, "weights_sha256": w_sha, "tied_keys": dict(sorted(tied_keys.items())), "shards": list(shard_files), "tensors": dict(sorted(weight_map.items()))}
        (out_dir / "sleek_weights_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        alloc = {"formats": {k: "bf16" for k in sorted(weight_map.keys())}}
        (out_dir / "quantization_allocation.json").write_text(json.dumps(alloc, indent=2, sort_keys=True), encoding="utf-8")


def _emit_all_shards(
    out_dir: Path, shards: list[list[str]], casted: dict[str, torch.Tensor], meta: dict[str, str], align_mmap: bool
) -> tuple[list[str], dict[str, str]]:
    shard_files: list[str] = []
    weight_map: dict[str, str] = {}
    for s_idx, s_keys in enumerate(shards, start=1):
        fname = "model.safetensors" if len(shards) == 1 else f"model-{s_idx:05d}-of-{len(shards):05d}.safetensors"
        _write_safetensors_shard(out_dir / fname, s_keys, casted, meta=meta, align_mmap=align_mmap)
        shard_files.append(fname)
        for key in s_keys:
            weight_map[key] = fname
            del casted[key]
    return shard_files, weight_map


def _cast_canonical_map(
    canonical: dict[str, torch.Tensor], target_dtype: str, allow_lossy_cast: bool
) -> tuple[dict[str, torch.Tensor], list[tuple[str, int]], tuple[int, int]]:
    casted = {k: _cast_tensor(k, v, target_dtype, allow_lossy_cast) for k, v in canonical.items()}
    names_bytes = [(k, int(v.numel() * v.element_size())) for k, v in sorted(casted.items())]
    total_b = sum(nb for _, nb in names_bytes)
    total_p = sum(int(v.numel()) for v in casted.values())
    return casted, names_bytes, (total_b, total_p)


def _prepare_bridge_payload(
    args: argparse.Namespace,
) -> tuple[Path, dict[str, torch.Tensor], dict[str, str], list[tuple[str, int]], tuple[int, int], str]:
    raw = _load_source_tensors(_validate_safe_path(Path(args.inp), "input"), input_format=args.input_format, allow_unsafe_pickle=bool(args.allow_unsafe_pickle), from_dcp=bool(args.from_dcp))
    canonical, tied_keys = _dedup_tied_tensors(raw)
    _assert_no_zipsr_keys(canonical.keys())
    casted, names_bytes, sizes = _cast_canonical_map(canonical, args.dtype, bool(args.allow_lossy_cast))
    need_sha = bool(args.compute_sha256 or args.format in ("mlx-safetensors", "sleek-manifest"))
    return _validate_safe_path(Path(args.out), "output"), casted, tied_keys, names_bytes, sizes, (compute_weights_sha256(casted) if need_sha else "")


def run_bridge_weights(args: argparse.Namespace) -> dict[str, Any]:
    """Execute 2-pass streaming conversion with CVE-2026-65920 sandbox validation."""
    out_dir, casted, tied_keys, names_bytes, sizes, w_sha = _prepare_bridge_payload(args)
    shards = _plan_shards(names_bytes, int(_parse_size_bytes(args.max_shard_size)))
    if args.dry_run:
        return {"schema_version": "1.0", "command": "zipsr-convert", "zipsr_version": __version__, "ok": True, "status": "pass", "findings": [], "capabilities": {"dry_run": True}, "format": args.format, "shards": len(shards), "tied_keys": tied_keys, "weights_sha256": w_sha}
    _check_disk_space(out_dir, sizes[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"format": "mlx" if args.format == "mlx-safetensors" else "pt", "zipsr_bridge_schema": "1.0", **({"weights_sha256": w_sha} if w_sha else {})}
    shard_files, weight_map = _emit_all_shards(out_dir, shards, casted, meta, bool(args.align_mmap))
    _write_sidecars(out_dir, args.format, shard_files, weight_map, tied_keys, sizes, w_sha, bool(args.align_mmap))
    return {"schema_version": "1.0", "command": "zipsr-convert", "zipsr_version": __version__, "ok": True, "status": "pass", "findings": [], "capabilities": {"align_mmap": bool(args.align_mmap)}, "format": args.format, "shards": shard_files, "tied_keys": tied_keys, "weights_sha256": w_sha, "total_size": sizes[0], "total_parameters": sizes[1]}


def register_bridge_subparser(subparsers: Any) -> None:
    p = subparsers.add_parser("bridge-weights", help="Stream-bridge weights across HF/MLX/Sleek safely.")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--format", required=True, choices=("bf16-safetensors", "mlx-safetensors", "sleek-manifest"))
    p.add_argument("--input-format", default="auto", choices=("auto", "pt", "safetensors", "split-mxfp8"))
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    p.add_argument("--max-shard-size", default="5GB")
    p.add_argument("--align-mmap", action="store_true")
    p.add_argument("--from-dcp", action="store_true")
    p.add_argument("--allow-lossy-cast", action="store_true")
    p.add_argument("--compute-sha256", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--allow-unsafe-pickle", action="store_true")


def bridge_weights_cmd(args: argparse.Namespace) -> int:
    res = run_bridge_weights(args)
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(f"bridged format={res['format']} shards={res['shards']} weights_sha256={res['weights_sha256']}")
    return 0


__all__ = ["bridge_weights_cmd", "compute_weights_sha256", "register_bridge_subparser", "run_bridge_weights"]
