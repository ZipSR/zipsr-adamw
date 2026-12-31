# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Streaming checkpoint IO, safetensors/PT loading, and delta energy aggregation helpers."""
from __future__ import annotations
import contextlib
import ctypes
import hashlib
import io
import json
import math
import os
import struct
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import torch
def strip_weight_suffix(key: str) -> str:
    """Strip trailing `.weight` from a linear parameter FQN."""
    return key[:-7] if key.endswith(".weight") else key
def classify_energy_severity(rho_r: float, *, warn_threshold: float = 0.85) -> str:
    """Classify squared Frobenius energy retention `rho_r` into PASS/INFO/WARN/RED."""
    val = float(rho_r)
    if val >= 0.95:
        return "PASS"
    if val >= float(warn_threshold):
        return "INFO"
    if val >= 0.70:
        return "WARN"
    return "RED"
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}
_PT_TENSORS_KEY = "__zipsr_tensors__"
_PT_METADATA_KEY = "__zipsr_metadata__"
_DEFAULT_EXCLUDED_PEFT_LEAVES: frozenset[str] = frozenset({"embed_tokens", "lm_head"})
def _read_umask() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    cur = os.umask(0o077)
    os.umask(cur)
    return cur
def _apply_umask_mode(fd: int, mode: int = 0o666) -> None:
    if hasattr(os, "fchmod"):
        os.fchmod(fd, mode & ~_read_umask())
def _fsync_dir(parent_dir: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    dfd = os.open(str(parent_dir), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
def _reject_symlink(path: Path, role: str, *, base_dir: Path | None = None) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {role} path: {path}")
    stop = base_dir.resolve() if base_dir is not None else None
    if not path.is_absolute():
        cur = Path(".")
        for part in path.parts[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink {role} parent path: {cur}")
        return
    for parent in path.parents:
        if parent == Path(path.anchor) or (stop is not None and parent == stop):
            break
        if parent.is_symlink():
            raise ValueError(f"Refusing symlink {role} parent path: {parent}")
def _validate_safe_path(path: Path, role: str, *, base_dir: Path | None = None) -> Path:
    """Validate path against traversal (`..`), symlink escapes, and CVE-2026-65920."""
    if ".." in path.parts:
        raise ValueError(f"Refusing parent traversal in {role} path: {path}")
    if base_dir is not None:
        if path.is_absolute():
            raise ValueError(f"Refusing absolute {role} path outside base_dir: {path}")
        cur = base_dir.resolve()
        for part in path.parts:
            cur = cur / part
            _reject_symlink(cur, role)
        resolved = cur.resolve()
        if not resolved.is_relative_to(base_dir.resolve()):
            raise ValueError(f"Refusing escaping {role} path: {path}")
        return resolved
    _reject_symlink(path, role)
    if not path.is_absolute():
        cur = Path(".")
        for part in path.parts:
            cur = cur / part
            _reject_symlink(cur, role)
    else:
        for parent in path.parents:
            if parent == Path(path.anchor):
                break
            _reject_symlink(parent, role)
    return path.resolve()
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            _apply_umask_mode(fh.fileno())
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
def _atomic_torch_save(obj: Any, path: Path) -> None:
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            _apply_umask_mode(fh.fileno())
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
def _load_pt_safe(path: Path, *, allow_unsafe_pickle: bool = False) -> Any:
    """Load local `.pt` checkpoint fail-closed under `weights_only=True` (`P0-1`)."""
    _reject_symlink(path, "input")
    if allow_unsafe_pickle:
        warnings.warn(
            f"Loading {path} with weights_only=False because allow_unsafe_pickle=True was "
            "explicitly requested. Only load checkpoints from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        return torch.load(str(path), map_location="cpu", weights_only=False)  # nosec B614 -- explicit allow_unsafe_pickle opt-in
    safe_ctx = getattr(torch.serialization, "safe_globals", None)
    try:
        from ..core.state_subclass import ZipSRState4Bit
        get_sg = getattr(torch.serialization, "get_safe_globals", None)
        already_safe = callable(get_sg) and ZipSRState4Bit in get_sg()
        if not already_safe and callable(safe_ctx):
            with safe_ctx([ZipSRState4Bit]):
                return torch.load(str(path), map_location="cpu", weights_only=True)
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Refused unsafe pickle load for {path} under weights_only=True: {exc}. "
            "Pass allow_unsafe_pickle=True / --allow-unsafe-pickle only for trusted checkpoints."
        ) from exc
def _load_safetensors_file(path: Path) -> dict[str, torch.Tensor]:
    _reject_symlink(path, "input")
    try:
        from safetensors.torch import load_file as st_load_file
    except ImportError as exc:
        raise ImportError("Loading .safetensors requires optional package 'safetensors'.") from exc
    return dict(st_load_file(str(path), device="cpu"))
def _save_safetensors_file(
    tensors: Mapping[str, torch.Tensor],
    path: Path,
    metadata: Mapping[str, str] | None = None,
) -> None:
    _reject_symlink(path, "output")
    try:
        from safetensors.torch import save_file as st_save_file
    except ImportError as exc:
        raise ImportError("Saving .safetensors requires optional package 'safetensors'.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    os.close(fd)
    try:
        st_save_file(clean, tmp_name, metadata=dict(metadata or {"format": "pt"}))
        with open(tmp_name, "rb") as fh:
            _apply_umask_mode(fh.fileno())
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
def _resolve_shard_path(root: Path, shard_name: str) -> Path:
    if not shard_name or "\x00" in shard_name:
        raise ValueError(f"Invalid shard name in weight_map: {shard_name!r}")
    rel = Path(shard_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe shard path in weight_map: {shard_name!r}")
    if rel.suffix != ".safetensors":
        raise ValueError(f"Non-.safetensors shard rejected in weight_map: {shard_name!r}")
    candidate = root / rel
    _reject_symlink(candidate, "shard")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Shard path escapes checkpoint directory: {shard_name!r}")
    return resolved
def load_state_dict_source(
    source: Mapping[str, torch.Tensor] | str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> dict[str, torch.Tensor]:
    """Load a tensor dict from a mapping, `.safetensors`/`.pt` file, or sharded directory."""
    if isinstance(source, Mapping):
        return {str(k): v for k, v in source.items() if isinstance(v, torch.Tensor)}
    p = Path(source)
    _reject_symlink(p, "input")
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    if p.is_dir():
        root = p.resolve(strict=True)
        idx_path = root / "model.safetensors.index.json"
        if idx_path.is_file():
            _reject_symlink(idx_path, "index")
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map", {})
            if not isinstance(weight_map, Mapping):
                raise ValueError(f"Invalid weight_map in {idx_path}")
            out: dict[str, torch.Tensor] = {}
            for shard_name in sorted(set(str(v) for v in weight_map.values())):
                shard_p = _resolve_shard_path(root, shard_name)
                out.update(_load_safetensors_file(shard_p))
            return out
        st_path = root / "model.safetensors"
        if st_path.is_file():
            return _load_safetensors_file(st_path)
        pt_path = root / "model.pt"
        if pt_path.is_file():
            obj = _load_pt_safe(pt_path, allow_unsafe_pickle=allow_unsafe_pickle)
            if isinstance(obj, Mapping):
                return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}
        raise FileNotFoundError(f"No model.safetensors / index.json / model.pt found in {p}")
    if p.suffix == ".safetensors":
        return _load_safetensors_file(p)
    obj = _load_pt_safe(p, allow_unsafe_pickle=allow_unsafe_pickle)
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items() if isinstance(v, torch.Tensor)}
    raise TypeError(f"Expected mapping state_dict in {p}, got {type(obj).__name__}")
def _matches_targets(key: str, target_modules: Sequence[str] | None) -> bool:
    if not target_modules:
        return True
    mod_name = strip_weight_suffix(key)
    leaf = mod_name.rsplit(".", 1)[-1]
    for pat in target_modules:
        if pat == "all-linear" or mod_name == pat or leaf == pat or mod_name.endswith(f".{pat}"):
            return True
    return False
def _save_tensor_bundle(
    tensors: dict[str, torch.Tensor],
    out_path: Path,
    metadata: dict[str, str],
) -> Path:
    if out_path.suffix == ".pt":
        clean = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        payload = {
            _PT_TENSORS_KEY: clean,
            _PT_METADATA_KEY: {str(k): str(v) for k, v in metadata.items()},
        }
        _atomic_torch_save(payload, out_path)
        return out_path
    _save_safetensors_file(tensors, out_path, metadata=metadata)
    return out_path
def _load_tensor_bundle(
    path: Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    _reject_symlink(path, "input")
    if path.suffix == ".pt":
        raw = _load_pt_safe(path, allow_unsafe_pickle=allow_unsafe_pickle)
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected mapping in {path}, got {type(raw).__name__}")
        if _PT_TENSORS_KEY in raw and _PT_METADATA_KEY in raw:
            t_map = raw[_PT_TENSORS_KEY]
            m_map = raw[_PT_METADATA_KEY]
            if isinstance(t_map, Mapping) and isinstance(m_map, Mapping):
                return (
                    {str(k): v for k, v in t_map.items() if isinstance(v, torch.Tensor)},
                    {str(k): str(v) for k, v in m_map.items()},
                )
        return {str(k): v for k, v in raw.items() if isinstance(v, torch.Tensor)}, {}
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("Loading .safetensors requires optional package 'safetensors'.") from exc
    with safe_open(str(path), framework="pt", device="cpu") as f:
        md = dict(f.metadata() or {})
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    return tensors, md
def _aggregate_energy_metrics(
    entries: Sequence[tuple[str, float, float, float, float]],
    *,
    layer_stats: Mapping[str, Mapping[str, Any]] | None = None,
    warn_energy_threshold: float = 0.85,
) -> dict[str, Any]:
    """Compute Frobenius-squared weighted global energy and worst-layer spectrum diagnostics."""
    if not entries:
        return {
            "global_energy_captured": 1.0,
            "rho_r_global": 1.0,
            "eps_r_global": 0.0,
            "rho_r_min": 1.0,
            "rho_r_p10": 1.0,
            "rho_r_median": 1.0,
            "min_layer_energy_captured": 1.0,
            "min_layer_energy_key": "",
            "worst_layers_top5": [],
            "energy_severity": "PASS",
        }
    min_key, min_cap, _, _, _ = min(entries, key=lambda item: (item[1], item[0]))
    all_finite_sq = all(math.isfinite(ke) and math.isfinite(te) for _, _, ke, te, _ in entries)
    sum_te = sum(te for _, _, _, te, _ in entries)
    if all_finite_sq and sum_te > 0.0 and math.isfinite(sum_te):
        global_e = min(1.0, max(0.0, sum(ke for _, _, ke, _, _ in entries) / sum_te))
    else:
        if any(not math.isfinite(fn) for _, _, _, _, fn in entries):
            weights = [1.0 if not math.isfinite(fn) else 0.0 for _, _, _, _, fn in entries]
            w_sum = sum(weights)
            global_e = (
                min(
                    1.0,
                    max(
                        0.0,
                        sum(w * ec for w, (_, ec, _, _, _) in zip(weights, entries, strict=True))
                        / w_sum,
                    ),
                )
                if w_sum > 0.0
                else 1.0
            )
        else:
            max_fro = max(fn for _, _, _, _, fn in entries)
            if max_fro == 0.0:
                global_e = 1.0
            else:
                weights = [(fn / max_fro) ** 2 for _, _, _, _, fn in entries]
                w_sum = sum(weights)
                global_e = (
                    min(
                        1.0,
                        max(
                            0.0,
                            sum(
                                w * ec for w, (_, ec, _, _, _) in zip(weights, entries, strict=True)
                            )
                            / w_sum,
                        ),
                    )
                    if w_sum > 0.0
                    else 1.0
                )
    sorted_rhos = sorted(float(ec) for _, ec, _, _, _ in entries)
    n_e = len(sorted_rhos)
    p10 = sorted_rhos[min(n_e - 1, max(0, int(math.floor(0.10 * (n_e - 1)))))]
    med = sorted_rhos[n_e // 2] if (n_e % 2 == 1) else 0.5 * (sorted_rhos[n_e // 2 - 1] + sorted_rhos[n_e // 2])  # fmt: skip
    worst_5 = []
    for k, ec, _, _, _ in sorted(entries, key=lambda it: (it[1], it[0]))[:5]:
        ls = (layer_stats or {}).get(k, {})
        worst_5.append({
            "key": str(k),
            "rho_r": float(ec),
            "eps_r": float(ls.get("eps_r", math.sqrt(max(0.0, 1.0 - float(ec))))),
            "stable_rank": float(ls.get("stable_rank", 0.0)),
            "severity": str(ls.get("severity", classify_energy_severity(ec, warn_threshold=warn_energy_threshold))),
        })  # fmt: skip
    return {
        "global_energy_captured": float(global_e),
        "rho_r_global": float(global_e),
        "eps_r_global": math.sqrt(max(0.0, 1.0 - float(global_e))),
        "rho_r_min": float(min_cap),
        "rho_r_p10": float(p10),
        "rho_r_median": float(med),
        "min_layer_energy_captured": float(min_cap),
        "min_layer_energy_key": str(min_key),
        "worst_layers_top5": worst_5,
        "energy_severity": classify_energy_severity(global_e, warn_threshold=warn_energy_threshold),
    }
class _TensorSourceView:
    """Zero-copy streaming view over safetensors files/shards or an in-memory tensor mapping."""
    def __init__(self, key_to_handle: Mapping[str, Any], handles: Mapping[str, Any] | None) -> None:
        self._map = key_to_handle
        self._handles = handles
    def keys(self) -> list[str]:
        return list(self._map.keys())
    def __contains__(self, key: object) -> bool:
        return key in self._map
    def get_shape(self, key: str) -> tuple[int, ...]:
        if self._handles is None:
            return tuple(int(d) for d in self._map[key].shape)
        return tuple(int(d) for d in self._handles[self._map[key]].get_slice(key).get_shape())
    def get_tensor(self, key: str) -> torch.Tensor:
        if self._handles is None:
            return self._map[key]
        return self._handles[self._map[key]].get_tensor(key)
@contextlib.contextmanager
def _open_streaming_source(
    source: Mapping[str, torch.Tensor] | str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> Any:
    """Open safetensors lazily via `safe_open` (1 tensor at a time) to prevent Colab OOM."""
    if isinstance(source, Mapping):
        yield _TensorSourceView(
            {str(k): v for k, v in source.items() if isinstance(v, torch.Tensor)}, None
        )
        return
    p = Path(source)
    _reject_symlink(p, "input")
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")
    st_files: list[Path] = []
    if p.is_dir():
        root = p.resolve(strict=True)
        idx_path = root / "model.safetensors.index.json"
        if idx_path.is_file():
            _reject_symlink(idx_path, "index")
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map", {})
            if not isinstance(weight_map, Mapping):
                raise ValueError(f"Invalid weight_map in {idx_path}")
            st_files = [
                _resolve_shard_path(root, s) for s in sorted(set(map(str, weight_map.values())))
            ]
        elif (root / "model.safetensors").is_file():
            st_files = [root / "model.safetensors"]
    elif p.suffix == ".safetensors":
        st_files = [p]
    if not st_files:
        yield _TensorSourceView(
            load_state_dict_source(source, allow_unsafe_pickle=allow_unsafe_pickle), None
        )
        return
    from safetensors import safe_open
    with contextlib.ExitStack() as stack:
        handles: dict[str, Any] = {}
        key_map: dict[str, str] = {}
        for sf in st_files:
            _reject_symlink(sf, "safetensors shard")
            h = stack.enter_context(safe_open(str(sf), framework="pt", device="cpu"))
            tag = str(sf)
            handles[tag] = h
            for k in h.keys():
                key_map[str(k)] = tag
        yield _TensorSourceView(key_map, handles)
_ST_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.bool: "BOOL",
}
_ST_MMAP_ALIGN_BYTES: int = 16384
def _append_tensor_raw(
    fh: io.BufferedWriter,
    key: str,
    tensor: torch.Tensor,
    entries: dict[str, dict[str, Any]],
    offset: int,
) -> int:
    from .safetensors_stream import tensor_raw_bytes_view
    t = tensor.detach().cpu().contiguous()
    nbytes = int(t.numel() * t.element_size())
    if nbytes > 0:
        fh.write(tensor_raw_bytes_view(t))
    entries[key] = {
        "dtype": _ST_DTYPE_NAMES[t.dtype],
        "shape": [int(d) for d in t.shape],
        "data_offsets": [offset, offset + nbytes],
    }
    return offset + nbytes
def _finalize_aligned_safetensors(
    entries: dict[str, dict[str, Any]],
    metadata: dict[str, str],
    payload_p: Path,
    out_p: Path,
) -> int:
    _reject_symlink(out_p, "output")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr = json.dumps({"__metadata__": metadata, **entries}, separators=(",", ":")).encode("utf-8")
    pad = (-(8 + len(hdr))) % _ST_MMAP_ALIGN_BYTES
    hdr = hdr + (b" " * pad) if pad else hdr
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".tmp", dir=str(out_p.parent))
    try:
        with os.fdopen(fd, "wb") as dst, payload_p.open("rb") as src:
            dst.write(struct.pack("<Q", len(hdr)) + hdr)
            while chunk := src.read(8 * 1024 * 1024):
                dst.write(chunk)
            dst.flush()
            _apply_umask_mode(dst.fileno())
            os.fsync(dst.fileno())
        os.replace(tmp_name, out_p)
        _fsync_dir(out_p.parent)
        return out_p.stat().st_size
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
def _write_aligned_safetensors(
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str],
    out_p: Path,
) -> int:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fd, p_tmp = tempfile.mkstemp(prefix=f".{out_p.name}.", suffix=".pay", dir=str(out_p.parent))
    try:
        entries: dict[str, dict[str, Any]] = {}
        off = 0
        with os.fdopen(fd, "wb") as pf:
            for k in sorted(tensors):
                off = _append_tensor_raw(pf, k, tensors[k], entries, off)
        return _finalize_aligned_safetensors(entries, metadata, Path(p_tmp), out_p)
    finally:
        if os.path.exists(p_tmp):
            os.unlink(p_tmp)
def _hash_one_tensor_fp(key: str, tensor: torch.Tensor) -> str:
    t = tensor.detach().cpu().contiguous()
    h = hashlib.blake2b(digest_size=8)
    h.update(f"{key}|{t.dtype}|{tuple(int(d) for d in t.shape)}|".encode())
    if t.numel() > 0:
        u8 = t.view(-1).view(torch.uint8)
        h.update((ctypes.c_ubyte * int(u8.numel())).from_address(int(u8.data_ptr())))
    return f"{key}:{h.hexdigest()}"
