# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Bidirectional checkpoint migration CLI (`zipsr-convert`).

Subcommands:
  - `from-adamw`:    Convert standard `torch.optim.AdamW` state_dict -> ZipSR Schema v2.
  - `from-bnb`:      Convert `bitsandbytes` 8-bit (`state1`/`state2`/`qmap1`/`qmap2`) -> ZipSR Schema v2 (pure PyTorch).
  - `from-torchao`:  Convert `torchao` `OptimState4bit` (live or dict) -> ZipSR Schema v2 (pure PyTorch).
  - `to-adamw`:      Dequantize ZipSR Schema v2 -> standard `torch.optim.AdamW` (optional `kahan_i8` fold).
  - `export-hf`:     Export HF sharded `safetensors` (or `.pt` fallback) with optional EMA / Kahan folding and zero custom keys.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

    from ..core.primitives import unwrap_local as _unwrap_local
    from ..core.state_subclass import ZipSRState4Bit
    from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_named_params
    from ..optim import SUPPORTED_MODES, ZIPSR_STATE_SCHEMA_VERSION
    from ..quant import (
        ADAMW4BIT_BLOCK_SIZE,
        ADAMW4BIT_MIN_NUMEL,
        DEFAULT_PHILOX_ROUNDS,
        DYN4_LEVELS_TUPLE,
        FP32_MAX,
        GUARDED_ABSMAX_EPS,
        NF4_LEVELS_TUPLE,
        _bracket_lo_15,
        bf16_half_ulp_f32,
        dequantize_table_block128,
        make_codebook_tensor,
        pack_uint4,
        quantize_nf4_block128,
    )
else:
    torch: Any = None
    dist: Any = None
    _unwrap_local: Any = None
    ZipSRState4Bit: Any = None
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: Any = None
    split_zipsr_named_params: Any = None
    SUPPORTED_MODES: Any = None
    ZIPSR_STATE_SCHEMA_VERSION: Any = None
    ADAMW4BIT_BLOCK_SIZE: Any = 128
    ADAMW4BIT_MIN_NUMEL: Any = 4096
    DEFAULT_PHILOX_ROUNDS: Any = 7
    DYN4_LEVELS_TUPLE: Any = None
    FP32_MAX: Any = None
    GUARDED_ABSMAX_EPS: Any = None
    NF4_LEVELS_TUPLE: Any = None
    _bracket_lo_15: Any = None
    bf16_half_ulp_f32: Any = None
    dequantize_table_block128: Any = None
    make_codebook_tensor: Any = None
    pack_uint4: Any = None
    quantize_nf4_block128: Any = None

_CLI_SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)
_CLI_DEFAULT_BLOCK_SIZE: int = 128
_CLI_DEFAULT_MIN_NUMEL: int = 4096
_CLI_DEFAULT_PHILOX_ROUNDS: int = 7
_TORCH_LOADED: bool = False
_LAZY_TORCH_EXPORTS: dict[str, Any] = {}


def _ensure_torch() -> None:
    """Lazily import PyTorch & torch-coupled helpers so `--help` needs zero `torch` (`RT3-08`)."""
    global _TORCH_LOADED
    if _TORCH_LOADED:
        return
    import torch as _torch
    import torch.distributed as _dist

    from ..core.primitives import unwrap_local as _unwrap_local
    from ..core.state_subclass import ZipSRState4Bit as _ZipSRState4Bit
    from ..grouping import (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS as _DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    )
    from ..grouping import split_zipsr_named_params as _split_zipsr_named_params
    from ..optim import SUPPORTED_MODES as _SUPPORTED_MODES
    from ..optim import ZIPSR_STATE_SCHEMA_VERSION as _ZIPSR_STATE_SCHEMA_VERSION
    from ..quant import (
        ADAMW4BIT_BLOCK_SIZE as _ADAMW4BIT_BLOCK_SIZE,
    )
    from ..quant import (
        ADAMW4BIT_MIN_NUMEL as _ADAMW4BIT_MIN_NUMEL,
    )
    from ..quant import (
        DEFAULT_PHILOX_ROUNDS as _DEFAULT_PHILOX_ROUNDS,
    )
    from ..quant import (
        DYN4_LEVELS_TUPLE as _DYN4_LEVELS_TUPLE,
    )
    from ..quant import (
        FP32_MAX as _FP32_MAX,
    )
    from ..quant import (
        GUARDED_ABSMAX_EPS as _GUARDED_ABSMAX_EPS,
    )
    from ..quant import (
        NF4_LEVELS_TUPLE as _NF4_LEVELS_TUPLE,
    )
    from ..quant import (
        _bracket_lo_15 as _b_lo_15,
    )
    from ..quant import (
        bf16_half_ulp_f32 as _bf16_half_ulp_f32,
    )
    from ..quant import (
        dequantize_table_block128 as _dequantize_table_block128,
    )
    from ..quant import (
        make_codebook_tensor as _make_codebook_tensor,
    )
    from ..quant import (
        pack_uint4 as _pack_uint4,
    )
    from ..quant import (
        quantize_nf4_block128 as _quantize_nf4_block128,
    )

    _loaded = {
        "torch": _torch,
        "dist": _dist,
        "_unwrap_local": _unwrap_local,
        "ZipSRState4Bit": _ZipSRState4Bit,
        "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS": _DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        "split_zipsr_named_params": _split_zipsr_named_params,
        "SUPPORTED_MODES": _SUPPORTED_MODES,
        "ZIPSR_STATE_SCHEMA_VERSION": _ZIPSR_STATE_SCHEMA_VERSION,
        "ADAMW4BIT_BLOCK_SIZE": _ADAMW4BIT_BLOCK_SIZE,
        "ADAMW4BIT_MIN_NUMEL": _ADAMW4BIT_MIN_NUMEL,
        "DEFAULT_PHILOX_ROUNDS": _DEFAULT_PHILOX_ROUNDS,
        "DYN4_LEVELS_TUPLE": _DYN4_LEVELS_TUPLE,
        "FP32_MAX": _FP32_MAX,
        "GUARDED_ABSMAX_EPS": _GUARDED_ABSMAX_EPS,
        "NF4_LEVELS_TUPLE": _NF4_LEVELS_TUPLE,
        "_bracket_lo_15": _b_lo_15,
        "bf16_half_ulp_f32": _bf16_half_ulp_f32,
        "dequantize_table_block128": _dequantize_table_block128,
        "make_codebook_tensor": _make_codebook_tensor,
        "pack_uint4": _pack_uint4,
        "quantize_nf4_block128": _quantize_nf4_block128,
    }
    _LAZY_TORCH_EXPORTS.update(_loaded)
    globals().update(_loaded)
    _TORCH_LOADED = True


def _ensure_torch_into(ns: dict[str, Any]) -> None:
    _ensure_torch()
    ns.update(_LAZY_TORCH_EXPORTS)


def _reject_symlink(path: Path, role: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {role} path: {path}")


def _atomic_write_text(path: Path, text: str) -> None:
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_torch_save(obj: Any, path: Path) -> None:
    _ensure_torch()
    _reject_symlink(path, "output")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


FORBIDDEN_HF_KEY_SUBSTRINGS: tuple[str, ...] = (
    "zipsr_",
    "kahan_i8",
    "m_q",
    "v_q",
    "m_scale",
    "v_scale",
    "expert_steps",
    "ema_grad_norm",
)

_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)?\s*$", re.IGNORECASE)
_UNIT_MULT: dict[str, int] = {
    "": 1,
    "B": 1,
    "KB": 1000,
    "KIB": 1024,
    "MB": 1000**2,
    "MIB": 1024**2,
    "GB": 1000**3,
    "GIB": 1024**3,
    "TB": 1000**4,
    "TIB": 1024**4,
}


def _parse_size_bytes(spec: str | int) -> int:
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"max_shard_size must be positive, got {spec}")
        return spec
    m = _SIZE_RE.match(str(spec))
    if not m:
        raise ValueError(
            f"Cannot parse --max-shard-size={spec!r} (e.g. '5GB', '512MiB', '1048576')"
        )
    val = float(m.group(1))
    unit = (m.group(2) or "B").upper()
    out = int(val * _UNIT_MULT[unit])
    if out <= 0:
        raise ValueError(f"max_shard_size must be positive, got {spec!r}")
    return out


def _extract_step_int(val: Any) -> int:
    _ensure_torch()
    if val is None:
        return 0
    if isinstance(val, torch.Tensor):
        v_loc = _unwrap_local(val).detach().cpu()
        return (
            int(v_loc.reshape(()).item())
            if v_loc.numel() == 1
            else int(v_loc.reshape(-1)[0].item())
        )
    return int(val)


_KNOWN_STATE_LEAVES: tuple[str, ...] = (
    ".ema_world_size",
    ".ema_grad_norm",
    ".ema_norm_step",
    ".expert_steps",
    ".expert_numel",
    ".param_shape",
    ".m_scale_i8",
    ".exp_avg_sq",
    ".kahan_i8",
    ".exp_avg",
    ".m_scale",
    ".v_scale",
    ".m_q_i8",
    ".v_row",
    ".step",
    ".m_q",
    ".v_q",
)

_KNOWN_BUFFER_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "inv_freq",
        "freqs_cis",
        "causal_mask",
        "attn_mask",
        "position_ids",
        "running_mean",
        "running_var",
        "num_batches_tracked",
        "sin_cached",
        "cos_cached",
    }
)


def _merge_dcp_sidecar(loaded: dict[str, Any], sidecar: dict[str, Any]) -> dict[str, Any]:
    """Merge non-tensor metadata from `zipsr_convert_meta.json` back into a DCP state_dict."""
    out = dict(loaded)
    if "zipsr_meta" in sidecar and "zipsr_meta" not in out:
        out["zipsr_meta"] = sidecar["zipsr_meta"]
    if "param_groups" in sidecar and isinstance(sidecar["param_groups"], list):
        out["param_groups"] = sidecar["param_groups"]
    raw_state = out.get("state")
    sc_state = sidecar.get("state")
    if isinstance(raw_state, dict):
        norm_state: dict[Any, Any] = {}
        for k, v in raw_state.items():
            nk: Any = int(k) if (isinstance(k, str) and k.isdigit()) else k
            norm_state[nk] = v
        out["state"] = norm_state
    else:
        out["state"] = {}
    if isinstance(sc_state, dict):
        for sk, sv in sc_state.items():
            nk = int(sk) if (isinstance(sk, str) and sk.isdigit()) else sk
            entry = out["state"].setdefault(nk, {})
            if isinstance(entry, dict) and isinstance(sv, dict):
                for ek, ev in sv.items():
                    if ek not in entry:
                        entry[ek] = (
                            tuple(ev) if (ek == "param_shape" and isinstance(ev, list)) else ev
                        )
    return out


def _load_obj(
    path: str | Path,
    *,
    fmt: str = "auto",
    allow_unsafe_pickle: bool = False,
) -> Any:
    _ensure_torch()
    p = Path(path)
    _reject_symlink(p, "input")
    use_fmt = fmt
    if use_fmt == "auto":
        use_fmt = "dcp" if p.is_dir() else "pt"
    if use_fmt == "dcp":
        import torch.distributed.checkpoint as dcp

        # Load metadata first to materialize an empty template for dcp.load.
        reader = dcp.FileSystemReader(str(p))
        meta = reader.read_metadata()
        no_dist = not (dist.is_available() and dist.is_initialized())
        sd_template: dict[str, Any] = {}
        for fqn, item in meta.state_dict_metadata.items():
            if hasattr(item, "size") and hasattr(item, "properties"):
                sd_template[fqn] = torch.empty(
                    tuple(item.size),
                    dtype=item.properties.dtype,
                    device="cpu",
                )
        dcp.load(sd_template, storage_reader=reader, no_dist=no_dist)
        rebuilt = _unflatten_dcp_dict(sd_template)
        sidecar_path = p / "zipsr_convert_meta.json"
        if sidecar_path.is_file():
            _reject_symlink(sidecar_path, "sidecar")
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(sidecar, dict):
                rebuilt = _merge_dcp_sidecar(rebuilt, sidecar)
        return rebuilt
    # P0-1: fail closed on weights_only=True; require explicit allow_unsafe_pickle opt-in.
    if allow_unsafe_pickle:
        warnings.warn(
            f"Loading {p} with weights_only=False because --allow-unsafe-pickle was explicitly "
            "requested. Only load checkpoints from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        return torch.load(str(p), map_location="cpu", weights_only=False)  # nosec B614 -- explicit allow_unsafe_pickle opt-in
    safe_ctx = getattr(torch.serialization, "safe_globals", None)
    try:
        get_sg = getattr(torch.serialization, "get_safe_globals", None)
        already_safe = callable(get_sg) and ZipSRState4Bit in get_sg()
        if not already_safe and callable(safe_ctx):
            with safe_ctx([ZipSRState4Bit]):
                return torch.load(str(p), map_location="cpu", weights_only=True)
        return torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Refused unsafe pickle load for {p} under weights_only=True: {exc}. "
            "Pass --allow-unsafe-pickle only for trusted checkpoints."
        ) from exc


def _unflatten_dcp_dict(flat: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct nested dicts from dotted DCP keys without splitting dotted parameter FQNs."""
    if not any("." in k for k in flat):
        return flat
    root: dict[str, Any] = {}
    for k, v in flat.items():
        if k.startswith("state."):
            rest = k[len("state.") :]
            matched_leaf: str | None = None
            for suf in _KNOWN_STATE_LEAVES:
                if rest.endswith(suf):
                    matched_leaf = suf
                    break
            if matched_leaf is not None:
                pid_raw = rest[: -len(matched_leaf)]
                leaf_name = matched_leaf[1:]
                pid_key: Any = int(pid_raw) if pid_raw.isdigit() else pid_raw
                st_map = root.setdefault("state", {})
                if not isinstance(st_map, dict):
                    st_map = {}
                    root["state"] = st_map
                st_entry = st_map.setdefault(pid_key, {})
                if isinstance(st_entry, dict):
                    st_entry[leaf_name] = v
                continue
        parts = k.split(".")
        cur: dict[str, Any] = root
        for seg in parts[:-1]:
            if seg not in cur or not isinstance(cur[seg], dict):
                cur[seg] = {}
            cur = cur[seg]
        cur[parts[-1]] = v
    return root


def _flatten_for_dcp(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten_for_dcp(v, key))
            elif isinstance(v, torch.Tensor):
                out[key] = v.detach().cpu().contiguous()
            elif isinstance(v, list):
                for idx, elem in enumerate(v):
                    out.update(_flatten_for_dcp(elem, f"{key}.{idx}"))
    elif isinstance(obj, torch.Tensor):
        out[prefix] = obj.detach().cpu().contiguous()
    return out


def _save_obj(obj: Any, path: str | Path, *, fmt: str = "pt") -> None:
    _ensure_torch()
    p = Path(path)
    _reject_symlink(p, "output")
    if fmt == "dcp":
        import torch.distributed.checkpoint as dcp

        p.mkdir(parents=True, exist_ok=True)
        no_dist = not (dist.is_available() and dist.is_initialized())
        # Save tensors via DCP and sidecar non-tensor metadata JSON for exact roundtrip.
        flat_tensors = _flatten_for_dcp(obj)
        dcp.save(
            flat_tensors,
            storage_writer=dcp.FileSystemWriter(str(p)),
            no_dist=no_dist,
        )
        sidecar = _strip_tensors_for_json(obj)
        _atomic_write_text(p / "zipsr_convert_meta.json", json.dumps(sidecar, indent=2))
        return
    _atomic_torch_save(obj, p)


def _strip_tensors_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_tensors_for_json(v)
            for k, v in obj.items()
            if not isinstance(v, torch.Tensor)
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_tensors_for_json(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _dedup_tied_weights(
    tensors: dict[str, torch.Tensor],
    tie_mode: str,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    if tie_mode == "false":
        return {k: v.clone() for k, v in tensors.items()}, []
    kept: dict[str, torch.Tensor] = {}
    seen_ptrs: dict[int, str] = {}
    dropped: list[str] = []
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            continue
        ptr = int(t.untyped_storage().data_ptr()) + int(t.storage_offset() * t.element_size())
        if ptr in seen_ptrs:
            owner = seen_ptrs[ptr]
            if tie_mode == "true" or "lm_head" in name or "embed" in owner:
                dropped.append(f"{name}=={owner}")
                continue
        seen_ptrs[ptr] = name
        kept[name] = t
    return kept, dropped
