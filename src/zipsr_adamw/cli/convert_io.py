# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Bidirectional checkpoint migration CLI (`zipsr-convert`)."""
from __future__ import annotations
import argparse
import json
import math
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
    from ..quant import DYN4_LEVELS_TUPLE, FP32_MAX, GUARDED_ABSMAX_EPS, NF4_LEVELS_TUPLE, _bracket_lo_15, bf16_half_ulp_f32, dequantize_table_block128, make_codebook_tensor, pack_uint4, quantize_nf4_block128
    from ..sync.checkpoint_io import _validate_safe_path
else:
    torch = dist = _unwrap_local = ZipSRState4Bit = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS = None
    split_zipsr_named_params = SUPPORTED_MODES = ZIPSR_STATE_SCHEMA_VERSION = _validate_safe_path = None
    ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL, DEFAULT_PHILOX_ROUNDS = 128, 4096, 7
    DYN4_LEVELS_TUPLE = FP32_MAX = GUARDED_ABSMAX_EPS = NF4_LEVELS_TUPLE = None
    _bracket_lo_15 = bf16_half_ulp_f32 = dequantize_table_block128 = make_codebook_tensor = pack_uint4 = quantize_nf4_block128 = None
_CLI_SUPPORTED_MODES: tuple[str, ...] = ("fp32_master", "bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050")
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
    from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS as _DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_named_params as _split_zipsr_named_params
    from ..optim import SUPPORTED_MODES as _SUPPORTED_MODES, ZIPSR_STATE_SCHEMA_VERSION as _ZIPSR_STATE_SCHEMA_VERSION
    from ..quant import (
        ADAMW4BIT_BLOCK_SIZE as _ADAMW4BIT_BLOCK_SIZE, ADAMW4BIT_MIN_NUMEL as _ADAMW4BIT_MIN_NUMEL, DEFAULT_PHILOX_ROUNDS as _DEFAULT_PHILOX_ROUNDS, DYN4_LEVELS_TUPLE as _DYN4_LEVELS_TUPLE, FP32_MAX as _FP32_MAX, GUARDED_ABSMAX_EPS as _GUARDED_ABSMAX_EPS, NF4_LEVELS_TUPLE as _NF4_LEVELS_TUPLE, _bracket_lo_15 as _b_lo_15, bf16_half_ulp_f32 as _bf16_half_ulp_f32, dequantize_table_block128 as _dequantize_table_block128, make_codebook_tensor as _make_codebook_tensor, pack_uint4 as _pack_uint4, quantize_nf4_block128 as _quantize_nf4_block128,
    )
    from ..sync.checkpoint_io import _validate_safe_path as _sync_validate_safe_path
    _loaded = {"torch": _torch, "dist": _dist, "_unwrap_local": _unwrap_local, "ZipSRState4Bit": _ZipSRState4Bit, "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS": _DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, "split_zipsr_named_params": _split_zipsr_named_params, "SUPPORTED_MODES": _SUPPORTED_MODES, "ZIPSR_STATE_SCHEMA_VERSION": _ZIPSR_STATE_SCHEMA_VERSION, "ADAMW4BIT_BLOCK_SIZE": _ADAMW4BIT_BLOCK_SIZE, "ADAMW4BIT_MIN_NUMEL": _ADAMW4BIT_MIN_NUMEL, "DEFAULT_PHILOX_ROUNDS": _DEFAULT_PHILOX_ROUNDS, "DYN4_LEVELS_TUPLE": _DYN4_LEVELS_TUPLE, "FP32_MAX": _FP32_MAX, "GUARDED_ABSMAX_EPS": _GUARDED_ABSMAX_EPS, "NF4_LEVELS_TUPLE": _NF4_LEVELS_TUPLE, "_bracket_lo_15": _b_lo_15, "bf16_half_ulp_f32": _bf16_half_ulp_f32, "dequantize_table_block128": _dequantize_table_block128, "make_codebook_tensor": _make_codebook_tensor, "pack_uint4": _pack_uint4, "quantize_nf4_block128": _quantize_nf4_block128, "_validate_safe_path": _sync_validate_safe_path}
    _LAZY_TORCH_EXPORTS.update(_loaded)
    globals().update(_loaded)
    _TORCH_LOADED = True
def _ensure_torch_into(ns: dict[str, Any]) -> None:
    _ensure_torch()
    ns.update(_LAZY_TORCH_EXPORTS)
def _reject_symlink(path: Path, role: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink {role} path: {path}")
def _safe_path(path: str | Path, role: str) -> Path:
    _ensure_torch()
    return _validate_safe_path(Path(path), role)
def _atomic_write_text(path: Path, text: str) -> None:
    path = _safe_path(path, "output")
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
    path = _safe_path(path, "output")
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
FORBIDDEN_HF_KEY_SUBSTRINGS: tuple[str, ...] = ("zipsr_", "kahan_i8", "m_q", "v_q", "m_scale", "v_scale", "expert_steps", "ema_grad_norm")
_SIZE_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)?\s*$", re.IGNORECASE)
_UNIT_MULT: dict[str, int] = {"": 1, "B": 1, "KB": 1000, "KIB": 1024, "MB": 1000**2, "MIB": 1024**2, "GB": 1000**3, "GIB": 1024**3, "TB": 1000**4, "TIB": 1024**4}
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
_KNOWN_STATE_LEAVES: tuple[str, ...] = (".ema_world_size", ".ema_grad_norm", ".ema_norm_step", ".expert_steps", ".expert_numel", ".param_shape", ".m_scale_i8", ".exp_avg_sq", ".kahan_i8", ".exp_avg", ".m_scale", ".v_scale", ".m_q_i8", ".v_row", ".step", ".m_q", ".v_q")
_KNOWN_BUFFER_LEAF_NAMES: frozenset[str] = frozenset({"inv_freq", "freqs_cis", "causal_mask", "attn_mask", "position_ids", "running_mean", "running_var", "num_batches_tracked", "sin_cached", "cos_cached"})
def _norm_pid_key(k: Any) -> Any:
    return int(k) if (isinstance(k, str) and k.isdigit()) else k
def _merge_sidecar_state(state: dict[Any, Any], sc_state: dict[str, Any]) -> None:
    for sk, sv in sc_state.items():
        entry = state.setdefault(_norm_pid_key(sk), {})
        if not (isinstance(entry, dict) and isinstance(sv, dict)):
            continue
        for ek, ev in sv.items():
            if ek not in entry:
                entry[ek] = tuple(ev) if (ek == "param_shape" and isinstance(ev, list)) else ev
def _merge_dcp_sidecar(loaded: dict[str, Any], sidecar: dict[str, Any]) -> dict[str, Any]:
    """Merge non-tensor metadata from `zipsr_convert_meta.json` back into a DCP state_dict."""
    out = dict(loaded)
    if "zipsr_meta" in sidecar and "zipsr_meta" not in out:
        out["zipsr_meta"] = sidecar["zipsr_meta"]
    if isinstance(sidecar.get("param_groups"), list):
        out["param_groups"] = sidecar["param_groups"]
    raw_state = out.get("state")
    out["state"] = {_norm_pid_key(k): v for k, v in raw_state.items()} if isinstance(raw_state, dict) else {}
    sc_state = sidecar.get("state")
    if isinstance(sc_state, dict):
        _merge_sidecar_state(out["state"], sc_state)
    return out
def _dcp_call_compat(fn: Any, sd: Any, **kw: Any) -> None:
    try:
        fn(sd, **kw)
    except TypeError:
        kw.pop("no_dist", None)
        fn(sd, **kw)
def _load_dcp_dir(p: Path) -> Any:
    import torch.distributed.checkpoint as dcp
    reader = dcp.FileSystemReader(str(p))
    meta = reader.read_metadata()
    no_dist = not (dist.is_available() and dist.is_initialized())
    sd_template = {fqn: torch.empty(tuple(it.size), dtype=it.properties.dtype, device="cpu") for fqn, it in meta.state_dict_metadata.items() if hasattr(it, "size") and hasattr(it, "properties")}
    _dcp_call_compat(dcp.load, sd_template, storage_reader=reader, no_dist=no_dist)
    rebuilt = _unflatten_dcp_dict(sd_template)
    sc_path = p / "zipsr_convert_meta.json"
    if sc_path.is_file():
        sc_path = _safe_path(sc_path, "sidecar")
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        if isinstance(sc, dict):
            return _merge_dcp_sidecar(rebuilt, sc)
    return rebuilt
def _load_pt_safe(p: Path, allow_unsafe_pickle: bool) -> Any:
    if allow_unsafe_pickle:
        warnings.warn(f"Loading {p} with weights_only=False because --allow-unsafe-pickle was explicitly requested. Only load checkpoints from trusted sources.", UserWarning, stacklevel=3)
        return torch.load(str(p), map_location="cpu", weights_only=False)  # nosec B614 -- explicit opt-in
    safe_ctx = getattr(torch.serialization, "safe_globals", None)
    get_sg = getattr(torch.serialization, "get_safe_globals", None)
    try:
        already_safe = callable(get_sg) and ZipSRState4Bit in get_sg()
        if not already_safe and callable(safe_ctx):
            with safe_ctx([ZipSRState4Bit]):
                return torch.load(str(p), map_location="cpu", weights_only=True)
        return torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Refused unsafe pickle load for {p} under weights_only=True: {exc}. Pass --allow-unsafe-pickle only for trusted checkpoints.") from exc
def _load_obj(path: str | Path, *, fmt: str = "auto", allow_unsafe_pickle: bool = False) -> Any:
    _ensure_torch()
    p = _safe_path(path, "input")
    use_fmt = ("dcp" if p.is_dir() else "pt") if fmt == "auto" else fmt
    return _load_dcp_dir(p) if use_fmt == "dcp" else _load_pt_safe(p, allow_unsafe_pickle)
def _match_state_leaf(rest: str) -> str | None:
    return next((suf for suf in _KNOWN_STATE_LEAVES if rest.endswith(suf)), None)
def _insert_dotted_key(root: dict[str, Any], k: str, v: Any) -> None:
    parts = k.split(".")
    cur: dict[str, Any] = root
    for seg in parts[:-1]:
        nxt = cur.get(seg)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[seg] = nxt
        cur = nxt
    cur[parts[-1]] = v
def _unflatten_dcp_dict(flat: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct nested dicts from dotted DCP keys without splitting dotted parameter FQNs."""
    if not any("." in k for k in flat):
        return flat
    root: dict[str, Any] = {}
    for k, v in flat.items():
        leaf = _match_state_leaf(k[6:]) if k.startswith("state.") else None
        if leaf is None:
            _insert_dotted_key(root, k, v)
            continue
        pid_key = _norm_pid_key(k[6 : -len(leaf)])
        st_map = root.get("state")
        if not isinstance(st_map, dict):
            st_map = {}
            root["state"] = st_map
        st_entry = st_map.setdefault(pid_key, {})
        if isinstance(st_entry, dict):
            st_entry[leaf[1:]] = v
    return root
def _flatten_list_for_dcp(elems: list[Any], key: str, out: dict[str, Any]) -> None:
    for idx, elem in enumerate(elems):
        out.update(_flatten_for_dcp(elem, f"{key}.{idx}"))
def _flatten_for_dcp(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, torch.Tensor):
        return {prefix: obj.detach().cpu().contiguous()}
    if not isinstance(obj, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_for_dcp(v, key))
        elif isinstance(v, torch.Tensor):
            out[key] = v.detach().cpu().contiguous()
        elif isinstance(v, list):
            _flatten_list_for_dcp(v, key, out)
    return out
def _save_obj(obj: Any, path: str | Path, *, fmt: str = "pt") -> None:
    _ensure_torch()
    p = _safe_path(path, "output")
    if fmt == "dcp":
        import torch.distributed.checkpoint as dcp
        p.mkdir(parents=True, exist_ok=True)
        no_dist = not (dist.is_available() and dist.is_initialized())
        # Save tensors via DCP and sidecar non-tensor metadata JSON for exact roundtrip.
        flat_tensors = _flatten_for_dcp(obj)
        _dcp_call_compat(dcp.save, flat_tensors, storage_writer=dcp.FileSystemWriter(str(p)), no_dist=no_dist)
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
def _dyn4_pad_and_scale(flat: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    n_blk = (flat.numel() + block_size - 1) // block_size
    pad = n_blk * block_size - flat.numel()
    blocks = (torch.nn.functional.pad(flat, (0, pad)) if pad else flat).view(n_blk, block_size)
    scale = torch.clamp(blocks.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    return blocks, scale
def _dyn4_choose_sqrt_codes(blocks: torch.Tensor, scale: torch.Tensor, step: int, beta2: float, eps: float) -> torch.Tensor:
    sc_col = scale.view(-1, 1)
    lo = _bracket_lo_15(torch.clamp(blocks / sc_col, 0.0, 1.0), DYN4_LEVELS_TUPLE)
    hi = torch.clamp(lo + 1, max=15)
    tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, blocks.device)
    inv_sqrt_bc2 = 1.0 / math.sqrt(max((1.0 - float(beta2) ** max(1, int(step))) if step >= 1 else 1.0, 1e-30))
    eps_f = float(eps)
    p_v = 1.0 / (torch.sqrt(blocks) * inv_sqrt_bc2 + eps_f)
    p_lo = 1.0 / (torch.sqrt(torch.clamp(tbl[lo] * sc_col, min=0.0)) * inv_sqrt_bc2 + eps_f)
    p_hi = 1.0 / (torch.sqrt(torch.clamp(tbl[hi] * sc_col, min=0.0)) * inv_sqrt_bc2 + eps_f)
    return torch.where((p_hi - p_v).abs() < (p_lo - p_v).abs(), hi, lo).to(dtype=torch.uint8) & 0x0F
def _quantize_dyn4_sqrt_rtn_block(v_f32: torch.Tensor, *, step: int, beta2: float = 0.999, eps: float = 1e-8, block_size: int = _CLI_DEFAULT_BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic sqrt-preconditioner-domain Dyn4 RTN quantization (`v >= 0.0`)."""
    _ensure_torch()
    flat = torch.clamp(v_f32.reshape(-1).to(dtype=torch.float32), min=0.0)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.float32)
    blocks, scale = _dyn4_pad_and_scale(flat, block_size)
    return pack_uint4(_dyn4_choose_sqrt_codes(blocks, scale, step, beta2, eps)), scale.contiguous()
def _dequant_plain_entry(st: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    ea, es = _unwrap_local(st["exp_avg"]), _unwrap_local(st["exp_avg_sq"])
    m_f32 = ea.dequantize() if isinstance(ea, ZipSRState4Bit) else ea
    v_f32 = es.dequantize() if isinstance(es, ZipSRState4Bit) else es
    return m_f32.to(dtype=torch.float32).detach().cpu(), torch.clamp(v_f32.to(dtype=torch.float32).detach().cpu(), min=0.0)
def _dequant_rowv_entry(st: dict[str, Any], block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    v_row = _unwrap_local(st["v_row"]).detach().cpu().to(dtype=torch.float32)
    m_q_i8 = _unwrap_local(st["m_q_i8"]).detach().cpu()
    m_scale_i8 = _unwrap_local(st["m_scale_i8"]).detach().cpu().to(dtype=torch.float32)
    v_dim, d_dim = int(m_q_i8.shape[0]), int(m_q_i8.shape[1])
    scale_exp = m_scale_i8.repeat_interleave(block_size, dim=1)[:, :d_dim]
    if scale_exp.shape[1] < d_dim and int(m_scale_i8.shape[1]) > 0:
        raise ValueError(f"m_scale_i8 blocks ({int(m_scale_i8.shape[1])}*{block_size}) cannot cover embedding dim {d_dim}")
    return ((m_q_i8.to(dtype=torch.float32) / 127.0) * scale_exp).contiguous(), torch.clamp(v_row.reshape(v_dim, 1).expand(v_dim, d_dim).contiguous(), min=0.0)
def _resolve_entry_shape(raw_ps: Any, fallback_shape: tuple[int, ...] | None) -> tuple[int, ...] | None:
    ps_tup = tuple(int(d) for d in raw_ps) if raw_ps is not None else ()
    fb_tup = tuple(int(d) for d in fallback_shape) if fallback_shape is not None else ()
    if ps_tup and ps_tup != (0,):
        return ps_tup
    if fb_tup and fb_tup != (0,):
        return fb_tup
    if raw_ps is not None and ps_tup == (0,):
        raise ValueError("ZipSR state entry has sentinel param_shape=(0,) with no usable fallback shape; pass --model-state to recover the logical parameter shape.")
    return None
def _dequant_moe3d_entry(st: dict[str, Any], cbs: tuple[torch.Tensor, torch.Tensor], block_size: int, step: int, shape: tuple[int, ...] | None) -> tuple[torch.Tensor, torch.Tensor, int]:
    mq, ms = _unwrap_local(st["m_q"]).detach().cpu(), _unwrap_local(st["m_scale"]).detach().cpu()
    e_numel = int(st.get("expert_numel") or (int(mq.shape[1]) * block_size))
    if "expert_steps" in st:
        es = _unwrap_local(st["expert_steps"]).detach().cpu()
        step = int(es.reshape(-1)[0].item()) if step == 0 and es.numel() > 0 else step
    m_f32 = torch.stack([dequantize_table_block128(mq[e], ms[e], cbs[0], e_numel, block_size=block_size) for e in range(int(mq.shape[0]))], dim=0)
    vq, vs = _unwrap_local(st["v_q"]).detach().cpu(), _unwrap_local(st["v_scale"]).detach().cpu()
    v_f32 = torch.clamp(torch.stack([dequantize_table_block128(vq[e], vs[e], cbs[1], e_numel, block_size=block_size) for e in range(int(mq.shape[0]))], dim=0), min=0.0)
    return (m_f32.view(shape), v_f32.view(shape), step) if (shape is not None and math.prod(shape) == m_f32.numel()) else (m_f32, v_f32, step)
def _dequantize_zipsr_state_entry(st: dict[str, Any], *, block_size: int = _CLI_DEFAULT_BLOCK_SIZE, fallback_shape: tuple[int, ...] | None = None, m_codebook: str = "nf4") -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Dequantize one ZipSR optimizer state dict entry to `(m_f32, v_f32, step, kahan_i8)`."""
    _ensure_torch()
    step = _extract_step_int(st.get("step", 0))
    k_raw = st.get("kahan_i8")
    kahan_i8 = _unwrap_local(k_raw).detach().cpu() if isinstance(k_raw, torch.Tensor) else None
    if "exp_avg" in st and "exp_avg_sq" in st:
        m_f32, v_f32 = _dequant_plain_entry(st)
        return m_f32, v_f32, step, kahan_i8
    if "v_row" in st and "m_q_i8" in st and "m_scale_i8" in st:
        m_f32, v_f32 = _dequant_rowv_entry(st, block_size)
        return m_f32, v_f32, step, kahan_i8
    if "m_q" not in st or "v_q" not in st:
        raise KeyError(f"Unrecognized ZipSR state entry keys: {sorted(st.keys())}")
    shape = _resolve_entry_shape(st.get("param_shape"), fallback_shape)
    from ..kernels.backend import m_codebook_levels
    cbs = (make_codebook_tensor(m_codebook_levels(m_codebook), "cpu"), make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu"))
    mq = _unwrap_local(st["m_q"]).detach().cpu()
    if mq.ndim == 3:
        m_f32, v_f32, step = _dequant_moe3d_entry(st, cbs, block_size, step, shape)
        return m_f32, v_f32, step, kahan_i8
    numel = int(math.prod(shape)) if shape is not None else int(mq.numel() * 2)
    m_f32 = dequantize_table_block128(mq, _unwrap_local(st["m_scale"]).detach().cpu(), cbs[0], numel, block_size=block_size)
    v_f32 = torch.clamp(dequantize_table_block128(_unwrap_local(st["v_q"]).detach().cpu(), _unwrap_local(st["v_scale"]).detach().cpu(), cbs[1], numel, block_size=block_size), min=0.0)
    return (m_f32.view(shape), v_f32.view(shape), step, kahan_i8) if shape is not None else (m_f32, v_f32, step, kahan_i8)
def _filter_dedup_model_params(
    model_sd: dict[str, torch.Tensor],
) -> list[tuple[str, torch.Tensor]]:
    """Filter out likely non-parameter buffers and deduplicate tied weight aliases."""
    _ensure_torch()
    deduped, _dropped = _dedup_tied_weights(model_sd, "auto")
    out: list[tuple[str, torch.Tensor]] = []
    for name, t in deduped.items():
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf in _KNOWN_BUFFER_LEAF_NAMES:
            continue
        out.append((name, t))
    return out
def _state_entry_shape_hint(
    st: Any, meta_shape: Any = None
) -> tuple[tuple[int, ...] | None, int | None]:
    if not isinstance(st, dict):
        return None, None
    raw_ps = meta_shape if meta_shape is not None else st.get("param_shape")
    if raw_ps is not None:
        sh = tuple(int(d) for d in raw_ps)
        if sh and sh != (0,):
            return sh, int(math.prod(sh))
    for k in ("exp_avg", "state1"):
        t = st.get(k)
        if isinstance(t, ZipSRState4Bit):
            sh = tuple(int(d) for d in t._shape)
            return sh, int(math.prod(sh))
        if isinstance(t, torch.Tensor):
            tl = _unwrap_local(t)
            return tuple(int(d) for d in tl.shape), int(tl.numel())
    if "m_q" in st and isinstance(st["m_q"], torch.Tensor):
        mq = _unwrap_local(st["m_q"])
        if mq.ndim == 3 and "expert_numel" in st:
            return None, int(mq.shape[0]) * int(st["expert_numel"])
        return None, int(mq.numel() * 2)
    return None, None
def _find_matching_cand(
    cand_params: list[tuple[str, torch.Tensor]], used: set[int],
    sh_hint: tuple[int, ...] | None, numel_hint: int | None,
) -> int | None:
    for j, (_nm, mt) in enumerate(cand_params):
        if j in used:
            continue
        if (sh_hint is not None and tuple(int(d) for d in mt.shape) == sh_hint) or (sh_hint is None and numel_hint is not None and int(mt.numel()) == numel_hint):
            return j
    return None
def _flat_order_shapes_align(
    cand_params: list[tuple[str, torch.Tensor]], flat_order: list[tuple[Any, str]],
    opt_state: dict[Any, Any], meta_shapes: dict[Any, Any],
) -> bool:
    for (pid, _), (_nm, mt) in zip(flat_order, cand_params, strict=True):
        sh, numel = _state_entry_shape_hint(opt_state.get(pid), meta_shapes.get(str(pid), meta_shapes.get(pid)))
        if (sh is not None and tuple(int(d) for d in mt.shape) != sh) or (sh is None and numel is not None and int(mt.numel()) != numel):
            return False
    return True
def _greedy_match_flat_order(cand_params: list[tuple[str, torch.Tensor]], flat_order: list[tuple[Any, str]], opt_state: dict[Any, Any], meta_shapes: dict[Any, Any]) -> dict[Any, str]:
    matched: dict[Any, str] = {}
    used: set[int] = set()
    for pid, _ in flat_order:
        sh, numel = _state_entry_shape_hint(opt_state.get(pid), meta_shapes.get(str(pid), meta_shapes.get(pid)))
        found = None if (sh is None and numel is None) else _find_matching_cand(cand_params, used, sh, numel)
        if found is not None:
            matched[pid] = cand_params[found][0]
            used.add(found)
    return matched
def _match_model_names_to_flat_order(
    opt_sd: dict[str, Any], model_sd: dict[str, torch.Tensor], flat_order: list[tuple[Any, str]],
) -> dict[Any, str]:
    """Match optimizer pids to model_sd parameter names, skipping buffers & tied aliases."""
    cand_params = _filter_dedup_model_params(model_sd)
    opt_state, meta_shapes = (opt_sd.get("state") or {}), ((opt_sd.get("zipsr_meta") or {}).get("param_shapes") or {})
    if len(cand_params) == len(flat_order) and _flat_order_shapes_align(cand_params, flat_order, opt_state, meta_shapes):
        return {pid: nm for (pid, _), (nm, _t) in zip(flat_order, cand_params, strict=True)}
    if len(model_sd) == len(flat_order) and _flat_order_shapes_align(list(model_sd.items()), flat_order, opt_state, meta_shapes):
        return {pid: nm for (pid, _), (nm, _t) in zip(flat_order, model_sd.items(), strict=True)}
    return _greedy_match_flat_order(cand_params, flat_order, opt_state, meta_shapes)
def _seed_param_info(g: dict[str, Any], g_idx: int, name: str) -> dict[str, Any]:
    betas = tuple(float(b) for b in (g.get("betas") or (0.9, 0.999)))
    return {
        "name": name, "src_group_idx": g_idx, "lr": float(g.get("lr", 1e-3)),
        "weight_decay": float(g.get("weight_decay", 0.1)), "betas": betas,
        "eps": float(g.get("eps", 1e-8)), "fp32_state": bool(g.get("fp32_state", False)),
        "is_moe_grouped": bool(g.get("is_moe_grouped", False)),
        "cautious_exempt": bool(g.get("cautious_exempt", False)),
        "zipsr_emb": bool(g.get("zipsr_emb", False)),
        "zipsr_norm": bool(g.get("zipsr_norm", False)), "beta2": betas[1],
    }
def _stamp_pids(info: dict[Any, dict[str, Any]], pids: list[Any], grp: dict[str, Any], keys: tuple[str, ...]) -> None:
    for pid in pids:
        for k in keys:
            info[pid][k] = bool(grp[k])
def _apply_split_group_flags(
    info: dict[Any, dict[str, Any]], pid_by_name: dict[str, list[Any]], groups: list[dict[str, Any]],
) -> None:
    keys = ("fp32_state", "is_moe_grouped", "cautious_exempt", "zipsr_emb", "zipsr_norm")
    for grp in groups:
        for nm in grp["param_names"]:
            _stamp_pids(info, pid_by_name.get(nm, []), grp, keys)
def _split_state_dict_named_params(
    named_items: list[tuple[str, torch.Tensor]], *, lr: float, weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
    emb_state_fp32: bool = False, block_size: int = 128,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split `(name, tensor)` pairs matching `split_zipsr_param_groups` without a live module tree."""
    from dataclasses import replace
    from ..core.grouping_policy import _DEFAULT_PROFILE
    prof = replace(_DEFAULT_PROFILE, direct_embed_param_tokens=(*_DEFAULT_PROFILE.direct_embed_param_tokens, "embed", "emb"))
    q_g, f_g, _, _ = split_zipsr_named_params(
        named_items, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps,
        emb_state_fp32=emb_state_fp32, block_size=block_size, profile=prof,
    )
    return q_g, f_g
def _collect_flat_param_info(opt_sd: dict[str, Any]) -> tuple[dict[Any, dict[str, Any]], list[tuple[Any, str]]]:
    info, flat_order = {}, []
    for g_idx, g in enumerate(opt_sd.get("param_groups") or []):
        names = g.get("param_names")
        for idx, pid in enumerate(g.get("params") or []):
            nm = str(names[idx]) if (isinstance(names, list) and idx < len(names)) else ""
            flat_order.append((pid, nm))
            info[pid] = _seed_param_info(g, g_idx, nm)
    return info, flat_order
def _infer_param_metadata(opt_sd: dict[str, Any], model_sd: dict[str, torch.Tensor] | None, *, emb_state_fp32: bool, block_size: int) -> dict[Any, dict[str, Any]]:
    """Map optimizer state pid -> {name, fp32_state, is_moe_grouped, cautious_exempt, shape}."""
    info, flat_order = _collect_flat_param_info(opt_sd)
    if not isinstance(model_sd, dict) or not model_sd:
        return info
    if not any(bool(n) for _, n in flat_order):
        for pid, mname in _match_model_names_to_flat_order(opt_sd, model_sd, flat_order).items():
            info[pid]["name"] = mname
    named_split: list[tuple[str, torch.Tensor]] = []
    pid_by_name: dict[str, list[Any]] = {}
    for pid, meta in info.items():
        if (nm := meta["name"]) and nm in model_sd:
            named_split.append((nm, model_sd[nm].detach().requires_grad_(True) if model_sd[nm].is_floating_point() else model_sd[nm]))
            pid_by_name.setdefault(nm, []).append(pid)
    if named_split:
        _apply_split_group_flags(info, pid_by_name, sum(_split_state_dict_named_params(named_split, lr=1e-3, emb_state_fp32=emb_state_fp32, block_size=block_size), []))
    return info
def _quantize_moe3d_rows(
    m_f32: torch.Tensor, v_f32: torch.Tensor, step: int, beta2: float, eps: float, block_size: int
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    mq_r, ms_r, vq_r, vs_r = [], [], [], []
    for e in range(int(m_f32.shape[0])):
        mq, ms = quantize_nf4_block128(m_f32[e], u_rand=None, block_size=block_size)
        vq, vs = _quantize_dyn4_sqrt_rtn_block(v_f32[e], step=step, beta2=beta2, eps=eps, block_size=block_size)
        mq_r.append(mq)
        ms_r.append(ms)
        vq_r.append(vq)
        vs_r.append(vs)
    return mq_r, ms_r, vq_r, vs_r
def _build_moe3d_entry(
    m_f32: torch.Tensor, v_f32: torch.Tensor, *, step: int, beta2: float, eps: float, block_size: int, mode: str
) -> dict[str, Any]:
    _ensure_torch()
    num_e = int(m_f32.shape[0])
    e_numel = int(m_f32.numel() // max(1, num_e))
    b_e = (e_numel + block_size - 1) // block_size
    mq_r, ms_r, vq_r, vs_r = _quantize_moe3d_rows(m_f32, v_f32, step, beta2, eps, block_size)
    entry: dict[str, Any] = {
        "step": int(step), "m_q": torch.stack(mq_r, dim=0).view(num_e, b_e, block_size // 2),
        "m_scale": torch.stack(ms_r, dim=0).view(num_e, b_e),
        "v_q": torch.stack(vq_r, dim=0).view(num_e, b_e, block_size // 2),
        "v_scale": torch.stack(vs_r, dim=0).view(num_e, b_e),
        "expert_steps": torch.full((num_e,), int(step), dtype=torch.int64),
        "param_shape": tuple(int(d) for d in m_f32.shape), "expert_numel": e_numel,
    }
    if mode == "bf16_int8_kahan":
        entry["kahan_i8"] = torch.zeros((num_e, e_numel), dtype=torch.int8)
    return entry
def _dequant_rel_err(q: torch.Tensor, s: torch.Tensor, levels: tuple[float, ...], ref: torch.Tensor, block_size: int) -> float:
    hat = dequantize_table_block128(q, s, make_codebook_tensor(levels, "cpu"), ref.numel(), block_size=block_size).view(ref.shape)
    return float((hat - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
def _pack_quant_pair_entry(m_cpu: torch.Tensor, v_cpu: torch.Tensor, step: int, beta2: float, eps: float, state_format: str, block_size: int, mode: str) -> tuple[dict[str, Any], float, float]:
    shape = tuple(int(d) for d in m_cpu.shape)
    m_q, m_s = quantize_nf4_block128(m_cpu, u_rand=None, block_size=block_size)
    v_q, v_s = _quantize_dyn4_sqrt_rtn_block(v_cpu, step=step, beta2=beta2, eps=eps, block_size=block_size)
    if state_format == "subclass":
        entry: dict[str, Any] = {"step": int(step), "exp_avg": ZipSRState4Bit(m_q, m_s, kind="nf4", shape=shape, block_size=block_size, dtype=torch.float32), "exp_avg_sq": ZipSRState4Bit(v_q, v_s, kind="dyn4", shape=shape, block_size=block_size, dtype=torch.float32)}
    else:
        entry = {"step": int(step), "m_q": m_q, "m_scale": m_s, "v_q": v_q, "v_scale": v_s, "param_shape": shape}
    if mode == "bf16_int8_kahan":
        entry["kahan_i8"] = torch.zeros(m_cpu.numel(), dtype=torch.int8)
    return entry, _dequant_rel_err(m_q, m_s, NF4_LEVELS_TUPLE, m_cpu, block_size), _dequant_rel_err(v_q, v_s, DYN4_LEVELS_TUPLE, v_cpu, block_size)
def _convert_pair_to_zipsr(
    m_f32: torch.Tensor, v_f32: torch.Tensor, *, step: int, beta2: float, eps: float,
    mode: str, state_format: str, block_size: int, min_numel: int,
    force_fp32_state: bool, is_moe_grouped: bool, expert_chunked_3d: bool,
) -> tuple[dict[str, Any], float, float]:
    """Convert FP32 `(m, v)` -> ZipSR Schema v2 entry and return `(entry, m_rel_err, v_rel_err)`."""
    m_cpu = m_f32.detach().to(device="cpu", dtype=torch.float32)
    v_cpu = torch.clamp(v_f32.detach().to(device="cpu", dtype=torch.float32), min=0.0)
    numel = m_cpu.numel()
    if is_moe_grouped and expert_chunked_3d and m_cpu.ndim >= 3 and not force_fp32_state:
        if (numel // max(1, m_cpu.shape[0])) >= block_size:
            return _build_moe3d_entry(m_cpu, v_cpu, step=step, beta2=beta2, eps=eps, block_size=block_size, mode=mode), 0.0, 0.0
    if force_fp32_state or numel < min_numel or (numel % block_size != 0):
        entry = {"step": int(step), "exp_avg": m_cpu.contiguous(), "exp_avg_sq": v_cpu.contiguous()}
        if mode == "bf16_int8_kahan":
            entry["kahan_i8"] = torch.zeros(numel, dtype=torch.int8)
        return entry, 0.0, 0.0
    return _pack_quant_pair_entry(m_cpu, v_cpu, step, beta2, eps, state_format, block_size, mode)
def _tensor_nbytes(obj: Any) -> int:
    _ensure_torch()
    if isinstance(obj, ZipSRState4Bit):
        return int(
            obj.codes.numel() * obj.codes.element_size()
            + obj.scale.numel() * obj.scale.element_size()
        )
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    return 0
def _build_zipsr_meta(args: argparse.Namespace) -> dict[str, Any]:
    return {"schema_version": ZIPSR_STATE_SCHEMA_VERSION, "mode": args.mode, "block_size": int(args.block_size), "philox_rounds": int(args.philox_rounds), "use_l1_lut": not bool(args.no_l1_lut), "use_cautious": not bool(args.no_cautious), "cautious_2d_only": True, "m_nf4_sr": bool(args.m_nf4_sr), "emb_state_fp32": bool(args.emb_state_fp32), "triton_kernel_version": "v3", "expert_chunked_3d": bool(args.expert_chunked_3d), "ema_world_size": 1}
def _fold_kahan_residual(w: torch.Tensor, kahan_i8: torch.Tensor) -> torch.Tensor:
    _ensure_torch()
    w_f32 = w.detach().to(device="cpu", dtype=torch.float32)
    k_f32 = kahan_i8.detach().to(device="cpu", dtype=torch.float32).reshape(w_f32.shape)
    hu = bf16_half_ulp_f32(w_f32)
    return w_f32 + (k_f32 / 127.0) * hu
