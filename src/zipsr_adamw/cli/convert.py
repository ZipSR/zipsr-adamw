# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Bidirectional checkpoint migration CLI (`zipsr-convert`)."""
from __future__ import annotations
import argparse
import gc
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any
from . import convert_io as _io
from .convert_io import (
    _build_zipsr_meta,
    _convert_pair_to_zipsr,
    _dequantize_zipsr_state_entry,
    _filter_dedup_model_params,
    _fold_kahan_residual,
    _infer_param_metadata,
    _match_model_names_to_flat_order,
    _safe_path,
    _split_state_dict_named_params,
    _tensor_nbytes,
    _CLI_DEFAULT_BLOCK_SIZE,
    _CLI_DEFAULT_MIN_NUMEL,
    _CLI_DEFAULT_PHILOX_ROUNDS,
    _CLI_SUPPORTED_MODES,
    FORBIDDEN_HF_KEY_SUBSTRINGS,
    _atomic_torch_save,
    _atomic_write_text,
    _dedup_tied_weights,
    _extract_step_int,
    _load_obj,
    _parse_size_bytes,
    _save_obj,
)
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
def _ensure_torch() -> None:
    _io._ensure_torch_into(globals())
def _unwrap_model_dict(obj: Any) -> dict[str, torch.Tensor] | None:
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        obj = obj["model"]
    return obj if isinstance(obj, dict) else None
def _convert_one_adamw_entry(
    pid: Any, st_in: dict[str, Any], meta: dict[str, Any], args: argparse.Namespace, source: str
) -> tuple[dict[str, Any], int, int, float, float]:
    if source != "adamw":
        raise ValueError(f"Unknown source={source!r}")
    in_b = sum(_tensor_nbytes(v) for v in st_in.values())
    step = _extract_step_int(st_in.get("step", 0))
    m_f32, v_f32 = st_in["exp_avg"].to(dtype=torch.float32), st_in["exp_avg_sq"].to(dtype=torch.float32)
    if not torch.isfinite(m_f32).all() or not torch.isfinite(v_f32).all():
        raise ValueError(f"Non-finite input state (NaN/Inf) detected at pid={pid} in from-{source}; refusing to clamp non-finite optimizer states.")
    eps = float(args.eps if args.eps is not None else meta.get("eps", 1e-8))
    entry, mr, vr = _convert_pair_to_zipsr(
        m_f32, v_f32, step=step, beta2=float(meta.get("beta2", 0.999)), eps=eps,
        mode=args.mode, state_format=args.state_format, block_size=int(args.block_size),
        min_numel=int(args.min_numel), force_fp32_state=bool(meta.get("fp32_state", False)),
        is_moe_grouped=bool(meta.get("is_moe_grouped", False)),
        expert_chunked_3d=bool(args.expert_chunked_3d),
    )
    return entry, in_b, sum(_tensor_nbytes(v) for v in entry.values()), mr, vr
def _remap_single_group(grp: dict[str, Any], name_to_old: dict[str, Any], out_state: dict[Any, dict[str, Any]], remapped: dict[int, dict[str, Any]], next_pid: int) -> tuple[dict[str, Any], int]:
    new_pids: list[int] = []
    for nm in grp["param_names"]:
        if (old_pid := name_to_old[nm]) in out_state:
            remapped[next_pid] = out_state[old_pid]
        new_pids.append(next_pid)
        next_pid += 1
    return {**{k: v for k, v in grp.items() if k != "params"}, "params": new_pids}, next_pid
def _regroup_bucket_entries(hp_key: tuple[Any, ...], entries: list[tuple[Any, str, torch.Tensor]], out_state: dict[Any, dict[str, Any]], remapped: dict[int, dict[str, Any]], next_pid: int, args: argparse.Namespace) -> tuple[list[dict[str, Any]], int]:
    name_to_old, groups = {nm: pid for pid, nm, _ in entries}, []
    for grp in sum(_split_state_dict_named_params([(nm, t) for _, nm, t in entries], lr=hp_key[0], weight_decay=hp_key[1], betas=(hp_key[2][0], hp_key[2][1]), eps=hp_key[3], emb_state_fp32=bool(args.emb_state_fp32), block_size=int(args.block_size)), []):
        entry, next_pid = _remap_single_group(grp, name_to_old, out_state, remapped, next_pid)
        groups.append(entry)
    return groups, next_pid
def _fold_1d_zero_wd_buckets(
    raw_by_hp: dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]],
    order: dict[str, int],
) -> dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]]:
    by_base: dict[tuple[Any, ...], list[float]] = {}
    for k in raw_by_hp:
        if k[1] != 0.0:
            by_base.setdefault((k[0], k[2], k[3]), []).append(k[1])
    merged: dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]] = {}
    for k, entries in raw_by_hp.items():
        nz = by_base.get((k[0], k[2], k[3]), [])
        dst = (k[0], nz[0], k[2], k[3]) if (k[1] == 0.0 and len(nz) == 1 and all(t.ndim <= 1 or nm.endswith(".bias") for _, nm, t in entries)) else k
        merged.setdefault(dst, []).extend(entries)
    for entries in merged.values():
        entries.sort(key=lambda e: order.get(e[1], 1 << 30))
    return merged
def _group_entries_by_hp(pinfo: dict[Any, dict[str, Any]], model_sd: dict[str, torch.Tensor], args_eps: float | None) -> dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]]:
    by_hp: dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]] = {}
    for pid, meta in pinfo.items():
        nm = str(meta.get("name") or "")
        if not nm or nm not in model_sd:
            continue
        t_raw = model_sd[nm]
        t_ref = t_raw.detach().requires_grad_(True) if t_raw.is_floating_point() else t_raw
        hp_key = (float(meta.get("lr", 1e-3)), float(meta.get("weight_decay", 0.1)), tuple(meta.get("betas") or (0.9, 0.999)), float(args_eps if args_eps is not None else meta.get("eps", 1e-8)))
        by_hp.setdefault(hp_key, []).append((pid, nm, t_ref))
    return _fold_1d_zero_wd_buckets(by_hp, {k: i for i, k in enumerate(model_sd)})
def _regroup_converted_state(pinfo: dict[Any, dict[str, Any]], model_sd: dict[str, torch.Tensor], out_state: dict[Any, dict[str, Any]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    if not (by_src := _group_entries_by_hp(pinfo, model_sd, args.eps)):
        return [], out_state
    remapped: dict[Any, dict[str, Any]] = {}
    out_groups: list[dict[str, Any]] = []
    next_pid = 0
    for hp_key, entries in by_src.items():
        grps, next_pid = _regroup_bucket_entries(hp_key, entries, out_state, remapped, next_pid, args)
        out_groups.extend(grps)
    return out_groups, remapped
def _stamp_one_group_flags(g: dict[str, Any], pinfo: dict[Any, dict[str, Any]], has_model: bool) -> dict[str, Any]:
    gc_out, pids = dict(g), list(g.get("params") or [])
    for bad_key in ("maximize", "amsgrad", "differentiable", "fused"):
        gc_out.pop(bad_key, None)
    if not (has_model and pids and all(p in pinfo for p in pids)):
        return gc_out
    for fl in ("fp32_state", "is_moe_grouped", "cautious_exempt", "zipsr_emb", "zipsr_norm"):
        vals = {bool(pinfo[p][fl]) for p in pids}
        if len(vals) == 1:
            gc_out.setdefault(fl, next(iter(vals)))
    return gc_out
def _stamp_fallback_groups(src_groups: list[dict[str, Any]], pinfo: dict[Any, dict[str, Any]], has_model: bool) -> list[dict[str, Any]]:
    return [_stamp_one_group_flags(g, pinfo, has_model) for g in src_groups]
def _check_ckpt_state_finite(pid: Any, st: dict[str, Any]) -> None:
    for k, t in st.items():
        if isinstance(t, ZipSRState4Bit):
            if not torch.isfinite(t.scale).all():
                raise RuntimeError(f"Non-finite scale in state[{pid}][{k}]")
        elif isinstance(t, torch.Tensor) and t.is_floating_point() and not torch.isfinite(t).all():
            raise RuntimeError(f"Non-finite tensor in state[{pid}][{k}]")
def _verify_zipsr_ckpt(out_path: str, fmt: str) -> None:
    chk = _load_obj(out_path, fmt=fmt)
    if chk.get("zipsr_meta", {}).get("schema_version") != ZIPSR_STATE_SCHEMA_VERSION:
        raise RuntimeError("Verification failed: missing or invalid zipsr_meta.schema_version")
    for pid, st in chk["state"].items():
        _check_ckpt_state_finite(pid, st)
def _convert_all_adamw_states(src_state: dict[Any, Any], pinfo: dict[Any, dict[str, Any]], args: argparse.Namespace, source: str) -> tuple[dict[Any, dict[str, Any]], int, int, float, float]:
    out_state, acc = {}, [0, 0, 0.0, 0.0]
    for pid in list(src_state.keys()):
        st_in = src_state.pop(pid) if args.streaming else src_state[pid]
        out_state[pid], ib, ob, mr, vr = _convert_one_adamw_entry(pid, st_in, pinfo.get(pid, {}), args, source)
        acc = [acc[0] + ib, acc[1] + ob, max(acc[2], mr), max(acc[3], vr)]
        if args.streaming:
            gc.collect()
    return out_state, int(acc[0]), int(acc[1]), float(acc[2]), float(acc[3])
def _convert_to_zipsr_cmd(args: argparse.Namespace, source: str) -> int:
    _ensure_torch()
    if args.mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported --mode={args.mode!r}; expected one of {SUPPORTED_MODES}")
    if getattr(args, "regroup_zipsr", None) is True and bool(getattr(args, "preserve_groups", False)):
        raise ValueError("Cannot combine --regroup-zipsr and --preserve-groups.")
    _safe_path(args.out, "output")
    src_sd = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=bool(getattr(args, "allow_unsafe_pickle", False)))
    if not isinstance(src_sd, dict) or "state" not in src_sd:
        raise ValueError(f"Expected optimizer state_dict with 'state' key at {args.inp}")
    model_sd = _unwrap_model_dict(_load_obj(args.model_state, fmt="auto", allow_unsafe_pickle=bool(getattr(args, "allow_unsafe_pickle", False)))) if args.model_state else None
    pinfo = _infer_param_metadata(src_sd, model_sd, emb_state_fp32=bool(args.emb_state_fp32), block_size=int(args.block_size))
    out_state, in_b, out_b, max_m, max_v = _convert_all_adamw_states(src_sd["state"], pinfo, args, source)
    out_groups, out_state = _regroup_converted_state(pinfo, model_sd, out_state, args) if (model_sd is not None and not bool(getattr(args, "preserve_groups", False))) else ([], out_state)
    summary: dict[str, Any] = {"command": f"from-{source}", "n_states": len(out_state), "in_bytes": in_b, "out_bytes": out_b, "ratio": round(out_b / max(1, in_b), 4), "max_m_rel_err": round(max_m, 6), "max_v_rel_err": round(max_v, 6), "mode": args.mode, "state_format": args.state_format, "streaming": bool(args.streaming), "dry_run": bool(args.dry_run)}
    if not args.dry_run:
        _save_obj({"state": out_state, "param_groups": out_groups or _stamp_fallback_groups(src_sd.get("param_groups") or [], pinfo, bool(args.model_state)), "zipsr_meta": _build_zipsr_meta(args)}, args.out, fmt=args.format)
        if args.verify:
            _verify_zipsr_ckpt(args.out, args.format)
            summary["verified"] = True
    print(json.dumps(summary, indent=2))
    return 0
def _build_flat_pid_map(groups: list[dict[str, Any]]) -> tuple[list[tuple[Any, str]], dict[Any, str]]:
    flat_order: list[tuple[Any, str]] = []
    pid_to_name: dict[Any, str] = {}
    for g in groups:
        names = g.get("param_names") or []
        for idx, pid in enumerate(g.get("params") or []):
            nm = str(names[idx]) if (idx < len(names) and names[idx]) else ""
            flat_order.append((pid, nm))
            if nm:
                pid_to_name[pid] = nm
    return flat_order, pid_to_name
def _resolve_model_shapes(
    src_sd: dict[str, Any], path: str, allow_unsafe: bool
) -> tuple[dict[str, torch.Tensor] | None, dict[Any, tuple[int, ...]], dict[Any, str]]:
    model_sd = _unwrap_model_dict(_load_obj(path, fmt="auto", allow_unsafe_pickle=allow_unsafe))
    if model_sd is None:
        return None, {}, {}
    flat_order, pid_to_name = _build_flat_pid_map(src_sd.get("param_groups") or [])
    if not pid_to_name:
        pid_to_name = _match_model_names_to_flat_order(src_sd, model_sd, flat_order)
    fb = {pid: tuple(int(d) for d in _unwrap_local(model_sd[nm]).shape) for pid, nm in pid_to_name.items() if nm in model_sd and isinstance(model_sd[nm], torch.Tensor)}
    return model_sd, fb, pid_to_name
def _fold_kahan_into_model_sd(
    model_sd: dict[str, torch.Tensor], kahan_map: dict[Any, torch.Tensor],
    pid_to_name: dict[Any, str], out_dtype: torch.dtype,
) -> int:
    cand_keys = [nm for nm, _ in _filter_dedup_model_params(model_sd)]
    folded = 0
    for idx, (pid, k_i8) in enumerate(kahan_map.items()):
        nm_opt = pid_to_name.get(pid) or (cand_keys[idx] if idx < len(cand_keys) else None)
        t = model_sd.get(nm_opt) if nm_opt is not None else None
        if isinstance(t, torch.Tensor) and t.numel() == k_i8.numel():
            model_sd[nm_opt] = _fold_kahan_residual(t, k_i8).to(dtype=out_dtype)  # type: ignore[index]
            folded += 1
    return folded
def _verify_adamw_ckpt(out_path: str, fmt: str) -> None:
    chk = _load_obj(out_path, fmt=fmt)
    for pid, st in chk["state"].items():
        if not torch.isfinite(st["exp_avg"]).all() or not torch.isfinite(st["exp_avg_sq"]).all():
            raise RuntimeError(f"Non-finite dequantized AdamW state at pid={pid}")
        if (st["exp_avg_sq"] < 0).any():
            raise RuntimeError(f"Negative exp_avg_sq at pid={pid}")
def _dequant_one_adamw_entry(pid: Any, st_in: dict[str, Any], cfg: tuple[int, str, dict[Any, Any]], fb_sh: tuple[int, ...] | None, out_dt: torch.dtype) -> tuple[dict[str, Any], torch.Tensor | None]:
    raw_ms = cfg[2].get(str(pid), cfg[2].get(pid)) if isinstance(cfg[2], dict) else None
    fb = fb_sh or (tuple(int(d) for d in raw_ms) if (raw_ms is not None and tuple(int(d) for d in raw_ms) not in ((), (0,))) else None)
    m_f32, v_f32, step, k_i8 = _dequantize_zipsr_state_entry(st_in, block_size=cfg[0], fallback_shape=fb, m_codebook=cfg[1])
    return {"step": torch.tensor(float(step), dtype=torch.float32), "exp_avg": m_f32.to(dtype=out_dt).contiguous(), "exp_avg_sq": torch.clamp(v_f32, min=0.0).to(dtype=out_dt).contiguous()}, k_i8
def _dequantize_all_to_adamw(src_state: dict[Any, Any], zmeta: dict[str, Any], fb_shapes: dict[Any, tuple[int, ...]], args: argparse.Namespace, out_dt: torch.dtype) -> tuple[dict[Any, dict[str, Any]], dict[Any, torch.Tensor]]:
    cfg = (int(zmeta.get("block_size", args.block_size)), str(zmeta.get("m_codebook", "nf4")), zmeta.get("param_shapes") or {})
    out_state, kahan_map = {}, {}
    for pid in list(src_state.keys()):
        out_state[pid], k_i8 = _dequant_one_adamw_entry(pid, src_state.pop(pid) if args.streaming else src_state[pid], cfg, fb_shapes.get(pid), out_dt)
        if k_i8 is not None:
            kahan_map[pid] = k_i8
        if args.streaming:
            gc.collect()
    return out_state, kahan_map
def _to_adamw_cmd(args: argparse.Namespace) -> int:
    _safe_path(args.out, "output")
    allow_u = bool(getattr(args, "allow_unsafe_pickle", False))
    src_sd = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_u)
    if not isinstance(src_sd, dict) or "state" not in src_sd:
        raise ValueError(f"Expected ZipSR state_dict with 'state' key at {args.inp}")
    out_dt = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    model_sd, fb_shapes, pid_to_name = _resolve_model_shapes(src_sd, args.model_state, allow_u) if args.model_state else (None, {}, {})
    out_state, kahan_map = _dequantize_all_to_adamw(src_sd["state"], src_sd.get("zipsr_meta") or {}, fb_shapes, args, out_dt)
    folded = _fold_kahan_into_model_sd(model_sd, kahan_map, pid_to_name, out_dt) if (model_sd is not None and kahan_map) else 0
    if model_sd is not None and kahan_map and not args.dry_run:
        _save_obj(model_sd, f"{args.out}.model.pt", fmt="pt")
    summary: dict[str, Any] = {"command": "to-adamw", "n_states": len(out_state), "dtype": args.dtype, "folded_kahan_tensors": folded, "dry_run": bool(args.dry_run)}
    if not args.dry_run:
        _save_obj({"state": out_state, "param_groups": list(src_sd.get("param_groups") or [])}, args.out, fmt=args.format)
        if args.verify:
            _verify_adamw_ckpt(args.out, args.format)
            summary["verified"] = True
    print(json.dumps(summary, indent=2))
    return 0
def _assert_no_zipsr_keys(keys: list[str]) -> None:
    bad: list[str] = []
    for k in keys:
        kl = k.lower()
        for sub in FORBIDDEN_HF_KEY_SUBSTRINGS:
            if sub in kl:
                bad.append(k)
                break
    if bad:
        raise RuntimeError(f"export-hf verification failed: custom ZipSR keys leaked: {bad[:8]}")
def _shard_tensors(
    tensors: dict[str, torch.Tensor],
    max_shard_bytes: int,
) -> list[dict[str, torch.Tensor]]:
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k, t in tensors.items():
        nb = int(t.numel() * t.element_size())
        if cur and cur_bytes + nb > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += nb
    if cur:
        shards.append(cur)
    return shards
def _extract_ema_shadows(ema_sd: Any) -> dict[str, Any] | None:
    if not isinstance(ema_sd, dict):
        return None
    for key in ("shadows", "shadows_fp32"):
        if isinstance(ema_sd.get(key), dict):
            return ema_sd[key]
    inner = ema_sd.get("ema")
    if isinstance(inner, dict):
        for key in ("shadows", "shadows_fp32"):
            if isinstance(inner.get(key), dict):
                return inner[key]
    return None
def _fold_ema_into_hf(
    deduped: dict[str, torch.Tensor], tied_to_owner: dict[str, str], ema_path: str, allow_unsafe: bool
) -> int:
    shadows = _extract_ema_shadows(_load_obj(ema_path, fmt="auto", allow_unsafe_pickle=allow_unsafe))
    folded = 0
    for k, sh in (shadows or {}).items():
        tgt_k = k if k in deduped else tied_to_owner.get(k)
        if tgt_k is not None and tgt_k in deduped and isinstance(sh, torch.Tensor):
            deduped[tgt_k] = sh.detach().cpu().to(dtype=torch.float32).reshape(deduped[tgt_k].shape)
            folded += 1
    if folded == 0:
        raise ValueError(f"export-hf --ema {ema_path!r} matched 0 tensors in model state_dict (expected 'shadows', 'shadows_fp32', or nested {{'ema': {{'shadows': ...}}}}).")
    return folded
def _fold_kahan_into_hf(
    deduped: dict[str, torch.Tensor], tied_to_owner: dict[str, str], kahan_path: str, allow_unsafe: bool,
    *, out_dtype: str | None = None,
) -> int:
    kopt = _load_obj(kahan_path, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    kstate = kopt.get("state") if isinstance(kopt, dict) else None
    folded = 0
    if isinstance(kstate, dict):
        flat_order, pid_to_name = _build_flat_pid_map((kopt.get("param_groups") if isinstance(kopt, dict) else None) or [])
        if not pid_to_name and flat_order:
            pid_to_name = _match_model_names_to_flat_order(kopt, deduped, flat_order)
        for pid, st in kstate.items():
            if not isinstance(st, dict) or "kahan_i8" not in st:
                continue
            nm_fold = pid_to_name.get(pid)
            tgt_k = nm_fold if (nm_fold is not None and nm_fold in deduped) else (tied_to_owner.get(nm_fold) if nm_fold is not None else None)
            if tgt_k is not None and tgt_k in deduped:
                deduped[tgt_k] = _fold_kahan_residual(deduped[tgt_k], _unwrap_local(st["kahan_i8"]))
                folded += 1
    if folded == 0:
        raise ValueError(f"export-hf --kahan-opt {kahan_path!r} matched 0 tensors in model state_dict.")
    if out_dtype == "bf16":
        warnings.warn(
            "export-hf --kahan-opt with --dtype bf16 rounds sub-half-ULP Kahan residuals back to BF16 "
            "(ties-to-even), making folding a no-op for bf16 weights; pass --dtype fp32 to retain residual precision.",
            UserWarning,
            stacklevel=2,
        )
    return folded
def _verify_hf_shards(out_dir: Path, weight_map: dict[str, str], loader: Any) -> None:
    loaded_keys: list[str] = []
    for fname in sorted(set(weight_map.values())):
        for k, t in loader(out_dir / fname).items():
            loaded_keys.append(k)
            if not torch.isfinite(t).all():
                raise RuntimeError(f"Non-finite exported tensor {k} in {fname}")
    _assert_no_zipsr_keys(loaded_keys)
def _atomic_save_one_safetensor(out_dir: Path, fname: str, shard: dict[str, torch.Tensor], save_fn: Any) -> None:
    target = _safe_path(out_dir / fname, "output")
    fd_s, tmp_s = tempfile.mkstemp(prefix=f".{fname}.tmp.", dir=str(target.parent))
    os.close(fd_s)
    try:
        save_fn(shard, tmp_s, metadata={"format": "pt"})
        with open(tmp_s, "rb") as fh_s:
            os.fsync(fh_s.fileno())
        os.replace(tmp_s, target)
    except Exception:
        if os.path.exists(tmp_s):
            os.unlink(tmp_s)
        raise
def _write_safetensors_shards(out_dir: Path, shards: list[dict[str, torch.Tensor]], total_size: int, verify: bool) -> bool:
    try:
        from safetensors.torch import load_file as st_load_file, save_file as st_save_file
    except ImportError as exc:
        raise ImportError("export-hf with --export-format safetensors requires 'safetensors'. Install via `pip install safetensors` or pass `--export-format pt`.") from exc
    wmap: dict[str, str] = {}
    for i, shard in enumerate(shards, start=1):
        fname = "model.safetensors" if len(shards) == 1 else f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        _atomic_save_one_safetensor(out_dir, fname, shard, st_save_file)
        wmap.update({k: fname for k in shard})
    if len(shards) > 1:
        _atomic_write_text(out_dir / "model.safetensors.index.json", json.dumps({"metadata": {"total_size": total_size}, "weight_map": wmap}, indent=2))
    if verify:
        _verify_hf_shards(out_dir, wmap, lambda p: st_load_file(str(p)))
    return verify
def _write_pt_shards(
    out_dir: Path, shards: list[dict[str, torch.Tensor]], total_size: int, verify: bool
) -> bool:
    wmap: dict[str, str] = {}
    n_sh = len(shards)
    for i, shard in enumerate(shards, start=1):
        fname = "model.pt" if n_sh == 1 else f"model-{i:05d}-of-{n_sh:05d}.pt"
        _atomic_torch_save(shard, out_dir / fname)
        wmap.update({k: fname for k in shard})
    if n_sh > 1:
        _atomic_write_text(out_dir / "model.pt.index.json", json.dumps({"metadata": {"total_size": total_size}, "weight_map": wmap}, indent=2))
    if verify:
        _verify_hf_shards(out_dir, wmap, lambda p: _load_obj(p, fmt="pt"))
    return verify
def _write_hf_export_shards(out_dir: Path, shards: list[dict[str, torch.Tensor]], total_size: int, export_fmt: str, verify: bool) -> bool:
    out_dir = _safe_path(out_dir, "output")
    out_dir.mkdir(parents=True, exist_ok=True)
    if export_fmt == "safetensors":
        return _write_safetensors_shards(out_dir, shards, total_size, verify)
    if export_fmt == "pt":
        return _write_pt_shards(out_dir, shards, total_size, verify)
    raise ValueError(f"Unsupported --export-format={export_fmt!r}")
def _prepare_hf_export_tensors(raw: dict[str, Any], args: argparse.Namespace, allow_u: bool) -> tuple[dict[str, torch.Tensor], list[str], int, int]:
    deduped, dropped_tied = _dedup_tied_weights({str(k): _unwrap_local(v).detach().cpu() for k, v in raw.items() if isinstance(v, torch.Tensor) and not any(sub in str(k).lower() for sub in FORBIDDEN_HF_KEY_SUBSTRINGS)}, args.tie_word_embeddings)
    tied_map = dict(pair.split("==", 1) for pair in dropped_tied if "==" in pair)
    ema_f = _fold_ema_into_hf(deduped, tied_map, args.ema, allow_u) if args.ema else 0
    kahan_f = _fold_kahan_into_hf(deduped, tied_map, args.kahan_opt, allow_u, out_dtype=str(args.dtype)) if args.kahan_opt else 0
    out_dt = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    return {k: v.to(dtype=out_dt).contiguous() for k, v in deduped.items()}, dropped_tied, ema_f, kahan_f
def _export_hf_cmd(args: argparse.Namespace) -> int:
    _safe_path(args.out, "output")
    allow_u = bool(getattr(args, "allow_unsafe_pickle", False))
    raw = _unwrap_model_dict(_load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_u))
    if raw is None:
        raise ValueError(f"Expected model state_dict dict at {args.inp}")
    casted, dropped_tied, ema_f, kahan_f = _prepare_hf_export_tensors(raw, args, allow_u)
    shards = _shard_tensors(casted, _parse_size_bytes(args.max_shard_size))
    total_size = sum(int(t.numel() * t.element_size()) for t in casted.values())
    summary: dict[str, Any] = {"command": "export-hf", "export_format": str(args.export_format), "n_tensors": len(casted), "n_shards": len(shards), "total_bytes": total_size, "dropped_tied": dropped_tied, "ema_folded": ema_f, "kahan_folded": kahan_f, "dtype": args.dtype, "dry_run": bool(args.dry_run)}
    if not args.dry_run and _write_hf_export_shards(Path(args.out), shards, total_size, str(args.export_format), bool(args.verify)):
        summary["verified"] = True
    print(json.dumps(summary, indent=2))
    return 0
def _add_target_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--in", dest="inp", required=True, help="Input checkpoint path (.pt or DCP dir)."
    )
    p.add_argument("--out", required=True, help="Output checkpoint path (.pt or DCP dir).")
    p.add_argument(
        "--model-state",
        default=None,
        help="Optional model state_dict for Emb32/LN32 & MoE grouping.",
    )
    p.add_argument("--mode", default="bf16_sr_noeco", choices=list(_CLI_SUPPORTED_MODES))
    p.add_argument("--state-format", default="packed", choices=["packed", "subclass"])
    p.add_argument("--emb-state-fp32", action="store_true")
    p.add_argument(
        "--regroup-zipsr",
        action="store_true",
        default=None,
        help="Regroup converted param_groups using ZipSR grouping rules (default when --model-state is set).",
    )
    p.add_argument(
        "--preserve-groups",
        action="store_true",
        help="Preserve source optimizer param_groups instead of regrouping into ZipSR groups.",
    )
    p.add_argument("--expert-chunked-3d", action="store_true")
    p.add_argument("--block-size", type=int, default=_CLI_DEFAULT_BLOCK_SIZE)
    p.add_argument("--min-numel", type=int, default=_CLI_DEFAULT_MIN_NUMEL)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--philox-rounds", type=int, default=_CLI_DEFAULT_PHILOX_ROUNDS)
    p.add_argument("--no-cautious", action="store_true")
    p.add_argument("--no-l1-lut", action="store_true")
    p.add_argument("--m-nf4-sr", action="store_true")
    p.add_argument("--format", default="pt", choices=["pt", "dcp"])
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow unsafe weights_only=False loading for trusted legacy .pt checkpoints.",
    )
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipsr-convert",
        description="Bidirectional checkpoint migration tool for ZipSR-AdamW.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_adamw = sub.add_parser("from-adamw", help="Convert torch.optim.AdamW -> ZipSR Schema v2.")
    _add_target_flags(p_adamw)
    p_to = sub.add_parser("to-adamw", help="Dequantize ZipSR Schema v2 -> torch.optim.AdamW.")
    p_to.add_argument("--in", dest="inp", required=True)
    p_to.add_argument("--out", required=True)
    p_to.add_argument("--model-state", default=None)
    p_to.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    p_to.add_argument("--block-size", type=int, default=_CLI_DEFAULT_BLOCK_SIZE)
    p_to.add_argument("--format", default="pt", choices=["pt", "dcp"])
    p_to.add_argument("--streaming", action="store_true")
    p_to.add_argument("--dry-run", action="store_true")
    p_to.add_argument("--verify", action="store_true")
    p_to.add_argument("--allow-unsafe-pickle", action="store_true")
    p_hf = sub.add_parser(
        "export-hf", help="Export HF sharded safetensors (or .pt) with zero ZipSR keys."
    )
    p_hf.add_argument("--in", dest="inp", required=True)
    p_hf.add_argument("--out", required=True)
    p_hf.add_argument("--ema", default=None, help="Optional HostPolyakEMA checkpoint to fold.")
    p_hf.add_argument(
        "--kahan-opt", default=None, help="Optional bf16_int8_kahan optimizer checkpoint to fold."
    )
    p_hf.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p_hf.add_argument("--max-shard-size", default="5GB")
    p_hf.add_argument("--tie-word-embeddings", default="auto", choices=["auto", "true", "false"])
    p_hf.add_argument("--export-format", default="safetensors", choices=["safetensors", "pt"])
    p_hf.add_argument("--dry-run", action="store_true")
    p_hf.add_argument("--verify", action="store_true")
    p_hf.add_argument("--allow-unsafe-pickle", action="store_true")
    from .tri_silicon import register_bridge_subparser
    from ..integrations.deepspeed_zero3.ckpt_reshard import register_reshard_subparser

    register_bridge_subparser(sub)
    register_reshard_subparser(sub)
    return parser
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _ensure_torch()
    if args.command == "from-adamw":
        return _convert_to_zipsr_cmd(args, "adamw")
    if args.command == "to-adamw":
        return _to_adamw_cmd(args)
    if args.command == "export-hf":
        return _export_hf_cmd(args)
    if args.command == "bridge-weights":
        from .tri_silicon import bridge_weights_cmd

        return bridge_weights_cmd(args)
    if args.command == "reshard-zero3":
        from ..integrations.deepspeed_zero3.ckpt_reshard import reshard_zero3_cli

        return reshard_zero3_cli(args)
    parser.error(f"Unknown command: {args.command}")
    return 2
if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
