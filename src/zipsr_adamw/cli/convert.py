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
"""Bidirectional checkpoint migration CLI (`zipsr-convert`)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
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


def _ensure_torch() -> None:
    _io._ensure_torch_into(globals())


from . import convert_io as _io
from .convert_formats import (
    _build_zipsr_meta,
    _convert_pair_to_zipsr,
    _dequantize_bnb_state_pair,
    _dequantize_torchao_tensor,
    _dequantize_zipsr_state_entry,
    _filter_dedup_model_params,
    _fold_kahan_residual,
    _infer_param_metadata,
    _match_model_names_to_flat_order,
    _tensor_nbytes,
)
from .convert_io import (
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
    _reject_symlink,
    _save_obj,
)


def _convert_to_zipsr_cmd(args: argparse.Namespace, source: str) -> int:
    _ensure_torch()
    if args.mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported --mode={args.mode!r}; expected one of {SUPPORTED_MODES}")

    allow_unsafe = bool(getattr(args, "allow_unsafe_pickle", False))
    src_sd = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    if not isinstance(src_sd, dict) or "state" not in src_sd:
        raise ValueError(f"Expected optimizer state_dict with 'state' key at {args.inp}")
    model_sd = (
        _load_obj(args.model_state, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        if args.model_state
        else None
    )
    if isinstance(model_sd, dict) and "model" in model_sd and isinstance(model_sd["model"], dict):
        model_sd = model_sd["model"]

    pinfo = _infer_param_metadata(
        src_sd,
        model_sd if isinstance(model_sd, dict) else None,
        emb_state_fp32=bool(args.emb_state_fp32),
        block_size=int(args.block_size),
    )

    out_state: dict[Any, dict[str, Any]] = {}
    in_bytes = 0
    out_bytes = 0
    n_params_states = 0
    max_m_rel = 0.0
    max_v_rel = 0.0
    src_state = src_sd["state"]
    keys = list(src_state.keys())

    for pid in keys:
        st_in = src_state.pop(pid) if args.streaming else src_state[pid]
        meta = pinfo.get(pid, {})
        eps = float(args.eps if args.eps is not None else meta.get("eps", 1e-8))
        beta2 = float(meta.get("beta2", 0.999))

        for v in st_in.values():
            in_bytes += _tensor_nbytes(v)

        if source == "adamw":
            step = _extract_step_int(st_in.get("step", 0))
            m_f32 = st_in["exp_avg"].to(dtype=torch.float32)
            v_f32 = st_in["exp_avg_sq"].to(dtype=torch.float32)
        elif source == "bnb":
            m_f32, v_f32, step = _dequantize_bnb_state_pair(st_in)
        elif source == "torchao":
            step = _extract_step_int(st_in.get("step", 0))
            order = str(args.nibble_order)
            m_f32 = _dequantize_torchao_tensor(st_in["exp_avg"], nibble_order=order)
            v_f32 = torch.clamp(
                _dequantize_torchao_tensor(st_in["exp_avg_sq"], nibble_order=order), min=0.0
            )
        else:
            raise ValueError(f"Unknown source={source!r}")

        if not torch.isfinite(m_f32).all() or not torch.isfinite(v_f32).all():
            raise ValueError(
                f"Non-finite input state (NaN/Inf) detected at pid={pid} in from-{source}; "
                "refusing to clamp non-finite optimizer states."
            )

        entry, m_rel, v_rel = _convert_pair_to_zipsr(
            m_f32,
            v_f32,
            step=step,
            beta2=beta2,
            eps=eps,
            mode=args.mode,
            state_format=args.state_format,
            block_size=int(args.block_size),
            min_numel=int(args.min_numel),
            force_fp32_state=bool(meta.get("fp32_state", False)),
            is_moe_grouped=bool(meta.get("is_moe_grouped", False)),
            expert_chunked_3d=bool(args.expert_chunked_3d),
        )
        out_state[pid] = entry
        for v in entry.values():
            out_bytes += _tensor_nbytes(v)
        max_m_rel = max(max_m_rel, m_rel)
        max_v_rel = max(max_v_rel, v_rel)
        n_params_states += 1
        if args.streaming:
            del st_in, m_f32, v_f32
            gc.collect()

    out_groups: list[dict[str, Any]] = []
    if args.regroup_zipsr and isinstance(model_sd, dict):
        # Regroup converted optimizer state into ZipSRAdamW(model) role groups while
        # preserving per-source-group hyperparameters and keeping unstepped params.
        by_src_grp: dict[tuple[Any, ...], list[tuple[Any, str, torch.Tensor]]] = {}
        for pid, meta in pinfo.items():
            nm = str(meta.get("name") or "")
            if not nm or nm not in model_sd:
                continue
            t_raw = model_sd[nm]
            t_ref = t_raw.detach().requires_grad_(True) if t_raw.is_floating_point() else t_raw
            hp_key = (
                int(meta.get("src_group_idx", 0)),
                float(meta.get("lr", 1e-3)),
                float(meta.get("weight_decay", 0.1)),
                tuple(meta.get("betas") or (0.9, 0.999)),
                float(args.eps if args.eps is not None else meta.get("eps", 1e-8)),
            )
            by_src_grp.setdefault(hp_key, []).append((pid, nm, t_ref))
        if by_src_grp:
            remapped_state: dict[int, dict[str, Any]] = {}
            next_pid = 0
            for (_sg, g_lr, g_wd, g_betas, g_eps), entries in by_src_grp.items():
                named_list = [(nm, t_ref) for _pid, nm, t_ref in entries]
                name_to_old_pid = {nm: pid for pid, nm, _t_ref in entries}
                q_grps, f_grps, _, _ = split_zipsr_named_params(
                    named_list,
                    lr=g_lr,
                    weight_decay=g_wd,
                    betas=(g_betas[0], g_betas[1]),
                    eps=g_eps,
                    emb_state_fp32=bool(args.emb_state_fp32),
                    exempt_cautious_patterns=DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
                    block_size=int(args.block_size),
                )
                for grp in q_grps + f_grps:
                    new_pids: list[int] = []
                    for nm in grp["param_names"]:
                        old_pid = name_to_old_pid[nm]
                        if old_pid in out_state:
                            remapped_state[next_pid] = out_state[old_pid]
                        new_pids.append(next_pid)
                        next_pid += 1
                    g_copy = {k: v for k, v in grp.items() if k != "params"}
                    g_copy["params"] = new_pids
                    out_groups.append(g_copy)
            out_state = remapped_state
    if not out_groups:
        for g in src_sd.get("param_groups") or []:
            gc_out = {k: v for k, v in g.items()}
            g_pids = list(g.get("params") or [])
            if args.model_state and g_pids:
                # Only stamp group-level ZipSR flags when ALL params in the group agree
                # (never stamp first_pid's flags onto heterogeneous multi-param groups).
                known = [pinfo[pid] for pid in g_pids if pid in pinfo]
                if len(known) == len(g_pids):
                    for flag in (
                        "fp32_state",
                        "is_moe_grouped",
                        "cautious_exempt",
                        "zipsr_emb",
                        "zipsr_norm",
                    ):
                        vals = {bool(m[flag]) for m in known}
                        if len(vals) == 1:
                            gc_out.setdefault(flag, next(iter(vals)))
            out_groups.append(gc_out)

    zmeta = _build_zipsr_meta(args)
    out_sd: dict[str, Any] = {
        "state": out_state,
        "param_groups": out_groups,
        "zipsr_meta": zmeta,
    }

    summary = {
        "command": f"from-{source}",
        "n_states": n_params_states,
        "in_bytes": in_bytes,
        "out_bytes": out_bytes,
        "ratio": round(out_bytes / max(1, in_bytes), 4),
        "max_m_rel_err": round(max_m_rel, 6),
        "max_v_rel_err": round(max_v_rel, 6),
        "mode": args.mode,
        "state_format": args.state_format,
        "streaming": bool(args.streaming),
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    _save_obj(out_sd, args.out, fmt=args.format)

    if args.verify:
        chk = _load_obj(args.out, fmt=args.format)
        if chk.get("zipsr_meta", {}).get("schema_version") != ZIPSR_STATE_SCHEMA_VERSION:
            raise RuntimeError("Verification failed: missing or invalid zipsr_meta.schema_version")
        for pid, st in chk["state"].items():
            for k, t in st.items():
                if isinstance(t, ZipSRState4Bit):
                    if not torch.isfinite(t.scale).all():
                        raise RuntimeError(f"Non-finite scale in state[{pid}][{k}]")
                elif isinstance(t, torch.Tensor) and t.is_floating_point():
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite tensor in state[{pid}][{k}]")
        summary["verified"] = True

    print(json.dumps(summary, indent=2))
    return 0


def _to_adamw_cmd(args: argparse.Namespace) -> int:
    allow_unsafe = bool(getattr(args, "allow_unsafe_pickle", False))
    src_sd = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    if not isinstance(src_sd, dict) or "state" not in src_sd:
        raise ValueError(f"Expected ZipSR state_dict with 'state' key at {args.inp}")

    zmeta = src_sd.get("zipsr_meta") or {}
    block_size = int(zmeta.get("block_size", args.block_size))
    m_codebook = str(zmeta.get("m_codebook", "nf4"))
    out_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    model_sd: dict[str, torch.Tensor] | None = None
    fallback_shapes: dict[Any, tuple[int, ...]] = {}
    pid_to_name: dict[Any, str] = {}
    if args.model_state:
        loaded_m = _load_obj(args.model_state, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        if (
            isinstance(loaded_m, dict)
            and "model" in loaded_m
            and isinstance(loaded_m["model"], dict)
        ):
            loaded_m = loaded_m["model"]
        if isinstance(loaded_m, dict):
            model_sd = loaded_m
            flat_order: list[tuple[Any, str]] = []
            for g in src_sd.get("param_groups") or []:
                pids = list(g.get("params") or [])
                names = g.get("param_names") or []
                for idx, pid in enumerate(pids):
                    nm = str(names[idx]) if idx < len(names) and names[idx] else ""
                    flat_order.append((pid, nm))
                    if nm:
                        pid_to_name[pid] = nm
            if not any(bool(n) for _, n in flat_order):
                pid_to_name = _match_model_names_to_flat_order(src_sd, model_sd, flat_order)
            for pid, nm in pid_to_name.items():
                if nm in model_sd and isinstance(model_sd[nm], torch.Tensor):
                    fallback_shapes[pid] = tuple(int(d) for d in _unwrap_local(model_sd[nm]).shape)

    out_state: dict[Any, dict[str, Any]] = {}
    kahan_map: dict[Any, torch.Tensor] = {}
    src_state = src_sd["state"]
    meta_shapes = (src_sd.get("zipsr_meta") or {}).get("param_shapes") or {}
    for pid in list(src_state.keys()):
        st_in = src_state.pop(pid) if args.streaming else src_state[pid]
        fb_sh = fallback_shapes.get(pid)
        raw_ms = meta_shapes.get(str(pid), meta_shapes.get(pid)) if isinstance(meta_shapes, dict) else None  # fmt: skip
        if fb_sh is None and raw_ms is not None:
            ms_t = tuple(int(d) for d in raw_ms)
            if ms_t and ms_t != (0,):
                fb_sh = ms_t
        m_f32, v_f32, step, kahan_i8 = _dequantize_zipsr_state_entry(
            st_in,
            block_size=block_size,
            fallback_shape=fb_sh,
            m_codebook=m_codebook,
        )
        out_state[pid] = {
            "step": torch.tensor(float(step), dtype=torch.float32),
            "exp_avg": m_f32.to(dtype=out_dtype).contiguous(),
            "exp_avg_sq": torch.clamp(v_f32, min=0.0).to(dtype=out_dtype).contiguous(),
        }
        if kahan_i8 is not None:
            kahan_map[pid] = kahan_i8
        if args.streaming:
            del st_in, m_f32, v_f32
            gc.collect()

    out_sd: dict[str, Any] = {
        "state": out_state,
        "param_groups": list(src_sd.get("param_groups") or []),
    }

    folded_kahan = 0
    if model_sd is not None and kahan_map:
        cand_keys = [nm for nm, _t in _filter_dedup_model_params(model_sd)]
        for idx, (pid, k_i8) in enumerate(kahan_map.items()):
            nm_opt: str | None = pid_to_name.get(pid) or (
                cand_keys[idx] if idx < len(cand_keys) else None
            )
            if (
                nm_opt is not None
                and nm_opt in model_sd
                and isinstance(model_sd[nm_opt], torch.Tensor)
            ):
                if model_sd[nm_opt].numel() == k_i8.numel():
                    model_sd[nm_opt] = _fold_kahan_residual(model_sd[nm_opt], k_i8).to(
                        dtype=out_dtype
                    )
                    folded_kahan += 1
        if not args.dry_run:
            _save_obj(model_sd, f"{args.out}.model.pt", fmt="pt")

    summary = {
        "command": "to-adamw",
        "n_states": len(out_state),
        "dtype": args.dtype,
        "folded_kahan_tensors": folded_kahan,
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    _save_obj(out_sd, args.out, fmt=args.format)
    if args.verify:
        chk = _load_obj(args.out, fmt=args.format)
        for pid, st in chk["state"].items():
            if (
                not torch.isfinite(st["exp_avg"]).all()
                or not torch.isfinite(st["exp_avg_sq"]).all()
            ):
                raise RuntimeError(f"Non-finite dequantized AdamW state at pid={pid}")
            if (st["exp_avg_sq"] < 0).any():
                raise RuntimeError(f"Negative exp_avg_sq at pid={pid}")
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


def _export_hf_cmd(args: argparse.Namespace) -> int:
    allow_unsafe = bool(getattr(args, "allow_unsafe_pickle", False))
    raw = _load_obj(args.inp, fmt="auto", allow_unsafe_pickle=allow_unsafe)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        raw = raw["model"]
    if not isinstance(raw, dict):
        raise ValueError(f"Expected model state_dict dict at {args.inp}")

    tensors: dict[str, torch.Tensor] = {
        str(k): _unwrap_local(v).detach().cpu()
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }

    # Strip internal ZipSR keys and deduplicate tied weights BEFORE folding EMA / Kahan
    # so folding never breaks shared storage pointers or leaves stale tied aliases.
    clean_tensors: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        kl = k.lower()
        if any(sub in kl for sub in FORBIDDEN_HF_KEY_SUBSTRINGS):
            continue
        clean_tensors[k] = v

    deduped, dropped_tied = _dedup_tied_weights(clean_tensors, args.tie_word_embeddings)
    tied_to_owner: dict[str, str] = {}
    for pair in dropped_tied:
        if "==" in pair:
            alias_name, owner_name = pair.split("==", 1)
            tied_to_owner[alias_name] = owner_name

    # Optional HostPolyakEMA shadow folding (supports "shadows", "shadows_fp32", nested {"ema": ...}).
    ema_folded = 0
    if args.ema:
        ema_sd = _load_obj(args.ema, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        shadows: Any = None
        if isinstance(ema_sd, dict):
            shadows = ema_sd.get("shadows")
            if not isinstance(shadows, dict):
                shadows = ema_sd.get("shadows_fp32")
            if not isinstance(shadows, dict) and isinstance(ema_sd.get("ema"), dict):
                inner = ema_sd["ema"]
                shadows = (
                    inner.get("shadows")
                    if isinstance(inner.get("shadows"), dict)
                    else inner.get("shadows_fp32")
                )
        if isinstance(shadows, dict):
            for k, sh in shadows.items():
                tgt_k = k if k in deduped else tied_to_owner.get(k)
                if tgt_k is not None and tgt_k in deduped and isinstance(sh, torch.Tensor):
                    deduped[tgt_k] = (
                        sh.detach().cpu().to(dtype=torch.float32).reshape(deduped[tgt_k].shape)
                    )
                    ema_folded += 1
        if ema_folded == 0:
            raise ValueError(
                f"export-hf --ema {args.ema!r} matched 0 tensors in model state_dict "
                "(expected 'shadows', 'shadows_fp32', or nested {'ema': {'shadows': ...}})."
            )

    # Optional Kahan sub-ULP residual folding.
    kahan_folded = 0
    if args.kahan_opt:
        kopt = _load_obj(args.kahan_opt, fmt="auto", allow_unsafe_pickle=allow_unsafe)
        kstate = kopt.get("state") if isinstance(kopt, dict) else None
        kgroups = (kopt.get("param_groups") if isinstance(kopt, dict) else None) or []
        if isinstance(kstate, dict):
            pid_to_name: dict[Any, str] = {}
            flat_order: list[tuple[Any, str]] = []
            for g in kgroups:
                pids = g.get("params") or []
                names = g.get("param_names") or []
                for idx, pid in enumerate(pids):
                    nm = str(names[idx]) if (idx < len(names) and names[idx]) else ""
                    flat_order.append((pid, nm))
                    if nm:
                        pid_to_name[pid] = nm
            if not pid_to_name and flat_order:
                pid_to_name = _match_model_names_to_flat_order(kopt, deduped, flat_order)
            for pid, st in kstate.items():
                if not isinstance(st, dict) or "kahan_i8" not in st:
                    continue
                nm_fold: str | None = pid_to_name.get(pid)
                tgt_k = (
                    nm_fold
                    if (nm_fold is not None and nm_fold in deduped)
                    else (tied_to_owner.get(nm_fold) if nm_fold is not None else None)
                )
                if tgt_k is not None and tgt_k in deduped:
                    deduped[tgt_k] = _fold_kahan_residual(
                        deduped[tgt_k], _unwrap_local(st["kahan_i8"])
                    )
                    kahan_folded += 1
        if kahan_folded == 0:
            raise ValueError(
                f"export-hf --kahan-opt {args.kahan_opt!r} matched 0 tensors in model state_dict."
            )

    target_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    casted = {k: v.to(dtype=target_dtype).contiguous() for k, v in deduped.items()}
    max_bytes = _parse_size_bytes(args.max_shard_size)
    shards = _shard_tensors(casted, max_bytes)
    total_size = sum(int(t.numel() * t.element_size()) for t in casted.values())

    export_fmt = str(args.export_format)
    summary = {
        "command": "export-hf",
        "export_format": export_fmt,
        "n_tensors": len(casted),
        "n_shards": len(shards),
        "total_bytes": total_size,
        "dropped_tied": dropped_tied,
        "ema_folded": ema_folded,
        "kahan_folded": kahan_folded,
        "dtype": args.dtype,
        "dry_run": bool(args.dry_run),
    }
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}

    if export_fmt == "safetensors":
        try:
            from safetensors.torch import (
                load_file as st_load_file,
            )
            from safetensors.torch import (
                save_file as st_save_file,
            )
        except ImportError as exc:
            raise ImportError(
                "export-hf with --export-format safetensors requires 'safetensors'. "
                "Install via `pip install safetensors` or pass `--export-format pt`."
            ) from exc

        n_shards = len(shards)
        for i, shard in enumerate(shards, start=1):
            fname = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            )
            st_dst = out_dir / fname
            _reject_symlink(st_dst, "output")
            fd_s, tmp_s = tempfile.mkstemp(prefix=f".{fname}.tmp.", dir=str(out_dir))
            os.close(fd_s)
            try:
                st_save_file(shard, tmp_s, metadata={"format": "pt"})
                with open(tmp_s, "rb") as fh_s:
                    os.fsync(fh_s.fileno())
                os.replace(tmp_s, st_dst)
            except Exception:
                if os.path.exists(tmp_s):
                    os.unlink(tmp_s)
                raise
            for k in shard:
                weight_map[k] = fname
        if n_shards > 1:
            index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            _atomic_write_text(
                out_dir / "model.safetensors.index.json", json.dumps(index_obj, indent=2)
            )
        if args.verify:
            loaded_keys: list[str] = []
            for fname in sorted(set(weight_map.values())):
                loaded = st_load_file(str(out_dir / fname))
                for k, t in loaded.items():
                    loaded_keys.append(k)
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite exported tensor {k} in {fname}")
            _assert_no_zipsr_keys(loaded_keys)
            summary["verified"] = True
    elif export_fmt == "pt":
        n_shards = len(shards)
        for i, shard in enumerate(shards, start=1):
            fname = "model.pt" if n_shards == 1 else f"model-{i:05d}-of-{n_shards:05d}.pt"
            _atomic_torch_save(shard, out_dir / fname)
            for k in shard:
                weight_map[k] = fname
        if n_shards > 1:
            index_obj = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
            _atomic_write_text(out_dir / "model.pt.index.json", json.dumps(index_obj, indent=2))
        if args.verify:
            loaded_keys = []
            for fname in sorted(set(weight_map.values())):
                loaded = _load_obj(out_dir / fname, fmt="pt")
                for k, t in loaded.items():
                    loaded_keys.append(k)
                    if not torch.isfinite(t).all():
                        raise RuntimeError(f"Non-finite exported tensor {k} in {fname}")
            _assert_no_zipsr_keys(loaded_keys)
            summary["verified"] = True
    else:
        raise ValueError(f"Unsupported --export-format={export_fmt!r}")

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
        help="Regroup converted param_groups using split_zipsr_named_params (requires --model-state).",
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

    p_bnb = sub.add_parser("from-bnb", help="Convert bitsandbytes 8-bit AdamW -> ZipSR Schema v2.")
    _add_target_flags(p_bnb)

    p_ao = sub.add_parser("from-torchao", help="Convert torchao OptimState4bit -> ZipSR Schema v2.")
    _add_target_flags(p_ao)
    p_ao.add_argument("--nibble-order", default="high_first", choices=["high_first", "low_first"])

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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _ensure_torch()
    if args.command == "from-adamw":
        return _convert_to_zipsr_cmd(args, "adamw")
    if args.command == "from-bnb":
        return _convert_to_zipsr_cmd(args, "bnb")
    if args.command == "from-torchao":
        return _convert_to_zipsr_cmd(args, "torchao")
    if args.command == "to-adamw":
        return _to_adamw_cmd(args)
    if args.command == "export-hf":
        return _export_hf_cmd(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
