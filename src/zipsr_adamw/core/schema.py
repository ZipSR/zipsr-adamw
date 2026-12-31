# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Canonical Schema v2 state validation, serialization, and deserialization."""
from __future__ import annotations
import copy
import math
import warnings
from array import array
from typing import Any
import torch
import torch.distributed as dist
import torch.nn as nn
from ..quant import validate_m_codebook_meta
from .primitives import unwrap_local
from .schema_meta import (
    MODE_TO_INT as MODE_TO_INT, STATE_KEY_EXPECTED_DTYPES,
    ZIPSR_STATE_SCHEMA_VERSION as ZIPSR_STATE_SCHEMA_VERSION, _assert_no_dataclasses,
    build_state_meta as build_state_meta, resolve_logical_param_shape, validate_group_hparams,
    validate_state_meta as validate_state_meta,
)
from .state_subclass import ZipSRState4Bit
from .step_cpu import moe_expert_state_geometry
SUPPORTED_MODES: tuple[str, ...] = (
    "fp32_master",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
    "bf16_rtn_eco050",
)
REQUIRED_META_KEYS: tuple[str, ...] = (
    "schema_version",
    "mode",
    "block_size",
    "philox_rounds",
    "use_l1_lut",
    "use_cautious",
    "cautious_2d_only",
    "m_nf4_sr",
    "emb_state_fp32",
)
def validate_state_tensor_dtypes(state_map: dict[Any, dict[str, Any]]) -> None:
    """Validate dtypes of all state entries (plain tensors, DTensors, and `ZipSRState4Bit`)."""
    for pid, st in state_map.items():
        for k, v in st.items():
            if k == "step":
                continue
            v_local = unwrap_local(v) if isinstance(v, torch.Tensor) else v
            if isinstance(v_local, ZipSRState4Bit):
                if (
                    v_local.codes.dtype is not torch.uint8
                    or v_local.scale.dtype is not torch.float32
                ):
                    raise ValueError(
                        f"Invalid ZipSRState4Bit internal dtypes for param {pid}[{k}]: "
                        f"codes={v_local.codes.dtype}, scale={v_local.scale.dtype}"
                    )
                continue
            expected = STATE_KEY_EXPECTED_DTYPES.get(k)
            if (
                expected is not None
                and isinstance(v_local, torch.Tensor)
                and v_local.dtype != expected
            ):
                raise ValueError(
                    f"State dtype mismatch for param {pid}[{k}]: "
                    f"got {v_local.dtype}, expected {expected}"
                )
def serialize_state_dict(optimizer: Any, sd: dict[str, Any]) -> dict[str, Any]:
    """Attach Schema v2 `zipsr_meta`, `ema_world_size`, and JSON-safe `param_shapes` metadata."""
    meta = optimizer._build_meta()
    ws = int(meta["ema_world_size"])
    pid_to_shape: dict[Any, list[int]] = {}
    for g_live, g_saved in zip(optimizer.param_groups, sd.get("param_groups", []), strict=False):
        for p_live, pid_saved in zip(
            g_live.get("params", ()), g_saved.get("params", ()), strict=False
        ):
            pid_to_shape[pid_saved] = [int(d) for d in resolve_logical_param_shape(p_live)]
    param_shapes: dict[str, list[int]] = {}
    for pid, st in list(sd.get("state", {}).items()):
        if not isinstance(st, dict):
            continue
        needs_copy = False
        st_copy = st
        if "ema_grad_norm" in st and "ema_world_size" not in st:
            st_copy = dict(st_copy)
            st_copy["ema_world_size"] = ws
            needs_copy = True
        cur_ps = st.get("param_shape")
        if "param_shape" in st:
            st_copy = dict(st_copy) if needs_copy else dict(st)
            st_copy.pop("param_shape", None)
            needs_copy = True
        if "m_q" in st_copy:
            if cur_ps is not None and tuple(int(d) for d in cur_ps) != (0,):
                param_shapes[str(pid)] = [int(d) for d in cur_ps]
            elif pid in pid_to_shape:
                param_shapes[str(pid)] = pid_to_shape[pid]
        for k, v in st_copy.items():
            if not isinstance(v, (torch.Tensor, int, float)):
                raise ValueError(
                    f"Non-DCP-safe state leaf for param {pid}[{k}]: got {type(v).__name__}; "
                    "expected torch.Tensor, int, or float."
                )
        if needs_copy:
            sd["state"][pid] = st_copy
    if param_shapes:
        meta["param_shapes"] = param_shapes
    _assert_no_dataclasses(meta, "zipsr_meta")
    _assert_no_dataclasses(sd.get("param_groups", ()), "param_groups")
    sd["zipsr_meta"] = meta
    slot_tables = _serialize_slot_tables(optimizer)
    if slot_tables:
        sd["zipsr_slot_tables"] = slot_tables
    return sd
def _index_live_params(optimizer: Any) -> dict[int, Any]:
    return {idx: p for idx, p in enumerate(p for g in optimizer.param_groups for p in g.get("params", ()))}
def _serialize_slot_tables(optimizer: Any) -> dict[str, dict[str, Any]]:
    tables = getattr(optimizer, "_lazy_slot_tables", None)
    if not tables:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for g_idx, p_live in _index_live_params(optimizer).items():
        entry = tables.get(id(p_live))
        if entry is None:
            continue
        sched = entry["schedule"]
        out[str(g_idx)] = {
            "num_slots": int(entry["tracker"].num_slots),
            "m_state": entry["m_state"].detach().cpu().clone(),
            "v_state": entry["v_state"].detach().cpu().clone(),
            "last_step": entry["tracker"].last_step.detach().cpu().clone(),
            "cum_log_wd": [float(x) for x in sched.cum_log_wd],
            "lrs": [float(x) for x in getattr(sched, "_lrs", ())],
            "keep_lrs": bool(getattr(sched, "keep_lrs", False)),
            "beta1": float(entry["beta1"]),
            "beta2": float(entry["beta2"]),
            "eps": float(entry["eps"]),
            "policy": str(entry["policy"]),
            "cold_wd_policy": str(entry["cold_wd_policy"]),
        }
    return out
def _prepare_slot_tables_load(
    optimizer: Any, raw_tables: Any, map_device: torch.device | None,
) -> list[tuple[dict[str, Any], dict[str, Any], torch.device]]:
    if raw_tables is None:
        return []
    if not isinstance(raw_tables, dict):
        raise ValueError(f"zipsr_slot_tables must be a dict, got {type(raw_tables).__name__}")
    idx_map = _index_live_params(optimizer)
    live_tables = getattr(optimizer, "_lazy_slot_tables", {})
    plan: list[tuple[dict[str, Any], dict[str, Any], torch.device]] = []
    for k, saved in raw_tables.items():
        try:
            g_idx = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid zipsr_slot_tables key {k!r}") from exc
        p_live = idx_map.get(g_idx)
        entry = live_tables.get(id(p_live)) if p_live is not None else None
        if entry is None:
            raise ValueError(f"zipsr_slot_tables[{k!r}] has no registered lazy slot table on live optimizer.")
        if not isinstance(saved, dict):
            raise ValueError(f"zipsr_slot_tables[{k!r}] must be a dict.")
        exp_slots = int(entry["tracker"].num_slots)
        if int(saved.get("num_slots", -1)) != exp_slots:
            raise ValueError(f"zipsr_slot_tables[{k!r}] num_slots mismatch: got {saved.get('num_slots')!r}, expected {exp_slots}")
        for tk in ("m_state", "v_state", "last_step"):
            tv = saved.get(tk)
            exp_t = entry["tracker"].last_step if tk == "last_step" else entry[tk]
            if not isinstance(tv, torch.Tensor) or tuple(tv.shape) != tuple(exp_t.shape):
                raise ValueError(f"zipsr_slot_tables[{k!r}][{tk!r}] shape mismatch.")
        cum = saved.get("cum_log_wd")
        if not isinstance(cum, (list, tuple, array)) or len(cum) < 1:
            raise ValueError(f"zipsr_slot_tables[{k!r}]['cum_log_wd'] must be a non-empty sequence.")
        dev = unwrap_local(p_live).device if map_device is None else torch.device(map_device)
        plan.append((entry, saved, dev))
    return plan
def _apply_slot_tables_load(plan: list[tuple[dict[str, Any], dict[str, Any], torch.device]]) -> None:
    from .moe_lazy_decay import validate_adamw_lazy_policy, validate_cold_wd_policy
    for entry, saved, dev in plan:
        entry["m_state"].copy_(saved["m_state"].to(device=entry["m_state"].device, dtype=entry["m_state"].dtype))
        entry["v_state"].copy_(saved["v_state"].to(device=entry["v_state"].device, dtype=entry["v_state"].dtype))
        entry["tracker"].last_step.copy_(saved["last_step"].to(device=entry["tracker"].last_step.device, dtype=entry["tracker"].last_step.dtype))
        sched = entry["schedule"]
        sched._cum_log_wd = array("d", (float(x) for x in saved["cum_log_wd"]))
        sched.keep_lrs = bool(saved.get("keep_lrs", sched.keep_lrs))
        sched._lrs = [float(x) for x in saved.get("lrs", ())] if sched.keep_lrs else []
        entry["beta1"], entry["beta2"], entry["eps"] = float(saved["beta1"]), float(saved["beta2"]), float(saved["eps"])
        entry["policy"] = validate_adamw_lazy_policy(str(saved["policy"]))
        entry["cold_wd_policy"] = validate_cold_wd_policy(str(saved["cold_wd_policy"]))
        del dev
def run_load_state_dict_with_hooks(optimizer: Any, state_dict: dict[str, Any], load_fn: Any) -> None:
    """Invoke PyTorch `_optimizer_load_state_dict_{pre,post}_hooks` around `load_fn`."""
    cur_sd = state_dict
    for hook in list((getattr(optimizer, "_optimizer_load_state_dict_pre_hooks", None) or {}).values()):
        res = hook(optimizer, cur_sd)
        if res is not None:
            cur_sd = res
    load_fn(cur_sd)
    for hook in list((getattr(optimizer, "_optimizer_load_state_dict_post_hooks", None) or {}).values()):
        hook(optimizer)
def deserialize_load_state_dict(
    optimizer: Any,
    state_dict: dict[str, Any],
    *,
    load_hparams: bool = True,
    strict_meta: bool = True,
    allow_dcp_stripped: bool = True,
    _map_device: torch.device | None = None,
) -> None:
    """Validate and load a Schema v2 `state_dict` into `optimizer`."""
    if strict_meta and "dion_meta" in state_dict:
        raise ValueError("Cross-optimizer load rejected: unexpected top-level 'dion_meta' (expected 'zipsr_meta').")
    if strict_meta and "zipsr_muon_meta" in state_dict:
        raise ValueError("Cross-optimizer load rejected: unexpected top-level 'zipsr_muon_meta' (expected 'zipsr_meta').")
    meta = state_dict.get("zipsr_meta")
    ema_ws: Any = None
    if meta is None:
        if strict_meta and not allow_dcp_stripped:
            raise ValueError("Checkpoint is missing required 'zipsr_meta' header (Schema v2).")
        if strict_meta and allow_dcp_stripped and not optimizer._warned_dcp_stripped_meta:
            optimizer._warned_dcp_stripped_meta = True
            warnings.warn(
                "Checkpoint is missing top-level 'zipsr_meta' (likely stripped by PyTorch DCP "
                "get_state_dict); proceeding with tensor dtype/shape/block_size validation. "
                "Pass allow_dcp_stripped=False to fail closed on missing headers.",
                UserWarning,
                stacklevel=3,
            )
        saved_st_scan = state_dict.get("state", {})
        live_cb = str(getattr(optimizer, "m_codebook", "nf4"))
        if isinstance(saved_st_scan, dict):
            has_untagged_mq = False
            saw_cb_tag = False
            for _st_v in saved_st_scan.values():
                if not isinstance(_st_v, dict):
                    continue
                if _st_v.get("ema_world_size") is not None and ema_ws is None:
                    ema_ws = _st_v.get("ema_world_size")
                mq_raw = unwrap_local(_st_v["m_q"]) if "m_q" in _st_v else None
                if isinstance(mq_raw, ZipSRState4Bit):
                    saw_cb_tag = True
                    validate_m_codebook_meta({"m_codebook": mq_raw.kind}, {"m_codebook": live_cb})
                elif _st_v.get("m_codebook") is not None:
                    saw_cb_tag = True
                    validate_m_codebook_meta(_st_v, {"m_codebook": live_cb})
                elif "m_q" in _st_v:
                    has_untagged_mq = True
            if live_cb != "nf4" and has_untagged_mq and not saw_cb_tag:
                raise ValueError(f"DCP-stripped checkpoint lacks m_codebook tag for {live_cb!r}.")
    else:
        if not isinstance(meta, dict):
            raise ValueError(f"zipsr_meta must be a dict, got {type(meta).__name__}")
        if strict_meta:
            optimizer._validate_meta(meta)
        else:
            validate_m_codebook_meta(meta, {"m_codebook": str(getattr(optimizer, "m_codebook", "nf4"))})  # fmt: skip
        ema_ws = meta.get("ema_world_size")
    if (
        ema_ws is not None
        and dist.is_available()
        and dist.is_initialized()
        and int(ema_ws) != int(dist.get_world_size())
    ):
        warnings.warn(
            f"Checkpoint ema_world_size={int(ema_ws)} differs from live "
            f"world_size={int(dist.get_world_size())}. Call "
            "validate_or_rescale_ema_norm_for_world_size(state_dict, target_world_size=...) "
            "before load_state_dict() to rescale shard-local ema_grad_norm.",
            UserWarning,
            stacklevel=3,
        )
    saved_groups = state_dict["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError(
            f"loaded state dict has {len(saved_groups)} param groups, "
            f"expected {len(optimizer.param_groups)}. For staged unfreezing resume, "
            "invoke unfreeze_module_for_zipsr(...) to match Phase 2 groups before load_state_dict()."
        )
    param_lens = [len(g["params"]) for g in optimizer.param_groups]
    saved_lens = [len(g["params"]) for g in saved_groups]
    if param_lens != saved_lens:
        raise ValueError(
            f"loaded state dict param_group sizes {saved_lens} do not match live {param_lens}"
        )
    id_map: dict[Any, nn.Parameter] = {}
    for g_live, g_saved in zip(optimizer.param_groups, saved_groups, strict=True):
        for p_live, p_saved_id in zip(g_live["params"], g_saved["params"], strict=True):
            id_map[p_saved_id] = p_live
    saved_state = state_dict["state"]
    optimizer._validate_state_tensor_dtypes(saved_state)
    meta_shapes = meta.get("param_shapes", {}) if isinstance(meta, dict) else {}
    new_state: dict[nn.Parameter, dict[str, Any]] = {}
    for saved_pid, st_dict in saved_state.items():
        p_live = id_map.get(saved_pid)
        if p_live is None:
            continue
        p_local = unwrap_local(p_live)
        logical_shape = resolve_logical_param_shape(p_live)
        raw_meta_sh = (
            meta_shapes.get(str(saved_pid), meta_shapes.get(saved_pid))
            if isinstance(meta_shapes, dict)
            else None
        )
        if p_local.numel() == 0:
            ms_tup = tuple(int(d) for d in raw_meta_sh) if raw_meta_sh is not None else ()
            ls_tup = tuple(int(d) for d in st_dict["param_shape"]) if st_dict.get("param_shape") is not None else ()  # fmt: skip
            if ms_tup and ms_tup != (0,):
                logical_shape = ms_tup
            elif ls_tup and ls_tup != (0,):
                logical_shape = ls_tup
            elif not logical_shape or logical_shape == (0,):
                raise ValueError(f"Missing logical shape for empty/offloaded param {saved_pid}; supply zipsr_meta['param_shapes'] or logical-shape registry (DCP stripped? check allow_dcp_stripped=False).")  # fmt: skip
        p_numel = int(math.prod(logical_shape))
        target_dev = p_local.device if _map_device is None else torch.device(_map_device)
        cached_info = optimizer._param_index_cache.get(id(p_live))
        live_group = cached_info[0] if cached_info is not None else None
        is_cap = optimizer.capturable or bool(
            live_group.get("capturable", False) if live_group is not None else False
        )
        loaded_entry: dict[str, Any] = {}
        for k, v in st_dict.items():
            if k == "step":
                if isinstance(v, torch.Tensor):
                    if is_cap:
                        loaded_entry["step"] = (
                            v.to(device=target_dev, dtype=torch.float32).clone().reshape(())
                        )
                    else:
                        loaded_entry["step"] = v.to(device=target_dev).clone()
                else:
                    if is_cap:
                        loaded_entry["step"] = torch.tensor(
                            float(v), dtype=torch.float32, device=target_dev
                        )
                    else:
                        loaded_entry["step"] = int(v)
            elif isinstance(v, torch.Tensor):
                v_local = unwrap_local(v)
                if isinstance(v_local, ZipSRState4Bit):
                    if v_local.block_size != optimizer.block_size:
                        raise ValueError(
                            f"State block_size mismatch for param {saved_pid}[{k}]: "
                            f"got {v_local.block_size}, expected {optimizer.block_size}"
                        )
                    if tuple(v_local._shape) != logical_shape:
                        raise ValueError(
                            f"State shape mismatch for param {saved_pid}[{k}]: "
                            f"got {tuple(v_local._shape)}, expected {logical_shape}"
                        )
                    loaded_entry[k] = v.to(device=target_dev, dtype=v_local.dtype).clone()
                else:
                    _validate_loaded_plain_state_shape(
                        k, v_local, saved_pid, st_dict, logical_shape, p_numel, optimizer.block_size
                    )
                    expected_dt = STATE_KEY_EXPECTED_DTYPES.get(k, v_local.dtype)
                    loaded_entry[k] = v.to(device=target_dev, dtype=expected_dt).clone()
            else:
                loaded_entry[k] = copy.deepcopy(v)
        new_state[p_live] = loaded_entry
    slot_plan = _prepare_slot_tables_load(optimizer, state_dict.get("zipsr_slot_tables"), _map_device)
    optimizer.state.clear()
    for p_live, st_entry in new_state.items():
        optimizer.state[p_live] = st_entry
    if slot_plan:
        _apply_slot_tables_load(slot_plan)
    if load_hparams:
        for g_live, g_saved in zip(optimizer.param_groups, saved_groups, strict=True):
            for k, v in g_saved.items():
                if k == "params":
                    continue
                if k == "lr" and isinstance(g_live.get("lr"), torch.Tensor):
                    val_f = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
                    g_live["lr"].fill_(val_f)
                elif k == "param_names":
                    g_live["param_names"] = list(v)
                else:
                    g_live[k] = copy.deepcopy(v)
            validate_group_hparams(g_live)
    optimizer._fp32_state_decision_cache.clear()
    optimizer._mt_cache.clear()
    host_step_map = getattr(optimizer, "_param_step_host", None)
    if isinstance(host_step_map, dict):
        host_step_map.clear()
    fp8_reg = getattr(optimizer, "_fp8_epilogue_targets", None)
    if fp8_reg:
        for _tgt in fp8_reg.values():
            _tgt.invalidate()
def _validate_loaded_plain_state_shape(
    k: str,
    v_local: torch.Tensor,
    saved_pid: Any,
    st_dict: dict[str, Any],
    logical_shape: tuple[int, ...],
    p_numel: int,
    block_size: int,
) -> None:
    is_moe_st = "expert_steps" in st_dict and len(logical_shape) >= 3
    if k in ("ema_grad_norm", "ema_norm_step"):
        if v_local.ndim != 0:
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[{k}]: "
                f"expected 0-D scalar tensor, got shape {tuple(v_local.shape)}"
            )
    elif k == "expert_steps":
        if len(logical_shape) < 3 or tuple(v_local.shape) != (int(logical_shape[0]),):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
    elif is_moe_st and k in ("m_q", "v_q"):
        n_e, _e_ne, b_e = moe_expert_state_geometry(logical_shape)
        exp_sh = (n_e, b_e, block_size // 2)
        if tuple(v_local.shape) != exp_sh:
            raise ValueError(
                f"MoE state shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)}, expected {exp_sh}"
            )
    elif is_moe_st and k in ("m_scale", "v_scale"):
        n_e, _e_ne, b_e = moe_expert_state_geometry(logical_shape)
        exp_sh2 = (n_e, b_e)
        if tuple(v_local.shape) != exp_sh2:
            raise ValueError(
                f"MoE state shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)}, expected {exp_sh2}"
            )
    elif k in ("m_q", "v_q") and v_local.numel() * 2 != p_numel:
        raise ValueError(
            f"State shape mismatch for param {saved_pid}[{k}]: "
            f"got {v_local.numel()} bytes, expected {p_numel // 2}"
        )
    elif k in ("m_scale", "v_scale") and v_local.numel() * block_size != p_numel:
        raise ValueError(
            f"State block_size/shape mismatch for param {saved_pid}[{k}]: "
            f"got {v_local.numel()} scales for numel={p_numel}, block_size={block_size}"
        )
    elif is_moe_st and k == "kahan_i8":
        n_e, e_ne, _b_e = moe_expert_state_geometry(logical_shape)
        exp_ksh = (n_e, e_ne)
        if tuple(v_local.shape) != exp_ksh:
            raise ValueError(
                f"MoE state shape mismatch for param {saved_pid}[{k}]: "
                f"got {tuple(v_local.shape)}, expected {exp_ksh}"
            )
    elif k == "kahan_i8" and v_local.numel() != p_numel:
        raise ValueError(
            f"State shape mismatch for param {saved_pid}[{k}]: "
            f"got {v_local.numel()}, expected {p_numel}"
        )
    elif k in ("exp_avg", "exp_avg_sq") and tuple(v_local.shape) != logical_shape:
        raise ValueError(
            f"State shape mismatch for param {saved_pid}[{k}]: "
            f"got {tuple(v_local.shape)}, expected {logical_shape}"
        )
    elif k == "v_row":
        if len(logical_shape) < 2 or tuple(v_local.shape) != (int(logical_shape[0]),):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[v_row]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
    elif k == "m_q_i8":
        v_dim = int(logical_shape[0]) if len(logical_shape) >= 2 else 0
        d_dim = p_numel // v_dim if v_dim > 0 else -1
        if len(logical_shape) < 2 or tuple(v_local.shape) != (v_dim, d_dim):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[m_q_i8]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
    elif k == "m_scale_i8":
        v_dim = int(logical_shape[0]) if len(logical_shape) >= 2 else 0
        d_dim = p_numel // v_dim if v_dim > 0 else -1
        n_blk = (d_dim + block_size - 1) // block_size if d_dim >= 0 else -1
        if len(logical_shape) < 2 or tuple(v_local.shape) != (v_dim, n_blk):
            raise ValueError(
                f"State shape mismatch for param {saved_pid}[m_scale_i8]: "
                f"got {tuple(v_local.shape)} for param shape {logical_shape}"
            )
from .state_subclass import (  # noqa: E402, F401
    _StateProbeStats,
    compute_state_probe_stats,
    migrate_v1_state_dict,
)
