# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Strict zdr2/zdr_layout_v3 guards for shared storage, stacked shards, EPLB, and draft sync."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch


def check_zdr_v3_header_versions(
    header_sig: Mapping[str, Any],
    *,
    expected_eplb_epoch: int | None,
    target_tp_topology_hash: str | None,
    error_cls: Callable[..., RuntimeError],
) -> None:
    """Validate TP topology hash, EPLB epoch, and speculative draft model version parity."""
    if target_tp_topology_hash is not None and header_sig.get("tp_topology_hash") != target_tp_topology_hash:
        raise error_cls("tp_topology_changed")
    if expected_eplb_epoch is not None:
        exp_ep = int(expected_eplb_epoch)
        top_ep = header_sig.get("eplb_epoch", header_sig.get("phys2log_epoch"))
        if top_ep is not None:
            if int(top_ep) != exp_ep:
                raise error_cls("eplb_stale_phys2log", worker_ver=int(top_ep), target_ver=exp_ep)
        elif (s_guards := header_sig.get("slice_guards")):
            for g in s_guards:
                check_slice_guard_eplb_epoch(g, expected_eplb_epoch=exp_ep, error_cls=error_cls)
        else:
            raise error_cls("eplb_epoch_missing", worker_ver=-1, target_ver=exp_ep)
    tgt_ver = header_sig.get("target_version")
    draft_ver = header_sig.get("draft_model_version")
    if draft_ver is not None or bool(header_sig.get("speculative_active", False)):
        if tgt_ver is None or draft_ver is None or int(draft_ver) != int(tgt_ver):
            raise error_cls(
                "spec_draft_version_mismatch",
                worker_ver=int(draft_ver) if draft_ver is not None else -1,
                target_ver=int(tgt_ver) if tgt_ver is not None else -1,
            )


def check_slice_guard_eplb_epoch(
    guard: Mapping[str, Any],
    *,
    expected_eplb_epoch: int | None,
    error_cls: Callable[..., RuntimeError],
) -> None:
    """Reject stale EPLB phys2log mapping epochs inside a zdr_layout_v3 slice guard."""
    ep = int(guard.get("epoch_token", 0))
    if expected_eplb_epoch is not None and ep != int(expected_eplb_epoch):
        raise error_cls("eplb_stale_phys2log", worker_ver=ep, target_ver=int(expected_eplb_epoch))
    if "phys2log_epoch" in guard and int(guard["phys2log_epoch"]) != ep:
        raise error_cls("eplb_stale_phys2log", worker_ver=int(guard["phys2log_epoch"]), target_ver=ep)


def detect_shared_storage_aliases(source: Any) -> tuple[bool, str]:
    """Detect distinct parameter names sharing one untyped_storage pointer (vllm#78628)."""
    if isinstance(source, Mapping):
        items: Iterable[tuple[Any, Any]] = source.items()
    elif callable(getattr(source, "named_parameters", None)):
        try:
            items = source.named_parameters(remove_duplicate=False)
        except TypeError:
            items = source.named_parameters()
    else:
        return False, ""
    ptr_owner: dict[int, str] = {}
    for raw_name, tensor in items:
        if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0 or bool(getattr(tensor, "is_meta", False)):
            continue
        ptr = int(tensor.untyped_storage().data_ptr())
        if ptr == 0:
            continue
        name = str(raw_name)
        prev = ptr_owner.get(ptr)
        if prev is not None and prev != name:
            return True, f"shared_storage_alias:{prev}=={name}"
        ptr_owner[ptr] = name
    return False, ""


def _check_stacked_groups(
    present: set[str],
    groups: Mapping[str, Iterable[str]],
    error_cls: Callable[..., RuntimeError],
) -> None:
    for grp_name, members in groups.items():
        req = [str(m) for m in members]
        hits = [m for m in req if m in present]
        if hits and len(hits) != len(req):
            missing = [m for m in req if m not in present]
            raise error_cls(f"partial_stacked_shard:{grp_name}:missing={','.join(missing)}")


def _check_shard_counts(
    loaded: Mapping[str, int],
    expected: Mapping[str, int],
    error_cls: Callable[..., RuntimeError],
) -> None:
    for name, exp_cnt in expected.items():
        got_cnt = int(loaded.get(name, 0))
        if got_cnt != int(exp_cnt):
            raise error_cls(
                f"partial_stacked_shard:{name}", worker_ver=got_cnt, target_ver=int(exp_cnt)
            )


def validate_stacked_shard_completeness(
    present_names: Iterable[str],
    *,
    stacked_shard_groups: Mapping[str, Iterable[str]] | None = None,
    loaded_shard_counts: Mapping[str, int] | None = None,
    expected_shard_counts: Mapping[str, int] | None = None,
    error_cls: type[RuntimeError] | None = None,
) -> None:
    """Reject partial fused/stacked shards (e.g. gate_up_proj / qkv_proj, vllm#77967)."""
    if error_cls is None:
        from .delta_math import AnchorFullSyncRequired

        error_cls = AnchorFullSyncRequired
    present = {str(n) for n in present_names}
    if stacked_shard_groups:
        _check_stacked_groups(present, stacked_shard_groups, error_cls)
    if loaded_shard_counts is not None and expected_shard_counts is not None:
        _check_shard_counts(loaded_shard_counts, expected_shard_counts, error_cls)


def check_offload_map_and_draft_lock(label: str, obj: Any) -> str:
    """Flag `_param_to_cpu_storage` maps and unlocked speculative draft models."""
    p2c = getattr(obj, "_param_to_cpu_storage", None)
    if isinstance(p2c, Mapping) and len(p2c) > 0:
        return f"{label}._param_to_cpu_storage:n={len(p2c)}"
    for attr in ("speculative_config", "draft_model", "drafter"):
        spec_obj = getattr(obj, attr, None)
        if spec_obj is not None and spec_obj is not False and not bool(getattr(obj, "_atomic_draft_version_lock", False)):
            return f"{label}.{attr}:no_atomic_draft_lock"
    return ""


def check_model_eplb_and_aliases(model: Any, *, use_load_plan: bool) -> str:
    """Reject stale EPLB phys2log versions and shared storage aliases under load_plan."""
    for flag in ("enable_eplb", "quantizes_on_load", "allow_rocm_bf16x3_router_gemm", "eplb_stale_phys2log", "eplb_rebalance_pending"):
        if bool(getattr(model, flag, False)):
            return f"model_{flag}"
    p2l_ver = getattr(model, "phys2log_version", None)
    tgt_p2l_ver = getattr(model, "target_phys2log_version", None)
    if p2l_ver is not None and tgt_p2l_ver is not None and int(p2l_ver) != int(tgt_p2l_ver):
        return f"eplb_stale_phys2log:{int(p2l_ver)}!={int(tgt_p2l_ver)}"
    if use_load_plan:
        alias_bad, alias_detail = detect_shared_storage_aliases(model)
        if alias_bad:
            return alias_detail
    return ""


__all__ = [
    "check_model_eplb_and_aliases",
    "check_offload_map_and_draft_lock",
    "check_slice_guard_eplb_epoch",
    "check_zdr_v3_header_versions",
    "detect_shared_storage_aliases",
    "validate_stacked_shard_completeness",
]
