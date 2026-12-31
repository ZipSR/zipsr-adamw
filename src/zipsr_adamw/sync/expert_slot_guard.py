# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paged MoE expert-slot sync protocol guard (`F-PT-06`)."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_VALID_EXPERT_BACKING_STORES: frozenset[str] = frozenset({"pinned_host", "mmap_cold"})
_HEX_MASK_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]+)$")


@dataclass(frozen=True, slots=True)
class ExpertSlotSyncGuard:
    """Immutable sync protocol header guarding paged MoE expert slots (`F-PT-06`)."""

    layer_name: str
    num_experts: int
    slot_version: int
    dirty_expert_mask_hex: str
    lazy_flushed: bool
    backing_store_kind: str = "pinned_host"


def _validate_one_expert_guard(
    g: ExpertSlotSyncGuard,
    expected_versions: Mapping[str, int] | None,
    require_flushed: bool,
) -> tuple[str, int, str]:
    from .delta_math import AnchorFullSyncRequired

    if not g.layer_name or not isinstance(g.layer_name, str):
        raise ValueError("ExpertSlotSyncGuard.layer_name must be a non-empty string.")
    if int(g.num_experts) <= 0:
        raise ValueError(f"ExpertSlotSyncGuard({g.layer_name!r}).num_experts must be > 0.")
    if g.backing_store_kind not in _VALID_EXPERT_BACKING_STORES:
        raise ValueError(
            f"Unsupported backing_store_kind={g.backing_store_kind!r}; expected {sorted(_VALID_EXPERT_BACKING_STORES)}."
        )
    if require_flushed and not bool(g.lazy_flushed):
        raise ValueError("Refusing unsynced lazy experts; call flush_lazy_experts() before RLVR push.")
    ver = int(g.slot_version)
    if ver < 0:
        raise AnchorFullSyncRequired("expert_slot_version_mismatch", worker_ver=ver, target_ver=0)
    if expected_versions is not None and g.layer_name in expected_versions:
        exp_v = int(expected_versions[g.layer_name])
        if ver != exp_v:
            raise AnchorFullSyncRequired("expert_slot_version_mismatch", worker_ver=ver, target_ver=exp_v)
    m = _HEX_MASK_RE.match(str(g.dirty_expert_mask_hex or "").strip())
    if m is None:
        raise ValueError(f"Invalid dirty_expert_mask_hex for {g.layer_name!r}: {g.dirty_expert_mask_hex!r}")
    mask_int = int(m.group(1), 16)
    if mask_int >> int(g.num_experts):
        raise ValueError(
            f"dirty_expert_mask_hex for {g.layer_name!r} sets bits >= num_experts={int(g.num_experts)}."
        )
    return g.layer_name, ver, f"0x{mask_int:x}"


def validate_expert_slot_sync_header(
    guards: Iterable[ExpertSlotSyncGuard],
    *,
    expected_versions: Mapping[str, int] | None = None,
    require_flushed: bool = True,
) -> dict[str, Any]:
    """Validate paged MoE expert slot guards and return a signed layout signature entry."""
    from .delta_math import _fnv1a64_hex

    slot_versions: dict[str, int] = {}
    dirty_masks: dict[str, str] = {}
    digest_items: list[str] = []
    for g in guards:
        layer_nm, ver, norm_hex = _validate_one_expert_guard(g, expected_versions, require_flushed)
        if layer_nm in slot_versions:
            raise ValueError(f"Duplicate ExpertSlotSyncGuard for layer {layer_nm!r}.")
        slot_versions[layer_nm] = ver
        dirty_masks[layer_nm] = norm_hex
        digest_items.append(f"{layer_nm}:{int(g.num_experts)}:{ver}:{norm_hex}:{g.backing_store_kind}")
    digest_items.sort()
    if expected_versions is not None:
        from .delta_math import AnchorFullSyncRequired

        for layer_nm, exp_v in expected_versions.items():
            if layer_nm not in slot_versions:
                raise AnchorFullSyncRequired(
                    f"missing_expert_slot_guard:{layer_nm}",
                    worker_ver=-1,
                    target_ver=int(exp_v),
                )
    return {
        "count": len(slot_versions),
        "slot_versions": slot_versions,
        "dirty_expert_masks": dirty_masks,
        "expert_slot_table_hash": _fnv1a64_hex(digest_items),
    }


__all__ = ["ExpertSlotSyncGuard", "validate_expert_slot_sync_header"]
