# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Phase B subgroup isolation & `2.0 B/2D-p` flat buffer reclaim (`EXP-2`, `<= 260 L`)."""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ..split_mxfp8 import (
    MXFP8_S4_SCALE_DEFAULT,
    SplitMXFP8Tensor,
    _validate_no_e4m3_nan,
    _validate_no_e8m0_nan,
    dequantize_split_mxfp8,
    quantize_split_mxfp8,
)
from .split_mxfp8_gather import SplitMXFP8AllGatherRegistry, SplitMXFP8Shard, is_split_mxfp8_eligible
from .version_guards import probe_split_mxfp8_phase_b_hooks


@dataclass(frozen=True)
class SplitMXFP8ParamGroup:
    """Strictly disjoint optimizer param groups preventing Phase B subgroup mixing."""

    smx_2d: list[tuple[str, Any]]
    bf16_sensitive: list[tuple[str, Any]]
    fp32_1d: list[tuple[str, Any]]

    def as_param_groups(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tag, bucket in (("smx_2d", self.smx_2d), ("bf16_sensitive", self.bf16_sensitive), ("fp32_1d", self.fp32_1d)):
            if bucket:
                out.append({"params": [p for _, p in bucket], "name": tag})
        return out


def build_split_mxfp8_param_groups(
    named_params: Iterable[tuple[str, Any]], world_size: int, *, num_layers: int | None = None,
    sensitivity_policy: str = "legacy", bf16_floor_names: Collection[str] | None = None,
) -> SplitMXFP8ParamGroup:
    """Partition model parameters into `smx_2d`, `bf16_sensitive`, and `fp32_1d`."""
    smx, sens, fp1d = [], [], []
    for name, p in named_params:
        fsh = tuple(int(d) for d in getattr(p, "ds_shape", p.shape))
        if len(fsh) < 2 or "norm" in name.lower() or "bias" in name.lower():
            fp1d.append((name, p))
        elif is_split_mxfp8_eligible(
            name, fsh, world_size, num_layers=num_layers,
            sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
        ):
            smx.append((name, p))
        else:
            sens.append((name, p))
    return SplitMXFP8ParamGroup(smx, sens, fp1d)


def check_subgroup_purity(z3_opt: Any, registry: SplitMXFP8AllGatherRegistry) -> tuple[set[int], str]:
    """Return pure `smx_2d` subgroup IDs, or empty set if any subgroup mixes param kinds."""
    pure: set[int] = set()
    for sg, grp in enumerate(getattr(z3_opt, "fp16_groups", []) or []):
        in_smx = sum(1 for p in grp if int(p.ds_id) in registry.shards)
        if 0 < in_smx < len(grp):
            return set(), f"fallback_phase_a_mixed_subgroup_{sg}"
        if len(grp) > 0 and in_smx == len(grp):
            pure.add(sg)
    if not pure:
        return set(), "no_pure_smx_subgroups"
    return pure, "pure"


def _phase_b_config_ok(ds_config: Mapping[str, Any] | None, z3_opt: Any) -> tuple[bool, str]:
    zcfg = ds_config.get("zero_optimization", {}) if isinstance(ds_config, Mapping) else {}
    if not isinstance(zcfg, Mapping):
        zcfg = {}
    off_p = zcfg.get("offload_param", getattr(z3_opt, "offload_param", None))
    off_dev = str(off_p.get("device", "none") if isinstance(off_p, Mapping) else (off_p or "none")).strip().lower()
    if off_dev != "none":
        return False, f"offload_param_{off_dev}"
    if bool(zcfg.get("zero_quantized_weights", False)) or bool(getattr(z3_opt, "zero_quantized_weights", False)):
        return False, "zero_quantized_weights"
    if int(zcfg.get("zero_hpz_partition_size", getattr(z3_opt, "zero_hpz_partition_size", 1)) or 1) > 1:
        return False, "zero_hpz_partition_size_gt_1"
    return True, "ok"


def _assert_subgroup_not_available(params: Any, status_enum: Any) -> None:
    if status_enum is None:
        return
    for p in params:
        if getattr(p, "ds_status", None) != status_enum.NOT_AVAILABLE:
            raise RuntimeError(f"SMX-PHASEB: param ds_id={p.ds_id} not NOT_AVAILABLE.")


def _step_one_smx_shard(
    sh: SplitMXFP8Shard,
    g_raw: torch.Tensor,
    *,
    update_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    base_seed: int,
    step_int: int,
    philox_rounds: int,
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
) -> SplitMXFP8Shard:
    smx = SplitMXFP8Tensor(
        sh.e4m3_u8.view(torch.float8_e4m3fn), sh.ue8m0_u8,
        sh.s4_packed_u8, sh.orig_shard_shape, sh.orig_shard_shape, s4_scale=float(sh.s4_scale),
    )
    w_f32 = dequantize_split_mxfp8(smx, dtype=torch.float32)
    w_next = update_fn(w_f32, g_raw.reshape(sh.orig_shard_shape).to(dtype=torch.float32))
    g_off = sh.rank * sh.orig_shard_shape[0] * sh.orig_shard_shape[1]
    q = quantize_split_mxfp8(
        w_next, base_seed=int(base_seed), step_counter=int(step_int),
        philox_rounds=int(philox_rounds), global_elem_offset=g_off, s4_scale=float(s4_scale),
    )
    return SplitMXFP8Shard(
        q.e4m3_data.view(torch.uint8).contiguous(), q.shared_ue8m0.contiguous(),
        q.s4_residual.contiguous(), sh.orig_shard_shape, sh.full_shape, sh.world_size, sh.rank, q.s4_scale,
    )


_TensorMeta = tuple[tuple[int, ...], torch.dtype, torch.device]


def _dequant_param_shard(sh: SplitMXFP8Shard, meta: _TensorMeta) -> torch.Tensor:
    smx = SplitMXFP8Tensor(
        sh.e4m3_u8.view(torch.float8_e4m3fn), sh.ue8m0_u8,
        sh.s4_packed_u8, sh.orig_shard_shape, sh.orig_shard_shape, s4_scale=float(sh.s4_scale),
    )
    return dequantize_split_mxfp8(smx, dtype=meta[1]).to(device=meta[2]).reshape(meta[0])


def _restore_one_subgroup_backup(
    z3_opt: Any, sg: int, f16: torch.Tensor, f32: torch.Tensor,
    orig_ds: Mapping[int, torch.Tensor],
) -> None:
    z3_opt.fp16_partitioned_groups_flat[sg] = f16
    z3_opt.fp32_partitioned_groups_flat[sg] = f32
    for p in z3_opt.fp16_groups[sg]:
        pid = int(p.ds_id)
        if pid in orig_ds:
            p.ds_tensor = orig_ds[pid]


def _rebuild_subgroup_from_registry(
    z3_opt: Any,
    sg: int,
    registry: SplitMXFP8AllGatherRegistry,
    flat16_meta: Mapping[int, _TensorMeta],
    flat32_meta: Mapping[int, _TensorMeta],
    ds_meta: Mapping[int, _TensorMeta],
) -> None:
    f16_meta = flat16_meta[sg]
    f32_meta = flat32_meta[sg]
    parts: list[torch.Tensor] = []
    for p in z3_opt.fp16_groups[sg]:
        pid = int(p.ds_id)
        rebuilt = _dequant_param_shard(registry.shards[pid], ds_meta[pid])
        p.ds_tensor = rebuilt
        parts.append(rebuilt.to(dtype=f16_meta[1], device=f16_meta[2]).reshape(-1))
    flat16 = torch.zeros(f16_meta[0], dtype=f16_meta[1], device=f16_meta[2])
    if parts:
        cat_1d = torch.cat(parts)
        flat16.reshape(-1)[: cat_1d.numel()].copy_(cat_1d)
    z3_opt.fp16_partitioned_groups_flat[sg] = flat16
    z3_opt.fp32_partitioned_groups_flat[sg] = (
        flat16 if f32_meta == f16_meta
        else flat16.to(dtype=f32_meta[1], device=f32_meta[2]).reshape(f32_meta[0])
    )


class PhaseBReclaimController:
    """Bypass `_prepare_sub_group` & `_reassign_*` for pure `smx_2d` subgroups to free `2.0 B/p`."""

    def __init__(self) -> None:
        self.phase_active: str = "phase_a"
        self.reason: str = "not_started"
        self.smx_subgroups: set[int] = set()
        self.reclaimed_bytes: int = 0
        self.captured_grads: dict[int, list[torch.Tensor | None]] = {}
        self._step_counts: dict[int, int] = {}
        self._orig_prep: Any = None
        self._orig_reassign: Any = None
        self._orig_flats16: dict[int, torch.Tensor] = {}
        self._orig_flats32: dict[int, torch.Tensor] = {}
        self._orig_ds_tensors: dict[int, torch.Tensor] = {}
        self._flat16_meta: dict[int, _TensorMeta] = {}
        self._flat32_meta: dict[int, _TensorMeta] = {}
        self._ds_tensor_meta: dict[int, _TensorMeta] = {}
        self._registry: SplitMXFP8AllGatherRegistry | None = None
        self._z3_opt: Any = None

    def _validate_shards_finite(self, z3_opt: Any, sg: int, registry: SplitMXFP8AllGatherRegistry) -> None:
        for p in z3_opt.fp16_groups[sg]:
            sh = registry.shards[int(p.ds_id)]
            _validate_no_e8m0_nan(sh.ue8m0_u8)
            _validate_no_e4m3_nan(sh.e4m3_u8)

    def _install_bypass_hooks(self, z3_opt: Any, status_enum: Any) -> None:
        orig_prep = z3_opt._prepare_sub_group
        orig_reas = z3_opt._reassign_or_swap_out_partitioned_parameters
        self._orig_prep, self._orig_reassign = orig_prep, orig_reas

        def _wrapped_prepare(sub_group_id: int) -> Any:
            sg = int(sub_group_id)
            if sg in self.smx_subgroups:
                avg_map = getattr(z3_opt, "averaged_gradients", {})
                entry = avg_map.get(sg, [])
                self.captured_grads[sg] = [t.detach() if t is not None else None for t in entry]
                return None
            return orig_prep(sub_group_id)

        def _wrapped_reassign(sub_group_id: int) -> Any:
            sg = int(sub_group_id)
            if sg not in self.smx_subgroups:
                return orig_reas(sub_group_id)
            self.captured_grads.pop(sg, None)
            _assert_subgroup_not_available(z3_opt.fp16_groups[sg], status_enum)
            return None

        z3_opt._prepare_sub_group = _wrapped_prepare
        z3_opt._reassign_or_swap_out_partitioned_parameters = _wrapped_reassign

    def _reclaim_one_subgroup(
        self, z3_opt: Any, sg: int, *, keep_restore_backup: bool = False,
    ) -> int:
        f16 = z3_opt.fp16_partitioned_groups_flat[sg]
        f32 = z3_opt.fp32_partitioned_groups_flat[sg]
        self._flat16_meta[sg] = (tuple(f16.shape), f16.dtype, f16.device)
        self._flat32_meta[sg] = (tuple(f32.shape), f32.dtype, f32.device)
        if keep_restore_backup:
            self._orig_flats16[sg], self._orig_flats32[sg] = f16, f32
        empty_ph = torch.empty(0, dtype=f16.dtype, device=f16.device)
        z3_opt.fp16_partitioned_groups_flat[sg] = empty_ph
        z3_opt.fp32_partitioned_groups_flat[sg] = empty_ph
        for p in z3_opt.fp16_groups[sg]:
            pid = int(p.ds_id)
            dt = p.ds_tensor
            self._ds_tensor_meta[pid] = (tuple(dt.shape), dt.dtype, dt.device)
            if keep_restore_backup:
                self._orig_ds_tensors[pid] = dt
            p.ds_tensor = torch.empty(0, dtype=dt.dtype, device=dt.device)
        return int(f16.numel() * f16.element_size())

    def _fallback_phase_a(self, reason: str) -> dict[str, Any]:
        self.phase_active, self.reason = "phase_a", reason
        return {"phase_active": "phase_a", "reason": reason, "reclaimed_bytes": 0, "smx_subgroups": []}

    def reclaim_flat_buffers(
        self, z3_opt: Any, registry: SplitMXFP8AllGatherRegistry,
        *, deepspeed_version: str | None = None, ds_config: Mapping[str, Any] | None = None,
        status_enum: Any = None, keep_restore_backup: bool = False,
    ) -> dict[str, Any]:
        """Reclaim `2.0 B/2D-p` flat BF16 buffers for pure `smx_2d` subgroups (auto fallback to Phase A)."""
        cfg_chk = _phase_b_config_ok(ds_config, z3_opt)
        if not cfg_chk[0]:
            return self._fallback_phase_a(cfg_chk[1])
        hook_chk = probe_split_mxfp8_phase_b_hooks(z3_opt, deepspeed_version=deepspeed_version)
        if not hook_chk[0]:
            return self._fallback_phase_a(hook_chk[1])
        pure, pur_rsn = check_subgroup_purity(z3_opt, registry)
        if not pure:
            return self._fallback_phase_a(pur_rsn)
        sorted_pure = sorted(pure)
        for sg in sorted_pure:
            self._validate_shards_finite(z3_opt, sg, registry)
        self._orig_flats16.clear()
        self._orig_flats32.clear()
        self._orig_ds_tensors.clear()
        self._flat16_meta.clear()
        self._flat32_meta.clear()
        self._ds_tensor_meta.clear()
        self._z3_opt = z3_opt
        self._registry = registry
        self.smx_subgroups = set(sorted_pure)
        keep_bak = bool(keep_restore_backup)
        reclaimed = sum(
            self._reclaim_one_subgroup(z3_opt, sg, keep_restore_backup=keep_bak)
            for sg in sorted_pure
        )
        self._install_bypass_hooks(z3_opt, status_enum)
        self.reclaimed_bytes, self.phase_active, self.reason = reclaimed, "phase_b", hook_chk[1]
        return {"phase_active": "phase_b", "reason": hook_chk[1], "reclaimed_bytes": reclaimed, "smx_subgroups": sorted_pure}

    def step_reclaimed_subgroup(
        self,
        sub_group_id: int,
        registry: SplitMXFP8AllGatherRegistry,
        *,
        update_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        base_seed: int = 0,
        step_counter: int | None = None,
        philox_rounds: int = 7,
        s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
    ) -> int:
        """Step reclaimed pure `smx_2d` subgroup directly from `captured_grads` (`NOTE-MODA-WAVE2-01`)."""
        sg = int(sub_group_id)
        if self._z3_opt is None or sg not in self.smx_subgroups:
            raise RuntimeError(f"SMX-PHASEB: subgroup {sg} is not an active reclaimed smx_2d subgroup.")
        grads = self.captured_grads.get(sg)
        if grads is None:
            raise RuntimeError(f"SMX-PHASEB: missing captured_grads for reclaimed subgroup {sg}.")
        step_int = (self._step_counts.get(sg, 0) + 1) if step_counter is None else int(step_counter)
        updated = 0
        try:
            for p, g_raw in zip(self._z3_opt.fp16_groups[sg], grads, strict=True):
                if g_raw is None:
                    continue
                pid = int(p.ds_id)
                registry.shards[pid] = _step_one_smx_shard(
                    registry.shards[pid], g_raw, update_fn=update_fn,
                    base_seed=base_seed, step_int=step_int, philox_rounds=philox_rounds,
                    s4_scale=s4_scale,
                )
                updated += 1
        finally:
            self.captured_grads.pop(sg, None)
        self._step_counts[sg] = step_int
        return updated

    def restore(self, registry: SplitMXFP8AllGatherRegistry | None = None) -> None:
        if self._z3_opt is None:
            return
        if self._orig_prep is not None:
            self._z3_opt._prepare_sub_group = self._orig_prep
        if self._orig_reassign is not None:
            self._z3_opt._reassign_or_swap_out_partitioned_parameters = self._orig_reassign
        if self._orig_flats16:
            for sg, f16 in self._orig_flats16.items():
                _restore_one_subgroup_backup(
                    self._z3_opt, sg, f16, self._orig_flats32[sg], self._orig_ds_tensors
                )
        elif self._flat16_meta:
            reg = registry if registry is not None else self._registry
            if reg is None:
                raise ValueError("restore() requires registry when keep_restore_backup=False.")
            for sg in sorted(self._flat16_meta):
                _rebuild_subgroup_from_registry(
                    self._z3_opt, sg, reg,
                    self._flat16_meta, self._flat32_meta, self._ds_tensor_meta,
                )
        self._orig_flats16.clear()
        self._orig_flats32.clear()
        self._orig_ds_tensors.clear()
        self._flat16_meta.clear()
        self._flat32_meta.clear()
        self._ds_tensor_meta.clear()
        self.smx_subgroups = set()
        self.phase_active, self.reclaimed_bytes = "phase_a", 0


__all__ = [
    "PhaseBReclaimController", "SplitMXFP8ParamGroup",
    "build_split_mxfp8_param_groups", "check_subgroup_purity",
]
