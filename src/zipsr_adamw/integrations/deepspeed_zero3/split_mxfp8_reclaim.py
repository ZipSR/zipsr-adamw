# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Phase B subgroup isolation & `2.0 B/2D-p` flat buffer reclaim (`EXP-2`, `<= 260 L`)."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from ..split_mxfp8 import (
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
) -> SplitMXFP8ParamGroup:
    """Partition model parameters into `smx_2d`, `bf16_sensitive`, and `fp32_1d`."""
    smx, sens, fp1d = [], [], []
    for name, p in named_params:
        fsh = tuple(int(d) for d in getattr(p, "ds_shape", p.shape))
        if len(fsh) < 2 or "norm" in name.lower() or "bias" in name.lower():
            fp1d.append((name, p))
        elif is_split_mxfp8_eligible(name, fsh, world_size, num_layers=num_layers):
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
) -> SplitMXFP8Shard:
    smx = SplitMXFP8Tensor(
        sh.e4m3_u8.view(torch.float8_e4m3fn), sh.ue8m0_u8,
        sh.s4_packed_u8, sh.orig_shard_shape, sh.orig_shard_shape,
    )
    w_f32 = dequantize_split_mxfp8(smx, dtype=torch.float32)
    w_next = update_fn(w_f32, g_raw.reshape(sh.orig_shard_shape).to(dtype=torch.float32))
    g_off = sh.rank * sh.orig_shard_shape[0] * sh.orig_shard_shape[1]
    q = quantize_split_mxfp8(
        w_next, base_seed=int(base_seed), step_counter=int(step_int),
        philox_rounds=int(philox_rounds), global_elem_offset=g_off,
    )
    return SplitMXFP8Shard(
        q.e4m3_data.view(torch.uint8).contiguous(), q.shared_ue8m0.contiguous(),
        q.s4_residual.contiguous(), sh.orig_shard_shape, sh.full_shape, sh.world_size, sh.rank,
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

    def _reclaim_one_subgroup(self, z3_opt: Any, sg: int, registry: SplitMXFP8AllGatherRegistry) -> int:
        self._validate_shards_finite(z3_opt, sg, registry)
        f16 = z3_opt.fp16_partitioned_groups_flat[sg]
        self._orig_flats16[sg], self._orig_flats32[sg] = f16, z3_opt.fp32_partitioned_groups_flat[sg]
        empty_ph = torch.empty(0, dtype=f16.dtype, device=f16.device)
        z3_opt.fp16_partitioned_groups_flat[sg] = empty_ph
        z3_opt.fp32_partitioned_groups_flat[sg] = empty_ph
        for p in z3_opt.fp16_groups[sg]:
            self._orig_ds_tensors[int(p.ds_id)] = p.ds_tensor
            p.ds_tensor = torch.empty(0, dtype=p.ds_tensor.dtype, device=p.ds_tensor.device)
        return int(f16.numel() * f16.element_size())

    def _fallback_phase_a(self, reason: str) -> dict[str, Any]:
        self.phase_active, self.reason = "phase_a", reason
        return {"phase_active": "phase_a", "reason": reason, "reclaimed_bytes": 0, "smx_subgroups": []}

    def reclaim_flat_buffers(
        self, z3_opt: Any, registry: SplitMXFP8AllGatherRegistry,
        *, deepspeed_version: str | None = None, ds_config: Mapping[str, Any] | None = None,
        status_enum: Any = None,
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
        self._z3_opt, self.smx_subgroups = z3_opt, pure
        reclaimed = sum(self._reclaim_one_subgroup(z3_opt, sg, registry) for sg in sorted(pure))
        self._install_bypass_hooks(z3_opt, status_enum)
        self.reclaimed_bytes, self.phase_active, self.reason = reclaimed, "phase_b", hook_chk[1]
        return {"phase_active": "phase_b", "reason": hook_chk[1], "reclaimed_bytes": reclaimed, "smx_subgroups": sorted(pure)}

    def step_reclaimed_subgroup(
        self,
        sub_group_id: int,
        registry: SplitMXFP8AllGatherRegistry,
        *,
        update_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        base_seed: int = 0,
        step_counter: int | None = None,
        philox_rounds: int = 7,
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
                )
                updated += 1
        finally:
            self.captured_grads.pop(sg, None)
        self._step_counts[sg] = step_int
        return updated

    def restore(self) -> None:
        if self._z3_opt is None:
            return
        if self._orig_prep is not None:
            self._z3_opt._prepare_sub_group = self._orig_prep
        if self._orig_reassign is not None:
            self._z3_opt._reassign_or_swap_out_partitioned_parameters = self._orig_reassign
        for sg, f16 in self._orig_flats16.items():
            self._z3_opt.fp16_partitioned_groups_flat[sg] = f16
            self._z3_opt.fp32_partitioned_groups_flat[sg] = self._orig_flats32[sg]
            for p in self._z3_opt.fp16_groups[sg]:
                if int(p.ds_id) in self._orig_ds_tensors:
                    p.ds_tensor = self._orig_ds_tensors[int(p.ds_id)]
        self.phase_active, self.reclaimed_bytes = "phase_a", 0


__all__ = [
    "PhaseBReclaimController", "SplitMXFP8ParamGroup",
    "build_split_mxfp8_param_groups", "check_subgroup_purity",
]
