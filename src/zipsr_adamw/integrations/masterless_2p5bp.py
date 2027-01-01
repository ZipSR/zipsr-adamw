# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Masterless `<= 2.50-2.56 B/2D-p` assembly entrypoints (`EXP-2`, submodule export only).

`WBF-POL-02` dual-scope disclosure: controlled 2D `Split-MXFP8` `AllGather` wire reduction is
`-49.95%` (`1.000977 B/p` vs BF16 `2.00 B/p`, `s4_bytes_on_wire == 0`); `14B-70B` mixed
whole-model effective reduction is `-27.7%..-30.4%`. Final qualification label is set to explicit
opt-in `EXPERIMENTAL_SFT_RLVR_PREFERRED` per `Pod C r8` `2.0B` `kjj0/finewebedu10B-gpt2` silicon
(`A1 - A0 = +0.003764 nats > +0.0020`, `nonfinite = 0`, zero new DeepSpeed private `AllGather` hooks).
Kept as a submodule export so `docs/PUBLIC_ABI.json` stays `0-diff` (`Δcore = 0`, `Δkernels = 0`).
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
import importlib
from typing import Any, Literal
import warnings

from .deepspeed_zero3.split_mxfp8_gather import SplitMXFP8AllGatherRegistry
from .deepspeed_zero3.split_mxfp8_reclaim import (
    PhaseBReclaimController,
    SplitMXFP8ParamGroup,
    build_split_mxfp8_param_groups,
)
from .split_mxfp8 import MXFP8_S4_SCALE_DEFAULT

BPP_WEIGHT_SPLIT_MXFP8: float = 1.0 + 1.0 / 1024.0 + 0.5
BPP_OPT_MUON_INT8: float = 1.0 + 1.0 / 128.0
BPP_OPT_MUON_ASM_4BIT: float = 0.5 + 1.0 / 16.0
BPP_OPT_ADAMW_4BIT: float = 1.0 + 1.0 / 16.0
BPP_OPT_ADAMW_TAIL_VROW: float = 0.5 + 1.0 / 16.0 + 1.0 / 1024.0
QUALIFICATION_STATUS: str = "EXPERIMENTAL_SFT_RLVR_PREFERRED"
WIRE_REDUCTION_2D_PCT: float = -49.95
WIRE_REDUCTION_MIXED_RANGE_PCT: tuple[float, float] = (-27.7, -30.4)
_WARNED_MASTERLESS_ENTRYPOINTS: set[tuple[str, str]] = set()


def reset_masterless_2p5bp_warnings() -> None:
    """Clear one-shot `EXPERIMENTAL_SFT_RLVR_PREFERRED` warning latch (test helper)."""
    _WARNED_MASTERLESS_ENTRYPOINTS.clear()


def enforce_masterless_2p5bp_workload_guard(
    *,
    workload: Literal["sft_rlvr", "pretrain"] = "sft_rlvr",
    allow_experimental_pretrain: bool = False,
    entrypoint: str = "enable_masterless_2p5bp",
) -> str:
    """Fail-closed guard blocking default `workload='pretrain'` under `EXPERIMENTAL_SFT_RLVR_PREFERRED`."""
    wl = str(workload).strip().lower()
    if wl not in ("sft_rlvr", "pretrain"):
        raise ValueError(f"Unsupported workload={workload!r}; expected 'sft_rlvr' or 'pretrain'.")
    if not isinstance(allow_experimental_pretrain, bool):
        raise TypeError(
            f"allow_experimental_pretrain must be a bool, got {type(allow_experimental_pretrain).__name__}."
        )
    if wl == "pretrain" and not allow_experimental_pretrain:
        raise ValueError(
            f"{entrypoint}(workload='pretrain') is blocked under QUALIFICATION_STATUS="
            f"{QUALIFICATION_STATUS!r}; default from-scratch pretraining remains 3.0625 B/p "
            "(bf16_sr_noeco). Pass allow_experimental_pretrain=True to explicitly opt in."
        )
    latch_key = (str(entrypoint), wl)
    if latch_key not in _WARNED_MASTERLESS_ENTRYPOINTS:
        _WARNED_MASTERLESS_ENTRYPOINTS.add(latch_key)
        warnings.warn(
            f"{entrypoint} uses Split-MXFP8 with QUALIFICATION_STATUS={QUALIFICATION_STATUS!r} "
            f"(workload={wl!r}); not promoted to default from-scratch pretraining (3.0625 B/p).",
            UserWarning,
            stacklevel=3,
        )
    return wl


@dataclass
class Masterless2p5BPBundle:
    """Handle bundle returned by `enable_masterless_2p5bp_{muon,adamw}`."""

    backend: str
    optimizer_family: str
    opt_bpp: float
    registry: SplitMXFP8AllGatherRegistry
    param_groups: SplitMXFP8ParamGroup
    reclaim: PhaseBReclaimController | None
    reclaim_report: dict[str, Any]
    tetraback_handles: list[Any]
    qualification_status: str = QUALIFICATION_STATUS


def _maybe_attach_tetraback(model: Any, enabled: bool, tetraback_cfg: Any) -> list[Any]:
    if not enabled:
        return []
    tb_mod = importlib.import_module(".mxfp4_tetraback", __package__)
    cfg = tb_mod.TetraBackConfig(enabled=True) if tetraback_cfg is None else tetraback_cfg
    return list(tb_mod.attach_tetraback_activation_hooks(model, cfg))


def _assemble_masterless(
    model: Any, *, optimizer_family: str, opt_bpp: float, backend: str = "zero3",
    z3_opt: Any = None, named_params: Iterable[tuple[str, Any]] | None = None,
    world_size: int | None = None, rank: int | None = None, phase_b_reclaim: bool = True,
    enable_tetraback: bool = False, tetraback_cfg: Any = None, ds_config: Mapping[str, Any] | None = None,
    deepspeed_version: str | None = None, num_layers: int | None = None,
    dist_allgather_fn: Any = None, multi_handle_cls: Any = None, status_enum: Any = None,
    ag_handle_cls: Any = None,
    workload: Literal["sft_rlvr", "pretrain"] = "sft_rlvr",
    allow_experimental_pretrain: bool = False,
    sensitivity_policy: str = "legacy",
    bf16_floor_names: Collection[str] | None = None,
    bf16_floor_meta: Mapping[str, Any] | None = None,
    s4_scale: float = MXFP8_S4_SCALE_DEFAULT,
) -> Masterless2p5BPBundle:
    if backend == "fsdp2":
        raise NotImplementedError("Use pack_fsdp2_split_mxfp8_model(...) directly for FSDP2 Split-MXFP8 wrapping.")
    if backend != "zero3":
        raise ValueError(f"Unsupported backend={backend!r}; expected 'zero3' or 'fsdp2'.")
    entrypoint = "enable_masterless_2p5bp_muon" if "muon" in optimizer_family else "enable_masterless_2p5bp_adamw"
    enforce_masterless_2p5bp_workload_guard(
        workload=workload, allow_experimental_pretrain=allow_experimental_pretrain, entrypoint=entrypoint,
    )
    pairs = list(named_params) if named_params is not None else list(model.named_parameters())
    ws = int(world_size if world_size is not None else getattr(z3_opt, "dp_world_size", 1))
    pgroups = build_split_mxfp8_param_groups(
        pairs, ws, num_layers=num_layers,
        sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
    )
    reg = SplitMXFP8AllGatherRegistry()
    reclaim: PhaseBReclaimController | None = None
    rec_rep: dict[str, Any] = {"phase_active": "phase_a", "reclaimed_bytes": 0, "reason": "disabled"}
    if backend == "zero3" and z3_opt is not None:
        reg.install(
            model, z3_opt, named_params=pairs, world_size=ws, rank=rank,
            dist_allgather_fn=dist_allgather_fn, multi_handle_cls=multi_handle_cls,
            status_enum=status_enum, ag_handle_cls=ag_handle_cls,
            deepspeed_version=deepspeed_version, ds_config=ds_config, num_layers=num_layers,
            sensitivity_policy=sensitivity_policy, bf16_floor_names=bf16_floor_names,
            bf16_floor_meta=bf16_floor_meta, s4_scale=s4_scale,
        )
        if phase_b_reclaim:
            reclaim = PhaseBReclaimController()
            rec_rep = reclaim.reclaim_flat_buffers(
                z3_opt, reg, deepspeed_version=deepspeed_version,
                ds_config=ds_config, status_enum=status_enum,
            )
    tb_handles = _maybe_attach_tetraback(model, enable_tetraback, tetraback_cfg)
    return Masterless2p5BPBundle(backend, optimizer_family, float(opt_bpp), reg, pgroups, reclaim, rec_rep, tb_handles)


def enable_masterless_2p5bp_muon(
    model: Any, *, opt_mode: str = "int8", **kwargs: Any,
) -> Masterless2p5BPBundle:
    """Assemble masterless Split-MXFP8 + ZipSR-Muon (`int8`: `2.508789`, `4bit`: `2.063477 B/2D-p`)."""
    if opt_mode not in ("int8", "asm_4bit"):
        raise ValueError(f"Unsupported Muon opt_mode={opt_mode!r}; expected 'int8' or 'asm_4bit'.")
    bpp = BPP_OPT_MUON_INT8 if opt_mode == "int8" else BPP_OPT_MUON_ASM_4BIT
    return _assemble_masterless(model, optimizer_family=f"zipsr_muon_{opt_mode}", opt_bpp=bpp, **kwargs)


def enable_masterless_2p5bp_adamw(
    model: Any, *, tail_contracted: bool = False, **kwargs: Any,
) -> Masterless2p5BPBundle:
    """Assemble masterless Split-MXFP8 + ZipSR-AdamW (`2.563477` or tail `2.064453 B/2D-p`)."""
    bpp = BPP_OPT_ADAMW_TAIL_VROW if tail_contracted else BPP_OPT_ADAMW_4BIT
    fam = "zipsr_adamw_tail_vrow" if tail_contracted else "zipsr_adamw_4bit"
    return _assemble_masterless(model, optimizer_family=fam, opt_bpp=bpp, **kwargs)


def audit_persistent_bpp(
    bundle: Masterless2p5BPBundle, *, non_smx_params: int = 0, non_smx_bpp: float = 2.0,
) -> dict[str, Any]:
    """Return measured 2D/all persistent B/p, reclaimed bytes, wire s4 bytes, and active phase."""
    reg = bundle.registry
    smx_elems = sum(s.orig_shard_shape[0] * s.orig_shard_shape[1] for s in reg.shards.values())
    smx_w_bytes = sum(s.persistent_bytes() for s in reg.shards.values())
    phase = str(bundle.reclaim_report.get("phase_active", "phase_a"))
    reclaimed = int(bundle.reclaim_report.get("reclaimed_bytes", 0))
    extra_bf16_bpp = 0.0 if phase == "phase_b" else 2.0
    measured_2d = (float(smx_w_bytes) / float(smx_elems) + extra_bf16_bpp + bundle.opt_bpp) if smx_elems > 0 else 0.0
    tot_elems = smx_elems + max(0, int(non_smx_params))
    measured_all = ((measured_2d * smx_elems + non_smx_bpp * max(0, int(non_smx_params))) / float(tot_elems)) if tot_elems > 0 else 0.0
    return {
        "measured_2d_bpp": round(measured_2d, 6),
        "measured_all_bpp": round(measured_all, 6),
        "bf16_flat_reclaimed_bytes": reclaimed,
        "s4_bytes_on_wire": int(reg.s4_bytes_on_wire),
        "phase_active": phase,
        "qualification_status": bundle.qualification_status,
        "wire_reduction_2d_pct": WIRE_REDUCTION_2D_PCT,
        "wire_reduction_mixed_range_pct": WIRE_REDUCTION_MIXED_RANGE_PCT,
    }


__all__ = [
    "BPP_OPT_ADAMW_4BIT", "BPP_OPT_ADAMW_TAIL_VROW", "BPP_OPT_MUON_ASM_4BIT",
    "BPP_OPT_MUON_INT8", "BPP_WEIGHT_SPLIT_MXFP8", "Masterless2p5BPBundle",
    "QUALIFICATION_STATUS", "WIRE_REDUCTION_2D_PCT", "WIRE_REDUCTION_MIXED_RANGE_PCT",
    "audit_persistent_bpp", "enable_masterless_2p5bp_adamw", "enable_masterless_2p5bp_muon",
    "enforce_masterless_2p5bp_workload_guard", "reset_masterless_2p5bp_warnings",
]
