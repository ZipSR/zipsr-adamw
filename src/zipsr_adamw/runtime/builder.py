# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Turnkey `ZipSRBundle` and `build_zipsr_adamw` factory."""
from __future__ import annotations
import logging
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
import torch
import torch.nn as nn
from ..controller import DEFAULT_TRANSIENT_FP32_MIN_GA, ZipsrEmb32StepController
from ..core.config import KernelConfig, MoEConfig, PrecisionConfig, resolve_optimizer_configs
from ..core.grouping_policy import is_inside_repeating_block as _is_inside_repeating_block
from ..core.primitives import unwrap_local
from ..distributed.mesh_ddp import DDPTransientFP32GradController
from ..grouping import (
    _SSM_FP32_TOKENS,
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    ParamOverrideRule,
    _collect_module_maps,
    _is_conv_param_name,
    _name_matches_patterns,
    is_modality_fp32_param_name,
    match_exempt_cautious_param_ids,
    split_zipsr_named_params,
    split_zipsr_param_groups,
)
if TYPE_CHECKING:
    from ..optim import ZipSRAdamW
_GROUPING_LOGGER = logging.getLogger("zipsr_adamw")
_UNSET: Any = object()
@dataclass
class ZipSRBundle:
    """Turnkey bundle returned by `build_zipsr_adamw` / `build_zipsr_preset`."""
    optimizer: ZipSRAdamW
    controller: ZipsrEmb32StepController | None
    ddp_controller: DDPTransientFP32GradController | None
    emb_param_ids: set[int]
    norm_param_ids: set[int]
    ema: Any | None = None
    target_ema_handle: Any | None = None
    anchor: Any | None = None
    grouping_summary: dict[str, Any] = field(default_factory=dict)
def _collapse_param_pattern(name: str) -> str:
    if not name:
        return "<unnamed>"
    return ".".join("N" if seg.isdigit() else seg for seg in str(name).split("."))
def _classify_fp32_param(name: str, p: torch.Tensor, pid: int, is_emb: bool, is_norm: bool, adaln_ids: set[int], conv_ids: set[int]) -> str:
    if is_emb:
        return "embeddings"
    if name and _name_matches_patterns(name, _SSM_FP32_TOKENS):
        return "ssm"
    if pid in adaln_ids:
        return "adaln"
    if is_norm:
        return "norms"
    if pid in conv_ids or (name and _is_conv_param_name(name, p)):
        return "conv"
    if name and is_modality_fp32_param_name(name):
        return "modality"
    return "other"
def _cast_quant_groups_to_bf16(
    groups: Sequence[Mapping[str, Any]], mode: str, emb_ids: set[int], norm_ids: set[int],
    extra_skip: set[int] | frozenset[int] = frozenset(), warn: bool = False,
) -> None:
    cast_count, has_bf16 = 0, False
    for grp in groups:
        if bool(grp.get("fp32_state", False)) or str(grp.get("mode", mode)) == "fp32_master":
            continue
        p_names = grp.get("param_names") or [""] * len(grp["params"])
        for name, p in zip(p_names, grp["params"], strict=True):
            if name and (_name_matches_patterns(name, ("lora_a", "lora_b")) or is_modality_fp32_param_name(name)):
                continue
            p_loc = unwrap_local(p)
            if not (p_loc.is_floating_point() and p_loc.ndim >= 2):
                continue
            if p_loc.dtype == torch.float32 and id(p) not in emb_ids and id(p) not in norm_ids and id(p) not in extra_skip:
                p.data = p.data.to(dtype=torch.bfloat16)
                cast_count += 1
                has_bf16 = True
            elif p_loc.dtype == torch.bfloat16:
                has_bf16 = True
    if warn and (cast_count > 0 or has_bf16) and (emb_ids or norm_ids):
        warnings.warn(
            f"build_zipsr_adamw cast {cast_count} 2D parameter(s) to BF16 while keeping promoted "
            "embeddings/norms in FP32. Run forward passes under torch.amp.autocast(..., dtype=torch.bfloat16) "
            "or pass cast_2d_to_bf16=False to avoid mixed-dtype Linear errors.",
            UserWarning,
            stacklevel=3,
        )


def _emit_grouping_logs(summary: dict[str, Any], mode: str, fp32_warn_threshold: float) -> None:
    _GROUPING_LOGGER.info(
        "ZipSR grouping (mode=%s, trainable=%d): quant_4bit=%d (%.2f%%), row_v_int8_m=%d (%.2f%%), fp32_state=%d (%.2f%%)",
        mode,
        summary["total_trainable_params"],
        summary["quant_4bit_params"],
        summary["quant_4bit_fraction"] * 100.0,
        summary["row_v_int8_m_params"],
        summary["row_v_int8_m_fraction"] * 100.0,
        summary["fp32_state_params"],
        summary["fp32_state_fraction"] * 100.0,
    )
    bd = summary["fp32_breakdown"]
    _GROUPING_LOGGER.info(
        "ZipSR fp32 breakdown: embeddings=%d, norms=%d, ssm=%d, adaln=%d, conv=%d, modality=%d, other=%d",
        bd["embeddings"],
        bd["norms"],
        bd["ssm"],
        bd["adaln"],
        bd["conv"],
        bd["modality"],
        bd["other"],
    )
    top_items = summary["top_fp32_patterns"]
    top_str = (
        ", ".join(
            f"{it['pattern']}(n={it['count']}, {it['params']} params, {it['fraction'] * 100.0:.2f}%)"
            for it in top_items
        )
        if top_items
        else "none"
    )
    _GROUPING_LOGGER.info("ZipSR top fp32 patterns: %s", top_str)
    if (
        float(fp32_warn_threshold) > 0.0
        and mode != "fp32_master"
        and summary["total_trainable_params"] > 0
        and summary["fp32_state_fraction"] > float(fp32_warn_threshold)
    ):
        top_w = ", ".join(
            f"{it['pattern']} ({it['params']} params, {it['fraction'] * 100.0:.2f}%)"
            for it in top_items
        )
        warnings.warn(
            f"ZipSR FP32-state trainable parameters are {summary['fp32_state_fraction'] * 100.0:.2f}% "
            f"({summary['fp32_state_params']}/{summary['total_trainable_params']}), exceeding "
            f"fp32_warn_threshold={float(fp32_warn_threshold) * 100.0:.1f}%. Top FP32 patterns: {top_w or 'none'}.",
            UserWarning,
            stacklevel=3,
        )
def _collect_unfreeze_targets(model: nn.Module, module_or_prefix: nn.Module | str | Iterable[nn.Parameter], existing_ids: set[int]) -> list[tuple[str, nn.Parameter]]:
    prefix = module_or_prefix.rstrip(".") if isinstance(module_or_prefix, str) else ""
    target_ids = set() if isinstance(module_or_prefix, str) else {id(p) for p in (module_or_prefix.parameters() if isinstance(module_or_prefix, nn.Module) else module_or_prefix)}
    matched: list[tuple[str, nn.Parameter]] = []
    seen: set[int] = set()
    for name, p in model.named_parameters(remove_duplicate=False):
        pid = id(p)
        hit = (bool(prefix) and (name == prefix or name.startswith(prefix + "."))) if isinstance(module_or_prefix, str) else (pid in target_ids)
        if hit and pid not in seen:
            seen.add(pid)
            if not p.requires_grad:
                p.requires_grad_(True)
            if pid not in existing_ids:
                matched.append((str(name), p))
    return matched
def _promote_adaln_in_groups(q_grps: list[dict[str, Any]], f_grps: list[dict[str, Any]], promo_ids: set[int]) -> list[dict[str, Any]]:
    split_q, flags = [], {"zipsr_norm": True, "fp32_state": True, "cautious_exempt": True, "weight_decay": 0.0}
    for grp in q_grps:
        if any(id(p) in promo_ids for p in grp["params"]) and not all(id(p) in promo_ids for p in grp["params"]):
            pairs = list(zip(grp["params"], grp.get("param_names") or [""] * len(grp["params"]), [id(p) in promo_ids for p in grp["params"]], strict=False))
            if (reg := [(p, n) for p, n, h in pairs if not h]):
                split_q.append({**grp, "params": [x[0] for x in reg], "param_names": [x[1] for x in reg]})
            f_grps.append({**grp, "params": [p for p, _, h in pairs if h], "param_names": [n for _, n, h in pairs if h], **flags})
        else:
            if any(id(p) in promo_ids for p in grp["params"]):
                grp.update(flags)
            split_q.append(grp)
    for grp in f_grps:
        if any(id(p) in promo_ids for p in grp["params"]):
            grp.update(flags)
    return split_q
def _accumulate_group_summary(
    grp: Mapping[str, Any], mode: str, adaln_ids: set[int], conv_ids: set[int],
    seen_ids: set[int], counts: dict[str, int], bd: dict[str, int], fp32_patterns: dict[str, list[int]],
) -> None:
    is_f = bool(grp.get("fp32_state", False)) or str(grp.get("mode", mode)) == "fp32_master"
    is_e, is_n, is_r = bool(grp.get("zipsr_emb", False)), bool(grp.get("zipsr_norm", False)), bool(grp.get("emb_row_v_int8_m", False))
    for name, p in zip(grp.get("param_names") or [""] * len(grp["params"]), grp["params"], strict=True):
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        n_el = int(unwrap_local(p).numel())
        counts["total"] += n_el
        if is_f:
            counts["f_p"] += n_el
            counts["f_t"] += 1
            bd[_classify_fp32_param(name, p, id(p), is_e, is_n, adaln_ids, conv_ids)] += n_el
            ent = fp32_patterns.setdefault(_collapse_param_pattern(name), [0, 0])
            ent[0], ent[1] = ent[0] + 1, ent[1] + n_el
        elif is_r:
            counts["r_p"], counts["r_t"] = counts["r_p"] + n_el, counts["r_t"] + 1
        else:
            counts["q_p"], counts["q_t"] = counts["q_p"] + n_el, counts["q_t"] + 1
def _compute_grouping_summary(
    groups: Sequence[Mapping[str, Any]], *, mode: str, adaln_ids: set[int], conv_ids: set[int]
) -> dict[str, Any]:
    seen_ids: set[int] = set()
    counts = {"total": 0, "q_p": 0, "q_t": 0, "r_p": 0, "r_t": 0, "f_p": 0, "f_t": 0}
    bd = {"embeddings": 0, "norms": 0, "ssm": 0, "adaln": 0, "conv": 0, "modality": 0, "other": 0}
    fp32_patterns: dict[str, list[int]] = {}
    for grp in groups:
        _accumulate_group_summary(grp, mode, adaln_ids, conv_ids, seen_ids, counts, bd, fp32_patterns)
    denom = float(counts["total"])
    top_p = [{"pattern": pat, "count": c, "params": pc, "fraction": (pc / denom) if counts["total"] > 0 else 0.0} for pat, (c, pc) in sorted(fp32_patterns.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))[:3]]
    return {
        "mode": str(mode), "total_trainable_params": counts["total"],
        "quant_4bit_params": counts["q_p"], "quant_4bit_tensors": counts["q_t"],
        "quant_4bit_fraction": (counts["q_p"] / denom) if counts["total"] > 0 else 0.0,
        "row_v_int8_m_params": counts["r_p"], "row_v_int8_m_tensors": counts["r_t"],
        "row_v_int8_m_fraction": (counts["r_p"] / denom) if counts["total"] > 0 else 0.0,
        "fp32_state_params": counts["f_p"], "fp32_state_tensors": counts["f_t"],
        "fp32_state_fraction": (counts["f_p"] / denom) if counts["total"] > 0 else 0.0,
        "fp32_breakdown": bd, "top_fp32_patterns": top_p,
    }
def _resolve_build_cfgs(
    flat: dict[str, Any], *, profile: str | None, preset: str | None,
    precision: PrecisionConfig | None, kernel: KernelConfig | None, moe: MoEConfig | None, lr: float,
) -> tuple[PrecisionConfig | None, KernelConfig | None, MoEConfig | None, str | None, str, bool | None, str | None, bool, float]:
    from ..core.grouping_policy import normalize_emb_state_mode, resolve_preset
    if profile is not None or precision is not None or kernel is not None or moe is not None:
        p_cfg, k_cfg, m_cfg, prof_name, eff_wd, eff_emb_fp32 = resolve_optimizer_configs(
            profile=profile, preset=preset, precision=precision, kernel=kernel, moe=moe,
            flat=flat, unset_token=_UNSET, lr=lr, resolve_legacy_preset=resolve_preset,
        )
        return p_cfg, k_cfg, m_cfg, prof_name, p_cfg.mode, p_cfg.use_cautious, p_cfg.emb_state_mode, eff_emb_fp32, eff_wd
    mode_res, use_c_res, emb_raw = resolve_preset(preset, mode=flat["mode"], use_cautious=flat["use_cautious"], emb_state_mode=flat["emb_state_mode"])
    canon_emb, eff_emb_fp32 = normalize_emb_state_mode(emb_raw, emb_state_fp32=flat["emb_state_fp32"])
    eff_wd = 0.1 if flat["weight_decay"] is _UNSET else float(flat["weight_decay"])
    return None, None, None, preset, mode_res, use_c_res, canon_emb, eff_emb_fp32, eff_wd
def _instantiate_built_optimizer(all_groups: list[dict[str, Any]], cfgs: tuple[Any, ...], flat: dict[str, Any], common: dict[str, Any]) -> ZipSRAdamW:
    from ..optim import ZipSRAdamW as _ZipSRAdamWCls
    p_cfg, k_cfg, m_cfg, prof_name, mode, use_c, canon_emb, eff_emb_fp32, wd = cfgs
    if p_cfg is not None and k_cfg is not None and m_cfg is not None:
        opt = _ZipSRAdamWCls(all_groups, weight_decay=wd, precision=p_cfg, kernel=k_cfg, moe=m_cfg, **common)
        opt.profile_name = prof_name
        return opt
    return _ZipSRAdamWCls(
        all_groups, weight_decay=wd, mode=mode, use_cautious=use_c,
        cautious_2d_only=True if flat["cautious_2d_only"] is _UNSET else flat["cautious_2d_only"],
        cautious_max_scale=None if flat["cautious_max_scale"] is _UNSET else flat["cautious_max_scale"],
        fp32_island_cautious=None if flat["fp32_island_cautious"] is _UNSET else flat["fp32_island_cautious"],
        m_nf4_sr=False if flat["m_nf4_sr"] is _UNSET else flat["m_nf4_sr"],
        m_codebook="nf4" if flat["m_codebook"] is _UNSET else flat["m_codebook"],
        emb_state_fp32=eff_emb_fp32, emb_state_mode=canon_emb,
        eco_ef_gain=flat["eco_ef_gain"],
        eco_ef_cap=0.15 if flat["eco_ef_cap"] is _UNSET else flat["eco_ef_cap"],
        use_triton=True if flat["use_triton"] is _UNSET else flat["use_triton"],
        use_l1_lut=True if flat["use_l1_lut"] is _UNSET else flat["use_l1_lut"],
        triton_num_warps=flat["triton_num_warps"], triton_num_stages=flat["triton_num_stages"],
        triton_maxnreg=flat["triton_maxnreg"], triton_waves_per_eu=flat["triton_waves_per_eu"],
        blocks_per_program=flat["blocks_per_program"], mt_max_numel=flat["mt_max_numel"],
        capturable=False if flat["capturable"] is _UNSET else flat["capturable"],
        expert_chunked_3d=False if flat["expert_chunked_3d"] is _UNSET else flat["expert_chunked_3d"],
        lazy_expert_step=False if flat["lazy_expert_step"] is _UNSET else flat["lazy_expert_step"],
        cold_wd_policy="lazy_exact" if flat["cold_wd_policy"] is _UNSET else flat["cold_wd_policy"],
        **common,
    )
def _build_bundle_controllers(model: nn.Module, optimizer: ZipSRAdamW, ctl_kw: dict[str, Any]) -> tuple[DDPTransientFP32GradController | None, ZipsrEmb32StepController | None]:
    ut, min_ga = ctl_kw["use_transient_fp32_grad"], ctl_kw["transient_fp32_min_grad_accum"]
    ddp_ctl = DDPTransientFP32GradController(
        model, optimizer, grad_accum=ctl_kw["grad_accum"],
        scale_grads_by_inv_ga=ctl_kw["scale_grads_by_inv_ga"], async_comm=ctl_kw["ddp_async_comm"],
        process_group=ctl_kw["process_group"], max_grad_norm=ctl_kw["max_grad_norm"],
        use_transient_fp32_grad=True if ut is True else (ctl_kw["grad_accum"] >= min_ga if ut == "auto" else False),
        transient_fp32_min_grad_accum=min_ga if ut == "auto" else None,
    ) if ctl_kw["use_ddp_transient_hook"] else None
    step_ctl = ZipsrEmb32StepController(
        model, optimizer, grad_accum=ctl_kw["grad_accum"], use_transient_fp32_grad=ut,
        transient_fp32_min_grad_accum=min_ga, scale_grads_by_inv_ga=ctl_kw["scale_grads_by_inv_ga"],
        step_in_backward=ctl_kw["step_in_backward"], max_grad_norm=ctl_kw["max_grad_norm"],
        per_param_clip_norm=ctl_kw["per_param_clip_norm"], lagged_global_clip=ctl_kw["lagged_global_clip"],
        lagged_clip_ema_beta=ctl_kw["lagged_clip_ema_beta"], ddp_controller=ddp_ctl,
        scaler=ctl_kw["scaler"], monitor=ctl_kw["monitor"],
    ) if ctl_kw["create_step_controller"] else None
    if step_ctl is not None:
        optimizer._step_controller = step_ctl
    return ddp_ctl, step_ctl
def _report_grouping_summary(
    summary: dict[str, Any],
    mode: str,
    log_summary: bool,
    warn_thr: float,
) -> None:
    if log_summary:
        _emit_grouping_logs(summary, mode, warn_thr)
        return
    if (
        float(warn_thr) > 0.0
        and mode != "fp32_master"
        and summary["total_trainable_params"] > 0
        and summary["fp32_state_fraction"] > float(warn_thr)
    ):
        top_w = ", ".join(
            f"{it['pattern']} ({it['params']} params, {it['fraction'] * 100.0:.2f}%)"
            for it in summary["top_fp32_patterns"]
        )
        warnings.warn(
            f"ZipSR FP32-state trainable parameters are {summary['fp32_state_fraction'] * 100.0:.2f}% "
            f"({summary['fp32_state_params']}/{summary['total_trainable_params']}), exceeding "
            f"fp32_warn_threshold={float(warn_thr) * 100.0:.1f}%. Top FP32 patterns: {top_w or 'none'}.",
            UserWarning,
            stacklevel=3,
        )


def _build_and_wire_zipsr(
    model: nn.Module,
    flat: dict[str, Any],
    cfgs: tuple[Any, ...],
    grp_kw: dict[str, Any],
    opt_kw: dict[str, Any],
    ctl_kw: dict[str, Any],
) -> ZipSRBundle:
    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if grp_kw["exempt_cautious_patterns"] is None
        else tuple(grp_kw["exempt_cautious_patterns"])
    )
    grps = split_zipsr_param_groups(
        model,
        lr=opt_kw["lr"],
        weight_decay=cfgs[8],
        betas=opt_kw["betas"],
        eps=opt_kw["eps"],
        promote_embeddings=grp_kw["promote_embeddings"],
        promote_norms=grp_kw["promote_norms"],
        emb_state_fp32=cfgs[7],
        emb_state_mode=cfgs[6],
        exempt_cautious_patterns=pats,
        conv_fp32_max_numel=grp_kw["conv_fp32_max_numel"],
        adaln_fp32_max_numel=grp_kw["adaln_fp32_max_numel"],
        promote_ssm_conv_fp32=grp_kw["promote_ssm_conv_fp32"],
        lr_rules=grp_kw["lr_rules"],
        param_overrides=grp_kw["param_overrides"],
    )
    if cfgs[4] != "fp32_master" and grp_kw["cast_2d_to_bf16"]:
        _cast_quant_groups_to_bf16(grps[0], cfgs[4], grps[2], grps[3], warn=True)
    maps = _collect_module_maps(model)
    summary = _compute_grouping_summary(grps[0] + grps[1], mode=cfgs[4], adaln_ids=maps[2], conv_ids=maps[1])
    _report_grouping_summary(
        summary, cfgs[4], grp_kw["log_grouping_summary"], grp_kw["fp32_warn_threshold"]
    )
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    opt = _instantiate_built_optimizer(
        grps[0] + grps[1], cfgs, flat, {**opt_kw, "exempt_cautious_param_ids": exempt_ids}
    )
    ctls = _build_bundle_controllers(model, opt, ctl_kw)
    return ZipSRBundle(
        optimizer=opt,
        controller=ctls[1],
        ddp_controller=ctls[0],
        emb_param_ids=grps[2],
        norm_param_ids=grps[3],
        grouping_summary=summary,
    )
def _pack_build_dicts(ns: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    fk = (
        "weight_decay", "mode", "use_cautious", "cautious_2d_only",
        "cautious_max_scale", "fp32_island_cautious", "m_nf4_sr", "m_codebook",
        "emb_state_fp32", "emb_state_mode", "eco_ef_gain", "eco_ef_cap",
        "use_triton", "use_l1_lut", "triton_num_warps", "triton_num_stages",
        "triton_maxnreg", "triton_waves_per_eu", "blocks_per_program",
        "mt_max_numel", "capturable", "expert_chunked_3d",
        "lazy_expert_step", "cold_wd_policy",
    )
    gk = (
        "exempt_cautious_patterns", "promote_embeddings", "promote_norms",
        "cast_2d_to_bf16", "conv_fp32_max_numel", "adaln_fp32_max_numel",
        "promote_ssm_conv_fp32", "lr_rules", "param_overrides",
        "log_grouping_summary", "fp32_warn_threshold",
    )
    ok = (
        "lr", "betas", "eps", "global_seed", "sharded_optimizer",
        "rank", "state_format", "monitor", "warn_non_multiple",
    )
    ck = (
        "grad_accum", "use_transient_fp32_grad", "transient_fp32_min_grad_accum",
        "scale_grads_by_inv_ga", "step_in_backward", "max_grad_norm",
        "per_param_clip_norm", "lagged_global_clip", "lagged_clip_ema_beta",
        "use_ddp_transient_hook", "ddp_async_comm", "process_group",
        "scaler", "create_step_controller", "monitor",
    )
    return (
        {k: ns[k] for k in fk},
        {k: ns[k] for k in gk},
        {**{k: ns[k] for k in ok}, "quiet_startup_summary": True},
        {k: ns[k] for k in ck},
    )
def build_zipsr_adamw(
    model: nn.Module, *, lr: float = 1e-3, weight_decay: float = _UNSET, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
    profile: str | None = None, precision: PrecisionConfig | None = None, kernel: KernelConfig | None = None, moe: MoEConfig | None = None,
    mode: str | None = None, use_cautious: bool | None = None, cautious_2d_only: bool = _UNSET, cautious_max_scale: float | None = _UNSET,
    fp32_island_cautious: bool | None = _UNSET, exempt_cautious_patterns: Sequence[str] | None = None,
    promote_embeddings: bool = True, promote_norms: bool = True, cast_2d_to_bf16: bool = True, m_nf4_sr: bool = _UNSET, m_codebook: str = _UNSET,
    emb_state_fp32: bool = False, emb_state_mode: str | None = None, preset: str | None = None, eco_ef_gain: float | None = None, eco_ef_cap: float = _UNSET,
    use_triton: bool = _UNSET, use_l1_lut: bool = _UNSET, triton_num_warps: int | None = None, triton_num_stages: int | None = None,
    triton_maxnreg: int | None = None, triton_waves_per_eu: int | None = None, blocks_per_program: int | None = None, mt_max_numel: int | None = None,
    capturable: bool = _UNSET, grad_accum: int = 1, use_transient_fp32_grad: bool | str = "auto",
    transient_fp32_min_grad_accum: int = DEFAULT_TRANSIENT_FP32_MIN_GA, scale_grads_by_inv_ga: bool = False, step_in_backward: bool = False,
    max_grad_norm: float | None = None, per_param_clip_norm: float | None = None, lagged_global_clip: bool = False, lagged_clip_ema_beta: float = 0.0,
    use_ddp_transient_hook: bool = False, ddp_async_comm: bool = True, process_group: Any | None = None, scaler: Any | None = None,
    global_seed: int = 0, sharded_optimizer: bool = False, rank: int = 0, state_format: str = "packed", create_step_controller: bool = True,
    expert_chunked_3d: bool = _UNSET, lazy_expert_step: bool = _UNSET, cold_wd_policy: str = _UNSET, monitor: Any | None = None,
    conv_fp32_max_numel: int | None = 65536, adaln_fp32_max_numel: int | None = 1_048_576, promote_ssm_conv_fp32: bool = False,
    lr_rules: Sequence[ParamOverrideRule | Mapping[str, Any]] | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]] | None = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None, warn_non_multiple: str = "summary", log_grouping_summary: bool = True, fp32_warn_threshold: float = 0.15,
) -> ZipSRBundle:
    """Build a configured `ZipSRAdamW` optimizer plus optional step/DDP controllers."""
    if use_ddp_transient_hook and step_in_backward:
        raise ValueError("use_ddp_transient_hook=True cannot be combined with step_in_backward=True.")
    from ..kernels import emb_rowv as _emb_rowv_ops  # noqa: F401
    flat, grp_kw, opt_kw, ctl_kw = _pack_build_dicts(locals())
    cfgs = _resolve_build_cfgs(flat, profile=profile, preset=preset, precision=precision, kernel=kernel, moe=moe, lr=lr)
    return _build_and_wire_zipsr(model, flat, cfgs, grp_kw, opt_kw, ctl_kw)
def _notify_unfreeze_hooks(matched: list[tuple[str, nn.Parameter]], optimizer: ZipSRAdamW, appended: list[dict[str, Any]], ema: Any, controller: Any, scheduler: Any) -> None:
    if ema is not None and hasattr(ema, "register_module"):
        ema.register_module(matched)
    if controller is not None:
        if hasattr(controller, "register_params"):
            controller.register_params([p for _n, p in matched])
        if getattr(controller, "_hook_handles", None):
            warnings.warn("unfreeze_module_for_zipsr updated controller backward hooks for newly unfrozen parameters; verify grad_accum microstep boundaries before next backward().", UserWarning, stacklevel=3)
    if scheduler is not None and hasattr(scheduler, "base_lrs") and len(scheduler.base_lrs) < len(optimizer.param_groups):
        warnings.warn(f"unfreeze_module_for_zipsr appended {len(appended)} param group(s), so optimizer has {len(optimizer.param_groups)} groups while LRScheduler tracks {len(scheduler.base_lrs)} base_lrs; rebuild the LRScheduler for Phase 2.", UserWarning, stacklevel=3)
def _unfreeze_impl(
    model: nn.Module,
    module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: ZipSRAdamW,
    lr: float | None,
    weight_decay: float | None,
    betas: tuple[float, float] | None,
    eps: float | None,
    lr_rules: Any,
    param_overrides: Any,
    cast_2d_to_bf16: bool,
    conv_fp32_max_numel: int | None,
    adaln_fp32_max_numel: int | None,
    ema: Any,
    controller: Any,
    scheduler: Any,
) -> list[dict[str, Any]]:
    matched = _collect_unfreeze_targets(
        model,
        module_or_prefix,
        set(optimizer._param_index_cache.keys()),
    )
    if not matched:
        return []
    maps = _collect_module_maps(model)
    promo_ids = {
        id(p) for nm, p in matched
        if id(p) in maps[2] and not (adaln_fp32_max_numel is not None and _is_inside_repeating_block(nm) and p.ndim >= 2 and int(p.numel()) >= int(adaln_fp32_max_numel))
    }
    grps = split_zipsr_named_params(
        matched, lr=float(optimizer.defaults["lr"] if lr is None else lr),
        weight_decay=float(optimizer.defaults["weight_decay"] if weight_decay is None else weight_decay),
        betas=tuple(optimizer.defaults["betas"]) if betas is None else (float(betas[0]), float(betas[1])),
        eps=float(optimizer.defaults["eps"] if eps is None else eps),
        promote_embeddings=True, promote_norms=True, emb_state_fp32=optimizer.emb_state_fp32,
        emb_state_mode=optimizer.emb_state_mode, conv_fp32_max_numel=conv_fp32_max_numel,
        adaln_fp32_max_numel=adaln_fp32_max_numel, lr_rules=lr_rules, param_overrides=param_overrides,
        param_module_map=maps[0], conv_ids=maps[1], adaln_ids=maps[2],
    )
    q_grps = _promote_adaln_in_groups(grps[0], grps[1], promo_ids)
    if optimizer.mode != "fp32_master" and cast_2d_to_bf16:
        _cast_quant_groups_to_bf16(q_grps, optimizer.mode, grps[2], grps[3], extra_skip=promo_ids, warn=False)
    appended: list[dict[str, Any]] = []
    for grp in q_grps + grps[1]:
        optimizer.add_param_group(grp)
        appended.append(optimizer.param_groups[-1])
    _notify_unfreeze_hooks(matched, optimizer, appended, ema, controller, scheduler)
    return appended
def unfreeze_module_for_zipsr(
    model: nn.Module, module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: ZipSRAdamW, *, lr: float | None = None, weight_decay: float | None = None,
    betas: tuple[float, float] | None = None, eps: float | None = None,
    lr_rules: Sequence[ParamOverrideRule | Mapping[str, Any]] | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]] | None = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    cast_2d_to_bf16: bool = True, conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    ema: Any | None = None, controller: Any | None = None, scheduler: Any | None = None,
) -> list[dict[str, Any]]:
    """Hot-unfreeze a frozen submodule or prefix and append tagged ZipSR param groups."""
    return _unfreeze_impl(model, module_or_prefix, optimizer, lr, weight_decay, betas, eps, lr_rules, param_overrides, cast_2d_to_bf16, conv_fp32_max_numel, adaln_fp32_max_numel, ema, controller, scheduler)
