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
        warnings.warn(f"build_zipsr_adamw cast {cast_count} 2D parameter(s) to BF16 while keeping promoted embeddings/norms in FP32. Run forward passes under torch.amp.autocast(..., dtype=torch.bfloat16) or pass cast_2d_to_bf16=False to avoid mixed-dtype Linear errors.", UserWarning, stacklevel=3)
def _emit_grouping_logs(summary: dict[str, Any], mode: str, fp32_warn_threshold: float) -> None:
    _GROUPING_LOGGER.info(
        "ZipSR grouping (mode=%s, trainable=%d): quant_4bit=%d (%.2f%%), row_v_int8_m=%d (%.2f%%), fp32_state=%d (%.2f%%)",
        mode, summary["total_trainable_params"], summary["quant_4bit_params"], summary["quant_4bit_fraction"] * 100.0,
        summary["row_v_int8_m_params"], summary["row_v_int8_m_fraction"] * 100.0, summary["fp32_state_params"], summary["fp32_state_fraction"] * 100.0,
    )
    bd = summary["fp32_breakdown"]
    _GROUPING_LOGGER.info("ZipSR fp32 breakdown: embeddings=%d, norms=%d, ssm=%d, adaln=%d, conv=%d, modality=%d, other=%d", bd["embeddings"], bd["norms"], bd["ssm"], bd["adaln"], bd["conv"], bd["modality"], bd["other"])
    top_str = ", ".join(f"{it['pattern']}(n={it['count']}, {it['params']} params, {it['fraction'] * 100.0:.2f}%)" for it in summary["top_fp32_patterns"]) if summary["top_fp32_patterns"] else "none"
    _GROUPING_LOGGER.info("ZipSR top fp32 patterns: %s", top_str)
    if float(fp32_warn_threshold) > 0.0 and mode != "fp32_master" and summary["total_trainable_params"] > 0 and summary["fp32_state_fraction"] > float(fp32_warn_threshold):
        top_w = ", ".join(f"{it['pattern']} ({it['params']} params, {it['fraction'] * 100.0:.2f}%)" for it in summary["top_fp32_patterns"])
        warnings.warn(f"ZipSR FP32-state trainable parameters are {summary['fp32_state_fraction'] * 100.0:.2f}% ({summary['fp32_state_params']}/{summary['total_trainable_params']}), exceeding fp32_warn_threshold={float(fp32_warn_threshold) * 100.0:.1f}%. Top FP32 patterns: {top_w or 'none'}.", UserWarning, stacklevel=3)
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
    split_q: list[dict[str, Any]] = []
    for grp in q_grps:
        hits = [id(p) in promo_ids for p in grp["params"]]
        if any(hits) and not all(hits):
            p_names = grp.get("param_names") or [""] * len(grp["params"])
            ada_p: list[Any] = []
            ada_n: list[str] = []
            reg_p: list[Any] = []
            reg_n: list[str] = []
            for p_obj, nm, is_a in zip(grp["params"], p_names, hits, strict=False):
                (ada_p if is_a else reg_p).append(p_obj)
                (ada_n if is_a else reg_n).append(nm)
            if reg_p:
                split_q.append({**grp, "params": reg_p, "param_names": reg_n})
            f_grps.append({**grp, "params": ada_p, "param_names": ada_n, "zipsr_norm": True, "fp32_state": True, "cautious_exempt": True, "weight_decay": 0.0})
        else:
            if any(hits):
                grp.update({"zipsr_norm": True, "fp32_state": True, "cautious_exempt": True, "weight_decay": 0.0})
            split_q.append(grp)
    for grp in f_grps:
        if any(id(p) in promo_ids for p in grp["params"]):
            grp.update({"zipsr_norm": True, "fp32_state": True, "cautious_exempt": True, "weight_decay": 0.0})
    return split_q
def _compute_grouping_summary(
    groups: Sequence[Mapping[str, Any]], *, mode: str, adaln_ids: set[int], conv_ids: set[int]
) -> dict[str, Any]:
    seen_ids: set[int] = set()
    counts = {"total": 0, "q_p": 0, "q_t": 0, "r_p": 0, "r_t": 0, "f_p": 0, "f_t": 0}
    bd = {"embeddings": 0, "norms": 0, "ssm": 0, "adaln": 0, "conv": 0, "modality": 0, "other": 0}
    fp32_patterns: dict[str, list[int]] = {}
    for grp in groups:
        params, p_names = grp["params"], (grp.get("param_names") or [""] * len(grp["params"]))
        is_f = bool(grp.get("fp32_state", False)) or str(grp.get("mode", mode)) == "fp32_master"
        is_e, is_n, is_r = bool(grp.get("zipsr_emb", False)), bool(grp.get("zipsr_norm", False)), bool(grp.get("emb_row_v_int8_m", False))
        for name, p in zip(p_names, params, strict=True):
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
                ent[0] += 1
                ent[1] += n_el
            elif is_r:
                counts["r_p"] += n_el
                counts["r_t"] += 1
            else:
                counts["q_p"] += n_el
                counts["q_t"] += 1
    denom = float(counts["total"])
    top_p = [{"pattern": pat, "count": c, "params": pc, "fraction": (pc / denom) if counts["total"] > 0 else 0.0} for pat, (c, pc) in sorted(fp32_patterns.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0]))[:3]]
    return {
        "mode": str(mode), "total_trainable_params": counts["total"], "quant_4bit_params": counts["q_p"], "quant_4bit_tensors": counts["q_t"],
        "quant_4bit_fraction": (counts["q_p"] / denom) if counts["total"] > 0 else 0.0,
        "row_v_int8_m_params": counts["r_p"], "row_v_int8_m_tensors": counts["r_t"],
        "row_v_int8_m_fraction": (counts["r_p"] / denom) if counts["total"] > 0 else 0.0,
        "fp32_state_params": counts["f_p"], "fp32_state_tensors": counts["f_t"],
        "fp32_state_fraction": (counts["f_p"] / denom) if counts["total"] > 0 else 0.0,
        "fp32_breakdown": bd, "top_fp32_patterns": top_p,
    }
def build_zipsr_adamw(
    model: nn.Module,
    *,
    lr: float = 1e-3,
    weight_decay: float = _UNSET,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    profile: str | None = None,
    precision: PrecisionConfig | None = None,
    kernel: KernelConfig | None = None,
    moe: MoEConfig | None = None,
    mode: str | None = None,
    use_cautious: bool | None = None,
    cautious_2d_only: bool = _UNSET,
    cautious_max_scale: float | None = _UNSET,
    fp32_island_cautious: bool | None = _UNSET,
    exempt_cautious_patterns: Sequence[str] | None = None,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    cast_2d_to_bf16: bool = True,
    m_nf4_sr: bool = _UNSET,
    m_codebook: str = _UNSET,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    preset: str | None = None,
    eco_ef_gain: float | None = None,
    eco_ef_cap: float = _UNSET,
    use_triton: bool = _UNSET,
    use_l1_lut: bool = _UNSET,
    triton_num_warps: int | None = None,
    triton_num_stages: int | None = None,
    triton_maxnreg: int | None = None,
    triton_waves_per_eu: int | None = None,
    blocks_per_program: int | None = None,
    mt_max_numel: int | None = None,
    capturable: bool = _UNSET,
    grad_accum: int = 1,
    use_transient_fp32_grad: bool | str = "auto",
    transient_fp32_min_grad_accum: int = DEFAULT_TRANSIENT_FP32_MIN_GA,
    scale_grads_by_inv_ga: bool = False,
    step_in_backward: bool = False,
    max_grad_norm: float | None = None,
    per_param_clip_norm: float | None = None,
    lagged_global_clip: bool = False,
    lagged_clip_ema_beta: float = 0.0,
    use_ddp_transient_hook: bool = False,
    ddp_async_comm: bool = True,
    process_group: Any | None = None,
    scaler: Any | None = None,
    global_seed: int = 0,
    sharded_optimizer: bool = False,
    rank: int = 0,
    state_format: str = "packed",
    create_step_controller: bool = True,
    expert_chunked_3d: bool = _UNSET,
    lazy_expert_step: bool = _UNSET,
    cold_wd_policy: str = _UNSET,
    monitor: Any | None = None,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    promote_ssm_conv_fp32: bool = False,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    warn_non_multiple: str = "summary",
    log_grouping_summary: bool = True,
    fp32_warn_threshold: float = 0.15,
) -> ZipSRBundle:
    """Build a configured `ZipSRAdamW` optimizer plus optional step/DDP controllers."""
    if use_ddp_transient_hook and step_in_backward:
        raise ValueError(
            "use_ddp_transient_hook=True cannot be combined with step_in_backward=True."
        )
    from ..core.grouping_policy import normalize_emb_state_mode, resolve_preset
    from ..kernels import emb_rowv as _emb_rowv_ops  # noqa: F401
    from ..optim import ZipSRAdamW as _ZipSRAdamWCls
    p_cfg: PrecisionConfig | None = None
    k_cfg: KernelConfig | None = None
    m_cfg: MoEConfig | None = None
    prof_name: str | None = preset
    if profile is not None or precision is not None or kernel is not None or moe is not None:
        p_cfg, k_cfg, m_cfg, prof_name, eff_wd, eff_emb_fp32 = resolve_optimizer_configs(
            profile=profile, preset=preset, precision=precision, kernel=kernel, moe=moe,
            flat={
                "weight_decay": weight_decay, "mode": mode, "use_cautious": use_cautious,
                "cautious_2d_only": cautious_2d_only, "cautious_max_scale": cautious_max_scale,
                "fp32_island_cautious": fp32_island_cautious,
                "m_nf4_sr": m_nf4_sr, "m_codebook": m_codebook,
                "emb_state_fp32": emb_state_fp32, "emb_state_mode": emb_state_mode,
                "eco_ef_gain": eco_ef_gain, "eco_ef_cap": eco_ef_cap,
                "use_triton": use_triton, "use_l1_lut": use_l1_lut,
                "triton_num_warps": triton_num_warps, "triton_num_stages": triton_num_stages,
                "triton_maxnreg": triton_maxnreg, "triton_waves_per_eu": triton_waves_per_eu,
                "blocks_per_program": blocks_per_program, "mt_max_numel": mt_max_numel,
                "capturable": capturable, "expert_chunked_3d": expert_chunked_3d,
                "lazy_expert_step": lazy_expert_step, "cold_wd_policy": cold_wd_policy,
            },
            unset_token=_UNSET, lr=lr, resolve_legacy_preset=resolve_preset,
        )  # fmt: skip
        mode, use_cautious, canon_emb_mode = p_cfg.mode, p_cfg.use_cautious, p_cfg.emb_state_mode
        weight_decay = eff_wd
    else:
        mode_res, use_cautious_res, emb_mode_raw = resolve_preset(
            preset,
            mode=mode,
            use_cautious=use_cautious,
            emb_state_mode=emb_state_mode,
        )
        canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
            emb_mode_raw, emb_state_fp32=emb_state_fp32
        )
        mode, use_cautious = mode_res, use_cautious_res
        weight_decay = 0.1 if weight_decay is _UNSET else float(weight_decay)
    pats = (
        DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    quant_groups, fp32_groups, emb_ids, norm_ids = split_zipsr_param_groups(
        model,
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        emb_state_fp32=eff_emb_fp32,
        emb_state_mode=canon_emb_mode,
        exempt_cautious_patterns=pats,
        conv_fp32_max_numel=conv_fp32_max_numel,
        adaln_fp32_max_numel=adaln_fp32_max_numel,
        promote_ssm_conv_fp32=promote_ssm_conv_fp32,
        lr_rules=lr_rules,
        param_overrides=param_overrides,
    )
    if mode != "fp32_master" and cast_2d_to_bf16:
        _cast_quant_groups_to_bf16(quant_groups, mode, emb_ids, norm_ids, warn=True)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    all_groups = quant_groups + fp32_groups
    _param_mod_map, conv_ids, adaln_ids = _collect_module_maps(model)
    grouping_summary = _compute_grouping_summary(all_groups, mode=mode, adaln_ids=adaln_ids, conv_ids=conv_ids)
    if log_grouping_summary:
        _emit_grouping_logs(grouping_summary, mode, fp32_warn_threshold)
    if not log_grouping_summary and float(fp32_warn_threshold) > 0.0 and mode != "fp32_master" and grouping_summary["total_trainable_params"] > 0 and grouping_summary["fp32_state_fraction"] > float(fp32_warn_threshold):
        top_w = ", ".join(f"{it['pattern']} ({it['params']} params, {it['fraction'] * 100.0:.2f}%)" for it in grouping_summary["top_fp32_patterns"])
        warnings.warn(f"ZipSR FP32-state trainable parameters are {grouping_summary['fp32_state_fraction'] * 100.0:.2f}% ({grouping_summary['fp32_state_params']}/{grouping_summary['total_trainable_params']}), exceeding fp32_warn_threshold={float(fp32_warn_threshold) * 100.0:.1f}%. Top FP32 patterns: {top_w or 'none'}.", UserWarning, stacklevel=2)
    if p_cfg is not None and k_cfg is not None and m_cfg is not None:
        optimizer = _ZipSRAdamWCls(
            all_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precision=p_cfg,
            kernel=k_cfg,
            moe=m_cfg,
            exempt_cautious_param_ids=exempt_ids,
            global_seed=global_seed,
            sharded_optimizer=sharded_optimizer,
            rank=rank,
            state_format=state_format,
            monitor=monitor,
            warn_non_multiple=warn_non_multiple,
            quiet_startup_summary=True,
        )
        optimizer.profile_name = prof_name
    else:
        optimizer = _ZipSRAdamWCls(
            all_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            mode=mode,
            use_cautious=use_cautious,
            cautious_2d_only=True if cautious_2d_only is _UNSET else cautious_2d_only,
            cautious_max_scale=None if cautious_max_scale is _UNSET else cautious_max_scale,
            fp32_island_cautious=None if fp32_island_cautious is _UNSET else fp32_island_cautious,
            exempt_cautious_param_ids=exempt_ids,
            m_nf4_sr=False if m_nf4_sr is _UNSET else m_nf4_sr,
            m_codebook="nf4" if m_codebook is _UNSET else m_codebook,
            emb_state_fp32=eff_emb_fp32,
            emb_state_mode=canon_emb_mode,
            eco_ef_gain=eco_ef_gain,
            eco_ef_cap=0.15 if eco_ef_cap is _UNSET else eco_ef_cap,
            use_triton=True if use_triton is _UNSET else use_triton,
            use_l1_lut=True if use_l1_lut is _UNSET else use_l1_lut,
            triton_num_warps=triton_num_warps,
            triton_num_stages=triton_num_stages,
            triton_maxnreg=triton_maxnreg,
            triton_waves_per_eu=triton_waves_per_eu,
            blocks_per_program=blocks_per_program,
            mt_max_numel=mt_max_numel,
            capturable=False if capturable is _UNSET else capturable,
            global_seed=global_seed,
            sharded_optimizer=sharded_optimizer,
            rank=rank,
            state_format=state_format,
            expert_chunked_3d=False if expert_chunked_3d is _UNSET else expert_chunked_3d,
            lazy_expert_step=False if lazy_expert_step is _UNSET else lazy_expert_step,
            cold_wd_policy="lazy_exact" if cold_wd_policy is _UNSET else cold_wd_policy,
            monitor=monitor,
            warn_non_multiple=warn_non_multiple,
            quiet_startup_summary=True,
        )
    ddp_ctl: DDPTransientFP32GradController | None = None
    if use_ddp_transient_hook:
        ddp_ctl = DDPTransientFP32GradController(
            model,
            optimizer,
            grad_accum=grad_accum,
            scale_grads_by_inv_ga=scale_grads_by_inv_ga,
            async_comm=ddp_async_comm,
            process_group=process_group,
            max_grad_norm=max_grad_norm,
            use_transient_fp32_grad=True
            if use_transient_fp32_grad is True
            else (
                grad_accum >= transient_fp32_min_grad_accum
                if use_transient_fp32_grad == "auto"
                else False
            ),
            transient_fp32_min_grad_accum=transient_fp32_min_grad_accum
            if use_transient_fp32_grad == "auto"
            else None,
        )
    step_ctl: ZipsrEmb32StepController | None = None
    if create_step_controller:
        step_ctl = ZipsrEmb32StepController(
            model,
            optimizer,
            grad_accum=grad_accum,
            use_transient_fp32_grad=use_transient_fp32_grad,
            transient_fp32_min_grad_accum=transient_fp32_min_grad_accum,
            scale_grads_by_inv_ga=scale_grads_by_inv_ga,
            step_in_backward=step_in_backward,
            max_grad_norm=max_grad_norm,
            per_param_clip_norm=per_param_clip_norm,
            lagged_global_clip=lagged_global_clip,
            lagged_clip_ema_beta=lagged_clip_ema_beta,
            ddp_controller=ddp_ctl,
            scaler=scaler,
            monitor=monitor,
        )
        optimizer._step_controller = step_ctl
    return ZipSRBundle(
        optimizer=optimizer,
        controller=step_ctl,
        ddp_controller=ddp_ctl,
        emb_param_ids=emb_ids,
        norm_param_ids=norm_ids,
        grouping_summary=grouping_summary,
    )
def unfreeze_module_for_zipsr(
    model: nn.Module,
    module_or_prefix: nn.Module | str | Iterable[nn.Parameter],
    optimizer: ZipSRAdamW,
    *,
    lr: float | None = None,
    weight_decay: float | None = None,
    betas: tuple[float, float] | None = None,
    eps: float | None = None,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    cast_2d_to_bf16: bool = True,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    ema: Any | None = None,
    controller: Any | None = None,
    scheduler: Any | None = None,
) -> list[dict[str, Any]]:
    """Hot-unfreeze a frozen submodule or prefix and append tagged ZipSR param groups."""
    matched = _collect_unfreeze_targets(model, module_or_prefix, set(optimizer._param_index_cache.keys()))
    if not matched:
        return []
    base_lr = float(optimizer.defaults["lr"]) if lr is None else float(lr)
    base_wd = float(optimizer.defaults["weight_decay"]) if weight_decay is None else float(weight_decay)
    base_betas = tuple(optimizer.defaults["betas"]) if betas is None else (float(betas[0]), float(betas[1]))
    base_eps = float(optimizer.defaults["eps"]) if eps is None else float(eps)
    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model)
    promo_adaln_ids = {id(p) for nm, p in matched if id(p) in adaln_ids and not (adaln_fp32_max_numel is not None and _is_inside_repeating_block(nm) and p.ndim >= 2 and int(p.numel()) >= int(adaln_fp32_max_numel))}
    q_grps, f_grps, emb_ids, norm_ids = split_zipsr_named_params(
        matched, lr=base_lr, weight_decay=base_wd, betas=base_betas, eps=base_eps,
        promote_embeddings=True, promote_norms=True, emb_state_fp32=optimizer.emb_state_fp32,
        emb_state_mode=optimizer.emb_state_mode, conv_fp32_max_numel=conv_fp32_max_numel,
        adaln_fp32_max_numel=adaln_fp32_max_numel, lr_rules=lr_rules, param_overrides=param_overrides,
        param_module_map=param_module_map, conv_ids=conv_ids, adaln_ids=adaln_ids,
    )
    q_grps = _promote_adaln_in_groups(q_grps, f_grps, promo_adaln_ids)
    if optimizer.mode != "fp32_master" and cast_2d_to_bf16:
        _cast_quant_groups_to_bf16(q_grps, optimizer.mode, emb_ids, norm_ids, extra_skip=promo_adaln_ids, warn=False)
    appended: list[dict[str, Any]] = []
    for grp in q_grps + f_grps:
        optimizer.add_param_group(grp)
        appended.append(optimizer.param_groups[-1])
    if ema is not None and hasattr(ema, "register_module"):
        ema.register_module(matched)
    new_params = [p for _n, p in matched]
    if controller is not None:
        if hasattr(controller, "register_params"):
            controller.register_params(new_params)
        if getattr(controller, "_hook_handles", None):
            warnings.warn(
                "unfreeze_module_for_zipsr updated controller backward hooks for newly unfrozen "
                "parameters; verify grad_accum microstep boundaries before next backward().",
                UserWarning,
                stacklevel=2,
            )
    if scheduler is not None and hasattr(scheduler, "base_lrs"):
        if len(scheduler.base_lrs) < len(optimizer.param_groups):
            warnings.warn(
                f"unfreeze_module_for_zipsr appended {len(appended)} param group(s), "
                f"so optimizer has {len(optimizer.param_groups)} groups while LRScheduler tracks "
                f"{len(scheduler.base_lrs)} base_lrs; rebuild the LRScheduler for Phase 2.",
                UserWarning,
                stacklevel=2,
            )
    return appended
