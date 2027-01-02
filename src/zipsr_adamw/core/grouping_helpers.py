# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Internal parameter-grouping helpers extracted from `zipsr_adamw.grouping`."""
from __future__ import annotations
import fnmatch
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
import torch
import torch.nn as nn
from .grouping_policy import (
    CONV_MODULES as _CONV_MODULES,
)
from .grouping_policy import (
    ArchProfile,
    is_modality_fp32_param_name,
    is_moe_grouped_tensor,
    is_moe_router_2d_param,
    is_moe_router_param_name,
    is_ssm_fp32_param_name,
    is_ssm_tier2_param_name,
)
from .grouping_policy import (
    is_conv_param_name as _is_conv_param_name,
)
from .grouping_policy import (
    name_matches_exempt_cautious as _name_matches_exempt_cautious,
)
from .grouping_policy import (
    name_matches_segments as _name_matches_patterns,
)
from .primitives import unwrap_local as _unwrap_local
def _grp_consts():
    from .. import grouping as _g
    return _g
def _rule_matches_name(name: str, rule: Any) -> bool:
    pat, kind = str(rule.pattern), rule.match_kind
    if kind == "regex" or (kind == "auto" and pat.startswith("re:")):
        return re.search(pat[3:] if pat.startswith("re:") else pat, name) is not None
    if kind == "glob" or (kind == "auto" and any(ch in pat for ch in ("*", "?", "["))):
        return fnmatch.fnmatchcase(name, pat)
    if kind == "prefix" or (kind == "auto" and pat.endswith(".")):
        return name.startswith(pat)
    return name == pat or name.startswith(pat + ".") or _name_matches_patterns(name, (pat,))
def _coerce_override_rules(
    lr_rules: (Sequence[Any] | Mapping[str, Any] | None),
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Any]:
    rules: list[Any] = []
    if param_overrides is not None:
        for pat, spec in param_overrides.items():
            if not isinstance(spec, Mapping):
                raise TypeError(
                    f"param_overrides[{pat!r}] must be a mapping, got {type(spec).__name__}"
                )
            rules.append(_grp_consts().ParamOverrideRule(pattern=str(pat), **dict(spec)))
    if lr_rules is None:
        return rules
    if isinstance(lr_rules, Mapping):
        for pat, val in lr_rules.items():
            if isinstance(val, _grp_consts().ParamOverrideRule):
                rules.append(val)
            elif isinstance(val, Mapping):
                rules.append(_grp_consts().ParamOverrideRule(pattern=str(pat), **dict(val)))
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                rules.append(_grp_consts().ParamOverrideRule(pattern=str(pat), lr=float(val)))
            else:
                raise TypeError(
                    f"lr_rules[{pat!r}] must be float, mapping, or ParamOverrideRule, got {type(val).__name__}"
                )
    else:
        for item in lr_rules:
            if isinstance(item, _grp_consts().ParamOverrideRule):
                rules.append(item)
            elif isinstance(item, Mapping):
                rules.append(_grp_consts().ParamOverrideRule(**dict(item)))
            else:
                raise TypeError(
                    f"lr_rules entry must be ParamOverrideRule or mapping, got {type(item).__name__}"
                )
    return rules
def _match_first_rule(name: str, rules: Sequence[Any]) -> Any:
    return next((r for r in rules if _rule_matches_name(name, r)), None)
def _maybe_promote_fp32(p: nn.Parameter, *, promote_dtypes: bool) -> None:
    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
        p.data = p.data.to(dtype=torch.float32)
def _apply_override_rule(
    name: str,
    p: torch.Tensor,
    rule: Any,
    *,
    lr: float | torch.Tensor,
    eff_lr: float | torch.Tensor,
    eff_lr_key: Any,
    eff_wd: float,
    eff_betas: tuple[float, float],
    eff_eps: float,
    eff_mode: str | None,
    is_fp32_state: bool,
    is_exempt: bool,
    protected_fp32: bool,
    no_decay_target: bool,
) -> tuple[float | torch.Tensor, Any, float, tuple[float, float], float, str | None, bool, bool]:
    if rule.lr is not None:
        eff_lr, eff_lr_key = float(rule.lr), float(rule.lr)
    elif rule.lr_scale is not None:
        sc = float(rule.lr_scale)
        if isinstance(lr, torch.Tensor):
            eff_lr, eff_lr_key = lr * sc, ("tensor_scaled", id(lr), sc)
        else:
            eff_lr, eff_lr_key = float(lr) * sc, float(lr) * sc
    if rule.weight_decay is not None:
        eff_wd = 0.0 if (no_decay_target and not rule.allow_1d_decay) else float(rule.weight_decay)
    if rule.betas is not None:
        eff_betas = (float(rule.betas[0]), float(rule.betas[1]))
    if rule.eps is not None:
        eff_eps = float(rule.eps)
    if rule.mode is not None:
        eff_mode = str(rule.mode)
    if rule.fp32_state is True:
        is_fp32_state = True
    elif rule.fp32_state is False:
        if protected_fp32:
            raise ValueError(
                f"ParamOverrideRule({rule.pattern!r}) cannot force fp32_state=False "
                f"on safety-protected parameter {name!r}"
            )
        is_fp32_state = False
    if rule.cautious_exempt is True:
        is_exempt = True
    elif rule.cautious_exempt is False and is_exempt:
        raise ValueError(
            f"ParamOverrideRule({rule.pattern!r}) cannot strip cautious_exempt=True "
            f"on safety-protected parameter {name!r}"
        )
    return eff_lr, eff_lr_key, eff_wd, eff_betas, eff_eps, eff_mode, is_fp32_state, is_exempt
def _classify_conv_and_exempt(name: str, p: torch.Tensor, pid: int, ctx: dict[str, Any], mod: Any, is_emb: bool, is_norm: bool, eff_ssm: bool, is_ssm_tier2: bool, eff_adaln: bool, is_lg_adaln: bool) -> tuple[bool, bool, bool, bool, bool]:
    prof = ctx["prof"]
    is_mod_f32 = is_modality_fp32_param_name(name, prof)
    is_conv = (ctx["conv_ids"] is not None and pid in ctx["conv_ids"]) or (mod is not None and isinstance(mod, _CONV_MODULES)) or _is_conv_param_name(name, p, prof)
    p_loc = _unwrap_local(p)
    is_conv_f32 = bool(is_conv and (ctx["conv_max"] is None or (mod is not None and isinstance(mod, _CONV_MODULES) and int(getattr(mod, "groups", 1)) > 1) or _name_matches_patterns(name, prof.always_fp32_conv_tokens) or p_loc.ndim < 2 or int(p_loc.numel()) < int(ctx["conv_max"]) or (int(p_loc.numel()) % int(ctx["bs"])) != 0))
    is_exempt = is_emb or is_norm or is_conv or eff_ssm or is_ssm_tier2 or (eff_adaln and not is_lg_adaln) or is_mod_f32 or (pid in ctx["exempt_ids"]) or _name_matches_exempt_cautious(name, ctx["pats"], prof)
    if ctx["moe_ids"] is not None and pid in ctx["moe_ids"]:
        is_moe = bool(ctx["moe_ids"][pid]) and not (is_emb or is_norm or is_conv)
    else:
        is_moe = not (is_emb or is_norm or is_conv or is_mod_f32) and is_moe_grouped_tensor(str(name), p, mod, block_size=ctx["bs"], profile=prof)
    return is_mod_f32, is_conv_f32, is_exempt, is_moe, bool(is_emb and ctx["canon_emb"] == "row_v_int8_m" and p.ndim >= 2)
def _classify_one_param_flags(name: str, p: torch.Tensor, pid: int, ctx: dict[str, Any]) -> tuple[bool, bool, bool, bool, bool, bool, bool, bool, bool, bool, bool]:
    mod = ctx["pm"].get(pid) if ctx["pm"] is not None else None
    is_emb = pid in ctx["emb_ids"]
    eff_ssm = ctx["promo_norms"] and (is_ssm_fp32_param_name(name, ctx["prof"]) or is_moe_router_param_name(name) or is_moe_router_2d_param(name, p))
    is_adaln = ctx["adaln_ids"] is not None and pid in ctx["adaln_ids"]
    is_lg_adaln = bool(is_adaln and ctx["adaln_max"] is not None and p.ndim >= 2 and int(p.numel()) >= int(ctx["adaln_max"]))
    is_norm = (pid in ctx["norm_ids"]) or eff_ssm or ((ctx["promo_norms"] and is_adaln) and not is_lg_adaln)
    t2 = is_ssm_tier2_param_name(name)
    c = _classify_conv_and_exempt(name, p, pid, ctx, mod, is_emb, is_norm, eff_ssm, t2, ctx["promo_norms"] and is_adaln, is_lg_adaln)
    is_f32_st = bool(is_norm or c[1] or eff_ssm or t2 or c[0] or p.ndim < 2 or (is_emb and ctx["eff_emb_fp32"]) or (is_emb and ctx["canon_emb"] == "row_v_int8_m" and p.ndim < 2))
    return is_emb, is_norm, c[2], c[3], c[4], is_f32_st, bool(is_emb or is_norm or eff_ssm or (t2 and ctx["promo_ssm_conv"]) or c[0] or (c[1] and is_f32_st)), eff_ssm, c[1], c[0], p.ndim < 2 or name.endswith(".bias")
def _bucket_key_for_param(name: str, p: torch.Tensor, pid: int, ctx: dict[str, Any]) -> tuple[tuple[Any, ...], float | torch.Tensor]:
    fl = _classify_one_param_flags(name, p, pid, ctx)
    eff_lr: float | torch.Tensor = ctx["lr"] if isinstance(ctx["lr"], torch.Tensor) else float(ctx["lr"])
    eff_lr_key: Any = ("tensor", id(ctx["lr"])) if isinstance(ctx["lr"], torch.Tensor) else float(eff_lr)
    eff_wd = ctx["base_wd"] if ((not fl[1]) and (not fl[7]) and (ctx["keep_wd_1d"] or not (ctx["no_decay_1d"] and fl[10]))) else 0.0
    out: tuple[Any, ...] = (eff_lr, eff_lr_key, eff_wd, ctx["base_betas"], ctx["base_eps"], None, fl[5], fl[2])
    if ctx["rules"] and (rule := _match_first_rule(name, ctx["rules"])) is not None:
        out = _apply_override_rule(
            name, p, rule, lr=ctx["lr"], eff_lr=eff_lr, eff_lr_key=eff_lr_key, eff_wd=eff_wd,
            eff_betas=ctx["base_betas"], eff_eps=ctx["base_eps"], eff_mode=None, is_fp32_state=fl[5],
            is_exempt=fl[2], protected_fp32=bool(p.ndim < 2 or fl[0] or fl[1] or fl[7] or fl[8] or fl[9]),
            no_decay_target=bool(fl[1] or fl[7] or fl[10]),
        )
    return (fl[6], out[2], fl[0], fl[1], out[7], out[6], fl[3], fl[4], out[1], out[3], out[4], out[5]), out[0]
def _materialize_param_buckets(
    buckets: dict[tuple[Any, ...], tuple[list[torch.Tensor], list[str], float | torch.Tensor]],
    canon_emb_mode: str, extra_group_meta: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    quant_groups: list[dict[str, Any]] = []
    fp32_groups: list[dict[str, Any]] = []
    for key, (params, names, grp_lr) in buckets.items():
        if not params:
            continue
        grp: dict[str, Any] = dict(extra_group_meta) if extra_group_meta is not None else {}
        grp_emb = ("fp32" if (key[5] and canon_emb_mode == "row_v_int8_m" and not key[7]) else canon_emb_mode) if key[2] else None
        grp.update({
            "params": params, "param_names": names, "lr": grp_lr, "betas": key[9], "eps": key[10],
            "weight_decay": key[1], "zipsr_emb": bool(key[2]), "is_embedding": bool(key[2]),
            "emb_state_mode": grp_emb, "zipsr_norm": bool(key[3]), "fp32_state": bool(key[5]),
            "cautious_exempt": bool(key[4]), "is_moe_grouped": bool(key[6]),
        })
        if key[7]:
            grp["emb_row_v_int8_m"] = True
        if key[11] is not None:
            grp["mode"] = key[11]
        (fp32_groups if key[0] else quant_groups).append(grp)
    return quant_groups, fp32_groups
def _build_groups_from_named_params(
    named_params: Iterable[tuple[str, torch.Tensor]], emb_ids: set[int], norm_ids: set[int], exempt_ids: set[int], *,
    lr: float | torch.Tensor, weight_decay: float, betas: tuple[float, float], eps: float, emb_state_fp32: bool,
    pats: tuple[str, ...], no_decay_1d: bool, param_module_map: dict[int, nn.Module] | None = None,
    conv_ids: set[int] | None = None, moe_grouped_ids: dict[int, bool] | None = None, block_size: int = 128,
    emb_state_mode: str | None = None, conv_fp32_max_numel: int | None = 65536,
    override_rules: Sequence[Any] | None = None, adaln_ids: set[int] | None = None,
    adaln_fp32_max_numel: int | None = 1_048_576, extra_group_meta: Mapping[str, Any] | None = None,
    preserve_user_decay_1d: bool = False, promote_ssm_conv_fp32: bool = False, promote_norms: bool = True,
    profile: ArchProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .grouping_policy import normalize_emb_state_mode
    canon_emb, eff_emb_fp32 = normalize_emb_state_mode(emb_state_mode, emb_state_fp32=emb_state_fp32)
    ctx = {
        "prof": _grp_consts()._DEFAULT_PROF if profile is None else profile,
        "pm": param_module_map, "emb_ids": emb_ids, "norm_ids": norm_ids, "exempt_ids": exempt_ids,
        "conv_ids": conv_ids, "adaln_ids": adaln_ids, "moe_ids": moe_grouped_ids, "pats": pats,
        "bs": block_size, "conv_max": conv_fp32_max_numel, "adaln_max": adaln_fp32_max_numel,
        "canon_emb": canon_emb, "eff_emb_fp32": eff_emb_fp32, "promo_norms": promote_norms,
        "promo_ssm_conv": promote_ssm_conv_fp32, "keep_wd_1d": preserve_user_decay_1d,
        "no_decay_1d": no_decay_1d, "lr": lr, "base_wd": float(weight_decay),
        "base_betas": (float(betas[0]), float(betas[1])), "base_eps": float(eps),
        "rules": tuple(override_rules) if override_rules else (),
    }
    buckets: dict[tuple[Any, ...], tuple[list[torch.Tensor], list[str], float | torch.Tensor]] = {}
    seen_ids: set[int] = set()
    for name, p in named_params:
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        key, eff_lr = _bucket_key_for_param(name, p, id(p), ctx)
        bucket = buckets.setdefault(key, ([], [], eff_lr))
        bucket[0].append(p)
        bucket[1].append(str(name))
    return _materialize_param_buckets(buckets, canon_emb, extra_group_meta)
def _tally_2d_fp32_group(
    g: Mapping[str, Any], seen: set[int], pats: dict[str, int]
) -> tuple[int, int]:
    is_emb, is_f32 = bool(g.get("zipsr_emb", False)), bool(g.get("fp32_state", False))
    names = list(g.get("param_names") or ())
    names += [""] * (len(g["params"]) - len(names))
    tot_d = f32_d = 0
    for nm, p in zip(names, g["params"], strict=False):
        if id(p) in seen or is_emb:
            continue
        seen.add(id(p))
        if p.ndim < 2:
            continue
        ne = int(p.numel())
        tot_d += ne
        if is_f32:
            f32_d += ne
            pat = ".".join("N" if s.isdigit() else s for s in str(nm or "<unnamed>").split("."))
            pats[pat] = pats.get(pat, 0) + ne
    return tot_d, f32_d
def _check_fp32_non_emb_2d_guard(
    groups: Sequence[Mapping[str, Any]], *, max_ratio: float = 0.05, action: str = "warn",
) -> float:
    if action not in ("warn", "raise", "ignore"):
        raise ValueError(f"fp32_guard_action must be 'warn', 'raise', or 'ignore'; got {action!r}")
    seen: set[int] = set()
    tot_2d, f32_2d = 0, 0
    pats: dict[str, int] = {}
    for g in groups:
        tot_2d += (d := _tally_2d_fp32_group(g, seen, pats))[0]
        f32_2d += d[1]
    if tot_2d > 0 and (float(f32_2d) / float(max(1, tot_2d))) > float(max_ratio) and action != "ignore":
        msg = (
            f"fp32_non_emb_2d_ratio={100.0 * f32_2d / float(tot_2d):.1f}% exceeds guard {100.0 * max_ratio:.1f}%; "
            f"top 2D FP32 patterns: {', '.join(f'{k}({100.0 * v / float(tot_2d):.1f}%)' for k, v in sorted(pats.items(), key=lambda kv: (-kv[1], kv[0]))[:3])}"
        )
        if action == "raise":
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
    return float(f32_2d) / float(max(1, tot_2d))
