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
    ArchProfile,
    is_1d_norm_module,
    is_adaln_module,
    is_embedding_module,
    is_modality_fp32_param_name,
    is_moe_grouped_tensor,
    is_moe_router_2d_param,
    is_moe_router_param_name,
    is_ssm_fp32_param_name,
    is_ssm_tier2_param_name,
    collect_module_maps as _collect_module_maps,
    is_conv_param_name as _is_conv_param_name,
    is_norm_param_name as _is_norm_param_name,
    name_matches_exempt_cautious as _name_matches_exempt_cautious,
    name_matches_segments as _name_matches_patterns,
)
from .primitives import unwrap_local as _unwrap_local


def _grp_consts():
    from .. import grouping as _g

    return _g


def _rule_matches_name(name: str, rule: _grp_consts().ParamOverrideRule) -> bool:
    pat, kind = str(rule.pattern), rule.match_kind
    if kind == "regex" or (kind == "auto" and pat.startswith("re:")):
        return re.search(pat[3:] if pat.startswith("re:") else pat, name) is not None
    if kind == "glob" or (kind == "auto" and any(ch in pat for ch in ("*", "?", "["))):
        return fnmatch.fnmatchcase(name, pat)
    if kind == "prefix" or (kind == "auto" and pat.endswith(".")):
        return name.startswith(pat)
    return name == pat or name.startswith(pat + ".") or _name_matches_patterns(name, (pat,))


def _coerce_override_rules(
    lr_rules: (
        Sequence[_grp_consts().ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | _grp_consts().ParamOverrideRule | Mapping[str, Any]]
        | None
    ),
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[_grp_consts().ParamOverrideRule]:
    rules: list[_grp_consts().ParamOverrideRule] = []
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
                    f"lr_rules[{pat!r}] must be float, mapping, or _grp_consts().ParamOverrideRule, got {type(val).__name__}"
                )
    else:
        for item in lr_rules:
            if isinstance(item, _grp_consts().ParamOverrideRule):
                rules.append(item)
            elif isinstance(item, Mapping):
                rules.append(_grp_consts().ParamOverrideRule(**dict(item)))
            else:
                raise TypeError(
                    f"lr_rules entry must be _grp_consts().ParamOverrideRule or mapping, got {type(item).__name__}"
                )
    return rules


def _match_first_rule(
    name: str, rules: Sequence[_grp_consts().ParamOverrideRule]
) -> _grp_consts().ParamOverrideRule | None:
    return next((r for r in rules if _rule_matches_name(name, r)), None)


def _maybe_promote_fp32(p: nn.Parameter, *, promote_dtypes: bool) -> None:
    if promote_dtypes and p.is_floating_point() and p.dtype != torch.float32:
        p.data = p.data.to(dtype=torch.float32)


def _apply_override_rule(
    name: str,
    p: torch.Tensor,
    rule: _grp_consts().ParamOverrideRule,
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
                f"_grp_consts().ParamOverrideRule({rule.pattern!r}) cannot force fp32_state=False "
                f"on safety-protected parameter {name!r}"
            )
        is_fp32_state = False
    if rule.cautious_exempt is True:
        is_exempt = True
    elif rule.cautious_exempt is False and is_exempt:
        raise ValueError(
            f"_grp_consts().ParamOverrideRule({rule.pattern!r}) cannot strip cautious_exempt=True "
            f"on safety-protected parameter {name!r}"
        )
    return eff_lr, eff_lr_key, eff_wd, eff_betas, eff_eps, eff_mode, is_fp32_state, is_exempt


def _build_groups_from_named_params(
    named_params: Iterable[tuple[str, torch.Tensor]],
    emb_ids: set[int],
    norm_ids: set[int],
    exempt_ids: set[int],
    *,
    lr: float | torch.Tensor,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    emb_state_fp32: bool,
    pats: tuple[str, ...],
    no_decay_1d: bool,
    param_module_map: dict[int, nn.Module] | None = None,
    conv_ids: set[int] | None = None,
    moe_grouped_ids: dict[int, bool] | None = None,
    block_size: int = 128,
    emb_state_mode: str | None = None,
    conv_fp32_max_numel: int | None = 65536,
    override_rules: Sequence[_grp_consts().ParamOverrideRule] | None = None,
    adaln_ids: set[int] | None = None,
    adaln_fp32_max_numel: int | None = 1_048_576,
    extra_group_meta: Mapping[str, Any] | None = None,
    preserve_user_decay_1d: bool = False,
    promote_ssm_conv_fp32: bool = False,
    promote_norms: bool = True,
    profile: ArchProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from .grouping_policy import normalize_emb_state_mode

    prof = _grp_consts()._DEFAULT_PROF if profile is None else profile
    canon_emb_mode, eff_emb_fp32 = normalize_emb_state_mode(
        emb_state_mode, emb_state_fp32=emb_state_fp32
    )
    rules = tuple(override_rules) if override_rules else ()
    buckets: dict[tuple[Any, ...], tuple[list[torch.Tensor], list[str], float | torch.Tensor]] = {}
    seen_ids: set[int] = set()
    base_betas = (float(betas[0]), float(betas[1]))
    base_eps, base_wd = float(eps), float(weight_decay)

    for name, p in named_params:
        pid = id(p)
        if not p.requires_grad or pid in seen_ids:
            continue
        seen_ids.add(pid)
        mod = param_module_map.get(pid) if param_module_map is not None else None
        is_emb = pid in emb_ids
        is_ssm = (
            is_ssm_fp32_param_name(name, prof)
            or is_moe_router_param_name(name)
            or is_moe_router_2d_param(name, p)
        )
        is_ssm_tier2 = is_ssm_tier2_param_name(name)
        is_adaln = adaln_ids is not None and pid in adaln_ids
        is_large_block_adaln_2d = bool(
            is_adaln
            and adaln_fp32_max_numel is not None
            and p.ndim >= 2
            and int(p.numel()) >= int(adaln_fp32_max_numel)
        )
        eff_ssm = promote_norms and is_ssm
        eff_adaln = promote_norms and is_adaln
        is_norm = (pid in norm_ids) or eff_ssm or (eff_adaln and not is_large_block_adaln_2d)
        is_modality_fp32 = is_modality_fp32_param_name(name, prof)
        is_conv = (
            (conv_ids is not None and pid in conv_ids)
            or (mod is not None and isinstance(mod, _CONV_MODULES))
            or _is_conv_param_name(name, p, prof)
        )
        p_loc = _unwrap_local(p)
        is_conv_always_fp32 = bool(
            is_conv
            and (
                conv_fp32_max_numel is None
                or (
                    mod is not None
                    and isinstance(mod, _CONV_MODULES)
                    and int(getattr(mod, "groups", 1)) > 1
                )
                or _name_matches_patterns(name, prof.always_fp32_conv_tokens)
                or p_loc.ndim < 2
                or int(p_loc.numel()) < int(conv_fp32_max_numel)
                or (int(p_loc.numel()) % int(block_size)) != 0
            )
        )
        is_exempt = (
            (is_emb or is_norm)
            or is_conv
            or eff_ssm
            or is_ssm_tier2
            or (eff_adaln and not is_large_block_adaln_2d)
            or is_modality_fp32
            or (pid in exempt_ids)
            or _name_matches_exempt_cautious(name, pats, prof)
        )
        if moe_grouped_ids is not None and pid in moe_grouped_ids:
            is_moe_grouped = bool(moe_grouped_ids[pid]) and not (is_emb or is_norm or is_conv)
        else:
            is_moe_grouped = not (
                is_emb or is_norm or is_conv or is_modality_fp32
            ) and is_moe_grouped_tensor(str(name), p, mod, block_size=block_size, profile=prof)
        is_emb_rowv = bool(is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim >= 2)
        is_fp32_state = bool(
            is_norm
            or is_conv_always_fp32
            or eff_ssm
            or is_ssm_tier2
            or is_modality_fp32
            or p.ndim < 2
            or (is_emb and eff_emb_fp32)
            or (is_emb and canon_emb_mode == "row_v_int8_m" and p.ndim < 2)
        )
        is_1d_or_bias = p.ndim < 2 or name.endswith(".bias")
        use_decay = (
            (not is_norm)
            and (not eff_ssm)
            and (preserve_user_decay_1d or not (no_decay_1d and is_1d_or_bias))
        )
        eff_wd = base_wd if use_decay else 0.0
        eff_lr: float | torch.Tensor = lr if isinstance(lr, torch.Tensor) else float(lr)
        eff_lr_key: Any = ("tensor", id(lr)) if isinstance(lr, torch.Tensor) else float(eff_lr)
        eff_betas, eff_eps, eff_mode = base_betas, base_eps, None
        rule = _match_first_rule(name, rules) if rules else None
        if rule is not None:
            (
                eff_lr, eff_lr_key, eff_wd, eff_betas, eff_eps, eff_mode, is_fp32_state, is_exempt
            ) = _apply_override_rule(
                name, p, rule, lr=lr, eff_lr=eff_lr, eff_lr_key=eff_lr_key,
                eff_wd=eff_wd, eff_betas=eff_betas, eff_eps=eff_eps, eff_mode=eff_mode,
                is_fp32_state=is_fp32_state, is_exempt=is_exempt,
                protected_fp32=bool(
                    p.ndim < 2 or is_emb or is_norm or eff_ssm or is_conv_always_fp32 or is_modality_fp32
                ),
                no_decay_target=bool(is_norm or eff_ssm or is_1d_or_bias),
            )  # fmt: skip
        is_fp32_grp = bool(
            is_emb
            or is_norm
            or eff_ssm
            or (is_ssm_tier2 and promote_ssm_conv_fp32)
            or is_modality_fp32
            or (is_conv_always_fp32 and is_fp32_state)
        )
        key = (
            is_fp32_grp, eff_wd, is_emb, is_norm, is_exempt, is_fp32_state,
            is_moe_grouped, is_emb_rowv, eff_lr_key, eff_betas, eff_eps, eff_mode,
        )  # fmt: skip
        bucket = buckets.setdefault(key, ([], [], eff_lr))
        bucket[0].append(p)
        bucket[1].append(str(name))

    quant_groups: list[dict[str, Any]] = []
    fp32_groups: list[dict[str, Any]] = []
    for (
        is_fp32_grp, eff_wd, is_emb, is_norm, is_exempt, is_fp32_state,
        is_moe_grouped, is_emb_rowv, _eff_lr_key, eff_betas, eff_eps, eff_mode,
    ), (params, names, grp_lr) in buckets.items():  # fmt: skip
        if not params:
            continue
        grp: dict[str, Any] = dict(extra_group_meta) if extra_group_meta is not None else {}
        grp_emb_mode = (
            (
                "fp32"
                if (is_fp32_state and canon_emb_mode == "row_v_int8_m" and not is_emb_rowv)
                else canon_emb_mode
            )
            if is_emb
            else None
        )
        grp.update(
            {
                "params": params,
                "param_names": names,
                "lr": grp_lr,
                "betas": eff_betas,
                "eps": eff_eps,
                "weight_decay": eff_wd,
                "zipsr_emb": bool(is_emb),
                "is_embedding": bool(is_emb),
                "emb_state_mode": grp_emb_mode,
                "zipsr_norm": bool(is_norm),
                "fp32_state": bool(is_fp32_state),
                "cautious_exempt": bool(is_exempt),
                "is_moe_grouped": bool(is_moe_grouped),
            }
        )
        if is_emb_rowv:
            grp["emb_row_v_int8_m"] = True
        if eff_mode is not None:
            grp["mode"] = eff_mode
        (fp32_groups if is_fp32_grp else quant_groups).append(grp)
    return quant_groups, fp32_groups


def _check_fp32_non_emb_2d_guard(
    groups: Sequence[Mapping[str, Any]],
    *,
    max_ratio: float = 0.05,
    action: str = "warn",
) -> float:
    if action not in ("warn", "raise", "ignore"):
        raise ValueError(f"fp32_guard_action must be 'warn', 'raise', or 'ignore'; got {action!r}")
    seen: set[int] = set()
    tot_2d = f32_2d = 0
    pats: dict[str, int] = {}
    for g in groups:
        is_emb = bool(g.get("zipsr_emb", False))
        is_f32 = bool(g.get("fp32_state", False))
        names = list(g.get("param_names") or ())
        names += [""] * (len(g["params"]) - len(names))
        for nm, p in zip(names, g["params"], strict=False):
            pid = id(p)
            if pid in seen or is_emb:
                continue
            seen.add(pid)
            if p.ndim < 2:
                continue
            ne = int(p.numel())
            tot_2d += ne
            if is_f32:
                f32_2d += ne
                pat = ".".join("N" if s.isdigit() else s for s in str(nm or "<unnamed>").split("."))
                pats[pat] = pats.get(pat, 0) + ne
    ratio = float(f32_2d) / float(max(1, tot_2d))
    if tot_2d > 0 and ratio > float(max_ratio) and action != "ignore":
        top3 = sorted(pats.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        detail = ", ".join(f"{k}({100.0 * v / float(tot_2d):.1f}%)" for k, v in top3)
        msg = f"fp32_non_emb_2d_ratio={100.0 * ratio:.1f}% exceeds guard {100.0 * max_ratio:.1f}%; top 2D FP32 patterns: {detail}"
        if action == "raise":
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
    return ratio
