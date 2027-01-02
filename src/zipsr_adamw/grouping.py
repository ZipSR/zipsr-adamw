# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Parameter grouping consumer backed by declarative `core.grouping_policy` (`R5`)."""
from __future__ import annotations
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
import torch
import torch.nn as nn
from .core.grouping_policy import CONV_MODULES as _CONV_MODULES  # noqa: F401
from .core.grouping_policy import (
    ArchProfile,
    GroupingPolicy,
    get_arch_profile,
    is_1d_norm_module,
    is_adaln_module,
    is_embedding_module,
    is_modality_fp32_param_name,
    is_moe_grouped_tensor,
    is_moe_router_2d_param,
    is_moe_router_param_name,
    is_ssm_fp32_param_name,
    is_ssm_tier2_param_name,
    list_arch_profiles,
    register_arch_profile,
)
from .core.grouping_policy import collect_module_maps as _collect_module_maps
from .core.grouping_policy import is_conv_param_name as _is_conv_param_name  # noqa: F401
from .core.grouping_policy import is_norm_param_name as _is_norm_param_name
from .core.grouping_policy import name_matches_exempt_cautious as _name_matches_exempt_cautious
from .core.grouping_policy import name_matches_segments as _name_matches_patterns
_DEFAULT_PROF = get_arch_profile("default")
_VALID_OVERRIDE_MODES: frozenset[str] = frozenset(
    {"fp32_master", "bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"}
)
DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: tuple[str, ...] = _DEFAULT_PROF.cautious_exempt_tokens
_DIRECT_EMBED_PARAM_TOKENS: tuple[str, ...] = _DEFAULT_PROF.direct_embed_param_tokens
_EMBED_NAME_TOKENS: tuple[str, ...] = _DEFAULT_PROF.embed_module_tokens
_SSM_FP32_TOKENS: tuple[str, ...] = _DEFAULT_PROF.ssm_fp32_tokens
_ALWAYS_FP32_CONV_TOKENS: tuple[str, ...] = _DEFAULT_PROF.always_fp32_conv_tokens
_DIT_COND_FP32_TOKENS: tuple[str, ...] = (
    get_arch_profile("dit_diffusion").modality_fp32_tokens
    + get_arch_profile("dit_diffusion").head_only_modality_fp32_tokens
)
_VLA_FP32_HEAD_TOKENS: tuple[str, ...] = (
    get_arch_profile("vla_robotics").modality_fp32_tokens
    + get_arch_profile("vlm").modality_fp32_tokens
)
_RESERVED_GROUP_KEYS: frozenset[str] = frozenset(
    {
        "params",
        "param_names",
        "lr",
        "betas",
        "eps",
        "weight_decay",
        "zipsr_emb",
        "is_embedding",
        "emb_state_mode",
        "zipsr_norm",
        "fp32_state",
        "cautious_exempt",
        "is_moe_grouped",
        "emb_row_v_int8_m",
    }  # fmt: skip
)
@dataclass(frozen=True, slots=True)
class ParamOverrideRule:
    """First-match-wins per-parameter hyperparameter override preserving ZipSR safety tags."""
    pattern: str
    lr: float | None = None
    lr_scale: float | None = None
    weight_decay: float | None = None
    betas: tuple[float, float] | None = None
    eps: float | None = None
    mode: str | None = None
    fp32_state: bool | None = None
    cautious_exempt: bool | None = None
    allow_1d_decay: bool = False
    match_kind: Literal["auto", "prefix", "glob", "regex"] = "auto"
    def __post_init__(self) -> None:
        if not str(self.pattern).strip():
            raise ValueError("ParamOverrideRule.pattern must be non-empty.")
        if self.lr is not None and self.lr_scale is not None:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): 'lr' and 'lr_scale' are mutually exclusive."
            )
        for field_name, val in (
            ("lr", self.lr),
            ("lr_scale", self.lr_scale),
            ("weight_decay", self.weight_decay),
            ("eps", self.eps),
        ):
            if val is not None and float(val) < 0.0:
                raise ValueError(
                    f"ParamOverrideRule({self.pattern!r}): {field_name} must be >= 0, got {val}"
                )
        if self.betas is not None and not (
            0.0 <= float(self.betas[0]) < 1.0 and 0.0 <= float(self.betas[1]) < 1.0
        ):
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): betas must be in [0, 1), got {self.betas}"
            )
        if self.mode is not None and str(self.mode) not in _VALID_OVERRIDE_MODES:
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): unsupported mode={self.mode!r}; "
                f"expected one of {sorted(_VALID_OVERRIDE_MODES)}"
            )
        if self.match_kind not in ("auto", "prefix", "glob", "regex"):
            raise ValueError(
                f"ParamOverrideRule({self.pattern!r}): invalid match_kind={self.match_kind!r}"
            )
def match_exempt_cautious_names(
    names: Sequence[str], patterns: Sequence[str] | None = None
) -> set[str]:
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    return {str(name) for name in names if _name_matches_exempt_cautious(str(name), pats)}
def match_exempt_cautious_param_names(
    model: nn.Module, patterns: Sequence[str] | None = None
) -> set[str]:
    return match_exempt_cautious_names(
        [str(n) for n, _p in model.named_parameters(remove_duplicate=False)], patterns=patterns
    )
def match_exempt_cautious_param_ids(
    model: nn.Module, patterns: Sequence[str] | None = None
) -> set[int]:
    pats = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS if patterns is None else tuple(patterns)
    return {
        id(p)
        for n, p in model.named_parameters(remove_duplicate=False)
        if _name_matches_exempt_cautious(n, pats)
    }
def _promote_adaln_module(module: nn.Module, norm_ids: set[int], seen: set[int], *, promote_embeddings: bool, promote_dtypes: bool, adaln_fp32_max_numel: int | None) -> None:
    emb_desc = {id(ep) for sub in module.modules() if isinstance(sub, nn.Embedding) for ep in sub.parameters(recurse=False)} if promote_embeddings else set()  # fmt: skip
    for p in module.parameters(recurse=True):
        pid = id(p)
        if not p.requires_grad or pid in seen or pid in emb_desc:
            continue
        if adaln_fp32_max_numel is not None and p.ndim >= 2 and int(p.numel()) >= int(adaln_fp32_max_numel):  # fmt: skip
            continue
        seen.add(pid)
        _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
        norm_ids.add(pid)
def _classify_promote_mod(mod_name: str, module: nn.Module, emb_ids: set[int], norm_ids: set[int], seen: set[int], promote_embeddings: bool, promote_norms: bool, promote_dtypes: bool, adaln_max: int | None, prof: ArchProfile) -> None:
    if promote_embeddings and isinstance(module, nn.Embedding):
        target, params_iter = emb_ids, module.parameters(recurse=False)
    elif promote_norms and is_adaln_module(module, prof):
        _promote_adaln_module(module, norm_ids, seen, promote_embeddings=promote_embeddings, promote_dtypes=promote_dtypes, adaln_fp32_max_numel=adaln_max)
        return
    elif promote_norms and is_1d_norm_module(module, prof):
        target, params_iter = norm_ids, module.parameters(recurse=False)
    elif promote_embeddings and mod_name and _name_matches_patterns(mod_name, prof.embed_module_tokens):
        target, params_iter = emb_ids, module.parameters(recurse=False)
    else:
        return
    for p in params_iter:
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
            target.add(id(p))
def _classify_promote_param(param_name: str, p: torch.Tensor, emb_ids: set[int], norm_ids: set[int], seen: set[int], promote_embeddings: bool, promote_norms: bool, promote_dtypes: bool, promo_ssm_conv: bool, prof: ArchProfile) -> None:
    if not p.requires_grad or id(p) in seen:
        return
    if promote_embeddings and _name_matches_patterns(param_name, prof.direct_embed_param_tokens):
        emb_ids.add(id(p))
    elif promote_norms and ((p.ndim <= 1 and _is_norm_param_name(param_name, prof)) or is_ssm_fp32_param_name(param_name, prof) or is_moe_router_param_name(param_name) or is_moe_router_2d_param(param_name, p)):
        norm_ids.add(id(p))
    elif not (promote_norms and ((promo_ssm_conv and is_ssm_tier2_param_name(param_name)) or is_modality_fp32_param_name(param_name, prof))):
        return
    seen.add(id(p))
    if isinstance(p, nn.Parameter):
        _maybe_promote_fp32(p, promote_dtypes=promote_dtypes)
def promote_embeddings_and_norms_to_fp32(
    model: nn.Module, *, promote_embeddings: bool = True, promote_norms: bool = True,
    promote_dtypes: bool = True, adaln_fp32_max_numel: int | None = 1_048_576,
    promote_ssm_conv_fp32: bool = False, profile: ArchProfile | None = None,
) -> tuple[set[int], set[int]]:
    """Identify (and optionally cast in-place to FP32) embedding, positional/cls, and norm params."""
    prof = _DEFAULT_PROF if profile is None else profile
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    seen: set[int] = set()
    for mod_name, module in model.named_modules():
        _classify_promote_mod(mod_name, module, emb_ids, norm_ids, seen, promote_embeddings, promote_norms, promote_dtypes, adaln_fp32_max_numel, prof)
    if promote_embeddings or promote_norms:
        for param_name, p in model.named_parameters(remove_duplicate=False):
            _classify_promote_param(param_name, p, emb_ids, norm_ids, seen, promote_embeddings, promote_norms, promote_dtypes, promote_ssm_conv_fp32, prof)
    return emb_ids, norm_ids
def _collect_named_id_sets(
    items: list[tuple[str, torch.Tensor]], pats: tuple[str, ...],
    promote_embeddings: bool, promote_norms: bool, prof: ArchProfile,
) -> tuple[set[int], set[int], set[int]]:
    emb_ids: set[int] = set()
    norm_ids: set[int] = set()
    exempt_ids: set[int] = set()
    for name, p in items:
        pid = id(p)
        if _name_matches_exempt_cautious(name, pats, prof) or is_modality_fp32_param_name(name, prof) or is_ssm_tier2_param_name(name):
            exempt_ids.add(pid)
        if promote_embeddings and _name_matches_patterns(name, prof.direct_embed_param_tokens):
            emb_ids.add(pid)
            exempt_ids.add(pid)
        elif promote_norms and p.ndim <= 1 and _is_norm_param_name(name, prof):
            norm_ids.add(pid)
        elif promote_norms and (is_ssm_fp32_param_name(name, prof) or is_moe_router_param_name(name) or is_moe_router_2d_param(name, p)):
            norm_ids.add(pid)
            exempt_ids.add(pid)
    return emb_ids, norm_ids, exempt_ids
def split_zipsr_named_params(
    named_parameters: Iterable[tuple[str, torch.Tensor]], *, lr: float | torch.Tensor,
    weight_decay: float = 0.1, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
    promote_embeddings: bool = True, promote_norms: bool = True, emb_state_fp32: bool = False,
    emb_state_mode: str | None = None, exempt_cautious_patterns: Sequence[str] | None = None,
    no_decay_1d: bool = True, block_size: int = 128, conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    lr_rules: Sequence[ParamOverrideRule | Mapping[str, Any]] | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]] | None = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    param_module_map: dict[int, nn.Module] | None = None, conv_ids: set[int] | None = None,
    adaln_ids: set[int] | None = None, promote_ssm_conv_fp32: bool = False,
    profile: ArchProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split a `(name, param)` iterable into ZipSR param groups without mutating dtypes."""
    prof = _DEFAULT_PROF if profile is None else profile
    pats = prof.cautious_exempt_tokens if exempt_cautious_patterns is None else tuple(exempt_cautious_patterns)
    items = [(str(name), p) for name, p in named_parameters]
    emb_ids, norm_ids, exempt_ids = _collect_named_id_sets(items, pats, promote_embeddings, promote_norms, prof)
    q_grps, f_grps = _build_groups_from_named_params(
        items, emb_ids, norm_ids, exempt_ids, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps,
        emb_state_fp32=emb_state_fp32, emb_state_mode=emb_state_mode, pats=pats, no_decay_1d=no_decay_1d,
        block_size=block_size, conv_fp32_max_numel=conv_fp32_max_numel, adaln_ids=adaln_ids,
        adaln_fp32_max_numel=adaln_fp32_max_numel, param_module_map=param_module_map, conv_ids=conv_ids,
        override_rules=_coerce_override_rules(lr_rules, param_overrides),
        promote_ssm_conv_fp32=promote_ssm_conv_fp32, promote_norms=promote_norms, profile=prof,
    )
    return q_grps, f_grps, emb_ids, norm_ids
def split_zipsr_param_groups(
    model: nn.Module,
    *,
    lr: float | torch.Tensor,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    emb_state_fp32: bool = False,
    emb_state_mode: str | None = None,
    exempt_cautious_patterns: Sequence[str] | None = None,
    no_decay_1d: bool = True,
    block_size: int = 128,
    conv_fp32_max_numel: int | None = 65536,
    adaln_fp32_max_numel: int | None = 1_048_576,
    lr_rules: (
        Sequence[ParamOverrideRule | Mapping[str, Any]]
        | Mapping[str, float | ParamOverrideRule | Mapping[str, Any]]
        | None
    ) = None,
    param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    promote_ssm_conv_fp32: bool = False,
    profile: ArchProfile | None = None,
    max_fp32_non_emb_2d_ratio: float = 0.05,
    fp32_guard_action: str = "warn",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Split model parameters into serializable ZipSR parameter groups."""
    prof = _DEFAULT_PROF if profile is None else profile
    pats = (
        prof.cautious_exempt_tokens
        if exempt_cautious_patterns is None
        else tuple(exempt_cautious_patterns)
    )
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model, promote_embeddings=promote_embeddings, promote_norms=promote_norms,
        promote_dtypes=promote_dtypes, adaln_fp32_max_numel=adaln_fp32_max_numel,
        promote_ssm_conv_fp32=promote_ssm_conv_fp32, profile=prof,
    )  # fmt: skip
    param_module_map, conv_ids, adaln_ids = _collect_module_maps(model, prof)
    exempt_ids = match_exempt_cautious_param_ids(model, patterns=pats)
    q_grps, f_grps = _build_groups_from_named_params(
        model.named_parameters(), emb_ids, norm_ids, exempt_ids, lr=lr,
        weight_decay=weight_decay, betas=betas, eps=eps, emb_state_fp32=emb_state_fp32,
        emb_state_mode=emb_state_mode, pats=pats, no_decay_1d=no_decay_1d,
        param_module_map=param_module_map, conv_ids=conv_ids, block_size=block_size,
        conv_fp32_max_numel=conv_fp32_max_numel,
        override_rules=_coerce_override_rules(lr_rules, param_overrides),
        adaln_ids=adaln_ids if promote_norms else None, adaln_fp32_max_numel=adaln_fp32_max_numel,
        promote_ssm_conv_fp32=promote_ssm_conv_fp32, promote_norms=promote_norms, profile=prof,
    )  # fmt: skip
    _check_fp32_non_emb_2d_guard(q_grps + f_grps, max_ratio=max_fp32_non_emb_2d_ratio, action=fp32_guard_action)  # fmt: skip
    return q_grps, f_grps, emb_ids, norm_ids
def _strip_inherited_hparam_defaults(groups: Sequence[dict[str, Any]], explicit: set[str]) -> None:
    for grp in groups:
        for hk in ("lr", "betas", "eps"):
            grp.pop(hk, None) if hk not in explicit else None
        if "weight_decay" not in explicit and not grp.get("zipsr_norm"):
            grp.pop("weight_decay", None)
def _tag_one_raw_group(
    raw_grp: Any, id_to_name: dict[int, str], ctx: tuple[Any, ...]
) -> list[dict[str, Any]]:
    from .core.runtime_hooks import get_param_name
    if not isinstance(raw_grp, dict) or "params" not in raw_grp:
        raise ValueError("Each raw param group must be a dict containing 'params'.")
    ps_list = [raw_grp["params"]] if isinstance(raw_grp["params"], torch.Tensor) else list(raw_grp["params"])
    named_sub = [(id_to_name.get(id(p)) or get_param_name(p, raw_grp), p) for p in ps_list]
    g_betas = tuple(raw_grp.get("betas", (0.9, 0.999)))
    q_g, f_g = _build_groups_from_named_params(
        named_sub, ctx[0], ctx[1], ctx[2], lr=raw_grp.get("lr", 1e-3),
        weight_decay=float(raw_grp.get("weight_decay", 0.0)),
        betas=(float(g_betas[0]), float(g_betas[1])), eps=float(raw_grp.get("eps", 1e-8)),
        emb_state_fp32=ctx[6], emb_state_mode=ctx[7], pats=ctx[8], no_decay_1d=False,
        param_module_map=ctx[3], conv_ids=ctx[4], block_size=ctx[10],
        conv_fp32_max_numel=ctx[9], adaln_ids=ctx[5], adaln_fp32_max_numel=ctx[11],
        extra_group_meta={k: v for k, v in raw_grp.items() if k not in _RESERVED_GROUP_KEYS},
        preserve_user_decay_1d=True, promote_ssm_conv_fp32=ctx[12], profile=ctx[13],
    )
    _strip_inherited_hparam_defaults((*q_g, *f_g), {k for k in ("lr", "weight_decay", "betas", "eps") if k in raw_grp})
    return [*q_g, *f_g]
def tag_zipsr_param_groups(
    model: nn.Module, raw_groups: Sequence[dict[str, Any]], *, promote_dtypes: bool = False,
    emb_state_fp32: bool = False, emb_state_mode: str | None = None,
    conv_fp32_max_numel: int | None = 65536, adaln_fp32_max_numel: int | None = 1_048_576,
    exempt_cautious_patterns: Sequence[str] | None = None, block_size: int = 128,
    promote_ssm_conv_fp32: bool = False, profile: ArchProfile | None = None,
) -> list[dict[str, Any]]:
    """Tag user-supplied raw param groups with ZipSR safety metadata while preserving user keys."""
    prof = _DEFAULT_PROF if profile is None else profile
    pats = prof.cautious_exempt_tokens if exempt_cautious_patterns is None else tuple(exempt_cautious_patterns)
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model, promote_embeddings=True, promote_norms=True, promote_dtypes=promote_dtypes,
        adaln_fp32_max_numel=adaln_fp32_max_numel, promote_ssm_conv_fp32=promote_ssm_conv_fp32, profile=prof,
    )
    maps = _collect_module_maps(model, prof)
    ctx = (
        emb_ids, norm_ids, match_exempt_cautious_param_ids(model, patterns=pats),
        *maps, emb_state_fp32, emb_state_mode, pats, conv_fp32_max_numel,
        block_size, adaln_fp32_max_numel, promote_ssm_conv_fp32, prof,
    )
    return [
        t
        for raw_grp in raw_groups
        for t in _tag_one_raw_group(raw_grp, {id(p): str(n) for n, p in model.named_parameters(remove_duplicate=False)}, ctx)
    ]
__all__ = ["ArchProfile", "DEFAULT_EXEMPT_CAUTIOUS_PATTERNS", "GroupingPolicy", "ParamOverrideRule", "get_arch_profile", "is_1d_norm_module", "is_adaln_module", "is_embedding_module", "is_modality_fp32_param_name", "is_moe_grouped_tensor", "list_arch_profiles", "match_exempt_cautious_names", "match_exempt_cautious_param_ids", "match_exempt_cautious_param_names", "promote_embeddings_and_norms_to_fp32", "register_arch_profile", "split_zipsr_named_params", "split_zipsr_param_groups", "tag_zipsr_param_groups"]  # fmt: skip
from .core.grouping_helpers import (  # noqa: E402, F401
    _apply_override_rule,
    _build_groups_from_named_params,
    _check_fp32_non_emb_2d_guard,
    _coerce_override_rules,
    _match_first_rule,
    _maybe_promote_fp32,
    _rule_matches_name,
)
