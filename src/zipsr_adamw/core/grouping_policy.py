# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Declarative structure-first `GroupingPolicy` and structural parameter predicates."""
from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn
from .arch_profiles import (
    EMB_ROWV_BLOCK_C, EMB_STATE_MODE_ALIASES, RLVR_PRESET_DEFAULTS,
    SUPPORTED_EMB_STATE_MODES, SUPPORTED_PRESETS, ArchProfile,
    _BUILTIN_PROFILES_DATA as _BUILTIN_PROFILES_DATA, _DEFAULT_PROFILE, _PROFILE_REGISTRY as _PROFILE_REGISTRY, _dedup_tuple,
    get_arch_profile, list_arch_profiles, merge_arch_profiles,
    normalize_emb_state_mode, register_arch_profile, resolve_preset,
)
from .primitives import unwrap_local as _unwrap_local
CONV_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_NORM_TYPES: tuple[type[nn.Module], ...] = tuple(
    t
    for t in (
        nn.LayerNorm,
        getattr(nn, "RMSNorm", None),
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    if t is not None
)
_ADALN_CLASS_SUBSTRINGS: tuple[str, ...] = (
    "AdaLayerNorm",
    "AdaRMSNorm",
    "AdaGroupNorm",
    "LayerNormZero",
    "RMSNormZero",
    "LayerNormContinuous",
)
def _orig_class_names(module: nn.Module) -> tuple[str, ...]:
    """Unwrap FSDP2 dynamic `FSDP<Orig>` subclasses by walking `__mro__`."""
    out: list[str] = []
    for cls in type(module).__mro__:
        cname = cls.__name__
        if cls in (object, nn.Module) or cname == "FSDPModule":
            continue
        if cname.startswith("FSDP") and any(b.__name__ == "FSDPModule" for b in cls.__bases__):
            continue
        out.append(cname)
    return tuple(out) or (type(module).__name__,)
@dataclass(frozen=True, slots=True)
class GroupingPolicy:
    """Declarative two-stage parameter grouping policy (structure first, profile globs second)."""
    profile: str | ArchProfile = "default"
    conv_fp32_max_numel: int | None = 65536
    adaln_fp32_max_numel: int | None = 1_048_576
    block_size: int = 128
    promote_embeddings: bool = True
    promote_norms: bool = True
    promote_dtypes: bool = True
    emb_state_fp32: bool = False
    emb_state_mode: str | None = None
    no_decay_1d: bool = True
    promote_ssm_conv_fp32: bool = False
    exempt_cautious_patterns: tuple[str, ...] | None = None
    def resolve_profile(self) -> ArchProfile:
        return (
            self.profile
            if isinstance(self.profile, ArchProfile)
            else get_arch_profile(self.profile)
        )
    def split_model(
        self,
        model: nn.Module,
        *,
        lr: float | torch.Tensor,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        lr_rules: Any = None,
        param_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
        """Apply this policy to `model` and return `(quant_groups, fp32_groups, emb_ids, norm_ids)`."""
        from ..grouping import split_zipsr_param_groups
        prof = self.resolve_profile()
        pats = (
            self.exempt_cautious_patterns
            if self.exempt_cautious_patterns is not None
            else prof.cautious_exempt_tokens
        )
        return split_zipsr_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            promote_embeddings=self.promote_embeddings,
            promote_norms=self.promote_norms,
            promote_dtypes=self.promote_dtypes,
            emb_state_fp32=self.emb_state_fp32,
            emb_state_mode=self.emb_state_mode,
            exempt_cautious_patterns=pats,
            no_decay_1d=self.no_decay_1d,
            block_size=self.block_size,
            conv_fp32_max_numel=self.conv_fp32_max_numel,
            adaln_fp32_max_numel=self.adaln_fp32_max_numel,
            promote_ssm_conv_fp32=self.promote_ssm_conv_fp32,
            lr_rules=lr_rules,
            param_overrides=param_overrides,
            profile=prof,
        )
_SSM_CONTEXT_TOKENS: frozenset[str] = frozenset({"mamba", "ssm", "mixer", "deltanet", "gdn", "linear_attn"})  # fmt: skip
_MOE_ROUTER_CONTEXT_TOKENS: frozenset[str] = frozenset({"moe", "experts", "routed_experts", "block_sparse_moe", "sparse_moe", "feed_forward", "mlp"})  # fmt: skip
_SSM_TIER2_TOKENS: tuple[str, ...] = ("conv1d", "q_conv1d", "k_conv1d", "v_conv1d", "in_proj_a", "in_proj_b", "a_proj", "b_proj")  # fmt: skip
def is_ssm_fp32_param_name(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    """Match Tier-1 SSM/GDN/Mamba2 scalars (`a_log`, `dt_bias`, context `d`/`beta`/`beta_bias`)."""
    if name_matches_segments(name, profile.ssm_fp32_tokens):
        return True
    segs = tuple(s for s in str(name).lower().split(".") if s)
    return bool(segs and segs[-1] in ("d", "beta", "beta_bias") and any(s in _SSM_CONTEXT_TOKENS for s in segs[:-1]))  # fmt: skip
def is_moe_router_param_name(name: str) -> bool:
    """Match Tier-1 MoE router params without catching dense MLP `gate_proj` weights."""
    segs = tuple(s for s in str(name).lower().split(".") if s)
    if "e_score_correction_bias" in segs:
        return True
    if len(segs) >= 2 and segs[-2] == "router" and segs[-1] in ("weight", "bias"):
        return True
    return bool(len(segs) >= 3 and segs[-2] == "gate" and segs[-1] in ("weight", "bias") and any(s in _MOE_ROUTER_CONTEXT_TOKENS for s in segs[:-2]))  # fmt: skip
def is_moe_router_2d_param(name: str, param: torch.Tensor) -> bool:
    """Match 2D `[E, d]` MoE `gate`/`router` weights for FP32 promotion and Cautious exemption."""
    if param.ndim != 2 or min(int(param.shape[0]), int(param.shape[1])) > 256:
        return False
    segs = tuple(s for s in str(name).lower().split(".") if s)
    if not segs:
        return False
    if len(segs) >= 2 and segs[-2] == "router" and segs[-1] in ("weight", "bias"):
        return True
    if segs[-1] == "router" or (segs[-1] == "gate" and any(s in _MOE_ROUTER_CONTEXT_TOKENS for s in segs[:-1])):  # fmt: skip
        return True
    return is_moe_router_param_name(name)
def is_ssm_tier2_param_name(name: str) -> bool:
    """Match Tier-2 SSM conv1d / narrow gating projections (default FP32 state, opt-in FP32 weight)."""
    return name_matches_segments(name, _SSM_TIER2_TOKENS)
def name_matches_segments(name: str, patterns: Sequence[str]) -> bool:
    """Exact dot-separated segment slice matching (never raw substring on `'gate'`)."""
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    n_segs = len(segs)
    for pat in patterns:
        pat_segs = tuple(seg for seg in str(pat).strip().lower().split(".") if seg)
        m = len(pat_segs)
        if m and m <= n_segs:
            for i in range(n_segs - m + 1):
                if segs[i : i + m] == pat_segs:
                    return True
    return False
def is_conv_segment(seg: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    s = seg.lower()
    return s in profile.conv_name_tokens or s.endswith(profile.conv_suffixes)
def is_inside_repeating_block(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    return any(seg in profile.repeating_block_tokens for seg in str(name).lower().split("."))
def is_adaln_module(module: nn.Module, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    toks = _dedup_tuple(_ADALN_CLASS_SUBSTRINGS, profile.adaln_class_prefixes)
    return any(cname.lstrip("_").startswith(tok) for cname in _orig_class_names(module) for tok in toks)  # fmt: skip
def is_1d_norm_module(module: nn.Module, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    if isinstance(module, _NORM_TYPES):
        return True
    for cls_name in _orig_class_names(module):
        if cls_name in profile.norm_class_names or "RMSNorm" in cls_name or "LayerNorm" in cls_name:
            return True
    return False
def is_embedding_module(
    module: nn.Module, name: str = "", profile: ArchProfile = _DEFAULT_PROFILE
) -> bool:
    if isinstance(module, nn.Embedding):
        return True
    return bool(name) and name_matches_segments(name, profile.embed_module_tokens)
def is_modality_fp32_param_name(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    if name_matches_segments(name, profile.modality_fp32_tokens):
        return True
    return not is_inside_repeating_block(name, profile) and name_matches_segments(
        name, profile.head_only_modality_fp32_tokens
    )
def is_norm_param_name(name: str, profile: ArchProfile = _DEFAULT_PROFILE) -> bool:
    if name_matches_segments(name, profile.norm_name_tokens):
        return True
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    cand = segs[-2:] if len(segs) >= 2 else segs
    return any(seg.endswith(profile.norm_suffixes) for seg in cand)
def is_conv_param_name(
    name: str, param: torch.Tensor, profile: ArchProfile = _DEFAULT_PROFILE
) -> bool:
    segs = name.lower().split(".")
    if len(segs) >= 2 and segs[-1] in ("weight", "bias"):
        parent = segs[-2]
        if is_conv_segment(parent, profile):
            if parent in ("conv", "short_conv") and param.ndim == 2 and min(param.shape) > 8:
                return False
            return True
        if parent in profile.patch_embed_tokens:
            return True
        if (
            param.ndim >= 3
            and parent == "proj"
            and any(tok in segs for tok in profile.patch_embed_tokens)
        ):
            return True
    if param.ndim >= 3 and name_matches_segments(name, profile.conv_name_tokens):
        return True
    return bool(
        param.ndim == 2
        and min(param.shape) <= 8
        and len(segs) >= 2
        and segs[-1] == "weight"
        and segs[-2] not in ("in_proj", "out_proj")
        and any(is_conv_segment(seg, profile) for seg in segs[:-1])
    )
def is_moe_grouped_tensor(
    name: str,
    param: torch.Tensor,
    module: nn.Module | None = None,
    *,
    block_size: int = 128,
    profile: ArchProfile = _DEFAULT_PROFILE,
) -> bool:
    p_local = _unwrap_local(param)
    if p_local.ndim not in (3, 4) or math.prod(int(d) for d in p_local.shape[1:]) < int(block_size):
        return False
    if module is not None and (
        isinstance(module, CONV_MODULES)
        or isinstance(module, nn.Embedding)
        or is_1d_norm_module(module, profile)
    ):
        return False
    if name:
        segs = tuple(seg for seg in str(name).lower().split(".") if seg)
        if name_matches_segments(name, profile.non_moe_3d_reject_tokens) or any(
            is_conv_segment(seg, profile) for seg in segs
        ):
            return False
    if module is not None and any(cn.endswith("Experts") for cn in _orig_class_names(module)):
        return True
    if not name:
        return False
    if name_matches_segments(name, profile.moe_grouped_name_tokens):
        return True
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    if any(seg.startswith(profile.moe_grouped_prefixes) for seg in segs):
        return True
    return any(seg in profile.moe_grouped_leaf_tokens for seg in segs[-2:])
def name_matches_exempt_cautious(
    name: str, patterns: Sequence[str], profile: ArchProfile = _DEFAULT_PROFILE
) -> bool:
    segs = tuple(seg for seg in str(name).lower().split(".") if seg)
    if not segs:
        return False
    non_conv = [
        p.strip().lower() for p in patterns if p.strip().lower() not in ("conv", "short_conv")
    ]
    has_conv = any(p.strip().lower() in ("conv", "short_conv") for p in patterns)
    if non_conv and name_matches_segments(name, non_conv):
        return True
    return bool(
        has_conv
        and len(segs) >= 2
        and segs[-1] in ("weight", "bias")
        and is_conv_segment(segs[-2], profile)
    )
def collect_module_maps(
    model: nn.Module, profile: ArchProfile = _DEFAULT_PROFILE
) -> tuple[dict[int, nn.Module], set[int], set[int]]:
    param_module_map: dict[int, nn.Module] = {}
    conv_ids: set[int] = set()
    adaln_ids: set[int] = set()
    for _mod_name, module in model.named_modules():
        is_conv_mod = isinstance(module, CONV_MODULES)
        if is_adaln_module(module, profile):
            for p in module.parameters(recurse=True):
                adaln_ids.add(id(p))
        for p in module.parameters(recurse=False):
            pid = id(p)
            param_module_map.setdefault(pid, module)
            if is_conv_mod:
                conv_ids.add(pid)
    return param_module_map, conv_ids, adaln_ids
__all__ = [
    "CONV_MODULES", "EMB_ROWV_BLOCK_C", "EMB_STATE_MODE_ALIASES", "RLVR_PRESET_DEFAULTS",
    "SUPPORTED_EMB_STATE_MODES", "SUPPORTED_PRESETS", "ArchProfile", "GroupingPolicy",
    "_orig_class_names", "collect_module_maps", "get_arch_profile", "is_1d_norm_module",
    "is_adaln_module", "is_conv_param_name", "is_conv_segment", "is_embedding_module",
    "is_inside_repeating_block", "is_modality_fp32_param_name", "is_moe_grouped_tensor",
    "is_moe_router_2d_param", "is_moe_router_param_name", "is_norm_param_name",
    "is_ssm_fp32_param_name", "is_ssm_tier2_param_name", "list_arch_profiles",
    "merge_arch_profiles", "name_matches_exempt_cautious", "name_matches_segments",
    "normalize_emb_state_mode", "register_arch_profile", "resolve_preset",
]  # fmt: skip
