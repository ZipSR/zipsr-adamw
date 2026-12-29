# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Data-only `ArchProfile` registry, embedding state modes, and preset defaults."""
from __future__ import annotations
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
def _dedup_tuple(*parts: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for seq in parts:
        for item in seq:
            s = str(item)
            if s not in seen:
                seen.add(s)
                out.append(s)
    return tuple(out)
@dataclass(frozen=True)
class ArchProfile:
    """Data-only architecture classification profile loaded from Python or JSON."""
    name: str
    embed_module_tokens: tuple[str, ...] = ()
    direct_embed_param_tokens: tuple[str, ...] = ()
    norm_class_names: frozenset[str] = frozenset()
    norm_name_tokens: tuple[str, ...] = ()
    norm_suffixes: tuple[str, ...] = ("_norm", "layernorm", "rmsnorm")
    conv_name_tokens: tuple[str, ...] = ()
    conv_suffixes: tuple[str, ...] = ()
    always_fp32_conv_tokens: tuple[str, ...] = ()
    patch_embed_tokens: tuple[str, ...] = ()
    ssm_fp32_tokens: tuple[str, ...] = ()
    modality_fp32_tokens: tuple[str, ...] = ()
    head_only_modality_fp32_tokens: tuple[str, ...] = ()
    repeating_block_tokens: frozenset[str] = frozenset()
    adaln_class_prefixes: tuple[str, ...] = ()
    moe_grouped_name_tokens: tuple[str, ...] = ()
    moe_grouped_prefixes: tuple[str, ...] = ()
    moe_grouped_leaf_tokens: frozenset[str] = frozenset()
    non_moe_3d_reject_tokens: tuple[str, ...] = ()
    cautious_exempt_tokens: tuple[str, ...] = ()
    default_conv_fp32_max_numel: int | None = 65536
    default_adaln_fp32_max_numel: int | None = 1_048_576
    @classmethod
    def from_json(cls, source: str | Path | Mapping[str, Any]) -> ArchProfile:
        """Construct an `ArchProfile` from a JSON file path, JSON string, or mapping."""
        data: Mapping[str, Any]
        if isinstance(source, Mapping):
            data = source
        elif isinstance(source, Path) or (
            isinstance(source, str) and not source.lstrip().startswith("{")
        ):
            data = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            data = json.loads(source)
        if not isinstance(data, Mapping) or "name" not in data:
            raise ValueError("ArchProfile JSON must be an object containing 'name'.")
        fset_fields = {"norm_class_names", "repeating_block_tokens", "moe_grouped_leaf_tokens"}
        tup_fields = {
            "embed_module_tokens", "direct_embed_param_tokens", "norm_name_tokens", "norm_suffixes",
            "conv_name_tokens", "conv_suffixes", "always_fp32_conv_tokens", "patch_embed_tokens",
            "ssm_fp32_tokens", "modality_fp32_tokens", "head_only_modality_fp32_tokens",
            "adaln_class_prefixes", "moe_grouped_name_tokens", "moe_grouped_prefixes",
            "non_moe_3d_reject_tokens", "cautious_exempt_tokens",
        }  # fmt: skip
        kw: dict[str, Any] = {"name": str(data["name"])}
        for key in fset_fields:
            if key in data:
                kw[key] = frozenset(str(x) for x in data[key])
        for key in tup_fields:
            if key in data:
                kw[key] = tuple(str(x) for x in data[key])
        for key in ("default_conv_fp32_max_numel", "default_adaln_fp32_max_numel"):
            if key in data:
                kw[key] = None if data[key] is None else int(data[key])
        return cls(**kw)
def merge_arch_profiles(name: str, profiles: Sequence[ArchProfile]) -> ArchProfile:
    """Merge multiple `ArchProfile` instances preserving insertion order."""
    return ArchProfile(
        name=name,
        embed_module_tokens=_dedup_tuple(*(p.embed_module_tokens for p in profiles)),
        direct_embed_param_tokens=_dedup_tuple(*(p.direct_embed_param_tokens for p in profiles)),
        norm_class_names=frozenset().union(*(p.norm_class_names for p in profiles)),
        norm_name_tokens=_dedup_tuple(*(p.norm_name_tokens for p in profiles)),
        norm_suffixes=_dedup_tuple(*(p.norm_suffixes for p in profiles)),
        conv_name_tokens=_dedup_tuple(*(p.conv_name_tokens for p in profiles)),
        conv_suffixes=_dedup_tuple(*(p.conv_suffixes for p in profiles)),
        always_fp32_conv_tokens=_dedup_tuple(*(p.always_fp32_conv_tokens for p in profiles)),
        patch_embed_tokens=_dedup_tuple(*(p.patch_embed_tokens for p in profiles)),
        ssm_fp32_tokens=_dedup_tuple(*(p.ssm_fp32_tokens for p in profiles)),
        modality_fp32_tokens=_dedup_tuple(*(p.modality_fp32_tokens for p in profiles)),
        head_only_modality_fp32_tokens=_dedup_tuple(
            *(p.head_only_modality_fp32_tokens for p in profiles)
        ),
        repeating_block_tokens=frozenset().union(*(p.repeating_block_tokens for p in profiles)),
        adaln_class_prefixes=_dedup_tuple(*(p.adaln_class_prefixes for p in profiles)),
        moe_grouped_name_tokens=_dedup_tuple(*(p.moe_grouped_name_tokens for p in profiles)),
        moe_grouped_prefixes=_dedup_tuple(*(p.moe_grouped_prefixes for p in profiles)),
        moe_grouped_leaf_tokens=frozenset().union(*(p.moe_grouped_leaf_tokens for p in profiles)),
        non_moe_3d_reject_tokens=_dedup_tuple(*(p.non_moe_3d_reject_tokens for p in profiles)),
        cautious_exempt_tokens=_dedup_tuple(*(p.cautious_exempt_tokens for p in profiles)),
    )
_BUILTIN_PROFILES_DATA: dict[str, dict[str, Any]] = json.loads(
    Path(__file__).with_name("arch_profiles.json").read_text(encoding="utf-8")
)
_PROFILE_REGISTRY: dict[str, ArchProfile] = {
    name: ArchProfile.from_json(spec) for name, spec in _BUILTIN_PROFILES_DATA.items()
}
_DEFAULT_PROFILE = merge_arch_profiles("default", tuple(_PROFILE_REGISTRY.values()))
_PROFILE_REGISTRY["default"] = _DEFAULT_PROFILE
def register_arch_profile(profile: ArchProfile, *, overwrite: bool = True) -> None:
    """Register a custom `ArchProfile` in the global grouping profile registry."""
    key = str(profile.name).strip()
    if not key:
        raise ValueError("ArchProfile.name must be a non-empty string.")
    if not overwrite and key in _PROFILE_REGISTRY:
        raise ValueError(f"ArchProfile {key!r} is already registered.")
    _PROFILE_REGISTRY[key] = profile
def get_arch_profile(name: str = "default") -> ArchProfile:
    """Fetch a registered `ArchProfile` by name (raises `KeyError` if missing)."""
    key = str(name).strip()
    if key not in _PROFILE_REGISTRY:
        raise KeyError(
            f"Unknown ArchProfile {name!r}; registered: {sorted(_PROFILE_REGISTRY.keys())}"
        )
    return _PROFILE_REGISTRY[key]
def list_arch_profiles() -> tuple[str, ...]:
    """Return sorted names of all registered `ArchProfile` entries."""
    return tuple(sorted(_PROFILE_REGISTRY.keys()))
EMB_ROWV_BLOCK_C: int = 128
SUPPORTED_EMB_STATE_MODES: tuple[str, ...] = ("4bit", "fp32", "row_v_int8_m")
EMB_STATE_MODE_ALIASES: dict[str, str] = {
    "row_v_fp32_m_int8": "row_v_int8_m",
    "row_fp32_v_int8_m": "row_v_int8_m",
}
SUPPORTED_PRESETS: tuple[str, ...] = ("rlvr",)
RLVR_PRESET_DEFAULTS: dict[str, Any] = {
    "mode": "bf16_int8_kahan",
    "use_cautious": False,
    "emb_state_mode": "row_v_int8_m",
}
def normalize_emb_state_mode(
    emb_state_mode: str | None,
    *,
    emb_state_fp32: bool = False,
) -> tuple[str, bool]:
    """Validate and normalize `(emb_state_mode, emb_state_fp32)` -> `(canonical_mode, is_fp32)`."""
    if emb_state_mode is None:
        return ("fp32", True) if emb_state_fp32 else ("4bit", False)
    raw = str(emb_state_mode).strip().lower()
    canonical = EMB_STATE_MODE_ALIASES.get(raw, raw)
    if canonical not in SUPPORTED_EMB_STATE_MODES:
        raise ValueError(
            f"Unsupported emb_state_mode={emb_state_mode!r}; expected one of "
            f"{SUPPORTED_EMB_STATE_MODES} (or alias {tuple(EMB_STATE_MODE_ALIASES)})"
        )
    if emb_state_fp32 and canonical in ("4bit", "row_v_int8_m"):
        raise ValueError(
            f"Contradictory options: emb_state_fp32=True cannot be combined with "
            f"emb_state_mode={emb_state_mode!r}"
        )
    return canonical, (canonical == "fp32")
def resolve_preset(
    preset: str | None,
    *,
    mode: str | None,
    use_cautious: bool | None,
    emb_state_mode: str | None,
    default_mode: str = "bf16_sr_noeco",
    default_use_cautious: bool = True,
) -> tuple[str, bool, str | None]:
    """Resolve optional named `preset` (e.g. `'rlvr'`) while preserving explicit overrides."""
    if preset is None:
        return (
            default_mode if mode is None else mode,
            default_use_cautious if use_cautious is None else bool(use_cautious),
            emb_state_mode,
        )
    key = str(preset).strip().lower()
    if key != "rlvr":
        raise ValueError(f"Unsupported preset={preset!r}; expected one of {SUPPORTED_PRESETS}")
    return (
        RLVR_PRESET_DEFAULTS["mode"] if mode is None else mode,
        RLVR_PRESET_DEFAULTS["use_cautious"] if use_cautious is None else bool(use_cautious),
        RLVR_PRESET_DEFAULTS["emb_state_mode"] if emb_state_mode is None else emb_state_mode,
    )
