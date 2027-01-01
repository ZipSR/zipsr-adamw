# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Training-side zero-vLLM `Zefan-Cai/LastKV` (MIT) surgery bundle with FP32 zero-WD gate guard."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from ...grouping import ParamOverrideRule
from ...losses.chunked_ce import chunked_linear_cross_entropy
from ...optim import ZipSRAdamW
from ...runtime.builder import build_zipsr_adamw

LASTKV_LICENSE: str = "MIT"
LASTKV_ZERO_WD_PATTERNS: tuple[str, ...] = (
    "blend_gates",
    "lastkv_alpha_k",
    "lastkv_alpha_v",
    "blend_params.",
    "adapters.",
)
LASTKV_UPSTREAM_KNOWN_BUGS: tuple[str, ...] = (
    "LastKV_PR2_hf_retrofit_donor_history_truncation_unmerged",
)


def _normalize_patterns(extra_zero_wd_patterns: Sequence[str] = ()) -> tuple[str, ...]:
    merged: list[str] = []
    for raw in (*LASTKV_ZERO_WD_PATTERNS, *extra_zero_wd_patterns):
        tok = str(raw).strip()
        if tok and tok not in merged:
            merged.append(tok)
    return tuple(merged)


def _is_lastkv_zero_wd_name(name: str, patterns: Sequence[str]) -> bool:
    segments = set(name.split("."))
    for pat in patterns:
        if pat.endswith("."):
            if name.startswith(pat) or (f".{pat}" in name):
                return True
        elif pat in segments or pat in name:
            return True
    return False


def build_lastkv_zipsr_param_overrides(
    *, extra_zero_wd_patterns: Sequence[str] = ()
) -> list[ParamOverrideRule]:
    """Build FP32-master, zero-weight-decay, Cautious-exempt override rules for LastKV gates/adapters."""
    rules: list[ParamOverrideRule] = []
    for pat in _normalize_patterns(extra_zero_wd_patterns):
        glob_pat = pat if any(ch in pat for ch in ("*", "?", "[")) else f"*{pat}*"
        rules.append(
            ParamOverrideRule(
                pattern=glob_pat,
                mode="fp32_master",
                fp32_state=True,
                weight_decay=0.0,
                cautious_exempt=True,
                match_kind="glob",
            )
        )
    return rules


def _check_group_fp32_island(
    name: str, param: torch.Tensor, group: dict[str, Any], is_zipsr: bool
) -> None:
    if param.is_floating_point() and param.dtype != torch.float32:
        raise ValueError(
            f"LASTKV_GATE_NON_FP32_MASTER: {name!r} must remain float32 master weight, got {param.dtype}."
        )
    if is_zipsr:
        has_fp32_flag = bool(group.get("fp32_state", False)) or str(group.get("mode", "")) == "fp32_master"
        if not has_fp32_flag:
            raise ValueError(
                f"LASTKV_GATE_NON_FP32_MASTER: {name!r} param group lacks fp32_state=True / mode='fp32_master'."
            )


def _audit_lastkv_group(
    group: dict[str, Any],
    id_to_name: dict[int, str],
    patterns: tuple[str, ...],
    is_zipsr: bool,
) -> tuple[int, int]:
    wd = float(group.get("weight_decay", 0.0))
    matched = 0
    protected = 0
    for param in group.get("params", ()):
        name = id_to_name.get(id(param), "")
        if not name or not _is_lastkv_zero_wd_name(name, patterns):
            continue
        matched += 1
        if wd != 0.0:
            raise ValueError(
                f"LASTKV_GATE_NONZERO_WEIGHT_DECAY: {name!r} received weight_decay={wd!r} (must be 0.0)."
            )
        _check_group_fp32_island(name, param, group, is_zipsr)
        protected += 1
    return matched, protected


def assert_lastkv_zero_weight_decay(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    extra_zero_wd_patterns: Sequence[str] = (),
) -> dict[str, int]:
    """Fail-closed audit ensuring every LastKV gate/adapter param stays FP32 with `weight_decay == 0.0`."""
    patterns = _normalize_patterns(extra_zero_wd_patterns)
    id_to_name = {id(p): str(n) for n, p in model.named_parameters(remove_duplicate=False)}
    is_zipsr = isinstance(optimizer, ZipSRAdamW)
    matched = 0
    protected = 0
    for group in optimizer.param_groups:
        g_m, g_p = _audit_lastkv_group(group, id_to_name, patterns, is_zipsr)
        matched += g_m
        protected += g_p
    return {
        "matched_params": matched,
        "fp32_protected_params": protected,
        "total_param_groups": len(optimizer.param_groups),
    }


def _promote_lastkv_params_fp32(model: nn.Module, patterns: Sequence[str]) -> int:
    promoted = 0
    for name, param in model.named_parameters(remove_duplicate=False):
        if _is_lastkv_zero_wd_name(str(name), patterns) and param.is_floating_point():
            if param.dtype != torch.float32:
                param.data = param.data.to(dtype=torch.float32)
                promoted += 1
    return promoted


def _make_lastkv_chunked_ce(eff_chunk: int) -> Any:
    def _chunked_ce(
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        labels: torch.Tensor,
        *,
        bias: torch.Tensor | None = None,
        ignore_index: int = -100,
        shift_labels: bool = True,
    ) -> torch.Tensor:
        return chunked_linear_cross_entropy(
            hidden,
            lm_head_weight,
            labels,
            bias=bias,
            ignore_index=ignore_index,
            shift_labels=shift_labels,
            chunk_size=eff_chunk,
            reduction="mean",
        )

    return _chunked_ce


def build_lastkv_zipsr_surgery_bundle(
    retrofitted_model: nn.Module,
    *,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    chunk_size: int = 512,
    use_dual_subspace: bool = False,
    allow_dense_dual_subspace_fallback: bool = False,
    extra_zero_wd_patterns: Sequence[str] = (),
    promote_lastkv_gates_to_fp32: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Assemble pure-training LastKV x `ZipSRAdamW` (`3.0625 B/p`) + `chunked_ce` with zero vLLM imports."""
    if not isinstance(retrofitted_model, nn.Module):
        raise TypeError(f"retrofitted_model must be an nn.Module, got {type(retrofitted_model).__name__}.")
    if isinstance(chunk_size, bool) or int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be a positive int, got {chunk_size!r}.")
    if use_dual_subspace and not allow_dense_dual_subspace_fallback:
        raise ValueError(
            "LASTKV_DUAL_SUBSPACE_DENSE_CLIFF: dual_subspace attention triggers O(S^2) dense attention "
            "fallback in upstream hf_retrofit; pass allow_dense_dual_subspace_fallback=True to opt in."
        )
    if promote_lastkv_gates_to_fp32:
        _promote_lastkv_params_fp32(retrofitted_model, _normalize_patterns(extra_zero_wd_patterns))
    extra = dict(kwargs)
    user_rules = extra.pop("lr_rules", None)
    merged_rules: list[Any] = list(build_lastkv_zipsr_param_overrides(extra_zero_wd_patterns=extra_zero_wd_patterns))
    if isinstance(user_rules, Sequence) and not isinstance(user_rules, (str, bytes)):
        merged_rules.extend(user_rules)
    extra.setdefault("create_step_controller", False)
    bundle = build_zipsr_adamw(
        retrofitted_model, lr=float(lr), weight_decay=float(weight_decay), lr_rules=merged_rules, **extra
    )
    audit = assert_lastkv_zero_weight_decay(
        retrofitted_model, bundle.optimizer, extra_zero_wd_patterns=extra_zero_wd_patterns
    )
    eff_chunk = int(chunk_size)
    return {
        "optimizer": bundle.optimizer,
        "bundle": bundle,
        "chunked_ce": _make_lastkv_chunked_ce(eff_chunk),
        "chunk_size": eff_chunk,
        "lastkv_audit": audit,
        "zero_vllm_dependency": True,
        "upstream_known_bugs": LASTKV_UPSTREAM_KNOWN_BUGS,
        "dual_subspace_dense_fallback_acknowledged": bool(
            use_dual_subspace and allow_dense_dual_subspace_fallback
        ),
    }


__all__ = [
    "LASTKV_LICENSE",
    "LASTKV_UPSTREAM_KNOWN_BUGS",
    "LASTKV_ZERO_WD_PATTERNS",
    "assert_lastkv_zero_weight_decay",
    "build_lastkv_zipsr_param_overrides",
    "build_lastkv_zipsr_surgery_bundle",
]
