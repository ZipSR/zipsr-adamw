# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Masterless Decoupled ZipSR-Dion (ColNorm) optimizer with `ZipSRAdamW` auxiliary group."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

from ..optim import ZipSRAdamW
from .dion_ops import (
    DION_EXACT_STATE_KEYS,
    validate_colnorm_eps,
    validate_gamma_perp,
)

_VALID_WEIGHT_MODES: tuple[str, ...] = ("bf16_sr",)
_VALID_RESIDUAL_MODES: tuple[str, ...] = ("int8_ue8m0_block128",)
_EXPECTED_STATE_DTYPES: dict[str, torch.dtype] = {
    "P_prev": torch.bfloat16,
    "R_prev": torch.bfloat16,
    "m_perp_e8m0": torch.uint8,
    "m_perp_q": torch.int8,
}


def _clone_entry(st: dict[str, Any]) -> dict[str, Any]:
    return {
        k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
        for k, v in st.items()
    }


def _remap_groups(
    groups: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    out_groups: list[dict[str, Any]] = []
    id_map: dict[int, int] = {}
    nxt = 0
    for grp in groups:
        g_ids: list[int] = []
        for p in grp["params"]:
            if id(p) not in id_map:
                id_map[id(p)] = nxt
                nxt += 1
            g_ids.append(id_map[id(p)])
        clean = {k: copy.deepcopy(v) for k, v in grp.items() if k != "params"}
        clean["params"] = g_ids
        out_groups.append(clean)
    return out_groups, id_map


def _copy_group_hparams(g_live: dict[str, Any], g_saved: dict[str, Any]) -> None:
    for k, v in g_saved.items():
        if k != "params":
            g_live[k] = copy.deepcopy(v)


def _build_group_id_to_param(
    live_groups: list[dict[str, Any]],
    saved_groups: list[dict[str, Any]],
    load_hparams: bool,
    label: str,
) -> dict[Any, nn.Parameter]:
    if len(saved_groups) != len(live_groups):
        raise ValueError(
            f"Loaded {label} state_dict has {len(saved_groups)} groups, expected {len(live_groups)}."
        )
    id_map: dict[Any, nn.Parameter] = {}
    for g_live, g_saved in zip(live_groups, saved_groups, strict=True):
        if len(g_live["params"]) != len(g_saved["params"]):
            raise ValueError(f"{label} param_group size mismatch during load_state_dict.")
        for p_live, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
            id_map[pid_saved] = p_live
        if load_hparams:
            _copy_group_hparams(g_live, g_saved)
    return id_map


def _cast_dion_groups_bf16(groups: list[dict[str, Any]]) -> None:
    for grp in groups:
        for p in grp["params"]:
            if p.is_floating_point() and p.dtype != torch.bfloat16:
                p.data = p.data.to(dtype=torch.bfloat16)


def _validate_dion_entry(p: torch.Tensor, st: dict[str, Any], label: str) -> None:
    keys = tuple(sorted(st.keys()))
    if keys != DION_EXACT_STATE_KEYS:
        raise ValueError(
            f"{label}: expected strictly 4 state keys {list(DION_EXACT_STATE_KEYS)}, got {list(keys)}."
        )
    for key, exp_dt in _EXPECTED_STATE_DTYPES.items():
        val = st[key]
        if not isinstance(val, torch.Tensor):
            raise ValueError(f"{label}: state[{key!r}] must be a Tensor.")
        if val.dtype != exp_dt:
            raise ValueError(f"{label}: state[{key!r}] dtype {val.dtype} != expected {exp_dt}.")
        if not val.is_contiguous():
            raise ValueError(f"{label}: state[{key!r}] must be contiguous.")
        if not bool(torch.isfinite(val.to(dtype=torch.float32)).all().item()):
            raise FloatingPointError(f"{label}: non-finite value in state[{key!r}].")
    if st["P_prev"].shape[0] != p.shape[0] or st["R_prev"].shape[0] != p.shape[1]:
        raise ValueError(f"{label}: factor shapes mismatch parameter {tuple(p.shape)}.")


class _DionLiveStateDict(defaultdict[torch.Tensor, Any]):
    """Persistent merged view over `dion_state` and `aux_optimizer.state`."""

    def __init__(self, owner: Any) -> None:
        super().__init__(dict)
        self._owner = owner

    def _sources(self) -> list[dict[torch.Tensor, dict[str, Any]]]:
        srcs: list[dict[torch.Tensor, dict[str, Any]]] = [self._owner.dion_state]
        if self._owner.aux_optimizer is not None:
            srcs.append(self._owner.aux_optimizer.state)
        return srcs

    def _merged(self) -> dict[torch.Tensor, dict[str, Any]]:
        out: dict[torch.Tensor, dict[str, Any]] = {}
        for src in self._sources():
            out.update(src)
        for k, v in dict.items(self):
            out[k] = v
        return out

    def __contains__(self, key: object) -> bool:
        return dict.__contains__(self, key) or any(key in src for src in self._sources())

    def __getitem__(self, key: Any) -> Any:
        for src in self._sources():
            if key in src:
                return src[key]
        return dict.__getitem__(self, key)

    def get(self, key: Any, default: Any = None) -> Any:
        for src in self._sources():
            if key in src:
                return src[key]
        return dict.get(self, key, default)

    def __setitem__(self, key: Any, value: Any) -> None:
        dion_pids = {id(p) for g in self._owner._dion_groups for p in g["params"]}
        if id(key) in dion_pids:
            self._owner.dion_state[key] = value
            return
        aux = self._owner.aux_optimizer
        if aux is not None and any(id(key) == id(p) for g in aux.param_groups for p in g["params"]):
            aux.state[key] = value
            return
        dict.__setitem__(self, key, value)

    def items(self) -> Any:
        return self._merged().items()

    def values(self) -> Any:
        return self._merged().values()

    def keys(self) -> Any:
        return self._merged().keys()

    def __iter__(self) -> Any:
        return iter(self._merged())

    def __len__(self) -> int:
        return len(self._merged())


def _validate_dion_ctor(
    gamma_perp: float,
    colnorm_eps: float,
    dion_weight_mode: str,
    ortho_residual_mode: str,
    momentum: float,
    dion_lr: float,
    aux_lr: float,
    weight_decay: float,
) -> tuple[float, float]:
    g_perp = validate_gamma_perp(gamma_perp)
    c_eps = validate_colnorm_eps(colnorm_eps)
    if dion_weight_mode not in _VALID_WEIGHT_MODES:
        raise ValueError(f"Unsupported dion_weight_mode={dion_weight_mode!r}.")
    if ortho_residual_mode not in _VALID_RESIDUAL_MODES:
        raise ValueError(f"Unsupported ortho_residual_mode={ortho_residual_mode!r}.")
    if not (0.0 <= float(momentum) < 1.0):
        raise ValueError(f"momentum must lie in [0, 1), got {momentum!r}.")
    if float(dion_lr) < 0.0 or float(aux_lr) < 0.0 or float(weight_decay) < 0.0:
        raise ValueError("Learning rates and weight_decay must be >= 0.0.")
    return g_perp, c_eps


def _index_aux_params(aux_optimizer: ZipSRAdamW) -> dict[int, nn.Parameter]:
    _, aux_id_map = _remap_groups(aux_optimizer.param_groups)
    return {
        aid: p
        for g in aux_optimizer.param_groups
        for p in g["params"]
        if (aid := aux_id_map.get(id(p))) is not None
    }


