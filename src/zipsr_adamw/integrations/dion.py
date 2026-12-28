# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Masterless Decoupled ZipSR-Dion (ColNorm) optimizer with `ZipSRAdamW` auxiliary group."""

from __future__ import annotations

import copy
import math
import warnings
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.optim import Optimizer

from ..core.grad_source import resolve_param_grad
from ..core.grouping_policy import normalize_emb_state_mode
from ..core.primitives import derive_hsdp_sr_seed, unwrap_local
from ..core.runtime_hooks import get_param_name
from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS
from ..optim import ZipSRAdamW
from ..quant import DEFAULT_PHILOX_ROUNDS
from .dion_ops import (
    DION_EXACT_STATE_KEYS,
    DION_SCHEMA_VERSION,
    assert_disjoint_optimizer_params,
    assert_non_sharded_dion_param,
    dion_step_single_tensor,
    init_dion_param_state,
    resolve_dion_rank,
    split_dion_and_zipsr_param_groups,
    validate_colnorm_eps,
    validate_gamma_perp,
)
from .muon_int8_triton import MUON_INT8_BLOCK_SIZE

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

    def __init__(self, owner: ZipSRDionWithAux) -> None:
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


class ZipSRDionWithAux(Optimizer):
    """Masterless Decoupled ZipSR-Dion (ColNorm) for 2D trunk + ZipSRAdamW for auxiliary params."""

    def __init__(
        self,
        model: nn.Module,
        *,
        dion_lr: float = 0.01,
        aux_lr: float = 3e-4,
        weight_decay: float = 0.01,
        aux_weight_decay: float | None = None,
        momentum: float = 0.95,
        rank_fraction: float | None = 0.125,
        rank: int | None = None,
        gamma_perp: float = 1.0,
        colnorm_eps: float = 1e-8,
        dion_weight_mode: Literal["bf16_sr"] = "bf16_sr",
        ortho_residual_mode: Literal["int8_ue8m0_block128"] = "int8_ue8m0_block128",
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        global_seed: int = 0,
        philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
        promote_embeddings: bool = True,
        promote_norms: bool = True,
        promote_dtypes: bool = True,
        exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        emb_state_mode: str = "4bit",
        use_triton: bool = True,
        aux_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.gamma_perp, self.colnorm_eps = _validate_dion_ctor(
            gamma_perp, colnorm_eps, dion_weight_mode, ortho_residual_mode,
            momentum, dion_lr, aux_lr, weight_decay,
        )
        extra = dict(aux_kwargs or {})
        canon_emb, is_emb_fp32 = normalize_emb_state_mode(
            emb_state_mode, emb_state_fp32=bool(extra.pop("emb_state_fp32", False))
        )
        dion_groups, aux_groups, emb_ids, norm_ids = split_dion_and_zipsr_param_groups(
            model, dion_lr=dion_lr, aux_lr=aux_lr, weight_decay=weight_decay,
            aux_weight_decay=aux_weight_decay, momentum=momentum, rank_fraction=rank_fraction,
            rank=rank, betas=betas, eps=eps, promote_embeddings=promote_embeddings,
            promote_norms=promote_norms, promote_dtypes=promote_dtypes,
            exempt_patterns=exempt_patterns, emb_state_mode=canon_emb,
        )
        if promote_dtypes:
            _cast_dion_groups_bf16(dion_groups)
        self.dion_weight_mode, self.ortho_residual_mode = str(dion_weight_mode), str(ortho_residual_mode)
        self.rank_fraction = None if rank_fraction is None else float(rank_fraction)
        self.rank = None if rank is None else int(rank)
        self.emb_param_ids, self.norm_param_ids = emb_ids, norm_ids
        self.emb_state_mode, self._emb_state_fp32 = canon_emb, is_emb_fp32
        self._aux_lr, self._eps = float(aux_lr), float(eps)
        self._aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
        self._betas = (float(betas[0]), float(betas[1]))
        self._global_seed, self._philox_rounds = int(global_seed), int(philox_rounds)
        self._use_triton, self._promote_dtypes = bool(use_triton), bool(promote_dtypes)
        self._exempt_patterns, self._extra_aux_kwargs = tuple(exempt_patterns), extra
        self._finish_init(dion_groups, aux_groups, dion_lr, weight_decay, momentum)

    def _finish_init(
        self,
        dion_groups: list[dict[str, Any]],
        aux_groups: list[dict[str, Any]],
        dion_lr: float,
        weight_decay: float,
        momentum: float,
    ) -> None:
        for grp in dion_groups:
            for p in grp["params"]:
                resolve_dion_rank(p.shape[0], p.shape[1], rank=self.rank, rank_fraction=self.rank_fraction)
        self.dion_state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        self._state_override: defaultdict[torch.Tensor, Any] | None = None
        self._live_state = _DionLiveStateDict(self)
        self._dion_groups = dion_groups
        self.aux_optimizer = (
            self._make_aux_optimizer(aux_groups, self._aux_lr, self._betas, self._eps, self._aux_wd)
            if aux_groups else None
        )
        for grp in self.aux_optimizer.param_groups if self.aux_optimizer is not None else ():
            grp["is_dion"] = False
        self.defaults = {
            "lr": float(dion_lr), "aux_lr": self._aux_lr, "weight_decay": float(weight_decay),
            "momentum": float(momentum), "rank_fraction": self.rank_fraction, "rank": self.rank,
        }
        self._sync_param_groups()
        self._init_hook_tables()

    def _init_hook_tables(self) -> None:
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._hook_for_profile = None
        self._patch_step_function()

    def _make_aux_optimizer(
        self,
        groups: list[dict[str, Any]],
        lr: float,
        betas: tuple[float, float],
        eps: float,
        wd: float,
    ) -> ZipSRAdamW:
        if self.emb_state_mode == "row_v_int8_m":
            from ..kernels import emb_rowv as _emb_rowv  # noqa: F401
        return ZipSRAdamW(
            groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=wd,
            emb_state_mode=self.emb_state_mode,
            emb_state_fp32=self._emb_state_fp32,
            use_triton=self._use_triton,
            **dict(self._extra_aux_kwargs),
        )

    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        return self._state_override if self._state_override is not None else self._live_state

    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self._state_override = value

    def _sync_param_groups(self) -> None:
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        self.param_groups = self._dion_groups + aux_pgs

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        pg = dict(param_group)
        raw_ps = pg.get("params", ())
        ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
        if not ps_list:
            raise ValueError("add_param_group received empty 'params'.")
        pg["params"] = ps_list
        assert_disjoint_optimizer_params(self.param_groups, [pg])
        is_dion = pg.get("is_dion")
        if is_dion is None:
            warnings.warn(
                "ZipSRDionWithAux.add_param_group received is_dion=None; defaulting to aux.",
                UserWarning,
                stacklevel=2,
            )
            is_dion = False
        if is_dion:
            self._add_dion_group(pg, ps_list)
        else:
            self._add_aux_group(pg)
        self._sync_param_groups()

    def _add_dion_group(self, pg: dict[str, Any], ps_list: list[torch.Tensor]) -> None:
        for p in ps_list:
            assert_non_sharded_dion_param(p)
            if not p.is_floating_point() or unwrap_local(p).ndim != 2:
                raise ValueError("add_param_group(is_dion=True) requires floating 2D tensors.")
            resolve_dion_rank(
                p.shape[0],
                p.shape[1],
                rank=pg.get("rank", self.rank),
                rank_fraction=pg.get("rank_fraction", self.rank_fraction),
            )
        if self._promote_dtypes:
            _cast_dion_groups_bf16([pg])
        pg["is_dion"] = True
        pg.setdefault("step", 0)
        for key in ("lr", "weight_decay", "momentum", "rank_fraction", "rank"):
            pg.setdefault(key, self.defaults[key])
        self._dion_groups.append(pg)

    def _add_aux_group(self, pg: dict[str, Any]) -> None:
        pg["is_dion"] = False
        pg.setdefault("lr", self._aux_lr)
        pg.setdefault("betas", self._betas)
        pg.setdefault("eps", self._eps)
        pg.setdefault("weight_decay", self._aux_wd)
        if self.aux_optimizer is None:
            self.aux_optimizer = self._make_aux_optimizer(
                [pg], float(pg["lr"]), tuple(pg["betas"]), float(pg["eps"]), float(pg["weight_decay"])
            )
        else:
            self.aux_optimizer.add_param_group(pg)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for grp in self._dion_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()
        if self.aux_optimizer is not None:
            self.aux_optimizer.zero_grad(set_to_none=set_to_none)

    def _step_dion_group(self, grp: dict[str, Any]) -> None:
        active = [
            (idx, p, grad)
            for idx, p in enumerate(grp["params"])
            if (grad := resolve_param_grad(p, use_main_grad=False)) is not None
        ]
        if not active:
            return
        step_num = int(grp.get("step", 0)) + 1
        grp["step"] = step_num
        names = grp.get("param_names")
        for idx, p, grad in active:
            p_name = str(names[idx]) if isinstance(names, list) and idx < len(names) else (get_param_name(p, grp) or f"dion_{idx}")
            assert_non_sharded_dion_param(p, p_name)
            p_loc = unwrap_local(p)
            r = resolve_dion_rank(
                p_loc.shape[0], p_loc.shape[1], rank=grp.get("rank"), rank_fraction=grp.get("rank_fraction")
            )
            st = self.dion_state.get(p)
            if st is None:
                st = init_dion_param_state(p_loc, r, block_size=MUON_INT8_BLOCK_SIZE)
                self.dion_state[p] = st
            dion_step_single_tensor(
                p_loc,
                unwrap_local(grad.detach()),
                st,
                lr=float(grp["lr"]),
                weight_decay=float(grp.get("weight_decay", 0.0)),
                momentum=float(grp.get("momentum", 0.95)),
                rank=r,
                step_num=step_num,
                seed=derive_hsdp_sr_seed(
                    self._global_seed, step_num, p_name, (), use_global_block_offset=True
                ),
                philox_rounds=self._philox_rounds,
                colnorm_eps=self.colnorm_eps,
                gamma_perp=self.gamma_perp,
                use_triton=self._use_triton,
            )

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            for grp in self._dion_groups:
                self._step_dion_group(grp)
        if self.aux_optimizer is not None:
            self.aux_optimizer.step()
        return loss

    def synchronize_for_checkpoint(self) -> None:
        """Validate strict 4-key finite Dion state before saving a checkpoint."""
        validate_gamma_perp(self.gamma_perp)
        for p, st in self.dion_state.items():
            _validate_dion_entry(unwrap_local(p), st, "synchronize_for_checkpoint")
        if self.aux_optimizer is not None and hasattr(self.aux_optimizer, "synchronize_for_checkpoint"):
            self.aux_optimizer.synchronize_for_checkpoint()

    def _build_dion_meta(self) -> dict[str, Any]:
        return {
            "dion_schema_version": DION_SCHEMA_VERSION,
            "dion_weight_mode": self.dion_weight_mode,
            "ortho_residual_mode": self.ortho_residual_mode,
            "rank_fraction": self.rank_fraction,
            "rank": self.rank,
            "gamma_perp": float(self.gamma_perp),
            "colnorm_eps": float(self.colnorm_eps),
            "block_size": MUON_INT8_BLOCK_SIZE,
            "global_seed": int(self._global_seed),
            "philox_rounds": int(self._philox_rounds),
            "dion_group_steps": [int(g.get("step", 0)) for g in self._dion_groups],
        }

    def _validate_dion_meta(self, meta: Any) -> None:
        if not isinstance(meta, dict):
            raise ValueError(f"dion_meta must be a dict, got {type(meta).__name__}.")
        if "gamma_perp" not in meta:
            raise ValueError("Checkpoint dion_meta missing 'gamma_perp'.")
        validate_gamma_perp(meta["gamma_perp"])
        expected = {
            "dion_schema_version": DION_SCHEMA_VERSION,
            "dion_weight_mode": self.dion_weight_mode,
            "ortho_residual_mode": self.ortho_residual_mode,
            "rank_fraction": self.rank_fraction,
            "rank": self.rank,
            "block_size": MUON_INT8_BLOCK_SIZE,
            "philox_rounds": self._philox_rounds,
        }
        for key, exp_v in expected.items():
            if key not in meta or meta[key] != exp_v:
                raise ValueError(
                    f"Checkpoint dion_meta mismatch on {key!r}: "
                    f"checkpoint={meta.get(key)!r} vs optimizer={exp_v!r}."
                )
        if not math.isclose(float(meta.get("colnorm_eps", -1.0)), self.colnorm_eps, rel_tol=0.0, abs_tol=0.0):
            raise ValueError(
                f"Checkpoint dion_meta mismatch on 'colnorm_eps': "
                f"checkpoint={meta.get('colnorm_eps')!r} vs optimizer={self.colnorm_eps!r}."
            )
        steps = meta.get("dion_group_steps")
        if not isinstance(steps, list) or len(steps) != len(self._dion_groups):
            raise ValueError("Checkpoint dion_meta 'dion_group_steps' length mismatch.")

    def _export_dion_part(
        self,
        param_to_uid: dict[int, int],
        unified_state: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        d_groups, d_id_map = _remap_groups(self._dion_groups)
        d_state: dict[int, dict[str, Any]] = {}
        for p, st in self.dion_state.items():
            cloned = _clone_entry(st)
            uid, sid = param_to_uid.get(id(p)), d_id_map.get(id(p))
            if uid is not None:
                unified_state[uid] = cloned
            if sid is not None:
                d_state[sid] = cloned
        return {"state": d_state, "param_groups": d_groups}

    def _export_aux_part(
        self,
        param_to_uid: dict[int, int],
        unified_state: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        if self.aux_optimizer is None:
            return {"state": {}, "param_groups": []}
        aux_sd = dict(self.aux_optimizer.state_dict())
        cloned_st = {pid: _clone_entry(a_st) for pid, a_st in aux_sd.get("state", {}).items()}
        aux_sd["state"] = cloned_st
        pid_to_param = _index_aux_params(self.aux_optimizer)
        for a_pid, a_st in cloned_st.items():
            p_obj = pid_to_param.get(int(a_pid)) if str(a_pid).isdigit() else None
            if p_obj is not None and id(p_obj) in param_to_uid:
                unified_state[param_to_uid[id(p_obj)]] = a_st
        return aux_sd

    def flush_lazy_experts(self) -> int:
        """Validate 2D Dion checkpoint state and delegate 3D MoE lazy flush to `aux_optimizer`."""
        self.synchronize_for_checkpoint()
        if self.aux_optimizer is not None and hasattr(self.aux_optimizer, "flush_lazy_experts"):
            return int(self.aux_optimizer.flush_lazy_experts())
        return 0

    def state_dict(self) -> dict[str, Any]:
        """Return unified state dict plus isolated top-level `'dion_meta'` namespace."""
        self.flush_lazy_experts()
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        unified_groups, param_to_uid = _remap_groups(self._dion_groups + aux_pgs)
        unified_state: dict[int, dict[str, Any]] = {}
        dion_sd = self._export_dion_part(param_to_uid, unified_state)
        aux_sd = self._export_aux_part(param_to_uid, unified_state)
        return {
            "state": unified_state,
            "param_groups": unified_groups,
            "dion": dion_sd,
            "aux": aux_sd,
            "dion_meta": self._build_dion_meta(),
        }

    def _reject_foreign_meta(self, state_dict: dict[str, Any]) -> None:
        if "zipsr_muon_meta" in state_dict:
            raise ValueError(
                "Cross-optimizer load rejected: checkpoint contains 'zipsr_muon_meta' "
                "(expected ZipSRDionWithAux 'dion_meta')."
            )
        if "zipsr_meta" in state_dict:
            raise ValueError(
                "Cross-optimizer load rejected: checkpoint contains raw 'zipsr_meta' "
                "(expected ZipSRDionWithAux 'dion_meta')."
            )
        if "dion_meta" not in state_dict:
            raise ValueError(
                "Missing required top-level 'dion_meta' in ZipSRDionWithAux state_dict."
            )

    def _place_loaded_dion_entry(
        self,
        p_live: nn.Parameter,
        st_saved: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        if not isinstance(st_saved, dict):
            raise ValueError(f"Saved Dion state entry must be a dict, got {type(st_saved).__name__}.")
        if tuple(sorted(st_saved.keys())) != DION_EXACT_STATE_KEYS:
            raise ValueError(
                f"Loaded Dion state keys mismatch: got {sorted(st_saved.keys())}, "
                f"expected {list(DION_EXACT_STATE_KEYS)}."
            )
        placed = {
            k: st_saved[k].detach().to(device=p_live.device, dtype=_EXPECTED_STATE_DTYPES[k]).contiguous().clone()
            for k in DION_EXACT_STATE_KEYS
        }
        _validate_dion_entry(unwrap_local(p_live), placed, "load_state_dict")
        return placed

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
    ) -> None:
        if not isinstance(state_dict, dict):
            raise ValueError(f"state_dict must be a dict, got {type(state_dict).__name__}.")
        if strict_meta:
            self._reject_foreign_meta(state_dict)
            self._validate_dion_meta(state_dict["dion_meta"])
        if "dion" not in state_dict or "aux" not in state_dict:
            raise ValueError("Invalid ZipSRDionWithAux state_dict: expected 'dion' and 'aux' keys.")
        id_map = _build_group_id_to_param(
            self._dion_groups, state_dict["dion"]["param_groups"], load_hparams, "Dion"
        )
        new_state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        for pid, st_saved in state_dict["dion"]["state"].items():
            p_live = id_map.get(int(pid))
            if p_live is not None:
                new_state[p_live] = self._place_loaded_dion_entry(p_live, st_saved)
        self.dion_state = new_state
        if "dion_meta" in state_dict and "dion_group_steps" in state_dict["dion_meta"]:
            for grp, saved_step in zip(self._dion_groups, state_dict["dion_meta"]["dion_group_steps"], strict=True):
                grp["step"] = int(saved_step)
        if "dion_meta" in state_dict and "global_seed" in state_dict["dion_meta"]:
            self._global_seed = int(state_dict["dion_meta"]["global_seed"])
        if self.aux_optimizer is not None:
            self.aux_optimizer.load_state_dict(
                state_dict["aux"], load_hparams=load_hparams, strict_meta=strict_meta
            )
        self._sync_param_groups()


DecoupledZipSRDion = ZipSRDionWithAux
