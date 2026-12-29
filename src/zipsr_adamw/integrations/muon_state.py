# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Muon live state-dict proxy, DTensor row wrapping, exclusions, and init validators."""
from __future__ import annotations
from collections import defaultdict
from typing import Any
import torch
import torch.nn as nn
from ..core.grouping_policy import (
    CONV_MODULES, is_1d_norm_module, is_adaln_module,
    is_moe_router_2d_param, is_moe_router_param_name, is_ssm_fp32_param_name,
)
from ..core.moe_lazy_decay import LazyDecaySchedule, LazySlotTracker, validate_muon_lazy_mode
from ..core.primitives import unwrap_local as _unwrap_local
from ..grouping import (
    _DIRECT_EMBED_PARAM_TOKENS, _EMBED_NAME_TOKENS,
    _is_conv_param_name, _is_norm_param_name, _name_matches_patterns,
)
from .muon_int8_triton import MUON_INT8_BLOCK_SIZE
from .muon_ortho import POLAR_EXPRESS_COEFFS, validate_ortho_dtype
_VALID_MUON_MOMENTUM_MODES: tuple[str, ...] = ("fp32", "int8_block128")
_VALID_MUON_WEIGHT_MODES: tuple[str, ...] = ("fp32", "bf16_sr")
_VALID_MUON_SCALE_DTYPES: tuple[str, ...] = ("fp32", "e8m0")
_VALID_MUON_ADJUST_LR_MODES: tuple[str, ...] = ("match_shape", "moonlight", "none", "rms_matched")
_ASM_ADJUST_LR_MODES: tuple[str, ...] = ("asm_const", "asm_decay")
_VALID_MUON_ORTHO_PRECONDS: tuple[str, ...] = ("none", "aurora_diag")
def _wrap_row_state_dtensor(
    local_t: torch.Tensor,
    p: torch.Tensor,
    *,
    is_scale: bool = False,
) -> torch.Tensor:
    if not (hasattr(p, "device_mesh") and hasattr(p, "placements")):
        return local_t
    from torch.distributed.tensor import DTensor
    placements = p.placements
    shard_dims = [int(pl.dim) for pl in placements if type(pl).__name__ == "Shard"]
    if is_scale and any(d != 0 for d in shard_dims):
        # Block-128 column scale tensors cannot always divide evenly across Shard(1) ranks;
        # keep m_scale rank-local while m_q/momentum_buffer remain wrapped DTensors.
        return local_t
    if is_scale:
        g_shape = torch.Size((int(p.shape[0]), int(local_t.shape[1])))
        g_stride: tuple[int, ...] = (int(local_t.shape[1]), 1)
    elif tuple(local_t.shape) == tuple(_unwrap_local(p).shape):
        g_shape = torch.Size(tuple(int(d) for d in p.shape))
        strides: list[int] = [1] * len(g_shape)
        for i in range(len(g_shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * max(1, g_shape[i + 1])
        g_stride = tuple(strides)
    else:
        g_shape = torch.Size(tuple(int(d) for d in local_t.shape))
        strides = [1] * len(g_shape)
        for i in range(len(g_shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * max(1, g_shape[i + 1])
        g_stride = tuple(strides)
    return DTensor.from_local(
        local_t.contiguous(),
        device_mesh=p.device_mesh,
        placements=placements,
        run_check=False,
        shape=g_shape,
        stride=g_stride,
    ).to(p.device)
class _MuonLiveStateDict(defaultdict[torch.Tensor, Any]):
    """Persistent `defaultdict` backing `MuonWithZipSRAux.state` so external writes survive."""
    def __init__(self, owner: Any) -> None:
        super().__init__(dict)
        self._owner = owner
    def _sources(self) -> list[dict[torch.Tensor, dict[str, Any]]]:
        srcs: list[dict[torch.Tensor, dict[str, Any]]] = []
        ext = self._owner.external_muon
        if ext is not None:
            ext_st = getattr(ext, "state", None)
            if isinstance(ext_st, dict):
                srcs.append(ext_st)
        else:
            srcs.append(self._owner.muon_state)
        aux = self._owner.aux_optimizer
        if aux is not None:
            srcs.append(aux.state)
        return srcs
    def _muon_target(self) -> dict[torch.Tensor, dict[str, Any]] | None:
        ext = self._owner.external_muon
        if ext is not None:
            ext_st = getattr(ext, "state", None)
            return ext_st if isinstance(ext_st, dict) else None
        return self._owner.muon_state
    def _merged_keys(self) -> dict[torch.Tensor, dict[str, Any]]:
        out: dict[torch.Tensor, dict[str, Any]] = {}
        for s in self._sources():
            out.update(s)
        for k, v in dict.items(self):
            out[k] = v
        return out
    def __contains__(self, key: object) -> bool:
        if dict.__contains__(self, key):
            return True
        return any(key in s for s in self._sources())
    def __getitem__(self, key: Any) -> Any:
        for s in self._sources():
            if key in s:
                return s[key]
        return dict.__getitem__(self, key)
    def get(self, key: Any, default: Any = None) -> Any:
        for s in self._sources():
            if key in s:
                return s[key]
        return dict.get(self, key, default)
    def __setitem__(self, key: Any, value: Any) -> None:
        muon_pids = {id(p) for g in self._owner._muon_groups for p in g["params"]}
        if id(key) in muon_pids:
            tgt = self._muon_target()
            if tgt is not None:
                tgt[key] = value
                return
        aux = self._owner.aux_optimizer
        if aux is not None:
            aux_pids = {id(p) for g in aux.param_groups for p in g["params"]}
            if id(key) in aux_pids:
                aux.state[key] = value
                return
        dict.__setitem__(self, key, value)
    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key in self:
            return self[key]
        self[key] = default
        return self[key]
    def items(self) -> Any:
        return self._merged_keys().items()
    def values(self) -> Any:
        return self._merged_keys().values()
    def keys(self) -> Any:
        return self._merged_keys().keys()
    def __iter__(self) -> Any:
        return iter(self._merged_keys())
    def __len__(self) -> int:
        return len(self._merged_keys())
_MUON_EXCLUDED_EXTRA_PATTERNS: tuple[str, ...] = (
    "lora_a",
    "lora_b",
    "lora",
    "a_log",
    "d_skip",
    "dt_bias",
    "router",
    "shared_expert_gate",
    "lm_head",
    "embed_out",
    "emb",
    "embed",
    "embedding",
    "embeddings",
    "tok_emb",
    "pos_emb",
)
_HARD_EMBED_TOKENS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (*_EMBED_NAME_TOKENS, *_DIRECT_EMBED_PARAM_TOKENS, *_MUON_EXCLUDED_EXTRA_PATTERNS)
    )
)
_TOP_OUTPUT_PARENTS: frozenset[str] = frozenset(
    {"model", "transformer", "backbone", "language_model"}
)
def _is_final_output_head(name: str) -> bool:
    segs = [s for s in str(name).lower().split(".") if s]
    if segs in (["output"], ["output", "weight"], ["output", "bias"]):
        return True
    return (
        len(segs) == 3
        and segs[0] in _TOP_OUTPUT_PARENTS
        and segs[1] == "output"
        and segs[2] in ("weight", "bias")
    )
def _is_hard_muon_excluded_name(name: str, param: torch.Tensor | None = None) -> bool:
    """Un-clearable name exclusions (independent of exempt_patterns=())."""
    low = str(name).lower()
    if low == "bias" or low.endswith(".bias"):
        return True
    if _is_final_output_head(low) or _is_norm_param_name(low):
        return True
    if param is not None and _is_conv_param_name(low, _unwrap_local(param)):
        return True
    if is_ssm_fp32_param_name(low) or is_moe_router_param_name(low):
        return True
    if param is not None and is_moe_router_2d_param(low, _unwrap_local(param)):
        return True
    return _name_matches_patterns(low, _HARD_EMBED_TOKENS)
def _collect_structural_muon_exclusions(model: nn.Module) -> set[int]:
    """Collect IDs of params owned by Embedding, Norm, AdaLN, or Conv modules (un-clearable)."""
    excluded: set[int] = set()
    for module in model.modules():
        if isinstance(module, (nn.Embedding, *CONV_MODULES)) or is_1d_norm_module(module):
            for p in module.parameters(recurse=False):
                excluded.add(id(p))
        elif is_adaln_module(module):
            for p in module.parameters(recurse=True):
                excluded.add(id(p))
    return excluded
def _validate_muon_init_modes(
    ortho_method: str, polar_express_variant: str, normuon_dtype: str, normuon_beta2: float,
    normuon_eps: float, ortho_work_dtype: str, muon_momentum_mode: str, muon_weight_mode: str,
    muon_scale_dtype: str, adjust_lr: bool, muon_adjust_lr_mode: str | None, ortho_precond: str = "none",
) -> tuple[torch.dtype, str]:
    if ortho_method not in ("ns5", "polar_express"):
        raise ValueError(f"Unsupported ortho_method={ortho_method!r}")
    if ortho_precond not in _VALID_MUON_ORTHO_PRECONDS:
        raise ValueError(f"Unsupported ortho_precond={ortho_precond!r}; expected one of {_VALID_MUON_ORTHO_PRECONDS}")
    if polar_express_variant not in POLAR_EXPRESS_COEFFS:
        raise ValueError(f"Unsupported polar_express_variant={polar_express_variant!r}")
    if normuon_dtype not in ("float32", "bfloat16"):
        raise ValueError(f"Unsupported normuon_dtype={normuon_dtype!r}")
    if not (0.0 <= float(normuon_beta2) < 1.0) or float(normuon_eps) <= 0.0:
        raise ValueError("normuon_beta2 must be in [0, 1) and normuon_eps > 0.")
    if muon_momentum_mode not in _VALID_MUON_MOMENTUM_MODES:
        raise ValueError(f"Unsupported muon_momentum_mode={muon_momentum_mode!r}; expected one of {_VALID_MUON_MOMENTUM_MODES} (4-bit Muon momentum is forbidden by NEG-MM-01).")
    if muon_weight_mode not in _VALID_MUON_WEIGHT_MODES:
        raise ValueError(f"Unsupported muon_weight_mode={muon_weight_mode!r}; expected one of {_VALID_MUON_WEIGHT_MODES}")
    if muon_scale_dtype not in _VALID_MUON_SCALE_DTYPES:
        raise ValueError(f"Unsupported muon_scale_dtype={muon_scale_dtype!r}; expected one of {_VALID_MUON_SCALE_DTYPES}")
    eff_adj = ("match_shape" if adjust_lr else "none") if muon_adjust_lr_mode is None else str(muon_adjust_lr_mode)
    if eff_adj in _ASM_ADJUST_LR_MODES:
        raise ValueError("Use opt.configure_asm(...) to enable ASM modes with explicit asm_theta_peak and asm_lr_peak.")
    if eff_adj not in _VALID_MUON_ADJUST_LR_MODES:
        raise ValueError(f"Unsupported muon_adjust_lr_mode={eff_adj!r}; expected one of {_VALID_MUON_ADJUST_LR_MODES}")
    return validate_ortho_dtype(ortho_work_dtype), eff_adj


def _init_muon_moe3d_lazy_entry(p_loc: torch.Tensor, scale_dtype: str, beta: float, mode: str) -> dict[str, Any]:
    e_cnt, rows, cols = int(p_loc.shape[0]), int(p_loc.shape[1]), int(p_loc.shape[2])
    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    s_dt, s_fill = (torch.uint8, 127) if scale_dtype == "e8m0" else (torch.float32, 1.0)
    return {
        "schedule": LazyDecaySchedule(),
        "tracker": LazySlotTracker(e_cnt, device=p_loc.device),
        "m_q": torch.zeros((e_cnt, rows, cols), dtype=torch.int8, device=p_loc.device),
        "m_scale": torch.full((e_cnt, rows, n_blk), s_fill, dtype=s_dt, device=p_loc.device),
        "w_sq_sum": torch.zeros((e_cnt,), dtype=torch.float32, device=p_loc.device),
        "w_sq_valid": [False] * e_cnt,
        "beta": float(beta), "mode": validate_muon_lazy_mode(mode),
    }
