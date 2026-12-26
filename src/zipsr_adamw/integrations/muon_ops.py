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
"""Drop-in Muon + `ZipSRAdamW` auxiliary optimizer wrapper.

Reuses `zipsr_adamw.grouping` dot-separated segment matching:
  - Hidden 2D weight matrices (excluding embeddings, `lm_head`, routers / `mlp.gate`,
    LoRA adapters `lora_a`/`lora_b`, SSM `a_log`/`dt_bias`, 1D norms/biases/scalars,
    and 3D+ tensors) route to the primary Muon update (user-supplied `muon_optimizer`
    OR built-in zero-dependency 5-step Newton-Schulz orthogonalization reference).
  - Dense SwiGLU `mlp.gate_proj` stays on the primary Muon path while `mlp.gate` / `router`
    route to `ZipSRAdamW`.
  - All auxiliary parameters route to `ZipSRAdamW` (default `emb_state_fp32=False`,
    `cautious_2d_only=True`). Supports pure-2D / LoRA-only models (`aux_optimizer=None`).
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.grouping_policy import (
    CONV_MODULES,
    is_1d_norm_module,
    is_adaln_module,
    is_moe_router_2d_param,
    is_moe_router_param_name,
    is_ssm_fp32_param_name,
)
from ..core.primitives import unwrap_local as _unwrap_local
from ..grouping import (
    _DIRECT_EMBED_PARAM_TOKENS,
    _EMBED_NAME_TOKENS,
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    _is_conv_param_name,
    _is_norm_param_name,
    _name_matches_exempt_cautious,
    _name_matches_patterns,
    promote_embeddings_and_norms_to_fp32,
    split_zipsr_param_groups,
)

_VALID_MUON_MOMENTUM_MODES: tuple[str, ...] = ("fp32", "int8_block128")
_VALID_MUON_WEIGHT_MODES: tuple[str, ...] = ("fp32", "bf16_sr")
_VALID_MUON_SCALE_DTYPES: tuple[str, ...] = ("fp32", "e8m0")
_VALID_MUON_ADJUST_LR_MODES: tuple[str, ...] = ("match_shape", "moonlight", "none")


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


def _all_gather_and_ortho(
    upd_local: torch.Tensor,
    p: torch.Tensor,
    ns_steps: int,
    *,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute global Newton-Schulz orthogonalization for plain or sharded `DTensor` params."""
    if hasattr(p, "device_mesh") and hasattr(p, "placements"):
        placements = p.placements
        if any(type(pl).__name__ == "Shard" for pl in placements):
            from torch.distributed.tensor import DTensor, Replicate

            mesh = p.device_mesh
            g_shape = torch.Size(tuple(int(d) for d in p.shape))
            g_stride = (max(1, int(g_shape[1])), 1)
            upd_dt = DTensor.from_local(
                upd_local.contiguous(),
                device_mesh=mesh,
                placements=placements,
                run_check=False,
                shape=g_shape,
                stride=g_stride,
            )
            full_upd = upd_dt.full_tensor()
            full_ortho = newton_schulz_5(full_upd, steps=ns_steps, compute_dtype=compute_dtype)
            rep = [Replicate() for _ in placements]
            ortho_dt = DTensor.from_local(
                full_ortho.contiguous(),
                device_mesh=mesh,
                placements=rep,
                run_check=False,
                shape=g_shape,
                stride=g_stride,
            ).redistribute(mesh, placements)
            return ortho_dt.to_local().contiguous()
    return newton_schulz_5(upd_local, steps=ns_steps, compute_dtype=compute_dtype)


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


def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Zero-dependency quintic Newton-Schulz orthogonalization (`G -> ~U V^T`).

    Runs polynomial GEMMs in `bfloat16` when `grad.dtype == torch.bfloat16` (or explicit
    `compute_dtype`) after FP32 Frobenius norm scaling for numerical stability.
    """
    if grad.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = grad.dtype
    work_dtype = (
        compute_dtype
        if compute_dtype is not None
        else (torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32)
    )
    x_f32 = grad.to(dtype=torch.float32)
    transposed = x_f32.shape[0] > x_f32.shape[1]
    if transposed:
        x_f32 = x_f32.t()
    x = (x_f32 / (x_f32.norm() + float(eps))).to(dtype=work_dtype)
    for _ in range(max(1, int(steps))):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.t()
    return x.to(dtype=orig_dtype).contiguous()


def _is_muon_excluded_name(name: str, pats: Sequence[str]) -> bool:
    if _name_matches_exempt_cautious(name, pats):
        return True
    return _name_matches_patterns(name, _MUON_EXCLUDED_EXTRA_PATTERNS)


def split_muon_and_zipsr_param_groups(
    model: nn.Module,
    *,
    muon_lr: float = 0.02,
    aux_lr: float = 3e-4,
    weight_decay: float = 0.1,
    aux_weight_decay: float | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Partition `model` into `(muon_groups, zipsr_aux_groups, emb_ids, norm_ids)`.

    Excludes embeddings, norms, `router`/`mlp.gate`, LoRA (`lora_a`/`lora_b`), and SSM
    `a_log`/`dt_bias` from Muon routing while keeping dense SwiGLU `mlp.gate_proj` in Muon.
    """
    eff_aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
    before_dtypes = {
        id(p): p.dtype for p in model.parameters() if p.requires_grad and p.is_floating_point()
    }
    emb_ids, norm_ids = promote_embeddings_and_norms_to_fp32(
        model,
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        promote_dtypes=promote_dtypes,
    )
    if promote_dtypes:
        promoted_any = any(
            (
                id(p) in before_dtypes
                and p.dtype == torch.float32
                and before_dtypes[id(p)] != torch.float32
            )
            for p in model.parameters()
            if p.requires_grad and p.is_floating_point()
        )
        has_non_fp32 = any(
            p.dtype != torch.float32
            for p in model.parameters()
            if p.requires_grad and p.is_floating_point()
        )
        if promoted_any and has_non_fp32:
            warnings.warn(
                "MuonWithZipSRAux promoted embedding/norm parameters to FP32 while leaving "
                "other trainable weights in non-FP32 (e.g. BF16). Run forward passes under "
                "torch.amp.autocast(..., dtype=torch.bfloat16) or pass promote_dtypes=False.",
                UserWarning,
                stacklevel=2,
            )

    pats = tuple(exempt_patterns)
    hard_ids = _collect_structural_muon_exclusions(model)
    alias_names: dict[int, list[str]] = defaultdict(list)
    param_by_id: dict[int, nn.Parameter] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        pid = id(p)
        alias_names[pid].append(name)
        param_by_id.setdefault(pid, p)

    muon_params: list[nn.Parameter] = []
    muon_names: list[str] = []
    muon_ids: set[int] = set()
    for pid, p in param_by_id.items():
        names_for_p = alias_names[pid]
        if (
            p.is_floating_point()
            and _unwrap_local(p).ndim == 2
            and pid not in emb_ids
            and pid not in norm_ids
            and pid not in hard_ids
            and not any(
                _is_hard_muon_excluded_name(nm, p) or _is_muon_excluded_name(nm, pats)
                for nm in names_for_p
            )
        ):
            muon_params.append(p)
            muon_names.append(names_for_p[0])
            muon_ids.add(pid)

    # R-P1-1: preserve promote_embeddings/promote_norms safety tags in aux groups without recasting.
    q_groups, f_groups, _, _ = split_zipsr_param_groups(
        model,
        lr=float(aux_lr),
        weight_decay=eff_aux_wd,
        betas=betas,
        eps=float(eps),
        promote_embeddings=promote_embeddings,
        promote_norms=promote_norms,
        promote_dtypes=False,
        exempt_cautious_patterns=pats,
    )
    aux_groups: list[dict[str, Any]] = []
    for grp in q_groups + f_groups:
        kept_p: list[nn.Parameter] = []
        kept_n: list[str] = []
        for p, name in zip(grp["params"], grp["param_names"], strict=True):
            if id(p) not in muon_ids:
                kept_p.append(p)
                kept_n.append(name)
        if kept_p:
            g_out = dict(grp)
            g_out["params"] = kept_p
            g_out["param_names"] = kept_n
            g_out["is_muon"] = False
            aux_groups.append(g_out)

    muon_groups: list[dict[str, Any]] = []
    if muon_params:
        muon_groups.append(
            {
                "params": muon_params,
                "param_names": muon_names,
                "lr": float(muon_lr),
                "weight_decay": float(weight_decay),
                "momentum": float(momentum),
                "nesterov": bool(nesterov),
                "ns_steps": int(ns_steps),
                "is_muon": True,
            }
        )
    return muon_groups, aux_groups, emb_ids, norm_ids
