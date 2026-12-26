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
"""Drop-in Muon + `ZipSRAdamW` auxiliary optimizer wrapper."""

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

from ..core.primitives import (
    DELTA_MODE_SIGNED_ULP_MOD16,
    derive_hsdp_sr_seed,
    extract_dtensor_shard_coord,
)
from ..core.primitives import unwrap_local as _unwrap_local
from ..core.runtime_hooks import get_param_name
from ..grouping import (
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
)
from ..kernels.epilogue_delta_ema import DELTA_MODE_MONO_TRIT_1ULP, DeltaBuffers
from ..kernels.muon_int8 import (
    MUON_INT8_BLOCK_SIZE,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8_prepare,
    register_muon_cpu_refs,
)
from ..optim import ZipSRAdamW
from ..quant import DEFAULT_PHILOX_ROUNDS
from .muon_ckpt import convert_loaded_muon_entry
from .muon_ops import (
    _VALID_MUON_ADJUST_LR_MODES as _VALID_MUON_ADJUST_LR_MODES,
)
from .muon_ops import (
    _VALID_MUON_MOMENTUM_MODES as _VALID_MUON_MOMENTUM_MODES,
)
from .muon_ops import (
    _VALID_MUON_SCALE_DTYPES as _VALID_MUON_SCALE_DTYPES,
)
from .muon_ops import (
    _VALID_MUON_WEIGHT_MODES as _VALID_MUON_WEIGHT_MODES,
)
from .muon_ops import (
    _all_gather_and_ortho as _all_gather_and_ortho,
)
from .muon_ops import (
    _is_hard_muon_excluded_name,
)
from .muon_ops import (
    _is_muon_excluded_name as _is_muon_excluded_name,
)
from .muon_ops import (
    _MuonLiveStateDict as _MuonLiveStateDict,
)
from .muon_ops import (
    _wrap_row_state_dtensor as _wrap_row_state_dtensor,
)
from .muon_ops import (
    newton_schulz_5 as newton_schulz_5,
)
from .muon_ops import (
    split_muon_and_zipsr_param_groups as split_muon_and_zipsr_param_groups,
)
from .muon_ortho import (
    DEFAULT_MAX_BUCKET_BATCH,
    DEFAULT_MAX_BUCKET_BYTES,
    POLAR_EXPRESS_COEFFS,
    apply_normuon_post_ortho_local,
    ortho_batch_polar_express,
    validate_ortho_dtype,
    wrap_normuon_v_dtensor,
)
from .muon_ref import _muon_bf16_sr_writeback_ref, _muon_int8_prepare_ref

# Register Layer-5 CPU reference callbacks on import (zero kernels -> integrations AST edges).
register_muon_cpu_refs(_muon_int8_prepare_ref, _muon_bf16_sr_writeback_ref)


class MuonWithZipSRAux(Optimizer):
    """Unified optimizer routing hidden 2D matrices to Muon and auxiliary params to `ZipSRAdamW`.

    Supports either an external `muon_optimizer` or the built-in zero-dependency 5-step
    Newton-Schulz orthogonalized momentum update. Allows `aux_optimizer=None` on pure-2D /
    LoRA-only configurations, exposes standard PyTorch `{"state", "param_groups"}` in
    `state_dict()` (plus `"muon"`/`"aux"` backward-compat keys), and routes `add_param_group()`
    cleanly to Muon or `aux_optimizer`.
    """

    def __init__(
        self,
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
        adjust_lr: bool = True,
        muon_momentum_mode: Literal["fp32", "int8_block128"] = "fp32",
        muon_weight_mode: Literal["fp32", "bf16_sr"] = "fp32",
        muon_scale_dtype: Literal["fp32", "e8m0"] = "fp32",
        muon_adjust_lr_mode: Literal["match_shape", "moonlight", "none"] | None = None,
        global_seed: int = 0,
        philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
        promote_embeddings: bool = True,
        promote_norms: bool = True,
        promote_dtypes: bool = True,
        exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
        emb_state_fp32: bool = False,
        cautious_2d_only: bool = True,
        mode: str = "bf16_sr_noeco",
        use_triton: bool = True,
        use_cautious: bool = True,
        muon_optimizer: Any | None = None,
        muon_optimizer_factory: Callable[[list[dict[str, Any]]], Any] | None = None,
        aux_kwargs: dict[str, Any] | None = None,
        ortho_method: Literal["ns5", "polar_express"] = "ns5",
        polar_express_variant: Literal[
            "nanochat_prebaked_1p02",
            "paper_v5_1p01_unbuffered_last",
            "smooth_knee_8bit_1p02",
            "smooth_knee_6bit_1p02",
        ] = "nanochat_prebaked_1p02",
        use_normuon: bool = False,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-10,
        normuon_dtype: Literal["float32", "bfloat16"] = "float32",
        cwd_2d_only: bool = False,
        ortho_work_dtype: Literal["bfloat16", "float32"] = "bfloat16",
        max_ortho_bucket_bytes: int = DEFAULT_MAX_BUCKET_BYTES,
        max_ortho_batch: int = DEFAULT_MAX_BUCKET_BATCH,
    ) -> None:
        if ortho_method not in ("ns5", "polar_express"):
            raise ValueError(f"Unsupported ortho_method={ortho_method!r}")
        if polar_express_variant not in POLAR_EXPRESS_COEFFS:
            raise ValueError(f"Unsupported polar_express_variant={polar_express_variant!r}")
        if normuon_dtype not in ("float32", "bfloat16"):
            raise ValueError(f"Unsupported normuon_dtype={normuon_dtype!r}")
        if not (0.0 <= float(normuon_beta2) < 1.0) or float(normuon_eps) <= 0.0:
            raise ValueError("normuon_beta2 must be in [0, 1) and normuon_eps > 0.")
        eff_ortho_dt = validate_ortho_dtype(ortho_work_dtype)
        if muon_momentum_mode not in _VALID_MUON_MOMENTUM_MODES:
            raise ValueError(
                f"Unsupported muon_momentum_mode={muon_momentum_mode!r}; expected one of "
                f"{_VALID_MUON_MOMENTUM_MODES} (4-bit Muon momentum is forbidden by NEG-MM-01)."
            )
        if muon_weight_mode not in _VALID_MUON_WEIGHT_MODES:
            raise ValueError(
                f"Unsupported muon_weight_mode={muon_weight_mode!r}; expected one of {_VALID_MUON_WEIGHT_MODES}"
            )
        if muon_scale_dtype not in _VALID_MUON_SCALE_DTYPES:
            raise ValueError(
                f"Unsupported muon_scale_dtype={muon_scale_dtype!r}; expected one of {_VALID_MUON_SCALE_DTYPES}"
            )
        eff_adjust_mode = (
            ("match_shape" if adjust_lr else "none")
            if muon_adjust_lr_mode is None
            else str(muon_adjust_lr_mode)
        )
        if eff_adjust_mode not in _VALID_MUON_ADJUST_LR_MODES:
            raise ValueError(
                f"Unsupported muon_adjust_lr_mode={eff_adjust_mode!r}; expected one of {_VALID_MUON_ADJUST_LR_MODES}"
            )

        muon_groups, aux_groups, emb_ids, norm_ids = split_muon_and_zipsr_param_groups(
            model,
            muon_lr=muon_lr,
            aux_lr=aux_lr,
            weight_decay=weight_decay,
            aux_weight_decay=aux_weight_decay,
            betas=betas,
            eps=eps,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            promote_embeddings=promote_embeddings,
            promote_norms=promote_norms,
            promote_dtypes=promote_dtypes,
            exempt_patterns=exempt_patterns,
        )
        if muon_weight_mode == "bf16_sr" and promote_dtypes:
            for mg in muon_groups:
                for p in mg["params"]:
                    if p.is_floating_point() and p.dtype != torch.bfloat16:
                        p.data = p.data.to(dtype=torch.bfloat16)

        self.emb_param_ids = emb_ids
        self.norm_param_ids = norm_ids
        self.adjust_lr = eff_adjust_mode != "none"
        self.muon_momentum_mode = str(muon_momentum_mode)
        self.muon_weight_mode = str(muon_weight_mode)
        self.muon_scale_dtype = str(muon_scale_dtype)
        self.muon_adjust_lr_mode = eff_adjust_mode
        self.ortho_method = str(ortho_method)
        self.polar_express_variant = str(polar_express_variant)
        self.use_normuon = bool(use_normuon)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_eps = float(normuon_eps)
        self.normuon_dtype = torch.float32 if normuon_dtype == "float32" else torch.bfloat16
        self.normuon_dtype_name = str(normuon_dtype)
        self.cwd_2d_only = bool(cwd_2d_only)
        self.ortho_work_dtype = eff_ortho_dt
        self.max_ortho_bucket_bytes = int(max_ortho_bucket_bytes)
        self.max_ortho_batch = int(max_ortho_batch)
        self._delta_attachments: dict[int, tuple[DeltaBuffers, int]] = {}
        self._global_seed = int(global_seed)
        self._philox_rounds = int(philox_rounds)
        self._aux_lr = float(aux_lr)
        self._aux_wd = float(weight_decay if aux_weight_decay is None else aux_weight_decay)
        self._betas = (float(betas[0]), float(betas[1]))
        self._eps = float(eps)
        self._mode = mode
        self._use_cautious = bool(use_cautious)
        self._cautious_2d_only = bool(cautious_2d_only)
        self._emb_state_fp32 = bool(emb_state_fp32)
        self._use_triton = bool(use_triton)
        self._promote_dtypes = bool(promote_dtypes)
        self._exempt_patterns = tuple(exempt_patterns)
        self._extra_aux_kwargs = dict(aux_kwargs or {})

        self.muon_state: dict[torch.Tensor, dict[str, Any]] = {}
        self.external_muon: Any | None = None
        self._state_override: defaultdict[torch.Tensor, Any] | None = None
        self._live_state: _MuonLiveStateDict = _MuonLiveStateDict(self)

        if muon_optimizer is not None:
            self.external_muon = muon_optimizer
            self._muon_groups: list[dict[str, Any]] = list(
                getattr(muon_optimizer, "param_groups", [])
            )
            for g in self._muon_groups:
                g.setdefault("is_muon", True)
        elif muon_optimizer_factory is not None:
            self.external_muon = muon_optimizer_factory(muon_groups)
            self._muon_groups = list(getattr(self.external_muon, "param_groups", []))
            for g in self._muon_groups:
                g.setdefault("is_muon", True)
        else:
            self._muon_groups = muon_groups

        if aux_groups:
            self.aux_optimizer: ZipSRAdamW | None = ZipSRAdamW(
                aux_groups,
                lr=self._aux_lr,
                betas=self._betas,
                eps=self._eps,
                weight_decay=self._aux_wd,
                mode=self._mode,
                use_cautious=self._use_cautious,
                cautious_2d_only=self._cautious_2d_only,
                emb_state_fp32=self._emb_state_fp32,
                use_triton=self._use_triton,
                **dict(self._extra_aux_kwargs),
            )
            for g in self.aux_optimizer.param_groups:
                g["is_muon"] = False
        else:
            self.aux_optimizer = None

        self.defaults: dict[str, Any] = {
            "lr": float(muon_lr),
            "aux_lr": self._aux_lr,
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
        }
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        self.param_groups = self._muon_groups + aux_pgs
        self._optimizer_step_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_step_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks: OrderedDict[int, Any] = OrderedDict()
        self._optimizer_load_state_dict_post_hooks: OrderedDict[int, Any] = OrderedDict()
        self._hook_for_profile = None
        self._patch_step_function()

    @property
    def state(self) -> defaultdict[torch.Tensor, Any]:
        if self._state_override is not None:
            return self._state_override
        return self._live_state

    @state.setter
    def state(self, value: defaultdict[torch.Tensor, Any]) -> None:
        self._state_override = value

    def _sync_param_groups(self) -> None:
        if self.external_muon is not None:
            self._muon_groups = list(getattr(self.external_muon, "param_groups", self._muon_groups))
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        self.param_groups = self._muon_groups + aux_pgs

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        pg = dict(param_group)
        raw_ps = pg.get("params", ())
        ps_list = [raw_ps] if isinstance(raw_ps, torch.Tensor) else list(raw_ps)
        if not ps_list:
            raise ValueError("add_param_group received empty 'params'.")
        pg["params"] = ps_list
        had_param_names = pg.get("param_names") is not None
        has_named = any("param_names" in g for g in self.param_groups)
        if not had_param_names and has_named:
            pg["param_names"] = [get_param_name(p, pg) for p in ps_list]

        explicit_muon = pg.get("is_muon")
        if explicit_muon is None:
            if not had_param_names:
                warnings.warn(
                    "MuonWithZipSRAux.add_param_group received is_muon=None without param_names; "
                    "explicitly pass is_muon or param_names to guarantee safe routing.",
                    UserWarning,
                    stacklevel=2,
                )
            names = pg.get("param_names") or [get_param_name(p, pg) for p in ps_list]
            route_muon = all(
                p.is_floating_point()
                and _unwrap_local(p).ndim == 2
                and not _is_hard_muon_excluded_name(str(n), p)
                and not _is_muon_excluded_name(str(n), self._exempt_patterns)
                for p, n in zip(ps_list, names, strict=True)
            )
        else:
            route_muon = bool(explicit_muon)
            if route_muon:
                for p in ps_list:
                    if not (p.is_floating_point() and _unwrap_local(p).ndim == 2):
                        raise ValueError(f"add_param_group(is_muon=True) requires floating 2D tensors, got {p.dtype} {tuple(_unwrap_local(p).shape)}")  # fmt: skip

        if route_muon:
            if self.muon_weight_mode == "bf16_sr" and self._promote_dtypes:
                for p in ps_list:
                    if p.is_floating_point() and p.dtype != torch.bfloat16:
                        p.data = p.data.to(dtype=torch.bfloat16)
            pg["is_muon"] = True
            pg.setdefault("lr", float(self.defaults["lr"]))
            pg.setdefault("weight_decay", float(self.defaults["weight_decay"]))
            pg.setdefault("momentum", float(self.defaults["momentum"]))
            pg.setdefault("nesterov", bool(self.defaults["nesterov"]))
            pg.setdefault("ns_steps", int(self.defaults["ns_steps"]))
            if self.external_muon is not None:
                self.external_muon.add_param_group(pg)
            else:
                self._muon_groups.append(pg)
        else:
            pg["is_muon"] = False
            pg.setdefault("lr", self._aux_lr)
            pg.setdefault("betas", self._betas)
            pg.setdefault("eps", self._eps)
            pg.setdefault("weight_decay", self._aux_wd)
            if self.aux_optimizer is None:
                self.aux_optimizer = ZipSRAdamW(
                    [pg],
                    lr=float(pg["lr"]),
                    betas=tuple(pg["betas"]),
                    eps=float(pg["eps"]),
                    weight_decay=float(pg["weight_decay"]),
                    mode=self._mode,
                    use_cautious=self._use_cautious,
                    cautious_2d_only=self._cautious_2d_only,
                    emb_state_fp32=self._emb_state_fp32,
                    use_triton=self._use_triton,
                    **dict(self._extra_aux_kwargs),
                )
            else:
                self.aux_optimizer.add_param_group(pg)
        self._sync_param_groups()

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.external_muon is not None:
            self.external_muon.zero_grad(set_to_none=set_to_none)
        else:
            for g in self._muon_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        if set_to_none:
                            p.grad = None
                        else:
                            p.grad.zero_()
        if self.aux_optimizer is not None:
            self.aux_optimizer.zero_grad(set_to_none=set_to_none)

    def _compute_eff_lr(self, lr: float, rows: int, cols: int) -> float:
        if self.muon_adjust_lr_mode == "match_shape":
            return lr * math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
        if self.muon_adjust_lr_mode == "moonlight":
            return lr * 0.2 * math.sqrt(float(max(rows, cols)))
        return lr

    def attach_delta_buffers(
        self,
        param_to_bufs: dict[torch.Tensor, DeltaBuffers],
        *,
        delta_mode: int = DELTA_MODE_SIGNED_ULP_MOD16,
    ) -> None:
        """Attach `EPILOGUE=4` delta buffers (defaults to ZDR2 mode 3, safe for non-128 shapes)."""
        dm = int(delta_mode)
        for p, bufs in param_to_bufs.items():
            loc = _unwrap_local(p)
            if dm == DELTA_MODE_MONO_TRIT_1ULP and (int(loc.numel()) % MUON_INT8_BLOCK_SIZE) != 0:
                raise ValueError(
                    f"ZDR1 (mode 2) requires numel % 128 == 0, got shape {tuple(loc.shape)}; "
                    f"use default ZDR2 (mode {DELTA_MODE_SIGNED_ULP_MOD16})."
                )
            self._delta_attachments[id(p)] = (bufs, dm)

    def _build_muon_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "muon_momentum_mode": self.muon_momentum_mode,
            "muon_weight_mode": self.muon_weight_mode,
            "muon_scale_dtype": self.muon_scale_dtype,
            "muon_block_size": MUON_INT8_BLOCK_SIZE,
        }
        if self.ortho_method != "ns5" or self.use_normuon or self.cwd_2d_only:
            meta["ortho_method"] = self.ortho_method
            meta["polar_express_variant"] = self.polar_express_variant
            meta["use_normuon"] = self.use_normuon
            meta["cwd_2d_only"] = self.cwd_2d_only
        return meta

    def _validate_muon_meta(self, meta: Any) -> None:
        if not isinstance(meta, dict):
            raise ValueError(f"zipsr_muon_meta must be a dict, got {type(meta).__name__}")
        # Backwards-compat for historical v0.2.8.8 checkpoints lacking v0.2.9 fields.
        filled = dict(meta)
        filled.setdefault("ortho_method", "ns5")
        filled.setdefault("polar_express_variant", "nanochat_prebaked_1p02")
        filled.setdefault("use_normuon", False)
        filled.setdefault("cwd_2d_only", False)
        expected = {
            "muon_momentum_mode": self.muon_momentum_mode,
            "muon_weight_mode": self.muon_weight_mode,
            "muon_scale_dtype": self.muon_scale_dtype,
            "muon_block_size": MUON_INT8_BLOCK_SIZE,
            "ortho_method": self.ortho_method,
            "polar_express_variant": self.polar_express_variant,
            "use_normuon": self.use_normuon,
            "cwd_2d_only": self.cwd_2d_only,
        }
        for k, exp_v in expected.items():
            if k not in filled or filled[k] != exp_v:
                raise ValueError(
                    f"Checkpoint zipsr_muon_meta mismatch on {k!r}: "
                    f"checkpoint={filled.get(k)!r} vs optimizer={exp_v!r}"
                )

    def _ortho_and_normuon(self, entries: list[Any]) -> list[Any]:
        """Run 3D batched Polar Express (global-shape buckets) or NS-5, then post-ortho NorMuon."""
        if not entries:
            return []
        pe_map = ortho_batch_polar_express([(e[2], e[4]) for e in entries], variant=self.polar_express_variant, steps=int(entries[0][0].get("ns_steps", 5)), work_dtype=self.ortho_work_dtype, use_normuon=self.use_normuon, max_bucket_bytes=self.max_ortho_bucket_bytes, max_batch=self.max_ortho_batch) if self.ortho_method == "polar_express" else None  # fmt: skip
        return [self._finish_ortho_entry(e, pe_map) for e in entries]

    def _finish_ortho_entry(self, entry: Any, pe_map: dict[int, Any] | None) -> Any:
        p = entry[2]
        o_t, vm = pe_map[id(p)] if pe_map is not None else (_all_gather_and_ortho(entry[4], p, int(entry[0].get("ns_steps", 5))), None)  # fmt: skip
        if self.use_normuon:
            o_t, v_new = apply_normuon_post_ortho_local(o_t, self.muon_state[p].get("normuon_v"), beta2=self.normuon_beta2, eps=self.normuon_eps, v_dtype=self.normuon_dtype, v_mean_override=vm)  # fmt: skip
            self.muon_state[p]["normuon_v"] = wrap_normuon_v_dtensor(v_new, p)
        return (*entry[:4], o_t, *entry[5:])

    def _writeback_entry(
        self,
        g: dict[str, Any],
        idx: int,
        p: torch.Tensor,
        p_loc: torch.Tensor,
        ortho: torch.Tensor,
        step_num: int,
        lr: float,
        wd: float,
        eff_lr: float,
    ) -> None:
        if self.muon_weight_mode == "bf16_sr":
            names = g.get("param_names")
            p_name = (
                str(names[idx])
                if isinstance(names, list) and idx < len(names)
                else (get_param_name(p, g) or f"muon_{idx}")
            )
            coords = extract_dtensor_shard_coord(p)
            base_seed = derive_hsdp_sr_seed(self._global_seed, step_num, p_name, coords)
            att = self._delta_attachments.get(id(p))
            launch_muon_bf16_sr_writeback(
                p_loc,
                ortho,
                lr=lr,
                eff_lr=eff_lr,
                weight_decay=wd,
                base_seed=base_seed,
                step_counter=step_num,
                philox_rounds=self._philox_rounds,
                use_triton=self._use_triton,
                epilogue=4 if att is not None else 0,
                delta_mode=att[1] if att is not None else 0,
                delta_buffers=att[0] if att is not None else None,
                use_cwd=self.cwd_2d_only,
            )
        else:
            if wd != 0.0:
                if self.cwd_2d_only:
                    eff_d = torch.where(
                        (p_loc.to(torch.float32) * ortho.to(torch.float32)) > 0.0,
                        1.0 - lr * wd,
                        1.0,
                    )
                    p_loc.copy_((p_loc.to(torch.float32) * eff_d).to(dtype=p_loc.dtype))
                else:
                    p_loc.mul_(1.0 - lr * wd)
            if eff_lr != 0.0:
                p_loc.add_(ortho.to(dtype=p_loc.dtype), alpha=-eff_lr)

    def _step_builtin_muon(self) -> None:
        prepared: list[
            tuple[
                dict[str, Any],
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                int,
                float,
                float,
                float,
            ]
        ] = []
        for g in self._muon_groups:
            lr = float(g["lr"])
            wd = float(g.get("weight_decay", 0.0))
            mom = float(g.get("momentum", 0.95))
            nesterov = bool(g.get("nesterov", True))
            for idx, p in enumerate(g["params"]):
                if p.grad is None or (lr == 0.0 and wd == 0.0):
                    continue
                p_loc, g_loc = _unwrap_local(p), _unwrap_local(p.grad.detach())
                g_rows, g_cols = int(p.shape[0]), int(p.shape[1])
                eff_lr = self._compute_eff_lr(lr, g_rows, g_cols)
                st = self.muon_state.get(p)
                if self.muon_momentum_mode == "int8_block128":
                    rows, cols = g_loc.shape
                    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
                    if st is None:
                        s_dtype = torch.uint8 if self.muon_scale_dtype == "e8m0" else torch.float32
                        s_fill = 127 if self.muon_scale_dtype == "e8m0" else 1.0
                        mq_loc = torch.zeros((rows, cols), dtype=torch.int8, device=g_loc.device)
                        ms_loc = torch.full(
                            (rows, n_blk), s_fill, dtype=s_dtype, device=g_loc.device
                        )
                        st = {
                            "step": 0,
                            "m_q": _wrap_row_state_dtensor(mq_loc, p, is_scale=False),
                            "m_scale": _wrap_row_state_dtensor(ms_loc, p, is_scale=True),
                        }
                        self.muon_state[p] = st
                    step_num = int(st["step"]) + 1
                    st["step"] = step_num
                    upd_in = torch.empty((rows, cols), dtype=torch.bfloat16, device=g_loc.device)
                    launch_muon_int8_prepare(
                        g_loc,
                        _unwrap_local(st["m_q"]),
                        _unwrap_local(st["m_scale"]),
                        upd_in,
                        beta=mom,
                        nesterov=nesterov,
                        is_first=(step_num == 1),
                        scale_dtype=self.muon_scale_dtype,
                        use_triton=self._use_triton,
                    )
                else:
                    if st is None:
                        buf_init = torch.zeros_like(g_loc, dtype=torch.float32)
                        st = {
                            "momentum_buffer": _wrap_row_state_dtensor(buf_init, p, is_scale=False)
                        }
                        self.muon_state[p] = st
                    buf = _unwrap_local(st["momentum_buffer"])
                    g_f32 = g_loc.to(dtype=torch.float32)
                    buf.lerp_(g_f32, 1.0 - mom)
                    upd_in = g_f32.lerp(buf, mom) if nesterov else buf
                    step_num = int(st.get("step", 0)) + 1
                    if self.muon_weight_mode == "bf16_sr":
                        st["step"] = step_num
                prepared.append((g, idx, p, p_loc, upd_in, step_num, lr, wd, eff_lr))
        for item in self._ortho_and_normuon(prepared):
            self._writeback_entry(*item)

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            if self.external_muon is not None:
                self.external_muon.step()
            else:
                self._step_builtin_muon()
        if self.aux_optimizer is not None:
            self.aux_optimizer.step()
        return loss

    def _convert_loaded_muon_entry(
        self,
        p_live: nn.Parameter,
        st_saved: dict[str, Any],
    ) -> dict[str, Any]:
        return convert_loaded_muon_entry(
            p_live,
            st_saved,
            momentum_mode=self.muon_momentum_mode,
            scale_dtype=self.muon_scale_dtype,
        )

    def state_dict(self) -> dict[str, Any]:
        """Return unified PyTorch `{"state", "param_groups"}` schema plus shared `"muon"`/`"aux"` views.

        Clones each state tensor ONCE into `"state"` and reuses those exact tensor objects
        inside `"muon"` / `"aux"` to avoid `2.0x` memory and checkpoint storage duplication.
        """
        unified_groups: list[dict[str, Any]] = []
        unified_state: dict[int, dict[str, Any]] = {}
        next_uid = 0
        param_to_uid: dict[int, int] = {}
        aux_pgs = self.aux_optimizer.param_groups if self.aux_optimizer is not None else []
        for g in self._muon_groups + aux_pgs:
            g_uids: list[int] = []
            for p in g["params"]:
                pid = id(p)
                if pid not in param_to_uid:
                    param_to_uid[pid] = next_uid
                    next_uid += 1
                g_uids.append(param_to_uid[pid])
            g_copy = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
            g_copy["params"] = g_uids
            unified_groups.append(g_copy)

        if self.external_muon is not None:
            muon_kind = "external"
            muon_sd = self.external_muon.state_dict()
            ext_st = getattr(self.external_muon, "state", {})
            for p, st in ext_st.items() if isinstance(ext_st, dict) else ():
                uid = param_to_uid.get(id(p))
                if uid is not None:
                    unified_state[uid] = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                        for k, v in st.items()
                    }
        else:
            muon_kind = "builtin"
            m_id_map: dict[int, int] = {}
            m_groups: list[dict[str, Any]] = []
            m_next = 0
            for g in self._muon_groups:
                g_ids: list[int] = []
                for p in g["params"]:
                    pid = id(p)
                    if pid not in m_id_map:
                        m_id_map[pid] = m_next
                        m_next += 1
                    g_ids.append(m_id_map[pid])
                g_copy = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
                g_copy["params"] = g_ids
                m_groups.append(g_copy)
            m_state: dict[int, dict[str, Any]] = {}
            for p, st in self.muon_state.items():
                uid = param_to_uid.get(id(p))
                sid = m_id_map.get(id(p))
                cloned = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }
                if uid is not None:
                    unified_state[uid] = cloned
                if sid is not None:
                    m_state[sid] = cloned
            muon_sd = {"state": m_state, "param_groups": m_groups}

        if self.aux_optimizer is not None:
            aux_sd = self.aux_optimizer.state_dict()
            # Reuse the single cloned tensor dicts in unified_state (zero duplicate clones).
            aux_pid_to_param: dict[int, nn.Parameter] = {}
            a_idx = 0
            for g in self.aux_optimizer.param_groups:
                for p in g["params"]:
                    if id(p) not in {id(x) for x in aux_pid_to_param.values()}:
                        aux_pid_to_param[a_idx] = p
                        a_idx += 1
            for a_pid, a_st in aux_sd.get("state", {}).items():
                p_obj = aux_pid_to_param.get(int(a_pid)) if str(a_pid).isdigit() else None
                uid = param_to_uid.get(id(p_obj)) if p_obj is not None else None
                if uid is not None:
                    unified_state[uid] = a_st
        else:
            aux_sd = {"state": {}, "param_groups": []}

        # Include any extra custom keys stored directly in opt.state.
        for p, st in dict.items(self._live_state):
            uid = param_to_uid.get(id(p))
            if uid is not None and uid not in unified_state:
                unified_state[uid] = {
                    k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v))
                    for k, v in st.items()
                }

        return {
            "state": unified_state,
            "param_groups": unified_groups,
            "muon_kind": muon_kind,
            "muon": muon_sd,
            "aux": aux_sd,
            "zipsr_muon_meta": self._build_muon_meta(),
        }

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        load_hparams: bool = True,
        strict_meta: bool = True,
    ) -> None:
        if strict_meta and "zipsr_muon_meta" in state_dict:
            self._validate_muon_meta(state_dict["zipsr_muon_meta"])
        if "muon" not in state_dict or "aux" not in state_dict:
            if "state" in state_dict and "param_groups" in state_dict:
                # Support unified PyTorch state_dict loaded directly (e.g. from DCP).
                saved_groups = state_dict["param_groups"]
                if len(saved_groups) != len(self.param_groups):
                    raise ValueError(
                        f"Loaded MuonWithZipSRAux state_dict has {len(saved_groups)} groups, "
                        f"expected {len(self.param_groups)}"
                    )
                id_map: dict[Any, nn.Parameter] = {}
                for g_live, g_saved in zip(self.param_groups, saved_groups, strict=True):
                    if len(g_live["params"]) != len(g_saved["params"]):
                        raise ValueError("param_group size mismatch during load_state_dict.")
                    for p_live, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
                        id_map[pid_saved] = p_live
                    if load_hparams:
                        for k, v in g_saved.items():
                            if k != "params":
                                g_live[k] = copy.deepcopy(v)
                muon_pids = {id(p) for g in self._muon_groups for p in g["params"]}
                new_muon_st: dict[torch.Tensor, dict[str, Any]] = {}
                aux_saved_st: dict[Any, dict[str, Any]] = {}
                for pid_saved, st_saved in state_dict["state"].items():
                    p_live = id_map.get(pid_saved)
                    if p_live is None:
                        continue
                    if id(p_live) in muon_pids:
                        new_muon_st[p_live] = self._convert_loaded_muon_entry(p_live, st_saved)
                    else:
                        aux_saved_st[pid_saved] = st_saved
                if self.external_muon is None:
                    self.muon_state = new_muon_st
                if self.aux_optimizer is not None:
                    n_muon = len(self._muon_groups)
                    aux_sd_in = {
                        "state": aux_saved_st,
                        "param_groups": saved_groups[n_muon:],
                    }
                    self.aux_optimizer.load_state_dict(
                        aux_sd_in, load_hparams=load_hparams, strict_meta=strict_meta
                    )
                self._sync_param_groups()
                return
            raise ValueError(
                "Invalid MuonWithZipSRAux state_dict: expected 'muon'/'aux' or 'state'/'param_groups'."
            )

        expected_kind = "external" if self.external_muon is not None else "builtin"
        got_kind = state_dict.get("muon_kind")
        if got_kind is not None and str(got_kind) != expected_kind:
            raise ValueError(
                f"MuonWithZipSRAux muon_kind mismatch: checkpoint={got_kind!r} vs optimizer={expected_kind!r}"
            )

        if self.external_muon is not None:
            saved_ext_hparams = [
                {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
                for g in getattr(self.external_muon, "param_groups", [])
            ]
            self.external_muon.load_state_dict(state_dict["muon"])
            if not load_hparams:
                for g_live, g_hp in zip(
                    getattr(self.external_muon, "param_groups", []),
                    saved_ext_hparams,
                    strict=True,
                ):
                    for k, v in g_hp.items():
                        g_live[k] = v
        else:
            muon_sd = state_dict["muon"]
            saved_groups = muon_sd["param_groups"]
            if len(saved_groups) != len(self._muon_groups):
                raise ValueError(
                    f"Loaded Muon state_dict has {len(saved_groups)} groups, expected {len(self._muon_groups)}"
                )
            id_to_param: dict[int, nn.Parameter] = {}
            for g_live, g_saved in zip(self._muon_groups, saved_groups, strict=True):
                if len(g_live["params"]) != len(g_saved["params"]):
                    raise ValueError("Muon param_group size mismatch during load_state_dict.")
                for p_live, pid_saved in zip(g_live["params"], g_saved["params"], strict=True):
                    id_to_param[int(pid_saved)] = p_live
                if load_hparams:
                    for k, v in g_saved.items():
                        if k != "params":
                            g_live[k] = copy.deepcopy(v)
            new_state: dict[torch.Tensor, dict[str, Any]] = {}
            for pid_saved, st_saved in muon_sd["state"].items():
                p_live = id_to_param.get(int(pid_saved))
                if p_live is None:
                    continue
                new_state[p_live] = self._convert_loaded_muon_entry(p_live, st_saved)
            self.muon_state = new_state

        if self.aux_optimizer is not None:
            self.aux_optimizer.load_state_dict(
                state_dict["aux"],
                load_hparams=load_hparams,
                strict_meta=strict_meta,
            )
        self._sync_param_groups()


ZipSRMuon = MuonWithZipSRAux
