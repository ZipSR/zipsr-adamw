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
"""Schema v1->v2 migration and checkpoint probe stats helpers."""

from __future__ import annotations

import copy
import dataclasses
import warnings
from typing import Any

import torch

from ..quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS
from .primitives import unwrap_local
from .state_subclass import ZipSRState4Bit


def _sch():
    from . import schema as _s

    return _s


class _StateProbeStats(tuple):
    """3-tuple `(n_quant, n_fp32, state_bytes)` carrying odd-dim fallback telemetry attrs."""

    num_odd_dim_fp32_fallback: int
    odd_dim_fp32_fallback_bytes: int

    def __new__(
        cls,
        n_quant: int,
        n_fp32: int,
        state_bytes: int,
        *,
        num_odd_dim_fp32_fallback: int = 0,
        odd_dim_fp32_fallback_bytes: int = 0,
    ) -> _StateProbeStats:
        self = super().__new__(cls, (n_quant, n_fp32, state_bytes))
        self.num_odd_dim_fp32_fallback = int(num_odd_dim_fp32_fallback)
        self.odd_dim_fp32_fallback_bytes = int(odd_dim_fp32_fallback_bytes)
        return self


def compute_state_probe_stats(
    state: dict[Any, dict[str, Any]],
    *,
    odd_dim_fallback_map: dict[int, tuple[str, int]] | None = None,
) -> _StateProbeStats:
    """Count `(num_quantized_params, num_fp32_params, state_bytes)` plus odd-dim telemetry."""
    n_quant = 0
    n_fp32 = 0
    state_bytes = 0
    for st in state.values():
        if "m_q" in st:
            n_quant += 1
            state_bytes += sum(
                unwrap_local(t).numel() * unwrap_local(t).element_size()
                for k, t in st.items()
                if k != "step" and isinstance(t, torch.Tensor)
            )
        else:
            ea_raw = st.get("exp_avg")
            ea_local = unwrap_local(ea_raw) if isinstance(ea_raw, torch.Tensor) else ea_raw
            if isinstance(ea_local, ZipSRState4Bit):
                n_quant += 1
                es_raw = st.get("exp_avg_sq")
                es_local = unwrap_local(es_raw) if isinstance(es_raw, torch.Tensor) else es_raw
                state_bytes += ea_local.codes.numel() + ea_local.scale.numel() * 4
                if isinstance(es_local, ZipSRState4Bit):
                    state_bytes += es_local.codes.numel() + es_local.scale.numel() * 4
                if "kahan_i8" in st and isinstance(st["kahan_i8"], torch.Tensor):
                    k_loc = unwrap_local(st["kahan_i8"])
                    state_bytes += k_loc.numel() * k_loc.element_size()
                for extra_k in ("ema_grad_norm", "ema_norm_step", "expert_steps"):
                    extra_t = st.get(extra_k)
                    if isinstance(extra_t, torch.Tensor):
                        ex_loc = unwrap_local(extra_t)
                        state_bytes += ex_loc.numel() * ex_loc.element_size()
            else:
                n_fp32 += 1
                state_bytes += sum(
                    unwrap_local(t).numel() * unwrap_local(t).element_size()
                    for k, t in st.items()
                    if k != "step" and isinstance(t, torch.Tensor)
                )
    n_odd = len(odd_dim_fallback_map) if odd_dim_fallback_map else 0
    odd_bytes = (
        sum(int(b) for _n, b in odd_dim_fallback_map.values()) if odd_dim_fallback_map else 0
    )
    return _StateProbeStats(
        n_quant,
        n_fp32,
        state_bytes,
        num_odd_dim_fp32_fallback=n_odd,
        odd_dim_fp32_fallback_bytes=odd_bytes,
    )


def migrate_v1_state_dict(
    state_dict: dict[str, Any],
    *,
    mode: str | None = None,
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_l1_lut: bool = True,
    use_cautious: bool = True,
    cautious_2d_only: bool = True,
    m_nf4_sr: bool = False,
    emb_state_fp32: bool = False,
) -> dict[str, Any]:
    """Migrate a legacy Schema v1 `state_dict` (`"m"`/`"v"`, 3-key meta) to Schema v2 (`P2-03`)."""
    if "state" not in state_dict or "param_groups" not in state_dict:
        raise ValueError("Invalid optimizer state_dict: missing 'state' or 'param_groups'.")
    old_meta = state_dict.get("zipsr_meta")
    if isinstance(old_meta, dict):
        ver = int(old_meta.get("schema_version", 1))
        if ver == _sch().ZIPSR_STATE_SCHEMA_VERSION:
            return copy.deepcopy(state_dict)
        if ver != 1:
            raise ValueError(f"Unsupported source schema_version={ver}; expected 1 or 2.")
        resolved_mode = str(mode if mode is not None else old_meta.get("mode", "bf16_sr_noeco"))
        resolved_bs = int(old_meta.get("block_size", block_size))
        resolved_rounds = int(old_meta.get("philox_rounds", philox_rounds))
        resolved_lut = bool(old_meta.get("use_l1_lut", use_l1_lut))
        resolved_cautious = bool(old_meta.get("use_cautious", use_cautious))
        resolved_c2d = bool(old_meta.get("cautious_2d_only", cautious_2d_only))
        resolved_mnf4 = bool(old_meta.get("m_nf4_sr", m_nf4_sr))
        resolved_emb = bool(old_meta.get("emb_state_fp32", emb_state_fp32))
    else:
        resolved_mode = str(mode if mode is not None else "bf16_sr_noeco")
        resolved_bs = int(block_size)
        resolved_rounds = int(philox_rounds)
        resolved_lut = bool(use_l1_lut)
        resolved_cautious = bool(use_cautious)
        resolved_c2d = bool(cautious_2d_only)
        resolved_mnf4 = bool(m_nf4_sr)
        resolved_emb = bool(emb_state_fp32)

    if resolved_mode not in _sch().SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported mode={resolved_mode!r}; expected one of {_sch().SUPPORTED_MODES}"
        )

    new_state: dict[Any, dict[str, Any]] = {}
    for pid, st_old in state_dict["state"].items():
        st_new: dict[str, Any] = {}
        for k, v in st_old.items():
            if k == "m" and "exp_avg" not in st_old:
                st_new["exp_avg"] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            elif k == "v" and "exp_avg_sq" not in st_old:
                st_new["exp_avg_sq"] = (
                    v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                )
            else:
                st_new[k] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        new_state[pid] = st_new

    new_groups = copy.deepcopy(state_dict["param_groups"])
    new_meta = {
        "schema_version": _sch().ZIPSR_STATE_SCHEMA_VERSION,
        "mode": resolved_mode,
        "block_size": resolved_bs,
        "philox_rounds": resolved_rounds,
        "use_l1_lut": resolved_lut,
        "use_cautious": resolved_cautious,
        "cautious_2d_only": resolved_c2d,
        "m_nf4_sr": resolved_mnf4,
        "emb_state_fp32": resolved_emb,
        "triton_kernel_version": "v3",
    }
    return {"state": new_state, "param_groups": new_groups, "zipsr_meta": new_meta}
