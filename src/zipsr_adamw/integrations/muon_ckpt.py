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
"""Checkpoint conversion helpers for MuonWithZipSRAux / ZipSRMuon (preserves normuon_v)."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from ..core.primitives import unwrap_local as _unwrap_local
from ..kernels.muon_int8 import MUON_INT8_BLOCK_SIZE, decode_e8m0_to_f32, encode_f32_to_e8m0
from .muon_ops import _wrap_row_state_dtensor
from .muon_ortho import wrap_normuon_v_dtensor


def _place_state(t: torch.Tensor, p_live: nn.Parameter, *, is_scale: bool = False) -> torch.Tensor:
    cloned = t.to(device=p_live.device).clone()
    return cloned if hasattr(t, "device_mesh") else _wrap_row_state_dtensor(cloned, p_live, is_scale=is_scale)  # fmt: skip


def _attach_normuon(
    entry: dict[str, Any], st_saved: dict[str, Any], p_live: nn.Parameter
) -> dict[str, Any]:
    nv = st_saved.get("normuon_v")
    if isinstance(nv, torch.Tensor):
        cloned = nv.to(device=p_live.device).clone()
        entry["normuon_v"] = cloned if hasattr(nv, "device_mesh") else wrap_normuon_v_dtensor(cloned, p_live)  # fmt: skip
    return entry


def _quant_buf_to_int8(
    buf_f32: torch.Tensor, scale_dtype: str
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = buf_f32.shape
    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
    m_blk = (torch.nn.functional.pad(buf_f32, (0, pad)) if pad else buf_f32).view(rows, n_blk, MUON_INT8_BLOCK_SIZE)  # fmt: skip
    amax = m_blk.abs().amax(dim=-1)
    is_zero = amax == 0.0
    if scale_dtype == "e8m0":
        e8_u8, s_eff = encode_f32_to_e8m0(torch.where(is_zero, torch.ones_like(amax), amax / 127.0))  # fmt: skip
        s_store = torch.where(is_zero, torch.full_like(e8_u8, 127), e8_u8)
        s_eff = torch.where(is_zero, torch.ones_like(s_eff), s_eff)
    else:
        s_eff = torch.where(is_zero, torch.ones_like(amax), torch.clamp(amax / 127.0, min=1e-30))
        s_store = s_eff
    q_blk = torch.clamp(torch.round(torch.clamp(m_blk / s_eff.view(rows, n_blk, 1), -127.0, 127.0)), -127.0, 127.0).to(dtype=torch.int8)  # fmt: skip
    return q_blk.reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols].contiguous(), s_store.contiguous()  # fmt: skip


def _dequant_int8_to_f32(mq_loc: torch.Tensor, ms_raw: torch.Tensor) -> torch.Tensor:
    s_f32 = decode_e8m0_to_f32(ms_raw) if ms_raw.dtype == torch.uint8 else ms_raw.to(dtype=torch.float32)  # fmt: skip
    rows, cols = mq_loc.shape
    n_blk = ms_raw.shape[1]
    pad = n_blk * MUON_INT8_BLOCK_SIZE - cols
    mq_pad = torch.nn.functional.pad(mq_loc, (0, pad)) if pad else mq_loc
    return (mq_pad.view(rows, n_blk, MUON_INT8_BLOCK_SIZE) * s_f32.view(rows, n_blk, 1)).reshape(rows, n_blk * MUON_INT8_BLOCK_SIZE)[:, :cols].contiguous()  # fmt: skip


def convert_loaded_muon_entry(
    p_live: nn.Parameter,
    st_saved: dict[str, Any],
    *,
    momentum_mode: str,
    scale_dtype: str,
) -> dict[str, Any]:
    """Convert legacy / mismatched Muon state entries & re-wrap DTensors (preserving normuon_v)."""
    if momentum_mode == "int8_block128" and "momentum_buffer" in st_saved and "m_q" not in st_saved:
        buf_f32 = _unwrap_local(st_saved["momentum_buffer"]).to(device=p_live.device, dtype=torch.float32)  # fmt: skip
        if buf_f32.ndim != 2:
            raise ValueError(f"Cannot convert non-2D momentum_buffer shape {tuple(buf_f32.shape)}")
        mq_loc, s_store = _quant_buf_to_int8(buf_f32, scale_dtype)
        return _attach_normuon(
            {"step": int(st_saved.get("step", 0)), "m_q": _place_state(mq_loc, p_live), "m_scale": _place_state(s_store, p_live, is_scale=True)},
            st_saved, p_live,
        )  # fmt: skip

    if momentum_mode == "fp32" and "m_q" in st_saved and "momentum_buffer" not in st_saved:
        mq_loc = _unwrap_local(st_saved["m_q"]).to(device=p_live.device, dtype=torch.float32)
        buf_f32 = _dequant_int8_to_f32(mq_loc, _unwrap_local(st_saved["m_scale"]).to(device=p_live.device))  # fmt: skip
        entry: dict[str, Any] = {"momentum_buffer": _place_state(buf_f32, p_live)}
        if "step" in st_saved:
            entry["step"] = int(st_saved["step"])
        return _attach_normuon(entry, st_saved, p_live)

    if momentum_mode == "int8_block128" and "m_q" in st_saved and "m_scale" in st_saved:
        ms_src = _unwrap_local(st_saved["m_scale"])
        want_u8 = scale_dtype == "e8m0"
        if want_u8 and ms_src.dtype != torch.uint8:
            mq_loc = _unwrap_local(st_saved["m_q"]).to(device=p_live.device, dtype=torch.float32)
            buf = _dequant_int8_to_f32(mq_loc, ms_src.to(device=p_live.device))
            mq_out, s_store = _quant_buf_to_int8(buf, "e8m0")
            entry = {"m_q": _place_state(mq_out, p_live), "m_scale": _place_state(s_store, p_live, is_scale=True)}  # fmt: skip
            if "step" in st_saved:
                entry["step"] = int(st_saved["step"])
            return _attach_normuon(entry, st_saved, p_live)
        if (not want_u8) and ms_src.dtype == torch.uint8:
            s_dec = decode_e8m0_to_f32(ms_src.to(device=p_live.device)).contiguous()
            out_dec = {k: (_place_state(s_dec, p_live, is_scale=True) if k == "m_scale" else (_place_state(v, p_live) if isinstance(v, torch.Tensor) else copy.deepcopy(v))) for k, v in st_saved.items() if k != "normuon_v"}  # fmt: skip
            return _attach_normuon(out_dec, st_saved, p_live)

    out = {k: (_place_state(v, p_live, is_scale=(k == "m_scale")) if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in st_saved.items() if k != "normuon_v"}  # fmt: skip
    return _attach_normuon(out, st_saved, p_live)
