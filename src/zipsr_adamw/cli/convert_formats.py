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
"""Format-specific quantization/dequantization and metadata helpers for `zipsr-convert`."""

from __future__ import annotations

import argparse
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist

    from ..core.primitives import unwrap_local as _unwrap_local
    from ..core.state_subclass import ZipSRState4Bit
    from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_named_params
    from ..optim import SUPPORTED_MODES, ZIPSR_STATE_SCHEMA_VERSION
    from ..quant import (
        ADAMW4BIT_BLOCK_SIZE,
        ADAMW4BIT_MIN_NUMEL,
        DEFAULT_PHILOX_ROUNDS,
        DYN4_LEVELS_TUPLE,
        FP32_MAX,
        GUARDED_ABSMAX_EPS,
        NF4_LEVELS_TUPLE,
        _bracket_lo_15,
        bf16_half_ulp_f32,
        dequantize_table_block128,
        make_codebook_tensor,
        pack_uint4,
        quantize_nf4_block128,
    )
else:
    torch: Any = None
    dist: Any = None
    _unwrap_local: Any = None
    ZipSRState4Bit: Any = None
    DEFAULT_EXEMPT_CAUTIOUS_PATTERNS: Any = None
    split_zipsr_named_params: Any = None
    SUPPORTED_MODES: Any = None
    ZIPSR_STATE_SCHEMA_VERSION: Any = None
    ADAMW4BIT_BLOCK_SIZE: Any = 128
    ADAMW4BIT_MIN_NUMEL: Any = 4096
    DEFAULT_PHILOX_ROUNDS: Any = 7
    DYN4_LEVELS_TUPLE: Any = None
    FP32_MAX: Any = None
    GUARDED_ABSMAX_EPS: Any = None
    NF4_LEVELS_TUPLE: Any = None
    _bracket_lo_15: Any = None
    bf16_half_ulp_f32: Any = None
    dequantize_table_block128: Any = None
    make_codebook_tensor: Any = None
    pack_uint4: Any = None
    quantize_nf4_block128: Any = None


def _ensure_torch() -> None:
    _io._ensure_torch_into(globals())


from . import convert_io as _io
from .convert_io import (
    _KNOWN_BUFFER_LEAF_NAMES,
    _dedup_tied_weights,
    _extract_step_int,
)
from .convert_io import (
    _CLI_DEFAULT_BLOCK_SIZE,
)


def _quantize_dyn4_sqrt_rtn_block(
    v_f32: torch.Tensor,
    *,
    step: int,
    beta2: float = 0.999,
    eps: float = 1e-8,
    block_size: int = _CLI_DEFAULT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic sqrt-preconditioner-domain Dyn4 RTN quantization (`v >= 0.0`).

    Chooses bracket endpoint `lo` vs `hi` minimizing:
        |1 / (sqrt(q * s / bc2) + eps) - 1 / (sqrt(v / bc2) + eps)|
    """
    _ensure_torch()
    flat = torch.clamp(v_f32.reshape(-1).to(dtype=torch.float32), min=0.0)
    numel = flat.numel()
    if numel == 0:
        return torch.empty(0, dtype=torch.uint8), torch.empty(0, dtype=torch.float32)
    n_blk = (numel + block_size - 1) // block_size
    pad = n_blk * block_size - numel
    padded = torch.nn.functional.pad(flat, (0, pad)) if pad else flat
    blocks = padded.view(n_blk, block_size)

    scale = torch.clamp(blocks.amax(dim=1), min=GUARDED_ABSMAX_EPS, max=FP32_MAX)
    v_bar = torch.clamp(blocks / scale.view(n_blk, 1), 0.0, 1.0)

    lo = _bracket_lo_15(v_bar, DYN4_LEVELS_TUPLE)
    hi = torch.clamp(lo + 1, max=15)
    tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, flat.device)
    lo_val = tbl[lo] * scale.view(n_blk, 1)
    hi_val = tbl[hi] * scale.view(n_blk, 1)

    bc2 = (1.0 - float(beta2) ** max(1, int(step))) if step >= 1 else 1.0
    inv_sqrt_bc2 = 1.0 / math.sqrt(max(bc2, 1e-30))
    eps_f = float(eps)

    p_v = 1.0 / (torch.sqrt(blocks) * inv_sqrt_bc2 + eps_f)
    p_lo = 1.0 / (torch.sqrt(torch.clamp(lo_val, min=0.0)) * inv_sqrt_bc2 + eps_f)
    p_hi = 1.0 / (torch.sqrt(torch.clamp(hi_val, min=0.0)) * inv_sqrt_bc2 + eps_f)

    choose_hi = (p_hi - p_v).abs() < (p_lo - p_v).abs()
    codes = torch.where(choose_hi, hi, lo).to(dtype=torch.uint8) & 0x0F
    return pack_uint4(codes), scale.contiguous()


def _dequantize_bnb_state_pair(st: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Pure-PyTorch `bitsandbytes` 8-bit (`state1`/`state2`/`absmax`/`qmap`) dequantizer."""
    _ensure_torch()
    step = _extract_step_int(st.get("step", 0))
    s1 = st["state1"].to(dtype=torch.long)
    s2 = st["state2"].to(dtype=torch.long)
    shape = s1.shape
    numel = s1.numel()

    qmap1 = st["qmap1"].to(dtype=torch.float32, device=s1.device).reshape(-1)
    qmap2 = st["qmap2"].to(dtype=torch.float32, device=s2.device).reshape(-1)
    absmax1 = st["absmax1"].to(dtype=torch.float32, device=s1.device).reshape(-1)
    absmax2 = st["absmax2"].to(dtype=torch.float32, device=s2.device).reshape(-1)

    n_blk1 = absmax1.numel()
    bs_raw = st.get("blocksize") or st.get("block_size")
    if bs_raw:
        bs = int(bs_raw)
    elif n_blk1 > 0 and (n_blk1 - 1) * 2048 < numel <= n_blk1 * 2048:
        bs = 2048
    elif n_blk1 > 0 and (n_blk1 - 1) * 256 < numel <= n_blk1 * 256:
        bs = 256
    else:
        bs = max(1, math.ceil(numel / max(1, n_blk1)))
    n_blk2 = absmax2.numel()
    pad1 = n_blk1 * bs - numel
    pad2 = n_blk2 * bs - numel

    m_raw = qmap1[s1.reshape(-1)]
    if pad1 > 0:
        m_raw = torch.nn.functional.pad(m_raw, (0, pad1))
    m_f32 = (m_raw.view(n_blk1, bs) * absmax1.view(n_blk1, 1)).reshape(-1)[:numel].view(shape)

    v_raw = qmap2[s2.reshape(-1)]
    if pad2 > 0:
        v_raw = torch.nn.functional.pad(v_raw, (0, pad2))
    v_f32 = torch.clamp(
        (v_raw.view(n_blk2, bs) * absmax2.view(n_blk2, 1)).reshape(-1)[:numel].view(shape),
        min=0.0,
    )
    return m_f32.contiguous(), v_f32.contiguous(), step


def _dequantize_torchao_tensor(obj: Any, *, nibble_order: str = "high_first") -> torch.Tensor:
    """Pure-PyTorch `torchao` `OptimState4bit` dequantizer (supports live or dict form).

    Handles zero-omitting qmaps (e.g. `torch.linspace(0, 1, 17)[1:]`) cleanly.
    """
    _ensure_torch()
    if (
        isinstance(obj, torch.Tensor)
        and not hasattr(obj, "codes")
        and not hasattr(obj, "_tensor_data")
    ):
        if callable(getattr(obj, "dequantize", None)):
            return obj.dequantize().to(dtype=torch.float32)
        return obj.to(dtype=torch.float32)

    if isinstance(obj, dict):
        codes = obj["codes"]
        scale = obj["scale"]
        qmap = obj["qmap"]
        shape = tuple(int(d) for d in obj["shape"]) if "shape" in obj else None
        order = str(obj.get("nibble_order", nibble_order))
    elif hasattr(obj, "codes") and hasattr(obj, "scale") and hasattr(obj, "qmap"):
        if callable(getattr(obj, "dequantize", None)):
            return obj.dequantize().to(dtype=torch.float32)
        codes = obj.codes
        scale = obj.scale
        qmap = obj.qmap
        shape = tuple(int(d) for d in obj.shape)
        order = nibble_order
    elif hasattr(obj, "_tensor_data") and isinstance(obj._tensor_data, dict):
        return _dequantize_torchao_tensor(obj._tensor_data, nibble_order=nibble_order)
    else:
        raise TypeError(f"Unsupported torchao state object: {type(obj).__name__}")

    codes_u8 = codes.reshape(-1).to(dtype=torch.uint8)
    qmap_f32 = qmap.reshape(-1).to(dtype=torch.float32, device=codes_u8.device)
    if qmap_f32.numel() != 16:
        raise ValueError(f"Expected 16-entry torchao qmap, got {qmap_f32.numel()}")
    scale_f32 = scale.reshape(-1).to(dtype=torch.float32, device=codes_u8.device)

    n_pairs = codes_u8.numel()
    idx = torch.empty(n_pairs * 2, dtype=torch.long, device=codes_u8.device)
    if order == "low_first":
        idx[0::2] = (codes_u8 & 0x0F).to(dtype=torch.long)
        idx[1::2] = ((codes_u8 >> 4) & 0x0F).to(dtype=torch.long)
    else:
        # Matches torchao/optim/subclass_4bit.py default (high nibble first).
        idx[0::2] = ((codes_u8 >> 4) & 0x0F).to(dtype=torch.long)
        idx[1::2] = (codes_u8 & 0x0F).to(dtype=torch.long)

    numel = math.prod(shape) if shape is not None else idx.numel()
    vals = qmap_f32[idx[:numel]]
    n_sc = scale_f32.numel()
    if n_sc > 0 and (n_sc - 1) * 128 < numel <= n_sc * 128:
        bs = 128
    else:
        bs = max(1, math.ceil(numel / max(1, n_sc)))
    pad = n_sc * bs - numel
    if pad > 0:
        vals = torch.nn.functional.pad(vals, (0, pad))
    out = (vals.view(scale_f32.numel(), bs) * scale_f32.view(-1, 1)).reshape(-1)[:numel]
    if shape is not None:
        out = out.view(shape)
    return out.contiguous()


def _dequantize_zipsr_state_entry(
    st: dict[str, Any],
    *,
    block_size: int = _CLI_DEFAULT_BLOCK_SIZE,
    fallback_shape: tuple[int, ...] | None = None,
    m_codebook: str = "nf4",
) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor | None]:
    """Dequantize one ZipSR optimizer state dict entry to `(m_f32, v_f32, step, kahan_i8)`."""
    _ensure_torch()
    step = _extract_step_int(st.get("step", 0))
    kahan_raw = st.get("kahan_i8")
    kahan_i8 = (
        _unwrap_local(kahan_raw).detach().cpu() if isinstance(kahan_raw, torch.Tensor) else None
    )

    if "exp_avg" in st and "exp_avg_sq" in st:
        ea = _unwrap_local(st["exp_avg"])
        es = _unwrap_local(st["exp_avg_sq"])
        m_f32 = (
            ea.dequantize().to(dtype=torch.float32)
            if isinstance(ea, ZipSRState4Bit)
            else ea.to(dtype=torch.float32)
        )
        v_f32 = (
            es.dequantize().to(dtype=torch.float32)
            if isinstance(es, ZipSRState4Bit)
            else es.to(dtype=torch.float32)
        )
        return m_f32.detach().cpu(), torch.clamp(v_f32.detach().cpu(), min=0.0), step, kahan_i8

    # RT3-10: support row_v_int8_m embedding state entries (v_row, m_q_i8, m_scale_i8).
    if "v_row" in st and "m_q_i8" in st and "m_scale_i8" in st:
        v_row = _unwrap_local(st["v_row"]).detach().cpu().to(dtype=torch.float32)
        m_q_i8 = _unwrap_local(st["m_q_i8"]).detach().cpu()
        m_scale_i8 = _unwrap_local(st["m_scale_i8"]).detach().cpu().to(dtype=torch.float32)
        v_dim, d_dim = int(m_q_i8.shape[0]), int(m_q_i8.shape[1])
        n_blk = int(m_scale_i8.shape[1])
        scale_exp = m_scale_i8.repeat_interleave(block_size, dim=1)[:, :d_dim]
        if scale_exp.shape[1] < d_dim and n_blk > 0:
            raise ValueError(
                f"m_scale_i8 blocks ({n_blk}*{block_size}) cannot cover embedding dim {d_dim}"
            )
        m_f32 = (m_q_i8.to(dtype=torch.float32) / 127.0) * scale_exp
        v_f32 = torch.clamp(v_row.reshape(v_dim, 1).expand(v_dim, d_dim).contiguous(), min=0.0)
        return m_f32.contiguous(), v_f32, step, kahan_i8

    if "m_q" not in st or "v_q" not in st:
        raise KeyError(f"Unrecognized ZipSR state entry keys: {sorted(st.keys())}")

    m_q = _unwrap_local(st["m_q"]).detach().cpu()
    m_scale = _unwrap_local(st["m_scale"]).detach().cpu()
    v_q = _unwrap_local(st["v_q"]).detach().cpu()
    v_scale = _unwrap_local(st["v_scale"]).detach().cpu()
    raw_ps = st.get("param_shape")
    ps_tup = tuple(int(d) for d in raw_ps) if raw_ps is not None else ()
    fb_tup = tuple(int(d) for d in fallback_shape) if fallback_shape is not None else ()
    if ps_tup and ps_tup != (0,):
        shape: tuple[int, ...] | None = ps_tup
    elif fb_tup and fb_tup != (0,):
        shape = fb_tup
    else:
        if raw_ps is not None and ps_tup == (0,):
            raise ValueError(
                "ZipSR state entry has sentinel param_shape=(0,) with no usable fallback shape; "
                "pass --model-state to recover the logical parameter shape."
            )
        shape = None

    from ..kernels.backend import m_codebook_levels

    nf4_cb = make_codebook_tensor(m_codebook_levels(m_codebook), "cpu")
    dyn4_cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu")

    if m_q.ndim == 3:
        # MoE3D [E, B_e, 64] / [E, B_e]
        num_e = int(m_q.shape[0])
        b_e = int(m_q.shape[1])
        expert_numel = int(st.get("expert_numel") or (b_e * block_size))
        if "expert_steps" in st:
            e_steps = _unwrap_local(st["expert_steps"]).detach().cpu()
            step = int(e_steps.reshape(-1)[0].item()) if step == 0 and e_steps.numel() > 0 else step
        m_list = [
            dequantize_table_block128(
                m_q[e], m_scale[e], nf4_cb, expert_numel, block_size=block_size
            )
            for e in range(num_e)
        ]
        v_list = [
            dequantize_table_block128(
                v_q[e], v_scale[e], dyn4_cb, expert_numel, block_size=block_size
            )
            for e in range(num_e)
        ]
        m_f32 = torch.stack(m_list, dim=0)
        v_f32 = torch.clamp(torch.stack(v_list, dim=0), min=0.0)
        if shape is not None and math.prod(shape) == m_f32.numel():
            m_f32 = m_f32.view(shape)
            v_f32 = v_f32.view(shape)
        return m_f32, v_f32, step, kahan_i8

    numel = int(math.prod(shape)) if shape is not None else int(m_q.numel() * 2)
    m_f32 = dequantize_table_block128(m_q, m_scale, nf4_cb, numel, block_size=block_size)
    v_f32 = torch.clamp(
        dequantize_table_block128(v_q, v_scale, dyn4_cb, numel, block_size=block_size),
        min=0.0,
    )
    if shape is not None:
        m_f32 = m_f32.view(shape)
        v_f32 = v_f32.view(shape)
    return m_f32, v_f32, step, kahan_i8


def _filter_dedup_model_params(
    model_sd: dict[str, torch.Tensor],
) -> list[tuple[str, torch.Tensor]]:
    """Filter out likely non-parameter buffers and deduplicate tied weight aliases."""
    _ensure_torch()
    deduped, _dropped = _dedup_tied_weights(model_sd, "auto")
    out: list[tuple[str, torch.Tensor]] = []
    for name, t in deduped.items():
        if not isinstance(t, torch.Tensor) or not t.is_floating_point():
            continue
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf in _KNOWN_BUFFER_LEAF_NAMES:
            continue
        out.append((name, t))
    return out


def _state_entry_shape_hint(
    st: Any, meta_shape: Any = None
) -> tuple[tuple[int, ...] | None, int | None]:
    if not isinstance(st, dict):
        return None, None
    raw_ps = meta_shape if meta_shape is not None else st.get("param_shape")
    if raw_ps is not None:
        sh = tuple(int(d) for d in raw_ps)
        if sh and sh != (0,):
            return sh, int(math.prod(sh))
    for k in ("exp_avg", "state1"):
        t = st.get(k)
        if isinstance(t, ZipSRState4Bit):
            sh = tuple(int(d) for d in t._shape)
            return sh, int(math.prod(sh))
        if isinstance(t, torch.Tensor):
            tl = _unwrap_local(t)
            return tuple(int(d) for d in tl.shape), int(tl.numel())
    if "m_q" in st and isinstance(st["m_q"], torch.Tensor):
        mq = _unwrap_local(st["m_q"])
        if mq.ndim == 3 and "expert_numel" in st:
            return None, int(mq.shape[0]) * int(st["expert_numel"])
        return None, int(mq.numel() * 2)
    return None, None


def _match_model_names_to_flat_order(
    opt_sd: dict[str, Any],
    model_sd: dict[str, torch.Tensor],
    flat_order: list[tuple[Any, str]],
) -> dict[Any, str]:
    """Match optimizer pids to model_sd parameter names, skipping buffers & tied aliases."""
    cand_params = _filter_dedup_model_params(model_sd)
    if len(cand_params) == len(flat_order):
        return {pid: nm for (pid, _), (nm, _t) in zip(flat_order, cand_params, strict=True)}
    if len(model_sd) == len(flat_order):
        return {pid: nm for (pid, _), (nm, _t) in zip(flat_order, model_sd.items(), strict=True)}

    # Ordered subsequence matching against shape / numel hints skips arbitrary user buffers.
    opt_state = opt_sd.get("state") or {}
    meta_shapes = (opt_sd.get("zipsr_meta") or {}).get("param_shapes") or {}
    hints = [
        _state_entry_shape_hint(opt_state.get(pid), meta_shapes.get(str(pid), meta_shapes.get(pid)))
        for pid, _ in flat_order
    ]
    matched: dict[Any, str] = {}
    cursor = 0
    for (pid, _), (sh_hint, numel_hint) in zip(flat_order, hints, strict=True):
        if sh_hint is None and numel_hint is None:
            continue
        found_idx: int | None = None
        for j in range(cursor, len(cand_params)):
            _nm, mt = cand_params[j]
            if sh_hint is not None and tuple(int(d) for d in mt.shape) == sh_hint:
                found_idx = j
                break
            if sh_hint is None and numel_hint is not None and int(mt.numel()) == numel_hint:
                found_idx = j
                break
        if found_idx is not None:
            matched[pid] = cand_params[found_idx][0]
            cursor = found_idx + 1
    return matched


def _infer_param_metadata(
    opt_sd: dict[str, Any],
    model_sd: dict[str, torch.Tensor] | None,
    *,
    emb_state_fp32: bool,
    block_size: int,
) -> dict[Any, dict[str, Any]]:
    """Map optimizer state pid -> {name, fp32_state, is_moe_grouped, cautious_exempt, shape}."""
    info: dict[Any, dict[str, Any]] = {}
    groups = opt_sd.get("param_groups") or []
    model_items = list(model_sd.items()) if isinstance(model_sd, dict) else []

    # First check explicit param_names stored on param_groups.
    flat_order: list[tuple[Any, str]] = []
    for g_idx, g in enumerate(groups):
        pids = list(g.get("params") or [])
        names = g.get("param_names")
        for idx, pid in enumerate(pids):
            name = str(names[idx]) if (isinstance(names, list) and idx < len(names)) else ""
            flat_order.append((pid, name))
            info[pid] = {
                "name": name,
                "src_group_idx": g_idx,
                "lr": float(g.get("lr", 1e-3)),
                "weight_decay": float(g.get("weight_decay", 0.1)),
                "betas": tuple(float(b) for b in (g.get("betas") or (0.9, 0.999))),
                "eps": float(g.get("eps", 1e-8)),
                "fp32_state": bool(g.get("fp32_state", False)),
                "is_moe_grouped": bool(g.get("is_moe_grouped", False)),
                "cautious_exempt": bool(g.get("cautious_exempt", False)),
                "zipsr_emb": bool(g.get("zipsr_emb", False)),
                "zipsr_norm": bool(g.get("zipsr_norm", False)),
                "beta2": float((g.get("betas") or (0.9, 0.999))[1]),
            }

    # If model_state is available, match names (skipping buffers & deduplicating tied aliases).
    if model_items and model_sd is not None:
        has_any_names = any(bool(n) for _, n in flat_order)
        if not has_any_names:
            matched_names = _match_model_names_to_flat_order(opt_sd, model_sd, flat_order)
            for pid, mname in matched_names.items():
                info[pid]["name"] = mname

        named_for_split: list[tuple[str, torch.Tensor]] = []
        pid_by_name: dict[str, list[Any]] = {}
        for pid, meta in info.items():
            nm = meta["name"]
            if nm and nm in model_sd:
                t_raw = model_sd[nm]
                t_meta = t_raw.detach().requires_grad_(True) if t_raw.is_floating_point() else t_raw
                named_for_split.append((nm, t_meta))
                pid_by_name.setdefault(nm, []).append(pid)

        if named_for_split:
            q_grps, f_grps, _, _ = split_zipsr_named_params(
                named_for_split,
                lr=1e-3,
                emb_state_fp32=emb_state_fp32,
                exempt_cautious_patterns=DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
                block_size=block_size,
            )
            for grp in q_grps + f_grps:
                for nm in grp["param_names"]:
                    for pid in pid_by_name.get(nm, ()):
                        info[pid]["fp32_state"] = bool(grp["fp32_state"])
                        info[pid]["is_moe_grouped"] = bool(grp["is_moe_grouped"])
                        info[pid]["cautious_exempt"] = bool(grp["cautious_exempt"])
                        info[pid]["zipsr_emb"] = bool(grp["zipsr_emb"])
                        info[pid]["zipsr_norm"] = bool(grp["zipsr_norm"])
    return info


def _build_moe3d_entry(
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    *,
    step: int,
    beta2: float,
    eps: float,
    block_size: int,
    mode: str,
) -> dict[str, Any]:
    _ensure_torch()
    num_e = int(m_f32.shape[0])
    expert_numel = int(m_f32.numel() // max(1, num_e))
    b_e = (expert_numel + block_size - 1) // block_size
    m_q_rows = []
    m_s_rows = []
    v_q_rows = []
    v_s_rows = []
    for e in range(num_e):
        mq, ms = quantize_nf4_block128(m_f32[e], u_rand=None, block_size=block_size)
        vq, vs = _quantize_dyn4_sqrt_rtn_block(
            v_f32[e], step=step, beta2=beta2, eps=eps, block_size=block_size
        )
        m_q_rows.append(mq)
        m_s_rows.append(ms)
        v_q_rows.append(vq)
        v_s_rows.append(vs)
    entry: dict[str, Any] = {
        "step": int(step),
        "m_q": torch.stack(m_q_rows, dim=0).view(num_e, b_e, block_size // 2),
        "m_scale": torch.stack(m_s_rows, dim=0).view(num_e, b_e),
        "v_q": torch.stack(v_q_rows, dim=0).view(num_e, b_e, block_size // 2),
        "v_scale": torch.stack(v_s_rows, dim=0).view(num_e, b_e),
        "expert_steps": torch.full((num_e,), int(step), dtype=torch.int64),
        "param_shape": tuple(int(d) for d in m_f32.shape),
        "expert_numel": int(expert_numel),
    }
    if mode == "bf16_int8_kahan":
        entry["kahan_i8"] = torch.zeros((num_e, expert_numel), dtype=torch.int8)
    return entry


def _convert_pair_to_zipsr(
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    *,
    step: int,
    beta2: float,
    eps: float,
    mode: str,
    state_format: str,
    block_size: int,
    min_numel: int,
    force_fp32_state: bool,
    is_moe_grouped: bool,
    expert_chunked_3d: bool,
) -> tuple[dict[str, Any], float, float]:
    """Convert FP32 `(m, v)` -> ZipSR Schema v2 entry and return `(entry, m_rel_err, v_rel_err)`."""
    m_cpu = m_f32.detach().to(device="cpu", dtype=torch.float32)
    v_cpu = torch.clamp(v_f32.detach().to(device="cpu", dtype=torch.float32), min=0.0)
    numel = m_cpu.numel()
    shape = tuple(int(d) for d in m_cpu.shape)

    use_fp32 = force_fp32_state or numel < min_numel or (numel % block_size != 0)
    if is_moe_grouped and expert_chunked_3d and m_cpu.ndim >= 3 and not force_fp32_state:
        expert_numel = int(numel // max(1, m_cpu.shape[0]))
        if expert_numel >= block_size:
            entry = _build_moe3d_entry(
                m_cpu, v_cpu, step=step, beta2=beta2, eps=eps, block_size=block_size, mode=mode
            )
            return entry, 0.0, 0.0

    if use_fp32:
        entry = {
            "step": int(step),
            "exp_avg": m_cpu.contiguous(),
            "exp_avg_sq": v_cpu.contiguous(),
        }
        if mode == "bf16_int8_kahan":
            entry["kahan_i8"] = torch.zeros(numel, dtype=torch.int8)
        return entry, 0.0, 0.0

    m_q, m_s = quantize_nf4_block128(m_cpu, u_rand=None, block_size=block_size)
    v_q, v_s = _quantize_dyn4_sqrt_rtn_block(
        v_cpu, step=step, beta2=beta2, eps=eps, block_size=block_size
    )

    # Sample up to 4 blocks to track conversion quantization fidelity.
    nf4_cb = make_codebook_tensor(NF4_LEVELS_TUPLE, "cpu")
    dyn4_cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu")
    m_hat = dequantize_table_block128(m_q, m_s, nf4_cb, numel, block_size=block_size).view(shape)
    v_hat = dequantize_table_block128(v_q, v_s, dyn4_cb, numel, block_size=block_size).view(shape)
    m_rel = float((m_hat - m_cpu).norm().item() / max(float(m_cpu.norm().item()), 1e-12))
    v_rel = float((v_hat - v_cpu).norm().item() / max(float(v_cpu.norm().item()), 1e-12))

    if state_format == "subclass":
        entry = {
            "step": int(step),
            "exp_avg": ZipSRState4Bit(
                m_q, m_s, kind="nf4", shape=shape, block_size=block_size, dtype=torch.float32
            ),
            "exp_avg_sq": ZipSRState4Bit(
                v_q, v_s, kind="dyn4", shape=shape, block_size=block_size, dtype=torch.float32
            ),
        }
    else:
        entry = {
            "step": int(step),
            "m_q": m_q,
            "m_scale": m_s,
            "v_q": v_q,
            "v_scale": v_s,
            "param_shape": shape,
        }
    if mode == "bf16_int8_kahan":
        entry["kahan_i8"] = torch.zeros(numel, dtype=torch.int8)
    return entry, m_rel, v_rel


def _tensor_nbytes(obj: Any) -> int:
    _ensure_torch()
    if isinstance(obj, ZipSRState4Bit):
        return int(
            obj.codes.numel() * obj.codes.element_size()
            + obj.scale.numel() * obj.scale.element_size()
        )
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    return 0


def _build_zipsr_meta(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "schema_version": ZIPSR_STATE_SCHEMA_VERSION,
        "mode": args.mode,
        "block_size": int(args.block_size),
        "philox_rounds": int(args.philox_rounds),
        "use_l1_lut": not bool(args.no_l1_lut),
        "use_cautious": not bool(args.no_cautious),
        "cautious_2d_only": True,
        "m_nf4_sr": bool(args.m_nf4_sr),
        "emb_state_fp32": bool(args.emb_state_fp32),
        "triton_kernel_version": "v3",
        "expert_chunked_3d": bool(args.expert_chunked_3d),
        "ema_world_size": 1,
    }


def _fold_kahan_residual(w: torch.Tensor, kahan_i8: torch.Tensor) -> torch.Tensor:
    _ensure_torch()
    w_f32 = w.detach().to(device="cpu", dtype=torch.float32)
    k_f32 = kahan_i8.detach().to(device="cpu", dtype=torch.float32).reshape(w_f32.shape)
    hu = bf16_half_ulp_f32(w_f32)
    return w_f32 + (k_f32 / 127.0) * hu
