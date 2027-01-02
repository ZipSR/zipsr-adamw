# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Sharded low-bit Decoupled ZipSR-Dion (`distributed_dion_mode='sharded_lowbit'`).

Prior-art attribution (F4): general distributed/sharded Dion and orthogonalized updates
build on `microsoft/dion` (`Dion3`, MIT) and `DMuon-2`. ZipSR contributes strictly the
masterless low-bit `(P, R)` factor sync, local `INT8-UE8M0` `M_perp` residual storage,
and `Split-MXFP8` forward parameter AllGather payload reduction (zero FP32 master shadow).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from ..core.primitives import derive_hsdp_sr_seed
from ..runtime.host_dma import create_device_event
from .dion_ops import (
    DION_G_STOCK_XOR,
    _build_step_buffer_bf16,
    _draw_ephemeral_q0,
    _update_residual_chunked,
    colnorm_fp32,
    compute_dion_trunk_bytes_per_param,
    qr_canonical_fp32,
    resolve_dion_rank,
    validate_gamma_perp,
)
from .muon_async_overlap import attach_post_optim_event
from .muon_int8_triton import MUON_INT8_BLOCK_SIZE, launch_muon_bf16_sr_writeback
from .split_mxfp8 import (
    SplitMXFP8Tensor,
    _validate_no_e4m3_nan,
    _validate_no_e8m0_nan,
    quantize_split_mxfp8,
)

VALID_DISTRIBUTED_DION_MODES: tuple[str, ...] = ("sharded_lowbit",)


@dataclass(frozen=True, slots=True)
class ShardedLowbitDionConfig:
    """Configuration for row-sharded `Shard(0)` low-bit Decoupled ZipSR-Dion."""

    distributed_dion_mode: str = "sharded_lowbit"
    lr: float = 0.01
    weight_decay: float = 0.01
    momentum: float = 0.95
    rank: int = 16
    step_num: int = 1
    seed: int = 0
    philox_rounds: int = 7
    colnorm_eps: float = 1e-8
    gamma_perp: float = 1.0
    use_triton: bool = True

    def __post_init__(self) -> None:
        _validate_mode(self.distributed_dion_mode)
        validate_gamma_perp(self.gamma_perp)


def _validate_mode(mode: str) -> None:
    if mode not in VALID_DISTRIBUTED_DION_MODES:
        raise ValueError(
            f"Unsupported distributed_dion_mode={mode!r}; expected one of {VALID_DISTRIBUTED_DION_MODES}."
        )


def _all_reduce_sum(t: torch.Tensor, pg: Any) -> torch.Tensor:
    if pg is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=pg)
    return t


def _all_gather_rows_padded(mat: torch.Tensor, pg: Any, shard_rows: list[int]) -> torch.Tensor:
    max_r = max(shard_rows)
    r_loc, cols = int(mat.shape[0]), int(mat.shape[1])
    padded = torch.zeros((max_r, cols), dtype=mat.dtype, device=mat.device)
    padded[:r_loc].copy_(mat)
    if not (pg is not None and dist.is_available() and dist.is_initialized()):
        return padded[:r_loc].contiguous()
    ws = int(dist.get_world_size(group=pg))
    gathered = [torch.empty_like(padded) for _ in range(ws)]
    dist.all_gather(gathered, padded, group=pg)
    return torch.cat([gathered[idx][: shard_rows[idx]] for idx in range(ws)], dim=0).contiguous()


def _colnorm_sharded_rows(p_cur_loc: torch.Tensor, eps: float, pg: Any) -> torch.Tensor:
    pf = p_cur_loc.to(dtype=torch.bfloat16).to(dtype=torch.float32)
    sq = pf.square().sum(dim=0, keepdim=True)
    sq_all = _all_reduce_sum(sq, pg)
    denom = torch.sqrt(sq_all) + float(eps)
    return (pf / denom).to(dtype=torch.float32)


def _factors_sharded_tall(
    tmp_b: torch.Tensor,
    state: dict[str, torch.Tensor],
    q_prev: torch.Tensor,
    cfg: ShardedLowbitDionConfig,
    pg: Any,
    shard_rows: list[int],
    row_start: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_first = int(cfg.step_num) == 1
    r_loc = int(tmp_b.shape[0])
    if is_first:
        y_loc = (tmp_b @ q_prev.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
    else:
        pp_f = state["P_prev"].to(dtype=torch.float32)
        rp_f = state["R_prev"].to(dtype=torch.float32)
        y_loc = float(cfg.momentum) * (pp_f @ (rp_f.t() @ q_prev)) + (tmp_b @ q_prev.to(dtype=torch.bfloat16)).float()
    p_full = qr_canonical_fp32(_all_gather_rows_padded(y_loc, pg, shard_rows))
    p_cur = p_full[row_start : row_start + r_loc].contiguous()
    g_part = _all_reduce_sum((tmp_b.t() @ p_cur.to(dtype=torch.bfloat16)).float(), pg)
    if is_first:
        r_cur = g_part
    else:
        pp_f = state["P_prev"].to(dtype=torch.float32)
        rp_f = state["R_prev"].to(dtype=torch.float32)
        gram_all = _all_reduce_sum(pp_f.t() @ p_cur, pg)
        r_cur = float(cfg.momentum) * (rp_f @ gram_all) + g_part
    return p_cur, r_cur, colnorm_fp32(r_cur.to(dtype=torch.bfloat16), eps=float(cfg.colnorm_eps))


def _factors_sharded_wide(
    tmp_b: torch.Tensor,
    state: dict[str, torch.Tensor],
    q_prev_loc: torch.Tensor,
    cfg: ShardedLowbitDionConfig,
    pg: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    is_first = int(cfg.step_num) == 1
    if is_first:
        y_loc = (tmp_b.t() @ q_prev_loc.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
    else:
        pp_f = state["P_prev"].to(dtype=torch.float32)
        rp_f = state["R_prev"].to(dtype=torch.float32)
        y_loc = float(cfg.momentum) * (rp_f @ (pp_f.t() @ q_prev_loc)) + (tmp_b.t() @ q_prev_loc.to(dtype=torch.bfloat16)).float()
    r_cur = qr_canonical_fp32(_all_reduce_sum(y_loc, pg))
    g_part = (tmp_b @ r_cur.to(dtype=torch.bfloat16)).float()
    if is_first:
        p_cur = g_part
    else:
        pp_f = state["P_prev"].to(dtype=torch.float32)
        rp_f = state["R_prev"].to(dtype=torch.float32)
        p_cur = float(cfg.momentum) * (pp_f @ (rp_f.t() @ r_cur)) + g_part
    return p_cur, r_cur, _colnorm_sharded_rows(p_cur, float(cfg.colnorm_eps), pg)


def _dequant_forward_no_s4(
    e4_u8: torch.Tensor,
    sc_u8: torch.Tensor,
    q_meta: SplitMXFP8Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-residual forward decode (`e4m3 * 2^(ue8m0 - 127)`); `s4_residual` stays local."""
    _validate_no_e8m0_nan(sc_u8)
    e4_t = e4_u8.view(q_meta.e4m3_data.dtype)
    _validate_no_e4m3_nan(e4_t)
    pr, pc = q_meta.padded_shape
    td = q_meta.tile_dim
    eff = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8.to(dtype=torch.int32) - 127)
    w_tiled = e4_t.to(dtype=torch.float32).view(pr // td, td, pc // td, td).permute(0, 2, 1, 3) * eff.unsqueeze(-1).unsqueeze(-1)
    return w_tiled.permute(0, 2, 1, 3).reshape(pr, pc)[: q_meta.orig_shape[0], : q_meta.orig_shape[1]].to(dtype=out_dtype)


def _gather_mxfp8_forward_pairs(q_loc: SplitMXFP8Tensor, out_dtype: torch.dtype, pg: Any) -> tuple[torch.Tensor, int]:
    """AllGather only `(e4m3, shared_ue8m0)` (`~1.00098 B/p`); never send local `s4_residual`."""
    ws = int(dist.get_world_size(group=pg))
    e4_u8 = q_loc.e4m3_data.contiguous().view(torch.uint8)
    sc_u8 = q_loc.shared_ue8m0.contiguous()
    e4_g = [torch.empty_like(e4_u8) for _ in range(ws)]
    sc_g = [torch.empty_like(sc_u8) for _ in range(ws)]
    dist.all_gather(e4_g, e4_u8, group=pg)
    dist.all_gather(sc_g, sc_u8, group=pg)
    parts = [_dequant_forward_no_s4(e4_g[i], sc_g[i], q_loc, out_dtype) for i in range(ws)]
    return torch.cat(parts, dim=0).contiguous(), ws


def quantize_and_gather_split_mxfp8_weights(
    w_local: torch.Tensor,
    *,
    process_group: Any,
    base_seed: int = 0,
    step_counter: int = 1,
) -> tuple[torch.Tensor, int, int]:
    """AllGather `Shard(0)` forward weights as `(E4M3, UE8M0)` (~50% reduction vs BF16)."""
    q_loc: SplitMXFP8Tensor = quantize_split_mxfp8(
        w_local.to(dtype=torch.float32), base_seed=base_seed, step_counter=step_counter
    )
    low_b = int(
        q_loc.e4m3_data.numel() * q_loc.e4m3_data.element_size()
        + q_loc.shared_ue8m0.numel() * q_loc.shared_ue8m0.element_size()
    )
    bf16_b = int(w_local.numel() * 2)
    if not (process_group is not None and dist.is_available() and dist.is_initialized()):
        e4_u8 = q_loc.e4m3_data.contiguous().view(torch.uint8)
        return _dequant_forward_no_s4(e4_u8, q_loc.shared_ue8m0, q_loc, w_local.dtype), low_b, bf16_b
    full_w, ws = _gather_mxfp8_forward_pairs(q_loc, w_local.dtype, process_group)
    return full_w, low_b * ws, bf16_b * ws


def _compute_sharded_factors_and_upd(
    tmp_b: torch.Tensor,
    state: dict[str, torch.Tensor],
    global_shape: tuple[int, int],
    shard_rows: list[int],
    row_start: int,
    cfg: ShardedLowbitDionConfig,
    pg: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_rows, g_cols = int(global_shape[0]), int(global_shape[1])
    is_tall, is_first = (g_rows >= g_cols), (int(cfg.step_num) == 1)
    if is_first:
        q_full = _draw_ephemeral_q0(g_rows, g_cols, int(cfg.rank), tmp_b.device, int(cfg.seed) ^ DION_G_STOCK_XOR)
        q_prev = q_full if is_tall else q_full[row_start : row_start + int(tmp_b.shape[0])].contiguous()
    elif is_tall:
        q_prev = colnorm_fp32(state["R_prev"], eps=float(cfg.colnorm_eps))
    else:
        q_prev = _colnorm_sharded_rows(state["P_prev"], float(cfg.colnorm_eps), pg)
    if is_tall:
        p_cur, r_cur, q_cur = _factors_sharded_tall(tmp_b, state, q_prev, cfg, pg, shard_rows, row_start)
        return p_cur, r_cur, p_cur @ q_cur.t()
    p_cur, r_cur, q_cur_loc = _factors_sharded_wide(tmp_b, state, q_prev, cfg, pg)
    return p_cur, r_cur, q_cur_loc @ r_cur.t()


def _resolve_shard_sr_seed(
    cfg: ShardedLowbitDionConfig,
    world_size: int,
    row_start: int,
    global_shape: tuple[int, int],
    param_name: str,
) -> int:
    if int(world_size) == 1 and int(row_start) == 0:
        return int(cfg.seed)
    tag = param_name if param_name else f"dion_sharded_{global_shape[0]}x{global_shape[1]}"
    return derive_hsdp_sr_seed(int(cfg.seed), int(cfg.step_num), tag, (int(row_start),))


@torch.no_grad()
def dion_sharded_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    state: dict[str, torch.Tensor],
    *,
    global_shape: tuple[int, int],
    shard_rows: list[int],
    row_start: int,
    cfg: ShardedLowbitDionConfig,
    process_group: Any = None,
    fsdp_module: Any = None,
    param_name: str = "",
) -> float:
    """Execute one row-sharded low-bit Decoupled ZipSR-Dion step using global `p.shape`."""
    _validate_mode(cfg.distributed_dion_mode)
    validate_gamma_perp(cfg.gamma_perp)
    scaled_lr = float(cfg.lr) * math.sqrt(float(global_shape[0]) / float(global_shape[1]))
    g_f32 = g_local.detach().to(dtype=torch.float32)
    tmp_b = _build_step_buffer_bf16(
        g_f32, state["m_perp_q"], state["m_perp_e8m0"], is_first=(int(cfg.step_num) == 1), block_size=MUON_INT8_BLOCK_SIZE
    )
    p_cur, r_cur, upd_loc = _compute_sharded_factors_and_upd(
        tmp_b, state, global_shape, shard_rows, row_start, cfg, process_group
    )
    _update_residual_chunked(
        g_f32, state, p_cur, r_cur, mu=float(cfg.momentum), is_first=(int(cfg.step_num) == 1), use_triton=cfg.use_triton
    )
    ws = int(dist.get_world_size(group=process_group)) if (process_group is not None and dist.is_available() and dist.is_initialized()) else len(shard_rows)
    sr_seed = _resolve_shard_sr_seed(cfg, ws, row_start, global_shape, param_name)
    launch_muon_bf16_sr_writeback(
        p_local, upd_loc.to(dtype=p_local.dtype).contiguous(),
        lr=float(cfg.lr), eff_lr=scaled_lr, weight_decay=float(cfg.weight_decay),
        base_seed=sr_seed, step_counter=int(cfg.step_num), philox_rounds=int(cfg.philox_rounds), use_triton=cfg.use_triton,
    )
    state["P_prev"].copy_(p_cur.to(dtype=torch.bfloat16))
    state["R_prev"].copy_(r_cur.to(dtype=torch.bfloat16))
    if p_local.device.type in ("cuda", "xpu") and fsdp_module is not None:
        ev = create_device_event(p_local.device)
        ev.record()
        attach_post_optim_event(fsdp_module, ev)
    return scaled_lr


def _validate_dion_shape_and_ratio(shape: tuple[int, int], rank_ratio: float) -> tuple[int, int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError(f"shape must be a 2-tuple (rows, cols), got {shape!r}.")
    r_raw, c_raw = shape[0], shape[1]
    if isinstance(r_raw, bool) or isinstance(c_raw, bool) or not isinstance(r_raw, int) or not isinstance(c_raw, int):
        raise ValueError(f"shape dimensions must be non-bool ints, got {shape!r}.")
    rows, cols = int(r_raw), int(c_raw)
    if rows < 1 or cols < 1:
        raise ValueError(f"shape dimensions must be >= 1, got {(rows, cols)!r}.")
    return rows, cols, resolve_dion_rank(rows, cols, rank=None, rank_fraction=rank_ratio)


def estimate_dion_bytes_per_param(
    shape: tuple[int, int], rank_ratio: float = 0.125, *, block_size: int = MUON_INT8_BLOCK_SIZE,
) -> float:
    """Return closed-form total bytes per parameter (BF16 weight + low-rank factors + INT8 UE8M0 residual)."""
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be a positive non-bool int, got {block_size!r}.")
    rows, cols, rank = _validate_dion_shape_and_ratio(shape, rank_ratio)
    return float(compute_dion_trunk_bytes_per_param(rows, cols, rank, block_size=block_size)["total_bytes_per_param"])


def estimate_dion_comm_ratio(
    shape: tuple[int, int], rank_ratio: float = 0.125, *, include_gram: bool = False,
    factor_bytes: int = 4, weight_bytes: int = 2,
) -> float:
    """Return conservative low-rank factor sync bytes divided by full-matrix weight AllGather bytes."""
    if isinstance(factor_bytes, bool) or not isinstance(factor_bytes, int) or factor_bytes < 1:
        raise ValueError(f"factor_bytes must be a positive non-bool int, got {factor_bytes!r}.")
    if isinstance(weight_bytes, bool) or not isinstance(weight_bytes, int) or weight_bytes < 1:
        raise ValueError(f"weight_bytes must be a positive non-bool int, got {weight_bytes!r}.")
    rows, cols, rank = _validate_dion_shape_and_ratio(shape, rank_ratio)
    sync_bytes = int(factor_bytes) * (rows + cols) * rank + (int(factor_bytes) * rank * rank if include_gram else 0)
    return float(sync_bytes) / float(int(weight_bytes) * rows * cols)


__all__ = [
    "ShardedLowbitDionConfig",
    "VALID_DISTRIBUTED_DION_MODES",
    "dion_sharded_step",
    "estimate_dion_bytes_per_param",
    "estimate_dion_comm_ratio",
    "quantize_and_gather_split_mxfp8_weights",
]
