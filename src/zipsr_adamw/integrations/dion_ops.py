# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Decoupled ZipSR-Dion (ColNorm) low-rank ops, validation guards, and interop helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn

from ..core.grouping_policy import is_moe_router_2d_param, is_moe_router_param_name
from ..core.primitives import (
    is_dtensor,
    is_shard_placement,
    unwrap_local,
    validate_fsdp2_global_offset_layout,
)
from ..grouping import DEFAULT_EXEMPT_CAUTIOUS_PATTERNS, split_zipsr_param_groups
from .muon_int8_triton import (
    MUON_INT8_BLOCK_SIZE,
    decode_e8m0_to_f32,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8_prepare,
)
from .muon_ops import (
    _collect_structural_muon_exclusions,
    _is_hard_muon_excluded_name,
    _is_muon_excluded_name,
)

DION_SCHEMA_VERSION: int = 1
DION_EXACT_STATE_KEYS: tuple[str, ...] = ("P_prev", "R_prev", "m_perp_e8m0", "m_perp_q")
DION_G_STOCK_XOR: int = 0x51A0E0B
EXTERNAL_PEER_SLOT_PENDING: str = "[PENDING_PUBLIC_EXTERNAL_BENCH]"
DION_INTEROP_SCHEMA_VERSION: str = "zipsr_dion_bench_interop_v1"
_DION_DEFAULT_ROW_CHUNK: int = 256


def validate_gamma_perp(gamma_perp: float) -> float:
    """Enforce NEG-DION-01: orthogonal residual damping `gamma_perp` must be strictly float 1.0."""
    if isinstance(gamma_perp, bool):
        raise ValueError(f"NEG-DION-01 (NEG_DION_01_GAMMA_PERP_LOCK): gamma_perp must be float 1.0, got bool {gamma_perp!r}.")
    try:
        val = float(gamma_perp)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"NEG-DION-01 (NEG_DION_01_GAMMA_PERP_LOCK): invalid gamma_perp={gamma_perp!r}.") from exc
    if not math.isfinite(val) or val != 1.0:
        raise ValueError(
            f"NEG-DION-01 (NEG_DION_01_GAMMA_PERP_LOCK): orthogonal residual damping gamma_perp={gamma_perp!r} is forbidden; "
            "only undamped gamma_perp == 1.0 is permitted."
        )
    return 1.0


def validate_colnorm_eps(colnorm_eps: float) -> float:
    """Validate positive finite FP32 ColNorm clamp epsilon."""
    if isinstance(colnorm_eps, bool):
        raise ValueError(f"colnorm_eps must be a positive float, got bool {colnorm_eps!r}.")
    val = float(colnorm_eps)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"colnorm_eps must be finite and > 0.0, got {colnorm_eps!r}.")
    return val


def resolve_dion_rank(
    rows: int,
    cols: int,
    *,
    rank: int | None = None,
    rank_fraction: float | None = 0.125,
) -> int:
    """Resolve effective Dion rank `r`; explicit `rank` takes precedence over `rank_fraction`."""
    min_dim = min(int(rows), int(cols))
    if min_dim < 1:
        raise ValueError(f"Dion 2D parameter dimensions must be >= 1, got {(rows, cols)}.")
    if rank is not None:
        if isinstance(rank, bool) or not isinstance(rank, int):
            raise ValueError(f"rank must be an int (non-bool), got {rank!r}.")
        if rank < 1 or rank > min_dim:
            raise ValueError(f"rank={rank} outside valid range [1, {min_dim}] for {(rows, cols)}.")
        return int(rank)
    if rank_fraction is None or isinstance(rank_fraction, bool):
        raise ValueError(f"rank_fraction must be a float in (0, 1], got {rank_fraction!r}.")
    frac = float(rank_fraction)
    if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
        raise ValueError(f"rank_fraction={rank_fraction!r} must lie in (0, 1].")
    return max(1, min(min_dim, int(math.ceil(frac * float(min_dim)))))


def assert_non_sharded_dion_param(param: torch.Tensor, name: str = "") -> None:
    """Fail-closed on sharded FSDP2/DTensor 2D parameters without explicit distributed Dion mode."""
    pls = getattr(param, "placements", ())
    if is_dtensor(param) and any(is_shard_placement(pl) for pl in pls):
        raise ValueError(
            f"Sharded DTensor parameter {name!r} (placements={pls!r}) is not "
            "supported by default Decoupled ZipSR-Dion without an explicit distributed_dion_mode."
        )


def validate_dion_block_offset(
    tensor: torch.Tensor,
    global_elem_offset: int,
    *,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> int:
    """Validate contiguity and Block-128 offset alignment, returning `global_elem_offset // 128`."""
    validate_fsdp2_global_offset_layout(tensor, global_elem_offset, block_size=block_size)
    return int(global_elem_offset) // int(block_size)


def _iter_group_params(item: Any) -> list[torch.Tensor]:
    groups = getattr(item, "param_groups", item)
    out: list[torch.Tensor] = []
    for grp in groups:
        params = grp["params"] if isinstance(grp, dict) else grp
        out.extend(params)
    return out


def assert_disjoint_optimizer_params(*items: Any) -> None:
    """Raise `ValueError` if any `nn.Parameter` (`id(p)`) appears in more than one optimizer/group."""
    seen: dict[int, int] = {}
    for owner_idx, item in enumerate(items):
        for p in _iter_group_params(item):
            pid = id(p)
            if pid in seen:
                raise ValueError(
                    f"Parameter overlap detected between optimizer/group {seen[pid]} and "
                    f"{owner_idx} (param shape={tuple(p.shape)})."
                )
            seen[pid] = owner_idx


def _is_dion_excluded_param(
    names: Sequence[str],
    param: torch.Tensor,
    pats: tuple[str, ...],
) -> bool:
    for nm in names:
        if _is_hard_muon_excluded_name(nm, param) or _is_muon_excluded_name(nm, pats):
            return True
        if is_moe_router_param_name(nm) or is_moe_router_2d_param(nm, unwrap_local(param)):
            return True
    return False


def _collect_dion_param_aliases(
    model: nn.Module,
) -> tuple[dict[int, list[str]], dict[int, nn.Parameter]]:
    alias_names: dict[int, list[str]] = {}
    param_by_id: dict[int, nn.Parameter] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        pid = id(p)
        alias_names.setdefault(pid, []).append(name)
        param_by_id.setdefault(pid, p)
    return alias_names, param_by_id


def _partition_dion_candidates(
    alias_names: dict[int, list[str]],
    param_by_id: dict[int, nn.Parameter],
    excluded_ids: set[int],
    pats: tuple[str, ...],
) -> tuple[list[nn.Parameter], list[str], set[int]]:
    dion_params: list[nn.Parameter] = []
    dion_names: list[str] = []
    dion_ids: set[int] = set()
    for pid, p in param_by_id.items():
        if pid in excluded_ids or not p.is_floating_point():
            continue
        if unwrap_local(p).ndim != 2:
            continue
        names_for_p = alias_names[pid]
        if _is_dion_excluded_param(names_for_p, p, pats):
            continue
        assert_non_sharded_dion_param(p, names_for_p[0])
        dion_params.append(p)
        dion_names.append(names_for_p[0])
        dion_ids.add(pid)
    return dion_params, dion_names, dion_ids


def _filter_aux_groups(
    groups: list[dict[str, Any]],
    dion_ids: set[int],
) -> list[dict[str, Any]]:
    aux_groups: list[dict[str, Any]] = []
    for grp in groups:
        pairs = [
            (p, nm)
            for p, nm in zip(grp["params"], grp["param_names"], strict=True)
            if id(p) not in dion_ids
        ]
        if not pairs:
            continue
        g_out = dict(grp)
        g_out["params"] = [p for p, _nm in pairs]
        g_out["param_names"] = [nm for _p, nm in pairs]
        g_out["is_dion"] = False
        aux_groups.append(g_out)
    return aux_groups


def _build_dion_group(
    model: nn.Module,
    excluded_ids: set[int],
    pats: tuple[str, ...],
    group_meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[int]]:
    alias_names, param_by_id = _collect_dion_param_aliases(model)
    dion_params, dion_names, dion_ids = _partition_dion_candidates(
        alias_names, param_by_id, excluded_ids, pats
    )
    if not dion_params:
        return [], dion_ids
    return [{"params": dion_params, "param_names": dion_names, **group_meta}], dion_ids


def split_dion_and_zipsr_param_groups(
    model: nn.Module,
    *,
    dion_lr: float = 0.01,
    aux_lr: float = 3e-4,
    weight_decay: float = 0.01,
    aux_weight_decay: float | None = None,
    momentum: float = 0.95,
    rank_fraction: float | None = 0.125,
    rank: int | None = None,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    promote_embeddings: bool = True,
    promote_norms: bool = True,
    promote_dtypes: bool = True,
    exempt_patterns: Sequence[str] = DEFAULT_EXEMPT_CAUTIOUS_PATTERNS,
    emb_state_mode: str = "4bit",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int], set[int]]:
    """Partition `model` into disjoint `(dion_groups, zipsr_aux_groups, emb_ids, norm_ids)`."""
    q_groups, f_groups, emb_ids, norm_ids = split_zipsr_param_groups(
        model, lr=float(aux_lr),
        weight_decay=float(weight_decay if aux_weight_decay is None else aux_weight_decay),
        betas=betas, eps=float(eps), promote_embeddings=promote_embeddings,
        promote_norms=promote_norms, promote_dtypes=promote_dtypes,
        emb_state_mode=emb_state_mode, exempt_cautious_patterns=tuple(exempt_patterns),
    )
    group_meta = {
        "lr": float(dion_lr), "weight_decay": float(weight_decay), "momentum": float(momentum),
        "rank_fraction": rank_fraction, "rank": rank, "step": 0, "is_dion": True,
    }
    dion_groups, dion_ids = _build_dion_group(
        model, emb_ids | norm_ids | _collect_structural_muon_exclusions(model),
        tuple(exempt_patterns), group_meta,
    )
    aux_groups = _filter_aux_groups(q_groups + f_groups, dion_ids)
    assert_disjoint_optimizer_params(dion_groups, aux_groups)
    return dion_groups, aux_groups, emb_ids, norm_ids


def colnorm_fp32(mat: torch.Tensor, *, eps: float = 1e-8, capturable: bool = False) -> torch.Tensor:
    """Normalize columns of a 2D matrix in FP32 with `clamp_min(eps)` and optional finiteness guard."""
    safe_eps = validate_colnorm_eps(eps)
    mat_f32 = mat.to(dtype=torch.float32)
    col_norm = torch.linalg.vector_norm(mat_f32, dim=0, keepdim=True)
    out = mat_f32 / col_norm.clamp_min(safe_eps)
    if not capturable and not bool(torch.isfinite(out).all().item()):
        raise FloatingPointError("Non-finite value produced by FP32 ColNorm.")
    return out


def qr_canonical_fp32(mat: torch.Tensor, *, capturable: bool = False) -> torch.Tensor:
    """Reduced FP32 QR with sign-canonicalized columns (`diag(R) >= 0`)."""
    q, r = torch.linalg.qr(mat.to(dtype=torch.float32), mode="reduced")
    sgn = torch.where(torch.diagonal(r) < 0.0, -1.0, 1.0)
    out = q * sgn.unsqueeze(0)
    if not capturable and not bool(torch.isfinite(out).all().item()):
        raise FloatingPointError("Non-finite value produced by canonical FP32 QR.")
    return out


def init_dion_param_state(
    p_loc: torch.Tensor,
    rank: int,
    *,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> dict[str, torch.Tensor]:
    """Allocate strictly 4 persistent tensors (`P_prev`, `R_prev`, `m_perp_e8m0`, `m_perp_q`)."""
    rows, cols = int(p_loc.shape[0]), int(p_loc.shape[1])
    n_blk = (cols + int(block_size) - 1) // int(block_size)
    return {
        "P_prev": torch.zeros((rows, rank), dtype=torch.bfloat16, device=p_loc.device),
        "R_prev": torch.zeros((cols, rank), dtype=torch.bfloat16, device=p_loc.device),
        "m_perp_e8m0": torch.full((rows, n_blk), 127, dtype=torch.uint8, device=p_loc.device),
        "m_perp_q": torch.zeros((rows, cols), dtype=torch.int8, device=p_loc.device),
    }


def dequant_m_perp_block(
    m_q: torch.Tensor,
    m_e8m0: torch.Tensor,
    *,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Dequantize row-wise block-128 `INT8` + `UE8M0` residual slice to FP32."""
    rows, cols = int(m_q.shape[0]), int(m_q.shape[1])
    n_blk = int(m_e8m0.shape[1])
    pad = n_blk * int(block_size) - cols
    mq_f = m_q.to(dtype=torch.float32)
    mq_pad = torch.nn.functional.pad(mq_f, (0, pad)) if pad > 0 else mq_f
    s_f32 = decode_e8m0_to_f32(m_e8m0).to(device=m_q.device, dtype=torch.float32)
    out = mq_pad.view(rows, n_blk, int(block_size)) * s_f32.view(rows, n_blk, 1)
    return out.reshape(rows, n_blk * int(block_size))[:, :cols]


def _build_step_buffer_bf16(
    g_f32: torch.Tensor,
    m_q: torch.Tensor,
    m_e8m0: torch.Tensor,
    *,
    is_first: bool,
    block_size: int,
) -> torch.Tensor:
    if is_first:
        return g_f32.to(dtype=torch.bfloat16)
    m_prev = dequant_m_perp_block(m_q, m_e8m0, block_size=block_size)
    return (m_prev + g_f32).to(dtype=torch.bfloat16)


def _draw_ephemeral_q0(
    rows: int,
    cols: int,
    rank: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    raw = torch.randn((min(rows, cols), rank), dtype=torch.float32, device=device, generator=gen)
    return qr_canonical_fp32(raw).to(dtype=torch.bfloat16).to(dtype=torch.float32)


def _compute_factors_tall(
    tmp_b: torch.Tensor,
    p_prev: torch.Tensor,
    r_prev: torch.Tensor,
    q_prev: torch.Tensor,
    *,
    mu: float,
    is_first: bool,
    colnorm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_first:
        y_t = (tmp_b @ q_prev.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
        p_cur = qr_canonical_fp32(y_t)
        r_cur = (tmp_b.t() @ p_cur.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
    else:
        pp_f, rp_f = p_prev.to(dtype=torch.float32), r_prev.to(dtype=torch.float32)
        y_t = mu * (pp_f @ (rp_f.t() @ q_prev)) + (tmp_b @ q_prev.to(dtype=torch.bfloat16)).float()
        p_cur = qr_canonical_fp32(y_t)
        r_cur = mu * (rp_f @ (pp_f.t() @ p_cur)) + (tmp_b.t() @ p_cur.to(dtype=torch.bfloat16)).float()
    q_cur = colnorm_fp32(r_cur.to(dtype=torch.bfloat16), eps=colnorm_eps)
    return p_cur, r_cur, q_cur


def _compute_factors_wide(
    tmp_b: torch.Tensor,
    p_prev: torch.Tensor,
    r_prev: torch.Tensor,
    q_prev: torch.Tensor,
    *,
    mu: float,
    is_first: bool,
    colnorm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_first:
        y_t = (tmp_b.t() @ q_prev.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
        r_cur = qr_canonical_fp32(y_t)
        p_cur = (tmp_b @ r_cur.to(dtype=torch.bfloat16)).to(dtype=torch.float32)
    else:
        pp_f, rp_f = p_prev.to(dtype=torch.float32), r_prev.to(dtype=torch.float32)
        y_t = mu * (rp_f @ (pp_f.t() @ q_prev)) + (tmp_b.t() @ q_prev.to(dtype=torch.bfloat16)).float()
        r_cur = qr_canonical_fp32(y_t)
        p_cur = mu * (pp_f @ (rp_f.t() @ r_cur)) + (tmp_b @ r_cur.to(dtype=torch.bfloat16)).float()
    q_cur = colnorm_fp32(p_cur.to(dtype=torch.bfloat16), eps=colnorm_eps)
    return p_cur, r_cur, q_cur


def _quant_residual_row_chunk(
    g_sl: torch.Tensor,
    mq_sl: torch.Tensor,
    e8_sl: torch.Tensor,
    p_cur_sl: torch.Tensor,
    rt_t: torch.Tensor,
    prev_term: torch.Tensor | None,
    use_triton: bool,
) -> None:
    if prev_term is None:
        m_new = g_sl - (p_cur_sl @ rt_t)
    else:
        m_prev = dequant_m_perp_block(mq_sl, e8_sl, block_size=MUON_INT8_BLOCK_SIZE)
        m_new = (prev_term + m_prev) + g_sl - (p_cur_sl @ rt_t)
    scratch = torch.empty(m_new.shape, dtype=torch.bfloat16, device=m_new.device)
    launch_muon_int8_prepare(
        m_new, mq_sl, e8_sl, scratch,
        beta=0.0, nesterov=False, is_first=True, scale_dtype="e8m0", use_triton=use_triton,
    )


def _update_residual_chunked(
    g_f32: torch.Tensor,
    state: dict[str, torch.Tensor],
    p_cur: torch.Tensor,
    r_cur: torch.Tensor,
    *,
    mu: float,
    is_first: bool,
    use_triton: bool,
) -> None:
    rows = int(g_f32.shape[0])
    pp_f = state["P_prev"].to(dtype=torch.float32) if not is_first else None
    rp_t = state["R_prev"].to(dtype=torch.float32).t() if not is_first else None
    rt_t = r_cur.t()
    for r0 in range(0, rows, _DION_DEFAULT_ROW_CHUNK):
        r1 = min(r0 + _DION_DEFAULT_ROW_CHUNK, rows)
        prev_term = None if (pp_f is None or rp_t is None) else (mu * (pp_f[r0:r1] @ rp_t))
        _quant_residual_row_chunk(
            g_f32[r0:r1], state["m_perp_q"][r0:r1], state["m_perp_e8m0"][r0:r1],
            p_cur[r0:r1], rt_t, prev_term, use_triton,
        )


def _step_factors_and_q(
    g_f32: torch.Tensor,
    state: dict[str, torch.Tensor],
    *,
    rank: int,
    step_num: int,
    seed: int,
    momentum: float,
    colnorm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    rows, cols = int(g_f32.shape[0]), int(g_f32.shape[1])
    is_first, is_tall = (int(step_num) == 1), (rows >= cols)
    tmp_b = _build_step_buffer_bf16(
        g_f32, state["m_perp_q"], state["m_perp_e8m0"], is_first=is_first, block_size=MUON_INT8_BLOCK_SIZE
    )
    q_prev = (
        _draw_ephemeral_q0(rows, cols, rank, g_f32.device, int(seed) ^ DION_G_STOCK_XOR)
        if is_first
        else colnorm_fp32(state["R_prev"] if is_tall else state["P_prev"], eps=colnorm_eps)
    )
    fn = _compute_factors_tall if is_tall else _compute_factors_wide
    p_cur, r_cur, q_cur = fn(
        tmp_b, state["P_prev"], state["R_prev"], q_prev,
        mu=float(momentum), is_first=is_first, colnorm_eps=colnorm_eps,
    )
    return p_cur, r_cur, q_cur, is_tall


def dion_step_single_tensor(
    p_loc: torch.Tensor,
    g_loc: torch.Tensor,
    state: dict[str, torch.Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    rank: int,
    step_num: int,
    seed: int,
    philox_rounds: int,
    colnorm_eps: float,
    gamma_perp: float = 1.0,
    use_triton: bool = True,
    global_elem_offset: int = 0,
) -> None:
    """Execute one undamped Decoupled ZipSR-Dion ColNorm step using hardened Muon Triton kernels."""
    validate_gamma_perp(gamma_perp)
    validate_dion_block_offset(p_loc, global_elem_offset, block_size=MUON_INT8_BLOCK_SIZE)
    g_f32 = g_loc.detach().to(dtype=torch.float32)
    p_cur, r_cur, q_cur, is_tall = _step_factors_and_q(
        g_f32, state, rank=rank, step_num=step_num, seed=seed, momentum=momentum, colnorm_eps=colnorm_eps
    )
    _update_residual_chunked(
        g_f32, state, p_cur, r_cur, mu=float(momentum), is_first=(int(step_num) == 1), use_triton=use_triton
    )
    upd_mat = (p_cur @ q_cur.t()) if is_tall else (q_cur @ r_cur.t())
    scaled_lr = float(lr) * math.sqrt(float(p_loc.shape[0]) / float(p_loc.shape[1]))
    launch_muon_bf16_sr_writeback(
        p_loc, upd_mat.to(dtype=p_loc.dtype).contiguous(),
        lr=float(lr), eff_lr=scaled_lr, weight_decay=float(weight_decay),
        base_seed=int(seed), step_counter=int(step_num), philox_rounds=int(philox_rounds), use_triton=use_triton,
    )
    state["P_prev"].copy_(p_cur.to(dtype=torch.bfloat16))
    state["R_prev"].copy_(r_cur.to(dtype=torch.bfloat16))


def lowrank_frobenius_norm_fp32_tensor(p_mat: torch.Tensor, r_mat: torch.Tensor) -> torch.Tensor:
    """Device-resident `||P R^T||_F` in FP32 with zero `.item()` host sync."""
    p_f = p_mat.detach().to(dtype=torch.float32)
    r_f = r_mat.detach().to(dtype=torch.float32)
    tr_val = ((p_f.t() @ p_f) * (r_f.t() @ r_f)).sum(dtype=torch.float32)
    return torch.sqrt(tr_val.clamp_min(0.0))


def lowrank_frobenius_norm_fp32(p_mat: torch.Tensor, r_mat: torch.Tensor) -> float:
    """Compute `||P R^T||_F` in FP32 via `sqrt(max(tr((P^T P)(R^T R)), 0.0))` (O(r^2) memory)."""
    return float(lowrank_frobenius_norm_fp32_tensor(p_mat, r_mat).item())


def compute_dion_rho_perp(
    p_mat: torch.Tensor,
    r_mat: torch.Tensor,
    m_perp_q: torch.Tensor,
    m_perp_e8m0: torch.Tensor,
    *,
    block_size: int = MUON_INT8_BLOCK_SIZE,
    eps: float = 1e-12,
) -> float:
    """Compute standardized orthogonal residual ratio `rho_perp` without dense `m x n` temporaries."""
    lr_norm = lowrank_frobenius_norm_fp32(p_mat, r_mat)
    sq_sum = 0.0
    rows = int(m_perp_q.shape[0])
    for r0 in range(0, rows, _DION_DEFAULT_ROW_CHUNK):
        r1 = min(r0 + _DION_DEFAULT_ROW_CHUNK, rows)
        blk = dequant_m_perp_block(m_perp_q[r0:r1], m_perp_e8m0[r0:r1], block_size=block_size)
        sq_sum += float(blk.square().sum(dtype=torch.float32).item())
    m_norm = math.sqrt(max(sq_sum, 0.0))
    return m_norm / (lr_norm + m_norm + float(eps))


def compute_dion_trunk_bytes_per_param(
    rows: int,
    cols: int,
    rank: int,
    *,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> dict[str, int | float]:
    """Closed-form persistent byte ledger for one 2D Decoupled ZipSR-Dion tensor."""
    numel = max(1, int(rows) * int(cols))
    e8_bytes = int(rows) * ((int(cols) + int(block_size) - 1) // int(block_size))
    opt_bytes = 2 * (int(rows) + int(cols)) * int(rank) + numel + e8_bytes
    total_bytes = 2 * numel + opt_bytes
    return {
        "w_bytes": 2 * numel,
        "p_prev_bytes": 2 * int(rows) * int(rank),
        "r_prev_bytes": 2 * int(cols) * int(rank),
        "m_perp_q_bytes": numel,
        "m_perp_e8m0_bytes": e8_bytes,
        "opt_bytes": opt_bytes,
        "total_bytes": total_bytes,
        "opt_bytes_per_param": float(opt_bytes) / float(numel),
        "total_bytes_per_param": float(total_bytes) / float(numel),
        "fp32_master_bytes": 0,
        "transient_q_cache_bytes": 0,
    }


def build_dion_bench_interop_record(
    *,
    implementation_id: str,
    run_metadata: dict[str, Any],
    rho_perp_telemetry: dict[str, Any],
    memory_ledger: dict[str, Any],
    same_machine_throughput: dict[str, Any],
    bitexact_and_kernel_audit: dict[str, Any],
    external_peer_slot: str = EXTERNAL_PEER_SLOT_PENDING,
) -> dict[str, Any]:
    """Build a schema-validated `zipsr_dion_bench_interop_v1` JSON-serializable record."""
    if external_peer_slot != EXTERNAL_PEER_SLOT_PENDING:
        raise ValueError(
            f"external_peer_slot is locked to {EXTERNAL_PEER_SLOT_PENDING!r} until public peer release."
        )
    return {
        "schema_version": DION_INTEROP_SCHEMA_VERSION,
        "implementation_id": str(implementation_id),
        "external_peer_slot": EXTERNAL_PEER_SLOT_PENDING,
        "run_metadata": dict(run_metadata),
        "rho_perp_telemetry": dict(rho_perp_telemetry),
        "memory_ledger": dict(memory_ledger),
        "same_machine_throughput": dict(same_machine_throughput),
        "bitexact_and_kernel_audit": dict(bitexact_and_kernel_audit),
    }
