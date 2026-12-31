# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Graph-safe Muon helpers: triton_op launchers, zero-sync RMS LR, and state dict utilities."""
from __future__ import annotations

import copy
import math
from typing import Any

import torch

from ..core.primitives import to_signed_i64
from ..kernels.backend import triton, triton_launch_kwargs
from ..kernels.shell_helpers import _wrap_launch


def cast_muon_groups_bf16(groups: list[dict[str, Any]]) -> None:
    for mg in groups:
        for p in mg["params"]:
            if p.is_floating_point() and p.dtype != torch.bfloat16:
                p.data = p.data.to(dtype=torch.bfloat16)


def clone_state_dict_entry(st: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)) for k, v in st.items()}


def remap_groups_with_ids(groups: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[int, int]]:
    out_groups: list[dict[str, Any]] = []
    id_map: dict[int, int] = {}
    nxt = 0
    for g in groups:
        g_ids: list[int] = []
        for p in g["params"]:
            if id(p) not in id_map:
                id_map[id(p)] = nxt
                nxt += 1
            g_ids.append(id_map[id(p)])
        out_groups.append({**{k: copy.deepcopy(v) for k, v in g.items() if k != "params"}, "params": g_ids})
    return out_groups, id_map


def resolve_rms_matched_eff_lr_device(
    lr: float,
    rows: int,
    cols: int,
    rms_t: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync device-tensor counterpart of `_resolve_rms_matched_eff_lr` (no `.item()`)."""
    rms_f = rms_t.to(dtype=torch.float32)
    ratio = float(max(rows, cols)) / float(max(1, min(rows, cols)))
    scale = (0.2 * math.sqrt(ratio)) / rms_f.clamp_min(1e-8)
    return torch.where(rms_f <= 1e-8, torch.zeros_like(scale), float(lr) * scale)


@torch.no_grad()
def step_muon_moe3d_capturable_masked(
    weight_3d: torch.Tensor,
    grad_3d: torch.Tensor,
    momentum_3d: torch.Tensor,
    active_mask: torch.Tensor | None = None,
    *,
    lr_t: torch.Tensor | float,
    wd_t: torch.Tensor | float = 0.0,
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
) -> torch.Tensor:
    """Zero-sync static-grid 3D MoE Muon step delegating to `step_grouped_moe3d_polar_masked`."""
    from .moe_grouped import step_grouped_moe3d_polar_masked

    return step_grouped_moe3d_polar_masked(
        weight_3d, grad_3d, momentum_3d, active_mask,
        lr_t=lr_t, wd_t=wd_t, beta=beta, nesterov=nesterov, ns_steps=ns_steps,
    )


def launch_prepare_triton_kernel(
    kernel_fn: Any,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    out_bf16: torch.Tensor,
    beta: float,
    nesterov: bool,
    is_first: bool,
    is_e8m0: bool,
    block_c: int,
    nv_noftz_ptx: bool = False,
    num_warps: int | None = None,
    num_stages: int | None = None,
    grf_mode: str | None = None,
) -> None:
    """Graph-safe Triton launch helper for INT8 Muon momentum prepare (zero `.item()`)."""
    rows, cols = int(g.shape[0]), int(g.shape[1])
    n_blk = (cols + block_c - 1) // block_c
    lk = triton_launch_kwargs(
        g.device, num_warps=num_warps, num_stages=num_stages,
        grf_mode=grf_mode, kernel_fn=kernel_fn, debug=False,
    )
    _wrap_launch(kernel_fn)[(rows, n_blk)](
        g, m_q, m_scale, out_bf16, rows, cols, n_blk,
        float(beta), 1.0 - float(beta),
        IS_FIRST=bool(is_first), NESTEROV=bool(nesterov),
        IS_E8M0=bool(is_e8m0), BLOCK_C=block_c, NV_NOFTZ_PTX=bool(nv_noftz_ptx), debug=False, **lk,
    )


def launch_wb_triton_kernel(
    kernel_fn: Any,
    p: torch.Tensor,
    ortho: torch.Tensor,
    eff_decay: float,
    eff_lr: float,
    base_seed: int,
    step_lo: int,
    step_hi: int,
    philox_rounds: int,
    use_cwd: bool,
    num_warps: int | None = None,
    num_stages: int | None = None,
    grf_mode: str | None = None,
) -> None:
    """Graph-safe Triton launch helper for standard Philox-7 BF16 SR writeback."""
    numel = int(p.numel())
    n_blocks = triton.cdiv(numel, 256)
    lk = triton_launch_kwargs(
        p.device, num_warps=num_warps, num_stages=num_stages,
        grf_mode=grf_mode, kernel_fn=kernel_fn, debug=False,
    )
    _wrap_launch(kernel_fn)[(n_blocks,)](
        p, ortho, numel, float(eff_decay), float(eff_lr),
        to_signed_i64(int(base_seed)), int(step_lo), int(step_hi),
        N_ROUNDS=int(philox_rounds), BLOCK=256, EPILOGUE=0, DELTA_MODE=0,
        USE_CWD=bool(use_cwd), HAS_W_SQ_SUM=False, DETERMINISTIC_NORM=False,
        HAS_EFF_LR_PTR=False, debug=False, **lk,
    )


def resolve_w_sq_target(
    n_blocks: int,
    dev: torch.device,
    w_sq_sum_buf: torch.Tensor | None,
    deterministic_norm: bool | None,
    w_sq_scratch: torch.Tensor | None,
) -> tuple[bool, bool, torch.Tensor | None, torch.Tensor | None]:
    has_wsq = w_sq_sum_buf is not None
    det_norm = bool(torch.are_deterministic_algorithms_enabled() if deterministic_norm is None else deterministic_norm) if has_wsq else False
    scratch = (w_sq_scratch[:n_blocks] if (w_sq_scratch is not None and w_sq_scratch.numel() >= n_blocks) else torch.empty((n_blocks,), dtype=torch.float32, device=dev)) if det_norm else None
    return has_wsq, det_norm, scratch, (scratch if det_norm else w_sq_sum_buf)


def build_wb_delta_kwargs(ep: int, db: Any | None) -> dict[str, Any]:
    if ep != 4 or db is None:
        return {}
    return {
        "delta_idx_ptr": db.idx_i32, "delta_val_ptr": db.val_u16,
        "delta_cursor_ptr": db.cursor_i32, "delta_ovf_ptr": db.overflow_i32,
        "delta_max_entries": int(db.max_entries), "delta_cnt_b_ptr": db.cnt_b_u8,
        "delta_e_base": int(db.e_base),
    }


def compute_muon_trunk_bytes_per_param(
    rows: int,
    cols: int,
    *,
    muon_momentum_mode: str = "int8_block128",
    muon_weight_mode: str = "bf16_sr",
    muon_scale_dtype: str = "fp32",
    block_size: int = 128,
) -> float:
    """Analytical persistent bytes/param for a 2D Muon trunk tensor."""
    numel = max(1, int(rows) * int(cols))
    w_bytes = numel * (2 if muon_weight_mode == "bf16_sr" else 4)
    if muon_momentum_mode == "fp32":
        m_bytes = numel * 4
    elif muon_momentum_mode == "int8_block128":
        n_blk = math.ceil(int(cols) / int(block_size))
        s_elem = 1 if muon_scale_dtype == "e8m0" else 4
        m_bytes = numel * 1 + int(rows) * n_blk * s_elem
    else:
        raise ValueError(f"Unsupported muon_momentum_mode={muon_momentum_mode!r}")
    return float(w_bytes + m_bytes) / float(numel)


__all__ = [
    "build_wb_delta_kwargs",
    "cast_muon_groups_bf16",
    "clone_state_dict_entry",
    "compute_muon_trunk_bytes_per_param",
    "launch_prepare_triton_kernel",
    "launch_wb_triton_kernel",
    "remap_groups_with_ids",
    "resolve_rms_matched_eff_lr_device",
    "resolve_w_sq_target",
    "step_muon_moe3d_capturable_masked",
]
