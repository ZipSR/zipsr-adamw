# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unified O(1) float64 `cum_log_wd` & `uint32 last_step` lazy slot decay (`U2`).

Supports 3D/4D grouped MoE experts `[E, ...]` and 2D external memory tables `[N_slots, D]`
(e.g. sparse embedding/Engram tables) across `ZipSRAdamW`, `MuonWithZipSRAux`, and
`ZipSRDionWithAux` (delegated via `aux_optimizer`).

Muon note: `inactive_wd_only` is NOT mathematically equivalent to dense Muon, because
polar orthogonalization is positively homogeneous (`Polar(a*M) == Polar(M)` for `a > 0`).
"""
from __future__ import annotations

import math
from array import array
from typing import Any

import torch

from ..quant import DEFAULT_PHILOX_ROUNDS, bf16_half_ulp_f32, fp32_to_bf16_sr_u16, pack_kahan_i8_rtn, philox4x32
from .primitives import unwrap_local

VALID_COLD_WD_POLICIES: tuple[str, ...] = ("lazy_exact", "skip")
VALID_ADAMW_LAZY_POLICIES: tuple[str, ...] = ("momentum_decay_only", "inertial_coast")
VALID_MUON_LAZY_MODES: tuple[str, ...] = ("inactive_wd_only",)
_I32_MAX: int = (1 << 31) - 1
_DEFAULT_UNDERFLOW_EPS: float = 1e-9


def validate_cold_wd_policy(policy: str) -> str:
    val = str(policy).strip().lower()
    if val not in VALID_COLD_WD_POLICIES:
        raise ValueError(f"Unsupported cold_wd_policy={policy!r}; expected {VALID_COLD_WD_POLICIES}")
    return val


def validate_adamw_lazy_policy(policy: str) -> str:
    val = str(policy).strip().lower()
    if val not in VALID_ADAMW_LAZY_POLICIES:
        raise ValueError(f"Unsupported adamw lazy policy={policy!r}; expected {VALID_ADAMW_LAZY_POLICIES}")
    return val


def validate_muon_lazy_mode(mode: str) -> str:
    val = str(mode).strip().lower()
    if val not in VALID_MUON_LAZY_MODES:
        raise ValueError(
            f"Unsupported lazy_muon_mode={mode!r}; expected {VALID_MUON_LAZY_MODES} "
            "(sparse lazy Muon is not equivalent to dense Muon)."
        )
    return val


def normalize_active_expert_mask(mask_or_counts: torch.Tensor, n_slots: int, device: torch.device) -> torch.Tensor:
    """Normalize bool mask, uint8 mask, or `tokens_per_expert` counts to `[n_slots]` `uint8`."""
    if mask_or_counts.numel() != int(n_slots):
        raise ValueError(f"active_expert_mask length mismatch: got {mask_or_counts.numel()}, expected {n_slots}")
    return (mask_or_counts > 0).to(device=device, dtype=torch.uint8).reshape(int(n_slots))


def compute_step_log_decay(lr_f: float, wd: float) -> float:
    """Return `log(1 - lr_f * wd)` using `log1p` (0.0 when inactive)."""
    prod = float(lr_f) * float(wd)
    return 0.0 if prod == 0.0 else (math.log1p(-prod) if prod < 1.0 else math.log(1e-30))


def apply_lazy_wd_to_row(
    p_row: torch.Tensor,
    factor: float,
    kahan_row: torch.Tensor | None = None,
    *,
    sr_seed: int = 0,
    step_counter: int = 0,
    elem_offset: int = 0,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
) -> None:
    """Multiply a single weight slot row by `factor` in FP32 with Kahan residual or BF16 Philox SR."""
    if kahan_row is not None and p_row.dtype == torch.bfloat16:
        wf, kp = p_row.to(dtype=torch.float32), kahan_row.to(dtype=torch.float32)
        w_eff = (wf + (kp * (1.0 / 127.0)) * bf16_half_ulp_f32(wf)) * factor
        w_bf = w_eff.to(dtype=torch.bfloat16)
        w_bf_f = w_bf.to(dtype=torch.float32)
        kahan_row.copy_(pack_kahan_i8_rtn(w_eff - w_bf_f, bf16_half_ulp_f32(w_bf_f)))
        p_row.copy_(w_bf)
        return
    if p_row.dtype == torch.bfloat16:
        w_ideal = p_row.to(dtype=torch.float32) * factor
        n_el = int(w_ideal.numel())
        if n_el == 0:
            return
        pair_offs = torch.arange((n_el + 1) // 2, device=w_ideal.device, dtype=torch.int64) + (int(elem_offset) // 2)
        r0 = philox4x32(int(sr_seed), pair_offs, step_counter=int(step_counter), n_rounds=int(philox_rounds))[0]
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        p_row.copy_(fp32_to_bf16_sr_u16(w_ideal, r16))
        return
    p_row.copy_((p_row.to(dtype=torch.float32) * factor).to(dtype=p_row.dtype))


_apply_lazy_wd_to_row = apply_lazy_wd_to_row


class LazyDecaySchedule:
    """Exact `float64` prefix sum `L[t] = sum_{i<=t} log1p(-lr_i * wd)` for O(1) catch-up."""

    def __init__(self, *, keep_lrs: bool = False) -> None:
        self._cum_log_wd: array[float] = array("d", (0.0,))
        self.keep_lrs: bool = bool(keep_lrs)
        self._lrs: list[float] = [0.0] if self.keep_lrs else []

    @property
    def step(self) -> int:
        return len(self._cum_log_wd) - 1

    @property
    def cum_log_wd(self) -> array[float]:
        return self._cum_log_wd

    def advance(self, lr: float, wd: float) -> int:
        """Append one optimization step; fail closed if `lr * wd` is outside `[0, 1)`."""
        lr_f, wd_f = float(lr), float(wd)
        if not math.isfinite(lr_f) or not math.isfinite(wd_f) or lr_f < 0.0 or wd_f < 0.0:
            raise ValueError(f"LazyDecaySchedule requires finite non-negative lr/wd, got lr={lr!r}, wd={wd!r}")
        prod = lr_f * wd_f
        if prod < 0.0 or prod >= 1.0 or not math.isfinite(prod):
            raise ValueError(f"LazyDecaySchedule requires 0.0 <= lr*wd < 1.0, got {prod!r}")
        delta = 0.0 if prod == 0.0 else math.log1p(-prod)
        self._cum_log_wd.append(self._cum_log_wd[-1] + delta)
        if self.keep_lrs:
            self._lrs.append(lr_f)
        return self.step

    def factor(self, last_step: int, cur_step_prev: int) -> float:
        """Return exact decoupled WD factor `exp(L[cur_step_prev] - L[last_step])`."""
        s, t_prev = int(last_step), int(cur_step_prev)
        if s < 0 or t_prev >= len(self._cum_log_wd):
            raise IndexError(f"Schedule indices out of range: s={s}, t_prev={t_prev}, len={len(self._cum_log_wd)}")
        if s >= t_prev:
            return 1.0
        return math.exp(self._cum_log_wd[t_prev] - self._cum_log_wd[s])

    def coast_coeff(
        self,
        last_step: int,
        cur_step_prev: int,
        beta1: float,
        beta2: float,
        *,
        tol: float = 1e-6,
    ) -> float:
        """Truncated geometric inertial-coast coefficient over sleep window `(s, t-1]`."""
        s, t_prev = int(last_step), int(cur_step_prev)
        if s <= 0 or s >= t_prev:
            return 0.0
        if not self._lrs:
            raise RuntimeError("LazyDecaySchedule was created with keep_lrs=False; pass keep_lrs=True for inertial_coast.")
        r = float(beta1) / max(math.sqrt(max(float(beta2), 1e-30)), 1e-30)
        if r <= 0.0:
            return 0.0
        w_max = int(math.ceil(math.log(max(tol, 1e-12)) / math.log(r))) if r < 1.0 else (t_prev - s)
        hi = min(t_prev, s + max(1, w_max))
        l_end = self._cum_log_wd[t_prev]
        return sum(self._lrs[tau] * (r ** (tau - s)) * math.exp(l_end - self._cum_log_wd[tau]) for tau in range(s + 1, hi + 1))

    def to_f32_scalar(self, device: torch.device) -> torch.Tensor:
        return torch.tensor(self._cum_log_wd[-1], dtype=torch.float32, device=device)


class LazySlotTracker:
    """Compact `uint32 last_step[N_slots]` tracker (4 B/slot) with safe `int32` view."""

    def __init__(self, num_slots: int, device: torch.device | str = "cpu") -> None:
        if int(num_slots) < 0:
            raise ValueError(f"num_slots must be >= 0, got {num_slots}")
        self.num_slots = int(num_slots)
        self.last_step = torch.zeros(self.num_slots, dtype=torch.uint32, device=device)

    @staticmethod
    def _check_step_bounds(step: int) -> int:
        s = int(step)
        if s < 0 or s >= _I32_MAX:
            raise OverflowError(f"LazySlotTracker step={s} exceeds signed int32 safe range [0, {_I32_MAX}).")
        return s

    def i32_view(self, cur_step: int = 0) -> torch.Tensor:
        """Zero-copy `.view(torch.int32)` safe across CPU/CUDA/ROCm backends."""
        self._check_step_bounds(cur_step)
        return self.last_step.view(torch.int32)

    def is_never_seen(self, cur_step: int = 0) -> torch.Tensor:
        return self.i32_view(cur_step) == 0

    def sleep_deltas(self, cur_step: int, active_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(sleep_steps_i64, never_seen_bool)` for prior window ending at `cur_step - 1`."""
        s = self._check_step_bounds(cur_step)
        ls = self.i32_view(s).to(dtype=torch.int64)
        never = ls == 0
        dt = torch.clamp((s - 1) - ls, min=0)
        dt = torch.where(never, torch.zeros_like(dt), dt)
        if active_mask is not None:
            m = normalize_active_expert_mask(active_mask, self.num_slots, ls.device) > 0
            dt = torch.where(m, dt, torch.zeros_like(dt))
        return dt, never

    def mark_active(self, cur_step: int, active_mask: torch.Tensor) -> None:
        s = self._check_step_bounds(cur_step)
        m = normalize_active_expert_mask(active_mask, self.num_slots, self.last_step.device) > 0
        view = self.i32_view(s)
        view.copy_(torch.where(m, torch.full_like(view, s), view))

    def pending_indices(self, cur_step: int) -> list[int]:
        s = self._check_step_bounds(cur_step)
        if self.num_slots == 0 or s == 0:
            return []
        lag = self.i32_view(s) < s
        return [int(i) for i in torch.nonzero(lag, as_tuple=False).reshape(-1).tolist()]

    def mark_all_synced(self, cur_step: int) -> None:
        s = self._check_step_bounds(cur_step)
        self.i32_view(s).fill_(s)

    def clone(self) -> LazySlotTracker:
        out = LazySlotTracker(self.num_slots, device=self.last_step.device)
        out.last_step.copy_(self.last_step)
        return out


def decay_moments_exact(
    m_row: torch.Tensor,
    v_row: torch.Tensor,
    sleep_steps: int,
    beta1: float,
    beta2: float,
    *,
    underflow_eps: float = _DEFAULT_UNDERFLOW_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decay `(m_row, v_row)` over `sleep_steps`, flushing subnormal factors `< underflow_eps` to 0."""
    dt = int(sleep_steps)
    if dt <= 0:
        return m_row, v_row
    b1_p = float(beta1) ** dt
    b2_p = float(beta2) ** dt
    m_out = torch.zeros_like(m_row) if b1_p < underflow_eps else (m_row * b1_p)
    v_out = torch.zeros_like(v_row) if b2_p < underflow_eps else (v_row * b2_p)
    return m_out, v_out


def _scale_int8_e8m0_block(
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    k_exp: int,
    mant: float,
) -> None:
    rows, cols = int(m_q.shape[0]), int(m_q.shape[1])
    n_blk = int(m_scale.shape[1])
    pad = n_blk * 128 - cols
    mq_f = (torch.nn.functional.pad(m_q.to(torch.float32), (0, pad)) if pad > 0 else m_q.to(torch.float32)) * mant
    mq_blk = mq_f.view(rows, n_blk, 128)
    overflow = mq_blk.abs().amax(dim=-1, keepdim=True) > 127.0
    mq_blk = torch.where(overflow, mq_blk * 0.5, mq_blk)
    new_exp = m_scale.to(dtype=torch.int32) + (k_exp + overflow.squeeze(-1).to(dtype=torch.int32))
    alive = new_exp >= 0
    m_scale.copy_(torch.clamp(new_exp, min=0, max=254).to(dtype=torch.uint8))
    out_q = torch.where(alive.unsqueeze(-1), torch.round(mq_blk), torch.zeros_like(mq_blk))
    m_q.copy_(out_q.reshape(rows, n_blk * 128)[:, :cols].clamp(-127, 127).to(dtype=torch.int8))


def scale_int8_e8m0_decay(
    m_q: torch.Tensor,
    m_scale: torch.Tensor,
    sleep_steps: int,
    beta: float,
    *,
    underflow_eps: float = _DEFAULT_UNDERFLOW_EPS,
) -> None:
    """In-place exponent/mantissa decay for INT8 block-128 momentum (no cold expert scan)."""
    dt = int(sleep_steps)
    if dt <= 0:
        return
    fac = float(beta) ** dt
    if fac < underflow_eps or fac <= 0.0:
        m_q.zero_()
        m_scale.fill_(127 if m_scale.dtype == torch.uint8 else 1.0)
        return
    if m_scale.dtype != torch.uint8:
        m_scale.mul_(fac)
        return
    delta_e = dt * math.log2(float(beta))
    k_exp = math.floor(delta_e)
    _scale_int8_e8m0_block(m_q, m_scale, k_exp, 2.0 ** (delta_e - k_exp))


def _flush_legacy_moe_acc(param: torch.Tensor, state: dict[str, Any]) -> int:
    acc = state.get("expert_log_decay_acc")
    if not isinstance(acc, torch.Tensor) or "log_decay_acc" not in state:
        return 0
    l_cur = float(state["log_decay_acc"].detach().item() if isinstance(state["log_decay_acc"], torch.Tensor) else state["log_decay_acc"])
    l_cmp = float(torch.tensor(l_cur, dtype=torch.float32).item())
    p_loc = unwrap_local(param)
    if p_loc.numel() == 0 or p_loc.ndim < 3:
        return 0
    k_buf = unwrap_local(state["kahan_i8"]) if isinstance(state.get("kahan_i8"), torch.Tensor) else None
    acc_loc = unwrap_local(acc)
    if min(int(p_loc.shape[0]), int(acc_loc.numel())) == 0 or l_cmp == 0.0 or not bool((acc_loc[: int(p_loc.shape[0])] > l_cmp).any().item()):
        return 0
    flushed = 0
    for e_id in range(min(int(p_loc.shape[0]), int(acc_loc.numel()))):
        if (delta := l_cmp - float(acc_loc[e_id].item())) < 0.0:
            apply_lazy_wd_to_row(p_loc.view(int(p_loc.shape[0]), -1)[e_id], math.exp(delta), k_buf[e_id] if k_buf is not None else None)
            acc_loc[e_id], flushed = l_cur, flushed + 1
    return flushed


@torch.no_grad()
def flush_lazy_expert_decay_state(param: torch.Tensor, state: dict[str, Any]) -> int:
    """Apply pending closed-form cold-expert weight decay catch-up before eval or save."""
    return _flush_legacy_moe_acc(param, state)


def _apply_one_slot_flush(
    p_2d: torch.Tensor,
    e_id: int,
    schedule: LazyDecaySchedule,
    meta: dict[str, Any],
    s_prev: int,
    cur_step: int,
) -> None:
    if meta["cold_wd_policy"] == "lazy_exact":
        fac = schedule.factor(s_prev, cur_step)
        if fac != 1.0:
            k_buf = meta.get("kahan_buf")
            apply_lazy_wd_to_row(p_2d[e_id], fac, k_buf[e_id] if k_buf is not None else None)
    m_st, v_st = meta.get("m_state"), meta.get("v_state")
    if s_prev > 0 and m_st is not None and v_st is not None:
        m_d, v_d = decay_moments_exact(m_st[e_id], v_st[e_id], cur_step - s_prev, meta["beta1"], meta["beta2"])
        m_st[e_id].copy_(m_d)
        v_st[e_id].copy_(v_d)


@torch.no_grad()
def flush_lazy_slot_table(param: torch.Tensor, entry: dict[str, Any]) -> int:
    """Flush all lagging slots in a 2D memory table or 3D/4D MoE tensor (0-bit idempotent)."""
    schedule: LazyDecaySchedule = entry["schedule"]
    tracker: LazySlotTracker = entry["tracker"]
    cur_step = schedule.step
    pending = tracker.pending_indices(cur_step)
    if not pending:
        return 0
    p_loc = unwrap_local(param)
    p_2d = p_loc.view(int(p_loc.shape[0]), -1)
    ls_cpu = tracker.i32_view(cur_step).detach().cpu().tolist()
    for e_id in pending:
        _apply_one_slot_flush(p_2d, e_id, schedule, entry, int(ls_cpu[e_id]), cur_step)
    tracker.mark_all_synced(cur_step)
    return len(pending)


def _prep_sparse_mv(
    p_row: torch.Tensor,
    entry: dict[str, Any],
    slot_id: int,
    s_prev: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    sched: LazyDecaySchedule = entry["schedule"]
    wd_fac = sched.factor(s_prev, sched.step - 1) if entry["cold_wd_policy"] == "lazy_exact" else 1.0
    if s_prev == 0:
        return torch.zeros_like(entry["m_state"][slot_id]), torch.zeros_like(entry["v_state"][slot_id]), wd_fac
    dt = max(0, (sched.step - 1) - s_prev)
    m_p, v_p = decay_moments_exact(entry["m_state"][slot_id], entry["v_state"][slot_id], dt, entry["beta1"], entry["beta2"])
    if entry["policy"] == "inertial_coast" and dt > 0:
        c_fac = sched.coast_coeff(s_prev, sched.step - 1, entry["beta1"], entry["beta2"])
        p_row.copy_((p_row.float() * wd_fac - c_fac * (m_p / (torch.sqrt(v_p) + entry["eps"]))).to(p_row.dtype))
        wd_fac = 1.0
    return m_p, v_p, wd_fac


def _update_sparse_row(
    p_row: torch.Tensor,
    g_row: torch.Tensor,
    entry: dict[str, Any],
    slot_id: int,
    s_prev: int,
    step_cfg: dict[str, float],
) -> None:
    m_prev, v_prev, wd_fac = _prep_sparse_mv(p_row, entry, slot_id, s_prev)
    m_new = step_cfg["b1"] * m_prev + (1.0 - step_cfg["b1"]) * g_row.to(dtype=torch.float32)
    v_new = torch.clamp(step_cfg["b2"] * v_prev + (1.0 - step_cfg["b2"]) * g_row.to(dtype=torch.float32).square(), min=0.0)
    t_bc = max(1, entry["schedule"].step)
    upd = (m_new / max(1.0 - step_cfg["b1"] ** t_bc, 1e-30)) / (torch.sqrt(v_new) / math.sqrt(max(1.0 - step_cfg["b2"] ** t_bc, 1e-30)) + step_cfg["eps"])
    p_row.copy_((p_row.to(dtype=torch.float32) * (wd_fac * (1.0 - step_cfg["lr"] * step_cfg["wd"])) - step_cfg["lr"] * upd).to(dtype=p_row.dtype))
    entry["m_state"][slot_id].copy_(m_new)
    entry["v_state"][slot_id].copy_(v_new)


def _dedup_sparse_ids_and_grads(
    active_slot_ids: torch.Tensor, grad_slices: torch.Tensor, num_slots: int, row_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_ids = active_slot_ids.detach().reshape(-1).to(dtype=torch.int64)
    if bool((raw_ids < 0).any().item()) or bool((raw_ids >= num_slots).any().item()):
        raise IndexError(f"active_slot_ids out of range [0, {num_slots}).")
    g_raw = unwrap_local(grad_slices)
    if g_raw.numel() != raw_ids.numel() * row_dim:
        raise ValueError(f"grad_slices numel={g_raw.numel()} does not match active_slot_ids={raw_ids.numel()} x {row_dim}.")
    uniq_ids, inv = torch.unique(raw_ids, sorted=True, return_inverse=True)
    g_in = g_raw.reshape(raw_ids.numel(), row_dim)
    if uniq_ids.numel() == raw_ids.numel():
        return uniq_ids, g_in
    g_agg = torch.zeros((uniq_ids.numel(), row_dim), dtype=torch.float32, device=g_in.device)
    g_agg.index_add_(0, inv.to(device=g_in.device), g_in.to(dtype=torch.float32))
    return uniq_ids, g_agg


@torch.no_grad()
def step_sparse_slot_table_adamw(
    param: torch.Tensor,
    active_slot_ids: torch.Tensor,
    grad_slices: torch.Tensor,
    entry: dict[str, Any],
    *,
    lr: float,
    wd: float,
) -> int:
    """Exact O(active_slots) AdamW update on a 2D external memory table (e.g. Engram)."""
    if active_slot_ids.numel() == 0:
        entry["schedule"].advance(lr, wd)
        return 0
    p_2d = unwrap_local(param).view(int(entry["tracker"].num_slots), -1)
    uniq_ids, g_agg = _dedup_sparse_ids_and_grads(active_slot_ids, grad_slices, int(entry["tracker"].num_slots), int(p_2d.shape[1]))
    cur_step = entry["schedule"].advance(lr, wd)
    ls_view = entry["tracker"].i32_view(cur_step)
    uniq_dev = uniq_ids.to(device=ls_view.device)
    step_cfg = {"b1": entry["beta1"], "b2": entry["beta2"], "eps": entry["eps"], "lr": float(lr), "wd": float(wd)}
    for idx, (sid, s_prev) in enumerate(zip(uniq_ids.detach().cpu().tolist(), ls_view.index_select(0, uniq_dev).detach().cpu().tolist(), strict=True)):
        _update_sparse_row(p_2d[int(sid)], g_agg[idx], entry, int(sid), int(s_prev), step_cfg)
    ls_view.index_fill_(0, uniq_dev, cur_step)
    return int(uniq_ids.numel())


__all__ = [
    "LazyDecaySchedule",
    "LazySlotTracker",
    "VALID_ADAMW_LAZY_POLICIES",
    "VALID_COLD_WD_POLICIES",
    "VALID_MUON_LAZY_MODES",
    "apply_lazy_wd_to_row",
    "compute_step_log_decay",
    "decay_moments_exact",
    "flush_lazy_expert_decay_state",
    "flush_lazy_slot_table",
    "normalize_active_expert_mask",
    "scale_int8_e8m0_decay",
    "step_sparse_slot_table_adamw",
    "validate_adamw_lazy_policy",
    "validate_cold_wd_policy",
    "validate_muon_lazy_mode",
]
