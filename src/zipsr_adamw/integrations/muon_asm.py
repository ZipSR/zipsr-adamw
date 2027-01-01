# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Track D fused-norm ASM validation, vectorized device scaling, and HSDP-safe reduction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist

from ..core.primitives import is_dtensor, is_shard_placement
from .muon_asm_clamp import (
    ASM_CLAMP_META_KEYS,
    ASM_CORE_META_KEYS,
    check_zero_wd_host,
    clamp_theta_scalar,
    clamp_theta_vec_device,
    validate_asm_clamp_config,
)

ASM_MODES: tuple[str, ...] = ("asm_const", "asm_decay")
_RMS_TARGET: float = 0.2
_RMS_MAX_MULT: float = 1.50
_RMS_MIN: float = 1e-8


def _reject_bool_num(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real float (non-bool), got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return fval


def validate_asm_config(
    *,
    mode: str,
    theta_peak: Any = None,
    decay_power: float = 0.0,
    t_pivot: int = 1,
    sub_ulp_stride: int = 0,
    lr_peak: Any = None,
    default_lr: float = 0.0,
    external_muon: Any | None = None,
    asm_critical_clamp: bool = True,
    asm_critical_safety: float = 0.85,
    asm_zero_wd_policy: str = "warn_passthrough",
) -> dict[str, Any] | None:
    """Validate Track D ASM configuration with strict fail-closed guards."""
    mode_s = str(mode)
    if isinstance(sub_ulp_stride, bool) or not isinstance(sub_ulp_stride, int):
        raise ValueError(f"asm_sub_ulp_stride must be int 0, got {sub_ulp_stride!r}.")
    if sub_ulp_stride != 0:
        raise ValueError("asm_sub_ulp_stride is reserved until Track A Stage 0+1 passes")
    if mode_s == "off":
        if theta_peak is not None:
            raise ValueError(f"asm_theta_peak must be None when mode='off', got {theta_peak!r}.")
        return None
    if mode_s not in ASM_MODES:
        raise ValueError(f"Unsupported ASM mode={mode!r}; expected 'off' or one of {ASM_MODES}.")
    if external_muon is not None:
        raise ValueError("ASM modes are unsupported when external_muon is configured.")
    if theta_peak is None or theta_peak == "auto":
        raise ValueError("asm_theta_peak must be a finite float in (0, 1); 'auto' is fail-closed.")
    tp_f = _reject_bool_num(theta_peak, "asm_theta_peak")
    if not (0.0 < tp_f < 1.0):
        raise ValueError(f"asm_theta_peak must satisfy 0.0 < theta < 1.0, got {tp_f!r}.")
    dp_f = _reject_bool_num(decay_power, "asm_decay_power")
    if mode_s == "asm_const" and dp_f != 0.0:
        raise ValueError(f"asm_decay_power must be 0.0 for 'asm_const', got {dp_f!r}.")
    if mode_s == "asm_decay" and not (0.0 < dp_f <= 1.0):
        raise ValueError(f"asm_decay_power must lie in (0, 1] for 'asm_decay', got {dp_f!r}.")
    if isinstance(t_pivot, bool) or not isinstance(t_pivot, int) or t_pivot < 1:
        raise ValueError(f"asm_t_pivot must be an int >= 1, got {t_pivot!r}.")
    if lr_peak is None:
        lp_f = _reject_bool_num(default_lr, "muon_lr")
        if lp_f <= 0.0:
            raise ValueError("asm_lr_peak must be a positive finite float when muon_lr == 0.0.")
    else:
        lp_f = _reject_bool_num(lr_peak, "asm_lr_peak")
        if lp_f <= 0.0:
            raise ValueError(f"asm_lr_peak must be finite and > 0.0, got {lp_f!r}.")
    clamp_cfg = validate_asm_clamp_config(
        asm_critical_clamp=asm_critical_clamp,
        asm_critical_safety=asm_critical_safety,
        asm_zero_wd_policy=asm_zero_wd_policy,
    )
    return {
        "mode": mode_s, "theta_peak": tp_f, "decay_power": dp_f,
        "t_pivot": int(t_pivot), "sub_ulp_stride": 0, "lr_peak": lp_f, **clamp_cfg,
    }


def resolve_asm_eff_lr_scalar(
    cfg: dict[str, Any], lr_t: float, step_num: int, rows: int, cols: int,
    r_w: float, r_y: float, wd: float | None = None,
) -> float:
    """Scalar ASM effective LR matching `Spec 2` §1.1 (with optional trailing `wd` clamp)."""
    if not math.isfinite(r_y) or r_y <= _RMS_MIN:
        return 0.0
    lr_f = float(lr_t)
    if not math.isfinite(r_w) or r_w <= _RMS_MIN:
        gain = _RMS_TARGET * math.sqrt(float(max(1, rows, cols)))
        return lr_f * min(_RMS_TARGET / r_y, _RMS_MAX_MULT * gain)
    q = 0.0 if lr_f == 0.0 else (lr_f / float(cfg["lr_peak"]))
    decay_mult = (
        max(1.0, float(step_num) / float(cfg["t_pivot"])) ** (-float(cfg["decay_power"]))
        if cfg["mode"] == "asm_decay"
        else 1.0
    )
    theta_eff = clamp_theta_scalar(float(cfg["theta_peak"]) * q * decay_mult, wd, lr_f, cfg, [False])
    return theta_eff * (r_w / r_y)


def _param_shard_group(p: torch.Tensor) -> Any | None:
    if not is_dtensor(p):
        return None
    pls = getattr(p, "placements", ())
    shard_dims = [idx for idx, pl in enumerate(pls) if is_shard_placement(pl)]
    if not shard_dims:
        return None
    mesh = getattr(p, "device_mesh", None)
    if mesh is None:
        return None
    if len(pls) == 1:
        return mesh.get_group()
    return mesh.get_group(mesh_dim=shard_dims[0])


def packed_shard_sum_all_reduce(
    local_vec: torch.Tensor,
    global_vec: torch.Tensor,
    params: list[torch.Tensor],
) -> None:
    """Single packed SUM `all_reduce` over Shard dims; keeps Replicate slots untouched."""
    if global_vec.data_ptr() != local_vec.data_ptr():
        global_vec.copy_(local_vec)
    if not (dist.is_available() and dist.is_initialized()):
        return
    by_pg: dict[int, tuple[Any, list[int]]] = {}
    for slot, p in enumerate(params):
        pg = _param_shard_group(p)
        if pg is not None and dist.get_world_size(group=pg) > 1:
            by_pg.setdefault(id(pg), (pg, []))[1].append(slot)
    if not by_pg:
        return
    if len(by_pg) == 1:
        pg, shard_slots = next(iter(by_pg.values()))
        dist.all_reduce(global_vec, op=dist.ReduceOp.SUM, group=pg)
        if len(shard_slots) != len(params):
            rep_slots = [i for i in range(len(params)) if i not in set(shard_slots)]
            idx_t = torch.tensor(rep_slots, dtype=torch.long, device=local_vec.device)
            global_vec.index_copy_(0, idx_t, local_vec.index_select(0, idx_t))
        return
    for pg, slots in by_pg.values():
        idx_t = torch.tensor(slots, dtype=torch.long, device=local_vec.device)
        sub = local_vec.index_select(0, idx_t).clone()
        dist.all_reduce(sub, op=dist.ReduceOp.SUM, group=pg)
        global_vec.index_copy_(0, idx_t, sub)


def _param_shard0_group(p: torch.Tensor) -> Any | None:
    if not is_dtensor(p):
        return None
    pls = getattr(p, "placements", ())
    s0 = [idx for idx, pl in enumerate(pls) if is_shard_placement(pl) and int(getattr(pl, "dim", -1)) == 0]
    if not s0:
        return None
    mesh = getattr(p, "device_mesh", None)
    if mesh is None:
        return None
    return mesh.get_group() if len(pls) == 1 else mesh.get_group(mesh_dim=s0[0])


def _all_reduce_packed_col_sq(sq_vecs: list[torch.Tensor], params: Sequence[torch.Tensor]) -> None:
    by_pg: dict[int, tuple[Any, list[int]]] = {}
    for idx, p in enumerate(params):
        pg = _param_shard0_group(p)
        if pg is not None and dist.get_world_size(group=pg) > 1:
            by_pg.setdefault(id(pg), (pg, []))[1].append(idx)
    for pg, idxs in by_pg.values():
        flat = torch.cat([sq_vecs[i] for i in idxs], dim=0).contiguous()
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=pg)
        off = 0
        for i in idxs:
            n_i = int(sq_vecs[i].numel())
            sq_vecs[i] = flat[off : off + n_i]
            off += n_i


def reduce_packed_bi_normuon_col_means(
    params: Sequence[torch.Tensor],
    o_locals: Sequence[torch.Tensor],
) -> list[torch.Tensor]:
    """Compute exact global column mean-squares `[1, n]` via one packed `Shard(0)` SUM `all_reduce`."""
    if not params:
        return []
    sq_vecs = [o.detach().to(torch.float32).square().sum(dim=0) for o in o_locals]
    if dist.is_available() and dist.is_initialized():
        _all_reduce_packed_col_sq(sq_vecs, params)
    return [
        (vec / float(max(1, int(p.shape[0])))).unsqueeze(0)
        for p, vec in zip(params, sq_vecs, strict=True)
    ]


def reduce_packed_norm_sq_scalars(
    orig_sq_list: Sequence[torch.Tensor],
    tilde_sq_list: Sequence[torch.Tensor],
    params: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single packed `SUM all_reduce` over `(||O||_F^2, ||O_tilde||_F^2)` scalars across sharded ranks."""
    n = len(params)
    if n == 0:
        empty = torch.empty((0,), dtype=torch.float32)
        return empty, empty
    orig_loc = torch.stack([t.detach().to(torch.float32).reshape(()) for t in orig_sq_list])
    tilde_loc = torch.stack([t.detach().to(torch.float32).reshape(()) for t in tilde_sq_list])
    packed_loc = torch.cat([orig_loc, tilde_loc], dim=0)
    packed_glob = packed_loc.clone()
    packed_shard_sum_all_reduce(packed_loc, packed_glob, [*params, *params])
    return packed_glob[:n], packed_glob[n:]


def _compute_asm_rms_terms(
    params: list[torch.Tensor],
    o_locals: list[torch.Tensor],
    w_sq_global_slice: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = w_sq_global_slice.device
    o_sq_local = torch.stack([o.detach().to(torch.float32).square().sum() for o in o_locals])
    o_sq_global = o_sq_local.clone()
    packed_shard_sum_all_reduce(o_sq_local, o_sq_global, params)
    numels = torch.tensor([float(max(1, math.prod(p.shape))) for p in params], dtype=torch.float32, device=dev)
    max_dims = torch.tensor([float(max(1, int(p.shape[0]), int(p.shape[1]))) for p in params], dtype=torch.float32, device=dev)
    r_w = torch.sqrt(torch.clamp(w_sq_global_slice.to(torch.float32) / numels, min=0.0))
    r_y = torch.sqrt(torch.clamp(o_sq_global / numels, min=0.0))
    return r_w, r_y, max_dims


def compute_asm_eff_lr_vec_device(
    cfg: dict[str, Any], step_num: int, params: list[torch.Tensor],
    o_locals: list[torch.Tensor], lrs: list[float], w_sq_global_slice: torch.Tensor,
    wds: Sequence[float] | None = None,
) -> torch.Tensor:
    """Compute post-NorMuon vectorized `eff_lr` on device with zero `.item()` syncs."""
    r_w, r_y, max_dims = _compute_asm_rms_terms(params, o_locals, w_sq_global_slice)
    lr_vec = torch.tensor([float(x) for x in lrs], dtype=torch.float32, device=r_w.device)
    decay_mult = (
        max(1.0, float(step_num) / float(cfg["t_pivot"])) ** (-float(cfg["decay_power"]))
        if cfg["mode"] == "asm_decay"
        else 1.0
    )
    safe_ry = torch.clamp(r_y, min=_RMS_MIN)
    theta_vec = (
        float(cfg["theta_peak"]) * decay_mult
        * torch.where(lr_vec == 0.0, torch.zeros_like(lr_vec), lr_vec / float(cfg["lr_peak"]))
    )
    theta_vec = clamp_theta_vec_device(theta_vec, lr_vec, wds, cfg)
    return torch.where(
        (~torch.isfinite(r_y)) | (r_y <= _RMS_MIN),
        torch.zeros_like(lr_vec),
        torch.where(
            (~torch.isfinite(r_w)) | (r_w <= _RMS_MIN),
            lr_vec * torch.minimum(_RMS_TARGET / safe_ry, _RMS_MAX_MULT * _RMS_TARGET * torch.sqrt(max_dims)),
            theta_vec * (r_w / safe_ry),
        ),
    )


def build_asm_meta(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if cfg is None:
        return {}
    return {
        "muon_adjust_lr_mode": cfg["mode"], "asm_theta_peak": float(cfg["theta_peak"]),
        "asm_decay_power": float(cfg["decay_power"]), "asm_t_pivot": int(cfg["t_pivot"]),
        "asm_lr_peak": float(cfg["lr_peak"]),
        "asm_critical_clamp": bool(cfg.get("asm_critical_clamp", False)),
        "asm_critical_safety": float(cfg.get("asm_critical_safety", 0.85)),
    }


def validate_asm_meta(cfg: dict[str, Any] | None, meta: dict[str, Any]) -> None:
    cur_asm = build_asm_meta(cfg)
    if cur_asm or any(k in meta for k in ASM_CORE_META_KEYS):
        for k in ASM_CORE_META_KEYS:
            if cur_asm.get(k) != meta.get(k):
                raise ValueError(f"Checkpoint zipsr_muon_meta ASM mismatch on {k!r}: checkpoint={meta.get(k)!r} vs optimizer={cur_asm.get(k)!r}")
        for k in ASM_CLAMP_META_KEYS:
            if k in meta and cur_asm.get(k) != meta.get(k):
                raise ValueError(f"Checkpoint zipsr_muon_meta ASM mismatch on {k!r}: checkpoint={meta.get(k)!r} vs optimizer={cur_asm.get(k)!r}")


class AsmNormState:
    """Encapsulated Track D fused-norm ASM buffer, version tracking, and writeback helper."""

    def __init__(self) -> None:
        self.cfg: dict[str, Any] | None = None
        self.prev_adj_mode: str | None = None
        self.slot_map: dict[int, int] = {}
        self.params_list: list[torch.Tensor] = []
        self.w_sq_local: torch.Tensor | None = None
        self.w_sq_global: torch.Tensor | None = None
        self.eff_lr_vec: torch.Tensor | None = None
        self.w_sq_scratch: torch.Tensor | None = None
        self.valid: list[bool] = []
        self.expected_ver: list[int] = []
        self.step_num: int = 0
        self._zero_wd_warned: list[bool] = [False]

    def configure(self, opt: Any, mode: str, **kw: Any) -> None:
        cfg = validate_asm_config(mode=mode, default_lr=float(opt.defaults["lr"]), external_muon=opt.external_muon, **kw)
        self._zero_wd_warned = [False]
        if cfg is None:
            if self.prev_adj_mode is not None:
                opt.muon_adjust_lr_mode = self.prev_adj_mode
                opt.adjust_lr = opt.muon_adjust_lr_mode != "none"
            self.cfg, self.step_num = None, 0
            self.invalidate()
            return
        if self.cfg is None:
            self.prev_adj_mode = opt.muon_adjust_lr_mode
        self.cfg, opt.muon_adjust_lr_mode, opt.adjust_lr, self.step_num = cfg, cfg["mode"], True, 0
        self.invalidate()

    def invalidate(self, params: Any = None) -> None:
        if params is None:
            self.valid = [False] * len(self.valid)
            return
        for p in params:
            slot = self.slot_map.get(id(p))
            if slot is not None and slot < len(self.valid):
                self.valid[slot] = False

    def reset_buffers(self) -> None:
        self.slot_map.clear()
        self.params_list.clear()
        self.valid.clear()
        self.expected_ver.clear()
        self.w_sq_local = self.w_sq_global = self.eff_lr_vec = None

    def ensure_buffers(self, groups: list[dict[str, Any]], dev: torch.device) -> None:
        params = [p for g in groups for p in g["params"]]
        if len(params) == len(self.params_list) and all(a is b for a, b in zip(params, self.params_list, strict=True)) and self.w_sq_local is not None and self.w_sq_local.device == dev:
            return
        self.params_list = params
        self.slot_map = {id(p): i for i, p in enumerate(params)}
        n_p = len(params)
        self.w_sq_local = torch.zeros((n_p,), dtype=torch.float32, device=dev)
        self.w_sq_global = torch.zeros((n_p,), dtype=torch.float32, device=dev) if any(hasattr(p, "device_mesh") for p in params) else self.w_sq_local
        self.eff_lr_vec = torch.zeros((n_p,), dtype=torch.float32, device=dev)
        self.valid, self.expected_ver = [False] * n_p, [-1] * n_p

    def sync_all_reduce(self) -> None:
        if self.cfg is None or self.w_sq_local is None or self.w_sq_global is None:
            return
        packed_shard_sum_all_reduce(self.w_sq_local, self.w_sq_global, self.params_list)

    def refresh_stale(self, prepared: list[tuple[Any, ...]]) -> None:
        assert self.w_sq_local is not None
        any_stale = False
        for item in prepared:
            slot, ver = self.slot_map[id(item[2])], int(item[3]._version)
            if (not self.valid[slot]) or (ver != self.expected_ver[slot]):
                self.w_sq_local[slot] = item[3].detach().to(torch.float32).square().sum()
                self.valid[slot], self.expected_ver[slot], any_stale = True, ver, True
        if any_stale:
            self.sync_all_reduce()

    def begin_step(self, groups: list[dict[str, Any]], prepared: list[tuple[Any, ...]]) -> None:
        if self.cfg is None or not prepared:
            return
        self.ensure_buffers(groups, prepared[0][3].device)
        self.step_num += 1
        self.refresh_stale(prepared)

    def update_eff_lr(self, ortho_items: list[tuple[Any, ...]]) -> None:
        if self.cfg is None or not ortho_items or self.w_sq_global is None or self.eff_lr_vec is None:
            return
        wds = [float(e[7]) for e in ortho_items]
        check_zero_wd_host(wds, self.cfg, self._zero_wd_warned)
        slots_t = torch.tensor([self.slot_map[id(e[2])] for e in ortho_items], dtype=torch.long, device=self.w_sq_global.device)
        eff_vec = compute_asm_eff_lr_vec_device(self.cfg, self.step_num, [e[2] for e in ortho_items], [e[4] for e in ortho_items], [float(e[6]) for e in ortho_items], self.w_sq_global.index_select(0, slots_t), wds=wds)
        self.eff_lr_vec.index_copy_(0, slots_t, eff_vec)

    def zero_written_slots(self, ortho_items: list[tuple[Any, ...]]) -> None:
        if self.cfg is None or not ortho_items or self.w_sq_local is None:
            return
        w_slots = [self.slot_map[id(it[2])] for it in ortho_items if it[6] != 0.0]
        if w_slots:
            self.w_sq_local.index_fill_(0, torch.tensor(w_slots, dtype=torch.long, device=self.w_sq_local.device), 0.0)

    def wb_kwargs(self, p: torch.Tensor) -> dict[str, Any]:
        slot = self.slot_map.get(id(p)) if self.cfg is not None else None
        if slot is None:
            return {}
        return {"w_sq_sum_buf": self.w_sq_local, "w_sq_sum_slot": slot, "eff_lr_buf": self.eff_lr_vec, "w_sq_scratch": self.w_sq_scratch}

    def write_fp32(self, p: torch.Tensor, p_loc: torch.Tensor, ortho: torch.Tensor, lr: float, wd: float, use_cwd: bool) -> bool:
        slot = self.slot_map.get(id(p)) if self.cfg is not None else None
        if slot is None or self.eff_lr_vec is None or self.w_sq_local is None:
            return False
        p_f32, o_f32 = p_loc.to(torch.float32), ortho.to(torch.float32)
        dec_f = 1.0 - lr * wd
        eff_d = torch.where((p_f32 * o_f32) > 0.0, dec_f, 1.0) if use_cwd else dec_f
        eff_lr_t = self.eff_lr_vec[slot].to(device=p_loc.device, dtype=torch.float32)
        p_loc.copy_((p_f32 * eff_d - eff_lr_t * o_f32).to(dtype=p_loc.dtype))
        self.w_sq_local[slot] = p_loc.detach().to(torch.float32).square().sum()
        return True

    def record_version(self, p: torch.Tensor, p_loc: torch.Tensor) -> None:
        slot = self.slot_map.get(id(p)) if self.cfg is not None else None
        if slot is not None:
            self.expected_ver[slot] = int(p_loc._version)


def step_lazy_moe3d_asm_expert(
    p_e: torch.Tensor,
    ortho: torch.Tensor,
    entry: dict[str, Any],
    e_id: int,
    fac: float,
    cfg: dict[str, Any],
) -> None:
    """Lazy 3D MoE expert ASM update (`w_sq_sum[e] *= fac^2`, refresh after writeback)."""
    asm_cfg = cfg["asm_cfg"]
    w_sq_t = entry["w_sq_sum"]
    if not entry["w_sq_valid"][e_id]:
        w_sq_t[e_id] = p_e.detach().to(torch.float32).square().sum()
        entry["w_sq_valid"][e_id] = True
    elif fac != 1.0:
        w_sq_t[e_id].mul_(float(fac) * float(fac))
    numel = max(1, int(p_e.numel()))
    r_w = math.sqrt(max(float(w_sq_t[e_id].item()), 0.0) / float(numel))
    r_y = float(ortho.detach().to(torch.float32).square().mean().sqrt().item())
    eff_lr = resolve_asm_eff_lr_scalar(
        asm_cfg, float(cfg["lr"]), int(entry["schedule"].step), int(p_e.shape[0]), int(p_e.shape[1]), r_w, r_y, wd=float(cfg["wd"])
    )
    dec = 1.0 - float(cfg["lr"]) * float(cfg["wd"])
    p_e.copy_((p_e.float() * dec - eff_lr * ortho).to(dtype=p_e.dtype))
    w_sq_t[e_id] = p_e.detach().to(torch.float32).square().sum()


__all__ = [
    "ASM_MODES",
    "AsmNormState",
    "build_asm_meta",
    "compute_asm_eff_lr_vec_device",
    "packed_shard_sum_all_reduce",
    "reduce_packed_bi_normuon_col_means",
    "reduce_packed_norm_sq_scalars",
    "resolve_asm_eff_lr_scalar",
    "step_lazy_moe3d_asm_expert",
    "validate_asm_config",
    "validate_asm_meta",
]
