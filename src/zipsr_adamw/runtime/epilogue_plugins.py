# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork FP8/MXFP8 and Target-Encoder EMA epilogue plugins + Slim-2 CPU reference."""
from __future__ import annotations
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
import torch
import torch.nn as nn
from ..core.primitives import unwrap_local
from ..core.runtime_hooks import ParamStepStats, StepContext, register_target_ema_cpu_ref
from ..core.step_cpu import step_quant_cpu_or_eager
from ..kernels.epilogue_delta_ema import SUPPORTED_TARGET_EMA_MODES
from ..kernels.epilogue_fp8 import SUPPORTED_FP8_EPILOGUE_MODES
from ..kernels.epilogues.target_ema import validate_target_ema_mode
from ..quant import ADAMW4BIT_BLOCK_SIZE, bf16_half_ulp_f32, fp32_to_bf16_sr_u16, philox4x32
from .epilogue_fp8_targets import (
    FP8EpilogueHandle, FP8EpilogueTarget, _bind_optimizer_fp8_registry,
    _collect_fp8_matches, _default_torchao_predicate, _maybe_warn_small_mxfp8_dim,
    _register_fp8_module_target, make_precomputed_fp8_weight_cls,
)
TargetEMAMode = Literal["bf16_sr", "bf16_kahan_sr"]
_TARGET_EMA_SEED_XOR: int = 0x517CC1B727220A95
_TARGET_EMA_OFF_XOR: int = 1 << 32
_FLT_MAX_F32: float = 3.4028234663852886e38
def _canonical_fqn(name: str) -> str:
    cur = name
    while cur.startswith(("module.", "_orig_mod.")):
        cur = cur.split(".", 1)[1]
    return cur
def _validate_tau_scalar(val: float) -> float:
    f = float(val)
    if not (math.isfinite(f) and 0.0 <= f <= 1.0):
        raise ValueError(f"Target EMA tau must be finite and in [0.0, 1.0], got {val!r}")
    return f
def _step_valid_mask_cpu(
    lr: float | torch.Tensor, lr_scale: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    lr_t = (
        lr.to(device=device, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=device)
    )
    ok = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t.abs() < _FLT_MAX_F32)
    if lr_scale is not None:
        ls = lr_scale.to(device=device, dtype=torch.float32).reshape(())
        prod = lr_t * ls
        ok = ok & torch.isfinite(ls) & (ls > 0.0) & (ls < _FLT_MAX_F32)
        ok = ok & torch.isfinite(prod) & (prod >= 0.0) & (prod.abs() < _FLT_MAX_F32)
    return ok
def pack_kahan_i8_sr(
    res_f32: torch.Tensor, half_ulp: torch.Tensor, r16_int: torch.Tensor
) -> torch.Tensor:
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = torch.where(valid, half_ulp, torch.ones_like(half_ulp))
    scaled = torch.where(valid, (res_f32 / safe_hu) * 127.0, torch.zeros_like(res_f32))
    q_raw = torch.clamp(scaled, -127.0, 127.0)
    r_bits = r16_int.reshape(res_f32.shape).to(device=res_f32.device, dtype=torch.int64) & 0xFFFF
    u_f = r_bits.to(dtype=torch.float32) * 1.52587890625e-05
    q_fl = torch.floor(q_raw)
    return torch.clamp(torch.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl), -127.0, 127.0).to(
        dtype=torch.int8
    )
def _apply_target_ema_bf16(
    t_flat: torch.Tensor, w_post: torch.Tensor, tau_t: torch.Tensor, do_tgt: torch.Tensor, *,
    target_mode: str, tgt_kahan: torch.Tensor | None, base_seed: int,
    step_ctr: int | torch.Tensor, philox_rounds: int, m_nf4_sr: bool,
) -> None:
    pair_offs = torch.arange((int(w_post.numel()) + 1) // 2, device=w_post.device, dtype=torch.int64)
    r_tup = philox4x32(
        int(base_seed) ^ _TARGET_EMA_SEED_XOR if m_nf4_sr else int(base_seed),
        pair_offs ^ _TARGET_EMA_OFF_XOR if m_nf4_sr else pair_offs,
        step_counter=step_ctr, n_rounds=int(philox_rounds),
    )
    r_word = r_tup[0] if m_nf4_sr else r_tup[3]
    r16 = torch.stack((r_word & 0xFFFF, (r_word >> 16) & 0xFFFF), dim=1).reshape(-1)[: int(w_post.numel())]
    t_prev = t_flat.detach().to(dtype=torch.float32)
    if target_mode != "bf16_kahan_sr":
        t_flat.copy_(torch.where(do_tgt, fp32_to_bf16_sr_u16(tau_t * t_prev + (1.0 - tau_t) * w_post, r16), t_flat))
        return
    assert tgt_kahan is not None
    tk_flat = tgt_kahan.reshape(-1)
    t_ideal = tau_t * (t_prev + (tk_flat.detach().to(torch.float32) * (1.0 / 127.0)) * bf16_half_ulp_f32(t_prev)) + (1.0 - tau_t) * w_post
    t_new = t_ideal.to(dtype=torch.bfloat16)
    t_flat.copy_(torch.where(do_tgt, t_new, t_flat))
    tk_flat.copy_(torch.where(do_tgt, pack_kahan_i8_sr(t_ideal - t_new.to(torch.float32), bf16_half_ulp_f32(t_new.to(torch.float32)), r16), tk_flat))
def step_target_ema_eager(
    p_local: torch.Tensor, g_local: torch.Tensor, tgt_local: torch.Tensor, st: dict[str, Any], *,
    tau: float | torch.Tensor = 0.996, target_mode: str = "bf16_sr", tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    weight_decay: float = 0.01, base_seed: int = 0, capturable: bool = False, use_cautious: bool = False,
    weight_mode: int = 1, state_format: str = "packed", block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7, m_nf4_sr: bool = False, eco_ef_gain: float = 0.5, eco_ef_cap: float = 0.25,
    lr_scale: torch.Tensor | None = None, cautious_max_scale: float | None = None,
) -> torch.Tensor | None:
    """Exact CPU/eager reference for Student ZipSR step + Target-Encoder EMA epilogue."""
    validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(f"Shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}")
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    step_ok = _step_valid_mask_cpu(lr, lr_scale, p_local.device)
    if not bool(step_ok.item()) and (not capturable or (not isinstance(lr, torch.Tensor) and lr_scale is None)):
        return tgt_kahan
    prev_step = st["step"]
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)
    eff_ls = torch.where(step_ok, torch.ones((), device=p_local.device), torch.zeros((), device=p_local.device)) if (capturable and lr_scale is None and isinstance(lr, torch.Tensor)) else lr_scale
    step_quant_cpu_or_eager(p_local, g_local, st, lr=lr, b1=float(beta1), b2=float(beta2), eps=float(eps), wd=float(weight_decay), base_seed=int(base_seed), capturable=bool(capturable), use_cautious=bool(use_cautious), eff_mode=int(weight_mode), state_format=str(state_format), block_size=int(block_size), philox_rounds=int(philox_rounds), m_nf4_sr=bool(m_nf4_sr), eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap), lr_scale=eff_ls, cautious_max_scale=cautious_max_scale)
    tau_t = tau.to(device=p_local.device, dtype=torch.float32).reshape(()) if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), dtype=torch.float32, device=p_local.device)
    do_tgt = step_ok & torch.isfinite(tau_t) & (tau_t >= 0.0) & (tau_t <= 1.0)
    if not capturable and prev_step == st["step"]:
        return tgt_kahan
    if tgt_local.dtype != torch.bfloat16:
        t_out = (tau_t * tgt_local.reshape(-1).detach().to(torch.float32) + (1.0 - tau_t) * p_local.detach().reshape(-1).to(torch.float32)).to(dtype=tgt_local.dtype)
        tgt_local.reshape(-1).copy_(torch.where(do_tgt, t_out, tgt_local.reshape(-1)))
        return tgt_kahan
    step_ctr = st["step"].to(device=p_local.device, dtype=torch.int64).reshape(()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    _apply_target_ema_bf16(tgt_local.reshape(-1), p_local.detach().reshape(-1).to(torch.float32), tau_t, do_tgt, target_mode=target_mode, tgt_kahan=tgt_kahan, base_seed=base_seed, step_ctr=step_ctr, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr)
    return tgt_kahan
register_target_ema_cpu_ref(step_target_ema_eager)
def _register_all_fp8_targets(matched: list[Any], optimizer: Any, mode: str, scale_is_inv: bool, ao_base: Any, ao_sub: Any) -> tuple[list[Any], list[Any], list[Any]]:
    reg, targets, hooks, on_detach = _bind_optimizer_fp8_registry(optimizer), [], [], []
    for mod, w, wl, is_ao in matched:
        res = _register_fp8_module_target(mod, w, wl, is_ao, optimizer, reg, mode, scale_is_inv, ao_base, ao_sub)
        targets.append(res[0])
        hooks.extend(res[1])
        on_detach.append(res[2])
    return targets, hooks, on_detach
def attach_torchao_fp8_epilogue(model: nn.Module, optimizer: Any, *, mode: str = "mxfp8_ue8m0_rowwise", scale_is_inv: bool = False, module_predicate: Callable[[nn.Module], bool] | None = None, allow_shadow_cache: bool = False, warn_small_dim: bool = True) -> FP8EpilogueHandle:
    """Attach zero-fork `torchao` FP8/MXFP8 epilogue cache targets to matching linear layers."""
    from ..core.config import validate_config_matrix
    validate_config_matrix(m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), fp8_epilogue=True)
    if mode not in SUPPORTED_FP8_EPILOGUE_MODES:
        raise ValueError(f"Unsupported fp8 epilogue mode {mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}")
    try:
        from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor
        ao_base: type[Any] | None = WeightWithDynamicFloat8CastTensor
    except Exception:
        ao_base = None
    matched = _collect_fp8_matches(model, module_predicate or _default_torchao_predicate, ao_base, mode, allow_shadow_cache)
    _maybe_warn_small_mxfp8_dim(mode, [tuple(int(d) for d in wl.shape) for _, _, wl, _ in matched], warn_small_dim=warn_small_dim)
    if any(not is_ao for _, _, _, is_ao in matched) and allow_shadow_cache:
        warnings.warn("attach_torchao_fp8_epilogue(..., allow_shadow_cache=True) attached shadow FP8 buffers.", UserWarning, stacklevel=2)
    ao_sub = make_precomputed_fp8_weight_cls(ao_base) if ao_base is not None else None
    targets, hooks, on_detach = _register_all_fp8_targets(matched, optimizer, mode, scale_is_inv, ao_base, ao_sub)
    return FP8EpilogueHandle(optimizer, targets, hooks, on_detach=on_detach)
@dataclass
class TargetEMAEpilogueTarget:
    """Registered Student -> Target-Encoder EMA pair bound into `optimizer._target_ema_targets`."""
    student_param: torch.Tensor
    target_param: torch.Tensor
    tau_buf: torch.Tensor
    target_mode: TargetEMAMode = "bf16_sr"
    tgt_kahan: torch.Tensor | None = None
    name: str = ""
    fresh_step: int = -1
    def ensure_tgt_kahan(self) -> torch.Tensor | None:
        if self.target_mode != "bf16_kahan_sr":
            return None
        tl = unwrap_local(self.target_param)
        if self.tgt_kahan is None or self.tgt_kahan.shape != tl.shape or self.tgt_kahan.device != tl.device:
            self.tgt_kahan = torch.zeros_like(tl, dtype=torch.int8)
        return self.tgt_kahan
def _bind_optimizer_target_ema_registry(optimizer: Any) -> dict[int, TargetEMAEpilogueTarget]:
    reg = getattr(optimizer, "_target_ema_targets", None)
    if not isinstance(reg, dict):
        reg = {}
        optimizer._target_ema_targets = reg
    return reg
class TargetEMAEpilogueHandle:
    """Lifecycle handle returned by `attach_target_encoder_ema_epilogue`."""
    name: str = "target_ema_epilogue"
    def __init__(
        self,
        optimizer: Any,
        student_encoder: nn.Module,
        target_encoder: nn.Module,
        targets: list[TargetEMAEpilogueTarget],
        tau_bufs: dict[torch.device, torch.Tensor],
        *,
        primary_tau: torch.Tensor,
        unmatched_student_names: tuple[str, ...] = (),
    ) -> None:
        self._optimizer = optimizer
        self._student_encoder = student_encoder
        self._target_encoder = target_encoder
        self.targets = list(targets)
        self._tau_bufs = dict(tau_bufs)
        self.tau_tensor = primary_tau
        self.unmatched_student_names = unmatched_student_names
        self._detached = False
    @property
    def paired_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.targets)
    def set_tau(self, val: float) -> None:
        tau_f = _validate_tau_scalar(val)
        with torch.no_grad():
            for buf in self._tau_bufs.values():
                buf.fill_(tau_f)
    def get_tau(self) -> float:
        return float(self.tau_tensor.item())
    def sync_frozen_buffers(self) -> int:
        stu_bufs = {_canonical_fqn(n): b for n, b in self._student_encoder.named_buffers()}
        copied = 0
        with torch.no_grad():
            for name, t_buf in self._target_encoder.named_buffers():
                s_buf = stu_bufs.get(_canonical_fqn(name))
                if s_buf is None:
                    continue
                sl, tl = unwrap_local(s_buf), unwrap_local(t_buf)
                if sl.shape == tl.shape and sl.dtype == tl.dtype:
                    tl.copy_(sl.detach().to(device=tl.device, dtype=tl.dtype))
                    copied += 1
        return copied
    def on_attach(self, optimizer: Any) -> None:
        self._optimizer = optimizer
        reg = _bind_optimizer_target_ema_registry(optimizer)
        for t in self.targets:
            reg[id(t.student_param)] = t
        self._detached = False
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def on_param_post_step(self, optimizer: Any, param: Any, group: dict[str, Any], stats: ParamStepStats | None) -> None:
        del optimizer, param, group, stats
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def state_dict(self) -> dict[str, Any]:
        return {"tau": self.get_tau(), "paired_names": list(self.paired_names), "detached": self._detached}
    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "tau" in state:
            self.set_tau(float(state["tau"]))
    def on_detach(self, optimizer: Any) -> None:
        del optimizer
        self.detach()
    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        reg = getattr(self._optimizer, "_target_ema_targets", None)
        if isinstance(reg, dict):
            for t in self.targets:
                if reg.get(id(t.student_param)) is t:
                    reg.pop(id(t.student_param), None)
def _validate_ema_pair(name: str, ps: nn.Parameter, pt: nn.Parameter, opt_pids: set[int], strict_pairs: bool) -> bool:
    if id(ps) not in opt_pids:
        if strict_pairs:
            raise ValueError(f"strict_pairs=True: student param {name!r} not in optimizer.")
        return False
    if pt.requires_grad:
        raise ValueError(f"Target param {name!r} must have requires_grad=False.")
    sl, tl = unwrap_local(ps), unwrap_local(pt)
    if sl.shape != tl.shape or sl.device != tl.device or sl.dtype != tl.dtype:
        raise ValueError(f"Student/Target mismatch for {name!r}: {tuple(sl.shape)}/{sl.device}/{sl.dtype} vs {tuple(tl.shape)}/{tl.device}/{tl.dtype}")
    if sl.numel() > 0 and sl.data_ptr() == tl.data_ptr():
        raise ValueError(f"Student and Target param {name!r} alias storage (same data_ptr).")
    return True
def _collect_validated_ema_pairs(student_encoder: nn.Module, target_encoder: nn.Module, optimizer: Any, strict_pairs: bool) -> tuple[list[tuple[str, nn.Parameter, nn.Parameter]], tuple[str, ...]]:
    opt_pids = {id(p) for g in getattr(optimizer, "param_groups", ()) for p in g.get("params", ())}
    stu_map = {_canonical_fqn(n): p for n, p in student_encoder.named_parameters()}
    tgt_map = {_canonical_fqn(n): p for n, p in target_encoder.named_parameters()}
    un_stu, un_tgt = tuple(sorted(set(stu_map) - set(tgt_map))), tuple(sorted(set(tgt_map) - set(stu_map)))
    if strict_pairs and (un_stu or un_tgt):
        raise ValueError(f"strict_pairs=True mismatch: student_only={list(un_stu)}, target_only={list(un_tgt)}")
    return [(n, stu_map[n], tgt_map[n]) for n in sorted(set(stu_map) & set(tgt_map)) if _validate_ema_pair(n, stu_map[n], tgt_map[n], opt_pids, strict_pairs)], un_stu
def _resolve_init_tau(tau: float | torch.Tensor) -> tuple[float | None, dict[torch.device, torch.Tensor], torch.Tensor | None]:
    if not isinstance(tau, torch.Tensor):
        return _validate_tau_scalar(tau), {}, None
    if tau.ndim != 0 or not tau.is_floating_point():
        raise ValueError(f"Tensor tau must be 0-D floating-point, got {tuple(tau.shape)} {tau.dtype}")
    init_tau = float(tau.item()) if tau.device.type == "cpu" else None
    if init_tau is not None:
        _validate_tau_scalar(init_tau)
    ref = tau if tau.dtype == torch.float32 else tau.to(dtype=torch.float32)
    return init_tau, {tau.device: ref}, ref
def _bind_ema_targets(validated: list[tuple[str, nn.Parameter, nn.Parameter]], reg: dict[int, TargetEMAEpilogueTarget], tau_bufs: dict[torch.device, torch.Tensor], init_tau: float | None, init_ref: torch.Tensor | None, target_mode: TargetEMAMode) -> tuple[list[TargetEMAEpilogueTarget], torch.Tensor | None]:
    primary_tau, targets = init_ref, []
    for name, ps, pt in validated:
        tl = unwrap_local(pt)
        if tl.device not in tau_bufs:
            tau_bufs[tl.device] = init_ref.detach().to(device=tl.device, dtype=torch.float32).clone().reshape(()) if init_ref is not None else torch.tensor(float(init_tau if init_tau is not None else 0.996), dtype=torch.float32, device=tl.device)
        primary_tau = tau_bufs[tl.device] if primary_tau is None else primary_tau
        tk = torch.zeros_like(tl, dtype=torch.int8) if (target_mode == "bf16_kahan_sr" and tl.dtype == torch.bfloat16) else None
        tgt = TargetEMAEpilogueTarget(ps, pt, tau_bufs[tl.device], target_mode=target_mode, tgt_kahan=tk, name=name)
        reg[id(ps)] = tgt
        targets.append(tgt)
    return targets, primary_tau
def attach_target_encoder_ema_epilogue(student_encoder: nn.Module, target_encoder: nn.Module, optimizer: Any, *, tau: float | torch.Tensor = 0.996, target_mode: TargetEMAMode = "bf16_sr", strict_pairs: bool = False) -> TargetEMAEpilogueHandle:
    """Pair `student_encoder` and `target_encoder` params for fused single-pass Target-EMA updates."""
    from ..core.config import validate_config_matrix
    validate_config_matrix(m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), target_ema=True)
    validate_target_ema_mode(target_mode)
    init_tau, tau_bufs, init_ref = _resolve_init_tau(tau)
    validated, un_stu = _collect_validated_ema_pairs(student_encoder, target_encoder, optimizer, strict_pairs)
    targets, primary_tau = _bind_ema_targets(validated, _bind_optimizer_target_ema_registry(optimizer), tau_bufs, init_tau, init_ref, target_mode)
    if primary_tau is None:
        primary_tau = tau if isinstance(tau, torch.Tensor) else torch.tensor(float(init_tau or 0.996), dtype=torch.float32)
        tau_bufs[primary_tau.device] = primary_tau
    return TargetEMAEpilogueHandle(optimizer, student_encoder, target_encoder, targets, tau_bufs, primary_tau=primary_tau, unmatched_student_names=un_stu)
__all__ = [
    "FP8EpilogueHandle",
    "FP8EpilogueTarget",
    "SUPPORTED_FP8_EPILOGUE_MODES",
    "SUPPORTED_TARGET_EMA_MODES",
    "TargetEMAEpilogueHandle",
    "TargetEMAEpilogueTarget",
    "TargetEMAMode",
    "attach_target_encoder_ema_epilogue",
    "attach_torchao_fp8_epilogue",
    "make_precomputed_fp8_weight_cls",
    "pack_kahan_i8_sr",
    "step_target_ema_eager",
    "validate_target_ema_mode",
]
