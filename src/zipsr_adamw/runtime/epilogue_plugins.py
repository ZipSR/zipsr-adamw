# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork FP8/MXFP8 and Target-Encoder EMA epilogue plugins + Slim-2 CPU reference."""
from __future__ import annotations
import inspect
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
import torch
import torch.nn as nn
from ..core.primitives import unwrap_local
from ..core.runtime_hooks import (
    ParamStepStats,
    StepContext,
    clear_cached_fp8,
    clear_step_provider,
    get_step_provider,
    register_target_ema_cpu_ref,
    set_cached_fp8,
    set_step_provider,
)
from ..core.step_cpu import step_quant_cpu_or_eager
from ..kernels.epilogue_delta_ema import SUPPORTED_TARGET_EMA_MODES
from ..kernels.epilogues.target_ema import validate_target_ema_mode
from ..kernels.epilogue_fp8 import (
    FP8_E4M3FN_MAX,
    MXFP8_BLOCK_SIZE,
    SUPPORTED_FP8_EPILOGUE_MODES,
    validate_fp8_epilogue_shape,
)
from ..quant import ADAMW4BIT_BLOCK_SIZE, bf16_half_ulp_f32, fp32_to_bf16_sr_u16, philox4x32
TargetEMAMode = Literal["bf16_sr", "bf16_kahan_sr"]
_PRECOMPUTED_FP8_CLS_CACHE: dict[type[Any], type[Any]] = {}
_MXFP8_SMALL_DIM_THRESHOLD: int = 2048
_TARGET_EMA_SEED_XOR: int = 0x517CC1B727220A95
_TARGET_EMA_OFF_XOR: int = 1 << 32
_FLT_MAX_F32: float = 3.4028234663852886e38
def _maybe_warn_small_mxfp8_dim(
    mode: str, shapes: list[tuple[int, ...]], *, warn_small_dim: bool
) -> None:
    if not warn_small_dim or not mode.startswith("mxfp8"):
        return
    small = [sh for sh in shapes if len(sh) == 2 and min(sh) < _MXFP8_SMALL_DIM_THRESHOLD]
    if small:
        warnings.warn(
            f"MXFP8 epilogue ({mode!r}) attached to 2D weight(s) with min(shape) < "
            f"{_MXFP8_SMALL_DIM_THRESHOLD} (first={small[0]}); standalone quantization overhead "
            "often exceeds Tensor Core speedup below D=2048 (pass warn_small_dim=False to silence).",
            UserWarning,
            stacklevel=3,
        )
def _require_fp8_dtype() -> torch.dtype:
    dt = getattr(torch, "float8_e4m3fn", None)
    if dt is None:
        raise RuntimeError("This PyTorch build does not expose torch.float8_e4m3fn.")
    return dt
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
def _apply_target_ema_bf16(t_flat: torch.Tensor, w_post: torch.Tensor, tau_t: torch.Tensor, do_tgt: torch.Tensor, *, target_mode: str, tgt_kahan: torch.Tensor | None, base_seed: int, step_ctr: int | torch.Tensor, philox_rounds: int, m_nf4_sr: bool) -> None:
    n_el, dev = int(w_post.numel()), w_post.device
    pair_offs = torch.arange((n_el + 1) // 2, device=dev, dtype=torch.int64)
    r0, _r1, _r2, r3 = philox4x32(int(base_seed) ^ _TARGET_EMA_SEED_XOR if m_nf4_sr else int(base_seed), pair_offs ^ _TARGET_EMA_OFF_XOR if m_nf4_sr else pair_offs, step_counter=step_ctr, n_rounds=int(philox_rounds))
    r_word = r0 if m_nf4_sr else r3
    r16 = torch.stack((r_word & 0xFFFF, (r_word >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
    t_prev = t_flat.detach().to(dtype=torch.float32)
    if target_mode == "bf16_kahan_sr":
        assert tgt_kahan is not None
        tk_flat = tgt_kahan.reshape(-1)
        t_eff = t_prev + (tk_flat.detach().to(torch.float32) * (1.0 / 127.0)) * bf16_half_ulp_f32(t_prev)
        t_ideal = tau_t * t_eff + (1.0 - tau_t) * w_post
        t_new = t_ideal.to(dtype=torch.bfloat16)
        t_new_f = t_new.to(dtype=torch.float32)
        t_flat.copy_(torch.where(do_tgt, t_new, t_flat))
        tk_flat.copy_(torch.where(do_tgt, pack_kahan_i8_sr(t_ideal - t_new_f, bf16_half_ulp_f32(t_new_f), r16), tk_flat))
    else:
        t_flat.copy_(torch.where(do_tgt, fp32_to_bf16_sr_u16(tau_t * t_prev + (1.0 - tau_t) * w_post, r16), t_flat))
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
    dev, step_ok = p_local.device, _step_valid_mask_cpu(lr, lr_scale, p_local.device)
    if not bool(step_ok.item()) and (not capturable or (not isinstance(lr, torch.Tensor) and lr_scale is None)):
        return tgt_kahan
    prev_step = st["step"]
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)
    eff_ls = torch.where(step_ok, torch.ones((), device=dev), torch.zeros((), device=dev)) if (capturable and lr_scale is None and isinstance(lr, torch.Tensor)) else lr_scale
    step_quant_cpu_or_eager(p_local, g_local, st, lr=lr, b1=float(beta1), b2=float(beta2), eps=float(eps), wd=float(weight_decay), base_seed=int(base_seed), capturable=bool(capturable), use_cautious=bool(use_cautious), eff_mode=int(weight_mode), state_format=str(state_format), block_size=int(block_size), philox_rounds=int(philox_rounds), m_nf4_sr=bool(m_nf4_sr), eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap), lr_scale=eff_ls, cautious_max_scale=cautious_max_scale)
    tau_t = tau.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), dtype=torch.float32, device=dev)
    do_tgt = step_ok & torch.isfinite(tau_t) & (tau_t >= 0.0) & (tau_t <= 1.0)
    if not capturable and prev_step == st["step"]:
        return tgt_kahan
    t_flat, w_post = tgt_local.reshape(-1), p_local.detach().reshape(-1).to(dtype=torch.float32)
    if tgt_local.dtype != torch.bfloat16:
        t_out = (tau_t * t_flat.detach().to(torch.float32) + (1.0 - tau_t) * w_post).to(dtype=tgt_local.dtype)
        t_flat.copy_(torch.where(do_tgt, t_out, t_flat))
        return tgt_kahan
    step_ctr = st["step"].to(device=dev, dtype=torch.int64).reshape(()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
    _apply_target_ema_bf16(t_flat, w_post, tau_t, do_tgt, target_mode=target_mode, tgt_kahan=tgt_kahan, base_seed=base_seed, step_ctr=step_ctr, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr)
    return tgt_kahan
register_target_ema_cpu_ref(step_target_ema_eager)
@dataclass
class FP8EpilogueTarget:
    """Registered output buffers and freshness tag for single-pass FP8/MXFP8 epilogue."""
    param: torch.Tensor
    mode: str
    scale_is_inv: bool = False
    fresh_step: int = -1
    row_data: torch.Tensor | None = None
    row_scale: torch.Tensor | None = None
    col_data: torch.Tensor | None = None
    col_scale: torch.Tensor | None = None
    amax_buf: torch.Tensor | None = None
    delayed_scale_update: bool = False
    default_scale: float = 1.0
    te_workspace_key: str = "weight"
    te_param_attr: str = "weight"
    col_transposed: bool = True
    swizzle_32_4_4: bool = False
    name: str = "fp8_epilogue_target"
    is_2d_block32: bool = False
    _on_fresh: list[Callable[[FP8EpilogueTarget, int], None]] = field(default_factory=list, repr=False)
    _te_unswizzle_ws: Any = field(default=None, repr=False)
    _ao_base_cls: type[Any] | None = field(default=None, repr=False)
    _ao_sub_cls: type[Any] | None = field(default=None, repr=False)
    _ao_orig_cls: type[Any] | None = field(default=None, repr=False)
    _ao_bound_loc: Any = field(default=None, repr=False)
    _ao_optimizer: Any = field(default=None, repr=False)
    def detach_ao_binding(self) -> None:
        wl, orig = self._ao_bound_loc, self._ao_orig_cls
        self._ao_bound_loc = self._ao_orig_cls = self._te_unswizzle_ws = None
        self._on_fresh.clear()
        if wl is not None:
            if hasattr(wl, "invalidate_zipsr_cache"):
                wl.invalidate_zipsr_cache()
            wl._precomputed_fp8_data = wl._precomputed_scale = None
            clear_step_provider(wl)
            if orig is not None:
                wl.__class__ = orig
    def invalidate(self) -> None:
        self.fresh_step = -1
        if self.delayed_scale_update:
            def_sc = float(self.default_scale)
            for buf in (self.row_scale, self.amax_buf):
                if buf is not None and buf.is_floating_point():
                    buf.copy_(torch.where(torch.isfinite(buf), buf, torch.full_like(buf, def_sc)))
    def is_fresh(self, step: int) -> bool:
        s = int(step)
        return s >= 0 and self.fresh_step == s
    def mark_fresh(self, step: int) -> None:
        self.fresh_step = int(step)
        for cb in self._on_fresh:
            cb(self, self.fresh_step)
    def update_delayed_scale_from_amax(self) -> None:
        if not self.delayed_scale_update or self.amax_buf is None or self.row_scale is None:
            return
        amax_f = self.amax_buf.to(dtype=torch.float32)
        valid = torch.isfinite(amax_f) & (amax_f > 0.0)
        safe = torch.clamp(torch.where(valid, amax_f, torch.ones_like(amax_f)), min=1e-12)
        comp = (safe / FP8_E4M3FN_MAX) if self.scale_is_inv else (FP8_E4M3FN_MAX / safe)
        cur = self.row_scale.to(dtype=torch.float32)
        fb = torch.where(torch.isfinite(cur) & (cur > 0.0), cur, torch.full_like(cur, float(self.default_scale)))
        self.row_scale.copy_(torch.where(valid, comp, fb).to(dtype=self.row_scale.dtype))
    def on_attach(self, optimizer: Any) -> None:
        _bind_optimizer_fp8_registry(optimizer)[id(self.param)] = self
        self._ao_optimizer = optimizer
    def on_step_pre(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def on_param_post_step(self, optimizer: Any, param: Any, group: dict[str, Any], stats: ParamStepStats | None) -> None:
        del optimizer, param, group, stats
    def on_step_post(self, optimizer: Any, step_ctx: StepContext) -> None:
        del optimizer, step_ctx
    def state_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("mode", "scale_is_inv", "fresh_step", "delayed_scale_update", "default_scale")}
    def load_state_dict(self, state: dict[str, Any]) -> None:
        for k, fn in (("mode", str), ("scale_is_inv", bool), ("fresh_step", int), ("delayed_scale_update", bool), ("default_scale", float)):
            if k in state:
                setattr(self, k, fn(state[k]))
    def on_detach(self, optimizer: Any) -> None:
        reg = getattr(optimizer, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict) and reg.get(id(self.param)) is self:
            reg.pop(id(self.param), None)
        self.detach_ao_binding()
        self.invalidate()
class FP8EpilogueHandle:
    """Lifecycle handle returned by `attach_torchao_fp8_epilogue`."""
    def __init__(
        self,
        optimizer: Any,
        targets: list[FP8EpilogueTarget],
        hook_handles: list[Any],
        *,
        on_detach: list[Callable[[], None]] | None = None,
    ) -> None:
        self._optimizer = optimizer
        self.targets = list(targets)
        self._hook_handles = list(hook_handles)
        self._on_detach = list(on_detach or ())
        self._detached = False
    def invalidate_all(self) -> None:
        for t in self.targets:
            t.invalidate()
    def detach(self) -> None:
        if self._detached:
            return
        self._detached = True
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        reg = getattr(self._optimizer, "_fp8_epilogue_targets", None)
        if isinstance(reg, dict):
            for t in self.targets:
                if reg.get(id(t.param)) is t:
                    reg.pop(id(t.param), None)
        for t in self.targets:
            t.detach_ao_binding()
        for fn in self._on_detach:
            fn()
        self.invalidate_all()
def _current_param_step(optimizer: Any, param: torch.Tensor) -> int:
    host_map = getattr(optimizer, "_param_step_host", None)
    if isinstance(host_map, dict) and id(param) in host_map:
        return int(host_map[id(param)])
    st = (getattr(optimizer, "state", None) or {}).get(param)
    if isinstance(st, dict) and "step" in st:
        sv = st["step"]
        if isinstance(sv, torch.Tensor):
            return int(sv.item()) if sv.device.type == "cpu" else int(getattr(optimizer, "_global_step", 0))
        return int(sv)
    return int(getattr(optimizer, "_global_step", 0))
def _sync_ao_target(t: FP8EpilogueTarget, step: int) -> None:
    wl = t._ao_bound_loc
    if wl is not None and t.row_data is not None and t.row_scale is not None:
        wl.set_zipsr_precomputed(t.row_data, t.row_scale, step)
def _bind_ao_loc_to_target(
    w_loc: Any, target: FP8EpilogueTarget, optimizer: Any, ao_base: type[Any], ao_sub: type[Any]
) -> None:
    orig_cls = w_loc.__class__
    if not isinstance(w_loc, ao_sub):
        w_loc.__class__ = ao_sub
    target._ao_base_cls, target._ao_sub_cls = ao_base, ao_sub
    target._ao_orig_cls = orig_cls if orig_cls is not ao_sub else (target._ao_orig_cls or ao_base)
    target._ao_bound_loc, target._ao_optimizer = w_loc, optimizer
    w_loc.attach_zipsr_cache(
        data=target.row_data, scale=target.row_scale,
        get_step=lambda opt=optimizer, t=target: _current_param_step(opt, t.param), step_tag=-1,
    )
    if _sync_ao_target not in target._on_fresh:
        target._on_fresh.append(_sync_ao_target)
def _allocate_epilogue_buffers(p_local: torch.Tensor, mode: str) -> tuple[Any, ...]:
    fp8_dt, dev = _require_fp8_dtype(), p_local.device
    shape = tuple(int(d) for d in p_local.shape)
    validate_fp8_epilogue_shape(mode, shape)
    if mode in ("mxfp8_ue8m0_rowwise", "mxfp8_ue8m0_dual"):
        r_d = torch.empty(shape, dtype=fp8_dt, device=dev)
        r_s = torch.full((shape[0], shape[1] // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev)
        if mode == "mxfp8_ue8m0_rowwise":
            return r_d, r_s, None, None, None, False
        return r_d, r_s, torch.empty((shape[1], shape[0]), dtype=fp8_dt, device=dev), torch.full((shape[1], shape[0] // MXFP8_BLOCK_SIZE), 127, dtype=torch.uint8, device=dev), None, False
    if mode in ("fp8_rowwise", "fp8_tensorwise"):
        sc_sh = (shape[0],) if mode == "fp8_rowwise" else (1,)
        return torch.empty(shape, dtype=fp8_dt, device=dev), torch.ones(sc_sh, dtype=torch.float32, device=dev), None, None, torch.zeros(sc_sh, dtype=torch.float32, device=dev), True
    raise ValueError(f"Unsupported mode={mode!r}; expected one of {SUPPORTED_FP8_EPILOGUE_MODES}")
def _realloc_target_if_needed(target: FP8EpilogueTarget, new_loc: torch.Tensor) -> None:
    if target.row_data is not None and target.row_scale is not None and tuple(int(d) for d in target.row_data.shape) == tuple(int(d) for d in new_loc.shape) and target.row_data.device == new_loc.device:
        return
    target.row_data, target.row_scale, target.col_data, target.col_scale, target.amax_buf, target.delayed_scale_update = _allocate_epilogue_buffers(new_loc, target.mode)
def _rebind_target_if_assigned(module: nn.Module, target: FP8EpilogueTarget, reg: dict[int, FP8EpilogueTarget], *, invalidate_on_change: bool = True, param_attr: str | None = None) -> bool:
    w_now = getattr(module, param_attr or target.te_param_attr, None)
    if not isinstance(w_now, torch.Tensor) or w_now is target.param:
        return False
    if reg.get(id(target.param)) is target:
        reg.pop(id(target.param), None)
    ao_base, ao_sub, ao_opt, had_ao = target._ao_base_cls, target._ao_sub_cls, target._ao_optimizer, target._ao_bound_loc is not None
    if had_ao:
        target.detach_ao_binding()
    target.param = w_now
    reg[id(w_now)] = target
    new_loc = unwrap_local(w_now)
    if had_ao and ao_base is not None and ao_sub is not None and isinstance(new_loc, ao_base):
        _realloc_target_if_needed(target, new_loc)
        _bind_ao_loc_to_target(new_loc, target, ao_opt, ao_base, ao_sub)
    if invalidate_on_change:
        target.invalidate()
    return True
def _ao_attach_zipsr_cache(self: Any, *, data: Any = None, scale: Any = None, get_step: Any = None, step_tag: int = -1) -> None:
    self._precomputed_fp8_data, self._precomputed_scale, self._fp8_step_tag = data, scale, int(step_tag)
    set_step_provider(self, get_step)
def _ao_set_zipsr_precomputed(self: Any, data: torch.Tensor, scale: torch.Tensor, step_tag: int) -> None:
    self._precomputed_fp8_data, self._precomputed_scale, self._fp8_step_tag = data, scale, int(step_tag)
def _ao_invalidate_zipsr_cache(self: Any) -> None:
    self._fp8_step_tag = -1
def _rebuild_precomputed_fp8_weight(base_cls: type[Any], raw_tensor: torch.Tensor, state: dict[str, Any] | None = None) -> Any:
    sub_cls = make_precomputed_fp8_weight_cls(base_cls)
    obj = torch.Tensor._make_subclass(sub_cls, raw_tensor, require_grad=bool(raw_tensor.requires_grad))
    if state:
        obj.__dict__.update(state)
    obj._precomputed_fp8_data = obj._precomputed_scale = None
    obj._fp8_step_tag = -1
    clear_step_provider(obj)
    return obj
def _build_ao_hit_metadata(pre_scale: torch.Tensor) -> Any | None:
    try:
        from torchao.float8.fsdp_utils import Float8AllGatherMetadata
    except Exception:
        return (pre_scale,)
    try:
        return (Float8AllGatherMetadata(pre_scale),)
    except TypeError:
        return None
def make_precomputed_fp8_weight_cls(base_cls: type[Any]) -> type[Any]:
    """Build cached, picklable dynamic-FP8 tensor subclass skipping redundant cast when fresh."""
    cached = _PRECOMPUTED_FP8_CLS_CACHE.get(base_cls)
    if cached is not None:
        return cached
    base_fn = getattr(base_cls, "fsdp_pre_all_gather", None)
    sig_params = list(inspect.signature(base_fn).parameters.values()) if base_fn is not None else []
    is_5arg = len(sig_params) >= 6 or (len(sig_params) == 5 and sig_params[0].name != "self")
    if is_5arg:
        def _fsdp_pre_all_gather(self: Any, mesh: Any, orig_size: Any, contig_stride: Any, module: Any, mp_policy: Any) -> Any:
            pd, ps = getattr(self, "_precomputed_fp8_data", None), getattr(self, "_precomputed_scale", None)
            gs, tag = get_step_provider(self), getattr(self, "_fp8_step_tag", -1)
            cur = int(gs()) if gs is not None else None
            msz = int(mesh.size()) if hasattr(mesh, "size") else 1
            even = pd is not None and orig_size is not None and len(orig_size) >= 1 and int(pd.shape[0]) * msz == int(orig_size[0])
            if pd is not None and ps is not None and cur is not None and tag == cur and even:
                meta = _build_ao_hit_metadata(ps)
                if meta is not None:
                    return (pd,), meta
            return base_cls.fsdp_pre_all_gather(self, mesh, orig_size, contig_stride, module, mp_policy)
    else:
        def _fsdp_pre_all_gather(self: Any, mesh: Any) -> Any:  # type: ignore[misc]
            pd, ps = getattr(self, "_precomputed_fp8_data", None), getattr(self, "_precomputed_scale", None)
            gs, tag = get_step_provider(self), getattr(self, "_fp8_step_tag", -1)
            cur = int(gs()) if gs is not None else None
            if pd is not None and ps is not None and cur is not None and tag == cur:
                return (pd,), (ps,)
            return base_cls.fsdp_pre_all_gather(self, mesh)
    def _reduce_ex(self: Any, _proto: int) -> Any:
        raw = torch.Tensor._make_subclass(torch.Tensor, self.detach(), require_grad=bool(self.requires_grad))
        skip = ("_precomputed_fp8_data", "_precomputed_scale", "_fp8_step_tag", "_zipsr_get_step")
        state = {k: v for k, v in getattr(self, "__dict__", {}).items() if k not in skip}
        return (_rebuild_precomputed_fp8_weight, (base_cls, raw, state))
    cls_name = f"_ZipSRPrecomputed_{base_cls.__name__}"
    sub_cls = type(cls_name, (base_cls,), {
        "__module__": __name__, "__qualname__": cls_name,
        "__reduce_ex__": _reduce_ex, "attach_zipsr_cache": _ao_attach_zipsr_cache,
        "set_zipsr_precomputed": _ao_set_zipsr_precomputed,
        "invalidate_zipsr_cache": _ao_invalidate_zipsr_cache,
        "fsdp_pre_all_gather": _fsdp_pre_all_gather,
    })
    globals()[cls_name] = sub_cls
    _PRECOMPUTED_FP8_CLS_CACHE[base_cls] = sub_cls
    return sub_cls
def _default_torchao_predicate(module: nn.Module) -> bool:
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor):
        return False
    wl = unwrap_local(w)
    if wl.ndim != 2 or wl.dtype != torch.bfloat16:
        return False
    cn = module.__class__.__name__
    return "Float8Linear" in cn or "MXLinear" in cn or type(wl).__name__ == "WeightWithDynamicFloat8CastTensor"
def _bind_optimizer_fp8_registry(optimizer: Any) -> dict[int, FP8EpilogueTarget]:
    if not hasattr(optimizer, "_global_step"):
        optimizer._global_step = 0
    reg = getattr(optimizer, "_fp8_epilogue_targets", None)
    if not isinstance(reg, dict):
        reg = {}
        optimizer._fp8_epilogue_targets = reg
    return reg
def _collect_fp8_matches(model: nn.Module, pred: Callable[[nn.Module], bool], ao_base: type[Any] | None, mode: str, allow_shadow_cache: bool) -> list[tuple[nn.Module, torch.Tensor, torch.Tensor, bool]]:
    matched: list[tuple[nn.Module, torch.Tensor, torch.Tensor, bool]] = []
    for mod in model.modules():
        w = getattr(mod, "weight", None) if pred(mod) else None
        if not isinstance(w, torch.Tensor):
            continue
        wl = unwrap_local(w)
        is_ao = ao_base is not None and isinstance(wl, ao_base)
        if is_ao and mode.startswith("mxfp8"):
            raise ValueError(f"WeightWithDynamicFloat8CastTensor incompatible with mode={mode!r}.")
        if not is_ao and not allow_shadow_cache:
            raise ValueError(f"Module {mod.__class__.__name__} uses non-FSDP2 weight {type(wl).__name__}; pass allow_shadow_cache=True to opt in.")
        validate_fp8_epilogue_shape(mode, tuple(int(d) for d in wl.shape))
        matched.append((mod, w, wl, is_ao))
    return matched
def _register_fp8_module_target(mod: nn.Module, w: torch.Tensor, wl: torch.Tensor, is_ao: bool, optimizer: Any, reg: dict[int, FP8EpilogueTarget], mode: str, scale_is_inv: bool, ao_base: type[Any] | None, ao_sub: type[Any] | None) -> tuple[FP8EpilogueTarget, list[Any], Callable[[], None]]:
    r_d, r_s, c_d, c_s, amax, delayed = _allocate_epilogue_buffers(wl, mode)
    tgt = FP8EpilogueTarget(param=w, mode=mode, scale_is_inv=bool(scale_is_inv), row_data=r_d, row_scale=r_s, col_data=c_d, col_scale=c_s, amax_buf=amax, delayed_scale_update=delayed)
    if is_ao and ao_base is not None and ao_sub is not None:
        _bind_ao_loc_to_target(wl, tgt, optimizer, ao_base, ao_sub)
    reg[id(w)] = tgt
    def _pre(m: nn.Module, _args: Any, t: FP8EpilogueTarget = tgt, opt: Any = optimizer) -> None:
        _rebind_target_if_assigned(m, t, reg, invalidate_on_change=True)
        set_cached_fp8(m, (t.row_data, t.row_scale)) if t.is_fresh(_current_param_step(opt, t.param)) else clear_cached_fp8(m)
    def _post(m: nn.Module, _inc: Any, t: FP8EpilogueTarget = tgt) -> None:
        _rebind_target_if_assigned(m, t, reg, invalidate_on_change=True)
        t.invalidate()
    return tgt, [mod.register_forward_pre_hook(_pre), mod.register_load_state_dict_post_hook(_post)], (lambda m=mod: clear_cached_fp8(m))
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
    ao_sub = make_precomputed_fp8_weight_cls(ao_base) if ao_base is not None else None
    matched = _collect_fp8_matches(model, module_predicate or _default_torchao_predicate, ao_base, mode, allow_shadow_cache)
    _maybe_warn_small_mxfp8_dim(mode, [tuple(int(d) for d in wl.shape) for _, _, wl, _ in matched], warn_small_dim=warn_small_dim)
    if any(not is_ao for _, _, _, is_ao in matched) and allow_shadow_cache:
        warnings.warn("attach_torchao_fp8_epilogue(..., allow_shadow_cache=True) attached shadow FP8 buffers.", UserWarning, stacklevel=2)
    reg, targets, hooks, on_detach = _bind_optimizer_fp8_registry(optimizer), [], [], []
    for mod, w, wl, is_ao in matched:
        tgt, hs, fn = _register_fp8_module_target(mod, w, wl, is_ao, optimizer, reg, mode, scale_is_inv, ao_base, ao_sub)
        targets.append(tgt)
        hooks.extend(hs)
        on_detach.append(fn)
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
def _collect_validated_ema_pairs(student_encoder: nn.Module, target_encoder: nn.Module, optimizer: Any, strict_pairs: bool) -> tuple[list[tuple[str, nn.Parameter, nn.Parameter]], tuple[str, ...]]:
    opt_pids = {id(p) for g in getattr(optimizer, "param_groups", ()) for p in g.get("params", ())}
    stu_map = {_canonical_fqn(n): p for n, p in student_encoder.named_parameters()}
    tgt_map = {_canonical_fqn(n): p for n, p in target_encoder.named_parameters()}
    un_stu, un_tgt = tuple(sorted(set(stu_map) - set(tgt_map))), tuple(sorted(set(tgt_map) - set(stu_map)))
    if strict_pairs and (un_stu or un_tgt):
        raise ValueError(f"strict_pairs=True mismatch: student_only={list(un_stu)}, target_only={list(un_tgt)}")
    validated: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    for name in sorted(set(stu_map) & set(tgt_map)):
        ps, pt = stu_map[name], tgt_map[name]
        if id(ps) not in opt_pids:
            if strict_pairs:
                raise ValueError(f"strict_pairs=True: student param {name!r} not in optimizer.")
            continue
        if pt.requires_grad:
            raise ValueError(f"Target param {name!r} must have requires_grad=False.")
        sl, tl = unwrap_local(ps), unwrap_local(pt)
        if sl.shape != tl.shape or sl.device != tl.device or sl.dtype != tl.dtype:
            raise ValueError(f"Student/Target mismatch for {name!r}: {tuple(sl.shape)}/{sl.device}/{sl.dtype} vs {tuple(tl.shape)}/{tl.device}/{tl.dtype}")
        if sl.numel() > 0 and sl.data_ptr() == tl.data_ptr():
            raise ValueError(f"Student and Target param {name!r} alias storage (same data_ptr).")
        validated.append((name, ps, pt))
    return validated, un_stu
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
def attach_target_encoder_ema_epilogue(student_encoder: nn.Module, target_encoder: nn.Module, optimizer: Any, *, tau: float | torch.Tensor = 0.996, target_mode: TargetEMAMode = "bf16_sr", strict_pairs: bool = False) -> TargetEMAEpilogueHandle:
    """Pair `student_encoder` and `target_encoder` params for fused single-pass Target-EMA updates."""
    from ..core.config import validate_config_matrix
    validate_config_matrix(m_codebook=str(getattr(optimizer, "m_codebook", "nf4")), target_ema=True)
    validate_target_ema_mode(target_mode)
    init_tau, tau_bufs, init_ref = _resolve_init_tau(tau)
    validated, un_stu = _collect_validated_ema_pairs(student_encoder, target_encoder, optimizer, strict_pairs)
    primary_tau, reg, targets = init_ref, _bind_optimizer_target_ema_registry(optimizer), []
    for name, ps, pt in validated:
        tl = unwrap_local(pt)
        if tl.device not in tau_bufs:
            tau_bufs[tl.device] = init_ref.detach().to(device=tl.device, dtype=torch.float32).clone().reshape(()) if init_ref is not None else torch.tensor(float(init_tau if init_tau is not None else 0.996), dtype=torch.float32, device=tl.device)
        primary_tau = tau_bufs[tl.device] if primary_tau is None else primary_tau
        tk = torch.zeros_like(tl, dtype=torch.int8) if (target_mode == "bf16_kahan_sr" and tl.dtype == torch.bfloat16) else None
        tgt = TargetEMAEpilogueTarget(ps, pt, tau_bufs[tl.device], target_mode=target_mode, tgt_kahan=tk, name=name)
        reg[id(ps)] = tgt
        targets.append(tgt)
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
