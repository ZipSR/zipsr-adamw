# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""PyTorch FSDP2 post-reduce-scatter `step_in_backward` controller with zero-sync AGC."""
from __future__ import annotations
import contextlib
import math
import warnings
from collections.abc import Iterator
from typing import Any, Literal
import torch
import torch.distributed as dist
import torch.nn as nn
from ..core.grad_source import validate_main_grad_controller_compat
from ..core.primitives import get_device_module, is_accelerator_tensor
from ..core.primitives import is_dtensor as _is_dtensor
from ..core.primitives import unwrap_local as _unwrap_local
from ..runtime.host_dma import create_device_stream
ClipMode = Literal["agc_row", "ema_norm", "per_param_norm", "none"]
NonFinitePolicy = Literal["raise", "warn"]
def _is_partial_placement(pl: Any) -> bool:
    try:
        from torch.distributed.tensor.placement_types import Partial
        if isinstance(pl, Partial):
            return True
    except Exception:
        pass
    return type(pl).__name__ == "Partial"
def _is_non_zero_shard_placement(pl: Any) -> int | None:
    """Return shard dim if `pl` is `Shard(dim)` with `dim != 0`, else None."""
    try:
        from torch.distributed.tensor.placement_types import Shard
        if isinstance(pl, Shard):
            dim = int(pl.dim)
            return dim if dim != 0 else None
    except Exception:
        pass
    if type(pl).__name__ == "Shard" and hasattr(pl, "dim"):
        dim = int(pl.dim)
        return dim if dim != 0 else None
    return None
def _base_optimizer(opt: Any) -> Any:
    return getattr(opt, "base_optimizer", opt) if type(opt).__name__ == "CPUOffloadZipSR" else opt
def _resolve_ema_slots(opt_state: dict[str, Any], dev: torch.device, init_norm: float) -> tuple[torch.Tensor, torch.Tensor]:
    ema_slot = opt_state.get("ema_grad_norm")
    if isinstance(ema_slot, torch.Tensor):
        ema_prev = ema_slot.to(device=dev, dtype=torch.float32)
    else:
        ema_prev = torch.full((), init_norm, dtype=torch.float32, device=dev)
        opt_state["ema_grad_norm"] = ema_prev
    step_slot = opt_state.get("ema_norm_step")
    if isinstance(step_slot, torch.Tensor):
        ema_step = step_slot.to(device=dev, dtype=torch.int64)
    else:
        ema_step = torch.zeros((), dtype=torch.int64, device=dev)
        opt_state["ema_norm_step"] = ema_step
    return ema_prev, ema_step
def _storage_sig(p: nn.Parameter) -> tuple[int, int, str] | None:
    p_loc = _unwrap_local(p)
    try:
        st = p_loc.untyped_storage()
        nb = int(st.nbytes())
        return (int(st.data_ptr()), nb, str(p_loc.device)) if nb > 0 else None
    except Exception:
        return None
def _collect_unique_and_tied_params(root_module: nn.Module) -> tuple[list[nn.Parameter], set[int]]:
    unique: list[nn.Parameter] = []
    id_cnt: dict[int, int] = {}
    by_st: dict[tuple[int, int, str], list[int]] = {}
    for _n, p in root_module.named_parameters(remove_duplicate=False):
        if not p.requires_grad:
            continue
        id_cnt[id(p)] = id_cnt.get(id(p), 0) + 1
        if id_cnt[id(p)] != 1:
            continue
        unique.append(p)
        if (sig := _storage_sig(p)) is not None:
            by_st.setdefault(sig, []).append(id(p))
    tied = {pid for pid, cnt in id_cnt.items() if cnt > 1}
    for pids in by_st.values():
        if len(pids) > 1:
            tied.update(pids)
    return unique, tied
def _validate_fsdp2_controller_guards(
    root_module: nn.Module, optimizer: Any, scaler: Any, global_max_grad_norm: float | None
) -> Any:
    _check_not_compiled(root_module)
    base_opt = _base_optimizer(optimizer)
    if _is_scaler_enabled(scaler) or _is_scaler_enabled(getattr(optimizer, "_grad_scaler", None) or getattr(base_opt, "_grad_scaler", None)):
        raise ValueError("FSDP2 step_in_backward cannot be combined with an enabled GradScaler (requires global post-backward unscale and inf check). Use BF16 without GradScaler.")
    if global_max_grad_norm is not None:
        raise ValueError("Global max_grad_norm is incompatible with step_in_backward; select clip_mode='agc_row' or 'ema_norm'.")
    seen_pl: set[int] = set()
    for owner in (optimizer, base_opt):
        for pl in (getattr(owner, "_plugins", None) or {}).values():
            if id(pl) in seen_pl:
                continue
            seen_pl.add(id(pl))
            if type(pl).__name__ in ("NonFiniteGradGuard", "HostAnchorW0"):
                raise ValueError(f"FSDP2StepInBackwardController does not support plugin {type(pl).__name__} (finish_step() does not compute per-shard lr_scale or dispatch on_step_post).")
    if getattr(base_opt, "_step_controller", None) is not None:
        raise ValueError("FSDP2StepInBackwardController cannot be attached when optimizer._step_controller is already active (causes dual post_accumulate_grad_hook starvation). Pass create_step_controller=False to build_zipsr_adamw().")
    ddp_cls = nn.parallel.DistributedDataParallel
    if isinstance(root_module, ddp_cls) or any(isinstance(m, ddp_cls) for m in root_module.modules()):
        raise ValueError("DDP fires post_accumulate_grad_hook before bucket all-reduce. Use FSDP2 (fully_shard) or DDPTransientFP32GradController without step_in_backward.")
    if not hasattr(root_module, "set_requires_gradient_sync") or not hasattr(root_module, "set_post_optim_event"):
        raise TypeError("root_module must be wrapped with PyTorch FSDP2 (torch.distributed.fsdp.fully_shard).")
    return base_opt
def _single_dtensor_clip_mode(p: nn.Parameter, agc_exempt_1d: bool, strict: bool, warned: list[bool]) -> ClipMode:
    p_loc = _unwrap_local(p)
    if p_loc.ndim < 2 and not agc_exempt_1d:
        has_s0 = any(getattr(pl, "dim", None) == 0 and type(pl).__name__ == "Shard" for pl in getattr(p, "placements", ()))
        if has_s0 and strict:
            raise ValueError("clip_mode='agc_row' with agc_exempt_1d=False is not Shard(0)-invariant on 1D DTensor parameters.")
        return "ema_norm" if has_s0 else "agc_row"
    if p_loc.ndim >= 2:
        bad = next((bd for pl in p.placements if (bd := _is_non_zero_shard_placement(pl)) is not None), None)  # type: ignore[attr-defined]
        if bad is None:
            return "agc_row"
        if strict:
            raise ValueError(f"clip_mode='agc_row' requires Shard(0) placement on 2D+ parameters; found Shard({bad}). Use clip_mode='ema_norm' or strict_shard_invariant=False.")
        if not warned[0]:
            warned[0] = True
            warnings.warn(f"Falling back to clip_mode='ema_norm' for Shard({bad}) parameter because strict_shard_invariant=False.", UserWarning, stacklevel=3)
        return "ema_norm"
    return "agc_row"
def _resolve_param_clip_modes(params: list[nn.Parameter], base_mode: ClipMode, agc_exempt_1d: bool, strict_shard_invariant: bool) -> dict[int, ClipMode]:
    warned = [False]
    return {id(p): (_single_dtensor_clip_mode(p, agc_exempt_1d, strict_shard_invariant, warned) if (base_mode == "agc_row" and _is_dtensor(p)) else base_mode) for p in params}
def _compute_param_shard_world_size(p: nn.Parameter, process_group: Any | None) -> int:
    if not _is_dtensor(p):
        return int(dist.get_world_size(group=process_group)) if (dist.is_available() and dist.is_initialized()) else 1
    mesh, pls = getattr(p, "device_mesh", None), getattr(p, "placements", ())
    if mesh is None or not pls:
        return 1
    deg = math.prod(int(mesh.size(m)) for m, pl in enumerate(pls) if type(pl).__name__ == "Shard" and int(pl.dim) == 0)
    return max(1, deg)
def _resolve_ema_src_world_size(
    state_map: dict[Any, Any], meta: Any, source_world_size: int | None, target_world_size: int, mode: str
) -> int | None:
    recorded_ws = int(meta["ema_world_size"]) if (isinstance(meta, dict) and meta.get("ema_world_size") is not None) else None
    per_param_ws = sorted({int(st["ema_world_size"]) for st in state_map.values() if isinstance(st, dict) and "ema_grad_norm" in st and st.get("ema_world_size") is not None})
    if recorded_ws is None and len(per_param_ws) == 1:
        recorded_ws = per_param_ws[0]
    if source_world_size is not None and recorded_ws is not None and recorded_ws == target_world_size and recorded_ws != source_world_size:
        return target_world_size
    if source_world_size is not None:
        return source_world_size
    if recorded_ws is not None:
        return recorded_ws
    if len(per_param_ws) > 1:
        raise ValueError(f"Conflicting per-param ema_world_size values in checkpoint: {per_param_ws}. Pass source_world_size=... explicitly.")
    if mode == "raise":
        raise ValueError("Checkpoint contains shard-local ema_grad_norm but lacks ema_world_size metadata. Pass source_world_size=... explicitly or use mode='reset'/'rescale'.")
    return None
class ZeroSyncInBackwardClipper:
    """Device-resident, zero-`.item()` per-parameter gradient clipper with NaN fuse."""
    def __init__(
        self,
        *,
        clip_mode: ClipMode = "agc_row",
        agc_clip_factor: float = 0.02,
        agc_eps: float = 1e-3,
        agc_exempt_1d: bool = True,
        ema_beta: float = 0.99,
        ema_clip_mult: float = 3.0,
        ema_warmup_steps: int = 10,
        ema_min_norm: float = 1e-3,
        per_param_clip_norm: float | None = None,
    ) -> None:
        if clip_mode not in ("agc_row", "ema_norm", "per_param_norm", "none"):
            raise ValueError(f"Unsupported clip_mode={clip_mode!r}")
        if clip_mode == "per_param_norm" and (
            per_param_clip_norm is None or float(per_param_clip_norm) <= 0.0
        ):
            raise ValueError("clip_mode='per_param_norm' requires per_param_clip_norm > 0")
        self.clip_mode: ClipMode = clip_mode
        self.agc_clip_factor = float(agc_clip_factor)
        self.agc_eps = float(agc_eps)
        self.agc_exempt_1d = bool(agc_exempt_1d)
        self.ema_beta = float(ema_beta)
        self.ema_clip_mult = float(ema_clip_mult)
        self.ema_warmup_steps = int(ema_warmup_steps)
        self.ema_min_norm = float(ema_min_norm)
        self.per_param_clip_norm = (
            float(per_param_clip_norm) if per_param_clip_norm is not None else None
        )
    def _clip_agc_row(self, w_local: torch.Tensor, g_local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g_f32 = g_local.detach().to(dtype=torch.float32)
        if g_local.ndim <= 1 and self.agc_exempt_1d:
            is_fin = torch.isfinite(torch.linalg.vector_norm(g_f32, ord=2))
            return torch.where(is_fin, g_local.detach(), torch.zeros_like(g_local)), is_fin
        dims = None if g_local.ndim <= 1 else tuple(range(1, g_local.ndim))
        w_norm = torch.clamp(torch.linalg.vector_norm(w_local.detach().to(dtype=torch.float32), ord=2, dim=dims, keepdim=(dims is not None)), min=self.agc_eps)
        g_norm = torch.linalg.vector_norm(g_f32, ord=2, dim=dims, keepdim=(dims is not None))
        is_fin = torch.isfinite(g_norm).all()
        scale = torch.clamp((self.agc_clip_factor * w_norm) / (g_norm + 1e-6), max=1.0)
        return torch.where(is_fin, (g_f32 * scale).to(dtype=g_local.dtype), torch.zeros_like(g_local)), is_fin
    def _clip_ema_norm(self, g_local: torch.Tensor, opt_state: dict[str, Any], *, world_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        g_f32 = g_local.detach().to(dtype=torch.float32)
        g_norm = torch.linalg.vector_norm(g_f32, ord=2)
        is_fin = torch.isfinite(g_norm)
        ema_prev, ema_step = _resolve_ema_slots(opt_state, g_local.device, self.ema_min_norm)
        opt_state["ema_world_size"] = int(world_size) if world_size is not None else (int(dist.get_world_size()) if (dist.is_available() and dist.is_initialized()) else 1)
        step_next = ema_step + is_fin.to(dtype=torch.int64)
        opt_state["ema_norm_step"].copy_(step_next.to(device=opt_state["ema_norm_step"].device, dtype=opt_state["ema_norm_step"].dtype))
        in_warmup = step_next <= self.ema_warmup_steps
        thresh = self.ema_clip_mult * torch.clamp(ema_prev, min=self.ema_min_norm)
        ema_tgt = torch.where(in_warmup, g_norm, torch.minimum(g_norm, thresh))
        ema_cand = torch.where(is_fin & (step_next == 1), g_norm, self.ema_beta * ema_prev + (1.0 - self.ema_beta) * ema_tgt)
        opt_state["ema_grad_norm"].copy_(torch.where(is_fin, ema_cand, ema_prev).to(device=opt_state["ema_grad_norm"].device, dtype=opt_state["ema_grad_norm"].dtype))
        scale = torch.where(in_warmup, torch.ones_like(g_norm), torch.clamp(thresh / (g_norm + 1e-6), max=1.0))
        return torch.where(is_fin, (g_f32 * scale).to(dtype=g_local.dtype), torch.zeros_like(g_local)), is_fin
    def clip(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        *,
        opt_state: dict[str, Any] | None = None,
        mode_override: ClipMode | None = None,
        world_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Clip local shard gradient with zero host sync; returns `(clipped_grad, is_finite_0d)`."""
        mode: ClipMode = self.clip_mode if mode_override is None else mode_override
        w_loc = _unwrap_local(param)
        g_loc = _unwrap_local(grad)
        if mode == "agc_row":
            return self._clip_agc_row(w_loc, g_loc)
        if mode == "ema_norm":
            if opt_state is None:
                opt_state = {}
            return self._clip_ema_norm(g_loc, opt_state, world_size=world_size)
        if mode == "per_param_norm":
            assert self.per_param_clip_norm is not None
            g_f32 = g_loc.detach().to(dtype=torch.float32)
            g_norm = torch.linalg.vector_norm(g_f32, ord=2)
            is_fin = torch.isfinite(g_norm)
            scale = torch.clamp(self.per_param_clip_norm / (g_norm + 1e-6), max=1.0)
            clipped = (g_f32 * scale).to(dtype=g_loc.dtype)
            return torch.where(is_fin, clipped, torch.zeros_like(g_loc)), is_fin
        g_norm = torch.linalg.vector_norm(g_loc.detach().to(dtype=torch.float32), ord=2)
        is_fin = torch.isfinite(g_norm)
        safe_g = torch.where(is_fin, g_loc.detach(), torch.zeros_like(g_loc))
        return safe_g, is_fin
_COMPILE_INCOMPAT_MSG: str = (
    "FSDP2StepInBackwardController is incompatible with torch.compile / compiled_autograd "
    "because in-backward Triton weight mutation and sharded_param.grad=None violate AOTAutograd capture."
)
def _is_cuda_graph_capturing() -> bool:
    cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    if not (torch.cuda.is_available() and callable(cap_fn)):
        return False
    try:
        return bool(cap_fn())
    except Exception:
        return False
def check_not_graph_capturing(*, is_capturing: bool | None = None) -> None:
    """Fail closed when CUDA Graph capture is active under FSDP2 step-in-backward."""
    if _is_cuda_graph_capturing() if is_capturing is None else bool(is_capturing):
        raise RuntimeError(
            "FSDP2StepInBackwardController is incompatible with CUDA Graph capture "
            "(post-reduce-scatter hooks mutate sharded weights and clear .grad outside graph pools)."
        )
def _check_not_compiled(root_module: nn.Module, *, is_capturing: bool | None = None) -> None:
    check_not_graph_capturing(is_capturing=is_capturing)
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling") and torch.compiler.is_compiling():
        raise RuntimeError(_COMPILE_INCOMPAT_MSG)
    dynamo_mod = getattr(torch, "_dynamo", None)
    if dynamo_mod is None:
        return
    if bool(getattr(getattr(dynamo_mod, "config", None), "compiled_autograd", False)):
        raise RuntimeError(_COMPILE_INCOMPAT_MSG)
    opt_mod_cls = getattr(getattr(dynamo_mod, "eval_frame", None), "OptimizedModule", None)
    if opt_mod_cls is not None and (isinstance(root_module, opt_mod_cls) or any(isinstance(m, opt_mod_cls) for m in root_module.modules())):
        raise RuntimeError(_COMPILE_INCOMPAT_MSG)
def _is_scaler_enabled(scaler: Any) -> bool:
    if scaler is None:
        return False
    is_en = getattr(scaler, "is_enabled", None)
    if callable(is_en):
        return bool(is_en())
    return bool(is_en)
def _validate_fsdp2_param_layout(params: list[nn.Parameter], base_opt: Any, pg: Any | None) -> None:
    has_cpu = any(_unwrap_local(p).device.type == "cpu" for p in params)
    is_cpu_mesh = any(_is_dtensor(p) and getattr(getattr(p, "device_mesh", None), "device_type", "") == "cpu" for p in params)
    is_pure_gloo = is_cpu_mesh or (dist.is_available() and dist.is_initialized() and dist.get_backend(group=pg) == "gloo" and not (torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())))
    if has_cpu and not is_pure_gloo:
        warnings.warn("FSDP2 CPUOffloadPolicy with post_accumulate_grad_hooks forces synchronous non_blocking=False D2H copies per parameter in PyTorch FSDP2.", UserWarning, stacklevel=3)
    if any(_is_dtensor(p) for p in params):
        if dist.is_available() and dist.is_initialized() and dist.get_world_size(group=pg) > 1:
            non_dt = [p for p in params if not _is_dtensor(p)]
            if non_dt:
                raise ValueError(f"FSDP2StepInBackwardController found {len(non_dt)} non-DTensor trainable parameter(s) on an FSDP2 module (likely ignored_params); unsharded params would step on unreduced local gradients.")
        if str(getattr(base_opt, "state_format", "")) != "subclass":
            raise ValueError("FSDP2 DTensor step_in_backward requires state_format='auto' or 'subclass' (ZipSRState4Bit).")
class FSDP2StepInBackwardController:
    """Post-reduce-scatter `step_in_backward` orchestrator for PyTorch `FSDP2` (`fully_shard`)."""
    def __init__(
        self,
        root_module: nn.Module,
        optimizer: Any,
        *,
        grad_accum: int = 1,
        clip_mode: ClipMode = "agc_row",
        agc_clip_factor: float = 0.02,
        agc_eps: float = 1e-3,
        agc_exempt_1d: bool = True,
        ema_beta: float = 0.99,
        ema_clip_mult: float = 3.0,
        ema_warmup_steps: int = 10,
        ema_min_norm: float = 1e-3,
        per_param_clip_norm: float | None = None,
        strict_shard_invariant: bool = True,
        on_nonfinite: NonFinitePolicy = "raise",
        scaler: Any = None,
        global_max_grad_norm: float | None = None,
        process_group: Any | None = None,
        install_hooks_now: bool = True,
    ) -> None:
        if int(grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
        if on_nonfinite not in ("raise", "warn"):
            raise ValueError(f"on_nonfinite must be 'raise' or 'warn', got {on_nonfinite!r}")
        self.root_module = root_module
        self.optimizer = optimizer
        self.grad_accum = int(grad_accum)
        self.strict_shard_invariant, self.on_nonfinite, self.process_group = bool(strict_shard_invariant), on_nonfinite, process_group
        self.clipper = ZeroSyncInBackwardClipper(clip_mode=clip_mode, agc_clip_factor=agc_clip_factor, agc_eps=agc_eps, agc_exempt_1d=agc_exempt_1d, ema_beta=ema_beta, ema_clip_mult=ema_clip_mult, ema_warmup_steps=ema_warmup_steps, ema_min_norm=ema_min_norm, per_param_clip_norm=per_param_clip_norm)
        base_opt = _validate_fsdp2_controller_guards(root_module, optimizer, scaler, global_max_grad_norm)
        validate_main_grad_controller_compat(bool(getattr(base_opt, "use_main_grad", False)), self)
        self._all_params, self._tied_param_ids = _collect_unique_and_tied_params(root_module)
        _validate_fsdp2_param_layout(self._all_params, base_opt, self.process_group)
        self._param_clip_mode = _resolve_param_clip_modes(self._all_params, self.clipper.clip_mode, self.clipper.agc_exempt_1d, self.strict_shard_invariant)
        self._hook_handles: list[Any] = []
        self._step_enabled, self._awaiting_finish_step = False, False
        self._sync_stack: list[Any] = []
        self._stepped_this_iter: set[int] = set()
        self._last_optim_event: Any = None
        self._last_optim_events: dict[Any, Any] = {}
        self._optim_streams: dict[tuple[str, int], Any] = {}
        self._local_nonfinite_count: torch.Tensor | None = None
        self._nonfinite_dev: torch.device | None = None
        if install_hooks_now:
            self.install_hooks()
    def _get_nonfinite_counter(self, device: torch.device) -> torch.Tensor:
        if self._local_nonfinite_count is None or self._local_nonfinite_count.device != device:
            self._local_nonfinite_count = torch.zeros((), dtype=torch.int64, device=device)
            self._nonfinite_dev = device
        return self._local_nonfinite_count
    def _get_optim_stream(self, device: torch.device) -> Any:
        mod = get_device_module(device)
        idx = int(device.index if device.index is not None else mod.current_device())
        key = (device.type, idx)
        st = self._optim_streams.get(key)
        if st is None:
            st = create_device_stream(device)
            self._optim_streams[key] = st
        return st
    def _run_clip_and_step(self, sharded_param: nn.Parameter, grad: torch.Tensor, dev: torch.device, mode_p: ClipMode, eff_ws: int) -> None:
        opt_st = self.optimizer.state.setdefault(sharded_param, {})
        clipped_g, is_fin = self.clipper.clip(sharded_param, grad, opt_state=opt_st, mode_override=mode_p, world_size=eff_ws)
        self._get_nonfinite_counter(dev).add_((~is_fin).to(dtype=torch.int64))
        self.optimizer.step_single_param(sharded_param, grad_override=clipped_g, lr_scale=is_fin.to(dtype=torch.float32))
    def _step_on_offload_stream(self, sp: nn.Parameter, grad: torch.Tensor, g_loc: torch.Tensor, dev: torch.device, mode_p: ClipMode, eff_ws: int) -> None:
        mod, opt_s = get_device_module(dev), self._get_optim_stream(dev)
        opt_s.wait_stream(mod.current_stream(dev))
        if hasattr(g_loc, "record_stream"):
            g_loc.record_stream(opt_s)
        with mod.stream(opt_s):
            self._run_clip_and_step(sp, grad, dev, mode_p, eff_ws)
            ev = opt_s.record_event()
            self._last_optim_events[(dev.type, int(dev.index if dev.index is not None else mod.current_device()))] = ev
            self._last_optim_event = ev
    def _step_one_sharded_param(self, sharded_param: nn.Parameter) -> None:
        grad = sharded_param.grad
        if grad is None:
            return
        if _is_dtensor(grad) and any(_is_partial_placement(pl) for pl in grad.placements):  # type: ignore[attr-defined]
            raise RuntimeError("Received unreduced Partial DTensor gradient in FSDP2 step_in_backward hook.")
        if (pid := id(sharded_param)) in self._stepped_this_iter:
            return
        p_loc, g_loc = _unwrap_local(sharded_param), _unwrap_local(grad)
        mode_p, eff_ws = self._param_clip_mode.get(pid, self.clipper.clip_mode), _compute_param_shard_world_size(sharded_param, self.process_group)
        if type(self.optimizer).__name__ == "CPUOffloadZipSR" and is_accelerator_tensor(p_loc):
            self._step_on_offload_stream(sharded_param, grad, g_loc, p_loc.device, mode_p, eff_ws)
        else:
            if is_accelerator_tensor(p_loc) and hasattr(g_loc, "record_stream"):
                g_loc.record_stream(get_device_module(p_loc.device).current_stream(p_loc.device))
            self._run_clip_and_step(sharded_param, grad, p_loc.device, mode_p, eff_ws)
        sharded_param.grad = None
        self._stepped_this_iter.add(pid)
    def _make_fsdp2_hook(self, param: nn.Parameter) -> Any:
        def _hook(p: torch.Tensor) -> None:
            if not self._step_enabled:
                return
            _check_not_compiled(self.root_module)
            self._step_one_sharded_param(param)
        return _hook
    def install_hooks(self) -> None:
        """Install post-reduce-scatter hooks on all non-tied trainable parameters."""
        self.remove_hooks()
        _check_not_compiled(self.root_module)
        for p in self._all_params:
            if id(p) in self._tied_param_ids:
                continue
            if hasattr(p, "register_post_accumulate_grad_hook"):
                self._hook_handles.append(
                    p.register_post_accumulate_grad_hook(self._make_fsdp2_hook(p))
                )
    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()
    @contextlib.contextmanager
    def microstep_context(self, microstep_idx: int) -> Iterator[None]:
        """Toggle FSDP2 `set_requires_gradient_sync` and hook stepping across `grad_accum`."""
        ms_i = int(microstep_idx)
        if not (0 <= ms_i < self.grad_accum):
            raise ValueError(
                f"microstep_idx must be in [0, {self.grad_accum}), got {microstep_idx}"
            )
        is_final = ms_i == (self.grad_accum - 1)
        if is_final and self._awaiting_finish_step:
            raise RuntimeError(
                "FSDP2StepInBackwardController detected consecutive final microsteps without "
                "an intervening finish_step(); call finish_step() after each optimizer step."
            )
        prev_enabled = self._step_enabled
        # Preserve outer requires_gradient_sync state across nested contexts (do not clobber no_sync()).
        prev_sync = self._sync_stack[-1] if self._sync_stack else self._query_fsdp_reduce_grads()
        self._sync_stack.append(is_final)
        self._step_enabled = is_final
        self.root_module.set_requires_gradient_sync(is_final)  # type: ignore[operator]
        try:
            yield
        except BaseException:
            # Clean up unstepped grads and partial backward state so next clean step never corrupts.
            for p in self._all_params:
                if id(p) not in self._stepped_this_iter and p.grad is not None:
                    p.grad = None
            self._stepped_this_iter.clear()
            self._awaiting_finish_step = False
            if self._local_nonfinite_count is not None:
                self._local_nonfinite_count.zero_()
            raise
        else:
            if is_final:
                self._awaiting_finish_step = True
        finally:
            self._step_enabled = prev_enabled
            if self._sync_stack:
                self._sync_stack.pop()
            self.root_module.set_requires_gradient_sync(prev_sync)  # type: ignore[operator]
    def _query_fsdp_reduce_grads(self) -> bool:
        get_st = getattr(self.root_module, "_get_fsdp_state", None)
        if not callable(get_st):
            return True
        try:
            pg = get_st()._fsdp_param_group
            return bool(pg.reduce_grads) if (pg is not None and hasattr(pg, "reduce_grads")) else True
        except Exception:
            return True
    def _flush_optim_events_and_nonfinite(self) -> tuple[int, list[Any]]:
        evs: list[Any] = []
        if self._last_optim_events:
            evs = list(self._last_optim_events.values())
            for ev in evs:
                self.root_module.set_post_optim_event(ev)  # type: ignore[operator]
            self._last_optim_events.clear()
            self._last_optim_event = None
        elif self._last_optim_event is not None:
            evs = [self._last_optim_event]
            self.root_module.set_post_optim_event(self._last_optim_event)  # type: ignore[operator]
            self._last_optim_event = None
        if self._local_nonfinite_count is None:
            return 0, evs
        cnt_buf = self._local_nonfinite_count.clone()
        if dist.is_available() and dist.is_initialized() and dist.get_world_size(group=self.process_group) > 1:
            dist.all_reduce(cnt_buf, op=dist.ReduceOp.MAX, group=self.process_group)
        self._local_nonfinite_count.zero_()
        return int(cnt_buf.item()), evs
    def _dispatch_post_optim_plugins(self, stepped: int, global_nf: int, pending_evs: list[Any]) -> None:
        if stepped <= 0:
            return
        base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
        plugins = getattr(base_opt, "_plugins", None)
        if not isinstance(plugins, dict) or not plugins:
            return
        dev = self._all_params[0].device if self._all_params else torch.device("cpu")
        if dev.type in ("cuda", "xpu") and pending_evs:
            mod = get_device_module(dev)
            cur_s = mod.current_stream(device=dev)
            for ev in pending_evs:
                cur_s.wait_event(ev)
        from ..core.runtime_hooks import StepContext
        s_ctx = StepContext(
            step=int(getattr(base_opt, "_global_step", 0)),
            has_nonfinite=(global_nf > 0),
            metadata={"step_in_backward": True, "dist_mode": "fsdp2", "nonfinite_shards": global_nf},
        )
        for plugin in list(plugins.values()):
            plugin.on_step_post(base_opt, s_ctx)
        if dev.type in ("cuda", "xpu"):
            from ..runtime.host_dma import create_device_event
            mod = get_device_module(dev)
            post_ev = create_device_event(dev, device_mod=mod)
            post_ev.record(mod.current_stream(device=dev))
            self.root_module.set_post_optim_event(post_ev)  # type: ignore[operator]
    def _bump_step_and_monitor(self, stepped_count: int) -> None:
        base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
        for obj in (self.optimizer, *((base_opt,) if base_opt is not self.optimizer else ())):
            if hasattr(obj, "_global_step"):
                obj._global_step = int(getattr(obj, "_global_step", 0)) + 1
        if stepped_count > 0:
            from ..core.runtime_hooks import finish_opt_monitor
            finish_opt_monitor(base_opt, fallback_monitor=getattr(self.optimizer, "monitor", None))
    def _sync_asm_after_step(self, stepped: int, pending_evs: list[Any]) -> None:
        base_opt_asm = getattr(self.optimizer, "base_optimizer", self.optimizer)
        sync_asm = getattr(base_opt_asm, "_sync_asm_w_sq_all_reduce", None)
        if stepped <= 0 or not callable(sync_asm):
            return
        dev_asm = self._all_params[0].device if self._all_params else torch.device("cpu")
        if dev_asm.type in ("cuda", "xpu") and pending_evs:
            cur_s = get_device_module(dev_asm).current_stream(device=dev_asm)
            for ev in pending_evs:
                cur_s.wait_event(ev)
        sync_asm()
    def finish_step(self) -> dict[str, Any]:
        """Flush deferred tied params, register post-optim event, dispatch `on_step_post`, and check health."""
        flushed = 0
        try:
            for p in self._all_params:
                if id(p) not in self._stepped_this_iter and p.grad is not None:
                    self._step_one_sharded_param(p)
                    flushed += 1
            global_nf, pending_evs = self._flush_optim_events_and_nonfinite()
            stepped = len(self._stepped_this_iter)
            self._stepped_this_iter.clear()
            self._step_enabled = False
            self._sync_asm_after_step(stepped, pending_evs)
            self._bump_step_and_monitor(stepped)
            self._dispatch_post_optim_plugins(stepped, global_nf, pending_evs)
            lingering = [p for p in self._all_params if p.grad is not None]
            if lingering:
                for p in lingering:
                    p.grad = None
                raise RuntimeError(f"FSDP2StepInBackwardController found {len(lingering)} lingering sharded_param.grad references after finish_step().")
            if global_nf > 0:
                msg = "Non-finite gradient detected during FSDP2 step_in_backward; model shards may have diverged across ranks — reload last checkpoint."
                if self.on_nonfinite == "raise":
                    raise RuntimeError(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return {"stepped_params": stepped, "deferred_params": flushed, "nonfinite_shards": global_nf}
        finally:
            self._step_enabled, self._awaiting_finish_step = False, False
            self._stepped_this_iter.clear()
            base_opt_fin = getattr(self.optimizer, "base_optimizer", self.optimizer)
            for obj in (base_opt_fin, *((self.optimizer,) if base_opt_fin is not self.optimizer else ())):
                if hasattr(obj, "_monitor_step_begun"):
                    obj._monitor_step_begun = False
def validate_or_rescale_ema_norm_for_world_size(
    state_dict: dict[str, Any],
    *,
    target_world_size: int,
    source_world_size: int | None = None,
    mode: Literal["rescale", "reset", "raise"] = "rescale",
) -> dict[str, Any]:
    """Handle shard-local `ema_grad_norm` across FSDP2 DCP resharding world-size changes."""
    if int(target_world_size) < 1:
        raise ValueError(f"target_world_size must be >= 1, got {target_world_size}")
    if source_world_size is not None and int(source_world_size) < 1:
        raise ValueError(f"source_world_size must be >= 1, got {source_world_size}")
    if mode not in ("rescale", "reset", "raise"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'rescale', 'reset', or 'raise'.")
    meta = state_dict.get("zipsr_meta")
    state_map = state_dict.get("state", {})
    has_ema = any(isinstance(st, dict) and "ema_grad_norm" in st for st in state_map.values())
    if not has_ema:
        return state_dict
    src_ws = _resolve_ema_src_world_size(state_map, meta, source_world_size, target_world_size, mode)
    if src_ws is None or int(src_ws) == int(target_world_size):
        return state_dict
    if mode == "raise":
        raise ValueError(
            f"DCP ema_grad_norm world_size mismatch: checkpoint={src_ws} vs target={target_world_size}. "
            "Pass mode='rescale' or mode='reset' to adapt shard-local EMA gradient norms."
        )
    scale = math.sqrt(float(src_ws) / float(target_world_size))
    for st in state_map.values():
        if not isinstance(st, dict) or "ema_grad_norm" not in st:
            continue
        ema_t = st["ema_grad_norm"]
        if isinstance(ema_t, torch.Tensor):
            if mode == "rescale":
                st["ema_grad_norm"] = ema_t.detach().to(dtype=torch.float32) * scale
                st["ema_world_size"] = int(target_world_size)
            else:
                st.pop("ema_grad_norm", None)
                st.pop("ema_norm_step", None)
                st.pop("ema_world_size", None)
    if isinstance(meta, dict):
        meta["ema_world_size"] = int(target_world_size)
    return state_dict
__all__ = [
    "FSDP2StepInBackwardController",
    "ZeroSyncInBackwardClipper",
    "check_not_graph_capturing",
    "validate_or_rescale_ema_norm_for_world_size",
]
