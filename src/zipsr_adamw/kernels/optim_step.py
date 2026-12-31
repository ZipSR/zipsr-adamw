# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Layer-1 execution helpers extracted from `optim.py::ZipSRAdamW` (`G-V030-REF-01`)."""
from __future__ import annotations

import math
from typing import Any, cast

import torch

from ..core.config import resolve_fp32_island_cautious
from ..core.grad_source import resolve_param_grad
from ..core.primitives import (
    get_device_module,
    get_xpu_triton_probe_error,
    is_accelerator_tensor,
    is_dtensor as _is_dtensor,
    is_triton_device,
    is_xla_device,
    unwrap_local as _unwrap_local,
    wrap_like_dtensor,
)
from ..core.runtime_hooks import (
    StepContext,
    active_monitor_step,
    begin_opt_monitor,
    finish_opt_monitor,
    record_optimizer_step_stats,
)
from ..core.schema import MODE_TO_INT as _MODE_TO_INT
from ..core.step_cpu import is_zero_lr as _is_zero_lr
from ..core.warm_tail import fold_and_release_kahan_slot
from .dispatch import (
    _is_cuda_capturing,
    apply_target_ema_fp32_param,
    enqueue_fp32_step_item,
    flush_fp32_buckets,
    flush_odd_dim_fp32_summary,
    maybe_dispatch_any_epilogue,
    maybe_step_emb_rowv,
    run_moe3d_step,
    should_use_emb_rowv,
    try_launch_triton_single,
)
from .mt_dispatch.mt_flush import (
    enqueue_mt_if_eligible,
    flush_mt_buckets,
    resolve_param_elem_offset,
)
from .backend import handle_xpu_triton_fallback
from .triton_v3 import (
    TRITON_ZIPSR_AVAILABLE,
    _is_compiling,
    launch_zipsr_multitensor_step,
    launch_zipsr_single_step,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)

_SWITCH_MODES: tuple[str, str] = ("bf16_sr_noeco", "bf16_int8_kahan")


def _fold_switch_kahan_slot(
    opt: Any, p: torch.Tensor, p_loc: torch.Tensor, g: dict[str, Any], st: dict[str, Any], p_idx: int, global_p_idx: int
) -> str:
    if isinstance(st.get("kahan_i8"), torch.Tensor):
        cap = bool(g.get("capturable", getattr(opt, "capturable", False)))
        policy = str(getattr(opt, "warm_tail_graph_policy", "prealloc"))
        seed = opt._derive_seed(p, g, p_idx, global_p_idx, 0) if hasattr(opt, "_derive_seed") else int(getattr(opt, "global_seed", 0))
        g_off = resolve_param_elem_offset(g, p_idx, p_loc, block_size=getattr(opt, "block_size", 128), capturable=cap)
        fold_and_release_kahan_slot(
            p, st, seed=seed, step_counter=st.get("step", 0), global_elem_offset=g_off, capturable=cap, graph_policy=policy
        )
    if st.get("kahan_i8") is None:
        st.pop("kahan_i8", None)
        return "freed"
    return "noop"


def _switch_param_kahan_slot(
    opt: Any, p: torch.Tensor, g: dict[str, Any], st: dict[str, Any], mode: str, is_ext_ovr: bool,
    *, p_idx: int = 0, global_p_idx: int = 0,
) -> str:
    p_loc = _unwrap_local(p)
    if is_ext_ovr:
        return "ovr"
    if should_use_emb_rowv(opt, p, g) or p_loc.dtype != torch.bfloat16 or p_loc.numel() == 0:
        return "fp32"
    if mode == "bf16_int8_kahan" and st.get("kahan_i8") is None:
        if "expert_steps" in st:
            k_loc = torch.zeros((int(p_loc.shape[0]), math.prod(p_loc.shape[1:])), dtype=torch.int8, device=p_loc.device)
            st["kahan_i8"] = wrap_like_dtensor(k_loc, p, shape=(int(p.shape[0]),) + tuple(k_loc.shape[1:])) if _is_dtensor(p) else k_loc
        elif _is_dtensor(p):
            st["kahan_i8"] = wrap_like_dtensor(torch.zeros(p_loc.shape, dtype=torch.int8, device=p_loc.device), p)
        else:
            st["kahan_i8"] = torch.zeros(p_loc.numel(), dtype=torch.int8, device=p_loc.device)
        return "alloc"
    if mode == "bf16_sr_noeco" and "kahan_i8" in st:
        return _fold_switch_kahan_slot(opt, p, p_loc, g, st, p_idx, global_p_idx)
    return "noop"


def _switch_group_params(
    opt: Any, g: dict[str, Any], mode: str, sw_ints: tuple[int, int], counts: dict[str, int], global_p_idx: int = 0
) -> int:
    g_ovr = g.get("mode")
    is_ext_ovr = g_ovr is not None and g_ovr not in _SWITCH_MODES
    if g_ovr in _SWITCH_MODES:
        g["mode"] = mode
    if not is_ext_ovr and g.get("weight_mode") in sw_ints:
        g["weight_mode"] = opt.weight_mode
    for p_idx, p in enumerate(g["params"]):
        st = opt.state.get(p)
        if st is not None and "step" in st:
            tag = _switch_param_kahan_slot(opt, p, g, st, mode, is_ext_ovr, p_idx=p_idx, global_p_idx=global_p_idx)
            if tag in counts:
                counts[tag] += 1
        global_p_idx += 1
    return global_p_idx


def run_switch_mode(opt: Any, mode: str, *, is_capturing_fn: Any = None) -> dict[str, Any]:
    """Hot-switch quantized BF16 mode between `'bf16_sr_noeco'` and `'bf16_int8_kahan'`."""
    if mode not in _SWITCH_MODES or opt.mode not in _SWITCH_MODES:
        raise ValueError(f"switch_mode supports {_SWITCH_MODES} only (from={opt.mode!r}, to={mode!r})")
    if opt.eco_ef_gain != 0.0:
        raise ValueError(f"switch_mode requires eco_ef_gain == 0.0, got {opt.eco_ef_gain!r}")
    cap_fn = is_capturing_fn if is_capturing_fn is not None else _is_cuda_capturing
    for dev in {_unwrap_local(p).device for g in opt.param_groups for p in g["params"]}:
        if cap_fn(dev):
            raise RuntimeError("Cannot call switch_mode() during active CUDA Graph capture.")
    from_mode, counts = opt.mode, {"alloc": 0, "freed": 0, "fp32": 0, "ovr": 0}
    opt.mode, opt.weight_mode = mode, _MODE_TO_INT[mode]
    sw_ints = (_MODE_TO_INT["bf16_sr_noeco"], _MODE_TO_INT["bf16_int8_kahan"])
    global_p_idx = 0
    for g in opt.param_groups:
        global_p_idx = _switch_group_params(opt, g, mode, sw_ints, counts, global_p_idx)
    opt._mt_cache.clear()
    opt._plugin_mt_handles.clear()
    opt._fp32_state_decision_cache.clear()
    return {
        "from_mode": from_mode, "to_mode": mode,
        "kahan_allocated": counts["alloc"], "kahan_freed": counts["freed"],
        "skipped_fp32": counts["fp32"], "skipped_override": counts["ovr"],
    }


def _dispatch_quant_step(
    opt: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    st: dict[str, Any], group: dict[str, Any], global_p_idx: int, ep_kw: dict[str, Any],
    *, global_elem_offset: int = 0,
) -> None:
    hit = maybe_dispatch_any_epilogue(opt, p, p_local, g_local, st, **ep_kw) or try_launch_triton_single(
        opt, p, p_local, g_local, st,
        triton_available=TRITON_ZIPSR_AVAILABLE, is_triton_device_fn=is_triton_device,
        validate_dtypes_fn=validate_triton_kernel_dtypes, launch_single_fn=launch_zipsr_single_step,
        param_id=global_p_idx, global_elem_offset=global_elem_offset, **ep_kw,
    )
    if not hit:
        if p_local.device.type == "xpu" and bool(getattr(opt, "use_triton", False)):
            handle_xpu_triton_fallback(
                RuntimeError(get_xpu_triton_probe_error() or "triton_xpu_unavailable"),
                require_triton=bool(getattr(opt, "require_triton", False)),
            )
        if opt.triton_maxnreg is not None:
            triton_launch_kwargs(p_local.device, num_warps=opt.triton_num_warps, num_stages=opt.triton_num_stages, maxnreg=opt.triton_maxnreg)
        opt._step_quant_cpu_or_eager(
            p_local, g_local, st, lr=ep_kw["lr"], b1=ep_kw["b1"], b2=ep_kw["b2"],
            eps=ep_kw["eps"], wd=ep_kw["wd"], base_seed=ep_kw["base_seed"],
            capturable=ep_kw["capturable"], use_cautious=ep_kw["use_cautious"],
            lr_scale=ep_kw["lr_scale"], group=group, global_elem_offset=global_elem_offset,
        )
    record_optimizer_step_stats(opt.monitor, step=active_monitor_step(opt), st=st, lr_scale=ep_kw["lr_scale"])


def _run_validated_one_param(
    opt: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    group: dict[str, Any], p_idx: int, global_p_idx: int, lr_scale: torch.Tensor | None,
) -> None:
    b1, b2 = float(group["betas"][0]), float(group["betas"][1])
    capturable = bool(group.get("capturable", opt.capturable))
    use_fp32 = opt._should_use_fp32_state(p, group)
    st, init = opt._get_or_init_state(p, group, use_fp32_state=use_fp32, capturable=capturable)
    if init and not capturable and _is_zero_lr(group["lr"]):
        return
    if maybe_step_emb_rowv(opt, p, p_local, g_local, group, st, lr_scale):
        return
    if use_fp32:
        opt._step_fp32_state_param(
            p_local, g_local, st, lr=group["lr"], b1=b1, b2=b2,
            eps=float(group["eps"]), wd=float(group["weight_decay"]), capturable=capturable,
            use_cautious=resolve_fp32_island_cautious(opt, p, p_local, group),
            base_seed=opt._derive_seed(p, group, p_idx, global_p_idx, 0), lr_scale=lr_scale, group=group,
        )
        apply_target_ema_fp32_param(opt, p, p_local, lr_scale=lr_scale)
        return
    if opt._should_use_moe3d(p, group):
        am = run_moe3d_step(
            opt, p, p_local, g_local, group, st, p_idx, global_p_idx,
            lr=group["lr"], b1=b1, b2=b2, eps=float(group["eps"]), wd=float(group["weight_decay"]),
            capturable=capturable, lr_scale=lr_scale,
        )
        record_optimizer_step_stats(opt.monitor, step=active_monitor_step(opt), st=st, lr_scale=lr_scale, active_mask=am)
        return
    ep_kw = {
        "lr": group["lr"], "b1": b1, "b2": b2,
        "eps": float(group["eps"]), "wd": float(group["weight_decay"]),
        "base_seed": opt._derive_seed(p, group, p_idx, global_p_idx, 0), "capturable": capturable,
        "eff_mode": opt._effective_weight_mode(p_local, group),
        "use_cautious": opt._should_apply_cautious(p, group), "lr_scale": lr_scale,
    }
    g_off = resolve_param_elem_offset(
        group, p_idx, p_local, block_size=opt.block_size, capturable=capturable
    )
    _dispatch_quant_step(opt, p, p_local, g_local, st, group, global_p_idx, ep_kw, global_elem_offset=g_off)


def run_step_one_param(
    opt: Any, p: torch.Tensor, group: dict[str, Any], p_idx: int, global_p_idx: int, *,
    grad_override: torch.Tensor | None = None, lr_scale: torch.Tensor | None = None,
) -> None:
    """Update a single parameter through `emb_rowv`, FP32 island, MoE3D, Triton, or CPU fallback."""
    g = resolve_param_grad(p, use_main_grad=opt.use_main_grad, grad_override=grad_override, transient_overrides=opt._transient_grad_overrides)
    if g is None:
        return
    if g.is_sparse:
        raise RuntimeError("ZipSRAdamW does not support sparse gradients")
    if torch.is_complex(p) or torch.is_complex(g):
        raise RuntimeError("ZipSRAdamW does not support complex parameters or gradients")
    p_local, g_local = _unwrap_local(p), _unwrap_local(g)
    if p_local.numel() == 0:
        return
    _run_validated_one_param(opt, p, p_local, g_local, group, p_idx, global_p_idx, lr_scale)


def _enqueue_if_batched(
    opt: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    group: dict[str, Any], local_idx: int, global_idx: int,
    buckets: tuple[dict[Any, Any], dict[Any, Any], list[Any]],
) -> bool:
    capturable = bool(group.get("capturable", opt.capturable))
    use_fp32 = opt._should_use_fp32_state(p, group)
    st, init = opt._get_or_init_state(p, group, use_fp32_state=use_fp32, capturable=capturable)
    if init and not capturable and _is_zero_lr(group["lr"]):
        return True
    kw = dict(lr=group["lr"], b1=float(group["betas"][0]), b2=float(group["betas"][1]), eps=float(group["eps"]), wd=float(group["weight_decay"]))
    if use_fp32:
        if capturable or is_xla_device(p_local.device):
            return False
        enqueue_fp32_step_item(opt, buckets[1], buckets[2], p, p_local, g_local, group, st, local_idx, global_idx, **kw)
        return True
    if id(p) in opt._fp8_epilogue_targets or id(p) in opt._target_ema_targets:
        return False
    return bool(enqueue_mt_if_eligible(
        opt, buckets[0], p, p_local, g_local, group, st, local_idx, global_idx,
        triton_available=TRITON_ZIPSR_AVAILABLE, is_triton_device_fn=is_triton_device,
        validate_dtypes_fn=validate_triton_kernel_dtypes, capturable=capturable, **kw,
    ))


def _route_step_param(
    opt: Any, p: torch.Tensor, group: dict[str, Any], local_idx: int, global_idx: int,
    use_mt_or_foreach: bool, buckets: tuple[dict[Any, Any], dict[Any, Any], list[Any]],
) -> None:
    g = resolve_param_grad(p, use_main_grad=opt.use_main_grad, transient_overrides=opt._transient_grad_overrides)
    direct = (
        not use_mt_or_foreach or g is None or g.is_sparse or torch.is_complex(p) or torch.is_complex(g)
        or opt._should_use_moe3d(p, group) or should_use_emb_rowv(opt, p, group)
    )
    if direct:
        opt._step_one_param(p, group, local_idx, global_idx)
        return
    p_local, g_local = _unwrap_local(p), _unwrap_local(cast(torch.Tensor, g))
    if p_local.numel() == 0:
        return
    if not _enqueue_if_batched(opt, p, p_local, g_local, group, local_idx, global_idx, buckets):
        opt._step_one_param(p, group, local_idx, global_idx)


def _run_pre_plugins(opt: Any, loss: Any) -> StepContext | None:
    if not opt._plugins:
        return None
    ctx = StepContext(step=opt._global_step, loss=float(loss) if isinstance(loss, (int, float)) else None, metadata={"raw_loss": loss} if loss is not None else {})
    for plugin in list(opt._plugins.values()):
        plugin.on_step_pre(opt, ctx)
        if ctx.skip_step:
            return ctx
    return ctx


def _run_post_plugins(opt: Any, ctx: StepContext | None) -> None:
    if ctx is None or not opt._plugins:
        return
    for plugin in list(opt._plugins.values()):
        plugin.on_step_post(opt, ctx)


def run_optimizer_step(opt: Any, loss: Any) -> Any:
    """Execute one full `ZipSRAdamW.step()` pass with multi-tensor & foreach batching."""
    use_mt_or_foreach = not _is_compiling()
    buckets: tuple[dict[Any, Any], dict[Any, Any], list[Any]] = ({}, {}, [])
    with torch.no_grad():
        opt._global_step += 1
        step_ctx = _run_pre_plugins(opt, loss)
        if step_ctx is not None and step_ctx.skip_step:
            opt._global_step -= 1
            return loss
        begin_opt_monitor(opt)
        global_idx = 0
        for group in opt.param_groups:
            for local_idx, p in enumerate(group["params"]):
                _route_step_param(opt, p, group, local_idx, global_idx, use_mt_or_foreach, buckets)
                global_idx += 1
        flush_mt_buckets(
            opt, buckets[0], is_accelerator_tensor_fn=is_accelerator_tensor,
            get_device_module_fn=get_device_module, launch_single_fn=launch_zipsr_single_step,
            launch_mt_fn=launch_zipsr_multitensor_step,
        )
        flush_fp32_buckets(opt, buckets[1], buckets[2])
        finish_opt_monitor(opt, use_mt_or_foreach)
        _run_post_plugins(opt, step_ctx)
        flush_odd_dim_fp32_summary(opt)
    return loss


__all__ = ["run_optimizer_step", "run_step_one_param", "run_switch_mode"]
