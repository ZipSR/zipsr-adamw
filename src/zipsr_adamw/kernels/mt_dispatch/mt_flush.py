# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Multi-tensor bucket cache and plugin/Triton MT dispatch helpers."""
from __future__ import annotations
import math
from typing import Any
import torch
from ...core.primitives import (
    to_signed_i64,
    unwrap_local,
    validate_fsdp2_global_offset_layout,
)
from ...core.runtime_hooks import (
    active_monitor_step,
    record_optimizer_step_stats,
)
from ...quant import FP32_MAX
from ..backend import resolve_backend_profile
from ..dispatch_epilogue import extract_q_state
from ..plugin_api import (
    cautious_scale_to_min_phi,
    check_plugin_cautious_or_warn,
)
from ..triton_adamw.quant_helpers import EPILOGUE_MONITOR
from ..dispatch_mt import (
    _mt_shared,
    _try_dispatch_plugin_mt,
)

def resolve_param_elem_offset(
    group: dict[str, Any],
    local_idx: int,
    p_local: torch.Tensor,
    *,
    block_size: int,
    capturable: bool,
) -> int:
    """Read and validate per-parameter FSDP2 global element offset (rejects negative/unaligned/capturable)."""
    offs = group.get("param_elem_offsets")
    if offs is None or local_idx >= len(offs):
        return 0
    g_off = int(offs[local_idx])
    if g_off == 0:
        return 0
    if capturable:
        raise ValueError("capturable=True does not support non-zero param_elem_offsets.")
    validate_fsdp2_global_offset_layout(p_local, g_off, block_size=block_size)
    return g_off


def _advance_single_cap_step(first: dict[str, Any], dev: torch.device) -> bool:
    lr_arg, st_t = first["lr_t"], first["step_t"]
    if isinstance(lr_arg, torch.Tensor):
        lr_b = lr_arg.to(device=dev, dtype=torch.float32).reshape(())
        st_t.add_((torch.isfinite(lr_b) & (lr_b >= 0.0) & (lr_b < FP32_MAX)).to(st_t.dtype))
        return True
    if math.isfinite(float(lr_arg)) and 0.0 <= float(lr_arg) < FP32_MAX:
        st_t.add_(1)
        return True
    return False
def _read_stream_key(tensor: torch.Tensor, dev: torch.device, is_accel_fn: Any, get_mod_fn: Any) -> int:
    if not is_accel_fn(tensor):
        return 0
    try:
        cur_s = get_mod_fn(dev).current_stream(dev)
        return int(getattr(cur_s, "cuda_stream", getattr(cur_s, "xpu_stream", id(cur_s))))
    except Exception:
        return 0
def _clear_bucket_grads(bucket: dict[str, Any]) -> None:
    for entry in bucket["entries"]:
        entry["g"] = None
def _record_mt_bucket_stats(optimizer: Any, m_items: list[dict[str, Any]]) -> None:
    if optimizer.monitor is not None and getattr(optimizer.monitor, "enabled", True):
        m_step = active_monitor_step(optimizer)
        for it in m_items:
            record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))
def _flush_single_mt_item(optimizer: Any, first: dict[str, Any], dev: torch.device, *, is_cap: bool, bc1: float, inv_bc1: float, inv_sqrt_bc2: float, m_cb: str, kkw: dict[str, Any], mon_kw: dict[str, Any], launch_single_fn: Any) -> None:
    if is_cap and not _advance_single_cap_step(first, dev):
        return
    lr_arg, cap_kw = (first["lr_t"], {"step_t": first["step_t"], "is_first_step": False}) if is_cap else (first["lr_f"], {"step_counter": first["step_next"], "is_first_step": first["is_first"]})
    elem_off = int(first.get("elem_offset", 0))
    if is_cap and elem_off != 0:
        raise ValueError("capturable=True does not support non-zero param_elem_offsets.")
    bpp_s = optimizer.blocks_per_program if optimizer.blocks_per_program is not None else resolve_backend_profile(dev).blocks_per_program
    launch_single_fn(first["p_local"], first["g_local"], first["m_q"], first["m_scale"], first["v_q"], first["v_scale"], first["kahan"], lr=lr_arg, beta1=first["b1"], beta2=first["b2"], inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sqrt_bc2, eps=first["eps"], weight_decay=first["wd"], base_seed=first["seed_i64"], blocks_per_program=bpp_s, weight_mode=first["eff_mode"], use_cautious=first["use_cautious"], m_stochastic=optimizer.m_nf4_sr, m_codebook=m_cb, maxnreg=optimizer.triton_maxnreg, waves_per_eu=optimizer.triton_waves_per_eu, global_elem_offset=elem_off, **kkw, **cap_kw, **mon_kw)
    record_optimizer_step_stats(optimizer.monitor, step=active_monitor_step(optimizer), st=first.get("st"))
def flush_mt_buckets(
    optimizer: Any,
    mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]],
    *,
    is_accelerator_tensor_fn: Any,
    get_device_module_fn: Any,
    launch_single_fn: Any,
    launch_mt_fn: Any,
) -> None:
    """Flush grouped multi-tensor plugin or Triton buckets."""
    plugin_on = bool(getattr(optimizer, "_plugin_backend_active", False))
    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    m_cb = kkw.pop("m_codebook")
    for m_items in mt_buckets.values():
        first, is_cap = m_items[0], bool(m_items[0].get("capturable", False))
        dev = first["p_local"].device
        stream_key = _read_stream_key(first["p_local"], dev, is_accelerator_tensor_fn, get_device_module_fn)
        if plugin_on and _try_dispatch_plugin_mt(
            optimizer, m_items, is_cap=is_cap, dev=dev, stream_key=stream_key
        ):
            continue
        if is_cap:
            bc1, inv_bc1, inv_sqrt_bc2 = 1.0, 1.0, 1.0
        else:
            bc1 = 1.0 - (first["b1"] ** first["step_next"])
            inv_bc1 = 1.0 / max(bc1, 1e-30)
            inv_sqrt_bc2 = 1.0 / (max(1.0 - (first["b2"] ** first["step_next"]), 1e-30) ** 0.5)
        mon_ep, mon_row, mon_cnt = _mt_shared()._active_monitor_buffers(
            optimizer, dev, is_cap=is_cap
        )
        mon_kw: dict[str, Any] = (
            {"epilogue": mon_ep, "monitor_row": mon_row, "monitor_cnt": mon_cnt}
            if mon_ep == EPILOGUE_MONITOR
            else {}
        )
        if len(m_items) == 1:
            _flush_single_mt_item(optimizer, first, dev, is_cap=is_cap, bc1=bc1, inv_bc1=inv_bc1, inv_sqrt_bc2=inv_sqrt_bc2, m_cb=m_cb, kkw=kkw, mon_kw=mon_kw, launch_single_fn=launch_single_fn)
            continue
        bpp_mt = (
            optimizer.blocks_per_program
            if optimizer.blocks_per_program is not None
            else resolve_backend_profile(dev).blocks_per_program_mt
        )
        topo_key = (
            str(dev),
            stream_key,
            bpp_mt,
            first["p_local"].dtype == torch.bfloat16,
            first["g_local"].dtype == torch.bfloat16,
            first["eff_mode"],
            first["use_cautious"],
            m_cb,
            is_cap,
            tuple(id(it["p_local"]) for it in m_items),
        )
        bucket = optimizer._build_or_get_mt_bucket(topo_key, m_items, blocks_per_program=bpp_mt)
        try:
            launch_mt_fn(
                bucket,
                lr=first["lr_t"] if is_cap else first["lr_f"],
                beta1=first["b1"],
                beta2=first["b2"],
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=first["eps"],
                step_counter=first["step_next"],
                blocks_per_program=bpp_mt,
                is_first_step=first["is_first"],
                weight_mode=first["eff_mode"],
                use_cautious=first["use_cautious"],
                m_stochastic=optimizer.m_nf4_sr,
                m_codebook=m_cb,
                maxnreg=optimizer.triton_maxnreg,
                waves_per_eu=optimizer.triton_waves_per_eu,
                capturable=is_cap,
                **kkw,
                **mon_kw,
            )
        finally:
            _clear_bucket_grads(bucket)
        _record_mt_bucket_stats(optimizer, m_items)
def enqueue_mt_if_eligible(
    optimizer: Any,
    mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]],
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    group: dict[str, Any],
    st: dict[str, Any],
    local_idx: int,
    global_idx: int,
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    triton_available: bool,
    is_triton_device_fn: Any,
    validate_dtypes_fn: Any,
    capturable: bool = False,
) -> bool:
    """Append parameter to `mt_buckets` if eligible for multi-tensor plugin or Triton launch."""
    if getattr(optimizer, "_plugin_mode", None) == "none":
        return False
    plugin_on = bool(getattr(optimizer, "_plugin_backend_active", False))
    dev_ok = (
        optimizer.use_triton
        and triton_available
        and is_triton_device_fn(p_local.device)
        and validate_dtypes_fn(p_local, g_local, strict=False)
    ) or plugin_on
    raw_mt_cap = (
        resolve_backend_profile(p_local.device).mt_max_numel
        if optimizer.mt_max_numel is None
        else optimizer.mt_max_numel
    )
    eff_mt_cap = None if raw_mt_cap < 0 else int(raw_mt_cap)
    step_raw = st.get("step")
    if (
        capturable
        and isinstance(step_raw, torch.Tensor)
        and step_raw.dtype == torch.float32
        and step_raw.device == p_local.device
        and step_raw.numel() == 1
        and not (p_local.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ):
        step_raw = step_raw.to(dtype=torch.int64)
        st["step"] = step_raw
    cap_ok = (not capturable) or (
        isinstance(step_raw, torch.Tensor)
        and step_raw.dtype == torch.int64
        and step_raw.device == p_local.device
        and step_raw.numel() == 1
        and (
            not isinstance(lr, torch.Tensor)
            or (lr.dtype == torch.float32 and lr.device == p_local.device and lr.numel() == 1)
        )
    )
    if not (
        dev_ok
        and group.get("lr_scale") is None
        and cap_ok
        and (capturable or not isinstance(lr, torch.Tensor))
        and p_local.is_contiguous()
        and (p_local.numel() % optimizer.block_size) == 0
        and (eff_mt_cap is None or p_local.numel() <= eff_mt_cap)
    ):
        return False
    eff_mode, use_cautious = (
        optimizer._effective_weight_mode(p_local, group),
        optimizer._should_apply_cautious(p, group),
    )
    if plugin_on and not (
        optimizer.use_triton
        and triton_available
        and is_triton_device_fn(p_local.device)
        and validate_dtypes_fn(p_local, g_local, strict=False)
    ):
        bk = _mt_shared()._resolve_plugin_for_call(
            optimizer,
            dev=p_local.device,
            eff_mode=eff_mode,
            epilogue=0,
            p_dtype=p_local.dtype,
            g_dtype=g_local.dtype,
            use_cautious=use_cautious,
        )
        if not check_plugin_cautious_or_warn(
            optimizer, bk, bool(use_cautious), getattr(optimizer, "cautious_max_scale", None)
        ):
            return False
    if not g_local.is_contiguous():
        g_local = g_local.contiguous()
    if not capturable and not (math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX):
        return True
    if capturable:
        step_next, prev_s, lr_key, lr_f, lr_t, step_t = (
            0,
            -1,
            ("t", id(lr)) if isinstance(lr, torch.Tensor) else ("f", float(lr)),
            0.0,
            lr,
            step_raw,
        )
    else:
        prev_s = int(step_raw.item()) if isinstance(step_raw, torch.Tensor) else int(step_raw or 0)
        step_next, st["step"], lr_key, lr_f, lr_t, step_t = (
            prev_s + 1,
            prev_s + 1,
            ("f", float(lr)),
            float(lr),
            None,
            None,
        )
    m_q, m_scale, v_q, v_scale = extract_q_state(st, optimizer.state_format)
    g_off = resolve_param_elem_offset(
        group, local_idx, p_local, block_size=optimizer.block_size, capturable=capturable
    )
    base_seed = optimizer._derive_seed(p, group, local_idx, global_idx, 0)
    mkey = (
        str(p_local.device),
        p_local.dtype == torch.bfloat16,
        g_local.dtype == torch.bfloat16,
        prev_s == 0,
        eff_mode,
        use_cautious,
        optimizer.m_codebook,
        capturable,
        lr_key,
        b1,
        b2,
        eps,
        step_next,
    )
    mt_buckets.setdefault(mkey, []).append(
        {
            "p": p,
            "p_local": p_local,
            "g_local": g_local,
            "st": st,
            "m_q": m_q,
            "m_scale": m_scale,
            "v_q": v_q,
            "v_scale": v_scale,
            "kahan": unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None,
            "n_blk": p_local.numel() // optimizer.block_size,
            "seed_i64": to_signed_i64(base_seed),
            "wd": wd,
            "lr_f": lr_f,
            "lr_t": lr_t,
            "step_t": step_t,
            "capturable": capturable,
            "b1": b1,
            "b2": b2,
            "eps": eps,
            "is_first": prev_s == 0,
            "eff_mode": eff_mode,
            "use_cautious": use_cautious,
            "cautious_max_scale": getattr(optimizer, "cautious_max_scale", None),
            "cautious_min_phi": cautious_scale_to_min_phi(
                getattr(optimizer, "cautious_max_scale", None)
            ),
            "step_next": step_next,
            "group_key": id(group),
            "global_idx": int(global_idx),
            "elem_offset": g_off,
        }
    )
    return True
