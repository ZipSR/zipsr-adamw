# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Multi-tensor bucket cache and plugin/Triton MT dispatch helpers."""
from __future__ import annotations
import math
from collections import OrderedDict
from typing import Any
import torch
from ..core.runtime_hooks import (
    active_monitor_step,
    record_optimizer_step_stats,
)
from ..core.primitives import validate_fsdp2_global_offset_layout
from ..quant import ADAMW4BIT_BLOCK_SIZE, FP32_MAX
from .backend import is_triton_pdl_safe, resolve_backend_profile
from .plugin_api import (
    ZipSRFlatArenaKernelBackend,
    ZipSRMultiTensorKernelBackend,
    cautious_scale_to_min_phi,
    check_plugin_cautious_or_warn,
    filter_opt_kwargs,
)
def _mt_shared():
    from . import dispatch as _d
    return _d
def _ptr_to_i64(ptr: int) -> int:
    """Fold unsigned 64-bit device pointers (e.g., Level-Zero USM >= 2^63) to two's-complement int64."""
    p = int(ptr)
    return p - (1 << 64) if p >= (1 << 63) else p
def build_or_get_mt_bucket(
    mt_cache: OrderedDict[Any, Any],
    mt_cache_max_entries: int,
    topo_key: tuple[Any, ...],
    items: list[dict[str, Any]],
    *,
    blocks_per_program: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Cache static multi-tensor pointer tables per topology with race-free `g_ptrs` staging."""
    dev = items[0]["p_local"].device
    bpp = int(
        resolve_backend_profile(dev).blocks_per_program_mt
        if blocks_per_program is None
        else blocks_per_program
    )
    static_sig = tuple(
        (
            it["p_local"].data_ptr(),
            it["m_q"].data_ptr(),
            it["m_scale"].data_ptr(),
            it["v_q"].data_ptr(),
            it["v_scale"].data_ptr(),
            it["kahan"].data_ptr() if it["kahan"] is not None else 0,
            it["step_t"].data_ptr() if it.get("step_t") is not None else 0,
            int(it["n_blk"]),
            float(it["wd"]),
            int(it.get("elem_offset", 0)),
        )
        for it in items
    )
    seed_vals = tuple(int(it["seed_i64"]) for it in items)
    g_ptr_vals = tuple(int(it["g_local"].data_ptr()) for it in items)
    g_ptr_i64 = tuple(_ptr_to_i64(p) for p in g_ptr_vals)
    is_cap, capturing = (
        bool(items[0].get("capturable", False)),
        _mt_shared()._is_cuda_capturing(dev),
    )
    cached = mt_cache.get(topo_key)
    if cached is None and capturing:
        for k, cand in mt_cache.items():
            if k[0] == topo_key[0] and k[2:] == topo_key[2:] and cand["static_sig"] == static_sig:
                cached, topo_key = cand, k
                break
    if cached is not None and cached["static_sig"] == static_sig:
        mt_cache.move_to_end(topo_key)
        if cached["last_g_sig"] != g_ptr_vals:
            if capturing:
                raise RuntimeError(
                    "MT grad pointer changed during CUDA Graph capture; reuse static grad buffers."
                )
            cached["g_ptrs"].copy_(torch.tensor(g_ptr_i64, dtype=torch.int64, device="cpu"))
            cached["last_g_sig"] = g_ptr_vals
        if cached.get("last_seeds") != seed_vals:
            if capturing:
                raise RuntimeError("MT seeds changed during CUDA Graph capture.")
            cached["seeds"].copy_(torch.tensor(seed_vals, dtype=torch.int64, device="cpu"))
            cached["last_seeds"] = seed_vals
        for entry, it in zip(cached["entries"], items, strict=True):
            entry["g"] = it["g_local"]
        return cached, False
    if capturing:
        raise RuntimeError(
            "MT bucket not warmed up before CUDA Graph capture; run one eager step first."
        )
    cta_starts, n_blks, ctas_list, cur = [], [], [], 0
    for it in items:
        cta_starts.append(cur)
        nb = int(it["n_blk"])
        n_blks.append(nb)
        cn = (nb + bpp - 1) // bpp
        ctas_list.append(cn)
        cur += cn
    uniform_ctas = ctas_list[0] if (ctas_list and all(c == ctas_list[0] for c in ctas_list)) else 0
    elem_offs = [int(it.get("elem_offset", 0)) for it in items]
    has_elem_offsets = any(o != 0 for o in elem_offs)
    if is_cap and has_elem_offsets:
        raise ValueError("capturable=True does not support non-zero param_elem_offsets.")
    if has_elem_offsets:
        for it, off in zip(items, elem_offs, strict=True):
            if off != 0:
                validate_fsdp2_global_offset_layout(it["p_local"], off, block_size=ADAMW4BIT_BLOCK_SIZE)
    entries = [
        {
            "p": it["p_local"],
            "g": it["g_local"],
            "m_q": it["m_q"],
            "m_scale": it["m_scale"],
            "v_q": it["v_q"],
            "v_scale": it["v_scale"],
            "kahan": it["kahan"],
            "wd": float(it["wd"]),
            "seed": int(it["seed_i64"]),
            "elem_offset": int(it.get("elem_offset", 0)),
        }
        for it in items
    ]
    bucket: dict[str, Any] = {
        "static_sig": static_sig,
        "last_g_sig": g_ptr_vals,
        "last_seeds": seed_vals,
        "device": dev,
        "blocks_per_program": bpp,
        "n_tensors": len(items),
        "total_ctas": cur,
        "uniform_ctas_per_tensor": uniform_ctas,
        "p_is_bf16": items[0]["p_local"].dtype == torch.bfloat16,
        "g_is_bf16": items[0]["g_local"].dtype == torch.bfloat16,
        "has_elem_offsets": has_elem_offsets,
        "entries": entries,
        "p_ptrs": torch.tensor(
            [_ptr_to_i64(it["p_local"].data_ptr()) for it in items], dtype=torch.int64, device=dev
        ),
        "g_ptrs": torch.tensor(g_ptr_i64, dtype=torch.int64, device=dev),
        "mq_ptrs": torch.tensor(
            [_ptr_to_i64(it["m_q"].data_ptr()) for it in items], dtype=torch.int64, device=dev
        ),
        "ms_ptrs": torch.tensor(
            [_ptr_to_i64(it["m_scale"].data_ptr()) for it in items], dtype=torch.int64, device=dev
        ),
        "vq_ptrs": torch.tensor(
            [_ptr_to_i64(it["v_q"].data_ptr()) for it in items], dtype=torch.int64, device=dev
        ),
        "vs_ptrs": torch.tensor(
            [_ptr_to_i64(it["v_scale"].data_ptr()) for it in items], dtype=torch.int64, device=dev
        ),
        "kahan_ptrs": torch.tensor(
            [_ptr_to_i64(it["kahan"].data_ptr()) if it["kahan"] is not None else 0 for it in items],
            dtype=torch.int64,
            device=dev,
        ),
        "cta_starts": torch.tensor(cta_starts, dtype=torch.int64, device=dev),
        "n_blks": torch.tensor(n_blks, dtype=torch.int64, device=dev),
        "seeds": torch.tensor([int(it["seed_i64"]) for it in items], dtype=torch.int64, device=dev),
        "wds": torch.tensor([float(it["wd"]) for it in items], dtype=torch.float32, device=dev),
    }
    if has_elem_offsets:
        bucket["elem_offsets"] = torch.tensor(elem_offs, dtype=torch.int64, device=dev)
    if is_cap:
        bucket["step_ptrs"] = _pack_cap_step_ptrs(items, dev)
        bucket["cap_scalars"] = torch.zeros(5, dtype=torch.float32, device=dev)
    mt_cache[topo_key] = bucket
    mt_cache.move_to_end(topo_key)
    while len(mt_cache) > mt_cache_max_entries:
        mt_cache.popitem(last=False)
    return bucket, True
def _pack_cap_step_ptrs(items: list[dict[str, Any]], dev: torch.device) -> torch.Tensor:
    ptrs: list[int] = []
    for it in items:
        st_t = it.get("step_t")
        numel_fn = getattr(st_t, "numel", None)
        if (
            st_t is None
            or getattr(st_t, "dtype", None) != torch.int64
            or getattr(st_t, "device", None) != dev
            or (callable(numel_fn) and int(numel_fn()) != 1)
            or not callable(getattr(st_t, "data_ptr", None))
        ):
            raise ValueError(
                "capturable=True MT bucket requires 1-element int64 step_t on bucket device."
            )
        ptrs.append(_ptr_to_i64(st_t.data_ptr()))
    return torch.tensor(ptrs, dtype=torch.int64, device=dev)
def _try_dispatch_plugin_mt(
    optimizer: Any,
    m_items: list[dict[str, Any]],
    *,
    is_cap: bool,
    dev: torch.device,
    stream_key: int,
) -> bool:
    first = m_items[0]
    if any(int(it.get("elem_offset", 0)) != 0 for it in m_items):
        return False
    bk = _mt_shared()._resolve_plugin_for_call(
        optimizer,
        dev=dev,
        eff_mode=first["eff_mode"],
        epilogue=0,
        p_dtype=first["p_local"].dtype,
        g_dtype=first["g_local"].dtype,
        use_cautious=first["use_cautious"],
    )
    if not check_plugin_cautious_or_warn(
        optimizer, bk, bool(first["use_cautious"]), getattr(optimizer, "cautious_max_scale", None)
    ):
        return False
    if is_cap and not getattr(bk, "supports_negative_lr_skip", False):
        raise RuntimeError(
            f"Plugin backend {bk.name!r} does not declare supports_negative_lr_skip=True; "
            "capturable=True is rejected to prevent invalid-LR optimizer state corruption."
        )
    if isinstance(bk, ZipSRFlatArenaKernelBackend):
        arena_desc, arena_scalars, arena_seed, arena_mask, ep_spec = bk.prepare_flat_arena(
            m_items, device=dev, is_cap=is_cap
        )
        bk.step_flat_arena(
            arena_desc,
            arena_scalars,
            len(m_items),
            seed_ptr_0d=arena_seed,
            active_mask_buf=arena_mask,
            launch_pdl=bool(getattr(bk, "supports_pdl", False))
            and is_triton_pdl_safe(dev, has_gdc_pair=bool(getattr(bk, "has_gdc_pair", False))),
            fused_epilogue_spec=ep_spec,
        )
        m_step = active_monitor_step(optimizer)
        for it in m_items:
            if is_cap:
                lr_v = it["lr_t"]
                if isinstance(lr_v, torch.Tensor):
                    lb = lr_v.to(device=dev, dtype=torch.float32).reshape(())
                    it["step_t"].add_(
                        (torch.isfinite(lb) & (lb >= 0.0) & (lb < FP32_MAX)).to(
                            dtype=it["step_t"].dtype
                        )
                    )
                elif math.isfinite(float(lr_v)) and 0.0 <= float(lr_v) < FP32_MAX:
                    it["step_t"].add_(1)
            record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))
        return True
    min_mt = (
        max(1, int(getattr(bk, "min_mt", 2)))
        if isinstance(bk, ZipSRMultiTensorKernelBackend)
        else 999999999
    )
    if len(m_items) < min_mt:
        for idx, it in enumerate(m_items):
            pid_det = int(it.get("global_idx", idx))
            prev_val = it["step_t"] if is_cap else (int(it["step_next"]) - 1)
            sc = _mt_shared()._fill_plugin_scalars(
                optimizer,
                dev,
                pid_det,
                lr=it["lr_t"] if is_cap else it["lr_f"],
                prev_step_val=prev_val,
                b1=it["b1"],
                b2=it["b2"],
                capturable=is_cap,
            )
            if sc is None:
                continue
            lr_t, ibc1_t, ibc2_t, st_pre_t, ok_lr = sc
            kw = dict(
                param=it["p_local"],
                grad=it["g_local"],
                m_q=it["m_q"],
                v_q=it["v_q"],
                m_scale=it["m_scale"],
                v_scale=it["v_scale"],
                kahan_i8=it["kahan"],
                lr_t=lr_t,
                inv_bc1_t=ibc1_t,
                inv_bc2_t=ibc2_t,
                wd=float(it["wd"]),
                beta1=float(it["b1"]),
                beta2=float(it["b2"]),
                eps=float(it["eps"]),
                seed_u64=int(it["seed_i64"]) & 0xFFFFFFFFFFFFFFFF,
                step_t=st_pre_t,
                param_id=pid_det,
                weight_mode=int(it["eff_mode"]),
                epilogue=0,
                epilogue_buffers=None,
                stream=None,
                use_cautious=bool(it["use_cautious"]),
                m_nf4_sr=bool(optimizer.m_nf4_sr),
            )
            if bool(getattr(bk, "supports_cautious_max_scale", False)):
                c_max = getattr(optimizer, "cautious_max_scale", None)
                kw["cautious_max_scale"] = c_max
                kw["cautious_min_phi"] = cautious_scale_to_min_phi(c_max)
            bk.step_single(**filter_opt_kwargs(bk, "step_single", kw))
            if is_cap:
                assert ok_lr is not None
                it["step_t"].add_(ok_lr.to(dtype=it["step_t"].dtype))
            record_optimizer_step_stats(
                optimizer.monitor, step=active_monitor_step(optimizer), st=it.get("st")
            )
        return True
    pids_det = [int(it.get("global_idx", idx)) for idx, it in enumerate(m_items)]
    topo_key = (
        bk.name,
        str(dev),
        stream_key,
        first["p_local"].dtype,
        first["g_local"].dtype,
        first["eff_mode"],
        first["use_cautious"],
        optimizer.m_codebook,
        is_cap,
        tuple(pids_det),
    )
    static_sig = tuple(
        (
            it["p_local"].data_ptr(),
            it["m_q"].data_ptr(),
            it["m_scale"].data_ptr(),
            it["v_q"].data_ptr(),
            it["v_scale"].data_ptr(),
            it["kahan"].data_ptr() if it["kahan"] is not None else 0,
            float(it["wd"]),
            int(it["seed_i64"]),
        )
        for it in m_items
    )
    g_sig = tuple(int(it["g_local"].data_ptr()) for it in m_items)
    capturing = _mt_shared()._is_cuda_capturing(dev)
    cached = optimizer._plugin_mt_handles.get(topo_key)
    if cached is not None and cached[0] == static_sig:
        if capturing and cached[1] != g_sig:
            raise RuntimeError(
                "Plugin MT grad pointer changed during CUDA Graph capture; reuse static grad buffers."
            )
        handle = cached[2]
        optimizer._plugin_mt_handles[topo_key] = (static_sig, g_sig, handle)
    else:
        if capturing:
            raise RuntimeError(
                "Plugin MT bucket not warmed up before CUDA Graph capture; run one eager step first."
            )
        params = [it["p_local"] for it in m_items]
        states = [
            {
                "m_q": it["m_q"],
                "m_scale": it["m_scale"],
                "v_q": it["v_q"],
                "v_scale": it["v_scale"],
                **({"kahan_i8": it["kahan"]} if it["kahan"] is not None else {}),
            }
            for it in m_items
        ]
        grads = [it["g_local"] for it in m_items]
        if getattr(bk, "_is_kw_mt_bridge", False):
            handle = bk.prepare_multi(params, states, device=dev, grads=grads, param_ids=pids_det)
        else:
            handle = bk.prepare_multi(params, states, device=dev)
        optimizer._plugin_mt_handles[topo_key] = (static_sig, g_sig, handle)
    prev_val = first["step_t"] if is_cap else (int(first["step_next"]) - 1)
    sc = _mt_shared()._fill_plugin_scalars(
        optimizer,
        dev,
        ("mt", topo_key),
        lr=first["lr_t"] if is_cap else first["lr_f"],
        prev_step_val=prev_val,
        b1=first["b1"],
        b2=first["b2"],
        capturable=is_cap,
    )
    if sc is None:
        return True
    lr_t, ibc1_t, ibc2_t, st_pre_t, ok_lr = sc
    kw_m = dict(
        lr_t=lr_t,
        inv_bc1_t=ibc1_t,
        inv_bc2_t=ibc2_t,
        step_t=st_pre_t,
        weight_mode=int(first["eff_mode"]),
        beta1=float(first["b1"]),
        beta2=float(first["b2"]),
        eps=float(first["eps"]),
        wds=[float(it["wd"]) for it in m_items],
        seeds_u64=[int(it["seed_i64"]) & 0xFFFFFFFFFFFFFFFF for it in m_items],
        use_cautious=bool(first["use_cautious"]),
        m_nf4_sr=bool(optimizer.m_nf4_sr),
        stream=None,
    )
    if bool(getattr(bk, "supports_cautious_max_scale", False)):
        c_max = getattr(optimizer, "cautious_max_scale", None)
        kw_m["cautious_max_scale"] = c_max
        kw_m["cautious_min_phi"] = cautious_scale_to_min_phi(c_max)
    bk.step_multi(
        handle, [it["g_local"] for it in m_items], **filter_opt_kwargs(bk, "step_multi", kw_m)
    )
    if is_cap:
        assert ok_lr is not None
        inc = ok_lr.to(dtype=first["step_t"].dtype)
        step_ts = [it["step_t"] for it in m_items]
        torch._foreach_add_(step_ts, [inc] * len(step_ts))
    if optimizer.monitor is not None and getattr(optimizer.monitor, "enabled", True):
        m_step = active_monitor_step(optimizer)
        for it in m_items:
            record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))
    return True

