# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multi-tensor bucket cache and plugin/Triton MT dispatch helpers."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import torch

from ..core.primitives import to_signed_i64, unwrap_local
from ..core.runtime_hooks import (
    active_monitor_step,
    record_optimizer_step_stats,
)
from ..quant import FP32_MAX
from .backend import is_triton_pdl_safe, resolve_backend_profile
from .dispatch_epilogue import extract_q_state
from .plugin_api import (
    ZipSRFlatArenaKernelBackend,
    ZipSRMultiTensorKernelBackend,
    cautious_scale_to_min_phi,
    check_plugin_cautious_or_warn,
    filter_opt_kwargs,
)
from .step_device import EPILOGUE_MONITOR


def _mt_shared():
    from . import dispatch as _d

    return _d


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
            int(it["seed_i64"]),
            float(it["wd"]),
        )
        for it in items
    )
    g_ptr_vals = tuple(int(it["g_local"].data_ptr()) for it in items)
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
            cached["g_ptrs"].copy_(torch.tensor(g_ptr_vals, dtype=torch.int64, device="cpu"))
            cached["last_g_sig"] = g_ptr_vals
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
        }
        for it in items
    ]
    bucket: dict[str, Any] = {
        "static_sig": static_sig,
        "last_g_sig": g_ptr_vals,
        "device": dev,
        "blocks_per_program": bpp,
        "n_tensors": len(items),
        "total_ctas": cur,
        "uniform_ctas_per_tensor": uniform_ctas,
        "p_is_bf16": items[0]["p_local"].dtype == torch.bfloat16,
        "g_is_bf16": items[0]["g_local"].dtype == torch.bfloat16,
        "entries": entries,
        "p_ptrs": torch.tensor(
            [it["p_local"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "g_ptrs": torch.tensor(g_ptr_vals, dtype=torch.int64, device=dev),
        "mq_ptrs": torch.tensor(
            [it["m_q"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "ms_ptrs": torch.tensor(
            [it["m_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "vq_ptrs": torch.tensor(
            [it["v_q"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "vs_ptrs": torch.tensor(
            [it["v_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev
        ),
        "kahan_ptrs": torch.tensor(
            [it["kahan"].data_ptr() if it["kahan"] is not None else 0 for it in items],
            dtype=torch.int64,
            device=dev,
        ),
        "cta_starts": torch.tensor(cta_starts, dtype=torch.int32, device=dev),
        "n_blks": torch.tensor(n_blks, dtype=torch.int64, device=dev),
        "seeds": torch.tensor([int(it["seed_i64"]) for it in items], dtype=torch.int64, device=dev),
        "wds": torch.tensor([float(it["wd"]) for it in items], dtype=torch.float32, device=dev),
    }
    if is_cap:
        bucket["step_ptrs"] = torch.tensor(
            [it["step_t"].data_ptr() for it in items], dtype=torch.int64, device=dev
        )
        bucket["cap_scalars"] = torch.zeros(5, dtype=torch.float32, device=dev)
    mt_cache[topo_key] = bucket
    mt_cache.move_to_end(topo_key)
    while len(mt_cache) > mt_cache_max_entries:
        mt_cache.popitem(last=False)
    return bucket, True


def _try_dispatch_plugin_mt(
    optimizer: Any,
    m_items: list[dict[str, Any]],
    *,
    is_cap: bool,
    dev: torch.device,
    stream_key: int,
) -> bool:
    first = m_items[0]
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
                    it["step_t"].add_(1.0)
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
        stream_key = 0
        if is_accelerator_tensor_fn(first["p_local"]):
            try:
                cur_s = get_device_module_fn(dev).current_stream(dev)
                stream_key = int(
                    getattr(cur_s, "cuda_stream", getattr(cur_s, "xpu_stream", id(cur_s)))
                )
            except Exception:
                stream_key = 0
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
            bpp_s = (
                optimizer.blocks_per_program
                if optimizer.blocks_per_program is not None
                else resolve_backend_profile(dev).blocks_per_program
            )
            if is_cap:
                lr_arg, st_t = first["lr_t"], first["step_t"]
                if isinstance(lr_arg, torch.Tensor):
                    lr_b = lr_arg.to(device=dev, dtype=torch.float32).reshape(())
                    st_t.add_(
                        (torch.isfinite(lr_b) & (lr_b >= 0.0) & (lr_b < FP32_MAX)).to(st_t.dtype)
                    )
                elif math.isfinite(float(lr_arg)) and 0.0 <= float(lr_arg) < FP32_MAX:
                    st_t.add_(1.0)
                else:
                    continue
                cap_kw: dict[str, Any] = {"step_t": st_t, "is_first_step": False}
            else:
                lr_arg, cap_kw = (
                    first["lr_f"],
                    {"step_counter": first["step_next"], "is_first_step": first["is_first"]},
                )
            launch_single_fn(
                first["p_local"],
                first["g_local"],
                first["m_q"],
                first["m_scale"],
                first["v_q"],
                first["v_scale"],
                first["kahan"],
                lr=lr_arg,
                beta1=first["b1"],
                beta2=first["b2"],
                inv_bc1=inv_bc1,
                bc1=bc1,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=first["eps"],
                weight_decay=first["wd"],
                base_seed=first["seed_i64"],
                blocks_per_program=bpp_s,
                weight_mode=first["eff_mode"],
                use_cautious=first["use_cautious"],
                m_stochastic=optimizer.m_nf4_sr,
                m_codebook=m_cb,
                maxnreg=optimizer.triton_maxnreg,
                waves_per_eu=optimizer.triton_waves_per_eu,
                **kkw,
                **cap_kw,
                **mon_kw,
            )
            record_optimizer_step_stats(
                optimizer.monitor, step=active_monitor_step(optimizer), st=first.get("st")
            )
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
            for entry in bucket["entries"]:
                entry["g"] = None
        if optimizer.monitor is not None and getattr(optimizer.monitor, "enabled", True):
            m_step = active_monitor_step(optimizer)
            for it in m_items:
                record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))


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
    cap_ok = (not capturable) or (
        isinstance(step_raw, torch.Tensor)
        and step_raw.dtype == torch.float32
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
        }
    )
    return True
