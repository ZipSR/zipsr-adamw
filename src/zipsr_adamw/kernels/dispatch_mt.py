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
"""Multi-tensor bucket cache, plugin/Triton launch, and epilogue dispatch helpers."""

from __future__ import annotations

import logging
import math
import os
import warnings
from collections import OrderedDict
from typing import Any, cast

import torch

from ..core.kernels.step_device import EPILOGUE_MONITOR, EPILOGUE_NONE
from ..core.primitives import (
    is_dtensor,
    to_signed_i64,
    unwrap_local,
    wrap_like_dtensor,
)
from ..core.runtime_hooks import (
    active_monitor_step,
    get_fp8_epilogue_launcher,
    get_param_name,
    get_target_ema_launcher,
    record_optimizer_step_stats,
)
from ..core.state_subclass import is_zipsr_state_4bit
from ..quant import (
    FP32_MAX,
    GUARDED_ABSMAX_EPS,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
)
from .backend import advance_step_and_validate_lr, resolve_backend_profile
from .plugin_api import (
    ZipSRFlatArenaKernelBackend,
    ZipSRKernelBackend,
    ZipSRMultiTensorKernelBackend,
    _call_supports,
    adapt_kw_multitensor_backend,
    filter_opt_kwargs,
    get_kernel_backend_dist,
)


def _mt_shared():
    from . import dispatch as _d

    return _d


def build_or_get_mt_bucket(
    mt_cache: OrderedDict[Any, Any], mt_cache_max_entries: int, topo_key: tuple[Any, ...],
    items: list[dict[str, Any]], *, blocks_per_program: int | None = None,
) -> tuple[dict[str, Any], bool]:  # fmt: skip
    """Cache static multi-tensor pointer tables per topology with race-free `g_ptrs` staging."""
    dev = items[0]["p_local"].device
    bpp = int(resolve_backend_profile(dev).blocks_per_program_mt if blocks_per_program is None else blocks_per_program)  # fmt: skip
    static_sig = tuple(
        (it["p_local"].data_ptr(), it["m_q"].data_ptr(), it["m_scale"].data_ptr(), it["v_q"].data_ptr(), it["v_scale"].data_ptr(), it["kahan"].data_ptr() if it["kahan"] is not None else 0, it["step_t"].data_ptr() if it.get("step_t") is not None else 0, int(it["n_blk"]), int(it["seed_i64"]), float(it["wd"]))
        for it in items
    )  # fmt: skip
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
                raise RuntimeError("MT grad pointer changed during CUDA Graph capture; reuse static grad buffers.")  # fmt: skip
            cached["g_ptrs"].copy_(torch.tensor(g_ptr_vals, dtype=torch.int64, device="cpu"))
            cached["last_g_sig"] = g_ptr_vals
        for entry, it in zip(cached["entries"], items, strict=True):
            entry["g"] = it["g_local"]
        return cached, False
    if capturing:
        raise RuntimeError("MT bucket not warmed up before CUDA Graph capture; run one eager step first.")  # fmt: skip
    cta_starts, n_blks, ctas_list, cur = [], [], [], 0
    for it in items:
        cta_starts.append(cur)
        nb = int(it["n_blk"])
        n_blks.append(nb)
        cn = (nb + bpp - 1) // bpp
        ctas_list.append(cn)
        cur += cn
    uniform_ctas = ctas_list[0] if (ctas_list and all(c == ctas_list[0] for c in ctas_list)) else 0  # fmt: skip
    entries = [{"p": it["p_local"], "g": it["g_local"], "m_q": it["m_q"], "m_scale": it["m_scale"], "v_q": it["v_q"], "v_scale": it["v_scale"], "kahan": it["kahan"], "wd": float(it["wd"]), "seed": int(it["seed_i64"])} for it in items]  # fmt: skip
    bucket: dict[str, Any] = {
        "static_sig": static_sig, "last_g_sig": g_ptr_vals, "device": dev, "blocks_per_program": bpp,
        "n_tensors": len(items), "total_ctas": cur, "uniform_ctas_per_tensor": uniform_ctas,
        "p_is_bf16": items[0]["p_local"].dtype == torch.bfloat16, "g_is_bf16": items[0]["g_local"].dtype == torch.bfloat16,
        "entries": entries,
        "p_ptrs": torch.tensor([it["p_local"].data_ptr() for it in items], dtype=torch.int64, device=dev),
        "g_ptrs": torch.tensor(g_ptr_vals, dtype=torch.int64, device=dev),
        "mq_ptrs": torch.tensor([it["m_q"].data_ptr() for it in items], dtype=torch.int64, device=dev),
        "ms_ptrs": torch.tensor([it["m_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev),
        "vq_ptrs": torch.tensor([it["v_q"].data_ptr() for it in items], dtype=torch.int64, device=dev),
        "vs_ptrs": torch.tensor([it["v_scale"].data_ptr() for it in items], dtype=torch.int64, device=dev),
        "kahan_ptrs": torch.tensor([it["kahan"].data_ptr() if it["kahan"] is not None else 0 for it in items], dtype=torch.int64, device=dev),
        "cta_starts": torch.tensor(cta_starts, dtype=torch.int32, device=dev),
        "n_blks": torch.tensor(n_blks, dtype=torch.int64, device=dev),
        "seeds": torch.tensor([int(it["seed_i64"]) for it in items], dtype=torch.int64, device=dev),
        "wds": torch.tensor([float(it["wd"]) for it in items], dtype=torch.float32, device=dev),
    }  # fmt: skip
    if is_cap:
        bucket["step_ptrs"] = torch.tensor([it["step_t"].data_ptr() for it in items], dtype=torch.int64, device=dev)  # fmt: skip
        bucket["cap_scalars"] = torch.zeros(5, dtype=torch.float32, device=dev)
    mt_cache[topo_key] = bucket
    mt_cache.move_to_end(topo_key)
    while len(mt_cache) > mt_cache_max_entries:
        mt_cache.popitem(last=False)
    return bucket, True


def extract_q_state(st: dict[str, Any], state_format: str) -> tuple[torch.Tensor, ...]:
    """Return `(m_q, m_scale, v_q, v_scale)` for packed or `ZipSRState4Bit` subclass state."""
    if state_format == "subclass":
        m_obj, v_obj = unwrap_local(st["exp_avg"]), unwrap_local(st["exp_avg_sq"])
        if not is_zipsr_state_4bit(m_obj) or not is_zipsr_state_4bit(v_obj):
            raise TypeError("state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq")  # fmt: skip
        return m_obj.codes, m_obj.scale, v_obj.codes, v_obj.scale
    return st["m_q"], st["m_scale"], st["v_q"], st["v_scale"]


def try_launch_plugin_single(
    optimizer: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    st: dict[str, Any], *, lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float,
    base_seed: int, capturable: bool, eff_mode: int, use_cautious: bool,
    lr_scale: torch.Tensor | None, param_id: int = 0,
) -> bool:  # fmt: skip
    """Dispatch single tensor to an external `ZipSRKernelBackend` when active and compatible."""
    if not getattr(optimizer, "_plugin_backend_active", False) or lr_scale is not None:
        return False
    if not p_local.is_contiguous() or (p_local.numel() % optimizer.block_size) != 0:
        return False
    bk = _mt_shared()._resolve_plugin_for_call(
        optimizer, dev=p_local.device, eff_mode=eff_mode, epilogue=0,
        p_dtype=p_local.dtype, g_dtype=g_local.dtype, use_cautious=use_cautious,
    )  # fmt: skip
    if bk is None or bk.name == "triton":
        return False
    if capturable and not getattr(bk, "supports_negative_lr_skip", False):
        raise RuntimeError(
            f"Plugin backend {bk.name!r} does not declare supports_negative_lr_skip=True; "
            "capturable=True is rejected to prevent invalid-LR optimizer state corruption."
        )
    if not g_local.is_contiguous():
        g_local = g_local.contiguous()
    if capturable and not isinstance(st.get("step"), torch.Tensor):
        st["step"] = torch.tensor(float(st.get("step", 0)), dtype=torch.float32, device=p_local.device)  # fmt: skip
    sc = _mt_shared()._fill_plugin_scalars(
        optimizer, p_local.device, int(param_id), lr=lr, prev_step_val=st["step"], b1=b1, b2=b2, capturable=capturable
    )  # fmt: skip
    if sc is None:
        return True
    lr_t, ibc1_t, ibc2_t, st_pre_t, ok_lr = sc
    m_q, m_sc, v_q, v_sc = extract_q_state(st, optimizer.state_format)
    kahan = unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None
    kw = dict(
        param=p_local, grad=g_local, m_q=m_q, v_q=v_q, m_scale=m_sc, v_scale=v_sc,
        kahan_i8=kahan, lr_t=lr_t, inv_bc1_t=ibc1_t, inv_bc2_t=ibc2_t, wd=float(wd),
        beta1=float(b1), beta2=float(b2), eps=float(eps), seed_u64=int(base_seed) & 0xFFFFFFFFFFFFFFFF,
        step_t=st_pre_t, param_id=int(param_id), weight_mode=int(eff_mode), epilogue=0,
        epilogue_buffers=None, stream=None, use_cautious=bool(use_cautious),
        m_nf4_sr=bool(optimizer.m_nf4_sr),
    )  # fmt: skip
    bk.step_single(**filter_opt_kwargs(bk, "step_single", kw))
    if capturable:
        assert ok_lr is not None
        st["step"].add_(ok_lr.to(dtype=st["step"].dtype))
    else:
        st["step"] = int(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"]) + 1  # fmt: skip
    return True


def try_launch_triton_single(
    optimizer: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    st: dict[str, Any], *, lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float,
    base_seed: int, capturable: bool, eff_mode: int, use_cautious: bool,
    lr_scale: torch.Tensor | None, triton_available: bool, is_triton_device_fn: Any,
    validate_dtypes_fn: Any, launch_single_fn: Any, param_id: int = 0,
) -> bool:  # fmt: skip
    """Attempt plugin or built-in single-tensor Triton v3 dispatch; False triggers eager fallback."""
    if getattr(optimizer, "_plugin_mode", None) == "none":
        return False
    if getattr(optimizer, "_plugin_backend_active", False):
        if try_launch_plugin_single(
            optimizer, p, p_local, g_local, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
            base_seed=base_seed, capturable=capturable, eff_mode=eff_mode,
            use_cautious=use_cautious, lr_scale=lr_scale, param_id=param_id,
        ):  # fmt: skip
            return True
    dev_triton = is_triton_device_fn(p_local.device)
    if optimizer.use_triton and triton_available and dev_triton:
        if not g_local.is_contiguous():
            g_local = g_local.contiguous()
        if not p_local.is_contiguous() and id(p) not in optimizer._warned_non_contig_ids:
            optimizer._warned_non_contig_ids.add(id(p))
            warnings.warn(f"Non-contiguous accelerator parameter (shape={tuple(p_local.shape)}); falling back to PyTorch eager path (allocates temporary Philox tensors).", UserWarning, stacklevel=3)  # fmt: skip
    can_triton = optimizer.use_triton and triton_available and dev_triton and p_local.is_contiguous() and g_local.is_contiguous()  # fmt: skip
    if can_triton and not validate_dtypes_fn(p_local, g_local, strict=False):
        if id(p) not in optimizer._warned_dtype_fallback_ids:
            optimizer._warned_dtype_fallback_ids.add(id(p))
            warnings.warn(f"Falling back to PyTorch eager path for unsupported Triton dtypes param={p_local.dtype}, grad={g_local.dtype}.", UserWarning, stacklevel=3)  # fmt: skip
        can_triton = False
    if not can_triton:
        return False
    bpp_s = optimizer.blocks_per_program if optimizer.blocks_per_program is not None else resolve_backend_profile(p_local.device).blocks_per_program  # fmt: skip
    m_q, m_scale, v_q, v_scale = extract_q_state(st, optimizer.state_format)
    kahan = unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None
    adv = advance_step_and_validate_lr(
        st, lr=lr, beta1=b1, beta2=b2, dev=p_local.device, lr_scale=lr_scale, capturable=capturable
    )  # fmt: skip
    if not adv.ok:
        return True
    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    m_cb = kkw.pop("m_codebook")
    mon_ep, mon_row, mon_cnt = _mt_shared()._active_monitor_buffers(optimizer, p_local.device, is_cap=adv.use_cap)  # fmt: skip
    extra: dict[str, Any] = dict(step_t=adv.step_dev, is_first_step=False, lr_scale=adv.lr_sc_dev) if adv.use_cap else dict(step_counter=adv.step_int, is_first_step=adv.is_first)  # fmt: skip
    if mon_ep == EPILOGUE_MONITOR:
        extra.update(epilogue=mon_ep, monitor_row=mon_row, monitor_cnt=mon_cnt)
    launch_single_fn(
        p_local, g_local, m_q, m_scale, v_q, v_scale, kahan, lr=lr, beta1=b1, beta2=b2,
        inv_bc1=adv.inv_bc1, bc1=adv.bc1, inv_sqrt_bc2=adv.inv_sqrt_bc2, eps=eps, weight_decay=wd,
        base_seed=base_seed, blocks_per_program=bpp_s, weight_mode=eff_mode,
        use_cautious=use_cautious, m_stochastic=optimizer.m_nf4_sr, m_codebook=m_cb,
        maxnreg=optimizer.triton_maxnreg, waves_per_eu=optimizer.triton_waves_per_eu, **kkw, **extra,
    )  # fmt: skip
    return True


def _try_dispatch_plugin_mt(
    optimizer: Any, m_items: list[dict[str, Any]], *, is_cap: bool, dev: torch.device, stream_key: int
) -> bool:  # fmt: skip
    first = m_items[0]
    bk = _mt_shared()._resolve_plugin_for_call(
        optimizer, dev=dev, eff_mode=first["eff_mode"], epilogue=0,
        p_dtype=first["p_local"].dtype, g_dtype=first["g_local"].dtype,
        use_cautious=first["use_cautious"],
    )  # fmt: skip
    if bk is None or bk.name == "triton":
        return False
    if is_cap and not getattr(bk, "supports_negative_lr_skip", False):
        raise RuntimeError(
            f"Plugin backend {bk.name!r} does not declare supports_negative_lr_skip=True; "
            "capturable=True is rejected to prevent invalid-LR optimizer state corruption."
        )
    if isinstance(bk, ZipSRFlatArenaKernelBackend):
        arena_desc, arena_scalars, arena_seed, arena_mask, ep_spec = bk.prepare_flat_arena(m_items, device=dev, is_cap=is_cap)  # fmt: skip
        bk.step_flat_arena(
            arena_desc, arena_scalars, len(m_items),
            seed_ptr_0d=arena_seed, active_mask_buf=arena_mask,
            launch_pdl=bool(getattr(bk, "supports_pdl", False)), fused_epilogue_spec=ep_spec,
        )  # fmt: skip
        m_step = active_monitor_step(optimizer)
        for it in m_items:
            if is_cap:
                lr_v = it["lr_t"]
                if isinstance(lr_v, torch.Tensor):
                    lb = lr_v.to(device=dev, dtype=torch.float32).reshape(())
                    it["step_t"].add_((torch.isfinite(lb) & (lb >= 0.0) & (lb < FP32_MAX)).to(dtype=it["step_t"].dtype))  # fmt: skip
                elif math.isfinite(float(lr_v)) and 0.0 <= float(lr_v) < FP32_MAX:
                    it["step_t"].add_(1.0)
            record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))
        return True
    min_mt = max(1, int(getattr(bk, "min_mt", 2))) if isinstance(bk, ZipSRMultiTensorKernelBackend) else 999999999  # fmt: skip
    if len(m_items) < min_mt:
        for idx, it in enumerate(m_items):
            pid_det = int(it.get("global_idx", idx))
            prev_val = it["step_t"] if is_cap else (int(it["step_next"]) - 1)
            sc = _mt_shared()._fill_plugin_scalars(optimizer, dev, pid_det, lr=it["lr_t"] if is_cap else it["lr_f"], prev_step_val=prev_val, b1=it["b1"], b2=it["b2"], capturable=is_cap)  # fmt: skip
            if sc is None:
                continue
            lr_t, ibc1_t, ibc2_t, st_pre_t, ok_lr = sc
            kw = dict(param=it["p_local"], grad=it["g_local"], m_q=it["m_q"], v_q=it["v_q"], m_scale=it["m_scale"], v_scale=it["v_scale"], kahan_i8=it["kahan"], lr_t=lr_t, inv_bc1_t=ibc1_t, inv_bc2_t=ibc2_t, wd=float(it["wd"]), beta1=float(it["b1"]), beta2=float(it["b2"]), eps=float(it["eps"]), seed_u64=int(it["seed_i64"]) & 0xFFFFFFFFFFFFFFFF, step_t=st_pre_t, param_id=pid_det, weight_mode=int(it["eff_mode"]), epilogue=0, epilogue_buffers=None, stream=None, use_cautious=bool(it["use_cautious"]), m_nf4_sr=bool(optimizer.m_nf4_sr))  # fmt: skip
            bk.step_single(**filter_opt_kwargs(bk, "step_single", kw))
            if is_cap:
                assert ok_lr is not None
                it["step_t"].add_(ok_lr.to(dtype=it["step_t"].dtype))
            record_optimizer_step_stats(optimizer.monitor, step=active_monitor_step(optimizer), st=it.get("st"))  # fmt: skip
        return True
    pids_det = [int(it.get("global_idx", idx)) for idx, it in enumerate(m_items)]
    topo_key = (bk.name, str(dev), stream_key, first["p_local"].dtype, first["g_local"].dtype, first["eff_mode"], first["use_cautious"], optimizer.m_codebook, is_cap, tuple(pids_det))  # fmt: skip
    static_sig = tuple((it["p_local"].data_ptr(), it["m_q"].data_ptr(), it["m_scale"].data_ptr(), it["v_q"].data_ptr(), it["v_scale"].data_ptr(), it["kahan"].data_ptr() if it["kahan"] is not None else 0, float(it["wd"]), int(it["seed_i64"])) for it in m_items)  # fmt: skip
    g_sig = tuple(int(it["g_local"].data_ptr()) for it in m_items)
    capturing = _mt_shared()._is_cuda_capturing(dev)
    cached = optimizer._plugin_mt_handles.get(topo_key)
    if cached is not None and cached[0] == static_sig:
        if capturing and cached[1] != g_sig:
            raise RuntimeError("Plugin MT grad pointer changed during CUDA Graph capture; reuse static grad buffers.")  # fmt: skip
        handle = cached[2]
        optimizer._plugin_mt_handles[topo_key] = (static_sig, g_sig, handle)
    else:
        if capturing:
            raise RuntimeError("Plugin MT bucket not warmed up before CUDA Graph capture; run one eager step first.")  # fmt: skip
        params = [it["p_local"] for it in m_items]
        states = [{"m_q": it["m_q"], "m_scale": it["m_scale"], "v_q": it["v_q"], "v_scale": it["v_scale"], **({"kahan_i8": it["kahan"]} if it["kahan"] is not None else {})} for it in m_items]  # fmt: skip
        grads = [it["g_local"] for it in m_items]
        if getattr(bk, "_is_kw_mt_bridge", False):
            handle = bk.prepare_multi(params, states, device=dev, grads=grads, param_ids=pids_det)  # fmt: skip
        else:
            handle = bk.prepare_multi(params, states, device=dev)
        optimizer._plugin_mt_handles[topo_key] = (static_sig, g_sig, handle)
    prev_val = first["step_t"] if is_cap else (int(first["step_next"]) - 1)
    sc = _mt_shared()._fill_plugin_scalars(optimizer, dev, ("mt", topo_key), lr=first["lr_t"] if is_cap else first["lr_f"], prev_step_val=prev_val, b1=first["b1"], b2=first["b2"], capturable=is_cap)  # fmt: skip
    if sc is None:
        return True
    lr_t, ibc1_t, ibc2_t, st_pre_t, ok_lr = sc
    kw_m = dict(lr_t=lr_t, inv_bc1_t=ibc1_t, inv_bc2_t=ibc2_t, step_t=st_pre_t, weight_mode=int(first["eff_mode"]), beta1=float(first["b1"]), beta2=float(first["b2"]), eps=float(first["eps"]), wds=[float(it["wd"]) for it in m_items], seeds_u64=[int(it["seed_i64"]) & 0xFFFFFFFFFFFFFFFF for it in m_items], use_cautious=bool(first["use_cautious"]), m_nf4_sr=bool(optimizer.m_nf4_sr), stream=None)  # fmt: skip
    bk.step_multi(handle, [it["g_local"] for it in m_items], **filter_opt_kwargs(bk, "step_multi", kw_m))  # fmt: skip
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
    optimizer: Any, mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]], *,
    is_accelerator_tensor_fn: Any, get_device_module_fn: Any, launch_single_fn: Any, launch_mt_fn: Any,
) -> None:  # fmt: skip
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
                stream_key = int(getattr(cur_s, "cuda_stream", getattr(cur_s, "xpu_stream", id(cur_s))))  # fmt: skip
            except Exception:
                stream_key = 0
        if plugin_on and _try_dispatch_plugin_mt(optimizer, m_items, is_cap=is_cap, dev=dev, stream_key=stream_key):  # fmt: skip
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
        mon_kw: dict[str, Any] = {"epilogue": mon_ep, "monitor_row": mon_row, "monitor_cnt": mon_cnt} if mon_ep == EPILOGUE_MONITOR else {}  # fmt: skip
        if len(m_items) == 1:
            bpp_s = optimizer.blocks_per_program if optimizer.blocks_per_program is not None else resolve_backend_profile(dev).blocks_per_program  # fmt: skip
            if is_cap:
                lr_arg, st_t = first["lr_t"], first["step_t"]
                if isinstance(lr_arg, torch.Tensor):
                    lr_b = lr_arg.to(device=dev, dtype=torch.float32).reshape(())
                    st_t.add_((torch.isfinite(lr_b) & (lr_b >= 0.0) & (lr_b < FP32_MAX)).to(st_t.dtype))  # fmt: skip
                elif math.isfinite(float(lr_arg)) and 0.0 <= float(lr_arg) < FP32_MAX:
                    st_t.add_(1.0)
                else:
                    continue
                cap_kw: dict[str, Any] = {"step_t": st_t, "is_first_step": False}
            else:
                lr_arg, cap_kw = first["lr_f"], {"step_counter": first["step_next"], "is_first_step": first["is_first"]}  # fmt: skip
            launch_single_fn(
                first["p_local"], first["g_local"], first["m_q"], first["m_scale"], first["v_q"],
                first["v_scale"], first["kahan"], lr=lr_arg, beta1=first["b1"], beta2=first["b2"],
                inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sqrt_bc2, eps=first["eps"],
                weight_decay=first["wd"], base_seed=first["seed_i64"], blocks_per_program=bpp_s,
                weight_mode=first["eff_mode"], use_cautious=first["use_cautious"],
                m_stochastic=optimizer.m_nf4_sr, m_codebook=m_cb, maxnreg=optimizer.triton_maxnreg,
                waves_per_eu=optimizer.triton_waves_per_eu, **kkw, **cap_kw, **mon_kw,
            )  # fmt: skip
            record_optimizer_step_stats(optimizer.monitor, step=active_monitor_step(optimizer), st=first.get("st"))  # fmt: skip
            continue
        bpp_mt = optimizer.blocks_per_program if optimizer.blocks_per_program is not None else resolve_backend_profile(dev).blocks_per_program_mt  # fmt: skip
        topo_key = (str(dev), stream_key, bpp_mt, first["p_local"].dtype == torch.bfloat16, first["g_local"].dtype == torch.bfloat16, first["eff_mode"], first["use_cautious"], m_cb, is_cap, tuple(id(it["p_local"]) for it in m_items))  # fmt: skip
        bucket = optimizer._build_or_get_mt_bucket(topo_key, m_items, blocks_per_program=bpp_mt)
        try:
            launch_mt_fn(
                bucket, lr=first["lr_t"] if is_cap else first["lr_f"], beta1=first["b1"],
                beta2=first["b2"], inv_bc1=inv_bc1, bc1=bc1, inv_sqrt_bc2=inv_sqrt_bc2,
                eps=first["eps"], step_counter=first["step_next"], blocks_per_program=bpp_mt,
                is_first_step=first["is_first"], weight_mode=first["eff_mode"],
                use_cautious=first["use_cautious"], m_stochastic=optimizer.m_nf4_sr,
                m_codebook=m_cb, maxnreg=optimizer.triton_maxnreg,
                waves_per_eu=optimizer.triton_waves_per_eu, capturable=is_cap, **kkw, **mon_kw,
            )  # fmt: skip
        finally:
            for entry in bucket["entries"]:
                entry["g"] = None
        if optimizer.monitor is not None and getattr(optimizer.monitor, "enabled", True):
            m_step = active_monitor_step(optimizer)
            for it in m_items:
                record_optimizer_step_stats(optimizer.monitor, step=m_step, st=it.get("st"))


def enqueue_mt_if_eligible(
    optimizer: Any, mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]],
    p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor, group: dict[str, Any],
    st: dict[str, Any], local_idx: int, global_idx: int, *, lr: float | torch.Tensor,
    b1: float, b2: float, eps: float, wd: float, triton_available: bool,
    is_triton_device_fn: Any, validate_dtypes_fn: Any, capturable: bool = False,
) -> bool:  # fmt: skip
    """Append parameter to `mt_buckets` if eligible for multi-tensor plugin or Triton launch."""
    if getattr(optimizer, "_plugin_mode", None) == "none":
        return False
    plugin_on = bool(getattr(optimizer, "_plugin_backend_active", False))
    dev_ok = (optimizer.use_triton and triton_available and is_triton_device_fn(p_local.device) and validate_dtypes_fn(p_local, g_local, strict=False)) or plugin_on  # fmt: skip
    raw_mt_cap = resolve_backend_profile(p_local.device).mt_max_numel if optimizer.mt_max_numel is None else optimizer.mt_max_numel  # fmt: skip
    eff_mt_cap = None if raw_mt_cap < 0 else int(raw_mt_cap)
    step_raw = st.get("step")
    cap_ok = (not capturable) or (isinstance(step_raw, torch.Tensor) and step_raw.dtype == torch.float32 and step_raw.device == p_local.device and step_raw.numel() == 1 and (not isinstance(lr, torch.Tensor) or (lr.dtype == torch.float32 and lr.device == p_local.device and lr.numel() == 1)))  # fmt: skip
    if not (dev_ok and group.get("lr_scale") is None and cap_ok and (capturable or not isinstance(lr, torch.Tensor)) and p_local.is_contiguous() and (p_local.numel() % optimizer.block_size) == 0 and (eff_mt_cap is None or p_local.numel() <= eff_mt_cap)):  # fmt: skip
        return False
    eff_mode, use_cautious = optimizer._effective_weight_mode(p_local, group), optimizer._should_apply_cautious(p, group)  # fmt: skip
    if plugin_on and not (optimizer.use_triton and triton_available and is_triton_device_fn(p_local.device) and validate_dtypes_fn(p_local, g_local, strict=False)):  # fmt: skip
        bk = _mt_shared()._resolve_plugin_for_call(optimizer, dev=p_local.device, eff_mode=eff_mode, epilogue=0, p_dtype=p_local.dtype, g_dtype=g_local.dtype, use_cautious=use_cautious)  # fmt: skip
        if bk is None or bk.name == "triton":
            return False
    if not g_local.is_contiguous():
        g_local = g_local.contiguous()
    if not capturable and not (math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX):
        return True
    if capturable:
        step_next, prev_s, lr_key, lr_f, lr_t, step_t = 0, -1, ("t", id(lr)) if isinstance(lr, torch.Tensor) else ("f", float(lr)), 0.0, lr, step_raw  # fmt: skip
    else:
        prev_s = int(step_raw.item()) if isinstance(step_raw, torch.Tensor) else int(step_raw or 0)
        step_next, st["step"], lr_key, lr_f, lr_t, step_t = prev_s + 1, prev_s + 1, ("f", float(lr)), float(lr), None, None  # fmt: skip
    m_q, m_scale, v_q, v_scale = extract_q_state(st, optimizer.state_format)
    base_seed = optimizer._derive_seed(p, group, local_idx, global_idx, 0)
    mkey = (str(p_local.device), p_local.dtype == torch.bfloat16, g_local.dtype == torch.bfloat16, prev_s == 0, eff_mode, use_cautious, optimizer.m_codebook, capturable, lr_key, b1, b2, eps, step_next)  # fmt: skip
    mt_buckets.setdefault(mkey, []).append({"p": p, "p_local": p_local, "g_local": g_local, "st": st, "m_q": m_q, "m_scale": m_scale, "v_q": v_q, "v_scale": v_scale, "kahan": unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None, "n_blk": p_local.numel() // optimizer.block_size, "seed_i64": to_signed_i64(base_seed), "wd": wd, "lr_f": lr_f, "lr_t": lr_t, "step_t": step_t, "capturable": capturable, "b1": b1, "b2": b2, "eps": eps, "is_first": prev_s == 0, "eff_mode": eff_mode, "use_cautious": use_cautious, "step_next": step_next, "group_key": id(group), "global_idx": int(global_idx)})  # fmt: skip
    return True


def maybe_dispatch_fp8_epilogue(
    optimizer: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    st: dict[str, Any], *, lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float,
    base_seed: int, capturable: bool, eff_mode: int, use_cautious: bool, lr_scale: torch.Tensor | None,
) -> bool:  # fmt: skip
    """Dispatch fused FP8/MXFP8 epilogue if `p` is registered; return False for normal path."""
    reg = optimizer._fp8_epilogue_targets
    target = reg.get(id(p)) if reg else None
    if target is None or target.row_data is None:
        return False
    if target.mode in ("fp8_rowwise", "fp8_tensorwise") and target.row_scale is None:
        return False
    if target.mode == "mxfp8_ue8m0_dual" and (target.col_data is None or target.col_scale is None):
        return False
    if optimizer.m_codebook != "nf4":
        raise RuntimeError("Invariant violated: FP8/MXFP8 epilogue reached step_dispatch with m_codebook != 'nf4'.")  # fmt: skip
    launch_zipsr_fp8_epilogue_step = get_fp8_epilogue_launcher()

    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    kkw.pop("m_codebook")
    status = launch_zipsr_fp8_epilogue_step(
        p_local, g_local, st, mode=target.mode, row_data=target.row_data, row_scale=target.row_scale,
        col_data=target.col_data, col_scale=target.col_scale, amax_buf=target.amax_buf,
        scale_is_inv=target.scale_is_inv, lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd,
        base_seed=base_seed, capturable=capturable, use_cautious=use_cautious, weight_mode=eff_mode,
        state_format=optimizer.state_format, block_size=optimizer.block_size, m_nf4_sr=optimizer.m_nf4_sr,
        blocks_per_program=optimizer.blocks_per_program,
        col_transposed=bool(getattr(target, "col_transposed", True)),
        swizzle_32_4_4=bool(getattr(target, "swizzle_32_4_4", False)),
        use_triton=bool(optimizer.use_triton and getattr(optimizer, "_plugin_mode", None) != "none"),
        lr_scale=lr_scale, **kkw,
    )  # fmt: skip
    if status == "skipped_invalid_lr":
        return True
    if target.delayed_scale_update and target.amax_buf is not None:
        target.update_delayed_scale_from_amax()
    target.mark_fresh(_mt_shared()._sync_host_step_counter(optimizer, p, st))
    return True


def apply_target_ema_fp32_param(
    optimizer: Any, p: torch.Tensor | None, p_local: torch.Tensor, *, lr_scale: torch.Tensor | None = None
) -> None:  # fmt: skip
    """Update a matched Target-Encoder parameter after an FP32-state Student step."""
    if p is None:
        return
    reg = getattr(optimizer, "_target_ema_targets", None)
    target = reg.get(id(p)) if reg else None
    if target is None:
        return
    t_loc = unwrap_local(target.target_param)
    tau_t = target.tau_buf.to(device=t_loc.device, dtype=torch.float32).reshape(())
    valid = torch.isfinite(tau_t) & (tau_t >= 0.0) & (tau_t <= 1.0)
    if lr_scale is not None:
        ls = lr_scale.to(device=t_loc.device, dtype=torch.float32).reshape(())
        valid = valid & torch.isfinite(ls) & (ls > 0.0) & (ls < FP32_MAX)
    alpha = torch.where(valid, 1.0 - tau_t, torch.zeros_like(tau_t))
    s_f = p_local.detach().to(device=t_loc.device, dtype=torch.float32)
    if t_loc.dtype == torch.float32:
        t_loc.copy_(torch.where(valid, torch.lerp(t_loc, s_f, alpha), t_loc))
    elif t_loc.dtype == torch.bfloat16:
        from ..quant import bf16_half_ulp_f32, fp32_to_bf16_sr_u16, pack_kahan_i8_rtn, philox4x32
        from .primitives import derive_hsdp_sr_seed, extract_dtensor_shard_coord

        step_val = int(getattr(optimizer, "_global_step", 0))
        fqn = get_param_name(p, optimizer) or str(getattr(target, "name", "") or id(p))
        p_seed = derive_hsdp_sr_seed(int(getattr(optimizer, "global_seed", 0)), step_val, fqn, extract_dtensor_shard_coord(target.target_param))  # fmt: skip
        s_flat, t_f = s_f.reshape(-1), t_loc.detach().reshape(-1).to(dtype=torch.float32)
        if getattr(target, "target_mode", "bf16_sr") == "bf16_kahan_sr":
            tk_buf = target.ensure_tgt_kahan()
            if tk_buf is not None:
                tk_flat = tk_buf.reshape(-1)
                t_ideal = torch.lerp(t_f + (tk_flat.to(dtype=torch.float32) / 127.0) * bf16_half_ulp_f32(t_f), s_flat, alpha)  # fmt: skip
                t_bf16 = t_ideal.to(dtype=torch.bfloat16)
                t_bf_f = t_bf16.to(dtype=torch.float32)
                tk_new = pack_kahan_i8_rtn(t_ideal - t_bf_f, bf16_half_ulp_f32(t_bf_f))
                t_loc.copy_(torch.where(valid, t_bf16.view_as(t_loc), t_loc))
                tk_flat.copy_(torch.where(valid, tk_new, tk_flat))
                return
        n_el = int(t_loc.numel())
        r0, _, _, _ = philox4x32(p_seed, torch.arange((n_el + 1) // 2, device=t_loc.device, dtype=torch.int64), step_counter=step_val)  # fmt: skip
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        t_loc.copy_(torch.where(valid, fp32_to_bf16_sr_u16(torch.lerp(t_f, s_flat, alpha), r16).view_as(t_loc), t_loc))  # fmt: skip
    else:
        t_loc.copy_(torch.where(valid, torch.lerp(t_loc.detach().to(dtype=torch.float32), s_f, alpha).to(dtype=t_loc.dtype), t_loc))  # fmt: skip


def maybe_dispatch_target_ema_epilogue(
    optimizer: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    st: dict[str, Any], *, lr: float | torch.Tensor, b1: float, b2: float, eps: float, wd: float,
    base_seed: int, capturable: bool, eff_mode: int, use_cautious: bool, lr_scale: torch.Tensor | None,
) -> bool:  # fmt: skip
    """Dispatch fused Target-Encoder EMA epilogue if `p` is registered."""
    reg = getattr(optimizer, "_target_ema_targets", None)
    target = reg.get(id(p)) if reg else None
    if target is None:
        return False
    if optimizer.m_codebook != "nf4":
        raise RuntimeError("Invariant violated: Target-EMA epilogue reached step_dispatch with m_codebook != 'nf4'.")  # fmt: skip
    launch_zipsr_target_ema_step = get_target_ema_launcher()

    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    kkw.pop("m_codebook")
    _backend, tk_out = launch_zipsr_target_ema_step(
        p_local, g_local, unwrap_local(target.target_param), st, tau=target.tau_buf,
        target_mode=target.target_mode, tgt_kahan=target.ensure_tgt_kahan(), lr=lr, beta1=b1,
        beta2=b2, eps=eps, weight_decay=wd, base_seed=base_seed, capturable=capturable,
        use_cautious=use_cautious, weight_mode=eff_mode, state_format=optimizer.state_format,
        block_size=optimizer.block_size, m_nf4_sr=optimizer.m_nf4_sr,
        blocks_per_program=optimizer.blocks_per_program,
        use_triton=bool(optimizer.use_triton and getattr(optimizer, "_plugin_mode", None) != "none"),
        lr_scale=lr_scale, **kkw,
    )  # fmt: skip
    if target.target_mode == "bf16_kahan_sr" and tk_out is not None:
        target.tgt_kahan = tk_out
    target.fresh_step = _mt_shared()._sync_host_step_counter(optimizer, p, st)
    return True


def maybe_dispatch_any_epilogue(
    optimizer: Any, p: torch.Tensor, p_local: torch.Tensor, g_local: torch.Tensor,
    st: dict[str, Any], **kw: Any,
) -> bool:  # fmt: skip
    """Dispatch FP8/MXFP8 or Target-EMA epilogue if registered; return False for normal path."""
    return maybe_dispatch_fp8_epilogue(optimizer, p, p_local, g_local, st, **kw) or maybe_dispatch_target_ema_epilogue(optimizer, p, p_local, g_local, st, **kw)  # fmt: skip
