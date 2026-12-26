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
"""Single-tensor launcher and FP8/Target-EMA epilogue dispatch helpers."""

from __future__ import annotations

import warnings
from typing import Any

import torch

from ..core.primitives import unwrap_local
from ..core.runtime_hooks import (
    get_fp8_epilogue_launcher,
    get_param_name,
    get_target_ema_launcher,
)
from ..core.state_subclass import is_zipsr_state_4bit
from ..quant import FP32_MAX
from .backend import (
    advance_step_and_validate_lr,
    resolve_backend_profile,
    warn_triton_dtype_fallback_once,
)
from .plugin_api import (
    cautious_scale_to_min_phi,
    check_plugin_cautious_or_warn,
    filter_opt_kwargs,
)
from .step_device import EPILOGUE_MONITOR


def _mt_shared():
    from . import dispatch as _d

    return _d


def extract_q_state(st: dict[str, Any], state_format: str) -> tuple[torch.Tensor, ...]:
    """Return `(m_q, m_scale, v_q, v_scale)` for packed or `ZipSRState4Bit` subclass state."""
    if state_format == "subclass":
        m_obj, v_obj = unwrap_local(st["exp_avg"]), unwrap_local(st["exp_avg_sq"])
        if not is_zipsr_state_4bit(m_obj) or not is_zipsr_state_4bit(v_obj):
            raise TypeError(
                "state_format='subclass' requires ZipSRState4Bit for exp_avg and exp_avg_sq"
            )
        return m_obj.codes, m_obj.scale, v_obj.codes, v_obj.scale
    return st["m_q"], st["m_scale"], st["v_q"], st["v_scale"]


def try_launch_plugin_single(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    eff_mode: int,
    use_cautious: bool,
    lr_scale: torch.Tensor | None,
    param_id: int = 0,
) -> bool:
    """Dispatch single tensor to an external `ZipSRKernelBackend` when active and compatible."""
    if not getattr(optimizer, "_plugin_backend_active", False) or lr_scale is not None:
        return False
    if not p_local.is_contiguous() or (p_local.numel() % optimizer.block_size) != 0:
        return False
    bk = _mt_shared()._resolve_plugin_for_call(
        optimizer,
        dev=p_local.device,
        eff_mode=eff_mode,
        epilogue=0,
        p_dtype=p_local.dtype,
        g_dtype=g_local.dtype,
        use_cautious=use_cautious,
    )
    c_max = getattr(optimizer, "cautious_max_scale", None)
    if not check_plugin_cautious_or_warn(optimizer, bk, bool(use_cautious), c_max):
        return False
    if capturable and not getattr(bk, "supports_negative_lr_skip", False):
        raise RuntimeError(
            f"Plugin backend {bk.name!r} does not declare supports_negative_lr_skip=True; "
            "capturable=True is rejected to prevent invalid-LR optimizer state corruption."
        )
    if not g_local.is_contiguous():
        g_local = g_local.contiguous()
    if capturable and not isinstance(st.get("step"), torch.Tensor):
        st["step"] = torch.tensor(
            float(st.get("step", 0)), dtype=torch.float32, device=p_local.device
        )
    sc = _mt_shared()._fill_plugin_scalars(
        optimizer,
        p_local.device,
        int(param_id),
        lr=lr,
        prev_step_val=st["step"],
        b1=b1,
        b2=b2,
        capturable=capturable,
    )
    if sc is None:
        return True
    lr_t, ibc1_t, ibc2_t, st_pre_t, ok_lr = sc
    m_q, m_sc, v_q, v_sc = extract_q_state(st, optimizer.state_format)
    kahan = unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None
    kw = dict(
        param=p_local,
        grad=g_local,
        m_q=m_q,
        v_q=v_q,
        m_scale=m_sc,
        v_scale=v_sc,
        kahan_i8=kahan,
        lr_t=lr_t,
        inv_bc1_t=ibc1_t,
        inv_bc2_t=ibc2_t,
        wd=float(wd),
        beta1=float(b1),
        beta2=float(b2),
        eps=float(eps),
        seed_u64=int(base_seed) & 0xFFFFFFFFFFFFFFFF,
        step_t=st_pre_t,
        param_id=int(param_id),
        weight_mode=int(eff_mode),
        epilogue=0,
        epilogue_buffers=None,
        stream=None,
        use_cautious=bool(use_cautious),
        m_nf4_sr=bool(optimizer.m_nf4_sr),
    )
    if bool(getattr(bk, "supports_cautious_max_scale", False)):
        kw["cautious_max_scale"] = c_max
        kw["cautious_min_phi"] = cautious_scale_to_min_phi(c_max)
    bk.step_single(**filter_opt_kwargs(bk, "step_single", kw))
    if capturable:
        assert ok_lr is not None
        st["step"].add_(ok_lr.to(dtype=st["step"].dtype))
    else:
        st["step"] = (
            int(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"]) + 1
        )
    return True


def try_launch_triton_single(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    eff_mode: int,
    use_cautious: bool,
    lr_scale: torch.Tensor | None,
    triton_available: bool,
    is_triton_device_fn: Any,
    validate_dtypes_fn: Any,
    launch_single_fn: Any,
    param_id: int = 0,
) -> bool:
    """Attempt plugin or built-in single-tensor Triton v3 dispatch; False triggers eager fallback."""
    if getattr(optimizer, "_plugin_mode", None) == "none":
        return False
    if getattr(optimizer, "_plugin_backend_active", False):
        if try_launch_plugin_single(
            optimizer,
            p,
            p_local,
            g_local,
            st,
            lr=lr,
            b1=b1,
            b2=b2,
            eps=eps,
            wd=wd,
            base_seed=base_seed,
            capturable=capturable,
            eff_mode=eff_mode,
            use_cautious=use_cautious,
            lr_scale=lr_scale,
            param_id=param_id,
        ):
            return True
    dev_triton = is_triton_device_fn(p_local.device)
    if optimizer.use_triton and triton_available and dev_triton:
        if not g_local.is_contiguous():
            g_local = g_local.contiguous()
        if not p_local.is_contiguous() and id(p) not in optimizer._warned_non_contig_ids:
            optimizer._warned_non_contig_ids.add(id(p))
            warnings.warn(
                f"Non-contiguous accelerator parameter (shape={tuple(p_local.shape)}); falling back to PyTorch eager path (allocates temporary Philox tensors).",
                UserWarning,
                stacklevel=3,
            )
    can_triton = (
        optimizer.use_triton
        and triton_available
        and dev_triton
        and p_local.is_contiguous()
        and g_local.is_contiguous()
    )
    if can_triton and not validate_dtypes_fn(p_local, g_local, strict=False):
        warn_triton_dtype_fallback_once(optimizer, p_local, g_local, stacklevel=6)
        can_triton = False
    if not can_triton:
        return False
    bpp_s = (
        optimizer.blocks_per_program
        if optimizer.blocks_per_program is not None
        else resolve_backend_profile(p_local.device).blocks_per_program
    )
    m_q, m_scale, v_q, v_scale = extract_q_state(st, optimizer.state_format)
    kahan = unwrap_local(st["kahan_i8"]) if st.get("kahan_i8") is not None else None
    adv = advance_step_and_validate_lr(
        st, lr=lr, beta1=b1, beta2=b2, dev=p_local.device, lr_scale=lr_scale, capturable=capturable
    )
    if not adv.ok:
        return True
    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    m_cb = kkw.pop("m_codebook")
    mon_ep, mon_row, mon_cnt = _mt_shared()._active_monitor_buffers(
        optimizer, p_local.device, is_cap=adv.use_cap
    )
    extra: dict[str, Any] = (
        dict(step_t=adv.step_dev, is_first_step=False, lr_scale=adv.lr_sc_dev)
        if adv.use_cap
        else dict(step_counter=adv.step_int, is_first_step=adv.is_first)
    )
    if mon_ep == EPILOGUE_MONITOR:
        extra.update(epilogue=mon_ep, monitor_row=mon_row, monitor_cnt=mon_cnt)
    launch_single_fn(
        p_local,
        g_local,
        m_q,
        m_scale,
        v_q,
        v_scale,
        kahan,
        lr=lr,
        beta1=b1,
        beta2=b2,
        inv_bc1=adv.inv_bc1,
        bc1=adv.bc1,
        inv_sqrt_bc2=adv.inv_sqrt_bc2,
        eps=eps,
        weight_decay=wd,
        base_seed=base_seed,
        blocks_per_program=bpp_s,
        weight_mode=eff_mode,
        use_cautious=use_cautious,
        m_stochastic=optimizer.m_nf4_sr,
        m_codebook=m_cb,
        maxnreg=optimizer.triton_maxnreg,
        waves_per_eu=optimizer.triton_waves_per_eu,
        **kkw,
        **extra,
    )
    return True


def maybe_dispatch_fp8_epilogue(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    eff_mode: int,
    use_cautious: bool,
    lr_scale: torch.Tensor | None,
) -> bool:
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
        raise RuntimeError(
            "Invariant violated: FP8/MXFP8 epilogue reached step_dispatch with m_codebook != 'nf4'."
        )
    launch_zipsr_fp8_epilogue_step = get_fp8_epilogue_launcher()

    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    kkw.pop("m_codebook")
    status = launch_zipsr_fp8_epilogue_step(
        p_local,
        g_local,
        st,
        mode=target.mode,
        row_data=target.row_data,
        row_scale=target.row_scale,
        col_data=target.col_data,
        col_scale=target.col_scale,
        amax_buf=target.amax_buf,
        scale_is_inv=target.scale_is_inv,
        lr=lr,
        beta1=b1,
        beta2=b2,
        eps=eps,
        weight_decay=wd,
        base_seed=base_seed,
        capturable=capturable,
        use_cautious=use_cautious,
        weight_mode=eff_mode,
        state_format=optimizer.state_format,
        block_size=optimizer.block_size,
        m_nf4_sr=optimizer.m_nf4_sr,
        blocks_per_program=optimizer.blocks_per_program,
        col_transposed=bool(getattr(target, "col_transposed", True)),
        swizzle_32_4_4=bool(getattr(target, "swizzle_32_4_4", False)),
        use_triton=bool(
            optimizer.use_triton and getattr(optimizer, "_plugin_mode", None) != "none"
        ),
        lr_scale=lr_scale,
        optimizer=optimizer,
        **kkw,
    )
    if status == "skipped_invalid_lr":
        return True
    if target.delayed_scale_update and target.amax_buf is not None:
        target.update_delayed_scale_from_amax()
    target.mark_fresh(_mt_shared()._sync_host_step_counter(optimizer, p, st))
    return True


def apply_target_ema_fp32_param(
    optimizer: Any,
    p: torch.Tensor | None,
    p_local: torch.Tensor,
    *,
    lr_scale: torch.Tensor | None = None,
) -> None:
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
        from ..core.primitives import derive_hsdp_sr_seed, extract_dtensor_shard_coord
        from ..quant import bf16_half_ulp_f32, fp32_to_bf16_sr_u16, pack_kahan_i8_rtn, philox4x32

        step_val = int(getattr(optimizer, "_global_step", 0))
        fqn = get_param_name(p, optimizer) or str(getattr(target, "name", "") or id(p))
        p_seed = derive_hsdp_sr_seed(
            int(getattr(optimizer, "global_seed", 0)),
            step_val,
            fqn,
            extract_dtensor_shard_coord(target.target_param),
        )
        s_flat, t_f = s_f.reshape(-1), t_loc.detach().reshape(-1).to(dtype=torch.float32)
        if getattr(target, "target_mode", "bf16_sr") == "bf16_kahan_sr":
            tk_buf = target.ensure_tgt_kahan()
            if tk_buf is not None:
                tk_flat = tk_buf.reshape(-1)
                t_ideal = torch.lerp(
                    t_f + (tk_flat.to(dtype=torch.float32) / 127.0) * bf16_half_ulp_f32(t_f),
                    s_flat,
                    alpha,
                )
                t_bf16 = t_ideal.to(dtype=torch.bfloat16)
                t_bf_f = t_bf16.to(dtype=torch.float32)
                tk_new = pack_kahan_i8_rtn(t_ideal - t_bf_f, bf16_half_ulp_f32(t_bf_f))
                t_loc.copy_(torch.where(valid, t_bf16.view_as(t_loc), t_loc))
                tk_flat.copy_(torch.where(valid, tk_new, tk_flat))
                return
        n_el = int(t_loc.numel())
        r0, _, _, _ = philox4x32(
            p_seed,
            torch.arange((n_el + 1) // 2, device=t_loc.device, dtype=torch.int64),
            step_counter=step_val,
        )
        r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        t_loc.copy_(
            torch.where(
                valid,
                fp32_to_bf16_sr_u16(torch.lerp(t_f, s_flat, alpha), r16).view_as(t_loc),
                t_loc,
            )
        )
    else:
        t_loc.copy_(
            torch.where(
                valid,
                torch.lerp(t_loc.detach().to(dtype=torch.float32), s_f, alpha).to(
                    dtype=t_loc.dtype
                ),
                t_loc,
            )
        )


def maybe_dispatch_target_ema_epilogue(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    b1: float,
    b2: float,
    eps: float,
    wd: float,
    base_seed: int,
    capturable: bool,
    eff_mode: int,
    use_cautious: bool,
    lr_scale: torch.Tensor | None,
) -> bool:
    """Dispatch fused Target-Encoder EMA epilogue if `p` is registered."""
    reg = getattr(optimizer, "_target_ema_targets", None)
    target = reg.get(id(p)) if reg else None
    if target is None:
        return False
    if optimizer.m_codebook != "nf4":
        raise RuntimeError(
            "Invariant violated: Target-EMA epilogue reached step_dispatch with m_codebook != 'nf4'."
        )
    launch_zipsr_target_ema_step = get_target_ema_launcher()

    kkw = _mt_shared()._opt_kernel_kw(optimizer)
    kkw.pop("m_codebook")
    _backend, tk_out = launch_zipsr_target_ema_step(
        p_local, g_local, unwrap_local(target.target_param), st,
        tau=target.tau_buf, target_mode=target.target_mode, tgt_kahan=target.ensure_tgt_kahan(),
        lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd, base_seed=base_seed,
        capturable=capturable, use_cautious=use_cautious, weight_mode=eff_mode,
        state_format=optimizer.state_format, block_size=optimizer.block_size,
        m_nf4_sr=optimizer.m_nf4_sr, blocks_per_program=optimizer.blocks_per_program,
        use_triton=bool(optimizer.use_triton and getattr(optimizer, "_plugin_mode", None) != "none"),
        lr_scale=lr_scale, optimizer=optimizer, **kkw,
    )  # fmt: skip
    if target.target_mode == "bf16_kahan_sr" and tk_out is not None:
        target.tgt_kahan = tk_out
    target.fresh_step = _mt_shared()._sync_host_step_counter(optimizer, p, st)
    return True


def maybe_dispatch_any_epilogue(
    optimizer: Any,
    p: torch.Tensor,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    st: dict[str, Any],
    **kw: Any,
) -> bool:
    """Dispatch FP8/MXFP8 or Target-EMA epilogue if registered; return False for normal path."""
    return maybe_dispatch_fp8_epilogue(
        optimizer, p, p_local, g_local, st, **kw
    ) or maybe_dispatch_target_ema_epilogue(optimizer, p, p_local, g_local, st, **kw)
