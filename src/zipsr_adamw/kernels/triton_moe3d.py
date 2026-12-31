# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Thin launcher & compatibility shim for 3D/4D grouped-expert MoE ZipSR-AdamW (`R1`).
Device kernel lives in `core/kernels/shells.py::zipsr_moe3d_shell_kernel` over the
single core `_zipsr_adamw_block_step_device`; the single CPU reference lives in
`core/step_cpu.py::step_moe3d_cpu_ref`.
"""
from __future__ import annotations
import math
import warnings
from typing import Any
import torch
from ..core.moe_lazy_decay import LazyDecaySchedule, LazySlotTracker
from ..core.primitives import to_signed_i64
from ..core.step_cpu import (
    _step_moe3d_cpu_ref_capturable,
    compute_step_log_decay,
    derive_expert_seed,
    detect_active_expert_mask,
    init_moe3d_expert_state,
    moe_expert_state_geometry,
    normalize_active_expert_mask,
    step_moe3d_cpu_ref,
    validate_cold_wd_policy,
    view_moe_experts_2d,
)
from ..kernels.shells import (
    _MOE3D_CUSTOM_OP_MODE,
    _register_triton_or_custom_op,
    _step_moe3d_captured_impl,
    _wrap_launch,
    check_epilogue_supported,
)
from ..kernels.shells import (
    zipsr_moe3d_shell_kernel as zipsr_adamw_4bit_moe3d_v3_kernel,
)
from ..kernels.triton_adamw.quant_helpers import EPILOGUE_MONITOR, EPILOGUE_NONE
from ..quant import ADAMW4BIT_BLOCK_SIZE, DEFAULT_PHILOX_ROUNDS, FP32_MAX
from .backend import (
    DEFAULT_BLOCKS_PER_PROGRAM,
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_INT8_KAHAN,
    WEIGHT_MODE_BF16_SR_NOECO,
    _triton_jit,
    build_zipsr_v3_l1_tables,
    cuda_noftz_launch_kw,
    needs_nv_noftz_ptx,
    normalize_cautious_max_scale,
    prepare_triton_launch_env,
    resolve_backend_profile,
    tl,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
)  # fmt: skip
from .triton_adamw.quant_helpers import (
    _bf16_half_ulp_f32,
    _fp32_to_bf16_sr_u16_triton,
    _pack_kahan_i8_rtn_triton,
    _philox4x32_scalar_hi,
)
def plan_lazy_wd_catchup_grid(n_slots: int, expert_numel: int, block: int = 256) -> tuple[int, int]:
    """Return CUDA-safe `(cdiv(expert_numel, block), n_slots)` grid for lazy WD catch-up."""
    ns = int(n_slots)
    if ns < 0 or ns > 65535:
        raise ValueError(f"MoE lazy WD catch-up gridDim.y requires 0 <= n_slots <= 65535, got {ns}.")
    return (triton.cdiv(int(expert_numel), int(block)), ns)
@_triton_jit
def _apply_lazy_wd_catchup_kernel(
    p_ptr,
    kahan_ptr,
    mask_ptr,
    catchup_ptr,
    expert_numel,
    HAS_KAHAN: tl.constexpr,
    BLOCK: tl.constexpr = 256,
    NV_NOFTZ_PTX: tl.constexpr = False,
    base_seed=0,
    step_counter=0,
    PHILOX_ROUNDS: tl.constexpr = DEFAULT_PHILOX_ROUNDS,
):
    """Apply closed-form cold-expert weight decay catch-up only on active lagging experts."""
    e_id = tl.program_id(axis=1).to(tl.int64)
    if tl.load(mask_ptr + e_id) == 0:
        return
    c = tl.load(catchup_ptr + e_id).to(tl.float32)
    if c == 1.0:
        return
    e_numel = tl.zeros((), dtype=tl.int64) + expert_numel
    offs = tl.program_id(axis=0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = offs < e_numel
    base = e_id * e_numel + offs
    w = tl.load(p_ptr + base, mask=m, other=0.0).to(tl.float32)
    if HAS_KAHAN:
        k = tl.load(kahan_ptr + base, mask=m, other=0).to(tl.float32)
        w_eff = (w + (k * 0.007874015718698502) * _bf16_half_ulp_f32(w)) * c
        w_bf = w_eff.to(tl.bfloat16)
        w_bf_f = w_bf.to(tl.float32)
        k_new = _pack_kahan_i8_rtn_triton(w_eff - w_bf_f, _bf16_half_ulp_f32(w_bf_f), NV_NOFTZ_PTX)
        tl.store(p_ptr + base, w_bf.to(p_ptr.dtype.element_ty), mask=m)
        tl.store(kahan_ptr + base, k_new, mask=m)
    elif p_ptr.dtype.element_ty == tl.bfloat16:
        seed_u64 = (tl.zeros((), dtype=tl.int64) + base_seed).to(tl.uint64) ^ (e_id.to(tl.uint64) * 0x9E3779B97F4A7C15)
        step_u64 = (tl.zeros((), dtype=tl.int64) + step_counter).to(tl.uint64)
        c0 = (offs >> 1).to(tl.uint32)
        c2, c3 = (step_u64 & 0xFFFFFFFF).to(tl.uint32), ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
        r0 = _philox4x32_scalar_hi(seed_u64, c0, 0, c2, c3, N_ROUNDS=PHILOX_ROUNDS, VEC_LEN=BLOCK)[0]
        r16 = tl.where((offs & 1) == 0, r0 & 0xFFFF, (r0 >> 16) & 0xFFFF)
        tl.store(p_ptr + base, _fp32_to_bf16_sr_u16_triton(w * c, r16), mask=m)
    else:
        tl.store(p_ptr + base, (w * c).to(p_ptr.dtype.element_ty), mask=m)
def _apply_lazy_wd_catchup_impl(
    p_2d: torch.Tensor, kahan_arg: torch.Tensor, eff_mask: torch.Tensor,
    catchup_t: torch.Tensor, expert_numel: int, has_kahan: bool,
) -> None:  # fmt: skip
    n_slots = int(p_2d.shape[0])
    grid = plan_lazy_wd_catchup_grid(n_slots, expert_numel, 256)
    _wrap_launch(_apply_lazy_wd_catchup_kernel)[grid](
        p_2d, kahan_arg, eff_mask, catchup_t, expert_numel,
        HAS_KAHAN=has_kahan, BLOCK=256,
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(p_2d.device),
        **cuda_noftz_launch_kw(p_2d.device),
    )
_LAZY_WD_OP_MODE: str = _register_triton_or_custom_op(
    [
        (
            "zipsr_adamw::moe3d_lazy_wd_catchup",
            _apply_lazy_wd_catchup_impl,
            ("p_2d", "kahan_arg"),
            lambda p_2d, kahan_arg, eff_mask, catchup_t, expert_numel, has_kahan: None,
        )
    ]
)
_WARNED_MOE3D_CPU_FALLBACK: bool = False
_MOE3D_DUMMY_CACHE: dict[tuple[str, int | None], dict[str, torch.Tensor]] = {}
_MOE3D_LR_SCALAR_CACHE: dict[tuple[str, int | None, float], torch.Tensor] = {}
def _get_moe3d_dummy_tensors(device: torch.device) -> dict[str, torch.Tensor]:
    """Return cached per-device dummy tensors so captured launches perform zero allocations."""
    key = (device.type, device.index)
    cached = _MOE3D_DUMMY_CACHE.get(key)
    if cached is not None:
        return cached
    cached = {
        "lr_scale_one": torch.ones((), dtype=torch.float32, device=device),
        "one_f32": torch.ones((), dtype=torch.float32, device=device),
        "one_i64": torch.ones((), dtype=torch.int64, device=device),
        "dummy_f32": torch.empty((1,), dtype=torch.float32, device=device),
        "dummy_u64": torch.empty((1,), dtype=torch.uint64, device=device),
        "dummy_i64": torch.empty((1,), dtype=torch.int64, device=device),
        "dummy_u8": torch.ones((1,), dtype=torch.uint8, device=device),
        "dummy_i8": torch.empty((1,), dtype=torch.int8, device=device),
    }
    _MOE3D_DUMMY_CACHE[key] = cached
    return cached
def _get_moe3d_lr_tensor(device: torch.device, lr: float | torch.Tensor) -> torch.Tensor:
    """Return a 0-D FP32 device tensor for `lr` without allocating on repeated captured calls."""
    if isinstance(lr, torch.Tensor):
        if lr.device == device and lr.dtype is torch.float32 and lr.ndim == 0:
            return lr
        return lr.to(device=device, dtype=torch.float32).reshape(())
    lr_f = float(lr)
    key = (device.type, device.index, lr_f)
    cached = _MOE3D_LR_SCALAR_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_MOE3D_LR_SCALAR_CACHE) >= 64:
        _MOE3D_LR_SCALAR_CACHE.pop(next(iter(_MOE3D_LR_SCALAR_CACHE)))
    t = torch.full((), lr_f, dtype=torch.float32, device=device)
    _MOE3D_LR_SCALAR_CACHE[key] = t
    return t
def launch_zipsr_moe3d_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    state: dict[str, Any],
    *,
    lr: float | torch.Tensor,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    eco_ef_gain: float = 0.0,
    eco_ef_cap: float = 0.15,
    base_seed: int = 0,
    weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True,
    m_stochastic: bool = False,
    use_l1_lut: bool = True,
    lazy_expert_step: bool = True,
    active_expert_mask: torch.Tensor | None = None,
    expert_id_map: torch.Tensor | None = None,
    lr_scale: torch.Tensor | float | None = None,
    sparse_pg_indexing: bool = False,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    blocks_per_program: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    maxnreg: int | None = None,
    waves_per_eu: int | None = None,
    use_triton: bool = True,
    capturable: bool = False,
    monitor_row: torch.Tensor | None = None,
    monitor_cnt: torch.Tensor | None = None,
    epilogue: int = EPILOGUE_NONE,
    m_codebook: str = "nf4",
    cold_wd_policy: str = "lazy_exact",
    cautious_max_scale: float | None = None,
) -> None:
    """Dispatch grouped-expert MoE 3D/4D update to `zipsr_moe3d_shell_kernel` or CPU reference."""
    eff_policy = validate_cold_wd_policy(cold_wd_policy)
    check_epilogue_supported(epilogue)
    if int(epilogue) == 4:
        raise NotImplementedError(
            "Use kernels.epilogue_delta_ema.launch_zipsr_delta_epilogue_step for EPILOGUE_DIRTY_XOR_DELTA (4)."
        )
    use_captured = bool(
        capturable or isinstance(state.get("step"), torch.Tensor) or isinstance(lr, torch.Tensor)
    )
    if use_captured and (sparse_pg_indexing or expert_id_map is not None):
        raise ValueError(
            "capturable=True / Tensor lr on grouped 3D/4D MoE kernels does not support "
            "sparse_pg_indexing=True or expert_id_map (host scatter/gather cannot execute "
            "inside CUDA Graph capture)."
        )
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not sparse_pg_indexing and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(
            f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}"
        )
    if sparse_pg_indexing and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")
    if num_experts == 0 or expert_numel == 0:
        if isinstance(state.get("step"), torch.Tensor):
            state["step"].add_(1)
        elif use_captured:
            state["step"] = torch.tensor(
                int(state.get("step", 0)) + 1, dtype=torch.int64, device=param.device
            )
        else:
            state["step"] = int(state.get("step", 0)) + 1
        return
    dev = param.device
    can_triton = (
        use_triton
        and TRITON_ZIPSR_AVAILABLE
        and dev.type in ("cuda", "xpu")
        and p_2d.is_contiguous()
        and g_2d.is_contiguous()
        and validate_triton_kernel_dtypes(p_2d, g_2d, strict=False)
    )
    if not can_triton:
        global _WARNED_MOE3D_CPU_FALLBACK
        if use_triton and dev.type in ("cuda", "xpu") and not _WARNED_MOE3D_CPU_FALLBACK:
            _WARNED_MOE3D_CPU_FALLBACK = True
            warnings.warn(
                f"launch_zipsr_moe3d_step falling back to step_moe3d_cpu_ref on device={dev} "
                f"(dtype={p_2d.dtype}, p_contig={p_2d.is_contiguous()}, "
                f"g_contig={g_2d.is_contiguous()}, triton_avail={TRITON_ZIPSR_AVAILABLE}).",
                UserWarning,
                stacklevel=2,
            )
        step_moe3d_cpu_ref(
            param, g_src, state, lr=lr if use_captured else float(lr),
            beta1=beta1, beta2=beta2, eps=eps, weight_decay=weight_decay,
            eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, base_seed=base_seed,
            weight_mode=weight_mode, use_cautious=use_cautious, m_stochastic=m_stochastic,
            lazy_expert_step=lazy_expert_step, active_expert_mask=active_expert_mask,
            expert_id_map=expert_id_map, lr_scale=lr_scale,
            sparse_pg_indexing=sparse_pg_indexing, philox_rounds=philox_rounds,
            capturable=use_captured, m_codebook=m_codebook, cold_wd_policy=eff_policy,
            cautious_max_scale=cautious_max_scale,
        )  # fmt: skip
        return
    blocks_per_expert = (expert_numel + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    prof = resolve_backend_profile(dev)
    dummies = _get_moe3d_dummy_tensors(dev)
    _p, bpp, eff_lut, _cm, _tbl_f, _tbl_u, lkwargs, m_cb_id = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_adamw_4bit_moe3d_v3_kernel, blocks_per_program=blocks_per_program,
        use_l1_lut=use_l1_lut, m_codebook=m_codebook,
        num_warps=prof.num_warps if num_warps is None else num_warps,
        num_stages=prof.num_stages if num_stages is None else num_stages,
        maxnreg=maxnreg, waves_per_eu=prof.waves_per_eu if waves_per_eu is None else waves_per_eu,
        available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    lut_mod = _p.lut_cache_mod if eff_lut else ""
    packed_tbl, sqrt_pair_u64 = (_tbl_f, _tbl_u) if eff_lut else (dummies["dummy_f32"], dummies["dummy_u64"])  # fmt: skip
    n_slots = (
        num_experts
        if use_captured
        else (int(state["m_q"].shape[0]) if sparse_pg_indexing else num_experts)
    )
    eff_mask = (
        (
            detect_active_expert_mask(g_src)
            if (lazy_expert_step and not sparse_pg_indexing)
            else torch.ones(n_slots, dtype=torch.uint8, device=dev)
        )
        if active_expert_mask is None
        else normalize_active_expert_mask(active_expert_mask, n_slots, dev)
    )
    has_lr_scale = (lr_scale is not None) or use_captured
    if isinstance(lr_scale, torch.Tensor):
        lr_sc_t = (
            lr_scale
            if (lr_scale.device == dev and lr_scale.dtype is torch.float32 and lr_scale.ndim == 0)
            else lr_scale.to(device=dev, dtype=torch.float32).reshape(())
        )
    elif lr_scale is not None:
        lr_sc_t = torch.tensor(float(lr_scale), dtype=torch.float32, device=dev)
    else:
        lr_sc_t = dummies["lr_scale_one"]
    lr_t = _get_moe3d_lr_tensor(dev, lr) if use_captured else None
    expert_steps = state["expert_steps"]
    eff_lr_t: torch.Tensor | None = None
    eff_sc_ok: torch.Tensor | None = None
    safe_lr_sc_t = lr_sc_t
    if has_lr_scale:
        eff_lr_t = lr_t if lr_t is not None else torch.full((), float(lr), dtype=torch.float32, device=dev)  # fmt: skip
        lr_ok_t = torch.isfinite(eff_lr_t) & (eff_lr_t >= 0.0) & (eff_lr_t.abs() < FP32_MAX)
        sc_ok_t = torch.isfinite(lr_sc_t) & (lr_sc_t > 0.0) & (lr_sc_t.abs() < FP32_MAX)
        eff_prod_t = eff_lr_t * torch.where(lr_ok_t & sc_ok_t, lr_sc_t, torch.zeros_like(lr_sc_t))
        eff_sc_ok = lr_ok_t & sc_ok_t & torch.isfinite(eff_prod_t) & (eff_prod_t >= 0.0) & (eff_prod_t.abs() < FP32_MAX)  # fmt: skip
        safe_lr_sc_t = torch.where(eff_sc_ok, lr_sc_t, torch.zeros_like(lr_sc_t))
        expert_steps.add_(eff_mask.to(dtype=torch.int64) * eff_sc_ok.to(dtype=torch.int64))
    elif math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX:
        expert_steps.add_(eff_mask.to(dtype=torch.int64))
    kahan_buf = state.get("kahan_i8")
    if kahan_buf is None and int(weight_mode) == WEIGHT_MODE_BF16_INT8_KAHAN:
        kahan_buf = torch.zeros_like(p_2d, dtype=torch.int8)
        state["kahan_i8"] = kahan_buf
    kahan_arg = kahan_buf if kahan_buf is not None else dummies["dummy_i8"]
    use_lazy_wd = (
        eff_policy == "lazy_exact"
        and not sparse_pg_indexing
        and float(weight_decay) != 0.0
        and (lazy_expert_step or active_expert_mask is not None)
    )
    if use_lazy_wd:
        e_acc = state.get("expert_log_decay_acc")
        if not isinstance(e_acc, torch.Tensor):
            e_acc = torch.zeros(n_slots, dtype=torch.float32, device=dev)
            state["expert_log_decay_acc"] = e_acc
        l_raw = state.get("log_decay_acc", 0.0)
        if use_captured or has_lr_scale or isinstance(l_raw, torch.Tensor):
            l_acc_t = l_raw if isinstance(l_raw, torch.Tensor) else torch.tensor(float(l_raw or 0.0), dtype=torch.float32, device=dev)  # fmt: skip
            state["log_decay_acc"] = l_acc_t
            if eff_lr_t is None or eff_sc_ok is None:
                eff_lr_t = lr_t if lr_t is not None else torch.full((), float(lr), dtype=torch.float32, device=dev)  # fmt: skip
                lr_ok_t = torch.isfinite(eff_lr_t) & (eff_lr_t >= 0.0) & (eff_lr_t.abs() < FP32_MAX)
                sc_ok_t = torch.isfinite(lr_sc_t) & (lr_sc_t > 0.0) & (lr_sc_t.abs() < FP32_MAX)
                eff_prod_t = eff_lr_t * torch.where(lr_ok_t & sc_ok_t, lr_sc_t, torch.zeros_like(lr_sc_t))  # fmt: skip
                eff_sc_ok = lr_ok_t & sc_ok_t & torch.isfinite(eff_prod_t) & (eff_prod_t >= 0.0) & (eff_prod_t.abs() < FP32_MAX)  # fmt: skip
                safe_lr_sc_t = torch.where(eff_sc_ok, lr_sc_t, torch.zeros_like(lr_sc_t))
            prod_t = eff_lr_t * safe_lr_sc_t * float(weight_decay)
            step_ld_t = torch.where(eff_sc_ok & (prod_t > 0.0), torch.log1p(-torch.clamp(prod_t, min=0.0, max=1.0 - 1e-7)), torch.zeros_like(prod_t))  # fmt: skip
            l_prev_t, l_next_t = l_acc_t.clone(), l_acc_t + step_ld_t
            catchup_t = torch.where(
                eff_sc_ok,
                torch.exp(torch.clamp(l_prev_t - e_acc, max=0.0)),
                torch.ones_like(e_acc),
            )
            l_acc_t.copy_(l_next_t)
            e_acc.copy_(torch.where((eff_mask > 0) & eff_sc_ok, l_next_t, e_acc))
        else:
            l_prev_f = float(l_raw or 0.0)
            lr_ok_f = math.isfinite(float(lr)) and 0.0 <= float(lr) < FP32_MAX
            l_next_f = l_prev_f + (compute_step_log_decay(float(lr), float(weight_decay)) if lr_ok_f else 0.0)  # fmt: skip
            catchup_t = torch.exp(torch.clamp(l_prev_f - e_acc, max=0.0)) if lr_ok_f else torch.ones_like(e_acc)  # fmt: skip
            if isinstance(l_raw, torch.Tensor):
                l_raw.fill_(l_next_f)
            else:
                state["log_decay_acc"] = torch.tensor(l_next_f, dtype=torch.float32, device=dev)
            if lr_ok_f:
                e_acc.copy_(torch.where(eff_mask > 0, torch.full_like(e_acc, l_next_f), e_acc))
        has_kahan_cu = kahan_buf is not None and p_2d.dtype == torch.bfloat16
        catchup_fn = (
            torch.ops.zipsr_adamw.moe3d_lazy_wd_catchup
            if _LAZY_WD_OP_MODE in ("triton_op", "custom_op")
            else _apply_lazy_wd_catchup_impl
        )
        catchup_fn(p_2d, kahan_arg, eff_mask, catchup_t, int(expert_numel), has_kahan_cu)
    has_id_map = expert_id_map is not None
    id_map_arg = (
        expert_id_map.to(device=dev, dtype=torch.int64).contiguous()
        if expert_id_map is not None
        else (dummies["dummy_i64"] if use_captured else p_2d)
    )
    if monitor_row is not None and monitor_cnt is not None:
        has_monitor = True
        mon_row_arg, mon_cnt_arg = monitor_row, monitor_cnt
    else:
        has_monitor = False
        mon_row_arg, mon_cnt_arg = dummies["dummy_f32"], dummies["dummy_f32"]
    if use_captured:
        assert lr_t is not None
        eff_maxnreg = int(lkwargs["maxnreg"]) if "maxnreg" in lkwargs else -1
        eff_wpe = int(lkwargs["waves_per_eu"]) if "waves_per_eu" in lkwargs else -1
        cap_fn = (
            torch.ops.zipsr_adamw.step_moe3d_captured
            if _MOE3D_CUSTOM_OP_MODE in ("triton_op", "custom_op")
            else _step_moe3d_captured_impl
        )
        cap_fn(
            p_2d, g_2d, state["m_q"], state["m_scale"], state["v_q"], state["v_scale"],
            kahan_arg, eff_mask, expert_steps, id_map_arg, safe_lr_sc_t, lr_t,
            packed_tbl, sqrt_pair_u64, mon_row_arg, mon_cnt_arg,
            int(expert_numel), int(blocks_per_expert),
            float(beta1), float(beta2), float(eps), float(weight_decay),
            float(eco_ef_gain), float(eco_ef_cap), int(to_signed_i64(base_seed)),
            int(bpp), int(weight_mode), bool(use_cautious), bool(m_stochastic), eff_lut,
            bool(lazy_expert_step or active_expert_mask is not None), True, has_monitor,
            int(philox_rounds), lut_mod,
            int(lkwargs["num_warps"]), int(lkwargs["num_stages"]), eff_maxnreg, eff_wpe, m_cb_id,
            normalize_cautious_max_scale(cautious_max_scale),
        )  # fmt: skip
        step_cur = state.get("step")
        if isinstance(step_cur, torch.Tensor):
            step_cur.add_(1)
        else:
            state["step"] = torch.tensor(
                int(step_cur or 0) + 1, dtype=torch.int64, device=dev
            )
        return
    grid = (n_slots, triton.cdiv(blocks_per_expert, bpp))
    ep_id = EPILOGUE_MONITOR if has_monitor else int(epilogue)
    zipsr_adamw_4bit_moe3d_v3_kernel[grid](
        p_2d, g_2d, state["m_q"], state["m_scale"], state["v_q"], state["v_scale"],
        kahan_arg, eff_mask, expert_steps, id_map_arg, safe_lr_sc_t,
        expert_numel, blocks_per_expert, float(lr),
        float(beta1), float(beta2), float(eps), float(weight_decay),
        float(eco_ef_gain), float(eco_ef_cap), int(to_signed_i64(base_seed)),
        packed_tbl, sqrt_pair_u64,
        lr_ptr=dummies["lr_scale_one"], monitor_row_ptr=mon_row_arg, monitor_cnt_ptr=mon_cnt_arg,
        BLOCKS_PER_PROGRAM=bpp, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_stochastic), USE_L1_LUT=eff_lut,
        HAS_ACTIVE_MASK=bool(
            (lazy_expert_step and not sparse_pg_indexing) or active_expert_mask is not None
        ),
        HAS_EXPERT_ID_MAP=has_id_map, HAS_LR_SCALE=has_lr_scale,
        SPARSE_PG_INDEXING=bool(sparse_pg_indexing and has_id_map),
        PHILOX_ROUNDS=int(philox_rounds), LUT_CACHE_MOD=lut_mod,
        CAPTURED_TENSORS=False, EPILOGUE=ep_id, M_CODEBOOK=m_cb_id,
        CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(cautious_max_scale),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
        one_m_beta1=1.0 - float(beta1), one_m_beta2=1.0 - float(beta2),
        **lkwargs,
    )  # fmt: skip
    state["step"] = int(state.get("step", 0)) + 1
def compute_moe3d_f64_catchup_vector(
    schedule: LazyDecaySchedule,
    tracker: LazySlotTracker,
    cur_step: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute exact per-expert FP32 catch-up factors from float64 `cum_log_wd` prefix sum."""
    ls_cpu = tracker.i32_view(cur_step).detach().cpu().tolist()
    prev = max(0, int(cur_step) - 1)
    vals = [schedule.factor(int(s), prev) for s in ls_cpu]
    return torch.tensor(vals, dtype=torch.float32, device=device)


__all__ = [
    "DEFAULT_BLOCKS_PER_PROGRAM", "WEIGHT_MODE_BF16_INT8_KAHAN", "WEIGHT_MODE_BF16_SR_NOECO",
    "_MOE3D_CUSTOM_OP_MODE", "_philox4x32_scalar_hi", "_step_moe3d_captured_impl",
    "_step_moe3d_cpu_ref_capturable", "compute_moe3d_f64_catchup_vector",
    "derive_expert_seed", "detect_active_expert_mask",
    "init_moe3d_expert_state", "launch_zipsr_moe3d_step", "moe_expert_state_geometry",
    "step_moe3d_cpu_ref", "view_moe_experts_2d", "zipsr_adamw_4bit_moe3d_v3_kernel",
]  # fmt: skip
