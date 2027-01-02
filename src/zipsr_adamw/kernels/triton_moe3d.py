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
def _moe3d_validate_and_check_empty(
    param: torch.Tensor, grad: torch.Tensor, state: dict[str, Any], kw: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, bool] | None:
    use_cap = bool(kw["cap"] or isinstance(state.get("step"), torch.Tensor) or isinstance(kw["lr"], torch.Tensor))
    if use_cap and (kw["sparse"] or kw["eid_map"] is not None):
        raise ValueError(
            "capturable=True / Tensor lr on grouped 3D/4D MoE kernels does not support "
            "sparse_pg_indexing=True or expert_id_map (host scatter/gather cannot execute "
            "inside CUDA Graph capture)."
        )
    p_2d, num_experts, expert_numel = view_moe_experts_2d(param)
    g_src = grad if grad.is_contiguous() else grad.contiguous()
    g_2d, g_e, g_ne = view_moe_experts_2d(g_src)
    if not kw["sparse"] and (g_e != num_experts or g_ne != expert_numel):
        raise ValueError(f"MoE shape mismatch: param={tuple(param.shape)} vs grad={tuple(grad.shape)}")
    if kw["sparse"] and g_ne != expert_numel:
        raise ValueError(f"MoE expert_numel mismatch: param={expert_numel} vs grad={g_ne}")
    if num_experts == 0 or expert_numel == 0:
        if isinstance(state.get("step"), torch.Tensor):
            state["step"].add_(1)
        elif use_cap:
            state["step"] = torch.tensor(int(state.get("step", 0)) + 1, dtype=torch.int64, device=param.device)
        else:
            state["step"] = int(state.get("step", 0)) + 1
        return None
    return p_2d, g_src, g_2d, num_experts, expert_numel, use_cap


def _moe3d_cpu_fallback(
    param: torch.Tensor, g_src: torch.Tensor, p_2d: torch.Tensor, g_2d: torch.Tensor,
    state: dict[str, Any], use_cap: bool, kw: dict[str, Any],
) -> None:
    global _WARNED_MOE3D_CPU_FALLBACK
    if kw["use_triton"] and param.device.type in ("cuda", "xpu") and not _WARNED_MOE3D_CPU_FALLBACK:
        _WARNED_MOE3D_CPU_FALLBACK = True
        warnings.warn(
            f"launch_zipsr_moe3d_step falling back to step_moe3d_cpu_ref on device={param.device} "
            f"(dtype={p_2d.dtype}, p_contig={p_2d.is_contiguous()}, g_contig={g_2d.is_contiguous()}, triton_avail={TRITON_ZIPSR_AVAILABLE}).",
            UserWarning, stacklevel=2,
        )
    step_moe3d_cpu_ref(
        param, g_src, state, lr=kw["lr"] if use_cap else float(kw["lr"]),
        beta1=kw["b1"], beta2=kw["b2"], eps=kw["eps"], weight_decay=kw["wd"],
        eco_ef_gain=kw["eco_g"], eco_ef_cap=kw["eco_c"], base_seed=kw["seed"],
        weight_mode=kw["w_mode"], use_cautious=kw["cautious"], m_stochastic=kw["m_sr"],
        lazy_expert_step=kw["lazy"], active_expert_mask=kw["mask"], expert_id_map=kw["eid_map"],
        lr_scale=kw["lr_scale"], sparse_pg_indexing=kw["sparse"], philox_rounds=kw["rounds"],
        capturable=use_cap, m_codebook=kw["cb"], cold_wd_policy=kw["policy"],
        cautious_max_scale=kw["c_max"],
    )


def _moe3d_eval_lr_guard(
    lr_t: torch.Tensor | None, lr: Any, lr_sc_t: torch.Tensor, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eff_lr_t = lr_t if lr_t is not None else torch.full((), float(lr), dtype=torch.float32, device=dev)
    lr_ok = torch.isfinite(eff_lr_t) & (eff_lr_t >= 0.0) & (eff_lr_t.abs() < FP32_MAX)
    sc_ok = torch.isfinite(lr_sc_t) & (lr_sc_t > 0.0) & (lr_sc_t.abs() < FP32_MAX)
    prod = eff_lr_t * torch.where(lr_ok & sc_ok, lr_sc_t, torch.zeros_like(lr_sc_t))
    eff_ok = lr_ok & sc_ok & torch.isfinite(prod) & (prod >= 0.0) & (prod.abs() < FP32_MAX)
    return eff_lr_t, eff_ok, torch.where(eff_ok, lr_sc_t, torch.zeros_like(lr_sc_t))


def _moe3d_prep_mask_and_steps(
    state: dict[str, Any], g_src: torch.Tensor, dev: torch.device,
    n_slots: int, use_cap: bool, dummies: dict[str, torch.Tensor], kw: dict[str, Any],
) -> tuple[torch.Tensor, bool, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if kw["mask"] is not None:
        eff_mask = normalize_active_expert_mask(kw["mask"], n_slots, dev)
    elif kw["lazy"] and not kw["sparse"]:
        eff_mask = detect_active_expert_mask(g_src)
    else:
        eff_mask = torch.ones(n_slots, dtype=torch.uint8, device=dev)
    ls = kw["lr_scale"]
    if isinstance(ls, torch.Tensor):
        lr_sc_t = ls if (ls.device == dev and ls.dtype is torch.float32 and ls.ndim == 0) else ls.to(device=dev, dtype=torch.float32).reshape(())
    else:
        lr_sc_t = torch.tensor(float(ls), dtype=torch.float32, device=dev) if ls is not None else dummies["lr_scale_one"]
    has_ls = (ls is not None) or use_cap
    lr_t = _get_moe3d_lr_tensor(dev, kw["lr"]) if use_cap else None
    if has_ls:
        eff_lr_t, eff_ok, safe_sc = _moe3d_eval_lr_guard(lr_t, kw["lr"], lr_sc_t, dev)
        state["expert_steps"].add_(eff_mask.to(dtype=torch.int64) * eff_ok.to(dtype=torch.int64))
        return eff_mask, True, safe_sc, lr_t, eff_lr_t, eff_ok
    if math.isfinite(float(kw["lr"])) and 0.0 <= float(kw["lr"]) < FP32_MAX:
        state["expert_steps"].add_(eff_mask.to(dtype=torch.int64))
    return eff_mask, False, lr_sc_t, lr_t, None, None


def _moe3d_lazy_wd_cap(
    state: dict[str, Any], e_acc: torch.Tensor, l_raw: Any, eff_mask: torch.Tensor,
    st_info: tuple[Any, ...], kw: dict[str, Any],
) -> torch.Tensor:
    l_acc = l_raw if isinstance(l_raw, torch.Tensor) else torch.tensor(float(l_raw or 0.0), dtype=torch.float32, device=st_info[0])
    state["log_decay_acc"] = l_acc
    eff_lr_t, eff_sc_ok, safe_sc = (st_info[6], st_info[7], st_info[4]) if (st_info[6] is not None and st_info[7] is not None) else _moe3d_eval_lr_guard(st_info[5], kw["lr"], st_info[4], st_info[0])
    prod = eff_lr_t * safe_sc * float(kw["wd"])
    step_ld = torch.where(eff_sc_ok & (prod > 0.0), torch.log1p(-torch.clamp(prod, min=0.0, max=1.0 - 1e-7)), torch.zeros_like(prod))
    catchup_t = torch.where(
                eff_sc_ok,
                torch.exp(torch.clamp(l_acc.clone() - e_acc, max=0.0)),
                torch.ones_like(e_acc),
            )
    l_acc.copy_(l_acc + step_ld)
    e_acc.copy_(torch.where((eff_mask > 0) & eff_sc_ok, l_acc, e_acc))
    return catchup_t


def _moe3d_apply_lazy_wd(
    p_2d: torch.Tensor, state: dict[str, Any], kahan_arg: torch.Tensor,
    eff_mask: torch.Tensor, st_info: tuple[Any, ...], kw: dict[str, Any], has_kahan: bool,
) -> None:
    e_acc = state["expert_log_decay_acc"] if isinstance(state.get("expert_log_decay_acc"), torch.Tensor) else torch.zeros(st_info[1], dtype=torch.float32, device=st_info[0])
    state["expert_log_decay_acc"] = e_acc
    l_raw = state.get("log_decay_acc", 0.0)
    if st_info[2] or st_info[3] or isinstance(l_raw, torch.Tensor):
        catchup_t = _moe3d_lazy_wd_cap(state, e_acc, l_raw, eff_mask, st_info, kw)
    else:
        lr_ok_f = math.isfinite(float(kw["lr"])) and 0.0 <= float(kw["lr"]) < FP32_MAX
        l_next_f = float(l_raw or 0.0) + (compute_step_log_decay(float(kw["lr"]), float(kw["wd"])) if lr_ok_f else 0.0)
        catchup_t = torch.exp(torch.clamp(float(l_raw or 0.0) - e_acc, max=0.0)) if lr_ok_f else torch.ones_like(e_acc)
        state["log_decay_acc"] = torch.tensor(l_next_f, dtype=torch.float32, device=st_info[0])
        if lr_ok_f:
            e_acc.copy_(torch.where(eff_mask > 0, torch.full_like(e_acc, l_next_f), e_acc))
    fn = torch.ops.zipsr_adamw.moe3d_lazy_wd_catchup if _LAZY_WD_OP_MODE in ("triton_op", "custom_op") else _apply_lazy_wd_catchup_impl
    fn(p_2d, kahan_arg, eff_mask, catchup_t, int(p_2d.shape[1]), has_kahan)


def _moe3d_launch_captured(
    p_2d: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any], kahan_arg: torch.Tensor,
    eff_mask: torch.Tensor, aux: tuple[Any, ...], args: tuple[Any, ...], env: tuple[Any, ...], kw: dict[str, Any],
) -> None:
    assert args[6] is not None
    fn = torch.ops.zipsr_adamw.step_moe3d_captured if _MOE3D_CUSTOM_OP_MODE in ("triton_op", "custom_op") else _step_moe3d_captured_impl
    fn(
        p_2d, g_2d, state["m_q"], state["m_scale"], state["v_q"], state["v_scale"],
        kahan_arg, eff_mask, state["expert_steps"], aux[0], args[5], args[6], aux[3], aux[4],
        aux[1], aux[2], int(args[2]), int(args[1]), float(kw["b1"]), float(kw["b2"]),
        float(kw["eps"]), float(kw["wd"]), float(kw["eco_g"]), float(kw["eco_c"]),
        int(to_signed_i64(kw["seed"])), int(env[1]), int(kw["w_mode"]), bool(kw["cautious"]),
        bool(kw["m_sr"]), env[2], bool(kw["lazy"] or kw["mask"] is not None), True, aux[5],
        int(kw["rounds"]), env[0].lut_cache_mod if env[2] else "", int(env[6]["num_warps"]), int(env[6]["num_stages"]),
        int(env[6]["maxnreg"]) if "maxnreg" in env[6] else -1,
        int(env[6]["waves_per_eu"]) if "waves_per_eu" in env[6] else -1, env[7],
        normalize_cautious_max_scale(kw["c_max"]),
    )
    if isinstance(state.get("step"), torch.Tensor):
        state["step"].add_(1)
    else:
        state["step"] = torch.tensor(int(state.get("step") or 0) + 1, dtype=torch.int64, device=p_2d.device)


def _moe3d_launch_kernel(
    p_2d: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any], kahan_arg: torch.Tensor,
    eff_mask: torch.Tensor, args: tuple[Any, ...], env: tuple[Any, ...], kw: dict[str, Any],
) -> None:
    dev, dummies = p_2d.device, args[7]
    id_map = kw["eid_map"].to(device=dev, dtype=torch.int64).contiguous() if kw["eid_map"] is not None else (dummies["dummy_i64"] if args[3] else p_2d)
    has_mon = kw["mon_row"] is not None and kw["mon_cnt"] is not None
    mon_r, mon_c = (kw["mon_row"], kw["mon_cnt"]) if has_mon else (dummies["dummy_f32"], dummies["dummy_f32"])
    ptbl, sp_u64 = (env[4], env[5]) if env[2] else (dummies["dummy_f32"], dummies["dummy_u64"])
    if args[3]:
        _moe3d_launch_captured(p_2d, g_2d, state, kahan_arg, eff_mask, (id_map, mon_r, mon_c, ptbl, sp_u64, has_mon), args, env, kw)
        return
    zipsr_adamw_4bit_moe3d_v3_kernel[(args[0], triton.cdiv(args[1], env[1]))](
        p_2d, g_2d, state["m_q"], state["m_scale"], state["v_q"], state["v_scale"],
        kahan_arg, eff_mask, state["expert_steps"], id_map, args[5], args[2], args[1],
        float(kw["lr"]), float(kw["b1"]), float(kw["b2"]), float(kw["eps"]), float(kw["wd"]),
        float(kw["eco_g"]), float(kw["eco_c"]), int(to_signed_i64(kw["seed"])), ptbl, sp_u64,
        lr_ptr=dummies["lr_scale_one"], monitor_row_ptr=mon_r, monitor_cnt_ptr=mon_c,
        BLOCKS_PER_PROGRAM=env[1], WEIGHT_MODE=int(kw["w_mode"]), USE_CAUTIOUS=bool(kw["cautious"]),
        M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=env[2],
        HAS_ACTIVE_MASK=bool((kw["lazy"] and not kw["sparse"]) or kw["mask"] is not None),
        HAS_EXPERT_ID_MAP=(kw["eid_map"] is not None), HAS_LR_SCALE=args[4],
        SPARSE_PG_INDEXING=bool(kw["sparse"] and kw["eid_map"] is not None),
        PHILOX_ROUNDS=int(kw["rounds"]), LUT_CACHE_MOD=env[0].lut_cache_mod if env[2] else "",
        CAPTURED_TENSORS=False, EPILOGUE=(EPILOGUE_MONITOR if has_mon else int(kw["epilogue"])),
        M_CODEBOOK=env[7], CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
        NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
        one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]), **env[6],
    )
    state["step"] = int(state.get("step", 0)) + 1


def _moe3d_run_triton(
    p_2d: torch.Tensor, g_src: torch.Tensor, g_2d: torch.Tensor, state: dict[str, Any],
    geom: tuple[int, int, bool], env: tuple[Any, ...], kw: dict[str, Any],
) -> None:
    dev, dummies = p_2d.device, _get_moe3d_dummy_tensors(p_2d.device)
    n_slots = geom[0] if geom[2] else (int(state["m_q"].shape[0]) if kw["sparse"] else geom[0])
    sc_info = _moe3d_prep_mask_and_steps(state, g_src, dev, n_slots, geom[2], dummies, kw)
    k_buf = state.get("kahan_i8")
    if k_buf is None and int(kw["w_mode"]) == WEIGHT_MODE_BF16_INT8_KAHAN:
        k_buf = state["kahan_i8"] = torch.zeros_like(p_2d, dtype=torch.int8)
    kahan_arg = k_buf if k_buf is not None else dummies["dummy_i8"]
    if kw["policy"] == "lazy_exact" and not kw["sparse"] and float(kw["wd"]) != 0.0 and (kw["lazy"] or kw["mask"] is not None):
        _moe3d_apply_lazy_wd(p_2d, state, kahan_arg, sc_info[0], (dev, n_slots, geom[2], sc_info[1], sc_info[2], sc_info[3], sc_info[4], sc_info[5]), kw, k_buf is not None and p_2d.dtype == torch.bfloat16)
    bpe = (geom[1] + ADAMW4BIT_BLOCK_SIZE - 1) // ADAMW4BIT_BLOCK_SIZE
    _moe3d_launch_kernel(p_2d, g_2d, state, kahan_arg, sc_info[0], (n_slots, bpe, geom[1], geom[2], sc_info[1], sc_info[2], sc_info[3], dummies), env, kw)


def launch_zipsr_moe3d_step(
    param: torch.Tensor, grad: torch.Tensor, state: dict[str, Any], *,
    lr: float | torch.Tensor, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    weight_decay: float = 0.0, eco_ef_gain: float = 0.0, eco_ef_cap: float = 0.15,
    base_seed: int = 0, weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO, use_cautious: bool = True,
    m_stochastic: bool = False, use_l1_lut: bool = True, lazy_expert_step: bool = True,
    active_expert_mask: torch.Tensor | None = None, expert_id_map: torch.Tensor | None = None,
    lr_scale: torch.Tensor | float | None = None, sparse_pg_indexing: bool = False,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS, blocks_per_program: int | None = None,
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, use_triton: bool = True, capturable: bool = False,
    monitor_row: torch.Tensor | None = None, monitor_cnt: torch.Tensor | None = None,
    epilogue: int = EPILOGUE_NONE, m_codebook: str = "nf4", cold_wd_policy: str = "lazy_exact",
    cautious_max_scale: float | None = None,
) -> None:
    """Dispatch grouped-expert MoE 3D/4D update to `zipsr_moe3d_shell_kernel` or CPU reference."""
    check_epilogue_supported(epilogue)
    if int(epilogue) == 4:
        raise NotImplementedError("Use kernels.epilogue_delta_ema.launch_zipsr_delta_epilogue_step for EPILOGUE_DIRTY_XOR_DELTA (4).")
    kw = {
        "lr": lr, "b1": beta1, "b2": beta2, "eps": eps, "wd": weight_decay, "eco_g": eco_ef_gain,
        "eco_c": eco_ef_cap, "seed": base_seed, "w_mode": weight_mode, "cautious": use_cautious,
        "m_sr": m_stochastic, "lut": use_l1_lut, "lazy": lazy_expert_step,
        "mask": active_expert_mask, "eid_map": expert_id_map, "lr_scale": lr_scale,
        "sparse": sparse_pg_indexing, "rounds": philox_rounds, "use_triton": use_triton,
        "cap": capturable, "mon_row": monitor_row, "mon_cnt": monitor_cnt, "epilogue": epilogue,
        "cb": m_codebook, "policy": validate_cold_wd_policy(cold_wd_policy), "c_max": cautious_max_scale,
    }
    if (vt := _moe3d_validate_and_check_empty(param, grad, state, kw)) is None:
        return
    if not (use_triton and TRITON_ZIPSR_AVAILABLE and param.device.type in ("cuda", "xpu") and vt[0].is_contiguous() and vt[2].is_contiguous() and validate_triton_kernel_dtypes(vt[0], vt[2], strict=False)):
        _moe3d_cpu_fallback(param, vt[1], vt[0], vt[2], state, vt[5], kw)
        return
    prof = resolve_backend_profile(param.device)
    env = prepare_triton_launch_env(
        param.device, kernel_fn=zipsr_adamw_4bit_moe3d_v3_kernel, blocks_per_program=blocks_per_program,
        use_l1_lut=use_l1_lut, m_codebook=m_codebook,
        num_warps=prof.num_warps if num_warps is None else num_warps,
        num_stages=prof.num_stages if num_stages is None else num_stages,
        maxnreg=maxnreg, waves_per_eu=prof.waves_per_eu if waves_per_eu is None else waves_per_eu,
        available=TRITON_ZIPSR_AVAILABLE, launch_kwargs_fn=triton_launch_kwargs,
        l1_tables_fn=build_zipsr_v3_l1_tables, profile_fn=resolve_backend_profile,
    )
    _moe3d_run_triton(vt[0], vt[1], vt[2], state, (vt[3], vt[4], vt[5]), env, kw)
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
