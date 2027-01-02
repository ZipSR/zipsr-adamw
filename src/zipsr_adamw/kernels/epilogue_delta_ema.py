# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unified single-pass delta (`EPILOGUE=4`) and Target-EMA (`EPILOGUE=3`) epilogue launchers."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from ..core.config import validate_config_matrix
from ..core.primitives import (
    is_dtensor,
    is_shard_placement,
    to_signed_i64,
    unwrap_local,
)
from ..core.runtime_hooks import register_delta_epilogue_launcher
from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DEFAULT_PHILOX_ROUNDS,
)
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_SR_NOECO,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    cuda_noftz_launch_kw,
    extract_and_validate_4bit_state,
    needs_nv_noftz_ptx,
    normalize_cautious_max_scale,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_dirty_bitmap,
    validate_triton_kernel_dtypes,
)
from .rocm_launch import iter_rocm_cta_chunks
from .shells import (
    _zipsr_mt_cap_prep_kernel,
    check_epilogue_supported,
    zipsr_multitensor_shell_kernel,
    zipsr_single_shell_kernel,
)
from .shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_target_ema_v3_kernel,
)
from .triton_adamw.quant_helpers import (
    EPILOGUE_DIRTY_XOR_DELTA,
    _pack_kahan_i8_sr_triton,
)

DELTA_MODE_OVERWRITE_U16: int = 0
DELTA_MODE_XOR_U16: int = 1
DELTA_MODE_MONO_TRIT_1ULP: int = 2
_I32_MAX: int = (1 << 31) - 1
_VALID_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})
_MAX_DESC_CACHE_ENTRIES: int = 32
@dataclass
class DeltaBuffers:
    """Preallocated static buffers for CUDAGraph-safe bounded sparse delta emission."""
    idx_i32: torch.Tensor
    val_u16: torch.Tensor
    cursor_i32: torch.Tensor
    overflow_i32: torch.Tensor
    max_entries: int
    cnt_b_u8: torch.Tensor | None = None
    e_base: int = 120
    _desc_cache: OrderedDict[tuple[int, ...], torch.Tensor] = field(default_factory=OrderedDict, init=False, repr=False)
    def reset(self) -> None:
        self.cursor_i32.zero_()
        self.overflow_i32.zero_()
        if self.cnt_b_u8 is not None:
            self.cnt_b_u8.zero_()
    def read_count_and_overflow(self) -> tuple[int, bool]:
        return int(self.cursor_i32.item()), int(self.overflow_i32.item()) != 0
def _ptr_to_i64(ptr: int) -> int:
    """Fold unsigned 64-bit device pointers (e.g., Level-Zero USM >= 2^63) to two's-complement int64."""
    p = int(ptr)
    return p - (1 << 64) if p >= (1 << 63) else p
def pack_delta_descriptor(
    delta_buffers: DeltaBuffers,
    dirty_bitmap: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack the 6 `EPILOGUE=4` pointers/cap into one cached device `int64[6]` descriptor."""
    bm_ptr = _ptr_to_i64(dirty_bitmap.data_ptr()) if dirty_bitmap is not None else 0
    key = (
        _ptr_to_i64(delta_buffers.idx_i32.data_ptr()),
        _ptr_to_i64(delta_buffers.val_u16.data_ptr()),
        _ptr_to_i64(delta_buffers.cursor_i32.data_ptr()),
        _ptr_to_i64(delta_buffers.overflow_i32.data_ptr()),
        int(delta_buffers.max_entries),
        bm_ptr,
    )
    cache = delta_buffers._desc_cache
    hit = cache.get(key)
    if hit is not None and hit.device == delta_buffers.idx_i32.device:
        cache.move_to_end(key)
        return hit
    desc = torch.tensor(key, dtype=torch.int64, device=delta_buffers.idx_i32.device)
    cache[key] = desc
    cache.move_to_end(key)
    while len(cache) > _MAX_DESC_CACHE_ENTRIES:
        cache.popitem(last=False)
    return desc
def _validate_mt_delta_spans(offs_h: tuple[int, ...], caps_h: tuple[int, ...], total_cap: int) -> None:
    spans: list[tuple[int, int, int]] = []
    for i, (off, cap) in enumerate(zip(offs_h, caps_h, strict=True)):
        if off < 0 or cap < 0 or cap > _I32_MAX or (off + cap) > total_cap:
            raise ValueError(f"Slab slice [{i}] invalid: off={off}, cap={cap}, total={total_cap}.")
        spans.append((off, off + cap, i))
    spans.sort(key=lambda t: (t[0], t[1]))
    for (s0, e0, i0), (s1, _e1, i1) in zip(spans, spans[1:], strict=False):
        if e0 > s1:
            raise ValueError(f"Overlapping slab slices [{i0}]=[{s0},{e0}) and [{i1}] starting at {s1}.")


@dataclass
class MultiTensorDeltaBuffers:
    """Contiguous static slab for batched multi-tensor `EPILOGUE=4` sparse delta emission."""
    idx_slab_i32: torch.Tensor
    val_slab_u16: torch.Tensor
    slab_offsets_i64: torch.Tensor
    caps_i64: torch.Tensor
    cursors_i32: torch.Tensor
    overflows_i32: torch.Tensor
    max_entries_per_tensor: tuple[int, ...]
    counters_i32: torch.Tensor | None = None
    slab_offsets_host: tuple[int, ...] = field(init=False, repr=False)
    caps_host: tuple[int, ...] = field(init=False, repr=False)
    _validated_ptrs: tuple[int, ...] = field(init=False, repr=False)
    def __post_init__(self) -> None:
        caps_exp = tuple(int(c) for c in self.max_entries_per_tensor)
        n_t = len(caps_exp)
        if self.slab_offsets_i64.numel() != n_t or self.caps_i64.numel() != n_t:
            raise ValueError(f"MultiTensorDeltaBuffers offset/cap length mismatch (expected {n_t}).")
        offs_h = tuple(int(x) for x in self.slab_offsets_i64.tolist())
        caps_h = tuple(int(x) for x in self.caps_i64.tolist())
        if caps_h != caps_exp:
            raise ValueError(f"caps_i64 {caps_h} does not match max_entries_per_tensor {caps_exp}.")
        _validate_mt_delta_spans(offs_h, caps_h, sum(caps_exp))
        self.slab_offsets_host, self.caps_host = offs_h, caps_h
        self._validated_ptrs = tuple(
            int(t.data_ptr())
            for t in (self.idx_slab_i32, self.val_slab_u16, self.slab_offsets_i64, self.caps_i64, self.cursors_i32, self.overflows_i32)
        )
    def reset(self) -> None:
        if self.counters_i32 is not None:
            self.counters_i32.zero_()
        else:
            self.cursors_i32.zero_()
            self.overflows_i32.zero_()
    def read_counts_and_overflows(self) -> tuple[list[int], list[bool]]:
        cnts = [int(x) for x in self.cursors_i32.tolist()]
        ovfs = [int(x) != 0 for x in self.overflows_i32.tolist()]
        return cnts, ovfs
    def slice_tensor_delta(self, tensor_idx: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
        n_t = len(self.max_entries_per_tensor)
        if tensor_idx < 0 or tensor_idx >= n_t:
            raise IndexError(f"tensor_idx={tensor_idx} out of range [0, {n_t}).")
        off = self.slab_offsets_host[tensor_idx]
        cap = self.caps_host[tensor_idx]
        cnt = int(self.cursors_i32[tensor_idx].item())
        ovf = (int(self.overflows_i32[tensor_idx].item()) != 0) or (cnt > cap)
        take = min(max(cnt, 0), cap)
        return self.idx_slab_i32[off : off + take], self.val_slab_u16[off : off + take], ovf
def allocate_delta_buffers(
    max_entries: int,
    device: torch.device | str,
    *,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16,
    num_blocks: int | None = None,
    e_base: int = 120,
) -> DeltaBuffers:
    cap = int(max_entries)
    if cap < 0 or cap > _I32_MAX:
        raise ValueError(f"max_entries must be in [0, {_I32_MAX}], got {max_entries}")
    dev = torch.device(device)
    idx_dtype = torch.int64 if int(delta_mode) == DELTA_MODE_MONO_TRIT_1ULP else torch.int32
    cnt_b: torch.Tensor | None = None
    if int(delta_mode) == DELTA_MODE_MONO_TRIT_1ULP and num_blocks is not None:
        nb = int(num_blocks)
        if nb < 0:
            raise ValueError(f"num_blocks must be >= 0, got {num_blocks}")
        cnt_b = torch.zeros(nb * 8, dtype=torch.uint8, device=dev)
    return DeltaBuffers(
        torch.empty(cap, dtype=idx_dtype, device=dev),
        torch.empty(cap, dtype=torch.uint16, device=dev),
        torch.zeros((), dtype=torch.int32, device=dev),
        torch.zeros((), dtype=torch.int32, device=dev),
        cap,
        cnt_b_u8=cnt_b,
        e_base=int(e_base),
    )
def allocate_multitensor_delta_buffers(
    max_entries_per_tensor: Sequence[int], device: torch.device | str
) -> MultiTensorDeltaBuffers:
    caps = tuple(int(c) for c in max_entries_per_tensor)
    if not caps:
        raise ValueError("max_entries_per_tensor must be non-empty.")
    offs: list[int] = []
    cur = 0
    for c in caps:
        if c < 0 or c > _I32_MAX:
            raise ValueError(f"Per-tensor max_entries must be in [0, {_I32_MAX}], got {c}")
        offs.append(cur)
        cur += c
    dev = torch.device(device)
    counters = torch.zeros((2, len(caps)), dtype=torch.int32, device=dev)
    return MultiTensorDeltaBuffers(
        idx_slab_i32=torch.empty(cur, dtype=torch.int32, device=dev),
        val_slab_u16=torch.empty(cur, dtype=torch.uint16, device=dev),
        slab_offsets_i64=torch.tensor(offs, dtype=torch.int64, device=dev),
        caps_i64=torch.tensor(caps, dtype=torch.int64, device=dev),
        cursors_i32=counters[0],
        overflows_i32=counters[1],
        max_entries_per_tensor=caps,
        counters_i32=counters,
    )
def _check_spec(t: torch.Tensor, nm: str, dev: torch.device, dt: torch.dtype, ne: int | None = None) -> None:  # fmt: skip
    if t.device != dev or t.dtype != dt or not t.is_contiguous():
        raise ValueError(f"{nm} must be contiguous {dt} on {dev}, got {t.dtype} on {t.device}.")
    if ne is not None and t.numel() != ne:
        raise ValueError(f"{nm} numel mismatch: got {t.numel()}, expected {ne}.")
def _check_delta_buffers(bufs: DeltaBuffers, dev: torch.device) -> int:
    cap = int(bufs.max_entries)
    if cap < 0 or cap > _I32_MAX:
        raise ValueError(f"delta_buffers.max_entries={cap} outside [0, {_I32_MAX}].")
    for tn, tt, dt, ne in (
        ("idx_i32", bufs.idx_i32, torch.int32, cap),
        ("val_u16", bufs.val_u16, torch.uint16, cap),
        ("cursor_i32", bufs.cursor_i32, torch.int32, 1),
        ("overflow_i32", bufs.overflow_i32, torch.int32, 1),
    ):
        _check_spec(tt, tn, dev, dt, ne)
    return cap
def _check_mt_delta_buffers(bufs: MultiTensorDeltaBuffers, dev: torch.device, n_tensors: int) -> None:  # fmt: skip
    if len(bufs.max_entries_per_tensor) != n_tensors:
        raise ValueError(
            f"MultiTensorDeltaBuffers length mismatch: got {len(bufs.max_entries_per_tensor)}, expected {n_tensors}."
        )
    total_cap = sum(int(c) for c in bufs.max_entries_per_tensor)
    for tn, tt, dt, ne in (
        ("idx_slab_i32", bufs.idx_slab_i32, torch.int32, total_cap),
        ("val_slab_u16", bufs.val_slab_u16, torch.uint16, total_cap),
        ("slab_offsets_i64", bufs.slab_offsets_i64, torch.int64, n_tensors),
        ("caps_i64", bufs.caps_i64, torch.int64, n_tensors),
        ("cursors_i32", bufs.cursors_i32, torch.int32, n_tensors),
        ("overflows_i32", bufs.overflows_i32, torch.int32, n_tensors),
    ):
        _check_spec(tt, tn, dev, dt, ne)
    cur_ptrs = (
        int(bufs.idx_slab_i32.data_ptr()),
        int(bufs.val_slab_u16.data_ptr()),
        int(bufs.slab_offsets_i64.data_ptr()),
        int(bufs.caps_i64.data_ptr()),
        int(bufs.cursors_i32.data_ptr()),
        int(bufs.overflows_i32.data_ptr()),
    )
    if cur_ptrs != bufs._validated_ptrs:
        raise ValueError(
            "MultiTensorDeltaBuffers tensor pointers changed after construction; allocate a new instance."
        )
def _unwrap_check(t: torch.Tensor, name: str, allow_sharded: bool) -> torch.Tensor:
    if is_dtensor(t) and not allow_sharded:
        if any(is_shard_placement(pl) for pl in getattr(t, "placements", ())):
            raise ValueError(f"Sharded DTensor {name!r} rejected; pass allow_sharded_dtensor=True.")
    return unwrap_local(t)
def _validate_delta_common(weight_mode: int, delta_mode: int, m_codebook: str) -> None:
    check_epilogue_supported(EPILOGUE_DIRTY_XOR_DELTA)
    if int(delta_mode) not in _VALID_DELTA_MODES:
        raise ValueError(f"Unsupported delta_mode={delta_mode}; expected {sorted(_VALID_DELTA_MODES)}.")  # fmt: skip
    validate_config_matrix(
        weight_mode=int(weight_mode),
        m_codebook=str(m_codebook),
        delta_epilogue=True,
        epilogue=EPILOGUE_DIRTY_XOR_DELTA,
    )
def _validate_bf16_tensor_and_state(
    p: torch.Tensor, g: torch.Tensor, state: dict[str, Any], weight_mode: int, allow_sharded: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int, int]:  # fmt: skip
    p_plain = _unwrap_check(p, "p", allow_sharded)
    g_plain = _unwrap_check(g, "g", allow_sharded)
    if p_plain.dtype != torch.bfloat16:
        raise TypeError(f"EPILOGUE_DIRTY_XOR_DELTA (4) requires bfloat16 param, got {p_plain.dtype}.")  # fmt: skip
    n_el = p_plain.numel()
    if n_el == 0 or n_el > _I32_MAX or (n_el % ADAMW4BIT_BLOCK_SIZE) != 0 or g_plain.numel() != n_el:  # fmt: skip
        raise ValueError(f"Invalid numel={n_el} or grad numel={g_plain.numel()} (max={_I32_MAX}).")
    dev = p_plain.device
    m_q, m_sc, v_q, v_sc, k_plain = extract_and_validate_4bit_state(
        state, "packed", p_plain, weight_mode=weight_mode,
        alloc_kahan_shape=(n_el,), allow_sharded=allow_sharded,
    )  # fmt: skip
    n_blk = n_el // ADAMW4BIT_BLOCK_SIZE
    _check_spec(m_q, "m_q", dev, torch.uint8, n_el // 2)
    _check_spec(v_q, "v_q", dev, torch.uint8, n_el // 2)
    _check_spec(m_sc, "m_scale", dev, torch.float32, n_blk)
    _check_spec(v_sc, "v_scale", dev, torch.float32, n_blk)
    if k_plain is not None:
        _check_spec(k_plain, "kahan_i8", dev, torch.int8, n_el)
    return p_plain, g_plain, m_q, m_sc, v_q, v_sc, k_plain, n_el, n_blk
def _cpu_emit_into_slice(
    w_old: torch.Tensor, w_new: torch.Tensor, idx_dst: torch.Tensor, val_dst: torch.Tensor,
    cursor_cell: torch.Tensor, ovf_cell: torch.Tensor, cap: int, *, delta_mode: int,
) -> None:  # fmt: skip
    old_i16, new_i16 = w_old.view(-1).view(torch.int16), w_new.view(-1).view(torch.int16)
    dirty_idx = torch.nonzero(old_i16 != new_i16, as_tuple=False).flatten().to(torch.int32)
    n_new = int(dirty_idx.numel())
    if n_new == 0:
        return
    base = int(cursor_cell.item())
    cursor_cell.fill_(base + n_new)
    if base >= 0 and (base + n_new) <= cap:
        d_l = dirty_idx.long()
        nv = new_i16.index_select(0, d_l)
        emit = (old_i16.index_select(0, d_l) ^ nv) if delta_mode == DELTA_MODE_XOR_U16 else nv
        idx_dst[base : base + n_new].copy_(dirty_idx)
        val_dst[base : base + n_new].copy_(emit.view(torch.uint16))
    else:
        ovf_cell.fill_(1)
def _delta_single_cpu_ref(
    vt: tuple[Any, ...], state: dict[str, Any], bufs: DeltaBuffers, cap: int, kw: dict[str, Any]
) -> str:
    p_pl, g_pl, m_q, m_sc, v_q, v_sc = vt[:6]
    st_cpu = {**state, "m_q": m_q, "m_scale": m_sc, "v_q": v_q, "v_scale": v_sc}
    st_cpu["step"] = (
        kw["step_t"] if kw["step_t"] is not None
        else (0 if kw["is_first_step"] is True else ((int(kw["step_counter"]) - 1) if kw["step_counter"] is not None else st_cpu.get("step", 0)))
    )
    w_old = p_pl.detach().clone()
    step_quant_cpu_or_eager(
        p_pl, g_pl, st_cpu, lr=kw["lr"], b1=kw["b1"], b2=kw["b2"], eps=kw["eps"], wd=kw["wd"],
        base_seed=kw["seed"], capturable=kw["cap"], use_cautious=kw["cautious"],
        eff_mode=kw["mode"], state_format="packed", block_size=ADAMW4BIT_BLOCK_SIZE,
        philox_rounds=kw["rounds"], m_nf4_sr=kw["m_sr"], eco_ef_gain=kw["eco_g"],
        eco_ef_cap=kw["eco_c"], lr_scale=kw["lr_scale"], m_codebook=kw["cb"],
        cautious_max_scale=kw["c_max"], in_place_donated=kw["in_place"],
        skip_zero_dirty_store=kw["skip_zd"], dirty_bitmap=kw["dirty"],
    )
    state["step"] = st_cpu.get("step", state.get("step", 0))
    _cpu_emit_into_slice(w_old, p_pl.detach(), bufs.idx_i32, bufs.val_u16, bufs.cursor_i32, bufs.overflow_i32, cap, delta_mode=int(kw["dmode"]))
    return "cpu_ref"


def _delta_single_triton(
    vt: tuple[Any, ...], state: dict[str, Any], bufs: DeltaBuffers, kw: dict[str, Any]
) -> str:
    dev = vt[0].device
    adv = advance_step_and_validate_lr(
        state, lr=kw["lr"], beta1=kw["b1"], beta2=kw["b2"], dev=dev, lr_scale=kw["lr_scale"],
        capturable=bool(kw["cap"] or isinstance(state.get("step"), torch.Tensor)),
        step_t=kw["step_t"], step_counter=kw["step_counter"],
        is_first_step=kw["is_first_step"], strict_step_t=bool(kw["cap"]),
    )
    if not adv.ok:
        return "triton"
    k_arg = vt[6] if vt[6] is not None else torch.empty(0, dtype=torch.int8, device=dev)
    nw = 2 if (kw["nw"] is None and resolve_backend_profile(dev).family == "cdna3") else kw["nw"]
    env = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_single_shell_kernel, blocks_per_program=kw["bpp"],
        use_l1_lut=kw["lut"], m_codebook=kw["cb"], num_warps=nw, num_stages=kw["ns"],
        maxnreg=kw["maxnreg"], waves_per_eu=kw["wpe"], available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )
    desc = pack_delta_descriptor(bufs, dirty_bitmap=kw["dirty"])
    for c_off, c_ctas in iter_rocm_cta_chunks(dev, triton.cdiv(vt[8], env[1]), int(env[6]["num_warps"])):
        zipsr_single_shell_kernel[(c_ctas,)](
            vt[0], vt[1], vt[2], vt[3], vt[4], vt[5], k_arg, env[4], env[5], vt[7], adv.lr_f,
            adv.lr_t if adv.lr_t is not None else vt[0], adv.step_dev if adv.step_dev is not None else vt[3],
            adv.lr_sc_dev if adv.lr_sc_dev is not None else vt[3], adv.step_int, float(kw["b1"]), float(kw["b2"]),
            float(adv.inv_bc1), float(adv.bc1), float(adv.inv_sqrt_bc2), float(kw["eps"]), float(kw["wd"]),
            float(kw["eco_g"]), float(kw["eco_c"]), to_signed_i64(int(kw["seed"])),
            fp8_row_data_ptr=vt[0], fp8_row_scale_ptr=vt[3], amax_out_ptr=vt[3], n_cols=1,
            tgt_ptr=vt[0], tgt_kahan_ptr=k_arg, tau=0.0, tau_ptr=vt[3], monitor_row_ptr=vt[3], monitor_cnt_ptr=vt[3],
            BLOCKS_PER_PROGRAM=env[1], IS_FIRST_STEP=adv.is_first, WEIGHT_MODE=int(kw["mode"]),
            USE_CAUTIOUS=bool(kw["cautious"]), M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=env[2],
            PHILOX_ROUNDS=int(kw["rounds"]), CAPTURED_TENSORS=adv.use_cap, HAS_LR_PTR=adv.use_cap,
            HAS_LR_SCALE=(adv.lr_sc_dev is not None), LUT_CACHE_MOD=env[3], EPILOGUE=EPILOGUE_DIRTY_XOR_DELTA,
            M_CODEBOOK=env[7], delta_desc_ptr=desc, DELTA_MODE=int(kw["dmode"]),
            CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
            IN_PLACE_DONATED=bool(kw["in_place"]), SKIP_ZERO_DIRTY_STORE=bool(kw["skip_zd"]),
            HAS_DIRTY_BITMAP=(kw["dirty"] is not None), dirty_bitmap_ptr=desc,
            HAS_CTA_OFFSET=(c_off > 0), cta_offset=c_off, NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
            one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]), **env[6],
        )
    return "triton"


def launch_zipsr_delta_epilogue_step(
    p: torch.Tensor, g: torch.Tensor, state: dict[str, Any], delta_buffers: DeltaBuffers, *,
    lr: float | torch.Tensor, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    weight_decay: float = 0.0, eco_ef_gain: float = 0.0, eco_ef_cap: float = 0.15,
    base_seed: int = 0, step_t: torch.Tensor | None = None, step_counter: int | None = None,
    is_first_step: bool | None = None, weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True, m_nf4_sr: bool = False, m_codebook: str = "nf4",
    use_l1_lut: bool = True, philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16, blocks_per_program: int | None = None,
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, lr_scale: torch.Tensor | None = None,
    use_triton: bool = True, capturable: bool = False, reset_buffers: bool = True,
    allow_sharded_dtensor: bool = False, cautious_max_scale: float | None = None,
    in_place_donated: bool = True, skip_zero_dirty_store: bool = False,
    dirty_bitmap: torch.Tensor | None = None,
) -> str:  # fmt: skip
    """Execute one BF16 ZipSR step emitting sparse dirty/XOR entries without snapshotting `W_old`."""
    if not in_place_donated and skip_zero_dirty_store:
        raise ValueError("skip_zero_dirty_store=True requires in_place_donated=True.")
    _validate_delta_common(weight_mode, delta_mode, m_codebook)
    vt = _validate_bf16_tensor_and_state(p, g, state, weight_mode, allow_sharded_dtensor)
    if dirty_bitmap is not None:
        validate_dirty_bitmap(dirty_bitmap, vt[7], vt[0].device, ADAMW4BIT_BLOCK_SIZE)
    cap = _check_delta_buffers(delta_buffers, vt[0].device)
    if reset_buffers:
        delta_buffers.reset()
    can_triton = (
        use_triton and TRITON_ZIPSR_AVAILABLE and vt[0].device.type in ("cuda", "xpu")
        and vt[0].is_contiguous() and vt[1].is_contiguous()
        and validate_triton_kernel_dtypes(vt[0], vt[1], strict=False)
    )
    if capturable and not can_triton:
        raise RuntimeError("capturable=True requires Triton GPU delta epilogue path.")
    kw = {
        "lr": lr, "b1": beta1, "b2": beta2, "eps": eps, "wd": weight_decay, "eco_g": eco_ef_gain,
        "eco_c": eco_ef_cap, "seed": base_seed, "step_t": step_t, "step_counter": step_counter,
        "is_first_step": is_first_step, "mode": weight_mode, "cautious": use_cautious,
        "m_sr": m_nf4_sr, "cb": m_codebook, "lut": use_l1_lut, "rounds": philox_rounds,
        "dmode": delta_mode, "bpp": blocks_per_program, "nw": num_warps, "ns": num_stages,
        "maxnreg": maxnreg, "wpe": waves_per_eu, "lr_scale": lr_scale, "cap": capturable,
        "c_max": cautious_max_scale, "in_place": in_place_donated,
        "skip_zd": skip_zero_dirty_store, "dirty": dirty_bitmap,
    }
    return _delta_single_triton(vt, state, delta_buffers, kw) if can_triton else _delta_single_cpu_ref(vt, state, delta_buffers, cap, kw)


def _delta_mt_cpu_one(
    t_idx: int, e: dict[str, Any], vt: tuple[Any, ...], bufs: MultiTensorDeltaBuffers, kw: dict[str, Any]
) -> None:
    st_cpu: dict[str, Any] = {
        "m_q": vt[2], "m_scale": vt[3], "v_q": vt[4], "v_scale": vt[5],
        "step": 0 if kw["is_first"] else int(kw["step"]) - 1,
    }
    if vt[6] is not None:
        st_cpu["kahan_i8"] = vt[6]
    w_old = vt[0].detach().clone()
    step_quant_cpu_or_eager(
        vt[0], vt[1], st_cpu, lr=kw["lr"], b1=kw["b1"], b2=kw["b2"], eps=kw["eps"],
        wd=float(e["wd"]), base_seed=int(e["seed"]), capturable=False,
        use_cautious=kw["cautious"], eff_mode=kw["mode"], state_format="packed",
        block_size=ADAMW4BIT_BLOCK_SIZE, philox_rounds=kw["rounds"], m_nf4_sr=kw["m_sr"],
        eco_ef_gain=kw["eco_g"], eco_ef_cap=kw["eco_c"], m_codebook=kw["cb"],
        cautious_max_scale=kw["c_max"],
    )
    off, cap = bufs.slab_offsets_host[t_idx], bufs.caps_host[t_idx]
    _cpu_emit_into_slice(
        w_old, vt[0].detach(), bufs.idx_slab_i32[off : off + cap],
        bufs.val_slab_u16[off : off + cap], bufs.cursors_i32[t_idx],
        bufs.overflows_i32[t_idx], cap, delta_mode=int(kw["dmode"]),
    )


def _delta_mt_cpu_ref(
    entries: list[dict[str, Any]], validated: list[tuple[Any, ...]],
    bufs: MultiTensorDeltaBuffers, kw: dict[str, Any],
) -> str:
    if kw["reset"]:
        bufs.reset()
    for t_idx, (e, vt) in enumerate(zip(entries, validated, strict=True)):
        _delta_mt_cpu_one(t_idx, e, vt, bufs, kw)
    return "cpu_ref"


def _delta_mt_triton(
    bucket: dict[str, Any], dev: torch.device, n_t: int, bufs: MultiTensorDeltaBuffers, kw: dict[str, Any]
) -> str:
    env = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_multitensor_shell_kernel, blocks_per_program=kw["bpp"],
        use_mt_bpp=True, use_l1_lut=kw["lut"], m_codebook=kw["cb"], num_warps=kw["nw"],
        num_stages=kw["ns"], maxnreg=kw["maxnreg"], waves_per_eu=kw["wpe"],
        available=TRITON_ZIPSR_AVAILABLE, launch_kwargs_fn=triton_launch_kwargs,
        l1_tables_fn=build_zipsr_v3_l1_tables, profile_fn=resolve_backend_profile,
    )
    if "blocks_per_program" in bucket and int(env[1]) != int(bucket["blocks_per_program"]):
        raise ValueError(f"blocks_per_program mismatch: requested {env[1]}, bucket built for {bucket['blocks_per_program']}.")
    is_cap = bool(kw["cap"])
    if not is_cap and isinstance(kw["lr"], torch.Tensor):
        raise ValueError("launch_zipsr_multitensor_delta_epilogue_step requires float lr unless capturable=True.")
    cap_sc_ptr = bucket["cap_scalars"] if is_cap else env[4]
    sc = _delta_mt_prep_scalars(bucket, dev, n_t, bufs, kw, cap_sc_ptr)
    for c_off, c_ctas in iter_rocm_cta_chunks(dev, int(bucket["total_ctas"]), int(env[6]["num_warps"])):
        zipsr_multitensor_shell_kernel[(c_ctas,)](
            bucket["p_ptrs"], bucket["g_ptrs"], bucket["mq_ptrs"], bucket["ms_ptrs"], bucket["vq_ptrs"],
            bucket["vs_ptrs"], bucket["kahan_ptrs"], bucket["cta_starts"], bucket["n_blks"],
            bucket["seeds"], bucket["wds"], env[4], env[5], n_t, sc[3], int(kw["step"]),
            float(kw["b1"]), float(kw["b2"]), float(sc[0]), float(sc[1]), float(sc[2]), float(kw["eps"]),
            float(kw["eco_g"]), float(kw["eco_c"]), monitor_row_ptr=env[4], monitor_cnt_ptr=env[4],
            cap_scalars_ptr=cap_sc_ptr, BLOCKS_PER_PROGRAM=env[1], LOG2_T=max(1, n_t.bit_length()),
            P_IS_BF16=True, G_IS_BF16=bool(bucket.get("g_is_bf16", True)),
            IS_FIRST_STEP=bool(kw["is_first"]), WEIGHT_MODE=int(kw["mode"]),
            USE_CAUTIOUS=bool(kw["cautious"]), M_STOCHASTIC=bool(kw["m_sr"]), USE_L1_LUT=env[2],
            PHILOX_ROUNDS=int(kw["rounds"]), LUT_CACHE_MOD=env[3], EPILOGUE=EPILOGUE_DIRTY_XOR_DELTA,
            M_CODEBOOK=env[7], CAPTURED_SCALARS=is_cap,
            UNIFORM_CTAS_PER_TENSOR=int(bucket.get("uniform_ctas_per_tensor", 0)),
            delta_idx_slab_ptr=bufs.idx_slab_i32, delta_val_slab_ptr=bufs.val_slab_u16,
            delta_cursors_ptr=bufs.cursors_i32, delta_ovfs_ptr=bufs.overflows_i32,
            delta_slab_offs_ptr=bufs.slab_offsets_i64, delta_caps_ptr=bufs.caps_i64,
            DELTA_MODE=int(kw["dmode"]), CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(kw["c_max"]),
            HAS_CTA_OFFSET=(c_off > 0), cta_offset=c_off, NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev),
            one_m_beta1=1.0 - float(kw["b1"]), one_m_beta2=1.0 - float(kw["b2"]), **env[6],
        )
    return "triton"


def _delta_mt_prep_scalars(
    bucket: dict[str, Any], dev: torch.device, n_t: int, bufs: MultiTensorDeltaBuffers,
    kw: dict[str, Any], cap_sc_ptr: torch.Tensor,
) -> tuple[float, float, float, float]:
    if not kw["cap"]:
        if kw["reset"]:
            bufs.reset()
        bc1 = max(1.0 - float(kw["b1"]) ** int(kw["step"]), 1e-30)
        bc2 = max(1.0 - float(kw["b2"]) ** int(kw["step"]), 1e-30)
        return 1.0 / bc1, bc1, 1.0 / (bc2**0.5), float(kw["lr"])
    lr = kw["lr"]
    lr_is_t = isinstance(lr, torch.Tensor)
    lr_dev, lr_val = (lr.to(device=dev, dtype=torch.float32).reshape(()), 0.0) if lr_is_t else (cap_sc_ptr, float(lr))
    fuse_reset = bool(kw["reset"] and bufs.counters_i32 is not None)
    if kw["reset"] and not fuse_reset:
        bufs.reset()
    _zipsr_mt_cap_prep_kernel[(1,)](
        bucket["step_ptrs"], n_t, lr_dev, lr_val, float(kw["b1"]), float(kw["b2"]), cap_sc_ptr,
        LR_FROM_PTR=lr_is_t, BLOCK=128, delta_counters_ptr=bufs.counters_i32 if fuse_reset else None,
        RESET_DELTA_COUNTERS=fuse_reset, NV_NOFTZ_PTX=needs_nv_noftz_ptx(dev), **cuda_noftz_launch_kw(dev),
    )
    return 1.0, 1.0, 1.0, 0.0


def launch_zipsr_multitensor_delta_epilogue_step(
    bucket: dict[str, Any], delta_buffers: MultiTensorDeltaBuffers, *,
    lr: float | torch.Tensor, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
    eco_ef_gain: float = 0.0, eco_ef_cap: float = 0.15, step_counter: int = 1,
    is_first_step: bool = False, weight_mode: int = WEIGHT_MODE_BF16_SR_NOECO,
    use_cautious: bool = True, m_nf4_sr: bool = False, m_codebook: str = "nf4",
    use_l1_lut: bool = True, philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    delta_mode: int = DELTA_MODE_OVERWRITE_U16, blocks_per_program: int | None = None,
    num_warps: int | None = None, num_stages: int | None = None, maxnreg: int | None = None,
    waves_per_eu: int | None = None, use_triton: bool = True, capturable: bool = False,
    reset_buffers: bool = True, allow_sharded_dtensor: bool = False, cautious_max_scale: float | None = None,
) -> str:  # fmt: skip
    """Batched multi-tensor `EPILOGUE=4` step over one contiguous `MultiTensorDeltaBuffers` slab."""
    _validate_delta_common(weight_mode, delta_mode, m_codebook)
    entries: list[dict[str, Any]] = list(bucket.get("entries", ()))
    if not entries:
        raise ValueError("Multi-tensor delta bucket must contain at least one entry.")
    dev = torch.device(bucket.get("device", unwrap_local(entries[0]["p"]).device))
    _check_mt_delta_buffers(delta_buffers, dev, len(entries))
    validated = [_validate_bf16_tensor_and_state(e["p"], e["g"], e, weight_mode, allow_sharded_dtensor) for e in entries]
    can_triton = (
        use_triton and TRITON_ZIPSR_AVAILABLE and dev.type in ("cuda", "xpu")
        and all(v[0].is_contiguous() and v[1].is_contiguous() and validate_triton_kernel_dtypes(v[0], v[1], strict=False) for v in validated)
        and "p_ptrs" in bucket
    )
    if capturable and not can_triton:
        raise RuntimeError("capturable=True requires Triton GPU multi-tensor delta epilogue path.")
    kw = {
        "lr": lr, "b1": beta1, "b2": beta2, "eps": eps, "eco_g": eco_ef_gain, "eco_c": eco_ef_cap,
        "step": step_counter, "is_first": is_first_step, "mode": weight_mode, "cautious": use_cautious,
        "m_sr": m_nf4_sr, "cb": m_codebook, "lut": use_l1_lut, "rounds": philox_rounds,
        "dmode": delta_mode, "bpp": blocks_per_program, "nw": num_warps, "ns": num_stages,
        "maxnreg": maxnreg, "wpe": waves_per_eu, "cap": capturable, "reset": reset_buffers,
        "c_max": cautious_max_scale,
    }
    return _delta_mt_triton(bucket, dev, len(entries), delta_buffers, kw) if can_triton else _delta_mt_cpu_ref(entries, validated, delta_buffers, kw)
register_delta_epilogue_launcher(launch_zipsr_delta_epilogue_step)
SUPPORTED_TARGET_EMA_MODES: tuple[str, ...] = ("bf16_sr", "bf16_kahan_sr")
_TARGET_MODE_TO_INT: dict[str, int] = {"bf16_sr": 0, "bf16_kahan_sr": 1}
_WARNED_TARGET_EMA_FALLBACK: set[str] = set()
__all__ = [
    "DELTA_MODE_MONO_TRIT_1ULP",
    "DELTA_MODE_OVERWRITE_U16",
    "DELTA_MODE_XOR_U16",
    "DeltaBuffers",
    "MultiTensorDeltaBuffers",
    "SUPPORTED_TARGET_EMA_MODES",
    "_pack_kahan_i8_sr_triton",
    "allocate_delta_buffers",
    "allocate_multitensor_delta_buffers",
    "launch_zipsr_delta_epilogue_step",
    "launch_zipsr_multitensor_delta_epilogue_step",
    "pack_delta_descriptor",
    "zipsr_adamw_4bit_target_ema_v3_kernel",
]

