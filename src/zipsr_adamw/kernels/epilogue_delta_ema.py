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
"""Unified single-pass delta (`EPILOGUE=4`) and Target-EMA (`EPILOGUE=3`) epilogue launchers."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from ..core.config import validate_config_matrix
from ..core.primitives import (
    is_dtensor,
    is_shard_placement,
    is_triton_device,
    to_signed_i64,
    unwrap_local,
)
from ..core.runtime_hooks import register_delta_epilogue_launcher, register_target_ema_launcher
from ..core.step_cpu import step_quant_cpu_or_eager
from ..quant import (
    ADAMW4BIT_BLOCK_SIZE,
    DEFAULT_PHILOX_ROUNDS,
    bf16_half_ulp_f32,
    fp32_to_bf16_sr_u16,
    philox4x32,
)
from .backend import (
    TRITON_ZIPSR_AVAILABLE,
    WEIGHT_MODE_BF16_SR_NOECO,
    advance_step_and_validate_lr,
    build_zipsr_v3_l1_tables,
    extract_and_validate_4bit_state,
    normalize_cautious_max_scale,
    prepare_triton_launch_env,
    resolve_backend_profile,
    triton,
    triton_launch_kwargs,
    validate_triton_kernel_dtypes,
    warn_triton_dtype_fallback_once,
)
from .shells import (
    _zipsr_mt_cap_prep_kernel,
    check_epilogue_supported,
    zipsr_multitensor_shell_kernel,
    zipsr_single_shell_kernel,
)
from .shells import (
    zipsr_single_shell_kernel as zipsr_adamw_4bit_target_ema_v3_kernel,
)
from .step_device import (
    EPILOGUE_DIRTY_XOR_DELTA,
    EPILOGUE_TARGET_EMA,
    _pack_kahan_i8_sr_triton,
)

DELTA_MODE_OVERWRITE_U16: int = 0
DELTA_MODE_XOR_U16: int = 1
DELTA_MODE_MONO_TRIT_1ULP: int = 2
_I32_MAX: int = (1 << 31) - 1
_VALID_DELTA_MODES: frozenset[int] = frozenset({DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16})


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

    def reset(self) -> None:
        self.cursor_i32.zero_()
        self.overflow_i32.zero_()
        if self.cnt_b_u8 is not None:
            self.cnt_b_u8.zero_()

    def read_count_and_overflow(self) -> tuple[int, bool]:
        return int(self.cursor_i32.item()), int(self.overflow_i32.item()) != 0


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
        total_cap = sum(caps_exp)
        if self.slab_offsets_i64.numel() != n_t or self.caps_i64.numel() != n_t:
            raise ValueError(
                f"MultiTensorDeltaBuffers offset/cap length mismatch (expected {n_t})."
            )
        offs_h = tuple(int(x) for x in self.slab_offsets_i64.tolist())
        caps_h = tuple(int(x) for x in self.caps_i64.tolist())
        if caps_h != caps_exp:
            raise ValueError(f"caps_i64 {caps_h} does not match max_entries_per_tensor {caps_exp}.")
        spans: list[tuple[int, int, int]] = []
        for i, (off, cap) in enumerate(zip(offs_h, caps_h, strict=True)):
            if off < 0 or cap < 0 or cap > _I32_MAX or (off + cap) > total_cap:
                raise ValueError(
                    f"Slab slice [{i}] invalid: off={off}, cap={cap}, total={total_cap}."
                )
            spans.append((off, off + cap, i))
        spans.sort(key=lambda t: (t[0], t[1]))
        for (s0, e0, i0), (s1, _e1, i1) in zip(spans, spans[1:], strict=False):
            if e0 > s1:
                raise ValueError(
                    f"Overlapping slab slices [{i0}]=[{s0},{e0}) and [{i1}] starting at {s1}."
                )
        self.slab_offsets_host = offs_h
        self.caps_host = caps_h
        self._validated_ptrs = (
            int(self.idx_slab_i32.data_ptr()),
            int(self.val_slab_u16.data_ptr()),
            int(self.slab_offsets_i64.data_ptr()),
            int(self.caps_i64.data_ptr()),
            int(self.cursors_i32.data_ptr()),
            int(self.overflows_i32.data_ptr()),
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
) -> str:  # fmt: skip
    """Execute one BF16 ZipSR step emitting sparse dirty/XOR entries without snapshotting `W_old`."""
    _validate_delta_common(weight_mode, delta_mode, m_codebook)
    p_plain, g_plain, m_q, m_sc, v_q, v_sc, k_plain, n_el, n_blk = _validate_bf16_tensor_and_state(
        p, g, state, weight_mode, allow_sharded_dtensor
    )
    dev = p_plain.device
    cap = _check_delta_buffers(delta_buffers, dev)
    if reset_buffers:
        delta_buffers.reset()
    can_triton = (
        use_triton and TRITON_ZIPSR_AVAILABLE and dev.type in ("cuda", "xpu")
        and p_plain.is_contiguous() and g_plain.is_contiguous()
        and validate_triton_kernel_dtypes(p_plain, g_plain, strict=False)
    )  # fmt: skip
    if capturable and not can_triton:
        raise RuntimeError("capturable=True requires Triton GPU delta epilogue path.")
    if not can_triton:
        st_cpu = {**state, "m_q": m_q, "m_scale": m_sc, "v_q": v_q, "v_scale": v_sc}
        st_cpu["step"] = step_t if step_t is not None else (0 if is_first_step is True else ((int(step_counter) - 1) if step_counter is not None else st_cpu.get("step", 0)))  # fmt: skip
        w_old = p_plain.detach().clone()
        step_quant_cpu_or_eager(p_plain, g_plain, st_cpu, lr=lr, b1=beta1, b2=beta2, eps=eps, wd=weight_decay, base_seed=base_seed, capturable=capturable, use_cautious=use_cautious, eff_mode=weight_mode, state_format="packed", block_size=ADAMW4BIT_BLOCK_SIZE, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr, eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale, m_codebook=m_codebook, cautious_max_scale=cautious_max_scale)  # fmt: skip
        state["step"] = st_cpu.get("step", state.get("step", 0))
        _cpu_emit_into_slice(w_old, p_plain.detach(), delta_buffers.idx_i32, delta_buffers.val_u16, delta_buffers.cursor_i32, delta_buffers.overflow_i32, cap, delta_mode=int(delta_mode))  # fmt: skip
        return "cpu_ref"
    adv = advance_step_and_validate_lr(
        state, lr=lr, beta1=beta1, beta2=beta2, dev=dev, lr_scale=lr_scale,
        capturable=bool(capturable or isinstance(state.get("step"), torch.Tensor)),
        step_t=step_t, step_counter=step_counter, is_first_step=is_first_step, strict_step_t=bool(capturable),
    )  # fmt: skip
    if not adv.ok:
        return "triton"
    k_arg = k_plain if k_plain is not None else torch.empty(0, dtype=torch.int8, device=dev)
    _prof, bpp, eff_lut, cache_mod, packed_tbl, sqrt_pair_u64, lkw, m_cb_id = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_single_shell_kernel, blocks_per_program=blocks_per_program,
        use_l1_lut=use_l1_lut, m_codebook=m_codebook, num_warps=num_warps, num_stages=num_stages,
        maxnreg=maxnreg, waves_per_eu=waves_per_eu, available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    zipsr_single_shell_kernel[(triton.cdiv(n_blk, bpp),)](
        p_plain, g_plain, m_q, m_sc, v_q, v_sc, k_arg, packed_tbl, sqrt_pair_u64, n_el, adv.lr_f,
        adv.lr_t if adv.lr_t is not None else p_plain, adv.step_dev if adv.step_dev is not None else m_sc,
        adv.lr_sc_dev if adv.lr_sc_dev is not None else m_sc, adv.step_int, float(beta1), float(beta2),
        float(adv.inv_bc1), float(adv.bc1), float(adv.inv_sqrt_bc2), float(eps), float(weight_decay),
        float(eco_ef_gain), float(eco_ef_cap), to_signed_i64(int(base_seed)),
        fp8_row_data_ptr=p_plain, fp8_row_scale_ptr=m_sc, amax_out_ptr=m_sc, n_cols=1,
        tgt_ptr=p_plain, tgt_kahan_ptr=k_arg, tau=0.0, tau_ptr=m_sc, monitor_row_ptr=m_sc, monitor_cnt_ptr=m_sc,
        BLOCKS_PER_PROGRAM=bpp, IS_FIRST_STEP=adv.is_first, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr), USE_L1_LUT=eff_lut,
        PHILOX_ROUNDS=int(philox_rounds), CAPTURED_TENSORS=adv.use_cap, HAS_LR_PTR=adv.use_cap,
        HAS_LR_SCALE=(adv.lr_sc_dev is not None), LUT_CACHE_MOD=cache_mod, EPILOGUE=EPILOGUE_DIRTY_XOR_DELTA,
        M_CODEBOOK=m_cb_id, delta_idx_ptr=delta_buffers.idx_i32, delta_val_ptr=delta_buffers.val_u16,
        delta_cursor_ptr=delta_buffers.cursor_i32, delta_ovf_ptr=delta_buffers.overflow_i32,
        delta_max_entries=cap, DELTA_MODE=int(delta_mode),
        CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(cautious_max_scale), **lkw,
    )  # fmt: skip
    return "triton"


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
    n_t = len(entries)
    _check_mt_delta_buffers(delta_buffers, dev, n_t)
    validated = [
        _validate_bf16_tensor_and_state(e["p"], e["g"], e, weight_mode, allow_sharded_dtensor)
        for e in entries
    ]
    can_triton = (
        use_triton and TRITON_ZIPSR_AVAILABLE and dev.type in ("cuda", "xpu")
        and all(v[0].is_contiguous() and v[1].is_contiguous() and validate_triton_kernel_dtypes(v[0], v[1], strict=False) for v in validated)
        and "p_ptrs" in bucket
    )  # fmt: skip
    if capturable and not can_triton:
        raise RuntimeError("capturable=True requires Triton GPU multi-tensor delta epilogue path.")
    if not can_triton:
        if reset_buffers:
            delta_buffers.reset()
        for t_idx, (e, (p_pl, g_pl, m_q, m_sc, v_q, v_sc, k_pl, _ne, _nb)) in enumerate(zip(entries, validated, strict=True)):  # fmt: skip
            st_cpu: dict[str, Any] = {"m_q": m_q, "m_scale": m_sc, "v_q": v_q, "v_scale": v_sc, "step": 0 if is_first_step else int(step_counter) - 1}  # fmt: skip
            if k_pl is not None:
                st_cpu["kahan_i8"] = k_pl
            w_old = p_pl.detach().clone()
            step_quant_cpu_or_eager(p_pl, g_pl, st_cpu, lr=lr, b1=beta1, b2=beta2, eps=eps, wd=float(e["wd"]), base_seed=int(e["seed"]), capturable=False, use_cautious=use_cautious, eff_mode=weight_mode, state_format="packed", block_size=ADAMW4BIT_BLOCK_SIZE, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr, eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, m_codebook=m_codebook, cautious_max_scale=cautious_max_scale)  # fmt: skip
            off = delta_buffers.slab_offsets_host[t_idx]
            cap = delta_buffers.caps_host[t_idx]
            _cpu_emit_into_slice(w_old, p_pl.detach(), delta_buffers.idx_slab_i32[off : off + cap], delta_buffers.val_slab_u16[off : off + cap], delta_buffers.cursors_i32[t_idx], delta_buffers.overflows_i32[t_idx], cap, delta_mode=int(delta_mode))  # fmt: skip
        return "cpu_ref"
    _prof, bpp, eff_lut, cache_mod, packed_tbl, sqrt_pair_u64, lkw, m_cb_id = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_multitensor_shell_kernel, blocks_per_program=blocks_per_program,
        use_mt_bpp=True, use_l1_lut=use_l1_lut, m_codebook=m_codebook, num_warps=num_warps,
        num_stages=num_stages, maxnreg=maxnreg, waves_per_eu=waves_per_eu, available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    if "blocks_per_program" in bucket and int(bpp) != int(bucket["blocks_per_program"]):
        raise ValueError(
            f"blocks_per_program mismatch: requested {bpp}, bucket built for {bucket['blocks_per_program']}."
        )
    is_cap = bool(capturable)
    if not is_cap and isinstance(lr, torch.Tensor):
        raise ValueError("launch_zipsr_multitensor_delta_epilogue_step requires float lr unless capturable=True.")  # fmt: skip
    cap_sc_ptr = bucket["cap_scalars"] if is_cap else packed_tbl
    if is_cap:
        if isinstance(lr, torch.Tensor):
            lr_is_t, lr_dev, lr_val = True, lr.to(device=dev, dtype=torch.float32).reshape(()), 0.0  # fmt: skip
        else:
            lr_is_t, lr_dev, lr_val = False, cap_sc_ptr, float(lr)
        fuse_reset = bool(reset_buffers and delta_buffers.counters_i32 is not None)
        if reset_buffers and not fuse_reset:
            delta_buffers.reset()
        _zipsr_mt_cap_prep_kernel[(1,)](
            bucket["step_ptrs"], n_t, lr_dev, lr_val, float(beta1), float(beta2), cap_sc_ptr,
            LR_FROM_PTR=lr_is_t, BLOCK=128,
            delta_counters_ptr=delta_buffers.counters_i32 if fuse_reset else None,
            RESET_DELTA_COUNTERS=fuse_reset,
        )  # fmt: skip
        inv_bc1, bc1, inv_sbc2, eff_lr_f = 1.0, 1.0, 1.0, 0.0
    else:
        if reset_buffers:
            delta_buffers.reset()
        bc1 = max(1.0 - float(beta1) ** int(step_counter), 1e-30)
        bc2 = max(1.0 - float(beta2) ** int(step_counter), 1e-30)
        inv_bc1, inv_sbc2, eff_lr_f = 1.0 / bc1, 1.0 / (bc2**0.5), float(lr)
    total_ctas = int(bucket["total_ctas"])
    zipsr_multitensor_shell_kernel[(total_ctas,)](
        bucket["p_ptrs"], bucket["g_ptrs"], bucket["mq_ptrs"], bucket["ms_ptrs"], bucket["vq_ptrs"],
        bucket["vs_ptrs"], bucket["kahan_ptrs"], bucket["cta_starts"], bucket["n_blks"],
        bucket["seeds"], bucket["wds"], packed_tbl, sqrt_pair_u64, n_t, eff_lr_f, int(step_counter),
        float(beta1), float(beta2), float(inv_bc1), float(bc1), float(inv_sbc2), float(eps),
        float(eco_ef_gain), float(eco_ef_cap), monitor_row_ptr=packed_tbl,
        monitor_cnt_ptr=packed_tbl, cap_scalars_ptr=cap_sc_ptr,
        BLOCKS_PER_PROGRAM=bpp, LOG2_T=max(1, n_t.bit_length()), P_IS_BF16=True,
        G_IS_BF16=bool(bucket.get("g_is_bf16", True)), IS_FIRST_STEP=bool(is_first_step),
        WEIGHT_MODE=int(weight_mode), USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr),
        USE_L1_LUT=eff_lut, PHILOX_ROUNDS=int(philox_rounds), LUT_CACHE_MOD=cache_mod,
        EPILOGUE=EPILOGUE_DIRTY_XOR_DELTA, M_CODEBOOK=m_cb_id, CAPTURED_SCALARS=is_cap,
        UNIFORM_CTAS_PER_TENSOR=int(bucket.get("uniform_ctas_per_tensor", 0)),
        delta_idx_slab_ptr=delta_buffers.idx_slab_i32, delta_val_slab_ptr=delta_buffers.val_slab_u16,
        delta_cursors_ptr=delta_buffers.cursors_i32, delta_ovfs_ptr=delta_buffers.overflows_i32,
        delta_slab_offs_ptr=delta_buffers.slab_offsets_i64, delta_caps_ptr=delta_buffers.caps_i64,
        DELTA_MODE=int(delta_mode), CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(cautious_max_scale), **lkw,
    )  # fmt: skip
    return "triton"


register_delta_epilogue_launcher(launch_zipsr_delta_epilogue_step)


SUPPORTED_TARGET_EMA_MODES: tuple[str, ...] = ("bf16_sr", "bf16_kahan_sr")
_TARGET_MODE_TO_INT: dict[str, int] = {"bf16_sr": 0, "bf16_kahan_sr": 1}
_TARGET_EMA_SEED_XOR: int = 0x517CC1B727220A95
_TARGET_EMA_OFF_XOR: int = 1 << 32
_FLT_MAX_F32: float = 3.4028234663852886e38
_WARNED_TARGET_EMA_FALLBACK: set[str] = set()


def validate_target_ema_mode(target_mode: str) -> int:
    if target_mode not in _TARGET_MODE_TO_INT:
        raise ValueError(
            f"Unsupported target_mode={target_mode!r}; expected one of {SUPPORTED_TARGET_EMA_MODES}."
        )
    return _TARGET_MODE_TO_INT[target_mode]


def _step_valid_mask_cpu(
    lr: float | torch.Tensor, lr_scale: torch.Tensor | None, device: torch.device
) -> torch.Tensor:
    lr_t = (
        lr.to(device=device, dtype=torch.float32).reshape(())
        if isinstance(lr, torch.Tensor)
        else torch.tensor(float(lr), dtype=torch.float32, device=device)
    )
    ok = torch.isfinite(lr_t) & (lr_t >= 0.0) & (lr_t.abs() < _FLT_MAX_F32)
    if lr_scale is not None:
        ls = lr_scale.to(device=device, dtype=torch.float32).reshape(())
        prod = lr_t * ls
        ok = (
            ok & torch.isfinite(ls) & (ls > 0.0) & (ls < _FLT_MAX_F32)
            & torch.isfinite(prod) & (prod >= 0.0) & (prod.abs() < _FLT_MAX_F32)
        )  # fmt: skip
    return ok


def pack_kahan_i8_sr(
    res_f32: torch.Tensor, half_ulp: torch.Tensor, r16_int: torch.Tensor
) -> torch.Tensor:
    """Unbiased stochastic rounding of sub-ULP residual into signed INT8 `[-127, 127]`."""
    valid = half_ulp > 0.0
    safe_hu = torch.where(valid, half_ulp, torch.ones_like(half_ulp))
    q_raw = torch.clamp(
        torch.where(valid, (res_f32 / safe_hu) * 127.0, torch.zeros_like(res_f32)), -127.0, 127.0
    )
    u_f = (r16_int.reshape(res_f32.shape).to(device=res_f32.device, dtype=torch.int64) & 0xFFFF).to(
        dtype=torch.float32
    ) * 1.52587890625e-05
    q_fl = torch.floor(q_raw)
    return torch.clamp(torch.where(u_f < (q_raw - q_fl), q_fl + 1.0, q_fl), -127.0, 127.0).to(
        dtype=torch.int8
    )


def step_target_ema_eager(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    lr_scale: torch.Tensor | None = None,
    cautious_max_scale: float | None = None,
) -> torch.Tensor | None:
    """Exact CPU/eager reference for Student ZipSR step + Target-Encoder EMA epilogue."""
    validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    step_ok = _step_valid_mask_cpu(lr, lr_scale, dev)
    if not capturable and not bool(step_ok.item()):
        return tgt_kahan
    if capturable and not bool(step_ok.item()) and not isinstance(lr, torch.Tensor):
        if lr_scale is None:
            return tgt_kahan

    prev_step_val = st["step"]
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)

    eff_lr_scale = lr_scale
    if capturable and (isinstance(lr, torch.Tensor) or lr_scale is not None):
        if eff_lr_scale is None:
            eff_lr_scale = torch.where(
                step_ok,
                torch.ones((), dtype=torch.float32, device=dev),
                torch.zeros((), dtype=torch.float32, device=dev),
            )
    elif not bool(step_ok.item()):
        return tgt_kahan

    step_quant_cpu_or_eager(
        p_local, g_local, st, lr=lr, b1=float(beta1), b2=float(beta2), eps=float(eps),
        wd=float(weight_decay), base_seed=int(base_seed), capturable=bool(capturable),
        use_cautious=bool(use_cautious), eff_mode=int(weight_mode),
        state_format=str(state_format), block_size=int(block_size),
        philox_rounds=int(philox_rounds), m_nf4_sr=bool(m_nf4_sr),
        eco_ef_gain=float(eco_ef_gain), eco_ef_cap=float(eco_ef_cap), lr_scale=eff_lr_scale,
        cautious_max_scale=cautious_max_scale,
    )  # fmt: skip

    tau_t = (
        tau.to(device=dev, dtype=torch.float32).reshape(())
        if isinstance(tau, torch.Tensor)
        else torch.tensor(float(tau), dtype=torch.float32, device=dev)
    )
    do_tgt = step_ok & torch.isfinite(tau_t) & (tau_t >= 0.0) & (tau_t <= 1.0)
    step_after = st["step"]
    step_counter: int | torch.Tensor = (
        step_after.to(device=dev, dtype=torch.int64).reshape(())
        if isinstance(step_after, torch.Tensor)
        else int(step_after)
    )
    if not capturable and prev_step_val == step_after:
        return tgt_kahan

    n_el = int(p_local.numel())
    w_post_f32 = p_local.detach().reshape(-1).to(dtype=torch.float32)
    t_flat = tgt_local.reshape(-1)
    t_prev_f32 = t_flat.detach().to(dtype=torch.float32)

    if tgt_local.dtype == torch.bfloat16:
        pair_offs = torch.arange((n_el + 1) // 2, device=dev, dtype=torch.int64)
        if m_nf4_sr:
            r0_t, _r1_t, _r2_t, _r3_t = philox4x32(
                int(base_seed) ^ _TARGET_EMA_SEED_XOR,
                pair_offs ^ _TARGET_EMA_OFF_XOR,
                step_counter=step_counter,
                n_rounds=int(philox_rounds),
            )
            r_word = r0_t
        else:
            _r0, _r1, _r2, r3 = philox4x32(
                int(base_seed), pair_offs, step_counter=step_counter, n_rounds=int(philox_rounds)
            )
            r_word = r3
        r16 = torch.stack((r_word & 0xFFFF, (r_word >> 16) & 0xFFFF), dim=1).reshape(-1)[:n_el]
        if target_mode == "bf16_kahan_sr":
            assert tgt_kahan is not None
            tk_flat = tgt_kahan.reshape(-1)
            tk_prev = tk_flat.detach().to(dtype=torch.float32)
            t_eff = t_prev_f32 + (tk_prev * (1.0 / 127.0)) * bf16_half_ulp_f32(t_prev_f32)
            t_ideal = tau_t * t_eff + (1.0 - tau_t) * w_post_f32
            t_new_bf16 = t_ideal.to(dtype=torch.bfloat16)
            t_new_f32 = t_new_bf16.to(dtype=torch.float32)
            tk_new = pack_kahan_i8_sr(t_ideal - t_new_f32, bf16_half_ulp_f32(t_new_f32), r16)
            t_flat.copy_(torch.where(do_tgt, t_new_bf16, t_flat))
            tk_flat.copy_(torch.where(do_tgt, tk_new, tk_flat))
        else:
            t_ideal = tau_t * t_prev_f32 + (1.0 - tau_t) * w_post_f32
            t_flat.copy_(torch.where(do_tgt, fp32_to_bf16_sr_u16(t_ideal, r16), t_flat))
    else:
        t_out = (tau_t * t_prev_f32 + (1.0 - tau_t) * w_post_f32).to(dtype=tgt_local.dtype)
        t_flat.copy_(torch.where(do_tgt, t_out, t_flat))
    return tgt_kahan


def _warn_target_ema_fallback(
    dev: torch.device,
    target_mode: str,
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    optimizer: Any | None,
) -> None:
    if optimizer is not None and not validate_triton_kernel_dtypes(p_local, g_local, strict=False):
        warn_triton_dtype_fallback_once(optimizer, p_local, g_local, stacklevel=10)
        return
    tag = f"{dev.type}:{target_mode}:{p_local.dtype}"
    if tag not in _WARNED_TARGET_EMA_FALLBACK:
        _WARNED_TARGET_EMA_FALLBACK.add(tag)
        warnings.warn(
            f"Target EMA epilogue falling back to eager reference on {dev} "
            f"(dtype={p_local.dtype}, numel={p_local.numel()}).",
            UserWarning,
            stacklevel=3,
        )


def launch_zipsr_target_ema_step(
    p_local: torch.Tensor,
    g_local: torch.Tensor,
    tgt_local: torch.Tensor,
    st: dict[str, Any],
    *,
    tau: float | torch.Tensor = 0.996,
    target_mode: str = "bf16_sr",
    tgt_kahan: torch.Tensor | None = None,
    lr: float | torch.Tensor = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    base_seed: int = 0,
    capturable: bool = False,
    use_cautious: bool = False,
    weight_mode: int = 1,
    state_format: str = "packed",
    block_size: int = ADAMW4BIT_BLOCK_SIZE,
    philox_rounds: int = 7,
    m_nf4_sr: bool = False,
    use_l1_lut: bool = True,
    eco_ef_gain: float = 0.5,
    eco_ef_cap: float = 0.25,
    blocks_per_program: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    use_triton: bool = True,
    lr_scale: torch.Tensor | None = None,
    cautious_max_scale: float | None = None,
    optimizer: Any | None = None,
) -> tuple[str, torch.Tensor | None]:
    """Launch fused single-pass Target-EMA epilogue shell (or CPU/eager fallback)."""
    check_epilogue_supported(EPILOGUE_TARGET_EMA)
    t_mode_int = validate_target_ema_mode(target_mode)
    if p_local.shape != tgt_local.shape:
        raise ValueError(
            f"Student/Target shape mismatch: {tuple(p_local.shape)} vs {tuple(tgt_local.shape)}"
        )
    if p_local.data_ptr() == tgt_local.data_ptr() and p_local.numel() > 0:
        raise ValueError("Student and Target tensors must not alias the same storage.")
    dev = p_local.device
    if target_mode == "bf16_kahan_sr" and tgt_kahan is None:
        tgt_kahan = torch.zeros_like(tgt_local, dtype=torch.int8)

    lr_scale_ok = lr_scale is None or (
        isinstance(lr_scale, torch.Tensor) and lr_scale.ndim == 0 and lr_scale.device == dev
    )
    tau_is_tensor = isinstance(tau, torch.Tensor)
    tau_ok = (not isinstance(tau, torch.Tensor)) or (tau.ndim == 0 and tau.device == dev)
    can_triton = (
        bool(use_triton)
        and TRITON_ZIPSR_AVAILABLE
        and is_triton_device(dev)
        and lr_scale_ok
        and tau_ok
        and p_local.dtype == torch.bfloat16
        and tgt_local.dtype == torch.bfloat16
        and p_local.is_contiguous()
        and g_local.is_contiguous()
        and tgt_local.is_contiguous()
        and p_local.numel() >= block_size
        and (p_local.numel() % block_size == 0)
        and validate_triton_kernel_dtypes(p_local, g_local, strict=False)
    )
    if not can_triton:
        if is_triton_device(dev) and bool(use_triton):
            _warn_target_ema_fallback(dev, target_mode, p_local, g_local, optimizer)
        tk_out = step_target_ema_eager(
            p_local, g_local, tgt_local, st, tau=tau, target_mode=target_mode,
            tgt_kahan=tgt_kahan, lr=lr, beta1=beta1, beta2=beta2, eps=eps,
            weight_decay=weight_decay, base_seed=base_seed, capturable=capturable,
            use_cautious=use_cautious, weight_mode=weight_mode, state_format=state_format,
            block_size=block_size, philox_rounds=philox_rounds, m_nf4_sr=m_nf4_sr,
            eco_ef_gain=eco_ef_gain, eco_ef_cap=eco_ef_cap, lr_scale=lr_scale,
            cautious_max_scale=cautious_max_scale,
        )  # fmt: skip
        return "cpu_ref_target_ema", tk_out

    m_q, m_scale, v_q, v_scale, k_raw = extract_and_validate_4bit_state(
        st, state_format, p_local, weight_mode=weight_mode, alloc_kahan_shape=tuple(p_local.shape)
    )
    kahan_ptr = k_raw if k_raw is not None else p_local
    tk_ptr = tgt_kahan if tgt_kahan is not None else p_local
    has_lr_scale = lr_scale is not None
    has_lr_ptr = isinstance(lr, torch.Tensor)
    sa = advance_step_and_validate_lr(
        st, lr=lr, beta1=beta1, beta2=beta2, dev=dev, lr_scale=lr_scale,
        capturable=bool(capturable or tau_is_tensor),
    )  # fmt: skip
    if not sa.ok:
        return "skipped_invalid_lr", tgt_kahan
    use_captured = sa.use_cap
    if use_captured:
        tau_t = tau.to(device=dev, dtype=torch.float32).reshape(()) if isinstance(tau, torch.Tensor) else torch.tensor(float(tau), dtype=torch.float32, device=dev)  # fmt: skip
        lr_val, lr_ptr_arg = (0.0 if has_lr_ptr else float(lr)), (sa.lr_t if has_lr_ptr else p_local)  # fmt: skip
        step_t, step_next, inv_bc1, bc1, inv_sqrt_bc2, is_first_step, tau_val = sa.step_dev, 1, 1.0, 1.0, 1.0, False, 0.0  # fmt: skip
    else:
        step_t, step_next, inv_bc1, bc1, inv_sqrt_bc2, is_first_step = p_local, sa.step_int, sa.inv_bc1, sa.bc1, sa.inv_sqrt_bc2, sa.is_first  # fmt: skip
        tau_t, lr_val, lr_ptr_arg, tau_val = p_local, sa.lr_f, p_local, float(tau)
    prof, bpp, eff_l1, _cm, tbl_f32, tbl_u64, lk, _cb = prepare_triton_launch_env(
        dev, kernel_fn=zipsr_adamw_4bit_target_ema_v3_kernel,
        blocks_per_program=blocks_per_program, use_l1_lut=use_l1_lut,
        num_warps=num_warps, num_stages=num_stages, available=TRITON_ZIPSR_AVAILABLE,
        launch_kwargs_fn=triton_launch_kwargs, l1_tables_fn=build_zipsr_v3_l1_tables,
        profile_fn=resolve_backend_profile,
    )  # fmt: skip
    lr_scale_ptr = lr_scale if has_lr_scale else p_local
    zipsr_adamw_4bit_target_ema_v3_kernel[(triton.cdiv(p_local.numel() // block_size, bpp),)](
        p_local, g_local, m_q, m_scale, v_q, v_scale, kahan_ptr,
        tbl_f32, tbl_u64, p_local.numel(), lr_val, lr_ptr_arg, step_t, lr_scale_ptr,
        step_next, float(beta1), float(beta2), inv_bc1, bc1, inv_sqrt_bc2,
        float(eps), float(weight_decay), float(eco_ef_gain), float(eco_ef_cap),
        to_signed_i64(base_seed),
        fp8_row_data_ptr=p_local, fp8_row_scale_ptr=m_scale, amax_out_ptr=m_scale, n_cols=1,
        tgt_ptr=tgt_local, tgt_kahan_ptr=tk_ptr, tau=tau_val, tau_ptr=tau_t,
        monitor_row_ptr=m_scale, monitor_cnt_ptr=m_scale,
        BLOCKS_PER_PROGRAM=bpp, IS_FIRST_STEP=is_first_step, WEIGHT_MODE=int(weight_mode),
        USE_CAUTIOUS=bool(use_cautious), M_STOCHASTIC=bool(m_nf4_sr), USE_L1_LUT=eff_l1,
        PHILOX_ROUNDS=int(philox_rounds), CAPTURED_TENSORS=use_captured,
        HAS_LR_PTR=has_lr_ptr, HAS_LR_SCALE=has_lr_scale, CAPTURED_STEP=use_captured,
        LUT_CACHE_MOD=prof.lut_cache_mod, EPILOGUE=EPILOGUE_TARGET_EMA,
        TARGET_MODE=t_mode_int,
        CAUTIOUS_MAX_SCALE=normalize_cautious_max_scale(cautious_max_scale), **lk,
    )  # fmt: skip
    return "triton_target_ema", tgt_kahan


def _dispatch_target_ema_epilogue(*args: Any, **kwargs: Any) -> tuple[str, torch.Tensor | None]:
    return launch_zipsr_target_ema_step(*args, **kwargs)


register_target_ema_launcher(_dispatch_target_ema_epilogue)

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
    "launch_zipsr_target_ema_step",
    "pack_kahan_i8_sr",
    "step_target_ema_eager",
    "validate_target_ema_mode",
    "zipsr_adamw_4bit_target_ema_v3_kernel",
]
