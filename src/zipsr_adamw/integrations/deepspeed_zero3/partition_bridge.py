# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-fork ZeRO-3 partition bridge closing `WBF-Z3-01..03`, `P0-Z3-LIVE-02`, and Gap A/B/C."""
from __future__ import annotations
import math
import re
import time
import warnings
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
import torch
import torch.distributed as dist
from ...core.primitives import derive_hsdp_sr_seed, is_triton_device
from ...core.step_cpu import step_fp32_state_param, step_quant_cpu_or_eager
from ...core.step_cpu_common import _ideal_step, apply_cautious_block128, resolve_cpu_step_schedule
from ...kernels.triton_v3 import TRITON_ZIPSR_AVAILABLE, launch_zipsr_single_step
from ...quant import fp32_to_bf16_sr_u16, philox4x32
from .mt_bucket import (
    build_param_sr_tail,
    check_allow_bf16_bool,
    collect_zero3_step_split,
    count_stale_mt_grad_refs,
    derive_sr_seed_from_hash,
    execute_zero3_active_subgroup,
    format_zero3_telemetry,
    new_step_sr_hash,
    scale_grad_fp32,
    scale_grad_inv_fp32,
    validate_grad_dtype,
)
from .version_guards import (
    assert_zero_copy_alias,
    probe_unverified_deepspeed_alias,
    validate_reduce_scatter_grad_dtype,
)
BLOCK_SIZE = 128
_FP32_ISLAND_TOKEN_RE = re.compile(
    r"(?:^|[._])(?:(?:rms|layer|group|batch|qk|q|k)_?norm|norm|ln_[0-9]+|ln_f|bias|router)(?:$|[._])"
)
_NO_DECAY_TOKEN_RE = re.compile(
    r"(?:^|[._])(?:(?:rms|layer|group|batch|qk|q|k)_?norm|norm|ln_[0-9]+|ln_f|bias)(?:$|[._])"
)
_NORM_1D_TOKEN_RE = re.compile(
    r"(?:^|[._])(?:(?:rms|layer|group|batch|qk|q|k)_?norm|norm|ln_[0-9]+|ln_f)(?:$|[._])"
)


def is_1d_norm_param(name: str, orig_shape: tuple[int, ...]) -> bool:
    """Return True iff parameter is a 1D LayerNorm/RMSNorm/QK-Norm vector (`GINV-13`)."""
    return len(orig_shape) == 1 and _NORM_1D_TOKEN_RE.search(name.lower()) is not None


def classify_zero3_param(
    name: str, orig_shape: tuple[int, ...], ds_numel: int, world_size: int,
    *, min_numel: int = 4096, emb_state_mode: str = "4bit",
    exclude_modules: tuple[str, ...] = (),
    param_dtype: torch.dtype | None = None,
    enforce_fp32_norm_weights: bool = False,
) -> str:
    """Route ZeRO-3 param to `'trunk_4bit'`, `'emb_rowv'`, or `'fp32_island'`."""
    if is_1d_norm_param(name, orig_shape):
        if enforce_fp32_norm_weights and param_dtype is not None and param_dtype != torch.float32:
            raise ValueError(
                f"GINV-13: 1D LayerNorm/RMSNorm param {name!r} must remain float32 (got {param_dtype})."
            )
        return "fp32_island"
    low = name.lower()
    if exclude_modules and any((tok := t.strip().lower()) and tok in low for t in exclude_modules):
        return "fp32_island"
    if len(orig_shape) < 2 or _FP32_ISLAND_TOKEN_RE.search(low) is not None:
        return "fp32_island"
    if ("embed" in low or "lm_head" in low or "wte" in low) and emb_state_mode == "row_v_int8_m":
        if int(orig_shape[0]) % max(1, int(world_size)) == 0:
            return "emb_rowv"
        warnings.warn(f"ZeRO-3 emb_rowv {name!r} vocab not divisible by W={world_size}; falling back.", UserWarning, stacklevel=2)  # fmt: skip
    align_unit = BLOCK_SIZE * max(1, int(world_size))
    if int(ds_numel) >= int(min_numel) and int(ds_numel) % align_unit == 0:
        return "trunk_4bit"
    warnings.warn(f"ZeRO-3 param {name!r} (numel={ds_numel}) not divisible by {align_unit}; routing to fp32_island.", UserWarning, stacklevel=2)  # fmt: skip
    return "fp32_island"
def wrap_partition_view_2d(
    ds_tensor: torch.Tensor, valid_numel: int,
    *, block_size: int = BLOCK_SIZE, emb_rowv_cols: int | None = None,
) -> torch.Tensor:
    """Zero-copy 2D view of 1D `p.ds_tensor` (`WBF-Z3-01`) asserting unchanged `data_ptr()`."""
    n = int(valid_numel)
    if n <= 0 or n > int(ds_tensor.numel()):
        raise ValueError(f"Invalid valid_numel={n} for ds_tensor numel={ds_tensor.numel()}.")
    base_ptr, sliced = int(ds_tensor.data_ptr()), ds_tensor[:n]
    if emb_rowv_cols is not None:
        cols = int(emb_rowv_cols)
        if cols <= 0 or n % cols != 0:
            raise ValueError(f"emb_rowv view requires valid_numel % {cols} == 0, got {n}.")
        view = sliced.view(n // cols, cols)
    else:
        if n % int(block_size) != 0:
            raise ValueError(f"4-bit 2D view requires valid_numel % {block_size} == 0, got {n}.")
        view = sliced.view(-1, int(block_size))
    if int(view.data_ptr()) != base_ptr:
        raise RuntimeError("WBF-Z3-01: zero-copy 2D view unexpectedly changed data_ptr().")
    return view
def _alloc_4bit_state(numel: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    return {
        "step": 0, "kahan_i8": None, "weight_dtype": dtype,
        "m_q": torch.zeros((numel // 2,), dtype=torch.uint8, device=device),
        "m_scale": torch.zeros((numel // BLOCK_SIZE,), dtype=torch.float32, device=device),
        "v_q": torch.zeros((numel // 2,), dtype=torch.uint8, device=device),
        "v_scale": torch.zeros((numel // BLOCK_SIZE,), dtype=torch.float32, device=device),
    }
def _alloc_fp32_state(numel: int, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    return {
        "step": 0, "weight_dtype": dtype, "fp32_island": True,
        "exp_avg": torch.zeros((numel,), dtype=torch.float32, device=device),
        "exp_avg_sq": torch.zeros((numel,), dtype=torch.float32, device=device),
    }
def _reduce_cautious_scalar(local_active: int, device: torch.device, process_group: Any) -> int:
    """Reduce cautious active count on `device` (`P1-Z3-LIVE-04(3)`, NCCL-safe)."""
    if not (dist.is_available() and dist.is_initialized()):
        return int(local_active)
    pg = dist.group.WORLD if process_group is None else process_group
    if pg is not None and (pg is dist.group.WORLD or hasattr(pg, "size")) and dist.get_world_size(pg) <= 1:
        return int(local_active)
    buf = torch.tensor([int(local_active)], dtype=torch.int64, device=device)
    dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=pg)
    return int(buf.item())
def _step_triton_direct(
    p_view: torch.Tensor, g_view: torch.Tensor, st: dict[str, Any], *,
    lr: float, b1: float, b2: float, eps: float, wd: float, seed: int,
    step_int: int, global_elem_offset: int, use_cautious: bool,
) -> None:
    bc1, bc2 = 1.0 - (b1 ** step_int), 1.0 - (b2 ** step_int)
    launch_zipsr_single_step(
        p_view, g_view, st["m_q"], st["m_scale"], st["v_q"], st["v_scale"], st["kahan_i8"],
        lr=float(lr), beta1=float(b1), beta2=float(b2), inv_bc1=1.0 / bc1, bc1=bc1,
        inv_sqrt_bc2=1.0 / (bc2 ** 0.5), eps=float(eps), weight_decay=float(wd),
        eco_ef_gain=0.0, eco_ef_cap=0.0, base_seed=seed, step_counter=step_int,
        is_first_step=(step_int == 1), use_cautious=use_cautious, global_elem_offset=global_elem_offset,
    )
    st["step"] = step_int

def step_zero3_partition(
    p_ds: torch.Tensor, g_fp32: torch.Tensor, st: dict[str, Any], *,
    param_name: str, rank: int, partition_numel: int, valid_numel: int,
    global_seed: int, step_int: int, lr: float, b1: float = 0.9, b2: float = 0.999,
    eps: float = 1e-8, wd: float = 0.0, use_cautious: bool = False,
    use_triton: bool = False, process_group: Any = None, precomputed_active: int | None = None,
) -> tuple[int, int]:
    """Step one 4-bit ZeRO-3 shard via explicit `global_elem_offset` (`WBF-Z3-02`)."""
    p_view = wrap_partition_view_2d(p_ds, valid_numel, block_size=BLOCK_SIZE)
    g_view = wrap_partition_view_2d(g_fp32, valid_numel, block_size=BLOCK_SIZE)
    g_off = int(rank) * int(partition_numel)
    # Reduce cautious scalar on p_ds.device BEFORE stepping (`P1-Z3-LIVE-04(3)`).
    active = int(precomputed_active) if precomputed_active is not None else (_reduce_cautious_scalar(int((g_view != 0).sum().item()), p_view.device, process_group) if use_cautious else 0)  # fmt: skip
    seed_u64 = derive_hsdp_sr_seed(int(global_seed), int(step_int), param_name, (int(rank),), use_global_block_offset=True)
    if use_triton and is_triton_device(p_view.device) and TRITON_ZIPSR_AVAILABLE:
        _step_triton_direct(
            p_view, g_view, st, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd, seed=seed_u64,
            step_int=step_int, global_elem_offset=g_off, use_cautious=use_cautious,
        )
    else:
        step_quant_cpu_or_eager(
            p_view, g_view, st, lr=float(lr), b1=float(b1), b2=float(b2), eps=float(eps),
            wd=float(wd), base_seed=seed_u64, capturable=False, use_cautious=use_cautious,
            eff_mode=1, state_format="packed", block_size=BLOCK_SIZE, philox_rounds=7,
            m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.0, global_elem_offset=g_off,
        )
    return g_off, active
def _step_bf16_island_sr(
    p_sl: torch.Tensor, g_sl: torch.Tensor, st: dict[str, Any], *,
    lr: float, b1: float, b2: float, eps: float, wd: float, use_cautious: bool,
    global_seed: int, param_name: str, rank: int, g_off: int,
) -> None:
    """BF16-SR update honoring even/odd `global_elem_offset` & topology-invariant seed (`Z3-5`)."""
    sched = resolve_cpu_step_schedule(lr, None, st, b1=b1, b2=b2, dev=p_sl.device, capturable=False)
    if sched is None:
        return
    m, v, g_f = st["exp_avg"], st["exp_avg_sq"], g_sl.to(dtype=torch.float32)
    m.mul_(b1).add_(g_f, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(g_f, g_f, value=1.0 - b2)
    upd = (m * sched[5]) / (torch.sqrt(torch.clamp(v, min=0.0)) * sched[6] + eps)
    if use_cautious and upd.numel() > 0:
        upd = apply_cautious_block128(upd.reshape(-1), m.reshape(-1), g_f.reshape(-1), block_size=BLOCK_SIZE).view_as(upd)  # fmt: skip
    w_ideal = _ideal_step(p_sl.reshape(-1).to(dtype=torch.float32), upd.reshape(-1), sched[1], 1.0 - sched[1] * wd)
    seed_u64 = derive_hsdp_sr_seed(int(global_seed), int(sched[8]), param_name, (int(rank),), use_global_block_offset=True)
    po = torch.arange(g_off // 2, (g_off + p_sl.numel() + 1) // 2, device=p_sl.device, dtype=torch.int64)
    r0 = philox4x32(seed_u64, po, step_counter=sched[8], n_rounds=7)[0]
    r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)[(g_off & 1) : (g_off & 1) + p_sl.numel()]
    p_sl.copy_(fp32_to_bf16_sr_u16(w_ideal, r16).view_as(p_sl))

def step_fp32_island_partition(
    p_ds: torch.Tensor, g_fp32: torch.Tensor, st: dict[str, Any], *,
    valid_numel: int, lr: float, b1: float = 0.9, b2: float = 0.999,
    eps: float = 1e-8, wd: float = 0.0, use_cautious: bool = False,
    global_seed: int = 0, process_group: Any = None,
    param_name: str = "", rank: int = 0, partition_numel: int = 0,
    global_elem_offset: int | None = None, precomputed_active: int | None = None,
) -> int:
    """Step one FP32-state ZeRO-3 shard (1D/norm/bias/non-aligned `P0-Z3-LIVE-02`, `Z3-5`)."""
    p_sl, g_sl = p_ds[: int(valid_numel)], g_fp32[: int(valid_numel)]
    active = int(precomputed_active) if precomputed_active is not None else (_reduce_cautious_scalar(int((g_sl != 0).sum().item()), p_sl.device, process_group) if use_cautious else 0)  # fmt: skip
    if p_sl.dtype == torch.bfloat16:
        g_off = int(global_elem_offset) if global_elem_offset is not None else int(rank) * int(partition_numel)
        _step_bf16_island_sr(
            p_sl, g_sl, st, lr=float(lr), b1=float(b1), b2=float(b2), eps=float(eps), wd=float(wd),
            use_cautious=use_cautious, global_seed=int(global_seed), param_name=param_name,
            rank=int(rank), g_off=g_off,
        )
        return active
    step_fp32_state_param(
        p_sl, g_sl, st, lr=float(lr), b1=float(b1), b2=float(b2), eps=float(eps), wd=float(wd),
        capturable=False, use_cautious=use_cautious, eff_mode=0, block_size=BLOCK_SIZE,
        philox_rounds=7, eco_ef_gain=0.0, eco_ef_cap=0.0, base_seed=int(global_seed),
    )
    return active
def capture_fp32_grad_view(
    z3_optimizer: Any, sub_group_idx: int,
    *, slice_offset: int = 0, slice_numel: int | None = None, preserve_fp32: bool = True,
) -> torch.Tensor:
    """Capture raw FP32 (or opt-in BF16) grad view before `stage3.py:2935` (`WBF-Z3-03`)."""
    flat_bufs = getattr(z3_optimizer, "grad_partitions_flat_buffers", None)
    grad_t: torch.Tensor | None = flat_bufs.get(torch.float32) if isinstance(flat_bufs, dict) else None
    if grad_t is None and not preserve_fp32 and isinstance(flat_bufs, dict):
        grad_t = flat_bufs.get(torch.bfloat16)
    if grad_t is None:
        avg_map = getattr(z3_optimizer, "averaged_gradients", None)
        entry = avg_map.get(sub_group_idx) if isinstance(avg_map, Mapping) else None
        grad_t = (entry[0] if entry else None) if isinstance(entry, (list, tuple)) else entry
    if grad_t is None:
        raise RuntimeError(f"WBF-Z3-03: no gradient buffer found for subgroup {sub_group_idx}.")
    validate_grad_dtype(grad_t, allow_bf16_grads=(not preserve_fp32), ctx=f"subgroup {sub_group_idx}")
    return grad_t[int(slice_offset) : (None if slice_numel is None else int(slice_offset) + int(slice_numel))]
def _resolve_combined_scale(z3_opt: Any) -> float:
    raw = getattr(z3_opt, "combined_scale", None)
    if raw is not None:
        scale = float(raw)
    else:
        clip = float(getattr(z3_opt, "clip_grad", 0.0) or 0.0)
        gn = getattr(z3_opt, "_global_grad_norm", None)
        scale = max(1.0, float(gn) / clip) if (clip > 0.0 and gn is not None) else 1.0
    if not math.isfinite(scale) or scale <= 0.0:
        raise RuntimeError(f"P0-Z3-LIVE-02: invalid combined_scale={scale!r}.")
    return scale
def _resolve_rank_world(pg: Any, z3_opt: Any) -> tuple[int, int]:
    if pg is not None and dist.is_available() and dist.is_initialized():
        return int(dist.get_rank(pg)), int(dist.get_world_size(pg))
    return int(getattr(z3_opt, "dp_rank", 0) or 0), max(1, int(getattr(z3_opt, "dp_world_size", 1) or 1))
def _lookup_param_name(p: Any, sg: int, j: int, id_map: Mapping[int, str], ds_names: Any) -> str:
    if id(p) in id_map:
        return id_map[id(p)]
    if isinstance(ds_names, Mapping):
        if p in ds_names:
            return str(ds_names[p])
        if id(p) in ds_names:
            return str(ds_names[id(p)])
    return f"sg{sg}.p{j}"
def _alias_fp32_subgroups(z3_optimizer: Any) -> int:
    fp16_list = getattr(z3_optimizer, "fp16_partitioned_groups_flat", [])
    fp32_list = getattr(z3_optimizer, "fp32_partitioned_groups_flat", [])
    aliased = getattr(z3_optimizer, "aliased_fp32_sub_groups", None)
    for idx, p16 in enumerate(fp16_list):
        if p16 is not None and p16.dtype == torch.float32 and idx < len(fp32_list):
            fp32_list[idx] = p16
            if isinstance(aliased, set):
                aliased.add(idx)
            elif isinstance(aliased, list) and idx not in aliased:
                aliased.append(idx)
    return assert_zero_copy_alias(z3_optimizer)
class ZipSRDeepSpeedZero3Bridge:
    """Zero-fork bridge handling Gap A aliasing, Stage3 subgroup hooks, and shard stepping."""

    def __init__(
        self, *, global_seed: int = 0, min_numel: int = 4096, allow_bf16_grads: bool = False,
        exclude_modules: tuple[str, ...] = (), gradient_accumulation_steps: int = 1,
        ack_bf16_grad_swamping: bool = False, enforce_fp32_norm_weights: bool = False,
    ) -> None:
        self.allow_bf16_grads = check_allow_bf16_bool(allow_bf16_grads, ctx="ZipSRDeepSpeedZero3Bridge")
        self.global_seed, self.min_numel = int(global_seed), int(min_numel)
        self.gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))
        self.ack_bf16_grad_swamping = bool(ack_bf16_grad_swamping)
        self.enforce_fp32_norm_weights = bool(enforce_fp32_norm_weights)
        self.exclude_modules: tuple[str, ...] = tuple(str(t) for t in exclude_modules if str(t).strip())
        self.states: dict[str, dict[str, Any]] = {}
        self.captured_fp32_grads: dict[int, torch.Tensor] = {}
        self._captured_param_grads: dict[int, list[torch.Tensor | None]] = {}
        self._transient_fp32_grads: dict[int, list[torch.Tensor | None]] = {}
        self._transient_microsteps: dict[int, int] = {}
        self._param_meta: dict[int, list[tuple[str, tuple[int, ...], int]]] = {}
        self._param_sr_tails: dict[str, bytes] = {}
        self._mt_cache: OrderedDict[Any, Any] = OrderedDict()
        self._z3_optimizer: Any = None
        self._active_sg: int | None = None
        self._active_combined_scale: float = 1.0
        self.attached, self.step_count, self.bf16_grad_steps, self.mt_buckets_launched = False, 0, 0, 0
        self.cautious_all_reduces_last_step, self.mt_cache_hits, self.mt_cache_misses = 0, 0, 0
        self.last_opt_ms, self.last_combined_scale, self.last_use_cautious = 0.0, 1.0, False
        self.last_ds_prepare_sub_group_ms, self.last_ds_post_step_ms, self.last_stale_g_refs = 0.0, 0.0, 0
        self.last_reduce_scatter_grad_dtype = "unknown"
        self.grad_dtype_observed: set[str] = set()

    def _resolve_gas(self) -> int:
        z3_ga = int(getattr(self._z3_optimizer, "gradient_accumulation_steps", 1) or 1)
        return max(self.gradient_accumulation_steps, z3_ga)

    def _observe_and_guard_rs_dtype(self, tensors: Sequence[torch.Tensor | None]) -> str:
        present = [t for t in tensors if t is not None]
        obs = "bf16" if any(t.dtype == torch.bfloat16 for t in present) else ("fp32" if present else "none")
        self.last_reduce_scatter_grad_dtype = obs
        validate_reduce_scatter_grad_dtype(
            obs, gradient_accumulation_steps=self._resolve_gas(),
            ack_bf16_grad_swamping=self.ack_bf16_grad_swamping,
        )
        return obs

    def accumulate_microstep_grad(
        self, sub_group_idx: int, grads: Sequence[torch.Tensor | None], *, scale: float = 1.0,
    ) -> int:
        """Accumulate micro-step grads in transient FP32 buffers (`0 B/p` persistent)."""
        sg = int(sub_group_idx)
        sc = float(scale)
        acc = self._transient_fp32_grads.get(sg)
        if acc is None:
            acc = [None] * len(grads)
            self._transient_fp32_grads[sg] = acc
        for idx, g in enumerate(grads):
            if g is None:
                continue
            g_f32 = g.detach().to(dtype=torch.float32)
            term = g_f32 if sc == 1.0 else (g_f32 * sc)
            cur = acc[idx]
            acc[idx] = term.clone() if cur is None else cur.add_(term)
        cnt = self._transient_microsteps.get(sg, 0) + 1
        self._transient_microsteps[sg] = cnt
        return cnt

    def transient_grad_bytes(self) -> int:
        """Return total live bytes held in transient micro-step FP32 accumulators."""
        return sum(
            int(t.numel() * t.element_size())
            for items in self._transient_fp32_grads.values()
            for t in items if t is not None
        )

    def clear_transient_grads(self, sub_group_idx: int | None = None) -> None:
        """Release transient micro-step FP32 accumulator buffers immediately."""
        if sub_group_idx is None:
            self._transient_fp32_grads.clear()
            self._transient_microsteps.clear()
        else:
            sg = int(sub_group_idx)
            self._transient_fp32_grads.pop(sg, None)
            self._transient_microsteps.pop(sg, None)

    def _capture_subgroup_param_grads(self, z3_opt: Any, sg: int) -> list[torch.Tensor | None]:
        avg_map = getattr(z3_opt, "averaged_gradients", None)
        entry = avg_map.get(sg) if isinstance(avg_map, Mapping) else None
        if entry is None:
            raise RuntimeError(f"WBF-Z3-03: missing averaged_gradients for subgroup {sg}.")
        items: list[torch.Tensor | None] = list(entry) if isinstance(entry, (list, tuple)) else [entry]
        for j, t in enumerate(items):
            if t is not None:
                validate_grad_dtype(t, allow_bf16_grads=self.allow_bf16_grads, ctx=f"subgroup {sg} param {j}")
                self.grad_dtype_observed.add(str(t.dtype))
        self._observe_and_guard_rs_dtype(items)
        saved: list[torch.Tensor | None] = [t.detach() if t is not None else None for t in items]
        self._captured_param_grads[sg] = saved
        return saved
    def _install_stage3_hooks(self, z3_opt: Any) -> None:
        if self._z3_optimizer is z3_opt:
            return
        orig_prep = getattr(z3_opt, "_prepare_sub_group", None)
        if callable(orig_prep):
            def _wrapped_prepare(sub_group_id: int, *args: Any, **kwargs: Any) -> Any:
                self._capture_subgroup_param_grads(z3_opt, int(sub_group_id))
                t0 = time.perf_counter()
                try:
                    return orig_prep(sub_group_id, *args, **kwargs)
                finally:
                    self.last_ds_prepare_sub_group_ms = (time.perf_counter() - t0) * 1000.0
            z3_opt._prepare_sub_group = _wrapped_prepare
        orig_step = getattr(z3_opt, "_optimizer_step", None)
        if callable(orig_step):
            def _wrapped_opt_step(sub_group_id: int, *args: Any, **kwargs: Any) -> Any:
                sg = int(sub_group_id)
                self._active_sg, self._active_combined_scale = sg, _resolve_combined_scale(z3_opt)
                try:
                    return orig_step(sub_group_id, *args, **kwargs)
                finally:
                    self._captured_param_grads.pop(sg, None)
                    self.captured_fp32_grads.pop(sg, None)
                    self._active_sg, self._active_combined_scale = None, 1.0
            z3_opt._optimizer_step = _wrapped_opt_step

    def _build_attach_meta(self, z3_optimizer: Any, named_params: Iterable[tuple[str, Any]] | None) -> None:
        id_map = {id(p): str(n) for n, p in named_params} if named_params is not None else {}
        ds_names = getattr(z3_optimizer, "param_names", None)
        self._param_meta = {sg: [(_lookup_param_name(p, sg, j, id_map, ds_names), tuple(int(d) for d in getattr(p, "ds_shape", p.shape)), int(getattr(p, "ds_numel", p.numel()))) for j, p in enumerate(grp)] for sg, grp in enumerate(getattr(z3_optimizer, "fp16_groups", []) or [])}  # fmt: skip
        self._param_sr_tails = {m[0]: build_param_sr_tail(m[0]) for ms in self._param_meta.values() for m in ms}

    def attach(self, z3_optimizer: Any, named_params: Iterable[tuple[str, Any]] | None = None) -> int:
        """Close Gap A, map `fp16_groups[sg][j]`, pre-cache SR tails, and wrap Stage3 hooks."""
        self._build_attach_meta(z3_optimizer, named_params)
        self._install_stage3_hooks(z3_optimizer)
        self._z3_optimizer, self.attached = z3_optimizer, True
        checked = _alias_fp32_subgroups(z3_optimizer)
        probe_unverified_deepspeed_alias(z3_optimizer)
        return checked
    def _derive_sr_seed_fast(self, param_name: str, step_int: int, step_hash: Any = None) -> int:
        tail = self._param_sr_tails.get(param_name) or self._param_sr_tails.setdefault(param_name, build_param_sr_tail(param_name))
        return derive_sr_seed_from_hash(step_hash if step_hash is not None else new_step_sr_hash(self.global_seed, step_int), tail)
    def capture_pre_prepare_grads(self, z3_optimizer: Any, sub_group_idx: int) -> torch.Tensor:
        """Hook target invoked BEFORE `stage3.py:2935` `_prepare_fp32_grad_for_sub_group`."""
        view = capture_fp32_grad_view(z3_optimizer, sub_group_idx, preserve_fp32=(not self.allow_bf16_grads))
        self.grad_dtype_observed.add(str(view.dtype))
        self._observe_and_guard_rs_dtype([view])
        self.captured_fp32_grads[int(sub_group_idx)] = view
        return view
    def get_or_init_4bit_state(self, param_name: str, valid_numel: int, p_ds: torch.Tensor) -> dict[str, Any]:
        st = self.states.get(param_name)
        if st is None:
            st = _alloc_4bit_state(int(valid_numel), p_ds.device, p_ds.dtype)
            self.states[param_name] = st
        return st
    def get_or_init_fp32_state(self, param_name: str, valid_numel: int, p_ds: torch.Tensor) -> dict[str, Any]:
        st = self.states.get(param_name)
        if st is None:
            st = _alloc_fp32_state(int(valid_numel), p_ds.device, p_ds.dtype)
            self.states[param_name] = st
        return st
    def _step_one_param(self, p: Any, meta: tuple[str, tuple[int, ...], int], g_raw: torch.Tensor, opts: Mapping[str, Any], *, precomputed_active: int | None = None) -> None:
        name, orig_shape, ds_numel = meta
        pg = self._z3_optimizer._get_param_partition_group(p) if hasattr(self._z3_optimizer, "_get_param_partition_group") else getattr(self._z3_optimizer, "dp_process_group", None)  # fmt: skip
        rank, world = _resolve_rank_world(pg, self._z3_optimizer)
        p_ds = getattr(p, "ds_tensor", p)
        valid_n = max(0, min(int(p_ds.numel()), ds_numel - rank * int(p_ds.numel())))
        if valid_n <= 0:
            return
        validate_grad_dtype(g_raw, allow_bf16_grads=self.allow_bf16_grads, ctx=name)
        g_sc = (scale_grad_inv_fp32 if (opts["use_triton"] and TRITON_ZIPSR_AVAILABLE and is_triton_device(p_ds.device)) else scale_grad_fp32)(g_raw, valid_n, self._active_combined_scale)  # fmt: skip
        if classify_zero3_param(
            name, orig_shape, ds_numel, world, min_numel=self.min_numel,
            exclude_modules=self.exclude_modules, param_dtype=p_ds.dtype,
            enforce_fp32_norm_weights=self.enforce_fp32_norm_weights,
        ) == "fp32_island":
            st = self.get_or_init_fp32_state(name, valid_n, p_ds)
            step_fp32_island_partition(
                p_ds, g_sc, st, valid_numel=valid_n, lr=opts["lr"], b1=opts["b1"], b2=opts["b2"],
                eps=opts["eps"], wd=(0.0 if (len(orig_shape) < 2 or _NO_DECAY_TOKEN_RE.search(name.lower()) is not None) else float(opts["wd"])),
                use_cautious=opts["use_cautious"], global_seed=self.global_seed, process_group=pg,
                param_name=name, rank=rank, partition_numel=int(p_ds.numel()), global_elem_offset=rank * int(p_ds.numel()),
                precomputed_active=precomputed_active,
            )
        else:
            st = self.get_or_init_4bit_state(name, valid_n, p_ds)
            step_zero3_partition(
                p_ds, g_sc, st, param_name=name, rank=rank, partition_numel=int(p_ds.numel()),
                valid_numel=valid_n, global_seed=self.global_seed, step_int=int(st["step"]) + 1,
                lr=opts["lr"], b1=opts["b1"], b2=opts["b2"], eps=opts["eps"], wd=opts["wd"],
                use_cautious=opts["use_cautious"], use_triton=opts["use_triton"], process_group=pg,
                precomputed_active=precomputed_active,
            )
        self.step_count = max(self.step_count, int(st["step"]))

    def _classify_param(self, name: str, orig_shape: tuple[int, ...], ds_numel: int, world_size: int, **kw: Any) -> str:
        kw.setdefault("exclude_modules", self.exclude_modules)
        kw.setdefault("enforce_fp32_norm_weights", self.enforce_fp32_norm_weights)
        return classify_zero3_param(name, orig_shape, ds_numel, world_size, **kw)

    def _collect_mt_or_step_pairs(
        self, pairs: list[tuple[Any, Any, torch.Tensor]], opts: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], list[tuple[Any, Any, torch.Tensor]]]:
        return collect_zero3_step_split(self, pairs, opts, classify_fn=self._classify_param, rank_world_fn=_resolve_rank_world, wrap_view_fn=wrap_partition_view_2d)  # fmt: skip

    def last_step_telemetry(self) -> dict[str, Any]:
        """Return zero-sync read-only telemetry snapshot for `EXP-1` attribution."""
        return format_zero3_telemetry(self)

    def record_ds_post_step_ms(self, ms: float) -> None:
        self.last_ds_post_step_ms = float(ms)

    def _consume_subgroup_grads(self, sg: int) -> list[torch.Tensor | None]:
        t_grads = self._transient_fp32_grads.get(sg)
        if t_grads is None:
            return self._captured_param_grads.get(sg) or self._capture_subgroup_param_grads(self._z3_optimizer, sg)
        n_ms = max(1, int(self._transient_microsteps.get(sg, 1)))
        if n_ms == 1:
            return list(t_grads)
        inv_n = 1.0 / float(n_ms)
        return [g * inv_n if g is not None else None for g in t_grads]

    def step_active_subgroup(self, *, lr: float, b1: float, b2: float, eps: float, wd: float, use_cautious: bool, use_triton: bool) -> int:
        """Step every sharded param inside active Stage3 subgroup (`EXP-1`, `V31-Z3`)."""
        if not self.attached or self._z3_optimizer is None or self._active_sg is None:
            raise RuntimeError("ZipSRDeepSpeedOptimizer.step() requires an attached Stage3 active subgroup.")
        t0, sg = time.perf_counter(), self._active_sg
        grads = self._consume_subgroup_grads(sg)
        self._observe_and_guard_rs_dtype(grads)
        opts: dict[str, Any] = {"lr": float(lr), "b1": float(b1), "b2": float(b2), "eps": float(eps), "wd": float(wd), "use_cautious": bool(use_cautious), "use_triton": bool(use_triton)}  # fmt: skip
        pairs = [(p, m, g) for p, m, g in zip(self._z3_optimizer.fp16_groups[sg], self._param_meta[sg], grads, strict=True) if g is not None]
        try:
            return execute_zero3_active_subgroup(
                self, pairs, opts, classify_fn=self._classify_param, rank_world_fn=_resolve_rank_world,
                wrap_view_fn=wrap_partition_view_2d, step_one_fn=self._step_one_param,
            )
        finally:
            self._captured_param_grads.pop(sg, None)
            self.captured_fp32_grads.pop(sg, None)
            self._transient_fp32_grads.pop(sg, None)
            self._transient_microsteps.pop(sg, None)
            self.last_combined_scale, self.last_use_cautious = float(self._active_combined_scale), bool(opts["use_cautious"])
            self.last_stale_g_refs, self.last_opt_ms = count_stale_mt_grad_refs(self._mt_cache), (time.perf_counter() - t0) * 1000.0
__all__ = [
    "BLOCK_SIZE", "ZipSRDeepSpeedZero3Bridge", "capture_fp32_grad_view",
    "classify_zero3_param", "is_1d_norm_param", "step_fp32_island_partition",
    "step_zero3_partition", "wrap_partition_view_2d",
]
