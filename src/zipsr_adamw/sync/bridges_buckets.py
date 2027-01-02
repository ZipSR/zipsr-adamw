# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""vLLM V1 / SGLang sparse delta bridges, flattened buckets, Philox-7 SR cast, MoE & FSDP helpers."""
from __future__ import annotations

import inspect
import re
import threading
import contextlib
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.primitives import is_xpu_available, to_signed_i64
from ..core.primitives import unwrap_local as _unwrap_local
from ..kernels.backend import (
    TRITON_ZIPSR_AVAILABLE,
    _triton_jit,
    tl,
    triton,
    triton_launch_kwargs,
)
from ..kernels.triton_v3 import _fp32_to_bf16_sr_u16_triton, _philox4x32_scalar_hi
from ..quant import DEFAULT_PHILOX_ROUNDS, fp32_to_bf16_sr_u16, philox4x32

_SR_CAST_BLOCK: int = 1024
_MOE_GATE_UP_RE = re.compile(r"^(?:(?P<prefix>.+?)\.)?(?:gate_up_proj|w13(?:_weight|\.weight)?)$")
_MOE_DOWN_RE = re.compile(r"^(?:(?P<prefix>.+?)\.)?(?:down_proj|w2(?:_weight|\.weight)?)$")


def _moe_experts_base(prefix: str | None) -> str:
    if not prefix or prefix == "experts":
        return "experts"
    if prefix.endswith(".experts"):
        return prefix
    return f"{prefix}.experts"


@_triton_jit
def _sr_cast_fp32_to_bf16_triton_kernel(
    in_ptr, out_ptr, numel_i64, base_seed_i64, step_counter_i64,
    N_ROUNDS: tl.constexpr, BLOCK: tl.constexpr = 1024,
):
    pid = tl.program_id(0).to(tl.int64)
    tile_base = pid * BLOCK
    offs_i64 = tile_base + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs_i64 < numel_i64.to(tl.int64)
    seed_u64 = tl.full((), base_seed_i64, dtype=tl.int64).to(tl.uint64)
    step_u64 = tl.full((), step_counter_i64, dtype=tl.int64).to(tl.uint64)
    c2_s = (step_u64 & 0xFFFFFFFF).to(tl.uint32)
    c3_s = ((step_u64 >> 32) & 0xFFFFFFFF).to(tl.uint32)
    x_f32 = tl.load(in_ptr + offs_i64, mask=mask, other=0.0).to(tl.float32)
    c0_vec = (offs_i64 & 0xFFFFFFFF).to(tl.uint32)
    c1_s = ((tile_base >> 32) & 0xFFFFFFFF).to(tl.uint32)
    ctr0, _c1, _c2, _c3 = _philox4x32_scalar_hi(
        seed_u64, c0_vec, c1_s, c2_s, c3_s, N_ROUNDS=N_ROUNDS, VEC_LEN=BLOCK
    )
    tl.store(out_ptr + offs_i64, _fp32_to_bf16_sr_u16_triton(x_f32, ctr0 & 0xFFFF), mask=mask)
def _pack_step_shard_counter(step: int, shard_index: int) -> int:
    return ((int(step) & 0xFFFFFFFF) << 32) | (int(shard_index) & 0xFFFFFFFF)
def sr_cast_fp32_to_bf16(
    tensor: torch.Tensor,
    *,
    seed: int = 0,
    step: int = 0,
    shard_index: int = 0,
    philox_rounds: int = DEFAULT_PHILOX_ROUNDS,
    use_fused_triton: bool = True,
) -> torch.Tensor:
    """Unbiased deterministic Philox-4x32-7 FP32 -> BF16 stochastic rounding cast."""
    if tensor.dtype == torch.bfloat16:
        return tensor
    x = tensor.detach().to(dtype=torch.float32).contiguous()
    numel = x.numel()
    if numel == 0:
        return torch.empty(tensor.shape, dtype=torch.bfloat16, device=tensor.device)
    step_counter = _pack_step_shard_counter(step, shard_index)
    if use_fused_triton and TRITON_ZIPSR_AVAILABLE and x.device.type in ("cuda", "xpu"):
        out = torch.empty(tensor.shape, dtype=torch.bfloat16, device=x.device)
        lk = triton_launch_kwargs(x.device, kernel_fn=_sr_cast_fp32_to_bf16_triton_kernel)
        _sr_cast_fp32_to_bf16_triton_kernel[(triton.cdiv(numel, _SR_CAST_BLOCK),)](
            x, out, int(numel), to_signed_i64(int(seed)), to_signed_i64(step_counter),
            N_ROUNDS=int(philox_rounds), BLOCK=_SR_CAST_BLOCK, **lk,
        )
        return out
    offsets = torch.arange(numel, dtype=torch.int64, device=x.device)
    ctr0, _c1, _c2, _c3 = philox4x32(int(seed), offsets, step_counter=step_counter, n_rounds=int(philox_rounds))
    return fp32_to_bf16_sr_u16(x.reshape(-1), ctr0 & 0xFFFF).view(tensor.shape)
def default_moe_weight_mapper(
    name: str, tensor: torch.Tensor, *, target_layout: Literal["fused", "per_expert"] = "fused"
) -> list[tuple[str, torch.Tensor]]:
    """Map 3D (`[E, 2F, D]` / `[E, D, F]`) or 4D (`[E, 2, F, D]`) grouped MoE tensors."""
    if target_layout not in ("fused", "per_expert"):
        raise ValueError(f"target_layout must be 'fused' or 'per_expert', got {target_layout!r}")
    if tensor.ndim not in (3, 4):
        return [(name, tensor)]
    m_gu = _MOE_GATE_UP_RE.match(name)
    if m_gu is not None:
        base = _moe_experts_base(m_gu.group("prefix"))
        if tensor.ndim == 4:
            if tensor.shape[1] != 2:
                raise ValueError(f"Expected 4D gate_up dim 1 == 2 for {name!r}, got {tuple(tensor.shape)}")
            if target_layout == "fused":
                return [(f"{base}.w13_weight", tensor.reshape(tensor.shape[0], 2 * tensor.shape[2], tensor.shape[3]))]
            return [(k, v) for e in range(tensor.shape[0]) for k, v in ((f"{base}.{e}.gate_proj.weight", tensor[e, 0]), (f"{base}.{e}.up_proj.weight", tensor[e, 1]))]
        if target_layout == "fused":
            return [(f"{base}.w13_weight", tensor)]
        if tensor.shape[1] % 2 != 0:
            raise ValueError(f"Expected even fused gate_up dim 1 for {name!r}, got {tuple(tensor.shape)}")
        half = tensor.shape[1] // 2
        return [(k, v) for e in range(tensor.shape[0]) for k, v in ((f"{base}.{e}.gate_proj.weight", tensor[e, :half]), (f"{base}.{e}.up_proj.weight", tensor[e, half:]))]
    m_dn = _MOE_DOWN_RE.match(name)
    if m_dn is not None:
        if tensor.ndim == 4:
            raise ValueError(f"Expected 3D down_proj/w2 for {name!r}, got 4D {tuple(tensor.shape)}")
        base = _moe_experts_base(m_dn.group("prefix"))
        if target_layout == "fused":
            return [(f"{base}.w2_weight", tensor)]
        return [(f"{base}.{e}.down_proj.weight", tensor[e]) for e in range(tensor.shape[0])]
    return [(name, tensor)]
@contextlib.contextmanager
def _maybe_unshard_module(module: nn.Module) -> Iterator[None]:
    unshard, reshard = getattr(module, "unshard", None), getattr(module, "reshard", None)
    if callable(unshard) and callable(reshard):
        unshard()
        try:
            yield
        finally:
            reshard()
    else:
        yield
def _storage_ptr(t: torch.Tensor) -> int:
    tl_loc = _unwrap_local(t)
    return int(tl_loc.untyped_storage().data_ptr()) + int(tl_loc.storage_offset() * tl_loc.element_size())
def _is_fsdp_duck(module: nn.Module) -> bool:
    return callable(getattr(module, "unshard", None)) and callable(getattr(module, "reshard", None))
def _unwrap_global(t: torch.Tensor) -> torch.Tensor:
    return t.full_tensor() if hasattr(t, "full_tensor") else t
def _sync_accelerator_stream() -> None:
    if torch.cuda.is_available():
        torch.cuda.current_stream().synchronize()
    elif is_xpu_available():
        torch.xpu.synchronize()
    elif hasattr(torch, "accelerator") and callable(getattr(torch.accelerator, "is_available", None)):
        try:
            if torch.accelerator.is_available():
                torch.accelerator.synchronize()
        except Exception:
            pass
def _iter_fsdp_scopes(
    model: nn.Module, *, fsdp2_layerwise_unshard: bool
) -> Iterator[tuple[bool, list[tuple[str, torch.Tensor]]]]:
    if not fsdp2_layerwise_unshard:
        yield False, list(model.named_parameters())
        return
    fsdp_layers = [
        (m_name, mod)
        for m_name, mod in model.named_modules()
        if _is_fsdp_duck(mod) and not any(c is not mod and _is_fsdp_duck(c) for c in mod.modules())
    ]
    if not fsdp_layers:
        yield False, list(model.named_parameters())
        return
    covered: set[str] = set()
    for m_name, mod in fsdp_layers:
        with _maybe_unshard_module(mod):
            covered.update(f"{m_name}.{pn}" if m_name else pn for pn, _ in mod.named_parameters())
            yield True, [(f"{m_name}.{pn}" if m_name else pn, p) for pn, p in mod.named_parameters()]
    rem: list[tuple[str, torch.Tensor]] = [(n, p) for n, p in model.named_parameters() if n not in covered]
    if rem:
        yield False, rem
def _dtype_elem_size(dtype: torch.dtype) -> int:
    try:
        return max(1, int(torch.empty((), dtype=dtype).element_size()))
    except Exception:
        return 1
@dataclass(frozen=True)
class FlattenedTensorMetadata:
    """Per-tensor slice metadata matching SGLang `FlattenedTensorMetadata`."""
    name: str
    shape: torch.Size
    dtype: torch.dtype
    start_idx: int
    end_idx: int
    numel: int
class ZipSRFlattenedTensorBucket:
    """Pure-PyTorch multi-dtype aligned flattened uint8 tensor bucket."""
    supports_multi_dtypes: bool = True
    def __init__(self, named_tensors: Sequence[tuple[str, torch.Tensor]] | Iterable[tuple[str, torch.Tensor]] | None = None, flattened_tensor: torch.Tensor | None = None, metadata: list[FlattenedTensorMetadata] | None = None, *, sglang_byte_numel: bool = False) -> None:
        self._sglang_byte_numel = bool(sglang_byte_numel)
        if named_tensors is not None:
            self._flattened_tensor, self._metadata = _pack_named_bucket(list(named_tensors), self._sglang_byte_numel)
            return
        if flattened_tensor is None or metadata is None:
            raise ValueError("ZipSRFlattenedTensorBucket requires either named_tensors or both flattened_tensor and metadata.")
        self._flattened_tensor = _validate_raw_bucket(flattened_tensor, metadata, self._sglang_byte_numel)
        self._metadata = list(metadata)
    def get_flattened_tensor(self) -> torch.Tensor:
        return self._flattened_tensor
    def get_metadata(self) -> list[FlattenedTensorMetadata]:
        return list(self._metadata)
    def to_sglang_metadata(self) -> list[FlattenedTensorMetadata]:
        return [FlattenedTensorMetadata(m.name, m.shape, m.dtype, m.start_idx, m.end_idx, int(m.end_idx - m.start_idx)) for m in self._metadata]
    def reconstruct_tensors(self) -> list[tuple[str, torch.Tensor]]:
        dev = self._flattened_tensor.device
        return [
            (m.name, torch.empty(m.shape, dtype=m.dtype, device=dev) if m.end_idx == m.start_idx else self._flattened_tensor[m.start_idx : m.end_idx].view(m.dtype).reshape(m.shape))
            for m in self._metadata
        ]
    @classmethod
    def empty(
        cls,
        names: Sequence[str],
        dtypes: Sequence[torch.dtype],
        shapes: Sequence[tuple[int, ...] | torch.Size],
        device: torch.device | str,
        *,
        sglang_byte_numel: bool = False,
    ) -> ZipSRFlattenedTensorBucket:
        if not (len(names) == len(dtypes) == len(shapes)) or not names:
            raise ValueError("names, dtypes, and shapes must be non-empty and equal length")
        offset = 0
        meta_out: list[FlattenedTensorMetadata] = []
        for name, dt, sh in zip(names, dtypes, shapes, strict=True):
            shape_t = torch.Size(tuple(int(d) for d in sh))
            if any(d < 0 for d in shape_t):
                raise ValueError(f"Negative dimension in shape {tuple(shape_t)} for {name!r}")
            cnt = math.prod(shape_t)
            esz = _dtype_elem_size(dt)
            offset += (esz - (offset % esz)) % esz
            nb = cnt * esz if cnt > 0 else 0
            meta_out.append(FlattenedTensorMetadata(str(name), shape_t, dt, offset, offset + nb, nb if sglang_byte_numel else cnt))
            offset += nb
        return cls(flattened_tensor=torch.empty(offset, dtype=torch.uint8, device=device), metadata=meta_out, sglang_byte_numel=sglang_byte_numel)
@contextlib.contextmanager
def _ipc_shareable_allocations() -> Iterator[None]:
    getter = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if not callable(getter) or not callable(setter):
        yield
        return
    try:
        orig = str(getter())
    except Exception:
        yield
        return
    if "expandable_segments:True" not in orig:
        yield
        return
    try:
        setter(orig.replace("expandable_segments:True", "expandable_segments:False"))
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            setter(orig)
        except Exception:
            pass
def resolve_sglang_bucket_primitives() -> tuple[Any | None, Any | None]:
    bucket_cls: Any | None = None
    for mod_path in ("sglang.srt.weight_sync.tensor_bucket", "sglang.srt.model_executor.model_runner"):
        try:
            mod = __import__(mod_path, fromlist=["FlattenedTensorBucket"])
            bucket_cls = getattr(mod, "FlattenedTensorBucket", None)
            if bucket_cls is not None:
                break
        except Exception:
            continue
    try:
        from sglang.srt.utils import MultiprocessingSerializer as _SGSerializer
        return bucket_cls, _SGSerializer
    except Exception:
        return bucket_cls, None
def _pack_named_bucket(items: list[tuple[str, torch.Tensor]], sglang_byte_numel: bool) -> tuple[torch.Tensor, list[FlattenedTensorMetadata]]:
    if not items:
        raise ValueError("Cannot create empty tensor bucket")
    dev = items[0][1].device
    chunks: list[torch.Tensor] = []
    meta_out: list[FlattenedTensorMetadata] = []
    offset = 0
    for name, raw_t in items:
        if raw_t.device != dev:
            raise ValueError(f"Mixed devices in bucket: {dev} and {raw_t.device} ({name!r})")
        t_c = raw_t.detach().contiguous()
        esz = _dtype_elem_size(t_c.dtype)
        pad = (esz - (offset % esz)) % esz
        if pad > 0:
            chunks.append(torch.zeros(pad, dtype=torch.uint8, device=dev))
            offset += pad
        nb = int(t_c.numel()) * esz
        if nb > 0:
            chunks.append(t_c.reshape(-1).view(torch.uint8))
        meta_out.append(FlattenedTensorMetadata(str(name), torch.Size(t_c.shape), t_c.dtype, offset, offset + nb, nb if sglang_byte_numel else int(t_c.numel())))
        offset += nb
    return (torch.cat(chunks, dim=0) if chunks else torch.empty(0, dtype=torch.uint8, device=dev)), meta_out
def _validate_raw_bucket(flattened_tensor: torch.Tensor, metadata: list[FlattenedTensorMetadata], sglang_byte_numel: bool) -> torch.Tensor:
    buf = flattened_tensor.reshape(-1)
    if buf.dtype != torch.uint8:
        raise ValueError(f"flattened_tensor must be torch.uint8, got {buf.dtype}")
    for m in metadata:
        esz = _dtype_elem_size(m.dtype)
        if m.start_idx < 0 or m.end_idx < m.start_idx or m.end_idx > buf.numel():
            raise ValueError(f"Invalid slice bounds [{m.start_idx}, {m.end_idx}) for {m.name!r}")
        span = m.end_idx - m.start_idx
        if m.numel > 0:
            if m.start_idx % esz != 0:
                raise ValueError(f"Unaligned start_idx={m.start_idx} for {m.dtype} on {m.name!r}")
            exp = m.numel if sglang_byte_numel else m.numel * esz
            if span != exp or (sglang_byte_numel and span % esz != 0):
                raise ValueError(f"Invalid sglang byte numel / span {span} for {m.name!r} (expected {exp})")
    return buf
def _group_bucket_by_dtype(items: list[tuple[str, torch.Tensor]], b_cls: type[Any]) -> list[list[tuple[str, torch.Tensor]]]:
    if getattr(b_cls, "supports_multi_dtypes", False):
        return [items]
    by_dt: dict[torch.dtype, list[tuple[str, torch.Tensor]]] = {}
    for nm, t in items:
        by_dt.setdefault(t.dtype, []).append((nm, t))
    return list(by_dt.values())
def _pack_bucket_groups(items: list[tuple[str, torch.Tensor]], b_cls: type[Any], sg_s: Any, use_ser: bool, per_rank: bool, ranks: int) -> tuple[list[Any], list[dict[str, Any]]]:
    payloads: list[Any] = []
    keep_alive: list[dict[str, Any]] = []
    with _ipc_shareable_allocations():
        for grp in _group_bucket_by_dtype(items, b_cls):
            b = b_cls(named_tensors=grp)
            data = {"flattened_tensor": b.get_flattened_tensor(), "metadata": b.get_metadata()}
            keep_alive.append(data)
            if per_rank:
                payloads.append([sg_s.serialize(data, output_str=True) if (use_ser and sg_s is not None) else data for _ in range(ranks)])
            else:
                payloads.append(sg_s.serialize(data, output_str=True) if (use_ser and sg_s is not None) else data)
    return payloads, keep_alive
def pack_flattened_bucket_payloads(named_tensors: Sequence[tuple[str, torch.Tensor]] | Iterable[tuple[str, torch.Tensor]], *, prefer_sglang: bool = True, serialize: bool = True, num_ranks: int = 1, per_rank_list: bool = False) -> tuple[list[Any], list[dict[str, Any]], bool]:
    if int(num_ranks) < 1:
        raise ValueError(f"num_ranks must be >= 1, got {num_ranks}")
    items = list(named_tensors)
    if not items:
        raise ValueError("Cannot create empty tensor bucket")
    sg_b, sg_s = resolve_sglang_bucket_primitives() if prefer_sglang else (None, None)
    payloads, keep_alive = _pack_bucket_groups(items, sg_b if sg_b is not None else ZipSRFlattenedTensorBucket, sg_s, bool(prefer_sglang and serialize and sg_s is not None), bool(per_rank_list) or int(num_ranks) > 1, int(num_ranks))
    return payloads, keep_alive, sg_b is not None


def inspect_sglang_update_sig(upd_fn: Any) -> tuple[bool, bool]:
    """Return `(accepts_named_tensors_lf, accepts_serialized_named_tensors_lf)`."""
    try:
        params = inspect.signature(upd_fn).parameters
    except (TypeError, ValueError):
        return False, False
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    has_lf = "load_format" in params
    return ("named_tensors" in params and has_lf), ("serialized_named_tensors" in params and (has_lf or has_varkw))


def _resolve_vllm_runner(engine: Any, eng: Any) -> Any:
    runner = getattr(engine, "model_runner", None)
    if runner is not None:
        return runner
    ex = getattr(eng, "model_executor", None) if eng is not None else None
    drv = getattr(ex, "driver_worker", None) if ex is not None else None
    return getattr(drv, "model_runner", None) if drv is not None else None


def send_colocate_vllm(
    engine: Any, model: Any, eng: Any, named_tensors: list[tuple[str, torch.Tensor]],
    *, use_flattened_bucket: bool, pool_guard: Any,
) -> tuple[bool, bool] | None:
    """Deliver colocated weights to vLLM V1 runner, model, or collective_rpc."""
    pool_guard(engine, model, context="ZipSRWeightSync._send_colocate_vllm")
    runner = _resolve_vllm_runner(engine, eng)
    if runner is not None and hasattr(getattr(runner, "model", None), "load_weights"):
        runner.model.load_weights(named_tensors)
        return False, False
    eng_model = getattr(engine, "model", None) or getattr(eng, "model", None)
    if eng_model is not None and hasattr(eng_model, "load_weights"):
        eng_model.load_weights(named_tensors)
        return False, False
    rpc_fn = getattr(engine, "collective_rpc", None) or getattr(eng, "collective_rpc", None)
    if not callable(rpc_fn):
        return None
    if use_flattened_bucket and (getattr(engine, "supports_flattened_bucket", False) or getattr(eng, "supports_flattened_bucket", False)):
        payloads, _ka, _sg = pack_flattened_bucket_payloads(named_tensors, prefer_sglang=False, serialize=False)
        rpc_fn("update_weights_flattened_bucket", args=(payloads,))
        return True, False
    rpc_fn("update_weights", args=(named_tensors,))
    return False, False


def send_colocate_sglang(
    engine: Any, eng: Any, named_tensors: list[tuple[str, torch.Tensor]],
    *, use_flattened_bucket: bool, num_ranks: int,
) -> tuple[bool, bool] | None:
    """Deliver colocated weights to SGLang using tensor or flattened_bucket transport."""
    upd_fn = getattr(engine, "update_weights_from_tensor", None) or getattr(eng, "update_weights_from_tensor", None)
    if not callable(upd_fn):
        eng_model = getattr(engine, "model", None) or getattr(eng, "model", None)
        if eng_model is not None and hasattr(eng_model, "load_weights"):
            eng_model.load_weights(named_tensors)
            return False, False
        return None
    if not use_flattened_bucket:
        upd_fn(named_tensors)
        return False, False
    acc_named, acc_ser = inspect_sglang_update_sig(upd_fn)
    if not (acc_named or acc_ser):
        upd_fn(named_tensors)
        return False, False
    per_rank = acc_named or num_ranks > 1
    payloads, _ka, used_sg = pack_flattened_bucket_payloads(
        named_tensors, prefer_sglang=True, serialize=True, num_ranks=num_ranks, per_rank_list=per_rank,
    )
    key = "named_tensors" if acc_named else "serialized_named_tensors"
    for item in payloads:
        upd_fn(**{key: item if per_rank else [item], "load_format": "flattened_bucket"})
    return True, used_sg


def flush_sglang_bucket(
    engine: Any, eng: Any, group: Any, group_name: str,
    payload: torch.Tensor, meta: list[dict[str, Any]],
) -> None:
    """Broadcast a packed bucket to SGLang via `update_weights_from_distributed`."""
    dist_fn = getattr(engine, "update_weights_from_distributed", None) or getattr(eng, "update_weights_from_distributed", None)
    if not callable(dist_fn):
        return
    bcast_fn = getattr(group, "broadcast", None) if group is not None else None
    if not callable(bcast_fn):
        raise RuntimeError(
            "ZipSRWeightSync(backend='sglang', transport='nccl_bucketed') has no broadcast-capable "
            "communicator (StatelessProcessGroup is metadata-only; wrap with PyNcclCommunicator to avoid deadlock)."
        )
    bcast_err: list[BaseException] = []

    def _do_bcast() -> None:
        try:
            bcast_fn(payload, src=0)
        except BaseException as exc:  # pragma: no cover
            bcast_err.append(exc)

    t = threading.Thread(target=_do_bcast, daemon=True)
    t.start()
    try:
        dist_fn(names=[m["name"] for m in meta], dtypes=[m["dtype"] for m in meta], shapes=[m["shape"] for m in meta], group_name=group_name)
    finally:
        t.join()
    if bcast_err:
        raise bcast_err[0]
