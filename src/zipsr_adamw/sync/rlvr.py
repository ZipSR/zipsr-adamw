# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-copy BF16 weight sync coordinator (`ZipSRWeightSync`) for vLLM V1 / SGLang RLVR loops."""
from __future__ import annotations

import inspect
import os
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from ..core.primitives import (
    derive_hsdp_sr_seed,
    get_device_module,
    is_xpu_available,
    unwrap_local as _unwrap_local,
)
from ..core.runtime_hooks import get_expert_pager, get_layer_pager, get_logical_shape
from ..kernels.epilogue_delta_ema import (
    DELTA_MODE_OVERWRITE_U16,
    DELTA_MODE_XOR_U16,
    DeltaBuffers,
)
from .bridges import (
    _VALID_BACKENDS,
    _VALID_CAST_MODES,
    _VALID_TRANSPORTS,
    FlattenedTensorMetadata,
    ZipSRFlattenedTensorBucket,
    _iter_fsdp_scopes,
    _sync_accelerator_stream,
    _unwrap_global,
    default_moe_weight_mapper,
    notify_post_inplace_sync,
    sr_cast_fp32_to_bf16,
)
from .bridges_buckets import (
    flush_sglang_bucket as _flush_sglang_bucket_impl,
    send_colocate_sglang as _send_colocate_sglang_impl,
    send_colocate_vllm as _send_colocate_vllm_impl,
)
from .delta_math import (
    _UNSAFE_REPACKED_MOE_BACKENDS,
    assert_vllm_static_buffer_pool_safe,
    compute_layout_signature,
    validate_expert_slot_sync_header,
    validate_sparse_delta_layout,
)


def _tensor_view_key(t: torch.Tensor) -> tuple[int, int, tuple[int, ...], tuple[int, ...]] | None:
    tl_loc = _unwrap_local(t)
    if bool(getattr(tl_loc, "is_meta", False)) or tl_loc.numel() == 0:
        return None
    s_ptr = int(tl_loc.untyped_storage().data_ptr())
    if s_ptr == 0:
        return None
    return (s_ptr, int(tl_loc.storage_offset()), tuple(int(d) for d in tl_loc.shape), tuple(int(s) for s in tl_loc.stride()))


def _resolve_pager_expected_versions(ep: Any) -> dict[str, int] | None:
    for attr in ("expected_slot_versions", "slot_versions"):
        if isinstance(val := getattr(ep, attr, None), dict):
            return {str(k): int(v) for k, v in val.items()}
    return {str(k): int(v) for k, v in res.items()} if callable(fn := getattr(ep, "get_slot_versions", None)) and isinstance(res := fn(), dict) else None
class ZipSRWeightSync:
    """Push live ZipSR weights to vLLM V1 or SGLang rollout engines (zero-copy BF16 + SR FP32)."""
    def __init__(
        self, model: nn.Module, engine: Any, *,
        backend: Literal["vllm_v1", "sglang"] = "vllm_v1",
        transport: Literal["auto", "colocate_ipc", "nccl_bucketed"] = "auto",
        bucket_mb: int = 256, target_dtype: torch.dtype = torch.bfloat16,
        fsdp2_layerwise_unshard: bool = True, fp32_cast_mode: Literal["sr", "rtn"] = "sr",
        moe_name_mapper: Callable[[str, torch.Tensor], Iterable[tuple[str, torch.Tensor]]] | None = None,
        verify_finite: bool = False, seed: int = 0, shard_index: int = 0,
        use_fused_triton: bool = True, strict_engine: bool = False,
        use_flattened_bucket: bool = True, moe_backend: str | None = None,
        w13_layout_tag: str = "canonical_gate_up", process_weights_applied: bool = False,
        rollout_hash_hook: Any | None = None, branch_tag: str = "main", head_ver: int = 0,
    ) -> None:
        if backend not in _VALID_BACKENDS or transport not in _VALID_TRANSPORTS or fp32_cast_mode not in _VALID_CAST_MODES or int(bucket_mb) <= 0:
            raise ValueError(f"Invalid ZipSRWeightSync arg: backend={backend!r}, transport={transport!r}, cast={fp32_cast_mode!r}, bucket_mb={bucket_mb}")
        self.model, self.engine = model, engine
        self.backend: Literal["vllm_v1", "sglang"] = backend
        self.bucket_mb, self.bucket_bytes = int(bucket_mb), int(bucket_mb) * 1024 * 1024
        self.target_dtype, self.fsdp2_layerwise_unshard = target_dtype, bool(fsdp2_layerwise_unshard)
        self.fp32_cast_mode: Literal["sr", "rtn"] = fp32_cast_mode
        self.moe_name_mapper, self.verify_finite = moe_name_mapper, bool(verify_finite)
        self.seed, self.shard_index = int(seed), int(shard_index)
        self.use_fused_triton, self.strict_engine = bool(use_fused_triton), bool(strict_engine)
        self.use_flattened_bucket = bool(use_flattened_bucket)
        self.moe_backend: str | None = None if moe_backend is None else (str(moe_backend).strip().upper() or None)
        self.w13_layout_tag, self.process_weights_applied = (str(w13_layout_tag).strip() or "canonical_gate_up"), bool(process_weights_applied)
        self.rollout_hash_hook, self.branch_tag, self.head_ver = rollout_hash_hook, str(branch_tag), int(head_ver)
        self._sync_step, self._group, self._group_name, self._weight_transfer_engine = 0, None, "zipsr_sync", None
        self.transport: Literal["colocate_ipc", "nccl_bucketed"] = self._infer_transport() if transport == "auto" else transport
        if self.backend == "vllm_v1":
            assert_vllm_static_buffer_pool_safe(self.engine, self.model, context="ZipSRWeightSync.__init__")
    def _infer_transport(self) -> Literal["colocate_ipc", "nccl_bucketed"]:
        if self.backend == "vllm_v1":
            if hasattr(self.engine, "model_runner") or hasattr(self.engine, "llm_engine"):
                return "colocate_ipc"
            return "nccl_bucketed"
        if hasattr(self.engine, "update_weights_from_tensor"):
            return "colocate_ipc"
        return "nccl_bucketed"
    def _unwrap_engine(self) -> Any:
        return getattr(self.engine, "llm_engine", self.engine)
    def _sglang_num_ranks(self) -> int:
        eng = self._unwrap_engine()
        sa = getattr(self.engine, "server_args", None) or getattr(eng, "server_args", None)
        if sa is None:
            return 1
        tp = int(getattr(sa, "tp_size", 1) or 1)
        pp = int(getattr(sa, "pp_size", 1) or 1)
        return max(1, tp * pp)
    def _vllm_wt_attr(self, attr: str) -> Any | None:
        eng = self._unwrap_engine()
        for obj in (self._weight_transfer_engine, self.engine, eng):
            fn = getattr(obj, attr, None) if obj is not None else None
            if callable(fn):
                return fn
        return None
    @staticmethod
    def _wrap_pynccl_if_needed(pg: Any | None, backend: str) -> Any | None:
        if pg is None or callable(getattr(pg, "broadcast", None)):
            return pg
        cls: Any | None = None
        try:
            if backend == "vllm_v1":
                from vllm.distributed.device_communicators.pynccl import (
                    PyNcclCommunicator as _VPynccl,
                )
                cls = _VPynccl
            else:
                from sglang.srt.distributed.device_communicators.pynccl import (
                    PyNcclCommunicator as _SPynccl,
                )
                cls = _SPynccl
        except ImportError:
            return pg
        dev: Any = torch.cuda.current_device() if torch.cuda.is_available() else (f"xpu:{torch.xpu.current_device()}" if is_xpu_available() else "cpu")
        try:
            comm = cls(group=pg, device=dev)
        except Exception:
            return pg
        return comm if callable(getattr(comm, "broadcast", None)) else pg
    def _call_vllm_init_wt(
        self, init_wt: Any, master_addr: str, master_port: int, rank_offset: int, world_size: int
    ) -> Any:
        cfg = {
            "backend": "nccl", "master_address": master_addr, "master_port": int(master_port),
            "rank_offset": int(rank_offset), "world_size": int(world_size), "group_name": self._group_name,
        }
        try:
            sig = inspect.signature(init_wt)
            pos = [p for p in sig.parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            return init_wt(cfg) if (len(pos) == 1 and "master_address" not in sig.parameters) else init_wt(**{k: v for k, v in cfg.items() if k in sig.parameters})
        except (TypeError, ValueError):
            return init_wt(cfg)
    def _create_stateless_pg(self, backend: str, host: str, port: int, world_size: int) -> Any | None:
        mod_order = ("vllm.distributed.utils",) if backend == "vllm_v1" else ("sglang.srt.distributed.utils", "vllm.distributed.utils")
        for mod_name in mod_order:
            try:
                spg_cls = __import__(mod_name, fromlist=["StatelessProcessGroup"]).StatelessProcessGroup
                return self._wrap_pynccl_if_needed(spg_cls.create(host=host, port=port, rank=0, world_size=world_size), backend)
            except Exception:
                continue
        return None
    def init_group(
        self, *, master_addr: str = "127.0.0.1", master_port: int = 29550,
        world_size: int = 2, rank_offset: int = 1, group_name: str = "zipsr_sync",
    ) -> None:
        """Initialize NCCL / stateless weight update process group for split-GPU sync."""
        self._group_name = str(group_name)
        eng = self._unwrap_engine()
        mp, ws, ro = int(master_port), int(world_size), int(rank_offset)
        if self.backend == "vllm_v1":
            init_wt = getattr(self.engine, "init_weight_transfer_engine", None) or getattr(eng, "init_weight_transfer_engine", None)
            if callable(init_wt):
                wt_res = self._call_vllm_init_wt(init_wt, master_addr, mp, ro, ws)
                if wt_res is not None:
                    self._weight_transfer_engine = wt_res
            else:
                rpc_fn = getattr(self.engine, "collective_rpc", None) or getattr(eng, "collective_rpc", None)
                if callable(rpc_fn):
                    rpc_fn("init_weight_update_group", args=(master_addr, mp, ro, ws))
        else:
            init_fn = getattr(self.engine, "init_weights_update_group", None) or getattr(eng, "init_weights_update_group", None)
            if callable(init_fn):
                init_fn(master_address=master_addr, master_port=mp, rank_offset=ro, world_size=ws, group_name=self._group_name, backend="nccl")
        self._group = self._create_stateless_pg(self.backend, master_addr, mp, ws)
    def sleep_rollout(self, *, level: int = 1) -> None:
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            fn = getattr(self.engine, "sleep", None) or getattr(eng, "sleep", None)
            if callable(fn):
                fn(level=int(level))
        else:
            fn = getattr(self.engine, "release_memory_occupation", None) or getattr(
                eng, "release_memory_occupation", None
            )
            if callable(fn):
                fn(tags=["kv_cache", "weights"])
    def wake_rollout(self, *, tags: list[str] | None = None) -> None:
        eff_tags = list(tags) if tags is not None else ["weights", "kv_cache"]
        eng = self._unwrap_engine()
        if self.backend == "vllm_v1":
            fn = getattr(self.engine, "wake_up", None) or getattr(eng, "wake_up", None)
            if callable(fn):
                fn(tags=eff_tags)
        else:
            fn = getattr(self.engine, "resume_memory_occupation", None) or getattr(
                eng, "resume_memory_occupation", None
            )
            if callable(fn):
                fn(tags=eff_tags)
    def _prepare_tensor(
        self,
        name: str,
        raw_tensor: torch.Tensor,
        step_num: int,
    ) -> tuple[torch.Tensor, bool]:
        """Return `(tensor_in_target_dtype, was_zero_copy)`."""
        t = _unwrap_global(raw_tensor).detach()
        if t.dtype == self.target_dtype:
            return t, True
        if t.dtype == torch.float32 and self.target_dtype == torch.bfloat16:
            if self.fp32_cast_mode == "sr":
                p_seed = derive_hsdp_sr_seed(self.seed, step_num, name, ())
                return (
                    sr_cast_fp32_to_bf16(
                        t,
                        seed=p_seed,
                        step=step_num,
                        shard_index=self.shard_index,
                        use_fused_triton=self.use_fused_triton,
                    ),
                    False,
                )
            return t.to(dtype=torch.bfloat16), False
        return t.to(dtype=self.target_dtype), False
    def _send_colocate_vllm(self, eng: Any, named_tensors: list[tuple[str, torch.Tensor]]) -> tuple[bool, bool] | None:
        return _send_colocate_vllm_impl(self.engine, self.model, eng, named_tensors, use_flattened_bucket=self.use_flattened_bucket, pool_guard=assert_vllm_static_buffer_pool_safe)
    def _send_colocate(self, named_tensors: list[tuple[str, torch.Tensor]]) -> tuple[bool, bool]:
        _sync_accelerator_stream()
        eng = self._unwrap_engine()
        res = (
            _send_colocate_vllm_impl(self.engine, self.model, eng, named_tensors, use_flattened_bucket=self.use_flattened_bucket, pool_guard=assert_vllm_static_buffer_pool_safe)
            if self.backend == "vllm_v1"
            else _send_colocate_sglang_impl(self.engine, eng, named_tensors, use_flattened_bucket=self.use_flattened_bucket, num_ranks=self._sglang_num_ranks())
        )
        if res is not None:
            return res
        msg = f"ZipSRWeightSync(backend={self.backend!r}, transport='colocate_ipc') found no compatible weight-loading entrypoint (expected model_runner.model.load_weights, model.load_weights, collective_rpc, or update_weights_from_tensor) — weights were NOT delivered."
        if self.strict_engine:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return False, False
    def _flush_bucket(self, bucket_buf: torch.Tensor, used_elems: int, meta: list[dict[str, Any]]) -> None:
        if used_elems <= 0:
            return
        _sync_accelerator_stream()
        payload, eng = bucket_buf[:used_elems], self._unwrap_engine()
        if self.backend != "vllm_v1":
            _flush_sglang_bucket_impl(self.engine, eng, self._group, self._group_name, payload, meta)
            return
        assert_vllm_static_buffer_pool_safe(self.engine, self.model, context="ZipSRWeightSync._flush_bucket")
        wt_upd = self._vllm_wt_attr("update_weights")
        if callable(wt_upd):
            wt_upd(meta, payload)
            return
        bcast_fn = getattr(self._group, "broadcast", None) if self._group is not None else None
        if callable(bcast_fn):
            bcast_fn(payload, src=0)
        rpc_fn = getattr(self.engine, "collective_rpc", None) or getattr(eng, "collective_rpc", None)
        if callable(rpc_fn):
            rpc_fn("update_weights_bucket", args=(meta, payload))
        elif self.strict_engine and self._group is not None and not callable(bcast_fn):
            raise RuntimeError("ZipSRWeightSync(backend='vllm_v1', transport='nccl_bucketed') has a metadata-only StatelessProcessGroup without .broadcast() and no WeightTransferEngine.")
    def _collect_pager_host_weights(self) -> dict[Any, torch.Tensor]:
        out: dict[Any, torch.Tensor] = {}
        for pg in (get_expert_pager(self.model), get_layer_pager(self.model)):
            hw = getattr(pg, "host_weights", None) if pg is not None else None
            if isinstance(hw, dict):
                out.update(hw)
        return out
    def _resolve_sync_lifecycle_hooks(self) -> tuple[Any | None, Any | None]:
        eng = self._unwrap_engine()
        if self.backend == "sglang":
            b = getattr(self.engine, "begin_weight_update", None) or getattr(eng, "begin_weight_update", None)
            e = getattr(self.engine, "end_weight_update", None) or getattr(eng, "end_weight_update", None)
            return (b if callable(b) else None), (e if callable(e) else None)
        if self.backend == "vllm_v1" and self.transport == "nccl_bucketed":
            return self._vllm_wt_attr("start_weight_update"), self._vllm_wt_attr("finish_weight_update")
        return None, None
    def _finish_sync_lifecycle(self, end_fn: Any | None, *, ok: bool) -> None:
        if ok:
            if end_fn is not None:
                end_fn()
            return
        eng = self._unwrap_engine()
        for owner in (self.engine, eng):
            if owner is None:
                continue
            for mname in ("abort_weight_update", "cancel_weight_update"):
                fn = getattr(owner, mname, None)
                if callable(fn):
                    fn()
                    return
        for mname in ("abort_weight_update", "cancel_weight_update"):
            wt_fn = self._vllm_wt_attr(mname) if self.backend == "vllm_v1" else None
            if callable(wt_fn):
                wt_fn()
                return
        if end_fn is None:
            return
        try:
            params = inspect.signature(end_fn).parameters
            accepts_aborted = "aborted" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            accepts_aborted = False
        if accepts_aborted:
            end_fn(aborted=True)
        else:
            warnings.warn(
                "ZipSRWeightSync push failed; skipping commit-only end/finish_weight_update hook lacking aborted= parameter or abort_weight_update().",
                RuntimeWarning,
                stacklevel=2,
            )
    def _record_bucket_event(self, st: dict[str, Any], dev: Any) -> None:
        factory = getattr(self, "_bucket_event_factory", None)
        if callable(factory):
            ev = factory()
            if callable(getattr(ev, "record", None)):
                ev.record()
            st["b_ev"] = ev
        elif dev is not None and (d := torch.device(dev)).type in ("cuda", "xpu"):
            st["b_ev"] = ("stream_sync", d)
    def _wait_bucket_event(self, st: dict[str, Any]) -> None:
        ev = st.get("b_ev")
        if ev is None:
            return
        if isinstance(ev, tuple) and len(ev) == 2 and ev[0] == "stream_sync":
            d = ev[1]
            if (d.type == "cuda" and torch.cuda.is_available()) or (d.type == "xpu" and is_xpu_available()):
                get_device_module(d).current_stream(d).synchronize()
        elif callable(getattr(ev, "synchronize", None)):
            ev.synchronize()
        st["b_ev"] = None
    def _push_one_tensor(self, name: str, tensor: torch.Tensor, param: torch.Tensor, step_num: int, st: dict[str, Any]) -> None:
        t_local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
        log_sh = get_logical_shape(param)
        if t_local.numel() == 0 and log_sh:
            raise RuntimeError(f"ZipSRWeightSync refused to push 0-element sentinel tensor for {name!r} (logical_shape={tuple(int(d) for d in log_sh)}); ensure pager is attached and exposes host_weights.")
        out_t, was_zc = self._prepare_tensor(name, tensor, step_num)
        if self.rollout_hash_hook is not None:
            self.rollout_hash_hook.observe_tensor(name, out_t)
        if self.verify_finite and not bool(torch.isfinite(out_t).all().item()):
            st["nonfinite"] += 1
        nb = int(out_t.numel() * out_t.element_size())
        st["bytes"] += nb
        if self.transport == "colocate_ipc":
            self._append_colocate(st, name, out_t, nb, was_zc)
        else:
            self._append_bucketed(st, name, out_t, nb, was_zc)
    def _flush_colocate_state(self, st: dict[str, Any]) -> None:
        batch = st["c_batch"]
        if not batch:
            return
        used_fb, used_sg = self._send_colocate(batch)
        st["n_buckets"] += 1
        if used_fb:
            st["n_flat"] += 1
            st["cast"] += st["c_zc"]
        else:
            st["zc"] += st["c_zc"]
        if used_sg:
            st["used_sg"] = True
        st["c_batch"], st["c_bytes"], st["c_zc"] = [], 0, 0
    def _flush_bucket_state(self, st: dict[str, Any]) -> None:
        if st["b_buf"] is not None and st["b_used"] > 0:
            self._flush_bucket(st["b_buf"], st["b_used"], st["b_meta"])
            self._record_bucket_event(st, st["b_dev"])
            st["n_buckets"] += 1
            st["b_meta"], st["b_used"] = [], 0
    def _append_colocate(self, st: dict[str, Any], name: str, out_t: torch.Tensor, nb: int, was_zc: bool) -> None:
        if st["c_batch"] and st["c_bytes"] + nb > self.bucket_bytes:
            self._flush_colocate_state(st)
        st["c_batch"].append((name, out_t))
        st["c_bytes"] += nb
        st["c_zc" if was_zc else "cast"] += nb
    def _append_bucketed(self, st: dict[str, Any], name: str, out_t: torch.Tensor, nb: int, was_zc: bool) -> None:
        st["zc" if was_zc else "cast"] += nb
        flat = out_t.contiguous().reshape(-1)
        n_el, cap = flat.numel(), st["b_cap"]
        meta = {"name": name, "offset": 0, "shape": tuple(out_t.shape), "dtype": str(self.target_dtype)}
        if st["b_buf"] is None or st["b_dev"] != flat.device:
            self._flush_bucket_state(st)
            st["b_buf"] = torch.empty(max(cap, n_el), dtype=self.target_dtype, device=flat.device)
            st["b_dev"] = flat.device
        if n_el > st["b_buf"].numel():
            self._flush_bucket_state(st)
            self._flush_bucket(flat, n_el, [meta])
            st["n_buckets"] += 1
            return
        if st["b_used"] + n_el > cap and st["b_used"] > 0:
            self._flush_bucket_state(st)
        self._wait_bucket_event(st)
        st["b_buf"][st["b_used"] : st["b_used"] + n_el].copy_(flat)
        meta["offset"] = st["b_used"]
        st["b_meta"].append(meta)
        st["b_used"] += n_el
    def _validate_expert_pager_sync(self) -> dict[str, Any] | None:
        ep = get_expert_pager(self.model)
        if ep is None:
            return None
        assert_vllm_static_buffer_pool_safe(self.engine, self.model, context="ZipSRWeightSync.expert_pager")
        pending_fn = getattr(ep, "has_pending_lazy_experts", None)
        if callable(pending_fn) and bool(pending_fn()):
            raise RuntimeError(
                "ZipSRWeightSync refused unsynced lazy experts; call expert_pager.flush_lazy_experts() before push_weights()."
            )
        export_fn = getattr(ep, "export_slot_sync_guards", None)
        if callable(export_fn):
            return validate_expert_slot_sync_header(export_fn(), expected_versions=_resolve_pager_expected_versions(ep), require_flushed=True)
        return None
    def _init_push_state(self) -> dict[str, Any]:
        es = torch.empty((), dtype=self.target_dtype).element_size()
        return {"zc": 0, "cast": 0, "bytes": 0, "nonfinite": 0, "n_buckets": 0, "n_flat": 0, "used_sg": False, "c_batch": [], "c_bytes": 0, "c_zc": 0, "b_cap": max(1, self.bucket_bytes // es), "b_buf": None, "b_meta": [], "b_used": 0, "b_dev": None}
    def _push_scope_items(self, scope_items: Any, in_fsdp: bool, pager_hw: dict[Any, Any], seen: tuple[set[str], set[int], set[Any]], st: dict[str, Any]) -> None:
        for raw_name, param in scope_items:
            if raw_name in seen[0] or id(param) in seen[1]:
                continue
            seen[0].add(raw_name)
            seen[1].add(id(param))
            is_dp = param in pager_hw
            ptr = None if (in_fsdp or is_dp) else _tensor_view_key(param)
            if ptr is not None and ptr in seen[2]:
                continue
            if ptr is not None:
                seen[2].add(ptr)
            src_p = pager_hw[param] if is_dp else param
            for nm, t in (list(self.moe_name_mapper(raw_name, src_p)) if self.moe_name_mapper is not None else [(raw_name, src_p)]):
                self._push_one_tensor(nm, t, param, self._sync_step, st)
    def _run_push_scopes(self, pager_hw: dict[Any, Any], flush_fn: Any, seen: tuple[set[str], set[int], set[Any]], st: dict[str, Any]) -> dict[str, Any]:
        with torch.no_grad():
            for in_fsdp, scope_items in _iter_fsdp_scopes(self.model, fsdp2_layerwise_unshard=self.fsdp2_layerwise_unshard):
                self._push_scope_items(scope_items, in_fsdp, pager_hw, seen, st)
                if in_fsdp:
                    flush_fn(st)
            flush_fn(st)
            return self.rollout_hash_hook.verify_and_finish(self._sync_step) if self.rollout_hash_hook is not None else {"verified": False, "skipped_reason": "disabled"}
    def push_weights(self, *, wake_tags: list[str] | None = None) -> dict[str, Any]:
        """Push live weights to rollout engine and return transfer telemetry."""
        if self.backend == "vllm_v1":
            assert_vllm_static_buffer_pool_safe(self.engine, self.model, context="ZipSRWeightSync.push_weights")
        expert_slot_sync, t0 = self._validate_expert_pager_sync(), time.perf_counter()
        self._sync_step += 1
        if wake_tags is not None:
            self.wake_rollout(tags=wake_tags)
        st = self._init_push_state()
        seen: tuple[set[Any], set[Any], set[Any]] = (set(), set(), set())
        begin_fn, end_fn = self._resolve_sync_lifecycle_hooks()
        if begin_fn is not None:
            begin_fn()
        self._begin_rollout_hash()
        try:
            rollout_verify = self._run_push_scopes(self._collect_pager_host_weights(), self._flush_colocate_state if self.transport == "colocate_ipc" else self._flush_bucket_state, seen, st)
        except BaseException:
            self._finish_sync_lifecycle(end_fn, ok=False)
            raise
        self._finish_sync_lifecycle(end_fn, ok=True)
        denom = float(max(1, st["bytes"]))
        layout_sig = compute_layout_signature(seen[0], moe_backend=self.moe_backend, w13_layout_tag=self.w13_layout_tag, process_weights_applied=self.process_weights_applied)
        if expert_slot_sync is not None:
            layout_sig["expert_slot_sync"] = expert_slot_sync
        return {
            "sync_ms": float((time.perf_counter() - t0) * 1000.0), "bytes_pushed": int(st["bytes"]),
            "zero_copy_bf16_pct": round(100.0 * float(st["zc"]) / denom, 4),
            "cast_fp32_pct": round(100.0 * float(st["cast"]) / denom, 4),
            "n_buckets": int(st["n_buckets"]), "nonfinite_count": int(st["nonfinite"]),
            "fp32_cast_mode": self.fp32_cast_mode, "use_flattened_bucket": bool(self.use_flattened_bucket),
            "n_flattened_buckets": int(st["n_flat"]), "used_sglang_flattened_bucket": bool(st["used_sg"]),
            "layout_signature": layout_sig, "rollout_hash_verify": rollout_verify,
        }
    def _begin_rollout_hash(self) -> None:
        if self.rollout_hash_hook is None:
            return
        from .rollout_verify import RolloutStamp
        sig = compute_layout_signature(set(), moe_backend=self.moe_backend, w13_layout_tag=self.w13_layout_tag, process_weights_applied=self.process_weights_applied)
        self.rollout_hash_hook.begin_step(self._sync_step, RolloutStamp(self.branch_tag, self.head_ver, int(str(sig["layer_set_hash"])[:16], 16)))
class AnchorFullSyncRequired(RuntimeError):
    """Raised when `DeltaBuffers` overflows and sparse delta emission cannot be trusted."""


@dataclass(frozen=True)
class BF16SparseDelta:
    """Zero-snapshot BF16 carry-flip sparse delta emitted by `EPILOGUE=4`."""

    name: str
    shape: tuple[int, ...]
    indices_i64: torch.Tensor
    values_u16: torch.Tensor
    delta_mode: int
    total_numel: int
    host_snapshot_bytes: int = 0

    def payload_bytes(self) -> int:
        return int(self.indices_i64.numel() * 8 + self.values_u16.numel() * 2)


def pack_bf16_sparse_delta(
    name: str, shape: tuple[int, ...], delta_buffers: DeltaBuffers,
    *, delta_mode: int = DELTA_MODE_OVERWRITE_U16,
) -> BF16SparseDelta | None:
    """Pack `DeltaBuffers` into a sparse BF16 delta payload, refusing overflow."""
    if int(delta_mode) not in (DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16):
        raise ValueError(f"Unsupported delta_mode={delta_mode}.")
    count, overflow = delta_buffers.read_count_and_overflow()
    if overflow or count < 0 or count > int(delta_buffers.max_entries):
        raise AnchorFullSyncRequired(f"DeltaBuffers invalid/overflow (count={count}, overflow={overflow}) for {name!r}; full dense sync required.")
    if count == 0:
        return None
    total_n = 1
    for dim in shape:
        total_n *= int(dim)
    return BF16SparseDelta(
        str(name), tuple(int(d) for d in shape),
        delta_buffers.idx_i32[:count].to(dtype=torch.int64).contiguous(),
        delta_buffers.val_u16[:count].contiguous(),
        int(delta_mode), total_n,
    )


def apply_bf16_sparse_delta_inplace(
    dst_weight: torch.Tensor, delta: BF16SparseDelta,
    *, weight_version: int | None = None,
    post_inplace_sync_hooks: Sequence[Callable[[int, Mapping[str, torch.Tensor]], None]] | None = None,
) -> None:
    """Apply `BF16SparseDelta` strictly in-place preserving `dst_weight.data_ptr()`."""
    if dst_weight.dtype != torch.bfloat16 or not dst_weight.is_contiguous():
        raise ValueError("BF16 sparse scatter requires contiguous bfloat16 destination weight.")
    if tuple(int(d) for d in dst_weight.shape) != delta.shape:
        raise ValueError(f"Destination shape {tuple(dst_weight.shape)} != delta shape {delta.shape}.")
    ptr_before = int(dst_weight.data_ptr())
    flat_i16 = dst_weight.view(torch.int16).reshape(-1)
    idx = delta.indices_i64.to(device=dst_weight.device, dtype=torch.int64)
    vals_i16 = delta.values_u16.to(device=dst_weight.device, dtype=torch.uint16).view(torch.int16)
    if delta.delta_mode == DELTA_MODE_XOR_U16:
        flat_i16.index_copy_(0, idx, flat_i16.index_select(0, idx) ^ vals_i16)
    elif delta.delta_mode == DELTA_MODE_OVERWRITE_U16:
        flat_i16.index_copy_(0, idx, vals_i16)
    else:
        raise ValueError(f"Unsupported delta_mode={delta.delta_mode}.")
    if int(dst_weight.data_ptr()) != ptr_before:
        raise RuntimeError("Destination weight data_ptr shifted during in-place BF16 scatter.")
    notify_post_inplace_sync(post_inplace_sync_hooks, weight_version, {delta.name: dst_weight})


def finish_weight_update_versioned(
    engine: Any, weight_version: int, *, last_version: int = -1,
    offload_group_size: int = 0, reload_mode: str | None = None,
) -> dict[str, Any]:
    """Idempotent `finish_weight_update(weight_version=...)` with `F-PT-06` offload guard."""
    if isinstance(weight_version, bool) or not isinstance(weight_version, int) or weight_version < 0:
        raise ValueError(f"weight_version must be a non-negative int, got {weight_version!r}.")
    if int(offload_group_size) != 0:
        raise ValueError(f"F-PT-06 violation: offload_group_size must be 0 for direct sparse reload, got {offload_group_size!r}.")
    eff_mode = os.environ.get("VLLM_RELOAD_MODE", "direct") if reload_mode is None else str(reload_mode)
    if eff_mode != "direct":
        raise ValueError(f"F-PT-06 violation: VLLM_RELOAD_MODE must be 'direct', got {eff_mode!r}.")
    if weight_version <= int(last_version):
        return {"applied": False, "weight_version": int(last_version), "skipped_reason": "stale_or_duplicate"}
    fn = getattr(engine, "finish_weight_update", None)
    if callable(fn):
        fn(weight_version=int(weight_version))
    return {"applied": True, "weight_version": int(weight_version), "reload_mode": eff_mode}


__all__ = [
    "AnchorFullSyncRequired",
    "BF16SparseDelta",
    "FlattenedTensorMetadata",
    "ZipSRFlattenedTensorBucket",
    "ZipSRWeightSync",
    "_UNSAFE_REPACKED_MOE_BACKENDS",
    "apply_bf16_sparse_delta_inplace",
    "compute_layout_signature",
    "default_moe_weight_mapper",
    "finish_weight_update_versioned",
    "pack_bf16_sparse_delta",
    "sr_cast_fp32_to_bf16",
    "validate_sparse_delta_layout",
]
