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
"""Zero-stall double-buffered async DCP checkpointing & `N -> N-k` elastic shrink (`M3.2`)."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn

from ..core.primitives import get_device_module, is_accelerator_tensor, is_dtensor, unwrap_local
from ..core.runtime_hooks import get_dcp_storage_backend, get_logical_shape
from ..core.state_subclass import ZipSRState4Bit
from ..runtime.host_dma import (
    SlabSlot as _SlabSlot,
)
from ..runtime.host_dma import (
    create_device_event,
    create_device_stream,
    safe_pin_memory,
)
from .dcp_io import async_save_adapter, load_adapter
from .dcp_shrink import (
    _WRITER_FDP_KEYS,
    AsyncSaveHandle,
    _DoubleBufferedSlabPool,
    _estimate_tensor_copy_bytes,
    _maybe_ema_swap_backup,
    _param_shard_degree,
    _read_logical_param_tensor,
    _resolve_opt_state_map,
    _subclass_flat_spec,
    _wrap_cpu_mirror_dtensor,
    build_adapter_state_dict,
    estimate_checkpoint_compression_vs_fp32,
    load_adapter_state_dict,
)

logger = logging.getLogger(__name__)


class AsyncZipSRCheckpointAdapter:
    """Zero-stall async DCP checkpoint adapter mitigating H1/H2/H3 hazards."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: Any,
        *,
        ema: Any | None = None,
        num_experts_global: int | None = None,
        world_size: int | None = None,
        thread_count: int = 4,
        single_file_per_rank: bool = True,
        use_pinned_mem: bool = True,
        process_group: Any | None = None,
        storage_backend: Literal["posix", "iouring_fdp"] = "posix",
        fdp_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if storage_backend not in ("posix", "iouring_fdp"):
            raise ValueError(
                f"storage_backend must be 'posix' or 'iouring_fdp', got {storage_backend!r}"
            )
        self.storage_backend: Literal["posix", "iouring_fdp"] = storage_backend
        fkw = dict(fdp_kwargs) if fdp_kwargs is not None else {}
        bad_keys = sorted(set(fkw) - set(_WRITER_FDP_KEYS))
        if bad_keys:
            raise ValueError(
                f"Unknown fdp_kwargs key(s): {bad_keys}; allowed={list(_WRITER_FDP_KEYS)}"
            )
        if "ring_entries" in fkw:
            re_val = fkw["ring_entries"]
            if (
                isinstance(re_val, bool)
                or not isinstance(re_val, int)
                or re_val < 1
                or (re_val & (re_val - 1)) != 0
            ):
                raise ValueError(
                    f"fdp_kwargs['ring_entries'] must be a positive power-of-2 int, got {re_val!r}"
                )
        if "io_alignment_bytes" in fkw:
            ia_val = fkw["io_alignment_bytes"]
            if ia_val != "auto":
                if self.storage_backend == "iouring_fdp":
                    v_fn = get_dcp_storage_backend("iouring_fdp").get("validate_io_alignment")
                    if v_fn is not None:
                        v_fn(ia_val)
        self._fdp_kwargs: dict[str, Any] = fkw
        self.model = model
        self.optimizer = optimizer
        self.ema = ema
        self.num_experts_global = (
            int(num_experts_global) if num_experts_global is not None else None
        )
        if world_size is not None:
            self.world_size = int(world_size)
        elif dist.is_available() and dist.is_initialized():
            self.world_size = int(dist.get_world_size())
        else:
            self.world_size = 1
        self.thread_count = max(1, int(thread_count))
        self.single_file_per_rank = bool(single_file_per_rank)
        self.use_pinned_mem = bool(use_pinned_mem)

        self._ckpt_pg: Any | None = None
        self._owns_ckpt_pg: bool = False
        if process_group is not None:
            self._ckpt_pg = process_group
        elif self.world_size > 1 and dist.is_available() and dist.is_initialized():
            # RT030-13: isolate background DCP collectives from foreground dist.group.WORLD.
            self._ckpt_pg = dist.new_group(backend="gloo")
            self._owns_ckpt_pg = True

        self._pool: _DoubleBufferedSlabPool | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._d2h_streams: dict[tuple[str, int | None], Any] = {}
        self._pending_fences: list[tuple[torch.device, Any]] = []
        self._pre_step_hook_handle: Any | None = None
        self._fence_cb_ref: Any | None = None
        self._last_backend: str | None = None
        self._load_present_opt_names: set[str] | None = None
        self._load_fp32_names: set[str] = set()
        self._load_packed_names: set[str] = set()
        self._closed: bool = False
        try:
            self._pool = _DoubleBufferedSlabPool(use_pinned_mem=self.use_pinned_mem)
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zipsr-async-dcp")
            self._param_names: list[tuple[str, nn.Parameter]] = self._collect_named_params()
            self._param_to_name: dict[int, str] = {id(p): name for name, p in self._param_names}
        except BaseException:
            self.close()
            raise

    def _collect_named_params(self) -> list[tuple[str, nn.Parameter]]:
        out: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()
        for name, p in self.model.named_parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                out.append((str(name), p))
        return out

    def _detect_primary_device(self) -> torch.device:
        for _name, p in self._param_names:
            pl, _from_hw = _read_logical_param_tensor(p, self.optimizer)
            if pl.numel() > 0:
                return pl.device
        return torch.device("cpu")

    def _get_or_create_d2h_stream(self, device: torch.device) -> Any:
        key = (device.type, device.index)
        s = self._d2h_streams.get(key)
        if s is None:
            s = create_device_stream(device)
            self._d2h_streams[key] = s
        return s

    def _clear_pre_step_hook(self) -> None:
        if self._pre_step_hook_handle is not None:
            try:
                self._pre_step_hook_handle.remove()
            except Exception:
                pass
            self._pre_step_hook_handle = None
        old_cb = self._fence_cb_ref
        if old_cb is not None:
            q = getattr(self.optimizer, "_pending_step_fences", None)
            if isinstance(q, list) and old_cb in q:
                q.remove(old_cb)
            base_opt = getattr(self.optimizer, "base_optimizer", None)
            if base_opt is not None and base_opt is not self.optimizer:
                bq = getattr(base_opt, "_pending_step_fences", None)
                if isinstance(bq, list) and old_cb in bq:
                    bq.remove(old_cb)
            self._fence_cb_ref = None

    def _drain_pending_fences(self) -> None:
        if not self._pending_fences:
            return
        pending = list(self._pending_fences)
        first_err: BaseException | None = None
        remaining: list[tuple[torch.device, Any]] = []
        try:
            for dev, ev in pending:
                try:
                    mod = get_device_module(dev)
                    mod.current_stream(dev).wait_event(ev)
                except BaseException as exc:
                    remaining.append((dev, ev))
                    if first_err is None:
                        first_err = exc
            self._pending_fences = remaining
        finally:
            if not self._pending_fences:
                self._clear_pre_step_hook()
        if first_err is not None:
            raise first_err

    def _install_one_shot_step_fence(self, events: list[tuple[torch.device, Any]]) -> None:
        if not events:
            return
        self._pending_fences.extend(events)
        if self._fence_cb_ref is not None:
            return

        def _fence(_opt: Any = None, _args: Any = None, _kwargs: Any = None) -> None:
            self._drain_pending_fences()

        self._fence_cb_ref = _fence
        q = getattr(self.optimizer, "_pending_step_fences", None)
        if isinstance(q, list):
            q.append(_fence)
        base_opt = getattr(self.optimizer, "base_optimizer", None)
        if base_opt is not None and base_opt is not self.optimizer:
            bq = getattr(base_opt, "_pending_step_fences", None)
            if isinstance(bq, list) and _fence not in bq:
                bq.append(_fence)
        if hasattr(self.optimizer, "register_step_pre_hook"):
            self._pre_step_hook_handle = self.optimizer.register_step_pre_hook(_fence)

    def _param_is_moe_grouped(self, p: nn.Parameter) -> bool:
        cache = getattr(self.optimizer, "_param_index_cache", {})
        info = cache.get(id(p))
        if info is not None:
            group = info[0]
            if "is_moe_grouped" in group:
                return bool(group["is_moe_grouped"])
        pl, _ = _read_logical_param_tensor(p, self.optimizer)
        return pl.ndim in (3, 4)

    def _global_shape_for_param(self, p: nn.Parameter) -> tuple[int, ...]:
        sh = tuple(int(d) for d in p.shape)
        if not sh or sh == (0,):
            ls = get_logical_shape(p)
            if ls is not None and tuple(int(d) for d in ls) != (0,):
                return tuple(int(d) for d in ls)
            pl, from_hw = _read_logical_param_tensor(p, self.optimizer)
            if from_hw and pl.numel() > 0:
                return tuple(int(d) for d in pl.shape)
            raise ValueError(f"Parameter has invalid empty sentinel shape {sh} (RT20RC3-01).")
        return sh

    def _collect_copy_leaves(
        self,
        *,
        include_ema: bool = True,
    ) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """Gather all source tensors to size the 4KB-aligned snapshot slab accurately."""
        leaves: list[torch.Tensor] = []
        for _name, p in self._param_names:
            pl, _ = _read_logical_param_tensor(p, self.optimizer)
            leaves.append(pl)
        state_map = _resolve_opt_state_map(self.optimizer)
        for _name, p in self._param_names:
            st = state_map.get(p)
            if not isinstance(st, dict):
                continue
            for k, v in st.items():
                if k in ("ema_grad_norm", "ema_norm_step", "ema_world_size"):
                    continue
                if k == "step":
                    leaves.append(torch.zeros((1,), dtype=torch.int64, device="cpu"))
                    continue
                loc = unwrap_local(v)
                if isinstance(loc, ZipSRState4Bit):
                    leaves.append(loc.codes)
                    leaves.append(loc.scale)
                elif isinstance(loc, torch.Tensor):
                    leaves.append(loc)
        ema_sd: dict[str, Any] = {}
        if include_ema and self.ema is not None:
            self.ema.wait()
            if hasattr(self.ema, "as_dcp_stateful"):
                ema_sd = self.ema.as_dcp_stateful().state_dict()
                for sh_t in ema_sd.get("shadows", {}).values():
                    leaves.append(unwrap_local(sh_t))
                for wb_t in ema_sd.get("window_bufs", {}).values():
                    leaves.append(unwrap_local(wb_t))
        return leaves, ema_sd

    def _stage_tensor_into_slot(
        self,
        src: torch.Tensor,
        slot: _SlabSlot,
        *,
        shape_override: tuple[int, ...] | None = None,
        non_blocking: bool,
        dev_streams: dict[tuple[str, int | None], Any] | None = None,
    ) -> torch.Tensor:
        is_accel = is_accelerator_tensor(src)
        d2h_s = (
            dev_streams.get((src.device.type, src.device.index))
            if (dev_streams is not None and is_accel)
            else None
        )
        if d2h_s is not None:
            with get_device_module(src.device).stream(d2h_s):
                src_contig = src if src.is_contiguous() else src.contiguous()
                target_shape = (
                    tuple(int(d) for d in src_contig.shape)
                    if shape_override is None
                    else shape_override
                )
                dst = slot.alloc_view(src_contig.dtype, target_shape)
                if dst.numel() > 0:
                    src_view = (
                        src_contig.view(target_shape) if shape_override is not None else src_contig
                    )
                    dst.copy_(
                        src_view,
                        non_blocking=bool(
                            non_blocking and slot.pinned and src_contig.device.type == "cuda"
                        ),
                    )
                    if hasattr(src_view, "record_stream"):
                        src_view.record_stream(d2h_s)
            return dst
        src_contig = src if src.is_contiguous() else src.contiguous()
        target_shape = (
            tuple(int(d) for d in src_contig.shape) if shape_override is None else shape_override
        )
        dst = slot.alloc_view(src_contig.dtype, target_shape)
        if dst.numel() > 0:
            src_view = src_contig.view(target_shape) if shape_override is not None else src_contig
            dst.copy_(
                src_view,
                non_blocking=bool(
                    non_blocking and slot.pinned and src_contig.device.type == "cuda"
                ),
            )
        return dst

    def snapshot_to_slot(self) -> tuple[dict[str, Any], _SlabSlot, dict[str, Any]]:
        """Copy model, flattened optimizer states, and deep-copied EMA into an immutable 4KB slab slot."""
        if self._closed:
            raise RuntimeError("AsyncZipSRCheckpointAdapter is closed.")
        t0 = time.perf_counter()
        if self.ema is not None:
            self.ema.wait()  # H3: quiesce background EMA thread before snapshotting.

        primary_dev = self._detect_primary_device()
        leaves, ema_sd = self._collect_copy_leaves(include_ema=True)
        need_bytes = _estimate_tensor_copy_bytes(leaves)
        assert self._pool is not None
        slot = self._pool.acquire(need_bytes, device=primary_dev)

        accel_devs: list[torch.device] = []
        seen_devs: set[tuple[str, int | None]] = set()
        for t in leaves:
            if is_accelerator_tensor(t):
                dk = (t.device.type, t.device.index)
                if dk not in seen_devs:
                    seen_devs.add(dk)
                    accel_devs.append(t.device)
        is_cuda = bool(accel_devs)
        dev_streams: dict[tuple[str, int | None], Any] = {}
        for dev in accel_devs:
            mod = get_device_module(dev)
            cur_stream = mod.current_stream(dev)
            d2h_stream = self._get_or_create_d2h_stream(dev)
            d2h_stream.wait_stream(cur_stream)
            dev_streams[(dev.type, dev.index)] = d2h_stream

        flattened_subclass_count = 0
        ema_copied = 0
        params_out: dict[str, torch.Tensor] = {}
        opt_out: dict[str, dict[str, Any]] = {}
        meta_out: dict[str, dict[str, Any]] = {}
        philox_rounds = int(getattr(self.optimizer, "philox_rounds", 7))
        m_codebook = str(getattr(getattr(self.optimizer, "base_optimizer", self.optimizer), "m_codebook", "nf4"))  # fmt: skip
        state_map = _resolve_opt_state_map(self.optimizer)

        for name, p in self._param_names:
            ema_bk = _maybe_ema_swap_backup(self.ema, name)
            if ema_bk is not None:
                pl, from_hw = ema_bk, True
            else:
                pl, from_hw = _read_logical_param_tensor(p, self.optimizer)
            g_shape = self._global_shape_for_param(p)
            is_moe = self._param_is_moe_grouped(p)
            p_is_accel = (not from_hw) and is_accelerator_tensor(pl)
            p_cpu = self._stage_tensor_into_slot(
                pl, slot, non_blocking=p_is_accel, dev_streams=dev_streams
            )
            params_out[name] = _wrap_cpu_mirror_dtensor(p_cpu, p, global_shape=g_shape)

            p_meta: dict[str, Any] = {
                "param_shape": g_shape,
                "is_moe_grouped": bool(is_moe),
                "num_experts_global": (
                    self.num_experts_global
                    if (is_moe and self.num_experts_global is not None)
                    else (int(g_shape[0]) if is_moe else 0)
                ),
                "ema_grad_norm": None,
                "ema_norm_step": None,
                "ema_world_size": int(self.world_size),
                "ema_shard_degree": int(_param_shard_degree(p)),
                "step_is_tensor": False,
                "philox_rounds": philox_rounds,
                "m_codebook": m_codebook,
                "subclasses": {},
            }
            st = state_map.get(p)
            if isinstance(st, dict) and st:
                entry: dict[str, Any] = {}
                for k, v in st.items():
                    if k == "ema_grad_norm":
                        p_meta["ema_grad_norm"] = float(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "ema_norm_step":
                        p_meta["ema_norm_step"] = int(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "ema_world_size":
                        p_meta["ema_world_size"] = int(
                            unwrap_local(v).item() if isinstance(v, torch.Tensor) else v
                        )
                        continue
                    if k == "step":
                        # RT030-14: always emit 1-elem int64 CPU tensor for capturable <-> non-capturable parity.
                        step_val = int(unwrap_local(v).item() if isinstance(v, torch.Tensor) else v)
                        p_meta["step_is_tensor"] = isinstance(v, torch.Tensor)
                        s_dst = slot.alloc_view(torch.int64, (1,))
                        s_dst.fill_(step_val)
                        entry["step"] = s_dst
                        continue
                    loc = unwrap_local(v)
                    if isinstance(loc, ZipSRState4Bit):
                        flattened_subclass_count += 1
                        ref_t = v if is_dtensor(v) else p
                        loc_shape = tuple(int(d) for d in loc._shape)
                        c_loc_sh, s_loc_sh, c_glob_sh, s_glob_sh, flat_pls = _subclass_flat_spec(
                            ref_t, loc_shape, g_shape, loc.block_size
                        )
                        c_cpu = self._stage_tensor_into_slot(
                            loc.codes,
                            slot,
                            shape_override=c_loc_sh,
                            non_blocking=is_cuda,
                            dev_streams=dev_streams,
                        )
                        s_cpu = self._stage_tensor_into_slot(
                            loc.scale,
                            slot,
                            shape_override=s_loc_sh,
                            non_blocking=is_cuda,
                            dev_streams=dev_streams,
                        )
                        entry[f"{k}__codes"] = _wrap_cpu_mirror_dtensor(
                            c_cpu, ref_t, global_shape=c_glob_sh, placements=flat_pls
                        )
                        entry[f"{k}__scale"] = _wrap_cpu_mirror_dtensor(
                            s_cpu, ref_t, global_shape=s_glob_sh, placements=flat_pls
                        )
                        p_meta["subclasses"][k] = {
                            "kind": str(loc.kind),
                            "block_size": int(loc.block_size),
                            "param_shape": g_shape,
                            "dtype": str(loc.dtype).replace("torch.", ""),
                            "is_moe_grouped": bool(is_moe),
                            "num_experts_global": p_meta["num_experts_global"],
                            "ema_world_size": int(self.world_size),
                            "philox_rounds": philox_rounds,
                        }
                    elif isinstance(loc, torch.Tensor):
                        t_cpu = self._stage_tensor_into_slot(
                            loc, slot, non_blocking=is_cuda, dev_streams=dev_streams
                        )
                        ref_t = v if is_dtensor(v) else p
                        if k in ("expert_steps", "expert_log_decay_acc"):
                            e_glob = int(p_meta["num_experts_global"] or loc.shape[0])
                            if is_dtensor(p):
                                from torch.distributed.tensor import Shard

                                t_pls = (
                                    tuple(getattr(v, "placements", ()))
                                    if is_dtensor(v)
                                    else (Shard(0),)
                                )
                                entry[k] = _wrap_cpu_mirror_dtensor(
                                    t_cpu, ref_t, global_shape=(e_glob,), placements=t_pls
                                )
                            else:
                                entry[k] = t_cpu
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale", "kahan_i8")
                            and is_moe
                            and is_dtensor(p)
                        ):
                            e_glob = int(p_meta["num_experts_global"] or g_shape[0])
                            g_st_sh = (e_glob,) + tuple(int(d) for d in loc.shape[1:])
                            entry[k] = _wrap_cpu_mirror_dtensor(t_cpu, ref_t, global_shape=g_st_sh)
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale")
                            and not is_moe
                            and is_dtensor(p)
                        ):
                            blk_sz = int(getattr(self.optimizer, "block_size", 128))
                            c_ls, s_ls, c_gs, s_gs, flat_pls = _subclass_flat_spec(
                                ref_t, tuple(int(d) for d in pl.shape), g_shape, blk_sz
                            )
                            tgt_ls, tgt_gs = (c_ls, c_gs) if k in ("m_q", "v_q") else (s_ls, s_gs)
                            entry[k] = _wrap_cpu_mirror_dtensor(
                                t_cpu.view(tgt_ls), ref_t, global_shape=tgt_gs, placements=flat_pls
                            )
                        elif (
                            k in ("m_q", "m_scale", "v_q", "v_scale")
                            and not is_moe
                            and not is_dtensor(p)
                            and pl.ndim >= 2
                            and int(pl.shape[-1]) % int(getattr(self.optimizer, "block_size", 128))
                            == 0
                        ):
                            blk_sz = int(getattr(self.optimizer, "block_size", 128))
                            tgt_ls = pl.shape[:-1] + (
                                int(pl.shape[-1]) // 2
                                if k in ("m_q", "v_q")
                                else int(pl.shape[-1]) // blk_sz,
                            )
                            entry[k] = t_cpu.view(tgt_ls)
                        elif (
                            is_dtensor(ref_t)
                            and tuple(ref_t.shape) == tuple(g_shape)
                            and loc.ndim == len(g_shape)
                        ):
                            entry[k] = _wrap_cpu_mirror_dtensor(t_cpu, ref_t, global_shape=g_shape)
                        else:
                            entry[k] = t_cpu
                opt_out[name] = entry
            meta_out[name] = p_meta

        ema_out: dict[str, Any] = {}
        if ema_sd:
            shadows_snap: dict[str, torch.Tensor] = {}
            for e_name, sh_t in ema_sd.get("shadows", {}).items():
                sh_cpu = self._stage_tensor_into_slot(unwrap_local(sh_t), slot, non_blocking=False)
                shadows_snap[e_name] = _wrap_cpu_mirror_dtensor(sh_cpu, sh_t)
                ema_copied += 1
            windows_snap: dict[str, torch.Tensor] = {}
            for e_name, wb_t in ema_sd.get("window_bufs", {}).items():
                wb_cpu = self._stage_tensor_into_slot(unwrap_local(wb_t), slot, non_blocking=False)
                windows_snap[e_name] = _wrap_cpu_mirror_dtensor(wb_cpu, wb_t)
                ema_copied += 1
            ema_out = {k: v for k, v in ema_sd.items() if k not in ("shadows", "window_bufs")}
            ema_out["shadows"] = shadows_snap
            ema_out["window_bufs"] = windows_snap

        recorded_fences: list[tuple[torch.device, Any]] = []
        for dev in accel_devs:
            mod = get_device_module(dev)
            d2h_s = dev_streams[(dev.type, dev.index)]
            ev_stage = create_device_event(dev)
            ev_stage.record(d2h_s)
            slot.events.append(ev_stage)
            slot.event = ev_stage
            recorded_fences.append((dev, ev_stage))
        if recorded_fences:
            self._install_one_shot_step_fence(recorded_fences)

        stage_ms = (time.perf_counter() - t0) * 1000.0
        snapshot: dict[str, Any] = {
            "params": params_out,
            "opt_state": opt_out,
            "meta": meta_out,
            "ema": ema_out,
            "world_size": int(self.world_size),
        }
        telemetry = {
            "stage_ms": stage_ms,
            "snapshot_bytes": int(slot.cursor),
            "slot_id": int(slot.slot_id),
            "pinned": bool(slot.pinned),
            "ema_copied": int(ema_copied),
            "flattened_subclass_count": int(flattened_subclass_count),
        }
        return snapshot, slot, telemetry

    def _ensure_opt_state_initialized(self) -> None:
        base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
        init_fn = getattr(base_opt, "_init_param_state", None)
        use_fp32_fn = getattr(base_opt, "_should_use_fp32_state", None)
        idx_cache = getattr(base_opt, "_param_index_cache", {})
        if not callable(init_fn) or not callable(use_fp32_fn):
            return
        if not idx_cache and hasattr(base_opt, "_rebuild_param_index_cache"):
            base_opt._rebuild_param_index_cache()
            idx_cache = getattr(base_opt, "_param_index_cache", {})
        state_map = _resolve_opt_state_map(self.optimizer)
        is_host_offload = isinstance(getattr(self.optimizer, "host_state", None), dict)
        use_pin = bool(getattr(self.optimizer, "use_pin_memory", False))
        hw_map = getattr(self.optimizer, "host_weights", None)
        present_names = self._load_present_opt_names
        for name, p in self._param_names:
            if present_names is not None and name not in present_names:
                continue
            if p in state_map and len(state_map[p]) > 0:
                continue
            info = idx_cache.get(id(p))
            if info is None:
                continue
            group = info[0]
            init_ref = (
                hw_map[p]
                if (unwrap_local(p).numel() == 0 and isinstance(hw_map, dict) and p in hw_map)
                else p
            )
            init_ref_loc = unwrap_local(init_ref)
            if is_host_offload and init_ref_loc.device.type != "cpu":
                init_arg: Any = torch.empty(
                    init_ref_loc.shape, dtype=init_ref_loc.dtype, device="cpu"
                )
                cap = False
            else:
                init_arg = init_ref
                cap = bool(group.get("capturable", getattr(base_opt, "capturable", False)))
            if name in self._load_fp32_names:
                use_fp32 = True
            elif name in self._load_packed_names:
                use_fp32 = False
            else:
                use_fp32 = bool(use_fp32_fn(init_arg, group))
            new_st = init_fn(init_arg, group, use_fp32_state=use_fp32, capturable=cap)
            if is_host_offload and use_pin:
                for sk, sv in list(new_st.items()):
                    if isinstance(sv, ZipSRState4Bit):
                        new_st[sk] = ZipSRState4Bit(
                            safe_pin_memory(sv.codes, device=init_ref_loc.device, enabled=True),
                            safe_pin_memory(sv.scale, device=init_ref_loc.device, enabled=True),
                            kind=sv.kind,
                            shape=sv._shape,
                            block_size=sv.block_size,
                            dtype=sv.dtype,
                        )
                    elif isinstance(sv, torch.Tensor) and sv.device.type == "cpu":
                        new_st[sk] = safe_pin_memory(sv, device=init_ref_loc.device, enabled=True)
            state_map[p] = new_st

    def state_dict(self) -> dict[str, Any]:
        """`Stateful` protocol returning destination templates for `dcp.load` / `dcp.save`."""
        return build_adapter_state_dict(self)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load a plain-tensor DCP state dictionary with elastic `N -> N-k` shrink support."""
        load_adapter_state_dict(self, state_dict)

    def async_save(
        self,
        checkpoint_id: str | Path,
        *,
        executor_mode: str = "thread",
        extra_state: dict[str, Any] | None = None,
        planner: Any | None = None,
        storage_writer: Any | None = None,
        process_group: Any | None = None,
    ) -> AsyncSaveHandle:
        """Snapshot to an immutable 4KB slab slot and write via DCP asynchronously."""
        return async_save_adapter(
            self,
            checkpoint_id,
            executor_mode=executor_mode,
            extra_state=extra_state,
            planner=planner,
            storage_writer=storage_writer,
            process_group=process_group,
        )

    def load(
        self,
        checkpoint_id: str | Path,
        *,
        storage_reader: Any | None = None,
        no_dist: bool = False,
        process_group: Any | None = None,
    ) -> None:
        """Load checkpoint via `dcp.load` into `self` with lossless `N -> N-k` resharding."""
        load_adapter(
            self,
            checkpoint_id,
            storage_reader=storage_reader,
            no_dist=no_dist,
            process_group=process_group,
        )

    def wait_all(self) -> None:
        if self._pool is not None:
            self._pool.wait_all()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_err: BaseException | None = None
        try:
            if self._pool is not None:
                self._pool.close()
        except BaseException as exc:
            first_err = exc
        finally:
            try:
                self._clear_pre_step_hook()
                self._pending_fences.clear()
                self._d2h_streams.clear()
            finally:
                try:
                    if self._executor is not None:
                        self._executor.shutdown(wait=True)
                        self._executor = None
                finally:
                    if (
                        self._owns_ckpt_pg
                        and self._ckpt_pg is not None
                        and dist.is_available()
                        and dist.is_initialized()
                    ):
                        try:
                            dist.destroy_process_group(self._ckpt_pg)
                        except Exception:
                            pass
                    self._ckpt_pg = None
                    self._owns_ckpt_pg = False
        if first_err is not None:
            raise first_err

    def __enter__(self) -> AsyncZipSRCheckpointAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()


__all__ = [
    "AsyncSaveHandle",
    "AsyncZipSRCheckpointAdapter",
    "estimate_checkpoint_compression_vs_fp32",
]
