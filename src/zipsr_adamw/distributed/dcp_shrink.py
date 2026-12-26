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
"""Double-buffered slab pool, DTensor mirror helpers, compression stats, and DCP state-dict codec."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import torch
import torch.nn as nn

from ..core.primitives import (
    contiguous_stride,
    cpu_mirror_mesh,
    is_dtensor,
    unwrap_local,
)
from ..core.state_subclass import ZipSRState4Bit, wrap_local_state_for_dtensor
from ..runtime.host_dma import (
    SLAB_ALIGNMENT_BYTES,
    PinnedSlabArena,
    safe_pin_memory,
)
from ..runtime.host_dma import SlabSlot as _SlabSlot
from ..runtime.host_dma import align_up as _align_up
from ..runtime.host_dma import is_rocm_build as _is_rocm_build

logger = logging.getLogger(__name__)

_READER_FDP_KEYS: tuple[str, ...] = (
    "prefer_iouring",
    "prefer_odirect",
    "chunk_bytes",
    "ring_entries",
    "io_alignment_bytes",
)
_WRITER_FDP_KEYS: tuple[str, ...] = (
    "prefer_iouring",
    "prefer_odirect",
    "chunk_bytes",
    "staging_buffer_bytes",
    "ring_entries",
    "io_alignment_bytes",
)


def _wrap_cpu_mirror_dtensor(
    local_cpu: torch.Tensor,
    ref_tensor: torch.Tensor,
    *,
    global_shape: tuple[int, ...] | None = None,
    placements: Any = None,
) -> torch.Tensor:
    mesh = getattr(ref_tensor, "device_mesh", None)
    pls = getattr(ref_tensor, "placements", None) if placements is None else placements
    if mesh is None or pls is None:
        return local_cpu
    cpu_mesh = cpu_mirror_mesh(mesh)
    if cpu_mesh is None:
        return local_cpu
    from torch.distributed.tensor import DTensor

    g_shape = tuple(int(s) for s in (ref_tensor.shape if global_shape is None else global_shape))
    return DTensor.from_local(
        local_cpu,
        device_mesh=cpu_mesh,
        placements=pls,
        run_check=False,
        shape=torch.Size(g_shape),
        stride=contiguous_stride(g_shape),
    )


def _is_sharded_dim0(ref_tensor: torch.Tensor) -> bool:
    if not is_dtensor(ref_tensor):
        return False
    return any(
        type(pl).__name__ == "Shard" and int(pl.dim) == 0
        for pl in getattr(ref_tensor, "placements", ())
    )


def _param_shard_degree(p: torch.Tensor) -> int:
    """Return product of mesh sizes over `Shard` axes (1 for plain/replicated tensors)."""
    if not is_dtensor(p):
        return 1
    mesh = getattr(p, "device_mesh", None)
    pls = tuple(getattr(p, "placements", ()))
    if mesh is None or not pls:
        return 1
    deg = 1
    for ax, pl in enumerate(pls):
        if type(pl).__name__ == "Shard":
            try:
                deg *= int(mesh.size(ax))
            except Exception:
                pass
    return max(1, deg)


def _read_logical_param_tensor(p: nn.Parameter, optimizer: Any) -> tuple[torch.Tensor, bool]:
    """Return `(tensor, from_host_weights)` resolving `(0,)` dual/layer-paged params."""
    pl = unwrap_local(p)
    if pl.numel() > 0:
        return pl, False
    hw_map = getattr(optimizer, "host_weights", None)
    if isinstance(hw_map, dict):
        hw = hw_map.get(p)
        if isinstance(hw, torch.Tensor) and hw.numel() > 0:
            return unwrap_local(hw), True
    return pl, False


def _resolve_opt_state_map(optimizer: Any) -> dict[Any, Any]:
    """Return authoritative optimizer state dict (`host_state` for offload/pager wrappers)."""
    hs = getattr(optimizer, "host_state", None)
    if isinstance(hs, dict):
        return hs
    st = getattr(optimizer, "state", None)
    return st if isinstance(st, dict) else {}


def _maybe_ema_swap_backup(ema: Any, name: str) -> torch.Tensor | None:
    """Return live pre-eval weight backup when saving inside `ema.swap_for_eval()` (`RT021-08`)."""
    if ema is not None and int(getattr(ema, "_swapped_depth", 0)) > 0:
        bks = getattr(ema, "_active_swap_backups", None)
        if isinstance(bks, dict) and name in bks:
            return bks[name]
    return None


def _subclass_flat_spec(
    ref_t: torch.Tensor,
    loc_shape: tuple[int, ...],
    g_shape: tuple[int, ...],
    block_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], Any]:
    """Compute consistent `(c_loc_sh, s_loc_sh, c_glob_sh, s_glob_sh, placements)` for DCP.

    Preserves 2D/ND trailing-block-aligned shapes and original `Shard(dim)` placements (e.g.
    TP `Shard(1)` `(R, C_loc // 2)` / `(R, C_loc // 128)`) so `N -> N-k` and `N -> 1` resharding
    never scrambles 4-bit moments (`RT021-02`).
    """
    pls = getattr(ref_t, "placements", None)
    if not is_dtensor(ref_t) or not pls:
        row_ok = len(loc_shape) >= 2 and (math.prod(loc_shape[1:]) % block_size == 0)
        c_l, s_l = _flat_codes_scale_shapes(loc_shape, block_size, require_row_aligned=False)
        c_g, s_g = _flat_codes_scale_shapes(g_shape, block_size, require_row_aligned=False)
        if row_ok and len(g_shape) >= 2 and (math.prod(g_shape[1:]) % block_size == 0):
            return c_l, s_l, c_g, s_g, pls
        l_tot = math.prod(loc_shape) if loc_shape else 0
        g_tot = math.prod(g_shape) if g_shape else 0
        return (l_tot // 2,), (l_tot // block_size,), (g_tot // 2,), (g_tot // block_size,), pls

    shard_dims = [int(pl.dim) for pl in pls if type(pl).__name__ == "Shard"]
    has_non0_shard = any(d != 0 for d in shard_dims)
    req_row0 = 0 in shard_dims and not has_non0_shard
    if req_row0:
        c_l, s_l = _flat_codes_scale_shapes(loc_shape, block_size, require_row_aligned=True)
        c_g, s_g = _flat_codes_scale_shapes(g_shape, block_size, require_row_aligned=True)
        return c_l, s_l, c_g, s_g, pls

    # Non-dim0 shard (e.g. TP Shard(1)): preserve ND shape and original placement without remapping to Shard(0).
    if (
        len(loc_shape) >= 2
        and len(loc_shape) == len(g_shape)
        and int(loc_shape[-1]) % block_size == 0
        and int(g_shape[-1]) % block_size == 0
    ):
        c_l = loc_shape[:-1] + (int(loc_shape[-1]) // 2,)
        s_l = loc_shape[:-1] + (int(loc_shape[-1]) // block_size,)
        c_g = g_shape[:-1] + (int(g_shape[-1]) // 2,)
        s_g = g_shape[:-1] + (int(g_shape[-1]) // block_size,)
        return c_l, s_l, c_g, s_g, pls
    raise ValueError(
        f"TP/non-dim0 Shard 4-bit state requires ND tensor with local and global trailing dim "
        f"divisible by block_size={block_size}, got loc_shape={loc_shape}, g_shape={g_shape}, "
        f"placements={pls!r}."
    )


def _flat_codes_scale_shapes(
    logical_shape: tuple[int, ...],
    block_size: int,
    *,
    require_row_aligned: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return row-aligned `(codes_shape, scale_shape)` for lossless `Shard(0)` DCP resharding."""
    if not logical_shape:
        return (0,), (0,)
    row0 = int(logical_shape[0])
    row_stride = math.prod(int(d) for d in logical_shape[1:]) if len(logical_shape) > 1 else 1
    if len(logical_shape) >= 2 and row_stride % block_size == 0:
        return (row0, row_stride // 2), (row0, row_stride // block_size)
    if require_row_aligned:
        raise ValueError(
            f"Lossless Shard(0) elastic resharding requires trailing row width divisible by "
            f"block_size={block_size}, got logical_shape={logical_shape} (row_stride={row_stride})."
        )
    total = row0 * row_stride
    return (total // 2,), (total // block_size,)


class _DoubleBufferedSlabPool(PinnedSlabArena):
    """Two-slot 4096-byte aligned host snapshot pool backed by `PinnedSlabArena`."""

    def __init__(self, *, use_pinned_mem: bool = True) -> None:
        super().__init__(num_slabs=2, use_pinned_mem=use_pinned_mem, owner="async_dcp")
        self._cursor: int = 0
        self.slots: tuple[_SlabSlot, _SlabSlot] = (_SlabSlot(slot_id=0), _SlabSlot(slot_id=1))

    def acquire(self, needed_bytes: int, *, device: torch.device) -> _SlabSlot:  # type: ignore[override]
        slot = self.slots[self._cursor]
        self._cursor = 1 - self._cursor
        if slot.future is not None:
            fut = slot.future
            slot.future = None
            fut.result()
        slot.wait_and_drain()
        use_pin = self.use_pinned_mem and device.type == "cuda" and not _is_rocm_build()
        slot.ensure_capacity(needed_bytes, device=device, use_pin=use_pin)
        slot.reset_cursor()
        return slot

    def wait_all(self) -> None:
        first_err: BaseException | None = None
        for slot in self.slots:
            if slot.future is not None:
                fut = slot.future
                slot.future = None
                try:
                    fut.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            slot.wait_and_drain()
        if first_err is not None:
            raise first_err

    def close(self) -> None:
        try:
            self.wait_all()
        finally:
            for slot in self.slots:
                slot.release()
            super().close()


class AsyncSaveHandle:
    """Handle returned by `AsyncZipSRCheckpointAdapter.async_save(...)`."""

    def __init__(
        self,
        future: Future[Any],
        slot: _SlabSlot,
        *,
        backend: str,
        telemetry: dict[str, Any],
    ) -> None:
        self._future = future
        self._slot = slot
        self.backend = backend
        self.slot_id = slot.slot_id
        self.telemetry = dict(telemetry)

    def done(self) -> bool:
        return self._future.done()

    def result(self, timeout: float | None = None) -> Any:
        out = self._future.result(timeout=timeout)
        if self._slot.future is self._future:
            self._slot.future = None
        return out


class _PreStagedAsyncStager:
    """`AsyncStager` shim returning an already-snapshotted immutable dict (bypasses `DefaultStager`)."""

    def __init__(
        self,
        snapshot: dict[str, Any],
        event: Any = None,
        wait_executor: ThreadPoolExecutor | None = None,
        *,
        events: list[Any] | tuple[Any, ...] | None = None,
    ) -> None:
        self._snapshot = snapshot
        if events is not None:
            self._events: list[Any] = [ev for ev in events if ev is not None]
        elif event is not None:
            self._events = [event]
        else:
            self._events = []
        self._event = self._events[-1] if self._events else None
        self._wait_executor = wait_executor
        self._synchronize_after_execute = False

    @property
    def should_synchronize_after_execute(self) -> bool:
        return self._synchronize_after_execute

    def _sync_all_events(self) -> None:
        for ev in self._events:
            ev.synchronize()

    def stage(self, state_dict: dict[str, Any], **kwargs: Any) -> Future[dict[str, Any]]:
        del state_dict, kwargs
        if self._events and self._wait_executor is not None:
            evs = list(self._events)
            snap = self._snapshot

            def _wait_and_return() -> dict[str, Any]:
                for ev in evs:
                    ev.synchronize()
                return snap

            return self._wait_executor.submit(_wait_and_return)
        if self._events:
            self._sync_all_events()
        fut: Future[dict[str, Any]] = Future()
        fut.set_result(self._snapshot)
        return fut

    def stage_data(self, state_dict: dict[str, Any]) -> Future[dict[str, Any]]:
        return self.stage(state_dict)

    def synchronize_staging(self) -> None:
        if self._events:
            self._sync_all_events()

    def close(self) -> None:
        self._events = []
        self._event = None


def estimate_checkpoint_compression_vs_fp32(
    model: nn.Module,
    optimizer: Any,
) -> tuple[int, int, float]:
    """Return `(zipsr_bytes, fp32_adamw_bytes, ratio)` against the `12.0 B/p` FP32 AdamW baseline."""
    zipsr_param_bytes = 0
    total_params = 0
    seen_p: set[int] = set()
    for p in model.parameters():
        if id(p) in seen_p:
            continue
        seen_p.add(id(p))
        pl = unwrap_local(p)
        total_params += int(pl.numel())
        zipsr_param_bytes += int(pl.numel() * pl.element_size())

    zipsr_state_bytes = 0
    state_map = getattr(optimizer, "state", {})
    for st in state_map.values():
        if not isinstance(st, dict):
            continue
        for k, v in st.items():
            if k in ("step", "ema_grad_norm", "ema_norm_step", "ema_world_size"):
                continue
            loc = unwrap_local(v)
            if isinstance(loc, ZipSRState4Bit):
                zipsr_state_bytes += int(loc.codes.numel() * loc.codes.element_size())
                zipsr_state_bytes += int(loc.scale.numel() * loc.scale.element_size())
            elif isinstance(loc, torch.Tensor):
                zipsr_state_bytes += int(loc.numel() * loc.element_size())

    zipsr_bytes = zipsr_param_bytes + zipsr_state_bytes
    fp32_adamw_bytes = total_params * 12
    ratio = float(fp32_adamw_bytes) / float(max(zipsr_bytes, 1))
    return int(zipsr_bytes), int(fp32_adamw_bytes), ratio


def _estimate_tensor_copy_bytes(tensors: Iterable[torch.Tensor]) -> int:
    total = 0
    for t in tensors:
        nbytes = int(t.numel() * t.element_size())
        total += _align_up(max(nbytes, 0), 16) or 16
    return max(total, SLAB_ALIGNMENT_BYTES)


def _tensor_nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def build_adapter_state_dict(self) -> dict[str, Any]:
    """`Stateful` protocol returning destination templates for `dcp.load` / `dcp.save`."""
    self._ensure_opt_state_initialized()
    params_out: dict[str, torch.Tensor] = {}
    opt_out: dict[str, dict[str, Any]] = {}
    meta_out: dict[str, dict[str, Any]] = {}
    philox_rounds = int(getattr(self.optimizer, "philox_rounds", 7))
    m_codebook = str(getattr(getattr(self.optimizer, "base_optimizer", self.optimizer), "m_codebook", "nf4"))  # fmt: skip
    state_map = _resolve_opt_state_map(self.optimizer)
    present_names = self._load_present_opt_names

    for name, p in self._param_names:
        ema_bk = _maybe_ema_swap_backup(self.ema, name)
        if ema_bk is not None:
            pl, _from_hw = ema_bk, True
        else:
            pl, _from_hw = _read_logical_param_tensor(p, self.optimizer)
        g_shape = self._global_shape_for_param(p)
        is_moe = self._param_is_moe_grouped(p)
        params_out[name] = (
            _wrap_cpu_mirror_dtensor(pl.detach().to(device="cpu").clone(), p, global_shape=g_shape)
            if is_dtensor(p)
            else pl.detach().to(device="cpu").clone()
        )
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
        st = state_map.get(p) if (present_names is None or name in present_names) else None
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
                    step_val = int(unwrap_local(v).item() if isinstance(v, torch.Tensor) else v)
                    p_meta["step_is_tensor"] = isinstance(v, torch.Tensor)
                    entry["step"] = torch.tensor([step_val], dtype=torch.int64, device="cpu")
                    continue
                loc = unwrap_local(v)
                if isinstance(loc, ZipSRState4Bit):
                    ref_t = v if is_dtensor(v) else p
                    loc_shape = tuple(int(d) for d in loc._shape)
                    c_loc_sh, s_loc_sh, c_glob_sh, s_glob_sh, flat_pls = _subclass_flat_spec(
                        ref_t, loc_shape, g_shape, loc.block_size
                    )
                    c_dst = loc.codes.detach().to(device="cpu").contiguous().view(c_loc_sh).clone()
                    s_dst = loc.scale.detach().to(device="cpu").contiguous().view(s_loc_sh).clone()
                    entry[f"{k}__codes"] = _wrap_cpu_mirror_dtensor(
                        c_dst, ref_t, global_shape=c_glob_sh, placements=flat_pls
                    )
                    entry[f"{k}__scale"] = _wrap_cpu_mirror_dtensor(
                        s_dst, ref_t, global_shape=s_glob_sh, placements=flat_pls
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
                    t_dst = loc.detach().to(device="cpu").clone()
                    ref_t = v if is_dtensor(v) else p
                    if k in ("expert_steps", "expert_log_decay_acc") and is_dtensor(p):
                        from torch.distributed.tensor import Shard

                        e_glob = int(p_meta["num_experts_global"] or loc.shape[0])
                        t_pls = (
                            tuple(getattr(v, "placements", ())) if is_dtensor(v) else (Shard(0),)
                        )
                        entry[k] = _wrap_cpu_mirror_dtensor(
                            t_dst, ref_t, global_shape=(e_glob,), placements=t_pls
                        )
                    elif (
                        k in ("m_q", "m_scale", "v_q", "v_scale", "kahan_i8")
                        and is_moe
                        and is_dtensor(p)
                    ):
                        e_glob = int(p_meta["num_experts_global"] or g_shape[0])
                        g_st_sh = (e_glob,) + tuple(int(d) for d in loc.shape[1:])
                        entry[k] = _wrap_cpu_mirror_dtensor(t_dst, ref_t, global_shape=g_st_sh)
                    elif k in ("m_q", "m_scale", "v_q", "v_scale") and not is_moe and is_dtensor(p):
                        blk_sz = int(getattr(self.optimizer, "block_size", 128))
                        c_ls, s_ls, c_gs, s_gs, flat_pls = _subclass_flat_spec(
                            ref_t, tuple(int(d) for d in pl.shape), g_shape, blk_sz
                        )
                        tgt_ls, tgt_gs = (c_ls, c_gs) if k in ("m_q", "v_q") else (s_ls, s_gs)
                        entry[k] = _wrap_cpu_mirror_dtensor(
                            t_dst.view(tgt_ls), ref_t, global_shape=tgt_gs, placements=flat_pls
                        )
                    elif (
                        k in ("m_q", "m_scale", "v_q", "v_scale")
                        and not is_moe
                        and not is_dtensor(p)
                        and pl.ndim >= 2
                        and int(pl.shape[-1]) % int(getattr(self.optimizer, "block_size", 128)) == 0
                    ):
                        blk_sz = int(getattr(self.optimizer, "block_size", 128))
                        tgt_ls = pl.shape[:-1] + (
                            int(pl.shape[-1]) // 2
                            if k in ("m_q", "v_q")
                            else int(pl.shape[-1]) // blk_sz,
                        )
                        entry[k] = t_dst.view(tgt_ls)
                    elif (
                        is_dtensor(ref_t)
                        and tuple(ref_t.shape) == tuple(g_shape)
                        and loc.ndim == len(g_shape)
                    ):
                        entry[k] = _wrap_cpu_mirror_dtensor(t_dst, ref_t, global_shape=g_shape)
                    else:
                        entry[k] = t_dst
            opt_out[name] = entry
        meta_out[name] = p_meta

    ema_out = (
        self.ema.as_dcp_stateful().state_dict()
        if (self.ema is not None and hasattr(self.ema, "as_dcp_stateful"))
        else {}
    )
    return {
        "params": params_out,
        "opt_state": opt_out,
        "meta": meta_out,
        "ema": ema_out,
        "world_size": int(self.world_size),
    }


def load_adapter_state_dict(self, state_dict: dict[str, Any]) -> None:
    """Reconstruct live weights, `ZipSRState4Bit` subclasses, MoE states, and EMA from DCP."""
    saved_ws = int(state_dict.get("world_size", self.world_size))
    params_in = state_dict.get("params", {})
    opt_in = state_dict.get("opt_state", {})
    meta_in = state_dict.get("meta", {})
    base_opt = getattr(self.optimizer, "base_optimizer", self.optimizer)
    state_map = _resolve_opt_state_map(self.optimizer)
    idx_cache = getattr(base_opt, "_param_index_cache", {})
    hw_map = getattr(self.optimizer, "host_weights", None)
    live_cb = str(getattr(base_opt, "m_codebook", "nf4"))
    for _nm, _pm in meta_in.items():
        if not isinstance(_pm, dict):
            continue
        _saved_cb = str(_pm.get("m_codebook", "nf4"))
        if _saved_cb != live_cb:
            raise ValueError(
                f"AsyncDCP m_codebook mismatch on {_nm!r}: checkpoint={_saved_cb!r} vs optimizer={live_cb!r}"
            )
        for _sk, _sm in (_pm.get("subclasses") or {}).items():
            if _sk == "m_q" and isinstance(_sm, dict):
                _skind = str(_sm.get("kind", "nf4"))
                if _skind != live_cb:
                    raise ValueError(
                        f"AsyncDCP subclass kind mismatch on {_nm!r}[{_sk}]: checkpoint={_skind!r} vs optimizer={live_cb!r}"
                    )
    lru_cleared = False

    with torch.no_grad():
        for name, p in self._param_names:
            pl_live = unwrap_local(p)
            if name in params_in:
                src_p = unwrap_local(params_in[name])
                if pl_live.numel() == 0 and isinstance(hw_map, dict) and p in hw_map:
                    hw_dst = unwrap_local(hw_map[p])
                    hw_dst.copy_(src_p.to(device=hw_dst.device, dtype=hw_dst.dtype))
                    if not lru_cleared:
                        for opt_obj in (self.optimizer, base_opt):
                            lru = (
                                getattr(opt_obj, "_lru_cache", None)
                                if opt_obj is not None
                                else None
                            )
                            if lru is not None and hasattr(lru, "clear"):
                                lru.clear()
                        lru_cleared = True
                else:
                    pl_live.copy_(src_p.to(device=pl_live.device, dtype=pl_live.dtype))
                    if not lru_cleared:
                        for opt_obj in (self.optimizer, base_opt):
                            lru = (
                                getattr(opt_obj, "_lru_cache", None)
                                if opt_obj is not None
                                else None
                            )
                            if lru is not None and hasattr(lru, "clear"):
                                lru.clear()
                        lru_cleared = True

            entry = opt_in.get(name)
            if not isinstance(entry, dict):
                continue
            p_meta = meta_in.get(name, {})
            sub_meta = p_meta.get("subclasses", {})
            st = state_map.setdefault(p, {})
            is_host_offload = isinstance(getattr(self.optimizer, "host_state", None), dict)
            use_pin_load = is_host_offload and bool(
                getattr(self.optimizer, "use_pin_memory", False)
            )
            dst_dev = torch.device("cpu") if is_host_offload else pl_live.device
            pin_tgt_dev = pl_live.device if pl_live.device.type != "cpu" else None
            info = idx_cache.get(id(p))
            live_group = info[0] if info is not None else {}
            want_cap = bool(
                live_group.get("capturable", getattr(base_opt, "capturable", False))
                or isinstance(st.get("step"), torch.Tensor)
            )
            if "step" in entry:
                raw_s = unwrap_local(entry["step"])
                s_int = int(raw_s.item() if isinstance(raw_s, torch.Tensor) else raw_s)
                if want_cap:
                    st_t = torch.tensor(float(s_int), dtype=torch.float32, device=dst_dev)
                    st["step"] = (
                        safe_pin_memory(st_t, device=pin_tgt_dev, enabled=True)
                        if use_pin_load
                        else st_t
                    )
                else:
                    st["step"] = s_int
                for opt_obj in (self.optimizer, base_opt):
                    hm = getattr(opt_obj, "_param_step_host", None) if opt_obj is not None else None
                    if isinstance(hm, dict):
                        hm[id(p)] = s_int

            loc_ref, _from_hw = _read_logical_param_tensor(p, self.optimizer)
            loc_shape = tuple(int(d) for d in loc_ref.shape)
            for sub_k, sm in sub_meta.items():
                c_key = f"{sub_k}__codes"
                s_key = f"{sub_k}__scale"
                if c_key not in entry or s_key not in entry:
                    continue
                codes_loc = unwrap_local(entry[c_key]).detach().contiguous().reshape(-1)
                scale_loc = unwrap_local(entry[s_key]).detach().contiguous().reshape(-1)
                codes_dev = codes_loc.to(device=dst_dev, dtype=torch.uint8).clone()
                scale_dev = scale_loc.to(device=dst_dev, dtype=torch.float32).clone()
                if use_pin_load:
                    codes_dev = safe_pin_memory(codes_dev, device=pin_tgt_dev, enabled=True)
                    scale_dev = safe_pin_memory(scale_dev, device=pin_tgt_dev, enabled=True)
                dt_str = str(sm.get("dtype", "float32"))
                app_dt = getattr(torch, dt_str, torch.float32)
                sub_obj = ZipSRState4Bit(
                    codes_dev,
                    scale_dev,
                    kind=str(sm["kind"]),
                    shape=loc_shape,
                    block_size=int(sm["block_size"]),
                    dtype=app_dt,
                )
                st[sub_k] = wrap_local_state_for_dtensor(sub_obj, p) if is_dtensor(p) else sub_obj

            skip_keys = {
                "step",
                "step_is_tensor",
                "ema_grad_norm",
                "ema_norm_step",
                "ema_world_size",
            }
            for sub_k in sub_meta:
                skip_keys.add(f"{sub_k}__codes")
                skip_keys.add(f"{sub_k}__scale")
            for k, v in entry.items():
                if k in skip_keys:
                    continue
                src_t = unwrap_local(v)
                dst_existing = st.get(k)
                if isinstance(dst_existing, torch.Tensor):
                    dst_loc = unwrap_local(dst_existing)
                    src_fit = (
                        src_t.reshape(dst_loc.shape)
                        if src_t.shape != dst_loc.shape and src_t.numel() == dst_loc.numel()
                        else src_t
                    )
                    if is_host_offload and dst_loc.device.type != "cpu":
                        cpu_t = src_fit.detach().to(device="cpu", dtype=dst_loc.dtype).clone()
                        st[k] = (
                            safe_pin_memory(cpu_t, device=pin_tgt_dev, enabled=True)
                            if use_pin_load
                            else cpu_t
                        )
                    else:
                        dst_loc.copy_(src_fit.to(device=dst_loc.device, dtype=dst_loc.dtype))
                else:
                    new_t = src_t.detach().to(device=dst_dev).clone()
                    st[k] = (
                        safe_pin_memory(new_t, device=pin_tgt_dev, enabled=True)
                        if use_pin_load
                        else new_t
                    )

            # RT030-01: restore ema_grad_norm from metadata (or legacy dict key) with per-param shard degree rescaling.
            has_ema_meta = p_meta.get("ema_grad_norm") is not None
            has_ema_entry = "ema_grad_norm" in entry
            if has_ema_meta or has_ema_entry:
                raw_ema = (
                    float(p_meta["ema_grad_norm"])
                    if has_ema_meta
                    else float(
                        unwrap_local(entry["ema_grad_norm"]).item()
                        if isinstance(entry["ema_grad_norm"], torch.Tensor)
                        else entry["ema_grad_norm"]
                    )
                )
                cur_deg = _param_shard_degree(p)
                default_saved_deg = saved_ws if cur_deg > 1 else 1
                saved_deg = int(p_meta.get("ema_shard_degree", default_saved_deg))
                if cur_deg == 1 and "ema_shard_degree" not in p_meta:
                    saved_deg = 1
                scale_fac = (
                    math.sqrt(float(saved_deg) / float(cur_deg))
                    if (saved_deg > 0 and cur_deg > 0 and saved_deg != cur_deg)
                    else 1.0
                )
                st["ema_grad_norm"] = torch.tensor(
                    raw_ema * scale_fac, dtype=torch.float32, device=dst_dev
                )
                if p_meta.get("ema_norm_step") is not None:
                    st["ema_norm_step"] = int(p_meta["ema_norm_step"])
                st["ema_world_size"] = int(self.world_size)

    # RT030-14: invalidate any registered FP8/MXFP8 epilogue caches after loading weights.
    fp8_reg = getattr(self.optimizer, "_fp8_epilogue_targets", None)
    if isinstance(fp8_reg, dict):
        for _tgt in fp8_reg.values():
            _tgt.invalidate()

    ema_in = state_dict.get("ema")
    if (
        self.ema is not None
        and isinstance(ema_in, dict)
        and ema_in
        and hasattr(self.ema, "as_dcp_stateful")
    ):
        self.ema.as_dcp_stateful().load_state_dict(ema_in)
