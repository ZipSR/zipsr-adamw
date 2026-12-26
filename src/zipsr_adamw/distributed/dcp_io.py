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
"""Async DCP save/load execution and dynamic optional FDP storage-backend loader."""

from __future__ import annotations

import importlib
import logging
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import torch.distributed as dist

from .dcp_shrink import (
    _READER_FDP_KEYS,
    AsyncSaveHandle,
    _PreStagedAsyncStager,
)

logger = logging.getLogger(__name__)


def load_validate_io_alignment() -> Any:
    return importlib.import_module("zipsr_adamw.distributed.iouring_fdp").validate_io_alignment


def async_save_adapter(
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
    if self._closed:
        raise RuntimeError("AsyncZipSRCheckpointAdapter is closed.")
    if executor_mode != "thread":
        raise ValueError(
            f"executor_mode={executor_mode!r} is disabled (use 'thread' to avoid pickling live GPU storages)."
        )
    ckpt_dir = str(checkpoint_id)
    snapshot, slot, telemetry = self.snapshot_to_slot()
    payload: dict[str, Any] = {"app": snapshot}
    if extra_state:
        payload["extra_state"] = extra_state

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemWriter

    telemetry["storage_backend"] = self.storage_backend
    owns_writer = False
    if storage_writer is not None:
        writer: Any = storage_writer
    elif self.storage_backend == "iouring_fdp":
        ZipSRIOUringFDPStorageWriter = importlib.import_module(
            "zipsr_adamw.distributed.dcp_fdp_writer"
        ).ZipSRIOUringFDPStorageWriter

        writer = ZipSRIOUringFDPStorageWriter(ckpt_dir, **self._fdp_kwargs)
        owns_writer = True
        telemetry["fdp_stats"] = writer.stats
    else:
        writer = FileSystemWriter(
            ckpt_dir,
            single_file_per_rank=self.single_file_per_rank,
            thread_count=self.thread_count,
        )

    def _close_writer(_f: Any) -> None:
        try:
            writer.close()
        except Exception as close_exc:
            logger.warning("FDP writer close failed (save result preserved): %s", close_exc)

    ev_stages = list(slot.events)
    ev_stage = ev_stages[-1] if ev_stages else slot.event
    eff_pg = process_group if process_group is not None else self._ckpt_pg
    use_dcp_async = (
        hasattr(dcp, "async_save")
        and hasattr(dcp, "state_dict_saver")
        and hasattr(dcp.state_dict_saver, "AsyncCheckpointerType")
    )
    # On multi-rank gloo or older PyTorch versions where Background async_save lacks
    # pre-staged stager support, fall back explicitly to our thread-pool dcp.save worker
    # on the isolated checkpoint ProcessGroup (never dist.group.WORLD).
    backend = "dcp_async_save_thread"
    dist_ready = dist.is_available() and dist.is_initialized()
    in_dist = (eff_pg is not None or self.world_size > 1) and dist_ready
    if not in_dist:
        eff_pg = None
    if use_dcp_async and not dist_ready:
        try:
            stager = _PreStagedAsyncStager(
                payload,
                event=ev_stage,
                events=ev_stages,
                wait_executor=self._executor,
            )
            raw_fut = dcp.async_save(
                payload,
                checkpoint_id=ckpt_dir,
                storage_writer=writer,
                planner=planner,
                process_group=eff_pg,
                async_checkpointer_type=dcp.state_dict_saver.AsyncCheckpointerType.THREAD,
                async_stager=stager,
                no_dist=True,
            )
            fut: Future[Any] = (
                raw_fut.upload_completion if hasattr(raw_fut, "upload_completion") else raw_fut
            )
            if owns_writer:
                fut.add_done_callback(_close_writer)
            slot.future = fut
            self._last_backend = backend
            telemetry["backend"] = backend
            logger.debug("async_save using backend=%s ckpt=%s", backend, ckpt_dir)
            return AsyncSaveHandle(fut, slot, backend=backend, telemetry=telemetry)
        except (TypeError, RuntimeError, ValueError) as exc:
            logger.warning(
                "dcp.async_save unavailable (%s); falling back to thread_pool_dcp_save_fallback",
                exc,
            )

    backend = "thread_pool_dcp_save_fallback"
    self._last_backend = backend
    telemetry["backend"] = backend

    def _bg_save() -> Any:
        try:
            for ev in ev_stages:
                ev.synchronize()
            return dcp.save(
                payload,
                checkpoint_id=ckpt_dir,
                storage_writer=writer,
                planner=planner,
                process_group=eff_pg,
                no_dist=not in_dist,
            )
        finally:
            if owns_writer:
                try:
                    writer.close()
                except Exception as close_exc:
                    logger.warning(
                        "FDP writer close failed in _bg_save (save result preserved): %s",
                        close_exc,
                    )

    assert self._executor is not None
    try:
        fut_bg = self._executor.submit(_bg_save)
    except BaseException:
        if owns_writer:
            writer.close()
        raise
    if owns_writer:
        fut_bg.add_done_callback(_close_writer)
    slot.future = fut_bg
    logger.debug("async_save using backend=%s ckpt=%s", backend, ckpt_dir)
    return AsyncSaveHandle(fut_bg, slot, backend=backend, telemetry=telemetry)


def load_adapter(
    self,
    checkpoint_id: str | Path,
    *,
    storage_reader: Any | None = None,
    no_dist: bool = False,
    process_group: Any | None = None,
) -> None:
    """Load checkpoint via `dcp.load` into `self` with lossless `N -> N-k` resharding."""
    if self._closed:
        raise RuntimeError("AsyncZipSRCheckpointAdapter is closed.")
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemReader

    owns_reader = False
    if storage_reader is not None:
        reader: Any = storage_reader
    elif self.storage_backend == "iouring_fdp":
        ZipSRIOUringFDPStorageReader = importlib.import_module(
            "zipsr_adamw.distributed.dcp_fdp_writer"
        ).ZipSRIOUringFDPStorageReader

        reader_kw = {k: v for k, v in self._fdp_kwargs.items() if k in _READER_FDP_KEYS}
        reader = ZipSRIOUringFDPStorageReader(str(checkpoint_id), **reader_kw)
        owns_reader = True
    else:
        reader = FileSystemReader(str(checkpoint_id))
    eff_no_dist = bool(
        no_dist
        or not (dist.is_available() and dist.is_initialized())
        or (process_group is None and self._ckpt_pg is None and self.world_size <= 1)
    )
    eff_pg = (
        None if eff_no_dist else (process_group if process_group is not None else self._ckpt_pg)
    )
    try:
        present_opt: set[str] | None = None
        fp32_opt: set[str] = set()
        packed_opt: set[str] = set()
        try:
            ckpt_meta = reader.read_metadata()
            prefix = "app.opt_state."
            sd_meta = getattr(ckpt_meta, "state_dict_metadata", {})
            present_opt = set()
            fields_by_param: dict[str, set[str]] = {}
            for key in sd_meta.keys():
                if isinstance(key, str) and key.startswith(prefix):
                    rem = key[len(prefix) :]
                    if "." in rem:
                        pname, fld = rem.rsplit(".", 1)
                        present_opt.add(pname)
                        fields_by_param.setdefault(pname, set()).add(fld)
            for pname, flds in fields_by_param.items():
                if "exp_avg" in flds and "exp_avg__codes" not in flds:
                    fp32_opt.add(pname)
                elif "m_q" in flds or "exp_avg__codes" in flds:
                    packed_opt.add(pname)
        except Exception:
            present_opt = None
            fp32_opt = set()
            packed_opt = set()
        self._load_present_opt_names = present_opt
        self._load_fp32_names = fp32_opt
        self._load_packed_names = packed_opt
        try:
            dcp.load(
                {"app": self},
                checkpoint_id=str(checkpoint_id),
                storage_reader=reader,
                process_group=eff_pg,
                no_dist=eff_no_dist,
            )
        finally:
            self._load_present_opt_names = None
            self._load_fp32_names = set()
            self._load_packed_names = set()
    finally:
        if owns_reader:
            try:
                reader.close()
            except Exception as close_exc:
                logger.warning("FDP reader close failed (load result preserved): %s", close_exc)
