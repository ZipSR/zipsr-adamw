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
"""Async DCP `StorageReader` backed by Linux `io_uring` / `O_DIRECT` / NVMe FDP."""

from __future__ import annotations

import ctypes
import io
import json
import math
import os
import warnings
from pathlib import Path
from typing import Any, Literal

import torch
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex
from torch.distributed.checkpoint.planner import LoadItemType, LoadPlan, LoadPlanner
from torch.distributed.checkpoint.storage import StorageReader
from torch.futures import Future

from .dcp_fdp_writer import (
    _METADATA_FILE,
    _METADATA_SCHEMA,
    _STR_TO_DTYPE,
    ZSlabLocator,
    _decode_metadata_json_with_alignment,
    _is_local_checkpoint_id,
    _make_done_future,
    _resolve_io_alignment,
    _safe_slab_path,
)
from .iouring_fdp import (
    DEFAULT_CHUNK_BYTES,
    ODIRECT_ALIGNMENT_BYTES,
    AlignedBuffer,
    FDPStreamClass,
    IOStats,
    IoUringRing,
    LibUringRing,
    align_up,
    get_system_page_alignment,
    open_io_uring_ring,
    open_stream_file,
    probe_iouring_fdp_capabilities,
    read_aligned_buffer,
    validate_io_alignment,
)


class ZipSRIOUringFDPStorageReader(StorageReader):
    """Zero-fork PyTorch DCP `StorageReader` paired with `ZipSRIOUringFDPStorageWriter`."""

    def __init__(
        self,
        path: str | os.PathLike[Any],
        *,
        prefer_iouring: bool = True,
        prefer_odirect: bool = True,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        ring_entries: int = 64,
        io_alignment_bytes: int | Literal["auto"] = 4096,
    ) -> None:
        super().__init__()
        self.path: Path = Path(os.fspath(path))
        self.prefer_iouring = bool(prefer_iouring)
        self.prefer_odirect = bool(prefer_odirect)
        self._io_alignment_spec: int | Literal["auto"] = io_alignment_bytes
        self._requested_chunk_bytes = int(chunk_bytes)
        self._manifest_io_alignment_bytes: int | None = None
        self.io_alignment_bytes: int = _resolve_io_alignment(io_alignment_bytes, self.path)
        self._probed_io_alignment_bytes: int | None = (
            self.io_alignment_bytes if self._io_alignment_spec == "auto" else None
        )
        eff_align = max(get_system_page_alignment(), self.io_alignment_bytes)
        self.chunk_bytes = max(self.io_alignment_bytes, align_up(chunk_bytes, eff_align))
        self.ring_entries = int(ring_entries)
        self._storage_data: dict[MetadataIndex, ZSlabLocator] = {}
        self._ring: IoUringRing | LibUringRing | None = None
        self._closed = False
        self.stats = IOStats()

    def _apply_alignment(self, new_align: int) -> None:
        self.io_alignment_bytes = validate_io_alignment(new_align)
        eff_align = max(get_system_page_alignment(), self.io_alignment_bytes)
        self.chunk_bytes = max(
            self.io_alignment_bytes, align_up(self._requested_chunk_bytes, eff_align)
        )

    def _reconcile_manifest_alignment(self, manifest_align: int) -> None:
        m_align = validate_io_alignment(manifest_align)
        self._manifest_io_alignment_bytes = m_align
        if self._io_alignment_spec == "auto":
            probed = (
                self._probed_io_alignment_bytes
                if self._probed_io_alignment_bytes is not None
                else self.io_alignment_bytes
            )
            self._apply_alignment(max(probed, m_align))
        elif self._io_alignment_spec == ODIRECT_ALIGNMENT_BYTES:
            if m_align > ODIRECT_ALIGNMENT_BYTES:
                self._apply_alignment(m_align)
        elif self.io_alignment_bytes < m_align:
            warnings.warn(
                f"ZipSRIOUringFDPStorageReader io_alignment_bytes={self.io_alignment_bytes} is smaller "
                f"than checkpoint manifest io_alignment_bytes={m_align}; reads may incur sub-IU overhead.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: str | os.PathLike[Any]) -> bool:
        return _is_local_checkpoint_id(checkpoint_id)

    def reset(self, checkpoint_id: str | os.PathLike[Any] | None = None) -> None:
        if checkpoint_id is not None:
            self.path = Path(os.fspath(checkpoint_id))
        self._manifest_io_alignment_bytes = None
        resolved = _resolve_io_alignment(self._io_alignment_spec, self.path)
        self._probed_io_alignment_bytes = resolved if self._io_alignment_spec == "auto" else None
        self._apply_alignment(resolved)
        self._storage_data = {}
        st = self.stats
        st.backend_used = "uninitialized"
        st.bytes_submitted = 0
        st.bytes_written_aligned = 0
        st.sqe_count = 0
        st.cqe_errors = 0
        st.fsync_ms = 0.0
        st.write_stream_hints_applied = 0
        st.sqe_write_stream_applied = 0
        st.stream_bytes_by_class.clear()
        st.fallback_reasons.clear()

    def read_metadata(self, *args: Any, **kwargs: Any) -> Metadata:
        del args, kwargs
        meta_path = _safe_slab_path(self.path, _METADATA_FILE)
        meta, manifest_align = _decode_metadata_json_with_alignment(
            meta_path.read_bytes(), root=self.path
        )
        if manifest_align is not None:
            self._reconcile_manifest_alignment(manifest_align)
        return meta

    def set_up_storage_reader(
        self, metadata: Metadata, is_coordinator: bool, *args: Any, **kwargs: Any
    ) -> None:
        del is_coordinator, args, kwargs
        sd = metadata.storage_data
        self._storage_data = dict(sd) if isinstance(sd, dict) else {}
        if self._manifest_io_alignment_bytes is None:
            meta_path = _safe_slab_path(self.path, _METADATA_FILE)
            if meta_path.is_file():
                try:
                    raw_doc = json.loads(meta_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    raw_doc = None
                if (
                    isinstance(raw_doc, dict)
                    and raw_doc.get("schema") == _METADATA_SCHEMA
                    and raw_doc.get("io_alignment_bytes") is not None
                ):
                    self._reconcile_manifest_alignment(raw_doc["io_alignment_bytes"])
        if self._ring is None and self.prefer_iouring and self.prefer_odirect:
            caps = probe_iouring_fdp_capabilities(self.path, read_only=True)
            if caps.io_uring_setup_ok and caps.odirect_ok:
                try:
                    self._ring = open_io_uring_ring(
                        entries=self.ring_entries, allow_sqe_write_stream=False
                    )
                except OSError:
                    self._ring = None

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        return plans

    def _validate_locator_bounds(self, loc: ZSlabLocator, dt: torch.dtype, key: Any) -> None:
        if loc.slab_offset < 0 or loc.unpadded_nbytes < 0:
            raise ValueError(f"Negative locator bounds for {key!r}: {loc}")
        if any(d < 0 for d in loc.shape):
            raise ValueError(f"Negative locator shape dim for {key!r}: {loc.shape}")
        expected = math.prod(loc.shape) * int(dt.itemsize)
        if expected != loc.unpadded_nbytes:
            raise ValueError(
                f"unpadded_nbytes mismatch for {key!r}: {loc.unpadded_nbytes} != {expected}"
            )

    def _read_tensor_streaming(
        self,
        fd: int,
        fpath: Path,
        loc: ZSlabLocator,
        dt: torch.dtype,
        *,
        used_odirect: bool,
        file_size: int,
        buf: AlignedBuffer,
        key: Any,
    ) -> torch.Tensor:
        self._validate_locator_bounds(loc, dt, key)
        src_t = torch.empty(loc.shape, dtype=dt, device="cpu")
        if loc.unpadded_nbytes == 0:
            return src_t
        if loc.slab_offset + loc.unpadded_nbytes > file_size:
            raise OSError(
                f"Truncated slab {fpath}: need {loc.slab_offset + loc.unpadded_nbytes} > {file_size}"
            )
        read_start = (loc.slab_offset // self.io_alignment_bytes) * self.io_alignment_bytes
        read_end = align_up(loc.slab_offset + loc.unpadded_nbytes, self.io_alignment_bytes)
        dst_base = int(src_t.data_ptr())
        # Cross-mode fallback: buffered unpadded tail shorter than read_end -> buffered os.pread
        # (never call os.pread on an O_DIRECT fd, which fails with EINVAL on Linux).
        if read_end > file_size:
            tail_fd = os.open(str(fpath), os.O_RDONLY) if used_odirect else fd
            try:
                rem = loc.unpadded_nbytes
                src_off = loc.slab_offset
                dst_off = 0
                while rem > 0:
                    take = min(buf.size, rem)
                    raw = os.pread(tail_fd, take, src_off)
                    if len(raw) != take:
                        raise OSError(f"Short buffered read on {fpath}: {len(raw)}/{take}")
                    buf.write_bytes(0, raw)
                    if take > buf.size:
                        raise ValueError("memmove bound exceeded")
                    ctypes.memmove(dst_base + dst_off, buf.addr, take)
                    src_off += take
                    dst_off += take
                    rem -= take
                self.stats.bytes_submitted += loc.unpadded_nbytes
                return src_t
            finally:
                if used_odirect:
                    os.close(tail_fd)

        # Bounded streaming read via reusable AlignedBuffer(chunk_bytes) (no 2x RAM spike).
        win_start = read_start
        data_end = loc.slab_offset + loc.unpadded_nbytes
        while win_start < read_end:
            span = min(buf.size, read_end - win_start)
            read_aligned_buffer(
                fd,
                buf,
                win_start,
                span,
                ring=self._ring if used_odirect else None,
                use_odirect=used_odirect,
                chunk_bytes=self.chunk_bytes,
                stats=self.stats,
                io_align=self.io_alignment_bytes,
            )
            ov_start = max(loc.slab_offset, win_start)
            ov_end = min(data_end, win_start + span)
            if ov_end > ov_start:
                buf_off = ov_start - win_start
                dst_off = ov_start - loc.slab_offset
                take = ov_end - ov_start
                if (
                    buf_off < 0
                    or buf_off + take > buf.size
                    or dst_off < 0
                    or dst_off + take > loc.unpadded_nbytes
                ):
                    raise ValueError(
                        f"memmove bounds violation for {key!r}: buf_off={buf_off} take={take} cap={buf.size}"
                    )
                ctypes.memmove(dst_base + dst_off, buf.addr + buf_off, take)
            win_start += span
        return src_t

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        by_file: dict[str, list[tuple[Any, ZSlabLocator]]] = {}
        for req in plan.items:
            loc = self._storage_data.get(req.storage_index)
            if loc is None:
                raise KeyError(f"Missing ZSlabLocator for {req.storage_index}")
            _safe_slab_path(self.path, loc.file)
            by_file.setdefault(loc.file, []).append((req, loc))

        used_backends: set[str] = set()
        buf: AlignedBuffer | None = None
        try:
            for fname, entries in by_file.items():
                fpath = _safe_slab_path(self.path, fname)
                if entries[0][1].is_bytes:
                    fd = os.open(str(fpath), os.O_RDONLY)
                    try:
                        for req, loc in entries:
                            assert req.type == LoadItemType.BYTE_IO
                            if loc.slab_offset < 0 or loc.unpadded_nbytes < 0:
                                raise ValueError(f"Negative .zmeta bounds for {req.storage_index}")
                            raw = os.pread(fd, loc.unpadded_nbytes, loc.slab_offset)
                            if len(raw) != loc.unpadded_nbytes:
                                raise OSError(
                                    f"Short .zmeta read on {fpath}: {len(raw)}/{loc.unpadded_nbytes}"
                                )
                            self.stats.bytes_submitted += len(raw)
                            planner.load_bytes(req, io.BytesIO(raw))
                    finally:
                        os.close(fd)
                    continue

                fd, used_odirect, _ = open_stream_file(
                    fpath,
                    for_write=False,
                    stream_class=FDPStreamClass(entries[0][1].stream_class),
                    prefer_odirect=self.prefer_odirect,
                )
                try:
                    file_size = int(os.fstat(fd).st_size)
                    if buf is None:
                        buf_align = max(get_system_page_alignment(), self.io_alignment_bytes)
                        buf = AlignedBuffer(self.chunk_bytes, align=buf_align)
                    if used_odirect and self._ring is not None:
                        used_backends.add("io_uring_odirect")
                    elif used_odirect:
                        used_backends.add("pwrite_odirect")
                    else:
                        used_backends.add("pwrite_buffered")
                    for req, loc in entries:
                        assert req.type == LoadItemType.TENSOR
                        dt = _STR_TO_DTYPE.get(loc.dtype)
                        if dt is None:
                            raise ValueError(
                                f"Unsupported stored dtype={loc.dtype!r} for {req.storage_index}"
                            )
                        src_t = self._read_tensor_streaming(
                            fd,
                            fpath,
                            loc,
                            dt,
                            used_odirect=used_odirect,
                            file_size=file_size,
                            buf=buf,
                            key=req.storage_index,
                        )
                        view = src_t
                        for dim, (off, length) in enumerate(
                            zip(req.storage_offsets, req.lengths, strict=True)
                        ):
                            if off != 0 or length != view.size(dim):
                                view = view.narrow(dim, off, length)
                        target = planner.resolve_tensor(req)
                        target.copy_(view)
                        planner.commit_tensor(req, target)
                finally:
                    os.close(fd)
        finally:
            if buf is not None:
                buf.close()

        if "io_uring_odirect" in used_backends:
            self.stats.backend_used = "io_uring_odirect"
        elif "pwrite_odirect" in used_backends:
            self.stats.backend_used = "pwrite_odirect"
        elif used_backends:
            self.stats.backend_used = "pwrite_buffered"
        else:
            self.stats.backend_used = "metadata_only"

        return _make_done_future(None)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ring is not None:
            ring = self._ring
            self._ring = None
            ring.close()

    def __enter__(self) -> ZipSRIOUringFDPStorageReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


ZipSRFDPStorageReader = ZipSRIOUringFDPStorageReader
