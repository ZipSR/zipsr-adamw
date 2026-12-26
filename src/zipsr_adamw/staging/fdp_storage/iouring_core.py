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
"""Pure-Python Linux `io_uring` `O_DIRECT` + NVMe FDP write-stream wrapper.

Zero external C extensions or header dependencies:
- On Linux `x86_64`, invokes syscalls `425`/`426`/`427` via `ctypes` and `mmap` (matching
  `linux/io_uring.h`, verified against kernel 6.18).
- On Linux `aarch64` (weak memory ordering), enforces a 3-tier safety gradient:
  Tier 1 `liburing-ffi.so.2` (`LIBURING_2.4+` non-inline FFI symbols),
  Tier 2 `libatomic.so.1` acquire/release atomics (`__atomic_load_4`/`__atomic_store_4`),
  Tier 3 fail-closed fallback to `pwrite_odirect` -> `pwrite_buffered`.
"""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import platform
import sys
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

# Default alignment for O_DIRECT file offsets, transfer lengths, and host buffers.
ODIRECT_ALIGNMENT_BYTES: int = 4096
DEFAULT_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB
_MIN_SQE_WRITE_STREAM_KERNEL: tuple[int, int] = (6, 16)
_MIN_LIBURING_FFI_VERSION: tuple[int, int] = (2, 4)

# Linux generic io_uring syscall numbers (identical on x86_64 and aarch64 since 5.1).
SYS_IO_URING_SETUP: int = 425
SYS_IO_URING_ENTER: int = 426
SYS_IO_URING_REGISTER: int = 427

# linux/fcntl.h write-life hints (F_LINUX_SPECIFIC_BASE = 1024).
F_GET_RW_HINT: int = 1035
F_SET_RW_HINT: int = 1036
F_GET_FILE_RW_HINT: int = 1037
F_SET_FILE_RW_HINT: int = 1038

RWH_WRITE_LIFE_NOT_SET: int = 0
RWH_WRITE_LIFE_NONE: int = 1
RWH_WRITE_LIFE_SHORT: int = 2
RWH_WRITE_LIFE_MEDIUM: int = 3
RWH_WRITE_LIFE_LONG: int = 4
RWH_WRITE_LIFE_EXTREME: int = 5

# linux/io_uring.h opcodes, ring offsets, feature/enter flags.
IORING_OP_FSYNC: int = 3
IORING_OP_READ: int = 22
IORING_OP_WRITE: int = 23

IORING_OFF_SQ_RING: int = 0
IORING_OFF_CQ_RING: int = 0x08000000
IORING_OFF_SQES: int = 0x10000000

IORING_ENTER_GETEVENTS: int = 1
IORING_FEAT_SINGLE_MMAP: int = 1

# Arch-specific fallback ONLY when os.O_DIRECT is missing (on arm64, 0x4000 is O_DIRECTORY!).
_ARCH_O_DIRECT_FALLBACK: dict[str, int] = {
    "x86_64": 0x4000,
    "amd64": 0x4000,
    "aarch64": 0x10000,
    "arm64": 0x10000,
}

_LIBURING_FFI_REQUIRED_SYMS: tuple[str, ...] = (
    "io_uring_queue_init_params",
    "io_uring_queue_exit",
    "io_uring_get_sqe",
    "io_uring_prep_read",
    "io_uring_prep_write",
    "io_uring_prep_fsync",
    "io_uring_sqe_set_data64",
    "io_uring_submit_and_wait",
    "io_uring_wait_cqe",
    "io_uring_peek_cqe",
    "io_uring_cqe_seen",
)


def resolve_odirect_flag(machine: str | None = None, os_mod: Any = os) -> int | None:
    """Resolve `O_DIRECT` safely across `x86_64` (`0x4000`) and `aarch64` (`0x10000`)."""
    val = getattr(os_mod, "O_DIRECT", None)
    if val is not None:
        return int(val)
    arch = (platform.machine() if machine is None else str(machine)).lower()
    return _ARCH_O_DIRECT_FALLBACK.get(arch)


def get_system_page_alignment() -> int:
    """Return `max(4096, SC_PAGESIZE)` to honor 64 KiB pages on GH200/GB200 ARM64 hosts."""
    try:
        return max(ODIRECT_ALIGNMENT_BYTES, int(os.sysconf("SC_PAGESIZE")))
    except (AttributeError, OSError, ValueError):
        return ODIRECT_ALIGNMENT_BYTES


MAX_IO_ALIGNMENT_BYTES: int = 4 * 1024 * 1024


def validate_io_alignment(align: int) -> int:
    """Validate an explicit IO alignment is a power-of-2 integer in [4096, 4 MiB]."""
    if isinstance(align, bool) or not isinstance(align, int):
        raise ValueError(
            f"io_align must be a power-of-2 int in [4096, {MAX_IO_ALIGNMENT_BYTES}], got {align!r}"
        )
    if (
        align < ODIRECT_ALIGNMENT_BYTES
        or align > MAX_IO_ALIGNMENT_BYTES
        or (align & (align - 1)) != 0
    ):
        raise ValueError(
            f"io_align must be a power-of-2 int in [4096, {MAX_IO_ALIGNMENT_BYTES}], got {align!r}"
        )
    return int(align)


def probe_device_io_alignment(
    path: str | os.PathLike[Any],
    *,
    _sysfs_root: str | os.PathLike[Any] = "/sys/dev/block",
    _system: str | None = None,
) -> int:
    """Probe block device physical IO alignment via sysfs, clamped to a power of 2 in [4096, 65536]."""
    page_align = get_system_page_alignment()
    sys_name = platform.system() if _system is None else str(_system)
    if sys_name != "Linux":
        return page_align
    try:
        cur = Path(os.fspath(path)).resolve(strict=False)
        existing: Path | None = None
        for cand in (cur, *cur.parents):
            if cand.exists():
                existing = cand
                break
        if existing is None:
            return page_align
        st = os.stat(existing)
        major, minor = os.major(st.st_dev), os.minor(st.st_dev)
        dev_dir = Path(_sysfs_root) / f"{major}:{minor}"
        q_dir = dev_dir / "queue"
        if not q_dir.is_dir():
            parent_q = dev_dir.resolve().parent / "queue"
            if parent_q.is_dir():
                q_dir = parent_q
            else:
                return page_align
        vals: list[int] = []
        for fname in ("optimal_io_size", "physical_block_size"):
            p = q_dir / fname
            if not p.is_file():
                continue
            try:
                v = int(p.read_text(encoding="utf-8").strip())
                if v > 0:
                    vals.append(v)
            except (OSError, ValueError):
                continue
        if not vals:
            return page_align
        raw = max(max(vals), page_align)
        clamped = min(65536, max(ODIRECT_ALIGNMENT_BYTES, raw))
        p2 = 1 << (clamped - 1).bit_length()
        return min(65536, max(ODIRECT_ALIGNMENT_BYTES, p2))
    except (OSError, ValueError, RuntimeError):
        return page_align


_O_DIRECT: int | None = resolve_odirect_flag()


class FDPStreamClass(IntEnum):
    """NVMe FDP / Linux write-life placement class for checkpoint extents."""

    METADATA = 0
    HOT_WEIGHTS = 1
    OPT_STATE_4BIT = 2
    EMA_AND_COLD = 3

    @property
    def write_life_hint(self) -> int:
        if self is FDPStreamClass.HOT_WEIGHTS:
            return RWH_WRITE_LIFE_SHORT
        if self is FDPStreamClass.OPT_STATE_4BIT:
            return RWH_WRITE_LIFE_MEDIUM
        if self is FDPStreamClass.EMA_AND_COLD:
            return RWH_WRITE_LIFE_LONG
        return RWH_WRITE_LIFE_NOT_SET


class IoSqringOffsets(ctypes.Structure):
    _fields_ = [
        ("head", ctypes.c_uint32),
        ("tail", ctypes.c_uint32),
        ("ring_mask", ctypes.c_uint32),
        ("ring_entries", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("dropped", ctypes.c_uint32),
        ("array", ctypes.c_uint32),
        ("resv1", ctypes.c_uint32),
        ("user_addr", ctypes.c_uint64),
    ]


class IoCqringOffsets(ctypes.Structure):
    _fields_ = [
        ("head", ctypes.c_uint32),
        ("tail", ctypes.c_uint32),
        ("ring_mask", ctypes.c_uint32),
        ("ring_entries", ctypes.c_uint32),
        ("overflow", ctypes.c_uint32),
        ("cqes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("resv1", ctypes.c_uint32),
        ("user_addr", ctypes.c_uint64),
    ]


class IoUringParams(ctypes.Structure):
    _fields_ = [
        ("sq_entries", ctypes.c_uint32),
        ("cq_entries", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("sq_thread_cpu", ctypes.c_uint32),
        ("sq_thread_idle", ctypes.c_uint32),
        ("features", ctypes.c_uint32),
        ("wq_fd", ctypes.c_uint32),
        ("resv", ctypes.c_uint32 * 3),
        ("sq_off", IoSqringOffsets),
        ("cq_off", IoCqringOffsets),
    ]


class IoUringSqe(ctypes.Structure):
    """64-byte `struct io_uring_sqe` (Linux 6.16+ layout with `write_stream` at offset 44)."""

    _fields_ = [
        ("opcode", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("ioprio", ctypes.c_uint16),
        ("fd", ctypes.c_int32),
        ("off", ctypes.c_uint64),
        ("addr", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("rw_flags", ctypes.c_uint32),
        ("user_data", ctypes.c_uint64),
        ("buf_index", ctypes.c_uint16),
        ("personality", ctypes.c_uint16),
        ("write_stream", ctypes.c_uint8),
        ("__pad4", ctypes.c_uint8 * 3),
        ("addr3", ctypes.c_uint64),
        ("__pad2", ctypes.c_uint64),
    ]


class IoUringCqe(ctypes.Structure):
    _fields_ = [
        ("user_data", ctypes.c_uint64),
        ("res", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


def align_up(n: int, align: int = ODIRECT_ALIGNMENT_BYTES) -> int:
    """Round `n` upward to the next multiple of `align`."""
    if align <= 1:
        return int(n)
    return ((int(n) + align - 1) // align) * align


def is_page_aligned(
    ptr: int,
    nbytes: int,
    offset: int,
    align: int = ODIRECT_ALIGNMENT_BYTES,
) -> bool:
    """Return `True` iff buffer pointer, transfer length, and file offset are aligned."""
    return (ptr % align == 0) and (nbytes % align == 0) and (offset % align == 0)


class AlignedBuffer:
    """Page- and IU-aligned anonymous `mmap` scratch buffer."""

    def __init__(self, size: int, *, align: int | None = None) -> None:
        if size <= 0:
            raise ValueError(f"AlignedBuffer size must be > 0, got {size}")
        page_align = get_system_page_alignment()
        self.alignment: int = (
            page_align if align is None else max(page_align, validate_io_alignment(align))
        )
        self.size: int = align_up(size, self.alignment)
        self._base_offset: int = 0
        alloc_size = self.size + self.alignment if self.alignment > page_align else self.size
        self._mm: mmap.mmap | None = mmap.mmap(
            -1,
            alloc_size,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        )
        if self.alignment > page_align:
            tmp = (ctypes.c_char * 1).from_buffer(self._mm)
            base_addr = ctypes.addressof(tmp)
            del tmp
            self._base_offset = (-base_addr) % self.alignment
        arr_t = ctypes.c_char * self.size
        self._view: Any = arr_t.from_buffer(self._mm, self._base_offset)
        self.addr: int = ctypes.addressof(self._view)
        self._closed: bool = False

    @property
    def mm(self) -> mmap.mmap:
        """Return the unshifted raw backing mmap (use write_bytes/read_bytes/memoryview for aligned offsets)."""
        if self._mm is None or self._closed:
            raise RuntimeError("AlignedBuffer is closed.")
        return self._mm

    def write_bytes(self, dst_offset: int, data: bytes | bytearray | memoryview) -> int:
        n = len(data)
        if dst_offset < 0 or dst_offset + n > self.size:
            raise ValueError(f"write_bytes out of bounds: off={dst_offset} len={n} cap={self.size}")
        off = self._base_offset + dst_offset
        self.mm[off : off + n] = data
        return n

    def zero_range(self, start: int, end: int) -> None:
        if start < 0 or end > self.size or start > end:
            raise ValueError(f"zero_range out of bounds: [{start}, {end}) cap={self.size}")
        if end > start:
            base = self._base_offset
            self.mm[base + start : base + end] = b"\x00" * (end - start)

    def read_bytes(self, src_offset: int, nbytes: int) -> bytes:
        if src_offset < 0 or src_offset + nbytes > self.size:
            raise ValueError(
                f"read_bytes out of bounds: off={src_offset} len={nbytes} cap={self.size}"
            )
        off = self._base_offset + src_offset
        return bytes(self.mm[off : off + nbytes])

    def memoryview(self) -> memoryview:
        if self._closed or self._mm is None:
            raise RuntimeError("AlignedBuffer is closed.")
        return memoryview(self._view)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._view = None
        if self._mm is not None:
            mm = self._mm
            self._mm = None
            mm.close()

    def __enter__(self) -> AlignedBuffer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass
class IOStats:
    """Exact IO telemetry collected by a ring or DCP writer/reader session."""

    backend_used: str = "uninitialized"
    bytes_submitted: int = 0
    bytes_written_aligned: int = 0
    sqe_count: int = 0
    cqe_errors: int = 0
    fsync_ms: float = 0.0
    write_stream_hints_applied: int = 0
    sqe_write_stream_applied: int = 0
    stream_bytes_by_class: dict[str, int] = field(default_factory=dict)
    fallback_reasons: list[str] = field(default_factory=list)

    def add_stream_bytes(self, stream_class: FDPStreamClass, nbytes: int) -> None:
        key = stream_class.name
        self.stream_bytes_by_class[key] = self.stream_bytes_by_class.get(key, 0) + int(nbytes)


@dataclass(frozen=True)
class IOUringFDPCapabilities:
    """Host capability snapshot returned by `probe_iouring_fdp_capabilities()`."""

    system: str
    machine: str
    kernel_release: str
    kernel_major_minor: tuple[int, int]
    io_uring_disabled: int | None
    io_uring_setup_ok: bool
    odirect_ok: bool
    rw_hint_ok: bool
    sqe_write_stream_ok: bool
    recommended_backend: str
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "machine": self.machine,
            "kernel_release": self.kernel_release,
            "kernel_major_minor": list(self.kernel_major_minor),
            "io_uring_disabled": self.io_uring_disabled,
            "io_uring_setup_ok": self.io_uring_setup_ok,
            "odirect_ok": self.odirect_ok,
            "rw_hint_ok": self.rw_hint_ok,
            "sqe_write_stream_ok": self.sqe_write_stream_ok,
            "recommended_backend": self.recommended_backend,
            "notes": list(self.notes),
        }


def _parse_kernel_major_minor(release: str) -> tuple[int, int]:
    parts = release.split(".")
    try:
        return int(parts[0]), int(parts[1].split("-")[0])
    except (IndexError, ValueError):
        return (0, 0)


def _read_io_uring_disabled() -> int | None:
    p = Path("/proc/sys/kernel/io_uring_disabled")
    try:
        return int(p.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _load_libc() -> Any:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _is_supported_linux_x86_64(machine: str | None = None, byteorder: str | None = None) -> bool:
    arch = (platform.machine() if machine is None else str(machine)).lower()
    bo = sys.byteorder if byteorder is None else str(byteorder)
    return platform.system() == "Linux" and bo == "little" and arch in ("x86_64", "amd64")


def _is_supported_linux_arm64(machine: str | None = None, byteorder: str | None = None) -> bool:
    arch = (platform.machine() if machine is None else str(machine)).lower()
    bo = sys.byteorder if byteorder is None else str(byteorder)
    return platform.system() == "Linux" and bo == "little" and arch in ("aarch64", "arm64")


_SYM_ATOMIC_LOAD_4 = "__atomic_load_4"
_SYM_ATOMIC_STORE_4 = "__atomic_store_4"


class _Arm64AtomicBarrier:
    """Tier-2 acquire/release barrier via `libatomic.so.1` (fail-closed if unavailable)."""

    def __init__(
        self,
        *,
        libatomic_loader: Any = ctypes.CDLL,
        libc_loader: Any = None,
    ) -> None:
        del libc_loader
        self.kind: str = ""
        self._atomic_load_4: Any = None
        self._atomic_store_4: Any = None
        try:
            liba = libatomic_loader("libatomic.so.1")
            ld_fn = getattr(liba, _SYM_ATOMIC_LOAD_4)
            st_fn = getattr(liba, _SYM_ATOMIC_STORE_4)
            ld_fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
            ld_fn.restype = ctypes.c_uint32
            st_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
            st_fn.restype = None
            self._atomic_load_4 = ld_fn
            self._atomic_store_4 = st_fn
            self.kind = "libatomic"
        except Exception as exc:
            raise OSError(
                errno.ENOSYS,
                f"aarch64_requires_liburing_ffi_or_libatomic_fallback_pwrite_odirect: {exc}",
            ) from exc

    def load_acquire_u32(self, addr: int) -> int:
        if self._atomic_load_4 is not None:
            return int(self._atomic_load_4(ctypes.c_void_p(addr), 2))  # __ATOMIC_ACQUIRE = 2
        raise RuntimeError("_Arm64AtomicBarrier is closed.")

    def store_release_u32(self, addr: int, val: int) -> None:
        uval = int(val) & 0xFFFFFFFF
        if self._atomic_store_4 is not None:
            self._atomic_store_4(
                ctypes.c_void_p(addr), ctypes.c_uint32(uval), 3
            )  # __ATOMIC_RELEASE = 3
            return
        raise RuntimeError("_Arm64AtomicBarrier is closed.")

    def close(self) -> None:
        self._atomic_load_4 = None
        self._atomic_store_4 = None


def _load_liburing_ffi(loader: Any = ctypes.CDLL) -> Any | None:
    """Load `liburing-ffi.so.2` (`LIBURING_2.4+`); never `liburing.so.2` (lacks non-inline FFI)."""
    try:
        lib = loader("liburing-ffi.so.2")
    except OSError:
        return None
    for sym in _LIBURING_FFI_REQUIRED_SYMS:
        if not hasattr(lib, sym):
            return None
    maj_fn = getattr(lib, "io_uring_major_version", None)
    min_fn = getattr(lib, "io_uring_minor_version", None)
    if callable(maj_fn) and callable(min_fn):
        try:
            ver = (int(maj_fn()), int(min_fn()))
            if ver < _MIN_LIBURING_FFI_VERSION:
                return None
        except Exception:
            return None
    return lib


class LibUringRing:
    """Tier-1 ARM64/x86_64 ring backed by `liburing-ffi.so.2` (`LIBURING_2.4+` C11 barriers)."""

    def __init__(
        self,
        entries: int = 64,
        *,
        allow_sqe_write_stream: bool = True,
        _lib: Any | None = None,
    ) -> None:
        if entries < 1 or (entries & (entries - 1)) != 0:
            raise ValueError(f"entries must be a positive power of 2, got {entries}")
        lib = _load_liburing_ffi() if _lib is None else _lib
        if lib is None:
            raise OSError(errno.ENOSYS, "liburing-ffi.so.2 (>=2.4) unavailable")
        self._lib = lib
        self._closed = True
        self.barrier_kind: str = "liburing_ffi"
        self._kver = _parse_kernel_major_minor(platform.release())
        self.allow_sqe_write_stream = bool(
            allow_sqe_write_stream and self._kver >= _MIN_SQE_WRITE_STREAM_KERNEL
        )
        # Linux struct io_uring is 216 B on 64-bit platforms; 256 B gives safe alignment headroom.
        self._ring_mem = (ctypes.c_uint64 * 32)()
        self._ring_ptr = ctypes.c_void_p(ctypes.addressof(self._ring_mem))
        params = IoUringParams()
        self._configure_signatures()
        rc = int(
            lib.io_uring_queue_init_params(
                ctypes.c_uint(entries), self._ring_ptr, ctypes.byref(params)
            )
        )
        if rc < 0:
            raise OSError(-rc, f"io_uring_queue_init_params failed: {os.strerror(-rc)}")
        self._closed = False
        self.sq_entries: int = int(params.sq_entries)

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.io_uring_queue_init_params.argtypes = [
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(IoUringParams),
        ]
        lib.io_uring_queue_init_params.restype = ctypes.c_int
        lib.io_uring_queue_exit.argtypes = [ctypes.c_void_p]
        lib.io_uring_queue_exit.restype = None
        lib.io_uring_get_sqe.argtypes = [ctypes.c_void_p]
        lib.io_uring_get_sqe.restype = ctypes.c_void_p
        lib.io_uring_prep_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint64,
        ]
        lib.io_uring_prep_read.restype = None
        lib.io_uring_prep_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint64,
        ]
        lib.io_uring_prep_write.restype = None
        lib.io_uring_prep_fsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
        lib.io_uring_prep_fsync.restype = None
        lib.io_uring_sqe_set_data64.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.io_uring_sqe_set_data64.restype = None
        lib.io_uring_submit_and_wait.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.io_uring_submit_and_wait.restype = ctypes.c_int
        lib.io_uring_wait_cqe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.io_uring_wait_cqe.restype = ctypes.c_int
        lib.io_uring_peek_cqe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.io_uring_peek_cqe.restype = ctypes.c_int
        lib.io_uring_cqe_seen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.io_uring_cqe_seen.restype = None

    def _submit_wave(self, wave_len: int) -> None:
        submitted = 0
        while submitted < wave_len:
            rc = int(self._lib.io_uring_submit_and_wait(self._ring_ptr, wave_len))
            if rc < 0:
                if -rc == errno.EINTR:
                    continue
                self.close()
                raise OSError(-rc, f"io_uring_submit_and_wait failed: {os.strerror(-rc)}")
            if rc == 0:
                self.close()
                raise OSError(
                    errno.EIO,
                    f"io_uring_submit_and_wait stalled ({submitted}/{wave_len})",
                )
            submitted += rc

    def _reap_n(self, count: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        cqe_ptr = ctypes.c_void_p()
        while len(out) < count:
            rc = int(self._lib.io_uring_wait_cqe(self._ring_ptr, ctypes.byref(cqe_ptr)))
            if rc < 0:
                if -rc == errno.EINTR:
                    continue
                self.close()
                raise OSError(-rc, f"io_uring_wait_cqe failed: {os.strerror(-rc)}")
            if not cqe_ptr.value:
                self.close()
                raise OSError(errno.EIO, "io_uring_wait_cqe returned NULL CQE pointer")
            cqe = IoUringCqe.from_address(int(cqe_ptr.value))
            out.append((int(cqe.user_data), int(cqe.res)))
            self._lib.io_uring_cqe_seen(self._ring_ptr, cqe_ptr)
        return out

    def submit_batch_rw(
        self,
        ops: list[tuple[int, int, int, int, int, int]],
        *,
        stats: IOStats | None = None,
        require_aligned_resubmit: bool = False,
        align: int = ODIRECT_ALIGNMENT_BYTES,
    ) -> list[int]:
        if self._closed:
            raise RuntimeError("LibUringRing is closed.")
        if not ops:
            return []
        results = [0] * len(ops)
        pending = [
            (i, op, fd, off, addr, length, ws)
            for i, (op, fd, off, addr, length, ws) in enumerate(ops)
        ]
        while pending:
            wave = pending[: self.sq_entries]
            pending = pending[self.sq_entries :]
            for seq, (_, op, fd, off, addr, length, ws) in enumerate(wave):
                sqe_ptr = self._lib.io_uring_get_sqe(self._ring_ptr)
                if not sqe_ptr:
                    raise OSError(errno.EBUSY, "io_uring_get_sqe returned NULL")
                if op == IORING_OP_READ:
                    self._lib.io_uring_prep_read(sqe_ptr, fd, ctypes.c_void_p(addr), length, off)
                elif op == IORING_OP_WRITE:
                    self._lib.io_uring_prep_write(sqe_ptr, fd, ctypes.c_void_p(addr), length, off)
                    if self.allow_sqe_write_stream and ws > 0:
                        ctypes.cast(sqe_ptr, ctypes.POINTER(IoUringSqe)).contents.write_stream = (
                            int(ws) & 0xFF
                        )
                else:
                    raise ValueError(f"Unsupported opcode for submit_batch_rw: {op}")
                self._lib.io_uring_sqe_set_data64(sqe_ptr, seq)
                if stats is not None:
                    stats.sqe_count += 1
                    if op == IORING_OP_WRITE and self.allow_sqe_write_stream and ws > 0:
                        stats.sqe_write_stream_applied += 1
            self._submit_wave(len(wave))
            for user_data, res in self._reap_n(len(wave)):
                orig_idx, op, fd, off, addr, length, ws = wave[user_data]
                if res < 0:
                    if stats is not None:
                        stats.cqe_errors += 1
                    self.close()
                    raise OSError(-res, f"io_uring op={op} failed: {os.strerror(-res)}")
                results[orig_idx] += res
                if res == 0 and length > 0:
                    if stats is not None:
                        stats.cqe_errors += 1
                    self.close()
                    raise OSError(errno.EIO, f"io_uring unexpected 0-byte transfer (len={length})")
                if res < length:
                    nxt_off, nxt_addr, nxt_len = off + res, addr + res, length - res
                    if require_aligned_resubmit and not is_page_aligned(
                        nxt_addr, nxt_len, nxt_off, align
                    ):
                        if stats is not None:
                            stats.cqe_errors += 1
                        self.close()
                        raise OSError(
                            errno.EINVAL,
                            f"unaligned O_DIRECT short transfer (res={res}, len={length}, off={off})",
                        )
                    pending.append((orig_idx, op, fd, nxt_off, nxt_addr, nxt_len, ws))
        return results

    def submit_fsync(self, fd: int, *, stats: IOStats | None = None) -> float:
        if self._closed:
            raise RuntimeError("LibUringRing is closed.")
        t0 = time.perf_counter()
        sqe_ptr = self._lib.io_uring_get_sqe(self._ring_ptr)
        if not sqe_ptr:
            self.close()
            raise OSError(errno.EBUSY, "io_uring_get_sqe returned NULL")
        self._lib.io_uring_prep_fsync(sqe_ptr, fd, 0)
        self._lib.io_uring_sqe_set_data64(sqe_ptr, 0)
        if stats is not None:
            stats.sqe_count += 1
        self._submit_wave(1)
        (_, res) = self._reap_n(1)[0]
        if res < 0:
            if stats is not None:
                stats.cqe_errors += 1
            raise OSError(-res, f"io_uring fsync failed: {os.strerror(-res)}")
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._lib.io_uring_queue_exit(self._ring_ptr)

    def __enter__(self) -> LibUringRing:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
