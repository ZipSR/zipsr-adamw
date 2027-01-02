# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Streaming 0 B/p periodic rollout weight hash/CRC verifier (Layer 2, non-anchor guard)."""
from __future__ import annotations

import ctypes
import hashlib
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

import torch

from .bridges import AnchorFullSyncRequired, format_vllm_cache_salt

DEFAULT_ROLLOUT_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB streaming window (0 B/p host snapshot)
VALID_ROLLOUT_ALGOS = ("crc32", "chunked_blake3", "sha256")


@dataclass(frozen=True)
class RolloutStamp:
    """Immutable version stamp bound into rollout digest domain separation."""

    branch_tag: str
    head_ver: int
    layout_sig_u64: int

    def cache_salt(self) -> str:
        return format_vllm_cache_salt(self.branch_tag, int(self.head_ver), int(self.layout_sig_u64))


@dataclass(frozen=True)
class RolloutDigestResult:
    """Rollout-side digest paired with its reported version stamp."""

    digest: str
    stamp: RolloutStamp
    algorithm: str


@dataclass(frozen=True)
class RolloutMismatchEvent:
    """Structured mismatch payload emitted to `on_mismatch` before fail-closed abort."""

    sync_step: int
    algorithm: str
    expected_digest: str
    actual_digest: str
    expected_stamp: RolloutStamp
    actual_stamp: RolloutStamp
    reason: Literal["digest_mismatch", "stamp_mismatch"]


@dataclass(frozen=True)
class RolloutHashConfig:
    """Configuration for lightweight periodic rollout hash/CRC verification.

    Note: `crc32` is non-cryptographic (error detection only, NOT collision-resistant)
    and never replaces full-tensor `>= 256-bit` anchor verification in `sync/bridges.py`.
    """

    verify_every_n_steps: int = 0
    algorithm: Literal["crc32", "chunked_blake3", "sha256"] = "crc32"
    chunk_bytes: int = DEFAULT_ROLLOUT_CHUNK_BYTES
    branch_tag: str = "main"

    def __post_init__(self) -> None:
        if int(self.verify_every_n_steps) < 0:
            raise ValueError(f"verify_every_n_steps must be >= 0, got {self.verify_every_n_steps}")
        if self.algorithm not in VALID_ROLLOUT_ALGOS:
            raise ValueError(f"Unsupported rollout hash algorithm={self.algorithm!r}; expected {VALID_ROLLOUT_ALGOS}")
        if int(self.chunk_bytes) <= 0:
            raise ValueError(f"chunk_bytes must be > 0, got {self.chunk_bytes}")


class StreamingRolloutHasher:
    """Fixed-window streaming digest state retaining zero tensor references (0 B/p)."""

    def __init__(
        self,
        algorithm: str,
        stamp: RolloutStamp,
        *,
        chunk_bytes: int = DEFAULT_ROLLOUT_CHUNK_BYTES,
        chunk_hasher_fn: Callable[[str, bytes], str] | None = None,
    ) -> None:
        if algorithm not in VALID_ROLLOUT_ALGOS:
            raise ValueError(f"Unsupported rollout hash algorithm={algorithm!r}")
        self.algorithm = algorithm
        self.stamp = stamp
        self.chunk_bytes = int(chunk_bytes)
        self._crc = 0
        self._sha = hashlib.sha256() if algorithm == "sha256" else None
        self._b3: Any | None = None
        self._chunk_hasher_fn = chunk_hasher_fn
        if algorithm == "chunked_blake3" and chunk_hasher_fn is None:
            try:
                import blake3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "algorithm='chunked_blake3' requires either chunk_hasher_fn or optional 'blake3' package; "
                    "refusing silent downgrade."
                ) from exc
            self._b3 = blake3.blake3()
        self._feed_bytes(f"ZIPSR_ROLLOUT_V1|{stamp.cache_salt()}\n".encode())

    def _feed_bytes(self, data: bytes | memoryview) -> None:
        if self.algorithm == "crc32":
            self._crc = zlib.crc32(data, self._crc) & 0xFFFFFFFF
        elif self.algorithm == "sha256":
            assert self._sha is not None
            self._sha.update(data)
        elif self._chunk_hasher_fn is not None:
            raw = bytes(data)
            step_hex = self._chunk_hasher_fn(self.algorithm, raw)
            self._crc = zlib.crc32(step_hex.encode("ascii"), self._crc) & 0xFFFFFFFF
            if self._sha is None:
                self._sha = hashlib.sha256()
            self._sha.update(step_hex.encode("ascii"))
        else:
            assert self._b3 is not None
            self._b3.update(data)

    def update_tensor(self, name: str, tensor: torch.Tensor) -> None:
        """Stream tensor metadata and raw bytes in fixed `chunk_bytes` slices (no retention)."""
        self._feed_bytes(f"{name}|{tuple(int(d) for d in tensor.shape)}|{tensor.dtype}\n".encode())
        flat_u8 = tensor.detach().contiguous().view(-1).view(torch.uint8)
        nbytes = int(flat_u8.numel())
        if nbytes == 0:
            return
        if flat_u8.device.type == "cpu":
            base_ptr = flat_u8.data_ptr()
            for off in range(0, nbytes, self.chunk_bytes):
                span = min(self.chunk_bytes, nbytes - off)
                self._feed_bytes(ctypes.string_at(base_ptr + off, span))
            return
        stage = torch.empty((min(nbytes, self.chunk_bytes),), dtype=torch.uint8, device="cpu")
        stage_ptr = stage.data_ptr()
        for off in range(0, nbytes, self.chunk_bytes):
            src = flat_u8[off : min(off + self.chunk_bytes, nbytes)]
            span = int(src.numel())
            stage[:span].copy_(src, non_blocking=False)
            self._feed_bytes(ctypes.string_at(stage_ptr, span))

    def hexdigest(self) -> str:
        if self.algorithm == "crc32":
            return f"{self._crc:08x}"
        if self.algorithm == "sha256" or self._chunk_hasher_fn is not None:
            assert self._sha is not None
            return self._sha.hexdigest()
        assert self._b3 is not None
        return str(self._b3.hexdigest())


def compute_streaming_rollout_digest(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    stamp: RolloutStamp,
    *,
    algorithm: str = "crc32",
    chunk_bytes: int = DEFAULT_ROLLOUT_CHUNK_BYTES,
    chunk_hasher_fn: Callable[[str, bytes], str] | None = None,
) -> RolloutDigestResult:
    """Compute a streaming `RolloutDigestResult` without building a host snapshot dict."""
    hasher = StreamingRolloutHasher(
        algorithm, stamp, chunk_bytes=chunk_bytes, chunk_hasher_fn=chunk_hasher_fn
    )
    for nm, t in named_tensors:
        hasher.update_tensor(nm, t)
    return RolloutDigestResult(digest=hasher.hexdigest(), stamp=stamp, algorithm=algorithm)


class PeriodicRolloutHashHook:
    """Periodic fail-closed rollout weight hash/CRC verifier invoked before commit."""

    def __init__(
        self,
        config: RolloutHashConfig,
        *,
        rollout_digest_fn: Callable[[RolloutStamp, str, int], RolloutDigestResult] | None = None,
        on_mismatch: Callable[[RolloutMismatchEvent], None] | None = None,
        chunk_hasher_fn: Callable[[str, bytes], str] | None = None,
    ) -> None:
        self.config = config
        self.rollout_digest_fn = rollout_digest_fn
        self.on_mismatch = on_mismatch
        self.chunk_hasher_fn = chunk_hasher_fn
        self._active: StreamingRolloutHasher | None = None
        self._active_stamp: RolloutStamp | None = None

    def should_verify(self, sync_step: int) -> bool:
        n = int(self.config.verify_every_n_steps)
        return n > 0 and (int(sync_step) % n) == 0

    def begin_step(self, sync_step: int, stamp: RolloutStamp) -> bool:
        if not self.should_verify(sync_step):
            self._active = None
            self._active_stamp = None
            return False
        self._active_stamp = stamp
        self._active = StreamingRolloutHasher(
            self.config.algorithm,
            stamp,
            chunk_bytes=self.config.chunk_bytes,
            chunk_hasher_fn=self.chunk_hasher_fn,
        )
        return True

    def observe_tensor(self, name: str, tensor: torch.Tensor) -> None:
        if self._active is not None:
            self._active.update_tensor(name, tensor)

    def verify_and_finish(self, sync_step: int) -> dict[str, Any]:
        if self._active is None or self._active_stamp is None:
            reason = "disabled" if int(self.config.verify_every_n_steps) == 0 else "non_verify_step"
            return {"verified": False, "skipped_reason": reason}
        hasher, exp_stamp = self._active, self._active_stamp
        self._active = None
        self._active_stamp = None
        exp_digest = hasher.hexdigest()
        if self.rollout_digest_fn is None:
            raise ValueError("PeriodicRolloutHashHook requires rollout_digest_fn on verification steps.")
        res = self.rollout_digest_fn(exp_stamp, self.config.algorithm, self.config.chunk_bytes)
        if res.stamp != exp_stamp:
            ev = RolloutMismatchEvent(sync_step, self.config.algorithm, exp_digest, res.digest, exp_stamp, res.stamp, "stamp_mismatch")
            if self.on_mismatch is not None:
                self.on_mismatch(ev)
            raise AnchorFullSyncRequired(f"rollout_stamp_mismatch:{exp_stamp.cache_salt()}!={res.stamp.cache_salt()}")
        if res.digest != exp_digest:
            ev = RolloutMismatchEvent(sync_step, self.config.algorithm, exp_digest, res.digest, exp_stamp, res.stamp, "digest_mismatch")
            if self.on_mismatch is not None:
                self.on_mismatch(ev)
            raise AnchorFullSyncRequired(f"rollout_digest_mismatch:{self.config.algorithm}:{exp_digest[:16]}!={res.digest[:16]}")
        return {
            "verified": True,
            "algorithm": self.config.algorithm,
            "digest_prefix": exp_digest[:16],
            "stamp": exp_stamp.cache_salt(),
        }


__all__ = [
    "DEFAULT_ROLLOUT_CHUNK_BYTES",
    "PeriodicRolloutHashHook",
    "RolloutDigestResult",
    "RolloutHashConfig",
    "RolloutMismatchEvent",
    "RolloutStamp",
    "StreamingRolloutHasher",
    "VALID_ROLLOUT_ALGOS",
    "compute_streaming_rollout_digest",
]
