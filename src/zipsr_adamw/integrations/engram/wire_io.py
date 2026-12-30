# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-numpy streaming `a2o.engram_dual_v1` SafeTensors exporter/validator (`WBF-ENG-04/06`)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ...sync.safetensors_stream import (
    compute_canonical_weights_sha256,
    guard_safetensors_path,
    hash_single_tensor_stream,
    read_safetensors_stream,
    stream_tensor_to_file,
    write_safetensors_stream,
)
from .hash_slots import HASH_2GRAM_EXPR, HASH_3GRAM_EXPR, HASH_ALGORITHM_ID

WIRE_FORMAT_VERSION = "a2o.engram_dual_v1"
SLEEK_MIN_VERSION = "0.2.3"
SLEEK_TESTED_PUBLIC = "0.3.0"
_DATA_ALIGN = 256
_PAGE_ALIGN = 16_384
_ENGRAM_DTYPE_OVERRIDES: dict[str, str] = {"engram.head_seeds": "U64"}
_GATE_KEYS = ("ctx_k_w", "ctx_q_w", "gate_w", "norm_w", "proj_w")
REQUIRED_V1_TENSORS: tuple[str, ...] = (
    "engram.head_offsets",
    "engram.head_primes",
    "engram.head_seeds",
    "engram.nfkc_vocab_map",
    "engram.table",
    *(f"engram.in_gate.{k}" for k in _GATE_KEYS),
    *(f"engram.out_gate.{k}" for k in _GATE_KEYS),
)
_stream_tensor_to_file = stream_tensor_to_file


def export_engram_dual_v1(
    tensors: Mapping[str, torch.Tensor],
    out_path: Path,
    *,
    manifest_path: Path | None = None,
    base_dir: Path | None = None,
    r_theta_frozen_sha256: str,
    lazy_flush_idempotent_verified: bool,
    r_theta_frozen_verified: bool,
) -> dict[str, Any]:
    """Export `a2o.engram_dual_v1` zero-copy streaming SafeTensors + manifest (`WBF-ENG-04/06`)."""
    if not lazy_flush_idempotent_verified or not r_theta_frozen_verified:
        raise RuntimeError("Export requires lazy_flush_idempotent_verified and r_theta_frozen_verified.")
    missing = [k for k in REQUIRED_V1_TENSORS if k not in tensors]
    if missing:
        raise ValueError(f"Missing required {WIRE_FORMAT_VERSION} tensor(s): {missing}")
    if tensors["engram.table"].dtype != torch.bfloat16:
        raise ValueError(f"engram.table must be pure BF16, got {tensors['engram.table'].dtype}.")
    safe_out = guard_safetensors_path(Path(out_path), "output", base_dir=base_dir)
    keys = sorted(k for k in tensors.keys() if not k.startswith("__"))
    meta = {
        "format": WIRE_FORMAT_VERSION,
        "hash_algorithm": HASH_ALGORITHM_ID,
        "hash_2gram_expr": HASH_2GRAM_EXPR,
        "hash_3gram_expr": HASH_3GRAM_EXPR,
        "lazy_flush_idempotent_verified": "true",
        "r_theta_frozen_verified": "true",
        "r_theta_frozen_sha256": str(r_theta_frozen_sha256),
        "table_sha256": hash_single_tensor_stream(tensors["engram.table"]),
        "weights_sha256": compute_canonical_weights_sha256(tensors, dtype_overrides=_ENGRAM_DTYPE_OVERRIDES),
        "sleek_min_version": SLEEK_MIN_VERSION,
        "sleek_tested_public": SLEEK_TESTED_PUBLIC,
    }
    file_sha, total_bytes = write_safetensors_stream(
        safe_out,
        keys,
        tensors,
        metadata=meta,
        dtype_overrides=_ENGRAM_DTYPE_OVERRIDES,
        tensor_align=_DATA_ALIGN,
        page_align=_PAGE_ALIGN,
        tmp_prefix=".engram_",
    )
    manifest: dict[str, Any] = {
        **meta,
        "file_path": safe_out.name,
        "file_sha256": file_sha,
        "total_bytes": total_bytes,
        "tensor_count": len(keys),
    }
    if manifest_path is not None:
        safe_m = guard_safetensors_path(Path(manifest_path), "manifest", base_dir=base_dir)
        safe_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def read_engram_dual_v1(
    path: Path, *, base_dir: Path | None = None
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Validate and load `a2o.engram_dual_v1` SafeTensors (`U64 -> int64`, CVE-2026-65920 safe)."""
    return read_safetensors_stream(path, base_dir=base_dir)


__all__ = [
    "REQUIRED_V1_TENSORS", "SLEEK_MIN_VERSION", "SLEEK_TESTED_PUBLIC",
    "WIRE_FORMAT_VERSION", "export_engram_dual_v1", "read_engram_dual_v1",
]
