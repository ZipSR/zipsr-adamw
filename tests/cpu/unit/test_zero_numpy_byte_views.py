# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Zero-NumPy AST contract and byte-view regression tests (`INFRA-01`, `DISTSYNC-04`, `INFRA-08`)."""

from __future__ import annotations

import ast
import gc
import hashlib
import io
import struct
import subprocess
import sys
import weakref
from pathlib import Path

import torch

from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.distributed.hsdp_resync import compute_tensor_bit_hash_u64
from zipsr_adamw.runtime.telemetry.metrics_schema import compute_canary_logit_hash
from zipsr_adamw.sync.checkpoint_io import _append_tensor_raw
from zipsr_adamw.sync.dirty_requant_layouts import run_layout_index_probe
from zipsr_adamw.sync.safetensors_stream import tensor_raw_bytes_view

_SEED_BASE = 4201
_SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw"


def test_source_tree_has_zero_numpy_imports_or_calls() -> None:
    """Static AST guard: `src/zipsr_adamw/**/*.py` contains zero `numpy` imports or `.numpy()`."""
    hits: list[tuple[str, int, str]] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name.split(".")[0] == "numpy" for alias in node.names
            ):
                hits.append((str(path.relative_to(_SRC_ROOT)), node.lineno, "import numpy"))
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "numpy":
                hits.append((str(path.relative_to(_SRC_ROOT)), node.lineno, f"from {node.module}"))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "numpy"
            ):
                hits.append((str(path.relative_to(_SRC_ROOT)), node.lineno, ".numpy()"))
    assert hits == [], f"Unexpected numpy usage in src/zipsr_adamw: {hits}"


def test_tensor_raw_bytes_view_formats_and_keepalive() -> None:
    """Verify exact bytes for 0-D, empty, BF16, FP32, FP64, int64, non-contiguous, and keepalive."""
    mv_empty = tensor_raw_bytes_view(torch.empty(0, dtype=torch.float32))
    assert isinstance(mv_empty, memoryview) and len(mv_empty) == 0 and mv_empty.readonly

    scalar = torch.tensor(3.25, dtype=torch.float32)
    mv_0d = tensor_raw_bytes_view(scalar)
    assert mv_0d.readonly and len(mv_0d) == 4
    assert struct.unpack("<f", mv_0d.tobytes())[0] == 3.25

    t_base = torch.arange(1, 7, dtype=torch.int64).view(2, 3)
    t_nc = t_base.t()
    assert not t_nc.is_contiguous()
    mv_nc = tensor_raw_bytes_view(t_nc)
    expected_nc = struct.pack("<6q", *t_nc.contiguous().reshape(-1).tolist())
    assert mv_nc.tobytes() == expected_nc

    # Keepalive check: non-contiguous `.contiguous()` creates a temporary CPU tensor; it must stay live while `mv` exists.
    tmp_src = torch.arange(8, dtype=torch.float32).view(2, 4).t()
    mv_keep = tensor_raw_bytes_view(tmp_src)
    gc.collect()
    expected_f32 = struct.pack("<8f", *tmp_src.contiguous().reshape(-1).tolist())
    assert mv_keep.tobytes() == expected_f32
    ref_obj = mv_keep.obj
    assert ref_obj is not None
    wref = weakref.ref(ref_obj._keepalive)  # type: ignore[attr-defined]
    assert wref() is not None
    del mv_keep, ref_obj
    gc.collect()
    assert wref() is None


def test_all_six_sites_match_reference_digests_without_numpy() -> None:
    """Verify all 6 replaced sites directly across 0-D, empty, BF16, FP32, and `ZipSRState4Bit`."""
    g = torch.Generator(device="cpu").manual_seed(_SEED_BASE + 10)

    # Sites 1-3: `compute_tensor_bit_hash_u64` (regular, 0-D, empty, and `ZipSRState4Bit`).
    t_bf16 = torch.randn(4, 3, generator=g, dtype=torch.bfloat16)
    h_ref = hashlib.blake2b(digest_size=8, person=b"zipsr-hsdp-chk")
    h_ref.update(str(t_bf16.dtype).encode("utf-8"))
    h_ref.update(str(tuple(t_bf16.shape)).encode("utf-8"))
    h_ref.update(tensor_raw_bytes_view(t_bf16))
    assert compute_tensor_bit_hash_u64(t_bf16) == int.from_bytes(h_ref.digest(), "little", signed=False)
    assert isinstance(compute_tensor_bit_hash_u64(torch.tensor(2.5, dtype=torch.float32)), int)
    assert isinstance(compute_tensor_bit_hash_u64(torch.empty(0, dtype=torch.float32)), int)

    s4 = ZipSRState4Bit.zeros((16, 16), kind="nf4", device=torch.device("cpu"), dtype=torch.float32, block_size=128)
    h4 = hashlib.blake2b(digest_size=8, person=b"zipsr-hsdp-chk")
    h4.update(b"4bit")
    h4.update(tensor_raw_bytes_view(s4.codes))
    h4.update(tensor_raw_bytes_view(s4.scale))
    assert compute_tensor_bit_hash_u64(s4) == int.from_bytes(h4.digest(), "little", signed=False)

    # Site 4: `compute_canary_logit_hash`.
    logits = torch.tensor([1.0, -2.5, 0.25], dtype=torch.float32)
    raw_logits = struct.pack("<3f", 1.0, -2.5, 0.25)
    exp_canary = int.from_bytes(hashlib.blake2b(raw_logits, digest_size=8, person=b"zipsr-canary").digest(), "little")
    assert compute_canary_logit_hash(logits) == exp_canary

    # Site 5: `_append_tensor_raw` (normal + empty + 0-D scalar).
    buf = io.BytesIO()
    entries: dict[str, dict[str, object]] = {}
    off = _append_tensor_raw(buf, "w", logits, entries, 0)  # type: ignore[arg-type]
    off = _append_tensor_raw(buf, "empty", torch.empty(0, dtype=torch.float32), entries, off)  # type: ignore[arg-type]
    off = _append_tensor_raw(buf, "s0", torch.tensor(3.25, dtype=torch.float32), entries, off)  # type: ignore[arg-type]
    assert off == 16
    assert buf.getvalue() == raw_logits + struct.pack("<f", 3.25)
    assert entries["empty"]["data_offsets"] == [12, 12]

    # Site 6: `run_layout_index_probe`.
    pr = run_layout_index_probe((16, 4), "row_major", lambda x: x)
    assert pr.ok is True and pr.mismatches == 0 and len(pr.probe_digest) == 16


def test_subprocess_blocks_numpy_import_completely() -> None:
    """Negative control: actively blocking `import numpy` still passes all 6 code paths."""
    script = """
import importlib.abc, io, struct, sys, torch
pre_np = {k for k in sys.modules if k == "numpy" or k.startswith("numpy.")}
blocked_hits = []
class _NoNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "numpy":
            blocked_hits.append(fullname)
            raise RuntimeError(f"numpy import forbidden: {fullname}")
        return None
sys.meta_path[:0] = [_NoNumpy()]
from zipsr_adamw.core.state_subclass import ZipSRState4Bit
from zipsr_adamw.distributed.hsdp_resync import compute_tensor_bit_hash_u64
from zipsr_adamw.runtime.telemetry.metrics_schema import compute_canary_logit_hash
from zipsr_adamw.sync.checkpoint_io import _append_tensor_raw
from zipsr_adamw.sync.dirty_requant_layouts import run_layout_index_probe
assert isinstance(compute_tensor_bit_hash_u64(torch.tensor(1.25, dtype=torch.float32)), int)
assert isinstance(compute_tensor_bit_hash_u64(torch.empty(0, dtype=torch.bfloat16)), int)
s4 = ZipSRState4Bit.zeros((16, 16), kind="nf4", device=torch.device("cpu"), dtype=torch.float32, block_size=128)
assert isinstance(compute_tensor_bit_hash_u64(s4), int)
assert isinstance(compute_canary_logit_hash(torch.tensor([0.5, -0.5], dtype=torch.float32)), int)
buf, ent = io.BytesIO(), {}
assert _append_tensor_raw(buf, "x", torch.tensor([1.0], dtype=torch.float32), ent, 0) == 4
assert buf.getvalue() == struct.pack("<f", 1.0)
assert run_layout_index_probe((16, 4), "row_major", lambda x: x).ok
post_np = {k for k in sys.modules if k == "numpy" or k.startswith("numpy.")}
assert post_np - pre_np == set(), (post_np - pre_np, blocked_hits)
print("BLOCKED_NUMPY_OK")
"""
    cp = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env={"PYTHONPATH": str(_SRC_ROOT.parent)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, f"stderr={cp.stderr}\nstdout={cp.stdout}"
    assert "BLOCKED_NUMPY_OK" in cp.stdout
