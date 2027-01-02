# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for atomic checkpoint IO, strict SafeTensors headers, ZDR2 deltas, and TLA+ traces."""
from __future__ import annotations
from tests.conftest import require_optional_module

import importlib.util
import json
import os
import stat
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

import zipsr_adamw
from zipsr_adamw.sync.checkpoint_io import (
    _atomic_torch_save,
    _atomic_write_bytes,
    _reject_symlink,
)
from zipsr_adamw.sync.delta_artifact import (
    ZDELTA_MAGIC,
    _apply_bf16_ulp_int64_inplace,
    apply_zipsr_delta,
    export_delta,
    export_zipsr_delta,
    pack_ulp_diff_bytes,
    swap_zipsr_delta,
    unpack_ulp_diff_bytes,
)
from zipsr_adamw.sync.safetensors_stream import atomic_stream_write, read_safetensors_stream

SEED_BASE = 4201
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_raw_st(path: Path, header_bytes: bytes, payload: bytes) -> None:
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


def test_atomic_fsync_order_and_failure_cleanup(tmp_path: Path) -> None:
    events: list[tuple[str, str]] = []
    orig_fsync = os.fsync
    orig_replace = os.replace
    target = tmp_path / "ckpt.bin"

    def _rec_fsync(fd: int) -> None:
        st_mode = os.fstat(fd).st_mode
        kind = "dir_fsync" if stat.S_ISDIR(st_mode) else "file_fsync"
        events.append((kind, str(fd)))
        orig_fsync(fd)

    def _rec_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        events.append(("replace", Path(dst).name))
        orig_replace(src, dst)

    os.fsync = _rec_fsync  # type: ignore[assignment]
    os.replace = _rec_replace  # type: ignore[assignment]
    try:
        _atomic_write_bytes(target, b"hello")
        assert [e[0] for e in events] == ["file_fsync", "replace", "dir_fsync"]
        events.clear()
        _atomic_torch_save({"k": torch.tensor([1.0, 2.0])}, tmp_path / "m.pt")
        assert [e[0] for e in events] == ["file_fsync", "replace", "dir_fsync"]
        events.clear()
        atomic_stream_write(tmp_path / "s.safetensors", lambda fh: fh.write(b"abc"))
        assert [e[0] for e in events] == ["file_fsync", "replace", "dir_fsync"]
    finally:
        os.fsync = orig_fsync  # type: ignore[assignment]
        os.replace = orig_replace  # type: ignore[assignment]

    target.write_bytes(b"original")

    def _fail_replace(_src: str | os.PathLike[str], _dst: str | os.PathLike[str]) -> None:
        raise OSError("injected rename failure")

    os.replace = _fail_replace  # type: ignore[assignment]
    try:
        with pytest.raises(OSError, match="injected rename failure"):
            _atomic_write_bytes(target, b"new")
    finally:
        os.replace = orig_replace  # type: ignore[assignment]
    assert target.read_bytes() == b"original"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".ckpt.bin.tmp.")]


def test_atomic_write_respects_umask_modes(tmp_path: Path) -> None:
    prev_umask = os.umask(0o022)
    try:
        p_022 = tmp_path / "mode_022.bin"
        _atomic_write_bytes(p_022, b"ok")
        assert stat.S_IMODE(p_022.stat().st_mode) == 0o644
        s_022 = tmp_path / "s_022.bin"
        atomic_stream_write(s_022, lambda fh: fh.write(b"ok"))
        assert stat.S_IMODE(s_022.stat().st_mode) == 0o644
        os.umask(0o077)
        p_077 = tmp_path / "mode_077.bin"
        _atomic_write_bytes(p_077, b"secret")
        assert stat.S_IMODE(p_077.stat().st_mode) == 0o600
        s_077 = tmp_path / "s_077.bin"
        atomic_stream_write(s_077, lambda fh: fh.write(b"secret"))
        assert stat.S_IMODE(s_077.stat().st_mode) == 0o600
    finally:
        os.umask(prev_umask)


def test_strict_safetensors_header_rejects_all_malformed(tmp_path: Path) -> None:
    bad_cases: list[tuple[str, bytes, bytes]] = [
        ("neg_shape_even", json.dumps({"w": {"dtype": "BF16", "shape": [-2, -2], "data_offsets": [0, 8]}}).encode(), b"\x00" * 8),
        ("missing_shape", json.dumps({"w": {"dtype": "BF16", "data_offsets": [0, 4]}}).encode(), b"\x00" * 4),
        ("metadata_list", json.dumps({"__metadata__": ["bad"]}).encode(), b""),
        ("badutf8", b"\xff\xfe\xfd\xfc", b""),
        ("gap_ok", json.dumps({"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}, "b": {"dtype": "U8", "shape": [2], "data_offsets": [4, 6]}}).encode(), b"\x00" * 6),
        ("float_shape", json.dumps({"w": {"dtype": "U8", "shape": [2.0], "data_offsets": [0, 2]}}).encode(), b"\x00" * 2),
        ("metadata_nonstr", json.dumps({"__metadata__": {"k": 123}}).encode(), b""),
        ("bool_shape", json.dumps({"w": {"dtype": "U8", "shape": [True], "data_offsets": [0, 1]}}).encode(), b"\x00"),
        ("overlap", json.dumps({"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}, "b": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]}}).encode(), b"\x00" * 3),
        ("trailing_gap", json.dumps({"a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode(), b"\x00" * 4),
    ]
    for name, hdr, pay in bad_cases:
        p = tmp_path / f"{name}.safetensors"
        _write_raw_st(p, hdr, pay)
        with pytest.raises(ValueError):
            read_safetensors_stream(p)

    good = tmp_path / "good.safetensors"
    good_hdr = json.dumps({"__metadata__": {"ver": "1"}, "a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    _write_raw_st(good, good_hdr, b"\x00" * 4)
    tensors, md = read_safetensors_stream(good)
    assert "a" in tensors and md == {"ver": "1"}


def test_zdr2_int64_index_bounds_and_no_truncation() -> None:
    torch.manual_seed(SEED_BASE)
    w = torch.randn(16, dtype=torch.bfloat16)
    orig = w.clone()
    _apply_bf16_ulp_int64_inplace(w, "w", torch.tensor([2, 5], dtype=torch.int64), torch.tensor([1, 2], dtype=torch.int16), 1)
    assert not torch.equal(w[2].view(torch.uint16), orig[2].view(torch.uint16))
    assert not torch.equal(w[5].view(torch.uint16), orig[5].view(torch.uint16))
    snap = w.clone()
    for bad_idx in ((1 << 32) + 5, -1, 16):
        with pytest.raises(ValueError, match="out of bounds"):
            _apply_bf16_ulp_int64_inplace(w, "w", torch.tensor([bad_idx], dtype=torch.int64), torch.tensor([1], dtype=torch.int16), 1)
        assert torch.equal(w.view(torch.uint16), snap.view(torch.uint16))


class _TiedBufModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.embed.weight.data = self.embed.weight.data.to(torch.bfloat16)
        self.head = nn.Linear(8, 16, bias=False)
        self.head.weight = self.embed.weight
        self.proj = nn.Linear(8, 8, bias=False)
        self.proj.weight.data = self.proj.weight.data.to(torch.bfloat16)
        self.register_buffer("scale_buf", torch.tensor([1.0, 2.0], dtype=torch.float32))


def test_delta_buffers_tied_atomic_swap_version_and_guards(tmp_path: Path) -> None:
    require_optional_module("safetensors")
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.manual_seed(SEED_BASE + 1)
    base = _TiedBufModule()
    ft_a = _TiedBufModule()
    ft_b = _TiedBufModule()
    ft_a.load_state_dict(base.state_dict())
    ft_b.load_state_dict(base.state_dict())
    with torch.no_grad():
        ft_a.embed.weight.add_(torch.tensor(0.25, dtype=torch.bfloat16))
        ft_a.proj.weight.view(-1)[:4].add_(torch.tensor(0.5, dtype=torch.bfloat16))
        ft_b.proj.weight.add_(torch.tensor(0.5, dtype=torch.bfloat16))
    d_a = tmp_path / "da.safetensors"
    d_b = tmp_path / "db.safetensors"
    export_zipsr_delta(base.state_dict(), ft_a.state_dict(), d_a)
    export_zipsr_delta(base.state_dict(), ft_b.state_dict(), d_b)
    with safe_open(str(d_a), framework="pt", device="cpu") as fh:
        meta = dict(fh.metadata() or {})
    assert meta["zipsr_version"] == zipsr_adamw.__version__
    assert meta["include_buffers"] == "true"
    assert "0.2.9p1" not in meta["zipsr_version"]

    # Roundtrip with buffer + tied weights (must not double-apply tied weight).
    w_base = {k: v.detach().clone() for k, v in base.state_dict().items()}
    apply_zipsr_delta(base, d_a)
    assert torch.equal(base.embed.weight.view(torch.uint16), ft_a.embed.weight.view(torch.uint16))
    assert base.head.weight is base.embed.weight

    # Tampered buffer triggers base fingerprint mismatch.
    bad_buf_m = _TiedBufModule()
    bad_buf_m.load_state_dict(w_base)
    bad_buf_m.scale_buf.add_(1.0)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        apply_zipsr_delta(bad_buf_m, d_a)

    # Atomic swap failure leaves every parameter bit-identical to pre-swap state.
    d_bad = tmp_path / "dbad.safetensors"
    with safe_open(str(d_b), framework="pt", device="cpu") as fh:
        b_meta = dict(fh.metadata() or {})
        b_tensors = {k: fh.get_tensor(k) for k in fh.keys()}
    b_manifest = json.loads(b_meta["tensor_manifest_json"])
    b_manifest["proj.weight"] = {"encoding": "zdr2_sparse", "orig_dtype": "bf16", "shape": [8, 8], "nnz": 1, "max_abs_ulp": 1}
    b_tensors.pop("proj.weight.__zdr2_dense", None)
    b_tensors["proj.weight.__zdr2_idx"] = torch.tensor([(1 << 32) + 2], dtype=torch.int64)
    b_tensors["proj.weight.__zdr2_ulp"] = torch.tensor([1], dtype=torch.int16)
    b_meta["tensor_manifest_json"] = json.dumps(b_manifest, sort_keys=True)
    save_file(b_tensors, str(d_bad), metadata=b_meta)

    pre_swap = {k: v.detach().clone() for k, v in base.state_dict().items()}
    with pytest.raises(ValueError, match="out of bounds"):
        swap_zipsr_delta(base, d_a, d_bad)
    for k, v in base.state_dict().items():
        assert torch.equal(v.view(torch.uint8), pre_swap[k].view(torch.uint8)), f"non-atomic swap mutated {k}"

    # Missing sha256 in .zdelta raises ValueError (never KeyError); unknown kwargs rejected.
    b_sd = {"w": torch.randn(4, dtype=torch.bfloat16)}
    f_sd = {"w": b_sd["w"] + 0.1}
    blob, _ = pack_ulp_diff_bytes(b_sd, f_sd, compression="raw")
    pos = len(ZDELTA_MAGIC)
    (hlen,) = struct.unpack("<Q", blob[pos : pos + 8])
    hdr = json.loads(blob[pos + 8 : pos + 8 + hlen].decode("utf-8"))
    hdr["entries"][0].pop("sha256", None)
    hb = json.dumps(hdr, sort_keys=True).encode("utf-8")
    with pytest.raises(ValueError, match="missing required"):
        unpack_ulp_diff_bytes(b_sd, ZDELTA_MAGIC + struct.pack("<Q", len(hb)) + hb + blob[pos + 8 + hlen :])
    with pytest.raises(ValueError, match="Unsupported export_delta kwargs"):
        export_delta(b_sd, f_sd, tmp_path / "x.zdelta", fmt="ulp-diff", unknown_kw=123)

    # Parent symlink rejection with base_dir=None.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        _reject_symlink(sym_dir / "file.bin", "output")


def test_formal_readme_paths_and_tla_reshard_bijection() -> None:
    readme = (_REPO_ROOT / "formal" / "README.md").read_text(encoding="utf-8")
    assert "async_dcp.py" not in readme and "delta_sync.py" not in readme
    for rel in (
        "src/zipsr_adamw/sync/checkpoint_io.py",
        "src/zipsr_adamw/sync/delta_artifact.py",
        "src/zipsr_adamw/distributed/dcp_block128.py",
        "src/zipsr_adamw/sync/ring_slice_table.py",
    ):
        assert rel in readme and (_REPO_ROOT / rel).is_file()

    script_p = _REPO_ROOT / "scripts" / "verify_tla_trace_refinement.py"
    spec = importlib.util.spec_from_file_location("verify_tla_trace_refinement", script_p)
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert len(mod._emit_async_delta_sync_trace()) >= 4
    assert len(mod._emit_async_dcp_trace()) >= 4
    assert len(mod._emit_zero3_trace()) >= 4
    with pytest.raises(RuntimeError, match="Inv_ReshardBijection violated"):
        mod._emit_zero3_trace(owners_w4_override=[0, 1, 1, 3])
    with pytest.raises(RuntimeError, match="Inv_ReshardBijection violated"):
        mod._emit_zero3_trace(owners_w2_override=[0, 0, 0, 0])
