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
"""Unit tests for checkpoint security: weights_only pickle rejection, zdelta bombs, shard traversal."""

from __future__ import annotations
from tests.conftest import require_optional_module

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.cli.convert import _load_obj
from zipsr_adamw.sync.delta_artifact import ZDELTA_MAGIC, apply_delta, pack_ulp_diff_bytes, unpack_ulp_diff_bytes
from zipsr_adamw.sync.checkpoint_io import _load_pt_safe, load_state_dict_source

class _UntrustedEvilPickle:
    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (eval, ("1+1",))

def test_weights_only_refuses_untrusted_pickle(tmp_path: Path) -> None:
    evil_pt = tmp_path / "evil.pt"
    torch.save(_UntrustedEvilPickle(), str(evil_pt))
    with pytest.raises(RuntimeError, match="weights_only=True"):
        _load_pt_safe(evil_pt)
    with pytest.raises(RuntimeError, match="weights_only=True"):
        _load_obj(evil_pt, fmt="pt")
    with pytest.warns(UserWarning, match="weights_only=False"):
        assert _load_pt_safe(evil_pt, allow_unsafe_pickle=True) == 2

def test_ulp_diff_bit_exact_and_zdelta_security_guards(tmp_path: Path) -> None:
    edge_base = (
        torch.tensor(
            [0x0000, 0x8000, 0x0001, 0x8001, 0x3F80, 0xBF80, 0x7F80, 0xFF80],
            dtype=torch.int32,
        )
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    edge_ft = (
        torch.tensor(
            [0x8000, 0x0000, 0x0002, 0x8000, 0x3F81, 0xBF7F, 0x7F7F, 0xFF7F],
            dtype=torch.int32,
        )
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    base = {"edge": edge_base, "w": torch.randn(64, 64, dtype=torch.bfloat16)}
    ft = {"edge": edge_ft, "w": base["w"] + 0.05}

    blob, stats = pack_ulp_diff_bytes(base, ft, compression="zlib")
    assert stats["codec"] == "zlib"
    recon = unpack_ulp_diff_bytes(base, blob, verify=True)
    for k in ft:
        assert torch.equal(ft[k].view(torch.uint8), recon[k].view(torch.uint8))

    pos = len(ZDELTA_MAGIC)
    (hdr_len,) = struct.unpack("<Q", blob[pos : pos + 8])
    hdr = json.loads(blob[pos + 8 : pos + 8 + hdr_len].decode("utf-8"))
    payload = blob[pos + 8 + hdr_len :]

    def _rebuild(h: dict[str, Any], p: bytes) -> bytes:
        hb = json.dumps(h, sort_keys=True).encode("utf-8")
        return ZDELTA_MAGIC + struct.pack("<Q", len(hb)) + hb + p

    with pytest.raises(ValueError, match="Trailing|unconsumed|oversized|zlib stream"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, compressed_bytes=len(payload) + 4), payload + b"JUNK"))
    with pytest.raises(ValueError, match="format"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, format="evil"), payload))
    with pytest.raises(ValueError, match="version"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, version=99), payload))
    bomb = zlib.compress(b"\x00" * (hdr["uncompressed_plane_bytes"] + 4096))
    with pytest.raises(ValueError, match="bomb|exceeds|Truncated|oversized|zlib stream"):
        unpack_ulp_diff_bytes(base, _rebuild(dict(hdr, compressed_bytes=len(bomb)), bomb))

    bad_ent_sha = dict(hdr["entries"][0], sha256="0" * 64)
    bad_path = tmp_path / "tampered.zdelta"
    bad_path.write_bytes(_rebuild(dict(hdr, entries=[bad_ent_sha, *hdr["entries"][1:]]), payload))
    with pytest.raises(ValueError, match="SHA-256"):
        apply_delta(base, bad_path)

def test_weight_map_path_traversal_and_symlink_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "sharded"
    ckpt.mkdir()
    outside = tmp_path / "secret.safetensors"
    outside.write_bytes(b"nope")

    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../secret.safetensors"}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_state_dict_source(ckpt)

    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": str(outside)}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe shard path"):
        load_state_dict_source(ckpt)

    (ckpt / "evil.pt").write_bytes(b"nope")
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "evil.pt"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe shard path|safetensors"):
        load_state_dict_source(ckpt)
def test_s2_zipsr_delta_roundtrip_16k_align_swap_wise_ft_and_lazy(tmp_path: Path) -> None:
    import subprocess
    import sys
    from tests.conftest import REPO_ROOT
    from zipsr_adamw import apply_zipsr_delta, export_zipsr_delta, swap_zipsr_delta
    import torch.nn as nn
    probe = "import sys; sys.path[:0]=[sys.argv[1]]; sys.modules['safetensors']=None; import zipsr_adamw as z; assert hasattr(z, 'export_zipsr_delta'); print('OK')"
    res = subprocess.run([sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")], capture_output=True, text=True, check=False)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr
    require_optional_module("safetensors")
    torch.manual_seed(3)
    base = nn.Sequential(nn.Linear(64, 64, bias=False), nn.LayerNorm(64))
    base[0].weight.data = base[0].weight.data.to(torch.bfloat16)
    w_base = {k: v.detach().clone() for k, v in base.named_parameters()}
    ft_a = {k: (v.clone() if v.dtype != torch.bfloat16 else v.clone()) for k, v in w_base.items()}
    ft_a["0.weight"].view(-1)[:32].add_(0.05)  # sparse (< 0.35)
    ft_a["1.weight"].add_(0.1)  # fp32_diff
    ft_b = {k: (v.clone() if v.dtype != torch.bfloat16 else (v + 0.25).to(torch.bfloat16)) for k, v in w_base.items()}  # dense (> 0.35)
    d_a, d_b, d_blk = tmp_path / "a.safetensors", tmp_path / "b.safetensors", tmp_path / "blk.safetensors"
    export_zipsr_delta(base, ft_a, d_a)
    export_zipsr_delta(base, ft_b, d_b)
    export_zipsr_delta(base, ft_b, d_blk, mode="zdr2_sparse_block", topk_block_frac=0.25)
    for p in (d_a, d_b, d_blk):
        raw = p.read_bytes()
        (hl,) = struct.unpack("<Q", raw[:8])
        assert (8 + hl) % 16384 == 0, f"unaligned header on {p}"
    apply_zipsr_delta(base, d_a)
    for k, p in base.named_parameters():
        assert torch.equal(p.detach().view(torch.uint8), ft_a[k].view(torch.uint8))
    swap_zipsr_delta(base, d_a, d_b)
    for k, p in base.named_parameters():
        assert torch.equal(p.detach().view(torch.uint8), ft_b[k].view(torch.uint8))
    swap_zipsr_delta(base, d_b, None)
    for k, p in base.named_parameters():
        assert torch.equal(p.detach().view(torch.uint8), w_base[k].view(torch.uint8))
    for wm in ("linear", "slerp"):
        out = apply_zipsr_delta(base, d_a, alpha=0.5, inplace=False, wise_ft_mode=wm)
        assert all(torch.isfinite(t).all() for t in out["state"].values())
    bad = {k: (v + 1.0).to(v.dtype) for k, v in w_base.items()}
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        apply_zipsr_delta(bad, d_a)
    with pytest.raises(ValueError, match="non-reversible"):
        swap_zipsr_delta(base, d_blk, None)
    # Streaming safetensors path produces identical fingerprints, alignment, and 0-ULP roundtrip.
    from safetensors.torch import save_file
    b_st, f_st, d_st = tmp_path / "b_src.safetensors", tmp_path / "f_src.safetensors", tmp_path / "d_stream.safetensors"
    ft_a_fp = {k: v.clone() for k, v in ft_a.items()}
    ft_a_fp["1.weight"] = w_base["1.weight"] + torch.tensor(1e-6, dtype=torch.float32)
    save_file(w_base, str(b_st))
    save_file(ft_a_fp, str(f_st))
    rep_mem = export_zipsr_delta(w_base, ft_a_fp, tmp_path / "d_mem.safetensors")
    rep_str = export_zipsr_delta(b_st, f_st, d_st)
    assert rep_str["base_fingerprint_fnv64"] == rep_mem["base_fingerprint_fnv64"]
    assert rep_str["ft_fingerprint_fnv64"] == rep_mem["ft_fingerprint_fnv64"]
    assert rep_str["n_tensors"] == rep_mem["n_tensors"]
    (hl_s,) = struct.unpack("<Q", d_st.read_bytes()[:8])
    assert (8 + hl_s) % 16384 == 0
    apply_zipsr_delta(base, d_st)
    for k, p in base.named_parameters():
        assert torch.equal(p.detach().view(torch.uint8), ft_a_fp[k].view(torch.uint8))
    swap_zipsr_delta(base, d_st, None)
    for k, p in base.named_parameters():
        assert torch.equal(p.detach().view(torch.uint8), w_base[k].view(torch.uint8))
