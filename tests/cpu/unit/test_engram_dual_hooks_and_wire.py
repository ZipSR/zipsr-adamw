# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Unit tests for `DualEngramTable`, `hash_slots`, `dual_hooks`, and `wire_io` (`WBF-ENG-01..06`)."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as ckpt

from zipsr_adamw.core.moe_lazy_decay import LazyDecaySchedule
from zipsr_adamw.core.primitives import derive_hsdp_sr_seed
from zipsr_adamw.integrations.engram.dual_engram import (
    DualEngramTable,
    compute_engram_host_ledger,
)
from zipsr_adamw.integrations.engram.dual_hooks import (
    DualEndEngramGate,
    EngramStepState,
    assert_r_theta_frozen,
    attach_dual_engram_hooks,
    current_engram_context,
    engram_step_context,
)
from zipsr_adamw.integrations.engram.hash_slots import (
    DEFAULT_HEAD_PRIMES,
    HASH_2GRAM_EXPR,
    HASH_3GRAM_EXPR,
    build_nfkc_vocab_map,
    compute_engram_slots,
    dedup_engram_slots,
    default_head_offsets,
)
from zipsr_adamw.integrations.engram.wire_io import (
    WIRE_FORMAT_VERSION,
    export_engram_dual_v1,
    read_engram_dual_v1,
)
from zipsr_adamw.quant import fp32_to_bf16_sr_u16, philox4x32

_U64_MASK = (1 << 64) - 1
_C1_U64 = 0xBF58476D1CE4E5B9
_C2_U64 = 0x94D049BB133111EB


def _splitmix64_u64_ref(z: int) -> int:
    z &= _U64_MASK
    z = ((z ^ (z >> 30)) * _C1_U64) & _U64_MASK
    z = ((z ^ (z >> 27)) * _C2_U64) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _ref_hash_slot(u0: int, um1: int, um2: int, seeds: list[int], is_3gram: bool, prime: int, off: int) -> int:
    s0, s1, s2, s3 = [s & _U64_MASK for s in seeds]
    if is_3gram:
        raw = ((((um2 ^ s0) * s1) ^ ((um1 ^ s2) * s3)) ^ (u0 * s1)) & _U64_MASK
    else:
        raw = (((um1 ^ s0) * s1) ^ ((u0 ^ s2) * s3)) & _U64_MASK
    return (_splitmix64_u64_ref(raw) % prime) + off


def test_wbf_eng_01_host_ledger_and_0ulp_scalar_row_oracle() -> None:
    # Exact 24_000_056 x 64 host RAM ledger checks (WBF-ENG-01).
    l_nomom = compute_engram_host_ledger(24_000_056, 64, "lazy_row_v_nomom")
    assert round(l_nomom.persistent_bytes / (1024 ** 3), 4) == 3.0398
    assert l_nomom.total_host_gib <= 3.12  # 3.0398 + 0.0625 double-buffer slab
    l_int8 = compute_engram_host_ledger(24_000_056, 64, "lazy_row_v_int8_m")
    assert round(l_int8.persistent_bytes / (1024 ** 3), 4) == 4.5598
    assert l_int8.total_host_gib <= 5.0
    assert l_int8.pinned_slab_bytes == 64 * 1024 * 1024

    with pytest.raises(ValueError, match="beta1 == 0.0"):
        DualEngramTable(64, 16, optim_mode="lazy_row_v_nomom", beta1=0.9)
    with pytest.raises(ValueError, match="beta1 > 0.0"):
        DualEngramTable(64, 16, optim_mode="lazy_row_v_int8_m", beta1=0.0)

    # 0-ULP scalar-row oracle (LazyDecaySchedule.factor + scalar v_row + Philox BF16-SR).
    torch.manual_seed(11)
    tbl = DualEngramTable(32, 8, optim_mode="lazy_row_v_nomom", beta1=0.0, beta2=0.9, slab_bytes=4096)
    tbl.table.copy_(torch.randn(32, 8, dtype=torch.bfloat16) * 0.25)
    assert not tbl.table.is_pinned()  # WBF-ENG-02: pageable CPU table (0 GiB memlock)

    ref_table = tbl.table.clone()
    ref_v = torch.zeros(32, dtype=torch.float32)
    ref_ls = [0] * 32
    ref_sched = LazyDecaySchedule()
    for step_idx, ids_py in ((1, [0, 3, 7]), (2, [3, 5]), (3, [0, 9]), (4, [7])):
        g = torch.randn(len(ids_py), 8, dtype=torch.float32) * 0.1
        ids_t = torch.tensor(ids_py, dtype=torch.int64)
        lr, wd = 0.01, 0.05
        assert tbl.step_sparse_rows(ids_t, g, lr=lr, wd=wd, global_seed=99) == step_idx
        ref_sched.advance(lr, wd)
        seed_u64 = derive_hsdp_sr_seed(99, step_idx, "engram.table", (), use_global_block_offset=True)
        for j, r in enumerate(ids_py):
            s = ref_ls[r]
            d_wd = 1.0 if s == 0 else ref_sched.factor(s, step_idx - 1)
            dt = 0 if s == 0 else max(0, (step_idx - 1) - s)
            b2p = torch.tensor(0.0 if (s == 0 or (0.9 ** dt) < 1e-9) else (0.9 ** dt), dtype=torch.float32)
            v_t = torch.tensor(0.9, dtype=torch.float32) * (ref_v[r] * b2p) + torch.tensor(1.0 - 0.9, dtype=torch.float32) * (g[j] * g[j]).mean()
            w_f = ref_table[r].to(torch.float32) * d_wd
            den = torch.sqrt(torch.clamp(v_t, min=0.0) / (1.0 - 0.9 ** step_idx)) + 1e-8
            w_ideal = w_f * (1.0 - lr * wd) - lr * (g[j] / den)
            po = torch.arange(r * 4, r * 4 + 4, dtype=torch.int64)
            r0 = philox4x32(seed_u64, po, step_counter=step_idx, n_rounds=7)[0]
            r16 = torch.stack((r0 & 0xFFFF, (r0 >> 16) & 0xFFFF), dim=1).reshape(-1)
            ref_table[r] = fp32_to_bf16_sr_u16(w_ideal, r16)
            ref_v[r] = v_t
            ref_ls[r] = step_idx
        assert torch.equal(tbl.table[ids_t], ref_table[ids_t]), f"0-ULP mismatch at step {step_idx}"
        assert torch.equal(tbl.v_row[ids_t], ref_v[ids_t])

    # Chunked flush idempotency + s==0 zero-NaN check.
    f1 = tbl.flush_lazy_rows(chunk_size=10)
    snap = tbl.table.clone()
    f2 = tbl.flush_lazy_rows(chunk_size=10)
    assert f1 > 0 and f2 == 0 and torch.equal(tbl.table, snap)
    assert bool(torch.isfinite(tbl.table.float()).all().item())

    # Verify P1-ENG-T1-02: mid-run flush preserves cold slots (ls == 0), is 0-bit exact at wd=0.0,
    # and stays <= 1 BF16 ULP on a re-activated row at wd=0.05 (due to pure BF16 storage without master weights).
    for wd_val in (0.0, 0.05):
        torch.manual_seed(23)
        base_init = torch.randn(32, 8, dtype=torch.bfloat16) * 0.25
        t_no_flush = DualEngramTable(32, 8, optim_mode="lazy_row_v_nomom", beta1=0.0, beta2=0.9, slab_bytes=4096)
        t_with_flush = DualEngramTable(32, 8, optim_mode="lazy_row_v_nomom", beta1=0.0, beta2=0.9, slab_bytes=4096)
        t_no_flush.table.copy_(base_init)
        t_with_flush.table.copy_(base_init)
        seq_steps = [
            ([1, 4], torch.randn(2, 8) * 0.1), ([4, 7], torch.randn(2, 8) * 0.1),
            ([1, 9], torch.randn(2, 8) * 0.1), ([12], torch.randn(1, 8) * 0.1),
        ]
        for idx, (ids_py, g) in enumerate(seq_steps):
            ids_t = torch.tensor(ids_py, dtype=torch.int64)
            t_no_flush.step_sparse_rows(ids_t, g, lr=0.01, wd=wd_val, global_seed=77)
            t_with_flush.step_sparse_rows(ids_t, g, lr=0.01, wd=wd_val, global_seed=77)
            if idx == 1:
                assert t_with_flush.flush_lazy_rows(chunk_size=10) == 1  # only row 1 lagged
                assert int(t_with_flush.tracker.i32_view(2)[12].item()) == 0  # cold slot stays 0!
                assert t_with_flush.flush_lazy_rows(chunk_size=10) == 0  # idempotent
        t_no_flush.flush_lazy_rows(chunk_size=10)
        t_with_flush.flush_lazy_rows(chunk_size=10)
        assert torch.equal(t_no_flush.v_row, t_with_flush.v_row)
        assert torch.equal(t_no_flush.tracker.i32_view(4), t_with_flush.tracker.i32_view(4))
        assert int(t_with_flush.tracker.i32_view(4)[20].item()) == 0  # never-visited row 20 stays 0
        if wd_val == 0.0:
            assert torch.equal(t_no_flush.table, t_with_flush.table), "wd=0.0 mid-flush broke 0-bit parity!"
        else:
            diff_rows = (t_no_flush.table.view(torch.int16) != t_with_flush.table.view(torch.int16)).any(dim=1)
            assert diff_rows.nonzero().flatten().tolist() == [1]
            u_a = t_no_flush.table[1].view(torch.uint16).to(torch.int32)
            u_b = t_with_flush.table[1].view(torch.uint16).to(torch.int32)
            assert int((u_a - u_b).abs().max().item()) <= 1

    # Double-buffer prefetch roundtrip.
    out_buf = tbl.issue_prefetch(torch.tensor([3, 7], dtype=torch.int64))
    ids_w, buf_w = tbl.wait_prefetch()
    assert torch.equal(ids_w, torch.tensor([3, 7])) and torch.equal(buf_w, out_buf)
    assert torch.equal(tbl.cached_prefetch()[1], tbl.table[[3, 7]])

    # Also exercise Mode B int8_m allocation and update.
    tbl_m = DualEngramTable(16, 8, optim_mode="lazy_row_v_int8_m", beta1=0.9, beta2=0.99, slab_bytes=4096)
    tbl_m.step_sparse_rows(torch.tensor([1, 2]), torch.ones(2, 8) * 0.05, lr=1e-2, wd=0.01)
    assert tbl_m.m_q_i8 is not None and tbl_m.m_scale_i8 is not None
    assert tbl_m.flush_lazy_rows(chunk_size=8) == 0


def test_splitmix64_0bit_vs_python_u64_and_cu_seqlens_isolation() -> None:
    torch.manual_seed(5)
    nfkc = build_nfkc_vocab_map(["A", "B", "ﬁ", "fi", "C", "D"], pad_to=64)
    assert int(nfkc[2].item()) == int(nfkc[3].item())  # NFKC ligature collapse
    seeds = torch.randint(-(1 << 62), (1 << 62), (8, 4), dtype=torch.int64)
    toks = torch.randint(0, 6, (10,), dtype=torch.int64)
    cu = torch.tensor([0, 4, 10], dtype=torch.int64)
    slots, valid = compute_engram_slots(toks, nfkc_map=nfkc, head_seeds=seeds, cu_seqlens=cu)
    offs = default_head_offsets(DEFAULT_HEAD_PRIMES)
    # Verify doc boundaries: pos 0 all False, pos 1 only heads 0..3 True.
    assert not bool(valid[0].any().item()) and not bool(valid[4].any().item())
    assert bool(valid[1, :4].all().item()) and not bool(valid[1, 4:].any().item())
    assert bool(valid[5, :4].all().item()) and not bool(valid[5, 4:].any().item())
    assert bool(valid[6].all().item())
    for t_i in (1, 2, 3, 5, 6, 9):
        in_doc_pos = t_i if t_i < 4 else t_i - 4
        u0 = int(nfkc[int(toks[t_i].item())].item())
        um1 = int(nfkc[int(toks[t_i - 1].item())].item()) if t_i > 0 else 0
        um2 = int(nfkc[int(toks[t_i - 2].item())].item()) if t_i > 1 else 0
        for h in range(8):
            if (h >= 4 and in_doc_pos < 2) or in_doc_pos < 1:
                continue
            want = _ref_hash_slot(u0, um1, um2, [int(x) for x in seeds[h].tolist()], h >= 4, DEFAULT_HEAD_PRIMES[h], int(offs[h].item()))
            assert int(slots[t_i, h].item()) == want
    uniq, inv = dedup_engram_slots(slots, valid)
    assert uniq.numel() > 0 and bool((inv[~valid] == -1).all().item())
    # P2-ENG-T1-03: padding slots in nfkc_map are -1 and must be masked invalid.
    assert bool((nfkc[6:] == -1).all().item())
    slots_pad, valid_pad = compute_engram_slots(torch.tensor([0, 1, 10, 2, 3]), nfkc_map=nfkc, head_seeds=seeds)
    assert bool(valid_pad[1, :4].all().item())
    assert not bool(valid_pad[2].any().item()) and not bool(valid_pad[3].any().item())
    assert bool(valid_pad[4, :4].all().item()) and not bool(valid_pad[4, 4:].any().item())
    assert bool((slots_pad[~valid_pad] == 0).all().item())


def test_dual_gate_step0_negzero_r_theta_frozen_and_checkpoint_context() -> None:
    gate = DualEndEngramGate(hidden_dim=16, engram_dim=8, dtype=torch.float32)
    h = torch.tensor([[-0.0, 1.5] + [0.2] * 14], dtype=torch.float32)
    e = torch.randn(1, 8, dtype=torch.float32)
    out0 = gate(h, e)
    assert torch.equal(out0, h) and not bool(torch.signbit(gate.gate_w).any().item())

    class _ToyLooped(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(16, 16, bias=False) for _ in range(4)])

    m = _ToyLooped()
    for p in m.layers[1].parameters():
        p.requires_grad_(False)
    for p in m.layers[2].parameters():
        p.requires_grad_(False)
    sha0 = assert_r_theta_frozen(m, layer_indices=(1, 2))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        assert_r_theta_frozen(m, layer_indices=(1, 2), expected_sha256="0" * 64)
    m.layers[1].weight.requires_grad_(True)
    with pytest.raises(RuntimeError, match="frozen"):
        assert_r_theta_frozen(m, layer_indices=(1, 2))
    assert len(sha0) == 64

    # Real end-to-end DualEngramTable -> hooks (tuple & tensor outputs) -> forward/backward -> step_sparse_rows!
    class _TupleLayer(nn.Module):
        def __init__(self, hidden: int, *, return_tuple: bool) -> None:
            super().__init__()
            self.proj = nn.Linear(hidden, hidden, bias=False)
            self.return_tuple = return_tuple

        def forward(self, x: torch.Tensor) -> Any:
            y = self.proj(x)
            return (y, {"aux": 1}) if self.return_tuple else y

    class _E2EModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_TupleLayer(16, return_tuple=True), _TupleLayer(16, return_tuple=False)])

    torch.manual_seed(17)
    nfkc_e = build_nfkc_vocab_map(["a", "b", "c", "d"], pad_to=16)
    seeds_e = torch.randint(-(1 << 60), (1 << 60), (8, 4), dtype=torch.int64)
    slots_e, valid_e = compute_engram_slots(torch.tensor([0, 1, 2, 3]), nfkc_map=nfkc_e, head_seeds=seeds_e)
    uniq_e, inv_e = dedup_engram_slots(slots_e, valid_e)
    real_tbl = DualEngramTable(int(uniq_e.max().item()) + 16, 8, optim_mode="lazy_row_v_nomom", slab_bytes=4096)
    real_tbl.table.copy_(torch.randn_like(real_tbl.table) * 0.25)

    e2e = _E2EModel()
    in_g = DualEndEngramGate(16, 64, dtype=torch.float32)
    out_g = DualEndEngramGate(16, 64, dtype=torch.float32)
    with torch.no_grad():
        in_g.gate_w.fill_(0.5)
        out_g.gate_w.fill_(0.5)
    handles = attach_dual_engram_hooks(e2e, in_g, out_g, in_layer_idx=0, out_layer_idx=1)
    seen: list[bool] = []
    try:
        prefetched = real_tbl.issue_prefetch(uniq_e)
        prefetched.requires_grad_(True)
        real_tbl._pending_gpu = prefetched
        x = torch.randn(4, 16, requires_grad=True)
        with torch.no_grad():
            y_ref = e2e.layers[1](e2e.layers[0](x)[0])
        with engram_step_context(EngramStepState(engram_table=real_tbl, inv_map=inv_e)):
            def _fwd(inp: torch.Tensor) -> torch.Tensor:
                seen.append(current_engram_context() is not None)
                h0, aux = e2e.layers[0](inp)
                assert aux == {"aux": 1}
                return e2e.layers[1](h0)
            y = ckpt.checkpoint(_fwd, x, use_reentrant=False)
            assert not torch.equal(y, y_ref)  # non-identity injection confirmed!
            y.sum().backward()
        assert seen == [True, True]
        assert prefetched.grad is not None and float(prefetched.grad.abs().sum().item()) > 0.0
        # Verify sparse optimizer update moves the active table rows.
        before = real_tbl.table[uniq_e].clone()
        real_tbl.step_sparse_rows(uniq_e, prefetched.grad.float(), lr=0.05, wd=0.01, global_seed=19)
        assert not torch.equal(real_tbl.table[uniq_e], before)
    finally:
        for hd in handles:
            hd.remove()


def test_wire_io_roundtrip_zero_numpy_and_cve_header_guards(tmp_path: Path) -> None:
    gate_keys = ("ctx_k_w", "ctx_q_w", "gate_w", "norm_w", "proj_w")
    tensors: dict[str, torch.Tensor] = {
        "engram.head_offsets": default_head_offsets(DEFAULT_HEAD_PRIMES),
        "engram.head_primes": torch.tensor(DEFAULT_HEAD_PRIMES, dtype=torch.int64),
        "engram.head_seeds": torch.tensor([[-1, 2, 3, -(1 << 60)] for _ in range(8)], dtype=torch.int64),
        "engram.nfkc_vocab_map": build_nfkc_vocab_map(["hi", "world"], pad_to=16),
        "engram.table": torch.randn(16, 8, dtype=torch.bfloat16),
    }
    for side in ("in_gate", "out_gate"):
        for gk in gate_keys:
            tensors[f"engram.{side}.{gk}"] = torch.zeros(0 if False else (4,), dtype=torch.bfloat16)

    out_st = tmp_path / "engram_dory2_dual_v1.safetensors"
    out_m = tmp_path / "engram_manifest.json"
    man = export_engram_dual_v1(
        tensors, Path("engram_dory2_dual_v1.safetensors"), manifest_path=Path("engram_manifest.json"),
        base_dir=tmp_path, r_theta_frozen_sha256="a" * 64,
        lazy_flush_idempotent_verified=True, r_theta_frozen_verified=True,
    )
    assert man["format"] == WIRE_FORMAT_VERSION and man["tensor_count"] == 15
    assert man["hash_2gram_expr"] == HASH_2GRAM_EXPR and man["hash_3gram_expr"] == HASH_3GRAM_EXPR
    assert man["sleek_tested_public"] == "0.3.0"

    loaded, meta = read_engram_dual_v1(Path("engram_dory2_dual_v1.safetensors"), base_dir=tmp_path)
    assert meta["format"] == WIRE_FORMAT_VERSION and loaded["engram.head_seeds"].dtype == torch.int64
    assert meta["weights_sha256"] == man["weights_sha256"]  # P2-ENG-T1-03: written into __metadata__ too!
    assert torch.equal(loaded["engram.head_seeds"], tensors["engram.head_seeds"])
    assert torch.equal(loaded["engram.table"], tensors["engram.table"])
    # Verify exact tri_silicon format parity on canonical weights_sha256.
    ref_h = hashlib.sha256()
    for nm in sorted(tensors.keys()):
        st_dt = "U64" if nm == "engram.head_seeds" else {torch.bfloat16: "BF16", torch.int32: "I32", torch.int64: "I64"}[tensors[nm].dtype]
        t_c = tensors[nm].contiguous().cpu()
        nbytes = t_c.numel() * t_c.element_size()
        raw_b = ctypes.string_at(t_c.data_ptr(), nbytes) if nbytes > 0 else b""
        ref_h.update(f"{nm}|{st_dt}|{','.join(str(d) for d in t_c.shape)}|{len(raw_b)}\n".encode())
        ref_h.update(raw_b)
    assert man["weights_sha256"] == ref_h.hexdigest()
    # Verify raw header marks U64 and zero-byte tensors are safe.
    raw = out_st.read_bytes()
    hl = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hl].decode("utf-8"))
    assert hdr["engram.head_seeds"]["dtype"] == "U64"

    # Zero-numpy child interpreter check + zero-byte tensor check.
    repo_src = str(Path(__file__).resolve().parents[3] / "src")
    proc = subprocess.run(
        [sys.executable, "-c", (
            "import sys, torch; from pathlib import Path; sys.modules['numpy'] = None; "
            "from zipsr_adamw.integrations.engram.wire_io import read_engram_dual_v1, _stream_tensor_to_file; "
            "import hashlib, io; "
            "_stream_tensor_to_file(io.BytesIO(), torch.empty(0, dtype=torch.bfloat16), hashlib.sha256()); "
            f"d = Path({str(tmp_path)!r}); "
            "out, meta = read_engram_dual_v1(Path('engram_dory2_dual_v1.safetensors'), base_dir=d); "
            "assert len(out) == 15 and meta['lazy_flush_idempotent_verified'] == 'true'"
        )],
        env=dict(os.environ, PYTHONPATH=repo_src), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    # CVE-2026-65920 + malformed header negative controls.
    with pytest.raises(ValueError, match="traversal"):
        read_engram_dual_v1(Path("../evil.safetensors"), base_dir=tmp_path)
    with pytest.raises(ValueError, match="NUL"):
        read_engram_dual_v1(Path("bad\x00.safetensors"), base_dir=tmp_path)
    sym = tmp_path / "sym.safetensors"
    sym.symlink_to(out_st)
    with pytest.raises(ValueError, match="symlink"):
        read_engram_dual_v1(Path("sym.safetensors"), base_dir=tmp_path)

    huge = tmp_path / "huge_hdr.safetensors"
    huge.write_bytes(struct.pack("<Q", 65 * 1024 * 1024) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        read_engram_dual_v1(Path("huge_hdr.safetensors"), base_dir=tmp_path)

    ov_hdr = json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}, "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}).encode()
    ov_f = tmp_path / "overlap.safetensors"
    ov_f.write_bytes(struct.pack("<Q", len(ov_hdr)) + ov_hdr + b"\x00" * 8)
    with pytest.raises(ValueError, match="Overlapping"):
        read_engram_dual_v1(Path("overlap.safetensors"), base_dir=tmp_path)
    assert out_m.exists()
