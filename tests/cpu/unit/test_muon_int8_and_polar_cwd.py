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
"""Unit tests for ZipSR-Muon INT8+UE8M0, NEG-MM-01, Polar Express, CWD, and ZeroDiff-Muon."""
from __future__ import annotations
from tests.conftest import require_triton_cond
from tests.conftest import REPO_ROOT
import hashlib
import json
import math
import os
import socket
import struct
from pathlib import Path
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn
from zipsr_adamw.integrations.muon import MuonWithZipSRAux
from zipsr_adamw.integrations.muon_int8_triton import _muon_bf16_sr_writeback_ref, _muon_int8_prepare_ref
from zipsr_adamw.integrations.muon_int8_triton import (
    MUON_INT8_BLOCK_SIZE, compute_muon_trunk_bytes_per_param, decode_e8m0_to_f32,
)
import warnings
from zipsr_adamw import ZipSRMuon
from zipsr_adamw.core.primitives import DELTA_MODE_SIGNED_ULP_MOD16
from zipsr_adamw.integrations.muon_ops import split_muon_and_zipsr_param_groups
from zipsr_adamw.integrations.muon_ortho import (
    POLAR_EXPRESS_COEFFS, apply_normuon_post_ortho_local, batched_polar_express_3d, build_ortho_buckets, polar_express_2d,
)
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_MONO_TRIT_1ULP, allocate_delta_buffers
from zipsr_adamw.integrations.muon import newton_schulz_5
from typing import Any
import threading
from zipsr_adamw.kernels.backend import TRITON_ZIPSR_AVAILABLE, scan_kernel_spills
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16
from zipsr_adamw.integrations.muon_int8_triton import _muon_bf16_sr_writeback_kernel, launch_muon_bf16_sr_writeback
from zipsr_adamw.sync.delta_math import (
    SparseTensorDelta, apply_signed_ulp_delta_inplace, apply_xor_delta_inplace, bf16_to_mono_u16, coalesce_signed_delta_patches,
    invert_sparse_delta, mono_u16_to_bf16_u16,
)
from zipsr_adamw.sync.ring import SliceGuardTable, VersionedDeltaRing
def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
def _require_public_dtensor() -> None:
    try:
        from torch.distributed.tensor import DTensor as _DT
        del _DT
    except ImportError:
        require_triton_cond(False, "requires torch.distributed.tensor (PyTorch >= 2.5)")
def _muon_dcp_2to1_worker(rank: int, world_size: int, port: int, dcp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh
        mesh = init_device_mesh("cpu", (world_size,))
        # Global shape [16, 130], sharded along dim 0 -> local [8, 130], n_blk = 2.
        torch.manual_seed(100 + rank)
        w_loc = torch.randn((8, 130), dtype=torch.bfloat16, requires_grad=True)
        w_dt = nn.Parameter(DTensor.from_local(w_loc, mesh, [Shard(0)], run_check=False))
        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = w_dt
        m = _M()
        opt = MuonWithZipSRAux(
            m,
            muon_momentum_mode="int8_block128",
            muon_weight_mode="bf16_sr",
            muon_scale_dtype="fp32",
            promote_dtypes=False,
            use_triton=False,
        )
        g_loc = torch.randn((8, 130), dtype=torch.bfloat16)
        w_dt.grad = DTensor.from_local(g_loc, mesh, [Shard(0)], run_check=False)
        opt.step()
        st = opt.muon_state[w_dt]
        assert isinstance(st["m_q"], DTensor)
        assert isinstance(st["m_scale"], DTensor)
        assert st["m_q"].to_local().shape == (8, 130)
        assert st["m_scale"].to_local().shape == (8, 2)
        dcp.save(
            {"m_q": st["m_q"], "m_scale": st["m_scale"]},
            storage_writer=dcp.FileSystemWriter(dcp_dir),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
def test_neg_mm_01_rejects_4bit_muon_momentum() -> None:
    m = nn.Linear(128, 128, bias=False)
    for bad in ("int4", "nf4", "4bit", "dyn4"):
        with pytest.raises(ValueError, match="NEG-MM-01"):
            MuonWithZipSRAux(m, muon_momentum_mode=bad)  # type: ignore[arg-type]
def test_muon_trunk_bytes_per_param_exact() -> None:
    bpp_fp32_sc = compute_muon_trunk_bytes_per_param(
        4096,
        4096,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="fp32",
    )
    bpp_e8m0_sc = compute_muon_trunk_bytes_per_param(
        4096,
        4096,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
    )
    assert math.isclose(bpp_fp32_sc, 3.03125, rel_tol=0.0, abs_tol=1e-9)
    assert bpp_fp32_sc <= 3.04
    assert math.isclose(bpp_e8m0_sc, 3.0078125, rel_tol=0.0, abs_tol=1e-9)
def test_int8_prepare_bit_exact_step1_zero_and_tail_cols() -> None:
    rows, cols = 4, 133  # Tail cols not divisible by 128!
    n_blk = (cols + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    assert n_blk == 2
    g = torch.randn((rows, cols), dtype=torch.bfloat16)
    g[1, :] = 0.0  # amax == 0 row
    g[2, 128:] = 0.0  # amax == 0 tail block
    m_q = torch.full((rows, cols), 7, dtype=torch.int8)
    m_s = torch.full((rows, n_blk), 9.0, dtype=torch.float32)
    out = torch.empty((rows, cols), dtype=torch.bfloat16)
    _muon_int8_prepare_ref(g, m_q, m_s, out, beta=0.95, nesterov=True, is_first=True, scale_dtype="fp32")
    # Row 1 (all zeros): s_new == 1.0, q == 0.
    assert float(m_s[1, 0].item()) == 1.0
    assert float(m_s[1, 1].item()) == 1.0
    assert (m_q[1] == 0).all()
    assert (out[1] == 0).all()
    # Row 2 tail block (all zeros): s_new == 1.0, q == 0.
    assert float(m_s[2, 1].item()) == 1.0
    assert (m_q[2, 128:] == 0).all()
    # Exact formula check for row 0 block 0 and tail block 1.
    m_new_0 = 0.05 * g[0].float()
    s0 = max(float(m_new_0[:128].abs().max().item()) / 127.0, 1e-30)
    q0_exp = torch.clamp(torch.round(torch.clamp(m_new_0[:128] / s0, -127.0, 127.0)), -127.0, 127.0).to(torch.int8)
    assert math.isclose(float(m_s[0, 0].item()), s0, rel_tol=1e-6, abs_tol=1e-12)
    assert torch.equal(m_q[0, :128], q0_exp)
    s1 = max(float(m_new_0[128:].abs().max().item()) / 127.0, 1e-30)
    q1_exp = torch.clamp(torch.round(torch.clamp(m_new_0[128:] / s1, -127.0, 127.0)), -127.0, 127.0).to(torch.int8)
    assert math.isclose(float(m_s[0, 1].item()), s1, rel_tol=1e-6, abs_tol=1e-12)
    assert torch.equal(m_q[0, 128:], q1_exp)
    # E8M0 opt-in knob smoke test.
    m_q_e = torch.zeros((rows, cols), dtype=torch.int8)
    m_s_e = torch.full((rows, n_blk), 127, dtype=torch.uint8)
    out_e = torch.empty((rows, cols), dtype=torch.bfloat16)
    _muon_int8_prepare_ref(g, m_q_e, m_s_e, out_e, beta=0.95, nesterov=False, is_first=True, scale_dtype="e8m0")
    decoded = decode_e8m0_to_f32(m_s_e)
    assert torch.isfinite(decoded).all() and (decoded > 0).all()
    assert int(m_s_e[1, 0].item()) == 127  # amax==0 -> 2^0 == 1.0
    assert (m_q_e[1] == 0).all()
def test_philox7_bf16_sr_writeback_unbiasedness() -> None:
    # Repeat tiny update below 0.5 BF16 ULP across 256k elements -> SR mean matches exact FP32 target.
    p = torch.ones((512, 512), dtype=torch.bfloat16)
    ortho = torch.full((512, 512), 1.0, dtype=torch.float32)
    lr = 0.02
    eff_lr = 0.0005  # << 0.5 * ULP_bf16(1.0) = 0.00390625!
    expected = 1.0 - eff_lr
    _muon_bf16_sr_writeback_ref(
        p,
        ortho,
        lr=lr,
        eff_lr=eff_lr,
        weight_decay=0.0,
        base_seed=123456789,
        step_counter=1,
        philox_rounds=7,
    )
    sr_mean = float(p.float().mean().item())
    # Pure RTN would stay stuck at 1.0 (error = 5e-4); SR should be unbiased within ~3e-5.
    assert abs(sr_mean - expected) < 6e-5, f"SR biased: mean={sr_mean}, expected={expected}"
def test_muon_int8_bf16_casting_moonlight_and_meta_mismatch() -> None:
    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 128)
            self.ln = nn.LayerNorm(128)
            self.fc = nn.Linear(128, 256, bias=False)
    m = _Model()
    opt = MuonWithZipSRAux(
        m,
        muon_lr=0.01,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="fp32",
        muon_adjust_lr_mode="moonlight",
        promote_dtypes=True,
        use_triton=False,
    )
    assert m.fc.weight.dtype == torch.bfloat16
    assert m.embed_tokens.weight.dtype == torch.float32
    assert m.ln.weight.dtype == torch.float32
    assert math.isclose(opt._compute_eff_lr(0.01, 256, 128), 0.01 * 0.2 * math.sqrt(256.0), rel_tol=1e-9)
    ids = torch.randint(0, 32, (2, 8))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = m.fc(m.ln(m.embed_tokens(ids))).pow(2).mean()
    loss.backward()
    opt.step()
    st = opt.muon_state[m.fc.weight]
    assert st["m_q"].dtype == torch.int8
    assert st["m_scale"].dtype == torch.float32
    assert st["m_scale"].shape == (256, 1)
    sd = opt.state_dict()
    assert sd["zipsr_muon_meta"] == {
        "muon_momentum_mode": "int8_block128", "muon_weight_mode": "bf16_sr", "muon_scale_dtype": "fp32",
        "muon_block_size": 128,
    }
    # Roundtrip load succeeds.
    opt.load_state_dict(sd, strict_meta=True)
    # Mismatched meta fails closed!
    m2 = _Model()
    opt_fp32 = MuonWithZipSRAux(m2, muon_momentum_mode="fp32", muon_weight_mode="fp32", use_triton=False)
    with pytest.raises(ValueError, match="zipsr_muon_meta mismatch"):
        opt_fp32.load_state_dict(sd, strict_meta=True)
def test_muon_int8_dcp_2to1_resharding(tmp_path: Path) -> None:
    _require_public_dtensor()
    port = _find_free_port()
    dcp_dir = str(tmp_path / "muon_dcp")
    mp.spawn(_muon_dcp_2to1_worker, args=(2, port, dcp_dir), nprocs=2, join=True)
    # Load back into single-rank (world_size=1) full tensors!
    loaded = {
        "m_q": torch.empty((16, 130), dtype=torch.int8),
        "m_scale": torch.empty((16, 2), dtype=torch.float32),
    }
    dcp.load(loaded, storage_reader=dcp.FileSystemReader(dcp_dir), no_dist=True)
    assert loaded["m_q"].shape == (16, 130)
    assert loaded["m_scale"].shape == (16, 2)
    assert (loaded["m_scale"] > 0.0).all()
    assert torch.isfinite(loaded["m_scale"]).all()
def _sha256_16(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()[:16]
def _f32_from_u32_hex(hex_vals: list[str]) -> torch.Tensor:
    raw = b"".join(struct.pack("<I", int(h, 16)) for h in hex_vals)
    return torch.tensor(struct.unpack(f"<{len(hex_vals)}f", raw), dtype=torch.float32)
def _pure_triton_rint_expr_torch(scaled: torch.Tensor) -> torch.Tensor:
    """Exact mirror of the cross-backend pure-Triton IEEE-754 ties-to-even rint expression."""
    f_val = torch.floor(scaled)
    diff = scaled - f_val
    is_odd = (f_val.to(torch.int32) & 1) != 0
    r_val = torch.where((diff > 0.5) | ((diff == 0.5) & is_odd), f_val + 1.0, f_val)
    return torch.minimum(
        torch.maximum(r_val, torch.tensor(-127.0, dtype=torch.float32)),
        torch.tensor(127.0, dtype=torch.float32),
    ).to(torch.int8)
def test_muon_int8_e8m0_golden_vectors_bit_exact() -> None:
    """Verify all 5 IEEE-754 rint + E8M0 block-128 golden vectors across ref & state_dict load."""
    fixture = REPO_ROOT / "tests" / "cpu" / "fixtures" / "muon_int8_e8m0_golden.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    blocks = data["blocks"]
    assert len(blocks) == 5
    m = nn.Linear(128, 1, bias=False)
    opt = MuonWithZipSRAux(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
        promote_dtypes=False,
        use_triton=False,
    )
    for name, blk in blocks.items():
        x = _f32_from_u32_hex(blk["input_u32_hex"]).view(1, 128)
        inp_bytes = struct.pack("<128f", *x.reshape(-1).tolist())
        assert _sha256_16(inp_bytes) == blk["sha256_16"]["input_fp32"], name
        m_q_ref = torch.full((1, 128), 7, dtype=torch.int8)
        m_s_ref = torch.full((1, 1), 9, dtype=torch.uint8)
        out_ref = torch.empty((1, 128), dtype=torch.bfloat16)
        _muon_int8_prepare_ref(
            x,
            m_q_ref,
            m_s_ref,
            out_ref,
            beta=0.0,
            nesterov=False,
            is_first=True,
            scale_dtype="e8m0",
        )
        # state_dict legacy fp32 momentum_buffer -> int8_block128/e8m0 conversion path
        converted = opt._convert_loaded_muon_entry(
            m.weight,
            {"step": 3, "momentum_buffer": x.clone()},
        )
        m_q_sd = converted["m_q"]
        m_s_sd = converted["m_scale"]
        assert converted["step"] == 3
        assert torch.equal(m_q_ref, m_q_sd), name
        assert torch.equal(m_s_ref, m_s_sd), name
        e8_got = int(m_s_ref.item())
        assert e8_got == blk["e8m0_u8"], f"{name}: e8m0 {e8_got} != {blk['e8m0_u8']}"
        s_dec = decode_e8m0_to_f32(m_s_ref)
        s_hex = f"0x{struct.unpack('<I', struct.pack('<f', float(s_dec.item())))[0]:08x}"
        assert s_hex == blk["scale_u32_hex"], f"{name}: scale {s_hex} != {blk['scale_u32_hex']}"
        q_bytes = bytes((int(v) & 0xFF) for v in m_q_ref.reshape(-1).tolist())
        assert _sha256_16(q_bytes) == blk["sha256_16"]["q_int8_rint"], name
        dec = m_q_ref.to(torch.float32) * s_dec
        dec_bytes = struct.pack("<128f", *dec.reshape(-1).tolist())
        assert _sha256_16(dec_bytes) == blk["sha256_16"]["decoded_fp32"], name
        # Zero-block sentinel explicitly pinned.
        if name == "block_4_all_zero_sentinel":
            assert e8_got == 127
            assert float(s_dec.item()) == 1.0
            assert (m_q_ref == 0).all()
        # Pure-Triton arithmetic rint formula must match ref bit-for-bit on every golden block.
        scaled = torch.clamp(x / s_dec, -127.0, 127.0)
        assert torch.equal(_pure_triton_rint_expr_torch(scaled), m_q_ref), name
def test_pure_triton_rint_expr_matches_torch_and_numpy_across_ties_and_edges() -> None:
    """Confirm cross-backend pure-Triton ties-to-even rint matches torch.round and np.rint."""
    half_ints = [k + 0.5 for k in range(-127, 127)]
    edges = [
        -127.0,
        math.nextafter(-126.5, -127.0),
        math.nextafter(-126.5, -126.0),
        math.nextafter(-0.5, -1.0),
        math.nextafter(-0.5, 0.0),
        -0.0,
        0.0,
        math.nextafter(0.5, 0.0),
        math.nextafter(0.5, 1.0),
        math.nextafter(126.5, 126.0),
        math.nextafter(126.5, 127.0),
        127.0,
    ]
    vals = torch.tensor(half_ints + edges, dtype=torch.float32)
    got_expr = _pure_triton_rint_expr_torch(vals)
    got_torch = torch.clamp(torch.round(vals), -127.0, 127.0).to(torch.int8)
    assert torch.equal(got_expr, got_torch)
    # Confirm ties-to-even specifically (NOT floor(x + 0.5) ties-to-+inf).
    probe = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 126.5, -126.5], dtype=torch.float32)
    assert _pure_triton_rint_expr_torch(probe).tolist() == [-2, -2, 0, 0, 2, 2, 126, -126]
    np = pytest.importorskip("numpy")
    got_np = np.clip(np.rint(vals.numpy()), -127.0, 127.0).astype(np.int8)
    assert torch.equal(got_expr, torch.from_numpy(got_np))
def _ftz_f32(x: torch.Tensor) -> torch.Tensor:
    """Simulate FP32 flush-to-zero (any finite scalar with |x| < 2^-126 becomes signed zero)."""
    min_normal = 1.1754943508222875e-38
    return torch.where(x.abs() < min_normal, torch.zeros_like(x), x)
def test_muon_int8_e8m0_ftz_safe_encode_and_readback_golden_vectors() -> None:
    """Verify FTZ-safe E8M0 exp==0 encode/readback matches 5/5 golden vectors without inf/NaN."""
    src_path = REPO_ROOT / "src" / "zipsr_adamw" / "integrations" / "muon_int8_triton.py"
    src_txt = src_path.read_text(encoding="utf-8")
    code_only = "\n".join(ln.split("#", 1)[0] for ln in src_txt.splitlines())
    assert "tl.math.rint" not in code_only
    assert "libdevice.rint" not in code_only
    assert "1.7014118346046923e38" in code_only
    assert "1.1754943508222875e-38" in code_only
    fixture = REPO_ROOT / "tests" / "cpu" / "fixtures" / "muon_int8_e8m0_golden.json"
    blocks = json.loads(fixture.read_text(encoding="utf-8"))["blocks"]
    min_normal = 1.1754943508222875e-38
    inv_min_e8m0 = 1.7014118346046923e38  # 2^127 (normal FP32: 0x7f000000)
    # 1) Old unguarded formulas MUST break under FTZ on block_2 (e8m0 == 0, s = 2^-127).
    b2 = blocks["block_2_tiny_subnormal_underflow"]
    x2 = _f32_from_u32_hex(b2["input_u32_hex"]).view(1, 128)
    s_ftz_old = _ftz_f32(torch.exp2(torch.tensor(0.0 - 127.0, dtype=torch.float32)))
    assert float(s_ftz_old.item()) == 0.0
    assert not torch.isfinite(x2 / s_ftz_old).all()
    ref_q2 = torch.full((1, 128), 0, dtype=torch.int8)
    ref_s2 = torch.full((1, 1), 0, dtype=torch.uint8)
    _muon_int8_prepare_ref(
        x2,
        ref_q2,
        ref_s2,
        torch.empty((1, 128), dtype=torch.bfloat16),
        beta=0.0,
        nesterov=False,
        is_first=True,
        scale_dtype="e8m0",
    )
    assert int(ref_s2.item()) == 0
    assert (ref_q2.to(torch.float32) * s_ftz_old == 0.0).all()
    # 2) New FTZ-safe encode & read-back match all 5/5 golden vectors bit-for-bit.
    for name, blk in blocks.items():
        x = _f32_from_u32_hex(blk["input_u32_hex"]).view(1, 128)
        amax = x.abs().amax(dim=-1)
        is_zero = amax == 0.0
        raw_s = amax / 127.0
        s_normal = torch.maximum(raw_s, torch.tensor(min_normal, dtype=torch.float32))
        exp_normal = torch.clamp(torch.ceil(torch.log2(s_normal)) + 127.0, 0.0, 254.0)
        exp_b = torch.where(raw_s <= 5.877471754111438e-39, torch.zeros_like(exp_normal), exp_normal)
        exp_i = torch.where(is_zero, torch.full_like(exp_b, 127.0), exp_b).to(torch.int32)
        assert int(exp_i.item()) == blk["e8m0_u8"], name
        s_safe = torch.where(
            is_zero | (exp_i == 0),
            torch.ones_like(raw_s),
            _ftz_f32(torch.exp2((exp_i - 127).to(torch.float32))),
        )
        raw_scaled = torch.where(
            (exp_i == 0).view(1, 1),
            x * inv_min_e8m0,
            x / s_safe.view(1, 1),
        )
        scaled = torch.clamp(raw_scaled, -127.0, 127.0)
        assert torch.isfinite(scaled).all(), name
        q_got = _pure_triton_rint_expr_torch(scaled)
        q_bytes = bytes((int(v) & 0xFF) for v in q_got.reshape(-1).tolist())
        assert _sha256_16(q_bytes) == blk["sha256_16"]["q_int8_rint"], name
        s_prev = torch.where(
            exp_i == 0,
            torch.ones_like(raw_s),
            _ftz_f32(torch.exp2((exp_i - 127).to(torch.float32))),
        )
        dec_got = torch.where(
            (exp_i == 0).view(1, 1),
            (q_got.to(torch.float32) * min_normal) * 0.5,
            q_got.to(torch.float32) * s_prev.view(1, 1),
        )
        assert torch.isfinite(dec_got).all(), name
        dec_bytes = struct.pack("<128f", *dec_got.reshape(-1).tolist())
        assert _sha256_16(dec_bytes) == blk["sha256_16"]["decoded_fp32"], name
    # 3) Under scalar FTZ on read-back intermediates, |mq| >= 2 stays strictly normal FP32.
    mq_norm = torch.tensor([-127.0, -2.0, 2.0, 127.0], dtype=torch.float32)
    m_prev_norm = _ftz_f32(_ftz_f32(mq_norm * min_normal) * 0.5)
    assert (m_prev_norm.abs() >= min_normal).all()
    assert torch.equal(m_prev_norm, mq_norm * torch.tensor(5.877471754111438e-39, dtype=torch.float32))
_MLX_FIXTURES = REPO_ROOT.parent / "zipsr-mlx" / "tests" / "fixtures"
def _polar_sha16_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]
def test_alias_and_core_hook_registration() -> None:
    """Confirm ZipSRMuon alias matches MuonWithZipSRAux and hooks register cleanly."""
    assert ZipSRMuon is MuonWithZipSRAux
    import zipsr_adamw.integrations.muon_int8_triton as mi8
    assert mi8._MUON_PREPARE_REF_FN is _muon_int8_prepare_ref
    assert mi8._MUON_WRITEBACK_REF_FN is _muon_bf16_sr_writeback_ref
def test_cross_vendor_5x_int8_and_20x_bf16_sr_cwd_golden_cpu() -> None:
    """Verify CPU ref matches Stage 3A Metal golden fixtures 0-bit (5/5 + 20/20)."""
    p_i8 = _MLX_FIXTURES / "muon_int8_e8m0_golden.json"
    p_wb = _MLX_FIXTURES / "muon_bf16_sr_cwd_golden.json"
    if not (p_i8.is_file() and p_wb.is_file()):
        pytest.skip("Sibling zipsr-mlx fixtures not present")
    raw_i8 = p_i8.read_bytes()
    assert _polar_sha16_bytes(raw_i8) == "804fcdf7ef44f1e6"
    for name, blk in json.loads(raw_i8.decode("utf-8"))["blocks"].items():
        g_u32 = torch.tensor([int(h, 16) for h in blk["input_u32_hex"]], dtype=torch.int64).to(torch.uint32)
        g_f32 = g_u32.view(torch.float32).reshape(1, 128)
        mq = torch.zeros((1, 128), dtype=torch.int8)
        ms = torch.full((1, 1), 127, dtype=torch.uint8)
        out = torch.empty((1, 128), dtype=torch.bfloat16)
        _muon_int8_prepare_ref(g_f32, mq, ms, out, beta=0.0, nesterov=False, is_first=True, scale_dtype="e8m0")
        assert int(ms[0, 0].item()) == blk["e8m0_u8"], name
        assert _polar_sha16_bytes(mq.numpy().tobytes()) == blk["sha256_16"]["q_int8_rint"], name
    raw_wb = p_wb.read_bytes()
    assert _polar_sha16_bytes(raw_wb) == "f2c17449ba8e6b9a"
    for vec in json.loads(raw_wb.decode("utf-8"))["vectors"]:
        shape = tuple(vec["shape"])
        p_u16 = torch.tensor([int(h, 16) for h in vec["p_bf16_u16_hex"]], dtype=torch.int64).to(torch.uint16)
        p_bf = p_u16.view(torch.bfloat16).reshape(shape).clone()
        if vec["o_is_bf16_u16"]:
            o_t = (
                torch.tensor([int(h, 16) for h in vec["o_hex"]], dtype=torch.int64)
                .to(torch.uint16)
                .view(torch.bfloat16)
                .reshape(shape)
            )
        else:
            o_t = (
                torch.tensor([int(h, 16) for h in vec["o_hex"]], dtype=torch.int64)
                .to(torch.uint32)
                .view(torch.float32)
                .reshape(shape)
            )
        _muon_bf16_sr_writeback_ref(
            p_bf,
            o_t,
            lr=1.0,
            eff_lr=vec["eff_lr"],
            weight_decay=0.0,
            base_seed=int(vec["seed_hex"], 16),
            step_counter=vec["step"],
            philox_rounds=vec["n_rounds"],
            use_cwd=vec["use_cwd"],
            decay_override=vec["decay"],
        )
        got = hashlib.sha256(p_bf.view(torch.uint16).reshape(-1).numpy().tobytes()).hexdigest()
        assert got == vec["expected_sha256"], f"{vec['id']}: CPU ref mismatch"
def test_r_p1_1_and_r_p1_2_routing_safety() -> None:
    """Verify aux safety tags preserved, tied aliases aggregated, and hard exclusions un-clearable."""
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok = nn.Embedding(64, 32)  # anonymous Embedding name
            self.lm_head = nn.Linear(32, 64, bias=False)
            self.lm_head.weight = self.tok.weight  # tied to tok!
            self.output = nn.Linear(32, 64, bias=False)  # top-level output.weight
            self.router = nn.Linear(32, 8, bias=False)
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.mlp = nn.ModuleDict(
                {
                    "gate_proj": nn.Linear(32, 64, bias=False),  # dense SwiGLU -> Muon!
                    "gate": nn.Linear(32, 8, bias=False),  # MoE router -> aux!
                }
            )
            self.ln = nn.LayerNorm(32)
            self.conv = nn.Conv2d(4, 4, 3)
    m = _ToyModel()
    m_groups, aux_groups, emb_ids, norm_ids = split_muon_and_zipsr_param_groups(
        m,
        promote_embeddings=True,
        promote_norms=True,
        promote_dtypes=False,
        exempt_patterns=(),  # MUST NOT clear hard exclusions!
    )
    muon_ids = {id(p) for g in m_groups for p in g["params"]}
    assert id(m.q_proj.weight) in muon_ids
    assert id(m.mlp["gate_proj"].weight) in muon_ids
    for excl in (
        m.tok.weight,
        m.lm_head.weight,
        m.output.weight,
        m.router.weight,
        m.mlp["gate"].weight,
        m.ln.weight,
        m.conv.weight,
    ):
        assert id(excl) not in muon_ids, f"Should be excluded from Muon: {excl.shape}"
    assert id(m.tok.weight) in emb_ids
    assert id(m.router.weight) in norm_ids
    # R-P1-1: aux groups must preserve emb/router safety tags even with promote_dtypes=False.
    aux_router = [g for g in aux_groups if any(id(p) == id(m.router.weight) for p in g["params"])]
    assert aux_router and aux_router[0].get("fp32_state") is True
    assert float(aux_router[0].get("weight_decay", 1.0)) == 0.0
    aux_emb = [g for g in aux_groups if any(id(p) == id(m.tok.weight) for p in g["params"])]
    assert aux_emb and aux_emb[0].get("is_embedding") is True
def test_add_param_group_guards_and_delta_zdr2_default() -> None:
    """Enforce ndim==2 on is_muon=True, warn on ambiguous None, default ZDR2, reject odd ZDR1."""
    m = nn.Sequential(nn.Linear(16, 16, bias=False))
    opt = ZipSRMuon(m, muon_momentum_mode="int8_block128", muon_weight_mode="bf16_sr")
    with pytest.raises(ValueError, match="2D"):
        opt.add_param_group({"params": [nn.Parameter(torch.randn(16))], "is_muon": True})
    with pytest.raises(ValueError, match="2D"):
        opt.add_param_group({"params": [nn.Parameter(torch.randn(2, 4, 8))], "is_muon": True})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.add_param_group({"params": [nn.Parameter(torch.randn(8, 8))]})
    assert any(issubclass(w.category, UserWarning) for w in caught)
    odd_p = nn.Parameter(torch.randn(3, 5, dtype=torch.bfloat16))
    bufs = allocate_delta_buffers(128, torch.device("cpu"), delta_mode=DELTA_MODE_SIGNED_ULP_MOD16)
    opt.attach_delta_buffers({odd_p: bufs})
    assert opt._delta_attachments[id(odd_p)][1] == DELTA_MODE_SIGNED_ULP_MOD16
    bufs_zdr1 = allocate_delta_buffers(128, torch.device("cpu"), delta_mode=DELTA_MODE_MONO_TRIT_1ULP)
    with pytest.raises(ValueError, match="ZDR1"):
        opt.attach_delta_buffers({odd_p: bufs_zdr1}, delta_mode=DELTA_MODE_MONO_TRIT_1ULP)
def test_polar_express_normuon_bucketing_and_ckpt_backcompat() -> None:
    """Verify two PE enums, FP16 rejection, 3D bmm, bucketing, NorMuon, and v0.2.8.8 ckpt load."""
    assert POLAR_EXPRESS_COEFFS["nanochat_prebaked_1p02"] != (POLAR_EXPRESS_COEFFS["paper_v5_1p01_unbuffered_last"])
    with pytest.raises(ValueError, match="float16"):
        polar_express_2d(torch.randn(8, 8, dtype=torch.float16))
    with pytest.raises(ValueError, match="float16"):
        polar_express_2d(torch.randn(8, 8, dtype=torch.bfloat16), work_dtype="float16")
    mats = torch.randn(3, 32, 64, dtype=torch.bfloat16)
    o_b = batched_polar_express_3d(mats, variant="nanochat_prebaked_1p02")
    o_u = batched_polar_express_3d(mats, variant="paper_v5_1p01_unbuffered_last")
    o_0 = polar_express_2d(mats[0], variant="nanochat_prebaked_1p02")
    assert torch.allclose(o_b[0].float(), o_0.float(), atol=1e-2, rtol=1e-2)
    assert not torch.equal(o_b, o_u)
    # Bucketing caps batch by max_bucket_bytes and DEFAULT_MAX_BUCKET_BATCH (64).
    ps = [torch.randn(64, 64) for _ in range(20)]
    chunks = build_ortho_buckets(
        [(p, p) for p in ps],
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        steps=5,
        work_dtype=torch.bfloat16,
        max_bucket_bytes=128 * 1024 * 1024,
        max_batch=32,
    )
    assert len(chunks) == 1 and len(chunks[0]) == 20
    chunks_16 = build_ortho_buckets(
        [(p, p) for p in ps],
        ortho_method="polar_express",
        variant="nanochat_prebaked_1p02",
        steps=5,
        work_dtype=torch.bfloat16,
        max_bucket_bytes=128 * 1024 * 1024,
        max_batch=16,
    )
    assert len(chunks_16) == 2 and len(chunks_16[0]) == 16 and len(chunks_16[1]) == 4
    # NorMuon preserves Frobenius norm.
    o_in = torch.randn(16, 32, dtype=torch.float32)
    o_nm, v_nm = apply_normuon_post_ortho_local(o_in, None, beta2=0.95)
    assert v_nm.shape == (16, 1)
    assert torch.allclose(o_nm.norm(), o_in.norm(), rtol=1e-5, atol=1e-5)
    # v0.2.8.8 checkpoint missing ortho_method / use_normuon / cwd_2d_only must load cleanly.
    m = nn.Sequential(nn.Linear(32, 32, bias=False))
    m[0].weight.data = m[0].weight.data.to(torch.bfloat16)
    opt_old = ZipSRMuon(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
        ortho_method="ns5",
        use_normuon=False,
        cwd_2d_only=False,
    )
    m[0].weight.grad = torch.randn_like(m[0].weight)
    opt_old.step()
    sd_legacy = opt_old.state_dict()
    for k in ("ortho_method", "polar_express_variant", "use_normuon", "cwd_2d_only"):
        sd_legacy["zipsr_muon_meta"].pop(k, None)
    opt_new = ZipSRMuon(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
    )
    opt_new.load_state_dict(sd_legacy, strict_meta=True)
    # normuon_v survives fp32 -> int8 conversion branch!
    opt_nm_f = ZipSRMuon(
        m,
        muon_momentum_mode="fp32",
        muon_weight_mode="bf16_sr",
        ortho_method="polar_express",
        use_normuon=True,
        cwd_2d_only=True,
    )
    m[0].weight.grad = torch.randn_like(m[0].weight)
    opt_nm_f.step()
    sd_nm = opt_nm_f.state_dict()
    opt_nm_i8 = ZipSRMuon(
        m,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        muon_scale_dtype="e8m0",
        ortho_method="polar_express",
        use_normuon=True,
        cwd_2d_only=True,
    )
    opt_nm_i8.load_state_dict(sd_nm, strict_meta=False)
    st_converted = opt_nm_i8.muon_state[m[0].weight]
    assert "m_q" in st_converted and "m_scale" in st_converted and "normuon_v" in st_converted
def test_smooth_knee_8bit_6bit_and_4bit_hold() -> None:
    """Verify smooth_knee 8-bit/6-bit enums are finite, reject FP16, and 4-bit raises ValueError."""
    assert set(POLAR_EXPRESS_COEFFS) == {
        "nanochat_prebaked_1p02",
        "paper_v5_1p01_unbuffered_last",
        "smooth_knee_8bit_1p02",
        "smooth_knee_6bit_1p02",
    }
    assert "smooth_knee_4bit_1p02" not in POLAR_EXPRESS_COEFFS
    torch.manual_seed(0)
    mats_bf16 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    mats_tall = torch.randn(64, 32, dtype=torch.float32)
    ref_nc = batched_polar_express_3d(mats_bf16, variant="nanochat_prebaked_1p02")
    for var in ("smooth_knee_8bit_1p02", "smooth_knee_6bit_1p02"):
        assert len(POLAR_EXPRESS_COEFFS[var]) == 5
        o3 = batched_polar_express_3d(mats_bf16, variant=var, work_dtype=torch.bfloat16)
        o2 = polar_express_2d(mats_bf16[0], variant=var, work_dtype=torch.bfloat16)
        ot = polar_express_2d(mats_tall, variant=var, work_dtype=torch.float32)
        assert torch.isfinite(o3).all() and torch.isfinite(ot).all()
        assert torch.allclose(o3[0].float(), o2.float(), atol=1e-2, rtol=1e-2)
        assert not torch.equal(o3, ref_nc)
        with pytest.raises(ValueError, match="float16"):
            polar_express_2d(torch.randn(8, 8, dtype=torch.float16), variant=var)
        with pytest.raises(ValueError, match="float16"):
            polar_express_2d(torch.randn(8, 8, dtype=torch.bfloat16), variant=var, work_dtype="float16")
    with pytest.raises(ValueError, match="smooth_knee_4bit_1p02"):
        polar_express_2d(mats_tall, variant="smooth_knee_4bit_1p02")
    m = nn.Sequential(nn.Linear(32, 32, bias=False))
    with pytest.raises(ValueError, match="smooth_knee_4bit_1p02"):
        ZipSRMuon(
            m,
            ortho_method="polar_express",
            polar_express_variant="smooth_knee_4bit_1p02",  # type: ignore[arg-type]
        )
def _rc5_find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
def _muon_fsdp_parity_worker(
    rank: int,
    world_size: int,
    port: int,
    w_full_init: torch.Tensor,
    g_full_init: torch.Tensor,
    mode: str,
    shard_dim: int,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh
        mesh = init_device_mesh("cpu", (world_size,))
        w_shard = w_full_init.chunk(world_size, dim=shard_dim)[rank].clone().requires_grad_(True)
        g_shard = g_full_init.chunk(world_size, dim=shard_dim)[rank].clone()
        w_dt = nn.Parameter(DTensor.from_local(w_shard, mesh, [Shard(shard_dim)], run_check=False))
        class _M(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = w_dt
        m = _M()
        opt = MuonWithZipSRAux(
            m,
            muon_lr=0.02,
            muon_momentum_mode=mode,  # type: ignore[arg-type]
            muon_weight_mode="fp32",
            promote_dtypes=False,
            use_triton=False,
        )
        w_dt.grad = DTensor.from_local(g_shard, mesh, [Shard(shard_dim)], run_check=False)
        opt.step()
        w_after = w_dt.full_tensor().detach().cpu()
        if mode == "fp32":
            assert isinstance(opt.muon_state[w_dt]["momentum_buffer"], DTensor)
        if rank == 0:
            torch.save(w_after, out_path)
        dist.barrier()
    finally:
        dist.destroy_process_group()
def test_rt20_15_muon_fsdp2_shard0_parity_and_shard1_no_crash(tmp_path: Path) -> None:
    _require_public_dtensor()
    torch.manual_seed(42)
    w_init = torch.randn(64, 32, dtype=torch.float32)
    g_init = torch.randn(64, 32, dtype=torch.float32)
    # 1-GPU baseline.
    class _M1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Parameter(w_init.clone())
    for mode in ("fp32", "int8_block128"):
        m1 = _M1()
        opt1 = MuonWithZipSRAux(
            m1,
            muon_lr=0.02,
            muon_momentum_mode=mode,  # type: ignore[arg-type]
            muon_weight_mode="fp32",
            promote_dtypes=False,
            use_triton=False,
        )
        m1.fc.grad = g_init.clone()
        opt1.step()
        out_p = str(tmp_path / f"muon_s0_{mode}.pt")
        mp.spawn(
            _muon_fsdp_parity_worker,
            args=(2, _rc5_find_free_port(), w_init, g_init, mode, 0, out_p),
            nprocs=2,
            join=True,
        )
        w2 = torch.load(out_p, weights_only=True)
        max_diff = float((m1.fc.detach() - w2).abs().max().item())
        assert max_diff < 1e-6, f"Muon {mode} Shard(0) diverged vs 1-GPU: max_diff={max_diff}"
    # Shard(1) TP smoke test must NOT crash!
    out_tp = str(tmp_path / "muon_s1.pt")
    mp.spawn(
        _muon_fsdp_parity_worker,
        args=(2, _rc5_find_free_port(), w_init, g_init, "int8_block128", 1, out_tp),
        nprocs=2,
        join=True,
    )
    w_tp = torch.load(out_tp, weights_only=True)
    assert w_tp.shape == (64, 32) and torch.isfinite(w_tp).all()
def test_rt20_16_17_v013_compat_add_group_nan_guard_state_dup_and_bf16_ns() -> None:
    torch.manual_seed(7)
    # RT20-17: BF16 input runs BF16 GEMMs and outputs contiguous BF16 for tall matrices too!
    g_bf = torch.randn(64, 16, dtype=torch.bfloat16)
    o_bf = newton_schulz_5(g_bf, steps=5)
    assert o_bf.dtype == torch.bfloat16 and o_bf.is_contiguous() and o_bf.shape == (64, 16)
    assert torch.isfinite(o_bf).all()
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(32, 32, bias=False)
    # RT20-16: v0.1.3 checkpoint (no zipsr_muon_meta, "momentum_buffer") auto-converts into int8_block128!
    m_old = _M()
    opt_old = MuonWithZipSRAux(m_old, muon_momentum_mode="fp32", muon_weight_mode="fp32", use_triton=False)
    m_old.fc.weight.grad = torch.randn_like(m_old.fc.weight)
    opt_old.step()
    legacy_sd = opt_old.state_dict()
    legacy_sd.pop("zipsr_muon_meta", None)
    m_new = _M()
    opt_new = MuonWithZipSRAux(
        m_new,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        promote_dtypes=True,
        use_triton=False,
    )
    opt_new.load_state_dict(legacy_sd, strict_meta=True)
    assert "m_q" in opt_new.muon_state[m_new.fc.weight]
    m_new.fc.weight.grad = torch.randn_like(m_new.fc.weight)
    opt_new.step()
    # RT20-16: add_param_group casts FP32 2D param to BF16 under bf16_sr + promote_dtypes.
    extra = nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    opt_new.add_param_group({"params": [extra], "is_muon": True})
    assert extra.dtype == torch.bfloat16
    # RT20-16: persistent opt.state[p] mutations & zero 2.0x storage duplication in state_dict().
    opt_new.state[m_new.fc.weight]["custom_tag"] = 123
    assert opt_new.state[m_new.fc.weight]["custom_tag"] == 123
    sd_new = opt_new.state_dict()
    unique_ptrs: set[int] = set()
    unified_elems = 0
    for st in sd_new["state"].values():
        for v in st.values():
            if isinstance(v, torch.Tensor):
                unique_ptrs.add(v.untyped_storage().data_ptr())
                unified_elems += v.numel()
    muon_ptrs = {
        v.untyped_storage().data_ptr()
        for st in sd_new["muon"]["state"].values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    }
    assert muon_ptrs.issubset(unique_ptrs)
    assert unified_elems > 0
    # RT20-16: lr=0.0, wd=0.0 with NaN grad leaves weights finite & step untouched!
    m_z = _M()
    w0 = m_z.fc.weight.detach().clone()
    opt_z = MuonWithZipSRAux(
        m_z,
        muon_lr=0.0,
        weight_decay=0.0,
        muon_momentum_mode="int8_block128",
        muon_weight_mode="bf16_sr",
        use_triton=False,
    )
    m_z.fc.weight.grad = torch.full_like(m_z.fc.weight, float("nan"))
    opt_z.step()
    assert torch.isfinite(m_z.fc.weight).all()
    assert torch.equal(m_z.fc.weight.detach(), w0.to(m_z.fc.weight.dtype))
    assert m_z.fc.weight not in opt_z.muon_state
    assert math.isclose(opt_z._compute_eff_lr(0.02, 64, 32), 0.02 * math.sqrt(2.0), rel_tol=1e-9)
def test_newton_schulz_5_orthogonalization_wide_and_tall() -> None:
    torch.manual_seed(7)
    for shape in ((32, 64), (64, 32)):
        g = torch.randn(*shape, dtype=torch.float32)
        ortho = newton_schulz_5(g, steps=5)
        assert ortho.shape == shape
        svals = torch.linalg.svdvals(ortho)
        assert float(svals.min().item()) > 0.65
        assert float(svals.max().item()) < 1.35
class _MiniTransformerMoE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(128, 64)
        self.norm = nn.RMSNorm(64)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(64, 4, bias=False)
        self.mlp.gate_proj = nn.Linear(64, 128, bias=False)
        self.mlp.up_proj = nn.Linear(64, 128, bias=False)
        self.mlp.down_proj = nn.Linear(128, 64, bias=False)
        self.experts_w1 = nn.Parameter(torch.randn(2, 64, 64, dtype=torch.bfloat16))
        self.lm_head = nn.Linear(64, 128, bias=False)
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.embed_tokens(idx)).to(dtype=self.mlp.gate_proj.weight.dtype)
        gate_w = self.mlp.gate(h.to(dtype=self.mlp.gate.weight.dtype)).mean(dim=-1, keepdim=True).to(dtype=h.dtype)
        h_ff = torch.nn.functional.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h)
        out = self.mlp.down_proj(h_ff) + gate_w * 0.0 + self.experts_w1.sum() * 0.0
        return self.lm_head(out.to(dtype=self.lm_head.weight.dtype)).float()
def test_muon_with_zipsr_aux_grouping_convergence_lr_and_resume() -> None:
    torch.manual_seed(42)
    m = _MiniTransformerMoE()
    for mod in (m.mlp.gate_proj, m.mlp.up_proj, m.mlp.down_proj, m.mlp.gate, m.lm_head):
        mod.weight.data = mod.weight.data.to(dtype=torch.bfloat16)
    muon_grps, aux_grps, _emb_ids, _norm_ids = split_muon_and_zipsr_param_groups(m)
    muon_names = set(muon_grps[0]["param_names"])
    aux_names = {n for g in aux_grps for n in g["param_names"]}
    assert muon_names == {
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    }
    assert {
        "embed_tokens.weight",
        "norm.weight",
        "mlp.gate.weight",
        "experts_w1",
        "lm_head.weight",
    }.issubset(aux_names)
    opt = MuonWithZipSRAux(m, muon_lr=0.05, aux_lr=5e-3, weight_decay=0.01, use_triton=False)
    assert opt.aux_optimizer.emb_state_fp32 is False
    assert opt.aux_optimizer.cautious_2d_only is True
    # LRScheduler passthrough by live group-dict reference
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    init_muon_lr = opt._muon_groups[0]["lr"]
    init_aux_lr = opt.aux_optimizer.param_groups[0]["lr"]
    m_clone = _MiniTransformerMoE()
    for mod in (
        m_clone.mlp.gate_proj,
        m_clone.mlp.up_proj,
        m_clone.mlp.down_proj,
        m_clone.mlp.gate,
        m_clone.lm_head,
    ):
        mod.weight.data = mod.weight.data.to(dtype=torch.bfloat16)
    m_clone.load_state_dict(m.state_dict())
    opt_clone = MuonWithZipSRAux(m_clone, muon_lr=0.05, aux_lr=5e-3, weight_decay=0.01, use_triton=False)
    idx = torch.randint(0, 128, (2, 8))
    loss_first = None
    loss_last = None
    saved_sd: dict[str, Any] | None = None
    for s in range(10):
        loss = m(idx).pow(2).mean()
        if s == 0:
            loss_first = float(loss.item())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        loss_last = float(loss.item())
        if s == 4:
            saved_sd = opt.state_dict()
            assert "muon" in saved_sd and "aux" in saved_sd
            assert saved_sd["aux"]["zipsr_meta"]["schema_version"] == 2
            opt_clone.load_state_dict(saved_sd)
            m_clone.load_state_dict(m.state_dict())
    assert opt._muon_groups[0]["lr"] == pytest.approx(init_muon_lr * 0.25)
    assert opt.aux_optimizer.param_groups[0]["lr"] == pytest.approx(init_aux_lr * 0.25)
    assert loss_first is not None and loss_last is not None and loss_last < loss_first
    # Post-resume parity check after aligning both model weights and optimizer state at step 10
    assert saved_sd is not None
    m_clone.load_state_dict(m.state_dict())
    opt_c2 = MuonWithZipSRAux(m_clone, muon_lr=0.05, aux_lr=5e-3, weight_decay=0.01, use_triton=False)
    opt_c2.load_state_dict(opt.state_dict())
    x2 = torch.randint(0, 128, (2, 8))
    m(x2).pow(2).mean().backward()
    opt.step()
    m_clone(x2).pow(2).mean().backward()
    opt_c2.step()
    for p1, p2 in zip(m.parameters(), m_clone.parameters(), strict=True):
        assert torch.equal(p1, p2)
def test_muon_with_zipsr_aux_external_muon_passthrough() -> None:
    calls: dict[str, int] = {"step": 0, "zero_grad": 0, "state_dict": 0, "load_state_dict": 0}
    class _RecordingMuon:
        def __init__(self, groups: list[dict[str, Any]]) -> None:
            self.param_groups = groups
            self.loaded = False
        def step(self) -> None:
            calls["step"] += 1
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is not None:
                        p.data.add_(p.grad, alpha=-g["lr"])
        def zero_grad(self, set_to_none: bool = True) -> None:
            calls["zero_grad"] += 1
            for g in self.param_groups:
                for p in g["params"]:
                    if set_to_none:
                        p.grad = None
                    elif p.grad is not None:
                        p.grad.zero_()
        def state_dict(self) -> dict[str, Any]:
            calls["state_dict"] += 1
            return {"tag": "fake_muon"}
        def load_state_dict(self, sd: dict[str, Any]) -> None:
            calls["load_state_dict"] += 1
            self.loaded = sd.get("tag") == "fake_muon"
    m = _MiniTransformerMoE()
    for mod in (m.mlp.gate_proj, m.mlp.up_proj, m.mlp.down_proj, m.mlp.gate, m.lm_head):
        mod.weight.data = mod.weight.data.to(dtype=torch.bfloat16)
    opt = MuonWithZipSRAux(
        m,
        muon_lr=0.01,
        aux_lr=1e-3,
        use_triton=False,
        muon_optimizer_factory=lambda groups: _RecordingMuon(groups),
    )
    assert opt.external_muon is not None
    opt.param_groups[0]["lr"] = 0.02
    assert opt.external_muon.param_groups[0]["lr"] == pytest.approx(0.02)
    m(torch.randint(0, 128, (2, 8))).pow(2).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    assert calls == {"step": 1, "zero_grad": 1, "state_dict": 1, "load_state_dict": 1}
    assert opt.external_muon.loaded is True
def _decode_mode2_inplace(
    w_old_u16: torch.Tensor,
    idx_i64: torch.Tensor,
    val_u16: torch.Tensor,
    cnt_b_u8: torch.Tensor,
    *,
    e_base: int = 120,
    block_size: int = MUON_INT8_BLOCK_SIZE,
) -> torch.Tensor:
    """Exact decoder for DELTA_MODE_MONO_TRIT_1ULP (ZDR1 absolute-on-escape).

    Note: base commit `4fcbe16` `step_device.py` only implements modes 0/1; mode 2
    mirrors the Stage-1 ZDR1 absolute-on-escape encoding (`w_new_u16` when `|du| >= 16`),
    while mode 3 (`DELTA_MODE_SIGNED_ULP_MOD16`) provides Abelian Z/65536Z invertibility.
    """
    n_el = int(w_old_u16.numel())
    out = w_old_u16.clone().to(torch.int32)
    n_blk = (n_el + block_size - 1) // block_size
    blk_bucket_pos: list[list[list[int]]] = []
    for blk_id in range(n_blk):
        buckets: list[list[int]] = [[] for _ in range(8)]
        start = blk_id * block_size
        end = min(start + block_size, n_el)
        for pos in range(start, end):
            eo = (int(out[pos].item()) >> 7) & 0xFF
            bk = min(max(eo - e_base, 0), 7)
            buckets[bk].append(pos)
        for bk in range(8):
            assert int(cnt_b_u8[blk_id * 8 + bk].item()) == len(buckets[bk])
        blk_bucket_pos.append(buckets)
    for j in range(int(idx_i64.numel())):
        code = int(idx_i64[j].item())
        val = int(val_u16[j].item())
        local_rank = code & 0x7F
        esc = (code >> 7) & 0x1
        bk = (code >> 8) & 0x7
        blk_id = code >> 11
        pos = blk_bucket_pos[blk_id][bk][local_rank]
        if esc:
            out[pos] = val
        else:
            ov = int(out[pos].item())
            mo = (ov ^ 0x8000) if (ov & 0x8000) == 0 else (ov ^ 0xFFFF)
            du = val - 16
            mn = (mo + du) & 0xFFFF
            nv = (mn ^ 0x8000) if mn >= 0x8000 else (mn ^ 0xFFFF)
            out[pos] = nv
    return out.to(torch.uint16)
def test_slice_guard_table_thread_safety() -> None:
    table = SliceGuardTable()
    n_slices = 8
    for s in range(n_slices):
        table.register_slice(
            f"e{s}",
            layer_name="layer.w13",
            logical_expert_id=s,
            physical_slot_id=s,
            slice_offset=s * 64,
            slice_numel=64,
            epoch_token=0,
            data_ptr=0x10000 + s * 0x1000,
            slice_ver=0,
        )
    errors: list[Exception] = []
    def worker(wid: int) -> None:
        try:
            key = f"e{wid}"
            cur_ver = 0
            cur_ep = 0
            for step in range(40):
                if step % 5 == 0:
                    cur_ep += 1
                    new_slot = 100 + wid * 100 + cur_ep
                    new_ptr = 0x20000 + wid * 0x1000 + cur_ep * 16
                    table.set_guard(
                        key,
                        cur_ep,
                        physical_slot_id=new_slot,
                        data_ptr=new_ptr,
                        fenced=True,
                    )
                    table.release_guard(key, cur_ep, slice_ver=cur_ver)
                else:
                    g = table.get_guard(key)
                    assert g is not None
                    table.validate_slice_delta(
                        key,
                        epoch_token=g.epoch_token,
                        physical_slot_id=g.physical_slot_id,
                        data_ptr=g.data_ptr,
                        from_ver=cur_ver,
                        to_ver=cur_ver + 1,
                    )
                    cur_ver += 1
                _ = table.compute_layout_signature_v3(moe_backend="TRITON")
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_slices)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors, f"Concurrent SliceGuardTable error(s): {errors}"
    for s in range(n_slices):
        assert table.get_slice_ver(f"e{s}") == 32
def test_muon_writeback_ref_all_delta_modes_exact_parity_and_overflow() -> None:
    torch.manual_seed(12345)
    # Includes partial tail block (300 = 2*128 + 44) to test mask & bucket conservation.
    shape = (10, 30)
    numel = 300
    n_blk = (numel + MUON_INT8_BLOCK_SIZE - 1) // MUON_INT8_BLOCK_SIZE
    w_init = (torch.randn(shape, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    ortho = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    # Baseline EPILOGUE=0 reference.
    w_base = w_init.clone()
    _muon_bf16_sr_writeback_ref(
        w_base,
        ortho,
        lr=0.02,
        eff_lr=0.02,
        weight_decay=0.01,
        base_seed=42,
        step_counter=7,
    )
    old_u16 = w_init.reshape(-1).view(torch.uint16)
    expected_u16 = w_base.reshape(-1).view(torch.uint16)
    for mode in (
        DELTA_MODE_OVERWRITE_U16,
        DELTA_MODE_XOR_U16,
        DELTA_MODE_MONO_TRIT_1ULP,
        DELTA_MODE_SIGNED_ULP_MOD16,
    ):
        w_cur = w_init.clone()
        bufs = allocate_delta_buffers(
            numel,
            "cpu",
            delta_mode=mode,
            num_blocks=n_blk if mode == DELTA_MODE_MONO_TRIT_1ULP else None,
        )
        launch_muon_bf16_sr_writeback(
            w_cur,
            ortho,
            lr=0.02,
            eff_lr=0.02,
            weight_decay=0.01,
            base_seed=42,
            step_counter=7,
            use_triton=False,
            epilogue=4,
            delta_mode=mode,
            delta_buffers=bufs,
        )
        assert torch.equal(w_cur.reshape(-1).view(torch.uint16), expected_u16)
        cnt, ovf = bufs.read_count_and_overflow()
        assert not ovf
        assert cnt == int((old_u16 != expected_u16).sum().item())
        if mode == DELTA_MODE_OVERWRITE_U16:
            recon = w_init.clone().reshape(-1).view(torch.int16)
            recon.index_copy_(
                0,
                bufs.idx_i32[:cnt].to(torch.int64),
                bufs.val_u16[:cnt].view(torch.int16),
            )
            assert torch.equal(recon.view(torch.uint16), expected_u16)
        elif mode == DELTA_MODE_XOR_U16:
            recon_bf16 = w_init.clone().reshape(-1)
            patch = SparseTensorDelta("w", bufs.idx_i32[:cnt], bufs.val_u16[:cnt], mode)
            apply_xor_delta_inplace(recon_bf16, patch)
            assert torch.equal(recon_bf16.view(torch.uint16), expected_u16)
        elif mode == DELTA_MODE_MONO_TRIT_1ULP:
            assert bufs.cnt_b_u8 is not None
            for blk_id in range(n_blk):
                expected_blk_n = min(MUON_INT8_BLOCK_SIZE, numel - blk_id * MUON_INT8_BLOCK_SIZE)
                blk_sum = int(bufs.cnt_b_u8[blk_id * 8 : (blk_id + 1) * 8].sum().item())
                assert blk_sum == expected_blk_n
            recon_u16 = _decode_mode2_inplace(
                old_u16,
                bufs.idx_i32[:cnt],
                bufs.val_u16[:cnt],
                bufs.cnt_b_u8,
                e_base=bufs.e_base,
            )
            assert torch.equal(recon_u16, expected_u16)
        else:
            recon_bf16 = w_init.clone().reshape(-1)
            patch = SparseTensorDelta("w", bufs.idx_i32[:cnt], bufs.val_u16[:cnt], mode)
            apply_signed_ulp_delta_inplace(recon_bf16, patch)
            assert torch.equal(recon_bf16.view(torch.uint16), expected_u16)
            # Reversible rollback via VersionedDeltaRing & invert_sparse_delta.
            ring = VersionedDeltaRing(capacity=4)
            ring.push([patch])
            inv = invert_sparse_delta(patch)
            apply_signed_ulp_delta_inplace(recon_bf16, inv)
            assert torch.equal(recon_bf16.view(torch.uint16), old_u16)
            # Self-cancelling coalesce drops all entries to zero.
            coal = coalesce_signed_delta_patches([patch, inv], from_ver=0, to_ver=2)
            assert coal.surviving_count == 0
            assert coal.patches == ()
    # Mode 2 with eff_lr=0, wd=0 still populates cnt_b_u8 bucket counts cleanly.
    bufs_noop = allocate_delta_buffers(numel, "cpu", delta_mode=DELTA_MODE_MONO_TRIT_1ULP, num_blocks=n_blk)
    w_noop = w_init.clone()
    launch_muon_bf16_sr_writeback(
        w_noop,
        ortho,
        lr=0.0,
        eff_lr=0.0,
        weight_decay=0.0,
        base_seed=42,
        step_counter=7,
        use_triton=False,
        epilogue=4,
        delta_mode=DELTA_MODE_MONO_TRIT_1ULP,
        delta_buffers=bufs_noop,
    )
    cnt0, ovf0 = bufs_noop.read_count_and_overflow()
    assert cnt0 == 0 and not ovf0
    assert bufs_noop.cnt_b_u8 is not None
    assert int(bufs_noop.cnt_b_u8.sum().item()) == numel
    # Bounded overflow flag triggers cleanly without out-of-bounds write.
    for mode in (DELTA_MODE_MONO_TRIT_1ULP, DELTA_MODE_SIGNED_ULP_MOD16):
        bufs_small = allocate_delta_buffers(
            4,
            "cpu",
            delta_mode=mode,
            num_blocks=n_blk if mode == DELTA_MODE_MONO_TRIT_1ULP else None,
        )
        w_ovf = w_init.clone()
        launch_muon_bf16_sr_writeback(
            w_ovf,
            ortho,
            lr=0.02,
            eff_lr=0.02,
            weight_decay=0.01,
            base_seed=42,
            step_counter=7,
            use_triton=False,
            epilogue=4,
            delta_mode=mode,
            delta_buffers=bufs_small,
        )
        cnt_s, ovf_s = bufs_small.read_count_and_overflow()
        assert ovf_s is True
        assert cnt_s > 4
def test_bf16_mono_roundtrip_helper_parity() -> None:
    all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16)
    rt = mono_u16_to_bf16_u16(bf16_to_mono_u16(all_u16))
    assert torch.equal(rt, all_u16)
def test_slice_guard_and_muon_writeback_fail_closed() -> None:
    from zipsr_adamw.sync.ring import AnchorFullSyncRequired, ExpertSliceGuard
    for kw in ({"epoch_token": -1}, {"physical_slot_id": -1}, {"data_ptr": -1}, {"slice_offset": -1}, {"slice_numel": -1}):
        base = dict(slice_key="e0", layer_name="l", logical_expert_id=0, physical_slot_id=0, slice_offset=0, slice_numel=8, epoch_token=0, data_ptr=1)
        base.update(kw)
        with pytest.raises(ValueError):
            ExpertSliceGuard(**base)
    tbl = SliceGuardTable()
    tbl.register_slice("e0", layer_name="l", logical_expert_id=0, physical_slot_id=0, slice_offset=0, slice_numel=8, epoch_token=0, data_ptr=16, slice_ver=0)
    with pytest.raises(AnchorFullSyncRequired, match="non_contiguous_slice_ver"):
        tbl.validate_slice_delta("e0", epoch_token=0, physical_slot_id=0, data_ptr=16, from_ver=1, to_ver=2)
    p, o = torch.zeros((4, 8), dtype=torch.bfloat16), torch.zeros((4, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Shape mismatch"):
        launch_muon_bf16_sr_writeback(p, o.T, lr=1e-2, eff_lr=1e-2, weight_decay=0.0, base_seed=0, step_counter=1, use_triton=False)
    with pytest.raises(ValueError, match="Device mismatch"):
        launch_muon_bf16_sr_writeback(p, o.to("meta"), lr=1e-2, eff_lr=1e-2, weight_decay=0.0, base_seed=0, step_counter=1, use_triton=False)
    with pytest.raises(ValueError, match="delta_buffers is required"):
        launch_muon_bf16_sr_writeback(p, o, lr=1e-2, eff_lr=1e-2, weight_decay=0.0, base_seed=0, step_counter=1, use_triton=False, epilogue=4)
def test_offline_compile_muon_zerodiff_epilogue_zero_spills() -> None:
    require_triton_cond(TRITON_ZIPSR_AVAILABLE, "triton not installed")
    import inspect
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    def _make_ast_source(fn: object, signature: dict[str, str], constexprs: dict[str, object]) -> object:
        raw_fn = getattr(fn, "fn", fn)
        merged = dict(constexprs)
        for name, param in inspect.signature(raw_fn).parameters.items():
            if name not in signature and name not in merged and param.default is not inspect.Parameter.empty:
                merged[name] = param.default
        return ASTSource(fn=fn, signature=signature, constexprs=merged)

    compile_targets: list[object] = []
    if "amd" in tb.backends:
        compile_targets.extend([GPUTarget("hip", "gfx1101", 32), GPUTarget("hip", "gfx942", 64)])
    if "nvidia" in tb.backends:
        for cc in (80, 100, 120):
            try:
                tgt = GPUTarget("cuda", cc, 32)
                if tb.backends["nvidia"].compiler.supports_target(tgt):
                    compile_targets.append(tgt)
            except Exception:
                pass
    require_triton_cond(bool(compile_targets), "No offline Triton GPU compiler backend available.")
    for target in compile_targets:
        arch = str(getattr(target, "arch", "unknown"))
        configs = [
            (0, 0, "*i32", 256),
            (4, DELTA_MODE_OVERWRITE_U16, "*i32", 256),
            (4, DELTA_MODE_XOR_U16, "*i32", 256),
            (4, DELTA_MODE_MONO_TRIT_1ULP, "*i64", 128),
            (4, DELTA_MODE_SIGNED_ULP_MOD16, "*i32", 256),
        ]
        for ep, dm, idx_sig, blk in configs:
            sig = {
                "p_ptr": "*bf16", "o_ptr": "*bf16", "numel": "i64", "decay": "fp32", "eff_lr": "fp32",
                "seed_u64": "i64", "step_lo": "u32", "step_hi": "u32", "delta_idx_ptr": idx_sig,
                "delta_val_ptr": "*u16", "delta_cursor_ptr": "*i32", "delta_ovf_ptr": "*i32",
                "delta_max_entries": "i64", "delta_cnt_b_ptr": "*u8", "delta_e_base": "i32",
            }
            src = _make_ast_source(
                fn=_muon_bf16_sr_writeback_kernel,
                signature=sig,
                constexprs={
                    "N_ROUNDS": 7, "BLOCK": blk, "EPILOGUE": ep, "DELTA_MODE": dm, "USE_CWD": False,
                },
            )
            comp = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1})
            assert comp is not None
            spills, issues = scan_kernel_spills(comp)
            assert spills == 0 and not issues, (
                f"target={arch} EPILOGUE={ep} DELTA_MODE={dm}: spills={spills} issues={issues}"
            )
def test_sta_f4_1_aurora_diag_high_rank_zero_row_and_normuon() -> None:
    from zipsr_adamw.integrations.muon_ortho import polar_express_2d
    gen = torch.Generator().manual_seed(2026)
    for shape in ((32, 16), (16, 32)):
        g = torch.randn(shape, generator=gen, dtype=torch.float32)
        g[0] = 0.0
        u = polar_express_2d(g, variant="nanochat_prebaked_1p02", steps=5, work_dtype=torch.float32, ortho_precond="aurora_diag")
        assert torch.isfinite(u).all() and float(u[0].abs().max()) == 0.0
        gram = (u.T @ u) if shape[0] >= shape[1] else (u[1:] @ u[1:].T)
        n = gram.shape[0]
        assert float((gram - torch.eye(n)).norm() / (n**0.5)) <= 0.25
    # [BG-STA-STAGE2-OPNORM]: 512x256 high-rank with 100x outlier + near-collinear + exact zero rows.
    for variant in ("nanochat_prebaked_1p02", "smooth_knee_8bit_1p02"):
        g = torch.randn(512, 256, generator=gen, dtype=torch.float32)
        g[:8] *= 100.0
        g[8:16] = g[0:1] + 1e-3 * torch.randn(8, 256, generator=gen)
        g[500:] = 0.0
        u = polar_express_2d(g, variant=variant, steps=5, work_dtype=torch.float32, ortho_precond="aurora_diag")
        assert torch.isfinite(u).all() and float(u[500:].abs().max()) == 0.0
        err = float((u.T @ u - torch.eye(256)).norm() / (256**0.5))
        assert err <= 0.25, f"{variant} 512x256 err={err:.4f} > 0.25"
    # Composition with use_normuon=True, default ortho_precond="none", 0 B/p extra state.
    m = nn.Sequential(nn.Linear(32, 64, bias=False)).to(torch.bfloat16)
    opt_def = MuonWithZipSRAux(m, ortho_method="polar_express", use_normuon=True, use_triton=False)
    opt_aur = MuonWithZipSRAux(m, ortho_method="polar_express", use_normuon=True, ortho_precond="aurora_diag", use_triton=False)
    assert opt_def.ortho_precond == "none" and "ortho_precond" not in opt_def._build_muon_meta()
    assert opt_aur._build_muon_meta()["ortho_precond"] == "aurora_diag"
    m[0].weight.grad = torch.randn_like(m[0].weight) * 0.1
    opt_aur.step()
    assert torch.isfinite(m[0].weight).all() and set(opt_aur.muon_state[m[0].weight].keys()) <= {"momentum_buffer", "step", "normuon_v"}
def test_sta_f4_2_rms_matched_moonlight_cap_zero_grad_and_wd() -> None:
    from zipsr_adamw.integrations.muon_ops import _VALID_MUON_ADJUST_LR_MODES, _resolve_rms_matched_eff_lr
    from zipsr_adamw.integrations.muon_ortho import ortho_batch_polar_express
    assert _VALID_MUON_ADJUST_LR_MODES == ("match_shape", "moonlight", "none", "rms_matched")
    lr, r, c = 0.02, 4096, 14336
    full_rms = 1.0 / (c**0.5)
    moonlight = lr * 0.2 * (c**0.5)
    assert _resolve_rms_matched_eff_lr(lr, r, c, full_rms) == pytest.approx(moonlight, rel=1e-12)
    assert _resolve_rms_matched_eff_lr(lr, r, c, 1e-4) == pytest.approx(1.50 * moonlight, rel=1e-12)
    assert _resolve_rms_matched_eff_lr(lr, r, c, 0.0) == 0.0 and _resolve_rms_matched_eff_lr(lr, r, c, 1e-12) == 0.0
    # Zero / near-zero grad skips step (eff_lr=0) while preserving decoupled WD (1 - lr * wd).
    for wm in ("fp32", "bf16_sr"):
        dt = torch.float32 if wm == "fp32" else torch.bfloat16
        m = nn.Sequential(nn.Linear(32, 32, bias=False)).to(dt)
        w0 = torch.full((32, 32), 2.0, dtype=dt)
        m[0].weight.data.copy_(w0)
        opt = MuonWithZipSRAux(m, muon_lr=0.1, weight_decay=0.5, muon_weight_mode=wm, muon_adjust_lr_mode="rms_matched", use_triton=False, promote_dtypes=False)
        m[0].weight.grad = torch.full((32, 32), 1e-12, dtype=dt)
        opt.step()
        expected = (w0.float() * (1.0 - 0.1 * 0.5)).to(dt)
        assert torch.allclose(m[0].weight.detach().float(), expected.float(), atol=(1e-5 if wm == "fp32" else 2e-2))
    # rms_out hook records exact global RMS.
    rms_out: dict[int, float] = {}
    p = torch.randn(32, 16)
    res = ortho_batch_polar_express([(p, p)], variant="nanochat_prebaked_1p02", steps=5, work_dtype=torch.float32, use_normuon=False, max_bucket_bytes=1 << 24, max_batch=4, rms_out=rms_out)
    assert rms_out[id(p)] == pytest.approx(float(res[id(p)][0].square().mean().sqrt().item()), rel=1e-6)
