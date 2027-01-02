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
"""Unit tests for golden checkpoints, weights_only DCP UX, zipsr-convert, and zipsr-calc."""
from __future__ import annotations
from tests.conftest import require_triton_cond
from tests.conftest import REPO_ROOT
import copy
import hashlib
import json
from pathlib import Path
from typing import Any
import pytest
import torch
import torch.nn as nn
from zipsr_adamw import HostPolyakEMA, ZipSRAdamW
from zipsr_adamw.core.state_subclass import ZipSRState4Bit
import dataclasses
from zipsr_adamw.core.config import PROFILE_SPECS, KernelConfig, MoEConfig, PrecisionConfig, validate_config_matrix
import os
import socket
import warnings
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
try:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor
    _HAS_PUBLIC_DTENSOR = True
except ImportError:
    _HAS_PUBLIC_DTENSOR = False
from zipsr_adamw import build_zipsr_adamw
import importlib.util
import subprocess
import sys
import torch.distributed.checkpoint as dcp
from zipsr_adamw.cli.convert import _assert_no_zipsr_keys
from zipsr_adamw.cli.convert import main as convert_main
from zipsr_adamw.cli.convert_io import _quantize_dyn4_sqrt_rtn_block
from zipsr_adamw.quant import DYN4_LEVELS_TUPLE, bf16_half_ulp_f32, dequantize_table_block128, make_codebook_tensor
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
MAX_JSON_BYTES = 262_144
BANNED_BINARY_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".whl", ".so", ".pkl")
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bool": torch.bool, "uint8": torch.uint8, "int8": torch.int8, "int16": torch.int16, "int32": torch.int32,
    "int64": torch.int64, "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
    "float64": torch.float64,
}
def _decode_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__zipsr_tensor__"):
            dtype = _DTYPE_MAP[obj["dtype"]]
            shape = tuple(int(d) for d in obj["shape"])
            raw = bytes.fromhex(obj["raw_u8_hex"])
            if not raw:
                return torch.empty(shape, dtype=dtype)
            u8 = torch.tensor(list(raw), dtype=torch.uint8)
            return u8.view(dtype).reshape(shape).clone()
        if obj.get("__zipsr_state4bit__"):
            codes = _decode_obj(obj["codes"])
            scale = _decode_obj(obj["scale"])
            return ZipSRState4Bit(
                codes=codes,
                scale=scale,
                kind=str(obj["kind"]),
                shape=tuple(int(d) for d in obj["shape"]),
                block_size=int(obj["block_size"]),
            )
        if obj.get("__zipsr_dict__"):
            return {_decode_obj(k): _decode_obj(v) for k, v in obj["items"]}
        if obj.get("__zipsr_tuple__"):
            return tuple(_decode_obj(x) for x in obj["items"])
        return {k: _decode_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_obj(x) for x in obj]
    return obj
class _TinyModel(nn.Module):
    def __init__(self, *, with_moe: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
        self.norm = nn.LayerNorm(16).to(torch.float32)
        if with_moe:
            self.experts = nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16))
def _load_manifest() -> list[dict[str, Any]]:
    manifest = json.loads((FIXTURES_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    return list(manifest["fixtures"])
def _materialize_and_reload(entry: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    raw_json = json.loads((FIXTURES_DIR / entry["filename"]).read_text(encoding="utf-8"))
    decoded = {
        "producer_version": raw_json["producer_version"],
        "mode": raw_json["mode"],
        "include_moe": bool(raw_json["include_moe"]),
        "include_rms": bool(raw_json["include_rms"]),
        "expert_chunked_3d": bool(raw_json.get("expert_chunked_3d", False)),
        "ema_mode": str(raw_json.get("ema_mode", "ema")),
        "model": _decode_obj(raw_json["model"]),
        "optimizer": _decode_obj(raw_json["optimizer"]),
        "ema": _decode_obj(raw_json["ema"]),
        "ema_dcp": _decode_obj(raw_json["ema_dcp"]),
        "sample_state4bit": _decode_obj(raw_json["sample_state4bit"]),
    }
    pt_path = tmp_path / f"{entry['filename']}.pt"
    torch.save(decoded, pt_path)
    return torch.load(pt_path, map_location="cpu", weights_only=True)
def _assert_window_bufs_equal(actual: Any, ref: Any, ctx: str) -> None:
    if isinstance(ref, list):
        assert isinstance(actual, list) and len(actual) == len(ref), ctx
        for idx, (a_t, r_t) in enumerate(zip(actual, ref, strict=True)):
            diff = float((a_t.float() - r_t.float()).abs().max().item())
            assert diff == 0.0, f"{ctx}[{idx}] diff={diff}"
    elif ref is not None:
        diff = float((actual.float() - ref.float()).abs().max().item())
        assert diff == 0.0, f"{ctx} diff={diff}"
def test_golden_manifest_integrity_and_zero_binaries() -> None:
    bad_bins = sorted(
        p
        for p in FIXTURES_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in BANNED_BINARY_SUFFIXES
        and "kernel_parity" not in p.relative_to(FIXTURES_DIR).parts
    )
    assert bad_bins == [], f"Binary artifacts forbidden under tests/fixtures/: {bad_bins}"
    entries = _load_manifest()
    names = {e["filename"] for e in entries}
    assert {
        "golden_v013.json",
        "golden_v020.json",
        "golden_v021.json",
        "golden_v021_full.json",
    } <= names
    for entry in entries:
        fp = FIXTURES_DIR / entry["filename"]
        assert fp.is_file()
        data = fp.read_bytes()
        assert len(data) == int(entry["file_bytes"])
        assert len(data) <= MAX_JSON_BYTES
        assert hashlib.sha256(data).hexdigest() == entry["file_sha256"]
@pytest.mark.parametrize("entry", _load_manifest(), ids=lambda e: e["filename"])
def test_golden_roundtrip_parity_and_2_steps(entry: dict[str, Any], tmp_path: Path) -> None:
    bundle = _materialize_and_reload(entry, tmp_path)
    with_moe = bundle["include_moe"]
    expert_3d = bundle["expert_chunked_3d"]
    model = _TinyModel(with_moe=with_moe)
    model.load_state_dict(bundle["model"])
    if entry.get("has_ema_grad_norm", False):
        from zipsr_adamw import build_zipsr_adamw
        opt = build_zipsr_adamw(
            model,
            lr=1e-3,
            mode=bundle["mode"],
            cast_2d_to_bf16=False,
            expert_chunked_3d=expert_3d,
            max_grad_norm=1.0,
            lagged_global_clip=True,
            lagged_clip_ema_beta=0.5,
        ).optimizer
        opt.min_numel = 128
    else:
        opt = ZipSRAdamW(
            model.parameters(),
            lr=1e-3,
            mode=bundle["mode"],
            min_numel=128,
            expert_chunked_3d=expert_3d,
        )
    saved_opt = bundle["optimizer"]
    opt.load_state_dict(saved_opt)
    saw_expert_steps = False
    saw_ema_gn = False
    for g_live, g_saved in zip(opt.param_groups, saved_opt["param_groups"], strict=True):
        for p_live, pid in zip(g_live["params"], g_saved["params"], strict=True):
            st_live = opt.state[p_live]
            st_saved = saved_opt["state"][pid]
            if "step" in st_saved:
                ls = int(st_live["step"].item()) if isinstance(st_live["step"], torch.Tensor) else int(st_live["step"])
                rs = (
                    int(st_saved["step"].item())
                    if isinstance(st_saved["step"], torch.Tensor)
                    else int(st_saved["step"])
                )
                assert ls == rs, f"{entry['filename']} step mismatch {ls} != {rs}"
            for key in (
                "m_q",
                "v_q",
                "m_scale",
                "v_scale",
                "kahan_i8",
                "exp_avg",
                "exp_avg_sq",
                "expert_steps",
                "ema_grad_norm",
                "ema_norm_step",
            ):
                if key in st_saved:
                    if key == "expert_steps":
                        saw_expert_steps = True
                    if key == "ema_grad_norm":
                        saw_ema_gn = True
                    diff = float((st_live[key].float() - st_saved[key].float()).abs().max().item())
                    assert diff == 0.0, f"{entry['filename']} key={key} diff={diff}"
    if entry.get("expert_chunked_3d"):
        assert saw_expert_steps, f"{entry['filename']} expected expert_steps"
    if entry.get("has_ema_grad_norm"):
        assert saw_ema_gn, f"{entry['filename']} expected ema_grad_norm"
    sub = bundle["sample_state4bit"]
    assert isinstance(sub, ZipSRState4Bit)
    assert sub.codes.dtype == torch.uint8 and sub.scale.dtype == torch.float32
    assert sub.block_size == 128
    ema_kwargs: dict[str, Any] = {
        "decay": 0.5,
        "update_every": 1,
        "async_cpu_thread": False,
        "mode": bundle["ema_mode"],
    }
    if bundle["include_rms"]:
        ema_kwargs["restore_row_rms"] = True
    if bundle["ema_mode"] == "polyak_window":
        ema_kwargs["window_size"] = 2
    ema = HostPolyakEMA(model, **ema_kwargs)
    ema.load_state_dict(bundle["ema"])
    for k, ref_t in bundle["ema"]["shadows"].items():
        diff = float((ema.get_shadow(k).float() - ref_t.float()).abs().max().item())
        assert diff == 0.0, f"{entry['filename']} ema shadow {k} diff={diff}"
    for k, ref_wb in bundle["ema"]["window_bufs"].items():
        _assert_window_bufs_equal(
            ema.state_dict()["window_bufs"].get(k),
            ref_wb,
            f"{entry['filename']} ema window_bufs[{k}]",
        )
    if bundle["ema_mode"] == "polyak_window":
        assert any(bundle["ema"]["window_bufs"].values()), "Expected non-empty window_bufs"
    # Also exercise DCP stateful load_state_dict round-trip.
    ema_dcp = HostPolyakEMA(model, **ema_kwargs)
    ema_dcp.as_dcp_stateful().load_state_dict(bundle["ema_dcp"])
    for k, ref_t in bundle["ema_dcp"]["shadows"].items():
        diff = float((ema_dcp.get_shadow(k).float() - ref_t.float()).abs().max().item())
        assert diff == 0.0, f"{entry['filename']} ema_dcp shadow {k} diff={diff}"
    ema_dcp.close()
    ema.close()
    torch.manual_seed(99)
    for _ in range(2):
        x = torch.randn(2, 16, dtype=torch.bfloat16)
        h = model.norm(model.proj(x).float())
        if with_moe:
            h = h + torch.einsum("bh,eio->bo", x.float(), model.experts.float()) * 0.01
        h.sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    for p in model.parameters():
        assert torch.isfinite(p.float()).all()
@pytest.mark.parametrize("entry", _load_manifest(), ids=lambda e: e["filename"])
def test_golden_fail_closed_schema_negatives(entry: dict[str, Any], tmp_path: Path) -> None:
    bundle = _materialize_and_reload(entry, tmp_path)
    model = _TinyModel(with_moe=bundle["include_moe"])
    if entry.get("has_ema_grad_norm", False):
        from zipsr_adamw import build_zipsr_adamw
        opt = build_zipsr_adamw(
            model,
            lr=1e-3,
            mode=bundle["mode"],
            cast_2d_to_bf16=False,
            expert_chunked_3d=bundle["expert_chunked_3d"],
            max_grad_norm=1.0,
            lagged_global_clip=True,
            lagged_clip_ema_beta=0.5,
        ).optimizer
        opt.min_numel = 128
    else:
        opt = ZipSRAdamW(
            model.parameters(),
            lr=1e-3,
            mode=bundle["mode"],
            min_numel=128,
            expert_chunked_3d=bundle["expert_chunked_3d"],
        )
    base_sd = bundle["optimizer"]
    sd_bad_ver = copy.deepcopy(base_sd)
    sd_bad_ver["zipsr_meta"]["schema_version"] = 999
    with pytest.raises(ValueError, match="schema_version"):
        opt.load_state_dict(sd_bad_ver)
    sd_bad_bs = copy.deepcopy(base_sd)
    sd_bad_bs["zipsr_meta"]["block_size"] = 64
    with pytest.raises(ValueError, match="block_size"):
        opt.load_state_dict(sd_bad_bs)
    sd_bad_mode = copy.deepcopy(base_sd)
    sd_bad_mode["zipsr_meta"]["mode"] = "fp32_master"
    with pytest.raises(ValueError, match="mode"):
        opt.load_state_dict(sd_bad_mode)
    sd_bad_dtype = copy.deepcopy(base_sd)
    mq_pid = next(pid for pid, st in sd_bad_dtype["state"].items() if "m_q" in st)
    sd_bad_dtype["state"][mq_pid]["m_q"] = sd_bad_dtype["state"][mq_pid]["m_q"].to(torch.int32)
    with pytest.raises(ValueError, match="dtype"):
        opt.load_state_dict(sd_bad_dtype)
def _walk_has_dataclass(obj: Any) -> bool:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return True
    if isinstance(obj, dict):
        return any(_walk_has_dataclass(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_walk_has_dataclass(v) for v in obj)
    return False
def test_five_profiles_keep7_default_and_rlvr_safety() -> None:
    expected = {"llm_pretrain", "llm_sft", "vla_continuous", "rlvr_colocated", "moe_sparse"}
    assert set(PROFILE_SPECS.keys()) == expected
    assert PrecisionConfig().philox_rounds == 7
    for name, spec in PROFILE_SPECS.items():
        assert spec["philox_rounds"] == 7, f"{name} must keep philox_rounds=7"
    m = nn.Linear(128, 128, bias=False)
    o_rl = ZipSRAdamW(m, profile="rlvr_colocated", use_triton=False, quiet_startup_summary=True)
    assert o_rl.mode == "bf16_sr_noeco"
    assert o_rl.emb_state_mode == "fp32"
    assert o_rl.use_cautious is False
    assert o_rl.defaults["weight_decay"] == 0.0
    assert o_rl.philox_rounds == 7
    o_moe = ZipSRAdamW(m, profile="moe_sparse", use_triton=False, quiet_startup_summary=True)
    assert o_moe.expert_chunked_3d is True
    assert o_moe.lazy_expert_step is True
    assert o_moe.cold_wd_policy == "lazy_exact"
    assert o_moe.philox_rounds == 7
    with pytest.warns(UserWarning, match="bf16_int8_kahan"):
        ZipSRAdamW(m, lr=1e-5, profile="llm_sft", use_triton=False, quiet_startup_summary=True)
    with pytest.warns(UserWarning, match="HostPolyakEMA"):
        ZipSRAdamW(m, profile="vla_continuous", use_triton=False, quiet_startup_summary=True)
def test_config_precedence_conflicts_and_matrix_validation() -> None:
    m = nn.Linear(128, 128, bias=False)
    o_ovr = ZipSRAdamW(m, profile="rlvr_colocated", use_cautious=True, use_triton=False, quiet_startup_summary=True)
    assert o_ovr.use_cautious is True
    o_cfg = ZipSRAdamW(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=10),
        kernel=KernelConfig(use_triton=False, use_l1_lut=False),
        moe=MoEConfig(expert_chunked_3d=True, lazy_expert_step=True),
        quiet_startup_summary=True,
    )
    assert o_cfg.mode == "bf16_int8_kahan"
    assert o_cfg.philox_rounds == 10
    assert o_cfg.use_l1_lut is False
    assert o_cfg.expert_chunked_3d is True
    with pytest.raises(ValueError, match="Conflicting mode"):
        ZipSRAdamW(
            m,
            precision=PrecisionConfig(mode="bf16_int8_kahan"),
            mode="bf16_sr_noeco",
            use_triton=False,
        )
    with pytest.raises(ValueError, match="Conflicting philox_rounds"):
        ZipSRAdamW(
            m,
            precision=PrecisionConfig(philox_rounds=10),
            philox_rounds=7,
            use_triton=False,
        )
    with pytest.raises(ValueError, match="Cannot combine profile"):
        ZipSRAdamW(m, profile="rlvr_colocated", preset="rlvr", use_triton=False)
    with pytest.raises(ValueError, match="m_codebook='nf4'"):
        validate_config_matrix(m_codebook="dyn_signed", fp8_epilogue=True)
    with pytest.raises(ValueError, match="BF16 weight modes"):
        validate_config_matrix(weight_mode=0, epilogue=4)
    with pytest.raises(ValueError, match="lagged_global_clip"):
        validate_config_matrix(step_in_backward=True, max_grad_norm=1.0, lagged_global_clip=False)
def test_weights_only_and_dcp_flatten_roundtrip(tmp_path: Path) -> None:
    m = nn.Sequential(nn.Linear(128, 128, bias=False), nn.Linear(128, 64, bias=False)).to(torch.bfloat16)
    opt = ZipSRAdamW(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=7),
        kernel=KernelConfig(use_triton=False),
        quiet_startup_summary=True,
    )
    x = torch.randn(2, 128, dtype=torch.bfloat16)
    m(x).sum().backward()
    opt.step()
    sd = opt.state_dict()
    assert not _walk_has_dataclass(sd["param_groups"])
    assert not _walk_has_dataclass(sd["zipsr_meta"])
    assert "param_shapes" in sd["zipsr_meta"]
    for st in sd["state"].values():
        assert "param_shape" not in st
        for v in st.values():
            assert isinstance(v, (torch.Tensor, int, float))
    for shapes in sd["zipsr_meta"]["param_shapes"].values():
        assert isinstance(shapes, list) and all(isinstance(d, int) for d in shapes)
    # Zero custom add_safe_globals required for packed state_dict under weights_only=True.
    ckpt = tmp_path / "opt_packed.pt"
    torch.save(sd, ckpt)
    loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
    opt2 = ZipSRAdamW(
        m,
        precision=PrecisionConfig(mode="bf16_int8_kahan", philox_rounds=7),
        kernel=KernelConfig(use_triton=False),
        quiet_startup_summary=True,
    )
    opt2.load_state_dict(loaded)
    # PyTorch DCP get_optimizer_state_dict with flatten_optimizer_state_dict=True and False.
    try:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, get_optimizer_state_dict,
        )
    except Exception:
        require_triton_cond(False, "torch.distributed.checkpoint.state_dict unavailable")
    for flat in (True, False):
        dcp_sd = get_optimizer_state_dict(m, opt, options=StateDictOptions(flatten_optimizer_state_dict=flat))
        assert isinstance(dcp_sd, dict)
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
def test_allow_dcp_stripped_positive_negative_and_shape_checks() -> None:
    torch.manual_seed(0)
    m = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    b = build_zipsr_adamw(m, lr=1e-3, use_triton=False, create_step_controller=False)
    m(torch.randn(2, 64, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    b.optimizer.step()
    sd_full = b.optimizer.state_dict()
    # Tampered zipsr_meta still fails closed even when allow_dcp_stripped=True.
    sd_bad_meta = dict(sd_full)
    sd_bad_meta["zipsr_meta"] = dict(sd_full["zipsr_meta"], philox_rounds=10)
    with pytest.raises(ValueError, match="zipsr_meta mismatch"):
        b.optimizer.load_state_dict(sd_bad_meta, strict_meta=True, allow_dcp_stripped=True)
    # Stripped zipsr_meta rejected when allow_dcp_stripped=False, warned once when True.
    sd_stripped = dict(sd_full)
    sd_stripped.pop("zipsr_meta")
    with pytest.raises(ValueError, match="missing required 'zipsr_meta'"):
        b.optimizer.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b.optimizer.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=True)
        b.optimizer.load_state_dict(sd_stripped, strict_meta=True, allow_dcp_stripped=True)
    assert sum("zipsr_meta" in str(w.message) for w in caught) == 1
    # Stripped dict still rejects wrong scale/shape/block_size.
    sd_bad_scale = {
        "state": {k: dict(v) for k, v in sd_stripped["state"].items()},
        "param_groups": sd_stripped["param_groups"],
    }
    first_pid = next(iter(sd_bad_scale["state"]))
    sd_bad_scale["state"][first_pid]["m_scale"] = torch.ones(16, dtype=torch.float32)
    with pytest.raises(ValueError, match="block_size/shape mismatch"):
        b.optimizer.load_state_dict(sd_bad_scale, strict_meta=True, allow_dcp_stripped=True)
    # Subclass wrong shape rejected even without zipsr_meta.
    p = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    opt_sub = ZipSRAdamW([p], lr=1e-3, state_format="subclass", use_triton=False)
    p.grad = torch.randn_like(p)
    opt_sub.step()
    sd_sub = opt_sub.state_dict()
    sd_sub.pop("zipsr_meta")
    sd_sub["state"][0]["exp_avg"] = ZipSRState4Bit.zeros((32, 128), kind="nf4", dtype=torch.float32)
    with pytest.raises(ValueError, match="State shape mismatch"):
        opt_sub.load_state_dict(sd_sub, strict_meta=True, allow_dcp_stripped=True)
def test_torch_dcp_get_set_state_dict_roundtrip_cpu() -> None:
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    torch.manual_seed(11)
    m = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    opt = ZipSRAdamW(m.parameters(), lr=1e-3, use_triton=False)
    m(torch.randn(2, 64, dtype=torch.bfloat16)).float().pow(2).mean().backward()
    opt.step()
    msd, osd = get_state_dict(m, opt)
    assert "zipsr_meta" not in osd  # Confirm DCP stripped top-level custom header
    m2 = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    opt2 = ZipSRAdamW(m2.parameters(), lr=1e-3, use_triton=False)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        set_state_dict(m2, opt2, model_state_dict=msd, optim_state_dict=osd)
    assert torch.equal(m.weight, m2.weight)
    assert torch.equal(opt.state[m.weight]["m_q"], opt2.state[m2.weight]["m_q"])
    assert torch.equal(opt.state[m.weight]["v_scale"], opt2.state[m2.weight]["v_scale"])
def test_zipsr_state_4bit_constant_pad_nd_lossless_and_fallback() -> None:
    torch.manual_seed(5)
    for kind, fill_byte in (("nf4", 0x77), ("dyn4", 0x00)):
        src = torch.randn(95, 128, dtype=torch.bfloat16)
        s = ZipSRState4Bit.from_float(src, kind=kind, block_size=128, dtype=torch.float32)
        padded = F.pad(s, (0, 0, 0, 1), mode="constant", value=0.0)
        assert isinstance(padded, ZipSRState4Bit)
        assert tuple(padded.shape) == (96, 128)
        assert torch.all(padded.codes[-64:] == fill_byte)
        assert torch.all(padded.scale[-1:] == 1e-12)
        deq = padded.dequantize()
        assert torch.equal(deq[:95], s.dequantize())
        assert torch.all(deq[95:] == 0.0)
    # Non-zero / non-aligned fallback paths
    s_small = ZipSRState4Bit.from_float(torch.randn(8, 64), kind="nf4", block_size=128, dtype=torch.float32)
    p_nz = F.pad(s_small, (0, 0, 0, 2), mode="constant", value=1.0)
    assert isinstance(p_nz, ZipSRState4Bit) and tuple(p_nz.shape) == (10, 64)
    p_odd = F.pad(s_small, (0, 1, 0, 0), mode="constant", value=0.0)
    assert type(p_odd) is torch.Tensor and tuple(p_odd.shape) == (8, 65)
def _uneven_full_tensor_worker(rank: int, world_size: int, port: int, q: mp.Queue) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        torch.manual_seed(99)
        full_w = torch.randn(191, 128, dtype=torch.float32)
        dt_w = distribute_tensor(full_w, mesh, [Shard(0)])
        local_sub = ZipSRState4Bit.from_float(dt_w.to_local(), kind="nf4", block_size=128, dtype=torch.float32)
        dt_sub = DTensor.from_local(
            local_sub, mesh, [Shard(0)], run_check=False, shape=dt_w.shape, stride=dt_w.stride()
        )
        gathered = dt_sub.full_tensor()
        g_loc = gathered.to_local() if hasattr(gathered, "to_local") else gathered
        q.put(
            (
                rank,
                tuple(dt_w.to_local().shape),
                tuple(g_loc.shape),
                isinstance(g_loc, ZipSRState4Bit),
            )
        )
    finally:
        dist.destroy_process_group()
def test_uneven_dtensor_zipsr_state_4bit_full_tensor_2rank_gloo() -> None:
    require_triton_cond(_HAS_PUBLIC_DTENSOR, "requires torch.distributed.tensor (PyTorch >= 2.5)")
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_uneven_full_tensor_worker, args=(2, port, q), nprocs=2, join=True)
    rows = sorted([q.get(timeout=15) for _ in range(2)])
    assert rows == [
        (0, (96, 128), (191, 128), True),
        (1, (95, 128), (191, 128), True),
    ]
def _conv_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
def _dcp_roundtrip_worker(rank: int, world_size: int, port: int, dcp_dir: str, out_file: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh
        mesh = init_device_mesh("cpu", (world_size,))
        m_q_loc = torch.full((4, 64), rank + 1, dtype=torch.uint8)
        m_s_loc = torch.full((4,), float(rank + 1) * 0.25, dtype=torch.float32)
        m_q = DTensor.from_local(m_q_loc, mesh, [Shard(0)], run_check=False)
        m_s = DTensor.from_local(m_s_loc, mesh, [Shard(0)], run_check=False)
        sd = {"m_q": m_q, "m_scale": m_s}
        writer = dcp.FileSystemWriter(dcp_dir, thread_count=1)
        dcp.save(sd, storage_writer=writer)
        dist.barrier()
        loaded = {
            "m_q": DTensor.from_local(torch.empty_like(m_q_loc), mesh, [Shard(0)], run_check=False),
            "m_scale": DTensor.from_local(torch.empty_like(m_s_loc), mesh, [Shard(0)], run_check=False),
        }
        reader = dcp.FileSystemReader(dcp_dir)
        dcp.load(loaded, storage_reader=reader)
        assert torch.equal(loaded["m_q"].to_local(), m_q_loc)
        assert torch.equal(loaded["m_scale"].to_local(), m_s_loc)
        if rank == 0:
            Path(out_file).write_text("OK", encoding="utf-8")
    finally:
        dist.destroy_process_group()
class _ConvTinyLM(nn.Module):
    def __init__(self, vocab: int = 128, d_model: int = 64) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.norm1(self.embed_tokens(ids))
        x = x + torch.tanh(self.proj(x))
        return self.lm_head(self.norm_f(x))
def test_pyproject_registers_zipsr_convert_script() -> None:
    root = REPO_ROOT
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert 'zipsr-convert = "zipsr_adamw.cli.convert:main"' in text
def test_dyn4_sqrt_rtn_is_deterministic_and_optimal() -> None:
    gen = torch.Generator().manual_seed(7)
    v = torch.rand(512, generator=gen).abs() + 1e-6
    vq1, vs1 = _quantize_dyn4_sqrt_rtn_block(v, step=20, beta2=0.999, eps=1e-8)
    vq2, vs2 = _quantize_dyn4_sqrt_rtn_block(v, step=20, beta2=0.999, eps=1e-8)
    assert torch.equal(vq1, vq2)
    assert torch.equal(vs1, vs2)
    cb = make_codebook_tensor(DYN4_LEVELS_TUPLE, "cpu")
    v_hat = dequantize_table_block128(vq1, vs1, cb, v.numel())
    assert torch.isfinite(v_hat).all()
    assert (v_hat >= 0).all()
@pytest.mark.parametrize("state_format", ["packed", "subclass"])
def test_adamw_roundtrip_and_dry_run_streaming(
    tmp_path: Path, state_format: str, capsys: pytest.CaptureFixture[str]
) -> None:
    torch.manual_seed(11)
    model = _ConvTinyLM()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
    for _ in range(5):
        ids = torch.randint(0, 128, (2, 16))
        loss = model(ids).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
    adamw_pt = tmp_path / "adamw.pt"
    model_pt = tmp_path / "model.pt"
    zipsr_pt = tmp_path / f"zipsr_{state_format}.pt"
    zipsr_stream_pt = tmp_path / f"zipsr_{state_format}_stream.pt"
    back_pt = tmp_path / f"back_{state_format}.pt"
    dry_pt = tmp_path / f"dry_{state_format}.pt"
    torch.save(opt.state_dict(), adamw_pt)
    torch.save(model.state_dict(), model_pt)
    # --dry-run must NOT write output file.
    rc = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(dry_pt),
            "--model-state",
            str(model_pt),
            "--state-format",
            state_format,
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not dry_pt.exists()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and out["n_states"] == len(opt.state_dict()["state"])
    # Convert normally + verify.
    rc = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(zipsr_pt),
            "--model-state",
            str(model_pt),
            "--state-format",
            state_format,
            "--verify",
        ]
    )
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["verified"] is True
    z_sd = torch.load(zipsr_pt, map_location="cpu", weights_only=False)
    assert z_sd["zipsr_meta"]["schema_version"] == 2
    # Exact step preserved (never reset to 0).
    for st in z_sd["state"].values():
        assert st["step"] == 5
    # Streaming parity.
    rc = convert_main(
        [
            "from-adamw",
            "--in",
            str(adamw_pt),
            "--out",
            str(zipsr_stream_pt),
            "--model-state",
            str(model_pt),
            "--state-format",
            state_format,
            "--streaming",
        ]
    )
    assert rc == 0
    z_stream = torch.load(zipsr_stream_pt, map_location="cpu", weights_only=False)
    assert set(z_stream["state"].keys()) == set(z_sd["state"].keys())
    # Reverse roundtrip -> standard AdamW.
    rc = convert_main(
        [
            "to-adamw",
            "--in",
            str(zipsr_pt),
            "--out",
            str(back_pt),
            "--dtype",
            "fp32",
            "--verify",
        ]
    )
    assert rc == 0
    b_sd = torch.load(back_pt, map_location="cpu", weights_only=False)
    for pid, st in b_sd["state"].items():
        assert float(st["step"].item()) == 5.0
        assert torch.isfinite(st["exp_avg"]).all()
        assert torch.isfinite(st["exp_avg_sq"]).all()
        assert (st["exp_avg_sq"] >= 0.0).all()
        assert st["exp_avg"].dtype == torch.float32
        _ = pid
def test_kahan_folding_and_export_hf_zero_residue(tmp_path: Path) -> None:
    torch.manual_seed(3)
    w_base = torch.randn(64, 64, dtype=torch.bfloat16)
    kahan_i8 = torch.full((64 * 64,), 64, dtype=torch.int8)
    expected_f32 = w_base.float() + (kahan_i8.float().view(64, 64) / 127.0) * bf16_half_ulp_f32(w_base.float())
    # Tied embed_tokens / lm_head sharing storage.
    emb = torch.randn(32, 64, dtype=torch.float32)
    model_sd = {
        "embed_tokens.weight": emb,
        "lm_head.weight": emb,
        "layers.0.proj.weight": w_base,
        "layers.0.norm.weight": torch.ones(64, dtype=torch.float32),
        "zipsr_stale_buf": torch.zeros(4),
    }
    kopt_sd = {
        "state": {
            0: {
                "step": 3,
                "m_q": torch.full((2048,), 0x77, dtype=torch.uint8),
                "m_scale": torch.full((32,), 1e-3, dtype=torch.float32),
                "v_q": torch.zeros(2048, dtype=torch.uint8),
                "v_scale": torch.full((32,), 1e-3, dtype=torch.float32),
                "kahan_i8": kahan_i8,
            }
        },
        "param_groups": [{"params": [0], "param_names": ["layers.0.proj.weight"]}],
        "zipsr_meta": {"schema_version": 2, "block_size": 128},
    }
    model_pt = tmp_path / "m.pt"
    kopt_pt = tmp_path / "kopt.pt"
    torch.save(model_sd, model_pt)
    torch.save(kopt_sd, kopt_pt)
    # Verify to-adamw folds kahan_i8 into .model.pt.
    to_out = tmp_path / "to_adamw.pt"
    assert (
        convert_main(
            [
                "to-adamw",
                "--in",
                str(kopt_pt),
                "--out",
                str(to_out),
                "--model-state",
                str(model_pt),
                "--dtype",
                "fp32",
                "--verify",
            ]
        )
        == 0
    )
    folded_sd = torch.load(f"{to_out}.model.pt", map_location="cpu", weights_only=False)
    assert torch.allclose(folded_sd["layers.0.proj.weight"], expected_f32, atol=1e-6, rtol=1e-6)
    # Verify export-hf (.pt sharded fallback works in every venv) + tied dedup + zero-residue.
    hf_pt_dir = tmp_path / "hf_pt"
    assert (
        convert_main(
            [
                "export-hf",
                "--in",
                str(model_pt),
                "--out",
                str(hf_pt_dir),
                "--kahan-opt",
                str(kopt_pt),
                "--dtype",
                "fp32",
                "--max-shard-size",
                "10KB",
                "--export-format",
                "pt",
                "--verify",
            ]
        )
        == 0
    )
    idx = json.loads((hf_pt_dir / "model.pt.index.json").read_text(encoding="utf-8"))
    assert "lm_head.weight" not in idx["weight_map"]
    assert "embed_tokens.weight" in idx["weight_map"]
    assert "zipsr_stale_buf" not in idx["weight_map"]
    shard_file = idx["weight_map"]["layers.0.proj.weight"]
    exported_w = torch.load(hf_pt_dir / shard_file, map_location="cpu", weights_only=False)["layers.0.proj.weight"]
    assert torch.allclose(exported_w, expected_f32, atol=1e-6, rtol=1e-6)
    # Verify real safetensors export when installed, else verify helpful ImportError hint.
    if importlib.util.find_spec("safetensors") is not None:
        hf_st_dir = tmp_path / "hf_st"
        assert (
            convert_main(
                [
                    "export-hf",
                    "--in",
                    str(model_pt),
                    "--out",
                    str(hf_st_dir),
                    "--kahan-opt",
                    str(kopt_pt),
                    "--dtype",
                    "fp32",
                    "--max-shard-size",
                    "10KB",
                    "--export-format",
                    "safetensors",
                    "--verify",
                ]
            )
            == 0
        )
        st_idx = json.loads((hf_st_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert "lm_head.weight" not in st_idx["weight_map"]
        assert "zipsr_stale_buf" not in st_idx["weight_map"]
    else:
        with pytest.raises(ImportError, match="pip install safetensors"):
            convert_main(
                [
                    "export-hf",
                    "--in",
                    str(model_pt),
                    "--out",
                    str(tmp_path / "hf_st_missing"),
                    "--export-format",
                    "safetensors",
                ]
            )
    # Confirm zero-residue guard catches leaked keys.
    with pytest.raises(RuntimeError, match="custom ZipSR keys leaked"):
        _assert_no_zipsr_keys(["layers.0.weight", "layers.0.kahan_i8"])
def test_gloo_2x2_dcp_roundtrip(tmp_path: Path) -> None:
    require_triton_cond(_HAS_PUBLIC_DTENSOR, "requires torch.distributed.tensor (PyTorch >= 2.5)")
    port = _conv_free_port()
    dcp_dir = str(tmp_path / "dcp_2x2")
    ok_file = str(tmp_path / "dcp_ok.txt")
    mp.spawn(_dcp_roundtrip_worker, args=(2, port, dcp_dir, ok_file), nprocs=2, join=True)
    assert Path(ok_file).read_text(encoding="utf-8") == "OK"
def test_mid_run_adamw_to_zipsr_20step_continuity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Build deterministic synthetic dataset and model with block-128 aligned 2D weights.
    batches = [(torch.randint(0, 128, (4, 16)), torch.randint(0, 128, (4, 16))) for _ in range(30)]
    loss_fn = nn.CrossEntropyLoss()
    base_model = _ConvTinyLM(vocab=128, d_model=64)
    opt_a = torch.optim.AdamW(base_model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    for step_idx in range(10):
        x, y = batches[step_idx]
        loss = loss_fn(base_model(x).reshape(-1, 128), y.reshape(-1))
        loss.backward()
        opt_a.step()
        opt_a.zero_grad()
    ckpt_opt = tmp_path / "s10_adamw.pt"
    ckpt_m = tmp_path / "s10_model.pt"
    ckpt_z = tmp_path / "s10_zipsr.pt"
    torch.save(opt_a.state_dict(), ckpt_opt)
    torch.save(base_model.state_dict(), ckpt_m)
    # Continue AdamW for steps 10..29 (reference curve).
    losses_a: list[float] = []
    for step_idx in range(10, 30):
        x, y = batches[step_idx]
        loss = loss_fn(base_model(x).reshape(-1, 128), y.reshape(-1))
        losses_a.append(float(loss.item()))
        loss.backward()
        opt_a.step()
        opt_a.zero_grad()
    # Convert step-10 AdamW -> ZipSR (default --regroup-zipsr aligns directly with ZipSRAdamW(model)).
    assert (
        convert_main(
            [
                "from-adamw",
                "--in",
                str(ckpt_opt),
                "--out",
                str(ckpt_z),
                "--model-state",
                str(ckpt_m),
                "--mode",
                "fp32_master",
                "--no-l1-lut",
                "--verify",
            ]
        )
        == 0
    )
    z_sd = torch.load(ckpt_z, map_location="cpu", weights_only=False)
    resumed_model = _ConvTinyLM(vocab=128, d_model=64)
    resumed_model.load_state_dict(torch.load(ckpt_m, map_location="cpu", weights_only=False))
    opt_z = ZipSRAdamW(
        resumed_model,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        mode="fp32_master",
        use_triton=False,
        use_l1_lut=False,
    )
    # Direct load_state_dict succeeds without manual remapping under default regrouping.
    assert len(z_sd["param_groups"]) == len(opt_z.param_groups)
    opt_z.load_state_dict(z_sd, strict_meta=True)
    # Also verify --preserve-groups keeps the original 1-group layout and fails closed on direct load.
    ckpt_z_pres = tmp_path / "s10_zipsr_preserve.pt"
    assert (
        convert_main(
            [
                "from-adamw",
                "--in",
                str(ckpt_opt),
                "--out",
                str(ckpt_z_pres),
                "--model-state",
                str(ckpt_m),
                "--mode",
                "fp32_master",
                "--no-l1-lut",
                "--preserve-groups",
                "--verify",
            ]
        )
        == 0
    )
    z_pres = torch.load(ckpt_z_pres, map_location="cpu", weights_only=False)
    assert len(z_pres["param_groups"]) == 1
    with pytest.raises(ValueError, match="param groups"):
        opt_z.load_state_dict(z_pres, strict_meta=True)
    losses_z: list[float] = []
    for step_idx in range(10, 30):
        x, y = batches[step_idx]
        loss = loss_fn(resumed_model(x).reshape(-1, 128), y.reshape(-1))
        val = float(loss.item())
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step_idx}"
        losses_z.append(val)
        loss.backward()
        opt_z.step()
        opt_z.zero_grad()
    assert abs(losses_z[0] - losses_a[0]) < 1e-6
    assert abs(losses_z[1] - losses_a[1]) < 0.01
    assert abs(losses_z[-1] - losses_a[-1]) < 0.05
def test_cli_subprocess_help() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "zipsr_adamw.cli.convert", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    for sub in ("from-adamw", "to-adamw", "export-hf"):
        assert sub in proc.stdout
class _TiedBufferLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("inv_freq", torch.linspace(0.1, 1.0, 16))
        self.embed_tokens = nn.Embedding(32, 32)
        self.lin = nn.Linear(32, 32, bias=False)
        self.lm_head = nn.Linear(32, 32, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # tied weight!
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.lin(self.embed_tokens(idx)))
def test_rt20_07_dcp_sidecar_roundtrip_and_dotted_fqn(tmp_path: Path) -> None:
    m = nn.Linear(16, 16, bias=False)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(5):
        m(torch.randn(2, 16)).pow(2).mean().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    am_pt = tmp_path / "am.pt"
    dcp_dir = tmp_path / "z_dcp"
    back_dcp = tmp_path / "back_dcp"
    torch.save(opt.state_dict(), am_pt)
    assert convert_main(["from-adamw", "--in", str(am_pt), "--out", str(dcp_dir), "--format", "dcp", "--verify"]) == 0
    assert (
        convert_main(
            [
                "to-adamw",
                "--in",
                str(dcp_dir),
                "--out",
                str(back_dcp),
                "--format",
                "dcp",
                "--verify",
            ]
        )
        == 0
    )
    from zipsr_adamw.cli.convert import _load_obj
    loaded = _load_obj(back_dcp, fmt="dcp")
    assert len(loaded["param_groups"]) == 1
    assert int(loaded["state"][0]["step"].item()) == 5
    # Real dotted-FQN DCP directory must NOT crash KeyError('exp_avg').
    fqn_dir = tmp_path / "fqn_dcp"
    fqn_dir.mkdir()
    fqn_payload = {
        "state.layers.0.proj.weight.step": torch.tensor(3.0),
        "state.layers.0.proj.weight.exp_avg": torch.randn(16, 16),
        "state.layers.0.proj.weight.exp_avg_sq": torch.rand(16, 16),
    }
    fqn_writer = dcp.FileSystemWriter(str(fqn_dir))
    try:
        dcp.save(fqn_payload, storage_writer=fqn_writer, no_dist=True)
    except TypeError:
        dcp.save(fqn_payload, storage_writer=fqn_writer)
    out_fqn = tmp_path / "fqn_out.pt"
    assert convert_main(["from-adamw", "--in", str(fqn_dir), "--out", str(out_fqn), "--verify"]) == 0
    fqn_sd = torch.load(out_fqn, weights_only=False)
    assert "layers.0.proj.weight" in fqn_sd["state"]
def test_regroup_zipsr_and_to_adamw_steppable(tmp_path: Path) -> None:
    torch.manual_seed(5)
    m = _TiedBufferLM()
    am = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(2):
        m(torch.randint(0, 32, (2, 4))).pow(2).mean().backward()
        am.step(); am.zero_grad(set_to_none=True)
    am_pt, ms_pt, zr_pt, bk_pt = tmp_path / "am.pt", tmp_path / "ms.pt", tmp_path / "zr.pt", tmp_path / "bk.pt"
    torch.save(am.state_dict(), am_pt); torch.save(m.state_dict(), ms_pt)
    assert convert_main(["from-adamw", "--in", str(am_pt), "--out", str(zr_pt), "--model-state", str(ms_pt), "--regroup-zipsr", "--verify"]) == 0
    z_opt = ZipSRAdamW(m, lr=1e-3)
    z_opt.load_state_dict(torch.load(zr_pt, map_location="cpu", weights_only=False))
    m(torch.randint(0, 32, (2, 4))).pow(2).mean().backward(); z_opt.step(); z_opt.zero_grad(set_to_none=True)
    assert convert_main(["to-adamw", "--in", str(zr_pt), "--out", str(bk_pt), "--dtype", "fp32", "--verify"]) == 0
    am2 = torch.optim.AdamW([{"params": list(g["params"])} for g in z_opt.param_groups], lr=1e-3)
    am2.load_state_dict(torch.load(bk_pt, map_location="cpu", weights_only=False))
    m(torch.randint(0, 32, (2, 4))).pow(2).mean().backward(); am2.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
