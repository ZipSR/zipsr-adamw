# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
# antimock-boundary: torch_xla
"""Pure-CPU Mock-XLA regression tests for Wave 4 PyTorch/XLA TPU fallback (non-muon scope)."""
from __future__ import annotations
from contextlib import contextmanager
from typing import Any
import pytest
import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode
from zipsr_adamw import ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw import optim as _optim_mod, quant as _quant
from zipsr_adamw.core import primitives as _prim, quant_codecs as _quant_codecs, schema as _schema, schema_meta as _schema_meta, step_cpu as _step_cpu, step_cpu_common as _step_cpu_common, step_moe_cpu as _step_moe_cpu
from zipsr_adamw.kernels import backend as _backend, dispatch as _dispatch, emb_rowv as _emb_rowv

_XLA_MODULES = (_prim, _quant_codecs, _schema, _schema_meta, _step_cpu, _step_cpu_common, _step_moe_cpu, _quant, _optim_mod, _backend, _dispatch, _emb_rowv)

class _MockXLAObserver(TorchFunctionMode):
    def __init__(self) -> None:
        self.item_calls: list[str] = []
        self.dtype_view_calls: list[str] = []
        self.foreach_calls: list[str] = []

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        name = getattr(func, "__name__", str(func))
        if name in ("item", "tolist", "__float__", "__int__", "__bool__"):
            self.item_calls.append(name)
        if name == "view" and any(isinstance(a, torch.dtype) for a in args):
            self.dtype_view_calls.append(name)
        if name.startswith("_foreach_"):
            self.foreach_calls.append(name)
        return func(*args, **(kwargs or {}))

@contextmanager
def _force_mock_xla(monkeypatch: pytest.MonkeyPatch, extra: tuple[Any, ...] = ()):
    for mod in (*_XLA_MODULES, *extra):
        if hasattr(mod, "is_xla_device"):
            monkeypatch.setattr(mod, "is_xla_device", lambda _d: True)
    yield

def test_device_predicates_without_torch_xla(monkeypatch: pytest.MonkeyPatch) -> None:
    xla_dev = torch.device("xla:0")
    assert _prim.is_xla_device(xla_dev) and _prim.is_xla_device("xla:0") and not _prim.is_xla_device("cpu")
    assert not _prim.is_triton_device(xla_dev) and not _prim.pin_memory_supported(xla_dev)
    assert isinstance(_backend.triton_launch_kwargs(xla_dev), dict)
    with _force_mock_xla(monkeypatch), _MockXLAObserver() as obs:
        _schema.validate_group_hparams({"lr": torch.tensor(1e-3), "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01})
    assert obs.item_calls == []

def test_bf16_mono_and_quant_math_bit_exact() -> None:
    all_u16 = torch.arange(65536, dtype=torch.int32)
    bf16_all = all_u16.to(torch.int16).view(torch.bfloat16)
    mono_ref = torch.where((all_u16 & 0x8000) == 0, all_u16 ^ 0x8000, all_u16 ^ 0xFFFF)
    assert torch.equal(_prim.bf16_to_mono_u16(bf16_all), mono_ref)
    bf16_f32 = bf16_all.to(torch.float32)
    assert torch.equal(_quant.bf16_half_ulp_f32(bf16_f32).view(torch.int32), _quant._bf16_half_ulp_f32_xla(bf16_f32).view(torch.int32))
    gen = torch.Generator().manual_seed(0)
    edge = torch.tensor([0x00000000, 0x80000000, 0x7F7F0000, 0xFF7F0000, 0x7F800000, 0xFF800000, 0x7FC00000], dtype=torch.int64).to(torch.int32).view(torch.float32)
    test_f32 = torch.cat([edge, -edge, torch.randn((10000,), generator=gen) * 10.0])
    fin = torch.isfinite(test_f32)
    for r_val in (0, 1, 32768, 65535):
        r16 = torch.full((test_f32.numel(),), r_val, dtype=torch.int32)
        out_r, out_x = _quant.fp32_to_bf16_sr_u16(test_f32, r16), _quant._fp32_to_bf16_sr_u16_xla(test_f32, r16)
        assert torch.equal(out_r[fin].view(torch.int16), out_x[fin].view(torch.int16))
        assert torch.equal(torch.isnan(out_r), torch.isnan(out_x)) and torch.equal(torch.isposinf(out_r), torch.isposinf(out_x)) and torch.equal(torch.isneginf(out_r), torch.isneginf(out_x))
    offs = torch.cat([torch.tensor([0, 1, 127, 128, 65535, 0x7FFFFFFF], dtype=torch.int32), torch.randint(0, 1_000_000, (4096,), generator=gen, dtype=torch.int32)])
    for seed in (0, 42, 0x0123456789ABCDEF, 0xFEDCBA9876543210):
        for step in (0, 1, 7, 1000):
            for rc, gc in zip(_quant.philox4x32(seed, offs.to(torch.int64), step_counter=step), _quant._philox4x32_i32(seed, offs, step_counter=step), strict=True):
                assert torch.equal(rc & 0xFFFFFFFF, gc.to(torch.int64) & 0xFFFFFFFF)

@pytest.mark.parametrize("mode", ("fp32_master", "bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"))
def test_zipsr_adamw_all_4_modes_zero_item_and_parity(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def _mk() -> nn.Module:
        torch.manual_seed(123)
        return nn.Sequential(nn.Linear(128, 128, bias=True), nn.LayerNorm(128)).to(torch.bfloat16)
    mr, mx = _mk(), _mk()
    opt_r = build_zipsr_adamw(mr, mode=mode, lr=1e-3, weight_decay=0.01, capturable=True, cast_2d_to_bf16=False).optimizer
    opt_x = build_zipsr_adamw(mx, mode=mode, lr=1e-3, weight_decay=0.01, capturable=False, cast_2d_to_bf16=False).optimizer
    gen = torch.Generator().manual_seed(777)
    gseq = [[(torch.randn(p.shape, generator=gen) * 0.05).to(p.dtype) for p in mr.parameters()] for _ in range(3)]
    for gs in gseq:
        for p, g in zip(mr.parameters(), gs, strict=True):
            p.grad = g.clone()
        opt_r.step()
    with _force_mock_xla(monkeypatch), _MockXLAObserver() as obs:
        for gs in gseq:
            for p, g in zip(mx.parameters(), gs, strict=True):
                p.grad = g.clone()
            opt_x.step()
    assert obs.item_calls == [] and obs.dtype_view_calls == [] and obs.foreach_calls == []
    for pr, px in zip(mr.parameters(), mx.parameters(), strict=True):
        assert torch.equal(pr.detach().view(torch.int16), px.detach().view(torch.int16))

def test_emb_rowv_moe3d_and_advance_step_xla_zero_item(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(42)
    emb = nn.Embedding(64, 128).to(torch.bfloat16)
    oe = ZipSRAdamW([{"params": [emb.weight], "emb_state_mode": "row_v_int8_m", "use_fp32_state": False, "weight_mode": "bf16_sr_noeco"}], lr=1e-3, capturable=False)
    wm = nn.Parameter(torch.randn(2, 16, 128, dtype=torch.bfloat16))
    om = ZipSRAdamW([{"params": [wm], "expert_chunked_3d": True, "lazy_expert_step": True, "weight_mode": "bf16_sr_noeco"}], lr=1e-3, capturable=False)
    st: dict[str, Any] = {"step": torch.zeros((), dtype=torch.float32)}
    with _force_mock_xla(monkeypatch), _MockXLAObserver() as obs:
        for _ in range(2):
            emb.weight.grad, wm.grad = torch.randn_like(emb.weight) * 0.05, torch.randn_like(wm) * 0.05
            oe.step(); om.step()
        adv = _backend.advance_step_and_validate_lr(st, lr=1e-3, beta1=0.9, beta2=0.999, dev=torch.device("cpu"), capturable=False)
    assert adv.ok and adv.use_cap and obs.item_calls == [] and obs.dtype_view_calls == [] and obs.foreach_calls == []
def test_muon_xla_e8m0_and_zero_item_step(monkeypatch: pytest.MonkeyPatch) -> None:
    from zipsr_adamw.integrations import MuonWithZipSRAux, muon as _muon_mod, muon_int8_helpers as _mi_helpers, muon_int8_triton as _mi
    from zipsr_adamw.kernels.epilogue_delta_ema import allocate_delta_buffers
    scales = torch.tensor([0.0, 1e-38, 1e-6, 0.3, 1.0, 3.7, 1e10, float("inf"), float("nan")], dtype=torch.float32)
    br, sr = _mi.encode_f32_to_e8m0(scales)
    bx, sx = _mi._encode_f32_to_e8m0_xla(scales)
    assert torch.equal(br, bx) and torch.equal(sr.nan_to_num(), sx.nan_to_num())
    with _force_mock_xla(monkeypatch, (_mi, _mi_helpers)), pytest.raises(RuntimeError, match="unsupported on XLA"):
        _mi._validate_muon_epilogue(4, 0, allocate_delta_buffers(16, "cpu"), torch.zeros(4, 4, dtype=torch.bfloat16), torch.zeros(4, 4, dtype=torch.bfloat16))
    for mm in ("int8_block128", "fp32"):
        torch.manual_seed(9)
        m = nn.Sequential(nn.Linear(64, 64, bias=False)).to(torch.bfloat16)
        opt = MuonWithZipSRAux(m, muon_lr=1e-2, weight_decay=0.01, muon_momentum_mode=mm, muon_weight_mode="bf16_sr", muon_scale_dtype="e8m0", use_triton=False)
        with _force_mock_xla(monkeypatch, (_muon_mod,)), _MockXLAObserver() as obs:
            for _ in range(2):
                m[0].weight.grad = torch.randn_like(m[0].weight) * 0.1
                opt.step()
        assert obs.item_calls == [] and obs.dtype_view_calls == [] and obs.foreach_calls == []
        assert torch.isfinite(m[0].weight).all()
