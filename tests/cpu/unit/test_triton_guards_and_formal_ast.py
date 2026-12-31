# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Semantic tests for Triton launch guards, int64 step, LRU cache, and formal AST (`KERNELS-02..05,07,INFRA-09,F-P2-01A`)."""
from __future__ import annotations

import ast
import struct
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from zipsr_adamw.core import schema
from zipsr_adamw.kernels import backend, epilogue_delta_ema, triton_moe3d, triton_v3

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_delta_buffers() -> epilogue_delta_ema.DeltaBuffers:
    return epilogue_delta_ema.DeltaBuffers(
        idx_i32=torch.zeros(64, dtype=torch.int32),
        val_u16=torch.zeros(64, dtype=torch.uint16),
        cursor_i32=torch.zeros(1, dtype=torch.int32),
        overflow_i32=torch.zeros(1, dtype=torch.int32),
        max_entries=64,
    )


def _make_packed_state(n_el: int = 256) -> dict[str, object]:
    n_blk = n_el // 128
    return {
        "step": 0,
        "m_q": torch.zeros(n_el // 2, dtype=torch.uint8),
        "m_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
        "v_q": torch.zeros(n_el // 2, dtype=torch.uint8),
        "v_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
    }


def test_validate_dirty_bitmap_and_delta_epilogue_entry() -> None:
    p = torch.ones(256, dtype=torch.bfloat16)
    g = torch.ones(256, dtype=torch.bfloat16)
    st = _make_packed_state(256)
    db = _make_delta_buffers()

    assert backend.validate_dirty_bitmap(torch.zeros(1, dtype=torch.uint32), 256, p.device, 128) == 1
    with pytest.raises(TypeError):
        backend.validate_dirty_bitmap(torch.zeros(1, dtype=torch.int8), 256, p.device, 128)
    with pytest.raises(ValueError, match="contiguous"):
        backend.validate_dirty_bitmap(torch.zeros(4, dtype=torch.uint32)[::2], 256, p.device, 128)
    with pytest.raises(ValueError, match="numel"):
        backend.validate_dirty_bitmap(torch.zeros(0, dtype=torch.uint32), 256, p.device, 128)

    prev_avail = epilogue_delta_ema.TRITON_ZIPSR_AVAILABLE
    epilogue_delta_ema.TRITON_ZIPSR_AVAILABLE = True
    try:
        with pytest.raises(TypeError):
            epilogue_delta_ema.launch_zipsr_delta_epilogue_step(p, g, st, db, lr=1e-3, dirty_bitmap=torch.zeros(1, dtype=torch.int8))
        with pytest.raises(ValueError, match="contiguous"):
            epilogue_delta_ema.launch_zipsr_delta_epilogue_step(p, g, st, db, lr=1e-3, dirty_bitmap=torch.zeros(4, dtype=torch.uint32)[::2])
        with pytest.raises(ValueError, match="numel"):
            epilogue_delta_ema.launch_zipsr_delta_epilogue_step(p, g, st, db, lr=1e-3, dirty_bitmap=torch.zeros(0, dtype=torch.uint32))
    finally:
        epilogue_delta_ema.TRITON_ZIPSR_AVAILABLE = prev_avail


def test_single_step_launcher_rejects_noncontig_and_stride0() -> None:
    seen_calls: list[int] = []

    def _capture(*args: object, **_kwargs: object) -> None:
        seen_calls.append(len(args))

    prev = (triton_v3.TRITON_ZIPSR_AVAILABLE, triton_v3.validate_triton_kernel_dtypes, triton_v3._step_single_impl, triton_v3._TRITON_OP_MODE)
    triton_v3.TRITON_ZIPSR_AVAILABLE = True
    triton_v3.validate_triton_kernel_dtypes = lambda *_a, **_k: True  # type: ignore[assignment]
    triton_v3._step_single_impl = _capture  # type: ignore[assignment]
    triton_v3._TRITON_OP_MODE = "eager"
    try:
        p = torch.ones((16, 16), dtype=torch.bfloat16)
        g = torch.ones((16, 16), dtype=torch.bfloat16)
        st = _make_packed_state(256)
        triton_v3.launch_zipsr_single_step(
            p, g, st["m_q"], st["m_scale"], st["v_q"], st["v_scale"], None,  # type: ignore[arg-type]
            lr=1e-3, beta1=0.9, beta2=0.999, inv_bc1=1.0, bc1=1.0, inv_sqrt_bc2=1.0,
            eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=0,
            step_counter=1, is_first_step=True, weight_mode=1, use_cautious=True, m_stochastic=False,
        )
        assert len(seen_calls) == 1

        for bad_g, bad_mq in (
            (g.t(), st["m_q"]),
            (g[:1].expand(16, 16), st["m_q"]),
            (g, torch.zeros(256, dtype=torch.uint8)[::2]),
        ):
            with pytest.raises(ValueError, match="contiguous"):
                triton_v3.launch_zipsr_single_step(
                    p, bad_g, bad_mq, st["m_scale"], st["v_q"], st["v_scale"], None,  # type: ignore[arg-type]
                    lr=1e-3, beta1=0.9, beta2=0.999, inv_bc1=1.0, bc1=1.0, inv_sqrt_bc2=1.0,
                    eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=0,
                    step_counter=1, is_first_step=True, weight_mode=1, use_cautious=True, m_stochastic=False,
                )
    finally:
        triton_v3.TRITON_ZIPSR_AVAILABLE, triton_v3.validate_triton_kernel_dtypes, triton_v3._step_single_impl, triton_v3._TRITON_OP_MODE = prev


def test_lazy_wd_catchup_grid_swapped_axes_and_slot_cap() -> None:
    grid = triton_moe3d.plan_lazy_wd_catchup_grid(64, 32 * 1024 * 1024, 256)
    assert grid[0] > 65535 and grid[1] == 64
    with pytest.raises(ValueError, match="65535"):
        triton_moe3d.plan_lazy_wd_catchup_grid(65536, 256, 256)


def test_desc_cache_lru_bounded_to_32() -> None:
    db = _make_delta_buffers()
    bm0 = torch.zeros(1, dtype=torch.uint32)
    d0 = epilogue_delta_ema.pack_delta_descriptor(db, dirty_bitmap=bm0)
    assert epilogue_delta_ema.pack_delta_descriptor(db, dirty_bitmap=bm0) is d0
    extra = [torch.zeros(1, dtype=torch.uint32) for _ in range(64)]
    for bm in extra:
        epilogue_delta_ema.pack_delta_descriptor(db, dirty_bitmap=bm)
    assert len(db._desc_cache) <= 32


def test_capturable_step_int64_above_2p24_and_schema_migration() -> None:
    st: dict[str, object] = {"step": torch.tensor(float(1 << 24), dtype=torch.float32)}
    vals = []
    for _ in range(3):
        adv = backend.advance_step_and_validate_lr(st, lr=1e-3, beta1=0.9, beta2=0.999, dev=torch.device("cpu"), capturable=True)
        assert adv.step_dev is not None and adv.step_dev.dtype == torch.int64
        vals.append(int(adv.step_dev.item()))
    assert vals == [16777217, 16777218, 16777219]

    with pytest.raises(ValueError, match="int64"):
        backend.advance_step_and_validate_lr(
            {}, lr=1e-3, beta1=0.9, beta2=0.999, dev=torch.device("cpu"),
            capturable=True, step_t=torch.tensor(1.0, dtype=torch.float32), strict_step_t=True,
        )

    from zipsr_adamw import ZipSRAdamW
    p = torch.nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p], lr=1e-3, capturable=True, use_triton=False, warn_untagged_params=False)
    sd = opt.state_dict()
    pid = sd["param_groups"][0]["params"][0]
    sd["state"][pid] = {"step": torch.tensor(float(1 << 24), dtype=torch.float32)}
    schema.deserialize_load_state_dict(opt, sd)
    loaded_step = opt.state[p]["step"]
    assert loaded_step.dtype == torch.int64 and int(loaded_step.item()) == (1 << 24)


def test_triton_launch_kwargs_probes_enable_fp_fusion() -> None:
    fake_mod = types.ModuleType("triton.backends.nvidia.compiler")

    class _FakeCUDAOpts:
        enable_fp_fusion: bool = True

    class _OldCUDAOpts:
        pass

    prev_hip = torch.version.hip
    prev_mod = sys.modules.get("triton.backends.nvidia.compiler")
    torch.version.hip = None  # type: ignore[misc]
    sys.modules["triton.backends.nvidia.compiler"] = fake_mod
    try:
        fake_mod.CUDAOptions = _FakeCUDAOpts  # type: ignore[attr-defined]
        assert backend.triton_launch_kwargs("cuda", available=True)["enable_fp_fusion"] is False
        fake_mod.CUDAOptions = _OldCUDAOpts  # type: ignore[attr-defined]
        assert "enable_fp_fusion" not in backend.triton_launch_kwargs("cuda", available=True)
    finally:
        torch.version.hip = prev_hip  # type: ignore[misc]
        if prev_mod is None:
            sys.modules.pop("triton.backends.nvidia.compiler", None)
        else:
            sys.modules["triton.backends.nvidia.compiler"] = prev_mod


def test_verify_triton_formal_ast_and_spirv_planted_faults() -> None:
    shells_src = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "shells.py").read_text(encoding="utf-8")
    assert "tau_f == tau_f" not in shells_src and "lr_f == lr_f" not in shells_src
    assert "0x7F800000" in shells_src
    assert "base_seed_u64.to(tl.uint64)" not in shells_src
    assert "expert_numel.to(tl.int64)" not in shells_src

    moe_src = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "triton_moe3d.py").read_text(encoding="utf-8")
    tree = ast.parse(moe_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            assert not (isinstance(node.func.value, ast.Name) and node.func.value.id == "expert_numel")

    script = REPO_ROOT / "scripts" / "verify_triton_formal.py"
    for fault in ("int32_offset_overflow", "scalar_bare_to", "spv_decorate_id"):
        proc = subprocess.run([sys.executable, str(script), "--plant-fault", fault], capture_output=True, text=True, check=False)
        assert proc.returncode == 10, f"fault={fault} rc={proc.returncode} out={proc.stdout}"

    # Verify SPIR-V opcode 331 and fast-math bit 0x40000 directly via module import.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_vtf", script)
    assert spec is not None and spec.loader is not None
    vtf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vtf)
    spv_331 = struct.pack("<9I", vtf.SPIRV_MAGIC_LE, 0x00010500, 0, 16, 0, (4 << 16) | 331, 2, 40, 0)
    assert vtf._scan_spv_bytes(spv_331, "t331")
    spv_40000 = struct.pack("<9I", vtf.SPIRV_MAGIC_LE, 0x00010500, 0, 16, 0, (4 << 16) | 71, 2, 40, 0x40000)
    assert vtf._scan_spv_bytes(spv_40000, "t40000")
