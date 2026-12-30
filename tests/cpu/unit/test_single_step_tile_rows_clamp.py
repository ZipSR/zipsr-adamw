# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU regression tests for `launch_zipsr_single_step` `TILE_ROWS=1` clamping."""
from __future__ import annotations

import ast
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from zipsr_adamw.kernels import triton_v3
from zipsr_adamw.kernels.backend_profile import BackendProfile, resolve_effective_tile_rows

_SHELLS_PATH = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "shells.py"
_TRITON_V3_PATH = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "triton_v3.py"


def _make_tensors(n: int = 256) -> tuple[torch.Tensor, ...]:
    p = torch.randn(n, dtype=torch.bfloat16)
    g = torch.randn(n, dtype=torch.float32)
    m_q = torch.zeros(n // 2, dtype=torch.uint8)
    m_s = torch.zeros(n // 128, dtype=torch.float32)
    v_q = torch.zeros(n // 2, dtype=torch.uint8)
    v_s = torch.zeros(n // 128, dtype=torch.float32)
    return p, g, m_q, m_s, v_q, v_s


class _TritonCdivHelper:
    @staticmethod
    def cdiv(a: int, b: int) -> int:
        return (a + b - 1) // b


class _KernelLaunchRecorder:
    def __init__(self, out: list[dict[str, Any]]) -> None:
        self._out = out

    def __getitem__(self, _grid: Any) -> Any:
        def _call(*_args: Any, **kwargs: Any) -> None:
            self._out.append(dict(kwargs))
        return _call


@contextmanager
def _with_profile_env(family: str) -> Iterator[tuple[list[int | None], list[dict[str, Any]], list[int]]]:
    prof = BackendProfile(
        family=family, num_warps=4, num_stages=2, blocks_per_program=8,
        blocks_per_program_mt=4, use_l1_lut=True, lut_cache_mod=".ca",
        mt_max_numel=-1, waves_per_eu=None, allow_maxnreg=False, tile_rows=4, launch_pdl=False,
    )
    req_trs: list[int | None] = []
    kern_kwargs: list[dict[str, Any]] = []
    eager_trs: list[int] = []
    dummy = torch.zeros(16, dtype=torch.int32)
    dummy_u64 = torch.zeros(16, dtype=torch.int64)

    def _spy_resolve(*args: Any, **kwargs: Any) -> tuple[int, int]:
        req_trs.append(kwargs.get("requested_tile_rows"))
        return resolve_effective_tile_rows(*args, **kwargs)

    saved = {
        "TRITON_ZIPSR_AVAILABLE": triton_v3.TRITON_ZIPSR_AVAILABLE,
        "_TRITON_OP_MODE": triton_v3._TRITON_OP_MODE,
        "triton": triton_v3.triton,
        "prepare_triton_launch_env": triton_v3.prepare_triton_launch_env,
        "resolve_effective_tile_rows": triton_v3.resolve_effective_tile_rows,
        "zipsr_adamw_4bit_single_v3_kernel": triton_v3.zipsr_adamw_4bit_single_v3_kernel,
        "iter_rocm_cta_chunks": triton_v3.iter_rocm_cta_chunks,
        "_step_single_impl": triton_v3._step_single_impl,
    }
    triton_v3.TRITON_ZIPSR_AVAILABLE = True
    triton_v3._TRITON_OP_MODE = "eager"
    triton_v3.triton = _TritonCdivHelper()
    triton_v3.prepare_triton_launch_env = lambda *_a, **_kw: (
        prof, 8, True, ".ca", dummy, dummy_u64, {"num_warps": 4, "num_stages": 2}, 0
    )
    triton_v3.resolve_effective_tile_rows = _spy_resolve
    triton_v3.zipsr_adamw_4bit_single_v3_kernel = _KernelLaunchRecorder(kern_kwargs)
    triton_v3.iter_rocm_cta_chunks = lambda _dev, n, _nw: [(0, n)]
    triton_v3._step_single_impl = lambda *args: eager_trs.append(int(args[-1]))
    try:
        yield req_trs, kern_kwargs, eager_trs
    finally:
        for k, v in saved.items():
            setattr(triton_v3, k, v)


@pytest.mark.parametrize("family", ["sm_75", "sm_90"])
@pytest.mark.parametrize(
    "case_kwargs",
    [
        {"global_elem_offset": 128},
        {"dirty_bitmap": torch.zeros(1, dtype=torch.uint32)},
        {"skip_zero_dirty_store": True},
        {"in_place_donated": False},
    ],
    ids=["global_elem_offset", "dirty_bitmap", "skip_zero_dirty_store", "not_in_place_donated"],
)
def test_single_step_clamps_tile_rows_to_1_for_non_tile2d_flags(
    family: str, case_kwargs: dict[str, Any],
) -> None:
    p, g, m_q, m_s, v_q, v_s = _make_tensors()
    base_kw: dict[str, Any] = {
        "lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "inv_bc1": 10.0, "bc1": 0.1,
        "inv_sqrt_bc2": 31.6, "eps": 1e-8, "weight_decay": 0.01,
        "eco_ef_gain": 0.0, "eco_ef_cap": 0.0, "base_seed": 7, "step_counter": 1,
    }
    with _with_profile_env(family) as (req_trs, kern_kwargs, eager_trs):
        triton_v3.launch_zipsr_single_step(p, g, m_q, m_s, v_q, v_s, None, **base_kw, **case_kwargs)
        assert req_trs == [1] and len(kern_kwargs) == 1 and kern_kwargs[0]["TILE_ROWS"] == 1
        assert not eager_trs

        # Baseline with no non-tile2d flags must preserve profile default tile_rows=4.
        triton_v3.launch_zipsr_single_step(p, g, m_q, m_s, v_q, v_s, None, **base_kw)
        assert req_trs == [1, None] and eager_trs == [4]


@pytest.mark.parametrize(
    "case_kwargs",
    [
        {"global_elem_offset": 128},
        {"dirty_bitmap": torch.zeros(1, dtype=torch.uint32)},
        {"skip_zero_dirty_store": True},
        {"in_place_donated": False},
    ],
    ids=["global_elem_offset", "dirty_bitmap", "skip_zero_dirty_store", "not_in_place_donated"],
)
def test_single_step_captured_rejects_non_tile2d_flags(case_kwargs: dict[str, Any]) -> None:
    p, g, m_q, m_s, v_q, v_s = _make_tensors()
    with _with_profile_env("sm_90"), pytest.raises(ValueError, match="Capturable single-step launch"):
        triton_v3.launch_zipsr_single_step(
            p, g, m_q, m_s, v_q, v_s, None,
            lr=torch.tensor(1e-3), step_t=torch.tensor(1.0),
            beta1=0.9, beta2=0.999, inv_bc1=10.0, bc1=0.1, inv_sqrt_bc2=31.6,
            eps=1e-8, weight_decay=0.01, eco_ef_gain=0.0, eco_ef_cap=0.0,
            base_seed=7, **case_kwargs,
        )


def test_shells_tile2d_branch_has_static_assert_and_mt_clamps_elem_offsets() -> None:
    tree = ast.parse(_SHELLS_PATH.read_text(encoding="utf-8"), filename=str(_SHELLS_PATH))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "zipsr_single_shell_kernel")
    tile_ifs = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "TILE_ROWS is not None and TILE_ROWS > 1"
    ]
    assert len(tile_ifs) == 1
    head_stmts = [ast.unparse(s) for s in tile_ifs[0].body[:4]]
    assert head_stmts == [
        "tl.static_assert(not HAS_GLOBAL_BLOCK_OFFSET, 'TILE_ROWS > 1 unsupported with HAS_GLOBAL_BLOCK_OFFSET')",
        "tl.static_assert(not HAS_DIRTY_BITMAP, 'TILE_ROWS > 1 unsupported with HAS_DIRTY_BITMAP')",
        "tl.static_assert(not SKIP_ZERO_DIRTY_STORE, 'TILE_ROWS > 1 unsupported with SKIP_ZERO_DIRTY_STORE')",
        "tl.static_assert(IN_PLACE_DONATED, 'TILE_ROWS > 1 requires IN_PLACE_DONATED')",
    ], f"Got: {head_stmts}"

    v3_src = _TRITON_V3_PATH.read_text(encoding="utf-8")
    assert "req_tr = 1 if has_elem_offsets else tile_rows" in v3_src
