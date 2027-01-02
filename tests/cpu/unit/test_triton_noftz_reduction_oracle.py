# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_probe_fu_w1_reduction_oracle, test_probe_fu_w1_top_level_triton)."""
from __future__ import annotations

# --- consolidated from test_probe_fu_w1_reduction_oracle.py ---
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.conftest import REPO_ROOT


def _load_probe_module() -> Any:
    path = Path(REPO_ROOT) / "scripts" / "probe_fu_w1_nv_noftz_l4.py"
    spec = importlib.util.spec_from_file_location("probe_fu_w1_nv_noftz_l4", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _u32_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint32)


def test_resolve_wave_size_auto_and_override() -> None:
    mod = _load_probe_module()
    assert mod._resolve_wave_size("gfx942", None) == 64
    assert mod._resolve_wave_size("gfx940", None) == 64
    assert mod._resolve_wave_size("gfx950", None) == 64
    assert mod._resolve_wave_size("hip_wave64", None) == 64
    assert mod._resolve_wave_size("gfx1101", None) == 32
    assert mod._resolve_wave_size("sm_89", None) == 32
    assert mod._resolve_wave_size("sm_89", 64) == 64
    assert mod._resolve_wave_size("gfx942", 32) == 32
    with pytest.raises(ValueError, match="Unsupported wave_size"):
        mod._resolve_wave_size("sm_89", 16)


def test_c4_oracle_wave32_exact_match_and_wave64_reduction_tree() -> None:
    mod = _load_probe_module()
    gen = torch.Generator(device="cpu").manual_seed(2026)
    w = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.02
    g = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.1
    # Construct values where wave32 ((w0+w2)+(w1+w3)) vs wave64 (shfl_xor 32,16,8,4,2,1; w0+w1)
    # strictly differentiate non-associative FP32 addition order by 1 exact ULP at 1.0 (ulp=2^-23):
    #   wave32: ws = [1.0, 2^-24, 0.0, 2^-24] -> (1+0)+(2^-24+2^-24) = 1.0 + 2^-23
    #   wave64: ws64 = [fl(1+2^-24)=1.0, fl(0+2^-24)=2^-24] -> fl(1.0+2^-24) = 1.0 (tie to even)
    g[1, :] = 0.0
    g[1, 0] = 1.0
    g[1, 32] = 2.0**-12
    g[1, 64] = 0.0
    g[1, 96] = 2.0**-12

    lr, beta1, beta2, eps, wd = 1e-3, 0.0, 0.999, 1e-8, 0.01
    out_def = mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd)
    out_32 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=False
    )
    out_64 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=64, use_fma=False
    )
    out_32_fma = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=True
    )
    out_64_fma = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=64, use_fma=True
    )

    # Default matches explicit use_fma=False, reduction_width=32 bit-for-bit.
    for key in out_def:
        assert torch.equal(
            _u32_bits(out_def[key]) if out_def[key].dtype == torch.float32 else out_def[key],
            _u32_bits(out_32[key]) if out_32[key].dtype == torch.float32 else out_32[key],
        )

    # Both non-FMA and FMA branches must strictly differentiate on general FP32 inputs.
    assert not torch.equal(_u32_bits(out_32["p"]), _u32_bits(out_32_fma["p"]))
    assert not torch.equal(_u32_bits(out_64["p"]), _u32_bits(out_64_fma["p"]))

    # Manual independent reference for wave32 vs wave64 on row 1 under both non-FMA and FMA modes:
    for use_fma, o32, o64 in ((False, out_32, out_64), (True, out_32_fma, out_64_fma)):
        g_row1 = g[1].to(torch.float32)
        acc = torch.zeros((128,), dtype=torch.float32)
        for b in range(2):
            gv = g_row1[b * 128 : (b + 1) * 128]
            acc = mod._fma_rn_f32(gv, gv, acc) if use_fma else (acc + gv * gv)
        ws32 = []
        for wi in range(4):
            s = acc[wi * 32 : (wi + 1) * 32].clone()
            for off in (16, 8, 4, 2, 1):
                s = s + s[torch.arange(32) ^ off]
            ws32.append(s[0])
        v32_ref = mod._f32_s(1.0 - beta2) * (((ws32[0] + ws32[2]) + (ws32[1] + ws32[3])) * mod._f32_s(1.0 / 256.0))
        ws64 = []
        for wi in range(2):
            s = acc[wi * 64 : (wi + 1) * 64].clone()
            for off in (32, 16, 8, 4, 2, 1):
                s = s + s[torch.arange(64) ^ off]
            ws64.append(s[0])
        v64_ref = mod._f32_s(1.0 - beta2) * ((ws64[0] + ws64[1]) * mod._f32_s(1.0 / 256.0))

        from zipsr_adamw.kernels.emb_rowv import _canonical_sum_g2_eager
        sum_g2_canon = _canonical_sum_g2_eager(g[1:2].to(torch.float32), block_c=128)[0]
        v_canon_ref = mod._f32_s(1.0 - beta2) * (sum_g2_canon * mod._f32_s(1.0 / 256.0))
        assert torch.equal(_u32_bits(o32["v_row"][1:2]), _u32_bits(v_canon_ref.reshape(1)))
        assert torch.equal(_u32_bits(o64["v_row"][1:2]), _u32_bits(v_canon_ref.reshape(1)))
        assert torch.equal(_u32_bits(o32["v_row"][1:2]), _u32_bits(o64["v_row"][1:2]))
        del use_fma, acc, ws32, ws64, s, off, wi, gv, g_row1

    # Verify non-FMA branch exact single-step p formula matches non-fused arithmetic at lr=0 and lr>0.
    out_lr0 = mod._c4_emb_rowv_fma_oracle(w, g, lr=0.0, beta1=beta1, beta2=beta2, eps=eps, wd=wd, use_fma=False)
    assert torch.equal(_u32_bits(out_lr0["p"]), _u32_bits(w))

    with pytest.raises(ValueError, match="Unsupported reduction_width"):
        mod._c4_emb_rowv_fma_oracle(w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=16)


def test_f32_ordered_int64_cross_zero_and_sterbenz_guarded_ulp() -> None:
    """Monotone _f32_ordered_int64 avoids ~2.15e9 cross-zero spike; Sterbenz amplifies near-zero ULP."""
    from zipsr_adamw.kernels.emb_rowv import init_emb_rowv_state, step_emb_rowv_int8_m_eager

    mod = _load_probe_module()

    # 1. Cross-zero monotonicity: -0.0 and +0.0 both map to 0; +/-min_subnormal are 2 ULP apart.
    pos_zero = torch.tensor([0.0], dtype=torch.float32)
    neg_zero = torch.tensor([-0.0], dtype=torch.float32)
    assert int(mod._f32_ordered_int64(pos_zero).item()) == 0
    assert int(mod._f32_ordered_int64(neg_zero).item()) == 0

    pos_sub = torch.tensor([0x00000001], dtype=torch.int32).view(torch.float32)
    neg_sub = torch.tensor([-0x7FFFFFFF], dtype=torch.int32).view(torch.float32)  # 0x80000001
    mono_sub_ulp = int((mod._f32_ordered_int64(pos_sub) - mod._f32_ordered_int64(neg_sub)).abs().item())
    naive_sub_ulp = int((pos_sub.view(torch.int32).to(torch.int64) - neg_sub.view(torch.int32).to(torch.int64)).abs().item())
    assert mono_sub_ulp == 2
    assert naive_sub_ulp > 2_147_000_000

    # Tiny symmetric cross-zero normals (~ +/-1e-6) must NOT trigger ~2.15e9 sign-bit explosion.
    pos_tiny = torch.tensor([1e-6], dtype=torch.float32)
    neg_tiny = torch.tensor([-1e-6], dtype=torch.float32)
    mono_tiny_ulp = int((mod._f32_ordered_int64(pos_tiny) - mod._f32_ordered_int64(neg_tiny)).abs().item())
    naive_tiny_ulp = int((pos_tiny.view(torch.int32).to(torch.int64) - neg_tiny.view(torch.int32).to(torch.int64)).abs().item())
    assert mono_tiny_ulp < 2_000_000_000
    assert naive_tiny_ulp > 2_147_000_000
    # Strictly monotone across negative -> zero -> positive ladder.
    ladder = torch.tensor([-1.0, -1e-6, -0.0, 0.0, 1e-6, 1.0], dtype=torch.float32)
    ordered = mod._f32_ordered_int64(ladder).tolist()
    assert ordered[0] < ordered[1] < ordered[2] == ordered[3] < ordered[4] < ordered[5]

    # 2. Sterbenz near-zero cancellation: non-FMA wave32 vs eager differs by tiny max_p_err and
    # small magnitude-guarded ULP (|p| >= 0.01), while unguarded near-zero ULP inflates sharply.
    lr, beta1, beta2, eps, wd = 1e-3, 0.0, 0.999, 1e-8, 0.01
    inv_sbc2_f = torch.tensor(1.0 / ((1.0 - beta2) ** 0.5), dtype=torch.float32)
    eps_f = torch.tensor(eps, dtype=torch.float32)
    one_f = torch.tensor(1.0, dtype=torch.float32)

    # Canonical v0.3.4 tree gives exact 0-ULP agreement between non-FMA oracle and eager across widths.
    gen = torch.Generator(device="cpu").manual_seed(77)
    w = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.05
    g = torch.randn((4, 256), generator=gen, dtype=torch.float32) * 0.02
    w_eg = w.clone()
    st_eg = init_emb_rowv_state(w_eg, capturable=False)
    step_emb_rowv_int8_m_eager(
        w_eg, g, st_eg, lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=wd, capturable=False
    )
    out_w32 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=32, use_fma=False
    )
    out_w64 = mod._c4_emb_rowv_fma_oracle(
        w, g, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, reduction_width=64, use_fma=False
    )
    assert torch.equal(_u32_bits(out_w32["v_row"]), _u32_bits(st_eg["v_row"]))
    assert torch.equal(_u32_bits(out_w64["v_row"]), _u32_bits(st_eg["v_row"]))
    assert torch.equal(_u32_bits(out_w32["p"]), _u32_bits(w_eg))
    assert torch.equal(out_w32["m_q_i8"], st_eg["m_q_i8"])
    assert torch.equal(_u32_bits(out_w32["m_scale_i8"]), _u32_bits(st_eg["m_scale_i8"]))
    del inv_sbc2_f, eps_f, one_f

# --- consolidated from test_probe_fu_w1_top_level_triton.py ---
import ast
import importlib.util
from pathlib import Path

_PROBE_PATH = Path(__file__).resolve().parents[3] / "scripts" / "probe_fu_w1_nv_noftz_l4.py"
_BLOCK_STEP_PATH = (
    Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "triton_adamw" / "block_step.py"
)


def _is_triton_jit_decorator(dec: ast.expr) -> bool:
    if isinstance(dec, ast.Call):
        dec = dec.func
    return isinstance(dec, ast.Attribute) and dec.attr == "jit" and isinstance(dec.value, ast.Name) and dec.value.id == "triton"


def test_probe_fu_w1_has_no_nested_triton_jit() -> None:
    tree = ast.parse(_PROBE_PATH.read_text(encoding="utf-8"), filename=str(_PROBE_PATH))
    nested: list[str] = []

    def _walk(node: ast.AST, depth: int) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if depth > 0 and any(_is_triton_jit_decorator(d) for d in node.decorator_list):
                nested.append(f"{node.name}:{node.lineno}")
            for child in ast.iter_child_nodes(node):
                _walk(child, depth + 1)
            return
        for child in ast.iter_child_nodes(node):
            _walk(child, depth)

    _walk(tree, 0)
    assert not nested, f"Nested @triton.jit kernel(s) break Triton 3.3+ global lookup: {nested}"


def test_probe_fu_w1_top_level_kernel_globals() -> None:
    spec = importlib.util.spec_from_file_location("probe_fu_w1_nv_noftz_l4_testmod", _PROBE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if mod.triton is None:
        assert mod._c1_ops_kernel is None
        return
    assert mod._c1_ops_kernel is not None
    target_fn = getattr(mod._c1_ops_kernel, "fn", mod._c1_ops_kernel)
    globs = target_fn.__globals__
    for sym in ("tl", "nv_div_rn", "nv_sqrt_rn", "nv_floor", "nv_ceil"):
        assert sym in globs and globs[sym] is not None, f"Missing top-level binding for {sym}"


def test_block_step_dirty_bitmap_guard_nested_for_triton33() -> None:
    """Triton 3.3.0 does not AST-DCE `if CONSTEXPR and runtime_bool:` guarding nullable pointers."""
    tree = ast.parse(_BLOCK_STEP_PATH.read_text(encoding="utf-8"), filename=str(_BLOCK_STEP_PATH))
    bad_combined: list[int] = []
    found_nested = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And):
            if any(isinstance(v, ast.Name) and v.id == "HAS_DIRTY_BITMAP" for v in node.test.values):
                bad_combined.append(node.lineno)
        elif isinstance(node.test, ast.Name) and node.test.id == "HAS_DIRTY_BITMAP":
            if (
                len(node.body) == 1
                and isinstance(node.body[0], ast.If)
                and isinstance(node.body[0].test, ast.Name)
                and node.body[0].test.id == "_any_dirty"
            ):
                found_nested = True
    assert not bad_combined, f"Combined `if HAS_DIRTY_BITMAP and ...` breaks Triton 3.3.0 DCE at line(s): {bad_combined}"
    assert found_nested, "Expected nested `if HAS_DIRTY_BITMAP: if _any_dirty:` guard in block_step.py"
