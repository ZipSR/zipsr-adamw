# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Regression test ensuring `scripts/probe_fu_w1_nv_noftz_l4.py` keeps `@triton.jit` top-level."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

_PROBE_PATH = Path(__file__).resolve().parents[3] / "scripts" / "probe_fu_w1_nv_noftz_l4.py"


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
