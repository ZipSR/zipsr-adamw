#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Offline Z3 SMT, AST/IR/PTX numeric, FSDP2 counter, and FP32 routing verifier (Wave 1B)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_FAIL = 10
EXIT_INCONCLUSIVE = 20

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "zipsr_adamw"

SPIRV_MAGIC_LE = 0x07230203
SPIRV_MAGIC_BE = 0x03022307
_SPV_OP_EXECUTION_MODE = 16
_SPV_OP_DECORATE = 71
_SPV_OP_MEMBER_DECORATE = 72
_SPV_OP_DECORATE_STRING = 331
_SPV_OP_DECORATE_ID = 332
# Official Khronos spirv.core.grammar.json constants:
# DenormPreserve=4459, DenormFlushToZero=4460, SignedZeroInfNanPreserve=4461, RoundingModeRTE=4462.
_SPV_EXEC_MODE_DENORM_FLUSH_TO_ZERO = 4460
_SPV_DECOR_FP_FAST_MATH_MODE = 40
# Forbid NotInf(0x2) | NSZ(0x4) | AllowRecip(0x8) | Fast(0x10) | AllowReassocINTEL(0x20000).
# Base mask stays 0x2001e for v0.3.1 contract parity; _scan_spv_bytes enforces EXT mask (+ 0x40000).
_SPV_FORBIDDEN_FP_FAST_MATH_MASK = 0x2 | 0x4 | 0x8 | 0x10 | 0x20000  # 0x2001e
_SPV_FORBIDDEN_FP_FAST_MATH_EXT_MASK = _SPV_FORBIDDEN_FP_FAST_MATH_MASK | 0x40000  # 0x6001e

_PLANT_FAULTS: frozenset[str] = frozenset(
    {
        "int32_offset_overflow", "scalar_bare_to", "ptx_approx_ftz",
        "spv_denorm_ftz", "spv_decorate_id", "fsdp2_rank_counter",
        "router_quantized_bypass", "ttir_assert", "debug_true",
    }
)
_SCALAR_KERNEL_ARGS: frozenset[str] = frozenset(
    {
        "base_seed", "base_seed_u64", "expert_numel", "blocks_per_expert",
        "step_counter", "n_elements", "n_cols", "n_rows", "global_block_offset", "cta_offset",
    }
)


def _raw_sha16(t: Any) -> str:
    import ctypes

    raw = t.detach().cpu().contiguous()
    nbytes = raw.numel() * raw.element_size()
    if nbytes == 0:
        return hashlib.sha256(b"").hexdigest()[:16]
    buf = ctypes.string_at(raw.data_ptr(), nbytes)
    return hashlib.sha256(buf).hexdigest()[:16]


def _find_z3_bin() -> str | None:
    env_bin = os.environ.get("Z3_BIN", "").strip()
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("z3")
    if found:
        return found
    return None


def _run_smt2(smt2: str, z3_bin: str | None) -> tuple[str, str]:
    """Run SMT-LIB2 query via `z3` binary or `z3` Python module."""
    if z3_bin:
        proc = subprocess.run(
            [z3_bin, "-in", "-smt2"],
            input=smt2,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = proc.stdout.strip()
        if "(error" in out or "(error" in proc.stderr:
            raise RuntimeError(f"z3 error: {out} {proc.stderr.strip()}")
        lines = [ln.strip() for ln in out.splitlines() if ln.strip() in ("sat", "unsat", "unknown")]
        if not lines:
            raise RuntimeError(f"unexpected z3 output: {out}")
        return lines[-1], z3_bin
    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:
        return "inconclusive", "none"
    solver = z3.Solver()
    solver.set("timeout", 60000)
    solver.from_string(smt2)
    return str(solver.check()), f"z3-py:{z3.get_version_string()}"


def _z3_proofs(z3_bin: str | None) -> tuple[list[dict[str, Any]], bool]:
    # Each proof asserts the negation of the safety property; UNSAT means proved.
    proofs: list[tuple[str, str, str]] = [
        (
            "z3_e8m0_rceil",
            """(set-logic QF_BV)
(declare-const u (_ BitVec 32))
(assert (bvugt (bvlshr u #x00000017) #x00000000))
(assert (bvult (bvlshr u #x00000017) #x000000fe))
(define-fun exp_b () (_ BitVec 32) (bvand (bvlshr u #x00000017) #x000000ff))
(define-fun mant () (_ BitVec 32) (bvand u #x007fffff))
(define-fun e_ceil () (_ BitVec 32) (ite (= mant #x00000000) exp_b (bvadd exp_b #x00000001)))
(define-fun s_bits () (_ BitVec 32) (bvshl e_ceil #x00000017))
(define-fun e_prev () (_ BitVec 32) (bvsub e_ceil #x00000001))
(define-fun s_prev () (_ BitVec 32) (bvshl e_prev #x00000017))
; Violate either covering (s_bits >= u) or minimality (s_prev < u), or power-of-two shape.
(assert (or (bvult s_bits u) (bvuge s_prev u) (not (= (bvand s_bits #x007fffff) #x00000000))))
(check-sat)""",
            "unsat",
        ),
        (
            "z3_bitplane_2p1_lshr",
            """(set-logic QF_BV)
(declare-const x (_ BitVec 8))
(assert (bvule x #x07))
(define-fun p_lo () (_ BitVec 8) (bvand x #x03))
(define-fun p_hi () (_ BitVec 8) (bvlshr (bvand x #x04) #x02))
(define-fun enc () (_ BitVec 8) (bvor (bvshl p_hi #x02) p_lo))
(define-fun dec () (_ BitVec 8) (bvor (bvshl (bvand (bvlshr enc #x02) #x01) #x02) (bvand enc #x03)))
; Check bijection failure over all 3-bit values.
(assert (not (= dec x)))
(check-sat)""",
            "unsat",
        ),
        (
            "z3_bitplane_2p1_ashr_cex",
            """(set-logic QF_BV)
(declare-const b (_ BitVec 8))
(assert (= (bvand b #x80) #x80))
; Prove signed arithmetic right shift corrupts high-bit plane extraction (expects sat).
(assert (not (= (bvand (bvashr b #x07) #xfe) #x00)))
(check-sat)""",
            "sat",
        ),
        (
            "z3_philox7_counter_64bit",
            """(set-logic QF_BV)
(declare-const s1 (_ BitVec 64)) (declare-const o1 (_ BitVec 64))
(declare-const s2 (_ BitVec 64)) (declare-const o2 (_ BitVec 64))
(assert (bvult o1 #x0000010000000000))
(assert (bvult o2 #x0000010000000000))
(assert (= (bvand o1 #x000000000000007f) #x0000000000000000))
(assert (= (bvand o2 #x000000000000007f) #x0000000000000000))
(define-fun b1 () (_ BitVec 64) (bvlshr o1 #x0000000000000007))
(define-fun b2 () (_ BitVec 64) (bvlshr o2 #x0000000000000007))
(assert (or (not (= s1 s2)) (not (= b1 b2))))
(assert (= ((_ extract 31 0) b1) ((_ extract 31 0) b2)))
(assert (= ((_ extract 63 32) b1) ((_ extract 63 32) b2)))
(assert (= ((_ extract 31 0) s1) ((_ extract 31 0) s2)))
(assert (= ((_ extract 63 32) s1) ((_ extract 63 32) s2)))
(check-sat)""",
            "unsat",
        ),
        (
            "z3_zdr2_abelian_cancel",
            """(set-logic QF_BV)
(declare-const w (_ BitVec 16))
(declare-const d1 (_ BitVec 16))
(declare-const d2 (_ BitVec 16))
(assert (or
  (not (= (bvsub (bvadd w d1) d1) w))
  (not (= (bvxor (bvxor w d1) d1) w))
  (not (= (bvadd (bvadd w d1) d2) (bvadd w (bvadd d1 d2))))
  (not (= (bvxor (bvxor w d1) d2) (bvxor w (bvxor d1 d2))))
))
(check-sat)""",
            "unsat",
        ),
        (
            "z3_tile2d_tail_oob",
            """(set-logic QF_NIA)
(declare-const rows Int) (declare-const cols Int)
(declare-const r Int) (declare-const c Int)
(assert (> rows 0)) (assert (> cols 0))
(assert (>= r 0)) (assert (< r rows))
(assert (>= c 0)) (assert (< c cols))
(assert (or (< (+ (* r cols) c) 0) (>= (+ (* r cols) c) (* rows cols))))
(check-sat)""",
            "unsat",
        ),
        (
            "z3_int64_offset_overflow",
            """(set-logic QF_BV)
(declare-const blk (_ BitVec 64))
(declare-const off (_ BitVec 64))
(assert (bvult blk #x0000000200000000))
(assert (bvult off #x0000000000000080))
(define-fun idx64 () (_ BitVec 64) (bvadd (bvmul blk #x0000000000000080) off))
(define-fun idx64_next () (_ BitVec 64) (bvadd idx64 #x0000000000000001))
(assert (or (bvsle idx64_next idx64) (bvuge idx64 #x0000010000000000)))
(check-sat)""",
            "unsat",
        ),
        (
            "z3_int32_truncation_cex",
            """(set-logic QF_BV)
(declare-const blk32 (_ BitVec 32))
(assert (= blk32 #x01000000))
; 16777216 * 128 wraps to INT32_MIN (-2147483648) under signed 32-bit math (expects sat).
(assert (bvslt (bvmul blk32 #x00000080) #x00000000))
(check-sat)""",
            "sat",
        ),
        (
            "z3_carry_stack_tree_coverage",
            """(set-logic QF_BV)
; Prove for any b in [0, 255] that the 8-slot binary carry-stack absorbs block b exactly once
; and preserves slot-occupancy invariant popcount(slots_after) == popcount(b + 1).
(declare-const b (_ BitVec 8))
(declare-const s_before (_ BitVec 8))
(assert (= s_before b))
(define-fun carry_k ((x (_ BitVec 8)) (k (_ BitVec 8))) (_ BitVec 8)
  (ite (= (bvand x (bvsub (bvshl #x01 k) #x01)) (bvsub (bvshl #x01 k) #x01)) #x01 #x00))
(define-fun s_after () (_ BitVec 8) (bvadd s_before #x01))
; At bit k, bit flips 1->0 iff carried through k, and 0->1 iff absorbed at k; exactly one bit flips 0->1 for b < 255, or all 8 flush to t8 when b == 255.
(define-fun mask_inc () (_ BitVec 8) (bvand (bvxor s_before s_after) s_after))
(assert (or
  (and (= b #xff) (not (= s_after #x00)))
  (and (bvult b #xff) (= mask_inc #x00))
  (and (bvult b #xff) (not (= (bvand mask_inc (bvsub mask_inc #x01)) #x00)))
  (and (bvult b #xff) (not (= (bvand s_before mask_inc) #x00)))
))
(check-sat)""",
            "unsat",
        ),
    ]
    results: list[dict[str, Any]] = []
    saw_inconclusive = False
    for name, smt2, expected in proofs:
        got, tool = _run_smt2(smt2, z3_bin)
        if got == "inconclusive":
            saw_inconclusive = True
            results.append({"check": name, "verdict": "INCONCLUSIVE", "expected": expected, "got": got, "tool": tool})
        else:
            results.append({"check": name, "verdict": "PASS" if got == expected else "FAIL", "expected": expected, "got": got, "tool": tool})
    return results, saw_inconclusive


def _iter_triton_source_targets() -> list[Path]:
    kernel_py = sorted(
        p for p in (SRC_ROOT / "kernels").rglob("*.py") if "__pycache__" not in p.parts
    )
    extras = [
        SRC_ROOT / "integrations" / "muon_int8_triton.py",
        SRC_ROOT / "integrations" / "muon_syrk_triton.py",
        SRC_ROOT / "sync" / "bridges_buckets.py",
        SRC_ROOT / "sync" / "dirty_requant_triton.py",
        SRC_ROOT / "sync" / "signed_delta_coalesce.py",
    ]
    return kernel_py + [p for p in extras if p.is_file()]


def _is_program_id_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "program_id"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
    )


def _is_int64_widened(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    par = parents.get(id(node))
    if isinstance(par, ast.Attribute) and par.attr == "to":
        gp = parents.get(id(par))
        if isinstance(gp, ast.Call) and gp.args and isinstance(gp.args[0], ast.Attribute):
            return gp.args[0].attr == "int64"
    if isinstance(par, ast.BinOp) and isinstance(par.op, ast.Add):
        other = par.left if par.right is node else par.right
        if isinstance(other, ast.Call) and isinstance(other.func, ast.Attribute) and other.func.attr == "zeros":
            return any(kw.arg == "dtype" and isinstance(kw.value, ast.Attribute) and kw.value.attr == "int64" for kw in other.keywords)
    return False


def _audit_ast_tree_int64(tree: ast.AST, rel: str, text: str) -> list[str]:
    violations: list[str] = []
    parents: dict[int, ast.AST] = {}
    for p in ast.walk(tree):
        for ch in ast.iter_child_nodes(p):
            parents[id(ch)] = p
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        for node in ast.walk(fn):
            if _is_program_id_call(node) and not _is_int64_widened(node, parents):
                violations.append(f"{rel}:{node.lineno}: un-widened tl.program_id in {fn.name}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to" and node.args and isinstance(node.args[0], ast.Attribute):
                if node.args[0].attr in ("int64", "uint64") and isinstance(node.func.value, ast.Name) and node.func.value.id in _SCALAR_KERNEL_ARGS:
                    violations.append(f"{rel}:{node.lineno}: bare scalar {node.func.value.id}.to(tl.{node.args[0].attr}) in {fn.name}")
                if node.args[0].attr == "int32" and "elem_base" in ast.unparse(node.func.value) and "_elem_ok" not in text:
                    violations.append(f"{rel}:{node.lineno}: unguarded elem_base.to(tl.int32) in {fn.name}")
    return violations


def _audit_int64_offsets(plant_fault: str | None) -> dict[str, Any]:
    targets = _iter_triton_source_targets()
    violations: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(text, filename=rel)
        violations.extend(_audit_ast_tree_int64(tree, rel, text))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "delta_idx_ptr + _bd + _lp" in line:
                violations.append(f"{rel}:{lineno}: un-widened delta_idx_ptr + _bd + _lp")
    if plant_fault == "int32_offset_overflow":
        snippet = "def _f():\n    pid = tl.program_id(0)\n    return p + pid * 128\n"
        violations.extend(_audit_ast_tree_int64(ast.parse(snippet), "planted_fault", snippet))
    if plant_fault == "scalar_bare_to":
        snippet = "def _f(expert_numel):\n    return expert_numel.to(tl.int64)\n"
        violations.extend(_audit_ast_tree_int64(ast.parse(snippet), "planted_fault", snippet))
    return {"check": "audit_int64_offsets", "verdict": "PASS" if not violations else "FAIL", "violations": violations}


def _is_llvm_ieee_div_rn_rcp(lines: list[str], idx: int, rcp_rx: re.Pattern[str]) -> bool:
    """Allow the single `v_rcp_f32` inside LLVM's IEEE `tl.div_rn` `v_div_scale_f32..v_div_fixup_f32` macro."""
    lo_bound, hi_bound = max(0, idx - 12), min(len(lines), idx + 13)
    scale_idx = next((i for i in range(idx - 1, lo_bound - 1, -1) if "v_div_scale_f32" in lines[i]), None)
    fixup_idx = next((i for i in range(idx + 1, hi_bound) if "v_div_fixup_f32" in lines[i]), None)
    if scale_idx is None or fixup_idx is None or (fixup_idx - scale_idx) > 16:
        return False
    span = lines[scale_idx : fixup_idx + 1]
    rcp_hits = sum(1 for ln in span if rcp_rx.search(ln))
    return rcp_hits == 1


def _build_synthetic_spv(
    *,
    denorm_ftz: bool = False,
    exec_mode: int | None = None,
    fp_fast_math_mask: int = 0,
    member_fast_math_mask: int = 0,
) -> bytes:
    words: list[int] = [SPIRV_MAGIC_LE, 0x00010500, 0, 16, 0]
    if denorm_ftz:
        words.extend([(4 << 16) | _SPV_OP_EXECUTION_MODE, 1, _SPV_EXEC_MODE_DENORM_FLUSH_TO_ZERO, 32])
    if exec_mode is not None:
        words.extend([(4 << 16) | _SPV_OP_EXECUTION_MODE, 1, int(exec_mode), 32])
    if fp_fast_math_mask != 0 or fp_fast_math_mask == -1:
        mask = 0 if fp_fast_math_mask == -1 else int(fp_fast_math_mask)
        words.extend([(4 << 16) | _SPV_OP_DECORATE, 2, _SPV_DECOR_FP_FAST_MATH_MODE, mask])
    if member_fast_math_mask != 0:
        words.extend([(5 << 16) | _SPV_OP_MEMBER_DECORATE, 3, 0, _SPV_DECOR_FP_FAST_MATH_MODE, int(member_fast_math_mask)])
    return struct.pack(f"<{len(words)}I", *words)


def _scan_spv_bytes(data: bytes, label: str) -> list[str]:
    if len(data) < 20 or (len(data) % 4) != 0:
        return [f"{label}: invalid SPIR-V byte length {len(data)}"]
    magic_le = struct.unpack_from("<I", data, 0)[0]
    if magic_le == SPIRV_MAGIC_LE:
        endian = "<"
    elif magic_le == SPIRV_MAGIC_BE:
        endian = ">"
    else:
        return [f"{label}: invalid SPIR-V magic 0x{magic_le:08x}"]
    words = struct.unpack(f"{endian}{len(data) // 4}I", data)
    violations: list[str] = []
    pos = 5
    while pos < len(words):
        instr = words[pos]
        wc = instr >> 16
        op = instr & 0xFFFF
        if wc == 0 or pos + wc > len(words):
            violations.append(f"{label}:word[{pos}]: truncated or zero-length SPIR-V instruction (wc={wc})")
            break
        if op == _SPV_OP_EXECUTION_MODE and wc >= 3 and words[pos + 2] == _SPV_EXEC_MODE_DENORM_FLUSH_TO_ZERO:
            bw = words[pos + 3] if wc >= 4 else 0
            violations.append(f"{label}:word[{pos}]: OpExecutionMode DenormFlushToZero(4460) width={bw}")
        elif op in (_SPV_OP_DECORATE, _SPV_OP_DECORATE_STRING, _SPV_OP_DECORATE_ID) and wc >= 4 and words[pos + 2] == _SPV_DECOR_FP_FAST_MATH_MODE:
            if op != _SPV_OP_DECORATE or (words[pos + 3] & _SPV_FORBIDDEN_FP_FAST_MATH_EXT_MASK) != 0:
                op_name = {71: "OpDecorate", 331: "OpDecorateString", 332: "OpDecorateId"}[op]
                violations.append(f"{label}:word[{pos}]: {op_name} FPFastMathMode(40) mask=0x{words[pos + 3]:x}")
        elif op == _SPV_OP_MEMBER_DECORATE and wc >= 5 and words[pos + 3] == _SPV_DECOR_FP_FAST_MATH_MODE:
            if (words[pos + 4] & _SPV_FORBIDDEN_FP_FAST_MATH_EXT_MASK) != 0:
                violations.append(f"{label}:word[{pos}]: OpMemberDecorate FPFastMathMode(40) mask=0x{words[pos + 4]:x}")
        pos += wc
    return violations


def _audit_ptx_and_numerics(
    asm_dir: Path | None, require_asm: bool, plant_fault: str | None
) -> dict[str, Any]:
    targets = _iter_triton_source_targets()
    violations: list[str] = []
    banned_src = (
        ("tl.math.exp2", re.compile(r"\btl\.math\.exp2\b")),
        ("tl.rsqrt", re.compile(r"\btl\.rsqrt\b")),
        ("tl.exp(", re.compile(r"\btl\.exp\(")),
        ("tl.log(", re.compile(r"\btl\.log\(")),
        ("tl.fma(", re.compile(r"\btl\.fma\(")),
        ("ieee_rounding=False", re.compile(r"ieee_rounding\s*=\s*False")),
    )
    for path in targets:
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            code = line.split("#", 1)[0]
            for label, rx in banned_src:
                if rx.search(code):
                    violations.append(f"{rel}:{lineno}: forbidden {label}")
    asm_files: list[Path] = []
    if asm_dir is not None and asm_dir.is_dir():
        for ext in ("*.ptx", "*.amdgcn", "*.ll", "*.llir", "*.spvasm", "*.ttgir", "*.ttir", "*.spv"):
            asm_files.extend(sorted(asm_dir.rglob(ext)))
    if require_asm and not asm_files and plant_fault not in ("ptx_approx_ftz", "spv_denorm_ftz", "spv_decorate_id"):
        return {"check": "audit_ptx_and_numerics", "verdict": "INCONCLUSIVE", "violations": ["no asm files found for --require-asm"]}
    ptx_rx = re.compile(r"\.(approx|ftz)\b")
    amd_rx = re.compile(r"(denormal-fp-math[^\n]*preserve-sign|\bv_rcp_f32(?:_e32|_e64)?\b|\bv_rsq_f32(?:_e32|_e64)?\b)")
    amd_rcp_rx = re.compile(r"\bv_rcp_f32(?:_e32|_e64)?\b")
    spv_txt_rx = re.compile(r"\b(DenormFlushToZero|FPFastMathMode)\b")
    ttgir_fm_rx = re.compile(r"fastmath\s*<(?!(?:none|0)>)[^>]+>")
    for af in asm_files:
        if af.suffix == ".spv":
            violations.extend(_scan_spv_bytes(af.read_bytes(), af.name))
            continue
        lines = af.read_text(encoding="utf-8", errors="replace").splitlines()
        for idx, ln in enumerate(lines):
            lineno = idx + 1
            if af.suffix == ".ptx" and ptx_rx.search(ln):
                violations.append(f"{af.name}:{lineno}: {ln.strip()}")
            elif af.suffix == ".spvasm" and spv_txt_rx.search(ln):
                violations.append(f"{af.name}:{lineno}: {ln.strip()}")
            elif af.suffix == ".ttgir" and (spv_txt_rx.search(ln) or ttgir_fm_rx.search(ln)):
                violations.append(f"{af.name}:{lineno}: {ln.strip()}")
            elif af.suffix in (".amdgcn", ".ll", ".llir") and (amd_rx.search(ln) or spv_txt_rx.search(ln)):
                if amd_rcp_rx.search(ln) and "preserve-sign" not in ln and "v_rsq_f32" not in ln and not spv_txt_rx.search(ln) and _is_llvm_ieee_div_rn_rcp(lines, idx, amd_rcp_rx):
                    continue
                violations.append(f"{af.name}:{lineno}: {ln.strip()}")
    if plant_fault == "ptx_approx_ftz":
        for ln in ("div.approx.f32 %f1, %f2, %f3;", "add.ftz.f32 %f4, %f1, %f2;"):
            if ptx_rx.search(ln):
                violations.append(f"planted_ptx: {ln}")
    if plant_fault == "spv_denorm_ftz":
        violations.extend(_scan_spv_bytes(_build_synthetic_spv(denorm_ftz=True), "planted_spv"))
    if plant_fault == "spv_decorate_id":
        spv_id = struct.pack("<9I", SPIRV_MAGIC_LE, 0x00010500, 0, 16, 0, (4 << 16) | _SPV_OP_DECORATE_ID, 2, _SPV_DECOR_FP_FAST_MATH_MODE, 3)
        violations.extend(_scan_spv_bytes(spv_id, "planted_spv_id"))
    return {
        "check": "audit_ptx_and_numerics",
        "verdict": "PASS" if not violations else "FAIL",
        "asm_files_scanned": len(asm_files),
        "violations": violations,
    }


def _audit_fsdp2_global_offset(plant_fault: str | None) -> dict[str, Any]:
    import torch

    from zipsr_adamw.core.primitives import (
        derive_hsdp_sr_seed,
        validate_fsdp2_global_offset_layout,
    )
    from zipsr_adamw.core.step_cpu import step_quant_cpu_or_eager
    from zipsr_adamw.quant import WEIGHT_MODE_BF16_SR_NOECO, pack_uint4

    violations: list[str] = []
    n_tot = 512
    half = 256
    g_gen = torch.Generator().manual_seed(17)
    w_full = torch.randn(n_tot, generator=g_gen, dtype=torch.float32).to(torch.bfloat16)
    g_full = torch.randn(n_tot, generator=g_gen, dtype=torch.float32) * 1e-2

    def _mk_state(n: int) -> dict[str, Any]:
        nb = n // 128
        return {
            "step": 0,
            "m_q": pack_uint4(torch.full((nb, 128), 7, dtype=torch.uint8)),
            "v_q": pack_uint4(torch.zeros((nb, 128), dtype=torch.uint8)),
            "m_scale": torch.full((nb,), 1e-12, dtype=torch.float32),
            "v_scale": torch.full((nb,), 1e-12, dtype=torch.float32),
        }

    seed_full = derive_hsdp_sr_seed(42, 0, "layers.0.q_proj.weight", (0,), use_global_block_offset=True)
    seed_r0 = derive_hsdp_sr_seed(42, 0, "layers.0.q_proj.weight", (0,), use_global_block_offset=True)
    seed_r1 = derive_hsdp_sr_seed(42, 0, "layers.0.q_proj.weight", (1,), use_global_block_offset=True)
    if not (seed_full == seed_r0 == seed_r1):
        violations.append("derive_hsdp_sr_seed varied across shard_coord in global_block_offset mode")
    if plant_fault == "fsdp2_rank_counter":
        r1_off = 128  # Fault: substitute rank=1 block offset instead of global_elem_offset=256.
        r1_seed = derive_hsdp_sr_seed(42, 0, "layers.0.q_proj.weight", (1,), use_global_block_offset=False)
    else:
        r1_off = half
        r1_seed = seed_r1
    pf, p0, p1 = w_full.clone(), w_full[:half].clone(), w_full[half:].clone()
    sf, s0, s1 = _mk_state(n_tot), _mk_state(half), _mk_state(half)
    kw = dict(lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, capturable=False, use_cautious=True, eff_mode=WEIGHT_MODE_BF16_SR_NOECO, state_format="packed", block_size=128, philox_rounds=7, m_nf4_sr=False, eco_ef_gain=0.0, eco_ef_cap=0.15)  # fmt: skip
    step_quant_cpu_or_eager(pf, g_full, sf, base_seed=seed_full, global_elem_offset=0, **kw)
    step_quant_cpu_or_eager(p0, g_full[:half], s0, base_seed=seed_r0, global_elem_offset=0, **kw)
    step_quant_cpu_or_eager(p1, g_full[half:], s1, base_seed=r1_seed, global_elem_offset=r1_off, **kw)
    if _raw_sha16(pf) != _raw_sha16(torch.cat([p0, p1], dim=0)):
        violations.append("FSDP2 rank0+rank1 weight concat diverged from single-GPU 0-bit parity")
    for k in ("m_q", "v_q", "m_scale", "v_scale"):
        if _raw_sha16(sf[k]) != _raw_sha16(torch.cat([s0[k], s1[k]], dim=0)):
            violations.append(f"FSDP2 rank0+rank1 {k} concat diverged from single-GPU 0-bit parity")
    for label, tensor, off in (
        ("misaligned_offset", torch.zeros(256), 64),
        ("misaligned_numel", torch.zeros(192), 0),
        ("non_contiguous", torch.zeros(2, 256).t(), 0),
    ):
        try:
            validate_fsdp2_global_offset_layout(tensor, off, block_size=128)
            violations.append(f"validate_fsdp2_global_offset_layout failed to reject {label}")
        except ValueError:
            pass
    return {"check": "audit_fsdp2_global_offset", "verdict": "PASS" if not violations else "FAIL", "violations": violations}


def _audit_fp32_routing(plant_fault: str | None) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    from zipsr_adamw.core.grouping_policy import is_moe_router_param_name, is_ssm_fp32_param_name
    from zipsr_adamw.grouping import split_zipsr_param_groups

    class _RoutingProbe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(128)
            self.mamba = nn.Module()
            self.mamba.A_log = nn.Parameter(torch.zeros(16))
            self.mamba.dt_bias = nn.Parameter(torch.zeros(16))
            self.mamba.D = nn.Parameter(torch.zeros(16))
            self.gdn = nn.Module()
            self.gdn.beta = nn.Parameter(torch.zeros(16))
            self.gdn.beta_bias = nn.Parameter(torch.zeros(16))
            self.moe = nn.Module()
            self.moe.router = nn.Linear(128, 8, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(128, 8, bias=False)

    violations: list[str] = []
    for name in ("mamba.A_log", "mamba.dt_bias", "mamba.D", "gdn.beta", "linear_attn.beta_bias", "deltanet.beta"):
        if not is_ssm_fp32_param_name(name):
            violations.append(f"is_ssm_fp32_param_name missed {name}")
    for name in ("moe.router.weight", "block_sparse_moe.gate.weight", "mlp.gate.weight"):
        if not is_moe_router_param_name(name):
            violations.append(f"is_moe_router_param_name missed {name}")
    model = _RoutingProbe()
    q_groups, f_groups, _q_names, _f_names = split_zipsr_param_groups(model, lr=1e-4)
    q_ids = {id(p) for g in q_groups for p in g["params"]}
    f_ids = {id(p) for g in f_groups for p in g["params"]}
    if plant_fault == "router_quantized_bypass":
        q_ids.add(id(model.mamba.A_log))
        q_ids.add(id(model.moe.router.weight))
    for pname, p in model.named_parameters():
        if id(p) in q_ids:
            violations.append(f"FP32-required param leaked into quantized group: {pname}")
        if id(p) not in f_ids:
            violations.append(f"FP32-required param missing from FP32 group: {pname}")
    return {"check": "audit_fp32_routing", "verdict": "PASS" if not violations else "FAIL", "violations": violations}


def _audit_ttir_and_debug_flags(asm_dir: Path | None, plant_fault: str | None) -> dict[str, Any]:
    from zipsr_adamw.integrations.muon_syrk_triton import scan_ir_no_assert_or_debug, scan_source_no_debug_true
    violations: list[str] = []
    for path in _iter_triton_source_targets():
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(scan_source_no_debug_true(path.read_text(encoding="utf-8"), rel))
    if asm_dir is not None and asm_dir.is_dir():
        for af in sorted([*asm_dir.rglob("*.ttir"), *asm_dir.rglob("*.ttgir"), *asm_dir.rglob("*.spvasm")]):
            violations.extend(scan_ir_no_assert_or_debug(af.read_text(encoding="utf-8", errors="replace"), af.name))
    if plant_fault == "ttir_assert":
        violations.extend(scan_ir_no_assert_or_debug("tt.assert %cond, \"bad\" : i1\n", "planted_ttir"))
    if plant_fault == "debug_true":
        violations.extend(scan_source_no_debug_true("kern[(1,)](x, debug=True)\n", "planted_src"))
    return {"check": "audit_ttir_and_debug_flags", "verdict": "PASS" if not violations else "FAIL", "violations": violations}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ZipSR-AdamW Triton formal invariants.")
    parser.add_argument("--all", action="store_true", help="Run all 8 Z3 proofs and 5 audits.")
    parser.add_argument("--asm-dir", type=Path, default=None, help="Optional PTX/AMDGCN/LLIR/TTIR dir.")
    parser.add_argument("--require-asm", action="store_true", help="Return 20 if no asm found.")
    parser.add_argument("--plant-fault", choices=sorted(_PLANT_FAULTS), default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if str(SRC_ROOT.parent) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT.parent))
    z3_res, z3_inc = _z3_proofs(_find_z3_bin())
    audits = [
        _audit_int64_offsets(args.plant_fault),
        _audit_ptx_and_numerics(args.asm_dir, bool(args.require_asm), args.plant_fault),
        _audit_fsdp2_global_offset(args.plant_fault),
        _audit_fp32_routing(args.plant_fault),
        _audit_ttir_and_debug_flags(args.asm_dir, args.plant_fault),
    ]
    all_checks = z3_res + audits
    any_fail = any(c["verdict"] == "FAIL" for c in all_checks)
    any_inc = z3_inc or any(c["verdict"] == "INCONCLUSIVE" for c in all_checks)
    if any_fail:
        verdict, rc = "FAIL", EXIT_FAIL
    elif any_inc:
        verdict, rc = "INCONCLUSIVE", EXIT_INCONCLUSIVE
    else:
        verdict, rc = "PASS", EXIT_PASS
    report = {
        "schema_version": "zipsr_triton_formal.v1",
        "verdict": verdict,
        "exit_code": rc,
        "plant_fault": args.plant_fault,
        "planted_fault_caught": (rc == EXIT_FAIL) if args.plant_fault else None,
        "checks_total": len(all_checks),
        "checks_passed": sum(1 for c in all_checks if c["verdict"] == "PASS"),
        "results": all_checks,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
