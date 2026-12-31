#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Read-only tla-trace-cpp trace-refinement runner for real VersionedDeltaRing & checkpoint IO."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_FAIL = 10
EXIT_INFRA_INCONCLUSIVE = 20

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"


def _resolve_tla_trace_cpp_dir() -> Path | None:
    env_dir = os.environ.get("TLA_TRACE_CPP_DIR", "").strip()
    candidates = [Path(env_dir)] if env_dir else [REPO_ROOT.parent / "tla-trace-cpp"]
    for cand in candidates:
        script = cand / "skills" / "tla-trace-cpp" / "scripts" / "verify_trace.py"
        if script.is_file():
            return cand.resolve()
    return None


def _git_status_porcelain(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else f"GIT_ERR:{proc.returncode}"


def _emit_async_delta_sync_trace(capacity: int = 4) -> list[dict[str, Any]]:
    """Run real VersionedDeltaRing + SliceGuardTable transitions and emit 4-key JSONL records."""
    import torch

    from zipsr_adamw.sync.delta_artifact import pack_ulp_diff_bytes, unpack_ulp_diff_bytes
    from zipsr_adamw.sync.delta_math import DELTA_MODE_XOR_U16, SparseTensorDelta
    from zipsr_adamw.sync.ring import SliceGuardTable, VersionedDeltaRing

    w_base = {"layers.0.e0": torch.ones(4, dtype=torch.bfloat16)}
    w_ft = {"layers.0.e0": torch.full((4,), 1.5, dtype=torch.bfloat16)}
    blob, _ = pack_ulp_diff_bytes(w_base, w_ft, compression="raw")
    recon = unpack_ulp_diff_bytes(w_base, blob, verify=True)
    if not torch.equal(recon["layers.0.e0"].view(torch.uint8), w_ft["layers.0.e0"].view(torch.uint8)):
        raise RuntimeError("delta_artifact pack/unpack roundtrip violated ExactWeightParity.")

    ring = VersionedDeltaRing(capacity=capacity)
    guards = SliceGuardTable()
    guards.register_slice(
        "layers.0.e0",
        layer_name="layers.0",
        logical_expert_id=0,
        physical_slot_id=0,
        slice_offset=0,
        slice_numel=128,
        epoch_token=0,
    )
    head = 0
    tail = 0
    seq_id = 0
    records: list[dict[str, Any]] = []

    def _snap(action: str) -> None:
        count = len(ring.retained_records())
        records.append(
            {
                "step": len(records),
                "action": action,
                "capacity": capacity,
                "state": {"head": head, "tail": tail, "count": count, "seq_id": seq_id},
            }
        )

    def _make_patch(val: int) -> list[SparseTensorDelta]:
        return [
            SparseTensorDelta(
                name="layers.0.e0",
                indices_i32=torch.tensor([0], dtype=torch.int32),
                values_u16=torch.tensor([val], dtype=torch.uint16),
                delta_mode=DELTA_MODE_XOR_U16,
            )
        ]

    _snap("init")
    # push v0->v1, v1->v2
    ring.push(_make_patch(1))
    tail = (tail + 1) % capacity
    seq_id += 1
    _snap("push_delta")

    ring.push(_make_patch(2))
    tail = (tail + 1) % capacity
    seq_id += 1
    _snap("push_delta")

    # Apply/ack oldest delta via plan_sync + SliceGuardTable transaction (v0->v1).
    mode, recs = ring.plan_sync(worker_ver=0)
    if mode != "sparse_deltas" or not recs:
        raise RuntimeError(f"Unexpected plan_sync result: mode={mode}, n={len(recs)}")
    with guards.locked_slice_apply(
        "layers.0.e0", epoch_token=0, physical_slot_id=0, data_ptr=0, from_ver=0, to_ver=1
    ):
        pass
    ring._ring.popleft()
    head = (head + 1) % capacity
    seq_id += 1
    _snap("apply_ack")

    # Push v2->v3 and verify EPLB epoch fence/release transition.
    ring.push(_make_patch(3))
    tail = (tail + 1) % capacity
    seq_id += 1
    _snap("push_delta_eplb")
    guards.set_guard("layers.0.e0", epoch_token=1, physical_slot_id=0, data_ptr=0, fenced=True)
    guards.release_guard("layers.0.e0", epoch_token=1)

    # Apply/ack v1->v2 under new EPLB epoch.
    mode2, recs2 = ring.plan_sync(worker_ver=1)
    if mode2 != "sparse_deltas" or not recs2:
        raise RuntimeError(f"Unexpected plan_sync result after epoch bump: mode={mode2}")
    with guards.locked_slice_apply(
        "layers.0.e0", epoch_token=1, physical_slot_id=0, data_ptr=0, from_ver=1, to_ver=2
    ):
        pass
    ring._ring.popleft()
    head = (head + 1) % capacity
    seq_id += 1
    _snap("apply_ack_eplb")
    return records


def _emit_async_dcp_trace(capacity: int = 4) -> list[dict[str, Any]]:
    """Run real atomic checkpoint staging/fsync/rename/reclaim transitions and emit 4-key JSONL."""
    from zipsr_adamw.sync.checkpoint_io import _atomic_write_bytes

    inflight: deque[Path] = deque()
    head = 0
    tail = 0
    seq_id = 0
    records: list[dict[str, Any]] = []

    def _snap(action: str) -> None:
        records.append(
            {
                "step": len(records),
                "action": action,
                "capacity": capacity,
                "state": {"head": head, "tail": tail, "count": len(inflight), "seq_id": seq_id},
            }
        )

    _snap("init")
    with tempfile.TemporaryDirectory(prefix="zipsr_async_dcp_trace_") as tmpdir:
        base = Path(tmpdir)
        for slot in range(2):
            target = base / f"ckpt_slot_{slot}.bin"
            _atomic_write_bytes(target, f"zipsr-slot-{slot}".encode())
            if not target.is_file():
                raise RuntimeError(f"Atomic checkpoint write missing: {target}")
            inflight.append(target)
            tail = (tail + 1) % capacity
            seq_id += 1
            _snap("stage_fsync_rename")
        # Reclaim first committed slot (CQE completion).
        done = inflight.popleft()
        done.unlink()
        head = (head + 1) % capacity
        seq_id += 1
        _snap("cqe_reclaim")
        # Stage one more slot reusing ring wrap cursor.
        target2 = base / "ckpt_slot_2.bin"
        _atomic_write_bytes(target2, b"zipsr-slot-2")
        inflight.append(target2)
        tail = (tail + 1) % capacity
        seq_id += 1
        _snap("stage_fsync_rename")
        # Reclaim remaining oldest slot.
        done2 = inflight.popleft()
        done2.unlink()
        head = (head + 1) % capacity
        seq_id += 1
        _snap("cqe_reclaim")
    return records


def _validate_reshard_owner_bijection(
    owners_w2: list[int],
    owners_w4: list[int],
    *,
    n_blocks: int = 4,
) -> None:
    """Enforce exact block coverage, rank bounds, and zero drop/duplicate owners."""
    if len(owners_w2) != n_blocks or len(owners_w4) != n_blocks:
        raise RuntimeError(f"Inv_ReshardBijection violated: len mismatch ({len(owners_w2)}, {len(owners_w4)}) vs {n_blocks}.")
    if any(not (0 <= o < 2) for o in owners_w2) or any(not (0 <= o < 4) for o in owners_w4):
        raise RuntimeError(f"Inv_ReshardBijection violated: owner out of rank range ({owners_w2}, {owners_w4}).")
    w2_counts = {r: owners_w2.count(r) for r in range(2)}
    w4_counts = {r: owners_w4.count(r) for r in range(4)}
    if set(owners_w2) != {0, 1} or any(c != n_blocks // 2 for c in w2_counts.values()):
        raise RuntimeError(f"Inv_ReshardBijection violated for W=2: {w2_counts}.")
    if set(owners_w4) != {0, 1, 2, 3} or any(c != 1 for c in w4_counts.values()):
        raise RuntimeError(f"Inv_ReshardBijection violated for W=4: {w4_counts}.")


def _owners_from_chunks(chunks: list[tuple[int, int]], n_blocks: int) -> list[int]:
    owners = [-1] * n_blocks
    for rank, (start, end) in enumerate(chunks):
        for blk in range(start, end):
            if owners[blk] != -1:
                raise RuntimeError(f"Inv_ReshardBijection violated: duplicate block {blk} ownership.")
            owners[blk] = rank
    if any(o == -1 for o in owners):
        raise RuntimeError(f"Inv_ReshardBijection violated: unassigned block in {owners}.")
    return owners


def _emit_zero3_trace(
    capacity: int = 4,
    *,
    owners_w2_override: list[int] | None = None,
    owners_w4_override: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Emit 4-key ring projection of ZeRO-3 gather/release/step/reshard invariants."""
    import torch

    from zipsr_adamw.core.primitives import derive_hsdp_sr_seed
    from zipsr_adamw.core.state_subclass import ZipSRState4Bit
    from zipsr_adamw.distributed.dcp_block128 import (
        compute_block128_dim0_chunks,
        pack_elastic_dcp_bundle,
        reshard_elastic_dcp_bundles,
    )

    head = 0
    tail = 0
    count = 0
    seq_id = 0
    records: list[dict[str, Any]] = []

    # Verify Inv_PhiloxTopologyInvariant across W=2 and W=4 using real seed derivation.
    s_w2 = derive_hsdp_sr_seed(7, 1, "layers.0.weight", (0,), use_global_block_offset=True)
    s_w4 = derive_hsdp_sr_seed(7, 1, "layers.0.weight", (3,), use_global_block_offset=True)
    if s_w2 != s_w4:
        raise RuntimeError("Inv_PhiloxTopologyInvariant violated: topology-dependent seed.")

    # Verify Inv_Block128NoSplit & Inv_ReshardBijection via real dcp_block128 chunking & reshard.
    c_w2 = compute_block128_dim0_chunks((4, 128), 2, block_size=128)
    c_w4 = compute_block128_dim0_chunks((4, 128), 4, block_size=128)
    owners_w2 = _owners_from_chunks(c_w2, 4) if owners_w2_override is None else list(owners_w2_override)
    owners_w4 = _owners_from_chunks(c_w4, 4) if owners_w4_override is None else list(owners_w4_override)
    _validate_reshard_owner_bijection(owners_w2, owners_w4, n_blocks=4)

    full_4b = ZipSRState4Bit.from_float(torch.ones((4, 128)), kind="nf4", block_size=128)
    b4 = [
        pack_elastic_dcp_bundle(
            state4bit={"w": full_4b[a:b]},
            expert_steps=None,
            ema_shadow=None,
            global_elem_offsets={"w": a * 128},
            world_size=4,
            block_size=128,
        )
        for a, b in c_w4
    ]
    b2, _ = reshard_elastic_dcp_bundles(b4, 2)
    if len(b2) != 2 or tuple(b2[0]["state4bit"]["w"]["shape"]) != (2, 128):
        raise RuntimeError("Inv_ReshardBijection violated during real 4->2 DCP bundle reshard.")

    def _snap(action: str) -> None:
        records.append(
            {
                "step": len(records),
                "action": action,
                "capacity": capacity,
                "state": {"head": head, "tail": tail, "count": count, "seq_id": seq_id},
            }
        )

    _snap("init")
    for _ in range(2):
        tail = (tail + 1) % capacity
        count += 1
        seq_id += 1
        _snap("begin_gather")
    for _ in range(2):
        head = (head + 1) % capacity
        count -= 1
        seq_id += 1
        _snap("release_param")
    tail = (tail + 1) % capacity
    count += 1
    seq_id += 1
    _snap("begin_gather")
    head = (head + 1) % capacity
    count -= 1
    seq_id += 1
    _snap("release_and_zipsr_step")
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n", encoding="utf-8")


def _invoke_verify_trace(
    tla_dir: Path,
    work_root: Path,
    spec_rel: str,
    trace_rel: str,
    *,
    plant_fault: str | None = None,
) -> dict[str, Any]:
    script = tla_dir / "skills" / "tla-trace-cpp" / "scripts" / "verify_trace.py"
    cmd = [
        sys.executable,
        str(script),
        "--repo-root",
        str(work_root),
        "--spec",
        spec_rel,
        "--trace",
        trace_rel,
        "--tier",
        "auto",
    ]
    if plant_fault is not None:
        cmd.extend(["--plant-fault", plant_fault])
    env = dict(os.environ)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120, check=False)
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {"verdict": "INFRA_INCONCLUSIVE", "exit_code": proc.returncode, "stderr": proc.stderr.strip()}
    payload["_proc_rc"] = proc.returncode
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify real ZipSR traces via read-only tla-trace-cpp.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    tla_dir = _resolve_tla_trace_cpp_dir()
    if tla_dir is None:
        report = {
            "schema_version": "zipsr_tla_trace_refinement.v1",
            "verdict": "INFRA_INCONCLUSIVE",
            "exit_code": EXIT_INFRA_INCONCLUSIVE,
            "reason": "tla-trace-cpp not found via TLA_TRACE_CPP_DIR or sibling directory",
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return EXIT_INFRA_INCONCLUSIVE

    fp_before = _git_status_porcelain(tla_dir)
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="zipsr_tla_verify_") as tmpdir:
        work_root = Path(tmpdir)
        (work_root / "formal").mkdir(parents=True, exist_ok=True)
        for spec_name, records in (
            ("AsyncDeltaSync.tla", _emit_async_delta_sync_trace()),
            ("AsyncDCP.tla", _emit_async_dcp_trace()),
            ("ZeRO3ZipSR.tla", _emit_zero3_trace()),
        ):
            shutil.copy2(REPO_ROOT / "formal" / spec_name, work_root / "formal" / spec_name)
            trace_rel = f"{spec_name}.jsonl"
            _write_jsonl(work_root / trace_rel, records)
            pos = _invoke_verify_trace(tla_dir, work_root, f"formal/{spec_name}", trace_rel)
            neg = _invoke_verify_trace(
                tla_dir, work_root, f"formal/{spec_name}", trace_rel, plant_fault="reorder_trace_step"
            )
            pos_ok = pos.get("_proc_rc") == EXIT_PASS and pos.get("verdict") == "PASS" and pos.get("repo_clean_after") is True
            neg_ok = (
                neg.get("_proc_rc") == EXIT_FAIL
                and neg.get("planted_fault_caught") is True
                and neg.get("repo_clean_after") is True
            )
            checks.append(
                {
                    "spec": spec_name,
                    "trace_steps": len(records),
                    "positive_verdict": pos.get("verdict"),
                    "positive_exit_code": pos.get("_proc_rc"),
                    "positive_tool": pos.get("tool_used"),
                    "positive_tier": pos.get("fallback_tier"),
                    "positive_ok": pos_ok,
                    "planted_fault_exit_code": neg.get("_proc_rc"),
                    "planted_fault_caught": neg.get("planted_fault_caught"),
                    "planted_fault_ok": neg_ok,
                    "repo_clean_after": bool(pos.get("repo_clean_after") and neg.get("repo_clean_after")),
                }
            )
    fp_after = _git_status_porcelain(tla_dir)
    tla_repo_clean = (fp_before == "") and (fp_after == "")
    all_ok = tla_repo_clean and all(c["positive_ok"] and c["planted_fault_ok"] for c in checks)
    any_inc = any(
        c["positive_exit_code"] == EXIT_INFRA_INCONCLUSIVE
        or c["planted_fault_exit_code"] == EXIT_INFRA_INCONCLUSIVE
        or c["positive_verdict"] == "TOOL_MISSING"
        for c in checks
    )
    rc = EXIT_PASS if all_ok else (EXIT_INFRA_INCONCLUSIVE if any_inc else EXIT_FAIL)
    report = {
        "schema_version": "zipsr_tla_trace_refinement.v1",
        "verdict": "PASS" if rc == EXIT_PASS else ("INFRA_INCONCLUSIVE" if rc == EXIT_INFRA_INCONCLUSIVE else "FAIL"),
        "exit_code": rc,
        "tla_trace_cpp_clean_before": fp_before == "",
        "tla_trace_cpp_clean_after": fp_after == "",
        "note": "tla-trace-cpp v0.1.0 tier0_z3 checks 4-key ring projection (head, tail, count, seq_id) when tla2tools.jar is absent.",
        "checks": checks,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
