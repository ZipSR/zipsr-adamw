# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""CLI entrypoint for `zipsr-plan-memory` (pure-CPU zero-load static memory planner)."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ..runtime.memory_planner import plan_memory
from ..sync.checkpoint_io import _validate_safe_path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="zipsr-plan-memory",
        description="Compute zero-load 0-byte static weight/optimizer memory plan and tier.",
    )
    p.add_argument("--config", required=True, help="Path to HF config.json file.")
    p.add_argument("--optimizer", default="zipsr_adamw", choices=["zipsr_adamw", "muon", "dion"])
    p.add_argument("--mode", default="bf16_sr_noeco", help="ZipSR weight/state mode.")
    p.add_argument("--emb-state-mode", default="4bit", choices=["4bit", "fp32", "row_v_int8_m"])
    p.add_argument("--vram-budget-gb", type=float, default=None)
    p.add_argument("--host-ram-budget-gb", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--dion-rank", type=int, default=None)
    p.add_argument("--muon-scale-dtype", default="e8m0", choices=["e8m0", "fp32"])
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--step-in-backward", action="store_true")
    p.add_argument("--json", action="store_true", help="Emit JSON plan to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    cfg_path = _validate_safe_path(Path(args.config), "config")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    plan = plan_memory(
        cfg,
        optimizer=args.optimizer,
        mode=args.mode,
        emb_state_mode=args.emb_state_mode,
        vram_budget_gb=args.vram_budget_gb,
        host_ram_budget_gb=args.host_ram_budget_gb,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        dion_rank=args.dion_rank,
        muon_scale_dtype=args.muon_scale_dtype,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        step_in_backward=bool(args.step_in_backward),
    )
    if args.json:
        from .. import __version__

        feasible = plan.recommended_tier != "infeasible"
        payload = plan.to_dict()
        payload.update(
            {
                "schema_version": "1.0",
                "command": "zipsr-plan-memory",
                "zipsr_version": __version__,
                "ok": feasible,
                "status": "pass" if feasible else "fail",
                "findings": []
                if feasible
                else [
                    {
                        "code": "PLAN_INFEASIBLE",
                        "severity": "fail",
                        "detail": str(plan.reason),
                        "remediation": "Increase budget or enable gradient_checkpointing / layer_pager.",
                    }
                ],
                "capabilities": {"zero_load_planner": True},
            }
        )
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(
            f"tier={plan.recommended_tier} static_weight_bytes={plan.static_weight_bytes} "
            f"static_optimizer_state_bytes={plan.static_optimizer_state_bytes} "
            f"estimated_dynamic_peak_bytes={plan.estimated_dynamic_peak_bytes} "
            f"reason={plan.reason}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
