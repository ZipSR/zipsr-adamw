#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Reference recipe for `PrimeIntellect-ai/prime-rl v0.13.0` FSDP2 + `EPILOGUE=4` `0 B/p` snapshot."""
from __future__ import annotations

import argparse
import json
from typing import Any

import torch
import torch.nn as nn

from zipsr_adamw.integrations.ecosystem import (
    PrimeRLModelExpressDeltaAdapter,
    build_prime_rl_broadcast_config,
    build_prime_rl_zipsr_optimizer,
    step_prime_rl_delta_epilogue,
)
from zipsr_adamw.integrations.miles import apply_bf16_sparse_delta_inplace
from zipsr_adamw.quant import ADAMW4BIT_BLOCK_SIZE
from zipsr_adamw.sync.bridges import verify_weights_checksum


class _LocalModelExpressLoopback:
    def __init__(self, dst_weights: dict[str, torch.Tensor]) -> None:
        self.dst_weights = dst_weights
        self.page_events: list[dict[str, Any]] = []

    def send_page_changes(self, epoch: int, name: str, payload: dict[str, Any]) -> None:
        del epoch
        apply_bf16_sparse_delta_inplace(self.dst_weights[name], payload["packet"])
        self.page_events.append(
            {
                "name": name,
                "pages": len(payload["page_indices"]),
                "payload_bytes": payload["payload_bytes"],
                "host_snapshot_bytes": payload["host_snapshot_bytes"],
            }
        )


def _init_packed_state(param: torch.Tensor) -> dict[str, Any]:
    n_el = int(param.numel())
    dev = param.device
    return {
        "step": 0,
        "kahan_i8": None,
        "m_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device=dev),
        "m_scale": torch.zeros((n_el // ADAMW4BIT_BLOCK_SIZE,), dtype=torch.float32, device=dev),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8, device=dev),
        "v_scale": torch.zeros((n_el // ADAMW4BIT_BLOCK_SIZE,), dtype=torch.float32, device=dev),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="prime-rl v0.13.0 FSDP2 + ZipSR EPILOGUE=4 recipe")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU zero-snapshot loopback self-check")
    parser.add_argument("--optimizer-kind", choices=("adamw", "muon"), default="adamw")
    args = parser.parse_args()

    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    broadcast_cfg = build_prime_rl_broadcast_config(staging_mode="IN_PLACE")
    opt = build_prime_rl_zipsr_optimizer(
        model,
        optimizer_kind=args.optimizer_kind,
        lr=1e-3,
        use_triton=False,
    )
    opt_any: Any = opt
    bufs = opt_any.prime_rl_delta_buffers
    w_name, w_param = "0.weight", model[0].weight
    dst_w = w_param.detach().clone()
    state = _init_packed_state(w_param)
    grad = torch.randn_like(w_param) * 0.05
    step_prime_rl_delta_epilogue(w_param, grad, state, bufs[w_name], lr=1e-3, use_triton=False)

    transport = _LocalModelExpressLoopback({w_name: dst_w})
    adapter = PrimeRLModelExpressDeltaAdapter(transport, staging_mode="IN_PLACE")
    page_changes = adapter.emit_page_changes(1, w_name, tuple(w_param.shape), bufs[w_name])
    assert page_changes is not None and page_changes["host_snapshot_bytes"] == 0
    exp_sha, act_sha = verify_weights_checksum({w_name: w_param.detach()}, {w_name: dst_w})
    assert exp_sha == act_sha and torch.equal(w_param.detach(), dst_w)

    print(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "broadcast_config": broadcast_cfg,
                "page_events": transport.page_events,
                "sha256_prefix": exp_sha[:16],
                "zero_ulp_parity": True,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
