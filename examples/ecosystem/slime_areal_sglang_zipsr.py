#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Reference recipe for `THUDM/slime v0.4.0` & `AReaL v2.1.2` x `sglang v1.0.1`."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from zipsr_adamw.integrations.ecosystem import (
    build_areal_fsdp_zipsr_optimizer,
    build_sglang_generate_request_fields,
    dispatch_areal_weight_update,
    estimate_colocated_kv_cache_headroom,
    open_immutable_sglang_request_guard,
    sync_slime_weights_from_tensor,
)
from zipsr_adamw.sync.bridges import DerivedPackedWeightCache


@dataclass
class _LocalSGLangDemoEngine:
    flushes: int = 0
    updates: list[int] = field(default_factory=list)
    areal_routes: list[str] = field(default_factory=list)

    def flush_cache(self) -> None:
        self.flushes += 1

    def update_weights_from_tensor(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
        self.updates.append(len(named_tensors))

    def update_weights_from_distributed(self, meta: Any) -> None:
        self.areal_routes.append(f"distributed:{meta['type']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="slime + AReaL x SGLang v1.0.1 ZipSR recipe")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU contract dry-run")
    parser.add_argument("--params-per-gpu", type=float, default=3.5)
    args = parser.parse_args()

    torch.manual_seed(23)
    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    opt = build_areal_fsdp_zipsr_optimizer(model, use_triton=False)
    model[0].weight.grad = torch.randn_like(model[0].weight) * 0.02
    opt.step()

    session = open_immutable_sglang_request_guard("main", head_ver=1, layout_sig_u64=0x101)
    req_fields = build_sglang_generate_request_fields(session, branch_tag="main", head_ver=1)

    engine = _LocalSGLangDemoEngine()
    cache = DerivedPackedWeightCache(lambda t: t.detach().clone())
    cache.get_packed("0.weight", model[0].weight.detach(), weight_version=0)
    slime_summary = sync_slime_weights_from_tensor(
        engine,
        [("0.weight", model[0].weight.detach())],
        weight_version=1,
        flush_cache_interval=1,
        derived_cache=cache,
    )
    areal_route = dispatch_areal_weight_update(engine, {"type": "xccl"}, weight_version=1)
    kv_headroom = estimate_colocated_kv_cache_headroom(args.params_per_gpu)

    print(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "request_fields": req_fields,
                "slime_sync": slime_summary,
                "areal_route": areal_route,
                "kv_headroom": kv_headroom,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
