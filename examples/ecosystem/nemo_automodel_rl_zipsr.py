#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Reference recipe for `NVIDIA-NeMo/RL v0.8.0` & `Automodel v0.7.0`."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from zipsr_adamw.integrations.ecosystem import (
    build_nemo_automodel_optimizer_factory,
    sync_nemo_rl_via_ipc_zmq,
    validate_nemo_automodel_guards,
)
from zipsr_adamw.sync.bridges import DerivedPackedWeightCache


class _LocalNeMoWorker:
    def __init__(self) -> None:
        self.ipc_calls: int = 0

    def update_weights_via_ipc_zmq(self) -> bool:
        self.ipc_calls += 1
        return True


def main() -> int:
    parser = argparse.ArgumentParser(description="NeMo-RL v0.8.0 + Automodel v0.7.0 ZipSR recipe")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU Automodel factory + IPC-ZMQ check")
    args = parser.parse_args()

    torch.manual_seed(31)
    model = nn.Sequential(
        nn.Embedding(32, 128),
        nn.LayerNorm(128),
        nn.Linear(128, 128, bias=False),
    )
    guards = validate_nemo_automodel_guards(
        checkpoint_input_offload=False,
        state_format="packed",
        cache_full_attention=True,
        checkpoint_group_size=4,
        attn_backend="te",
    )
    factory, factory_kw = build_nemo_automodel_optimizer_factory(model, lr=2e-5, use_triton=False)
    opt = factory(params=model.parameters())
    assert model[0].weight.dtype == torch.float32
    assert model[1].weight.dtype == torch.float32
    assert model[2].weight.dtype == torch.bfloat16
    model[2].weight.grad = torch.randn_like(model[2].weight) * 0.01
    opt.step()

    worker = _LocalNeMoWorker()
    cache = DerivedPackedWeightCache(lambda t: t.detach().clone())
    cache.get_packed("2.weight", model[2].weight.detach(), weight_version=0)
    ok = sync_nemo_rl_via_ipc_zmq(worker, model, weight_version=1, derived_cache=cache)
    assert ok and cache.repack_count == 2

    print(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "guards": guards,
                "factory_kwargs": factory_kw,
                "ipc_calls": worker.ipc_calls,
                "derived_cache_repacks": cache.repack_count,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
