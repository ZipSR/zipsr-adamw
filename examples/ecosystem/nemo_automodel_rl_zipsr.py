#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core `build_zipsr_adamw` + `DerivedPackedWeightCache` recipe (NeMo-RL / Automodel style)."""
from __future__ import annotations

import json

import torch
import torch.nn as nn

from zipsr_adamw import build_zipsr_adamw
from zipsr_adamw.sync.bridges import DerivedPackedWeightCache, notify_post_inplace_sync


def main() -> int:
    torch.manual_seed(31)
    model = nn.Sequential(nn.Embedding(32, 128), nn.LayerNorm(128), nn.Linear(128, 128, bias=False))
    bundle = build_zipsr_adamw(model, lr=2e-5, use_triton=False, cast_2d_to_bf16=True)
    model[2].weight.grad = torch.randn_like(model[2].weight) * 0.01
    bundle.optimizer.step()
    cache = DerivedPackedWeightCache(lambda t: t.detach().clone())
    cache.get_packed("2.weight", model[2].weight.detach(), weight_version=0)
    notify_post_inplace_sync([cache.on_inplace_sync], 1, {"2.weight": model[2].weight.detach()})
    print(json.dumps({"repack_count": cache.repack_count}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
