#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core `DerivedPackedWeightCache` + `build_zipsr_adamw` recipe (slime / AReaL x SGLang style)."""
from __future__ import annotations

import json

import torch
import torch.nn as nn

from zipsr_adamw import build_zipsr_adamw
from zipsr_adamw.sync.bridges import DerivedPackedWeightCache, notify_post_inplace_sync


def main() -> int:
    torch.manual_seed(23)
    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    bundle = build_zipsr_adamw(model, lr=1e-4, use_triton=False, cast_2d_to_bf16=False)
    model[0].weight.grad = torch.randn_like(model[0].weight) * 0.02
    bundle.optimizer.step()
    cache = DerivedPackedWeightCache(lambda t: t.detach().clone())
    cache.get_packed("0.weight", model[0].weight.detach(), weight_version=0)
    notify_post_inplace_sync([cache.on_inplace_sync], 1, {"0.weight": model[0].weight.detach()})
    print(json.dumps({"repack_count": cache.repack_count}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
