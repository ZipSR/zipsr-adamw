#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Training-side zero-vLLM `build_zipsr_adamw` + `chunked_linear_cross_entropy` recipe (LastKV-style)."""
from __future__ import annotations

import json

import torch
import torch.nn as nn

from zipsr_adamw import build_zipsr_adamw, chunked_linear_cross_entropy


def main() -> int:
    torch.manual_seed(37)
    emb = nn.Embedding(256, 128)
    proj = nn.Linear(128, 128, bias=False)
    lm_head = nn.Linear(128, 256, bias=False)
    model = nn.ModuleDict({"embed": emb, "proj": proj, "lm_head": lm_head})
    bundle = build_zipsr_adamw(model, lr=1e-4, weight_decay=0.01, use_triton=False, cast_2d_to_bf16=False)
    ids = torch.randint(0, 256, (2, 16))
    hidden = proj(emb(ids))
    loss = chunked_linear_cross_entropy(hidden, lm_head.weight, ids, chunk_size=64)
    loss.backward()
    bundle.optimizer.step()
    print(json.dumps({"loss": round(float(loss.item()), 6)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
