#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Training-side zero-vLLM `Zefan-Cai/LastKV` (MIT) x `ZipSRAdamW` + `chunked_ce` surgery recipe."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from zipsr_adamw.integrations.ecosystem import (
    assert_lastkv_zero_weight_decay,
    build_lastkv_zipsr_surgery_bundle,
)


class _ToyRetrofittedLM(nn.Module):
    def __init__(self, vocab: int = 256, dim: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.blend_gates = nn.Parameter(torch.zeros(dim))
        self.lastkv_alpha_k = nn.Parameter(torch.ones(dim))
        self.lastkv_alpha_v = nn.Parameter(torch.ones(dim))
        self.blend_params = nn.ParameterDict({"mv": nn.Parameter(torch.zeros(dim))})
        self.adapters = nn.ModuleDict({"m_k": nn.Linear(dim, dim, bias=False)})
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids).to(dtype=self.proj.weight.dtype)
        h = self.proj(x)
        gate = torch.sigmoid(self.blend_gates).to(dtype=h.dtype)
        adapted = self.adapters["m_k"](h.float()).to(dtype=h.dtype)
        alpha = (self.lastkv_alpha_k + self.lastkv_alpha_v + self.blend_params["mv"]).to(dtype=h.dtype)
        return h + gate * adapted + 0.01 * alpha


def main() -> int:
    parser = argparse.ArgumentParser(description="LastKV (MIT) x ZipSRAdamW + chunked_ce surgery recipe")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU training-side surgery self-check")
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(37)
    model = _ToyRetrofittedLM()
    surgery = build_lastkv_zipsr_surgery_bundle(
        model,
        lr=1e-4,
        weight_decay=0.01,
        chunk_size=args.chunk_size,
        use_triton=False,
    )
    opt = surgery["optimizer"]
    chunked_ce = surgery["chunked_ce"]

    input_ids = torch.randint(0, 256, (2, 16))
    hidden = model.forward_hidden(input_ids)
    loss = chunked_ce(hidden, model.lm_head.weight, input_ids)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    audit = assert_lastkv_zero_weight_decay(model, opt)

    print(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "loss": round(float(loss.item()), 6),
                "lastkv_audit": audit,
                "zero_vllm_dependency": surgery["zero_vllm_dependency"],
                "upstream_known_bugs": list(surgery["upstream_known_bugs"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
