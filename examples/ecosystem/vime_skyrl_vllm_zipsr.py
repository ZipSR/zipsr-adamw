#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Reference recipe for `vime v0.4.0` & `SkyRL skyrl-v0.5.0` x `vllm v0.36.0`."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from zipsr_adamw.integrations.ecosystem import (
    SKYRL_TRAIN_OPTIMIZER_MODULE,
    VimeSplitMXFP8DeltaBridge,
    build_skyrl_train_zipsr_optimizer,
)
from zipsr_adamw.integrations.split_mxfp8 import quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_bridge import split_mxfp8_to_linear_vec32


class _LocalVLLMDemoEngine:
    def __init__(self) -> None:
        self.finished_versions: list[int | None] = []
        self.prefix_resets: int = 0

    def finish_weight_update(self, weight_version: int | None = None) -> None:
        self.finished_versions.append(weight_version)

    def reset_prefix_cache(self, reset_running_requests: bool = False) -> None:
        if reset_running_requests:
            self.prefix_resets += 1


class _LocalScatterLoopback:
    def __init__(self, dst_data: torch.Tensor, dst_scale: torch.Tensor) -> None:
        self.dst_data = dst_data
        self.dst_scale = dst_scale

    def scatter_bytes(
        self,
        name: str,
        indices: torch.Tensor,
        values: torch.Tensor,
        *,
        is_scale: bool,
    ) -> None:
        del name
        target = self.dst_scale if is_scale else self.dst_data
        target.reshape(-1).index_copy_(0, indices.to(dtype=torch.int64), values)


def main() -> int:
    parser = argparse.ArgumentParser(description="vime + SkyRL x vLLM v0.36.0 ZipSR recipe")
    parser.add_argument("--dry-run", action="store_true", help="Run pure-CPU Split-MXFP8 delta self-check")
    args = parser.parse_args()

    torch.manual_seed(29)
    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    opt = build_skyrl_train_zipsr_optimizer(model, lr=1e-5, use_triton=False)
    model[0].weight.grad = torch.randn_like(model[0].weight) * 0.01
    opt.step()

    w_q = quantize_split_mxfp8(torch.randn((64, 64), dtype=torch.float32), base_seed=29, step_counter=1)
    train_data, train_scale = split_mxfp8_to_linear_vec32(w_q)
    dst_data = torch.zeros_like(train_data)
    dst_scale = torch.ones_like(train_scale)
    d_mask = torch.ones_like(train_data, dtype=torch.bool)
    s_mask = torch.ones_like(train_scale, dtype=torch.bool)

    engine = _LocalVLLMDemoEngine()
    bridge = VimeSplitMXFP8DeltaBridge(
        engine,
        _LocalScatterLoopback(dst_data, dst_scale),
        branch_tag="skyrl_main",
        layout_sig_u64=0x360,
        hash_algorithm="sha256",
    )
    summary = bridge.emit_and_sync(
        "layers.0.proj.weight",
        w_q,
        d_mask,
        s_mask,
        weight_version=1,
        train_weights={"w": train_data, "s": train_scale},
        rollout_weights={"w": dst_data, "s": dst_scale},
    )
    assert torch.equal(train_data, dst_data) and torch.equal(train_scale, dst_scale)

    print(
        json.dumps(
            {
                "dry_run": bool(args.dry_run),
                "skyrl_optimizer_module": SKYRL_TRAIN_OPTIMIZER_MODULE,
                "sync_summary": summary,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
