#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Minimal zero-fork `Miles` + `SGLang` ZipSR sparse delta recipe and CPU loopback self-check."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from zipsr_adamw.integrations.miles import (
    MilesDeltaBridge,
    MilesZipSRPlugin,
    apply_bf16_sparse_delta_inplace,
    build_miles_zipsr_config,
    estimate_miles_kv_cache_savings,
)


class _LocalLoopbackTransport:
    def __init__(self, dst: dict[str, torch.Tensor]) -> None:
        self.dst = dst
        self.committed: list[tuple[int, str]] = []

    def send_sparse_packet(self, epoch: int, name: str, packet: object) -> None:
        del epoch
        apply_bf16_sparse_delta_inplace(self.dst[name], packet)  # type: ignore[arg-type]

    def commit_epoch(self, epoch: int, manifest_sha256: str) -> None:
        self.committed.append((epoch, manifest_sha256))


def main() -> int:
    parser = argparse.ArgumentParser(description="Miles + SGLang ZipSR sparse delta recipe")
    parser.add_argument("--backend", choices=("megatron", "fsdp2", "torchtitan"), default="megatron")
    parser.add_argument("--precision", choices=("bf16", "split_mxfp8"), default="bf16")
    parser.add_argument("--params-per-gpu", type=float, default=3.5)
    args = parser.parse_args()

    cfg = build_miles_zipsr_config(
        backend=args.backend,
        precision=args.precision,
        params_per_gpu_billions=args.params_per_gpu,
        train_forward_mxfp8=(args.precision == "split_mxfp8"),
        true_on_policy=True,
        use_triton=False,
    )
    savings = estimate_miles_kv_cache_savings(args.params_per_gpu)

    torch.manual_seed(13)
    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    dst_w = model[0].weight.detach().clone()
    named = [("layers.0.proj.weight", model[0].weight)]
    model[0].weight.main_grad = torch.randn_like(model[0].weight, dtype=torch.float32) * 0.05  # type: ignore[attr-defined]
    opt = MilesZipSRPlugin(cfg).build_optimizer("megatron", model, cfg, named_params=named)
    opt.step_with_ready_grads()

    transport = _LocalLoopbackTransport({"layers.0.proj.weight": dst_w})
    bridge = MilesDeltaBridge(transport)
    bridge.begin_weight_update(1)
    sent = bridge.send_bf16_from_buffers("layers.0.proj.weight", tuple(dst_w.shape), opt.delta_buffers["layers.0.proj.weight"])
    bridge.end_weight_update(
        train_weights={"layers.0.proj.weight": model[0].weight.detach()},
        infer_weights={"layers.0.proj.weight": dst_w},
    )
    assert torch.equal(model[0].weight.detach(), dst_w), "CPU loopback scatter mismatch"

    print(
        json.dumps(
            {
                "miles_args": cfg.to_miles_args(),
                "kv_cache_savings": savings,
                "loopback_delta_bytes": sent,
                "loopback_0bit_parity": True,
                "committed_epochs": transport.committed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
