#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Minimal core `ZipSR` `EPILOGUE=4` BF16 sparse-delta loopback recipe (Miles-compatible)."""
from __future__ import annotations

import json

import torch
import torch.nn as nn

from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_XOR_U16, DeltaBuffers
from zipsr_adamw.sync.rlvr import apply_bf16_sparse_delta_inplace, pack_bf16_sparse_delta


def main() -> int:
    torch.manual_seed(13)
    w_src = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16).weight.detach().clone()
    w_dst = w_src.clone()
    w_src.view(torch.int16).reshape(-1)[0] ^= 0x0001
    buf = DeltaBuffers.allocate(max_entries=16, device=w_src.device)
    buf.idx_i32[0] = 0
    buf.val_u16[0] = 0x0001
    buf.count[0] = 1
    pkt = pack_bf16_sparse_delta("layers.0.proj.weight", tuple(w_src.shape), buf, delta_mode=DELTA_MODE_XOR_U16)
    assert pkt is not None
    apply_bf16_sparse_delta_inplace(w_dst, pkt, weight_version=1)
    assert torch.equal(w_src, w_dst), "CPU loopback scatter mismatch"
    print(json.dumps({"loopback_delta_bytes": pkt.payload_bytes(), "loopback_0bit_parity": True}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
