#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core `EPILOGUE=4` `0 B/p` snapshot loopback recipe (prime-rl FSDP2 style)."""
from __future__ import annotations

import json

import torch

from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_XOR_U16, DeltaBuffers
from zipsr_adamw.sync.bridges import verify_weights_checksum
from zipsr_adamw.sync.rlvr import apply_bf16_sparse_delta_inplace, pack_bf16_sparse_delta


def main() -> int:
    torch.manual_seed(17)
    w_src = torch.randn((64, 64), dtype=torch.bfloat16)
    w_dst = w_src.clone()
    w_src.view(torch.int16).reshape(-1)[3] ^= 0x0001
    buf = DeltaBuffers.allocate(max_entries=16, device=w_src.device)
    buf.idx_i32[0] = 3
    buf.val_u16[0] = 0x0001
    buf.count[0] = 1
    pkt = pack_bf16_sparse_delta("0.weight", tuple(w_src.shape), buf, delta_mode=DELTA_MODE_XOR_U16)
    assert pkt is not None and pkt.host_snapshot_bytes == 0
    apply_bf16_sparse_delta_inplace(w_dst, pkt, weight_version=1)
    exp_sha, act_sha = verify_weights_checksum({"0.weight": w_src}, {"0.weight": w_dst})
    assert exp_sha == act_sha and torch.equal(w_src, w_dst)
    print(json.dumps({"sha256_prefix": exp_sha[:16], "zero_ulp_parity": True}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
