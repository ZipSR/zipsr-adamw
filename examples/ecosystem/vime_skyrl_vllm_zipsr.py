#!/usr/bin/env python3
# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Core `Split-MXFP8` + `finish_weight_update_versioned` recipe (vime / SkyRL x vLLM style)."""
from __future__ import annotations

import json

import torch

from zipsr_adamw.integrations.split_mxfp8 import quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_bridge import split_mxfp8_to_linear_vec32
from zipsr_adamw.sync.rlvr import finish_weight_update_versioned


class _LocalVLLMDemoEngine:
    def __init__(self) -> None:
        self.finished_versions: list[int | None] = []

    def finish_weight_update(self, weight_version: int | None = None) -> None:
        self.finished_versions.append(weight_version)


def main() -> int:
    torch.manual_seed(29)
    w_q = quantize_split_mxfp8(torch.randn((64, 64), dtype=torch.float32), base_seed=29, step_counter=1)
    train_data, train_scale = split_mxfp8_to_linear_vec32(w_q)
    engine = _LocalVLLMDemoEngine()
    res = finish_weight_update_versioned(engine, 1, last_version=0, offload_group_size=0, reload_mode="direct")
    print(json.dumps({"data_bytes": int(train_data.numel()), "scale_bytes": int(train_scale.numel()), "sync": res}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
