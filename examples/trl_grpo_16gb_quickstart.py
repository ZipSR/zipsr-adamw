# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Minimal HF TRL GRPO quickstart snippet using `make_trl_zipsr_optimizer`."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from zipsr_adamw.integrations.trainer_setup import make_trl_zipsr_optimizer


@dataclass
class _DemoArgs:
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    fp16: bool = False
    activation_checkpointing: bool = False


def build_demo() -> tuple[torch.optim.Optimizer, object | None]:
    model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.LayerNorm(64))
    args = _DemoArgs()
    # Pass optimizers=make_trl_zipsr_optimizer(model, args) to GRPOTrainer / SFTTrainer.
    return make_trl_zipsr_optimizer(model, args, preset="llm_rlvr", use_triton=False)


if __name__ == "__main__":
    opt, _sched = build_demo()
    print(f"Initialized {type(opt).__name__} with {len(opt.param_groups)} param group(s).")
