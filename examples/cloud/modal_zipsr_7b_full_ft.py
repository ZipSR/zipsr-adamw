# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
# STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD
# SDK_VERSION: modal==1.7.1
# PROVIDER: Modal
"""Serverless Modal (`modal==1.7.1`, Python 3.11+) template for 7B ZipSR-AdamW full fine-tuning.

This template is drafted strictly against the public `modal==1.7.1` SDK (`modal.App`,
`modal.Volume.from_name`, `Image.add_local_file`, `python_version="3.11"`). Live cloud execution
and performance measurements are intentionally deferred until an operator provisions a Modal account.
"""
from __future__ import annotations

import modal

app = modal.App("zipsr-7b-full-ft")
ckpt_volume = modal.Volume.from_name("zipsr-ckpts", create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.4", "zipsr-adamw[hf,triton]")
    .add_local_file(
        "examples/recipes/zipsr_fullft_7b.yaml",
        remote_path="/root/zipsr_fullft_7b.yaml",
        copy=False,
    )
)


@app.function(
    gpu="A100-80GB",
    image=train_image,
    volumes={"/ckpts": ckpt_volume},
    timeout=3600,
)
def run_zipsr_full_ft(model_id: str = "Qwen/Qwen2.5-7B", lr: float = 2e-5) -> dict[str, object]:
    """Entry point executed remotely inside Modal when invoked via `modal run`."""
    import torch
    from zipsr_adamw import ZipSRAdamW

    assert torch.cuda.is_available(), "CUDA GPU required inside Modal container."
    return {
        "status": "READY_FOR_USER_TRAINING_LOOP",
        "model_id": model_id,
        "lr": float(lr),
        "optimizer": ZipSRAdamW.__name__,
        "checkpoint_dir": "/ckpts",
        "config_path": "/root/zipsr_fullft_7b.yaml",
    }


@app.local_entrypoint()
def main(model_id: str = "Qwen/Qwen2.5-7B") -> None:
    result = run_zipsr_full_ft.remote(model_id=model_id)
    print(result)
