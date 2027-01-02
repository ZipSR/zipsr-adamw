<!--
STATUS: SILICON_VERIFIED
RECEIPT_SHA16: a40d7f88e89d2bdc
PROVIDER: Runpod
-->
# Runpod `SECURE` Cloud Full-FT Template (`Qwen2.5-7B` + `ZipSR-AdamW`)

- **Verification Status**: `SILICON_VERIFIED` (`RECEIPT_SHA16: a40d7f88e89d2bdc`).
- **Cloud Tier Guidance**: Always provision on **Runpod `SECURE` Cloud** (`cloudType: "SECURE"`). Avoid `COMMUNITY` cloud hosts where mismatched host driver containers can fail initialization with `CUDA Error 802` (`cudaErrorSystemNotReady`).
- **Verified Silicon Envelope (`Qwen2.5-7B`, single 48 GB / 80 GB NVIDIA GPU)**:
  - Optimizer persistent state: `3.0625 B/p` (`bf16_sr_noeco`, zero FP32 master weights).
  - Measured GPU memory: `27.66 GiB` allocated / `29.94 GiB` driver-reserved peak.
  - Measured throughput: `2099.91 tok/s @2k` and `2273.68 tok/s @4k`.
  - Checkpoint footprint: `24.42 GB` (`3.74x` smaller than standard FP32-master AdamW checkpoints, written at `863.65 MB/s`).

## Files in This Bundle

1. `runpod_qwen25_7b_secure.sh` — Single-GPU `SECURE`-cloud launch script (`Qwen2.5-7B`, `chunked_ce`).
2. `runpod_template.example.json` — Declarative Runpod Pod template pinned to `"cloudType": "SECURE"`.
3. `Dockerfile.snippet` — Minimal image layer installing `zipsr-adamw` on PyTorch CUDA runtime (base image pinned by SHA-256 digest; `pip` dependencies use a `--require-hashes` lockfile template matching `.clusterfuzzlite/Dockerfile`).
