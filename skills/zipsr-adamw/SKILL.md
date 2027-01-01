---
name: zipsr-adamw
description: Configure, diagnose, benchmark, integrate, and convert weights for ZipSR-AdamW (masterless BF16 + 4-bit stochastic-rounded AdamW optimizer). Use when running zipsr doctor/plan-memory/bench, wiring auto_zipsr or HF TRL/TorchTitan/Lightning trainers, adding zero-sync telemetry callbacks, bridging Split-MXFP8 checkpoints across CUDA/ROCm/MLX/Sleek, or setting up online in-kernel carry-flip quantized rollout sync.
license: Apache-2.0
compatibility: Python >=3.10, PyTorch >=2.4, zipsr-adamw >=0.3.0 (core dependency torch>=2.4 only; optional triton, safetensors, frameworks).
metadata:
  author: A2O Labs
  version: "0.3.3"
  repository: https://github.com/a2o-labs/zipsr-adamw
  documentation: https://a2o-labs.github.io/zipsr-adamw/
---

# ZipSR-AdamW Agent Skill

Use this skill to operate `zipsr-adamw` safely across CPU, NVIDIA CUDA, AMD ROCm, Intel XPU (`docs/intel_xpu.md`), and Apple Silicon / MLX weight bridges without adding hard dependencies or leaking host paths/credentials.

## 4-Step Task Router

| Step | Command / API | Purpose | Reference |
|---|---|---|---|
| 1. Diagnose | `zipsr doctor --json` (or `--cpu-only --json`) | Probe backend (CUDA/ROCm/Intel XPU), PyTorch/Triton, guards, and CPU smoke step without initializing GPUs in CPU-only mode. | `references/cli_json_schema.md` |
| 2. Plan Memory | `zipsr plan-memory --config config.json --json` | Zero-load static weight + optimizer byte ledger (`19` keys) and tier recommendation (`resident`, `resident_emb_rowv`, `layer_pager`, `infeasible`). | `references/cli_json_schema.md` |
| 3. Integrate | `auto_zipsr(model, ...)` / `make_trl_zipsr_optimizer(model, args)` / `ZipSRTorchTitanContainer` / `ZipSRDeepSpeedOptimizer` | Protect `embed`/`norm`/`lm_head` in FP32, enforce `.train`, dual activation-checkpointing names, BF16 GradScaler guards, zero-fork `DeepSpeed >= 0.20.2` ZeRO-3 (`DS_BUILD_OPS=0` on ROCm), and zero-sync telemetry. | `references/framework_guards.md` |
| 4. Benchmark, Bridge & Skill Export | `zipsr bench --json --markdown`, `zipsr convert bridge-weights ...`, `zipsr skill --print / --export DIR` | Anti-distortion microbenchmark (`>= 100 ms` warmup, explicit `l2_flush`, 4-metric VRAM), CVE-2026-65920-sandboxed streaming weight conversion, and wheel-bundled skill export. | `references/tri_silicon_bridge.md` |

## Positioning & RL Weight-Sync Scope

- `zipsr-adamw` core dependency is strictly `torch>=2.4`.
- For RL sparse weight sync, prior works `PULSE` (`arXiv:2602.03839`) and `vime v0.4.0` (`Apache-2.0`) established sparse BF16 delta transfer using FP32 master weights or historical snapshots.
- ZipSR differentiates via **zero FP32 master copy + zero historical snapshot online in-kernel `carry-flip` emission coupled with quantized `Split-MXFP8` rollout reload** (`sync/split_mxfp8_delta.py` + `integrations/split_mxfp8_bridge.py`).

## Closed-Set `zipsr-doctor` Error Codes

| Code | Severity | Meaning & Remediation |
|---|---|---|
| `TORCH_VERSION_LOW` | `fail` | PyTorch `< 2.4`; upgrade to `>= 2.4`. |
| `TRITON_MISSING` | `warn` | Optional Triton absent; eager fallback remains active. On Linux `x86_64` CUDA install `zipsr-adamw[triton]`; keep bundled Triton on ROCm. |
| `TE_HIP_GUARD` | `info` | ROCm/HIP build detected; CUDA Blackwell/TE paths stay guarded. |
| `ROCM_CAPABILITY_GUARD` | `info` | AMD `gfx*` architecture detected; never misclassify as `sm_10x`/`sm_12x`. |
| `XPU_BACKEND_DETECTED` | `info` | Intel XPU build detected; CUDA/Blackwell and ROCm paths remain guarded. |
| `XPU_CAPABILITY_GUARD` | `info` | Intel XPU device detected; Blackwell `sm_10x`/`sm_12x` checks skipped. |
| `SM75_THROUGHPUT_NOTE` | `info` | Turing `sm_75` (T4) lacks hardware BF16 Tensor Cores and uses PCIe paging. |
| `CUDA_GRAPH_UNSAFE` | `warn` | Avoid host-sync ops or Python allocations during graph capture. |
| `GRADSCALER_BF16_CONFLICT` | `fail` | Disable `GradScaler` / `fp16` with masterless BF16 ZipSR. |
| `SMOKE_STEP_FAIL` | `fail` | Lightweight CPU `ZipSRAdamW` smoke step raised or produced non-finite weights. |

## Core Guardrails

1. Always check `schema_version == "1.0"` and `ok` when parsing `--json` stdout.
2. Never pass `commit=` to duck-typed logging sinks (`DuckLogSink` calls `target.log(payload, step=int(step))` for both `WandB` and `SwanLab` compatibility).
3. Never call `.item`, `.tolist`, `.cpu`, or `torch.cuda.synchronize` inside optimizer hot loops or CUDA Graph capture.
4. Keep `torch.load` fail-closed at `weights_only=True` unless `--allow-unsafe-pickle` is explicitly approved for trusted legacy checkpoints.
5. Reject `".."` traversal, absolute shard paths, and symlinks inside `model.safetensors.index.json` (`weight_map`) to prevent `CVE-2026-65920`.

## Reference Index

- `references/cli_json_schema.md` — Common `--json` envelope, exit codes, and `BM-DATA-CONTRACT-v1` four-metric VRAM fields.
- `references/framework_guards.md` — `auto_zipsr`, `ZipSRTelemetryCallback`, `TorchTitan` dual-era adapter, and `TRL`/`Accelerate`/`Lightning` 6 runtime guards.
- `references/tri_silicon_bridge.md` — `zipsr-convert bridge-weights` formats (`bf16-safetensors`, `mlx-safetensors`, `sleek-manifest`), `--align-mmap`, and `Split-MXFP8` rules.
