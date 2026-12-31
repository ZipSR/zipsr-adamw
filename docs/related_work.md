# Related Work & Positioning

All comparisons below are strictly clean-room, grounded in public arXiv preprints, PyPI metadata, official documentation, and permissive (`Apache-2.0` / `BSD-3-Clause` / `MIT`) repositories. Zero third-party source code is copied into `zipsr-adamw`.

## 1. Low-Bit Optimizer Compression

- **`ReAdam` (`arXiv:2612.29311`, MIT):** Compresses optimizer state only via coordinate-wise Adafactor rank-1 scales and blockless 4-bit hybrid log-linear state (`~0.50 B/p` state) while **retaining FP32/AMP master weights** (`~4.50–6.50 B/p` total; saves `5.3%` relative optimizer state vs `bitsandbytes`). No v2/masterless update exists as of `2026-12-29`.
- **`Nubank ZIP-SR` (`arXiv:2610.12444`):** Introduced preconditioner-space stochastic rounding for low-bit AdamW with `m_nf4_sr=True` on `lm_head` during the final `10%` of training.
- **`3-bit BReD` (`arXiv:2611.33951`):** Demonstrates 3-bit convergence only under **full-precision master weights**, leaving masterless BF16-SR accumulation error unresolved.
- **`AMUSE` (`arXiv:2605.22432v4`):** Schedule-Free dual-sequence interpolation with FP32 master weights and persistent average weights. Our clean-room 4-bit variant (`AMUSE-4B` Stage 1, `51M`, `2,000` steps) achieved zero kernel overhead (`-0.21%`/`+0.04%`, `3.5156`/`3.5234 B/2D-p`) but **closed negative** (`+0.057988` nats for `M_fp16safe`, `+0.096608` nats for `M_ue8m0` vs matched-schedule `M_sf_fp32`) because per-step 4-bit requantization injects random-walk diffusion into macroscopic `Z_t - Y_t`.
- **Embeddings & Low-Precision Signals:** `LPMM` (`arXiv:2309.01507`) and `SOLO` (`arXiv:2505.00347`) motivate protecting embedding rows (`row_v_int8_m` / `emb_state_fp32=True`).
- **`ZipSR-AdamW` position:** Eliminates FP32 master weights completely (`3.0625 B/p` total in `bf16_sr_noeco`, `4.0625 B/p` in `bf16_int8_kahan`) with unbiased Philox-4x32 stochastic rounding directly into BF16 weights.

## 2. Low-Precision Weights, `MXFP8` & Sub-ULP Residuals

- **`SS-HSDP` (`arXiv:2611.16467v1`):** Decouples runtime MXFP8 parameters from update parameters (`+21.7%` MFU on 128 GPUs vs FSDP2/Megatron-FSDP), while retaining high-precision update master parameters without `s4` sub-ULP residuals.
- **`ResRound` (`arXiv:2612.11732v1`):** Uses sparse BF16 **activation** residuals (SAR) and activation-aware E2M1 weight quantization (AWR) to recover `30.7%–40.0%` of TE-NVFP4 late-training loss gaps; retains FP32 master weights.
- **`ECO` (`arXiv:2601.22101v1`):** Feeds quantization error back into momentum for `0 B/p` masterless FP8/INT4 training, without `2D 32×32` co-located `s4` residuals or Blackwell `MXFP8` `440.0` `0x7F`-NaN guards.
- **Standard pipelines (`TorchAO`, `TransformerEngine`, `Olmo-core` `arXiv:2611.18956v1`, `Quartet II` `arXiv:2601.22813v2`, `UE5M3 FP4` `arXiv:2609.02846v1`):** Standardize `FSDP2` unswizzled FP8/MXFP8 `AllGather` + Blackwell `tcgen05`/`cuBLASLt` 5D Swizzle, typically maintaining FP32 master weights and per-step FP8 weight shadow buffers.
- **`ZipSR` `Split-MXFP8` position:** Stores persistent isotropic `2D 32×32` `E4M3 + UE8M0 + s4` (`1.5 B/p` weights total, zero FP32 master, zero FP8 forward shadow), derives `128×4` 5D swizzled metadata views on the fly (`3.125%`), caps at `440.0` to reject `0x7F` NaN, and applies right-shifted Philox-SR on exponent flips.

## 3. WSD Annealing & Warm-Tail Precision Escalation

- **WSD schedules:** `MiniCPM` (`arXiv:2404.06395`), `Hägele et al.` (`arXiv:2405.18392`), `River Valley WSD` (`arXiv:2410.05192`), and `WSM` (`arXiv:2507.17634`).
- **Static schedule switching (prior art):** NVIDIA `NVFP4 Pretraining` (`arXiv:2509.25149v2`, App. D) switches forward GEMMs to BF16 at a **fixed final `18%`** (`8.2T / 10T` tokens); `Chmiel et al.` (`arXiv:2505.19115v2`) switches backward precision late in training; `TetraJet-v2` (`arXiv:2510.27527v4`, `2026-12-27`) trains full-linear `NVFP4` (`<= 370M`, `212B` tokens; `-51.3%` BF16 gap, `1.67×` vs FP8) using **FP32 master weights** for `OsciReset` (Sec `3.3`) and statically switches to `FP6×FP4` for the final `~60B` tokens (Sec `5.4`); `ologan/sleek-experiments` switches to `INT8 Kahan` at a **fixed `85%`** cooldown point. Whereas `TetraJet-v2` requires FP32 master weights and a hardcoded token cutoff, `zipsr-adamw v0.3.0` eliminates FP32 master weights and dynamically triggers `Split-MXFP8 s4`/Kahan warm-tail protection via zero-host-sync `E[|Delta_w| / ULP_BF16]` telemetry.
- **BF16 precision floors:** `arXiv:2609.32060v1`, `arXiv:2610.07853v3`, and `arXiv:2611.13545v1` analyze depth/LR-driven BF16 RTN stalling.
- **`ZipSR` position:** Rather than claiming a fixed step-percentage switch, `WarmTailEscalationLatch` (`core/warm_tail.py`) triggers escalation dynamically via zero-host-sync `E[|Delta_w| / ULP_BF16]` telemetry with a one-way monotonic hysteresis latch (`M >= 16`) and spike circuit breaker, targeting `<= +0.003 nats` vs baseline.

## 4. Distributed Elasticity, HSDP Drift & MoE Determinism

- **MoE routing sensitivity (`arXiv:2612.01222v2`):** Shows that a 1-ULP shift from changed global L2 reduction order during expert migration in `Qwen3-30B-A3B` causes `89.8%` of tokens across `48` layers to reroute. `distributed/dcp_block128.py` addresses this via topology-independent row-tile FP64 L2 clipping (`ordered_l2_clip_grad_norm`) alongside `global_logical_elem_offset // 128` Philox counters and `expert_steps[E]` lazy bias state.
- **Elastic resharding & collectives:** `Olmo-core` (`arXiv:2611.18956v1`) and `NCCL M2N` (`arXiv:2610.07516v1`) handle general FP32/standard `DTensor` resharding; neither combines packed 4-bit Block-128 `DTensor`, `expert_steps[E]`, `HostPolyakEMA`, and topology-invariant Philox counters for `N → N-k` DCP recovery.
- **`DeepSpeed ZeRO-3` (`>= v0.20.2`) & masterless sharded optimization (`R2 Part B` & `H3b`):** Native `ZeRO-3 BF16` retains a `16–18 B/p` FP32 master copy/gradient layout that forces CPU offload on `Qwen2.5-32B@4×80G` (`122.05–137.31 GiB/GPU` static lower bound) and `70B@8×80G` (`131.42–147.84 GiB/GPU`). Zero-fork `ZipSR-ZeRO3` (`aliased_fp32_sub_groups` zero-copy aliasing, `fp32_master_bytes == 0`, `3.0626–3.0631 B/p`, `ROCm DS_BUILD_OPS=0` `jit_compile_count=0`) is now silicon-verified on `R2 Part B` (`4×A100 80GB`: `32B` zero offload at `63.4561 < 79.25 GiB` w/ `grad_accum_dtype="bf16"`; **`KS-Z3-PERF=TRIGGERED_MEMORY_UNLOCK_ONLY`**, `1.5B` `1.2146×` step overhead) and `H3b` (`MI300X 192GB`: `14B fp32` `144.9733 GiB` / `32B bf16` `179.6841 < 191.69 GiB`). `70B@8×80G` remains **`ESTIMATE_PENDING_SILICON`**.
- **Stochastic-rounding replica drift:** `Ozkara et al.` (`arXiv:2502.20566v1`) preventively forks shared RNG state before training, without periodic cross-replica checksums or automatic Rank-0 resync when non-associative collectives introduce tiny rounding differences. `BitExact LLM` (`arXiv:2612.14014v1`) targets deterministic BF16 inference receipts. `HSDPReplicaHashGuard` (`distributed/hsdp_resync.py`) closes the masterless training self-healing loop.

## 5. Spectral & Orthogonal Optimizers

- **`Dion` (`arXiv:2504.05295v3`), `Dion2` (`arXiv:2512.16928v1`), `Orth-Dion` (`arXiv:2605.16341v1`):** High-precision low-rank orthonormalized updates; naive 8-bit compression collapses Dion (re-verified independently in `ologan/sleek-experiments`), motivating decoupled `(P, R)` + orthogonal residual state.
- **`CompleteP-Muon` (`arXiv:2612.32809v1`), `Complete Scion` (`arXiv:2611.15291v1`), `ASM` (`arXiv:2612.34357v1`), `Hyperball` (`arXiv:2606.16899v2`):** All assume **FP32 master weights**; `ZipSR` studies angular-step stabilization (`ASM`) and cross-width transfer under masterless 4-bit/INT8 state and BF16-SR ULP floors.
- **`HOLON` (`arXiv:2612.42618v1`):** High-precision master-weight `12`-GEMM polar projection with uphill cosine damping, evaluated only on `10M`/`99M` T4 FP16 runs; includes no low-bit momentum quantization and no masterless support.
- **Basis-rotated preconditioned optimizers (`SOAP` `arXiv:2409.11321`, `ARO` `arXiv:2602.09006`, `BATH` technical blog `2026-12-18`, `MIT`):** Choose orthogonal matrix bases via curvature eigenvectors (`SOAP`), first-order alignment (`ARO`), or a joint alignment-curvature criterion (`BATH-Lion`, reporting `21%–31%` token savings over AdamW at `134M–1B` with FP32 Kronecker statistics/bases and replicated or whole-matrix `ZeRO-1` state); these basis-selection methods are orthogonal to `zipsr-adamw`'s masterless `BF16-SR`/`Split-MXFP8` parameter residency, 4-bit compressed optimizer state, and `FSDP2`/`ZeRO-3` sharding.

```bibtex
@misc{ge2026bath,
  author = {Yuze Ge and Kang An and Yuxing Liu and Shiqian Ma and Tong Zhang and Jiaxiang Li},
  title  = {{BATH}: A Better Basis for Descent},
  year   = {2026},
  url    = {https://infinity-stars.github.io/blogs/BATH}
}

@inproceedings{vyas2025soap,
  author    = {Nikhil Vyas and Depen Morwani and Rosie Zhao and Mujin Kwun and Itai Shapira and David Brandfonbrener and Lucas Janson and Sham Kakade},
  title     = {{SOAP}: Improving and Stabilizing Shampoo using Adam},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2409.11321},
  archivePrefix = {arXiv}
}

@misc{gong2026aro,
  author        = {Wenbo Gong and Javier Zazo and Qijun Luo and Sebastian Nowozin},
  title         = {{ARO}: A New Lens On Matrix Optimization For Large Models},
  year          = {2026},
  eprint        = {2602.09006},
  archivePrefix = {arXiv}
}
```

## 6. Sparse Asynchronous RLVR Weight Synchronization

- **`PULSE` (`PULSESync`, `arXiv:2602.03839v2`, Miahi & Belilovsky, `CC BY 4.0`, initial `2026-02-03`, `v2 2026-05-19`) & `SparseRL-Sync` (`arXiv:2605.07330v1`):** Prior art establishing that `~99%` of low-LR RL Adam updates fall below BF16 RTN rounding thresholds (`> 100×` WAN patch compression via `delta + zstd-1` with bitwise reconstruction). Explicit `PULSE` boundaries (Sec. 3, App. D, App. H.3): depends on **FP32 master weights + pinned CPU RAM prior-weight snapshots** (`~1.1×` model memory overhead), relies on RTN stickiness rather than masterless stochastic-rounding `carry-flip` emission, and treats FP8/MXFP4 sparsity as first-order theoretical analysis rather than an end-to-end quantized rollout sync implementation.
- **`vime v0.4.0` `Sparse NCCL` (`vllm-project/vime`, `Apache-2.0`, `2026-12-29`) & `RL-Kernel` (`Apache-2.0`):** External-diff Megatron-side synchronization (`SparseNCCLTrainerWeightTransferEngine`) comparing against a local shard snapshot through a TP-scaling dense scratch buffer to send changed coordinates and values (vendor-reported `Qwen3-30B-A3B`: `56.87 → 0.38 GiB` / `-99.33%` payload, `31.63 → 12.58 s` / `-60.2%` sync latency; `Qwen3.5-35B-A3B` async rollout: `451.65 → 383.24 s`, `+19.22%` throughput). Explicit `delta-weight-sync.md` boundaries: requires maintaining prior weight snapshots and TP-scaling dense scratch buffers, supports **unquantized floating-point weights only** (no quantized FP8/MXFP8/NVFP4 rollout sync, `PP=1` only, EPLB disabled), and lacks independent third-party replication. `vime` `Weight Checker` verifies initial full-sync checksums while `RL-Kernel` targets same-precision batch-invariant operators rather than cross-precision stochastic-rounding error bounds.
- **`ULPack` (`arXiv:2610.14184v2`):** Reference-conditioned lossless codec for stored checkpoint trajectories (`29.8%` smaller).
- **Low-precision RLVR sync (`2026`):** `End-to-End MXFP8 RL on Blackwell` (`arXiv:2610.34915v1`, `-10.7%` MoE step / `-24%` generation, surfacing `7` hardware sync bugs), `Draw Once` (`arXiv:2611.39082v1`, coupled SR reducing export delta `266×`, `+11.1` to `+19.4 pp`), `SR Enables End-to-End Low-Precision Async RL` (`arXiv:2612.18291v1`, `2.75×` smaller sampler weights), and `Unison` (`arXiv:2612.18092v1`, CXL shared-memory sync, `4.0×–5.2×` full / `7.8×–109×` sparse speedup), alongside `MoonshotAI/checkpoint-engine` / `NIXL` / `Mooncake`.
- **`ZipSR` position (anchored beyond prior BF16 sparse-sync work, making no priority claim on generic sparse BF16 RL sync):** Differentiation is anchored strictly on three mechanisms absent from both `PULSE` and `vime v0.4.0`: **(a) zero FP32 master + zero prior-weight snapshot online kernel `carry-flip` emission** (`EPILOGUE_DIRTY_XOR_DELTA = 4`, `0 B/p` `W_old` buffer, emitting dirty updates directly in-register during the fused masterless optimizer step); **(b) quantized `Split-MXFP8` dirty-block rollout reload** (`PLUS-4a`, `1× RX 7800 XT gfx1101`, `1024/1024` steps, `nonfinite=0`, **`0 B` shadow-vs-infer mismatch**, `COO 2.7512×` / `bitmask 5.0294×` vs dense linear `vec32`, `peak_resv=5.3945 GiB`; simulated `finish_weight_update` boundary, `P4_C_bf16_sr_eager_ctrl` ratified control); and **(c) `numdiff-kit` cross-precision error-budget auditing** (low-bit SR drift, sub-ULP statistics, and cross-precision incremental error bounds). The merged **`v0.3.0-miles`** plugin (`54afad4bc686`, `integrations/miles/`) operationalizes these bridges for `radixark/miles` + `sglang` (projected `+35.7–40.8 GiB/GPU` KV-cache savings marked **`ESTIMATE_PENDING_SILICON`**).

## 7. Commercial & Ecosystem Public Disclosures

- **Ironwick Labs `Apex 2.0` (public results page, `2026-12-26`):** Closed-source commercial CUDA wheel requiring a mutual NDA for a 14-day Ed25519 trial key, with no source code, technical paper, or independent replication. On `4× H100 SXM` `Qwen2.5-14B` FSDP2 SFT (`1,000` steps, single seed), Apex `2.0` cuts peak allocated VRAM `-51.2%` (`16.84` vs `34.49 GiB/GPU`; opt state `7.78` vs `55.02 GiB`, `-85.9%`) at **`1.41×` slower step time** (`1,017.5` vs `723.2 ms`, `6,480` vs `8,930 tok/s`, `-27.4%`) and **`+0.0072` nats worse val loss** (`0.8937` vs `0.8864`, different LR `5e-6` vs `2e-5`); on `32B` (`60` steps) it is **`1.71×` slower** (`2,332.6` vs `1,360.5 ms`, `-41.7%` throughput) and `+0.0264` nats worse (`1.8382` vs `1.8118`).
- **Ologan `Sleek` (`ologan-sleek>=0.2.3` & `v0.3.0`, `BSD-3-Clause` unchanged):** Zero-PyTorch CuTe DSL `4.9` AOT runtime (`5.45 MB` wheel) for single-GPU NVIDIA Blackwell (`https://ologan.com/sleek/`, `https://github.com/ologan/sleek-experiments`). Skip yanked `0.2.2` (`apache-tvm-ffi==0.1.14.post1`, keeping `apache-tvm-ffi>=0.1.16,<0.2`) and never install unrelated PyPI `sleek==0.0.1`. Trilogy benchmarks come from `ologan/sleek-experiments@ecbf7f6e` (`Sleek v0.2.3` stack); `Sleek v0.3.0` (`5364920ae78f`) adaptation lives at `ologan/sleek-experiments@c2fa78e71d69` (`sleek.ptx.NativeKernel` path migration; zero `zipsr-adamw` plugin-bridge ABI changes). Note that `ologan-sleek==0.3.0` strictly pins `nvidia-cutlass-dsl[cu13]==4.9.1`, requiring a CUDA `13`-compatible environment or isolated venv. See the `Ecosystem & Independent Verification` section in `README.md` for strict stack-separation boundaries (single-GPU zero-PyTorch prototypes without multi-GPU FSDP2/HSDP/DCP).
