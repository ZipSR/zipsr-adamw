<p align="center">
  <img alt="ZipSR-AdamW v0.2.10 Banner" src="https://raw.githubusercontent.com/a2o-labs/zipsr-adamw/main/assets/banner.svg" width="780">
</p>

<p align="center">
  <a href="https://pypi.org/project/zipsr-adamw/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zipsr-adamw?color=2b6cb0"></a>
  <a href="https://pepy.tech/project/zipsr-adamw"><img alt="Downloads" src="https://img.shields.io/pepy/dt/zipsr-adamw?color=2f855a"></a>
  <a href="https://github.com/a2o-labs/zipsr-adamw/actions/workflows/ci-cpu.yml"><img alt="CI" src="https://github.com/a2o-labs/zipsr-adamw/actions/workflows/ci-cpu.yml/badge.svg"></a>
  <a href="https://github.com/a2o-labs/zipsr-adamw/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <a href="https://arxiv.org/abs/2612.32866v2"><img alt="arXiv:2612.32866v2" src="https://img.shields.io/badge/arXiv-2612.32866v2-b31b1b.svg"></a>
  <a href="https://colab.research.google.com/github/a2o-labs/zipsr-adamw/blob/main/examples/colab_zipsr_3b_16gb_quickstart.ipynb"><img alt="Open In Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

# ZipSR-AdamW

Drop-in masterless 4-bit AdamW (`3.0625 B/p` on 2D layers, pure Python + Triton, zero C++ build) across CUDA, Blackwell, and ROCm.
Companions: [zipsr-mlx](https://github.com/a2o-labs/zipsr-mlx) (Apple Silicon Metal) · [zipsr-silicon](https://github.com/a2o-labs/zipsr-silicon) (FPGA / ASIC RTL).

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [VRAM Calculator](https://a2o-labs.github.io/zipsr-adamw/calculator/) · [Changelog](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md)

<p align="center">
  <img alt="ZipSR-AdamW v0.2.10 Core Architecture and Benchmark" src="https://raw.githubusercontent.com/a2o-labs/zipsr-adamw/main/assets/hero-mechanism.svg" width="840">
</p>

## Quickstart

```bash
pip install zipsr-adamw                 # Core (PyTorch >= 2.4, zero C++ / numpy)
pip install "zipsr-adamw[triton]"       # Linux x86_64 CUDA ONLY (keep pytorch-triton-rocm on ROCm; bundled Triton on aarch64)
```

```python
from zipsr_adamw import build_zipsr_adamw

optimizer = build_zipsr_adamw(model, mode="bf16_sr_noeco", lr=3e-4, weight_decay=0.1).optimizer
# Or RLVR preset (row-FP32 v + INT8 m embeddings): build_zipsr_adamw(model, preset="rlvr", lr=5e-6)
```

> **Typed Config & `profile=` API (`v0.2.9`)**: Configure via `5` modality profiles — `llm_pretrain`, `llm_sft`, `vla_continuous`, `rlvr_colocated`, and `moe_sparse` — e.g. `build_zipsr_adamw(model, profile="llm_pretrain", lr=3e-4)`, or typed `PrecisionConfig` / `KernelConfig` / `MoEConfig` objects (all legacy kwargs stay supported until `v0.4`, including opt-in `cautious_max_scale=4.0` for sparse/RL/noisy fine-tuning and `fp32_island_cautious`). Global PRNG default stays **`Keep-7-Default`** (`philox_rounds=7`; `philox_rounds=5` fails strict avalanche by `+43.02` sigma on `w3` low bits).

> **ROCm / Intel XPU**: On ROCm, keep the Triton wheel bundled with ROCm PyTorch (upstream MIOpen BF16 `Conv1d` limitations apply outside ZipSR's optimizer kernels). On Intel XPU (`torch>=2.10+xpu`), install `triton-xpu` from the PyTorch `/whl/xpu` index.

> **Known Boundaries & Opt-In Guards**:
> - **MXFP8 Width (`D >= 2048`)**: `attach_te_fp8_epilogue` / `attach_torchao_fp8_epilogue` emit one `UserWarning` per `attach_*` call when `mxfp8_*` targets any 2D weight with `min(shape) < 2048` (silence with `warn_small_dim=False`); standalone quantization overhead often exceeds Tensor Core gains below `D=2048`.
> - **Blackwell B200 Dual-Track**: Verified `sm_100` defaults stay `num_warps=1, num_stages=1`. For sweeping alongside `ZIPSR_KERNEL_BACKEND=sleek`, override via positive-integer env vars `ZIPSR_TRITON_NUM_WARPS` (power of 2), `ZIPSR_TRITON_NUM_STAGES`, and `ZIPSR_TRITON_BPP` (overrides both `blocks_per_program` and `blocks_per_program_mt`).
> - **Adaptive NVMe FDP IO Alignment**: `ZipSRIOUringFDPStorageWriter` / `Reader` accept `io_alignment_bytes` (`4096` default, `16384` / `32768` IU, or `"auto"` sysfs probe) and persist it in pure-JSON `.metadata` so readers auto-match writers (without downgrading `"auto"` below the local device alignment).
> - **NaN/Inf Circuit Breaker**: Eager (non-capturable) `ZipSRAdamW.step()` training can attach `NonFiniteGradGuard` via `zipsr_adamw.runtime.attach_nonfinite_grad_guard(optimizer, zero_poisoned_grads=False, max_consecutive_skips=None)` to skip updates with zero weight/state/step mutation on non-finite grads or scalar loss. For `step_in_backward=True` (non-FSDP2), opt in explicitly with `step_in_backward_mode="per_tensor"` (irreversible on earlier layers without ZDR2; hard-rejects `GradScaler` and `FSDP2StepInBackwardController`).

## Benchmarks

Core comparison across persistent 2D footprint (`B/p`) and historical verified GPU runs (`v0.1.1` through `v0.2.9`; defaults unchanged with `DEFAULT_PHILOX_ROUNDS=7` and `cold_wd_policy="lazy_exact"`):

| Optimizer | 2D Persistent `B/p` | A100 1.5B (VRAM / Step) | A100 3.5B (VRAM / Step) | OLMoE 6.92B (A100) | RX 7800 XT ROCm 6.4 (`124M`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FP32 AdamW (fused)` | `12.0000` | — | — | OOM | `9.05 ms` / `1.86 GiB` |
| `torchao 4-bit` | `3.0635` (bf16_sr) / `5.0+` (fp32) | `8.146 GiB` / `1.00×` | `18.449 GiB` / `1.00×` | — | — |
| **`ZipSR-AdamW`** | **`3.0625`** | **`6.678 GiB` / `6.49×`** | **`16.247 GiB` / `3.29×`** | **`33.51` (res.) / `26.81 GiB` (paged)** | **`3.59 ms` (`2.52×`) / `0.75 GiB` / `0` spills** |

*A100 `1.5B`/`3.5B` speedups are isolated `opt.step()` microbenchmarks vs `torchao.optim.AdamW4bit(bf16_stochastic_round=True)` (`1.00×` baseline); conservative in-loop `124M` speedup is `2.24×` (see [`pytorch_ao_rfc.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/upstream_prs/pytorch_ao_rfc.md)).*

| Supplemental Anchor | Baseline / Comparator | ZipSR / Variant | Key Delta & Hardware Scope |
| :--- | :---: | :---: | :--- |
| **A100 `124M` 4k WSD** (`HostPolyakEMA`, `0 B` GPU) | FP32 LAMBADA `115.23` / FineWeb `3.5221` | `113.94` PPL (`+16` hits) / `3.5151` (`kahan raw`) | `-1.29` PPL, `-3.60 GiB` VRAM ([`bench_gpt2_124m_wsd_4k.py`](https://github.com/a2o-labs/zipsr-adamw/blob/main/benchmarks/bench_gpt2_124m_wsd_4k.py)) |
| **A100 `Qwen3.5-0.8B-Base` 400-step WSD** (`PASS_PARITY_QWEN35`, `10/10` pass) | FP32 LAMBADA `12.9684` / WT-103 `14.4620` / FineWeb `2.621584` / `71.5522 GiB` | `P2A-C1 swa_full_fp32` `12.5715` / `14.3287` / `2.622696` / `66.4816 GiB` (raw `12.6883`/`14.3221`, `12.7177`/`14.3269`) | `-0.3969` (`-3.06%`, `2,572` vs `2,527` hits), `+0.001112` FW, `-5.0706 GiB` peak alloc, `0` non-finite |
| **A100 `Qwen3.5-4B-Base` Preflight** (`grad_ckpt=True`) | FP32 OOM (`mbs=4`, `77.041 GiB`) / `77.920 GiB` resv (`mbs=2`, `3,106.4 tok/s`) | `bf16_sr_noeco` `50.947 GiB` resv (`mbs=4`, `3,767.4 tok/s`) | `-26.973 GiB` resv, `+21.28%` throughput (FP32 exceeded `76.5 GiB` cap) |
| **Modal B200 `67.11M` Dual-Track** (`128 MB` L2 flush) | `torch_fused_adamw_fp32` `309.28 us` | `sleek_zipsr_v4_hw` `202.72 us` / `v4_sw` `206.82 us` / `official_zipsr` `489.47 us` | `cvt.rs.bf16x2.f32` is `4.10 us` (`2.0%`), `sm_100a`/`sm_103a` only (unsupported on `sm_120a`) |

On **NVIDIA RTX PRO 6000 Blackwell** (`Gemma-4-E2B-it` GRPO, `seed=42`, `GSM8K dev_100` base `64%`), `preset="rlvr"` reaches **`85%`** (vs `89%` FP32, `74%` BF16 RTN; 2-seed mean parity `85.5%` vs `85.5%`) at **`6.252` vs `34.486 GiB`** optimizer state (`5.52×` smaller) and **`48.39` vs `89.79 ms`** (`1.86×` faster).

<details>
<summary><b>4 Key Capabilities (Async RL Delta · NVMe FDP · HostPolyakEMA · Formal & Plugin ABI)</b></summary>

1. **Zero-`W_old` Async RL Sparse Delta (`EPILOGUE=4`)**: Single-pass dirty/XOR emission inside both `Single` and `MultiTensor` Triton shells (`zstd -1` XOR ratio `0.35–0.48` on `Single`; MT GPU `0`-spill verification deferred to `v0.3.0`), aligned with vLLM `v0.35.0` & SGLang `v1.0.1` (`__zipsr_idx` / `__zipsr_val_xor` / `__zipsr_val_ow`).
2. **`io_uring O_DIRECT` / NVMe FDP DCP**: Pure-Python Linux `x86_64` and ARM64 3-tier safety (`liburing-ffi.so.2` → `libatomic.so.1` → `pwrite_odirect`), pure-JSON `.metadata` (zero `pickle`), `8.617×` vs FP32 POSIX on `x86_64` NVMe (`ext4`, Linux `6.18.37`; live `aarch64` hardware verification deferred to `v0.3.0`), one-click `AsyncZipSRCheckpointAdapter(storage_backend="iouring_fdp")`.
3. **`0 B` GPU VRAM Tail-Averaging & RLVR Memory**: `HostPolyakEMA` (`polyak_window`, `0 B` GPU VRAM: `113.94` vs `115.23` LAMBADA PPL, `+16` hits, `−3.60 GiB` VRAM on A100 `124M 4k` WSD [`bench_gpt2_124m_wsd_4k.py`](https://github.com/a2o-labs/zipsr-adamw/blob/main/benchmarks/bench_gpt2_124m_wsd_4k.py); raw `bf16_int8_kahan` cooldown hits `3.5151` vs `3.5221` FineWeb val & `50.14` vs `51.28` WT-103 PPL; prior Cosine `-5.38` PPL on `124M`), `HostAnchorW0` + `WiSE-FT`, `emb_state_mode="row_v_int8_m"` (`1.032 B/p` opt state), and zero-graph-break `chunked_linear_cross_entropy`.
4. **Formal Verification, Blackwell Fusion & Plugin ABI**: `12/12` TLC TLA+ checks, capturable MT CUDA Graph fusion (`704 → 2` launches, `2.974×` on RX 7800 XT), and opt-in `kernel_backend` / `ZIPSR_KERNEL_BACKEND` plugin dispatch compatible with **`ologan-sleek>=0.2.3`** (skipping yanked `0.2.2` / `apache-tvm-ffi==0.1.14.post1`; live Blackwell joint run deferred to `v0.3.0`; do **not** install unrelated PyPI package `sleek==0.0.1`).

</details>

## Independent Third-Party Blackwell Replications (`ologan/sleek-experiments`)

> **Provenance & Stack Separation:** Every number below is reproduced from the independent public repository [`ologan/sleek-experiments`](https://github.com/ologan/sleek-experiments) (`BSD-3-Clause`, zero-PyTorch Sleek 0.2.1 stack, commits `4f1dadedc1f3` and `5d238c144552`). These runs are **external replications**, not native `a2o-labs/zipsr-adamw` PyTorch/Triton benchmarks. If installing the optional Sleek backend plugin, pin **`ologan-sleek>=0.2.3`** (version 0.2.2 fails fresh installs because `apache-tvm-ffi==0.1.14.post1` was yanked on PyPI; 0.2.3 pins `apache-tvm-ffi>=0.1.16,<0.2`).

### 1. Single-Card 16 GiB Scaling & Modal B200 Check (`r116`, commit `4f1dadedc1f3`)

Measured on RTX 5070 Ti (15.526 GiB, `sm_120a`, Sleek 0.2.1, `mxfp8_hybrid`):

| Model / Arm | Cautious-2D | Opt State (GiB / Compression) | Accounted / Driver Peak (GiB) | Throughput (tok/s) & Wall | FineWeb Val (raw FP32 / Tail-50% SWA / BF16 Cast) |
| :--- | :---: | ---: | ---: | ---: | :--- |
| 355M A0 (vanilla FP32 AdamW, 600 steps) | Off | 3.966 (1.000x) | 8.634 / 9.631 | 29,673.2 / 1,414.68 s | 5.765074 / 5.767985 (+0.002911) / 5.767975 (-0.000010) |
| 355M A1 (`bf16_sr_noeco`, 600 steps) | On | 0.889 (4.463x) | 5.556 / 6.535 (-3.096) | 29,616.2 (0.998x) / 1,404.52 s | 5.610231 (-0.154843) / 5.614848 (+0.004617) / 5.614824 (-0.000023) |
| 355M A2 (`bf16_int8_kahan`, 600 steps) | On | 1.170 (3.390x) | 5.837 / 6.818 (-2.813) | 29,332.1 (0.989x) / 1,409.48 s | 5.600117 (-0.164957 vs A0; -0.010114 vs A1) / 5.604469 (+0.004351) / 5.604352 (-0.000116) |
| 774M active (60 steps, 1.97M tok) | On | 1.439 (6.011x) | 10.476 / 11.477 (FP32 17.688 OOM) | 18,483.0 / 173.43 s | 11.106301 -> 7.529408 (0-bit parity, 2,310 nodes) |
| 1.0B active (985.4M, 40 steps, 655.4K tok) | On | 1.782 (6.179x) | 13.176 / 14.164 (FP32 22.407 OOM) | 14,783.5 / 116.35 s | 11.070128 -> 7.822145 (0-bit parity, 2,050 nodes) |

Additional `r116` findings:
- **Modal B200 (`sm_100a`, 178.36 GiB HBM3e):** Cold-L2 (128 MiB flush) **isolated optimizer kernel** speedup of `zipsr_sr` (`cvt.rs.bf16x2.f32`) over FP32 AdamW scales from **1.013x** (124M, 0.7783 vs 0.7885 ms) to **1.025x** (355M, 2.1351 vs 2.1883 ms) and **1.026x** (774M, 4.5943 vs 4.7140 ms; 1.0B, 5.8020 vs 5.9531 ms). End-to-end single-graph BF16 trainer step ratios stay near parity (**0.983x–1.009x**: 124M 1.009x, 355M 0.983x, 774M 1.004x, 1.0B 0.994x). At 1.0B, HBM3e usage drops by **9.231 GiB accounted** (30.137 -> 20.906 GiB) / **9.250 GiB driver peak** (30.904 -> 21.654 GiB), with **6.179x** optimizer-state compression.
- **Looped H-Net (`looped-hnet-smol`, `scale60m` S1, 56.42M params):** Optimizer state shrinks to 93.81 MiB (6.883x vs same-size FP32 645.73 MiB; 26.244x vs dense 215M FP32 2,461.91 MiB), saving 551.92 MiB total VRAM (3,405.82 vs 3,957.74 MiB).

### 2. Compute-Layer 2D 16x16 NVFP4 + Persistent BF16 ZipSR (`r119`, commit `5d238c144552`)

`r119` pairs 2D 16x16 NVFP4 **forward/backward GEMM compute** with persistent **BF16** weights (2.002 B/stored_p; ~3.0625 B/p trunk with 4-bit ZipSR states):

| Scale / Arm | ms/step | tok/s | vs BF16 | Peak VRAM (MiB) | Param / Opt State (MiB) | Graph Nodes (0-bit Parity) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 124M `bf16_adamw` | 427.577 | 76,636.5 | 1.00x | 5,889.16 | 237.65 / 1,424.53 | 1,902 (PASS) |
| 124M `mxfp8_hybrid_zipsr_sr` | 347.024 | 94,425.8 | 1.23x | 5,169.83 | 237.65 / 538.12 | 2,224 (PASS) |
| 124M `nvfp4_hybrid_zipsr_sr` | 341.475 | 95,960.1 | 1.25x | 5,062.26 | 237.65 / 538.12 | 3,824 (PASS) |
| 124M `nvfp4_full_zipsr_sr` | 298.961 | 109,606.3 | 1.43x | 5,077.45 | 237.65 / 538.12 | 4,784 (PASS) |
| 355M `bf16_adamw` | 676.860 | 24,205.9 | 1.00x | 8,056.18 | 677.48 / 4,061.21 | 4,990 (PASS) |
| 355M `mxfp8_hybrid_zipsr_sr` | 458.360 | 35,744.8 | 1.48x | 5,437.09 | 677.48 / 909.96 | 5,872 (PASS) |
| 355M `nvfp4_hybrid_zipsr_sr` | 438.083 | 37,399.3 | 1.55x | 4,927.47 | 677.48 / 909.96 | 12,192 (PASS) |
| 355M `nvfp4_full_zipsr_sr` | 392.245 | 41,769.8 | 1.726x | 4,927.47 (-38.84%) | 677.48 / 909.96 | 13,632 (PASS) |

### Attribution Boundaries (Read Before Citing)

1. **Cautious-2D confounder:** `r116` 355M A1/A2 and all 5 `r119` 124M ZipSR arms enabled `cautious_2d_only=True`, while vanilla FP32 AdamW baselines left it off. Do not attribute the -0.154843 / -0.164957 nats gap to pure 4-bit compression; the controlled precision comparison in `r116` is **A2 vs A1 (-0.010114 nats raw / -0.010379 nats SWA)**, and in `r119` (124M, 800 steps) compare strictly among the 5 ZipSR arms (`mxfp8_zipsr_sr` 5.488128, `nvfp4_hybrid_zipsr_kahan` 5.496821, `nvfp4_hybrid_zipsr_sr` 5.500863, `nvfp4_hybrid_no_rht_sr` 5.505251, `nvfp4_full_zipsr_sr` 5.514300; BF16 FP32-opt baseline without Cautious-2D was 5.620612).
2. **Kernel vs end-to-end speedup:** Modal B200 1.013x–1.026x covers the **isolated cold-L2 optimizer kernel** only; end-to-end single-graph BF16 step ratios are 0.983x–1.009x.
3. **`HostPolyakEMA` Tail-50% SWA:** At 0 B GPU VRAM (host RAM 2.841 GiB on A1/A2), linear `weighted_swa` did **not** outperform raw final weights on FineWeb val; it halved the SWA-vs-raw penalty from +0.008711 nats (124M uniform Polyak) down to +0.004617 (A1) / +0.004351 (A2) nats, with near-zero BF16 cast delta (-0.000010 to -0.000116 nats).
4. **Compute vs persistent precision:** `r119` NVFP4 applies strictly to forward/backward GEMM compute; persistent weights remain BF16 (2.002 B/stored_p; 355M optimizer state 2.6888 B/stored_p, combined 4.6906 B/stored_p including FP32 embeddings/norms).
5. **Horizon scope:** 355M is single-seed 600 steps (39.32M tokens); 774M (60 steps) and 1.0B (40 steps) are 16 GiB fit, FP32 OOM control, and 0-bit CUDA-Graph parity checks rather than long-horizon convergence proofs.
6. **Algorithmic Attribution (`BG-V0210-05`, clean-room zero-code-copy):** Reference concepts draw strictly on permissive upstream works (`jundot/omlx` `Apache-2.0`, `ologan/sleek` `BSD-3-Clause` `v0.2.3`, `NVIDIA-NeMo/Automodel` `Apache-2.0`, `Dao-AILab/flash-attention`, `microsoft/dion` `MIT`, `huggingface/peft` `Apache-2.0`) with zero third-party source copied into this repository.
7. **Ologan Trilogy (`Sleek v0.2.3`, [`ologan/sleek-experiments`](https://github.com/ologan/sleek-experiments) commit `ecbf7f6e`, `BSD-3-Clause`):**
   - **Part 1 (`ZipSR-AdamW` scaling):** [`zipsr-part-1-adamw-scaling`](https://ologan.com/blog/zipsr-part-1-adamw-scaling/) — `Sleek v0.2.3`, RTX 5070 Ti `355M`, `100.01M` tok, seed `42`: `noC` raw FineWeb `4.6582` vs FP32 `4.6498` (`+0.0084` nats, isolating `Cautious-2D` at `-0.0793` nats); `-4.041 GiB` refers specifically to `driver_peak_vram_gib` (accounted peak `-2.981 GiB`); `774M`/`1.0B` single-card `16 GiB` fits ran `zipsr_sr_cautious2d` only (vs isolated FP32 OOM probes). Only raw validation loss is cited (`fp32_adamw` SWA is marked `swa_valid=false` upstream).
   - **Part 2 (`ZipSR + Muon`, Joint Study with A2O Labs):** [`zipsr-part-2-muon`](https://ologan.com/blog/zipsr-part-2-muon/) — `3.008 B/2D-p` and `5/5` SHA-256 cross-stack parity; **`1.069x` covers the isolated cold-L2 optimizer kernel only** (end-to-end step ratios are `1.004x` `124M` / `1.001x` `355M`, historical `Sleek 0.2.1` receipts); `1.0B` (`13.22 GiB` accounted / `14.98 GiB` driver peak vs `19.12 GiB` planned FP32 Muon OOM) is a `20`-step residency, OOM, and `0-bit` CUDA Graph check, not long-horizon pretraining convergence.
   - **Part 3 (`ZipSR + Dion`):** [`zipsr-part-3-dion`](https://ologan.com/blog/zipsr-part-3-dion/) — `256x256` square `200`-step synthetic numeric oracle only (`rho_perp = 1.0025` `b64` / `1.0030` `b128` vs `bf16_mt` `1.0777`; all `4` coupled INT8 arms failed), GPT-2 `1.0B` `r/d=1/8` analytic memory ledger (`2.020 GiB`, `5.45x` vs FP32 AdamW), and `120/120` README-declared zero-spill Blackwell PTX cubins with `732.6–797.3 GB/s` cold-L2 BF16-I/O single-kernel microbenchmarks; no LLM pretraining convergence and no `1.0B` live-GPU fit.

## Latest Release (`v0.2.10`)

`v0.2.10` delivers Wave 1 defenses and formal verification (`8c3890b`: vLLM `StaticBufferPool` / `offload_group_size>0` fail-closed guards, `scripts/verify_triton_formal.py`, `scripts/verify_tla_trace_refinement.py`, warp-ballot zero-dirty skip + inline `ZDR2` bitmap), `Decoupled ZipSR-Dion ColNorm` (`90e6838`, `bc4a3b1`: `+0 core LOC` + step-0 foreign `*_meta` header guard), Track U1–U4 (`da1f81e..d2e17c6`: split-pass async dual-stream `MoeExpertPager` with backward prefetch, unified `float64 cum_log_wd` + `uint32 last_step[E]` lazy expert decay across AdamW/Muon/Dion, zero-load `0 B`-error static `plan_memory()` + `auto_plan=True` + `cli/plan_memory.py`, `ologan-sleek>=0.2.3` pin, `ExpertSlotSyncGuard` contract checks), PyTorch `2.4` compatibility fixes (`89b4a82`, `714508a`), `SmolLM3-3B` `LayerPagedZipSR` + `memory_planner` `3+1` fixes (`26bf831`: including cross-stream `ev_alloc.record(cur_s); st_s.wait_event(ev_alloc)` fencing, RX 7800 XT 15-step `10.9967 GiB < 11.18 GiB`), and backfills the three Ologan trilogy (`ologan/sleek-experiments@ecbf7f6e`) public blog links above. `FU-W1-NV-NOFTZ` and `Split-MXFP8` (`Pilot A`) are excluded and deferred to `v0.3.0`.

### Previous Release (`v0.2.9.1`)

`v0.2.9.1` completes the single-GPU QLoRA-killer & slimming release (`core_total_loc = 13,551 / 16,000`, `checkpatch 603 -> 231`, `76` fossil tests & `25` mocks purged): `enable_fast_full_ft` with auto `emb_rowv`, `chunked_linear_cross_entropy`, `step_in_backward`, chunked `HostAnchorW0(nf4_block128)`, `LayerPagedZipSR`, and `NonFiniteGradGuard`; streaming `16 KiB`-aligned zero-pickle `export/apply/swap_zipsr_delta` with `fp32_mod32` bit-exact `zdr2_exact` round-trips; `small_cluster_fsdp2` + `LocalStepsZDR2Wrapper`; Trainer/Axolotl/LLaMA-Factory integrations; 2D-tile `sm_90`/`sm_100`/`sm_120` Triton defaults + Wave-4 XLA; Moonlight `rms_matched` + Aurora Stage-2 op-norm `<= 1.0`; and verified RX 7800 XT `Qwen2.5-1.5B` (`9.3325 GiB`, `495.14 ms/step`, `val_loss=6.9105` vs cleanroom QLoRA NF4 `r=16` `587.43 ms/step`, `7.3888`).

### Previous Release (`v0.2.9`)

`v0.2.9` introduces `ZipSRMuon` (`ZipSRMuon = MuonWithZipSRAux`, `PUBLIC_ABI` `15` exports): 3D batched `Polar Express` (`nanochat_prebaked_1p02` default, `paper_v5_1p01_unbuffered_last`, plus optional prebaked `1.02` `smooth_knee_8bit_1p02` and `smooth_knee_6bit_1p02`; FP16 forbidden, 4-bit held), FSDP2 global-shape bucketing (`128 MiB`, `max_batch <= 16`), post-ortho `NorMuon` (`beta2 = 0.95`), fused `[SG-1]` `CWD` (`(p_f32 * o_f32) > 0.0`) with `ZDR2` default, cross-vendor `0x7FC0` canonical `NaN` bitcast parity across CPU / ROCm `gfx1101` / Apple M4 Metal `v3.1`, and `register_muon_cpu_refs` Layer-1 subtraction (`core_total_loc = 15,596 / 16,000`, `checkpatch 603`, `optim.py` `794 / 800` untouched).

### Previous Release (`v0.2.8.8`)

`v0.2.8.8` delivers Wave 1 hardening and unified brand assets: plugin `supports_cautious_max_scale` + `cautious_min_phi` passthrough with loud once-per-backend fallback warning; full `BackendProfile` architecture split (`cuda_sm80/89/90/100/120`, `cdna3`/`cdna4`, `rdna34`), exact `supports_cvt_rs_bf16x2` (`sm_100a/103a/107a` only, excluding `sm_120a`), and safe `launch_pdl` wiring (`triton#11905/#11906` GDC + env guard); `emb_rowv` 64-bit Philox `BF16-SR` writeback with strict 4-way `0-bit` cold-row early exit; XPU runtime probe, `gfx942` FNUZ (`240.0`) vs `gfx950` OCP (`448.0`) FP8 dispatch, and batched `BLOCKS_PER_CTA` dirty-block requantization; `HostAnchorW0` + `step_in_backward=True` plugin unification and zero-sync `NonFiniteGradGuard(step_in_backward_mode="per_tensor")` (hard-rejecting `GradScaler`); `EPILOGUE_MONITOR -> ZipSRTailSwitchCallback` patience triggers, `fp32_island_cautious` tristate, and one-time Apple MPS `zipsr-mlx` redirect warning; plus refreshed `assets/*.svg` and `1280x640` social preview PNG.

### Previous Release (`v0.2.8.7`)

`v0.2.8.7` completes the Linux engineering standard refactor (`docs/PUBLIC_ABI.json`, `a2o-checkpatch` ratchet `608`, unified `kernels/` and `sync/` trees, quarantined `staging/`, standalone zero-`torch` `tools/zipsr_calc`, `core_total_loc = 15,662 / 16,000`, `core_non_kernels_loc = 7,432 / 8,000`), adds reversible `WeightBranchTable` + `rollback(k)` + Layer-1 GPU signed-ULP delta coalescing (`sync/signed_delta_coalesce.py`) and in-place dirty-block MXFP8/NVFP4 incremental requantization (`sync/dirty_requant.py`), wires opt-in `cautious_max_scale` end-to-end across Dense / MoE3D / plugins / `ExpertPagedZipSR` / `DualPagedMoEHandle` / `build_zipsr_adamw` / `presets`, unifies single-instance `float16` fallback warnings with caller-accurate `stacklevel` across all four paths plus `_NULLABLE_UNSET_KEYS` conflict checks, and closes clean-room 3-perspective red-team gates (`100%` Apache-2.0 headers, `0` errors in dual `mypy` across `104` files, `0` Medium/High `Bandit`, `[tool.coverage]` PR `diff-cover` `82.50%`).

See [`RELEASE_NOTES_v0.2.8.7.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.7.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

### Previous Release (`v0.2.8.6`)

`v0.2.8.6` consolidates Wave B r2 (IEEE-754 `rint` + FTZ-safe `E8M0` `RCEIL`, `ZipSRTailSwitchCallback`, `Qwen3.5-0.8B` Phase 2A `10/10` parity sync), adaptive NVMe FDP `io_alignment_bytes` (capped at `4 MiB`), opt-in `NonFiniteGradGuard` (`dist.all_reduce(MAX)` sync + `(device, dtype)` bucketing), Blackwell `sm_100` env overrides & `D >= 2048` MXFP8 warning, abelian mod-65536 reversible RL deltas (`ZDR1`/`ZDR2`) + `zipsr-calc rl-fleet` v2, `CTRL-EPLB` `SliceGuardTable` (`zdr_layout_v3`, `12/12` TLC TLA+ checks), `ZeroDiff-Muon` `EPILOGUE=4`, and clean-room 3-perspective Red-Team hardening (`647 passed, 3 skipped, 0 failed`; `core_total_loc = 11,919 / 13,000`, `core_non_kernels_loc = 7,999 / 8,000`, `ema_engine_loc = 650`).

See [`RELEASE_NOTES_v0.2.8.6.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.6.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

### Previous Release (`v0.2.8.5`)

`v0.2.8.5` is the API & reliability de-roughening release (`core_total_loc = 11,813 / 12,200`, `core_non_kernels_loc = 7,971 / 8,000`, `NotImplementedError` sites `16 -> 7`): it adds frozen/slotted `PrecisionConfig` / `KernelConfig` / `MoEConfig` + `5` modality `profile=` presets (`Keep-7-Default` `philox_rounds=7`, `rlvr_colocated` banning `row_v_int8_m` default), fixes PyTorch `2.6` `weights_only=True` and DCP `flatten_optimizer_state_dict=True` (`param_shape` moved to `zipsr_meta["param_shapes"]`), hardens `grouping_policy` (`nn.RMSNorm`, `FSDP2` MRO unwrapping, full `diffusers` AdaLN, 2D MoE router FP32 + cautious exemption, `fp32_non_emb_2d_ratio <= 0.05` guard, Rank-0 `3`-line startup summary), adds streaming FP64 + HMT `rSVD` delta spectrum diagnostics (`rho_r`, `stable_rank`, labeled `erank_top_r` + flat-tail upper bound), adds `1x` Host RAM tail-weighted `HostPolyakEMA` (`tail_uniform` / `poly_suffix` / `inv_lr`) + Host RAM precheck, relocates `triton_delta_epilogue.py` to `runtime/kernels/`, and fixes MoE3D negative/overflow Tensor `lr` + `triton_op` `fullgraph` wrapping + `_KwMultiTensorBridge` Kahan passthrough + `lazy_exact` `state_dict()` auto-flush.

See [`RELEASE_NOTES_v0.2.8.5.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.5.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

### Previous Release (`v0.2.8.4`)

`v0.2.8.4` bundles the surgical core/EMA refactor (`394a440`: removed `_epilogue_launch.py`, relocated FP8/Target-EMA epilogue launchers to `runtime/kernels/`, stateful `ShadowAggregator` ownership shrinking `engine.py` `975 → 648` LOC, `core_total_loc = 12,134 / 13,000`), Four-Pillar features **F1–F4** (`bd1dfb3`: fail-closed MoE expert layout signature guard against `NeMo-RL #5846/#5885`, SSM/GDN/Mamba2/MoE router precision islands + `looped_tied` VLA preset, zero-scan `active_expert_mask` + `cold_wd_policy="lazy_exact"` with overflow-skip guard, and v2 `ZipSRFlatArenaKernelBackend` / safe `is_triton_pdl_safe()` ABI), and immutable `tla2tools.jar v1.7.4` CI pinning (`9/9` TLC checks). Verified on CPU (`537 passed, 3 skipped`), dual offline `mypy 2.5.0` (`101` source files), `ruff` (`189` files), and AMD RX 7800 XT ROCm `6.4` live smoke (`0` spills); live SM90+/SM100/SM120/CDNA3 silicon validation, multi-node IB/RoCE, and enterprise NVMe FDP WAF remain reserved for `v0.3.0`.

See [`RELEASE_NOTES_v0.2.8.4.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/RELEASE_NOTES_v0.2.8.4.md) and [`CHANGELOG.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/CHANGELOG.md).

## Documentation & Integrations

- **Architecture & Kernels**: [`docs/architecture.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/architecture.md) (quantization modes, Triton v3, `chunked_linear_cross_entropy`, `ZipSRState4Bit`, known limitations)
- **Related Work (`ReAdam`, `SparseRL-Sync`, WSD)**: [`docs/related_work.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/related_work.md)
- **Interactive Calculator & CLIs**: [VRAM & RL Fleet Calculator](https://a2o-labs.github.io/zipsr-adamw/calculator/) (`zipsr-calc rl-fleet`, `zipsr-convert`, `zipsr-export-delta`)
- **Framework Recipes**: [`examples/`](https://github.com/a2o-labs/zipsr-adamw/tree/main/examples) (`TRL`, `verl`, `Axolotl`, `LLaMA-Factory`, `CPUOffloadZipSR`, `MuonWithZipSRAux`) and [`docs/upstream_prs/verl_v1_pr.md`](https://github.com/a2o-labs/zipsr-adamw/blob/main/docs/upstream_prs/verl_v1_pr.md)
- **Machine-Readable Summary**: [`llms.txt`](https://github.com/a2o-labs/zipsr-adamw/blob/main/llms.txt) · **HF Benchmarks**: [lngel/zipsr-adamw-benchmarks](https://huggingface.co/datasets/lngel/zipsr-adamw-benchmarks)

## Verification

```bash
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" pytest tests/cpu/ -v
ruff check src tests examples benchmarks scripts fuzz
python benchmarks/quickstart_synthetic.py --device cpu
```

## Citation

```bibtex
@article{kyo2026zipsradamw,
  title   = {ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection, Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels},
  author  = {Kyo, Lngel},
  journal = {arXiv preprint arXiv:2612.32866},
  year    = {2026}
}
```

Licensed under [Apache-2.0](https://github.com/a2o-labs/zipsr-adamw/blob/main/LICENSE).
