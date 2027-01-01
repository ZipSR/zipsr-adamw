# FAQ

## Why not just CPU-offload optimizer states and ignore the `16 B/p`?

Short answer: on typical cloud GPU containers, full CPU offload (`12–16 B/p`) hits **host RAM cgroup OOM walls before it even hits bandwidth limits**, and then suffers a **`60×–150×` PCIe-vs-HBM gap**, container `vCPU` / `torchrun` bottlenecks, `CUDA Graph` breaks, and RLVR PCIe contention. CPU offload *is* genuinely useful in specific regimes (very large `grad_accum`, TB-class bare-metal hosts, or `GH200`/`GB200` `NVLink-C2C`), and `ZipSR-AdamW` composes orthogonally with offload when extreme scale requires it.

Below is the four-layer accounting grounded in `2026-12-31` public **Runpod** container pricing (`runpod.io/pricing`), the Runpod blog post [`gpu-memory-math-tuning-sizing`](https://www.runpod.io/blog/gpu-memory-math-tuning-sizing), `ZeRO-Offload` (`arXiv:2101.06840`), `PagedAdamW` (`arXiv:2305.14314`), and `deepspeed/ops/adam/cpu_adam.py` (`Apache-2.0`).

---

### Layer 1: Cloud Container Host RAM cgroup OOM Wall

Standard BF16 mixed-precision AdamW requires **`16 B/p`** total state (`4 B/p` FP32 master weights + `8 B/p` Adam moments `m/v` + `2 B/p` BF16 weights + `2 B/p` BF16 gradients), or **`12 B/p`** for just the optimizer states plus FP32 master copy:

| Model size | `12 B/p` (opt + FP32 master) | `16 B/p` (full training state) |
| :--- | ---: | ---: |
| **7B** | `84 GB` | `112 GB` |
| **14B** | `168 GB` | `224 GB` |
| **32B** | `384 GB` | `512 GB` |
| **70B** | `840 GB` | `1,120 GB` |

Compare those figures against **Runpod** per-GPU container Host RAM and vCPU allocations (`2026-12-31` `runpod.io/pricing`):

| Runpod GPU SKU | GPU VRAM | Host RAM / GPU | vCPU / GPU | Hourly Price | CPU-Offload Collision (`12–16 B/p`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **RTX 4090** | `24 GB` | **`41 GB`** | **`6`** | `$0.89/hr` | **`7B` (`84–112 GB`) exceeds Host RAM by `2.05×–2.73×`** (immediate cgroup OOM). Even `2× 4090` (`82 GB` RAM) cannot hold `84 GB` + OS/pinned buffers. |
| **RTX 5090** | `32 GB` | **`35 GB`** | **`9`** | `$1.39/hr` | **`7B` exceeds Host RAM by `2.40×–3.20×`**. |
| **L40S** | `48 GB` | **`94 GB`** | `16` | `$1.09/hr` | `7B` (`84 GB` opt+master) leaves `< 10 GB` for OS, dataloader, and pinned staging; `14B` (`168–224 GB`) OOMs. |
| **A100 PCIe / SXM** | `80 GB` | **`117 / 125 GB`** | **`8 / 16`** | `$2.09 / $2.19/hr` | Single GPU OOMs on `14B` (`168–224 GB`). A100 PCIe only provides `8` vCPUs (~`4` physical cores). |
| **H100 NVL / SXM / PCIe** | `94 / 80 / 80 GB` | **`94 / 125 / 188 GB`** | `16 / 20 / 16` | `$3.19 / $4.39 / $2.89/hr` | No single H100 fits `14B` full state (`224 GB`). Even **`4× H100 SXM` (`500 GB` RAM)** cannot fit `32B` (`512 GB`) or `70B` (`1,120 GB`). |
| **H200 / B200** | `141 / 180 GB` | **`276 / 283 GB`** | `24 / 28` | `$5.29 / $8.99/hr` | **`4× H200` (`1,104 GB` RAM)** hits the cgroup OOM wall on `70B` (`1,120 GB` + system overhead). |

*Colab note:* High-RAM Colab A100/L4 instances typically allocate `53–83 GB` of Host RAM, which likewise falls below `7B`'s `84–112 GB` offload requirement.

---

### Layer 2: PCIe Bandwidth Gap, `vCPU` Limits, `CUDA Graph` Breaks & RLVR Contention

1. **`60×–150×` PCIe-vs-HBM bandwidth gap:** PCIe Gen4 x16 peaks at `31.5 GB/s` unidirectional (`~24–26 GB/s` effective pinned DMA) and PCIe Gen5 x16 peaks at `63.0 GB/s` (`~50–55 GB/s` effective), versus `3,350 GB/s` HBM3 on H100 SXM and `8,000 GB/s` HBM3e on B200 — a **`60×–150×`** gap.
   - Under `ZeRO-Offload` (`arXiv:2101.06840`), the optimal step transfers at least **`4 B/p`** across PCIe (`2 B/p` BF16 grad D2H + `2 B/p` updated BF16 weight H2D; `6 B/p` for FP32 grads). On a single GPU, `7B` (`28 GB` round-trip) takes **`~1.12 s/step`** of pure PCIe transfer on Gen4 alone. Multi-GPU nodes sharing a CPU socket / Root Complex cut per-GPU effective bandwidth further.
   - Public `2025–2026` benchmarks report **`2×–3×+`** step-time regressions for `FSDP2 CPUOffload` / `ZeRO-Offload` at typical micro-batch sizes; combining `FSDP CPUOffload` with naive `grad_accum` (missing `no_sync()`) doubles PCIe traffic. `bitsandbytes PagedAdamW` (`arXiv:2305.14314`) mitigates fragmentation OOM via paged pinned memory, but cannot bypass the PCIe round-trip wall.
2. **Container `vCPU` count & the `torchrun OMP_NUM_THREADS=1` trap:** As noted directly in `deepspeed/ops/adam/cpu_adam.py` (`Apache-2.0`):
   - Dense vectorized AVX-512/AVX2 AdamW loops do **not** gain from hyperthreading: `6–9` vCPUs (RTX 4090/5090) and `8` vCPUs (A100 PCIe) correspond to only **`~3–4` physical cores**, below the typical community guidance of `8–16` physical cores per GPU.
   - Multi-GPU launches via `torchrun` default to **`OMP_NUM_THREADS=1`**, silently serializing CPU AdamW onto a single core unless explicitly bound. Even with `DeepSpeedCPUAdam` (`5×–7×` faster than vanilla PyTorch CPU), streaming `100–512 GB` of host DDR per step leaves GPUs idle.
3. **`CUDA Graph` capture breaks:** Moving the optimizer step to host threads with dynamic D2H/H2D synchronization points breaks end-to-end `CUDA Graph` capture and amplifies host-sync bubbles.
4. **Colocated async RLVR contention (`SGLang` / `vLLM` / `Miles`):** When training and rollout engines share a host, pushing `12 B/p` onto Host RAM crowds out KV-cache offload / weight snapshots and competes for PCIe bandwidth during `update_weights_from_tensor`. Keeping `ZipSR-AdamW` GPU-resident at `3.06 B/p` eliminates that PCIe contention and projects **`~35.7–40.8 GiB/GPU`** freed for KV-cache at `3.5B–4.0B params/GPU` shard scale (`ESTIMATE_PENDING_SILICON`, see `README.md`).

---

### Layer 3: When CPU Offload *Is* the Right Choice (Honest Boundaries)

CPU offload is not a bad idea universally — it works well in three specific regimes:

1. **Very large `grad_accum` / global batch size:** When GPU forward+backward compute vastly exceeds PCIe round-trip and CPU optimizer time (with adequate physical cores and properly tuned `OMP_NUM_THREADS`), transfer latency hides behind compute.
2. **High-RAM bare-metal servers:** Dedicated nodes with **`1–2 TB` DDR5** and **`64–128+` physical AVX-512 cores**, free of cloud-container cgroup RAM and vCPU caps.
3. **Coherent high-bandwidth CPU-GPU interconnects (`GH200` / `GB200`):** NVIDIA **`NVLink-C2C`** provides **`900 GB/s`** bidirectional (`450 GB/s` unidirectional, **`7×–14×`** faster than PCIe Gen4/Gen5), letting Grace LPDDR5X act as a high-speed extended pool.

---

### Layer 4: Orthogonal Win — Zero Offload on Cloud Cards, `4×–6×` Smaller Offload When Needed

As the Runpod blog [`gpu-memory-math-tuning-sizing`](https://www.runpod.io/blog/gpu-memory-math-tuning-sizing) points out, dropping the FP32 master copy in *naive* pure BF16 fails because BF16 spacing near **`1.0`** is about **`0.0078`**, so micro-updates around **`0.00001`** round straight to zero and stall training.

- **Default cloud GPUs (no offload required):** `ZipSR-AdamW` (`2.00–3.06 B/p` persistent GPU-resident, zero FP32 master copy) uses **unbiased `BF16-SR` stochastic rounding** to fix that `0.0078`-ULP stagnation directly in VRAM — fitting `7B` full fine-tuning on a single **`L40S` (`$1.09/hr`)** or **`A100` (`$2.09/hr`)** with zero CPU offload.
- **Extreme scale (orthogonal composition with offload):** When a model genuinely exceeds aggregate VRAM and requires CPU offload (or `GH200`/`GB200` capacity expansion), `ZipSR-AdamW` **stacks orthogonally** with offload — shrinking the `12 B/p` optimizer + master state to **`~1.03–3.06 B/p`**, cutting both Host RAM footprint and bus traffic by **`4×–6×`** so `14B–32B` stays inside standard Runpod Host RAM quotas.
- **Checkpoint savings:** Compressing persistent state from `12 B/p` (`84 GB` for `7B`, which stalls a GPU for roughly 5 minutes on a `300 MB/s` network volume per the Runpod blog) to `3.06 B/p` (**`~21.4 GB`**) shrinks checkpoint size and save stalls by **`~4×`**.

---

*Note: From-scratch pretraining defaults to the `3.06 B/p` (`3.0625 B/p`) `bf16_sr_noeco` main path; explicit opt-in submodule entrypoints `enable_masterless_2p5bp_*` (`2.56 B/2D-p`, `QUALIFICATION_STATUS="PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"`, `auto_zipsr(preset="pretrain_2p5bp")`) pass `workload="pretrain"` directly under `forward_materialize="w_rec"` (while `e4m3` pretraining stays fail-closed citing `+0.003247 nats` regression) and `S1-s2-wrap4` remains `EXPERIMENTAL_SUB2BP_SFT_RLVR`. All Runpod SKU specs above are quoted from `2026-12-31` public `runpod.io/pricing` and `runpod.io/blog/gpu-memory-math-tuning-sizing`. Single-GPU Blackwell `sm_120` `Burst-3` measured `71.5128 GiB` usable KV (`ZipSR-AdamW`) and `74.7062 GiB` (`Split-MXFP8`); multi-GPU `NIXL`/`RDMA` `Miles` KV-cache savings (`+35.7–40.8 GiB/GPU`) remain tagged `ESTIMATE_PENDING_SILICON`.*
