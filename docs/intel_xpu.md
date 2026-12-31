# Intel XPU (`Data Center GPU Max 1100 PVC`) Setup & Benchmarks

Fourth-silicon native verification guide for `zipsr-adamw` on **2× Intel Data Center GPU Max 1100 PVC** (`48.0 GiB` HBM2e/GPU, `1228.8 GB/s` theoretical peak/GPU, `XL24` Xe Link). All numbers below come verbatim from the sealed `Pod E r11` run (`zipsr_sha=2898b82ab1ff`, `seed=42`, `SHA16SUMS=22cdbcb9fb3b981e`, phoenixNAP `PHX d3.g2.c1.xlarge` @ `USD 2.49/hr`).

---

## 1. Prerequisites & Pitfalls (`ubuntu/jammy`)

Use upstream native `torch.xpu` (`torch 2.14.1+xpu`) + `triton-xpu 3.8.0` + `oneccl 2022.1.1`. **`IPEX` (`intel_extension_for_pytorch`) is archived/retired after PyTorch `2.8`** — do **not** install it; keep zero active `IPEX` dependency.

1. **Install `python3.10-dev` (critical!):**
   Missing `Python.h` causes `triton-xpu 3.8.0` to **silently fall back to PyTorch eager**, slowing the `1.0 B` step from **`75.0773 ms`** to **`14860.0413 ms`** (**`197.9×`** regression; `live_spv_scanned=0`, `peak_allocated=7.0464 GiB` vs `4.7471 GiB`).
2. **Install `intel-ocloc` matching the Level-Zero driver (`25.18.33578.95`):**
   Required to compile real native `.zebin` ELF binaries and run non-vacuous zero-spill audits when `TRITON_XPU_GEN_NATIVE_CODE=1`.
   - **Runtime probe & fail-fast (`v0.3.2`):** Run `zipsr doctor --check-xpu` (or `zipsr_adamw.kernels.backend.probe_xpu_triton_runtime()`) to verify `python_h_ok`, `c_compiler_ok`, `ocloc_version` (`25.18` series), and `ready` without `IPEX` or network access.
   - Set `ZIPSR_XPU_TRITON_STRICT=1`, `ZIPSR_TRITON_FAIL_FAST=1`, or pass `strict_xpu_triton=True` / `require_triton=True` to `handle_xpu_triton_fallback` to raise `RuntimeError("ERR_XPU_TRITON_EAGER_FALLBACK")` immediately instead of emitting a one-shot `RuntimeWarning` and falling back to eager (`197.9×` slower risk).
   - Structured `zipsr doctor --check-xpu --json` codes: `XPU_PYTHON_H_MISSING`, `XPU_CC_MISSING`, `XPU_OCLOC_MISSING` (escalated to `fail` when `TRITON_XPU_GEN_NATIVE_CODE=1`), and `XPU_TRITON_DRIVER_INIT_FAIL`, paired with boolean fields `python_h_ok`, `c_compiler_ok`, `ocloc_ok`, and `driver_init_ok`.
3. **Dual-GPU `oneCCL` (`xccl`) environment variables:**
   - `CCL_ROOT=<venv_prefix>`
   - Prepend `$VENV/lib:$VENV/lib/ccl` to `LD_LIBRARY_PATH`
   - `CCL_ZE_IPC_EXCHANGE=drmfd`
   - Use `FileStore` with `init_device_mesh("xpu", (2,))` (flat 1D mesh, `timeout=timedelta(seconds=300)`), and avoid `expandable_segments:True` in `PYTORCH_XPU_ALLOC_CONF`.
4. **Explicit `ZipSRMuon` Triton-XPU mode:**
   `ZipSRMuon` defaults to `fp32` momentum and `fp32` weights. To dispatch the fused `Triton-XPU` kernels (`_muon_int8_momentum_prepare_kernel` and `_muon_bf16_sr_writeback_kernel`), pass explicitly:
   ```python
   opt = ZipSRMuon(
       model,
       muon_momentum_mode="int8_block128",
       muon_weight_mode="bf16_sr",
       use_triton=True,
   )
   ```
5. **Upstream `2898b82ab1ff` XPU fixes (included in `v0.3.1`):**
   - `53c13562631a` (`dispatch_mt.py`, `epilogue_delta_ema.py`): `_ptr_to_i64` folds unsigned 64-bit Level-Zero USM pointers (`>= 2^63`, e.g. `0xff00ffffffc00000`) to two's-complement `int64` before packing into `torch.int64` descriptor tensors; identity zero-overhead transform for CUDA/ROCm pointers `< 2^63`.
   - `2898b82ab1ff` (`scripts/verify_triton_formal.py`): `_SPV_FORBIDDEN_FP_FAST_MATH_MASK = 0x2001e` continues hard-blocking `OpExecutionMode DenormFlushToZero (4460)` and `NotInf | NSZ | AllowRecip | Fast | AllowReassocINTEL`, while permitting LLVM IEEE FMA `AllowContractFastINTEL (0x10000)` and `NotNaN (0x1)` emitted by `triton-xpu 3.8.0`.

---

## 2. `Pod E r11` 3-Stage Live Benchmark Summary (`2898b82ab1ff`)

| Stage (Report `sha16`) | Workload | Key Measurements | Compiler / Memory / Parity Notes |
| :--- | :--- | :--- | :--- |
| **`Stage 1: r10`** (`ba315b439836c096`) | `1.0 B` (`1,006,632,960`p) synthetic `ZipSR-AdamW` + 2-GPU `XCCL` | `step_ms_p50 = 75.0773 ms` (**`197.9×`** vs eager `14860.0413 ms`, `2809d8c01d20175f`); `82.1237 GB/s`; `1.0625 B/p` | `peak_allocated = 4.7471 GiB` (`-2.30 GiB` vs `7.0464 GiB` eager); `live_spv_scanned = 4 / violations = 0`; 2-GPU `XL24` `XCCL` `w1_eq_w2_exact = true`, `nonfinite_count = 0` |
| **`Stage 2: Endorse-1`** (`5c120ea523b89eb6`) | `2A` cold-cache Triton audit + `2B` HBM2e BW (`1.0066 B` AdamW / `33.55 M` Muon) + `2C` **`Qwen2.5-7B`** (`7.616 B` HF safetensors, `FSDP2 + XCCL`, zero CPU offload) | `ZipSR-AdamW`: **`126.3096 GB/s`** (`64.7527 ms`, `8.125 B/p`, **`10.2791%`** of `1228.8 GB/s`); `ZipSR-Muon`: `22.0861 GB/s` (`18.2548 ms`, `12.015625 B/p`); `7B`: `1204.427 ms/step`, **`1700.39 tok/s`** (`682.89 tok/s/$`, **`USD 0.4068 / 1M tok`**) | `compiled_kernels = 38` (`adamw = 2`, `muon = 36`); `spv_scanned = 65` (`spv_ftz_4460 = 0`); `zebin_scanned = 56` (`zebin_spill_bytes = 0`); `7B` VRAM: `peak_allocated_gib = 25.2442 GiB`, `peak_reserved_gib = 40.0547 GiB`, **`driver_used_gib = 47.8186 GiB`**, `host_rss_peak_gib = 10.9528 GiB` (vs native `62.47 GiB` static OOM); `ac_parity = {loss: 0.001412, grad_norm_rel: 0.000113}` |
| **`Stage 3: Endorse-2 14B`** (`f55b329535cf537f`) | **`Qwen2.5-14B`** (`14.770 B` HF safetensors, `FSDP2 + XCCL + step_in_backward`, zero CPU offload) + chunked `fsync` ckpt | `3203.6027 ms/step`, **`639.28 tok/s`** (`256.74 tok/s/$`, **`USD 1.0819 / 1M tok`**); `loss 14.42826 -> 11.961698` (`nonfinite = 0`) | `14B` VRAM: `peak_allocated_gib = 30.7246 GiB`, `peak_reserved_gib = 44.3711 GiB`, **`driver_used_gib = 47.1904 GiB`**, `host_rss_peak_gib = 15.5376 GiB` (vs native `116.27 GiB`, `2.42×` static OOM); `fsync` ckpt: `opt = 15.699 GB` (`11.29×` vs `177.2 GB`), `full = 45.239 GB` (`4.57×` vs `206.8 GB`) in `34.538578 s` @ `1309.81 MB/s` |

---

## 3. Mandatory Disclosures

1. **Unit-conversion erratum (`USD / 1M tok`):**
   In the sealed `0444` artifact `stage3_endorse2/endorse2_report.json` (kept unmodified), the raw field `usd_per_1m_tok = 3895.0052` omitted dividing by `3600` seconds/hour (`tok_per_s_per_usd` uses `USD/hr`). The correct costs are **`USD 1.0819 / 1M tok`** for `Qwen2.5-14B` (`3895.0052 / 3600 = 1.0819`) and **`USD 0.4068 / 1M tok`** for `Qwen2.5-7B`. **Do not cite `3895.0052` as a training cost.**
2. **Co-report four-metric VRAM including `driver_used_gib`:**
   Always report `peak_allocated_gib` (`25.2442 GiB` on `7B` / `30.7246 GiB` on `14B`) **alongside** Level-Zero driver total memory `driver_used_gib` (`47.8186 GiB` on `7B` / `47.1904 GiB` on `14B`, near the `48.0 GiB` card ceiling due to Level-Zero caching pools).
3. **HBM2e utilization & cross-silicon `Cert-2` finite-step drift:**
   `126.3096 GB/s` represents **`10.2791%`** of the `1228.8 GB/s` theoretical HBM2e peak per Max 1100 GPU (tracked as tuning headroom for `v0.3.2`). On `Cert-2` finite-step cross-silicon checks (`seed=42`, zero cross-silicon `0-ULP` claim):
   - `10` steps: max abs diff `0.02734375` vs `cpu_bf16_sr`, `0.02053157` vs `cpu_fp32`.
   - `50` steps: max abs diff `0.07299805` vs `cpu_bf16_sr`, `0.0643722` vs `cpu_fp32`.

---

## 4. `v0.3.2` PVC `A0–A5` HBM2e Ablation Matrix (`10.28%` -> `>= 35%–50%` Target)

All tuning knobs are exposed via `kernels/backend.py`, `kernels/backend_profile.py` (`PVC_TUNING_ARMS`), `tile2d_step.py`, `muon_int8_triton.py`, `muon_graph_ops.py`, and `muon_syrk_triton.py` (`ZIPSR_MUON_SYRK_MODE in {"auto", "syrk", "matmul"}`):

| Arm | `triton-xpu` / Env | `TILE_ROWS` | `bpp` | `num_warps` | `XPUOptions.grf_mode` | `debug` / Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`A0`** | `3.8.0` baseline | `1` | `4` | `4` | default | `False`; measured `126.31 GB/s` (`10.28%` of `1228.8 GB/s`) |
| **`A1`** | `>= 3.9.1` (removes `XPULauncher` closure wall) + `foreach` | `1` | `4` | `4` | default | `False`; merges AdamW/Muon launches |
| **`A2`** | `>= 3.9.1` (`ZIPSR_TRITON_{TILE_ROWS,BPP,NUM_WARPS}`) | `4` or `8` | `8, 16, 32` | `8` or `16` | default | `False`; `1024–4096` elem/WG to saturate `56` Xe-cores |
| **`A3`** | `TRITON_XPU_GEN_NATIVE_CODE=1` + `ZIPSR_XPU_GRF_MODE` | `8` | `32` | `16` | `'128'` vs `'256'` | `False`; prefer `'128'` when `scan_zebin_spills()` reports `0` spills |
| **`A4`** | `TRITON_INTEL_DISABLE_ANNOTATE_CACHE_CONTROL=0` | `8` | `32` | `16` | `'128'` | `False`; `verify_triton_formal.py` enforces zero `tt.assert` / debug barriers (`14.5%` penalty guard) |
| **`A5`** | `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=1` / `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` | `8` | `32` | `16` | `'128'` | `False`; 1 GPU/process + `CCL_ZE_IPC_EXCHANGE=drmfd` |

## 5. `Qwen2.5-14B@2×PVC` Four-Lever Memory Recipe (`47.1904 GiB -> <= 43.0 GiB` Target)

Co-report all four VRAM metrics (`peak_allocated_gib`, `peak_reserved_gib`, `driver_used_gib`, `host_rss_peak_gib`):

- **L1 (Allocator anti-fragmentation):** `PYTORCH_XPU_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.80,roundup_power2_divisions:16"` — **do NOT enable `expandable_segments:True`** (projected `-4.5` to `-6.5 GiB` fragmentation drop).
- **L2 (Chunked CE logits cap):** Use existing `losses/chunked_ce.py` with `chunk_size=1024` (already natively supported; zero `losses/` edits needed), capping the `152,064`-vocab logits spike from `2.3–4.6 GiB` down to `~0.58 GiB` (projected `-1.5` to `-2.5 GiB`).
- **L3 (Embedding state + resharding):** `emb_state_mode="row_v_int8_m"` + `reshard_after_forward=True` + `step_in_backward` (projected `-1.0` to `-2.0 GiB`).
- **L4 (Post-warmup single cache trim):** Single `torch.xpu.empty_cache()` after warmup step `1` (zero steady-state calls; projected `-0.5` to `-1.0 GiB` `driver_used_gib`).

Symmetric `SYRK` note: `integrations/muon_syrk_triton.py` uses `decode_upper_tile` (`Apache-2.0`, ported from `zipsr-mlx@574271cf7735`) with `_ptr_to_i64` varlen descriptors for Level-Zero USM pointers `>= 2^63`. Live `P-XPU` bandwidth and `14B` VRAM targets remain pending hardware validation (see `KS-ALG2-PVC-BW` / `KS-ALG2-PVC-14B-MEM`).
