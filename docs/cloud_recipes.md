# Cloud & Cluster Recipes (`v0.3.3`)

This index strictly separates **`STATUS: SILICON_VERIFIED`** recipes backed by sealed hardware receipts from **`STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD`** templates drafted solely against public provider SDKs/OpenAPI specs without live cloud execution.

> **Default pretraining guardrail:** All recipes default to `bf16_sr_noeco` (`3.0625 B/p` persistent 2D state) unless explicitly opting in to `Split-MXFP8` (`enable_masterless_2p5bp_*` / `auto_zipsr(preset="pretrain_2p5bp")`, `QUALIFICATION_STATUS="PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"`, default `forward_materialize="w_rec"`; pure `e4m3` pretraining stays fail-closed citing `+0.003247 nats` regression).

## 1. `STATUS: SILICON_VERIFIED` (Backed by Sealed Receipts)

| Template Path | Provider / Silicon | Key Sealed Verification Envelope |
| :--- | :--- | :--- |
| [`examples/cloud/hotaisle_rocm_mi300x_32b.sh`](../examples/cloud/hotaisle_rocm_mi300x_32b.sh) | Hot Aisle `1× MI300X 191.69 GiB` (`gfx942`, ROCm) | Single-GPU `32.76B` real-weight calib `169.0805 GiB` driver peak (`H2c`); `DeepSpeed ZeRO-3` zero-offload `32B` `179.6841 < 191.69 GiB` with `DS_BUILD_OPS=0` + `grad_accum_dtype="bf16"` (`H3b`, `jit_compile_count=0`). |
| [`examples/cloud/phoenixnap_xpu_pvc_14b.sh`](../examples/cloud/phoenixnap_xpu_pvc_14b.sh) | phoenixNAP `2× Intel Max 1100 PVC 48.0 GiB` (native `torch.xpu`) | `Qwen2.5-14B` `L1+L2+L3` `W_STEP_0` `39.58 <= 43.0 GiB` (`USD 1.0970 / 1M tok`, `Tier 4A`; **disable L4 `torch.xpu.empty_cache()`** — post-L4 retained `11.34 GiB` USM pool to `47.9547 GiB`); set `ZIPSR_MUON_SYRK_MODE=matmul` on `triton-xpu 3.8.0`. |
| [`examples/cloud/vast_colab_blackwell.sh`](../examples/cloud/vast_colab_blackwell.sh) | Blackwell `sm_120` (free `Colab G4 RTX PRO 6000` `94.9708 GiB` / Vast Blackwell) | `Burst-1..4` (`e81c1a4ca12bd451`): `Gate_M_CUDA` (`INT8-UE8M0 5/5`, `BF16-SR+CWD 20/20` `0-bit`, `0` spills), `14B` `Track Y1` `AC-OFF` vs `AC-ON` **`1.2115×`** (`3243.25` vs `2677.11 tok/s`), `Split-MXFP8 + s4_14 + knee_c1(3.5)` `84.2627 GiB` (`-5.7266 GiB`), zero-shadow `w_rec` overhead **`+2.6561%`**, single-GPU `7B` RLVR KV `71.5128 / 74.7062 GiB` (`EPILOGUE=4` `133.108 ms`, `4.62×`, `DELTA_MODE=3` `196/196` `0-ULP`), `NT-1` `7B` `16K` `31.8564 GiB`. |
| [`examples/cloud/runpod/`](../examples/cloud/runpod/) | Runpod `B200 sm_100` / `4× A100 sm_80` / `RTX 5090 sm_120` | `R1-recheck-2` `B200` `FU-W1` `10/10` + `0.7477B` E2E (`80,582.61 tok/s`); `R2` `4× A100` `FSDP2`/`DCP 4→3`/`2×2 HSDP` + `ZeRO-3` `32B` (`63.4561 < 79.25 GiB`, `grad_accum_dtype="bf16"`, `KS-Z3-PERF=TRIGGERED_MEMORY_UNLOCK_ONLY`); `R3` `RTX 5090` `0.4381B` CUDAGraph (`17,911.77 tok/s`, dual-layer Disclosure 1). |
| Free `Kaggle T4×2` (`sm_75`, `FP16` autocast + GradScaler) | `K-2 r2` (`KS-S4=PASS`) & `K-3 r2` (`KS-R3=KILL`) (`20d1c33d802c0da2`) | `K-2 r2`: `s4a_emb4b` `val@2289=3.83619` vs `s4_base_int8=3.848819` (`-0.012629 nats`, `0.536458 B/p` measured / `0.532031` `14B`, Zipf tail MSE ratio `1.018286`, `0` NaN). `K-3 r2`: `r3a_dion` `val@2289=4.117276` vs `muon_ctrl=3.851522` (`+0.265754 nats`, `bpp_all=3.290198`, `rho_perp_final.mean=0.38613`). **`sm_75` lacks native BF16 Tensor Cores** — do not cite `T4` `step_ms_p50` as native BF16 throughput. |

*Note on `examples/cloud/vast_colab_blackwell.sh`:* Header comment retains the pre-Batch-5B historical label `"EXPERIMENTAL_SFT_RLVR_PREFERRED"` verbatim for backward contract test compatibility (`tests/cpu/unit/test_ecosystem_cloud_templates.py`). In `v0.3.3`, `masterless_2p5bp.QUALIFICATION_STATUS` is **`"PRETRAIN_QUALIFIED_WITH_WREC_EXPORT"`** (default `forward_materialize="w_rec"`).

## 2. `STATUS: UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD` (Not Yet Executed on Live Cloud)

These templates are syntax-checked against published upstream SDK/OpenAPI specifications only. **No live billing, provisioning, throughput, or convergence claim is made for these providers in `v0.3.3`.**

| Template Path | Provider | Upstream Spec Target | Verification Status |
| :--- | :--- | :--- | :--- |
| [`examples/cloud/modal_zipsr_7b_full_ft.py`](../examples/cloud/modal_zipsr_7b_full_ft.py) | Modal | `modal==1.7.1`, Python `3.11+` (`modal.App`, `modal.Volume.from_name`, `Image.add_local_file`) | `UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD` — awaiting operator Modal account. |
| [`examples/cloud/lambda_zipsr_full_ft.sh`](../examples/cloud/lambda_zipsr_full_ft.sh) | Lambda Cloud | OpenAPI v1 (`POST https://cloud.lambda.com/api/v1/instance-operations/launch`, single `ssh_key_names` entry, no `quantity`) | `UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD` — CI does not provision instances; operator supplies `LAMBDA_API_KEY`. |
| [`examples/skypilot/zipsr_elastic_train.yaml`](../examples/skypilot/zipsr_elastic_train.yaml) | SkyPilot | SkyPilot `0.15.0` Task YAML & managed-jobs recovery semantics | `UPSTREAM_API_DRAFTED_PENDING_LIVE_CLOUD` — awaiting live multi-cloud launch. |

## 3. Honesty & Boundary Notes

- `Burst-1..4` used isomorphic random-init dimensions (`isomorphic_random_init_14b_dense`, `isomorphic_random_init_7b_dense`, `isomorphic_random_init_7b_dense_cleanroom_shared_kv`) to measure live VRAM, throughput, spill-freedom, and bitwise arithmetic — not real-corpus LM convergence.
- `Burst-3` is scoped strictly to **`single_gpu_blackwell_sm120_only`** (not multi-GPU `NIXL`/`RDMA` RLVR sync or live vLLM/SGLang closed-loop rollout).
- `Burst-2` Arm C measured the zero-shadow transient materialization path (`WRITE_WFWD=False`, `+2.6561%` `w_rec` overhead vs `e4m3`), higher than `< 1%` persistent-shadow writeback.
- `Burst-1` `7B`/`14B` `damped_pe_loop_reuse_gram0` accelerates against `gram_fp32` (`2.1425×` / `3.3236×`), while honestly running at `0.7825×` / `0.7608×` versus undamped `pe_no_reuse_baseline`.
- Formal tooling: `MANYAN_AUTO_ENABLED=False` remains on **`HOLD`**.
