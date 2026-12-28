# Changelog

All notable changes to `zipsr-adamw` are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.2.10] - 2026-12-29

### Added
- **Wave 1 defenses & formal verification gates (`8c3890b`)**: fail-closed vLLM `StaticBufferPool` / `offload_group_size>0` guards, `scripts/verify_triton_formal.py` and `scripts/verify_tla_trace_refinement.py`, warp-ballot zero-dirty-write skip with inline `ZDR2` bitmap, and `LayerPagedZipSR` fixes.
- **`Decoupled ZipSR-Dion ColNorm` (`90e6838`, `bc4a3b1`)**: added `integrations/dion.py` and `integrations/dion_ops.py` (`+0 core LOC`), plus step-0 guard rejecting foreign top-level `*_meta` headers.
- **Track U1–U4 (`da1f81e..d2e17c6`)**: split-pass async dual-stream `MoeExpertPager` with exact backward prefetch and closed grad-to-optimizer loop (`8e786a5`, `d2e17c6`); unified `float64 cum_log_wd` + `uint32 last_step[E]` $O(1)$ lazy expert decay across AdamW/Muon/Dion (`1e61f32`, `153487c`); zero-load `0 B`-error static `plan_memory()` + `auto_plan=True` + `cli/plan_memory.py` (`28fff7b`, `5193573`); `ologan-sleek>=0.2.3` pin (avoiding yanked `0.2.2`) and `ExpertSlotSyncGuard` contract checks (`da1f81e`).
- **Ologan trilogy public-link backfill (`README.md`)**: replaced `[PENDING_PUBLIC_RECEIPT: ZipSR-Muon / ZipSR-Dion]` with the three published `ologan/sleek-experiments` (`ecbf7f6e`) blog links and strict scope/attribution boundaries, and synced `tests/cpu/unit/test_expert_slot_sync_contract.py`.

### Fixed
- **`SmolLM3-3B` `LayerPagedZipSR` + `memory_planner` `3+1` fixes (`26bf831`)**: priced promoted embeddings as FP32 (`promote_embeddings=True` from `_consume_auto_plan`), lazily imported `kernels.emb_rowv` when `emb_state_mode` resolves to `row_v_int8_m`, recognized `use_reentrant=False` checkpoint stack frames with `auto_checkpoint=False` default under HF gradient checkpointing, and added cross-stream `ev_alloc.record(cur_s); st_s.wait_event(ev_alloc)` fencing to fix cold-start stale-memory `NaN` (RX 7800 XT 15-step verification: `10.9967 GiB` driver peak `< 11.18 GiB`).
- **PyTorch 2.4 compatibility (`89b4a82`, `714508a`)**: handled FP8 zeros and `dcp.save`/`load` without `no_dist` on PyTorch `2.4`.

### Notes
- **Excluded / deferred to `v0.3.0`**: `FU-W1-NV-NOFTZ` and `Split-MXFP8` (`Pilot A`) are **not** included in `v0.2.10`.

## [0.2.9.1] - 2026-12-28

### Added
- **Single-GPU `enable_fast_full_ft` (`S1`)**: integrated `emb_rowv` (`row_v_int8_m` for large vocabs), `chunked_linear_cross_entropy`, `step_in_backward=True`, `HostAnchorW0` (`nf4_block128` auto-selected for `<= 24.0` GiB budgets), `LayerPagedZipSR` resident layer selection, and `NonFiniteGradGuard(step_in_backward_mode="per_tensor" | "zdr2_rollback")`.
- **Full-rank zero-pickle delta artifacts (`S2`)**: streaming `export_zipsr_delta`, `apply_zipsr_delta`, and `swap_zipsr_delta` over `16 KiB` header-aligned `.safetensors` with WiSE-FT (`linear`/`slerp`) blending and exact `int32` mod-$2^{32}$ `fp32_mod32` group arithmetic for `zdr2_exact` FP32 islands.
- **Small-cluster & ecosystem presets (`S3`/`S4`)**: `small_cluster_fsdp2`, `LocalStepsZDR2Wrapper` (Philox SR + sparse/dense adaptive reduction), `attach_zipsr_fullft`, `ZipSRAxolotlPlugin`, `build_llamafactory_zipsr_optimizer`, and `examples/recipes/{qlora_7b,zipsr_fullft_7b}.yaml`.
- **Kernel & Muon upgrades (`W2-1`, Wave-4 XLA, `STA-F4-1/2`)**: 2D-tile `sm_90`/`sm_100`/`sm_120` Triton `BackendProfile` defaults, Wave-4 XLA compatibility (non-muon), Moonlight (`arXiv:2502.16982v1`) `rms_matched` gain lock (`max_gain_mult = 1.50`), and Aurora Stage-2 operator-norm `<= 1.0` scaling.
- **RX 7800 XT `Qwen2.5-1.5B` verification (`40` steps, `seq_len=512`, `pg19` `overlap=0`)**: `enable_fast_full_ft(vram_budget_gb=16.0)` achieved `9.3325 GiB` peak allocated (`9.9863 GiB` reserved), `495.14 ms/step`, `val_loss=6.9105` vs cleanroom QLoRA NF4 `r=16` (`4.3911 GiB`, `587.43 ms/step`, `val_loss=7.3888`; `1.19×` faster, `-0.4783` val loss; all subprocess RSS `< 9.0 GiB`, `0` NaN/Inf).

### Changed
- **Core slimming & anti-mock cleanup**: stripped `staging/` out of `src/`, reduced `src/` to `75` files (`34,285` raw lines), `core_total_loc = 13,551 / 16,000` (`core_non_kernels_loc = 6,618`, `optim.py = 737 / 800`), shrank `a2o-checkpatch` ratchet debt from `603` to `231` (`A2O-E* = 0`), purged `76` fossil tests and `25` heavy mocks, and aligned CI workflow test paths + `examples/`/`zipsr_calc` imports.

### Fixed
- **Chunked `quantize_nf4_block128` (`8,192`-block streaming)** eliminating host RAM spikes inside `enable_fast_full_ft` / `HostAnchorW0` (`< 256.0 MiB` RSS delta).
- **Streaming `export_zipsr_delta`** keeping `Qwen2.5-1.5B` delta export subprocess peak host RSS at `6.2505 GiB` (`3,389.758 MB` output in `23.81 s`) with `fp32_mod32` bit-exact round-trip arithmetic.
- **`test_delta_artifact_safetensors.py`** guarded with `pytest.importorskip("safetensors")` for clean-venv runs without optional `safetensors`.

## [0.2.9] - 2026-12-27

### Added
- **`ZipSRMuon` (`ZipSRMuon = MuonWithZipSRAux`, `PUBLIC_ABI` `14 -> 15`)**: unified 3D batched `Polar Express` orthogonalization (`integrations/muon_ortho.py`) with `nanochat_prebaked_1p02` (default) and `paper_v5_1p01_unbuffered_last`, plus optional prebaked `1.02` `smooth_knee_8bit_1p02` and `smooth_knee_6bit_1p02` enums (FP16 forbidden, zero double division, `smooth_knee_4bit_1p02` held and rejected with `ValueError`).
- **FSDP2 global-shape bucketing & post-ortho `NorMuon` (`beta2 = 0.95`)**: deterministic bucketing by global tensor shape (`max_bucket_bytes = 128 MiB`, `max_batch <= 16`) avoiding `Shard(0)` deadlocks, single-pass Frobenius-norm-preserving row variance normalization (`Shard(0)` local / `Shard(1)` `Replicate()`), and `integrations/muon_ckpt.py` preserving `normuon_v` across `fp32 <-> int8_block128` / `e8m0` conversions with `v0.2.8.8` checkpoint metadata backcompat.
- **Fused `[SG-1]` `CWD` in `_muon_bf16_sr_writeback_kernel`**: `USE_CWD: tl.constexpr = False` with strict `(p_f32 * o_f32) > 0.0` (no fast-math sign folding; `+0.0` / `-0.0` do not decay) achieving 3-silicon `0-bit` SHA-256 parity across CPU, ROCm `gfx1101`, and Apple M4 Metal `v3.1`.
- **Routing safety & `ZDR2` default**: `muon_ops.py` preserves `promote_embeddings` / `promote_norms` under `promote_dtypes=False`, aggregates tied aliases with `remove_duplicate=False`, enforces un-clearable structural/vocab exclusions (retaining dense `mlp.gate_proj`), validates `add_param_group(is_muon=True)` `ndim == 2` (warning on ambiguous `is_muon=None` without `param_names`), and defaults `attach_delta_buffers` to reversible `ZDR2` (mode `3`), rejecting non-128-multiple `ZDR1` (mode `2`).

### Changed
- **Core Layer-1 subtraction (`-277` core LOC)**: migrated `3` pure-PyTorch CPU reference helpers from `kernels/muon_int8.py` into `integrations/muon_ref.py` via `register_muon_cpu_refs` (zero `kernels -> integrations` AST edges), reducing `core_total_loc` from `15,873` to `15,596 / 16,000` (`core_non_kernels_loc = 7,484`, `optim.py` untouched at `794 / 800`), and shrunk `.a2o-checkpatch-baseline.json` from `604` to `603` (`A2O-E07 = 0`).

### Fixed
- **Cross-vendor `0x7FC0` canonical `NaN` bitcast (`quant.py`, `kernels/step_device.py`)**: canonicalized full 23-bit-mantissa `NaN` detection prior to 16-bit shift into `0x7FC0` via integer select + bitcast instead of hardware `.to(bfloat16)` (`0xFFFF` on x86_64 PyTorch, `0x7FFF` on ROCm Triton `3.5.1`, `0x7FC0` on Metal `3.1`), eliminating silent low-mantissa `sNaN -> Inf` truncation and aligning `20/20` golden vectors bit-for-bit.

## [0.2.8.8] - 2026-12-27

### Added
- **Plugin `cautious_max_scale` & `cautious_min_phi` ABI (`W1`)**: added `supports_cautious_max_scale` protocol/capability flag (`True` on built-in `TritonZipSRKernelBackend`), pure `cautious_scale_to_min_phi()` helper, dual-key passthrough across single-tensor (`dispatch_epilogue.py`), multi-tensor (`dispatch_mt.py`), and `ZipSRFlatArenaKernelBackend`, and loud once-per-`(optimizer, bk.name)` fallback warning (`check_plugin_cautious_or_warn`).
- **Full `BackendProfile` architecture split & `launch_pdl` probe (`W2`)**: split CUDA `cuda_sm80`/`cuda_sm89`/`cuda_sm90`/`cuda_sm100`/`cuda_sm120`/`cuda_legacy` and AMD `cdna3`/`cdna4`/`rdna34` profiles (keeping `tile_rows=1`), added exact `supports_cvt_rs_bf16x2()` (`sm_100a`/`sm_103a`/`sm_107a` + `PTX >= 8.7`, excluding `sm_120a`), and wired fail-closed `launch_pdl` gating (`ZIPSR_DISABLE_TRITON_PDL`, `has_gdc_pair`, CUDA-only `_supports_cuda_launch_kwarg`).
- **Embedding `row_v_int8_m` Philox `BF16-SR` & exact 4-way cold-row skip (`W3`)**: added 64-bit pair-addressed Philox `BF16-SR` writeback across both Triton (`_emb_row_v_fp32_m_int8_kernel`) and eager reference (`step_emb_rowv_int8_m_eager`), initialized/stored zero-block `m_scale_i8 = 0.0`, and enabled 0-bit-exact cold-row Pass-2 early exit (`sum_g2 == 0 && wd == 0 && v_prev == 0 && (beta2 > 0 || is_first)`).
- **XPU probe, CDNA3/CDNA4 FP8 branching & batched dirty-block requant (`W4`)**: upgraded `triton_dirty_requant_available(device=None)` for CUDA/ROCm/XPU, added fail-closed `resolve_fp8_requant_cap()` (`gfx94*` MXFP8 `float8_e4m3fnuz` `240.0` only, rejecting `float8_e4m3fn` and NVFP4; `gfx95*`/`SM >= 8.9` OCP `float8_e4m3fn` `448.0`), and batched MXFP8/NVFP4 kernels with `BLOCKS_PER_CTA` (`1`/`8`/`16`).
- **Unified `HostAnchorW0` & zero-sync `NonFiniteGradGuard(step_in_backward_mode="per_tensor")` (`W5`)**: removed obsolete `presets.py` `HostAnchorW0` + `step_in_backward=True` `ValueError` wall (registering via `register_plugin` only to prevent double pulls), added opt-in `"per_tensor"` mode (default `"reject"`) with zero per-param `.item()` sync, `nonfinite_tensors_skipped` accounting, and hard rejection of `torch.amp.GradScaler`.
- **Monitor-driven `ZipSRTailSwitchCallback`, `fp32_island_cautious`, and MPS warning (`W6`)**: cached `monitor.last_flushed_row` for zero-sync patience-gated tail-switch triggers, added `PrecisionConfig.fp32_island_cautious` tristate (`None`/`False`/`True`), and added one-time Apple MPS `UserWarning` redirecting to `pip install zipsr-mlx`.
- **Brand SVGs & `social-preview-1280x640.png` refresh (`W7`)**: updated `assets/{banner,hero-mechanism,icon,social-preview-1280x640}.svg` and re-rendered exact `1280x640` PNG via headless Chromium, adopted unified 4-layer `README.md` top layout (no matrix bar), removed unreceipted `MI300X 192GB` and `2.65->6.18x` claims, updated `docs/index.html`, and added SVG/PNG CI governance checks.

## [0.2.8.7] - 2026-12-26

### Added
- **Reversible `WeightBranchTable`, `rollback(k)`, and Layer-1 GPU signed-ULP delta coalescing (`sync/branch_table.py`, `sync/signed_delta_coalesce.py`)**: modular `Z/65536Z` reversible weight branches, exact `+1/-1` cancellation telemetry, and a portable CUDA/ROCm radix-sort + fused Triton `uint32` segment-reduction coalescing kernel with OOB lane masking, singleton-tail guards, and fail-closed bit-exact CPU fallback.
- **In-place dirty-block MXFP8 / NVFP4 incremental requantization (`sync/dirty_requant.py`, `sync/dirty_requant_layouts.py`, `sync/dirty_requant_triton.py`, `benchmarks/bench_modal_sglang_dirty_requant.py`)**: zero-reallocation `data_ptr()`-preserving requantization supporting `row_major`, `flashinfer_128x4_5d` 128x4 5D-Swizzle, and `deepgemm_mn_major_u32` packing, NVFP4 `[1.05x, 1.10x]` amax hysteresis with atomic `alpha` refresh, IEEE `-0.0` `fp32` bitcast signbit parity in `_quant_e2m1_codes`, and a Blackwell A/B benchmark harness.
- **Opt-in `cautious_max_scale` `tl.constexpr` cap (`None` default preserving `0`-bit parity; `4.0` recommended for sparse/RL/noisy fine-tuning)**: wired end-to-end across Dense (`triton_v3.py`, `step_device.py`, `shells.py`, `step_cpu.py`), MoE3D (`triton_moe3d.py`), FP8/Delta/Target-EMA epilogues, plugin backend fallback guards (`try_launch_plugin_single`, `_try_dispatch_plugin_mt`) and `TritonZipSRKernelBackend.step_single`, `ExpertPagedZipSR` / `DualPagedMoEHandle`, and `build_zipsr_adamw` / `build_zipsr_preset` / `enable_fast_full_ft` (with `docs/PUBLIC_ABI.json` synced).
- **Single-instance `float16` Triton fallback warning & caller-accurate `stacklevel`**: deduplicated `warn_triton_dtype_fallback_once` across all four paths (dense, MoE3D, FP8 epilogue, Target-EMA epilogue) with user-caller `stacklevel` pointing directly at `opt.step()`.

### Changed
- **Linux engineering standard architectural refactor**: froze `docs/PUBLIC_ABI.json`, added `scripts/a2o_checkpatch.py --ratchet` (ratchet baseline `608`, `A2O-E07=0`), unified single `kernels/` and `sync/` trees (deleting 12 forwarding shims), quarantined `staging/` (`fdp_storage`, `moe_pager`, `adapters`) and streamlined `integrations/`, extracted standalone zero-`torch` `tools/zipsr_calc`, and brought `core_total_loc = 15,662 <= 16,000` and `core_non_kernels_loc = 7,432 < 8,000` without relaxing AST ceilings.
- **PR `diff-cover` coverage configuration (`pyproject.toml`)**: added `[tool.coverage.run]` omitting the `6` pure-GPU Triton JIT kernel modules (keeping CPU-reference epilogues `epilogue_fp8.py` and `epilogue_delta_ema.py` measured) and `[tool.coverage.report]` excluding `@(?:triton\.)?jit` bodies, lifting CPU PR diff coverage to `82.50%` (`>= 80%`).

### Fixed
- **Nullable `_UNSET` config conflict detection (`core/config.py`)**: added `_NULLABLE_UNSET_KEYS` so explicit `cautious_max_scale=None` properly raises `ValueError` when combined with `PrecisionConfig(cautious_max_scale=4.0)` instead of silently adopting `4.0`.
- **CI hygiene, Apache-2.0 SPDX headers, and dual-environment `mypy`**: completed `100%` Apache-2.0 headers across all `103` `src/zipsr_adamw/**/*.py` modules, replaced `# type: ignore[assignment]` on optional `triton` imports with `importlib.import_module` (`0` `[unused-ignore]` without `triton`), resolved `30` Wave-1 invalid type annotations in `core/grouping_helpers.py` and `core/state_ops.py` plus `2` `Tensor.set_` stride overload errors (`mypy` `0` issues across all `104` source files with and without `torch`), and updated `tests/cpu/test_redteam_regressions.py` trailing-arg index for `cautious_max_scale`.

## [0.2.8.6] - 2026-12-26

### Added
- **Wave B r2 — IEEE-754 `rint` + FTZ-safe `E8M0` `RCEIL`, `ZipSRTailSwitchCallback`, and `Qwen3.5` Phase 2A sync (`68106b5`)**: aligned `triton_muon_int8.py` and `integrations/muon/__init__.py` to IEEE-754 `rint` (round-to-nearest-even) with exact bit-level FTZ-safe `E8M0` `RCEIL`, added `ZipSRTailSwitchCallback` (`integrations/tail_switch.py`) for WSD cooldown mode switching and tail-weighted `HostPolyakEMA`, and synced verified `A100` `Qwen/Qwen3.5-0.8B-Base` `400`-step WSD parity (`10/10` endpoints beat FP32 on `LAMBADA` and `WT-103`).
- **Adaptive NVMe FDP IO alignment, `NonFiniteGradGuard`, & Blackwell env overrides (`17ea0be`)**: added `io_alignment_bytes` (`4096`, `16384`, `32768`, or `"auto"` sysfs probe persisted in zero-pickle JSON `.metadata`, capped at `MAX_IO_ALIGNMENT_BYTES = 4 MiB`), opt-in `NonFiniteGradGuard` / `attach_nonfinite_grad_guard` (`runtime/grad_guard.py`), validated `ZIPSR_TRITON_NUM_WARPS` / `NUM_STAGES` / `BPP` overrides (keeping `sm_100` defaults `num_warps=1, num_stages=1`), and `D >= 2048` MXFP8 `warn_small_dim`.
- **Abelian mod-65536 reversible rollback/coalescing & `zipsr-calc rl-fleet` v2 (`4fcbe16`)**: added `ZDR1`/`ZDR2` signed ULP delta rollback, multi-step coalescing, and updated RL Fleet v2 sizing CLI/calculator.
- **`CTRL-EPLB` `SliceGuardTable` (`zdr_layout_v3`), TLA+ `12/12` proofs & `ZeroDiff-Muon` epilogue (`20df47d`, `c88a2ce`)**: added fine-grained EPLB epoch/slot slice guards, extended `formal/AsyncDeltaSync.tla` to `12/12` TLC checks (`3` proofs + `9` unshadowed negative controls), and wired `DELTA_MODE_MONO_TRIT_1ULP` into `EPILOGUE=4` Muon BF16-SR writeback.

### Fixed
- **vLLM `v0.36.0` MoE backend normalization & `#73265` `None`-success check (`d126895`)**: hardened delimiter normalization and fail-closed `sglang_zipsr_sparse_weight_loader` handling.
- **`world_size=1` DCP hangs, norm cautious exemption & offload device tracking (`10f818a`)**: prevented single-rank DCP deadlocks, exempted norms from cautious masking, and tracked persistent device vs host state accurately.
- **Clean-room red-team hardening (`RT-1`/`RT-2`/`RT-3`, `f4d5499`, `14` new regression tests in `tests/cpu/test_v028_6_rt_fixes.py`)**:
  - `runtime/grad_guard.py` & `controller.py`: `dist.all_reduce(MAX)` cross-rank skip synchronization, `(device, dtype)` `_foreach_norm` bucketing, strict mutual exclusion with `step_in_backward` (both attachment orders) and active CUDA Graph capture.
  - `integrations/muon/`: exact bit-level `encode_f32_to_e8m0` `RCEIL` (`eff >= s`), dtype/shape/empty-grid checks in `launch_muon_int8_prepare`, `uint8 <-> float32` `m_scale` conversion on DCP-stripped loads, `block_size <= 128` guard for `DELTA_MODE_MONO_TRIT_1ULP`, `_I32_MAX` guard in `_emit_muon_delta_ref`.
  - `core/step_cpu.py`, `runtime/kernels/triton_delta_epilogue.py`, `kernels/backend.py`, `delta/apply.py`: `skip_kahan` gated on `catchup == 1.0`, `dyn_signed` zero-`v` floor guard, `v_sc` shape normalization, `strict_step_t=bool(capturable)`, upper bounds on Triton env overrides + `maxnreg <= 0` guard, RFC 8259 `_json_safe` `delta_manifest.json` (`allow_nan=False`).
  - `runtime/delta_sync.py` & `formal/AsyncDeltaSync.tla`: regex delimiter backend normalization, atomic `_validate_index_bounds`, `int32` numel cap, duplicate-index `scatter_add_` folding (keeping zero-`.item()` in `_coalesce_name_patches`), strict `SliceGuardTable` transition ordering (`replayed_epoch_token_mutation` prioritized), `schema_ver` check (`SCHEMA_VER_ZDR_V3` only), `slice_table_hash` verification, `allow_rocm_bf16x3_router_gemm` rejection, and `DropRejectedSlicePkt` stale-version handling in TLA+.
  - `distributed/` & `integrations/tail_switch.py`: `async_dcp` host-offload CPU placement, `cpu_offload.py` `try/finally` + `switch_mode` import fix (`core.step_dispatch.should_use_emb_rowv`), `expert_pager.py` `switch_mode` RAM precheck, `_unwrap_zipsr_optimizer` wrapper walk, `dcp_fdp_writer.py` FD leak guard on `open_stream_file()` error + writer-only `_caps_probed` reset, `iouring_fdp.py` `MAX_IO_ALIGNMENT_BYTES = 4 MiB` + ring close on submit failure.
  - `tests/cpu/test_v020_moat_core.py`: added missing `M_CODEBOOK: 0` constexpr to offline HIP `gfx1101` MoE3D compile check.
  - Byte-synced `docs/llms.txt` with `llms.txt`.

## [0.2.8.5] - 2026-12-26

### Added
- **Typed configs & `5` modality `profile=` presets (`core/config.py`)**: frozen/slotted `PrecisionConfig` (`philox_rounds=7` **`Keep-7-Default`**), `KernelConfig`, and `MoEConfig` stored strictly as optimizer instance attributes (never in `defaults`/`param_groups`/`state`/`zipsr_meta`), centralized `validate_config_matrix(...)` fail-fast validation, unified `PROFILE_SPECS` (`llm_pretrain`, `llm_sft`, `vla_continuous`, `rlvr_colocated` without `row_v_int8_m` default, `moe_sparse`), full backward-compatible legacy kwargs (`v0.4` deprecation path), and mandatory Rank-0 `3`-line startup memory summary (`quiet_startup_summary=True` opt-out).
- **Streaming FP64 + HMT `rSVD` delta spectrum diagnostics (`delta/svd.py`, `delta/apply.py`, `cli/export_delta.py`)**: exact `E_tot = ||dW||_F^2`, `rho_r`, `eps_r`, `sigma_1`, `stable_rank`, explicitly labeled `erank_top_r` + flat-tail `erank_upper_bound`, calibrated severities (`>=0.95` PASS, `0.85–0.95` INFO, `0.70–0.85` WARN, `<0.70` RED), `<out>.spectrum.json` sidecar, and `stderr` summary table.
- **Tail-weighted `1x` Host RAM `HostPolyakEMA` (`runtime/ema/`)**: `SWAWeightMode` (`tail_uniform` `u>=0.75`, `poly_suffix` `u^4`, `inv_lr` `u>=0.50`) with zero snapshot queue plus `check_host_ram_for_ema` `MemoryError` precheck.
- **CI version sync gate**: `scripts/check_version_sync.py`.

### Changed
- **Structure-first grouping & FLUX guard (`core/arch_profiles.json`, `core/grouping_policy.py`, `grouping.py`)**: externalized built-in token tables to JSON, added `nn.RMSNorm` `isinstance`, added `_orig_class_names` MRO unwrapping for `FSDP2` `FSDP<Orig>` subclasses, expanded `diffusers` AdaLN matching without promoting large `>= adaln_fp32_max_numel` 2D blocks, promoted 2D MoE `gate`/`router` weights (`min(shape) <= 256`) to FP32 with cautious exemption, and enforced `fp32_non_emb_2d_ratio <= 0.05` (`warn` default, `raise`/`ignore` opt-in).
- **Core slim-down & `NotImplementedError` cleanup (`16 -> 7`, `core_total_loc: 12,134 -> 11,808`)**: relocated `triton_delta_epilogue.py` to `runtime/kernels/` behind `core/plugin.py` registry + PEP 562 `FutureWarning` shim; converted `expert_pager` placeholder kwargs (`cold_weight_dtype != "bf16"`, `nvme_spill_dir`) to `ValueError` + `FutureWarning` (`v0.4` removal); hoisted epilogue `m_codebook`/`weight_mode` checks to attach/`__init__` `ValueError`; deduplicated MoE3D CPU reference loops.

### Fixed
- **PyTorch `2.6` `weights_only=True` & DCP `flatten_optimizer_state_dict=True` (`core/schema.py`, `cli/convert.py`)**: moved `param_shape` tuple from `state[pid]` into `zipsr_meta["param_shapes"]` (with legacy read compatibility).
- **MoE3D `capturable=True` negative/overflow Tensor `lr` & `fullgraph` (`kernels/triton_moe3d.py`, `core/step_cpu.py`, `distributed/async_dcp.py`)**: guarded `expert_steps`/`log_decay_acc` updates with `isfinite & (lr >= 0.0) & (abs(lr) < FP32_MAX)`, wrapped `_apply_lazy_wd_catchup_kernel` as `zipsr_adamw::moe3d_lazy_wd_catchup`, pre-allocated `log_decay_acc`/`expert_log_decay_acc` (with `Shard(0)` DCP elastic reshard), and auto-flushed `lazy_exact` WD on `optim.py::state_dict()` (skipping `(0,)` offload sentinels).
- **`_KwMultiTensorBridge` Kahan passthrough (`kernels/plugin_api.py`, `core/step_dispatch.py`)**: forwarded `kahan_i8s`/`weight_mode`/`use_cautious` into `prepare_multi` and cache key; wired `ZipSRFlatArenaKernelBackend.step_flat_arena` dispatch hook.
- **Red-team P0/P1/P2 hardening (`RT-1`/`RT-2`/`RT-3`)**: bundled `core/arch_profiles.json` in `pyproject.toml`/`MANIFEST.in`; guarded `lr * lr_scale` product overflow in `kernels/triton_moe3d.py` and `core/step_cpu.py`; preserved 0-D `float32` tensor for `log_decay_acc` in eager Triton MoE3D; avoided `(p_2d, p_2d)` `kahan_arg` aliasing; forwarded `profile=`/`precision=`/`kernel=`/`moe=` in `build_zipsr_adamw`; rejected `profile=`/`preset=` + `precision=`/`moe=` and explicit `None` on non-optional kwargs; failed closed on missing empty-param logical shape; padded short `param_names`; tightened `is_moe_router_2d_param` (context + global shape + `promote_norms=False`), `is_adaln_module` (prefix match, no nested `nn.Embedding` swallow, no `cautious_exempt` on giant 2D linear), and `_check_fp32_non_emb_2d_guard` (global `numel`); rejected `state_dict()` lazy flush during CUDA Graph capture and skipped `.item()` scan when clean; required `prepare_flat_arena` on `ZipSRFlatArenaKernelBackend` and advanced `step_t`/stats; rejected tail-mode `HostPolyakEMA.on_attach`, aligned `call_count` on `w_f == 0.0` (without skewing `OverflowError`), validated `swa_effective_weight` inputs, fixed subnormal/`inf` `delta/svd` & RFC 8259 JSON sidecar, deduplicated tied-param RAM precheck, rejected `eco_ef_gain < 0.0`, extended `scripts/check_version_sync.py` to `4` files, and synced `llms.txt`/`docs/llms.txt`/`docs/index.html` and `10` `docs/upstream_prs/*.md` notes.

## [0.2.8.4] - 2026-12-25

### Added
- **F1 — Fail-closed MoE expert layout signature guard (`bd1dfb3`, `0` core LOC)**: deterministic FNV-1a-64 `compute_layout_signature`, `_UNSAFE_REPACKED_MOE_BACKENDS` (`FLASHINFER_CUTEDSL`, `FLASHINFER_CUTLASS`, `FLASHINFER_TRTLLM`, `AITER`), and `validate_sparse_delta_layout` (`NeMo-RL #5846/#5885` `4.6%` silent `w13` risk), wired into `VersionedDeltaRing`, `apply_vllm_sparse_patch`, `sglang_zipsr_sparse_weight_loader`, and `ZipSRWeightSync`.
- **F2 — SSM/GDN/Mamba2/MoE router precision islands & VLA continuous presets (`bd1dfb3`)**: `o_norm`/`g_norm`, context-scoped `.d`, `is_ssm_fp32_param_name`, `is_moe_router_param_name`, `is_ssm_tier2_param_name` + `promote_ssm_conv_fp32` (synced to `integrations/verl.py`), `VLA_CONTINUOUS_TOKENS`, and `looped_tied` (`bf16_int8_kahan`) preset.
- **F3 — Zero-scan `active_expert_mask` & `cold_wd_policy="lazy_exact"` (`bd1dfb3`)**: `set_active_expert_mask(p, mask)`, `group["active_expert_mask"]` / `group["tokens_per_expert"]`, closed-form cold-expert weight decay catch-up (`flush_lazy_expert_decay()`, `_apply_lazy_wd_catchup_kernel` `0` spills), and `cold_wd_policy="skip"` opt-in.
- **F4 — Thin v2 static flat-arena & safe-PDL contract (`bd1dfb3`)**: `@runtime_checkable ZipSRFlatArenaKernelBackend`, `SUPPORTED_SCALAR_ABIS`, `get_backend_v2_capabilities`, and `is_triton_pdl_safe()` (non-HIP CUDA `>= (9, 0)`, Triton `>= 3.8`, `warp_specialize=False`; zero inline PTX in `kernels/`).

### Changed
- **Surgical core/EMA refactor (`394a440`)**: deleted `kernels/_epilogue_launch.py` (`-115`), relocated `triton_fp8_epilogue.py` & `triton_target_ema_epilogue.py` to `runtime/kernels/` behind monkeypatch-safe `core/plugin.py` registries + PEP 562 `FutureWarning` shims (`core_total_loc`: `12,657 -> 11,749`, `12,134 / 13,000` with F1–F4; `core_non_kernels_loc`: `7,870 / 8,000`); real stateful `ShadowAggregator` ownership (`0` `HostPolyakEMA` refs in `aggregators.py`, `runtime/ema/multi_ema.py`, `engine.py`: `975 -> 648` LOC).
- **Permanent TLA+ CI pin**: switched `formal/check_tla.sh`, `tests/cpu/test_formal_tla_specs.py`, `.github/workflows/ci-formal.yml`, and `formal/README.md` from mutable `v1.8.0` to immutable `tla2tools.jar v1.7.4` (`936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88`, `9/9` TLC checks PASS).

### Fixed
- **MoE3D `lazy_exact` overflow-skip double decay (`bd1dfb3`)**: guarded `catchup_t` in `kernels/triton_moe3d.py` with `eff_sc_ok` / `lr_ok_f` so skipped overflow steps (`lr_scale <= 0` / `inf` / `NaN` or non-finite `lr`) leave weights and `expert_log_decay_acc` untouched.

## [0.2.8.3] - 2026-12-25

### Added
- **`HostPolyakEMA` `mode="swa"` (`1×` Host RAM)** with merged piecewise-constant `_swa_weight_spans` for exact weighted averaging across unaligned multi-chunk GPU staging slabs (`fae3f37`).
- **`ZipSRAdamW.switch_mode()`** for in-place WSD cooldown transitions (`bf16_sr_noeco <-> bf16_int8_kahan`) with lazy zero-initialized `kahan_i8`, DTensor/FSDP guards, and `_mt_cache` invalidation (`fae3f37`).
- **Refactor v2 Phase 1 governance & registries (`d8e8962`)**: typed `register_emb_rowv_ops` / `get_emb_rowv_ops` in `core/plugin.py`, shared `kernels/_epilogue_launch.py`, `runtime/ema/{__init__, schedules, aggregators, engine, dcp}.py` (`ShadowAggregator` protocol), `runtime/kernels/triton_emb_rowv.py`, and `tests/cpu/test_v029_refactor_governance.py`.
- **Standalone A100 `124M` `4k` WSD benchmark** (`benchmarks/bench_gpt2_124m_wsd_4k.py`) and `PASS_PARITY` summary (`a3adaf9`, `c8fd27c`).

### Changed
- **`core` slim-down without relaxing AST ceilings** (`core_total_loc`: `12,971 -> 12,657 / 13,000`, `core_non_kernels_loc`: `7,580 / 8,000`, `optim.py`: `710`): relocated `triton_emb_rowv` kernel body to `runtime/kernels/` and config helpers to `core/grouping_policy.py`; slimmed `kernels/triton_emb_rowv.py` (`40` LOC) and `kernels/triton_muon_int8.py` (`26` LOC) to PEP 562 `FutureWarning` shims; split `ema.py` (`2,064 -> 51` LOC silent facade).
- **PEP 562 `FutureWarning(stacklevel=2)` governance**: switched `_COMPAT_EXPORTS`, `kernels/__init__.py` deprecated Muon exports, and deprecated shims to `FutureWarning` (hidden from `__all__` / `__dir__()` with `v0.3.0` migration paths).
- **Updated paper links** across docs and metadata to `arXiv:2612.32866v2` (`74600bf`).

### Fixed
- **`HostPolyakEMA(mode="polyak_window")` `O(W·N)` CPU bottleneck**: replaced full-window per-update recomputation with an `O(N)` running-sum accumulator and added `self.wait()` before `report_memory_bytes()` (`fae3f37`).
- **Dense `EPILOGUE_MONITOR = 3` telemetry**: wired `monitor_row` / `monitor_cnt` into dense single-tensor and multi-tensor branches in `core/step_dispatch.py`, restoring non-zero `sub_ulp_update_ratio`, `cautious_active_rate`, and `step_weight_flip_ratio` (`fae3f37`).
- **Spurious `FutureWarning` from `integrations/__init__.py`**: repointed 14 canonical exports directly to `..runtime.*` (`d8e8962`).

## [0.2.8.2] - 2026-12-24

### Added
- **Fused Triton `128×4` (`SWIZZLE_32_4_4`) MXFP8 preswizzle store** (`core/kernels/step_device.py`, `core/kernels/shells.py`, `kernels/triton_fp8_epilogue.py`, `runtime/fp8_cache.py`, `core/step_dispatch.py`): backward-compatible `SWIZZLE_32_4_4: tl.constexpr = False` matching `NVIDIA/TransformerEngine@v3.0.0-rc.1` `swizzle.cu` for rowwise and both `COL_TRANSPOSED=True`/`False` columnwise scales, `0` spills on `sm_89`/`sm_90`/`sm_120` (offline compile; live SM100/SM120/CDNA3 silicon validation pending), opt-in `swizzle_te_scales=True` (mutually exclusive with `unswizzle_te_scales=True`), exact 2D padded-shape checks, and `allow_pad_zero` protection during `grad_accum` (`is_first_microbatch=False`) and lazy `_te_post_hook` binds.
- **Offline `gfx942` CDNA3 CI compilation gate** (`ce7016e`).

### Changed
- **AMD CDNA3/CDNA2 Wave64 default**: `num_warps=2` on `gfx942`/`gfx95x`/`gfx90x` (`ce7016e`; RDNA3/4 unchanged at `num_warps=1`).
- **Blackwell (`major >= 10`) launch profile**: `num_stages=1` in `resolve_backend_profile` (`17d4e73`; `major < 10` unchanged at `num_stages=2`, `num_warps=1` unchanged).
- **Updated `tla2tools.jar v1.8.0` SHA-256 pin** to the `2026-12-24T01:06:33Z` stable `tlaplus/tlaplus` release (`146093074e502bcb04763af8c32bb70d29f7ce7bc1a0f1107b139725385dcf89`).

### Fixed
- **`NVIDIA/TransformerEngine v3.0.0-rc.1` MXFP8 compatibility** (`bfb9038`, `b3022fc`): `LayerNormMLP` (`fc1_weight`/`fc2_weight`) & `GroupedLinear` (`weight{i}`) workspace keys, fail-closed `is_fsdp2` / `with_2d_quantization` / `_with_gemm_swizzled_scales` guards, non-transposed `_columnwise_data` (`[R, C]`), zero-copy `uint8 -> float8_e4m3fn` view binding, `fuse_wgrad_accumulation` guard, and explicit `COL_TRANSPOSED` constexpr in `ASTSource` for Triton `3.9.0 abi3`.

## [0.2.8.1] - 2026-12-24

### Added
- **Wired opt-in `kernel_backend` / `ZIPSR_KERNEL_BACKEND` plugin dispatch** inside `ZipSRAdamW.__init__` and `core/step_dispatch.py` (unset env never scans `entry_points`; P1 instance > P2 strict string `LookupError` > P3 explicit env var), zero-overhead fast path when built-in Triton is selected, cached 0-D device scalar slots (`0`-based pre-step `step_t`, `-1.0` invalid-LR sentinel gated by `supports_negative_lr_skip`), `min_mt` unlocking, cached `_filter_opt_kwargs`, and `adapt_kw_multitensor_backend()` bridge compatible with `ologan-sleek>=0.2.1` (do **not** install unrelated PyPI package `sleek==0.0.1`).
- **Multi-Tensor `EPILOGUE_DIRTY_XOR_DELTA = 4`** via contiguous static `MultiTensorDeltaBuffers` slab in `kernels/triton_delta_epilogue.py` and unified `(2, N)` counters with prep-kernel reset (`MoE3D` stays fail-closed).
- **Linux `aarch64` `ZipSR-FDP` safety hardening** (`distributed/iouring_fdp.py`): arch-branched `O_DIRECT` fallback (`x86_64: 0x4000`, `aarch64: 0x10000`, unknown: `None`), little-endian guard, `max(4096, SC_PAGESIZE)` buffer alignment (while preserving `4096 B` `O_DIRECT` file offset/length alignment), and 3-tier weak-memory-order safety (`liburing-ffi.so.2` `LIBURING_2.4+` → `libatomic.so.1` acquire/release → fail-closed `pwrite_odirect`).
- **One-click `AsyncZipSRCheckpointAdapter(storage_backend="posix"|"iouring_fdp", fdp_kwargs=...)`** with strict 4-key Reader filtering and leak-free `close()` guarantees.
- **Weekly PyTorch matrix CI** (`.github/workflows/ci-pytorch-matrix.yml`: `py310-torch24`, `py311-torch26`, `py312-latest`, `py314-latest-vllm-compat`, `py312-nightly`), `4`-rank CPU `gloo` `2D DeviceMesh` test, and `test_v028_1_wiring_and_fdp.py`.
- **`README.md` 30-second conversion overhaul**, `docs/architecture.md`, `docs/related_work.md`, and refreshed single-GPU `verl` GRPO recipe blueprint (`docs/upstream_prs/verl_v1_pr.md`).

### Changed
- **Core subtraction refactor**: folded duplicate nibble/LUT/reg dequantization in-place inside `_zipsr_adamw_block_step_device` (single `@triton.jit` core invariant preserved), extracted shared launch helpers into `kernels/backend.py`, converged `optim.py` wrappers via `_policy_kw`, moved FP32 foreach bucketing to `core/step_dispatch.py`, and deduplicated `shells.py` prologues/epilogues/op registration.

### Fixed
- PyTorch `2.4` `DTensor` import fallback in `_dtensor.py::_import_dtensor()` (`torch.distributed.tensor` → `torch.distributed._tensor`).
- PyTorch `2.6+` `_StridedShard` recognition across `optim.py` and `core/step_dispatch.py` via `_dtensor.is_shard_placement` / `has_non_dim0_shard`.
- Cleared stale `"reserved; raises NotImplementedError"` comments in `core/kernels/shells.py` and `core/kernels/step_device.py`.

## [0.2.8.post1] - 2026-12-23
- Fixed vLLM `v0.35.0` & SGLang `v1.0.1` compatibility (`3 BREAKING` + `3 DRIFT`): dict serialization & per-rank payloads, pure-tensor `__zipsr_idx`/`__zipsr_val_*` sparse delta pairs, `ZipSRWeightSync` (`named_tensors`, `begin/end_weight_update`, `PyNcclCommunicator`, `WeightTransferEngine`), `ZipSRSparseWeightPatch`, `AITER`/`EPLB`/`ONLINE_QUANT`/`use_load_plan` guards, `sglang_byte_numel`, and Python `3.14` classifier. See [`RELEASE_NOTES_v0.2.8.post1.md`](RELEASE_NOTES_v0.2.8.post1.md).

## [0.2.8] - 2026-12-22
- Capturable multi-tensor CUDA Graph fusion (`704 → 2` launches, `2.974×` cold-L2 on RX 7800 XT), opt-in `m_codebook="dyn_signed"`, `EPILOGUE_DIRTY_XOR_DELTA = 4` single-tensor shell, `ZipSRKernelBackend` plugin ABI, and pure-Python Linux `x86_64` `io_uring O_DIRECT` + FDP DCP (`216.982 ms`, `8.617×` vs FP32 POSIX, `9/9` TLC checks). See [`RELEASE_NOTES_v0.2.8.md`](RELEASE_NOTES_v0.2.8.md).

## [0.2.7] - 2026-12-21
- Released stale gradient refs in `_mt_cache` (`-2.18 GiB` peak alloc @ `1.5B` RX 7800 XT), added zero-`torch` `zipsr-calc rl-fleet`, and extended `ZipSRMonitor` to 16 slots.

## [0.2.6] - 2026-12-20
- Unified Triton math core (`-52.8%` kernel LOC), curated `14` top-level `__all__` exports, OpenSSF `10/10` SHA-pinned workflows, and LeRobot `safetensors` strict-key resume fix.

## [0.2.5] - 2026-12-19
- 3-domain real-model benchmarks (`Qwen3.5-4B`, `FLUX.1-schnell` `11.89B`, `LeRobot DiffusionPolicy` `76.07M`), `@ValsAI` hardening, `canonicalize_signed_zero=True` FNV-1a-64, strict `< FP32_MAX` & overflow guards, `preset="moe_agent_posttrain"`, and `16/16` Red-Team P1s closed. See [`RELEASE_NOTES_v0.2.5.md`](RELEASE_NOTES_v0.2.5.md).

## [0.2.4] - 2026-12-18
- `zipsr-export-delta` CLI (`peft-lora`, `diffusers-lora`, `comfyui-lora`, `bitdelta`, lossless `.zdelta`), zero-VRAM `HostAnchorW0` + `wise_ft_blend`, and `enable_fast_full_ft()`.

## [0.2.3] - 2026-12-17
- Multimodal/DiT/World Model/VLA support (`ParamOverrideRule`, `unfreeze_module_for_zipsr`, `53` verified modality tokens, `HostEDM2MultiEMA`, fused Triton Target-Encoder EMA, `6` domain presets).

## [0.2.2] - 2026-12-16
- Productized `emb_state_mode="row_v_int8_m"` (`1.032 B/p`) and `preset="rlvr"` (`85%` GSM8K `dev_100` on `Gemma-4-E2B-it`, `5.52×` smaller opt state). See [`RELEASE_NOTES_v0.2.2.md`](RELEASE_NOTES_v0.2.2.md).

## [0.2.1] - 2026-12-15
- `Stage 0` decomposition plus single-node/2-rank-certified `M3.1`–`M3.4` preview APIs (MXFP8 epilogue, Async DCP, 4D MoE + HSDP patrol, `ZipSRMonitor` + `triton_moe3d`). See [`RELEASE_NOTES_v0.2.1.md`](RELEASE_NOTES_v0.2.1.md).

## [0.2.0] - 2026-12-14
- `LayerPagedZipSR` + `ZipSRHostOptimizer` MegaTrain plugin, `ExpertPagedZipSR(page_mode="weights_and_states")`, `zipsr-calc` + static HTML calculator, `zipsr-convert`, `MuonWithZipSRAux` (`int8_block128`), and `ZipSRWeightSync`.
