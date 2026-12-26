# ZipSR-AdamW `v0.2.8.7` Release Notes

**Release Date**: 2026-12-26  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.7"`, frozen `docs/PUBLIC_ABI.json`)  
**Defaults**: `DEFAULT_PHILOX_ROUNDS=7` (**`Keep-7-Default`**), `m_codebook="nf4"`, `cautious_max_scale=None` (`0`-bit parity default; `4.0` opt-in for sparse/RL/noisy fine-tuning), `storage_backend="posix"`, `cold_wd_policy="lazy_exact"`, `fp32_non_emb_2d_ratio <= 0.05` (`warn`), `num_warps=1` (CUDA/RDNA3/4), `num_warps=2` (CDNA3/CDNA2 Wave64)

`v0.2.8.7` completes the Linux engineering standard refactor (`docs/PUBLIC_ABI.json`, `a2o-checkpatch --ratchet`, unified `kernels/` and `sync/`, quarantined `staging/`, standalone `tools/zipsr_calc`), ships reversible `WeightBranchTable` + Layer-1 GPU signed-ULP delta coalescing and in-place dirty-block MXFP8/NVFP4 requantization, wires opt-in `cautious_max_scale` end-to-end across every kernel and factory path, unifies single-instance `float16` fallback warnings with caller-accurate stack frames, and passes clean-room 3-perspective red-team verification.

## Highlights

1. **Linux Engineering Standard & Module Architecture**:
   - Froze `docs/PUBLIC_ABI.json`, added `scripts/a2o_checkpatch.py --ratchet` (baseline `608`, `A2O-E07=0`), unified single `kernels/` and `sync/` trees (deleting 12 forwarding shims), quarantined `staging/` (`fdp_storage`, `moe_pager`, `adapters`), and extracted standalone zero-`torch` `tools/zipsr_calc`.
   - Kept AST governance budgets green without relaxing ceilings: `core_total_loc = 15,662 <= 16,000` and `core_non_kernels_loc = 7,432 < 8,000`.
2. **Reversible `WeightBranchTable` & Layer-1 GPU Signed-ULP Delta Coalescing**:
   - Added modular `Z/65536Z` `WeightBranchTable`, `rollback(k)`, `+1/-1` cancellation telemetry, and a portable CUDA/ROCm radix-sort + fused Triton `uint32` segment-reduction coalescing kernel (`sync/signed_delta_coalesce.py`) with OOB lane masking, singleton-tail guards, and bit-exact CPU fallback.
3. **Dirty-Block MXFP8 / NVFP4 Incremental Requantization**:
   - Added `data_ptr()`-preserving in-place dirty-block requantization (`sync/dirty_requant.py`, `sync/dirty_requant_layouts.py`, `sync/dirty_requant_triton.py`) supporting `row_major`, `flashinfer_128x4_5d` 128x4 5D-Swizzle, and `deepgemm_mn_major_u32` packing, NVFP4 `[1.05x, 1.10x]` hysteresis + atomic `alpha` refresh, IEEE `-0.0` `fp32` bitcast signbit parity, and a Blackwell A/B benchmark harness (`benchmarks/bench_modal_sglang_dirty_requant.py`).
4. **End-to-End `cautious_max_scale` Cap & Hardening**:
   - Wired opt-in `cautious_max_scale` `tl.constexpr` (`None` default, `>= 1.0`, rejects `bool`) across Dense, MoE3D, FP8/Delta/Target-EMA epilogues, plugin fallback guards (`try_launch_plugin_single`, `_try_dispatch_plugin_mt`) and `TritonZipSRKernelBackend.step_single`, `ExpertPagedZipSR` / `DualPagedMoEHandle`, and `build_zipsr_adamw` / `build_zipsr_preset` / `enable_fast_full_ft` (with `docs/PUBLIC_ABI.json` updated).
   - Fixed `_NULLABLE_UNSET_KEYS` conflict detection so explicit `cautious_max_scale=None` properly raises `ValueError` against `PrecisionConfig(cautious_max_scale=4.0)`.
   - Unified single-instance `float16` Triton fallback `UserWarning` across dense, MoE3D, FP8, and Target-EMA paths with caller-accurate `stacklevel` pointing directly at `opt.step()`.
5. **CI Hygiene, Coverage, and Static Analysis**:
   - Achieved `100%` Apache-2.0 SPDX headers (`103/103` `src/zipsr_adamw/**/*.py` files), `0`-error dual-environment `mypy` across `104` source files (true-`torch` and no-`triton`), `0` Medium/High `Bandit` findings, `11/11` SHA-pinned GitHub Actions workflows, and `[tool.coverage]` in `pyproject.toml` excluding the `6` pure-GPU Triton JIT modules (`82.50%` PR `diff-cover` >= `80%`).

## Disclosed Validation Boundaries

- Pure CPU verification suite (`100%` pass with `safetensors` and `mp.spawn` Gloo distributed tests), offline Triton zero-spill compile checks (`sm80`/`sm89`/`sm90`/`sm120` & `gfx1101`), `ruff check` & `ruff format --check` (`245` files), dual `mypy 2.5.0` (`104` source files, `0` errors), `Bandit 1.9.4` (`0` Medium/High), `a2o_checkpatch.py --ratchet` (`total=608`), AST governance (`core_total_loc = 15,662 / 16,000`, `core_non_kernels_loc = 7,432 / 8,000`), `scripts/check_version_sync.py` (`5/5`), `zipsr_calc.calc --check-html-sync`, `scripts/generate_golden_checkpoints.py --verify-only`, `scripts/check_github_actions_pins.py` (`11/11`), and AMD RX 7800 XT ROCm `6.4` `cautious_max_scale` live kernel verification (`0` spills).
- Live SM90+/SM100/SM120/CDNA3 silicon validation, multi-node IB/RoCE traces, enterprise NVMe FDP WAF, and joint `ologan-sleek` B200 runs remain reserved for `v0.3.0`.
