# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure offline CPU-only Triton compilation gate (zero GPU execution!).

Covers all production Triton kernels:
  - `_muon_bf16_sr_writeback_kernel` and `_muon_int8_momentum_prepare_kernel` (M2.5)
  - `_sr_cast_fp32_to_bf16_triton_kernel` (M2.3)
  - `zipsr_adamw_4bit_single_v3_kernel` and `zipsr_adamw_4bit_multitensor_v3_kernel` (v3)
  - `zipsr_adamw_4bit_moe3d_v3_kernel` (M3.4 MoE3D)
  - `triton_bf16_fnv64_hash_kernel` (M3.3 FNV-1a-64 XOR patrol)
  - `zipsr_adamw_4bit_fp8_epilogue_v3_kernel` and `zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel`
    (M3.1 FP8/MXFP8 epilogue, compiled on NVIDIA SM89+ offline targets when supported)
"""
from __future__ import annotations
# antimock-boundary: warn_stacklevel
import inspect
import pytest
from zipsr_adamw.kernels.backend import scan_kernel_spills
from zipsr_adamw.kernels.emb_rowv import _emb_row_v_fp32_m_int8_kernel
from zipsr_adamw.kernels.epilogue_delta_ema import zipsr_adamw_4bit_target_ema_v3_kernel
from zipsr_adamw.kernels.epilogue_fp8 import (
    zipsr_adamw_4bit_fp8_epilogue_v3_kernel, zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
)
from zipsr_adamw.integrations.muon_int8_triton import _muon_bf16_sr_writeback_kernel, _muon_int8_momentum_prepare_kernel
from zipsr_adamw.kernels.shells import (
    EPILOGUE_DIRTY_XOR_DELTA, EPILOGUE_FP8_MXFP8, EPILOGUE_MONITOR, EPILOGUE_NONE, EPILOGUE_TARGET_EMA, check_epilogue_supported,
    zipsr_moe3d_shell_kernel, zipsr_multitensor_shell_kernel, zipsr_mxfp8_dual_shell_kernel, zipsr_single_shell_kernel,
)
from zipsr_adamw.kernels.triton_moe3d import zipsr_adamw_4bit_moe3d_v3_kernel
from zipsr_adamw.kernels.triton_v3 import (
    TRITON_ZIPSR_AVAILABLE, zipsr_adamw_4bit_multitensor_v3_kernel, zipsr_adamw_4bit_single_v3_kernel,
)
from zipsr_adamw.sync.bridges import _sr_cast_fp32_to_bf16_triton_kernel
def _available_offline_targets() -> list[object]:
    if not TRITON_ZIPSR_AVAILABLE:
        return []
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    targets: list[object] = []
    if "amd" in tb.backends:
        targets.append(GPUTarget("hip", "gfx1101", 32))
    if "nvidia" in tb.backends:
        for cc in (80, 89, 90, 100, 120):
            try:
                tgt = GPUTarget("cuda", cc, 32)
                if tb.backends["nvidia"].compiler.supports_target(tgt):
                    targets.append(tgt)
            except Exception:
                pass
    return targets
def _available_fp8_targets() -> list[object]:
    if not TRITON_ZIPSR_AVAILABLE:
        return []
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    targets: list[object] = []
    if "nvidia" in tb.backends:
        for cc in (89, 90, 100, 120):
            try:
                tgt = GPUTarget("cuda", cc, 32)
                if tb.backends["nvidia"].compiler.supports_target(tgt):
                    targets.append(tgt)
            except Exception:
                pass
    return targets
def _assert_zero_spills(comp: object, label: str) -> None:
    spills, issues = scan_kernel_spills(comp)
    assert spills == 0 and not issues, f"{label}: spills detected: {issues}"
def _make_ast_source(
    fn: object,
    signature: dict[str, str],
    constexprs: dict[str, object],
) -> object:
    from triton.compiler import ASTSource
    raw_fn = getattr(fn, "fn", fn)
    merged = dict(constexprs)
    for name, param in inspect.signature(raw_fn).parameters.items():
        if name not in signature and name not in merged and param.default is not inspect.Parameter.empty:
            merged[name] = param.default
    return ASTSource(fn=fn, signature=signature, constexprs=merged)
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_philox_veclen_and_muon_kernels() -> None:
    import triton
    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        wb_sig = {
            "p_ptr": "*bf16", "o_ptr": "*bf16", "numel": "i64", "decay": "fp32", "eff_lr": "fp32", "seed_u64": "i64",
            "step_lo": "u32", "step_hi": "u32", "delta_idx_ptr": "*i32", "delta_val_ptr": "*u16",
            "delta_cursor_ptr": "*i32", "delta_ovf_ptr": "*i32", "delta_max_entries": "i64", "delta_cnt_b_ptr": "*u8",
            "delta_e_base": "i32",
        }
        for use_cwd in (False, True):
            src_wb = _make_ast_source(
                fn=_muon_bf16_sr_writeback_kernel,
                signature=wb_sig,
                constexprs={
                    "N_ROUNDS": 7, "BLOCK": 256, "EPILOGUE": 0, "DELTA_MODE": 0, "USE_CWD": use_cwd,
                },
            )
            comp_wb = triton.compile(src_wb, target=target, options={"num_warps": 1, "num_stages": 1})
            assert comp_wb is not None
        src_prep = _make_ast_source(
            fn=_muon_int8_momentum_prepare_kernel,
            signature={
                "g_ptr": "*bf16", "mq_ptr": "*i8", "ms_ptr": "*fp32", "out_ptr": "*bf16", "rows": "i64",
                "cols": "i64", "n_blk": "i64", "beta": "fp32", "one_m_beta": "fp32",
            },
            constexprs={"IS_FIRST": False, "NESTEROV": True, "IS_E8M0": False, "BLOCK_C": 128},
        )
        comp_prep = triton.compile(src_prep, target=target, options={"num_warps": 1, "num_stages": 1})
        assert comp_prep is not None
        src_sr = _make_ast_source(
            fn=_sr_cast_fp32_to_bf16_triton_kernel,
            signature={
                "in_ptr": "*fp32", "out_ptr": "*bf16", "numel_i64": "i64", "base_seed_i64": "i64",
                "step_counter_i64": "i64",
            },
            constexprs={"N_ROUNDS": 7, "BLOCK": 1024},
        )
        comp_sr = triton.compile(src_sr, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_sr is not None
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_v3_moe3d_and_patrol_kernels() -> None:
    import triton
    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"
        src_single = _make_ast_source(
            fn=zipsr_adamw_4bit_single_v3_kernel,
            signature={
                "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
                "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*i64", "lr_scale_ptr": "*fp32",
                "step_counter": "i64", "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32",
                "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32", "base_seed": "i64", "fp8_row_data_ptr": "*u8", "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32", "n_cols": "i64", "tgt_ptr": "*bf16", "tgt_kahan_ptr": "*i8", "tau": "fp32",
                "tau_ptr": "*fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True,
                "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": cache_mod,
                "EPILOGUE": EPILOGUE_NONE, "FP8_SUBMODE": 0, "SCALE_IS_INV": False, "HAS_AMAX_OUT": False,
                "TARGET_MODE": 0, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False,
                "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
            },
        )
        comp_single = triton.compile(src_single, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_single is not None
        _assert_zero_spills(comp_single, f"single_v3@{target}")
        src_mt = _make_ast_source(
            fn=zipsr_adamw_4bit_multitensor_v3_kernel,
            signature={
                "p_ptrs_ptr": "*i64", "g_ptrs_ptr": "*i64", "mq_ptrs_ptr": "*i64", "ms_ptrs_ptr": "*i64",
                "vq_ptrs_ptr": "*i64", "vs_ptrs_ptr": "*i64", "kahan_ptrs_ptr": "*i64", "cta_starts_ptr": "*i64",
                "n_blks_ptr": "*i64", "seeds_ptr": "*i64", "wds_ptr": "*fp32", "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64", "n_tensors": "i32", "lr": "fp32", "step_counter": "i64", "beta1": "fp32",
                "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32", "eps": "fp32",
                "eco_ef_gain": "fp32", "eco_ef_cap": "fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32",
                "cap_scalars_ptr": "*fp32", "delta_idx_slab_ptr": "*i32", "delta_val_slab_ptr": "*u16",
                "delta_cursors_ptr": "*i32", "delta_ovfs_ptr": "*i32", "delta_slab_offs_ptr": "*i64",
                "delta_caps_ptr": "*i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1, "LOG2_T": 4, "P_IS_BF16": True, "G_IS_BF16": True, "IS_FIRST_STEP": False,
                "WEIGHT_MODE": 1, "USE_CAUTIOUS": True, "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": cache_mod, "EPILOGUE": EPILOGUE_NONE, "M_CODEBOOK": 0, "CAPTURED_SCALARS": False,
                "UNIFORM_CTAS_PER_TENSOR": 0, "DELTA_MODE": 0, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
            },
        )
        comp_mt = triton.compile(src_mt, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_mt is not None
        _assert_zero_spills(comp_mt, f"multitensor_v3@{target}")
        src_moe = _make_ast_source(
            fn=zipsr_adamw_4bit_moe3d_v3_kernel,
            signature={
                "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "active_expert_mask_ptr": "*i8",
                "expert_steps_ptr": "*i64", "expert_id_map_ptr": "*i64", "lr_scale_ptr": "*fp32",
                "expert_numel": "i64", "blocks_per_expert": "i64", "lr": "fp32", "beta1": "fp32", "beta2": "fp32",
                "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
                "base_seed_u64": "i64", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64", "lr_ptr": "*fp32",
                "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True, "M_STOCHASTIC": False,
                "USE_L1_LUT": True, "HAS_ACTIVE_MASK": True, "HAS_EXPERT_ID_MAP": False, "HAS_LR_SCALE": True,
                "SPARSE_PG_INDEXING": False, "PHILOX_ROUNDS": 7, "LUT_CACHE_MOD": cache_mod, "CAPTURED_TENSORS": True,
                "EPILOGUE": EPILOGUE_NONE, "M_CODEBOOK": 0, "CAUTIOUS_MAX_SCALE": 0.0,
            },
        )
        comp_moe = triton.compile(src_moe, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_moe is not None
        _assert_zero_spills(comp_moe, f"moe3d_v3@{target}")
        src_emb = _make_ast_source(
            fn=_emb_row_v_fp32_m_int8_kernel,
            signature={
                "p_ptr": "*fp32", "g_ptr": "*fp32", "v_row_ptr": "*fp32", "m_q_ptr": "*i8", "m_scale_ptr": "*fp32",
                "rows": "i32", "cols": "i32", "n_blk": "i32", "inv_cols": "fp32", "lr": "fp32", "beta1": "fp32",
                "one_m_beta1": "fp32", "beta2": "fp32", "one_m_beta2": "fp32", "inv_bc1": "fp32",
                "inv_sqrt_bc2": "fp32", "eps": "fp32", "wd": "fp32", "lr_scale_ptr": "*fp32", "step_ptr": "*fp32",
                "base_seed": "i64", "step_counter": "i32",
            },
            constexprs={
                "IS_FIRST": False, "IS_BF16_P": False, "IS_BF16_G": False, "BLOCK_C": 128, "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True, "USE_BF16_SR": True, "PHILOX_ROUNDS": 7,
            },
        )
        comp_emb = triton.compile(src_emb, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_emb is not None
        _assert_zero_spills(comp_emb, f"emb_rowv_int8_m@{target}")
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_fp8_epilogue_kernels() -> None:
    import triton
    assert zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel is zipsr_mxfp8_dual_shell_kernel
    targets = _available_fp8_targets()
    if not targets:
        pytest.skip("No offline NVIDIA SM89+ Triton FP8 backend available in this environment.")
    for target in targets:
        src_ep = _make_ast_source(
            fn=zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
            signature={
                "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
                "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*i64", "lr_scale_ptr": "*fp32",
                "step_counter": "i64", "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32",
                "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32", "base_seed": "i64", "fp8_row_data_ptr": "*fp8e4nv", "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32", "n_cols": "i64", "tgt_ptr": "*bf16", "tgt_kahan_ptr": "*i8", "tau": "fp32",
                "tau_ptr": "*fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": False,
                "HAS_LR_PTR": False, "HAS_LR_SCALE": True, "CAPTURED_STEP": True, "LUT_CACHE_MOD": ".ca",
                "EPILOGUE": EPILOGUE_FP8_MXFP8, "FP8_SUBMODE": 0, "SCALE_IS_INV": False, "HAS_AMAX_OUT": False,
                "TARGET_MODE": 0, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False,
                "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
            },
        )
        comp_ep = triton.compile(src_ep, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_ep is not None
        _assert_zero_spills(comp_ep, f"fp8_epilogue@{target}")
        src_ep_sw = _make_ast_source(
            fn=zipsr_adamw_4bit_fp8_epilogue_v3_kernel,
            signature=src_ep.signature,
            constexprs={**src_ep.constants, "SWIZZLE_32_4_4": True},
        )
        comp_ep_sw = triton.compile(src_ep_sw, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp_ep_sw is not None
        _assert_zero_spills(comp_ep_sw, f"fp8_epilogue_swizzle_32_4_4@{target}")
        src_dual = _make_ast_source(
            fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
            signature={
                "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "row_data_ptr": "*fp8e4nv", "row_scale_ptr": "*u8",
                "col_data_ptr": "*fp8e4nv", "col_scale_ptr": "*u8", "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64", "n_rows": "i64", "n_cols": "i64", "lr": "fp32", "step_counter": "i64",
                "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32",
                "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
                "base_seed": "i64", "lr_scale_ptr": "*fp32", "step_ptr": "*fp32",
            },
            constexprs={
                "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True, "M_STOCHASTIC": False,
                "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "LUT_CACHE_MOD": ".ca", "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True, "COL_TRANSPOSED": True, "SWIZZLE_32_4_4": False, "CAUTIOUS_MAX_SCALE": 0.0,
            },
        )
        comp_dual = triton.compile(src_dual, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_dual is not None
        _assert_zero_spills(comp_dual, f"mxfp8_dual_epilogue@{target}")
        src_dual_sw = _make_ast_source(
            fn=zipsr_adamw_4bit_mxfp8_dual_epilogue_kernel,
            signature=src_dual.signature,
            constexprs={**src_dual.constants, "COL_TRANSPOSED": True, "SWIZZLE_32_4_4": True},
        )
        comp_dual_sw = triton.compile(src_dual_sw, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_dual_sw is not None
        _assert_zero_spills(comp_dual_sw, f"mxfp8_dual_epilogue_swizzle_t@{target}")
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_mxfp8_dual_col_not_transposed() -> None:
    import triton
    targets = _available_fp8_targets()
    if not targets:
        pytest.skip("No offline NVIDIA SM89+ Triton FP8 backend available in this environment.")
    for target in targets:
        src_dual = _make_ast_source(
            fn=zipsr_mxfp8_dual_shell_kernel,
            signature={
                "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "row_data_ptr": "*fp8e4nv", "row_scale_ptr": "*u8",
                "col_data_ptr": "*fp8e4nv", "col_scale_ptr": "*u8", "packed_tbl_ptr": "*u32",
                "sqrt_pair_u64_ptr": "*u64", "n_rows": "i64", "n_cols": "i64", "lr": "fp32", "step_counter": "i64",
                "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32",
                "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
                "base_seed": "i64", "lr_scale_ptr": "*fp32", "step_ptr": "*fp32",
            },
            constexprs={
                "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True, "M_STOCHASTIC": False,
                "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "LUT_CACHE_MOD": ".ca", "HAS_LR_SCALE": True,
                "CAPTURED_STEP": True, "COL_TRANSPOSED": False, "SWIZZLE_32_4_4": False, "CAUTIOUS_MAX_SCALE": 0.0,
            },
        )
        comp_dual = triton.compile(src_dual, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_dual is not None
        _assert_zero_spills(comp_dual, f"mxfp8_dual_col_not_transposed@{target}")
        src_dual_sw = _make_ast_source(
            fn=zipsr_mxfp8_dual_shell_kernel,
            signature=src_dual.signature,
            constexprs={**src_dual.constants, "COL_TRANSPOSED": False, "SWIZZLE_32_4_4": True},
        )
        comp_dual_sw = triton.compile(src_dual_sw, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp_dual_sw is not None
        _assert_zero_spills(comp_dual_sw, f"mxfp8_dual_col_not_transposed_swizzle@{target}")
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
@pytest.mark.parametrize("m_stochastic", [False, True])
@pytest.mark.parametrize("target_mode", [0, 1])
def test_offline_compile_target_ema_epilogue_kernel(m_stochastic: bool, target_mode: int) -> None:
    import triton
    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"
        src_tgt = _make_ast_source(
            fn=zipsr_adamw_4bit_target_ema_v3_kernel,
            signature={
                "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
                "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*i64", "lr_scale_ptr": "*fp32",
                "step_counter": "i64", "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32",
                "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32",
                "eco_ef_cap": "fp32", "base_seed": "i64", "fp8_row_data_ptr": "*u8", "fp8_row_scale_ptr": "*u8",
                "amax_out_ptr": "*fp32", "n_cols": "i64", "tgt_ptr": "*bf16", "tgt_kahan_ptr": "*i8", "tau": "fp32",
                "tau_ptr": "*fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
            },
            constexprs={
                "BLOCKS_PER_PROGRAM": 1, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "TARGET_MODE": target_mode,
                "USE_CAUTIOUS": True, "M_STOCHASTIC": m_stochastic, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7,
                "LUT_CACHE_MOD": cache_mod, "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False,
                "CAPTURED_TENSORS": True, "EPILOGUE": EPILOGUE_TARGET_EMA, "FP8_SUBMODE": 0, "SCALE_IS_INV": False,
                "HAS_AMAX_OUT": False, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False,
                "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
            },
        )
        comp = triton.compile(src_tgt, target=target, options={"num_warps": 2, "num_stages": 1})
        assert comp is not None
        _assert_zero_spills(comp, f"target_ema_v3(m_sr={m_stochastic},t_mode={target_mode})@{target}")
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
@pytest.mark.parametrize(
    ("shell_name", "epilogue"),
    [
        ("single", EPILOGUE_NONE),
        ("single", EPILOGUE_TARGET_EMA),
        ("single", EPILOGUE_MONITOR),
        ("single", EPILOGUE_DIRTY_XOR_DELTA),
        ("multitensor", EPILOGUE_NONE),
        ("multitensor", EPILOGUE_MONITOR),
        ("multitensor", EPILOGUE_DIRTY_XOR_DELTA),
        ("moe3d", EPILOGUE_NONE),
        ("moe3d", EPILOGUE_MONITOR),
    ],
)
def test_offline_compile_wave3_shells_x_epilogues_zero_spills(shell_name: str, epilogue: int) -> None:
    import triton
    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        cache_mod = "" if getattr(target, "backend", "") == "hip" else ".ca"
        if shell_name == "single":
            src = _make_ast_source(
                fn=zipsr_single_shell_kernel,
                signature={
                    "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                    "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
                    "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*fp32",
                    "lr_scale_ptr": "*fp32", "step_counter": "i64", "beta1": "fp32", "beta2": "fp32",
                    "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32",
                    "eco_ef_gain": "fp32", "eco_ef_cap": "fp32", "base_seed": "i64", "fp8_row_data_ptr": "*u8",
                    "fp8_row_scale_ptr": "*u8", "amax_out_ptr": "*fp32", "n_cols": "i64", "tgt_ptr": "*bf16",
                    "tgt_kahan_ptr": "*i8", "tau": "fp32", "tau_ptr": "*fp32", "monitor_row_ptr": "*fp32",
                    "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
                },
                constexprs={
                    "BLOCKS_PER_PROGRAM": 1, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True,
                    "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True,
                    "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": cache_mod,
                    "EPILOGUE": epilogue, "FP8_SUBMODE": 0, "SCALE_IS_INV": False, "HAS_AMAX_OUT": False,
                    "TARGET_MODE": 1, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False,
                    "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
                },
            )
        elif shell_name == "multitensor":
            src = _make_ast_source(
                fn=zipsr_multitensor_shell_kernel,
                signature={
                    "p_ptrs_ptr": "*i64", "g_ptrs_ptr": "*i64", "mq_ptrs_ptr": "*i64", "ms_ptrs_ptr": "*i64",
                    "vq_ptrs_ptr": "*i64", "vs_ptrs_ptr": "*i64", "kahan_ptrs_ptr": "*i64", "cta_starts_ptr": "*i64",
                    "n_blks_ptr": "*i64", "seeds_ptr": "*i64", "wds_ptr": "*fp32", "packed_tbl_ptr": "*u32",
                    "sqrt_pair_u64_ptr": "*u64", "n_tensors": "i32", "lr": "fp32", "step_counter": "i64",
                    "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32",
                    "eps": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32", "monitor_row_ptr": "*fp32",
                    "monitor_cnt_ptr": "*fp32", "cap_scalars_ptr": "*fp32", "delta_idx_slab_ptr": "*i32",
                    "delta_val_slab_ptr": "*u16", "delta_cursors_ptr": "*i32", "delta_ovfs_ptr": "*i32",
                    "delta_slab_offs_ptr": "*i64", "delta_caps_ptr": "*i64",
                },
                constexprs={
                    "BLOCKS_PER_PROGRAM": 1, "LOG2_T": 4, "P_IS_BF16": True, "G_IS_BF16": True,
                    "IS_FIRST_STEP": False, "WEIGHT_MODE": 1, "USE_CAUTIOUS": True, "M_STOCHASTIC": False,
                    "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "LUT_CACHE_MOD": cache_mod, "EPILOGUE": epilogue,
                    "M_CODEBOOK": 0, "CAPTURED_SCALARS": False, "UNIFORM_CTAS_PER_TENSOR": 0, "DELTA_MODE": 0,
                    "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
                },
            )
        else:
            src = _make_ast_source(
                fn=zipsr_moe3d_shell_kernel,
                signature={
                    "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
                    "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "active_expert_mask_ptr": "*i8",
                    "expert_steps_ptr": "*i64", "expert_id_map_ptr": "*i64", "lr_scale_ptr": "*fp32",
                    "expert_numel": "i64", "blocks_per_expert": "i64", "lr": "fp32", "beta1": "fp32", "beta2": "fp32",
                    "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
                    "base_seed_u64": "i64", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64", "lr_ptr": "*fp32",
                    "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32",
                },
                constexprs={
                    "BLOCKS_PER_PROGRAM": 1, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True, "M_STOCHASTIC": False,
                    "USE_L1_LUT": True, "HAS_ACTIVE_MASK": True, "HAS_EXPERT_ID_MAP": False, "HAS_LR_SCALE": True,
                    "SPARSE_PG_INDEXING": False, "PHILOX_ROUNDS": 7, "LUT_CACHE_MOD": cache_mod,
                    "CAPTURED_TENSORS": True, "EPILOGUE": epilogue, "M_CODEBOOK": 0, "CAUTIOUS_MAX_SCALE": 0.0,
                },
            )
        comp = triton.compile(src, target=target, options={"num_warps": 4, "num_stages": 1})
        assert comp is not None
        _assert_zero_spills(comp, f"{shell_name}(EPILOGUE={epilogue},nw=4)@{target}")
def test_wave3_reserved_dirty_xor_delta_and_u0_nf4_dyn4_parity() -> None:
    from unittest.mock import patch
    import torch
    from zipsr_adamw.core.step_cpu import (
        init_moe3d_expert_state, step_moe3d_cpu_ref, step_quant_cpu_or_eager,
    )
    from zipsr_adamw.kernels.triton_moe3d import launch_zipsr_moe3d_step
    from zipsr_adamw.kernels.triton_v3 import launch_zipsr_single_step
    from zipsr_adamw.quant import (
        DYN4_LEVELS_TUPLE, NF4_LEVELS_TUPLE, dequantize_table_block128, make_codebook_tensor, pack_uint4,
    )
    assert EPILOGUE_DIRTY_XOR_DELTA == 4
    check_epilogue_supported(EPILOGUE_DIRTY_XOR_DELTA)
    with pytest.raises(NotImplementedError, match="DIRTY_XOR_DELTA"):
        launch_zipsr_single_step(
            torch.zeros(128, dtype=torch.bfloat16),
            torch.zeros(128, dtype=torch.bfloat16),
            torch.full((64,), 0x77, dtype=torch.uint8),
            torch.full((1,), 1e-12, dtype=torch.float32),
            torch.zeros(64, dtype=torch.uint8),
            torch.full((1,), 1e-12, dtype=torch.float32),
            None,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            inv_bc1=10.0,
            bc1=0.1,
            inv_sqrt_bc2=31.6,
            eps=1e-8,
            weight_decay=0.0,
            eco_ef_gain=0.0,
            eco_ef_cap=0.15,
            base_seed=0,
            epilogue=EPILOGUE_DIRTY_XOR_DELTA,
        )
    with pytest.raises(NotImplementedError, match="DIRTY_XOR_DELTA"):
        p_m = torch.zeros(1, 1, 128, dtype=torch.bfloat16)
        launch_zipsr_moe3d_step(
            p_m,
            p_m.clone(),
            init_moe3d_expert_state(p_m),
            lr=1e-3,
            epilogue=EPILOGUE_DIRTY_XOR_DELTA,
        )
    # Exact u=0 deterministic parity across all 16 NF4 and Dyn4 codebook levels.
    nf4_tbl = make_codebook_tensor(NF4_LEVELS_TUPLE, torch.device("cpu"))
    dyn4_tbl = make_codebook_tensor(DYN4_LEVELS_TUPLE, torch.device("cpu"))
    codes = torch.arange(16, dtype=torch.uint8).repeat(8)  # 128 elements hitting every level 0..15
    m_q_init = pack_uint4(codes.unsqueeze(0)).squeeze(0)
    v_q_init = pack_uint4(codes.unsqueeze(0)).squeeze(0)
    m_sc_init = torch.tensor([0.5], dtype=torch.float32)
    v_sc_init = torch.tensor([0.25], dtype=torch.float32)
    p_cpu = torch.linspace(-1.0, 1.0, 128, dtype=torch.bfloat16)
    p_moe = p_cpu.clone().view(1, 1, 128)
    g_cpu = torch.linspace(-0.2, 0.3, 128, dtype=torch.bfloat16)
    g_moe = g_cpu.clone().view(1, 1, 128)
    st_cpu = {
        "m_q": m_q_init.clone(), "m_scale": m_sc_init.clone(), "v_q": v_q_init.clone(), "v_scale": v_sc_init.clone(),
        "step": 1,
    }
    st_moe = {
        "m_q": m_q_init.clone().view(1, 1, 64),
        "m_scale": m_sc_init.clone().view(1, 1),
        "v_q": v_q_init.clone().view(1, 1, 64),
        "v_scale": v_sc_init.clone().view(1, 1),
        "expert_steps": torch.tensor([1], dtype=torch.int64),
        "step": 1,
    }
    def _zero_philox(*args: object, **kwargs: object) -> tuple[torch.Tensor, ...]:
        z = torch.zeros(64, dtype=torch.int64)
        return z, z, z, z
    assert (
        dequantize_table_block128(m_q_init, m_sc_init, nf4_tbl, 128, block_size=128)[:16].tolist()
        == (nf4_tbl * 0.5).tolist()
    )
    assert (
        dequantize_table_block128(v_q_init, v_sc_init, dyn4_tbl, 128, block_size=128)[:16].tolist()
        == (dyn4_tbl * 0.25).tolist()
    )
    with (
        patch("zipsr_adamw.core.step_cpu.philox4x32", side_effect=_zero_philox),
        patch("zipsr_adamw.core.step_moe_cpu.philox4x32", side_effect=_zero_philox),
    ):
        step_quant_cpu_or_eager(
            p_cpu, g_cpu, st_cpu, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.01,
            base_seed=0, capturable=False, use_cautious=True, eff_mode=1,
            state_format="packed", block_size=128, philox_rounds=7, m_nf4_sr=True,
            eco_ef_gain=0.0, eco_ef_cap=0.15,
        )  # fmt: skip
        step_moe3d_cpu_ref(
            p_moe, g_moe, st_moe, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01,
            base_seed=0, weight_mode=1, use_cautious=True, m_stochastic=True,
            lazy_expert_step=False,
        )  # fmt: skip
    assert float((p_cpu.float() - p_moe.view(-1).float()).abs().max().item()) == 0.0
    assert torch.equal(st_cpu["m_q"], st_moe["m_q"].view(-1))
    assert torch.equal(st_cpu["v_q"], st_moe["v_q"].view(-1))
    assert torch.equal(st_cpu["m_scale"], st_moe["m_scale"].view(-1))
    assert torch.equal(st_cpu["v_scale"], st_moe["v_scale"].view(-1))
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_mt_epilogue4_wm2_capturable_zero_spills() -> None:
    import triton
    targets = _available_offline_targets()
    if not targets:
        pytest.skip("No offline Triton GPU compiler backend available in this environment.")
    for target in targets:
        is_hip = getattr(target, "backend", "") == "hip"
        cache_mod = "" if is_hip else ".ca"
        sig = {
            "p_ptrs_ptr": "*i64", "g_ptrs_ptr": "*i64", "mq_ptrs_ptr": "*i64", "ms_ptrs_ptr": "*i64",
            "vq_ptrs_ptr": "*i64", "vs_ptrs_ptr": "*i64", "kahan_ptrs_ptr": "*i64", "cta_starts_ptr": "*i64",
            "n_blks_ptr": "*i64", "seeds_ptr": "*i64", "wds_ptr": "*fp32", "packed_tbl_ptr": "*u32",
            "sqrt_pair_u64_ptr": "*u64", "n_tensors": "i32", "lr": "fp32", "step_counter": "i64", "beta1": "fp32",
            "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32", "eps": "fp32",
            "eco_ef_gain": "fp32", "eco_ef_cap": "fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32",
            "cap_scalars_ptr": "*fp32", "delta_idx_slab_ptr": "*i32", "delta_val_slab_ptr": "*u16",
            "delta_cursors_ptr": "*i32", "delta_ovfs_ptr": "*i32", "delta_slab_offs_ptr": "*i64",
            "delta_caps_ptr": "*i64",
        }
        base_constexprs = {
            "LOG2_T": 4, "P_IS_BF16": True, "G_IS_BF16": True, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2,
            "USE_CAUTIOUS": True, "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7,
            "LUT_CACHE_MOD": cache_mod, "EPILOGUE": EPILOGUE_DIRTY_XOR_DELTA, "M_CODEBOOK": 0,
            "CAPTURED_SCALARS": True, "UNIFORM_CTAS_PER_TENSOR": 0, "DELTA_MODE": 1, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
        }
        if not is_hip:
            src = _make_ast_source(
                fn=zipsr_multitensor_shell_kernel,
                signature=sig,
                constexprs={**base_constexprs, "BLOCKS_PER_PROGRAM": 8},
            )
            comp = triton.compile(src, target=target, options={"num_warps": 1, "num_stages": 1})
            _assert_zero_spills(comp, f"mt_ep4_wm2_cap_dm1_bpp8@{target}")
            continue
        # HIP (gfx1101): strict 0 spills for bpp=1 kernel body.
        src_b1 = _make_ast_source(
            fn=zipsr_multitensor_shell_kernel,
            signature=sig,
            constexprs={**base_constexprs, "BLOCKS_PER_PROGRAM": 1},
        )
        comp_b1 = triton.compile(src_b1, target=target, options={"num_warps": 1, "num_stages": 1})
        _assert_zero_spills(comp_b1, f"mt_ep4_wm2_cap_dm1_bpp1@{target}")
        # HIP (gfx1101) bpp=4 loop path: Triton 3.5.1 emits 0 spills, while Triton 3.9.0
        # RDNA3 loop-backedge allocator emits <= 8 SGPR lane-spills with 0 VGPR/scratch spills.
        # Live GPU 0-spill tuning for MT EPILOGUE=4 stays tracked under v0.3.0 (README/RELEASE_NOTES).
        src_b4 = _make_ast_source(
            fn=zipsr_multitensor_shell_kernel,
            signature=sig,
            constexprs={**base_constexprs, "BLOCKS_PER_PROGRAM": 4},
        )
        comp_b4 = triton.compile(src_b4, target=target, options={"num_warps": 1, "num_stages": 1})
        spills, issues = scan_kernel_spills(comp_b4)
        assert "amdgcn_scratch_op" not in issues, f"mt_ep4_bpp4@{target}: {issues}"
        assert not any(i.startswith("amdgcn_vgpr_spill_count") for i in issues), f"mt_ep4_bpp4@{target}: {issues}"
        assert not any(i.startswith("n_spills=") for i in issues), f"mt_ep4_bpp4@{target}: {issues}"
        # Capability-probe Triton backend options (INFRA-04, Triton 3.6/3.9 matrix).
        import triton.backends as _tb
        _amd_mod = getattr(_tb.backends.get("amd"), "compiler", None) if hasattr(_tb, "backends") else None
        _hip_opts = getattr(_amd_mod, "HIPOptions", None) if _amd_mod is not None else None
        _has_wpe = bool(_hip_opts is not None and ("waves_per_eu" in getattr(_hip_opts, "__dataclass_fields__", {}) or hasattr(_hip_opts, "waves_per_eu")))
        t_parts = tuple(int(p) for p in triton.__version__.split("+")[0].split(".")[:2])
        sgpr_cap = 11 if (t_parts == (3, 8) or (not _has_wpe and t_parts >= (3, 6))) else 8
        assert spills <= sgpr_cap, f"mt_ep4_bpp4@{target}: SGPR spill regressed: {issues}"
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_gfx942_wave64_zero_spills() -> None:
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    if "amd" not in tb.backends:
        pytest.skip("AMD Triton backend not available in this environment.")
    target = GPUTarget("hip", "gfx942", 64)
    single_sig = {
        "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
        "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
        "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*i64", "lr_scale_ptr": "*fp32",
        "step_counter": "i64", "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32",
        "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
        "base_seed": "i64", "fp8_row_data_ptr": "*u8", "fp8_row_scale_ptr": "*u8", "amax_out_ptr": "*fp32",
        "n_cols": "i64", "tgt_ptr": "*bf16", "tgt_kahan_ptr": "*i8", "tau": "fp32", "tau_ptr": "*fp32",
        "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
    }
    mt_sig = {
        "p_ptrs_ptr": "*i64", "g_ptrs_ptr": "*i64", "mq_ptrs_ptr": "*i64", "ms_ptrs_ptr": "*i64",
        "vq_ptrs_ptr": "*i64", "vs_ptrs_ptr": "*i64", "kahan_ptrs_ptr": "*i64", "cta_starts_ptr": "*i64",
        "n_blks_ptr": "*i64", "seeds_ptr": "*i64", "wds_ptr": "*fp32", "packed_tbl_ptr": "*u32",
        "sqrt_pair_u64_ptr": "*u64", "n_tensors": "i32", "lr": "fp32", "step_counter": "i64", "beta1": "fp32",
        "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32", "eps": "fp32",
        "eco_ef_gain": "fp32", "eco_ef_cap": "fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32",
        "cap_scalars_ptr": "*fp32", "delta_idx_slab_ptr": "*i32", "delta_val_slab_ptr": "*u16",
        "delta_cursors_ptr": "*i32", "delta_ovfs_ptr": "*i32", "delta_slab_offs_ptr": "*i64",
        "delta_caps_ptr": "*i64",
    }
    for wm in (1, 2):
        src_s = _make_ast_source(
            fn=zipsr_single_shell_kernel,
            signature=single_sig,
            constexprs={
                "BLOCKS_PER_PROGRAM": 4, "IS_FIRST_STEP": False, "WEIGHT_MODE": wm, "USE_CAUTIOUS": True,
                "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True,
                "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": "",
                "EPILOGUE": EPILOGUE_NONE, "FP8_SUBMODE": 0, "SCALE_IS_INV": False, "HAS_AMAX_OUT": False,
                "TARGET_MODE": 1, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False,
                "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
            },
        )
        comp_s = triton.compile(src_s, target=target, options={"num_warps": 2, "num_stages": 1})
        assert ".wavefront_size: 64" in comp_s.asm["amdgcn"]
        _assert_zero_spills(comp_s, f"single_wm{wm}_cap_bpp4_nw2@gfx942")
        src_m = _make_ast_source(
            fn=zipsr_multitensor_shell_kernel,
            signature=mt_sig,
            constexprs={
                "BLOCKS_PER_PROGRAM": 4, "LOG2_T": 4, "P_IS_BF16": True, "G_IS_BF16": True, "IS_FIRST_STEP": False,
                "WEIGHT_MODE": wm, "USE_CAUTIOUS": True, "M_STOCHASTIC": False, "USE_L1_LUT": True,
                "PHILOX_ROUNDS": 7, "LUT_CACHE_MOD": "", "EPILOGUE": EPILOGUE_NONE, "M_CODEBOOK": 0,
                "CAPTURED_SCALARS": True, "UNIFORM_CTAS_PER_TENSOR": 0, "DELTA_MODE": 0, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
            },
        )
        comp_m = triton.compile(src_m, target=target, options={"num_warps": 2, "num_stages": 1})
        assert ".wavefront_size: 64" in comp_m.asm["amdgcn"]
        _assert_zero_spills(comp_m, f"mt_wm{wm}_cap_bpp4_nw2@gfx942")
        # EPILOGUE=4 with packed 6-pointer delta descriptor on cdna3 (num_warps=2, bpp=4, waves_per_eu=2).
        for has_bm in (False, True):
            src_ep4 = _make_ast_source(
                fn=zipsr_single_shell_kernel,
                signature={**single_sig, "dirty_bitmap_ptr": "*u32"},
                constexprs={
                    "BLOCKS_PER_PROGRAM": 4, "IS_FIRST_STEP": False, "WEIGHT_MODE": wm, "USE_CAUTIOUS": True,
                    "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True,
                    "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": "",
                    "EPILOGUE": EPILOGUE_DIRTY_XOR_DELTA, "FP8_SUBMODE": 0, "SCALE_IS_INV": False,
                    "HAS_AMAX_OUT": False, "TARGET_MODE": 0, "M_CODEBOOK": 0, "DELTA_MODE": 1,
                    "SWIZZLE_32_4_4": False, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
                    "HAS_DIRTY_BITMAP": has_bm,
                },
            )
            comp_ep4 = triton.compile(src_ep4, target=target, options={"num_warps": 2, "num_stages": 1, "waves_per_eu": 2})
            assert ".wavefront_size: 64" in comp_ep4.asm["amdgcn"]
            _assert_zero_spills(comp_ep4, f"single_ep4_desc_wm{wm}_bm{has_bm}_bpp4_nw2_wpe2@gfx942")
            # Production signature explicitly passing one_m_beta1/one_m_beta2 as fp32 runtime args.
            src_ep4_prod = _make_ast_source(
                fn=zipsr_single_shell_kernel,
                signature={**single_sig, "dirty_bitmap_ptr": "*u32", "one_m_beta1": "fp32", "one_m_beta2": "fp32"},
                constexprs={
                    "BLOCKS_PER_PROGRAM": 4, "IS_FIRST_STEP": False, "WEIGHT_MODE": wm, "USE_CAUTIOUS": True,
                    "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True,
                    "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": "",
                    "EPILOGUE": EPILOGUE_DIRTY_XOR_DELTA, "FP8_SUBMODE": 0, "SCALE_IS_INV": False,
                    "HAS_AMAX_OUT": False, "TARGET_MODE": 0, "M_CODEBOOK": 0, "DELTA_MODE": 1,
                    "SWIZZLE_32_4_4": False, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1,
                    "HAS_DIRTY_BITMAP": has_bm,
                },
            )
            comp_ep4_prod = triton.compile(src_ep4_prod, target=target, options={"num_warps": 2, "num_stages": 1, "waves_per_eu": 2})
            assert ".wavefront_size: 64" in comp_ep4_prod.asm["amdgcn"]
            _assert_zero_spills(comp_ep4_prod, f"single_ep4_prod_omb_wm{wm}_bm{has_bm}_bpp4_nw2_wpe2@gfx942")
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_dirty_requant_kernels() -> None:
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from zipsr_adamw.sync.dirty_requant_triton import (
        _dirty_requant_mxfp8_kernel, _dirty_requant_nvfp4_kernel,
    )
    mxfp8_sig_base = {
        "w_ptr": "*bf16", "s_u8_ptr": "*u8", "n_dirty": "i32", "m_rows": "i64", "k_s": "i64", "nrb": "i64",
        "ncb": "i64", "b_stride_s": "i64", "kq_stride_s": "i64",
    }
    nvfp4_sig_base = {
        "w_ptr": "*bf16", "q_u8_ptr": "*u8", "s_u8_ptr": "*u8", "weight_scale_2": "fp32", "n_dirty": "i32",
        "m_rows": "i64", "k_s": "i64", "nrb": "i64", "ncb": "i64",
    }
    cases: list[tuple[object, bool, str]] = []
    for tgt in _available_fp8_targets():
        cases.append((tgt, False, f"{getattr(tgt, 'arch', tgt)}"))
    if "amd" in tb.backends:
        for arch, is_fnuz in (("gfx942", True), ("gfx950", False)):
            try:
                tgt = GPUTarget("hip", arch, 64)
                if tb.backends["amd"].compiler.supports_target(tgt):
                    cases.append((tgt, is_fnuz, arch))
            except Exception:
                pass
    if not cases:
        pytest.skip("No offline FP8 Triton target available.")
    for tgt, is_fnuz, lbl in cases:
        q_ty = "*fp8e4b8" if is_fnuz else "*fp8e4nv"
        for dirty_ids_ty in ("*i32", "*i64"):
            src_mx = _make_ast_source(
                fn=_dirty_requant_mxfp8_kernel,
                signature={**mxfp8_sig_base, "dirty_ids_ptr": dirty_ids_ty, "q_ptr": q_ty},
                constexprs={
                    "LAYOUT_ID": 1, "BLOCK_K": 32, "FP8_IS_FNUZ": is_fnuz, "BLOCKS_PER_CTA": 8,
                },
            )
            comp_mx = triton.compile(src_mx, target=tgt, options={"num_warps": 2, "num_stages": 1})
            _assert_zero_spills(comp_mx, f"dirty_requant_mxfp8_fnuz={is_fnuz}_ids={dirty_ids_ty}@{lbl}")
            if not is_fnuz:
                src_nv = _make_ast_source(
                    fn=_dirty_requant_nvfp4_kernel,
                    signature={**nvfp4_sig_base, "dirty_ids_ptr": dirty_ids_ty},
                    constexprs={"LAYOUT_ID": 1, "BLOCK_PAIRS": 8, "BLOCKS_PER_CTA": 16},
                )
                comp_nv = triton.compile(src_nv, target=tgt, options={"num_warps": 2, "num_stages": 1})
                _assert_zero_spills(comp_nv, f"dirty_requant_nvfp4_ids={dirty_ids_ty}@{lbl}")
@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_w2_1_tile2d_eight_arch_zero_spills() -> None:
    import triton
    from triton.backends.compiler import GPUTarget
    s_sig = {
        "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
        "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
        "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*i64", "lr_scale_ptr": "*fp32",
        "step_counter": "i64", "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32",
        "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
        "base_seed": "i64", "fp8_row_data_ptr": "*u8", "fp8_row_scale_ptr": "*u8", "amax_out_ptr": "*fp32",
        "n_cols": "i64", "tgt_ptr": "*bf16", "tgt_kahan_ptr": "*i8", "tau": "fp32", "tau_ptr": "*fp32",
        "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
    }
    m_sig = {
        "p_ptrs_ptr": "*i64", "g_ptrs_ptr": "*i64", "mq_ptrs_ptr": "*i64", "ms_ptrs_ptr": "*i64",
        "vq_ptrs_ptr": "*i64", "vs_ptrs_ptr": "*i64", "kahan_ptrs_ptr": "*i64", "cta_starts_ptr": "*i64",
        "n_blks_ptr": "*i64", "seeds_ptr": "*i64", "wds_ptr": "*fp32", "packed_tbl_ptr": "*u32",
        "sqrt_pair_u64_ptr": "*u64", "n_tensors": "i32", "lr": "fp32", "step_counter": "i64", "beta1": "fp32",
        "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32", "inv_sqrt_bc2": "fp32", "eps": "fp32",
        "eco_ef_gain": "fp32", "eco_ef_cap": "fp32", "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32",
        "cap_scalars_ptr": "*fp32", "delta_idx_slab_ptr": "*i32", "delta_val_slab_ptr": "*u16",
        "delta_cursors_ptr": "*i32", "delta_ovfs_ptr": "*i32", "delta_slab_offs_ptr": "*i64", "delta_caps_ptr": "*i64",
    }
    s_base = dict(IS_FIRST_STEP=False, USE_CAUTIOUS=True, M_STOCHASTIC=False, USE_L1_LUT=True, PHILOX_ROUNDS=7, CAPTURED_TENSORS=False, HAS_LR_PTR=False, HAS_LR_SCALE=False, CAPTURED_STEP=False, FP8_SUBMODE=0, SCALE_IS_INV=False, HAS_AMAX_OUT=False, TARGET_MODE=1, M_CODEBOOK=0, DELTA_MODE=0, SWIZZLE_32_4_4=False, CAUTIOUS_MAX_SCALE=0.0)
    m_base = dict(LOG2_T=4, P_IS_BF16=True, G_IS_BF16=True, IS_FIRST_STEP=False, USE_CAUTIOUS=True, M_STOCHASTIC=False, USE_L1_LUT=True, PHILOX_ROUNDS=7, M_CODEBOOK=0, CAPTURED_SCALARS=False, UNIFORM_CTAS_PER_TENSOR=0, DELTA_MODE=0, CAUTIOUS_MAX_SCALE=0.0)
    matrix = [
        *[("cuda", cc, 32, ".ca", 4, 4, 2, 16, (EPILOGUE_NONE, EPILOGUE_MONITOR)) for cc in (90, 100, 120)],
        *[("cuda", cc, 32, ".ca", 1, 1, 2, 8, (EPILOGUE_NONE,)) for cc in (80, 89)],
        ("hip", "gfx1101", 32, ".ca", 1, 1, 1, 8, (EPILOGUE_NONE,)),
        *[("hip", arch, 64, "", 1, 2, 1, 4, (EPILOGUE_NONE,)) for arch in ("gfx942", "gfx950")],
    ]
    for kind, arch, ws, cmod, tr, nw, ns, bpp, eps in matrix:
        tgt = GPUTarget(kind, arch, ws)
        for ep in eps:
            for wm in (1, 2):
                s_bpp = 1 if arch == "gfx942" else bpp
                cs = triton.compile(_make_ast_source(fn=zipsr_single_shell_kernel, signature=s_sig, constexprs={**s_base, "BLOCKS_PER_PROGRAM": s_bpp, "WEIGHT_MODE": wm, "LUT_CACHE_MOD": cmod, "EPILOGUE": ep, "TILE_ROWS": tr}), target=tgt, options={"num_warps": nw, "num_stages": ns})
                cm = triton.compile(_make_ast_source(fn=zipsr_multitensor_shell_kernel, signature=m_sig, constexprs={**m_base, "BLOCKS_PER_PROGRAM": bpp, "WEIGHT_MODE": wm, "LUT_CACHE_MOD": cmod, "EPILOGUE": ep, "TILE_ROWS": tr}), target=tgt, options={"num_warps": nw, "num_stages": ns})
                if arch in ("gfx942", "gfx950"):
                    assert ".wavefront_size: 64" in cs.asm["amdgcn"] and ".wavefront_size: 64" in cm.asm["amdgcn"]
                _assert_zero_spills(cs, f"w21_single_wm{wm}_ep{ep}_tr{tr}@{arch}")
                _assert_zero_spills(cm, f"w21_mt_wm{wm}_ep{ep}_tr{tr}@{arch}")

@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_fu_w1_nv_noftz_matrix() -> None:
    import re
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from zipsr_adamw.kernels.backend import supports_cuda_reflect_ftz
    from zipsr_adamw.kernels.shells import _zipsr_mt_cap_prep_kernel
    from zipsr_adamw.kernels.triton_moe3d import _apply_lazy_wd_catchup_kernel

    ptx_bad_rx = re.compile(r"\.(approx|ftz)\b")
    amd_bad_rx = re.compile(r"denormal-fp-math.*preserve-sign|\bv_rcp_f32\b|\bv_rsq_f32\b")
    leak_tokens = ("div.rn.f32", "sqrt.rn.f32", "cvt.rmi.f32.f32", "cvt.rpi.f32.f32")
    has_t1 = supports_cuda_reflect_ftz(available=True)

    s_sig = {
        "p_ptr": "*bf16", "g_ptr": "*bf16", "m_q_ptr": "*u8", "m_scale_ptr": "*fp32", "v_q_ptr": "*u8",
        "v_scale_ptr": "*fp32", "kahan_ptr": "*i8", "packed_tbl_ptr": "*u32", "sqrt_pair_u64_ptr": "*u64",
        "n_elements": "i64", "lr": "fp32", "lr_ptr": "*fp32", "step_ptr": "*i64", "lr_scale_ptr": "*fp32",
        "step_counter": "i64", "beta1": "fp32", "beta2": "fp32", "inv_bc1": "fp32", "bc1": "fp32",
        "inv_sqrt_bc2": "fp32", "eps": "fp32", "weight_decay": "fp32", "eco_ef_gain": "fp32", "eco_ef_cap": "fp32",
        "base_seed": "i64", "fp8_row_data_ptr": "*u8", "fp8_row_scale_ptr": "*u8", "amax_out_ptr": "*fp32",
        "n_cols": "i64", "tgt_ptr": "*bf16", "tgt_kahan_ptr": "*i8", "tau": "fp32", "tau_ptr": "*fp32",
        "monitor_row_ptr": "*fp32", "monitor_cnt_ptr": "*fp32", "delta_desc_ptr": "*i64",
        "dirty_bitmap_ptr": "*u32", "global_block_offset": "i64",
    }
    prep_sig = {
        "step_ptrs_ptr": "*i64", "n_tensors": "i32", "lr_ptr": "*fp32", "lr_val": "fp32",
        "beta1": "fp32", "beta2": "fp32", "cap_scalars_ptr": "*fp32", "delta_counters_ptr": "*i32",
    }
    cu_sig = {
        "p_ptr": "*bf16", "kahan_ptr": "*i8", "mask_ptr": "*u8", "catchup_ptr": "*fp32", "expert_numel": "i64",
    }
    emb_sig = {
        "p_ptr": "*fp32", "g_ptr": "*fp32", "v_row_ptr": "*fp32", "m_q_ptr": "*i8", "m_scale_ptr": "*fp32",
        "rows": "i32", "cols": "i32", "n_blk": "i32", "inv_cols": "fp32", "lr": "fp32", "beta1": "fp32",
        "one_m_beta1": "fp32", "beta2": "fp32", "one_m_beta2": "fp32", "inv_bc1": "fp32",
        "inv_sqrt_bc2": "fp32", "eps": "fp32", "wd": "fp32", "lr_scale_ptr": "*fp32", "step_ptr": "*fp32",
        "base_seed": "i64", "step_counter": "i32",
    }
    muon_sig = {
        "g_ptr": "*bf16", "mq_ptr": "*i8", "ms_ptr": "*u8", "out_ptr": "*bf16",
        "rows": "i64", "cols": "i64", "n_blk": "i64", "beta": "fp32", "one_m_beta": "fp32",
    }

    cuda_targets = []
    if "nvidia" in tb.backends:
        for cc in (89, 90, 100, 120):
            tgt = GPUTarget("cuda", cc, 32)
            if tb.backends["nvidia"].compiler.supports_target(tgt):
                cuda_targets.append(tgt)
    hip_targets = []
    if "amd" in tb.backends:
        for arch, ws in (("gfx1101", 32), ("gfx942", 64), ("gfx950", 64)):
            tgt = GPUTarget("hip", arch, ws)
            if tb.backends["amd"].compiler.supports_target(tgt):
                hip_targets.append(tgt)
    if not cuda_targets and not hip_targets:
        pytest.skip("No offline CUDA or HIP Triton backends available.")

    def _check_asm(comp: object, is_hip: bool, label: str) -> None:
        _assert_zero_spills(comp, label)
        asm = getattr(comp, "asm", {}) or {}
        if is_hip:
            for key in ("amdgcn", "llir"):
                txt = asm.get(key, "")
                assert not amd_bad_rx.search(txt), f"{label}: bad AMDGCN/LLIR math op in {key}"
                for tok in leak_tokens:
                    assert tok not in txt, f"{label}: leaked inline PTX token {tok!r} in {key}"
        else:
            ptx = asm.get("ptx", "")
            assert ptx, f"{label}: empty PTX"
            assert not ptx_bad_rx.search(ptx), f"{label}: found .approx/.ftz in PTX"

    modes_cuda = [(True, {}, "t2")]
    if has_t1:
        modes_cuda.append((False, {"enable_reflect_ftz": False}, "t1"))

    for tgt in cuda_targets:
        for nv_ptx, extra_opt, tag in modes_cuda:
            opts_1 = {"num_warps": 1, "num_stages": 1, **extra_opt}
            opts_2 = {"num_warps": 2, "num_stages": 1, **extra_opt}
            opts_4 = {"num_warps": 4, "num_stages": 1, **extra_opt}
            _check_asm(
                triton.compile(_make_ast_source(fn=_zipsr_mt_cap_prep_kernel, signature=prep_sig, constexprs={"LR_FROM_PTR": True, "BLOCK": 128, "RESET_DELTA_COUNTERS": False, "NV_NOFTZ_PTX": nv_ptx}), target=tgt, options=opts_1),
                False, f"mt_cap_prep_{tag}@{tgt}",
            )
            _check_asm(
                triton.compile(_make_ast_source(fn=_apply_lazy_wd_catchup_kernel, signature=cu_sig, constexprs={"HAS_KAHAN": True, "BLOCK": 256, "NV_NOFTZ_PTX": nv_ptx}), target=tgt, options=opts_2),
                False, f"lazy_wd_catchup_{tag}@{tgt}",
            )
            _check_asm(
                triton.compile(_make_ast_source(fn=zipsr_single_shell_kernel, signature=s_sig, constexprs={"BLOCKS_PER_PROGRAM": 1, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True, "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True, "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": ".ca", "EPILOGUE": EPILOGUE_NONE, "FP8_SUBMODE": 0, "SCALE_IS_INV": False, "HAS_AMAX_OUT": False, "TARGET_MODE": 0, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1, "IN_PLACE_DONATED": True, "SKIP_ZERO_DIRTY_STORE": False, "HAS_DIRTY_BITMAP": False, "HAS_GLOBAL_BLOCK_OFFSET": False, "NV_NOFTZ_PTX": nv_ptx}), target=tgt, options=opts_2),
                False, f"single_wm2_{tag}@{tgt}",
            )
            _check_asm(
                triton.compile(_make_ast_source(fn=_emb_row_v_fp32_m_int8_kernel, signature=emb_sig, constexprs={"IS_FIRST": False, "IS_BF16_P": False, "IS_BF16_G": False, "BLOCK_C": 128, "HAS_LR_SCALE": True, "CAPTURED_STEP": True, "USE_BF16_SR": True, "PHILOX_ROUNDS": 7, "NV_NOFTZ_PTX": nv_ptx}), target=tgt, options=opts_4),
                False, f"emb_rowv_{tag}@{tgt}",
            )
            _check_asm(
                triton.compile(_make_ast_source(fn=_muon_int8_momentum_prepare_kernel, signature=muon_sig, constexprs={"IS_FIRST": False, "NESTEROV": True, "IS_E8M0": True, "BLOCK_C": 128, "NV_NOFTZ_PTX": nv_ptx}), target=tgt, options=opts_1),
                False, f"muon_prep_e8m0_{tag}@{tgt}",
            )

    for tgt in hip_targets:
        cmod = "" if getattr(tgt, "arch", "") in ("gfx942", "gfx950") else ".ca"
        nw_emb = 1 if getattr(tgt, "warp_size", 32) == 64 else 4
        _check_asm(
            triton.compile(_make_ast_source(fn=_zipsr_mt_cap_prep_kernel, signature=prep_sig, constexprs={"LR_FROM_PTR": True, "BLOCK": 128, "RESET_DELTA_COUNTERS": False, "NV_NOFTZ_PTX": False}), target=tgt, options={"num_warps": 1, "num_stages": 1}),
            True, f"mt_cap_prep_hip@{tgt}",
        )
        _check_asm(
            triton.compile(_make_ast_source(fn=_apply_lazy_wd_catchup_kernel, signature=cu_sig, constexprs={"HAS_KAHAN": True, "BLOCK": 256, "NV_NOFTZ_PTX": False}), target=tgt, options={"num_warps": 2, "num_stages": 1}),
            True, f"lazy_wd_catchup_hip@{tgt}",
        )
        _check_asm(
            triton.compile(_make_ast_source(fn=zipsr_single_shell_kernel, signature=s_sig, constexprs={"BLOCKS_PER_PROGRAM": 1, "IS_FIRST_STEP": False, "WEIGHT_MODE": 2, "USE_CAUTIOUS": True, "M_STOCHASTIC": False, "USE_L1_LUT": True, "PHILOX_ROUNDS": 7, "CAPTURED_TENSORS": True, "HAS_LR_PTR": True, "HAS_LR_SCALE": True, "CAPTURED_STEP": False, "LUT_CACHE_MOD": cmod, "EPILOGUE": EPILOGUE_NONE, "FP8_SUBMODE": 0, "SCALE_IS_INV": False, "HAS_AMAX_OUT": False, "TARGET_MODE": 0, "M_CODEBOOK": 0, "DELTA_MODE": 0, "SWIZZLE_32_4_4": False, "CAUTIOUS_MAX_SCALE": 0.0, "TILE_ROWS": 1, "IN_PLACE_DONATED": True, "SKIP_ZERO_DIRTY_STORE": False, "HAS_DIRTY_BITMAP": False, "HAS_GLOBAL_BLOCK_OFFSET": False, "NV_NOFTZ_PTX": False}), target=tgt, options={"num_warps": 2, "num_stages": 1}),
            True, f"single_wm2_hip@{tgt}",
        )
        _check_asm(
            triton.compile(_make_ast_source(fn=_emb_row_v_fp32_m_int8_kernel, signature=emb_sig, constexprs={"IS_FIRST": False, "IS_BF16_P": False, "IS_BF16_G": False, "BLOCK_C": 128, "HAS_LR_SCALE": True, "CAPTURED_STEP": True, "USE_BF16_SR": True, "PHILOX_ROUNDS": 7, "NV_NOFTZ_PTX": False}), target=tgt, options={"num_warps": nw_emb, "num_stages": 1}),
            True, f"emb_rowv_hip@{tgt}",
        )
        _check_asm(
            triton.compile(_make_ast_source(fn=_muon_int8_momentum_prepare_kernel, signature=muon_sig, constexprs={"IS_FIRST": False, "NESTEROV": True, "IS_E8M0": True, "BLOCK_C": 128, "NV_NOFTZ_PTX": False}), target=tgt, options={"num_warps": 1, "num_stages": 1}),
            True, f"muon_prep_e8m0_hip@{tgt}",
        )


@pytest.mark.skipif(not TRITON_ZIPSR_AVAILABLE, reason="triton not installed")
def test_offline_compile_c1_nv_noftz_zero_add_zero_regression() -> None:
    import re
    import triton
    import triton.backends as tb
    from triton.backends.compiler import GPUTarget
    from zipsr_adamw.kernels.backend import tl
    from zipsr_adamw.kernels.nv_noftz_math import nv_ceil, nv_div_rn, nv_floor, nv_sqrt_rn

    if "nvidia" not in tb.backends:
        pytest.skip("No offline NVIDIA Triton backend available.")

    @triton.jit
    def _c1_ops_regression_kernel(
        x_ptr, div_ptr, sqrt_ptr, flr_ptr, ceil_ptr, n,
        BLOCK: tl.constexpr = 32, NV_NOFTZ_PTX: tl.constexpr = True,
    ):
        offs = tl.arange(0, BLOCK)
        m = offs < n
        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
        d = nv_div_rn(x, 1.0, NV_NOFTZ_PTX)
        x_nn = tl.where(x < 0.0, 0.0, x)
        sq = nv_sqrt_rn(x_nn, NV_NOFTZ_PTX)
        fl = nv_floor(x, NV_NOFTZ_PTX)
        ce = nv_ceil(x, NV_NOFTZ_PTX)
        tl.store(div_ptr + offs, d, mask=m)
        tl.store(sqrt_ptr + offs, sq, mask=m)
        tl.store(flr_ptr + offs, fl, mask=m)
        tl.store(ceil_ptr + offs, ce, mask=m)

    add_zero_rx = re.compile(r"add\.(?:rn\.)?(?:ftz\.)?f32[^\n]*0f00000000")
    ptx_bad_rx = re.compile(r"\.(approx|ftz)\b")
    sig = {
        "x_ptr": "*fp32", "div_ptr": "*fp32", "sqrt_ptr": "*fp32",
        "flr_ptr": "*fp32", "ceil_ptr": "*fp32", "n": "i32",
    }
    compiled_any = False
    for cc in (89, 90, 100, 120):
        tgt = GPUTarget("cuda", cc, 32)
        if not tb.backends["nvidia"].compiler.supports_target(tgt):
            continue
        compiled_any = True
        comp = triton.compile(
            _make_ast_source(_c1_ops_regression_kernel, sig, {"BLOCK": 32, "NV_NOFTZ_PTX": True}),
            target=tgt,
            options={"num_warps": 4, "num_stages": 1},
        )
        _assert_zero_spills(comp, f"c1_ops_t2@{tgt}")
        ptx = comp.asm.get("ptx", "")
        assert ptx, f"c1_ops_t2@{tgt}: empty PTX"
        assert add_zero_rx.search(ptx) is None, f"c1_ops_t2@{tgt}: found add.f32 ..., 0f00000000"
        assert ptx_bad_rx.search(ptx) is None, f"c1_ops_t2@{tgt}: found .approx/.ftz"
    if not compiled_any:
        pytest.skip("No supported offline NVIDIA sm_89+ target available.")


def test_probe_signed_zero_and_subnormal_ulp_distance() -> None:
    import importlib.util
    from pathlib import Path
    import torch

    probe_path = Path(__file__).resolve().parents[3] / "scripts" / "probe_fu_w1_nv_noftz_l4.py"
    spec = importlib.util.spec_from_file_location("probe_fu_w1_nv_noftz_l4", probe_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pos0 = torch.tensor([0x00000000], dtype=torch.int32).view(torch.float32)
    neg0 = torch.tensor([-0x80000000], dtype=torch.int32).view(torch.float32)
    r_zero = mod._compare_tensors("neg0_vs_pos0", {"x": neg0}, {"x": pos0})
    assert r_zero["diff_bits"] == 1
    assert r_zero["max_ulp"] == 0
    assert r_zero["pass"] is False

    pos_sub = torch.tensor([0x00000001], dtype=torch.int32).view(torch.float32)
    neg_sub = torch.tensor([-0x7FFFFFFF], dtype=torch.int32).view(torch.float32)
    r_sub = mod._compare_tensors("neg_sub_vs_pos_sub", {"x": neg_sub}, {"x": pos_sub})
    assert r_sub["max_ulp"] == 2
    assert r_sub["pass"] is False
