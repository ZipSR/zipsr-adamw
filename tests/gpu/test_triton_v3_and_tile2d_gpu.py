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
"""GPU Triton v3, capturable multitensor, and dyn_signed codebook parity tests."""

from __future__ import annotations

from zipsr_adamw.kernels.backend import _triton_jit

import math
import pytest
import torch
import torch.nn as nn
from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.kernels import TRITON_ZIPSR_AVAILABLE, build_zipsr_v3_l1_tables, launch_zipsr_single_step
from zipsr_adamw.quant import DYN4_LEVELS_TUPLE, dyn4_sr_prob_and_quant_l1_nodiv_cpu, dyn4_sr_prob_and_quant_lut_ref
import os
import re
import tempfile
from pathlib import Path
from zipsr_adamw.kernels.shells import _zipsr_mt_cap_prep_kernel, zipsr_multitensor_shell_kernel
from zipsr_adamw.kernels.backend import (
    DYN_SIGNED_LEVELS_TUPLE, DYN_SIGNED_MIDS_TUPLE, iter_triton_compiled_kernels, quantize_m_rtn_codes, quantize_m_sr_codes,
    scan_kernel_spills, tl,
)
from zipsr_adamw.kernels.shells import zipsr_single_shell_kernel
from zipsr_adamw.kernels.triton_v3 import (
    _dequant_dynsigned_reg, _quant_dynsigned_rtn_reg_mul, _quant_dynsigned_sr_l1_mul, _quant_dynsigned_sr_reg_mul,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and TRITON_ZIPSR_AVAILABLE),
        reason="Requires CUDA/ROCm GPU and Triton",
    ),
]

def test_dyn4_sr_0_mismatch_100098_gpu(gpu_device: torch.device) -> None:
    """Verify Triton v3 reg_nodiv vs l1_nodiv vs reference on 100,098 values on GPU."""
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    from zipsr_adamw.kernels.triton_v3 import (
        _quant_zipsr_dyn4_l1_nodiv, _quant_zipsr_dyn4_reg_nodiv,
    )

    @triton.jit
    def _cmp_kernel(
        v_ptr,
        u_ptr,
        packed_tbl_ptr,
        sqrt_pair_ptr,
        q_reg_ptr,
        q_l1_ptr,
        n_elems,
        v_scale,
        inv_sqrt_bc2,
        eps,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elems
        v_pos = tl.load(v_ptr + offs, mask=mask, other=0.0)
        u_rand = tl.load(u_ptr + offs, mask=mask, other=0.0)
        inv_v_sc = 1.0 / v_scale
        sqrt_v_bc2 = tl.sqrt(tl.maximum(v_pos, 0.0)) * inv_sqrt_bc2
        inv_den = 1.0 / (sqrt_v_bc2 + eps)
        scale_sqrt_bc2 = tl.sqrt(v_scale) * inv_sqrt_bc2
        inv_scale_sqrt_bc2 = 1.0 / tl.maximum(scale_sqrt_bc2, 1e-30)
        q_reg = _quant_zipsr_dyn4_reg_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_scale, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand,
        )
        q_l1 = _quant_zipsr_dyn4_l1_nodiv(
            v_pos, sqrt_v_bc2, inv_den, inv_v_sc, v_scale, scale_sqrt_bc2, inv_scale_sqrt_bc2, eps, u_rand, packed_tbl_ptr,
            sqrt_pair_ptr, ".ca",
        )
        tl.store(q_reg_ptr + offs, q_reg, mask=mask)
        tl.store(q_l1_ptr + offs, q_l1, mask=mask)

    packed_tbl, sqrt_pair = build_zipsr_v3_l1_tables(gpu_device)
    gen = torch.Generator(device="cpu").manual_seed(20261220)
    boundary = torch.tensor(list(DYN4_LEVELS_TUPLE) * 6 + [0.0, 1.0], dtype=torch.float32)
    v_cpu = torch.cat([torch.empty(100_000).uniform_(0.0, 1.0, generator=gen), boundary])
    u_cpu = torch.empty(v_cpu.numel()).uniform_(0.0, 1.0, generator=gen)
    assert v_cpu.numel() == 100_098

    v_gpu = v_cpu.to(gpu_device)
    u_gpu = u_cpu.to(gpu_device)
    q_reg = torch.empty_like(v_gpu, dtype=torch.uint8)
    q_l1 = torch.empty_like(v_gpu, dtype=torch.uint8)
    inv_sbc2 = 1.0 / math.sqrt(0.05)
    _cmp_kernel[(triton.cdiv(v_cpu.numel(), 256),)](
        v_gpu,
        u_gpu,
        packed_tbl,
        sqrt_pair,
        q_reg,
        q_l1,
        v_cpu.numel(),
        1.0,
        inv_sbc2,
        1e-8,
        BLOCK=256,
    )
    torch.cuda.synchronize()
    assert int((q_reg != q_l1).sum().item()) == 0
    q_ref, _ = dyn4_sr_prob_and_quant_lut_ref(v_cpu, torch.ones_like(v_cpu), inv_sbc2, 1e-8, u_cpu)
    q_l1_cpu, _ = dyn4_sr_prob_and_quant_l1_nodiv_cpu(v_cpu, torch.ones_like(v_cpu), inv_sbc2, 1e-8, u_cpu)
    assert int((q_ref != q_l1_cpu).sum().item()) == 0

def test_triton_single_step_smoke_gpu(gpu_device: torch.device) -> None:
    n = 4096
    p = torch.randn(n, dtype=torch.bfloat16, device=gpu_device)
    g = torch.randn(n, dtype=torch.bfloat16, device=gpu_device)
    m_q = torch.full((n // 2,), 0x77, dtype=torch.uint8, device=gpu_device)
    m_sc = torch.full((n // 128,), 1e-12, dtype=torch.float32, device=gpu_device)
    v_q = torch.zeros(n // 2, dtype=torch.uint8, device=gpu_device)
    v_sc = torch.full((n // 128,), 1e-12, dtype=torch.float32, device=gpu_device)
    launch_zipsr_single_step(
        p,
        g,
        m_q,
        m_sc,
        v_q,
        v_sc,
        None,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        inv_bc1=10.0,
        bc1=0.1,
        inv_sqrt_bc2=1.0 / math.sqrt(0.001),
        eps=1e-8,
        weight_decay=0.1,
        eco_ef_gain=0.5,
        eco_ef_cap=2.0,
        base_seed=42,
        is_first_step=True,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(p.float()).all()

@pytest.mark.parametrize("mode", ("bf16_sr_noeco", "bf16_int8_kahan", "bf16_rtn_eco050"))
@pytest.mark.parametrize("use_mt", (False, True))
def test_triton_v3_modes_st_mt_zero_spills_gpu(
    gpu_device: torch.device, mode: str, use_mt: bool, assert_kernel_spills
) -> None:
    from zipsr_adamw.kernels.triton_v3 import (
        zipsr_adamw_4bit_multitensor_v3_kernel, zipsr_adamw_4bit_single_v3_kernel,
    )

    torch.manual_seed(17)
    n_layers = 4 if use_mt else 1
    model = nn.Sequential(*[nn.Linear(128, 128, bias=False) for _ in range(n_layers)]).to(
        device=gpu_device, dtype=torch.bfloat16
    )
    opt = ZipSRAdamW(
        model.parameters(),
        lr=1e-3,
        mode=mode,
        min_numel=128,
        use_triton=True,
        mt_max_numel=1_000_000 if use_mt else 0,
    )
    for _ in range(2):
        x = torch.randn(4, 128, device=gpu_device, dtype=torch.bfloat16)
        model(x).float().sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    for p in model.parameters():
        assert torch.isfinite(p.float()).all()
    assert_kernel_spills(
        (zipsr_adamw_4bit_single_v3_kernel, zipsr_adamw_4bit_multitensor_v3_kernel),
        f"triton_v3:{mode}:mt={use_mt}",
    )

def _make_params_and_grads(
    shapes: list[tuple[int, ...]],
    device: torch.device,
    seed: int = 123,
) -> tuple[list[nn.Parameter], list[torch.Tensor]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    params = [nn.Parameter(torch.randn(s, device=device, dtype=torch.bfloat16, generator=gen)) for s in shapes]
    grads = [torch.randn(s, device=device, dtype=torch.bfloat16, generator=gen) * 0.1 for s in shapes]
    for p, g in zip(params, grads, strict=True):
        p.grad = g
    return params, grads

def _count_capture_kernel_launches(fn) -> tuple[int, int]:
    """Return `(triton_module_launches, total_gpu_launches)` captured inside `fn()`."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
    counts = {e.key: int(e.count) for e in prof.key_averages()}
    mod_launches = counts.get("hipModuleLaunchKernel", 0) + counts.get("cuLaunchKernel", 0)
    # Subtract the 2 Philox RNG FillFunctor setup kernels emitted by torch.cuda.graph().
    runtime_launches = max(0, counts.get("hipLaunchKernel", 0) + counts.get("cudaLaunchKernel", 0))
    return mod_launches, mod_launches + runtime_launches

def _count_graph_kernel_nodes(graph: torch.cuda.CUDAGraph) -> int | None:
    """Return kernel node count from `CUDAGraph.debug_dump` DOT output if supported."""
    if not hasattr(graph, "debug_dump"):
        return None
    graph.enable_debug_mode()
    fd, tmp_path = tempfile.mkstemp(suffix=".dot")
    os.close(fd)
    try:
        graph.debug_dump(tmp_path)
        if not Path(tmp_path).exists():
            return None
        text = Path(tmp_path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    labels = re.findall(r'label="([^"]*)"', text)
    if not labels:
        return None
    kernel_labels = [
        lbl
        for lbl in labels
        if "KERNEL" in lbl.upper()
        or "zipsr" in lbl.lower()
        or "add_" in lbl.lower()
        or "aten::" in lbl.lower()
        or "vectorized_elementwise" in lbl.lower()
        or "elementwise_kernel" in lbl.lower()
    ]
    return len(kernel_labels) if kernel_labels else len(labels)

def _count_replay_gpu_kernels(graph: torch.cuda.CUDAGraph) -> list[str]:
    """Return list of GPU kernel names observed when replaying `graph`."""
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    names: list[str] = []
    for e in prof.key_averages():
        if e.device_type == torch.autograd.DeviceType.CUDA and getattr(e, "count", 0) > 0:
            names.append(f"{e.count}x {e.key}")
    return names

def _count_stale_g_refs(opt: ZipSRAdamW) -> int:
    stale = 0
    for bucket in opt._mt_cache.values():
        for entry in bucket.get("entries", []):
            if entry.get("g") is not None:
                stale += 1
    return stale

def test_capturable_mt_cudagraph_node_count_parity_and_replay_gpu(
    gpu_device: torch.device, assert_kernel_spills
) -> None:
    shapes = [(1024, 1024)] * 64
    p_mt, g_mt = _make_params_and_grads(shapes, gpu_device, seed=7)
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_mt]
    g_ref = [g.detach().clone() for g in g_mt]
    for p, g in zip(p_ref, g_ref, strict=True):
        p.grad = g

    lr_mt = torch.tensor(1e-3, device=gpu_device, dtype=torch.float32)
    lr_ref = torch.tensor(1e-3, device=gpu_device, dtype=torch.float32)

    # Warm up Triton compilation + cache on a throwaway optimizer with identical topology.
    p_wu, _ = _make_params_and_grads(shapes, gpu_device, seed=99)
    opt_wu = ZipSRAdamW(
        p_wu,
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=-1,
        global_seed=42,
    )
    opt_wu.step()
    opt_wu_ref = ZipSRAdamW(
        [nn.Parameter(p.detach().clone()) for p in p_wu],
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=0,
        global_seed=42,
    )
    for pr, pw in zip(opt_wu_ref.param_groups[0]["params"], p_wu, strict=True):
        pr.grad = pw.grad.detach().clone()
    opt_wu_ref.step()
    torch.cuda.synchronize()
    del opt_wu, opt_wu_ref, p_wu

    opt_mt = ZipSRAdamW(p_mt, lr=lr_mt, capturable=True, mt_max_numel=-1, global_seed=42)
    opt_ref = ZipSRAdamW(p_ref, lr=lr_ref, capturable=True, mt_max_numel=0, global_seed=42)

    # Pre-initialize state and MT bucket outside graph capture while keeping step == 0.
    for p in p_mt:
        st, _ = opt_mt._get_or_init_state(p, opt_mt.param_groups[0], use_fp32_state=False, capturable=True)
        assert float(st["step"].item()) == 0.0
    for p in p_ref:
        st, _ = opt_ref._get_or_init_state(p, opt_ref.param_groups[0], use_fp32_state=False, capturable=True)
        assert float(st["step"].item()) == 0.0

    # Pre-populate MT bucket tables before capture using a 0.0-lr? No, use step=-1?
    # Build bucket directly with exact same helper signature before capture.
    from zipsr_adamw.core.primitives import is_triton_device
    from zipsr_adamw.kernels.dispatch import enqueue_mt_if_eligible
    from zipsr_adamw.kernels.triton_v3 import validate_triton_kernel_dtypes

    tmp_buckets: dict = {}
    grp = opt_mt.param_groups[0]
    for i, p in enumerate(p_mt):
        ok = enqueue_mt_if_eligible(
            opt_mt,
            tmp_buckets,
            p,
            p,
            p.grad,
            grp,
            opt_mt.state[p],
            i,
            i,
            lr=lr_mt,
            b1=0.9,
            b2=0.999,
            eps=1e-8,
            wd=0.01,
            triton_available=True,
            is_triton_device_fn=is_triton_device,
            validate_dtypes_fn=validate_triton_kernel_dtypes,
            capturable=True,
        )
        assert ok
    assert len(tmp_buckets) == 1
    m_items = next(iter(tmp_buckets.values()))
    assert len(m_items) == 64
    dev = gpu_device
    cur_s = torch.cuda.current_stream(dev)
    s_key = int(getattr(cur_s, "cuda_stream", id(cur_s)))
    from zipsr_adamw.kernels.backend import resolve_backend_profile

    bpp_mt = resolve_backend_profile(dev).blocks_per_program_mt
    topo_key = (
        str(dev),
        s_key,
        bpp_mt,
        True,
        True,
        m_items[0]["eff_mode"],
        m_items[0]["use_cautious"],
        opt_mt.m_codebook,
        True,
        tuple(id(it["p_local"]) for it in m_items),
    )
    bucket = opt_mt._build_or_get_mt_bucket(topo_key, m_items, blocks_per_program=bpp_mt)
    assert bucket["uniform_ctas_per_tensor"] > 0
    for entry in bucket["entries"]:
        entry["g"] = None
    assert _count_stale_g_refs(opt_mt) == 0

    # Verify zero Triton kernel launches beyond 2 (prep + MT) during CUDA Graph capture.
    import zipsr_adamw.kernels.triton_v3 as tv3

    launch_counts = {"prep": 0, "mt": 0, "single": 0}
    orig_prep = tv3._zipsr_mt_cap_prep_kernel
    orig_mt = tv3.zipsr_adamw_4bit_multitensor_v3_kernel
    orig_single = tv3.zipsr_adamw_4bit_single_v3_kernel

    class _CountingKernel:
        def __init__(self, inner, key):
            self._inner = inner
            self._key = key

        def __getitem__(self, grid):
            launch_counts[self._key] += 1
            return self._inner[grid]

        def __getattr__(self, name):
            return getattr(self._inner, name)

    # Note: launch_zipsr_multitensor_step passes kernel_fn to triton_launch_kwargs,
    # so only wrap __getitem__ via monkeypatch on the module reference after warm build.
    orig_mt_launch = tv3.launch_zipsr_multitensor_step
    orig_single_launch = tv3.launch_zipsr_single_step

    def _wrapped_mt(*args, **kwargs):
        launch_counts["mt"] += 1
        return orig_mt_launch(*args, **kwargs)

    def _wrapped_single(*args, **kwargs):
        launch_counts["single"] += 1
        return orig_single_launch(*args, **kwargs)

    # Capture MT graph on step 0 -> 1.
    graph_mt = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    # Patch imported refs in optim / step_dispatch by capturing launch_zipsr_* calls.
    import zipsr_adamw.optim as opt_mod

    orig_opt_mt = opt_mod.launch_zipsr_multitensor_step
    orig_opt_s = opt_mod.launch_zipsr_single_step

    def _capture(g: torch.cuda.CUDAGraph, opt: ZipSRAdamW) -> None:
        g.enable_debug_mode()
        with torch.cuda.graph(g):
            opt.step()

    opt_mod.launch_zipsr_multitensor_step = _wrapped_mt
    opt_mod.launch_zipsr_single_step = _wrapped_single
    try:
        mt_mod_launches, mt_total_launches = _count_capture_kernel_launches(lambda: _capture(graph_mt, opt_mt))
    finally:
        opt_mod.launch_zipsr_multitensor_step = orig_opt_mt
        opt_mod.launch_zipsr_single_step = orig_opt_s
        _ = (orig_prep, orig_mt, orig_single)

    assert launch_counts["mt"] == 1, f"Expected 1 MT launch, got {launch_counts}"
    assert launch_counts["single"] == 0, f"Expected 0 single launches, got {launch_counts}"
    assert _count_stale_g_refs(opt_mt) == 0

    graph_ref = torch.cuda.CUDAGraph()
    launch_counts_ref = {"mt": 0, "single": 0}
    opt_mod.launch_zipsr_multitensor_step = lambda *a, **kw: (
        launch_counts_ref.__setitem__("mt", launch_counts_ref["mt"] + 1) or orig_opt_mt(*a, **kw)
    )
    opt_mod.launch_zipsr_single_step = lambda *a, **kw: (
        launch_counts_ref.__setitem__("single", launch_counts_ref["single"] + 1) or orig_opt_s(*a, **kw)
    )
    try:
        ref_mod_launches, ref_total_launches = _count_capture_kernel_launches(lambda: _capture(graph_ref, opt_ref))
    finally:
        opt_mod.launch_zipsr_multitensor_step = orig_opt_mt
        opt_mod.launch_zipsr_single_step = orig_opt_s

    assert launch_counts_ref["single"] == 64
    assert launch_counts_ref["mt"] == 0

    mt_nodes = _count_graph_kernel_nodes(graph_mt)
    ref_nodes = _count_graph_kernel_nodes(graph_ref)
    print(
        f"CUDAGraph launches: MT=(mod={mt_mod_launches}, tot={mt_total_launches}) "
        f"vs ref=(mod={ref_mod_launches}, tot={ref_total_launches}) "
        f"DOT=(MT={mt_nodes}, ref={ref_nodes})"
    )
    assert mt_mod_launches == 2, f"Expected 2 Triton kernel launches in MT graph, got {mt_mod_launches}"
    assert ref_mod_launches == 64, f"Expected 64 Triton launches in ref graph, got {ref_mod_launches}"
    assert ref_total_launches >= 128
    if mt_nodes is not None and ref_nodes is not None:
        assert mt_nodes == 2
        assert ref_nodes >= 120

    # Replay 3 times (0 -> 1 -> 2 -> 3) with in-place grad mutations between replays.
    for expected_step in (1.0, 2.0, 3.0):
        if expected_step > 1.0:
            gen_r = torch.Generator(device=gpu_device).manual_seed(int(1000 + expected_step))
            for gm, gr in zip(g_mt, g_ref, strict=True):
                new_g = torch.randn(gm.shape, device=gpu_device, dtype=gm.dtype, generator=gen_r) * 0.2
                gm.copy_(new_g)
                gr.copy_(new_g)
        graph_mt.replay()
        graph_ref.replay()
        torch.cuda.synchronize()

        for idx, (pm, pr) in enumerate(zip(p_mt, p_ref, strict=True)):
            sm = opt_mt.state[pm]
            sr = opt_ref.state[pr]
            assert float(sm["step"].item()) == expected_step, f"param {idx} step={sm['step'].item()} != {expected_step}"
            assert float(sr["step"].item()) == expected_step
            assert torch.equal(pm, pr), (
                f"step {expected_step} param {idx} mismatch: max_diff={(pm.float() - pr.float()).abs().max().item()}"
            )
            for k in ("m_q", "m_scale", "v_q", "v_scale"):
                assert torch.equal(sm[k], sr[k]), f"step {expected_step} param {idx} {k} mismatch"

    opt_mt.zero_grad(set_to_none=True)
    assert _count_stale_g_refs(opt_mt) == 0
    assert_kernel_spills(
        (_zipsr_mt_cap_prep_kernel, zipsr_multitensor_shell_kernel),
        "capturable_mt_kernels",
    )

def test_capturable_mt_invalid_lr_guard_gpu(gpu_device: torch.device) -> None:
    shapes = [(256, 256)] * 8
    params, grads = _make_params_and_grads(shapes, gpu_device, seed=19)
    lr_t = torch.tensor(1e-3, device=gpu_device, dtype=torch.float32)
    opt = ZipSRAdamW(params, lr=lr_t, capturable=True, mt_max_numel=-1, global_seed=11)
    # Warm up step 1
    opt.step()
    torch.cuda.synchronize()
    saved_p = [p.detach().clone() for p in params]
    saved_steps = [float(opt.state[p]["step"].item()) for p in params]
    assert all(s == 1.0 for s in saved_steps)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        opt.step()

    for bad_val in (float("nan"), -1.0, float("inf"), float(torch.finfo(torch.float32).max)):
        lr_t.fill_(bad_val)
        graph.replay()
        torch.cuda.synchronize()
        for p, sp in zip(params, saved_p, strict=True):
            assert torch.equal(p, sp), f"bad lr={bad_val} mutated weight!"
            assert float(opt.state[p]["step"].item()) == 1.0, f"bad lr={bad_val} mutated step!"

    # Restore valid lr and confirm recovery advances to step 2.
    lr_t.fill_(1e-3)
    graph.replay()
    torch.cuda.synchronize()
    assert all(float(opt.state[p]["step"].item()) == 2.0 for p in params)
    assert any(not torch.equal(p, sp) for p, sp in zip(params, saved_p, strict=True))
    assert _count_stale_g_refs(opt) == 0
    _ = grads

@pytest.mark.parametrize("m_codebook", ["nf4", "dyn_signed"])
@pytest.mark.parametrize("mode", ["bf16_sr_noeco", "bf16_int8_kahan"])
@pytest.mark.parametrize("use_tensor_lr", [True, False])
def test_capturable_mt_nonuniform_codebook_mode_and_float_lr_gpu(
    gpu_device: torch.device,
    m_codebook: str,
    mode: str,
    use_tensor_lr: bool,
) -> None:
    shapes = [(256, 256), (512, 128), (1024, 128), (256, 512)]
    p_mt, _ = _make_params_and_grads(shapes, gpu_device, seed=31)
    p_ref = [nn.Parameter(p.detach().clone()) for p in p_mt]
    for pm, pr in zip(p_mt, p_ref, strict=True):
        pr.grad = pm.grad.detach().clone()

    lr_mt: float | torch.Tensor = torch.tensor(2e-3, device=gpu_device, dtype=torch.float32) if use_tensor_lr else 2e-3
    lr_ref: float | torch.Tensor = torch.tensor(2e-3, device=gpu_device, dtype=torch.float32) if use_tensor_lr else 2e-3
    opt_mt = ZipSRAdamW(
        p_mt,
        lr=lr_mt,
        capturable=True,
        m_codebook=m_codebook,
        mode=mode,
        mt_max_numel=-1,
        global_seed=5,
    )
    opt_ref = ZipSRAdamW(
        p_ref,
        lr=lr_ref,
        capturable=True,
        m_codebook=m_codebook,
        mode=mode,
        mt_max_numel=0,
        global_seed=5,
    )

    # First eager step initializes and builds non-uniform MT bucket (`uniform_ctas_per_tensor == 0`).
    opt_mt.step()
    opt_ref.step()
    torch.cuda.synchronize()
    assert len(opt_mt._mt_cache) == 1
    bucket = next(iter(opt_mt._mt_cache.values()))
    assert bucket["uniform_ctas_per_tensor"] == 0

    g_mt = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mt):
        opt_mt.step()
    g_ref = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ref):
        opt_ref.step()

    for expected_step in (2.0, 3.0):
        g_mt.replay()
        g_ref.replay()
        torch.cuda.synchronize()
        for pm, pr in zip(p_mt, p_ref, strict=True):
            assert float(opt_mt.state[pm]["step"].item()) == expected_step
            assert torch.equal(pm, pr), (
                f"({m_codebook},{mode},tensor_lr={use_tensor_lr}) "
                f"step {expected_step} max_diff={(pm.float() - pr.float()).abs().max().item()}"
            )
    assert _count_stale_g_refs(opt_mt) == 0

def test_capturable_mt_size1_bucket_fallback_gpu(gpu_device: torch.device) -> None:
    p_mt, _ = _make_params_and_grads([(512, 256)], gpu_device, seed=55)
    p_ref = [nn.Parameter(p_mt[0].detach().clone())]
    p_ref[0].grad = p_mt[0].grad.detach().clone()
    opt_mt = ZipSRAdamW(
        p_mt,
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=-1,
        global_seed=9,
    )
    opt_ref = ZipSRAdamW(
        p_ref,
        lr=torch.tensor(1e-3, device=gpu_device, dtype=torch.float32),
        capturable=True,
        mt_max_numel=0,
        global_seed=9,
    )
    opt_mt.step()
    opt_ref.step()
    torch.cuda.synchronize()
    assert len(opt_mt._mt_cache) == 0
    assert float(opt_mt.state[p_mt[0]]["step"].item()) == 1.0
    assert torch.equal(p_mt[0], p_ref[0])

@_triton_jit
def _dynsigned_helper_probe_kernel(
    x_ptr,
    u_ptr,
    tbl_ptr,
    out_rtn_ptr,
    out_sr_reg_ptr,
    out_sr_l1_ptr,
    out_deq_ptr,
    n_el,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_el
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    u = tl.load(u_ptr + offs, mask=mask, other=0.0)
    c_rtn = _quant_dynsigned_rtn_reg_mul(x, 1.0)
    c_sr_reg = _quant_dynsigned_sr_reg_mul(x, 1.0, u)
    c_sr_l1 = _quant_dynsigned_sr_l1_mul(x, 1.0, u, tbl_ptr, LUT_CACHE_MOD=".ca")
    d_rtn = _dequant_dynsigned_reg(c_rtn.to(tl.int32))
    tl.store(out_rtn_ptr + offs, c_rtn, mask=mask)
    tl.store(out_sr_reg_ptr + offs, c_sr_reg, mask=mask)
    tl.store(out_sr_l1_ptr + offs, c_sr_l1, mask=mask)
    tl.store(out_deq_ptr + offs, d_rtn, mask=mask)

def test_dynsigned_triton_helpers_bitwise_parity() -> None:
    device = torch.device("cuda")
    mids = torch.tensor(DYN_SIGNED_MIDS_TUPLE, dtype=torch.float32, device=device)
    lvls = torch.tensor(DYN_SIGNED_LEVELS_TUPLE, dtype=torch.float32, device=device)
    eps_t = torch.tensor([-1e-6, -1e-7, 0.0, 1e-7, 1e-6], dtype=torch.float32, device=device)
    pts = [torch.linspace(-1.05, 1.05, 4096, dtype=torch.float32, device=device)]
    for m in mids:
        pts.append(m + eps_t)
    pts.append(lvls)
    x = torch.cat(pts, dim=0)
    torch.manual_seed(2026)
    u = torch.rand_like(x)
    tbl, _ = build_zipsr_v3_l1_tables(device, m_codebook="dyn_signed")
    out_rtn = torch.empty(x.numel(), dtype=torch.uint8, device=device)
    out_sr_reg = torch.empty(x.numel(), dtype=torch.uint8, device=device)
    out_sr_l1 = torch.empty(x.numel(), dtype=torch.uint8, device=device)
    out_deq = torch.empty(x.numel(), dtype=torch.float32, device=device)
    grid = ((x.numel() + 255) // 256,)
    _dynsigned_helper_probe_kernel[grid](x, u, tbl, out_rtn, out_sr_reg, out_sr_l1, out_deq, x.numel(), BLOCK=256)
    ones = torch.ones_like(x)
    ref_rtn = quantize_m_rtn_codes(x, ones, "dyn_signed")
    ref_sr = quantize_m_sr_codes(x, ones, u, "dyn_signed")
    assert torch.equal(out_rtn, ref_rtn)
    assert torch.equal(out_sr_reg, ref_sr)
    assert torch.equal(out_sr_l1, ref_sr)
    assert torch.equal(out_deq, lvls[ref_rtn.long()])

@pytest.mark.parametrize("m_nf4_sr", (False,))
@pytest.mark.parametrize("use_l1_lut", (True, False))
@pytest.mark.parametrize("use_cautious", (False, True))
def test_dynsigned_step_triton_vs_cpu_parity_and_zero_spills(
    m_nf4_sr: bool, use_l1_lut: bool, use_cautious: bool
) -> None:
    torch.manual_seed(7)
    w0 = (torch.randn(128, 256) * 0.02).to(torch.bfloat16)
    g0 = (torch.randn(128, 256) * 0.01).to(torch.bfloat16)

    p_cpu = nn.Parameter(w0.clone())
    opt_cpu = ZipSRAdamW(
        [p_cpu],
        lr=1e-3,
        use_cautious=use_cautious,
        m_nf4_sr=m_nf4_sr,
        m_codebook="dyn_signed",
        use_l1_lut=use_l1_lut,
        use_triton=False,
        warn_untagged_params=False,
    )
    p_gpu = nn.Parameter(w0.cuda().clone())
    opt_gpu = ZipSRAdamW(
        [p_gpu],
        lr=1e-3,
        use_cautious=use_cautious,
        m_nf4_sr=m_nf4_sr,
        m_codebook="dyn_signed",
        use_l1_lut=use_l1_lut,
        use_triton=True,
        warn_untagged_params=False,
    )
    for _ in range(3):
        p_cpu.grad = g0.clone()
        p_gpu.grad = g0.cuda().clone()
        opt_cpu.step()
        opt_gpu.step()
    torch.cuda.synchronize()
    assert torch.allclose(p_gpu.detach().cpu().float(), p_cpu.detach().float(), atol=2e-3, rtol=1e-2)
    # AMDGPU approximate FP32 reciprocal/div can differ by 1 ULP vs IEEE CPU at exact decimal
    # midpoints (e.g. +-0.325 = +-13/40) and BF16 SR boundaries; verify nibble diff <= 1 and rare.
    mc = opt_cpu.state[p_cpu]["m_q"].flatten()
    mg = opt_gpu.state[p_gpu]["m_q"].cpu().flatten()
    vc = opt_cpu.state[p_cpu]["v_q"].flatten()
    vg = opt_gpu.state[p_gpu]["v_q"].cpu().flatten()
    for lbl, tc, tg in (("m_q", mc, mg), ("v_q", vc, vg)):
        lo_d = ((tc & 0x0F).to(torch.int16) - (tg & 0x0F).to(torch.int16)).abs()
        hi_d = (((tc >> 4) & 0x0F).to(torch.int16) - ((tg >> 4) & 0x0F).to(torch.int16)).abs()
        max_nd = int(torch.maximum(lo_d, hi_d).max().item())
        mis_frac = float(((lo_d > 0).sum() + (hi_d > 0).sum()).item()) / float(tc.numel() * 2)
        assert max_nd <= 1, f"{lbl} max nibble diff {max_nd} > 1"
        assert mis_frac < 0.002, f"{lbl} mismatch fraction {mis_frac:.6f} >= 0.002"

    # Also verify exact bitwise parity between L1-LUT and register-tree paths on GPU.
    if use_l1_lut:
        p_reg = nn.Parameter(w0.cuda().clone())
        opt_reg = ZipSRAdamW(
            [p_reg],
            lr=1e-3,
            use_cautious=use_cautious,
            m_nf4_sr=m_nf4_sr,
            m_codebook="dyn_signed",
            use_l1_lut=False,
            use_triton=True,
            warn_untagged_params=False,
        )
        for _ in range(3):
            p_reg.grad = g0.cuda().clone()
            opt_reg.step()
        torch.cuda.synchronize()
        assert torch.equal(p_gpu.detach(), p_reg.detach())
        assert torch.equal(opt_gpu.state[p_gpu]["m_q"], opt_reg.state[p_reg]["m_q"])
        assert torch.equal(opt_gpu.state[p_gpu]["v_q"], opt_reg.state[p_reg]["v_q"])

    for kfn in (zipsr_single_shell_kernel, zipsr_multitensor_shell_kernel):
        for entry in iter_triton_compiled_kernels(kfn):
            spills, _ = scan_kernel_spills(entry[-1] if isinstance(entry, tuple) else entry)
            assert int(spills) == 0, f"Register spill ({spills}) in {kfn}"

def test_dynsigned_gpu_coupled_qv_outlier_and_gaussian() -> None:
    """RT1-P0-1 GPU regression: step-2 outlier & Gaussian N(0, 1e-5) never zero v when m!=0."""
    torch.manual_seed(101)
    for case in ("outlier", "gaussian"):
        p = nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16, device="cuda") * 0.02)
        opt = ZipSRAdamW([p], lr=1e-3, m_codebook="dyn_signed", use_triton=True, warn_untagged_params=False)
        for step in range(4):
            if case == "outlier":
                g = torch.randn_like(p) * 1e-4
                if step == 0:
                    g[0, 0] = 50.0
                elif step == 1:
                    g[0, 0] = 0.0
            else:
                g = torch.randn_like(p) * 1e-5
            p.grad = g.to(torch.bfloat16)
            opt.step()
            st = opt.state[p]
            mq = st["m_q"].cpu().flatten()
            vq = st["v_q"].cpu().flatten()
            m_nib = torch.stack((mq & 0x0F, (mq >> 4) & 0x0F), dim=1).flatten()
            v_nib = torch.stack((vq & 0x0F, (vq >> 4) & 0x0F), dim=1).flatten()
            if case == "outlier" and step >= 1:
                # Nonzero momentum entries must never be paired with v_code == 0.
                assert not bool(((m_nib != 7) & (v_nib == 0)).any().item())
        assert torch.isfinite(p).all()
