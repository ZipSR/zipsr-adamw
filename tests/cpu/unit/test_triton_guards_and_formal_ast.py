# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Consolidated CPU test suite (test_triton_guards_and_formal_ast, test_r3_p2_safetensors_and_formal, test_single_step_tile_rows_clamp)."""
from __future__ import annotations
import ast
import struct
import subprocess
import sys
import types
from pathlib import Path
import pytest
import torch
from zipsr_adamw.core import schema
from zipsr_adamw.kernels import backend, epilogue_delta_ema, triton_moe3d, triton_v3
REPO_ROOT = Path(__file__).resolve().parents[3]
def _make_delta_buffers() -> epilogue_delta_ema.DeltaBuffers:
    return epilogue_delta_ema.DeltaBuffers(
        idx_i32=torch.zeros(64, dtype=torch.int32),
        val_u16=torch.zeros(64, dtype=torch.uint16),
        cursor_i32=torch.zeros(1, dtype=torch.int32),
        overflow_i32=torch.zeros(1, dtype=torch.int32),
        max_entries=64,
    )
def _make_packed_state(n_el: int = 256) -> dict[str, object]:
    n_blk = n_el // 128
    return {
        "step": 0,
        "m_q": torch.zeros(n_el // 2, dtype=torch.uint8),
        "m_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
        "v_q": torch.zeros(n_el // 2, dtype=torch.uint8),
        "v_scale": torch.full((n_blk,), 1e-6, dtype=torch.float32),
    }
def test_validate_dirty_bitmap_and_delta_epilogue_entry() -> None:
    p = torch.ones(256, dtype=torch.bfloat16)
    g = torch.ones(256, dtype=torch.bfloat16)
    st = _make_packed_state(256)
    db = _make_delta_buffers()
    assert backend.validate_dirty_bitmap(torch.zeros(1, dtype=torch.uint32), 256, p.device, 128) == 1
    with pytest.raises(TypeError):
        backend.validate_dirty_bitmap(torch.zeros(1, dtype=torch.int8), 256, p.device, 128)
    with pytest.raises(ValueError, match="contiguous"):
        backend.validate_dirty_bitmap(torch.zeros(4, dtype=torch.uint32)[::2], 256, p.device, 128)
    with pytest.raises(ValueError, match="numel"):
        backend.validate_dirty_bitmap(torch.zeros(0, dtype=torch.uint32), 256, p.device, 128)
    prev_avail = epilogue_delta_ema.TRITON_ZIPSR_AVAILABLE
    epilogue_delta_ema.TRITON_ZIPSR_AVAILABLE = True
    try:
        with pytest.raises(TypeError):
            epilogue_delta_ema.launch_zipsr_delta_epilogue_step(p, g, st, db, lr=1e-3, dirty_bitmap=torch.zeros(1, dtype=torch.int8))
        with pytest.raises(ValueError, match="contiguous"):
            epilogue_delta_ema.launch_zipsr_delta_epilogue_step(p, g, st, db, lr=1e-3, dirty_bitmap=torch.zeros(4, dtype=torch.uint32)[::2])
        with pytest.raises(ValueError, match="numel"):
            epilogue_delta_ema.launch_zipsr_delta_epilogue_step(p, g, st, db, lr=1e-3, dirty_bitmap=torch.zeros(0, dtype=torch.uint32))
    finally:
        epilogue_delta_ema.TRITON_ZIPSR_AVAILABLE = prev_avail
def test_single_step_launcher_rejects_noncontig_and_stride0() -> None:
    seen_calls: list[int] = []
    def _capture(*args: object, **_kwargs: object) -> None:
        seen_calls.append(len(args))
    prev = (triton_v3.TRITON_ZIPSR_AVAILABLE, triton_v3.validate_triton_kernel_dtypes, triton_v3._step_single_impl, triton_v3._TRITON_OP_MODE)
    triton_v3.TRITON_ZIPSR_AVAILABLE = True
    triton_v3.validate_triton_kernel_dtypes = lambda *_a, **_k: True  # type: ignore[assignment]
    triton_v3._step_single_impl = _capture  # type: ignore[assignment]
    triton_v3._TRITON_OP_MODE = "eager"
    try:
        p = torch.ones((16, 16), dtype=torch.bfloat16)
        g = torch.ones((16, 16), dtype=torch.bfloat16)
        st = _make_packed_state(256)
        triton_v3.launch_zipsr_single_step(
            p, g, st["m_q"], st["m_scale"], st["v_q"], st["v_scale"], None,  # type: ignore[arg-type]
            lr=1e-3, beta1=0.9, beta2=0.999, inv_bc1=1.0, bc1=1.0, inv_sqrt_bc2=1.0,
            eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=0,
            step_counter=1, is_first_step=True, weight_mode=1, use_cautious=True, m_stochastic=False,
        )
        assert len(seen_calls) == 1
        for bad_g, bad_mq in (
            (g.t(), st["m_q"]),
            (g[:1].expand(16, 16), st["m_q"]),
            (g, torch.zeros(256, dtype=torch.uint8)[::2]),
        ):
            with pytest.raises(ValueError, match="contiguous"):
                triton_v3.launch_zipsr_single_step(
                    p, bad_g, bad_mq, st["m_scale"], st["v_q"], st["v_scale"], None,  # type: ignore[arg-type]
                    lr=1e-3, beta1=0.9, beta2=0.999, inv_bc1=1.0, bc1=1.0, inv_sqrt_bc2=1.0,
                    eps=1e-8, weight_decay=0.0, eco_ef_gain=0.0, eco_ef_cap=0.15, base_seed=0,
                    step_counter=1, is_first_step=True, weight_mode=1, use_cautious=True, m_stochastic=False,
                )
    finally:
        triton_v3.TRITON_ZIPSR_AVAILABLE, triton_v3.validate_triton_kernel_dtypes, triton_v3._step_single_impl, triton_v3._TRITON_OP_MODE = prev
def test_lazy_wd_catchup_grid_swapped_axes_and_slot_cap() -> None:
    grid = triton_moe3d.plan_lazy_wd_catchup_grid(64, 32 * 1024 * 1024, 256)
    assert grid[0] > 65535 and grid[1] == 64
    with pytest.raises(ValueError, match="65535"):
        triton_moe3d.plan_lazy_wd_catchup_grid(65536, 256, 256)
def test_desc_cache_lru_bounded_to_32() -> None:
    db = _make_delta_buffers()
    bm0 = torch.zeros(1, dtype=torch.uint32)
    d0 = epilogue_delta_ema.pack_delta_descriptor(db, dirty_bitmap=bm0)
    assert epilogue_delta_ema.pack_delta_descriptor(db, dirty_bitmap=bm0) is d0
    extra = [torch.zeros(1, dtype=torch.uint32) for _ in range(64)]
    for bm in extra:
        epilogue_delta_ema.pack_delta_descriptor(db, dirty_bitmap=bm)
    assert len(db._desc_cache) <= 32
def test_capturable_step_int64_above_2p24_and_schema_migration() -> None:
    st: dict[str, object] = {"step": torch.tensor(float(1 << 24), dtype=torch.float32)}
    vals = []
    for _ in range(3):
        adv = backend.advance_step_and_validate_lr(st, lr=1e-3, beta1=0.9, beta2=0.999, dev=torch.device("cpu"), capturable=True)
        assert adv.step_dev is not None and adv.step_dev.dtype == torch.int64
        vals.append(int(adv.step_dev.item()))
    assert vals == [16777217, 16777218, 16777219]
    with pytest.raises(ValueError, match="int64"):
        backend.advance_step_and_validate_lr(
            {}, lr=1e-3, beta1=0.9, beta2=0.999, dev=torch.device("cpu"),
            capturable=True, step_t=torch.tensor(1.0, dtype=torch.float32), strict_step_t=True,
        )
    from zipsr_adamw import ZipSRAdamW
    p = torch.nn.Parameter(torch.ones(16, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW([p], lr=1e-3, capturable=True, use_triton=False, warn_untagged_params=False)
    sd = opt.state_dict()
    pid = sd["param_groups"][0]["params"][0]
    sd["state"][pid] = {"step": torch.tensor(float(1 << 24), dtype=torch.float32)}
    schema.deserialize_load_state_dict(opt, sd)
    loaded_step = opt.state[p]["step"]
    assert loaded_step.dtype == torch.int64 and int(loaded_step.item()) == (1 << 24)
def test_triton_launch_kwargs_probes_enable_fp_fusion() -> None:
    fake_mod = types.ModuleType("triton.backends.nvidia.compiler")
    class _FakeCUDAOpts:
        enable_fp_fusion: bool = True
    class _OldCUDAOpts:
        pass
    prev_hip = torch.version.hip
    prev_mod = sys.modules.get("triton.backends.nvidia.compiler")
    torch.version.hip = None  # type: ignore[misc]
    sys.modules["triton.backends.nvidia.compiler"] = fake_mod
    try:
        fake_mod.CUDAOptions = _FakeCUDAOpts  # type: ignore[attr-defined]
        assert backend.triton_launch_kwargs("cuda", available=True)["enable_fp_fusion"] is False
        fake_mod.CUDAOptions = _OldCUDAOpts  # type: ignore[attr-defined]
        assert "enable_fp_fusion" not in backend.triton_launch_kwargs("cuda", available=True)
    finally:
        torch.version.hip = prev_hip  # type: ignore[misc]
        if prev_mod is None:
            sys.modules.pop("triton.backends.nvidia.compiler", None)
        else:
            sys.modules["triton.backends.nvidia.compiler"] = prev_mod
def test_triton_launch_kwargs_hip_disable_fp_fusion() -> None:
    fake_mod = types.ModuleType("triton.backends.amd.compiler")
    class _FakeHIPOpts:
        enable_fp_fusion: bool = True
    class _OldHIPOpts:
        pass
    prev_hip = torch.version.hip
    prev_mod = sys.modules.get("triton.backends.amd.compiler")
    torch.version.hip = "6.4"  # type: ignore[misc]
    sys.modules["triton.backends.amd.compiler"] = fake_mod
    try:
        fake_mod.HIPOptions = _FakeHIPOpts  # type: ignore[attr-defined]
        assert "enable_fp_fusion" not in backend.triton_launch_kwargs("cuda", available=True)
        assert backend.triton_launch_kwargs("cuda", available=True, disable_hip_fp_fusion=True)["enable_fp_fusion"] is False
        assert backend._supports_hip_option("enable_fp_fusion", available=True) is True
        fake_mod.HIPOptions = _OldHIPOpts  # type: ignore[attr-defined]
        assert "enable_fp_fusion" not in backend.triton_launch_kwargs("cuda", available=True, disable_hip_fp_fusion=True)
        assert backend._supports_hip_option("enable_fp_fusion", available=True) is False
    finally:
        torch.version.hip = prev_hip  # type: ignore[misc]
        if prev_mod is None:
            sys.modules.pop("triton.backends.amd.compiler", None)
        else:
            sys.modules["triton.backends.amd.compiler"] = prev_mod
def test_verify_triton_formal_ast_and_spirv_planted_faults() -> None:
    shells_src = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "shells.py").read_text(encoding="utf-8")
    assert "tau_f == tau_f" not in shells_src and "lr_f == lr_f" not in shells_src
    assert "0x7F800000" in shells_src
    assert "base_seed_u64.to(tl.uint64)" not in shells_src
    assert "expert_numel.to(tl.int64)" not in shells_src
    moe_src = (REPO_ROOT / "src" / "zipsr_adamw" / "kernels" / "triton_moe3d.py").read_text(encoding="utf-8")
    tree = ast.parse(moe_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            assert not (isinstance(node.func.value, ast.Name) and node.func.value.id == "expert_numel")
    script = REPO_ROOT / "scripts" / "verify_triton_formal.py"
    for fault in ("int32_offset_overflow", "scalar_bare_to", "spv_decorate_id"):
        proc = subprocess.run([sys.executable, str(script), "--plant-fault", fault], capture_output=True, text=True, check=False)
        assert proc.returncode == 10, f"fault={fault} rc={proc.returncode} out={proc.stdout}"
    # Verify SPIR-V opcode 331 and fast-math bit 0x40000 directly via module import.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_vtf", script)
    assert spec is not None and spec.loader is not None
    vtf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vtf)
    spv_331 = struct.pack("<9I", vtf.SPIRV_MAGIC_LE, 0x00010500, 0, 16, 0, (4 << 16) | 331, 2, 40, 0)
    assert vtf._scan_spv_bytes(spv_331, "t331")
    spv_40000 = struct.pack("<9I", vtf.SPIRV_MAGIC_LE, 0x00010500, 0, 16, 0, (4 << 16) | 71, 2, 40, 0x40000)
    assert vtf._scan_spv_bytes(spv_40000, "t40000")
def test_enable_fp_fusion_shell_propagation_and_non_cuda_guard() -> None:
    """SPEC B Module 2: shells propagate enable_fp_fusion=False on CUDA, never on HIP/XPU."""
    import torch
    from zipsr_adamw.kernels import backend, shell_helpers, shells
    captured: list[dict[str, object]] = []
    class _FakeKernel:
        def __getitem__(self, _grid: object) -> object:
            def _launch(*_a: object, **kw: object) -> None:
                captured.append(dict(kw))
            return _launch
    prev_s = (shells._wrap_launch, shells.should_disable_fp_fusion, shells.should_disable_reflect_ftz, shells.needs_nv_noftz_ptx)
    prev_b = (backend.should_disable_fp_fusion, backend.should_disable_reflect_ftz)
    try:
        shells._wrap_launch = lambda _fn: _FakeKernel()  # type: ignore[assignment]
        shells.should_disable_fp_fusion = lambda _dev: True  # type: ignore[assignment]
        shells.should_disable_reflect_ftz = lambda _dev: True  # type: ignore[assignment]
        shells.needs_nv_noftz_ptx = lambda _dev: False  # type: ignore[assignment]
        z = torch.zeros(128, dtype=torch.bfloat16)
        mq = torch.zeros(64, dtype=torch.uint8)
        sc = torch.ones(1, dtype=torch.float32)
        kh = torch.zeros(128, dtype=torch.int8)
        tbl = torch.zeros(32, dtype=torch.float32)
        sq = torch.zeros(16, dtype=torch.uint64)
        st = torch.ones((), dtype=torch.int64)
        lr_t = torch.ones((), dtype=torch.float32)
        shells._step_single_impl(z, z, mq, sc, mq, sc, kh, sc, tbl, sq, 1e-3, 1, 0.9, 0.999, 1.0, 1.0, 1.0, 1e-8, 0.0, 0.0, 0.0, 42, 1, True, 1, True, False, False, 7, False, 1, 1, -1)
        shells._step_single_captured_impl(z, z, mq, sc, mq, sc, kh, sc, tbl, sq, lr_t, st, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0, 42, 1, 1, True, False, False, 7, False, 1, 1, -1)
        shells._step_moe3d_captured_impl(z.view(1, 128), z.view(1, 128), mq.view(1, 64), sc.view(1, 1), mq.view(1, 64), sc.view(1, 1), kh.view(1, 128), torch.ones(1, dtype=torch.uint8), st.view(1), torch.zeros(1, dtype=torch.int64), sc, lr_t, tbl, sq, sc.repeat(12), sc.repeat(12), 128, 1, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0, 42, 1, 1, True, False, False, False, False, False, 7, ".ca", 1, 1)
        assert len(captured) == 3
        for kw in captured:
            assert kw.get("enable_fp_fusion") is False
            assert kw.get("enable_reflect_ftz") is False
        assert "enable_fp_fusion" not in shell_helpers._build_extra_launch_kw(4, 1, -1, -1)
        assert "enable_fp_fusion" not in backend.cuda_noftz_launch_kw("cpu", available=True)
        assert "enable_fp_fusion" not in backend.cuda_noftz_launch_kw("xpu:0", available=True)
        backend.should_disable_fp_fusion = lambda _d, available=None: True  # type: ignore[assignment]
        backend.should_disable_reflect_ftz = lambda _d, available=None: True  # type: ignore[assignment]
        assert backend.cuda_noftz_launch_kw("cuda:0", available=True) == {"enable_reflect_ftz": False, "enable_fp_fusion": False}
    finally:
        shells._wrap_launch, shells.should_disable_fp_fusion, shells.should_disable_reflect_ftz, shells.needs_nv_noftz_ptx = prev_s
        backend.should_disable_fp_fusion, backend.should_disable_reflect_ftz = prev_b
def test_widevec_env_alignment_and_carry_stack_equivalence() -> None:
    """SPEC A widevec guards + SPEC B unrolled 9-slot carry-stack matches eager loop."""
    import os
    import torch
    from zipsr_adamw.kernels import backend, emb_rowv, shell_helpers
    backend._BACKEND_PROFILE_CACHE.clear()
    backend._WARNED_CUDA_WIDEVEC_CLAMP.clear()
    prev_env = {k: os.environ.get(k) for k in ("ZIPSR_TRITON_WIDEVEC_ELEMS", "ZIPSR_TRITON_USE_L1_LUT")}
    try:
        os.environ["ZIPSR_TRITON_WIDEVEC_ELEMS"] = "2048"
        os.environ["ZIPSR_TRITON_USE_L1_LUT"] = "0"
        prof = backend.resolve_backend_profile("xpu:0")
        assert prof.widevec_block_elems == 2048 and prof.use_l1_lut is False
        os.environ["ZIPSR_TRITON_WIDEVEC_ELEMS"] = "512"
        with pytest.raises(ValueError, match="ZIPSR_TRITON_WIDEVEC_ELEMS"):
            backend.resolve_backend_profile("xpu:0")
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._WARNED_CUDA_WIDEVEC_CLAMP.clear()
    # Alignment guard positive & negative controls.
    t_ok = torch.zeros(2048, dtype=torch.bfloat16)
    sc_ok = torch.zeros(16, dtype=torch.float32)
    if (t_ok.data_ptr() % 256) == 0 and (sc_ok.data_ptr() % 32) == 0:
        assert shell_helpers.can_use_widevec_step(1024, 16, 8, 0, (t_ok,), (sc_ok,)) is True
        assert shell_helpers.can_use_widevec_step(1024, 16, 8, 1, (t_ok,), (sc_ok,)) is False
        assert shell_helpers.can_use_widevec_step(1024, 4, 8, 0, (t_ok,), (sc_ok,)) is False
        assert shell_helpers.can_use_widevec_step(1024, 16, 8, 0, (t_ok[1:],), (sc_ok,)) is False
    # Verify exact match between unrolled bit-mask carry stack (as in Triton) and loop eager dual.
    torch.manual_seed(42)
    for n_blk in (1, 2, 3, 15, 16, 32, 63, 64, 127, 128, 255, 256, 257, 300):
        vals = torch.rand(1, n_blk * 128, dtype=torch.float32) * 0.5
        got_eager = emb_rowv._canonical_sum_g2_eager(vals, 128)[0]
        s = (vals * vals).view(1, n_blk, 128)
        while s.shape[-1] > 1:
            sp = s.view(1, n_blk, -1, 2)
            s = sp[..., 0] + sp[..., 1]
        sb = s.squeeze(-1)[0]
        t0 = t1 = t2 = t3 = t4 = t5 = t6 = t7 = t8 = torch.zeros((), dtype=torch.float32)
        for b in range(n_blk):
            cs = sb[b]
            bi = b & 255
            b0 = (bi & 1) == 0
            t0, cs = (cs, torch.zeros_like(cs)) if b0 else (torch.zeros_like(cs), t0 + cs)
            for idx, (msk, bit) in enumerate(((1, 2), (3, 4), (7, 8), (15, 16), (31, 32), (63, 64), (127, 128)), start=1):
                ai = (bi & msk) == msk
                bi_ok = ai and ((bi & bit) == 0)
                cur = (t1, t2, t3, t4, t5, t6, t7)[idx - 1]
                nxt_t = cs if bi_ok else (torch.zeros_like(cs) if ai else cur)
                nxt_c = torch.zeros_like(cs) if bi_ok else ((cur + cs) if ai else cs)
                if idx == 1:
                    t1 = nxt_t
                elif idx == 2:
                    t2 = nxt_t
                elif idx == 3:
                    t3 = nxt_t
                elif idx == 4:
                    t4 = nxt_t
                elif idx == 5:
                    t5 = nxt_t
                elif idx == 6:
                    t6 = nxt_t
                else:
                    t7 = nxt_t
                cs = nxt_c
            if bi == 255:
                t8 = t8 + cs
        got_unrolled = ((((((((t0 + t1) + t2) + t3) + t4) + t5) + t6) + t7) + t8)
        assert torch.equal(got_eager, got_unrolled), f"mismatch at n_blk={n_blk}"
def _aligned_cpu_tensor(n_elems: int, dtype: object, align_bytes: int) -> object:
    import torch
    esz = torch.empty((), dtype=dtype).element_size()  # type: ignore[arg-type]
    raw = torch.zeros(n_elems + align_bytes, dtype=dtype)  # type: ignore[call-overload]
    rem = raw.data_ptr() % align_bytes
    off = ((align_bytes - rem) % align_bytes) // esz
    return raw[off : off + n_elems]
def test_r102_w2_cuda_widevec_clamp_and_fp_fusion_consistency() -> None:
    import os
    import warnings
    import torch
    from zipsr_adamw.kernels import backend, shell_helpers, shells
    prev_env, prev_hip = os.environ.get("ZIPSR_TRITON_WIDEVEC_ELEMS"), torch.version.hip
    prev_mod = sys.modules.get("triton.backends.nvidia.compiler")
    prev_s = (shells._wrap_launch, shells.should_disable_fp_fusion, shells.should_disable_reflect_ftz, shells.needs_nv_noftz_ptx)
    fake_mod = types.ModuleType("triton.backends.nvidia.compiler")
    class _FakeCUDAOpts:
        enable_fp_fusion: bool = True
    fake_mod.CUDAOptions = _FakeCUDAOpts  # type: ignore[attr-defined]
    t_ok = _aligned_cpu_tensor(4096, torch.bfloat16, 256)
    sc_ok = _aligned_cpu_tensor(32, torch.float32, 32)
    try:
        os.environ["ZIPSR_TRITON_WIDEVEC_ELEMS"] = "4096"
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._WARNED_CUDA_WIDEVEC_CLAMP.clear()
        torch.version.hip = None  # type: ignore[misc]
        with warnings.catch_warnings(record=True) as w_first:
            warnings.simplefilter("always")
            p1 = backend.resolve_backend_profile("cuda:0")
        backend._BACKEND_PROFILE_CACHE.clear()
        with warnings.catch_warnings(record=True) as w_second:
            warnings.simplefilter("always")
            p2 = backend.resolve_backend_profile("cuda:0")
        assert p1.widevec_block_elems == 2048 and p2.widevec_block_elems == 2048
        assert len([w for w in w_first if issubclass(w.category, UserWarning)]) == 1
        assert len([w for w in w_second if issubclass(w.category, UserWarning)]) == 0
        assert shell_helpers.can_use_widevec_step(4096, 32, 32, 0, (t_ok,), (sc_ok,), device="cuda:0") is False  # type: ignore[arg-type]
        assert shell_helpers.can_use_widevec_step(2048, 32, 32, 0, (t_ok,), (sc_ok,), device="cuda:0") is True  # type: ignore[arg-type]
        backend._BACKEND_PROFILE_CACHE.clear()
        with warnings.catch_warnings(record=True) as w_xpu:
            warnings.simplefilter("always")
            p_xpu = backend.resolve_backend_profile("xpu:0")
        assert p_xpu.widevec_block_elems == 4096 and not w_xpu
        assert shell_helpers.can_use_widevec_step(4096, 32, 32, 0, (t_ok,), (sc_ok,), device="xpu:0") is True  # type: ignore[arg-type]
        torch.version.hip = "6.4"  # type: ignore[misc]
        backend._BACKEND_PROFILE_CACHE.clear()
        with warnings.catch_warnings(record=True) as w_hip:
            warnings.simplefilter("always")
            p_hip = backend.resolve_backend_profile("cuda:0")
        assert p_hip.widevec_block_elems == 4096 and not w_hip
        assert shell_helpers.can_use_widevec_step(4096, 32, 32, 0, (t_ok,), (sc_ok,), device="cuda:0") is True  # type: ignore[arg-type]
        # Positive consistency: triton_launch_kwargs and shells._step_moe3d_captured_impl agree on enable_fp_fusion=False.
        torch.version.hip = None  # type: ignore[misc]
        sys.modules["triton.backends.nvidia.compiler"] = fake_mod
        assert backend.triton_launch_kwargs("cuda:0", available=True)["enable_fp_fusion"] is False
        captured: list[dict[str, object]] = []
        class _FakeKernel:
            def __getitem__(self, _grid: object) -> object:
                return lambda *_a, **kw: captured.append(dict(kw))
        shells._wrap_launch = lambda _fn: _FakeKernel()  # type: ignore[assignment]
        shells.should_disable_fp_fusion = lambda d: backend.should_disable_fp_fusion(d, available=True)  # type: ignore[assignment]
        shells.should_disable_reflect_ftz = lambda _d: False  # type: ignore[assignment]
        shells.needs_nv_noftz_ptx = lambda _d: False  # type: ignore[assignment]
        z, mq, sc, kh = torch.zeros(1, 128, dtype=torch.bfloat16), torch.zeros(1, 64, dtype=torch.uint8), torch.ones(1, 1, dtype=torch.float32), torch.zeros(1, 128, dtype=torch.int8)
        st, lr_t, tbl, sq = torch.ones(1, dtype=torch.int64), torch.ones((), dtype=torch.float32), torch.zeros(32, dtype=torch.float32), torch.zeros(16, dtype=torch.uint64)
        shells._step_moe3d_captured_impl(z, z, mq, sc, mq, sc, kh, torch.ones(1, dtype=torch.uint8), st, torch.zeros(1, dtype=torch.int64), sc.view(1), lr_t, tbl, sq, sc.view(1).repeat(12), sc.view(1).repeat(12), 128, 1, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0, 42, 1, 1, True, False, False, False, False, False, 7, ".ca", 1, 1)
        # On CPU dummy tensor, should_disable_fp_fusion returns False; calling with cuda device-mock checks exact propagation.
        assert captured and "enable_fp_fusion" not in captured[0]
        captured.clear()
        shells.should_disable_fp_fusion = lambda _d: backend.should_disable_fp_fusion("cuda:0", available=True)  # type: ignore[assignment]
        shells._step_moe3d_captured_impl(z, z, mq, sc, mq, sc, kh, torch.ones(1, dtype=torch.uint8), st, torch.zeros(1, dtype=torch.int64), sc.view(1), lr_t, tbl, sq, sc.view(1).repeat(12), sc.view(1).repeat(12), 128, 1, 0.9, 0.999, 1e-8, 0.0, 0.0, 0.0, 42, 1, 1, True, False, False, False, False, False, 7, ".ca", 1, 1)
        assert captured and captured[0].get("enable_fp_fusion") is False
    finally:
        torch.version.hip = prev_hip  # type: ignore[misc]
        if prev_env is None:
            os.environ.pop("ZIPSR_TRITON_WIDEVEC_ELEMS", None)
        else:
            os.environ["ZIPSR_TRITON_WIDEVEC_ELEMS"] = prev_env
        if prev_mod is None:
            sys.modules.pop("triton.backends.nvidia.compiler", None)
        else:
            sys.modules["triton.backends.nvidia.compiler"] = prev_mod
        shells._wrap_launch, shells.should_disable_fp_fusion, shells.should_disable_reflect_ftz, shells.needs_nv_noftz_ptx = prev_s
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._WARNED_CUDA_WIDEVEC_CLAMP.clear()
import json
import os
from pathlib import Path
from zipsr_adamw.cli.tri_silicon import _read_safetensors_stdlib
_REPO_ROOT = Path(__file__).resolve().parents[3]
_FORMAL_SCRIPT = _REPO_ROOT / "scripts" / "verify_triton_formal.py"
def _write_raw_st(path: Path, header_obj: dict[str, object], payload: bytes) -> None:
    hdr = json.dumps(header_obj).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)
def test_r3_p2_01_safetensors_header_bounds_and_zero_length(tmp_path: Path) -> None:
    # 1. Oversized header length > 100 MiB (and > 64 MiB cap) must fail closed.
    oversized = tmp_path / "oversized.safetensors"
    oversized.write_bytes(struct.pack("<Q", 104_857_601) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        _read_safetensors_stdlib(oversized)
    # 2. Negative start or end < start must fail closed.
    neg_start = tmp_path / "neg_start.safetensors"
    _write_raw_st(neg_start, {"w": {"dtype": "BF16", "shape": [2], "data_offsets": [-2, 2]}}, b"\x00" * 4)
    with pytest.raises(ValueError, match="data_offsets"):
        _read_safetensors_stdlib(neg_start)
    reversed_offs = tmp_path / "rev.safetensors"
    _write_raw_st(reversed_offs, {"w": {"dtype": "BF16", "shape": [2], "data_offsets": [4, 0]}}, b"\x00" * 4)
    with pytest.raises(ValueError, match="data_offsets"):
        _read_safetensors_stdlib(reversed_offs)
    # 3. Zero-byte empty tensor (end == start) returns valid empty tensor.
    empty_st = tmp_path / "empty.safetensors"
    _write_raw_st(empty_st, {"empty": {"dtype": "BF16", "shape": [0, 4], "data_offsets": [0, 0]}}, b"")
    loaded = _read_safetensors_stdlib(empty_st)
    assert "empty" in loaded and tuple(loaded["empty"].shape) == (0, 4) and loaded["empty"].dtype == torch.bfloat16
def _run_formal_asm(tmp_path: Path, name: str, asm_text: str) -> subprocess.CompletedProcess[str]:
    d = tmp_path / name
    d.mkdir()
    (d / f"{name}.amdgcn").write_text(asm_text, encoding="utf-8")
    src_dir = str(_REPO_ROOT / "src")
    prev_pp = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": f"{src_dir}{os.pathsep}{prev_pp}" if prev_pp else src_dir}
    return subprocess.run(
        [sys.executable, str(_FORMAL_SCRIPT), "--all", "--asm-dir", str(d), "--require-asm"],
        capture_output=True, text=True, env=env, check=False,
    )
def test_r3_p2_03_llvm_ieee_div_rn_macro_allow_and_bare_rcp_reject(tmp_path: Path) -> None:
    ieee_div_rn_11 = "\n".join([
        "v_div_scale_f32 v4, vcc, v1, v1, v0",
        "v_div_scale_f32 v5, s[2:3], v0, v1, v0",
        "v_rcp_f32_e32 v6, v4",
        "v_fma_f32 v7, -v4, v6, 1.0",
        "v_fma_f32 v6, v7, v6, v6",
        "v_fma_f32 v7, -v4, v6, 1.0",
        "v_fma_f32 v6, v7, v6, v6",
        "v_mul_f32_e32 v8, v5, v6",
        "v_fma_f32 v9, -v4, v8, v5",
        "v_div_fmas_f32 v8, v9, v6, v8",
        "v_div_fixup_f32 v10, v8, v1, v0",
    ]) + "\n"
    ok = _run_formal_asm(tmp_path, "ieee_ok", ieee_div_rn_11)
    assert ok.returncode == 0, ok.stdout + "\n" + ok.stderr
    assert json.loads(ok.stdout)["verdict"] == "PASS"
    # Bare v_rcp_f32_e32 must still fail rc=10.
    bare = _run_formal_asm(tmp_path, "bare_rcp", "v_rcp_f32_e32 v2, v0\n")
    assert bare.returncode == 10 and json.loads(bare.stdout)["verdict"] == "FAIL"
    # Missing v_div_fixup_f32 must still fail rc=10.
    no_fixup = _run_formal_asm(tmp_path, "no_fixup", "v_div_scale_f32 v4, vcc, v1, v1, v0\nv_rcp_f32_e32 v6, v4\n")
    assert no_fixup.returncode == 10 and json.loads(no_fixup.stdout)["verdict"] == "FAIL"
    # Double v_rcp_f32 inside one macro block must fail rc=10.
    double_rcp = ieee_div_rn_11.replace("v_mul_f32_e32 v8, v5, v6", "v_rcp_f32_e32 v8, v5")
    dup = _run_formal_asm(tmp_path, "dup_rcp", double_rcp)
    assert dup.returncode == 10 and json.loads(dup.stdout)["verdict"] == "FAIL"
    # v_rsq_f32_e32 inside a scale..fixup block must still fail rc=10.
    with_rsq = ieee_div_rn_11.replace("v_mul_f32_e32 v8, v5, v6", "v_rsq_f32_e32 v8, v5")
    rsq = _run_formal_asm(tmp_path, "with_rsq", with_rsq)
    assert rsq.returncode == 10 and json.loads(rsq.stdout)["verdict"] == "FAIL"
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from zipsr_adamw.kernels.backend_profile import BackendProfile, resolve_effective_tile_rows
_SHELLS_PATH = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "shells.py"
_TRITON_V3_PATH = Path(__file__).resolve().parents[3] / "src" / "zipsr_adamw" / "kernels" / "triton_v3.py"
def _make_tensors(n: int = 256) -> tuple[torch.Tensor, ...]:
    p = torch.randn(n, dtype=torch.bfloat16)
    g = torch.randn(n, dtype=torch.float32)
    m_q = torch.zeros(n // 2, dtype=torch.uint8)
    m_s = torch.zeros(n // 128, dtype=torch.float32)
    v_q = torch.zeros(n // 2, dtype=torch.uint8)
    v_s = torch.zeros(n // 128, dtype=torch.float32)
    return p, g, m_q, m_s, v_q, v_s
class _TritonCdivHelper:
    @staticmethod
    def cdiv(a: int, b: int) -> int:
        return (a + b - 1) // b
class _KernelLaunchRecorder:
    def __init__(self, out: list[dict[str, Any]]) -> None:
        self._out = out
    def __getitem__(self, _grid: Any) -> Any:
        def _call(*_args: Any, **kwargs: Any) -> None:
            self._out.append(dict(kwargs))
        return _call
@contextmanager
def _with_profile_env(family: str) -> Iterator[tuple[list[int | None], list[dict[str, Any]], list[int]]]:
    prof = BackendProfile(
        family=family, num_warps=4, num_stages=2, blocks_per_program=8,
        blocks_per_program_mt=4, use_l1_lut=True, lut_cache_mod=".ca",
        mt_max_numel=-1, waves_per_eu=None, allow_maxnreg=False, tile_rows=4, launch_pdl=False,
    )
    req_trs: list[int | None] = []
    kern_kwargs: list[dict[str, Any]] = []
    eager_trs: list[int] = []
    dummy = torch.zeros(16, dtype=torch.int32)
    dummy_u64 = torch.zeros(16, dtype=torch.int64)
    def _spy_resolve(*args: Any, **kwargs: Any) -> tuple[int, int]:
        req_trs.append(kwargs.get("requested_tile_rows"))
        return resolve_effective_tile_rows(*args, **kwargs)
    saved = {
        "TRITON_ZIPSR_AVAILABLE": triton_v3.TRITON_ZIPSR_AVAILABLE,
        "_TRITON_OP_MODE": triton_v3._TRITON_OP_MODE,
        "triton": triton_v3.triton,
        "prepare_triton_launch_env": triton_v3.prepare_triton_launch_env,
        "resolve_effective_tile_rows": triton_v3.resolve_effective_tile_rows,
        "zipsr_adamw_4bit_single_v3_kernel": triton_v3.zipsr_adamw_4bit_single_v3_kernel,
        "iter_rocm_cta_chunks": triton_v3.iter_rocm_cta_chunks,
        "_step_single_impl": triton_v3._step_single_impl,
    }
    triton_v3.TRITON_ZIPSR_AVAILABLE = True
    triton_v3._TRITON_OP_MODE = "eager"
    triton_v3.triton = _TritonCdivHelper()
    triton_v3.prepare_triton_launch_env = lambda *_a, **_kw: (
        prof, 8, True, ".ca", dummy, dummy_u64, {"num_warps": 4, "num_stages": 2}, 0
    )
    triton_v3.resolve_effective_tile_rows = _spy_resolve
    triton_v3.zipsr_adamw_4bit_single_v3_kernel = _KernelLaunchRecorder(kern_kwargs)
    triton_v3.iter_rocm_cta_chunks = lambda _dev, n, _nw: [(0, n)]
    triton_v3._step_single_impl = lambda *args: eager_trs.append(int(args[-1]))
    try:
        yield req_trs, kern_kwargs, eager_trs
    finally:
        for k, v in saved.items():
            setattr(triton_v3, k, v)
@pytest.mark.parametrize("family", ["sm_75", "sm_90"])
@pytest.mark.parametrize(
    "case_kwargs",
    [
        {"global_elem_offset": 128},
        {"dirty_bitmap": torch.zeros(1, dtype=torch.uint32)},
        {"skip_zero_dirty_store": True},
        {"in_place_donated": False},
    ],
    ids=["global_elem_offset", "dirty_bitmap", "skip_zero_dirty_store", "not_in_place_donated"],
)
def test_single_step_clamps_tile_rows_to_1_for_non_tile2d_flags(
    family: str, case_kwargs: dict[str, Any],
) -> None:
    p, g, m_q, m_s, v_q, v_s = _make_tensors()
    base_kw: dict[str, Any] = {
        "lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "inv_bc1": 10.0, "bc1": 0.1,
        "inv_sqrt_bc2": 31.6, "eps": 1e-8, "weight_decay": 0.01,
        "eco_ef_gain": 0.0, "eco_ef_cap": 0.0, "base_seed": 7, "step_counter": 1,
    }
    with _with_profile_env(family) as (req_trs, kern_kwargs, eager_trs):
        triton_v3.launch_zipsr_single_step(p, g, m_q, m_s, v_q, v_s, None, **base_kw, **case_kwargs)
        assert req_trs == [1] and len(kern_kwargs) == 1 and kern_kwargs[0]["TILE_ROWS"] == 1
        assert not eager_trs
        # Baseline with no non-tile2d flags must preserve profile default tile_rows=4.
        triton_v3.launch_zipsr_single_step(p, g, m_q, m_s, v_q, v_s, None, **base_kw)
        assert req_trs == [1, None] and eager_trs == [4]
@pytest.mark.parametrize(
    "case_kwargs",
    [
        {"global_elem_offset": 128},
        {"dirty_bitmap": torch.zeros(1, dtype=torch.uint32)},
        {"skip_zero_dirty_store": True},
        {"in_place_donated": False},
    ],
    ids=["global_elem_offset", "dirty_bitmap", "skip_zero_dirty_store", "not_in_place_donated"],
)
def test_single_step_captured_rejects_non_tile2d_flags(case_kwargs: dict[str, Any]) -> None:
    p, g, m_q, m_s, v_q, v_s = _make_tensors()
    with _with_profile_env("sm_90"), pytest.raises(ValueError, match="Capturable single-step launch"):
        triton_v3.launch_zipsr_single_step(
            p, g, m_q, m_s, v_q, v_s, None,
            lr=torch.tensor(1e-3), step_t=torch.tensor(1.0),
            beta1=0.9, beta2=0.999, inv_bc1=10.0, bc1=0.1, inv_sqrt_bc2=31.6,
            eps=1e-8, weight_decay=0.01, eco_ef_gain=0.0, eco_ef_cap=0.0,
            base_seed=7, **case_kwargs,
        )
def test_shells_tile2d_branch_has_static_assert_and_mt_clamps_elem_offsets() -> None:
    tree = ast.parse(_SHELLS_PATH.read_text(encoding="utf-8"), filename=str(_SHELLS_PATH))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "zipsr_single_shell_kernel")
    tile_ifs = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "TILE_ROWS is not None and TILE_ROWS > 1"
    ]
    assert len(tile_ifs) == 1
    head_stmts = [ast.unparse(s) for s in tile_ifs[0].body[:4]]
    assert head_stmts == [
        "tl.static_assert(not HAS_GLOBAL_BLOCK_OFFSET, 'TILE_ROWS > 1 unsupported with HAS_GLOBAL_BLOCK_OFFSET')",
        "tl.static_assert(not HAS_DIRTY_BITMAP, 'TILE_ROWS > 1 unsupported with HAS_DIRTY_BITMAP')",
        "tl.static_assert(not SKIP_ZERO_DIRTY_STORE, 'TILE_ROWS > 1 unsupported with SKIP_ZERO_DIRTY_STORE')",
        "tl.static_assert(IN_PLACE_DONATED, 'TILE_ROWS > 1 requires IN_PLACE_DONATED')",
    ], f"Got: {head_stmts}"
    v3_src = _TRITON_V3_PATH.read_text(encoding="utf-8")
    assert "req_tr = 1 if has_elem_offsets else tile_rows" in v3_src
