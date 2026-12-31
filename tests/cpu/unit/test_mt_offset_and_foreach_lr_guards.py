# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Regression guards for MT `param_elem_offsets` (`KERNELS-01`) and FP32 `_foreach` LR checks (`CORE-01`)."""

from __future__ import annotations

import warnings
from typing import Any

import pytest
import torch

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.kernels.dispatch_mt import _try_dispatch_plugin_mt, build_or_get_mt_bucket
from zipsr_adamw.kernels.mt_dispatch.mt_flush import (
    enqueue_mt_if_eligible,
    flush_mt_buckets,
    resolve_param_elem_offset,
)
from zipsr_adamw.kernels.triton_v3 import validate_triton_kernel_dtypes

_SEED_BASE = 4201


def _make_bf16_shards(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w_full = torch.randn(512, generator=g, dtype=torch.bfloat16)
    g_full = torch.randn(512, generator=g, dtype=torch.bfloat16) * 0.1
    p0 = torch.nn.Parameter(w_full[:256].clone())
    p1 = torch.nn.Parameter(w_full[256:].clone())
    p0.grad = g_full[:256].clone()
    p1.grad = g_full[256:].clone()
    return p0, p1, w_full, g_full


def test_mt_enqueue_and_flush_preserve_param_elem_offsets() -> None:
    """`KERNELS-01`: MT and single-element MT flush forward exact `elem_offset` values."""
    p0, p1, _, _ = _make_bf16_shards(_SEED_BASE)
    opt = ZipSRAdamW(
        [{"params": [p0, p1], "param_elem_offsets": [0, 256], "lr": 1e-3, "weight_decay": 0.0}],
        use_triton=True,
        warn_untagged_params=False,
    )
    opt._plugin_mode = "auto"
    opt._plugin_backend_active = False

    grp = opt.param_groups[0]
    mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for idx, p in enumerate((p0, p1)):
        st, _ = opt._get_or_init_state(p, grp, use_fp32_state=False, capturable=False)
        assert p.grad is not None
        ok = enqueue_mt_if_eligible(
            opt,
            mt_buckets,
            p,
            p,
            p.grad,
            grp,
            st,
            idx,
            idx,
            lr=1e-3,
            b1=0.9,
            b2=0.999,
            eps=1e-8,
            wd=0.0,
            triton_available=True,
            is_triton_device_fn=lambda _dev: True,
            validate_dtypes_fn=validate_triton_kernel_dtypes,
            capturable=False,
        )
        assert ok is True

    captured_mt: list[tuple[dict[str, Any], list[int]]] = []
    captured_single: list[int] = []

    def _mock_mt(bucket: dict[str, Any], **_kw: Any) -> None:
        captured_mt.append((bucket, [int(e["elem_offset"]) for e in bucket["entries"]]))

    def _mock_single(*_args: Any, **kw: Any) -> None:
        captured_single.append(int(kw.get("global_elem_offset", -1)))

    flush_mt_buckets(
        opt,
        mt_buckets,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=_mock_single,
        launch_mt_fn=_mock_mt,
    )
    assert len(captured_mt) == 1
    bucket, offs = captured_mt[0]
    assert bucket["has_elem_offsets"] is True
    assert offs == [0, 256]
    assert bucket["elem_offsets"].tolist() == [0, 256]
    assert captured_single == []

    # Single-element MT bucket must also forward `global_elem_offset` to `launch_single_fn`.
    p_single = torch.nn.Parameter(p1.detach().clone())
    p_single.grad = p1.grad.clone() if p1.grad is not None else None
    opt_s = ZipSRAdamW(
        [{"params": [p_single], "param_elem_offsets": [256], "lr": 1e-3, "weight_decay": 0.0}],
        use_triton=True,
        warn_untagged_params=False,
    )
    grp_s = opt_s.param_groups[0]
    st_s, _ = opt_s._get_or_init_state(p_single, grp_s, use_fp32_state=False, capturable=False)
    mt_s: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    assert p_single.grad is not None
    assert enqueue_mt_if_eligible(
        opt_s,
        mt_s,
        p_single,
        p_single,
        p_single.grad,
        grp_s,
        st_s,
        0,
        0,
        lr=1e-3,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        wd=0.0,
        triton_available=True,
        is_triton_device_fn=lambda _dev: True,
        validate_dtypes_fn=validate_triton_kernel_dtypes,
        capturable=False,
    )
    flush_mt_buckets(
        opt_s,
        mt_s,
        is_accelerator_tensor_fn=lambda _t: False,
        get_device_module_fn=lambda _d: None,
        launch_single_fn=_mock_single,
        launch_mt_fn=_mock_mt,
    )
    assert captured_single == [256]


def test_sharded_param_elem_offsets_match_full_tensor_bit_exact() -> None:
    """`KERNELS-01`: stepping `[0, 256]` shards matches full 512-element tensor bit-for-bit."""
    p0, p1, w_full, g_full = _make_bf16_shards(_SEED_BASE + 1)
    p_full = torch.nn.Parameter(w_full.clone())
    p_full.grad = g_full.clone()
    opt_sh = ZipSRAdamW(
        [{"params": [p0, p1], "param_elem_offsets": [0, 256], "lr": 1e-2, "weight_decay": 0.0}],
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_fl = ZipSRAdamW(
        [{"params": [p_full], "param_elem_offsets": [0], "lr": 1e-2, "weight_decay": 0.0}],
        use_triton=False,
        warn_untagged_params=False,
    )
    grp_sh, grp_fl = opt_sh.param_groups[0], opt_fl.param_groups[0]
    st0, _ = opt_sh._get_or_init_state(p0, grp_sh, use_fp32_state=False, capturable=False)
    st1, _ = opt_sh._get_or_init_state(p1, grp_sh, use_fp32_state=False, capturable=False)
    stf, _ = opt_fl._get_or_init_state(p_full, grp_fl, use_fp32_state=False, capturable=False)

    fixed_seed = _SEED_BASE + 99
    assert p0.grad is not None and p1.grad is not None and p_full.grad is not None
    with torch.no_grad():
        opt_fl._step_quant_cpu_or_eager(p_full, p_full.grad, stf, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, base_seed=fixed_seed, capturable=False, use_cautious=False, group=grp_fl, global_elem_offset=0)
        opt_sh._step_quant_cpu_or_eager(p0, p0.grad, st0, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, base_seed=fixed_seed, capturable=False, use_cautious=False, group=grp_sh, global_elem_offset=resolve_param_elem_offset(grp_sh, 0, p0, block_size=128, capturable=False))
        opt_sh._step_quant_cpu_or_eager(p1, p1.grad, st1, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, base_seed=fixed_seed, capturable=False, use_cautious=False, group=grp_sh, global_elem_offset=resolve_param_elem_offset(grp_sh, 1, p1, block_size=128, capturable=False))

    assert torch.equal(torch.cat([p0.detach(), p1.detach()]), p_full.detach())


def test_mt_elem_offset_rejects_invalid_and_skips_plugin() -> None:
    """`KERNELS-01` negative: reject negative, unaligned, and capturable non-zero offsets."""
    g = torch.Generator(device="cpu").manual_seed(_SEED_BASE + 2)
    p0 = torch.nn.Parameter(torch.randn(16, 16, generator=g, dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.randn(16, 16, generator=g, dtype=torch.bfloat16))
    p0.grad = torch.randn(16, 16, generator=g, dtype=torch.bfloat16) * 0.1
    p1.grad = torch.randn(16, 16, generator=g, dtype=torch.bfloat16) * 0.1
    for bad_off in (-128, 64, 1):
        opt_bad = ZipSRAdamW(
            [{"params": [p0], "param_elem_offsets": [bad_off], "lr": 1e-3}],
            min_numel=128,
            use_triton=False,
            warn_untagged_params=False,
        )
        with pytest.raises(ValueError, match="global_elem_offset"):
            opt_bad.step()

    opt_cap = ZipSRAdamW(
        [{"params": [p1], "param_elem_offsets": [128], "lr": 1e-3, "capturable": True}],
        min_numel=128,
        use_triton=False,
        warn_untagged_params=False,
    )
    with pytest.raises(ValueError, match="capturable"):
        opt_cap.step()

    # Direct `build_or_get_mt_bucket` must reject capturable + non-zero offset as well.
    grp = {"params": [p1], "param_elem_offsets": [128], "lr": 1e-3}
    st, _ = opt_cap._get_or_init_state(p1, grp, use_fp32_state=False, capturable=True)
    with pytest.raises(ValueError, match="capturable"):
        build_or_get_mt_bucket(
            opt_cap._mt_cache,
            8,
            ("cpu", 0),
            [
                {
                    "p_local": p1,
                    "g_local": p1.grad,
                    "m_q": st["m_q"],
                    "m_scale": st["m_scale"],
                    "v_q": st["v_q"],
                    "v_scale": st["v_scale"],
                    "kahan": None,
                    "n_blk": 2,
                    "wd": 0.0,
                    "seed_i64": 1,
                    "elem_offset": 128,
                    "capturable": True,
                    "step_t": st["step"],
                }
            ],
        )

    # Plugin MT dispatch must decline non-zero `elem_offset` so plugins never drop offsets.
    assert (
        _try_dispatch_plugin_mt(
            opt_cap,
            [{"elem_offset": 128, "p_local": p1, "g_local": p1.grad}],
            is_cap=False,
            dev=torch.device("cpu"),
            stream_key=0,
        )
        is False
    )


def test_fp32_foreach_and_single_lr_parity_and_invalid_lr_guards() -> None:
    """`CORE-01`: valid LR matches 1-param vs 4-param; invalid LR skips both with warning."""
    g = torch.Generator(device="cpu").manual_seed(_SEED_BASE + 3)
    w_init = [torch.randn(16, generator=g, dtype=torch.float32) + 1.0 for _ in range(4)]
    g_init = [torch.randn(16, generator=g, dtype=torch.float32) * 0.25 for _ in range(4)]

    # Positive: 4-param `_foreach` bucket matches 4 independent 1-param optimizers bit-for-bit.
    ps_multi = [torch.nn.Parameter(w.clone()) for w in w_init]
    ps_single = [torch.nn.Parameter(w.clone()) for w in w_init]
    for pm, ps, gr in zip(ps_multi, ps_single, g_init, strict=True):
        pm.grad = gr.clone()
        ps.grad = gr.clone()

    opt_multi = ZipSRAdamW(
        [{"params": ps_multi, "lr": 1e-2, "weight_decay": 0.01}],
        use_triton=False,
        warn_untagged_params=False,
    )
    opt_multi.step()
    for ps in ps_single:
        opt_one = ZipSRAdamW(
            [{"params": [ps], "lr": 1e-2, "weight_decay": 0.01}],
            use_triton=False,
            warn_untagged_params=False,
        )
        opt_one.step()
    for pm, ps in zip(ps_multi, ps_single, strict=True):
        assert torch.allclose(pm.detach(), ps.detach(), atol=1e-7, rtol=1e-7)

    # Negative: nan / -0.5 / inf must skip both 1-param and 4-param FP32 buckets cleanly.
    for bad_lr in (float("nan"), -0.5, float("inf")):
        for n_params in (1, 4):
            params = [torch.nn.Parameter(w_init[i].clone()) for i in range(n_params)]
            for i, p in enumerate(params):
                p.grad = g_init[i].clone()
            opt_bad = ZipSRAdamW(
                [{"params": params, "lr": 1e-2, "weight_decay": 0.01}],
                use_triton=False,
                warn_untagged_params=False,
            )
            opt_bad.param_groups[0]["lr"] = bad_lr
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                opt_bad.step()
                opt_bad.step()
            rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            assert len(rt_warns) == 1, f"Expected 1 RuntimeWarning for lr={bad_lr}, n={n_params}"
            for i, p in enumerate(params):
                assert torch.equal(p.detach(), w_init[i])
                assert int(opt_bad.state[p]["step"]) == 0
                assert torch.isfinite(p.detach()).all()


def test_capturable_int64_step_mt_bucket_load_state_dict_and_guards() -> None:
    """`[P0-W1B-RT-01]`: capturable step_t is 0-D int64 (8 B), survives resume, and rejects fp32."""
    p0, p1, _, _ = _make_bf16_shards(_SEED_BASE + 10)
    opt = ZipSRAdamW(
        [{"params": [p0, p1], "lr": 1e-3, "weight_decay": 0.0, "capturable": True}],
        use_triton=True,
        warn_untagged_params=False,
    )
    opt._plugin_mode = "auto"
    opt._plugin_backend_active = False
    grp = opt.param_groups[0]
    mt_buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for idx, p in enumerate((p0, p1)):
        st, _ = opt._get_or_init_state(p, grp, use_fp32_state=False, capturable=True)
        assert isinstance(st["step"], torch.Tensor)
        assert st["step"].dtype == torch.int64 and st["step"].ndim == 0
        assert st["step"].numel() * st["step"].element_size() == 8
        assert p.grad is not None
        assert enqueue_mt_if_eligible(
            opt, mt_buckets, p, p, p.grad, grp, st, idx, idx,
            lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0,
            triton_available=True, is_triton_device_fn=lambda _d: True,
            validate_dtypes_fn=validate_triton_kernel_dtypes, capturable=True,
        ) is True

    seen_buckets: list[dict[str, Any]] = []
    seen_single: list[torch.Tensor] = []

    def _cap_mt(bucket: dict[str, Any], **_kw: Any) -> None:
        seen_buckets.append(bucket)

    def _cap_single(*_args: Any, **kw: Any) -> None:
        seen_single.append(kw["step_t"])

    flush_mt_buckets(
        opt, mt_buckets,
        is_accelerator_tensor_fn=lambda _t: False, get_device_module_fn=lambda _d: None,
        launch_single_fn=_cap_single, launch_mt_fn=_cap_mt,
    )
    assert len(seen_buckets) == 1
    assert seen_buckets[0]["step_ptrs"].tolist() == [opt.state[p0]["step"].data_ptr(), opt.state[p1]["step"].data_ptr()]

    # Resume roundtrip keeps capturable step_t as 8-byte int64 and enqueues cleanly.
    p0_r, p1_r, _, _ = _make_bf16_shards(_SEED_BASE + 11)
    opt_r = ZipSRAdamW(
        [{"params": [p0_r, p1_r], "lr": 1e-3, "weight_decay": 0.0, "capturable": True}],
        use_triton=True,
        warn_untagged_params=False,
    )
    opt_r._plugin_mode = "auto"
    opt_r._plugin_backend_active = False
    opt_r.load_state_dict(opt.state_dict())
    grp_r = opt_r.param_groups[0]
    mt_r: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for idx, p in enumerate((p0_r, p1_r)):
        st_r = opt_r.state[p]
        assert st_r["step"].dtype == torch.int64 and st_r["step"].numel() * st_r["step"].element_size() == 8
        assert p.grad is not None
        assert enqueue_mt_if_eligible(
            opt_r, mt_r, p, p, p.grad, grp_r, st_r, idx, idx,
            lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0,
            triton_available=True, is_triton_device_fn=lambda _d: True,
            validate_dtypes_fn=validate_triton_kernel_dtypes, capturable=True,
        ) is True

    # Single-element capturable MT flush with Python float lr increments int64 step without RuntimeError.
    ps, _, _, _ = _make_bf16_shards(_SEED_BASE + 12)
    opt_s = ZipSRAdamW(
        [{"params": [ps], "lr": 1e-3, "weight_decay": 0.0, "capturable": True}],
        use_triton=True,
        warn_untagged_params=False,
    )
    opt_s._plugin_mode = "auto"
    opt_s._plugin_backend_active = False
    grp_s = opt_s.param_groups[0]
    st_s, _ = opt_s._get_or_init_state(ps, grp_s, use_fp32_state=False, capturable=True)
    # Legacy manually injected 0-D float32 step migrates cleanly to int64 outside graph capture.
    st_s["step"] = torch.zeros((), dtype=torch.float32)
    mt_s: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    assert ps.grad is not None
    assert enqueue_mt_if_eligible(
        opt_s, mt_s, ps, ps, ps.grad, grp_s, st_s, 0, 0,
        lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0,
        triton_available=True, is_triton_device_fn=lambda _d: True,
        validate_dtypes_fn=validate_triton_kernel_dtypes, capturable=True,
    ) is True
    assert st_s["step"].dtype == torch.int64
    flush_mt_buckets(
        opt_s, mt_s,
        is_accelerator_tensor_fn=lambda _t: False, get_device_module_fn=lambda _d: None,
        launch_single_fn=_cap_single, launch_mt_fn=_cap_mt,
    )
    assert len(seen_single) == 1 and seen_single[0].dtype == torch.int64 and int(seen_single[0].item()) == 1

    # Negative: direct build_or_get_mt_bucket rejects float32 step_t fail-closed.
    with pytest.raises(ValueError, match="int64 step_t"):
        build_or_get_mt_bucket(
            opt_s._mt_cache, 8, ("cpu", 0),
            [{
                "p_local": ps, "g_local": ps.grad, "m_q": st_s["m_q"], "m_scale": st_s["m_scale"],
                "v_q": st_s["v_q"], "v_scale": st_s["v_scale"], "kahan": None,
                "n_blk": 2, "wd": 0.0, "seed_i64": 1, "elem_offset": 0,
                "capturable": True, "step_t": torch.zeros((), dtype=torch.float32),
            }],
        )
