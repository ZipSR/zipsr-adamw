# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU regression guards for ROCm/HIP routing, plugin cc, pager teardown, rccl, and stream lifetime."""
from __future__ import annotations

import subprocess
import sys
import weakref

import torch
import torch.nn as nn

from tests.conftest import REPO_ROOT
from zipsr_adamw.distributed.hsdp_resync import _resolve_hash_gather_device
from zipsr_adamw.distributed.moe_expert_pager import MoeExpertPager
from zipsr_adamw.runtime.activation_offload import _PendingHostPool


def _run_py_probe(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        env={
            "PYTHONPATH": str(REPO_ROOT / "src"),
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"probe failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    return proc.stdout


def test_split_mxfp8_blocks_rocm_hip_capabilities() -> None:
    out = _run_py_probe(
        """
import torch
from zipsr_adamw.integrations.split_mxfp8 import probe_mxfp8_hardware_route
torch.version.hip = "6.4"
torch.cuda.is_available = lambda: True
for cap in ((10, 3), (12, 0)):
    torch.cuda.get_device_capability = lambda *_a, _c=cap: _c
    try:
        probe_mxfp8_hardware_route()
    except RuntimeError as exc:
        assert "ROCm/HIP" in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected RuntimeError for ROCm cap={cap}")
print("MXFP8_ROCM_BLOCK_OK")
"""
    )
    assert "MXFP8_ROCM_BLOCK_OK" in out


def test_plugin_resolution_passes_cc_none_on_rocm_hip() -> None:
    out = _run_py_probe(
        """
import torch
import torch.nn as nn
import zipsr_adamw.kernels.plugin_api as papi
from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.kernels.dispatch import _resolve_plugin_for_call

seen_cc = []
class _RecorderBackend:
    name = "rocm_cc_probe"
    def supports(self, **kw):
        seen_cc.append(kw.get("cc"))
        return False

torch.version.hip = "6.4"
torch.cuda.is_available = lambda: True
torch.cuda.get_device_capability = lambda *_a: (11, 0)
papi.discover_kernel_backends = lambda: [_RecorderBackend()]
assert papi.resolve_kernel_backend(device="cuda:0", requested="rocm_cc_probe") is None
assert seen_cc == [None], seen_cc

m = nn.Linear(8, 8, bias=False)
opt = ZipSRAdamW(m, lr=1e-3, use_triton=False, quiet_startup_summary=True)
opt._plugin_explicit_instance = _RecorderBackend()
opt._resolved_backend_cache.clear()
res = _resolve_plugin_for_call(
    opt, dev=torch.device("cuda:0"), eff_mode=1, epilogue=0,
    p_dtype=torch.bfloat16, g_dtype=torch.bfloat16, use_cautious=True,
)
assert res is None and seen_cc == [None, None], seen_cc
print("PLUGIN_CC_NONE_OK")
"""
    )
    assert "PLUGIN_CC_NONE_OK" in out


def test_moe_pager_close_syncs_streams_before_closing_stores() -> None:
    order: list[str] = []

    class _OrderStream:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def synchronize(self) -> None:
            order.append(f"sync_{self._tag}")

    class _OrderClosable:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def close(self) -> None:
            order.append(f"close_{self._tag}")

    class _ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Parameter(torch.randn(4, 8, 8))

    toy_m = _ToyMoE()
    pager = MoeExpertPager(
        toy_m, moe_params=[("gate_proj", toy_m.gate_proj)],
        hot_expert_slots_per_layer=1, device="cpu", use_pinned_mem=False,
    )
    pager._h2d_stream = _OrderStream("h2d")
    pager._d2h_stream = _OrderStream("d2h")
    pager.layers[0]["prefetch_event"] = object()
    pager.layers[0]["store"] = _OrderClosable("store")
    pager.arena = _OrderClosable("arena")  # type: ignore[assignment]
    pager.fences[0].acquire_h2d(0)
    pager.fences[0].release(event=object())

    pager.close()
    assert order == ["sync_h2d", "sync_d2h", "close_store", "close_arena"]
    assert "prefetch_event" not in pager.layers[0]
    assert pager.fences[0].event is None and pager.fences[0].state == "idle"
    assert pager._h2d_stream is None and pager._d2h_stream is None


def test_rccl_backend_routes_to_cuda_device() -> None:
    class _CudaDevHolder:
        device = torch.device("cuda", 1)

    assert _resolve_hash_gather_device([_CudaDevHolder()], "rccl") == torch.device("cuda", 1)  # type: ignore[list-item]
    out = _run_py_probe(
        """
import torch
import torch.distributed as dist
from zipsr_adamw.distributed.mesh_ddp import _ls_zdr2_pg_info
from zipsr_adamw.runtime.grad_pipeline import _resolve_sync_device

torch.cuda.is_available = lambda: True
torch.cuda.current_device = lambda: 0
dist.is_available = lambda: True
dist.is_initialized = lambda: True
dist.get_world_size = lambda group=None: 2
dist.get_backend = lambda group=None: "rccl"
assert _ls_zdr2_pg_info(None) == (2, True, torch.device("cuda", 0))
assert _resolve_sync_device(object(), [], None) == torch.device("cuda", 0)
print("RCCL_ROUTE_OK")
"""
    )
    assert "RCCL_ROUTE_OK" in out


def test_pending_host_pool_keeps_stream_alive_until_reap_or_drain() -> None:
    class _StreamHandle:
        pass

    class _CompletionToken:
        def __init__(self, done: bool) -> None:
            self.done = done
            self.synced = False

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.synced = True

    pool = _PendingHostPool()
    s_ref = _StreamHandle()
    s_weak = weakref.ref(s_ref)
    ev = _CompletionToken(done=False)
    pool.keep(ev, torch.zeros(4), stream=s_ref)
    del s_ref
    pool.reap()
    assert s_weak() is not None
    ev.done = True
    pool.reap()
    assert s_weak() is None

    s2 = _StreamHandle()
    s2_weak = weakref.ref(s2)
    ev2 = _CompletionToken(done=False)
    pool.keep(ev2, torch.zeros(4), stream=s2)
    del s2
    assert s2_weak() is not None
    pool.drain()
    assert ev2.synced is True and s2_weak() is None
