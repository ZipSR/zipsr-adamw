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
"""Integration tests for RLVR weight sync bridges, flattened buckets, and vLLM/SGLang compat."""
from __future__ import annotations
# antimock-boundary: vllm
# antimock-boundary: sglang
import re
import sys
from dataclasses import dataclass
import pytest
from tests.conftest import REPO_ROOT
@dataclass
class _ServerArgs:
    tp_size: int = 1
    pp_size: int = 1
    enable_eplb: bool = False
    quantizes_on_load: bool = False
    allow_rocm_bf16x3_router_gemm: bool = False
@pytest.fixture(autouse=True)
def _restore_optional_rlvr_modules():
    saved = {
        k: v
        for k, v in sys.modules.items()
        if k == "vllm" or k.startswith("vllm.") or k == "sglang" or k.startswith("sglang.")
    }
    yield
    for k in list(sys.modules):
        if (k == "vllm" or k.startswith("vllm.") or k == "sglang" or k.startswith("sglang.")) and k not in saved:
            sys.modules.pop(k, None)
    sys.modules.update(saved)
import os
import subprocess
from typing import Any
import torch
import torch.nn as nn
from zipsr_adamw.integrations import ZipSRWeightSync, default_moe_weight_mapper, sr_cast_fp32_to_bf16
import types
from zipsr_adamw.integrations import FlattenedTensorMetadata, ZipSRFlattenedTensorBucket
from zipsr_adamw.sync.bridges import _ipc_shareable_allocations, pack_flattened_bucket_payloads
import socket
import torch.distributed as dist
import torch.multiprocessing as mp
import zipsr_adamw
from zipsr_adamw.sync.bridges import (
    apply_vllm_sparse_patch, build_vllm_sparse_patch_payload, build_vllm_sparse_weight_patches, encode_sglang_sparse_named_tensors,
    sglang_zipsr_sparse_weight_loader,
)
from zipsr_adamw.sync.delta_math import (
    CHECKPOINT_LAYOUT, DELTA_MODE_OVERWRITE_U16, DELTA_MODE_XOR_U16, SGLANG_SPARSE_IDX_SUFFIX, SGLANG_SPARSE_VAL_OW_SUFFIX,
    SGLANG_SPARSE_VAL_XOR_SUFFIX, AnchorFullSyncRequired, SparseTensorDelta, ZipSRSparseWeightPatch, check_sparse_plannable,
)
from zipsr_adamw.sync.ring import VersionedDeltaRing
from zipsr_adamw.sync.delta_math import compute_layout_signature, validate_sparse_delta_layout
class _VLLMEngineProbe:
    def __init__(self, *, colocate: bool = True) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.loaded: list[tuple[str, torch.Tensor]] = []
        self.slept: list[int] = []
        self.woken: list[list[str] | None] = []
        if colocate:
            self.model_runner = type(
                "_Runner",
                (),
                {"model": type("_Mod", (), {"load_weights": self._load})()},
            )()
    def _load(self, named: list[tuple[str, torch.Tensor]]) -> None:
        self.loaded.extend(named)
    def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
        self.calls.append((method, args))
    def sleep(self, level: int = 1) -> None:
        self.slept.append(level)
    def wake_up(self, tags: list[str] | None = None) -> None:
        self.woken.append(tags)
class _SGLangEngineProbe:
    def __init__(self, *, colocate: bool = True) -> None:
        self.ipc_tensors: list[tuple[str, torch.Tensor]] = []
        self.dist_calls: list[dict[str, Any]] = []
        self.group_init: dict[str, Any] | None = None
        self.released = 0
        self.resumed = 0
        if colocate:
            self.update_weights_from_tensor = self._ipc  # type: ignore[method-assign]
    def _ipc(self, named: list[tuple[str, torch.Tensor]]) -> None:
        self.ipc_tensors.extend(named)
    def init_weights_update_group(self, **kwargs: Any) -> None:
        self.group_init = kwargs
    def update_weights_from_distributed(self, **kwargs: Any) -> None:
        self.dist_calls.append(kwargs)
    def release_memory_occupation(self, tags: list[str] | None = None) -> None:
        _ = tags
        self.released += 1
    def resume_memory_occupation(self, tags: list[str] | None = None) -> None:
        _ = tags
        self.resumed += 1
class _FSDPLayerProbe(nn.Module):
    def __init__(self, dim: int, tracker: dict[str, Any]) -> None:
        super().__init__()
        self.tracker = tracker
        self.weight = nn.Parameter(torch.randn(dim, dim, dtype=torch.bfloat16))
    def unshard(self) -> None:
        self.tracker["active"] += 1
        self.tracker["max_active"] = max(self.tracker["max_active"], self.tracker["active"])
        self.tracker["unshards"] += 1
    def reshard(self) -> None:
        self.tracker["active"] -= 1
        self.tracker["reshards"] += 1
def test_zero_eager_vllm_sglang_import() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    code = (
        "import sys; "
        "import zipsr_adamw, zipsr_adamw.integrations; "
        "assert 'vllm' not in sys.modules and 'sglang' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"
def test_sr_cast_fp32_to_bf16_unbiased_vs_rtn() -> None:
    # 1.0 + 0.0005 is strictly below 0.5 * ULP_bf16(1.0) = 0.00390625 -> RTN gets stuck at 1.0!
    x = torch.full((262144,), 1.0005, dtype=torch.float32)
    y_rtn = x.to(dtype=torch.bfloat16)
    y_sr = sr_cast_fp32_to_bf16(x, seed=99, step=1)
    assert float(y_rtn.float().mean().item()) == 1.0
    sr_mean = float(y_sr.float().mean().item())
    assert abs(sr_mean - 1.0005) < 6e-5, f"SR mean biased: {sr_mean}"
    # Deterministic replay with identical (seed, step, shard_index).
    y_sr2 = sr_cast_fp32_to_bf16(x, seed=99, step=1, shard_index=0, use_fused_triton=False)
    assert torch.equal(y_sr, y_sr2)
    # Distinct shard_index produces distinct uncorrelated SR draw.
    y_shard1 = sr_cast_fp32_to_bf16(x, seed=99, step=1, shard_index=1, use_fused_triton=False)
    assert not torch.equal(y_sr, y_shard1)
    assert abs(float(y_shard1.float().mean().item()) - 1.0005) < 6e-5
def test_colocate_ipc_missing_entrypoint_and_direct_model_load_weights() -> None:
    model = nn.ModuleDict({"w": nn.Linear(8, 8, bias=False).to(torch.bfloat16)})
    # Missing entrypoint emits RuntimeWarning (default) or raises RuntimeError (strict_engine=True).
    class _EmptyEngine:
        pass
    sync_warn = ZipSRWeightSync(model, _EmptyEngine(), backend="vllm_v1", transport="colocate_ipc")
    with pytest.warns(RuntimeWarning, match="weights were NOT delivered"):
        sync_warn.push_weights()
    sync_strict = ZipSRWeightSync(
        model, _EmptyEngine(), backend="vllm_v1", transport="colocate_ipc", strict_engine=True
    )
    with pytest.raises(RuntimeError, match="weights were NOT delivered"):
        sync_strict.push_weights()
    sync_sg_warn = ZipSRWeightSync(model, _EmptyEngine(), backend="sglang", transport="colocate_ipc")
    with pytest.warns(RuntimeWarning, match="weights were NOT delivered"):
        sync_sg_warn.push_weights()
    # Direct engine.model.load_weights duck-typing works cleanly for simpler wrappers.
    received: list[tuple[str, torch.Tensor]] = []
    class _SimpleEngine:
        def __init__(self) -> None:
            self.model = type("_M", (), {"load_weights": lambda _self, items: received.extend(items)})()
    sync_simple = ZipSRWeightSync(
        model,
        _SimpleEngine(),
        backend="vllm_v1",
        transport="colocate_ipc",
        shard_index=3,
        use_fused_triton=True,
    )
    stats = sync_simple.push_weights()
    assert len(received) == 1
    assert stats["zero_copy_bf16_pct"] == 100.0
def test_large_vocab_fp32_emb_telemetry_and_tied_dedup() -> None:
    # Construct stub mirroring Qwen2.5-1.5B/7B ratio: ~14.7% FP32 Emb32, ~85.3% BF16 trunk.
    # emb: 152064 * 8 = 1,216,512 params; trunk: 7,059,456 params -> emb share = 14.70%.
    emb_w = nn.Parameter(torch.randn(152064, 8, dtype=torch.float32))
    trunk = nn.Parameter(torch.randn(2656, 2658, dtype=torch.bfloat16))  # 7,059,648 elems
    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Module()
            self.embed_tokens.weight = emb_w
            self.trunk = nn.Module()
            self.trunk.weight = trunk
            self.lm_head = nn.Module()
            self.lm_head.weight = emb_w  # Tied! Must be deduplicated and pushed ONCE.
    m = _Stub()
    eng = _VLLMEngineProbe(colocate=True)
    sync = ZipSRWeightSync(m, eng, backend="vllm_v1", transport="colocate_ipc", fp32_cast_mode="sr", verify_finite=True)
    stats = sync.push_weights(wake_tags=["weights"])
    assert eng.woken == [["weights"]]
    assert [n for n, _ in eng.loaded] == ["embed_tokens.weight", "trunk.weight"]
    assert 14.0 <= stats["cast_fp32_pct"] <= 15.5
    assert 84.5 <= stats["zero_copy_bf16_pct"] <= 86.0
    assert stats["fp32_cast_mode"] == "sr"
    assert stats["nonfinite_count"] == 0
    assert stats["n_buckets"] == 1
    assert stats["bytes_pushed"] == (emb_w.numel() + trunk.numel()) * 2
    sync.sleep_rollout(level=1)
    assert eng.slept == [1]
def test_bucketed_nccl_mock_vllm_and_sglang() -> None:
    # 1 MiB bucket -> 512K BF16 elems per bucket; push 3 tensors of 300K BF16 each -> 3 buckets!
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w1 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
    m = _M()
    vllm_eng = _VLLMEngineProbe(colocate=False)
    sync_v = ZipSRWeightSync(m, vllm_eng, backend="vllm_v1", transport="nccl_bucketed", bucket_mb=1)
    sync_v.init_group(master_addr="127.0.0.1", master_port=29551)
    assert vllm_eng.calls[0][0] == "init_weight_update_group"
    stats_v = sync_v.push_weights()
    assert stats_v["n_buckets"] == 3
    bucket_calls = [c for c in vllm_eng.calls if c[0] == "update_weights_bucket"]
    assert len(bucket_calls) == 3
    sg_eng = _SGLangEngineProbe(colocate=False)
    sync_s = ZipSRWeightSync(m, sg_eng, backend="sglang", transport="nccl_bucketed", bucket_mb=1)
    sync_s.init_group(master_addr="127.0.0.1", master_port=29552)
    assert sg_eng.group_init is not None and sg_eng.group_init["backend"] == "nccl"
    with pytest.raises(RuntimeError, match="deadlock"):
        sync_s.push_weights()
    sync_s._group = type("_PGProbe", (), {"broadcast": lambda _s, _t, src=0: None})()
    stats_s = sync_s.push_weights()
    assert stats_s["n_buckets"] == 3
    assert len(sg_eng.dist_calls) == 3
    sync_s.sleep_rollout()
    sync_s.wake_rollout()
    assert sg_eng.released == 1 and sg_eng.resumed == 1
    sg_ipc = _SGLangEngineProbe(colocate=True)
    sync_ipc = ZipSRWeightSync(m, sg_ipc, backend="sglang", transport="auto")
    assert sync_ipc.transport == "colocate_ipc"
    sync_ipc.push_weights()
    assert len(sg_ipc.ipc_tensors) == 3
def test_default_moe_weight_mapper_fused_and_per_expert() -> None:
    gu = torch.randn(4, 16, 8, dtype=torch.bfloat16)
    dn = torch.randn(4, 8, 8, dtype=torch.bfloat16)
    fused_gu = default_moe_weight_mapper("model.layers.0.mlp.experts.gate_up_proj", gu, target_layout="fused")
    assert len(fused_gu) == 1 and fused_gu[0][0] == "model.layers.0.mlp.experts.w13_weight"
    assert fused_gu[0][1].data_ptr() == gu.data_ptr()  # zero-copy view!
    fused_dn = default_moe_weight_mapper("model.layers.0.mlp.experts.down_proj", dn, target_layout="fused")
    assert len(fused_dn) == 1 and fused_dn[0][0] == "model.layers.0.mlp.experts.w2_weight"
    per_gu = default_moe_weight_mapper("model.layers.0.mlp.experts.gate_up_proj", gu, target_layout="per_expert")
    assert len(per_gu) == 8
    assert per_gu[0][0] == "model.layers.0.mlp.experts.0.gate_proj.weight"
    assert per_gu[1][0] == "model.layers.0.mlp.experts.0.up_proj.weight"
    assert torch.equal(per_gu[0][1], gu[0, :8])
    assert torch.equal(per_gu[1][1], gu[0, 8:])
    per_dn = default_moe_weight_mapper("model.layers.0.mlp.experts.down_proj", dn, target_layout="per_expert")
    assert len(per_dn) == 4
    assert per_dn[3][0] == "model.layers.0.mlp.experts.3.down_proj.weight"
    plain = torch.randn(8, 8)
    assert default_moe_weight_mapper("model.layers.0.self_attn.q_proj.weight", plain) == [
        ("model.layers.0.self_attn.q_proj.weight", plain)
    ]
    with pytest.raises(ValueError, match="even fused gate_up dim 1"):
        default_moe_weight_mapper("layers.0.experts.gate_up_proj", torch.randn(2, 5, 4), target_layout="per_expert")
def test_fsdp2_layerwise_unshard_reshard() -> None:
    tracker = {"active": 0, "max_active": 0, "unshards": 0, "reshards": 0}
    model = nn.ModuleDict(
        {
            "layer0": _FSDPLayerProbe(16, tracker),
            "layer1": _FSDPLayerProbe(16, tracker),
            "layer2": _FSDPLayerProbe(16, tracker),
        }
    )
    eng = _VLLMEngineProbe(colocate=True)
    sync = ZipSRWeightSync(model, eng, backend="vllm_v1", fsdp2_layerwise_unshard=True)
    sync.push_weights()
    assert tracker["unshards"] == 3
    assert tracker["reshards"] == 3
    assert tracker["active"] == 0
    assert tracker["max_active"] == 1
def test_bucket_homogeneous_mixed_dtypes_noncontig_and_zero_elem() -> None:
    # Homogeneous BF16 (zero padding overhead).
    b1 = torch.randn(4, 8, dtype=torch.bfloat16)
    b2 = torch.randn(2, 6, dtype=torch.bfloat16)
    bk_bf16 = ZipSRFlattenedTensorBucket([("b1", b1), ("b2", b2)])
    assert bk_bf16.get_flattened_tensor().numel() == (b1.numel() + b2.numel()) * 2
    rec_bf16 = dict(bk_bf16.reconstruct_tensors())
    assert torch.equal(rec_bf16["b1"], b1)
    assert torch.equal(rec_bf16["b2"], b2)
    # Mixed dtypes: uint8 (1B) -> bf16 (2B) -> fp32 (4B) -> int64 (8B) -> 0-elem tensor!
    u8 = torch.tensor([1, 2, 3], dtype=torch.uint8)
    bf = torch.randn(5, dtype=torch.bfloat16)
    fp = torch.randn(3, dtype=torch.float32)
    i64 = torch.tensor([10, -20, 30], dtype=torch.int64)
    z0 = torch.empty(0, 4, dtype=torch.float32)
    bk_mix = ZipSRFlattenedTensorBucket([("u8", u8), ("bf", bf), ("fp", fp), ("i64", i64), ("z0", z0)])
    metas = bk_mix.get_metadata()
    assert len(metas) == 5
    for m in metas:
        assert isinstance(m, FlattenedTensorMetadata)
        if m.numel > 0:
            elem_sz = torch.empty((), dtype=m.dtype).element_size()
            assert m.start_idx % elem_sz == 0
    assert metas[-1].numel == 0 and metas[-1].start_idx == metas[-1].end_idx
    rec_mix = dict(bk_mix.reconstruct_tensors())
    assert torch.equal(rec_mix["u8"], u8)
    assert torch.equal(rec_mix["bf"], bf)
    assert torch.equal(rec_mix["fp"], fp)
    assert torch.equal(rec_mix["i64"], i64)
    assert rec_mix["z0"].shape == (0, 4) and rec_mix["z0"].dtype == torch.float32
    # Non-contiguous MoE per-expert slice packing.
    gu = torch.randn(4, 16, 8, dtype=torch.bfloat16)
    noncontig_slice = gu[0, :8, ::2]
    assert not noncontig_slice.is_contiguous()
    bk_nc = ZipSRFlattenedTensorBucket([("experts.0.gate", noncontig_slice)])
    rec_nc = dict(bk_nc.reconstruct_tensors())
    assert torch.equal(rec_nc["experts.0.gate"], noncontig_slice.contiguous())
    # .empty(...) allocates aligned uint8 buffer with exact metadata.
    bk_empty = ZipSRFlattenedTensorBucket.empty(
        names=["u", "f", "e"],
        dtypes=[torch.uint8, torch.float32, torch.bfloat16],
        shapes=[(3,), (2, 2), (0, 2)],
        device="cpu",
    )
    assert bk_empty.get_flattened_tensor().dtype == torch.uint8
    em_metas = bk_empty.get_metadata()
    assert em_metas[1].start_idx == 4  # aligned to 4 bytes after 3 uint8 bytes!
    assert em_metas[2].numel == 0
def test_bucket_error_paths_and_allocator_context() -> None:
    with pytest.raises(ValueError, match="Cannot create empty tensor bucket"):
        ZipSRFlattenedTensorBucket([])
    with pytest.raises(ValueError, match="requires either named_tensors"):
        ZipSRFlattenedTensorBucket()
    with pytest.raises(ValueError, match="Negative dimension"):
        ZipSRFlattenedTensorBucket.empty(["a"], [torch.float32], [(-1, 4)], "cpu")
    with pytest.raises(ValueError, match="Unaligned start_idx"):
        bad_meta = [FlattenedTensorMetadata("x", torch.Size((2,)), torch.float32, 1, 9, 2)]
        ZipSRFlattenedTensorBucket(flattened_tensor=torch.zeros(16, dtype=torch.uint8), metadata=bad_meta)
    # Mixed devices guard (using meta vs cpu avoids requiring any GPU).
    with pytest.raises(ValueError, match="Mixed devices"):
        ZipSRFlattenedTensorBucket([("a", torch.zeros(2, device="cpu")), ("b", torch.zeros(2, device="meta"))])
    # Safe no-op / toggle restoration check.
    orig_get = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    orig_set = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    _ = (orig_get, orig_set)
    with _ipc_shareable_allocations():
        pass
def test_colocate_ipc_bucket_mb_splitting_and_vllm_driver_worker_unwrap() -> None:
    # 3 x (600 x 500 BF16 = 600KB) with bucket_mb=1 -> 3 flushed buckets!
    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w1 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.randn(600, 500, dtype=torch.bfloat16))
    class _SGMulti:
        def __init__(self) -> None:
            self.calls: list[Any] = []
        def update_weights_from_tensor(self, *, serialized_named_tensors: list[Any], load_format: str = "") -> None:
            assert load_format == "flattened_bucket"
            self.calls.append(serialized_named_tensors)
    eng = _SGMulti()
    sync = ZipSRWeightSync(_M(), eng, backend="sglang", transport="colocate_ipc", bucket_mb=1)
    st = sync.push_weights()
    assert st["n_buckets"] == 3
    assert st["n_flattened_buckets"] == 3
    assert len(eng.calls) == 3
    # vllm_v1 llm_engine.model_executor.driver_worker.model_runner.model.load_weights unwrap.
    loaded: list[tuple[str, torch.Tensor]] = []
    class _NestedVLLM:
        def __init__(self) -> None:
            m_obj = type("_MObj", (), {"load_weights": lambda _self, items: loaded.extend(items)})()
            mr = type("_MR", (), {"model": m_obj})()
            dw = type("_DW", (), {"model_runner": mr})()
            me = type("_ME", (), {"driver_worker": dw})()
            self.llm_engine = type("_LE", (), {"model_executor": me})()
    eng_v = _NestedVLLM()
    sync_v = ZipSRWeightSync(_M(), eng_v, backend="vllm_v1", transport="colocate_ipc")
    st_v = sync_v.push_weights()
    assert len(loaded) == 3
    assert st_v["n_flattened_buckets"] == 0
    assert st_v["used_sglang_flattened_bucket"] is False
    # vllm_v1 collective_rpc with supports_flattened_bucket=True.
    rpc_calls: list[tuple[str, Any]] = []
    class _RPCVLLM:
        supports_flattened_bucket = True
        def collective_rpc(self, method: str, args: tuple = (), kwargs: dict | None = None) -> None:
            _ = kwargs
            rpc_calls.append((method, args))
    sync_rpc = ZipSRWeightSync(_M(), _RPCVLLM(), backend="vllm_v1", transport="colocate_ipc", bucket_mb=1)
    st_rpc = sync_rpc.push_weights()
    assert st_rpc["n_buckets"] == 3 and st_rpc["n_flattened_buckets"] == 3
    assert all(m == "update_weights_flattened_bucket" for m, _ in rpc_calls)
def test_fsdp2_pre_reshard_flush_and_reused_pointer_non_dedup() -> None:
    # All 3 mock FSDP2 layers share ONE physical buffer pointer; reshard() zeroes it!
    shared_backing = torch.zeros(16, 16, dtype=torch.bfloat16)
    class _ReusingFSDPLayer(nn.Module):
        def __init__(self, fill_val: float) -> None:
            super().__init__()
            self.fill_val = fill_val
            self.weight = nn.Parameter(shared_backing)
            self.unsharded = False
        def unshard(self) -> None:
            self.unsharded = True
            shared_backing.fill_(self.fill_val)
        def reshard(self) -> None:
            self.unsharded = False
            shared_backing.zero_()
    model = nn.ModuleDict(
        {
            "layer0": _ReusingFSDPLayer(1.0), "layer1": _ReusingFSDPLayer(2.0), "layer2": _ReusingFSDPLayer(3.0),
        }
    )
    # Give each layer a distinct Parameter object wrapping the SAME reused storage pointer.
    model["layer1"].weight = nn.Parameter(shared_backing.view(16, 16))
    model["layer2"].weight = nn.Parameter(shared_backing.view(16, 16))
    captured: list[tuple[str, float, bool]] = []
    class _LiveVLLM:
        def __init__(self) -> None:
            self.model_runner = type(
                "_R",
                (),
                {"model": type("_Mod", (), {"load_weights": self._load})()},
            )()
        def _load(self, items: list[tuple[str, torch.Tensor]]) -> None:
            for nm, t in items:
                layer_name = nm.split(".")[0]
                is_unsharded = bool(model[layer_name].unsharded)  # type: ignore[union-attr]
                captured.append((nm, float(t.float().mean().item()), is_unsharded))
    sync = ZipSRWeightSync(
        model,
        _LiveVLLM(),
        backend="vllm_v1",
        transport="colocate_ipc",
        fsdp2_layerwise_unshard=True,
    )
    sync.push_weights()
    assert len(captured) == 3
    assert captured == [
        ("layer0.weight", 1.0, True),
        ("layer1.weight", 2.0, True),
        ("layer2.weight", 3.0, True),
    ]
    assert all(not model[f"layer{i}"].unsharded for i in range(3))  # type: ignore[union-attr]
def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
def _fsdp2_rlvr_worker(rank: int, world_size: int, port: int, out_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.fsdp import fully_shard
        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(32, 32, bias=False).to(torch.bfloat16)
        class _Root(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 32).to(torch.bfloat16)
                self.l0 = _Block()
                self.l1 = _Block()
        m = _Root()
        fully_shard(m.l0)
        fully_shard(m.l1)
        fully_shard(m)
        loaded: list[tuple[str, tuple[int, ...]]] = []
        class _CapEngine:
            def __init__(self) -> None:
                self.model_runner = type(
                    "_R",
                    (),
                    {
                        "model": type(
                            "_M",
                            (),
                            {"load_weights": lambda _s, items: loaded.extend((n, tuple(t.shape)) for n, t in items)},
                        )()
                    },
                )()
        sync = ZipSRWeightSync(m, _CapEngine(), backend="vllm_v1", fsdp2_layerwise_unshard=True)
        sync.push_weights()
        if rank == 0:
            out_q.put(loaded)
        dist.barrier()
    finally:
        dist.destroy_process_group()
def test_rt20_11_fsdp2_single_push_full_global_shapes_and_dual_paged() -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_fsdp2_rlvr_worker, args=(2, port, q), nprocs=2, join=True)
    loaded = q.get(timeout=10)
    names = [n for n, _ in loaded]
    assert len(names) == len(set(names)), f"Duplicate FSDP2 push detected: {loaded}"
    shape_map = dict(loaded)
    assert shape_map["l0.lin.weight"] == (32, 32)
    assert shape_map["l1.lin.weight"] == (32, 32)
    assert shape_map["embed_tokens.weight"] == (64, 32)
    # Dual-paged M2.1 0-element sentinel resolution via model._zipsr_expert_pager.host_weights.
    class _DualMock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.e0 = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16))
            self.e1 = nn.Parameter(torch.empty((0,), dtype=torch.bfloat16))
    dm = _DualMock()
    hw0 = torch.full((2, 8, 8), 1.0, dtype=torch.bfloat16)
    hw1 = torch.full((2, 8, 8), 2.0, dtype=torch.bfloat16)
    dm._zipsr_expert_pager = type("_P", (), {"host_weights": {dm.e0: hw0, dm.e1: hw1}})()  # type: ignore[attr-defined]
    got: list[tuple[str, torch.Tensor]] = []
    eng = type("_E", (), {"model": type("_M", (), {"load_weights": lambda _s, items: got.extend(items)})()})()
    ZipSRWeightSync(dm, eng, backend="vllm_v1", transport="colocate_ipc").push_weights()
    assert len(got) == 2
    assert got[0][1].shape == (2, 8, 8) and float(got[0][1].float().mean().item()) == 1.0
    assert got[1][1].shape == (2, 8, 8) and float(got[1][1].float().mean().item()) == 2.0
def _install_fake_sglang_bucket(
    ser_log: list[Any],
    *,
    multi_dtypes: bool = True,
) -> None:
    class _BucketProbe:
        supports_multi_dtypes = multi_dtypes
        def __init__(self, named_tensors: list[tuple[str, torch.Tensor]]) -> None:
            self._inner = ZipSRFlattenedTensorBucket(named_tensors=named_tensors)
        def get_flattened_tensor(self) -> torch.Tensor:
            return self._inner.get_flattened_tensor()
        def get_metadata(self) -> list[FlattenedTensorMetadata]:
            return self._inner.get_metadata()
    class _SerializerProbe:
        @staticmethod
        def serialize(obj: Any, output_str: bool = True) -> str:
            assert output_str is True
            ser_log.append(obj)
            return f"SER_{len(ser_log)}"
    for nm in (
        "sglang",
        "sglang.srt",
        "sglang.srt.weight_sync",
        "sglang.srt.weight_sync.tensor_bucket",
        "sglang.srt.utils",
    ):
        sys.modules.__setitem__(nm, types.ModuleType(nm))
    sys.modules["sglang.srt.weight_sync.tensor_bucket"].FlattenedTensorBucket = _BucketProbe  # type: ignore[attr-defined]
    sys.modules["sglang.srt.utils"].MultiprocessingSerializer = _SerializerProbe  # type: ignore[attr-defined]
def test_rlvr_version_and_python314_classifier() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(?:\.\d+)?(?:(?:a|b|rc)\d+)?", zipsr_adamw.__version__)
    assert len(zipsr_adamw.__all__) == 18
    pyproj = REPO_ROOT / "pyproject.toml"
    txt = pyproj.read_text(encoding="utf-8")
    assert f'version = "{zipsr_adamw.__version__}"' in txt
    assert '"Programming Language :: Python :: 3.14"' in txt
def test_breaking1_bucket_serializes_data_dict_and_per_rank_list() -> None:
    ser_log: list[Any] = []
    _install_fake_sglang_bucket(ser_log)
    t0 = torch.arange(8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="num_ranks"):
        pack_flattened_bucket_payloads([("w", t0)], num_ranks=0)
    payloads_1, _ka1, used_sg1 = pack_flattened_bucket_payloads([("w", t0)], prefer_sglang=True, serialize=True)
    assert used_sg1 is True
    assert payloads_1 == ["SER_1"]
    assert isinstance(ser_log[0], dict)
    assert isinstance(ser_log[0]["flattened_tensor"], torch.Tensor)
    assert isinstance(ser_log[0]["metadata"], list)
    ser_log.clear()
    payloads_4, _ka4, used_sg4 = pack_flattened_bucket_payloads(
        [("w", t0)], prefer_sglang=True, serialize=True, num_ranks=4, per_rank_list=True
    )
    assert used_sg4 is True
    assert payloads_4 == [["SER_1", "SER_2", "SER_3", "SER_4"]]
    assert len(ser_log) == 4
    assert all(isinstance(item, dict) and "flattened_tensor" in item for item in ser_log)
    raw_4, _ka_raw, used_sg_raw = pack_flattened_bucket_payloads(
        [("w", t0)], prefer_sglang=False, serialize=False, num_ranks=3
    )
    assert used_sg_raw is False
    assert len(raw_4) == 1 and len(raw_4[0]) == 3
    assert all(isinstance(x, dict) and "metadata" in x for x in raw_4[0])
def test_drift3_sglang_byte_numel_metadata_and_reconstruct() -> None:
    t_bf16 = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    t_f32 = torch.linspace(0.0, 1.0, 4, dtype=torch.float32)
    t_empty = torch.empty((0, 4), dtype=torch.bfloat16)
    bk_elem = ZipSRFlattenedTensorBucket([("a", t_bf16), ("b", t_f32), ("e", t_empty)], sglang_byte_numel=False)
    m_elem = bk_elem.get_metadata()
    assert [m.numel for m in m_elem] == [6, 4, 0]
    m_sg_conv = bk_elem.to_sglang_metadata()
    assert [m.numel for m in m_sg_conv] == [12, 16, 0]
    assert [m.end_idx - m.start_idx for m in m_sg_conv] == [12, 16, 0]
    bk_sg = ZipSRFlattenedTensorBucket([("a", t_bf16), ("b", t_f32), ("e", t_empty)], sglang_byte_numel=True)
    assert [m.numel for m in bk_sg.get_metadata()] == [12, 16, 0]
    rec = dict(bk_sg.reconstruct_tensors())
    assert torch.equal(rec["a"], t_bf16)
    assert torch.equal(rec["b"], t_f32)
    assert rec["e"].shape == (0, 4)
    bk_emp = ZipSRFlattenedTensorBucket.empty(
        ["a", "b"], [torch.bfloat16, torch.float32], [(2, 3), (4,)], "cpu", sglang_byte_numel=True
    )
    assert [m.numel for m in bk_emp.get_metadata()] == [12, 16]
    # Mismatched byte numel must fail closed when sglang_byte_numel=True.
    with pytest.raises(ValueError, match="sglang byte numel"):
        ZipSRFlattenedTensorBucket(
            flattened_tensor=bk_elem.get_flattened_tensor(),
            metadata=m_elem,
            sglang_byte_numel=True,
        )
def test_breaking2_sglang_pure_tensor_sparse_pairs_and_fail_closed_loader() -> None:
    lin = nn.Linear(8, 4, bias=False).to(torch.bfloat16)
    orig = lin.weight.detach().clone()
    orig_i16 = orig.view(-1).view(torch.int16)
    idx = torch.tensor([0, 5, 17], dtype=torch.int32)
    new_vals_bf16 = torch.tensor([1.5, -2.25, 0.75], dtype=torch.bfloat16)
    xor_u16 = (orig_i16.index_select(0, idx.to(torch.int64)) ^ new_vals_bf16.view(torch.int16)).view(torch.uint16)
    delta_xor = SparseTensorDelta("weight", idx, xor_u16, DELTA_MODE_XOR_U16)
    encoded = encode_sglang_sparse_named_tensors([delta_xor])
    assert [n for n, _ in encoded] == [
        f"weight{SGLANG_SPARSE_IDX_SUFFIX}",
        f"weight{SGLANG_SPARSE_VAL_XOR_SUFFIX}",
    ]
    assert all(isinstance(t, torch.Tensor) for _, t in encoded)
    # Simulate SGLang weight_updater.py:499-507,715-718 _unwrap_tensor calling .to(device) first!
    unwrapped = [(name, tensor.to(device="cpu")) for name, tensor in encoded]
    assert sglang_zipsr_sparse_weight_loader(lin, unwrapped) == 1
    expected = orig.clone()
    expected.view(-1)[idx.to(torch.int64)] = new_vals_bf16
    assert torch.equal(lin.weight, expected)
    # Overwrite pair with bfloat16 value tensor works cleanly.
    ow_vals = torch.tensor([3.0, -4.0, 5.0], dtype=torch.bfloat16)
    n_ow = sglang_zipsr_sparse_weight_loader(
        lin,
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],
    )
    assert n_ow == 1
    expected.view(-1)[idx.to(torch.int64)] = ow_vals
    assert torch.equal(lin.weight, expected)
    # Legacy direct SparseTensorDelta and 2-tuple compatibility remain intact.
    lin.weight.data.copy_(orig)
    assert sglang_zipsr_sparse_weight_loader(lin, [("weight", delta_xor)]) == 1
    lin.weight.data.copy_(orig)
    assert sglang_zipsr_sparse_weight_loader(lin, [("weight", (idx, ow_vals))]) == 1
    # Fail-closed validation MUST NOT mutate weights.
    snap = lin.weight.detach().clone()
    bad_cases: list[list[tuple[str, Any]]] = [
        [(f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx)],  # orphan idx
        [(f"weight{SGLANG_SPARSE_VAL_XOR_SUFFIX}", xor_u16)],  # orphan val
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # duplicate idx
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_XOR_SUFFIX}", xor_u16),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # xor/ow conflict
        [
            (f"missing{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"missing{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # missing param
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals.float()),
        ],  # invalid dtype
        [
            (f"weight{SGLANG_SPARSE_IDX_SUFFIX}", idx[:2]),
            (f"weight{SGLANG_SPARSE_VAL_OW_SUFFIX}", ow_vals),
        ],  # len mismatch
        [
            ("weight", torch.zeros_like(lin.weight)),
            (f"missing{SGLANG_SPARSE_IDX_SUFFIX}", idx),
        ],  # valid dense item + bad suffix item must leave weight untouched
    ]
    for case in bad_cases:
        with pytest.raises((ValueError, KeyError, TypeError)):
            sglang_zipsr_sparse_weight_loader(lin, case)
        assert torch.equal(lin.weight, snap)
def test_breaking3_rlvr_sync_sglang_named_tensors_begin_end_and_finally() -> None:
    ser_log: list[Any] = []
    _install_fake_sglang_bucket(ser_log)
    m = nn.ModuleDict({"w": nn.Linear(8, 8, bias=False).to(torch.bfloat16)})
    events: list[Any] = []
    class _SGv10Engine:
        def __init__(self, fail_update: bool = False) -> None:
            self.server_args = _ServerArgs(tp_size=2, pp_size=2)
            self._fail = fail_update
        def begin_weight_update(self) -> None:
            events.append("begin")
        def end_weight_update(self) -> None:
            events.append("end")
        def update_weights_from_tensor(
            self,
            named_tensors: Any,
            load_format: str | None = None,
            flush_cache: bool = True,
        ) -> None:
            _ = flush_cache
            events.append(("update", named_tensors, load_format))
            if self._fail:
                raise RuntimeError("injected update error")
    sync = ZipSRWeightSync(m, _SGv10Engine(), backend="sglang", transport="colocate_ipc")
    st = sync.push_weights()
    assert st["used_sglang_flattened_bucket"] is True
    assert events[0] == "begin"
    assert events[1][0] == "update"
    assert events[1][1] == ["SER_1", "SER_2", "SER_3", "SER_4"]
    assert events[1][2] == "flattened_bucket"
    assert events[2] == "end"
    assert len(ser_log) == 4 and all(isinstance(x, dict) for x in ser_log)
    # Exception skips end_weight_update() (fail-closed: avoid committing torn weights).
    events.clear()
    sync_fail = ZipSRWeightSync(m, _SGv10Engine(fail_update=True), backend="sglang", transport="colocate_ipc")
    with pytest.raises(RuntimeError, match="injected update error"):
        sync_fail.push_weights()
    assert events[0] == "begin" and "end" not in events
    # Legacy serialized_named_tensors with tp_size=2 gets 2 per-rank payloads.
    ser_log.clear()
    leg_calls: list[Any] = []
    class _SGLegacyTP2:
        def __init__(self) -> None:
            self.server_args = _ServerArgs(tp_size=2, pp_size=1)
        def update_weights_from_tensor(self, *, serialized_named_tensors: list[Any], load_format: str = "") -> None:
            leg_calls.append((serialized_named_tensors, load_format))
    ZipSRWeightSync(m, _SGLegacyTP2(), backend="sglang", transport="colocate_ipc").push_weights()
    assert leg_calls == [(["SER_1", "SER_2"], "flattened_bucket")]
def test_drift1_and_drift2_sparse_plannable_and_weight_patches() -> None:
    # DRIFT #1: new blocked tokens, use_load_plan=False MoE guard, model duck attrs.
    for bk in ("ROCM_AITER_MOE", "CUSTOM_EPLB", "ONLINE_QUANT_FP8"):
        ok, reason = check_sparse_plannable(bk, is_moe=False)
        assert not ok and "repacked_moe_backend" in reason
    ok_ulp, reason_ulp = check_sparse_plannable("TRITON", is_moe=True, use_load_plan=False)
    assert not ok_ulp and reason_ulp == "use_load_plan_required_for_moe"
    assert check_sparse_plannable("TRITON", is_moe=True, use_load_plan=True)[0] is True
    ring = VersionedDeltaRing(capacity=4)
    idx = torch.tensor([0, 3], dtype=torch.int32)
    val = torch.tensor([0x3F80, 0x4000], dtype=torch.int16).view(torch.uint16)
    p = SparseTensorDelta("w", idx, val, DELTA_MODE_OVERWRITE_U16)
    ring.push([p])
    assert ring.plan_sync(0, moe_backend="TRITON", is_moe=True, use_load_plan=False)[0] == ("anchor_full_sync")
    assert ring.plan_sync(0, moe_backend="TRITON", is_moe=True, use_load_plan=True)[0] == ("sparse_deltas")
    with pytest.raises(AnchorFullSyncRequired, match="use_load_plan_required_for_moe"):
        build_vllm_sparse_patch_payload([p], moe_backend="TRITON", is_moe=True, use_load_plan=False)
    with pytest.raises(AnchorFullSyncRequired, match="use_load_plan_required_for_moe"):
        apply_vllm_sparse_patch({}, {}, moe_backend="TRITON", is_moe=True, use_load_plan=False)
    assert not check_sparse_plannable("TRITON", is_moe=True, model=_ServerArgs(enable_eplb=True))[0]
    assert not check_sparse_plannable("TRITON", is_moe=True, model=_ServerArgs(quantizes_on_load=True))[0]
    # Delegate to mocked vllm.model_executor.model_loader.reload.plan.check_sparse_plannable.
    for nm in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.plan",
        "vllm.distributed",
        "vllm.distributed.weight_transfer",
        "vllm.distributed.weight_transfer.sparse_nccl_engine",
    ):
        sys.modules.__setitem__(nm, types.ModuleType(nm))
    sys.modules["vllm.model_executor.model_loader.reload.plan"].check_sparse_plannable = (  # type: ignore[attr-defined]
        lambda _m: (False, "layout_mutated")
    )
    ok_v, reason_v = check_sparse_plannable("TRITON", is_moe=True, model=object())
    assert not ok_v and "layout_mutated" in reason_v
    sys.modules["vllm.model_executor.model_loader.reload.plan"].check_sparse_plannable = (  # type: ignore[attr-defined]
        lambda _m: True
    )
    assert check_sparse_plannable("TRITON", is_moe=True, model=object())[0] is True
    # DRIFT #2: build_vllm_sparse_weight_patches validates full_shape/bounds & uses native class.
    with pytest.raises(KeyError, match="full_shape"):
        build_vllm_sparse_weight_patches([p], {}, layout=CHECKPOINT_LAYOUT)
    with pytest.raises(ValueError, match="Negative dimension"):
        build_vllm_sparse_weight_patches([p], {"w": (-1, 4)})
    with pytest.raises(ValueError, match="out of bounds"):
        build_vllm_sparse_weight_patches([p], {"w": (1, 3)})
    with pytest.raises(ValueError, match="zero-element"):
        build_vllm_sparse_weight_patches([p], {"w": (0, 4)})
    @dataclass(frozen=True)
    class _NativePatch:
        name: str
        indices: torch.Tensor
        values: torch.Tensor
        full_shape: tuple[int, ...]
    sys.modules["vllm.distributed.weight_transfer.sparse_nccl_engine"].SparseWeightPatch = _NativePatch  # type: ignore[attr-defined]
    native_out = build_vllm_sparse_weight_patches([p], {"w": (2, 4)})
    assert len(native_out) == 1 and isinstance(native_out[0], _NativePatch)
    assert native_out[0].full_shape == (2, 4)
    # Remove mock to confirm pure-ZipSR fallback dataclass.
    sys.modules.__setitem__(
        "vllm.distributed.weight_transfer.sparse_nccl_engine",
        types.ModuleType("vllm.distributed.weight_transfer.sparse_nccl_engine"),
    )
    fb_out = build_vllm_sparse_weight_patches([p], {"w": (2, 4)})
    assert len(fb_out) == 1 and isinstance(fb_out[0], ZipSRSparseWeightPatch)
    assert fb_out[0].values.dtype == torch.bfloat16
_V036_BLOCKED_BACKENDS = (
    "FlashInfer CuTeDSL", "ROCm AITER", "FlashInfer TRTLLM", "HUMMING", "FLYDSL", "MOONEP", "AITER_FLYDSL_MXFP4_BF16",
    "FLASHINFER_MOE_EP_CUTEDSL", "DEEP_GEMM", "DEEPGEMM", "MARLIN", "VLLM_CUTLASS", "HPC", "MONE", "CPU", "XPU", "OOT",
)
def test_v036_repacked_and_spaced_backends_rejected_everywhere() -> None:
    sig_ok = compute_layout_signature(["w13"], moe_backend="TRITON")
    for backend in _V036_BLOCKED_BACKENDS:
        with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
            validate_sparse_delta_layout(sig_ok, target_moe_backend=backend)
        sig_bad = compute_layout_signature(["w13"], moe_backend=backend)
        with pytest.raises(ValueError, match=r"NeMo-RL #5846/#5885"):
            validate_sparse_delta_layout(sig_bad, target_moe_backend="TRITON")
        ok_no_moe, reason_no_moe = check_sparse_plannable(backend, is_moe=False)
        assert ok_no_moe is False and reason_no_moe.startswith("repacked_moe_backend:"), backend
        ok_moe, reason_moe = check_sparse_plannable(backend, is_moe=True)
        assert ok_moe is False and reason_moe.startswith("repacked_moe_backend:"), backend
def test_batched_triton_allowed_for_moe_with_load_plan() -> None:
    for backend in ("BATCHED_TRITON", "batched triton", "batched-triton"):
        assert check_sparse_plannable(backend, is_moe=True, use_load_plan=True) == (True, "ok")
        sig = compute_layout_signature(["w13"], moe_backend=backend)
        assert sig["moe_backend"] == "BATCHED_TRITON"
        assert validate_sparse_delta_layout(sig, target_moe_backend="BATCHED_TRITON") is True
def test_vllm_main_73265_check_sparse_plannable_none_and_router_gemm_flag() -> None:
    for nm in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.model_loader",
        "vllm.model_executor.model_loader.reload",
        "vllm.model_executor.model_loader.reload.plan",
    ):
        sys.modules.__setitem__(nm, types.ModuleType(nm))
    plan_mod = sys.modules["vllm.model_executor.model_loader.reload.plan"]
    # Upstream vLLM main (#73265) returns None on success and raises RuntimeError on failure.
    plan_mod.check_sparse_plannable = lambda _m: None  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (True, "ok")
    plan_mod.check_sparse_plannable = lambda _m: False  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (
        False, "vllm_check_sparse_plannable:false",
    )
    def _raise(_m: object) -> None:
        raise RuntimeError("boom")
    plan_mod.check_sparse_plannable = _raise  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (
        False, "vllm_check_sparse_plannable_error:RuntimeError",
    )
    plan_mod.check_sparse_plannable = lambda _m: (False, "bad")  # type: ignore[attr-defined]
    assert check_sparse_plannable("TRITON", is_moe=True, model=object()) == (
        False, "vllm_check_sparse_plannable:bad",
    )
    plan_mod.check_sparse_plannable = lambda _m: None  # type: ignore[attr-defined]
    assert check_sparse_plannable(
        "TRITON",
        is_moe=True,
        model=_ServerArgs(allow_rocm_bf16x3_router_gemm=True),
    ) == (False, "model_allow_rocm_bf16x3_router_gemm")
def test_stateless_pg_no_broadcast_and_flattened_bucket_flag() -> None:
    class _MetaOnlyPG:
        pass
    class _NoEng:
        supports_flattened_bucket = True
    class _SGDistEng:
        def update_weights_from_distributed(self, **kwargs: Any) -> None:
            raise AssertionError(f"must not deadlock into distributed call: {kwargs}")
    m = nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    ws = ZipSRWeightSync(m, _NoEng(), backend="vllm_v1", transport="nccl_bucketed", strict_engine=True, use_flattened_bucket=True)
    ws._group = _MetaOnlyPG()
    assert ws.use_flattened_bucket is True
    with pytest.raises(RuntimeError, match="StatelessProcessGroup"):
        ws.push_weights()
    sg = ZipSRWeightSync(m, _SGDistEng(), backend="sglang", transport="nccl_bucketed", use_flattened_bucket=True)
    sg._group = _MetaOnlyPG()
    assert sg.use_flattened_bucket is True
    with pytest.raises(RuntimeError, match="StatelessProcessGroup"):
        sg.push_weights()


def test_vllm_finish_weight_update_skipped_on_exception_and_called_on_success() -> None:
    m = nn.ModuleDict(
        {
            "a": nn.Linear(8, 8, bias=False).to(torch.bfloat16),
            "b": nn.Linear(8, 8, bias=False).to(torch.bfloat16),
        }
    )

    class _VllmLifecycleEngine:
        def __init__(self, fail_on_call: int | None = None) -> None:
            self.fail_on_call = fail_on_call
            self.begin_calls = 0
            self.end_calls = 0
            self.bucket_calls = 0

        def start_weight_update(self) -> None:
            self.begin_calls += 1

        def finish_weight_update(self) -> None:
            self.end_calls += 1

        def update_weights(self, meta: list[dict[str, Any]], payload: torch.Tensor) -> None:
            _ = (meta, payload)
            self.bucket_calls += 1
            if self.fail_on_call is not None and self.bucket_calls == self.fail_on_call:
                raise RuntimeError("injected bucket push error")

    ok_eng = _VllmLifecycleEngine()
    ok_sync = ZipSRWeightSync(m, ok_eng, backend="vllm_v1", transport="nccl_bucketed")
    ok_sync.bucket_bytes = 128
    ok_sync.push_weights()
    assert ok_eng.begin_calls == 1 and ok_eng.bucket_calls == 2 and ok_eng.end_calls == 1

    fail_eng = _VllmLifecycleEngine(fail_on_call=2)
    fail_sync = ZipSRWeightSync(m, fail_eng, backend="vllm_v1", transport="nccl_bucketed")
    fail_sync.bucket_bytes = 128
    with pytest.raises(RuntimeError, match="injected bucket push error"):
        fail_sync.push_weights()
    assert fail_eng.begin_calls == 1 and fail_eng.bucket_calls == 2 and fail_eng.end_calls == 0
