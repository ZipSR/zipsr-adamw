# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Paired positive/negative integration tests for ZeroDiff-RL v2 moats, checksums, data_ptr sync hooks, and SGLang sessions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.integrations.miles.rdma_delta_bridge import (
    MilesDeltaBridge,
    apply_bf16_sparse_delta_inplace,
    pack_bf16_delta_from_buffers,
)
from zipsr_adamw.integrations.rlvr import open_sglang_rollout_version_session
from zipsr_adamw.integrations.split_mxfp8 import quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_bridge import (
    SGLangSplitMXFP8Guard,
    VLLMSplitMXFP8DeltaAdapter,
    emit_split_mxfp8_delta_from_masks,
)
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16, DeltaBuffers
from zipsr_adamw.sync.branch_table import WeightBranchTable, format_vllm_cache_salt
from zipsr_adamw.sync.bridges import (
    DerivedPackedWeightCache,
    DeviceBlake3ChecksumProvider,
    FullTensorSHA256ChecksumProvider,
    SGLangImmutableVersionSession,
    apply_vllm_sparse_patch,
    build_vllm_sparse_patch_payload,
    is_removed_vllm_quant_kernel,
    resolve_weight_checksum_provider,
    sglang_zipsr_sparse_weight_loader,
    verify_weights_checksum,
)
from zipsr_adamw.sync.delta_math import (
    AnchorFullSyncRequired,
    SparseTensorDelta,
    compute_signed_ulp_delta,
    validate_stacked_shard_completeness,
)
from zipsr_adamw.sync.ring import SliceGuardTable, VersionedDeltaRing
from zipsr_adamw.sync.split_mxfp8_delta import (
    SplitMXFP8CarryDelta,
    SplitMXFP8CarryDeltaExtractor,
    apply_split_mxfp8_carry_delta,
)
from zipsr_adamw.sync.zdr_guards import check_zdr_v3_header_versions

SEED_BASE = 4201


@dataclass
class _MockMilesTransport:
    sent: list[tuple[int, str, Any]] = field(default_factory=list)
    commits: list[tuple[int, str]] = field(default_factory=list)

    def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None:
        self.sent.append((epoch, name, packet))

    def commit_epoch(self, epoch: int, manifest_sha256: str) -> None:
        self.commits.append((epoch, manifest_sha256))


@dataclass
class _MockScatterTransport:
    scatters: list[tuple[str, int, bool]] = field(default_factory=list)

    def scatter_bytes(self, name: str, indices: torch.Tensor, values: torch.Tensor, *, is_scale: bool) -> None:
        self.scatters.append((name, int(indices.numel()), bool(is_scale)))


class _MockVLLMEngine:
    def __init__(self, *, quant_kernel: str = "unified_mxfp8", with_blake3: bool = False) -> None:
        self.quant_kernel = quant_kernel
        self.finished_versions: list[int | None] = []
        if with_blake3:
            self.compute_weights_blake3_256 = self._mock_blake3

    def finish_weight_update(self, weight_version: int | None = None) -> None:
        self.finished_versions.append(weight_version)

    @staticmethod
    def _mock_blake3(weights: dict[str, torch.Tensor]) -> bytes:
        import hashlib

        h = hashlib.blake2b(digest_size=32)
        for k in sorted(weights):
            t = weights[k].detach().contiguous().cpu().view(torch.uint8)
            h.update(k.encode())
            h.update(bytes(t.tolist()))
        return h.digest()


class _Sampled64KBHashProvider:
    algorithm = "sampled_64kb_u64"
    digest_bits = 64
    is_sampled = True

    def compute_digest(self, weights: Any) -> str:
        return "0" * 16


def test_moat1_req01_req02_req03_fault_injection_guards() -> None:
    """Moat 1: torn stacked shards, version skips, wrong slot/EPLB epoch, and replay/out-of-order all fail closed."""
    torch.manual_seed(SEED_BASE)
    w0 = torch.randn((32, 32), dtype=torch.bfloat16)
    w1 = w0.clone()
    w1[0, 0] = w1[0, 0] + torch.tensor(0.25, dtype=torch.bfloat16)
    delta = compute_signed_ulp_delta("layers.0.mlp.gate_proj.weight", w0, w1)

    # 1. Torn stacked shard (missing up_proj sibling in gate_up group).
    with pytest.raises(AnchorFullSyncRequired, match="partial_stacked_shard"):
        validate_stacked_shard_completeness(
            ["layers.0.mlp.gate_proj.weight"],
            stacked_shard_groups={"layers.0.mlp.gate_up_proj": ("layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight")},
        )

    # 2. Version skip / non-contiguous push and ring overflow -> anchor_full_sync.
    ring = VersionedDeltaRing(capacity=2)
    ring.push([delta])
    with pytest.raises(ValueError, match="Non-contiguous"):
        ring.push([delta], from_ver=5, to_ver=6)
    ring.push([delta], overflow=True)
    action, _recs = ring.plan_sync(0)
    assert action == "anchor_full_sync"

    # 3. Wrong physical slot & stale EPLB epoch rejected by SliceGuardTable / zdr_v3 header guard.
    tbl = SliceGuardTable()
    tbl.set_guard(
        "layers.0.experts.e0",
        layer_name="layers.0.experts",
        logical_expert_id=0,
        physical_slot_id=3,
        slice_offset=0,
        slice_numel=1024,
        epoch_token=2,
        data_ptr=int(w0.data_ptr()),
    )
    with pytest.raises(AnchorFullSyncRequired):
        with tbl.locked_slice_apply(
            "layers.0.experts.e0",
            epoch_token=2,
            physical_slot_id=99,  # wrong slot!
            data_ptr=int(w0.data_ptr()),
            from_ver=0,
            to_ver=1,
        ):
            pass
    with pytest.raises(AnchorFullSyncRequired, match="eplb_stale_phys2log"):
        check_zdr_v3_header_versions(
            {"eplb_epoch": 1},
            expected_eplb_epoch=2,
            target_tp_topology_hash=None,
            error_cls=AnchorFullSyncRequired,
        )

    # 4. Replay and out-of-order epochs rejected by MilesDeltaBridge.
    transport = _MockMilesTransport()
    bridge = MilesDeltaBridge(transport, verify_weights_sha256=True)
    bridge.begin_weight_update(1)
    bridge.end_weight_update({"w": w1}, {"w": w1}, weight_version=1)
    # Replay same epoch fails closed.
    with pytest.raises(ValueError):
        bridge.begin_weight_update(1)
    # Out-of-order older weight_version on end_weight_update is ignored safely without corrupting state.
    assert bridge.end_weight_update({"w": w0}, {"w": w0}, weight_version=0) == 1
    assert bridge.ignored_stale_versions == 1


def test_moat2_zero_host_snapshot_emission_bf16_and_split_mxfp8() -> None:
    """Moat 2: EPILOGUE=4 carry-flip and Split-MXFP8 emit_from_masks report host_snapshot_bytes == 0."""
    torch.manual_seed(SEED_BASE + 1)
    # EPILOGUE=4 DeltaBuffers -> MilesBF16SparseDelta reports 0 host snapshot bytes.
    dbuf = DeltaBuffers(
        idx_i32=torch.zeros((16,), dtype=torch.int32),
        val_u16=torch.zeros((16,), dtype=torch.uint16),
        cursor_i32=torch.tensor([1], dtype=torch.int32),
        overflow_i32=torch.zeros((1,), dtype=torch.int32),
        max_entries=16,
    )
    dbuf.idx_i32[0] = 3
    dbuf.val_u16[0] = 0x3F80
    pkt = pack_bf16_delta_from_buffers("layers.0.q.weight", (8, 8), dbuf, delta_mode=DELTA_MODE_OVERWRITE_U16)
    assert pkt is not None and pkt.host_snapshot_bytes == 0

    # Split-MXFP8 emit_from_masks -> 0 host snapshot bytes across extractor, delta, adapter, and bridge.
    w_f32 = torch.randn((64, 64), dtype=torch.float32)
    q = quantize_split_mxfp8(w_f32, base_seed=SEED_BASE + 1, step_counter=1)
    d_mask = torch.zeros((64, 64), dtype=torch.bool)
    d_mask[0, :4] = True
    s_mask = torch.zeros((64, 2), dtype=torch.bool)
    s_mask[0, 0] = True
    extractor = SplitMXFP8CarryDeltaExtractor()
    assert extractor.host_snapshot_bytes == 0
    mxfp8_delta = emit_split_mxfp8_delta_from_masks("layers.0.fc.weight", q, d_mask, s_mask)
    assert mxfp8_delta.host_snapshot_bytes == 0
    assert mxfp8_delta.telemetry_summary()["host_snapshot_bytes"] == 0

    eng = _MockVLLMEngine()
    adapter = VLLMSplitMXFP8DeltaAdapter(eng, _MockScatterTransport(), branch_tag="exp_a", layout_sig_u64=0xBEEF)
    adapter.sync_deltas([mxfp8_delta], weight_version=1)
    snap = adapter.telemetry_snapshot()
    assert snap["host_snapshot_bytes"] == 0 and snap["cache_salt"] == format_vllm_cache_salt("exp_a", 1, 0xBEEF)

    bridge = MilesDeltaBridge(_MockMilesTransport())
    assert bridge.telemetry_snapshot()["host_snapshot_bytes"] == 0

    # Negative: attempting to construct SplitMXFP8CarryDelta with non-zero host_snapshot_bytes fails closed.
    with pytest.raises(ValueError, match="host_snapshot_bytes == 0"):
        SplitMXFP8CarryDelta(
            name="bad",
            shape=(64, 64),
            data_indices=mxfp8_delta.data_indices,
            data_values=mxfp8_delta.data_values,
            scale_indices=mxfp8_delta.scale_indices,
            scale_values=mxfp8_delta.scale_values,
            total_data_numel=4096,
            total_scale_numel=128,
            host_snapshot_bytes=1024,
        )


def test_moat3_vllm_v036_removed_kernels_cache_salt_and_full_tensor_tail_tamper() -> None:
    """Moat 3a: removed gptq_gemm/ExllamaLinearKernel blocked, cache_salt unique, and tail 1-byte tamper >64KB caught."""
    torch.manual_seed(SEED_BASE + 2)
    # 1. Removed vLLM v0.36.0+ kernels fail closed.
    class _ExllamaLinearKernel(nn.Module):
        pass

    assert is_removed_vllm_quant_kernel("gptq_gemm") is True
    assert is_removed_vllm_quant_kernel(_ExllamaLinearKernel()) is True
    assert is_removed_vllm_quant_kernel("unified_mxfp8") is False

    w_t = torch.ones((16, 16), dtype=torch.bfloat16)
    p = SparseTensorDelta("w", torch.tensor([0], dtype=torch.int32), torch.tensor([0x3F80], dtype=torch.uint16), DELTA_MODE_OVERWRITE_U16)
    with pytest.raises(AnchorFullSyncRequired, match="removed_vllm_v036_quant_kernel"):
        build_vllm_sparse_patch_payload([p], engine=_MockVLLMEngine(quant_kernel="gptq_gemm"))
    with pytest.raises(AnchorFullSyncRequired, match="removed_vllm_v036_quant_kernel"):
        apply_vllm_sparse_patch({"w": w_t}, {"w": (p.indices_i32, p.values_u16.view(torch.bfloat16))}, model=_ExllamaLinearKernel())
    with pytest.raises(ValueError, match="gptq_gemm"):
        VLLMSplitMXFP8DeltaAdapter(_MockVLLMEngine(quant_kernel="ExllamaLinearKernel"), _MockScatterTransport())

    # 2. format_vllm_cache_salt uniqueness and fail-closed validation.
    ring = VersionedDeltaRing(capacity=4)
    bt = WeightBranchTable(ring)
    bt.branch("rollout_a", version=0)
    s_main_0 = format_vllm_cache_salt("main", 0, 0x1234)
    s_main_1 = format_vllm_cache_salt("main", 1, 0x1234)
    s_branch_0 = bt.cache_salt_for("rollout_a", layout_sig_u64=0x1234)
    s_layout = format_vllm_cache_salt("main", 0, 0x5678)
    assert len({s_main_0, s_main_1, s_branch_0, s_layout}) == 4
    with pytest.raises(ValueError, match="branch_tag"):
        format_vllm_cache_salt("bad:tag", 1, 0)
    with pytest.raises(ValueError, match="head_ver"):
        format_vllm_cache_salt("main", -1, 0)
    with pytest.raises(ValueError, match="layout_sig_u64"):
        format_vllm_cache_salt("main", 1, 1 << 64)

    # 3. Full-tensor WeightChecksumProvider catches 1-byte tail tamper strictly beyond 64KB!
    # 65,536 BF16 elements == 131,072 bytes (2x 64KB).
    big_train = torch.ones((65536,), dtype=torch.bfloat16)
    big_rollout = big_train.clone()
    raw_u8 = big_rollout.view(torch.uint8)
    raw_u8[-1] = raw_u8[-1] ^ 0x01  # flip 1 single bit in the very last byte (offset 131,071 > 65,536)!

    prov = resolve_weight_checksum_provider()
    assert isinstance(prov, FullTensorSHA256ChecksumProvider)
    with pytest.raises(AnchorFullSyncRequired, match="weight_checksum_mismatch"):
        verify_weights_checksum({"w": big_train}, {"w": big_rollout}, provider=prov)

    bridge = MilesDeltaBridge(_MockMilesTransport())
    with pytest.raises(RuntimeError, match="quarantined"):
        bridge.audit_rollout_weights_sha256(1, {"w": big_train}, {"w": big_rollout}, force=True)
    assert bridge.quarantined is True

    # Negative: 64KB sampled 64-bit provider is explicitly rejected.
    with pytest.raises(ValueError, match="sampled or <256-bit"):
        resolve_weight_checksum_provider(provider=_Sampled64KBHashProvider())  # type: ignore[arg-type]

    # Positive: native device BLAKE3-256 engine auto-selects DeviceBlake3ChecksumProvider (32-byte digest).
    b3_eng = _MockVLLMEngine(with_blake3=True)
    b3_prov = resolve_weight_checksum_provider(b3_eng)
    assert isinstance(b3_prov, DeviceBlake3ChecksumProvider)
    d1, d2 = verify_weights_checksum({"w": big_train[:64]}, {"w": big_train[:64].clone()}, engine=b3_eng)
    assert d1 == d2 and len(d1) == 64


def test_inplace_sync_data_ptr_invariance_triggers_derived_cache_repack() -> None:
    """LastKV data_ptr() lesson: in-place copy_()/scatter keeps data_ptr() constant; post_inplace_sync_hooks force repack."""
    torch.manual_seed(SEED_BASE + 3)
    w_infer = torch.ones((32, 32), dtype=torch.bfloat16)
    ptr_0 = int(w_infer.data_ptr())

    # Naive data_ptr()-only cache (anti-pattern reproduced as negative baseline).
    naive_ptr_cache: dict[int, float] = {ptr_0: float(w_infer.float().sum().item())}

    # Safe DerivedPackedWeightCache keyed by (weight_version, data_ptr) + post_inplace_sync_hooks.
    safe_cache = DerivedPackedWeightCache(lambda t: float(t.detach().float().sum().item()))
    val_v0 = safe_cache.get_packed("w", w_infer, weight_version=0)
    assert val_v0 == pytest.approx(1024.0) and safe_cache.repack_count == 1

    # In-place sparse patch updates weight values while preserving data_ptr() identically!
    idx = torch.arange(16, dtype=torch.int32)
    vals = torch.full((16,), 3.0, dtype=torch.bfloat16)
    apply_vllm_sparse_patch(
        {"w": w_infer},
        {"w": (idx, vals)},
        weight_version=1,
        post_inplace_sync_hooks=[safe_cache.on_inplace_sync],
    )
    assert int(w_infer.data_ptr()) == ptr_0  # data_ptr() did NOT change!
    # Negative control: naive data_ptr()-only cache still serves stale Step-0 sum (1024.0 != 1056.0)!
    assert naive_ptr_cache[int(w_infer.data_ptr())] == pytest.approx(1024.0)
    assert float(w_infer.float().sum().item()) == pytest.approx(1056.0)
    # Positive: safe_cache repacked automatically via post_inplace_sync_hooks and serves fresh 1056.0!
    assert safe_cache.repack_count == 2
    assert safe_cache.get_packed("w", w_infer, weight_version=1) == pytest.approx(1056.0)

    # Also verify Miles BF16 in-place scatter, SGLang dense copy_(), and Split-MXFP8 in-place delta fire hooks.
    hook_calls: list[int] = []
    dbuf = DeltaBuffers(
        idx_i32=torch.zeros((8,), dtype=torch.int32),
        val_u16=torch.zeros((8,), dtype=torch.uint16),
        cursor_i32=torch.tensor([1], dtype=torch.int32),
        overflow_i32=torch.zeros((1,), dtype=torch.int32),
        max_entries=8,
    )
    dbuf.idx_i32[0] = 0
    dbuf.val_u16[0] = torch.tensor(5.0, dtype=torch.bfloat16).view(torch.uint16).item()
    pkt = pack_bf16_delta_from_buffers("w", (32, 32), dbuf)
    assert pkt is not None
    apply_bf16_sparse_delta_inplace(
        w_infer, pkt, weight_version=2, post_inplace_sync_hooks=[lambda v, _m: hook_calls.append(v)]
    )
    assert int(w_infer.data_ptr()) == ptr_0 and hook_calls == [2]

    m = nn.Linear(32, 32, bias=False).to(dtype=torch.bfloat16)
    sglang_zipsr_sparse_weight_loader(
        m,
        [("weight", torch.full((32, 32), 2.0, dtype=torch.bfloat16))],
        weight_version=3,
        post_inplace_sync_hooks=[lambda v, _m: hook_calls.append(v)],
    )
    assert hook_calls == [2, 3]

    d_u8 = torch.zeros((32, 32), dtype=torch.uint8)
    s_u8 = torch.full((32, 1), 127, dtype=torch.uint8)
    d_mask = torch.zeros((32, 32), dtype=torch.bool)
    d_mask[0, 0] = True
    ext = SplitMXFP8CarryDeltaExtractor()
    d_mx = ext.emit_from_masks("fc", torch.full((32, 32), 7, dtype=torch.uint8), s_u8, d_mask, torch.zeros((32, 1), dtype=torch.bool))
    apply_split_mxfp8_carry_delta(
        d_u8, s_u8, d_mx, weight_version=4, post_inplace_sync_hooks=[lambda v, _m: hook_calls.append(v)]
    )
    assert hook_calls == [2, 3, 4]


def test_moat3_sglang_immutable_version_session_and_flexkv_fail_closed() -> None:
    """Moat 3b: SGLangImmutableVersionSession freezes (branch_tag, head_ver) and fails closed on unisolated FlexKV."""
    sess = open_sglang_rollout_version_session(
        "main", 7, layout_sig_u64=0xCAFE, flexkv_enabled=True, flexkv_namespace_isolated=True
    )
    assert sess.branch_tag == "main" and sess.head_ver == 7
    assert sess.cache_salt == format_vllm_cache_salt("main", 7, 0xCAFE)
    sess.assert_version("main", 7)

    # Negative 1: mutating attributes or asserting a different version mid-request MUST raise RuntimeError.
    with pytest.raises(RuntimeError, match="immutable"):
        sess.head_ver = 8  # type: ignore[misc]
    with pytest.raises(RuntimeError, match="immutable"):
        sess.branch_tag = "branch_b"  # type: ignore[misc]
    with pytest.raises(RuntimeError, match="mid-session"):
        sess.assert_version("main", 8)
    with pytest.raises(RuntimeError, match="mid-session"):
        sess.assert_version("other", 7)

    # Negative 2: unisolated FlexKV cross-namespace mode fails closed requiring RadixCache flush.
    with pytest.raises(AnchorFullSyncRequired, match="flexkv_cross_namespace_flush_radix_required"):
        open_sglang_rollout_version_session("main", 7, flexkv_enabled=True, flexkv_namespace_isolated=False)
    with pytest.raises(AnchorFullSyncRequired, match="flexkv_cross_namespace_flush_radix_required"):
        SGLangImmutableVersionSession.require_flexkv_safe(flexkv_enabled=True, namespace_isolated=False)

    guard_fb = SGLangSplitMXFP8Guard(allow_fallback=True)
    assert guard_fb.check_sync_route(flexkv_enabled=True, flexkv_namespace_isolated=False) == (
        "full_reload",
        "flexkv_cross_namespace_flush_radix_required",
    )
    assert guard_fb.check_sync_route(flexkv_enabled=True, flexkv_namespace_isolated=True) == ("sparse_delta", "ok")
    guard_strict = SGLangSplitMXFP8Guard(allow_fallback=False)
    with pytest.raises(ValueError, match="flexkv_cross_namespace_flush_radix_required"):
        guard_strict.check_sync_route(flexkv_enabled=True, flexkv_namespace_isolated=False)
