# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU contract and negative-control tests (`NC-1..NC-5`) for RL ecosystem adapters."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.core.primitives import DELTA_MODE_SIGNED_ULP_MOD16
from zipsr_adamw.integrations.ecosystem import (
    SKYRL_TRAIN_OPTIMIZER_MODULE,
    PrimeRLModelExpressDeltaAdapter,
    VimeSplitMXFP8DeltaBridge,
    build_areal_fsdp_zipsr_optimizer,
    build_nemo_automodel_optimizer_factory,
    build_prime_rl_broadcast_config,
    build_prime_rl_zipsr_optimizer,
    build_sglang_generate_request_fields,
    build_skyrl_train_zipsr_optimizer,
    dispatch_areal_weight_update,
    estimate_colocated_kv_cache_headroom,
    open_immutable_sglang_request_guard,
    resolve_vllm_checksum_provider,
    should_flush_slime_cache,
    step_prime_rl_delta_epilogue,
    sync_nemo_rl_via_ipc_zmq,
    sync_slime_weights_from_tensor,
    validate_nemo_automodel_guards,
    validate_vime_topology_constraints,
)
from zipsr_adamw.integrations.miles import (
    AnchorFullSyncRequired as MilesAnchorFullSyncRequired,
    apply_bf16_sparse_delta_inplace,
)
from zipsr_adamw.integrations.split_mxfp8 import quantize_split_mxfp8
from zipsr_adamw.integrations.split_mxfp8_bridge import split_mxfp8_to_linear_vec32
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16, allocate_delta_buffers
from zipsr_adamw.quant import ADAMW4BIT_BLOCK_SIZE
from zipsr_adamw.sync.branch_table import WeightBranchTable, format_vllm_cache_salt
from zipsr_adamw.sync.bridges import (
    DerivedPackedWeightCache,
    DeviceBlake3ChecksumProvider,
    FullTensorSHA256ChecksumProvider,
    verify_weights_checksum,
)
from zipsr_adamw.sync.delta_math import AnchorFullSyncRequired, compute_signed_ulp_delta
from zipsr_adamw.sync.ring import VersionedDeltaRing


@dataclass
class _LoopbackModelExpressTransport:
    dst_weights: dict[str, torch.Tensor]
    page_events: list[dict[str, Any]] = field(default_factory=list)

    def send_page_changes(self, epoch: int, name: str, payload: dict[str, Any]) -> None:
        self.page_events.append({"epoch": epoch, "name": name, "payload": payload})
        if name in self.dst_weights and hasattr(payload["packet"], "indices_i64"):
            apply_bf16_sparse_delta_inplace(self.dst_weights[name], payload["packet"])


@dataclass
class _PacketOnlyTransport:
    packets: list[tuple[int, str, Any]] = field(default_factory=list)

    def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None:
        self.packets.append((epoch, name, packet))


@dataclass
class _RecordingSGLangEngine:
    flushes: int = 0
    received: list[tuple[list[tuple[str, torch.Tensor]], str | None]] = field(default_factory=list)

    def flush_cache(self) -> None:
        self.flushes += 1

    def update_weights_from_tensor(
        self, named_tensors: list[tuple[str, torch.Tensor]], load_format: str | None = None
    ) -> None:
        self.received.append((named_tensors, load_format))


@dataclass
class _HarnessAReaLEngine:
    distributed_metas: list[Any] = field(default_factory=list)
    disk_metas: list[Any] = field(default_factory=list)

    def update_weights_from_distributed(self, meta: Any) -> None:
        self.distributed_metas.append(meta)

    def _update_weights_from_disk(self, meta: Any) -> None:
        self.disk_metas.append(meta)


@dataclass
class _ArealFinetuneSpecBox:
    lr: float = 3e-5
    weight_decay: float = 0.02


class _RecordingVLLMEngine:
    def __init__(self, *, with_blake3: bool = False) -> None:
        self.finished_versions: list[int | None] = []
        self.prefix_resets: list[bool] = []
        if with_blake3:
            self.compute_weights_blake3_256 = self._blake2_32b

    def finish_weight_update(self, weight_version: int | None = None) -> None:
        self.finished_versions.append(weight_version)

    def reset_prefix_cache(self, reset_running_requests: bool = False) -> None:
        self.prefix_resets.append(bool(reset_running_requests))

    @staticmethod
    def _blake2_32b(weights: dict[str, torch.Tensor]) -> bytes:
        h = hashlib.blake2b(digest_size=32)
        for key in sorted(weights):
            buf = weights[key].detach().contiguous().cpu().view(torch.uint8)
            h.update(key.encode("utf-8"))
            h.update(bytes(buf.tolist()))
        return h.digest()


@dataclass
class _LoopbackScatterTransport:
    dst_data: torch.Tensor
    dst_scale: torch.Tensor
    scatter_events: list[tuple[str, int, bool]] = field(default_factory=list)

    def scatter_bytes(
        self, name: str, indices: torch.Tensor, values: torch.Tensor, *, is_scale: bool
    ) -> None:
        self.scatter_events.append((name, int(indices.numel()), bool(is_scale)))
        target = self.dst_scale if is_scale else self.dst_data
        target.reshape(-1).index_copy_(0, indices.to(dtype=torch.int64), values)


class _SampledChecksumGuard:
    algorithm = "sampled_64kb_u64"
    digest_bits = 64
    is_sampled = True

    def compute_digest(self, weights: Any) -> str:
        del weights
        return "0" * 16


class RefitAborted(RuntimeError):
    """Duck-typed NeMo-RL refit watchdog abort exception."""


@dataclass
class _InMemoryNeMoWorker:
    result: bool = True
    abort: bool = False
    raise_other: bool = False
    invocations: int = 0

    def update_weights_via_ipc_zmq(self) -> bool:
        self.invocations += 1
        if self.abort:
            raise RefitAborted("watchdog_timeout")
        if self.raise_other:
            raise OSError("zmq_broken_pipe")
        return self.result


def _alloc_packed_state(param: torch.Tensor) -> dict[str, Any]:
    n_el = int(param.numel())
    return {
        "step": 0,
        "kahan_i8": None,
        "m_q": torch.zeros((n_el // 2,), dtype=torch.uint8),
        "m_scale": torch.zeros((n_el // ADAMW4BIT_BLOCK_SIZE,), dtype=torch.float32),
        "v_q": torch.zeros((n_el // 2,), dtype=torch.uint8),
        "v_scale": torch.zeros((n_el // ADAMW4BIT_BLOCK_SIZE,), dtype=torch.float32),
    }


def test_prime_rl_epilogue4_zero_snapshot_mxfp8_and_branch_delta() -> None:
    torch.manual_seed(101)
    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    opt_adamw = build_prime_rl_zipsr_optimizer(model, optimizer_kind="adamw", lr=1e-3, use_triton=False)
    opt_muon = build_prime_rl_zipsr_optimizer(model, optimizer_kind="muon", lr=1e-3, use_triton=False)
    assert hasattr(opt_adamw, "prime_rl_delta_buffers") and hasattr(opt_muon, "prime_rl_delta_buffers")

    bcfg = build_prime_rl_broadcast_config(staging_mode="IN_PLACE")
    assert bcfg["host_snapshot_bytes"] == 0 and bcfg["zero_host_snapshot"] is True
    dev_cfg = build_prime_rl_broadcast_config(staging_mode="COPY_TO_DEVICE")
    assert dev_cfg["host_snapshot_bytes"] == 0

    w_param = model[0].weight
    dst_w = w_param.detach().clone()
    ptr_before = int(dst_w.data_ptr())
    buf = opt_adamw.prime_rl_delta_buffers["0.weight"]  # type: ignore[attr-defined]
    step_prime_rl_delta_epilogue(
        w_param, torch.randn_like(w_param) * 0.05, _alloc_packed_state(w_param), buf, lr=1e-3, use_triton=False
    )

    transport = _LoopbackModelExpressTransport({"0.weight": dst_w})
    adapter = PrimeRLModelExpressDeltaAdapter(transport, staging_mode="IN_PLACE")
    pages = adapter.emit_page_changes(1, "0.weight", tuple(w_param.shape), buf, page_size_bytes=512)
    assert pages is not None and pages["host_snapshot_bytes"] == 0
    assert pages["page_indices"] == sorted(set(pages["page_indices"]))
    assert int(dst_w.data_ptr()) == ptr_before
    exp_sha, act_sha = verify_weights_checksum({"0.weight": w_param.detach()}, {"0.weight": dst_w})
    assert exp_sha == act_sha and torch.equal(w_param.detach(), dst_w)

    # Empty buffer short-circuits to None; overflow propagates AnchorFullSyncRequired.
    empty_buf = allocate_delta_buffers(16, torch.device("cpu"), delta_mode=DELTA_MODE_OVERWRITE_U16)
    assert adapter.emit_page_changes(2, "0.weight", tuple(w_param.shape), empty_buf) is None
    empty_buf.overflow_i32.fill_(1)
    with pytest.raises(MilesAnchorFullSyncRequired):
        adapter.emit_page_changes(2, "0.weight", tuple(w_param.shape), empty_buf)

    # Split-MXFP8 page emission + packet-only fallback transport.
    q = quantize_split_mxfp8(torch.randn((64, 64), dtype=torch.float32), base_seed=101, step_counter=1)
    d_mask = torch.zeros((64, 64), dtype=torch.bool)
    s_mask = torch.zeros((64, 2), dtype=torch.bool)
    pkt_transport = _PacketOnlyTransport()
    mxfp8_adapter = PrimeRLModelExpressDeltaAdapter(pkt_transport, precision="split_mxfp8")
    assert mxfp8_adapter.emit_mxfp8_page_changes(1, "fc.weight", q, d_mask, s_mask) is None
    d_mask[0, :8] = True
    s_mask[0, 0] = True
    mxfp8_pages = mxfp8_adapter.emit_mxfp8_page_changes(2, "fc.weight", q, d_mask, s_mask, page_size_bytes=256)
    assert mxfp8_pages is not None and mxfp8_pages["host_snapshot_bytes"] == 0 and len(pkt_transport.packets) == 1

    # DELTA_MODE=3 reversible branch delta via WeightBranchTable.
    w0 = torch.randn((16, 16), dtype=torch.bfloat16)
    w1 = w0.clone()
    w1[0, 0] = w1[0, 0] + torch.tensor(0.5, dtype=torch.bfloat16)
    ring = VersionedDeltaRing(capacity=4)
    ring.push([compute_signed_ulp_delta("w", w0, w1)])
    bt = WeightBranchTable(ring)
    bt.branch("exp", version=1)
    branch_adapter = PrimeRLModelExpressDeltaAdapter(None, branch_table=bt)
    target = {"w": w1.clone()}
    patches = branch_adapter.emit_reversible_branch_delta("exp", ("exp", 1), 0, target_params=target)
    assert len(patches) == 1 and torch.equal(target["w"], w0)


def test_nc2_prime_rl_negative_controls() -> None:
    """NC-2: COPY_TO_HOST violates zero snapshot; EPILOGUE=4 rejects DELTA_MODE=3."""
    with pytest.raises(ValueError, match="COPY_TO_HOST_VIOLATES_ZERO_SNAPSHOT"):
        build_prime_rl_broadcast_config(staging_mode="COPY_TO_HOST")
    with pytest.raises(ValueError, match="COPY_TO_HOST_VIOLATES_ZERO_SNAPSHOT"):
        PrimeRLModelExpressDeltaAdapter(None, staging_mode="COPY_TO_HOST")

    buf = allocate_delta_buffers(16, torch.device("cpu"), delta_mode=DELTA_MODE_OVERWRITE_U16)
    adapter = PrimeRLModelExpressDeltaAdapter(None, delta_mode=DELTA_MODE_SIGNED_ULP_MOD16)
    with pytest.raises(ValueError, match="DELTA_MODE_SIGNED_ULP_MOD16"):
        adapter.emit_page_changes(1, "w", (4, 4), buf)
    with pytest.raises(ValueError, match="DELTA_MODE_SIGNED_ULP_MOD16"):
        step_prime_rl_delta_epilogue(
            torch.zeros((16, 16), dtype=torch.bfloat16),
            torch.zeros((16, 16), dtype=torch.bfloat16),
            {},
            buf,
            lr=1e-4,
            delta_mode=DELTA_MODE_SIGNED_ULP_MOD16,
            use_triton=False,
        )
    with pytest.raises(ValueError, match="branch_table is required"):
        adapter.emit_reversible_branch_delta("main", 0, 1)
    with pytest.raises(ValueError, match="optimizer_kind"):
        build_prime_rl_zipsr_optimizer(nn.Linear(16, 16), optimizer_kind="sgd")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="port"):
        build_prime_rl_broadcast_config(port=0)


def test_slime_areal_sglang_positive_and_nc1_guards() -> None:
    """Positive slime/AReaL x SGLang sync + NC-1 immutable session UAF guard (`sglang#49361`)."""
    torch.manual_seed(102)
    session = open_immutable_sglang_request_guard("main", head_ver=2, layout_sig_u64=0x55)
    fields = build_sglang_generate_request_fields(session, branch_tag="main", head_ver=2, extra_fields={"temp": 0.7})
    assert fields["cache_salt"] == session.cache_salt and fields["extra_key"] == session.cache_salt
    assert fields["temp"] == 0.7

    # NC-1: Mutating session attributes, crossing version/branch, or overriding extra_key fails closed.
    with pytest.raises(RuntimeError):
        session.head_ver = 3  # type: ignore[misc]
    with pytest.raises(RuntimeError):
        session.branch_tag = "other"  # type: ignore[misc]
    with pytest.raises(RuntimeError):
        session.cache_salt = "tampered"  # type: ignore[misc]
    with pytest.raises(RuntimeError):
        build_sglang_generate_request_fields(session, branch_tag="main", head_ver=3)
    with pytest.raises(RuntimeError):
        build_sglang_generate_request_fields(session, branch_tag="fork_a", head_ver=2)
    with pytest.raises(RuntimeError):
        build_sglang_generate_request_fields(
            session, branch_tag="main", head_ver=2, extra_fields={"extra_key": "wrong_salt"}
        )
    with pytest.raises(AnchorFullSyncRequired):
        open_immutable_sglang_request_guard("main", 1, flexkv_enabled=True, flexkv_namespace_isolated=False)

    assert should_flush_slime_cache(2, weight_version=2, initial_weight_version=0) is True
    assert should_flush_slime_cache(2, weight_version=3, initial_weight_version=0) is False
    with pytest.raises(ValueError):
        should_flush_slime_cache(0, weight_version=1)
    with pytest.raises(ValueError):
        should_flush_slime_cache(1, weight_version=0, initial_weight_version=2)

    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    opt = build_areal_fsdp_zipsr_optimizer(model, _ArealFinetuneSpecBox(), use_triton=False)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-5)

    sg_eng = _RecordingSGLangEngine()
    cache = DerivedPackedWeightCache(lambda t: t.detach().clone())
    cache.get_packed("0.weight", model[0].weight.detach(), weight_version=0)
    res = sync_slime_weights_from_tensor(
        sg_eng,
        [("0.weight", model[0].weight.detach())],
        weight_version=2,
        flush_cache_interval=2,
        load_format="auto",
        derived_cache=cache,
    )
    assert res["flushed_cache"] is True and sg_eng.flushes == 1 and res["derived_cache_repacks"] == 2
    assert sg_eng.received[0][1] == "auto"

    areal_eng = _HarnessAReaLEngine()
    assert dispatch_areal_weight_update(areal_eng, {"type": "xccl"}, weight_version=3, derived_cache=cache) == "distributed"
    assert dispatch_areal_weight_update(areal_eng, {"type": "disk"}) == "disk"
    assert len(areal_eng.distributed_metas) == 1 and len(areal_eng.disk_metas) == 1
    with pytest.raises(ValueError):
        dispatch_areal_weight_update(areal_eng, {"type": "unknown_transport"})

    kv = estimate_colocated_kv_cache_headroom(3.5)
    assert kv["verification_status"] == "ESTIMATE_PENDING_SILICON"
    assert kv["released_gib_display"] > 35.0


def test_vime_skyrl_vllm_positive_and_nc3_nc4_guards() -> None:
    """Positive vime/SkyRL x vLLM loopback + NC-3 topology/e4m3fnuz + NC-4 blake3/sampled checks."""
    torch.manual_seed(103)
    w_q = quantize_split_mxfp8(torch.randn((64, 64), dtype=torch.float32), base_seed=103, step_counter=1)
    tr_d, tr_s = split_mxfp8_to_linear_vec32(w_q)
    dst_d, dst_s = torch.zeros_like(tr_d), torch.ones_like(tr_s)

    eng_sha = _RecordingVLLMEngine(with_blake3=False)
    bridge = VimeSplitMXFP8DeltaBridge(
        eng_sha,
        _LoopbackScatterTransport(dst_d, dst_s),
        branch_tag="vime_main",
        layout_sig_u64=0x77,
        hash_algorithm="sha256",
    )
    out = bridge.emit_and_sync(
        "layers.0.w",
        w_q,
        torch.ones_like(tr_d, dtype=torch.bool),
        torch.ones_like(tr_s, dtype=torch.bool),
        weight_version=1,
        train_weights={"d": tr_d, "s": tr_s},
        rollout_weights={"d": dst_d, "s": dst_s},
        use_cache_salt=False,
    )
    assert out["host_snapshot_bytes"] == 0
    assert out["cache_salt"] == format_vllm_cache_salt("vime_main", 1, 0x77)
    assert out["checksum_algorithm"] == FullTensorSHA256ChecksumProvider.algorithm
    assert out["reset_prefix_cache_called"] is True and eng_sha.prefix_resets == [True]
    assert torch.equal(tr_d, dst_d) and torch.equal(tr_s, dst_s)

    # Opt-in BLAKE3 via engine method or explicit callback (`vllm#76838`).
    eng_b3 = _RecordingVLLMEngine(with_blake3=True)
    prov_b3 = resolve_vllm_checksum_provider(eng_b3, hash_algorithm="blake3")
    assert isinstance(prov_b3, DeviceBlake3ChecksumProvider)
    prov_cb = resolve_vllm_checksum_provider(hash_algorithm="blake3", blake3_fn=eng_b3._blake2_32b)
    assert isinstance(prov_cb, DeviceBlake3ChecksumProvider)

    # NC-4: blake3 without kernel/callback & sampled provider both fail closed.
    with pytest.raises(ValueError, match="blake3"):
        resolve_vllm_checksum_provider(eng_sha, hash_algorithm="blake3")
    with pytest.raises(ValueError, match="sampled"):
        resolve_vllm_checksum_provider(provider=_SampledChecksumGuard())
    with pytest.raises(ValueError, match="hash_algorithm"):
        resolve_vllm_checksum_provider(hash_algorithm="md5")  # type: ignore[arg-type]

    # NC-3: vime upstream limits + CDNA3 e4m3fnuz + SkyRL legacy path / disk offload fail closed.
    with pytest.raises(ValueError, match="e4m3fnuz"):
        validate_vime_topology_constraints(fp8_dtype_tag="e4m3fnuz")
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        validate_vime_topology_constraints(pipeline_parallel_size=2)
    with pytest.raises(ValueError, match="eplb_enabled"):
        validate_vime_topology_constraints(eplb_enabled=True)
    with pytest.raises(ValueError, match="colocated"):
        validate_vime_topology_constraints(colocated=True)
    with pytest.raises(ValueError, match="VimeSplitMXFP8DeltaBridge"):
        validate_vime_topology_constraints(mxfp8_bridge_enabled=False, weight_precision="split_mxfp8")

    model = nn.Sequential(nn.Linear(128, 128, bias=False, dtype=torch.bfloat16))
    sky_opt = build_skyrl_train_zipsr_optimizer(model, skyrl_module_path=SKYRL_TRAIN_OPTIMIZER_MODULE, use_triton=False)
    assert len(sky_opt.param_groups) >= 1
    with pytest.raises(ValueError, match="skyrl-train"):
        build_skyrl_train_zipsr_optimizer(model, skyrl_module_path="skyrl-train.optimizer", use_triton=False)
    with pytest.raises(ValueError, match="offload_to_disk"):
        build_skyrl_train_zipsr_optimizer(model, offload_to_disk=True, use_triton=False)


def test_nemo_automodel_rl_positive_and_nc5_guards() -> None:
    """Positive NeMo Automodel factory + IPC-ZMQ + NC-5 PR #5606 / #5588 fail-closed guards."""
    torch.manual_seed(104)
    model = nn.Sequential(nn.Embedding(32, 128), nn.LayerNorm(128), nn.Linear(128, 128, bias=False))
    factory, clean_kw = build_nemo_automodel_optimizer_factory(model, lr=2e-5, use_triton=False)
    assert clean_kw["lr"] == pytest.approx(2e-5)

    opt = factory(params=model.parameters())
    assert model[0].weight.dtype == torch.float32
    assert model[1].weight.dtype == torch.float32
    assert model[2].weight.dtype == torch.bfloat16
    assert any(bool(g.get("zipsr_emb")) for g in opt.param_groups)
    assert any(bool(g.get("zipsr_norm")) for g in opt.param_groups)

    # Dict param groups accepted; foreign tensor or empty params rejected.
    opt_dict = factory(params=[{"params": list(model.parameters())}])
    assert len(opt_dict.param_groups) >= 2
    with pytest.raises(ValueError, match="not owned by bound model"):
        factory(params=[torch.randn(4, 4, requires_grad=True)])
    with pytest.raises(ValueError, match="empty params"):
        factory(params=[])

    # Positive guard checks.
    g_ok = validate_nemo_automodel_guards(
        checkpoint_input_offload=True,
        split_mxfp8=True,
        allow_subclass_gpu_resident=True,
        cache_full_attention=True,
        checkpoint_group_size=4,
        attn_backend="te",
    )
    assert g_ok["auto_ac_off_headroom_warning"] is True
    assert g_ok["subclass_gpu_resident_acknowledged"] is True

    # NC-5: PR #5606 subclass offload skip & PR #5588 cache_full_attention constraints.
    with pytest.raises(ValueError, match="NEMO_PR5606_SUBCLASS_OFFLOAD_SKIPPED"):
        validate_nemo_automodel_guards(checkpoint_input_offload=True, split_mxfp8=True)
    with pytest.raises(ValueError, match="NEMO_PR5606_SUBCLASS_OFFLOAD_SKIPPED"):
        validate_nemo_automodel_guards(checkpoint_input_offload=True, state_format="subclass")
    with pytest.raises(ValueError, match="NEMO_PR5588_INVALID_GROUP_SIZE"):
        validate_nemo_automodel_guards(cache_full_attention=True, checkpoint_group_size=0, attn_backend="te")
    with pytest.raises(ValueError, match="NEMO_PR5588_REQUIRES_TE_BACKEND"):
        validate_nemo_automodel_guards(cache_full_attention=True, checkpoint_group_size=4, attn_backend="sdpa")

    # IPC-ZMQ bridge: success refreshes DerivedPackedWeightCache; False skips; RefitAborted re-raises.
    cache = DerivedPackedWeightCache(lambda t: t.detach().clone())
    cache.get_packed("2.weight", model[2].weight.detach(), weight_version=0)
    worker_ok = _InMemoryNeMoWorker(result=True)
    assert sync_nemo_rl_via_ipc_zmq(worker_ok, model, weight_version=1, derived_cache=cache) is True
    assert worker_ok.invocations == 1 and cache.repack_count == 2

    worker_false = _InMemoryNeMoWorker(result=False)
    assert sync_nemo_rl_via_ipc_zmq(worker_false, model, weight_version=2, derived_cache=cache) is False
    assert cache.repack_count == 2

    with pytest.raises(RefitAborted, match="watchdog_timeout"):
        sync_nemo_rl_via_ipc_zmq(_InMemoryNeMoWorker(abort=True), model, weight_version=3)
    with pytest.raises(RuntimeError, match="IPC-ZMQ"):
        sync_nemo_rl_via_ipc_zmq(_InMemoryNeMoWorker(raise_other=True), model, weight_version=3)
