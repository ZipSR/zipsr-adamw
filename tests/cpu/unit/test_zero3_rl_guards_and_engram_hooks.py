# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Offline tests for ZeRO-3 `GINV-13`/DS>=0.21/MT guards, RL idempotency/guards, warm-tail, Engram."""
from __future__ import annotations

import ast
from typing import Any

import pytest
import torch

from tests.conftest import SRC_ROOT
from zipsr_adamw.core.primitives import derive_hsdp_sr_seed
from zipsr_adamw.core.warm_tail import WarmTailConfig, WarmTailEscalationLatch
from zipsr_adamw.integrations.deepspeed_zero3 import (
    ZipSRDeepSpeedOptimizer,
    build_zipsr_ds_config,
    validate_zero3_ds_config,
)
from zipsr_adamw.integrations.deepspeed_zero3.mt_bucket import (
    build_param_sr_tail,
    derive_sr_seed_from_hash,
    group_zero3_mt_buckets,
    new_step_sr_hash,
    scale_grad_fp32,
)
from zipsr_adamw.integrations.deepspeed_zero3.version_guards import (
    probe_unverified_deepspeed_alias,
)
from zipsr_adamw.integrations.engram.dual_hooks import (
    EngramStepState,
    engram_step_context,
)
from zipsr_adamw.integrations.engram.hash_slots import (
    build_nfkc_vocab_map,
    compute_engram_slots,
)
from zipsr_adamw.integrations.miles.config_and_guards import (
    probe_miles_optimizer_hooks,
    probe_sglang_capabilities,
)
from zipsr_adamw.integrations.miles.rdma_delta_bridge import MilesDeltaBridge
from zipsr_adamw.integrations.openrlhf_guard import (
    finalize_openrlhf_weight_sync,
    validate_openrlhf_vllm_sync,
)
from zipsr_adamw.integrations.split_mxfp8_bridge import VLLMSplitMXFP8DeltaAdapter
from zipsr_adamw.integrations.verl_guard import (
    extract_verl_split_mxfp8_delta,
    validate_verl_vllm_sync,
    verify_verl_weights_sha256,
)
from zipsr_adamw.kernels.epilogue_delta_ema import DELTA_MODE_OVERWRITE_U16


class _RecTransport:
    def __init__(self, fail_times: int = 0) -> None:
        self.commits: list[tuple[int, str]] = []
        self.fail_left = fail_times

    def send_sparse_packet(self, epoch: int, name: str, packet: Any) -> None:
        return None

    def commit_epoch(self, epoch: int, manifest_sha256: str) -> None:
        if self.fail_left > 0:
            self.fail_left -= 1
            raise ConnectionError("transient disconnect")
        self.commits.append((epoch, manifest_sha256))


class _VersionedEngine:
    def __init__(self, fail_times: int = 0) -> None:
        self.versions: list[int] = []
        self.fail_left = fail_times

    def finish_weight_update(self, *, weight_version: int) -> None:
        if self.fail_left > 0:
            self.fail_left -= 1
            raise ConnectionError("transient retry")
        self.versions.append(int(weight_version))


class _Zero3AliasProbeObj:
    def __init__(self, fp16_t: torch.Tensor, fp32_t: torch.Tensor, ver: str) -> None:
        self.fp16_partitioned_groups_flat = [fp16_t]
        self.fp32_partitioned_groups_flat = [fp32_t]
        self.deepspeed_version = ver


def test_zero3_ginv13_ds021_probe_and_mt_bucket_key_guards() -> None:
    cfg15 = build_zipsr_ds_config(gradient_accumulation_steps=15)
    validate_zero3_ds_config(cfg15, allow_bf16_grads=True)

    cfg16 = build_zipsr_ds_config(gradient_accumulation_steps=16)
    with pytest.warns(UserWarning, match="GINV-13"):
        validate_zero3_ds_config(cfg16, allow_bf16_grads=True)

    cfg32 = build_zipsr_ds_config(gradient_accumulation_steps=32)
    with pytest.raises(ValueError, match="GINV-13"):
        validate_zero3_ds_config(cfg32, allow_bf16_grads=True)
    with pytest.warns(UserWarning, match="GINV-13"):
        validate_zero3_ds_config(cfg32, allow_bf16_grads=True, ack_bf16_grad_swamping=True)

    # DS >= 0.21 runtime data_ptr & dtype probe fail-closed.
    base = torch.zeros(128, dtype=torch.bfloat16)
    ok_obj = _Zero3AliasProbeObj(base, base, "0.21.0")
    assert probe_unverified_deepspeed_alias(ok_obj) == 1
    bad_ptr = _Zero3AliasProbeObj(base, base.clone(), "0.21.0")
    with pytest.raises(RuntimeError, match="KS-Z3-ALIAS"):
        probe_unverified_deepspeed_alias(bad_ptr)
    bad_dt = _Zero3AliasProbeObj(base, base.view(torch.int16), "0.21.0")
    with pytest.raises(RuntimeError, match="KS-Z3-DS021-PROBE"):
        probe_unverified_deepspeed_alias(bad_dt)

    # GUARD-V31Z3-02: cached param_tail hash equals derive_hsdp_sr_seed 0-bit & fp64 scale kept.
    tail = build_param_sr_tail("layers.0.mlp.w")
    sh = new_step_sr_hash(77, 3)
    assert derive_sr_seed_from_hash(sh, tail) == derive_hsdp_sr_seed(77, 3, "layers.0.mlp.w", (1,), use_global_block_offset=True)
    g = torch.randn(128, dtype=torch.bfloat16)
    assert torch.equal(scale_grad_fp32(g, 128, 3.0), (g.to(torch.float64) / 3.0).to(torch.float32))

    # Homogeneous MT bucket key includes (use_cautious, cautious_max_scale) & validates % 128 == 0.
    p = torch.zeros(1, 128, dtype=torch.bfloat16)
    gf = torch.zeros(1, 128, dtype=torch.float32)
    grouped = group_zero3_mt_buckets(
        [
            {"p_local": p, "g_local": gf, "step_int": 1, "use_cautious": False, "cautious_max_scale": 0.0},
            {"p_local": p, "g_local": gf, "step_int": 1, "use_cautious": True, "cautious_max_scale": 0.0},
            {"p_local": p, "g_local": gf, "step_int": 1, "use_cautious": True, "cautious_max_scale": 4.0},
        ]
    )
    assert len(grouped) == 3
    with pytest.raises(ValueError, match="GUARD-V31Z3-02"):
        group_zero3_mt_buckets([{"p_local": p, "g_local": gf, "step_int": 1, "valid_n": 100}])

    opt = ZipSRDeepSpeedOptimizer(use_triton="auto")
    assert isinstance(opt.use_triton, bool)


def test_ast_no_external_xor_u16_default_and_rl_idempotency_guards() -> None:
    # AST regression guard: forbid `delta_mode = DELTA_MODE_XOR_U16` defaults across src/.
    offenders: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = list(node.args.args) + list(node.args.kwonlyargs)
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(node.args.defaults) + list(node.args.kw_defaults)
            for arg, dflt in zip(args, defaults, strict=False):
                if arg.arg == "delta_mode" and isinstance(dflt, ast.Name) and dflt.id == "DELTA_MODE_XOR_U16":
                    offenders.append(f"{path.name}:{node.name}")
    assert offenders == []
    assert DELTA_MODE_OVERWRITE_U16 == 0

    # Miles dynamic probes, backoff retry, stale/dup version ignoring, and rollout SHA quarantine.
    class _Bucket:
        supports_multi_dtypes = True

    class _Runner:
        class weight_updater:
            load_rejection = ""

    class _MilesHook:
        custom_optimizer_path = "x"
        manages_bf16_stochastic_rounding = True
        supports_colocate_ipc = True

    caps = probe_sglang_capabilities(bucket_cls=_Bucket, router_routes=["/plugin_weight_update"], runner=_Runner())
    assert caps["flattened_bucket_multi_dtypes"] and caps["plugin_weight_update_route"] and caps["weight_updater_load_rejection"]
    hooks = probe_miles_optimizer_hooks(_MilesHook())
    assert all(hooks.values())

    w_a = {"w": torch.ones(4, dtype=torch.bfloat16)}
    w_bad = {"w": torch.zeros(4, dtype=torch.bfloat16)}
    tr = _RecTransport(fail_times=1)
    br = MilesDeltaBridge(tr, audit_every_n_steps=2, max_commit_retries=2, retry_backoff_s=0.0)
    br.begin_weight_update(1)
    assert br.finish_weight_update(w_a, w_a, weight_version=10) == 1
    assert br.commit_retry_count == 1
    assert br.finish_weight_update(w_a, w_a, weight_version=9) == 10
    assert br.finish_weight_update(w_a, w_a, weight_version=10) == 10
    assert br.ignored_stale_versions == 2
    assert br.audit_rollout_weights_sha256(1, w_a, w_bad) is True  # step 1 skipped
    with pytest.raises(RuntimeError, match="quarantined"):
        br.audit_rollout_weights_sha256(2, w_a, w_bad)
    assert br.quarantined is True

    # vLLM adapter retry + idempotent weight_version.
    eng = _VersionedEngine(fail_times=1)
    adapter = VLLMSplitMXFP8DeltaAdapter(eng, transport=lambda _d: None)  # type: ignore[arg-type]
    assert adapter.sync_deltas([], weight_version=5, max_retries=2, backoff_s=0.0) == 1
    assert adapter.sync_deltas([], weight_version=5) == 1
    assert adapter.sync_deltas([], weight_version=3) == 1
    assert adapter.ignored_stale_versions == 2

    # Thin OpenRLHF and veRL F-PT-06 guards.
    with pytest.raises(ValueError, match="offload_group_size"):
        validate_openrlhf_vllm_sync(offload_group_size=1)
    with pytest.raises(ValueError, match="VLLM_RELOAD_MODE"):
        validate_openrlhf_vllm_sync(env={"VLLM_RELOAD_MODE": "indirect"})
    assert finalize_openrlhf_weight_sync(_VersionedEngine(), w_a, w_a, weight_version=1, env={"VLLM_RELOAD_MODE": "direct"})
    with pytest.raises(ValueError, match="offload_group_size"):
        validate_verl_vllm_sync(offload_group_size=2)
    assert verify_verl_weights_sha256(w_a, w_a)
    d = extract_verl_split_mxfp8_delta(
        "w", torch.zeros((4, 32), dtype=torch.uint8), torch.zeros((4, 1), dtype=torch.uint8),
        torch.zeros((4, 32), dtype=torch.bool), torch.zeros((4, 1), dtype=torch.bool),
    )
    assert d.data_indices.numel() == 0


def test_warm_tail_reset_calm_step_filter_and_engram_hook_guards() -> None:
    latch = WarmTailEscalationLatch(
        WarmTailConfig(min_consecutive_steps=16, ulp_snr_threshold=0.5, min_effective_grad_norm=1e-4, lazy_alloc=True, capturable=True)
    )
    for _ in range(20):
        d = latch.observe(0.1, effective_grad_norm=1e-6)
        assert not d.escalated and latch.consecutive_below == 0
    for _ in range(15):
        assert not latch.observe(0.1, effective_grad_norm=1e-2).escalated
    esc = latch.observe(0.1, effective_grad_norm=1e-2)
    assert esc.escalated and esc.allocate_residual_now is True and esc.use_prealloc_slot is False
    latch.reset_latch()
    assert latch.state == "base" and latch.consecutive_below == 0 and latch.circuit_broken is False

    # Engram decode step reset & suppress_mask valid_mask=0 guard.
    st = EngramStepState(engram_table=None, _resolved_vec=torch.ones(2, 4), step_token_seq=2)
    with engram_step_context(st):
        assert st._resolved_vec is None
    st._resolved_vec = torch.ones(1, 4)
    st.reset_decode_step(seq_len=1)
    assert st._resolved_vec is None and st.step_token_seq == 1

    toks = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    nfkc = build_nfkc_vocab_map([f"t{i}" for i in range(16)], pad_to=32)
    seeds = torch.arange(1, 33, dtype=torch.int64).view(8, 4)
    suppress = torch.tensor([False, False, True, False, False], dtype=torch.bool)
    slots, valid = compute_engram_slots(toks, nfkc_map=nfkc, head_seeds=seeds, cu_seqlens=torch.tensor([0, 3, 5]), suppress_mask=suppress)
    assert not bool(valid[2].any().item()) and int(slots[2].abs().sum().item()) == 0
    assert not bool(valid[3].any().item())  # doc boundary pos=0 stays masked


def test_weight_version_zero_and_inspect_signature_typeerror_propagation() -> None:
    class _LegacyZeroArgEngine:
        def __init__(self) -> None:
            self.calls = 0

        def finish_weight_update(self) -> None:
            self.calls += 1

    class _RaisingVersionedEngine:
        def finish_weight_update(self, *, weight_version: int) -> None:
            raise TypeError(f"internal_type_bug:{weight_version}")

    # VLLMSplitMXFP8DeltaAdapter: weight_version=0 works, dup ignored, negative raises ValueError.
    eng0 = _VersionedEngine()
    ad = VLLMSplitMXFP8DeltaAdapter(eng0, transport=lambda _d: None)  # type: ignore[arg-type]
    assert ad.last_weight_version == -1
    assert ad.sync_deltas([], weight_version=0) == 1
    assert ad.last_weight_version == 0 and eng0.versions == [0]
    assert ad.sync_deltas([], weight_version=0) == 1
    assert ad.ignored_stale_versions == 1
    with pytest.raises(ValueError, match="non-negative"):
        ad.sync_deltas([], weight_version=-1)

    # Legacy 0-arg engine works cleanly without catching TypeError.
    w_a = {"w": torch.ones(4, dtype=torch.bfloat16)}
    legacy_vllm = _LegacyZeroArgEngine()
    ad_leg = VLLMSplitMXFP8DeltaAdapter(legacy_vllm, transport=lambda _d: None)  # type: ignore[arg-type]
    assert ad_leg.sync_deltas([], weight_version=0) == 1 and legacy_vllm.calls == 1
    legacy_rlhf = _LegacyZeroArgEngine()
    assert finalize_openrlhf_weight_sync(legacy_rlhf, w_a, w_a, weight_version=0, env={"VLLM_RELOAD_MODE": "direct"})
    assert legacy_rlhf.calls == 1

    # Versioned engine raising internal TypeError must propagate (never swallowed).
    ad_err = VLLMSplitMXFP8DeltaAdapter(_RaisingVersionedEngine(), transport=lambda _d: None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="internal_type_bug:0"):
        ad_err.sync_deltas([], weight_version=0, max_retries=0)
    with pytest.raises(TypeError, match="internal_type_bug:0"):
        finalize_openrlhf_weight_sync(_RaisingVersionedEngine(), w_a, w_a, weight_version=0, env={"VLLM_RELOAD_MODE": "direct"})
