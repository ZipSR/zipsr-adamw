# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure-CPU negative-control tests for periodic streaming rollout hash/CRC verification."""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw.sync.bridges import AnchorFullSyncRequired, resolve_weight_checksum_provider
from zipsr_adamw.sync.rlvr import ZipSRWeightSync
from zipsr_adamw.sync.rollout_verify import (
    PeriodicRolloutHashHook,
    RolloutDigestResult,
    RolloutHashConfig,
    RolloutMismatchEvent,
    RolloutStamp,
    compute_streaming_rollout_digest,
)


class _DummyRolloutEngine:
    def __init__(self) -> None:
        self.weights: dict[str, torch.Tensor] = {}
        self.begun = 0
        self.commits = 0
        self.aborts = 0
        self.flip_once = False

    def begin_weight_update(self) -> None:
        self.begun += 1

    def end_weight_update(self, *, aborted: bool = False) -> None:
        if aborted:
            self.aborts += 1
        else:
            self.commits += 1

    def update_weights_from_tensor(self, named_tensors: list[tuple[str, torch.Tensor]], **_kw: Any) -> None:
        for nm, t in named_tensors:
            cp = t.detach().clone()
            if self.flip_once:
                cp.view(torch.uint16).reshape(-1)[0] ^= 1
                self.flip_once = False
            self.weights[nm] = cp


def _mk_model() -> nn.Module:
    torch.manual_seed(42)
    m = nn.Sequential(nn.Linear(16, 16, bias=False))
    m[0].weight.data = m[0].weight.data.to(torch.bfloat16)
    return m


def _fake_chunk_blake3(_algo: str, data: bytes) -> str:
    return hashlib.sha256(b"B3_SIM:" + data).hexdigest()


@pytest.mark.parametrize("algo", ["crc32", "chunked_blake3", "sha256"])
def test_single_bit_flip_rejected_all_algos(algo: str) -> None:
    model = _mk_model()
    eng = _DummyRolloutEngine()
    events: list[RolloutMismatchEvent] = []
    chunk_fn = _fake_chunk_blake3 if algo == "chunked_blake3" else None

    def _digest_fn(stamp: RolloutStamp, a: str, chunk_bytes: int) -> RolloutDigestResult:
        return compute_streaming_rollout_digest(
            eng.weights.items(), stamp, algorithm=a, chunk_bytes=chunk_bytes, chunk_hasher_fn=chunk_fn
        )

    hook = PeriodicRolloutHashHook(
        RolloutHashConfig(verify_every_n_steps=1, algorithm=algo, chunk_bytes=64),  # type: ignore[arg-type]
        rollout_digest_fn=_digest_fn,
        on_mismatch=events.append,
        chunk_hasher_fn=chunk_fn,
    )
    sync = ZipSRWeightSync(model, eng, backend="sglang", transport="colocate_ipc", rollout_hash_hook=hook)
    ok_res = sync.push_weights()
    assert ok_res["rollout_hash_verify"]["verified"] is True
    assert eng.commits == 1 and eng.aborts == 0

    eng.flip_once = True
    with pytest.raises(AnchorFullSyncRequired, match="rollout_digest_mismatch"):
        sync.push_weights()
    assert len(events) == 1 and events[0].reason == "digest_mismatch"
    assert eng.commits == 1 and eng.aborts == 1


def test_version_stamp_tamper_rejected() -> None:
    model = _mk_model()
    eng = _DummyRolloutEngine()
    events: list[RolloutMismatchEvent] = []

    def _bad_stamp_fn(stamp: RolloutStamp, a: str, chunk_bytes: int) -> RolloutDigestResult:
        good = compute_streaming_rollout_digest(eng.weights.items(), stamp, algorithm=a, chunk_bytes=chunk_bytes)
        bad_stamp = RolloutStamp(stamp.branch_tag, stamp.head_ver + 1, stamp.layout_sig_u64)
        return RolloutDigestResult(digest=good.digest, stamp=bad_stamp, algorithm=a)

    hook = PeriodicRolloutHashHook(
        RolloutHashConfig(verify_every_n_steps=1, algorithm="sha256"),
        rollout_digest_fn=_bad_stamp_fn,
        on_mismatch=events.append,
    )
    sync = ZipSRWeightSync(model, eng, backend="sglang", transport="colocate_ipc", rollout_hash_hook=hook, head_ver=7)
    with pytest.raises(AnchorFullSyncRequired, match="rollout_stamp_mismatch"):
        sync.push_weights()
    assert len(events) == 1 and events[0].reason == "stamp_mismatch"
    assert eng.commits == 0 and eng.aborts == 1


def test_periodic_cadence_and_zero_overhead_off() -> None:
    model = _mk_model()
    eng = _DummyRolloutEngine()
    calls = 0

    def _digest_fn(stamp: RolloutStamp, a: str, chunk_bytes: int) -> RolloutDigestResult:
        nonlocal calls
        calls += 1
        return compute_streaming_rollout_digest(eng.weights.items(), stamp, algorithm=a, chunk_bytes=chunk_bytes)

    hook = PeriodicRolloutHashHook(RolloutHashConfig(verify_every_n_steps=4, algorithm="crc32"), rollout_digest_fn=_digest_fn)
    sync = ZipSRWeightSync(model, eng, backend="sglang", transport="colocate_ipc", rollout_hash_hook=hook)
    for _ in range(3):
        res = sync.push_weights()
        assert res["rollout_hash_verify"]["verified"] is False
    assert calls == 0
    eng.flip_once = True
    with pytest.raises(AnchorFullSyncRequired):
        sync.push_weights()
    assert calls == 1

    calls_off = 0
    hook_off = PeriodicRolloutHashHook(
        RolloutHashConfig(verify_every_n_steps=0, algorithm="crc32"),
        rollout_digest_fn=lambda s, a, c: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    sync_off = ZipSRWeightSync(model, eng, backend="sglang", transport="colocate_ipc", rollout_hash_hook=hook_off)
    assert sync_off.push_weights()["rollout_hash_verify"]["skipped_reason"] == "disabled"
    assert calls_off == 0


def test_zero_host_snapshot_no_retained_refs() -> None:
    t = torch.randn(32, 32, dtype=torch.bfloat16)
    ref = weakref.ref(t)
    stamp = RolloutStamp("main", 1, 123)
    exp = compute_streaming_rollout_digest([("w", t)], stamp, algorithm="crc32", chunk_bytes=128)
    hook = PeriodicRolloutHashHook(
        RolloutHashConfig(verify_every_n_steps=1, algorithm="crc32", chunk_bytes=128),
        rollout_digest_fn=lambda _s, _a, _c: exp,
    )
    hook.begin_step(1, stamp)
    hook.observe_tensor("w", t)
    assert hook.verify_and_finish(1)["verified"] is True
    del t
    gc.collect()
    assert ref() is None


def test_chunked_blake3_no_silent_downgrade() -> None:
    prev = sys.modules.get("blake3", _SENTINEL)
    sys.modules["blake3"] = None  # type: ignore[assignment]
    try:
        stamp = RolloutStamp("main", 0, 0)
        with pytest.raises(ImportError, match="refusing silent downgrade"):
            compute_streaming_rollout_digest([("w", torch.ones(4))], stamp, algorithm="chunked_blake3")
    finally:
        if prev is _SENTINEL:
            sys.modules.pop("blake3", None)
        else:
            sys.modules["blake3"] = prev


_SENTINEL = object()


def test_full_anchor_provider_unweakened_and_abi_zero_diff() -> None:
    class _WeakProv:
        algorithm = "crc32"
        digest_bits = 32
        is_sampled = False

        def compute_digest(self, weights: Any) -> str:
            return "00000000"

    with pytest.raises(ValueError, match=">=256-bit"):
        resolve_weight_checksum_provider(provider=_WeakProv())
    abi = json.loads((Path(__file__).resolve().parents[3] / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    assert len(abi["top_level_all"]) == 18
