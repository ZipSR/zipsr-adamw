# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Pure PyTorch `int64` 0-bit SplitMix64 N-gram hashing and `cu_seqlens` boundary masking."""
from __future__ import annotations

import unicodedata
from collections.abc import Sequence

import torch

DEFAULT_HEAD_PRIMES: tuple[int, ...] = (
    1_500_007, 1_500_007, 1_500_007, 1_500_007,
    4_500_007, 4_500_007, 4_500_007, 4_500_007,
)
HASH_ALGORITHM_ID = "splitmix64_u64_v1"
HASH_2GRAM_EXPR = "((u_m1^s0)*s1)^((u_0^s2)*s3)"
HASH_3GRAM_EXPR = "(((u_m2^s0)*s1)^((u_m1^s2)*s3))^(u_0*s1)"
SPLITMIX64_C1 = -4_658_895_280_553_007_687
SPLITMIX64_C2 = -7_723_592_293_110_705_685
_U32_MASK = 0xFFFFFFFF
_POW2_32 = 1 << 32


def default_head_offsets(head_primes: Sequence[int] = DEFAULT_HEAD_PRIMES) -> torch.Tensor:
    """Return cumulative slot offsets `[H]` (`int64`)."""
    out: list[int] = []
    acc = 0
    for p in head_primes:
        pv = int(p)
        if pv <= 0:
            raise ValueError(f"Head prime must be positive, got {pv}.")
        out.append(acc)
        acc += pv
    return torch.tensor(out, dtype=torch.int64)


def build_nfkc_vocab_map(vocab_strings: Sequence[str], *, pad_to: int = 131_072) -> torch.Tensor:
    """Map vocabulary strings via NFKC normalization to canonical `int32` IDs (`-1` for padding)."""
    canon: dict[str, int] = {}
    ids = [canon.setdefault(unicodedata.normalize("NFKC", s), len(canon)) for s in vocab_strings]
    if len(ids) > int(pad_to):
        raise ValueError(f"Vocab size {len(ids)} exceeds pad_to={pad_to}.")
    out = torch.full((int(pad_to),), -1, dtype=torch.int32)
    if ids:
        out[: len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return out


def _ushr64(x: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift on signed `int64` matching unsigned `uint64 >> k`."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def splitmix64_final_i64(z: torch.Tensor) -> torch.Tensor:
    """Exact 0-bit SplitMix64 finalizer in signed `int64` two's-complement arithmetic."""
    z = (z ^ _ushr64(z, 30)) * SPLITMIX64_C1
    z = (z ^ _ushr64(z, 27)) * SPLITMIX64_C2
    return z ^ _ushr64(z, 31)


def mod_u64_positive(x: torch.Tensor, prime: int) -> torch.Tensor:
    """Compute unsigned `uint64(x) % prime` without `INT64_MIN` `.abs()` overflow."""
    p = int(prime)
    if p <= 0 or p > (1 << 31):
        raise ValueError(f"Prime must lie in (0, 2^31], got {p}.")
    hi = (x >> 32) & _U32_MASK
    lo = x & _U32_MASK
    return ((hi % p) * (_POW2_32 % p) + (lo % p)) % p


def compute_doc_positions(total_tokens: int, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    """Return per-token `pos_in_doc` `[T]` (`int64`) honoring `cu_seqlens` document boundaries."""
    t = int(total_tokens)
    if t < 0:
        raise ValueError(f"total_tokens must be >= 0, got {t}.")
    if t == 0:
        return torch.zeros(0, dtype=torch.int64)
    if cu_seqlens is None:
        return torch.arange(t, dtype=torch.int64)
    cu = cu_seqlens.to(dtype=torch.int64).reshape(-1)
    if cu.numel() < 2 or int(cu[0].item()) != 0 or int(cu[-1].item()) != t:
        raise ValueError("cu_seqlens must start at 0 and end at total_tokens.")
    if bool((cu[1:] < cu[:-1]).any().item()):
        raise ValueError("cu_seqlens must be monotonically non-decreasing.")
    idx = torch.arange(t, dtype=torch.int64, device=cu.device)
    doc_id = torch.clamp(torch.bucketize(idx, cu, right=True) - 1, min=0)
    return idx - cu[doc_id]


def _hash_one_head(
    u0: torch.Tensor, um1: torch.Tensor, um2: torch.Tensor,
    seeds_h: torch.Tensor, *, is_3gram: bool, prime: int, offset: int,
) -> torch.Tensor:
    s0, s1, s2, s3 = seeds_h[0], seeds_h[1], seeds_h[2], seeds_h[3]
    raw = (((um2 ^ s0) * s1) ^ ((um1 ^ s2) * s3)) ^ (u0 * s1) if is_3gram else ((um1 ^ s0) * s1) ^ ((u0 ^ s2) * s3)  # fmt: skip
    return mod_u64_positive(splitmix64_final_i64(raw), prime) + int(offset)


def _build_ngram_history(u0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = int(u0.numel())
    z1 = torch.zeros(1, dtype=torch.int64, device=u0.device)
    um1 = torch.cat([z1, u0[:-1]], dim=0) if t > 0 else u0
    um2 = torch.cat([z1, z1, u0[:-2]], dim=0) if t > 1 else torch.zeros_like(u0)
    return um1, um2


def _eval_heads_and_mask(
    u0: torch.Tensor, head_seeds: torch.Tensor, head_primes: Sequence[int], offs: torch.Tensor, pos: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    h = len(head_primes)
    if u0.numel() == 0:
        return torch.zeros((0, h), dtype=torch.int64, device=u0.device), torch.zeros((0, h), dtype=torch.bool, device=u0.device)  # fmt: skip
    um1, um2 = _build_ngram_history(u0)
    seeds_i64 = head_seeds.to(device=u0.device, dtype=torch.int64)
    cols = [
        _hash_one_head(u0, um1, um2, seeds_i64[i], is_3gram=(i >= h // 2), prime=int(head_primes[i]), offset=int(offs[i].item()))
        for i in range(h)
    ]
    valid = torch.stack(
        [
            ((pos >= 2) & (um2 >= 0) & (um1 >= 0) & (u0 >= 0)) if i >= h // 2 else ((pos >= 1) & (um1 >= 0) & (u0 >= 0))
            for i in range(h)
        ],
        dim=1,
    )
    return torch.where(valid, torch.stack(cols, dim=1), torch.zeros((u0.numel(), h), dtype=torch.int64, device=u0.device)), valid


def compute_engram_slots(
    token_ids: torch.Tensor,
    *,
    nfkc_map: torch.Tensor,
    head_seeds: torch.Tensor,
    head_primes: Sequence[int] = DEFAULT_HEAD_PRIMES,
    head_offsets: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    suppress_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(slot_ids [T, H], valid_mask [T, H])` with strict document isolation."""
    tok = token_ids.to(dtype=torch.int64).reshape(-1)
    if len(head_primes) == 0 or head_seeds.shape != (len(head_primes), 4):
        raise ValueError(f"Expected head_seeds shape ({len(head_primes)}, 4), got {tuple(head_seeds.shape)}.")
    if bool(((tok < 0) | (tok >= nfkc_map.numel())).any().item()):
        raise ValueError("token_ids contain out-of-range indices for nfkc_map.")
    offs = default_head_offsets(head_primes) if head_offsets is None else head_offsets.to(dtype=torch.int64)
    pos = compute_doc_positions(int(tok.numel()), cu_seqlens).to(device=tok.device)
    slots, valid = _eval_heads_and_mask(nfkc_map.to(device=tok.device, dtype=torch.int64)[tok], head_seeds, head_primes, offs, pos)
    if suppress_mask is not None:
        sm = suppress_mask.to(device=tok.device, dtype=torch.bool).reshape(-1)
        if sm.numel() != tok.numel():
            raise ValueError(f"suppress_mask length {sm.numel()} != token count {tok.numel()}.")
        valid = valid & (~sm).unsqueeze(1)
        slots = torch.where(valid, slots, torch.zeros_like(slots))
    return slots, valid


def dedup_engram_slots(
    slot_ids: torch.Tensor, valid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deduplicate valid slot IDs; return `(uniq_ids [U], inverse_map [T, H])` (`-1` if invalid)."""
    flat_s, flat_v = slot_ids.reshape(-1), valid_mask.reshape(-1)
    active = flat_s[flat_v]
    if active.numel() == 0:
        return torch.zeros(0, dtype=torch.int64, device=slot_ids.device), torch.full_like(slot_ids, -1, dtype=torch.int64)  # fmt: skip
    uniq, inv_active = torch.unique(active, sorted=True, return_inverse=True)
    inv_full = torch.full(flat_s.shape, -1, dtype=torch.int64, device=slot_ids.device)
    inv_full[flat_v] = inv_active
    return uniq, inv_full.view_as(slot_ids)


__all__ = [
    "DEFAULT_HEAD_PRIMES", "HASH_2GRAM_EXPR", "HASH_3GRAM_EXPR", "HASH_ALGORITHM_ID",
    "SPLITMIX64_C1", "SPLITMIX64_C2", "build_nfkc_vocab_map", "compute_doc_positions",
    "compute_engram_slots", "dedup_engram_slots", "default_head_offsets",
    "mod_u64_positive", "splitmix64_final_i64",
]
