# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""FP32 `LoopCD` safety clamps: `Delta_TV`, precision-tier `LAR`, `<think>` watchdog, Jinja."""
from __future__ import annotations

import re
import warnings
from collections import deque
from typing import Any

import torch

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_MIN_ALPHA_FLOOR = 1e-4
_JINJA_FALLBACK_PAT = re.compile(r"(\{\%-?\s*else\s*-?\%\}\s*)(?:\{\{\s*)?args_value\s*\|\s*string(?:\s*\}\})?")
_JINJA_SCALAR_PAT = re.compile(r"else\s+args_value\s*\|\s*string\b")


def total_variation(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Return `0.5 * sum(|p - q|)` over last dimension in FP32."""
    return 0.5 * (p.to(dtype=torch.float32) - q.to(dtype=torch.float32)).abs().sum(dim=-1)


def _contrast_logits_masked(
    log_pr: torch.Tensor, log_pe: torch.Tensor, head_mask: torch.Tensor, alpha_cd: float
) -> torch.Tensor:
    raw = log_pr - float(alpha_cd) * log_pe
    return torch.where(head_mask, raw, torch.full_like(raw, float("-inf")))


def _bisect_alpha_tv(
    log_pr: torch.Tensor, log_pe: torch.Tensor, head_mask: torch.Tensor,
    q: torch.Tensor, base_tv: float, alpha_hi: float, max_delta_tv: float, bisect_steps: int,
) -> tuple[torch.Tensor, float, float]:
    lo, hi = _MIN_ALPHA_FLOOR, alpha_hi
    for _ in range(int(bisect_steps)):
        mid = 0.5 * (lo + hi)
        dtv = float(total_variation(q, torch.softmax(_contrast_logits_masked(log_pr, log_pe, head_mask, mid), dim=-1)).max().item()) - base_tv
        if dtv <= float(max_delta_tv):
            lo = mid
        else:
            hi = mid
    cand_out = _contrast_logits_masked(log_pr, log_pe, head_mask, lo)
    return cand_out, lo, max(0.0, float(total_variation(q, torch.softmax(cand_out, dim=-1)).max().item()) - base_tv)


def _solve_clamped_contrast(
    zr: torch.Tensor, ze: torch.Tensor, q: torch.Tensor, base_tv: float,
    alpha_hi: float, alpha_plaus: float, max_delta_tv: float, bisect_steps: int,
) -> tuple[torch.Tensor, float, float, bool]:
    pe = torch.softmax(ze, dim=-1)
    log_pr, log_pe = torch.log_softmax(zr, dim=-1), torch.log_softmax(ze, dim=-1)
    head_mask = pe >= (float(alpha_plaus) * pe.amax(dim=-1, keepdim=True))
    cand_hi = _contrast_logits_masked(log_pr, log_pe, head_mask, alpha_hi)
    dtv_hi = float(total_variation(q, torch.softmax(cand_hi, dim=-1)).max().item()) - base_tv
    if dtv_hi <= float(max_delta_tv):
        return cand_hi, alpha_hi, max(0.0, dtv_hi), False
    if float(total_variation(q, torch.softmax(_contrast_logits_masked(log_pr, log_pe, head_mask, _MIN_ALPHA_FLOOR), dim=-1)).max().item()) - base_tv > float(max_delta_tv):
        return zr, 0.0, 0.0, True
    out, a_eff, dtv = _bisect_alpha_tv(log_pr, log_pe, head_mask, q, base_tv, alpha_hi, max_delta_tv, bisect_steps)
    return out, a_eff, dtv, False


def clamp_delta_tv_fp32(
    z_early: torch.Tensor,
    z_late: torch.Tensor,
    *,
    alpha_cd: float,
    alpha_plaus: float = 0.1,
    max_delta_tv: float = 0.025,
    bypass_tv: float = 0.05,
    q_probs: torch.Tensor | None = None,
    loop_draft: bool = False,
    bisect_steps: int = 18,
) -> tuple[torch.Tensor, float, float, bool]:
    """Bisect `alpha_cd` in FP32 until `Delta_TV <= max_delta_tv`, with `WBF-ENG-03` fallback."""
    zr, ze = z_late.to(dtype=torch.float32), z_early.to(dtype=torch.float32)
    pr = torch.softmax(zr, dim=-1)
    q = pr if q_probs is None else q_probs.to(dtype=torch.float32)
    base_tv = float(total_variation(q, pr).max().item())
    if bool((q.argmax(dim=-1) == pr.argmax(dim=-1)).all().item()) and base_tv < float(bypass_tv):
        return zr, 0.0, 0.0, True
    alpha_hi = min(max(0.0, float(alpha_cd)), 0.30) if loop_draft else max(0.0, float(alpha_cd))
    if alpha_hi == 0.0:
        return zr, 0.0, 0.0, True
    return _solve_clamped_contrast(zr, ze, q, base_tv, alpha_hi, alpha_plaus, max_delta_tv, bisect_steps)


def gate_alpha_by_precision_tier(
    alpha_cd: float,
    *,
    tier: str,
    lar: float | None = None,
    gdp_attn_v_protected: bool = False,
    kld: float | None = None,
    loop_draft: bool = False,
) -> float:
    """Enforce 3-tier `LAR` / `gdp_attn_v` precision gate (`unprotected_lowbit -> 0.0`)."""
    a = max(0.0, float(alpha_cd))
    key = str(tier).strip().lower()
    if key == "bf16":
        return min(a, 0.30 if loop_draft else 0.50)
    if key == "loopsafe_v3_protected":
        lar_ok = lar is not None and float(lar) < 1.0
        kld_ok = kld is None or float(kld) <= 0.15
        if gdp_attn_v_protected and lar_ok and kld_ok:
            return min(a, 0.25)
        warnings.warn("loopsafe_v3_protected gate failed (LAR/gdp_attn_v/KLD); clamping alpha_cd=0.0.", RuntimeWarning, stacklevel=2)  # fmt: skip
        return 0.0
    if key == "unprotected_lowbit":
        warnings.warn("unprotected_lowbit forbids LoopCD (fail-closed alpha_cd=0.0).", RuntimeWarning, stacklevel=2)
        return 0.0
    raise ValueError(f"Unknown precision tier={tier!r}.")


def _has_periodic_repeat(seq: list[int]) -> bool:
    n_tot = len(seq)
    for period in (1, 2, 4, 8):
        if n_tot >= period * 3:
            tail = seq[n_tot - period * 3 :]
            if tail[:period] == tail[period : 2 * period] == tail[2 * period :]:
                return True
    return False


class ThinkLoopWatchdog:
    """`W=64` repetition and entropy-collapse watchdog for `<think>...</think>` reasoning spans."""

    def __init__(self, *, window: int = 64, cooldown_tokens: int = 32) -> None:
        self.window = int(window)
        self.cooldown_tokens = int(cooldown_tokens)
        self._ring: deque[int] = deque(maxlen=self.window)
        self._in_think = False
        self._cooldown = 0
        self._low_ent_streak = 0
        self.loopcd_watchdog_tripped = False

    def observe(
        self,
        token_id: int,
        alpha_cd: float,
        *,
        token_text: str = "",
        h_cd: float | None = None,
        h_base: float | None = None,
    ) -> float:
        """Update watchdog state and return guarded effective `alpha_cd`."""
        if _THINK_OPEN in token_text:
            self._in_think = True
        if _THINK_CLOSE in token_text:
            self._in_think = False
        if self._cooldown > 0:
            self._cooldown -= 1
            return 0.0
        eff = min(0.5 * max(0.0, float(alpha_cd)), 0.20) if self._in_think else max(0.0, float(alpha_cd))
        self._ring.append(int(token_id))
        if h_cd is not None and h_base is not None and float(h_cd) < 0.05 and float(h_base) > 0.15:
            self._low_ent_streak += 1
        else:
            self._low_ent_streak = 0
        seq = list(self._ring)
        stall = len(seq) >= 6 and len(set(seq[-6:])) == 1
        if self._in_think and (_has_periodic_repeat(seq) or stall or self._low_ent_streak >= 16):
            self.loopcd_watchdog_tripped = True
            self._cooldown = self.cooldown_tokens
            self._low_ent_streak = 0
            return 0.0
        return eff


def audit_and_patch_dory2_chat_template(template_text: str) -> tuple[str, dict[str, Any]]:
    """Patch only the scalar `else args_value | string` fallback (`WBF-ENG-04(2)`)."""
    has_mapping_branch = "is mapping" in template_text or "mapping" in template_text
    has_iterable_branch = "is iterable" in template_text or "is sequence" in template_text
    patched = template_text
    repl_count = 0
    if _JINJA_SCALAR_PAT.search(patched):
        patched, repl_count = _JINJA_SCALAR_PAT.subn(
            "else (args_value if args_value is string else (args_value | tojson | safe))",
            patched,
        )
    elif _JINJA_FALLBACK_PAT.search(patched):
        patched, repl_count = _JINJA_FALLBACK_PAT.subn(
            r"\1{{ args_value if args_value is string else (args_value | tojson | safe) }}",
            patched,
        )
    report: dict[str, Any] = {
        "patched": repl_count > 0,
        "replacements": repl_count,
        "mapping_branch_preserved": has_mapping_branch,
        "iterable_branch_preserved": has_iterable_branch,
        "unquoted_null_xml_ambiguity_noted": True,
        "parameter_close_tag_risk": "</parameter>" in patched,
    }
    return patched, report


__all__ = [
    "ThinkLoopWatchdog", "audit_and_patch_dory2_chat_template", "clamp_delta_tv_fp32",
    "gate_alpha_by_precision_tier", "total_variation",
]
