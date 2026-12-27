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
"""Unit tests for chunked_linear_cross_entropy and ZipSRFSDP2LMHead plain parity."""

from __future__ import annotations

import pytest

import torch
import torch.nn as nn
import torch.nn.functional as F
from zipsr_adamw.losses import chunked_linear_cross_entropy

def _reference_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    *,
    shift_labels: bool = False,
    ignore_index: int = -100,
    n_items: float | None = None,
    label_smoothing: float = 0.0,
    logit_softcapping: float | None = None,
    logit_scale_multiply: float | None = None,
    logit_scale_divide: float | None = None,
    z_loss_weight: float = 0.0,
) -> torch.Tensor:
    if shift_labels:
        h = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        t = labels[..., 1:].reshape(-1)
    else:
        h = hidden.reshape(-1, hidden.shape[-1])
        t = labels.reshape(-1)
    logits = F.linear(h.float(), weight.float(), bias.float() if bias is not None else None)
    if logit_scale_multiply is not None:
        logits = logits * logit_scale_multiply
    if logit_scale_divide is not None:
        logits = logits / logit_scale_divide
    if logit_softcapping is not None:
        logits = logit_softcapping * torch.tanh(logits / logit_softcapping)
    valid = t != ignore_index
    ce_sum = F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="sum", label_smoothing=label_smoothing)
    if z_loss_weight > 0.0:
        lse = torch.logsumexp(logits[valid], dim=-1)
        ce_sum = ce_sum + z_loss_weight * (lse * lse).sum()
    denom = float(n_items) if n_items is not None else max(1.0, float(valid.sum().item()))
    return ce_sum / denom

@pytest.mark.parametrize("shift_labels", [False, True])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("logit_softcapping", [None, 30.0])
@pytest.mark.parametrize("z_loss_weight", [0.0, 1e-4])
def test_chunked_ce_fwd_bwd_parity_all_features(
    shift_labels: bool,
    label_smoothing: float,
    logit_softcapping: float | None,
    z_loss_weight: float,
) -> None:
    torch.manual_seed(123)
    bsz, seq, d, vocab = 2, 11, 32, 97
    h_ref = torch.randn(bsz, seq, d, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    lm_ref = nn.Linear(d, vocab, bias=True)
    lm_chk = nn.Linear(d, vocab, bias=True)
    lm_chk.load_state_dict(lm_ref.state_dict())

    labels = torch.randint(0, vocab, (bsz, seq))
    labels[0, 3] = -100
    labels[1, -1] = -100
    n_items = torch.tensor(25.0)

    loss_ref = _reference_ce(
        h_ref,
        lm_ref.weight,
        lm_ref.bias,
        labels,
        shift_labels=shift_labels,
        n_items=25.0,
        label_smoothing=label_smoothing,
        logit_softcapping=logit_softcapping,
        logit_scale_multiply=1.5,
        logit_scale_divide=2.0,
        z_loss_weight=z_loss_weight,
    )
    loss_ref.backward()

    loss_chk = chunked_linear_cross_entropy(
        h_chk,
        lm_chk,
        labels,
        shift_labels=shift_labels,
        n_items=n_items,
        label_smoothing=label_smoothing,
        logit_softcapping=logit_softcapping,
        logit_scale_multiply=1.5,
        logit_scale_divide=2.0,
        z_loss_weight=z_loss_weight,
        chunk_size=5,
    )
    loss_chk.backward()

    assert abs(float(loss_ref.item()) - float(loss_chk.item())) < 1e-5
    assert float((h_ref.grad - h_chk.grad).abs().max().item()) < 1e-5
    assert float((lm_ref.weight.grad - lm_chk.weight.grad).abs().max().item()) < 1e-5
    assert float((lm_ref.bias.grad - lm_chk.bias.grad).abs().max().item()) < 1e-5

def test_chunked_ce_bf16_hidden_fp32_head_wrapped_fallback_and_fsdp2_hook() -> None:
    torch.manual_seed(77)
    h_bf16 = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    h_ref = h_bf16.detach().clone().requires_grad_(True)
    head_plain = nn.Linear(32, 64, bias=False)
    head_ref = nn.Linear(32, 64, bias=False)
    head_ref.load_state_dict(head_plain.state_dict())
    labels = torch.randint(0, 64, (2, 8))

    loss_ref = _reference_ce(h_ref.float(), head_ref.weight, None, labels, shift_labels=True)
    loss_ref.backward()
    loss_chk = chunked_linear_cross_entropy(h_bf16, head_plain, labels, shift_labels=True, target_mb=1.0)
    loss_chk.backward()
    assert abs(float(loss_ref.item()) - float(loss_chk.item())) < 1e-5
    assert float((head_ref.weight.grad - head_plain.weight.grad).abs().max().item()) < 1e-5

    # Wrapped/non-plain lm_head must route through forward() instead of reading `.weight` directly.
    events: list[str] = []

    class _WrappedHead(nn.Module):
        def __init__(self, inner: nn.Linear) -> None:
            super().__init__()
            self.inner = inner
            self.out_features = inner.out_features
            self.called = 0

        def unshard(self) -> None:
            events.append("unshard")

        def reshard(self) -> None:
            events.append("reshard")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.called += 1
            return self.inner(x.to(dtype=self.inner.weight.dtype))

    wrapped = _WrappedHead(nn.Linear(32, 64, bias=False))
    wrapped.inner.load_state_dict(head_ref.state_dict())
    h_w = h_bf16.detach().clone().requires_grad_(True)
    loss_w = chunked_linear_cross_entropy(h_w, wrapped, labels, shift_labels=True, chunk_size=4, fsdp2_unshard=True)
    loss_w.backward()
    assert wrapped.called > 0
    assert events == ["unshard", "reshard"]
    assert abs(float(loss_ref.item()) - float(loss_w.item())) < 1e-5
