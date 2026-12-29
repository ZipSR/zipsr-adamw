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
"""Pure-CPU 7B device-vs-host memory budget accounting + 2-step `LayerPagedZipSR` smoke demo."""

from __future__ import annotations

import json

import torch
import torch.nn as nn

from zipsr_adamw import LayerPagedZipSR


def _estimate_7b_paged_gb(
    num_params: int = 7_000_000_000, *, weight_bpp: float = 2.0, state_bpp: float = 1.0625
) -> dict[str, float]:
    gib = float(1024**3)
    host_weights_gb = (num_params * weight_bpp) / gib
    host_states_gb = (num_params * state_bpp) / gib
    return {
        "host_weights_gb": host_weights_gb,
        "host_states_gb": host_states_gb,
        "host_total_gb": host_weights_gb + host_states_gb,
    }


def main() -> None:
    est_7b = _estimate_7b_paged_gb(7_000_000_000, weight_bpp=2.0, state_bpp=1.0625)

    torch.manual_seed(0)
    layer0 = nn.Linear(128, 128, bias=False)
    layer1 = nn.Linear(128, 128, bias=False)
    model = nn.Sequential(layer0, nn.SiLU(), layer1)
    paged_opt = LayerPagedZipSR(
        model,
        layers=[layer0, layer1],
        mode="bf16_sr_noeco",
        lr=1e-3,
        pin_memory=False,
        prefetch_depth=1,
        use_triton=False,
    )

    losses: list[float] = []
    for _ in range(2):
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        paged_opt.step()
        paged_opt.zero_grad(set_to_none=True)
        losses.append(round(float(loss.item()), 6))

    acct = paged_opt.report_host_vs_device_bytes()
    paged_opt.close()
    print(
        json.dumps(
            {
                "estimate_7b": {k: round(v, 3) for k, v in est_7b.items()},
                "smoke_2step_losses": losses,
                "smoke_accounting": acct,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
