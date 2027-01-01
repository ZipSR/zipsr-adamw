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
"""LlamaFactory 0.9.5 / HF `Trainer` optimizer hook for `zipsr_adamw`.

Upstream note (LlamaFactory 0.9.5, Python >= 3.11):
- Authoritative custom optimizer entry point is
  `src/llamafactory/train/trainer_utils.py::create_custom_optimizer(model, training_args, finetuning_args)`.
- Legacy `src/llamafactory/v1/plugins/trainer_plugins/optimizer.py` was removed upstream (HTTP 404).
- Existing exports (`ZipSRTrainerMixin`, `build_llamafactory_zipsr_optimizer`,
  `register_llamafactory_v1_plugin`) are preserved unchanged for backward compatibility.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from zipsr_adamw.integrations import (
    ZipSRTrainerMixin,
    build_llamafactory_zipsr_optimizer,
    register_llamafactory_v1_plugin,
)
from zipsr_adamw.optim import ZipSRAdamW


def create_llamafactory_custom_optimizer(
    model: nn.Module,
    training_args: Any,
    finetuning_args: Any = None,
    **kwargs: Any,
) -> ZipSRAdamW:
    """Drop-in hook matching `llamafactory.train.trainer_utils.create_custom_optimizer`."""
    overrides = dict(kwargs)
    if finetuning_args is not None:
        stage_lr = getattr(finetuning_args, "additional_target_lr", None)
        if stage_lr is not None and "lr" not in overrides:
            overrides["lr"] = float(stage_lr)
    return build_llamafactory_zipsr_optimizer(model, training_args, **overrides)


__all__ = [
    "ZipSRTrainerMixin",
    "build_llamafactory_zipsr_optimizer",
    "create_llamafactory_custom_optimizer",
    "register_llamafactory_v1_plugin",
]
