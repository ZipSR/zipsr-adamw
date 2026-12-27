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
"""Zero-mock runtime guard asserting that hot paths never call `torch.Tensor.item()`."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch

@contextlib.contextmanager
def forbid_tensor_item(message: str = "unexpected .item() host sync") -> Iterator[None]:
    """Fail immediately if any code inside the block invokes `torch.Tensor.item()`."""
    orig_item = torch.Tensor.item

    def _guard(_self: Any) -> Any:
        raise AssertionError(message)

    torch.Tensor.item = _guard  # type: ignore[method-assign]
    try:
        yield
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
