# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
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
