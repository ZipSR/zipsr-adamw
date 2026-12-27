# Copyright 2026 ZipSR-AdamW Authors. Licensed under the Apache License, Version 2.0.
"""Memory-efficient loss helpers for ZipSR-AdamW."""
from .chunked_ce import (
    ZipSRFSDP2LMHead,
    chunked_linear_cross_entropy,
    chunked_lm_head_cross_entropy,
    chunked_per_token_logps_and_entropy,
)
__all__ = [
    "ZipSRFSDP2LMHead",
    "chunked_linear_cross_entropy",
    "chunked_lm_head_cross_entropy",
    "chunked_per_token_logps_and_entropy",
]
