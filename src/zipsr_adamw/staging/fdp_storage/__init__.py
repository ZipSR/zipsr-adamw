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
"""Quarantined Linux `io_uring` + NVMe FDP async DCP storage backend."""

from __future__ import annotations

from ...core.runtime_hooks import register_dcp_storage_backend
from .dcp_fdp_reader import ZipSRFDPStorageReader, ZipSRIOUringFDPStorageReader
from .dcp_fdp_writer import (
    ZipSRFDPStorageWriter,
    ZipSRIOUringFDPStorageWriter,
    ZSlabLocator,
    classify_dcp_fqn,
)
from .iouring_fdp import validate_io_alignment

register_dcp_storage_backend(
    "iouring_fdp",
    writer_cls=ZipSRIOUringFDPStorageWriter,
    reader_cls=ZipSRIOUringFDPStorageReader,
    validate_io_alignment=validate_io_alignment,
)

__all__ = [
    "ZSlabLocator",
    "ZipSRFDPStorageReader",
    "ZipSRFDPStorageWriter",
    "ZipSRIOUringFDPStorageReader",
    "ZipSRIOUringFDPStorageWriter",
    "classify_dcp_fqn",
]
