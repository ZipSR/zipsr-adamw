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
"""Shared pure-stdlib repository path helpers for the test suite."""

from __future__ import annotations

import sys
from pathlib import Path

def repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (default: this file) to locate the directory with `pyproject.toml`."""
    cur = (start or Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError(f"Could not locate repository root (pyproject.toml) above {cur}")

REPO_ROOT: Path = repo_root()
SRC_ROOT: Path = REPO_ROOT / "src" / "zipsr_adamw"

TOOLS_CALC_ROOT: Path = REPO_ROOT / "tools" / "zipsr_calc"
if str(TOOLS_CALC_ROOT) not in sys.path:
    sys.path[:0] = [str(TOOLS_CALC_ROOT)]


def require_optional_module(mod_name: str, reason: str | None = None):
    """Centralized optional dependency skip helper (single importorskip/skip seam)."""
    import importlib
    import pytest

    try:
        return importlib.import_module(mod_name)
    except Exception:
        pytest.skip(reason or f"{mod_name} unavailable")


def require_triton_cond(ok: bool, reason: str) -> None:
    """Centralized Triton availability / backend skip guard."""
    import pytest

    if not ok:
        pytest.skip(reason)
