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
"""Integration tests for trainer adapters and shipped example scripts."""

from __future__ import annotations

import ast
import subprocess
import sys

from tests.conftest import REPO_ROOT

def test_examples_rlvr_parse_cleanly() -> None:
    examples_dir = REPO_ROOT / "examples"
    assert examples_dir.is_dir()
    py_examples = sorted(examples_dir.glob("*.py"))
    assert py_examples, "Expected at least one example script under examples/"
    for ex in py_examples:
        ast.parse(ex.read_text(encoding="utf-8"), filename=ex.name)

def test_integrations_trainers_lazy_import_without_optional_frameworks() -> None:
    probe = (
        "import sys\n"
        "sys.path[:0] = [sys.argv[1]]\n"
        "for mod in ('axolotl', 'llamafactory', 'trl', 'transformers'):\n"
        "    sys.modules[mod] = None\n"
        "import zipsr_adamw.integrations as integ\n"
        "assert hasattr(integ, 'ZipSRTailSwitchCallback')\n"
        "assert hasattr(integ, 'ZipSRWeightSync')\n"
        "print('ADAPTER_LAZY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(REPO_ROOT / "src")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "ADAPTER_LAZY_OK" in proc.stdout
