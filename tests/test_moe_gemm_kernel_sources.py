# Copyright (c) 2026, Intel Corporation.
# SPDX-License-Identifier: BSD-3-Clause
"""The MoE grouped-GEMM application layer lives in
csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm, deepklox's own copy of the
sycl-tla applications/moe_grouped_gemm/. The sycl-tla submodule may still
ships its frozen copy under the same include prefix, and its applications/ and
tools/util/include directories stay on the include path, so an old-style
include would compile against the stale submodule copy. This test rejects
such includes."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

SUBMODULE_INCLUDE = re.compile(r'#include "moe_grouped_gemm/')


def _sources():
    for root in ("csrc",):
        for path in (REPO_ROOT / root).rglob("*"):
            if path.suffix in (".h", ".hpp", ".cpp"):
                yield path


@pytest.mark.skipif(
    not (REPO_ROOT / "csrc").is_dir(), reason="needs a source checkout"
)
def test_no_moe_grouped_gemm_includes_from_the_submodule():
    hits = [
        f"{path.relative_to(REPO_ROOT)}:{n}: {line.strip()}"
        for path in _sources()
        for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
        if SUBMODULE_INCLUDE.search(line)
    ]
    assert not hits, "includes of the frozen submodule copy:\n" + "\n".join(hits)
