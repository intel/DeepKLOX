# Copyright (c) 2026, Intel Corporation.
# SPDX-License-Identifier: BSD-3-Clause
"""The GDN and causal conv1d kernels live in csrc/gdn/kernels and
csrc/causal_conv1d/kernels. The sycl-tla submodule may still ships its
frozen copies under the same file names, and its applications/ and
tools/util/include directories stay on the include path, so an old-style
include would compile against the stale copy. This test rejects such includes."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

SUBMODULE_INCLUDE = re.compile(
    r'#include "((gdn_attention|gdn_decode)/'
    r"|causal_conv1d/causal_conv1d(_launch|_kernels|_core|_testbed|_reference)?\.hpp"
    r'|cutlass/util/reference/host/xe35_gdn_)'
)


def _sources():
    for root in ("csrc",):
        for path in (REPO_ROOT / root).rglob("*"):
            if path.suffix in (".h", ".hpp", ".cpp"):
                yield path


@pytest.mark.skipif(
    not (REPO_ROOT / "csrc").is_dir(), reason="needs a source checkout"
)
def test_no_gdn_includes_from_the_submodule():
    hits = [
        f"{path.relative_to(REPO_ROOT)}:{n}: {line.strip()}"
        for path in _sources()
        for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
        if SUBMODULE_INCLUDE.search(line)
    ]
    assert not hits, "includes of the frozen submodule copies:\n" + "\n".join(hits)
