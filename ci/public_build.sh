#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

cd /workspace
export HOME=/tmp/deepklox-ci-home
export UV_CACHE_DIR=/tmp/deepklox-uv-cache
export UV_LINK_MODE=copy
export UV_INDEX_STRATEGY=unsafe-best-match
mkdir -p "${HOME}" dist
git config --global --add safe.directory /workspace

set +u
source /opt/intel/oneapi/setvars.sh
set -u

export VIRTUAL_ENV=/tmp/deepklox-ci-venv
if [[ -x /opt/python/cp314-cp314/bin/python ]]; then
    python_bin=/opt/python/cp314-cp314/bin/python
else
    python_bin=$(command -v python3.14)
fi
uv venv --python "${python_bin}" --system-site-packages "${VIRTUAL_ENV}"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"
uv pip install -r requirements.txt
source ci/ci_env.sh
rm -f dist/*.whl
echo 'ccache statistics before the wheel build:'
ccache -s
uv build --no-build-isolation --wheel -v
ccache -s
compgen -G 'dist/*.whl' >/dev/null
uv pip install --no-deps --force-reinstall dist/*.whl
(
    cd /tmp
    unset PYTHONPATH
    export PYTHONNOUSERSITE=1
    python -c '
from pathlib import Path
import sys

import deepklox
import deepklox._C
import pytest

for module in (deepklox, deepklox._C):
    path = Path(module.__file__).resolve()
    print(f"{module.__name__}: {path}", flush=True)
    if not path.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"{module.__name__} was not imported from the wheel environment")

raise SystemExit(pytest.main([
    "-q",
    "-p", "no:cacheprovider",
    "--import-mode=importlib",
    "/workspace/tests/test_moe_weights.py::TestPrepackMoeWeights::test_matches_prepack_b_kn",
]))
'
)