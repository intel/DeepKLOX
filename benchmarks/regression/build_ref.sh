#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Build a git ref of deepklox into a private site dir for the harness.
#
#   benchmarks/regression/build_ref.sh <ref> <dir> [kernel groups]
#
# Checks <ref> out in its own worktree <dir>/src, builds the wheel the way CI
# does (ci/ci_env.sh flags) and installs it into <dir>/site: pass that as
# --lib / --base-lib / --pr-lib. Run it in the Python env with the XPU torch.
# Groups default to all; pass e.g. "gdn" to build only what you bench.
# MAX_JOBS in the environment caps the build's parallelism.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
ref=$1
dir=$(mkdir -p "$2" && cd "$2" && pwd)
groups=${3:-}
python=${PYTHON:-python}

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
if [[ -d "$dir/src" ]]; then
    git -C "$dir/src" checkout -q --detach "$ref"
else
    git -C "$repo" worktree add -q --detach "$dir/src" "$ref"
fi
git -C "$dir/src" submodule update -q --init --recursive

rm -rf "$dir/dist" "$dir/site"
(
    cd "$dir/src"
    export XPU_BUILD_WITH_XE3P=1
    export CPATH=$dir/src/csrc/compat/mkl_shim${CPATH:+:$CPATH}
    if [[ -n "$groups" ]]; then export DEEPKLOX_ENABLED_KERNELS=$groups; fi
    "$python" -m pip wheel -v --no-build-isolation --no-deps -w "$dir/dist" . \
        > "$dir/build.log" 2>&1 || { tail -n 20 "$dir/build.log"; exit 1; }
)
# --no-index: the wheel is local; an index in pip.conf can stall on a login prompt.
"$python" -m pip install -q --no-index --no-deps --target "$dir/site" "$dir"/dist/*.whl < /dev/null
echo "BUILT $(git -C "$dir/src" rev-parse --short HEAD) -> $dir/site"
