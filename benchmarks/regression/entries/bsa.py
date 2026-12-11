# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BSA: block-sparse FMHA formal forward APIs (FP8 Q64 and BF16)."""

from ..entry import Entry

# Build: group bsa, DEEPKLOX_BSA=1 (default on CRI); builds both precisions.
_SCENARIOS = ["720P_5s", "720P_10s", "720P_15s", "720P_20s", "720P_25s", "720P_30s"]


def _sweep(precision, layout, cases, sparsities=None):
    argv = ["--precision", precision, "--tensor-layout", layout, "--index-mode", "route",
            "--cases", ",".join(cases), "--warmup", "2", "--iterations", "5"]
    return argv + (["--sparsities", sparsities] if sparsities else [])


ENTRIES = [
    Entry(
        name="bsa.sweep",
        group="bsa",
        module="benchmarks.bsa.sweep_bsa",
        tiers={
            "smoke": [
                _sweep("fp8", "hnd", ["720P_5s:1", "720P_5s:2"], "0.5,0.9"),
                _sweep("bf16", "hnd", ["720P_5s:1", "720P_5s:2"], "0.5,0.9"),
                _sweep("fp8", "nhd", ["720P_5s:1"], "0.5,0.9"),
            ],
            # One process per precision and shape (default sparsity grid), plus
            # NHD on the smallest shape.
            "full": [
                *[_sweep(p, "hnd", [f"{s}:{n}"])
                  for p in ("fp8", "bf16") for s in _SCENARIOS for n in (1, 2)],
                _sweep("fp8", "nhd", ["720P_5s:1"]),
                _sweep("bf16", "nhd", ["720P_5s:1"]),
            ],
        },
        timeout_s=3600,
    ),
]
