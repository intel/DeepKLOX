# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SageAttention: V2 (default on CRI), V3 pure MXFP4, V3 hybrid, phhybrid."""

from ..entry import Entry

# Wan-style video DiT: 40 heads, D=128; 75600 tokens = 720p self-attention,
# 9450 = the text/cross KV length used by the v3 docs.
_DiT = ["--heads", "40", "--seq-length", "75600"]
_QUICK = ["--iterations", "5", "--warmup-iterations", "2"]

# 720p rectangular sweep (Sq, Skv), as in bench_sageattn_v3_tops.BSA_RECTANGULAR_SWEEP.
_RECT = [
    ("29696", "30080"), ("59520", "60160"), ("117120", "117824"),
    ("234240", "235712"), ("174720", "175552"), ("349440", "351168"),
    ("232320", "233280"), ("464640", "466560"), ("289920", "290944"),
    ("579840", "581952"), ("347520", "348672"), ("695040", "697408"),
]

ENTRIES = [
    # Build: group sageattn, DEEPKLOX_SAGEATTN_V2=1 (default); CRI. Calls
    # sageattn() with precision "auto", i.e. the V2 MXFP8 path on CRI.
    Entry(
        name="sageattn.v2",
        group="sageattn",
        module="benchmarks.bench_sageattn_tops",
        tiers={
            "smoke": [
                ["--batch", "1", "--heads", "40", "40", "--seqlen", "75600", "75600",
                 "--dim", "128"],
                ["--batch", "1", "--heads", "40", "40", "--seqlen", "75600", "9450",
                 "--dim", "128"],
            ],
            "full": [[]],  # DEFAULT_CONFIGS
        },
    ),
    # Build: group sageattn, DEEPKLOX_SAGEATTN_V3=1 (default on CRI).
    Entry(
        name="sageattn.v3",
        group="sageattn",
        module="benchmarks.bench_sageattn_v3_tops",
        tiers={
            "smoke": [
                [*_DiT, "--tensor-layout", "nhd", "--iterations", "5"],
                [*_DiT, "--kv-seq-length", "9450", "--tensor-layout", "nhd", "--iterations", "5"],
            ],
            # One process per shape keeps each under a task-manager slice.
            "full": [
                ["--heads", "40", "--seq-length", "76800", "--tensor-layout", "nhd",
                 "--iterations", "5"],
                [*_DiT, "--tensor-layout", "hnd", "--iterations", "5"],
                *[["--heads", "40", "--seq-length", q, "--kv-seq-length", kv,
                   "--tensor-layout", "nhd", "--iterations", "5"] for q, kv in _RECT],
            ],
        },
        timeout_s=3600,
    ),
    # Build: group sageattn, DEEPKLOX_SAGEATTN_V3_HYBRID=1 (default on).
    Entry(
        name="sageattn.v3_hybrid",
        group="sageattn",
        module="benchmarks.bench_sageattn_v3_hybrid_tops",
        tiers={
            "smoke": [
                [*_DiT, *_QUICK],
                [*_DiT, "--kv-seq-length", "9450", *_QUICK],
            ],
            "full": [
                ["--heads", "40", "--seq-length", "76800", *_QUICK],
                [*_DiT, "--tensor-layout", "nhd", *_QUICK],
                [*_DiT, "--hmt", *_QUICK],
                *[["--heads", h, "--seq-length", s, "--head-dim", "256", *_QUICK]
                  for h in ("32", "4", "1") for s in ("324000", "614400")],
                *[["--heads", "40", "--seq-length", q, "--kv-seq-length", kv, *_QUICK]
                  for q, kv in _RECT],
            ],
        },
        timeout_s=3600,
    ),
    # Build: group sageattn, DEEPKLOX_SAGEATTN_PHYBRID=1 (off by default); the
    # v3_pure / v3_hybrid main-head methods also need SAGEATTN_V3 / _V3_HYBRID.
    Entry(
        name="sageattn.phhybrid",
        group="sageattn",
        module="benchmarks.bench_sageattn_phhybrid",
        tiers={
            "smoke": [["--heads", "40", "--seq-length", "75600", "--main-head-method", "fp8"]],
            "full": [
                ["--heads", "40", "--seq-length", "75600", "--main-head-method", m,
                 "--tensor-layout", lay, "--outlier-heads", o]
                for m in ("fp8", "v3_pure", "v3_hybrid")
                for lay in ("HND", "NHD")
                for o in ("1", "4")
            ],
        },
        timeout_s=3600,
    ),
]
