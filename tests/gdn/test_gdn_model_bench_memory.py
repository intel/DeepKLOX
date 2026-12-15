# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The GDN model benchmark's memory estimate against what its rows allocate.

benchmarks/benchmark_model_gdn.py skips a row as SKIP_MEM when its estimate
(est_gib: every layer's buffers, one call's temporaries and, for a GDN-only
row, the q/k/v of every layer) exceeds --mem-fraction of device memory, and
reports the measured peak (peak_gib) of every row that ran. This runs the
script on a few shapes (prefill with the fused op and with the split ops,
prefill with a bf16 carried state, decode, and MTP) and holds every row that ran to bench_memory's bounds.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from deepklox import _C
from deepklox.gdn_interface import _prefill_backend
from ..utils import get_scope_params
from .bench_memory import check_estimates, run_bench

pytestmark = pytest.mark.skipif(
    not hasattr(_C, "chunk_gated_delta_rule"),
    reason="the benchmark's GDN cases need a deepklox build with the gdn kernel group",
)

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "benchmark_model_gdn.py"

# Per scenario, the script's arguments; "prefill_split" runs the two split ops
# with the L2 norm in either place.
FULL_SCOPE_PARAMS = {
    "prefill": ["--shape-set", "tp2", "--scenario", "prefill"],
    "prefill_split": [
        "--shape-set",
        "tp4",
        "--scenario",
        "prefill",
        "--prefill-op",
        "split",
        "--l2norm",
        "both",
        "--prefill-batch-sizes",
        "1,8",
        "--prefill-seq-lens",
        "4096",
    ],
    "prefill_carried": [
        "--shape-set",
        "tp2",
        "--scenario",
        "prefill",
        "--state-dtype",
        "bfloat16",
        "--prefill-initial-state",
    ],
    "decode": ["--shape-set", "tp4", "--scenario", "decode"],
    "mtp": [
        "--shape-set",
        "tp2",
        "--scenario",
        "decode",
        "--decode-batch-sizes",
        "10,256",
    ],
}
CI_SCOPE_PARAMS = {
    "prefill": [
        "--shape-set",
        "tp2",
        "--scenario",
        "prefill",
        "--layers",
        "2",
        "--prefill-seq-lens",
        "1024",
    ],
    "prefill_split": [
        "--shape-set",
        "tp4",
        "--scenario",
        "prefill",
        "--layers",
        "2",
        "--prefill-op",
        "split",
        "--l2norm",
        "both",
        "--prefill-seq-lens",
        "1024",
    ],
    "prefill_carried": [
        "--shape-set",
        "tp2",
        "--scenario",
        "prefill",
        "--layers",
        "2",
        "--state-dtype",
        "bfloat16",
        "--prefill-initial-state",
        "--prefill-seq-lens",
        "1024",
    ],
    "decode": [
        "--shape-set",
        "tp4",
        "--scenario",
        "decode",
        "--layers",
        "2",
        "--decode-batch-sizes",
        "1,64",
    ],
    "mtp": ["--shape-set", "tp2", "--scenario", "decode", "--layers", "2"],
}
_SCENARIOS = ("prefill", "prefill_split", "prefill_carried", "decode", "mtp")
_ARGV = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in _SCENARIOS
}


def _run_bench(tmp_path, scenario):
    # One profiled pass per case: only the memory columns are checked.
    argv = [*_ARGV[scenario], "--iters", "1"]
    return run_bench(_BENCH, argv, tmp_path, scenario)


@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_estimate_covers_and_tracks_the_peak(tmp_path, scenario):
    if _prefill_backend() != "xe3p":
        pytest.skip("the benchmark's fused prefill op and conv kernels run on Xe3p")
    rows = _run_bench(tmp_path, scenario)

    def name(r):
        return (
            f"{r['phase']} {r['op']} l2norm={r['l2norm']} B={r['batch_size']} "
            f"S={r['seq_len']} Hv={r['num_v_heads']}"
        )

    # Every call these shapes make is supported; only a small card skips one.
    bad = [
        f"{name(r)}: {r['status']} {r['note']}"
        for r in rows
        if r["status"] not in ("OK", "SKIP_MEM")
    ]
    assert not bad, bad
    ran = [r for r in rows if r["status"] == "OK"]
    if rows and not ran:
        pytest.skip(f"every {scenario} case is SKIP_MEM on this card")
    assert ran, f"no {scenario} case ran: {[r['status'] for r in rows]}"
    check_estimates(ran, name)
