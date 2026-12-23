# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The GDN benchmark's memory estimate against what its cases allocate.

benchmarks/benchmark_op_gdn.py skips a case as SKIP_MEM when its
estimate (est_gib) exceeds --mem-fraction of device memory, and reports the
measured peak (peak_gib) of every case that ran. An estimate below the peak
lets a case run out of memory; one far above it skips shapes that fit, as the
FLA-era prefill formula did on Xe3p. This runs the script on a
small grid (prefill conv / gdn / layer with their checks, decode, MTP and verify) and
holds every row that ran to peak <= est <= _MAX_RATIO * peak + _SLACK_GIB.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

import deepklox
from deepklox import _C
from deepklox.gdn_interface import _prefill_backend
from ..utils import get_scope_params

needs_gdn_kernels = pytest.mark.skipif(
    not hasattr(_C, "chunk_gated_delta_rule"),
    reason="the benchmark's GDN cases need a deepklox build with the gdn kernel group",
)

_BENCH = Path(__file__).resolve().parents[2] / "benchmarks" / "benchmark_op_gdn.py"
# The script puts its source tree first on sys.path, whose deepklox has no _C
# in a wheel install: import deepklox first, where this test found it.
_LAUNCH = (
    "import runpy, sys; import deepklox; sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)
# How far an estimate may sit above the measured peak: a ratio for the large
# cases a false SKIP_MEM would hit, plus slack for the small ones, where the
# cache step's buffer and the check temporaries' bounds dominate.
_MAX_RATIO = 1.15
_SLACK_GIB = 0.5

# Per scenario, the script's arguments. conv/gdn MTP rows exist only outside --sweep;
# prefill_conv_norm normalizes q/k outside the GDN kernel (--l2norm conv),
# whose fp32 temporaries are the GDN-only case's peak; decode_fp32_state and
# mtp_conv run the conv on a float32 conv-state pool (mtp_conv: the
# speculative update on its widened state). The CI prefill shapes
# fit one check piece of the default size: a small one splits their checks in
# windows, as the large shapes' are.
FULL_SCOPE_PARAMS = {
    "prefill": [
        "--sweep",
        "--scenario",
        "prefill",
        "--prefill-batch-sizes",
        "2,8",
        "--prefill-seq-lens",
        "1024,4096",
        "--num-v-heads",
        "32,128",
    ],
    "prefill_conv_norm": [
        "--sweep",
        "--scenario",
        "prefill",
        "--ops",
        "conv,gdn",
        "--l2norm",
        "conv",
        "--prefill-batch-sizes",
        "2,8",
        "--prefill-seq-lens",
        "1024,4096",
        "--num-v-heads",
        "32,128",
    ],
    "decode": [
        "--sweep",
        "--scenario",
        "decode",
        "--decode-batch-sizes",
        "1,64,1024",
        "--num-v-heads",
        "32,128",
    ],
    "mtp": [
        "--scenario",
        "decode",
        "--ops",
        "gdn",
        "--decode-num-seqs",
        "256",
        "--decode-tokens",
        "4",
        "--HV",
        "128",
    ],
    "decode_fp32_state": [
        "--sweep",
        "--scenario",
        "decode",
        "--ops",
        "conv,layer",
        "--decode-batch-sizes",
        "1,64,1024",
        "--num-v-heads",
        "32,128",
        "--conv-state-dtype",
        "float32",
    ],
    "verify": [
        "--scenario",
        "decode",
        "--ops",
        "verify",
        "--decode-num-seqs",
        "256",
        "--decode-tokens",
        "4",
        "--HV",
        "128",
    ],
    "mtp_conv": [
        "--scenario",
        "decode",
        "--ops",
        "conv",
        "--decode-num-seqs",
        "256",
        "--decode-tokens",
        "4",
        "--HV",
        "128",
        "--conv-state-dtype",
        "float32",
    ],
    # vLLM's prefill call: no host offsets, and a conv history read through a
    # slot table (the conv check keeps a copy of the pool).
    "prefill_vllm_call": [
        "--sweep",
        "--scenario",
        "prefill",
        "--no-host-offsets",
        "--conv-history",
        "--prefill-batch-sizes",
        "2,8",
        "--prefill-seq-lens",
        "4,1024,4096",
        "--num-v-heads",
        "32,128",
    ],
    # --state-dtype: a bf16 state halves the op's state tensors but not the
    # fp32 h0 the cases start from.
    "state_dtype": ["float32", "bfloat16"],
}
CI_SCOPE_PARAMS = {
    "prefill": [
        "--sweep",
        "--scenario",
        "prefill",
        "--prefill-batch-sizes",
        "2",
        "--prefill-seq-lens",
        "1024",
        "--num-v-heads",
        "32",
        "--check-piece-mb",
        "8",
    ],
    "prefill_conv_norm": [
        "--sweep",
        "--scenario",
        "prefill",
        "--ops",
        "conv,gdn",
        "--l2norm",
        "conv",
        "--prefill-batch-sizes",
        "2",
        "--prefill-seq-lens",
        "1024",
        "--num-v-heads",
        "32",
        "--check-piece-mb",
        "8",
    ],
    "decode": [
        "--sweep",
        "--scenario",
        "decode",
        "--decode-batch-sizes",
        "1,64",
        "--num-v-heads",
        "32",
    ],
    "mtp": [
        "--scenario",
        "decode",
        "--ops",
        "gdn",
        "--decode-num-seqs",
        "16",
        "--decode-tokens",
        "4",
        "--HV",
        "32",
    ],
    "decode_fp32_state": [
        "--sweep",
        "--scenario",
        "decode",
        "--ops",
        "conv,layer",
        "--decode-batch-sizes",
        "1,64",
        "--num-v-heads",
        "32",
        "--conv-state-dtype",
        "float32",
    ],
    "verify": [
        "--scenario",
        "decode",
        "--ops",
        "verify",
        "--decode-num-seqs",
        "16",
        "--decode-tokens",
        "4",
        "--HV",
        "32",
    ],
    "mtp_conv": [
        "--scenario",
        "decode",
        "--ops",
        "conv",
        "--decode-num-seqs",
        "16",
        "--decode-tokens",
        "4",
        "--HV",
        "32",
        "--conv-state-dtype",
        "float32",
    ],
    "prefill_vllm_call": [
        "--sweep",
        "--scenario",
        "prefill",
        "--no-host-offsets",
        "--conv-history",
        "--prefill-batch-sizes",
        "2",
        "--prefill-seq-lens",
        "4,1024",
        "--num-v-heads",
        "32",
        "--check-piece-mb",
        "8",
    ],
    "state_dtype": ["float32"],
}
_SCENARIOS = [name for name in FULL_SCOPE_PARAMS if name != "state_dtype"]
_ARGV = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in _SCENARIOS
}

_STATE_DTYPES = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "state_dtype")


def _run_bench(tmp_path, scenario, state_dtype):
    out = tmp_path / f"{scenario}-{state_dtype}.csv"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(deepklox.__file__).resolve().parents[1])]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    # One profiled call per case: only the memory columns are checked.
    cmd = [
        sys.executable,
        "-P",
        "-c",
        _LAUNCH,
        str(_BENCH),
        *_ARGV[scenario],
        "--state-dtype",
        state_dtype,
        "--iters",
        "1",
        "--csv",
        str(out),
    ]
    subprocess.run(cmd, check=True, env=env, timeout=1200)
    with open(out, newline="") as f:
        return list(csv.DictReader(f))


@needs_gdn_kernels
@pytest.mark.parametrize("state_dtype", _STATE_DTYPES)
@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_estimate_covers_and_tracks_the_peak(tmp_path, scenario, state_dtype):
    if _prefill_backend() != "xe3p":
        pytest.skip("the benchmark's GDN cases run on Xe3p")
    rows = _run_bench(tmp_path, scenario, state_dtype)
    ran = [r for r in rows if r.get("peak_gib")]
    assert ran, f"no {scenario} case ran: {[r['status'] for r in rows]}"
    if "--conv-state-dtype" in _ARGV[scenario]:
        # Xe3p serves every float32-pool shape here: a decline (UNSUPPORTED) is a regression.
        assert len(ran) == len(rows), (
            f"{scenario}: {[(r['op'], r['status']) for r in rows]}"
        )
    for r in ran:
        name = (
            f"{r['phase']} {r['op']} B={r['batch_size']} S={r['seq_len']} "
            f"Hv={r['num_v_heads']} state={state_dtype}"
        )
        assert r["status"] != "OOM", (
            f"{name}: out of memory at an estimate of {r['est_gib']} GiB"
        )
        peak, est = float(r["peak_gib"]), float(r["est_gib"])
        assert peak <= est, (
            f"{name}: peak {peak:.3f} GiB above the estimate {est:.3f} GiB"
        )
        assert est <= _MAX_RATIO * peak + _SLACK_GIB, (
            f"{name}: estimate {est:.3f} GiB above {_MAX_RATIO} x the peak {peak:.3f} GiB "
            f"+ {_SLACK_GIB} GiB"
        )


def _conv_check_live_bytes(B, T, shape, x_dtype):
    """Live bytes at check_decode_conv's fp32 history rounding for a float32
    conv-state pool, as conv_ref allocates it: x, the two weight copies and the
    pool, then the fp32 initial state st0, the fp32 history (one column more)
    and the x_dtype temporary of the rounded taps."""
    import torch

    e = torch.finfo(x_dtype).bits // 8
    cols = shape.W - 2 + T
    persistent = (B * T + 2 * shape.W) * shape.dim * e + B * cols * shape.dim * 4
    st0 = B * cols * shape.dim * 4
    hist = st0 + B * shape.dim * 4
    temp = B * (shape.W - 1) * shape.dim * e
    return persistent + st0 + hist + temp


def test_decode_conv_estimate_covers_the_history_rounding():
    """The estimate of a decode conv check on a float32 pool includes the
    history-rounding temporary (W = 8, B = 1024, one-MiB check pieces: the
    peak exceeded the estimate without it). CPU only."""
    import torch

    saved_path = list(sys.path)
    sys.path.insert(0, str(_BENCH.parent))
    try:
        import benchmark_op_gdn as bench
    finally:
        sys.path[:] = saved_path
    shape = bench.Shape(H=16, HV=128, K=128, V=128, W=8)
    B, T = 1024, 1
    est = bench.decode_mem_bytes(
        B,
        T,
        shape,
        torch.bfloat16,
        "conv",
        True,
        piece=1 << 20,
        conv_state_dtype=torch.float32,
    )
    live = _conv_check_live_bytes(B, T, shape, torch.bfloat16)
    assert est >= live, f"estimate {est >> 20} MiB below the {live >> 20} MiB peak"
