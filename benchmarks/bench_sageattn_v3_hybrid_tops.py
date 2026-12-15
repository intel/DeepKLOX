#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""DeepKloX sageattn_v3_hybrid peak benchmark runner (CRI / XE3P).

Measures the end-to-end hybrid forward pass (Q/K/V MXFP4 quantization, V
MXFP8 E4M3, hybrid FMHA, and the BF16 crop) at the peak config:
    all-INT probability producer, 512-GRF, 512-row tiles.

The measurement times the public ``sageattn_v3_hybrid`` call on the XPU
(warmup + timed iterations, device-synchronized) -- the same path users run.

Gated shapes use the thresholds in GATES below; the script exits nonzero
when a gated run lands below its floor.
Rectangular shapes (--kv-seq-length) and shapes without a configured gate
are record-only unless --gate-topss is supplied.

Always run on a FREE device with:
    ZE_FLAT_DEVICE_HIERARCHY=FLAT
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu
    ZE_AFFINITY_MASK=<index>
(a contended device skews DeepKloX low).

Usage:
    python benchmarks/bench_sageattn_v3_hybrid_tops.py \
        --heads 40 --seq-length 76800 --head-dim 128 \
        --iterations 5 --warmup-iterations 5
"""

import argparse
import os

import torch

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time, bench_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time, bench_kwargs
from deepklox import sageattn_v3_hybrid
from deepklox.sageattn_interface import _HAS_V3_HYBRID, _is_cri


# Per-shape regression gates, keyed by (heads, seq_length, head_dim) with the
# default HND layout. Shapes without an entry are record-only.
# An explicit --gate-topss overrides the table.
GATES = {
    (40, 76800, 128): 460.0,
    (40, 75600, 128): 500.0,
    (32, 324000, 256): 365.0,
    (4, 324000, 256): 365.0,
    (1, 324000, 256): 365.0,
    (32, 614400, 256): 380.0,
    (4, 614400, 256): 380.0,
    (1, 614400, 256): 385.0,
}


def _check_env():
    """Return None if runnable, else the reason."""
    if not torch.xpu.is_available():
        return "XPU not available"
    if not _is_cri():
        pp = torch.xpu.get_device_properties(0)
        return (
            f"sageattn_v3_hybrid requires an Intel CRI (Xe3P) device; "
            f"detected: {pp.name}"
        )
    if not _HAS_V3_HYBRID:
        return (
            "sageattn_v3_hybrid not built. Rebuild with:\n"
            "  DEEPKLOX_ENABLED_KERNELS=sageattn \\\n"
            "  DEEPKLOX_SAGEATTN_V3_HYBRID=1 ./build.sh\n"
            "(and DEEPKLOX_SAGEATTN_V1=0/V2=0/V3=0 to isolate this variant)"
        )
    return None


def _record(case, ms, status="OK", **extra):
    """Hand one finished case to the regression harness (no-op outside it)."""
    reporter.record(
        case, None if ms is None else ms * 1000.0, metric="e2e", status=status, **extra
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--seq-length", type=int, default=76800)
    parser.add_argument(
        "--kv-seq-length",
        type=int,
        default=None,
        help="K/V length (defaults to Q length)",
    )
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--hmt",
        dest="hmt",
        action="store_true",
        default=False,
        help="enable Q/K Hadamard rotation (D=128 only; default: False)",
    )
    parser.add_argument(
        "--no-hmt",
        dest="hmt",
        action="store_false",
        help="disable Q/K Hadamard rotation",
    )
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument(
        "--gate-topss",
        type=float,
        default=None,
        help="end-to-end TOPS gate override (default: per-shape table; "
        "record-only when the shape has no recorded reference)",
    )
    parser.add_argument(
        "--tensor-layout",
        choices=("hnd", "nhd"),
        default="hnd",
        help="HND = [B,H,S,D] (native); NHD = [B,S,H,D] (zero-copy strided read)",
    )
    args = parser.parse_args()

    if args.head_dim not in (128, 256):
        raise SystemExit("--head-dim must be 128 or 256")
    if args.hmt and args.head_dim != 128:
        args.hmt = False
    if args.iterations <= 0 or args.warmup_iterations < 0:
        raise SystemExit("require --iterations > 0 and --warmup-iterations >= 0")

    skv = args.kv_seq_length if args.kv_seq_length is not None else args.seq_length
    layout = args.tensor_layout.upper()
    case = (
        f"B1_H{args.heads}_Sq{args.seq_length}_Skv{skv}_D{args.head_dim}"
        f"_{layout}_hmt{int(args.hmt)}_bf16"
    )
    reason = _check_env()
    if reason is not None:
        if reporter.enabled():
            _record(case, None, "UNSUPPORTED", note=reason.splitlines()[0])
            print(reason)
            return
        raise SystemExit(reason)

    device = torch.device("xpu:0")
    props = torch.xpu.get_device_properties(0)
    print(f"Device: {props.name}")
    print(f"CRI:    {_is_cri()}")
    print(
        "Env:    ZE_FLAT_DEVICE_HIERARCHY={s}, ONEAPI_DEVICE_SELECTOR={t}, "
        "ZE_AFFINITY_MASK={u}".format(
            s=os.environ.get("ZE_FLAT_DEVICE_HIERARCHY", "<unset>"),
            t=os.environ.get("ONEAPI_DEVICE_SELECTOR", "<unset>"),
            u=os.environ.get("ZE_AFFINITY_MASK", "<unset>"),
        )
    )

    (h,) = (args.heads,)
    s, d = args.seq_length, args.head_dim
    batch = 1
    if skv <= 0:
        raise SystemExit("require --kv-seq-length > 0")
    total_flops = 4 * batch * h * s * skv * d

    # The layout flag describes the SHAPE order as well as the pitches, so an
    # NHD run really passes [B,S,H,D] tensors (packed) and gets [B,S,H,D] back.
    shape = (batch, h, s, d) if layout == "HND" else (batch, s, h, d)
    q = torch.randn(*shape, dtype=torch.bfloat16, device=device)
    kv_shape = (batch, h, skv, d) if layout == "HND" else (batch, skv, h, d)
    k = torch.randn(*kv_shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(*kv_shape, dtype=torch.bfloat16, device=device)

    try:
        times_ms = bench_gpu_time(
            lambda: sageattn_v3_hybrid(q, k, v, tensor_layout=layout, hmt=args.hmt),
            **bench_kwargs(
                argparse.Namespace(warmup=args.warmup_iterations, iters=args.iterations)
            ),
        )
        ms = sum(times_ms) / len(times_ms)
    except torch.OutOfMemoryError:
        _record(case, None, "OOM")
        if reporter.enabled():
            return
        raise

    e2e_topss = total_flops / (ms / 1000.0) / 1e12
    _record(case, ms, tops=e2e_topss)
    print(
        f"B={batch} H={h} Sq={s} Skv={skv} D={d} layout={layout} hmt={args.hmt}  |  "
        f"end-to-end {ms:.2f} ms ({e2e_topss:.3f} TOPS)"
    )

    gate = args.gate_topss
    if gate is None:
        gate = GATES.get((h, s, d)) if layout == "HND" and s == skv else None
    if gate is None:
        print("Gate: no recorded reference for this shape -> RECORDED (ungated)")
    else:
        gate_ok = e2e_topss > gate
        print(
            f"Gate: end-to-end > {gate:.0f} TOPS -> "
            f"{'PASS' if gate_ok else 'FAIL (see docs/sageattn_v3.md)'}"
        )
        if not gate_ok and not reporter.enabled():  # the harness compares, not gates
            raise SystemExit(1)


if __name__ == "__main__":
    main()
