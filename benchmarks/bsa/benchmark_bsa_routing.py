# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark FP8 BSA routing, cached-route attention and end-to-end latency.

Run from the repository root with
``python -m benchmarks.bsa.benchmark_bsa_routing``. Select the native routing
implementation with ``--routing-policy optimized`` (default) or
``--routing-policy legacy``.
"""

import argparse
import csv
import gc
import math
import os
import statistics
import time
from pathlib import Path

import torch

from benchmarks.bsa.sweep_bsa import (
    HEAD_DIM,
    HEADS,
    SHAPES,
    _cases,
    _random_tensor,
    _sparsities,
)
from deepklox import _C, bsa_attention
from deepklox.bsa_interface import (
    _attention_sage_prepared,
    _prepare_sage_qrow_k16,
)

INPUT_SETS = 2


def parse_args(argv=None):
    # allow_abbrev=False: with abbreviation enabled, any prefix of a long
    # option is accepted, so a command line still carrying the removed
    # `--no-...` spelling would silently keep running instead of failing.
    parser = argparse.ArgumentParser(
        description="Benchmark FP8 BSA routing and end-to-end latency.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--tensor-layout", choices=("hnd", "nhd", "all"), default="all"
    )
    parser.add_argument(
        "--cases", type=_cases,
        default=tuple(
            (scenario, pair)
            for scenario, pair, _, _ in SHAPES
            if scenario in ("720P_5s", "720P_15s", "720P_30s")
        ),
        help=(
            "comma-separated SCENARIO:PAIR entries or all "
            "(default: both pairs of 720P_5s, 720P_15s, 720P_30s)"
        ),
    )
    parser.add_argument(
        "--sparsities", type=_sparsities, default=_sparsities("0.5,0.9,0.95")
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=21)
    parser.add_argument(
        "--skip-without-route", action="store_true",
        help="skip cached-route attention timing and metadata precomputation",
    )
    parser.add_argument(
        "--skip-e2e", action="store_true",
        help="skip routed end-to-end warmup and timing",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).with_name("bsa_routing_fp8_results.csv"),
    )
    parser.add_argument(
        "--routing-policy", choices=("optimized", "legacy"), default="optimized",
        help=(
            "routing implementation to benchmark (default: optimized radix "
            "router; legacy is the ATen pooling/scoring/top-k router)"
        ),
    )
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iterations <= 0:
        parser.error("--warmup must be non-negative and --iterations positive")
    if args.cases is not None:
        unknown = set(args.cases) - {(shape[0], shape[1]) for shape in SHAPES}
        if unknown:
            parser.error(f"unknown cases: {sorted(unknown)}")
    return args


def routing_policy_to_flag(policy):
    return policy == "optimized"


def _latency_stats(samples):
    p90 = sorted(samples)[math.ceil(0.9 * len(samples)) - 1]
    return statistics.median(samples), p90


def bench(fn, input_count, warmup, iterations):
    for i in range(warmup):
        output = fn(i % input_count)
        torch.xpu.synchronize()
        del output

    samples = []
    for i in range(iterations):
        torch.xpu.synchronize()
        start = time.perf_counter()
        output = fn(i % input_count)
        torch.xpu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
        del output
    return _latency_stats(samples)


def measure(
    inputs, layout, sparsity, warmup, iterations, *,
    skip_without_route=False, skip_e2e=False, route_optimized=True,
):
    def route(i):
        q, k, _ = inputs[i]
        return _C.bsa64_routing(q, k, layout == "NHD", sparsity, route_optimized)

    metadata = [] if skip_without_route else [route(i) for i in range(len(inputs))]

    def without_route(i):
        q, k, v = inputs[i]
        counts, indices = metadata[i]
        prepared = _prepare_sage_qrow_k16(q, k, v, counts, indices, layout)
        return _attention_sage_prepared(prepared, optimize_runs=True)

    def end_to_end(i):
        return bsa_attention(
            *inputs[i], tensor_layout=layout,
            sparsity=sparsity, precision="fp8",
            optimize_runs=True, route_optimized=route_optimized,
        )

    results = {}
    for name, fn in (
        ("route", route),
        ("without_route", without_route),
        ("e2e", end_to_end),
    ):
        if skip_without_route and name == "without_route":
            continue
        if skip_e2e and name == "e2e":
            continue
        median, p90 = bench(fn, len(inputs), warmup, iterations)
        results[f"{name}_ms"] = median
        results[f"{name}_p90_ms"] = p90
    if not skip_e2e:
        results["route_e2e_pct"] = 100 * results["route_ms"] / results["e2e_ms"]
    return results


def main():
    args = parse_args()
    policy = args.routing_policy
    route_optimized = routing_policy_to_flag(policy)
    if not hasattr(_C, "bsa64_routing"):
        raise SystemExit(
            "Missing BSA64 routing extension: rebuild with "
            "DEEPKLOX_ENABLED_KERNELS=bsa DEEPKLOX_BSA=1 "
            "DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY=0."
        )
    print(f"Routing extension={_C.__file__}", flush=True)
    print(f"Routing policy request={policy}", flush=True)
    print(f"ZE_AFFINITY_MASK={os.environ.get('ZE_AFFINITY_MASK', 'unset')}", flush=True)
    layouts = ("hnd", "nhd") if args.tensor_layout == "all" else (args.tensor_layout,)
    selected_shapes = [
        (shape_index, shape)
        for shape_index, shape in enumerate(SHAPES)
        if args.cases is None or (shape[0], shape[1]) in args.cases
    ]
    total = len(selected_shapes) * len(layouts) * len(args.sparsities)
    torch.xpu.set_device(0)
    print(torch.__version__, torch.xpu.get_device_name(0), flush=True)
    print(
        f"FP8: {total} cases, H={HEADS}, D={HEAD_DIM}, "
        f"warmup={args.warmup}, iterations={args.iterations}, "
        f"input_sets={INPUT_SETS}, "
        f"without_route={'skipped' if args.skip_without_route else 'enabled'}, "
        f"e2e={'skipped' if args.skip_e2e else 'enabled'}",
        flush=True,
    )
    fields = (
        "scenario", "pair", "q", "kv", "heads", "head_dim", "precision",
        "tensor_layout", "sparsity", "routing_policy", "warmup", "iterations",
        "input_sets", "route_ms", "route_p90_ms", "without_route_ms",
        "without_route_p90_ms", "e2e_ms", "e2e_p90_ms", "route_e2e_pct",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = 0
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        output_file.flush()
        for shape_index, (scenario, pair, sq, skv) in selected_shapes:
            for layout in layouts:
                inputs = []
                try:
                    for input_index in range(INPUT_SETS):
                        seed = 20261027 + 3 * (
                            shape_index * INPUT_SETS + input_index
                        )
                        inputs.append(tuple(
                            _random_tensor(sequence, seed + offset, layout)
                            for offset, sequence in enumerate((sq, skv, skv))
                        ))
                    for sparsity in args.sparsities:
                        print(
                            f"[{completed + 1}/{total}] {scenario}:{pair} "
                            f"Sq={sq}, Skv={skv}, {layout.upper()}, "
                            f"sparsity={sparsity}",
                            flush=True,
                        )
                        results = measure(
                            inputs, layout.upper(), sparsity,
                            args.warmup, args.iterations,
                            skip_without_route=args.skip_without_route,
                            skip_e2e=args.skip_e2e,
                            route_optimized=route_optimized,
                        )
                        row = {
                            "scenario": scenario, "pair": pair, "q": sq, "kv": skv,
                            "heads": HEADS, "head_dim": HEAD_DIM, "precision": "fp8",
                            "tensor_layout": layout.upper(), "sparsity": sparsity,
                            "routing_policy": policy, "warmup": args.warmup,
                            "iterations": args.iterations, "input_sets": INPUT_SETS,
                            "without_route_ms": "", "without_route_p90_ms": "",
                            "e2e_ms": "", "e2e_p90_ms": "", "route_e2e_pct": "",
                        }
                        row.update({
                            name: f"{value:.3f}" for name, value in results.items()
                        })
                        writer.writerow(row)
                        output_file.flush()
                        completed += 1
                        print(row, flush=True)
                        gc.collect()
                        torch.xpu.empty_cache()
                finally:
                    del inputs
                    gc.collect()
                    torch.xpu.empty_cache()


if __name__ == "__main__":
    main()
