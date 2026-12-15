# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Run the existing DeepKlox GEMM benchmarks from a line-based .in file.

    python benchmarks/benchmark_gemm.py --config_file=benchmarks/config_files/00_gemm/cri/smoke.in --warmup=0 --hot-cache

Each row names router_gemm (BF16x2 emulated-FP32 GEMM) or gated_mla_gemm
(BF16 GEMM with a fused sigmoid/multiply epilogue). These are the existing
DeepKlox operators, not arbitrary CUTLASS gemm dtype/tile registrations.
"""

import argparse
from argparse import Namespace
import csv
import shlex
import sys
from pathlib import Path

try:
    from .benchmark_moe_gemm import CaseParser
    from .regression import reporter
except ImportError:
    from benchmark_moe_gemm import CaseParser
    from regression import reporter


def parse_cases(path, iterations=None, lines=None):
    parser = CaseParser(add_help=False, allow_abbrev=False)
    parser.add_argument("kernel", choices=("router_gemm", "gated_mla_gemm"))
    for name in ("m", "n", "k"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--iterations", "--iters", type=int, default=100)
    parser.add_argument(
        "--verify", choices=("true", "false", "1", "0"), default="false"
    )
    parser.add_argument("--bm_name", default="GEMM")
    cases = []
    if lines is None:
        lines = Path(path).read_text().splitlines()
    for line_number, line in enumerate(lines, 1):
        try:
            tokens = shlex.split(line, comments=True)
            if not tokens:
                continue
            case = parser.parse_args(tokens)
            case.line = line_number
            if iterations is not None:
                case.iterations = iterations
            if min(case.m, case.n, case.k, case.iterations) < 1:
                raise ValueError("M, N, K and iterations must be positive")
            if case.kernel == "router_gemm" and case.n % 4:
                raise ValueError("router_gemm requires N divisible by 4")
            if case.kernel == "gated_mla_gemm" and (case.n % 256 or case.k % 8):
                raise ValueError(
                    "gated_mla_gemm requires N divisible by 256 and K by 8"
                )
            case.verify = case.verify in ("true", "1")
            cases.append(case)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not cases:
        raise ValueError(f"{path}: no benchmark cases")
    return cases


def print_table(headers, rows, numeric_columns=()):
    widths = [
        max(len(header), *(len(str(row[i])) for row in rows))
        for i, header in enumerate(headers)
    ]

    def line(values):
        return "  ".join(
            str(value).rjust(width) if i in numeric_columns else str(value).ljust(width)
            for i, (value, width) in enumerate(zip(values, widths))
        )

    print(line(headers))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print(line(row))


def print_results(results):
    rows = []
    baselines = []
    for case, result in results:
        rows.append(
            (
                case.bm_name,
                {"router_gemm": "Router", "gated_mla_gemm": "Gated MLA"}[case.kernel],
                f"{case.m}x{case.n}x{case.k}",
                result["iterations"],
                f"{result['latency_us']:.3f}",
                f"{result['tflops']:.4f}",
                f"{result['bandwidth_gbps']:.2f}",
                "PASS" if case.verify else "OFF",
            )
        )
        if case.kernel == "router_gemm":
            baselines.append(
                (
                    case.bm_name,
                    f"{case.m}x{case.n}x{case.k}",
                    f"{result['fp32_gemm_us']:.3f}",
                    f"{result['fp32_cast_us']:.3f}",
                    f"{result['fp32_total_us']:.3f}",
                    f"{result['gemm_speedup']:.2f}x",
                    f"{result['total_speedup']:.2f}x",
                )
            )
    print("\nResults")
    print_table(
        (
            "Benchmark",
            "Kernel",
            "M x N x K",
            "Iters",
            "Latency us",
            "TFLOP/s",
            "Model GB/s",
            "Verify",
        ),
        rows,
        (3, 4, 5, 6),
    )
    timings = {result["timing"] for _, result in results}
    if len(timings) == 1:
        print("\nTiming: " + next(iter(timings)))
    else:
        print("\nTiming:")
        for case, result in results:
            print(f"  {case.bm_name} [{case.m}x{case.n}x{case.k}]: {result['timing']}")
    print("Model GB/s is estimated data volume divided by latency.")
    if baselines:
        print("\nRouter FP32 reference (times in us)")
        print_table(
            ("Benchmark", "M x N x K", "GEMM", "Cast", "Total", "vs GEMM", "vs Total"),
            baselines,
            (2, 3, 4, 5, 6),
        )
        print("Speedup > 1x means DeepKlox is faster than that reference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config_file", "--config-file", type=Path)
    parser.add_argument(
        "--case", action="append", help="a .in row, repeatable; replaces --config_file"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--iterations", type=int, help="override every row's iteration count"
    )
    parser.add_argument(
        "--hot-cache",
        action="store_true",
        help="router_gemm: disable the rotating input pool",
    )
    parser.add_argument("--peak-bf16-tflops", type=float, default=266)
    parser.add_argument("--peak-bw-gbps", type=float, default=1228)
    parser.add_argument(
        "--dry-run", action="store_true", help="validate shapes without importing torch"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show the original detailed benchmark output",
    )
    args = parser.parse_args()
    try:
        if args.warmup < 0 or (args.iterations is not None and args.iterations < 1):
            raise ValueError(
                "warmup must be non-negative and iterations must be positive"
            )
        if args.peak_bf16_tflops <= 0 or args.peak_bw_gbps <= 0:
            raise ValueError("hardware peaks must be positive")
        if args.case:
            args.config_file = Path("<--case>")
            cases = parse_cases(args.config_file, args.iterations, lines=args.case)
        elif args.config_file:
            cases = parse_cases(args.config_file, args.iterations)
        else:
            raise ValueError("--config_file or --case is required")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        writer = csv.writer(sys.stdout)
        writer.writerow(
            ("line", "benchmark", "kernel", "m", "n", "k", "iterations", "verify")
        )
        for case in cases:
            writer.writerow(
                (
                    case.line,
                    case.bm_name,
                    case.kernel,
                    case.m,
                    case.n,
                    case.k,
                    case.iterations,
                    case.verify,
                )
            )
        return

    if __package__ in (None, ""):  # by hand; under -m the build under test wins
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import deepklox

    if not torch.xpu.is_available():
        parser.error("no XPU device available")
    for case in cases:
        symbol = "router_gemm_bf16x2" if case.kernel == "router_gemm" else case.kernel
        if not hasattr(deepklox._C, symbol):
            parser.error(
                f"{case.kernel} is not built; include it in DEEPKLOX_ENABLED_KERNELS"
            )
    torch.manual_seed(0)
    torch.set_default_device("xpu")
    from benchmarks.benchmark_router_gemm import benchmark_router_gemm_bf16x2
    from benchmarks.benchmark_gated_mla_gemm import (
        compute_metrics,
        print_md_table,
        run_gated_mla_gemm,
    )

    results = []
    if not args.verbose:
        print(
            f"\nDeepKlox GEMM benchmarks | {args.config_file.name} | "
            f"{len(cases)} cases | warmup {args.warmup}",
            flush=True,
        )
        if any(case.kernel == "router_gemm" for case in cases):
            print(
                "Router inputs: "
                + ("reused (hot cache)" if args.hot_cache else "cold L2 (bench_gpu_time sweep)"
                ),
                flush=True,
            )
        if any(case.kernel == "gated_mla_gemm" for case in cases):
            print("Gated MLA inputs: reused", flush=True)
    for index, case in enumerate(cases, 1):
        if args.verbose:
            print(
                f"\n{args.config_file}:{case.line}: {case.bm_name} ({case.kernel})",
                flush=True,
            )
        else:
            print(
                f"Running {index}/{len(cases)}: {case.bm_name}",
                file=sys.stderr,
                flush=True,
            )
        try:
            if case.kernel == "router_gemm":
                (result,) = benchmark_router_gemm_bf16x2(
                    [(case.m, case.n, case.k)],
                    (args.peak_bf16_tflops, args.peak_bw_gbps),
                    args.warmup,
                    case.iterations,
                    case.verify,
                    args.hot_cache,
                    verbose=args.verbose,
                    report=False,
                )
            else:
                latency, flops, nbytes = run_gated_mla_gemm(
                    case.m,
                    case.n,
                    case.k,
                    Namespace(
                        warmup=args.warmup, iters=case.iterations, hot_l2=args.hot_cache
                    ),
                    check=case.verify,
                )
                _, tflops, bandwidth, _ = compute_metrics(latency, flops, nbytes)
                result = {
                    "latency_us": latency,
                    "tflops": tflops,
                    "bandwidth_gbps": bandwidth,
                    "iterations": case.iterations,
                    "timing": "XPU profiler",
                }
                if args.verbose:
                    print_md_table(
                        case.bm_name,
                        [
                            (
                                case.m,
                                case.n,
                                case.k,
                                *compute_metrics(latency, flops, nbytes),
                            ),
                        ],
                    )
            results.append((case, result))
            reporter.record(
                f"{case.kernel}/{case.bm_name}/M{case.m}_N{case.n}_K{case.k}",
                result["latency_us"],
                # Router falls back to events (launch included) without a trace.
                metric="e2e" if result["timing"] == "XPU events" else "device",
                tflops=result["tflops"],
                bw_gbs=result["bandwidth_gbps"],
            )
            if args.verbose and case.verify:
                print("verification: passed", flush=True)
        except Exception as exc:
            name = f"{case.kernel}/{case.bm_name}/M{case.m}_N{case.n}_K{case.k}"
            if isinstance(exc, AssertionError):
                reporter.record(name, None, metric="device", status="CHECK_FAIL")
            elif type(exc).__name__ == "OutOfMemoryError":
                reporter.record(name, None, metric="device", status="OOM")
            raise SystemExit(f"{args.config_file}:{case.line}: {exc}") from exc
    if not args.verbose:
        print_results(results)


if __name__ == "__main__":
    main()
