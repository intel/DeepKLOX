# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark ``hc_combine_down`` at Qwen4 and Qwen3.8-Flash-Next HC shapes.

Defaults to Qwen4-35B-A3B (hidden 2048, hc_count 4, cols 272); pass
``--hidden 2560 --cols 336`` (or ``320``) for Qwen3.8-Flash-Next.
Reports the median profiler device time of the kernel per call and the rate
over minimum semantic traffic (every input read once, every output written
once). Rules: ``docs/benchmarking.md``.
"""

from __future__ import annotations

import argparse
import os
import statistics

import torch

import deepklox

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import add_bench_args, bench_gpu_time, bench_kwargs, bench_mode_line

HIDDEN = 2048
HC_COUNT = 4
COLS = 272
EPSILON = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 8192])
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--hc-count", type=int, default=HC_COUNT)
    parser.add_argument("--cols", type=int, default=COLS)
    parser.add_argument(
        "--block-output2", action="store_true", help="also pass a second block output"
    )
    add_bench_args(parser, warmup=10, iters=50)
    # Kernel device time from the profiler only.
    parser.set_defaults(timer="profiler")
    parser.add_argument(
        "--device", default=os.environ.get("DEEPKLOX_BENCH_DEVICE", "xpu:0")
    )
    args = parser.parse_args()
    if args.timer != "profiler":
        parser.error("hc_combine_down supports --timer profiler only")
    return args


def main() -> None:
    args = parse_args()
    torch.xpu.set_device(args.device)
    print(f"deepklox={deepklox.__file__}")
    print(bench_mode_line(args))
    hidden = args.hidden
    hc_count = args.hc_count
    cols = args.cols
    width = hc_count * hidden
    for tokens in args.tokens:
        g = torch.Generator(device=args.device).manual_seed(tokens)

        def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
            x = torch.randn(*shape, generator=g, device=args.device) * scale
            return x.to(torch.bfloat16)

        residual = randn(tokens, width)
        block_output = randn(tokens, hidden)
        block_output2 = randn(tokens, hidden) if args.block_output2 else None
        injection = randn(tokens, hc_count)
        weight_t = randn(width, cols, scale=0.02)

        def call():
            return deepklox.hc_combine_down(
                residual,
                block_output,
                injection,
                weight_t,
                EPSILON,
                hc_count,
                block_output2,
            )

        ms = statistics.median(
            bench_gpu_time(
                call,
                **bench_kwargs(args, kernel_names=("HcCombineDown",)),
            )
        )
        blocks = 2 if args.block_output2 else 1
        bytes_moved = (
            2
            * (
                2 * tokens * width  # residual in, combined out
                + blocks * tokens * hidden
                + tokens * hc_count
                + width * cols
                + hc_count * tokens * cols
            )
            + 4 * tokens * hc_count
        )
        gbps = bytes_moved / ms / 1e6
        case = f"T{tokens}_H{hidden}_hc{hc_count}_N{cols}" + (
            "_b2" if blocks == 2 else ""
        )
        reporter.record(case, ms * 1e3, metric="device", bw_gbs=gbps)
        print(
            f"hc_combine_down {case} kernel_us={ms * 1e3:.2f} GBps={gbps:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
