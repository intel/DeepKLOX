# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark ``hc_up_gate_mix`` at both built shapes.

``qwen38`` is Qwen3.8-Flash-Next (hidden 2560, rank 320), ``qwen4`` is
Qwen4-35B-A3B (hidden 2048, rank 256); both use hc_count 4. Timings follow
``benchmark_hc.py``: ``event`` is the median XPU-event time of one call and
``kernel`` the median profiler device span, which the regression harness
compares.

Rates use minimum semantic traffic (every input read once, the output written
once) and ``2 * tokens * hc_count * hidden * rank`` FLOPs.
"""

from __future__ import annotations

import argparse
import functools
import os

import torch

import deepklox

try:
    from benchmarks.benchmark_hc import event_ms, kernel_ms
    from benchmarks.regression import reporter
    from benchmarks.utils import add_bench_args, bench_mode_line
except ModuleNotFoundError:
    from benchmark_hc import event_ms, kernel_ms
    from regression import reporter
    from utils import add_bench_args, bench_mode_line

HC_COUNT = 4
# (hidden, rank) of each instance.
SHAPES = {"qwen38": (2560, 320), "qwen4": (2048, 256)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4096, 32768])
    parser.add_argument(
        "--shapes", nargs="+", choices=list(SHAPES), default=list(SHAPES)
    )
    add_bench_args(parser, warmup=10, iters=50)
    parser.add_argument(
        "--device", default=os.environ.get("DEEPKLOX_BENCH_DEVICE", "xpu:0")
    )
    return parser.parse_args()


def make_inputs(
    tokens: int, hidden: int, rank: int, device: str
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(20261215 + tokens)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.bfloat16, device=device
        )

    width = HC_COUNT * hidden
    rstd = torch.rand(tokens, HC_COUNT, generator=generator, device=device) + 0.5
    return (
        randn(tokens, rank),
        randn(width, rank).mul_(0.02),
        randn(tokens, width),
        rstd,
        randn(width).mul_(0.1),
    )


def main() -> None:
    args = parse_args()
    torch.xpu.set_device(args.device)
    print(f"deepklox={deepklox.__file__}")
    print(f"device={torch.xpu.get_device_name(args.device)}")
    print(bench_mode_line(args))
    for shape in args.shapes:
        hidden, rank = SHAPES[shape]
        width = HC_COUNT * hidden
        for tokens in args.tokens:
            inputs = make_inputs(tokens, hidden, rank, args.device)
            function = functools.partial(deepklox.hc_up_gate_mix, *inputs, HC_COUNT)
            event = event_ms(function, args)
            kernel, launches = kernel_ms(function, args)
            bytes_moved = (
                2 * (tokens * rank + width * rank + tokens * width + width)
                + 4 * tokens * HC_COUNT
                + 2 * tokens * hidden
            )
            gbps = bytes_moved / kernel / 1e6
            tflops = 2 * tokens * width * rank / kernel / 1e9
            reporter.record(
                f"hc_up_gate_mix/T{tokens}_H{hidden}_R{rank}_hc{HC_COUNT}",
                kernel * 1e3,
                metric="device",
                bw_gbs=gbps,
                tflops=tflops,
                event_us=event * 1e3,
                launches=launches,
            )
            print(
                f"hc_up_gate_mix {shape} T={tokens} event_us={event * 1e3:.2f} "
                f"kernel_us={kernel * 1e3:.2f} launches={launches} "
                f"GBps={gbps:.1f} TFLOPs={tflops:.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
