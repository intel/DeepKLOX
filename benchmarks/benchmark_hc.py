# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the Qwen3.8-Flash-Next HyperConnection kernels at TP4 shapes.

HyperConnection weights are replicated, so a TP4 rank sees the full HC width:
``[T, hc_count * hidden] = [T, 4 * 2560]`` bf16. One prefill step of 4,096
tokens issues 95 ``hc_combine_norm``, 97 ``hc_gate_mix``, 97 ``hc_silu``,
2 ``grouped_gemma_rmsnorm``, and 1 ``hc_combine`` launch.

Two timings are reported per op:

* ``event``: median XPU-event time of one call (``bench_gpu_time``). A cold-L2
  sweep (``--l2-flush``) precedes, but is excluded from, every sample unless
  ``--hot-l2`` is given.
* ``kernel``: median profiler device span of the op's HC kernels
  (``bench_gpu_time(enable_profiler=True, kernel_names=...)``), which is what a
  model trace attributes to the HyperConnection bucket. It excludes launch
  overhead, which dominates event timing at T=1.

Rules: ``docs/benchmarking.md``.

Rates use minimum semantic traffic: every input read once and every output
written once.
"""

from __future__ import annotations

import argparse
import os
import statistics
from collections.abc import Callable

import torch

import deepklox
from deepklox import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import add_bench_args, bench_gpu_time, bench_kwargs, bench_mode_line

HIDDEN_SIZE = 2560
HC_COUNT = 4
HC_WIDTH = HIDDEN_SIZE * HC_COUNT
HC_LOWRANK = 320
EPSILON = 1e-6
PEAK_GBPS = 1130.0
PREFILL_LAUNCHES = {
    "hc_combine_norm": 95,
    "hc_gate_mix": 97,
    "hc_silu": 97,
    "grouped_gemma_rmsnorm": 2,
    "hc_combine": 1,
}
KERNEL_MARKERS = ("Hc", "GroupedGemmaRmsNorm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[4096, 1])
    parser.add_argument("--ops", nargs="+", default=list(PREFILL_LAUNCHES))
    add_bench_args(parser, warmup=10, iters=50)
    parser.add_argument(
        "--device", default=os.environ.get("DEEPKLOX_BENCH_DEVICE", "xpu:0")
    )
    return parser.parse_args()


def event_ms(function: Callable[[], object], args: argparse.Namespace) -> float:
    return statistics.median(
        bench_gpu_time(
            function, **bench_kwargs(args, enable_profiler=False, use_xpu_graph=False)
        )
    )


def kernel_ms(
    function: Callable[[], object], args: argparse.Namespace
) -> tuple[float, int]:
    """Median device span of the HC kernels per call, and their launch count."""
    ms = bench_gpu_time(
        function,
        **bench_kwargs(
            args,
            enable_profiler=True,
            use_xpu_graph=False,
            kernel_names=KERNEL_MARKERS
        )
    )
    function()
    torch.xpu.synchronize()
    with torch.profiler.profile(
        activities= [torch.profiler.ProfilerActivity.XPU]
    ) as profiler:
        function()
        torch.xpu.synchronize()
    launches = sum(
        1
        for event in profiler.events()
        if event.device_type == torch.autograd.DeviceType.XPU
        and any(marker in event.name for marker in KERNEL_MARKERS)
    )
    return statistics.median(ms), launches


def make_inputs(tokens: int, device: str) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(20260924 + tokens)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(
            *shape, generator=generator, dtype=torch.bfloat16, device=device
        )

    return {
        "residual": randn(tokens, HC_WIDTH),
        "gate": randn(tokens, HC_WIDTH),
        "block_output": randn(tokens, HIDDEN_SIZE),
        "injection": randn(tokens, HC_COUNT),
        "weight": randn(HC_WIDTH),
        "lora": randn(tokens, HC_LOWRANK),
    }


def op_cases(
    inputs: dict[str, torch.Tensor],
) -> dict[str, tuple[Callable[[], object], int]]:
    residual = inputs["residual"]
    gate = inputs["gate"]
    block_output = inputs["block_output"]
    injection = inputs["injection"]
    weight = inputs["weight"]
    lora = inputs["lora"]
    width_bytes = 2 * residual.numel()
    block_bytes = 2 * block_output.numel()
    small_bytes = 2 * (injection.numel() + weight.numel())
    return {
        "hc_combine_norm": (
            lambda: hc_combine_norm(
                residual,
                block_output,
                injection,
                weight,
                EPSILON,
                HC_COUNT,
            ),
            3 * width_bytes + block_bytes + small_bytes,
        ),
        "hc_gate_mix": (
            lambda: hc_gate_mix(residual, gate, HC_COUNT),
            2 * width_bytes + block_bytes,
        ),
        "hc_silu": (
            lambda: hc_silu(lora, HC_COUNT),
            4 * lora.numel(),
        ),
        "grouped_gemma_rmsnorm": (
            lambda: grouped_gemma_rmsnorm(residual, weight, EPSILON, HC_COUNT),
            2 * width_bytes + 2 * weight.numel(),
        ),
        "hc_combine": (
            lambda: hc_combine(residual, block_output, injection, HC_COUNT),
            2 * width_bytes + block_bytes + 2 * injection.numel(),
        ),
    }


def main() -> None:
    args = parse_args()
    torch.xpu.set_device(args.device)
    print(f"deepklox={deepklox.__file__}")
    print(f"device={torch.xpu.get_device_name(args.device)}")
    print(bench_mode_line(args))
    for tokens in args.tokens:
        cases = op_cases(make_inputs(tokens, args.device))
        projected_ms = 0.0
        for name in args.ops:
            function, bytes_moved = cases[name]
            event = event_ms(function, args)
            kernel, launches = kernel_ms(function, args)
            gbps = bytes_moved / kernel / 1e6
            projected_ms += kernel * PREFILL_LAUNCHES[name]
            # Hand the finished case to the regression harness (no-op outside it).
            reporter.record(
                f"{name}/T{tokens}_H{HIDDEN_SIZE}_hc{HC_COUNT}",
                kernel * 1e3,
                metric="device",
                bw_gbs=gbps,
                event_us=event * 1e3,
                launches=launches,
            )
            print(
                f"{name} T={tokens} event_us={event * 1e3:.2f} "
                f"kernel_us={kernel * 1e3:.2f} launches={launches} "
                f"MB={bytes_moved / 1e6:.2f} GBps={gbps:.1f} "
                f"roofline_pct={100 * gbps / PEAK_GBPS:.1f}",
                flush=True,
            )
        print(
            f"projected_hc_step_ms T={tokens} ops={','.join(args.ops)} "
            f"{projected_ms:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
