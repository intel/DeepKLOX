# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark Qwen3.8-Flash-Next compute kernels on CRI.

Rates use minimum semantic traffic/FLOPs. Timing is benchmarks.utils.bench_gpu_time:
a cold-L2 sweep (--l2-flush) precedes, but is excluded from, every sample; the
harness compares the profiler device span (--timer profiler). docs/benchmarking.md.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
from collections.abc import Callable

import torch

from deepklox import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    ple_gate,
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


DEVICE = "xpu:0"
HIDDEN_SIZE = 2560
HC_COUNT = 4
HC_WIDTH = HIDDEN_SIZE * HC_COUNT
INDEX_HEAD_DIM = 128
PAGE_SIZE = 64
_ARGS: argparse.Namespace | None = None  # the shared timing options, set by main()
HC_OPS = (
    "grouped_gemma_rmsnorm",
    "hc_silu",
    "hc_gate_mix",
    "hc_combine",
    "hc_combine_norm",
)
ALL_OPS = (*HC_OPS, "ple_gate", "fp8_paged_mqa_logits")
_OPS: set[str] = set(ALL_OPS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--ops", nargs="+", choices=ALL_OPS, default=list(ALL_OPS))
    parser.add_argument("--mqa-context", type=int, default=8192)
    add_bench_args(parser, warmup=20, iters=30)
    parser.add_argument(
        "--device", default=os.environ.get("DEEPKLOX_BENCH_DEVICE", "xpu:0")
    )
    return parser.parse_args()


def timed_ms(
    function: Callable[[], object],
    warmup: int,
    reps: int, **overrides):
    # 0 = size from time, as bench_kwargs does for the CLI defaults
    samples = bench_gpu_time(
        function,
        **bench_kwargs(
            _ARGS,
            dry_run_iters=warmup or None,
            repeat_iters=reps or None,
            **overrides
        ),
    )
    median = statistics.median(samples)
    p10, p90 = statistics.quantiles(samples, n=10, method="inclusive")[0::8]
    coefficient_of_variation = statistics.pstdev(samples) / statistics.mean(samples)
    return median, p10, p90, coefficient_of_variation


def report(
    name: str,
    shape: str,
    function: Callable[[], object],
    warmup: int,
    reps: int,
    *,
    bytes_moved: int = 0,
    flops: int = 0,
) -> None:
    if name not in _OPS:
        return
    median, p10, p90, cv = timed_ms(function, warmup, reps)
    if reporter.enabled():
        # These kernels are short relative to the launch cost the event time
        # carries, so the harness compares the profiler device span.
        device_us = (
            statistics.median(
                bench_gpu_time(
                    function,
                    **bench_kwargs(
                        _ARGS,
                        dry_run_iters=warmup or None,
                        repeat_iters=reps or None,
                        enable_profiler=True,
                        use_xpu_graph=False
                    )
                )
            )
            * 1e3
        )
        reporter.record(
            f"{name}/{shape}",
            device_us,
            metric="device",
            event_us=median * 1e3,
            bw_gbs=bytes_moved / device_us / 1e3 if bytes_moved else None,
        )
    fields = [
        name,
        shape,
        f"median_ms={median:.6f}",
        f"p10_ms={p10:.6f}",
        f"p90_ms={p90:.6f}",
        f"cv={cv:.4f}",
    ]
    if bytes_moved:
        fields.append(f"effective_GBps={bytes_moved / median / 1e6:.2f}")
    if flops:
        fields.append(f"effective_TFLOPs={flops / median / 1e9:.3f}")
    print(" ".join(fields), flush=True)


def pack_fp8_cache(source: torch.Tensor) -> torch.Tensor:
    blocks, block_size, kv_heads, head_dim = source.shape
    if kv_heads != 1:
        raise ValueError("Qwen paged MQA cache must have one KV head")
    scales = source.abs().float().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scales = scales / 448.0
    quantized = (source * (1.0 / scales)).to(torch.float8_e4m3fn)
    packed = torch.empty(
        (blocks, block_size * (head_dim + 4)),
        dtype=torch.uint8,
        device=source.device,
    )
    # Each physical page stores all FP8 values followed by all FP32 scales.
    packed[:, : block_size * head_dim] = quantized.reshape(blocks, -1).view(torch.uint8)
    packed[:, block_size * head_dim :] = scales.reshape(blocks, -1).view(torch.uint8)
    return packed.view(blocks, block_size, kv_heads, head_dim + 4)


def benchmark_hc(tokens: int, warmup: int, reps: int) -> None:
    residual = torch.randn(tokens, HC_WIDTH, dtype=torch.bfloat16, device=DEVICE)
    gate = torch.randn_like(residual)
    block_output = torch.randn(tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=DEVICE)
    injection = torch.randn(tokens, HC_COUNT, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(HC_WIDTH, dtype=torch.bfloat16, device=DEVICE)
    lora = torch.randn(tokens, 320, dtype=torch.bfloat16, device=DEVICE)

    report(
        "grouped_gemma_rmsnorm",
        f"T={tokens},H={HIDDEN_SIZE},HC={HC_COUNT}",
        lambda: grouped_gemma_rmsnorm(residual, weight, 1e-6, HC_COUNT),
        warmup,
        reps,
        bytes_moved=2 * (2 * residual.numel() + weight.numel()),
    )
    report(
        "hc_silu",
        f"T={tokens},K=320,HC={HC_COUNT}",
        lambda: hc_silu(lora, HC_COUNT),
        warmup,
        reps,
        bytes_moved=4 * lora.numel(),
    )
    report(
        "hc_gate_mix",
        f"T={tokens},H={HIDDEN_SIZE},HC={HC_COUNT}",
        lambda: hc_gate_mix(residual, gate, HC_COUNT),
        warmup,
        reps,
        bytes_moved=2 * (residual.numel() + gate.numel() + tokens * HIDDEN_SIZE),
    )
    report(
        "hc_combine",
        f"T={tokens},H={HIDDEN_SIZE},HC={HC_COUNT}",
        lambda: hc_combine(residual, block_output, injection, HC_COUNT),
        warmup,
        reps,
        bytes_moved=2
        * (
            residual.numel()
            + block_output.numel()
            + injection.numel()
            + residual.numel()
        ),
    )
    report(
        "hc_combine_norm",
        f"T={tokens},H={HIDDEN_SIZE},HC={HC_COUNT}",
        lambda: hc_combine_norm(
            residual,
            block_output,
            injection,
            weight,
            1e-6,
            HC_COUNT,
        ),
        warmup,
        reps,
        bytes_moved=2
        * (
            residual.numel()
            + block_output.numel()
            + injection.numel()
            + weight.numel()
            + 2 * residual.numel()
        ),
    )

    key_value = torch.randn(
        tokens,
        HC_WIDTH + HIDDEN_SIZE,
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    key = key_value[:, :HC_WIDTH]
    value = key_value[:, HC_WIDTH:]
    norm_key = torch.randn_like(weight)
    norm_query = torch.randn_like(weight)
    norm_conv = torch.randn_like(weight)
    report(
        "ple_gate",
        f"T={tokens},H={HIDDEN_SIZE},HC={HC_COUNT}",
        lambda: ple_gate(
            key,
            value,
            residual,
            norm_key,
            norm_query,
            norm_conv,
            1e-6,
        ),
        warmup,
        reps,
        bytes_moved=2
        * (
            key.numel()
            + value.numel()
            + residual.numel()
            + norm_key.numel()
            + norm_query.numel()
            + norm_conv.numel()
            + 2 * residual.numel()
        ),
    )


def benchmark_paged_mqa(
    context: int,
    heads: int,
    next_n: int,
    warmup: int,
    reps: int,
) -> None:
    # Imported here so hc / ple runs do not need the mqa_logits build.
    from deepklox.mqa_logits_interface import fp8_fp4_paged_mqa_logits

    batch = 4
    blocks_per_sequence = math.ceil(context / PAGE_SIZE)
    blocks = batch * blocks_per_sequence
    query = torch.randn(
        batch,
        next_n,
        heads,
        INDEX_HEAD_DIM,
        dtype=torch.bfloat16,
        device=DEVICE,
    ).to(torch.float8_e4m3fn)
    cache = pack_fp8_cache(
        torch.randn(
            blocks,
            PAGE_SIZE,
            1,
            INDEX_HEAD_DIM,
            dtype=torch.bfloat16,
            device=DEVICE,
        )
    )
    weights = torch.randn(batch * next_n, heads, dtype=torch.float32, device=DEVICE)
    context_lens = torch.full((batch,), context, dtype=torch.int32, device=DEVICE)
    block_table = torch.arange(blocks, dtype=torch.int32, device=DEVICE).view(
        batch, blocks_per_sequence
    )
    flops = 2 * batch * next_n * context * heads * INDEX_HEAD_DIM
    bytes_moved = (
        query.numel()
        + context * batch * (INDEX_HEAD_DIM + 4)
        + weights.numel() * 4
        + batch * next_n * context * 4
    )
    report(
        "fp8_paged_mqa_logits",
        (f"B={batch},N={next_n},C={context},H={heads},D={INDEX_HEAD_DIM}"),
        lambda: fp8_fp4_paged_mqa_logits(
            q=(query, None),
            kv_cache=cache,
            weights=weights,
            context_lens=context_lens,
            block_tables=block_table,
            schedule_metadata=None,
            max_model_len=context,
        ),
        warmup,
        reps,
        bytes_moved=bytes_moved,
        flops=flops,
    )


@torch.inference_mode()
def main() -> None:
    global _ARGS, DEVICE, _OPS

    args = parse_args()
    _ARGS = args
    _OPS = set(args.ops)
    DEVICE = args.device
    torch.xpu.set_device(DEVICE)
    torch.manual_seed(20260922)
    print(
        "Correctness prerequisite: tests/test_hc_ple.py and the small-head "
        "cases in tests/test_mqa_logits.py must pass before using timings."
    )
    print(f"device={torch.xpu.get_device_name(DEVICE)} torch={torch.__version__}")
    print(bench_mode_line(args))
    for tokens in args.tokens:
        benchmark_hc(tokens, args.warmup, args.iters)
    for heads in (2, 4) if "fp8_paged_mqa_logits" in _OPS else ():
        for next_n in (1, 4):
            benchmark_paged_mqa(
                args.mqa_context,
                heads,
                next_n,
                args.warmup,
                args.iters,
            )


if __name__ == "__main__":
    main()
