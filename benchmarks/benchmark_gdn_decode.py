# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the unified V-major GDN decode and MTP APIs on XPU.

Examples:
    python benchmarks/benchmark_gdn_decode.py
    python benchmarks/benchmark_gdn_decode.py --batch-size 16 --num-q-heads 16 \
            --num-v-heads 32 --key-dim 128 --value-dim 128
    python benchmarks/benchmark_gdn_decode.py --mode mtp --state-mode pool \
        --batch-size 4 --seq-len 4

Latency is each call's device time through ``benchmarks.utils.bench_gpu_time``
(``--timer profiler`` by default: the span of the kernels the call launches),
median / p20 / p80 of --iters calls, each after a cold-L2 sweep (``--l2-flush``).
With ``--l2-flush clean`` the write-back column is what a call left dirty in L2
(the median over untimed calls after the timed ones); "-" with the dirty sweep.
Rules: ``docs/benchmarking.md``.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        quantiles,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
except ModuleNotFoundError:
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        quantiles,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
from deepklox.gdn_interface import gated_delta_rule_decode, gated_delta_rule_mtp


def make_inputs(
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    state_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    device = torch.device("xpu")
    dtype = torch.bfloat16
    q = torch.randn(
        batch_size, seq_len, num_q_heads, key_dim, dtype=dtype, device=device
    )
    k = torch.randn_like(q)
    v = torch.randn(
        batch_size, seq_len, num_v_heads, value_dim, dtype=dtype, device=device
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "A_log": torch.randn(num_v_heads, dtype=torch.float32, device=device) * 0.1,
        "a": torch.randn(
            batch_size, seq_len, num_v_heads, dtype=dtype, device=device
        )
        * 0.1,
        "dt_bias": torch.randn(
            num_v_heads, dtype=torch.float32, device=device
        )
        * 0.1,
        "b": torch.randn(
            batch_size, seq_len, num_v_heads, dtype=dtype, device=device
        ),
        "state": torch.randn(
            batch_size,
            num_v_heads,
            value_dim,
            key_dim,
            dtype=state_dtype,
            device=device,
        ),
    }


def benchmark_case(
    fn: Callable[[], object], args: argparse.Namespace
) -> tuple[float, float, float, float | None]:
    """Median, p20 and p80 device time per call (ms), and the median write-back per
    call (us; None unless --l2-flush clean)."""
    med, p20, p80 = quantiles(bench_gpu_time(fn, **bench_kwargs(args)))
    writeback = writeback_calls(fn, args, iters=args.iters)
    return med, p20, p80, writeback_median(writeback)


def workload_metrics(
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    key_dim: int,
    value_dim: int,
    state_element_size: int,
    latency_ms: float,
) -> tuple[float, float, float]:
    """Compute algorithmic FLOPs, minimum tensor I/O bytes, and roofline metrics."""
    # Three KxV products per token: state@k, delta outer product, and state@q.
    flops = 6.0 * batch_size * seq_len * num_v_heads * key_dim * value_dim
    activation_bytes = (
        2 * batch_size * seq_len * num_q_heads * key_dim * 2  # q and k
        + 2 * batch_size * seq_len * num_v_heads * value_dim * 2  # v and out
        + 2 * batch_size * seq_len * num_v_heads * 2  # a and b
        + 2 * num_v_heads * 4  # A_log and dt_bias
    )
    # Algorithmic lower bound: load state once and store the final state once.
    state_bytes = 2 * batch_size * num_v_heads * value_dim * key_dim * state_element_size
    bytes_moved = activation_bytes + state_bytes
    latency_s = latency_ms / 1e3
    return (
        flops / latency_s / 1e12,
        bytes_moved / latency_s / 1e9,
        flops / bytes_moved,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("decode", "mtp"), default="decode")
    parser.add_argument("--state-mode", choices=("direct", "pool"), default="direct")
    parser.add_argument("--batch-size", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--seq-len", type=int, default=4, help="MTP token count")
    parser.add_argument("--num-q-heads", type=int, default=16)
    parser.add_argument("--num-v-heads", type=int, default=32)
    parser.add_argument("--key-dim", type=int, default=128)
    parser.add_argument("--value-dim", type=int, default=128)
    parser.add_argument(
        "--state-dtype", choices=("float32", "bfloat16"), default="float32"
    )
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--no-qk-l2norm", action="store_true")
    add_bench_args(parser, warmup=10, iters=20)
    parser.set_defaults(timer="profiler")
    args = parser.parse_args()

    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")
    if args.mode == "mtp" and args.state_mode != "pool":
        raise ValueError("MTP supports pool state mode only")

    state_dtype = getattr(torch, args.state_dtype)
    scale = args.scale if args.scale is not None else 1.0 / math.sqrt(args.key_dim)
    use_qk_l2norm = not args.no_qk_l2norm

    print(f"\n## GDN {args.mode}\n")
    print(bench_mode_line(args) + "\n")
    print(
        "| batch | tokens | h_qk | h_v | K | V | state | Median (us) | "
        "p20 (us) | p80 (us) | Write-back (us) | TFLOPS | BW (GB/s) | AI (FLOP/byte) |"
    )
    print(
        "|-------|--------|------|-----|---|---|-------|-------------|"
        "----------|----------|-----------------|--------|-----------|------------------|"
    )

    for batch_size in args.batch_size:
        seq_len = args.seq_len if args.mode == "mtp" else 1
        tensors = make_inputs(
            batch_size,
            seq_len,
            args.num_q_heads,
            args.num_v_heads,
            args.key_dim,
            args.value_dim,
            state_dtype,
        )
        indices = torch.arange(batch_size, dtype=torch.int32, device="xpu")

        if args.mode == "mtp":
            fn = lambda: gated_delta_rule_mtp(  # noqa: E731
                q=tensors["q"],
                k=tensors["k"],
                v=tensors["v"],
                initial_state=tensors["state"],
                initial_state_indices=indices,
                A_log=tensors["A_log"],
                a=tensors["a"],
                dt_bias=tensors["dt_bias"],
                b=tensors["b"],
                scale=scale,
                disable_state_update=True,
                use_qk_l2norm=use_qk_l2norm,
            )
        elif args.state_mode == "pool":
            fn = lambda: gated_delta_rule_decode(  # noqa: E731
                q=tensors["q"],
                k=tensors["k"],
                v=tensors["v"],
                state=None,
                A_log=tensors["A_log"],
                a=tensors["a"],
                dt_bias=tensors["dt_bias"],
                b=tensors["b"],
                scale=scale,
                use_qk_l2norm=use_qk_l2norm,
                initial_state=tensors["state"],
                initial_state_indices=indices,
            )
        else:
            fn = lambda: gated_delta_rule_decode(  # noqa: E731
                q=tensors["q"],
                k=tensors["k"],
                v=tensors["v"],
                state=tensors["state"],
                A_log=tensors["A_log"],
                a=tensors["a"],
                dt_bias=tensors["dt_bias"],
                b=tensors["b"],
                scale=scale,
                use_qk_l2norm=use_qk_l2norm,
            )

        median_ms, p20_ms, p80_ms, writeback_us = benchmark_case(fn, args)
        tflops, bandwidth, intensity = workload_metrics(
            batch_size,
            seq_len,
            args.num_q_heads,
            args.num_v_heads,
            args.key_dim,
            args.value_dim,
            torch.empty((), dtype=state_dtype).element_size(),
            median_ms,
        )
        print(
            f"| {batch_size} | {seq_len} | {args.num_q_heads} "
            f"| {args.num_v_heads} | {args.key_dim} | {args.value_dim} "
            f"| {args.state_dtype} | {median_ms * 1e3:.3f} "
            f"| {p20_ms * 1e3:.3f} | {p80_ms * 1e3:.3f} "
            f"| {writeback_cell(writeback_us, '.3f')} "
            f"| {tflops:.3f} | {bandwidth:.3f} | {intensity:.3f} |"
        )


if __name__ == "__main__":
    main()
