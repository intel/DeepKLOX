# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Performance benchmark for the GDN prefill kernel.

Reports latency and algorithmic roofline metrics across Qwen3.5 model
configurations, with an optional Triton baseline. The DeepKlox call is the
unfused prefill: precomputed float32 g/beta and no in-kernel q/k norm.

Latency is each call's device time through ``benchmarks.utils.bench_gpu_time``
(``--timer profiler`` by default), the median of --iters calls, each after a
cold-L2 sweep (``--l2-flush``). The Triton baseline is timed the same way. Both
sides get the same gates: the Triton op takes them in log space,
chunk_gated_delta_rule in exp space. With ``--l2-flush clean`` the write-back
column is what a deepklox call left dirty in L2 (the median over untimed calls
after the timed ones); "-" with the dirty sweep. Rules: ``docs/benchmarking.md``.

Usage:
  python benchmarks/benchmark_gdn_prefill.py
  python benchmarks/benchmark_gdn_prefill.py --warmup 10 --iters 100
    python benchmarks/benchmark_gdn_prefill.py --tokens 4096 --num-q-heads 16 \
            --num-v-heads 32 --head-dim 128 --no-triton
"""

import argparse
import sys
import warnings
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from deepklox.gdn_interface import chunk_gated_delta_rule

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

_fla_gdn = None




def _load_fla_gdn():
    global _fla_gdn
    if _fla_gdn is not None:
        return _fla_gdn
    try:
        # vLLM vendors the Triton FLA kernels instead of installing the
        # top-level ``fla`` package in its runtime environment.
        from vllm.third_party.flash_linear_attention.ops import (
            chunk_gated_delta_rule,
        )
    except ImportError:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        except ImportError:
            return None
    _fla_gdn = chunk_gated_delta_rule
    return _fla_gdn


HEAD_CONFIGS = [
    # (h_qk, h_v, d, label)
    # Qwen3.5-35B, 9B and 4B (h_k=16, h_v=32, d=128)
    (16, 32, 128, "35B/9B/4B TP1"),
    # Qwen3.5-2B and 0.8B (h_k=16, h_v=16, d=128)
    (16, 16, 128, "2B/0.8B TP1"),
]

SEQ_CONFIGS = [
    # (cu_seqlen_endpoints, label)
    # endpoints are cumulative positions (leading 0 added automatically)
    ((8192,), "1x8192"),
    ((4096,), "1x4096"),
    ((2048,), "1x2048"),
]


def _gdn_flops(total_tokens, h_v, d):
    """Return recurrent GDN FLOPs for predict, update, and output products."""
    return 6.0 * total_tokens * h_v * d * d


def _gdn_bytes(total_tokens, num_seqs, h_qk, h_v, d):
    """Return algorithmic tensor I/O bytes, assuming BF16 inputs and FP32 state."""
    qk_bytes = 2 * total_tokens * h_qk * d * 2
    value_io_bytes = 2 * total_tokens * h_v * d * 2
    gate_bytes = 2 * total_tokens * h_v * 4
    state_io_bytes = 2 * num_seqs * h_v * d * d * 4
    cu_seqlens_bytes = (num_seqs + 1) * 8
    return qk_bytes + value_io_bytes + gate_bytes + state_io_bytes + cu_seqlens_bytes


def _compute_metrics(time_ms, flops, bytes_moved):
    latency_us = time_ms * 1e3
    latency_s = time_ms / 1e3
    tflops = flops / latency_s / 1e12
    bandwidth = bytes_moved / latency_s / 1e9
    intensity = flops / bytes_moved
    return latency_us, tflops, bandwidth, intensity


def _median_ms(fn, args):
    return quantiles(bench_gpu_time(fn, **bench_kwargs(args)))[0]


def bench_deepklox(endpoints, h_qk, h_v, d, args):
    """Benchmark XPU GDN prefill."""
    device = "xpu"
    dtype = torch.bfloat16
    N = len(endpoints)
    T = endpoints[-1]
    cu_seqlens = torch.tensor([0] + list(endpoints), dtype=torch.int64, device=device)

    q = torch.randn((T, h_qk, d), dtype=dtype, device=device)
    k = F.normalize(
        torch.randn(T, h_qk, d, dtype=torch.float32, device=device), p=2, dim=-1
    ).to(dtype)
    v = torch.randn((T, h_v, d), dtype=dtype, device=device)
    # exp(logsigmoid(x)): the Triton baseline's gate, in exp space.
    g = torch.rand(T, h_v, dtype=torch.float32, device=device).sigmoid()
    beta = torch.rand(T, h_v, dtype=torch.float32, device=device).sigmoid()
    h0 = torch.randn((N, h_v, d, d), dtype=torch.float32, device=device)
    output = torch.empty((T, h_v, d), dtype=dtype, device=device)
    state_out = torch.zeros_like(h0)

    fn = lambda: chunk_gated_delta_rule(  # noqa: E731
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        scale=1.0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        output=output,
        output_state=state_out,
    )
    median_ms = _median_ms(fn, args)
    writeback = writeback_calls(fn, args, iters=args.iters)
    torch.xpu.empty_cache()
    return median_ms, writeback_median(writeback)


def bench_triton(endpoints, h_qk, h_v, d, args):
    """Benchmark the Triton FLA implementation vendored by vLLM."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"tl\.make_block_ptr is deprecated\..*",
            category=UserWarning,
            module=r"triton\.language\.core",
        )
        fla_gdn = _load_fla_gdn()
        if fla_gdn is None:
            return None

        device = "xpu"
        dtype = torch.bfloat16
        N = len(endpoints)
        T = endpoints[-1]
        cu_seqlens = torch.tensor(
            [0] + list(endpoints), dtype=torch.int32, device=device
        )

        q = torch.randn((1, T, h_qk, d), dtype=dtype, device=device)
        k = F.normalize(
            torch.randn(1, T, h_qk, d, dtype=torch.float32, device=device),
            p=2,
            dim=-1,
        ).to(dtype)
        v = torch.randn((1, T, h_v, d), dtype=dtype, device=device)
        g = F.logsigmoid(
            torch.rand(1, T, h_v, dtype=torch.float32, device=device)
        )
        beta = torch.rand(1, T, h_v, dtype=torch.float32, device=device).sigmoid()
        h0 = torch.randn((N, h_v, d, d), dtype=torch.float32, device=device)

        fn = lambda: fla_gdn(  # noqa: E731
            q,
            k,
            v,
            g,
            beta,
            1.0,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
        )
        median_ms = _median_ms(
            fn, args)
    torch.xpu.empty_cache()
    return median_ms


def main():
    parser = argparse.ArgumentParser(description="Benchmark GDN Prefill Kernel")
    add_bench_args(parser, warmup=5, iters=20)
    parser.set_defaults(timer="profiler")
    parser.add_argument("--tokens", type=int, default=None)
    parser.add_argument("--num-q-heads", type=int, default=None)
    parser.add_argument("--num-v-heads", type=int, default=None)
    parser.add_argument("--head-dim", type=int, default=None)
    parser.add_argument(
        "--no-triton", action="store_true", help="skip the Triton baseline"
    )
    args = parser.parse_args()

    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")
    if any(
        value is not None
        for value in (
            args.tokens,
            args.num_q_heads,
            args.num_v_heads,
            args.head_dim,
        )
    ):
        tokens = args.tokens if args.tokens is not None else SEQ_CONFIGS[0][0][-1]
        h_qk = args.num_q_heads if args.num_q_heads is not None else HEAD_CONFIGS[0][0]
        h_v = args.num_v_heads if args.num_v_heads is not None else HEAD_CONFIGS[0][1]
        d = args.head_dim if args.head_dim is not None else HEAD_CONFIGS[0][2]
        head_configs = [(h_qk, h_v, d, "custom")]
        seq_configs = [((tokens,), f"1x{tokens}")]
    else:
        head_configs = HEAD_CONFIGS
        seq_configs = SEQ_CONFIGS

    cases = [
        (h_qk, h_v, d, h_label, endpoints, s_label)
        for h_qk, h_v, d, h_label in head_configs
        for endpoints, s_label in seq_configs
    ]
    rows = []
    # Importing vLLM initializes its runtime and currently interferes with
    # subsequent DeepKloX launches. Measure all DeepKloX cases first, then
    # load and run the vendored Triton implementation.
    for h_qk, h_v, d, h_label, endpoints, s_label in cases:
        T = endpoints[-1]
        xpu_ms, writeback_us = bench_deepklox(endpoints, h_qk, h_v, d, args)
        flops = _gdn_flops(T, h_v, d)
        bytes_moved = _gdn_bytes(T, len(endpoints), h_qk, h_v, d)
        latency_us, tflops, bandwidth, intensity = _compute_metrics(
            xpu_ms, flops, bytes_moved
        )
        rows.append(
            [
                h_qk,
                h_v,
                d,
                h_label,
                endpoints,
                s_label,
                xpu_ms,
                latency_us,
                writeback_us,
                tflops,
                bandwidth,
                intensity,
                None,
            ]
        )

    if not args.no_triton:
        for row in rows:
            row[-1] = bench_triton(
                row[4], row[0], row[1], row[2], args)

    print("\n## GDN prefill\n")
    print(bench_mode_line(args) + "\n")
    print(
        "| Heads | Seqlens | h_qk | h_v | d | Latency (us) | Write-back (us) | TFLOPS | "
        "BW (GB/s) | AI (FLOP/byte) | Triton (us) | Speedup |"
    )
    print(
        "|-------|----------|------|-----|---|--------------|-----------------|--------|"
        "-----------|------------------|-------------|---------|"
    )

    for (
        h_qk,
        h_v,
        d,
        h_label,
        _endpoints,
        s_label,
        xpu_ms,
        latency_us,
        writeback_us,
        tflops,
        bandwidth,
        intensity,
        triton_ms,
    ) in rows:
        if triton_ms is not None:
            speedup = triton_ms / xpu_ms
            triton_str = f"{triton_ms * 1e3:.3f}"
            speedup_str = f"{speedup:.2f}x"
        else:
            triton_str = "n/a"
            speedup_str = "n/a"
        print(
            f"| {h_label} | {s_label} | {h_qk} | {h_v} | {d} "
            f"| {latency_us:.3f} | {writeback_cell(writeback_us, '.3f')} "
            f"| {tflops:.3f} | {bandwidth:.3f} "
            f"| {intensity:.3f} | {triton_str} | {speedup_str} |"
        )


if __name__ == "__main__":
    main()
