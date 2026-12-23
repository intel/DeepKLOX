# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import itertools
import os

# Suppress Kineto profiler start/stop messages. This must be set before torch
# is imported.
os.environ.setdefault("KINETO_LOG_LEVEL", "6")

import torch  # noqa: E402

import deepklox  # noqa: E402

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time

HC = 4
BENCH_CASES = [
    # hidden 4096: GLM-5.3-Flash (hc_mult 4, 20 Sinkhorn iterations); decode
    # batches 1-256 cover each Xe3P small-M shape and the split-K path, 16384 is
    # one 16K-token prefill chunk.
    (1, 4096),
    (2, 4096),
    (3, 4096),
    (4, 4096),
    (6, 4096),
    (8, 4096),
    (12, 4096),
    (16, 4096),
    (24, 4096),
    (32, 4096),
    (64, 4096),
    (128, 4096),
    (256, 4096),
    (875, 4096),
    (1024, 4096),
    (2048, 4096),
    (3500, 4096),
    (4096, 4096),
    (8192, 4096),
    (16384, 4096),
    (1, 5120),
    (2, 5120),
    (4, 5120),
    (8, 5120),
    (16, 5120),
    (32, 5120),
    (128, 5120),
    (256, 5120),
    (875, 5120),
    (1024, 5120),
    (2048, 5120),
    (3500, 5120),
    (4096, 5120),
    (8192, 5120),
    (16384, 5120),
    (1, 7168),
    (2, 7168),
    (4, 7168),
    (8, 7168),
    (16, 7168),
    (32, 7168),
    (128, 7168),
    (256, 7168),
    (875, 7168),
    (1024, 7168),
    (2048, 7168),
    (3500, 7168),
    (4096, 7168),
    (8192, 7168),
    (16384, 7168),
]


# Set from --rotate-mb in __main__.
_ROTATE_BYTES = 0  # --rotate-mb; cold L2 comes from bench_gpu_time's sweep


def rotation_count(bytes_per_call: int) -> int:
    if _ROTATE_BYTES <= 0 or bytes_per_call <= 0:
        return 1
    return max(1, -(-_ROTATE_BYTES // bytes_per_call))


def make_pool(n: int, shape, dtype, fill=torch.randn):
    pool = fill((n, *shape), dtype=dtype, device="xpu")
    return [pool[i] for i in range(n)]


def benchmark_op(fn, warmup: int, iters: int, rotate: int = 1) -> float:
    """Mean device us per call of *fn(i)* through ``benchmarks.utils.bench_gpu_time``
    (profiler span of the call's kernels, cold L2 by a dirty sweep before each
    call). *fn* takes an iteration index; with ``rotate > 1`` (``--rotate-mb``)
    consecutive calls additionally select input copy ``i % rotate``."""
    counter = itertools.count()
    ms = bench_gpu_time(
        lambda: fn(next(counter) % rotate),
        dry_run_iters=warmup,
        repeat_iters=iters,
        enable_profiler=True
    )
    return sum(ms) / len(ms) * 1e3


def run_mhc_pre(
    num_tokens: int,
    hidden_size: int,
    warmup: int,
    iters: int,
    fuse_norm: bool = False,
    delayed: bool = False,
):
    hc3 = HC * 2 + HC * HC

    # FLOPs model for `mhc_pre`
    # - Stage 1 dominant cost is one dense matmul:
    #     [num_tokens, HC * hidden_size] x [HC * hidden_size, hc3]
    # - We count 2 FLOPs per MAC.
    flops = 2.0 * num_tokens * hc3 * (HC * hidden_size)

    # Bytes moved model for `mhc_pre` (ideal / theoretical minimum)
    bytes_moved = (
        # inputs
        num_tokens * HC * hidden_size * 2        # residual
        + hc3 * HC * hidden_size * 4             # fn
        + 3 * 4                                  # hc_scale
        + hc3 * 4                                # hc_base
        # outputs
        + num_tokens * HC * 4                    # post_mix
        + num_tokens * HC * HC * 4               # comb_mix
        + num_tokens * hidden_size * 2           # layer_input
        + (hidden_size * 2 if fuse_norm else 0)  # norm_weight
        # delayed mHC: carried pre_mix in, next_pre_mix out
        + (2 * num_tokens * HC * 4 if delayed else 0)
    )

    n = rotation_count(bytes_moved)
    residuals = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    fns = make_pool(n, (hc3, HC * hidden_size), torch.float32)
    hc_scale = torch.randn((3,), dtype=torch.float32, device="xpu")
    hc_base = torch.randn((hc3,), dtype=torch.float32, device="xpu")
    norm_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device="xpu")
        if fuse_norm else None
    )
    # Delayed mHC collapses with the pre_mix carried from the previous sublayer.
    pre_mixes = (
        [
            torch.sigmoid(torch.randn((num_tokens, HC), dtype=torch.float32, device="xpu")) + 1e-3
            for _ in range(n)
        ]
        if delayed else None
    )

    rms_eps = 1e-6
    hc_pre_eps = 1e-3
    hc_sinkhorn_eps = 1e-3
    hc_post_mult_value = 1.0
    sinkhorn_repeat = 20

    def run(i):
        j = i % n
        args = (
            residuals[j],
            fns[j],
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
        )
        if delayed:
            return deepklox.mhc_pre_delayed(*args, pre_mixes[j], norm_weight, 1e-6)
        return deepklox.mhc_pre(*args, norm_weight, 1e-6)

    avg_s = benchmark_op(run, warmup, iters, n)
    return avg_s, flops, bytes_moved


def run_mhc_pre_gemm(
    num_tokens: int,
    hidden_size: int,
    n_splits: int,
    algo: str,
    warmup: int,
    iters: int,
):
    hc3 = HC * 2 + HC * HC
    k = HC * hidden_size
    input_bytes = num_tokens * k * 2 + hc3 * k * 4
    residual0 = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device="xpu"
    )
    fn0 = torch.randn((hc3, k), dtype=torch.float32, device="xpu")

    # Allocate the partial-result workspaces before timing. The first call also
    # validates the requested split count and derives the internal M padding.
    c0, sqrsum0 = deepklox.mhc_pre_gemm(
        residual0, fn0, n_splits, algo=algo
    )
    bytes_moved = (
        input_bytes
        + c0.numel() * c0.element_size()
        + sqrsum0.numel() * sqrsum0.element_size()
    )
    n = rotation_count(bytes_moved)
    residuals = [residual0]
    fns = [fn0]
    cs = [c0]
    sqrsums = [sqrsum0]
    if n > 1:
        residuals += make_pool(
            n - 1, (num_tokens, HC, hidden_size), torch.bfloat16
        )
        fns += make_pool(n - 1, (hc3, k), torch.float32)
        cs += make_pool(n - 1, c0.shape, c0.dtype, torch.empty)
        sqrsums += make_pool(n - 1, sqrsum0.shape, sqrsum0.dtype, torch.empty)

    def run(i):
        j = i % n
        return deepklox.mhc_pre_gemm(
            residuals[j], fns[j], n_splits, cs[j], sqrsums[j], algo
        )

    avg_s = benchmark_op(run, warmup, iters, n)

    # Logical GEMM FLOPs; sqrsum arithmetic is not included.
    flops = 2.0 * num_tokens * hc3 * k

    # Ideal, implementation-independent GEMM traffic: logical A/B inputs and
    # all per-split partial outputs. Internal B transformations are excluded.
    return avg_s, flops, bytes_moved


def run_mhc_post(
    num_tokens: int,
    hidden_size: int,
    warmup: int,
    iters: int,
):
    # FLOPs model for `mhc_post`
    flops = num_tokens * HC * hidden_size * (2.0 * HC + 1.0)

    # Bytes moved model for `mhc_post`
    bytes_moved = (
        num_tokens * hidden_size * 2
        + num_tokens * HC * hidden_size * 2
        + num_tokens * HC * 4
        + num_tokens * HC * HC * 4
        + num_tokens * HC * hidden_size * 2
    )

    n = rotation_count(bytes_moved)
    xs = make_pool(n, (num_tokens, hidden_size), torch.bfloat16)
    residuals = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    post_mixes = make_pool(n, (num_tokens, HC, 1), torch.float32)
    comb_mixes = make_pool(n, (num_tokens, HC, HC), torch.float32)

    def run(i):
        j = i % n
        return deepklox.mhc_post(
            xs[j], residuals[j], post_mixes[j], comb_mixes[j]
        )

    avg_s = benchmark_op(run, warmup, iters, n)
    return avg_s, flops, bytes_moved


def run_hc_head_fused(
    num_tokens: int,
    hidden_size: int,
    warmup: int,
    iters: int,
):
    # FLOPs model for `hc_head_fused`
    flops = 2.0 * num_tokens * HC * (HC * hidden_size)

    # Bytes moved model for `hc_head_fused`
    bytes_moved = (
        num_tokens * HC * hidden_size * 2
        + HC * HC * hidden_size * 4
        + 4
        + HC * 4
        + num_tokens * hidden_size * 2
    )

    n = rotation_count(bytes_moved)
    hs_flats = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    fns = make_pool(n, (HC, HC * hidden_size), torch.float32)
    outs = make_pool(n, (num_tokens, hidden_size), torch.bfloat16, torch.empty)
    hc_scale = torch.randn((1,), dtype=torch.float32, device="xpu")
    hc_base = torch.randn((HC,), dtype=torch.float32, device="xpu")

    rms_eps = 1e-6
    hc_eps = 1e-6

    def run(i):
        j = i % n
        return deepklox.hc_head_fused(
            hs_flats[j], fns[j], hc_scale, hc_base, outs[j], rms_eps, hc_eps
        )

    avg_s = benchmark_op(run, warmup, iters, n)
    return avg_s, flops, bytes_moved


def run_mhc_fused_post_pre(
    num_tokens: int,
    hidden_size: int,
    warmup: int,
    iters: int,
    fuse_norm: bool = False,
    delayed: bool = False,
):
    hc3 = HC * 2 + HC * HC

    # FLOPs model for `mhc_fused_post_pre` (Phase 0: composed)
    flops_post = num_tokens * HC * hidden_size * (2.0 * HC + 1.0)
    flops_pre = 2.0 * num_tokens * hc3 * (HC * hidden_size)
    flops = flops_post + flops_pre

    # Bytes moved model for `mhc_fused_post_pre` (ideal / theoretical minimum)
    bytes_moved = (
        # inputs
        num_tokens * hidden_size * 2             # x
        + num_tokens * HC * hidden_size * 2      # residual
        + num_tokens * HC * 4                    # post_mix
        + num_tokens * HC * HC * 4               # comb_mix
        + hc3 * HC * hidden_size * 4             # fn
        + 3 * 4                                  # hc_scale
        + hc3 * 4                                # hc_base
        # outputs
        + num_tokens * HC * hidden_size * 2      # residual_cur
        + num_tokens * HC * 4                    # post_mix_cur
        + num_tokens * HC * HC * 4               # comb_mix_cur
        + num_tokens * hidden_size * 2           # layer_input
        + (hidden_size * 2 if fuse_norm else 0)  # norm_weight
        # delayed mHC: carried pre_mix in, next_pre_mix out
        + (2 * num_tokens * HC * 4 if delayed else 0)
    )

    n = rotation_count(bytes_moved)
    xs = make_pool(n, (num_tokens, hidden_size), torch.bfloat16)
    residuals = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    post_mixes = make_pool(n, (num_tokens, HC, 1), torch.float32)
    comb_mixes = make_pool(n, (num_tokens, HC, HC), torch.float32)
    fns = make_pool(n, (hc3, HC * hidden_size), torch.float32)
    hc_scale = torch.randn((3,), dtype=torch.float32, device="xpu")
    hc_base = torch.randn((hc3,), dtype=torch.float32, device="xpu")
    norm_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device="xpu")
        if fuse_norm else None
    )
    # Delayed mHC collapses with the pre_mix carried from the previous sublayer.
    pre_mixes = (
        [
            torch.sigmoid(torch.randn((num_tokens, HC), dtype=torch.float32, device="xpu")) + 1e-3
            for _ in range(n)
        ]
        if delayed else None
    )

    rms_eps = 1e-6
    hc_pre_eps = 1e-3
    hc_sinkhorn_eps = 1e-3
    hc_post_mult_value = 1.0
    sinkhorn_repeat = 20

    def run(i):
        j = i % n
        args = (
            xs[j], residuals[j], post_mixes[j], comb_mixes[j],
            fns[j], hc_scale, hc_base,
            rms_eps, hc_pre_eps, hc_sinkhorn_eps,
            hc_post_mult_value, sinkhorn_repeat,
        )
        if delayed:
            return deepklox.mhc_fused_post_pre_delayed(
                *args, pre_mixes[j], norm_weight, 1e-6
            )
        return deepklox.mhc_fused_post_pre(*args, norm_weight, 1e-6)

    avg_s = benchmark_op(run, warmup, iters, n)
    return avg_s, flops, bytes_moved


def compute_metrics(latency_us: float, flops: float, bytes_moved: float):
    latency_s = latency_us / 1e6
    tflops = flops / latency_s / 1e12
    bandwidth = bytes_moved / latency_s / 1e9
    intensity = flops / bytes_moved if bytes_moved else 0.0
    return latency_us, tflops, bandwidth, intensity


def record(op_name: str, num_tokens: int, hidden_size: int, latency_us, bandwidth):
    """Hand one finished case to the regression harness (no-op outside it)."""
    reporter.record(f"{op_name}/T{num_tokens}_H{hidden_size}", latency_us,
                    metric="device", bw_gbs=bandwidth)


def print_md_table(op_name: str, rows):
    """Print benchmark results as a Markdown table."""
    print(f"\n## {op_name}\n")
    print("| num_tokens | hidden_size | Latency (us) | TFLOPS | BW (GB/s) | Arith. Intensity |")
    print("|------------|-------------|--------------|--------|-----------|------------------|")
    for num_tokens, hidden_size, latency_us, tflops, bandwidth, intensity in rows:
        print(
            f"| {num_tokens:>10d} | {hidden_size:>11d} "
            f"| {latency_us:>12.3f} | {tflops:>6.3f} "
            f"| {bandwidth:>9.3f} | {intensity:>16.3f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark mHC kernels on XPU (deepklox)")
    parser.add_argument("--op", choices=["mhc_pre", "mhc_pre_gemm", "mhc_post", "hc_head_fused", "mhc_fused_post_pre", "all"], default="all")
    parser.add_argument("--num-tokens", type=int, nargs="+", help="Run these token counts (with --hidden-size)")
    parser.add_argument("--hidden-size", type=int, nargs="+", help="Run these hidden sizes (with --num-tokens)")
    parser.add_argument("--n-splits", type=int, default=1, help="Split-K factor for mhc_pre_gemm")
    parser.add_argument(
        "--algo",
        choices=["bf16x2", "tf32"],
        default="bf16x2",
        help="GEMM implementation for mhc_pre_gemm",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument(
        "--fuse-norm", action="store_true",
        help="fuse RMSNorm into mhc_pre and mhc_fused_post_pre",
    )
    parser.add_argument(
        "--delayed", action="store_true",
        help="benchmark mhc_pre_delayed / mhc_fused_post_pre_delayed "
             "(DeepSeek V4.1 delayed mHC: carried pre_mix in, next_pre_mix out) "
             "instead of mhc_pre / mhc_fused_post_pre",
    )
    parser.add_argument(
        "--rotate-mb",
        type=int,
        default=0,
        help="0 (default): cold L2 comes from bench_gpu_time's sweep; >0 additionally "
        "cycles distinct inputs spanning this much traffic",
    )
    args = parser.parse_args()

    _ROTATE_BYTES = args.rotate_mb * 1024 * 1024

    if (args.num_tokens is None) != (args.hidden_size is None):
        parser.error("--num-tokens and --hidden-size must be specified together")
    if args.num_tokens is not None and min(args.num_tokens + args.hidden_size) <= 0:
        parser.error("--num-tokens and --hidden-size must be positive")
    if args.warmup < 0 or args.iters <= 0 or args.rotate_mb < 0 or args.n_splits <= 0:
        parser.error("--warmup and --rotate-mb must be non-negative; --iters and --n-splits must be positive")

    def variant(op_name):
        return op_name + ("_delayed" if args.delayed else "") + ("_norm" if args.fuse_norm else "")

    bench_cases = (
        [(t, h) for h in args.hidden_size for t in args.num_tokens]
        if args.num_tokens is not None
        else BENCH_CASES
    )

    torch.manual_seed(0)
    torch.set_default_device("xpu")

    if args.op in ("mhc_pre", "all"):
        rows = []
        for num_tokens, hidden_size in bench_cases:
            avg_s, flops, bytes_moved = run_mhc_pre(
                num_tokens, hidden_size, args.warmup, args.iters, args.fuse_norm,
                args.delayed,
            )
            latency_us, tflops, bandwidth, intensity = compute_metrics(avg_s, flops, bytes_moved)
            rows.append((num_tokens, hidden_size, latency_us, tflops, bandwidth, intensity))
            record(variant("mhc_pre"), num_tokens, hidden_size, latency_us, bandwidth)
        print_md_table("mhc_pre_delayed" if args.delayed else "mhc_pre", rows)

    if args.op in ("mhc_pre_gemm", "all"):
        rows = []
        for num_tokens, hidden_size in bench_cases:
            avg_s, flops, bytes_moved = run_mhc_pre_gemm(
                num_tokens, hidden_size, args.n_splits, args.algo,
                args.warmup, args.iters
            )
            latency_us, tflops, bandwidth, intensity = compute_metrics(avg_s, flops, bytes_moved)
            rows.append((num_tokens, hidden_size, latency_us, tflops, bandwidth, intensity))
            record(f"mhc_pre_gemm_{args.algo}_s{args.n_splits}", num_tokens,
                   hidden_size, latency_us, bandwidth)
        print_md_table(
            f"mhc_pre_gemm (algo={args.algo}, n_splits={args.n_splits})",
            rows,
        )

    if args.op in ("mhc_post", "all"):
        rows = []
        for num_tokens, hidden_size in bench_cases:
            avg_s, flops, bytes_moved = run_mhc_post(
                num_tokens, hidden_size, args.warmup, args.iters
            )
            latency_us, tflops, bandwidth, intensity = compute_metrics(avg_s, flops, bytes_moved)
            rows.append((num_tokens, hidden_size, latency_us, tflops, bandwidth, intensity))
            record("mhc_post", num_tokens, hidden_size, latency_us, bandwidth)
        print_md_table("mhc_post", rows)

    if args.op in ("hc_head_fused", "all"):
        rows = []
        for num_tokens, hidden_size in bench_cases:
            avg_s, flops, bytes_moved = run_hc_head_fused(
                num_tokens, hidden_size, args.warmup, args.iters
            )
            latency_us, tflops, bandwidth, intensity = compute_metrics(avg_s, flops, bytes_moved)
            rows.append((num_tokens, hidden_size, latency_us, tflops, bandwidth, intensity))
            record("hc_head_fused", num_tokens, hidden_size, latency_us, bandwidth)
        print_md_table("hc_head_fused", rows)

    if args.op in ("mhc_fused_post_pre", "all"):
        rows = []
        for num_tokens, hidden_size in bench_cases:
            avg_s, flops, bytes_moved = run_mhc_fused_post_pre(
                num_tokens, hidden_size, args.warmup, args.iters, args.fuse_norm,
                args.delayed,
            )
            latency_us, tflops, bandwidth, intensity = compute_metrics(avg_s, flops, bytes_moved)
            rows.append((num_tokens, hidden_size, latency_us, tflops, bandwidth, intensity))
            record(variant("mhc_fused_post_pre"), num_tokens, hidden_size,
                   latency_us, bandwidth)
        print_md_table(
            "mhc_fused_post_pre_delayed" if args.delayed else "mhc_fused_post_pre",
            rows,
        )
