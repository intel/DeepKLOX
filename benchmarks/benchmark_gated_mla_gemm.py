# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import itertools
import math

import torch

import deepklox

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

# Benchmark shapes as (M, N, K) tuples.
#   x:         [M, K]  (attention hidden states)
#   weight:    [N, K]  (gate projection weight, used as weight.T)
#   atten_out: [M, N]  (attention output to be gated)
#   y:         [M, N]  = atten_out * sigmoid(x @ weight.T)
#
# Timing is benchmarks.utils.bench_gpu_time with the profiler timer, the device
# time of the GemmUniversal kernel per call, cold L2 by a sweep before each call
# (--l2-flush, docs/benchmarking.md). --cache-mb > 0 (or -1 for the device LLC)
# additionally round-robins over several copies of the input set.
#
# Note: for the default N/K the weight alone is 192 MiB against a 32 MiB LLC, so
# neither mechanism changes the result measurably. They matter for small shapes.
CACHE_MB = 0  # -1 = auto-detect from device LLC, 0 = no input rotation
MEM_BUDGET_RATIO = 0.8
# N/K reference the fused MLA output projection sizes used by hpc-ops
# (N = 256 * heads_per_rank, K = 6144); M sweeps decode/prefill token counts.
HEAD_DIM = 256
NUM_HEADS = 64

K_CASES = [6144]
TP_SIZES = [1, 2, 4, 8]
M_CASES = [
    1, 2, 8, 16, 32, 40, 64, 100, 128, 256, 512, 544, 640, 768,
    1024, 1088, 1280, 1536, 2048, 2560, 3328, 4096, 8192, 16384,
    32768, 65536,
]



def n_for_tp(tp: int) -> int:
    return HEAD_DIM * (NUM_HEADS // tp)


# Cases as (TP, M, N, K) tuples.
BENCH_CASES = [
    (tp, m, n_for_tp(tp), k)
    for tp in TP_SIZES
    for m in M_CASES
    for k in K_CASES
]


def gated_mla_gemm_ref(x, weight, atten_out):
    return atten_out * torch.sigmoid(torch.matmul(x, weight.t()))


def _cache_bytes() -> int:
    """Resolve the assumed cache size; ``CACHE_MB == -1`` queries the device LLC."""
    if CACHE_MB >= 0:
        return CACHE_MB * 1024 * 1024
    return torch.xpu.get_device_properties(0).last_level_cache_size


def plan_rotation(bytes_per_set: int) -> int:
    """Number of input copies to round-robin over so each iteration is cache-cold.

    Enough copies are used for the working set to exceed the cache size, capped by
    the free device memory so large M cases degrade gracefully instead of OOMing.
    """
    if CACHE_MB == 0:
        return 1
    cache_bytes = _cache_bytes()
    if bytes_per_set >= cache_bytes:
        copies = 2
    else:
        copies = math.ceil(cache_bytes / bytes_per_set) + 1

    free_bytes, _ = torch.xpu.mem_get_info()
    budget = int(free_bytes * MEM_BUDGET_RATIO)
    return max(1, min(copies, budget // bytes_per_set))


def benchmark_op(fn, bench_args, variants: int = 1,
                 kernel_name = "GemmUniversal", trace_path=None):
    """Median device us of the ``kernel_name`` kernel per call of *fn(i)*, through
    bench_gpu_time (profiler timer, cold L2 before each call). With ``variants``
    > 1 consecutive calls select input copy ``i % variants``."""
    counter = itertools.count()
    times_us = [
        ms * 1e3
        for ms in bench_gpu_time(
            lambda: fn(next(counter) % variants),
            **bench_kwargs(
                bench_args,
                enable_profiler=True,
                use_xpu_graph=False,
                kernel_names=[kernel_name]
            )
        )
    ]
    if trace_path:
        with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU, torch.profiler.ProfilerActivity.CPU],
    ) as prof:
            fn(0)
            torch.xpu.synchronize()
        prof.export_chrome_trace(trace_path)
        print(f"    [profiler] chrome trace -> {trace_path}")

    times_us.sort()
    n = len(times_us)
    stats = {
        "min": times_us[0],
        "p50": times_us[n // 2] if n % 2 else 0.5 * (times_us[n // 2 - 1] + times_us[n // 2]),
        "p90": times_us[min(n - 1, int(n * 0.9))],
        "max": times_us[-1],
        "mean": sum(times_us) / n,
        "samples": n,
    }
    print(
        f"    [profiler] samples={stats['samples']:>4d} "
        f"min={stats['min']:>7.2f}us  p50={stats['p50']:>7.2f}us  "
        f"p90={stats['p90']:>7.2f}us  max={stats['max']:>7.2f}us"
    )

    # Report the median rather than the mean: an idle machine has a very tight
    # distribution (mean == p50), but any contention from another process on the
    # same card injects occasional multi-ms outliers that drag the mean far off
    # while leaving the median intact.
    return stats["p50"]


def run_gated_mla_gemm(m: int, n: int, k: int, bench_args, check: bool = False):
    bytes_per_set = (m * k + n * k + m * n) * 2
    copies = plan_rotation(bytes_per_set)
    print(f"    [rotation] copies={copies}  ({bytes_per_set / 1024 ** 2:.1f} MiB per set)")


    def make_weight():
        w = torch.randn((n, k), dtype=torch.bfloat16, device="xpu")
        # when k=6144, 512 padding benefits perf, especially small M.
        # The kernel never reads the pad, so the result is unchanged.
        # w2 = F.pad(w, (0, 512))[:, :k]
        # return w2
        return w

    tensor_sets = [
        (
            torch.randn((m, k), dtype=torch.bfloat16, device="xpu"),
            make_weight(),
            torch.randn((m, n), dtype=torch.bfloat16, device="xpu"),
        )
        for _ in range(copies)
    ]

    def run(idx):
        x, weight, atten_out = tensor_sets[idx]
        return deepklox.gated_mla_gemm(x, weight, atten_out)

    if check:
        x, weight, atten_out = tensor_sets[0]
        out = run(0)
        ref = gated_mla_gemm_ref(
            x.cpu().float(), weight.cpu().float(), atten_out.cpu().float(),
        ).to(torch.bfloat16)
        torch.testing.assert_close(out.cpu(), ref, rtol=0.08, atol=0.01)

    avg_s = benchmark_op(run, bench_args, variants=copies)

    # FLOPs model for `gated_mla_gemm`
    # - GEMM x @ weight.T: 2 FLOPs per MAC over [M, K] x [K, N]
    # - Epilogue sigmoid + elementwise multiply: ~2 FLOPs per output element
    flops = 2.0 * m * n * k + 2.0 * m * n

    # Bytes moved model (ideal / theoretical minimum), bf16 = 2 bytes
    bytes_moved = (
        m * k * 2       # x
        + n * k * 2     # weight
        + m * n * 2     # atten_out
        + m * n * 2     # y (output)
    )
    return avg_s, flops, bytes_moved


def compute_metrics(latency_us: float, flops: float, bytes_moved: float):
    latency_s = latency_us / 1e6
    tflops = flops / latency_s / 1e12
    bandwidth = bytes_moved / latency_s / 1e9
    intensity = flops / bytes_moved if bytes_moved else 0.0
    return latency_us, tflops, bandwidth, intensity


def print_md_table(op_name: str, rows):
    """Print benchmark results as a Markdown table."""
    print(f"\n## {op_name}\n")
    print("| TP | M | N | K | Latency (us) | TFLOPS | BW (GB/s) | Arith. Intensity |")
    print("|----|---|---|---|--------------|--------|-----------|------------------|")
    for tp, m, n, k, latency_us, tflops, bandwidth, intensity in rows:
        print(
            f"| {tp:>2d} | {m:>6d} | {n:>6d} | {k:>6d} "
            f"| {latency_us:>12.3f} | {tflops:>6.3f} "
            f"| {bandwidth:>9.3f} | {intensity:>16.3f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark gated_mla_gemm kernel on XPU (deepklox)")
    add_bench_args(parser, warmup=20, iters=300)
    parser.set_defaults(timer="profiler")
    parser.add_argument(
        "--cache-mb",
        type=int,
        default=CACHE_MB,
        help="0 (default): cold L2 comes from bench_gpu_time's sweep; >0 (or -1 for the "
        "device LLC) additionally rotates over enough input copies to exceed it",
    )
    parser.add_argument(
        "--trace-dir",
        type=str,
        default=None,
        help="Directory to write per-case chrome traces (trace_M{m}_N{n}_K{k}.json). Omit to skip.",
    )
    parser.add_argument("--check", action="store_true", help="verify against a CPU reference before timing")
    parser.add_argument("--tp", type=str, default=None, help="comma-separated TP sizes (default: all)")
    parser.add_argument("--m", type=str, default=None, help="comma-separated M values (default: all)")
    args = parser.parse_args()

    CACHE_MB = args.cache_mb
    print(bench_mode_line(args))

    torch.manual_seed(0)
    torch.set_default_device("xpu")

    tps = {int(x) for x in args.tp.split(",")} if args.tp else None
    ms = {int(x) for x in args.m.split(",")} if args.m else None
    cases = [c for c in BENCH_CASES
             if (tps is None or c[0] in tps) and (ms is None or c[1] in ms)]

    rows = []
    for tp, m, n, k in cases:
        print(f"[case] tp={tp}  M={m}  N={n}  K={k}")
        case = f"TP{tp}_M{m}_N{n}_K{k}"
        try:
            avg_s, flops, bytes_moved = run_gated_mla_gemm(m, n, k, args, check=args.check)
        except AssertionError:
            reporter.record(case, None, metric="device", status="CHECK_FAIL")
            raise
        except getattr(torch, "OutOfMemoryError", ()):
            if not reporter.enabled():
                raise
            reporter.record(case, None, metric="device", status="OOM")
            torch.xpu.empty_cache()
            continue
        latency_us, tflops, bandwidth, intensity = compute_metrics(avg_s, flops, bytes_moved)
        # p50 of the GemmUniversal kernel's profiler device time.
        reporter.record(case, latency_us, metric="device", tflops=tflops, bw_gbs=bandwidth)
        rows.append((tp, m, n, k, latency_us, tflops, bandwidth, intensity))
    print_md_table("gated_mla_gemm", rows)
