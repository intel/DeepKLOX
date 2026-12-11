# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the BF16x2 emulated-FP32 router GEMM on XPU.

The kernel emulates an FP32-precision GEMM (BF16 activation x FP32 weight) with
two BF16 DPAS ops (DualGemm), targeting the Hunyuan-V4 MoE router shape
(N = num_experts, K = hidden_size, M = num_tokens). It is compared against the
correctness-equivalent FP32 ``F.linear`` baseline.

Two things matter for the numbers to transfer to a real model:

* L2 is cold before every timed call (``benchmarks.utils.bench_gpu_time``, a
  dirty sweep of twice the L2; ``docs/benchmarking.md``). Replaying one tensor
  set on a hot cache makes the whole working set cache-resident after the first
  iteration, which at M=2048 reported 99.6% MFU -- an unreachable figure in a
  model, where each router call sees freshly written activations and a cache
  flushed by the surrounding attention and expert traffic. Pass ``--hot-cache``
  to reproduce that behaviour.
* The FP32 baseline is reported as separate ``cast`` and ``gemm`` columns.
  ``F.linear(x.float(), w)`` launches a bf16->fp32 upcast kernel before the
  GEMM; folding the two together inflates the baseline and makes the speedup
  incomparable to a model trace, which times the GEMM alone. The BF16x2 path
  removes the cast, so ``tot spdup`` is the end-to-end figure and ``gemm spdup``
  the kernel-to-kernel one.

  python benchmarks/benchmark_router_gemm.py
  python benchmarks/benchmark_router_gemm.py --iters 200 --warmup 50 --check
  python benchmarks/benchmark_router_gemm.py --n 192 --k 4096 --m 2,64,1024
"""

import itertools
import os
from argparse import ArgumentParser, Namespace

# Silence libkineto INFO spam; must be set before importing torch.
os.environ.setdefault("KINETO_LOG_LEVEL", "6")

import torch
import torch.nn.functional as F

import deepklox

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time, bench_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time, bench_kwargs

SCALE = 1.0 / 256.0

M_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
N_LIST = [128, 192, 256]
K_LIST = [3072, 4096, 6144]


def _split_fp32_to_bf16x2(weight, scale):
    """[N, K] FP32 -> two [K, N] BF16 operands in the kernel's B layout."""
    w_high = weight.to(torch.bfloat16)
    w_low = ((weight - w_high.float()) / scale).to(torch.bfloat16)
    return w_high.t().contiguous(), w_low.t().contiguous()


def _make_pool(m, n, k, pool, seed=1234):
    torch.manual_seed(seed)
    sets = []
    for _ in range(pool):
        x_bf16 = torch.randn(m, k, dtype=torch.bfloat16, device="xpu") / 8.0
        w_fp32 = torch.randn(n, k, dtype=torch.float32, device="xpu") / 8.0
        w_high, w_low = _split_fp32_to_bf16x2(w_fp32, SCALE)
        sets.append((x_bf16, x_bf16.float(), w_fp32, w_high, w_low))
    return sets


def _bench(fn, bench_args, pool, **overrides):
    """Mean us per call of fn(i), i cycling over the pool, through bench_gpu_time."""
    counter = itertools.count()
    ms = bench_gpu_time(
        lambda: fn(next(counter) % pool), **bench_kwargs(bench_args, **overrides)
    )
    return sum(ms) / len(ms) * 1e3


def _bench_wall(fn, bench_args, pool=1):
    return _bench(fn, bench_args, pool, enable_profiler=False, use_xpu_graph=False)


def _bench_device(fn, bench_args, pool=1):
    return _bench(fn, bench_args, pool, enable_profiler=True, use_xpu_graph=False)


def benchmark_router_gemm_bf16x2(shapes, peaks, warmup, iters, check, hot_cache, verbose=True,
                                 report=True):
    peak_bf16, peak_bw = peaks
    bench_args = Namespace(warmup=warmup, iters=iters, hot_l2=hot_cache)
    results = []

    if verbose:
        print(f"torch={torch.__version__}, scale={SCALE}, iters/warmup={iters}/{warmup}")
        print(f"peaks: bf16 XMX {peak_bf16} TFLOP/s | BW {peak_bw} GB/s")
        mode = (
            "hot cache (single tensor set replayed)" if hot_cache else ("cold cache (bench_gpu_time dirty sweep before each call)")
        )
        print(f"mode: {mode}")
        print("fp32 baseline split into the bf16->fp32 cast and the GEMM itself")
        print()

        hdr = (
            f"{'M':>6}{'N':>5}{'K':>6} {'pool':>5} | "
            f"{'ker dev':>8} {'ker wall':>9} | "
            f"{'TFLOP/s':>9} {'MFU':>7} {'GB/s':>9} {'MBU':>7} | "
            f"{'fp32 gemm':>10} {'fp32 cast':>10} {'fp32 tot':>9} | "
            f"{'gemm spdup':>11} {'tot spdup':>10}"
        )
        print(hdr)
        print("-" * len(hdr))

    prev_nk = None
    for m, n, k in shapes:
        if verbose and prev_nk is not None and (n, k) != prev_nk:
            print()
        prev_nk = (n, k)

        pool = 1
        sets = _make_pool(m, n, k, pool)
        n_iters = iters

        def run_kernel(i, sets=sets, pool=pool):
            x, _, _, wh, wl = sets[i % pool]
            return deepklox.router_gemm_bf16x2(x, wh, wl, SCALE)

        def run_cast(i, sets=sets, pool=pool):
            return sets[i % pool][0].float()

        def run_gemm(i, sets=sets, pool=pool):
            _, x32, w, _, _ = sets[i % pool]
            return F.linear(x32, w)

        if check:
            out = run_kernel(0).float()
            ref = run_gemm(0)
            torch.xpu.synchronize()
            denom = ref.abs().max().item() + 1e-6
            rel = (out - ref).abs().max().item() / denom
            if rel >= 2e-2:
                if report:
                    reporter.record(f"bf16x2/M{m}_N{n}_K{k}", None, metric="device",
                                    status="CHECK_FAIL", rel_err=rel)
                raise AssertionError(f"correctness failed at {(m, n, k)}: rel={rel:.3e}")

        dev_k = _bench_device(run_kernel, bench_args, pool)
        dev_gemm = _bench_device(run_gemm, bench_args, pool)
        dev_cast = _bench_device(run_cast, bench_args, pool)
        timing = "XPU profiler"
        if min(dev_k, dev_gemm, dev_cast) <= 0:
            raise RuntimeError("XPU timing returned a non-positive latency")
        wall_k = _bench_wall(run_kernel, bench_args, pool)
        dev_tot = dev_gemm + dev_cast

        tflops = (4.0 * m * n * k) / (dev_k * 1e-6) / 1e12
        gbps = (m * k * 2 + 2 * (k * n * 2) + m * n * 4) / (dev_k * 1e-6) / 1e9
        results.append({
            "m": m, "n": n, "k": k, "pool": pool, "iterations": n_iters,
            "latency_us": dev_k, "event_latency_us": wall_k,
            "tflops": tflops, "bandwidth_gbps": gbps, "timing": timing,
            "fp32_gemm_us": dev_gemm, "fp32_cast_us": dev_cast,
            "fp32_total_us": dev_tot, "gemm_speedup": dev_gemm / dev_k,
            "total_speedup": dev_tot / dev_k,
        })

        if report:  # profiler device span
            reporter.record(f"bf16x2/M{m}_N{n}_K{k}", dev_k,
                            metric="device",
                            tflops=tflops, bw_gbs=gbps)

        if verbose:
            print(
                f"{m:>6}{n:>5}{k:>6} {pool:>5} | "
                f"{dev_k:>8.2f} {wall_k:>9.2f} | "
                f"{tflops:>9.2f} {tflops / peak_bf16 * 100:>6.1f}% "
                f"{gbps:>9.1f} {gbps / peak_bw * 100:>6.1f}% | "
                f"{dev_gemm:>10.2f} {dev_cast:>10.2f} {dev_tot:>9.2f} | "
                f"{dev_gemm / dev_k:>10.2f}x {dev_tot / dev_k:>9.2f}x"
            )

        del sets
        torch.xpu.empty_cache()
    return results


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Benchmark the BF16x2 router GEMM kernel on XPU."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify kernel output vs FP32 F.linear per shape",
    )
    parser.add_argument(
        "--hot-cache",
        action="store_true",
        help="no cold-L2 sweep between calls; reports cache-resident numbers "
        "that a model will not reproduce",
    )
    parser.add_argument(
        "--m",
        type=str,
        default=None,
        help="comma-separated M values (overrides the sweep)",
    )
    parser.add_argument(
        "--n",
        type=str,
        default=None,
        help="comma-separated N values (overrides the sweep)",
    )
    parser.add_argument(
        "--k",
        type=str,
        default=None,
        help="comma-separated K values (overrides the sweep)",
    )

    # Hardware peaks for MFU/MBU roofline
    parser.add_argument("--peak-bf16-tflops", type=float, default=266)
    parser.add_argument("--peak-bw-gbps", type=float, default=1228)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_default_device("xpu")

    def _parse(arg, default):
        return [int(x) for x in arg.split(",")] if arg else default

    m_list = _parse(args.m, M_LIST)
    n_list = _parse(args.n, N_LIST)
    k_list = _parse(args.k, K_LIST)
    shapes = [(m, n, k) for n in n_list for k in k_list for m in m_list]

    benchmark_router_gemm_bf16x2(
        shapes,
        (args.peak_bf16_tflops, args.peak_bw_gbps),
        args.warmup,
        args.iters,
        args.check,
        args.hot_cache,
    )
