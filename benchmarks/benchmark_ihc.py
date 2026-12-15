# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
import itertools
import functools
import os

# Kineto logs a profiler_start/stop line per timed shape at its USDT severity,
# which is level 5 here. It reads this when torch is imported, so it has to be
# set first.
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

# hidden_size 6144 is the real config of Hy4-preview / Hy4-preview-FP8 (hc_mult=4);
# 4096 is an extra small-shape coverage point.
BENCH_CASES = [
    (1, 4096),
    (16, 4096),
    (32, 4096),
    (64, 4096),
    (128, 4096),
    (256, 4096),
    (512, 4096),
    (1024, 4096),
    (2048, 4096),
    (4096, 4096),
    (8192, 4096),
    (16384, 4096),
    (1, 6144),
    (2, 6144),
    (4, 6144),
    (8, 6144),
    (16, 6144),
    (32, 6144),
    (64, 6144),
    (128, 6144),
    (256, 6144),
    (512, 6144),
    (1024, 6144),
    (2048, 6144),
    (4096, 6144),
    (8192, 6144),
    (16384, 6144),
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


# Torch reference implementations.
def ihc_pre_reference(
    x, w, hc_scale, hc_base, rms_eps, hc_eps, magnitude,
    rms_weight=None, post_rms_eps=0.0,
):
    hidden_size = x.shape[-1]
    x_flat = x.reshape(-1, HC * hidden_size).to(torch.float32)
    r = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = torch.matmul(x_flat, w.t()) * r
    H_pre = torch.sigmoid(hc_scale[0] * mixes[:, :HC] + hc_base[:HC]) + hc_eps
    H_post = (
        magnitude * torch.sigmoid(hc_scale[1] * mixes[:, HC:] + hc_base[HC:]) + hc_eps
    )
    y = torch.sum(H_pre.unsqueeze(-1) * x.to(torch.float32), dim=1).to(torch.bfloat16)
    if rms_weight is not None:
        yf = y.to(torch.float32)
        y = (
            yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + post_rms_eps)
            * rms_weight.to(torch.float32)
        ).to(torch.bfloat16)
    return y, H_post


def ihc_post_reference(x, residual, H_post):
    y = H_post.unsqueeze(-1) * x.to(torch.float32).unsqueeze(-2) + residual.to(torch.float32)
    return y.to(torch.bfloat16)


def ihc_head_reference(x, w, hc_scale, hc_base, rms_eps, hc_eps):
    hidden_size = x.shape[-1]
    x_flat = x.reshape(-1, HC * hidden_size).to(torch.float32)
    r = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = torch.matmul(x_flat, w.t()) * r
    H_pre = torch.sigmoid(hc_scale * mixes + hc_base) + hc_eps
    return torch.sum(H_pre.unsqueeze(-1) * x.to(torch.float32), dim=1).to(torch.bfloat16)


def ihc_fused_post_pre_reference(
    xa, residual, H_post_in, w, hc_scale, hc_base, rms_eps, hc_eps, magnitude,
    rms_weight=None, post_rms_eps=0.0,
):
    y = ihc_post_reference(xa, residual, H_post_in)
    z, H_post_out = ihc_pre_reference(
        y, w, hc_scale, hc_base, rms_eps, hc_eps, magnitude,
        rms_weight, post_rms_eps)
    return y, z, H_post_out


def rms_fold_cost(num_tokens: int, hidden_size: int):
    """Extra FLOPs/bytes of the folded RMSNorm: sumsq, then a re-read scaling pass."""
    flops = 4.0 * num_tokens * hidden_size
    bytes_moved = 2 * num_tokens * hidden_size * 2 + hidden_size * 2
    return flops, bytes_moved


def run_ihc_pre(
    num_tokens: int, hidden_size: int, warmup: int, iters: int, ref_iters: int,
    fold_rms: bool = False,
):
    ihc_n = 2 * HC

    # FLOPs model: projection matmul [num_tokens, HC*hidden] x [HC*hidden, 2*HC]
    flops = 2.0 * num_tokens * ihc_n * (HC * hidden_size)

    bytes_moved = (
        num_tokens * HC * hidden_size * 2        # x
        + ihc_n * HC * hidden_size * 4           # w
        + 2 * 4                                  # hc_scale
        + ihc_n * 4                              # hc_base
        + num_tokens * HC * 4                    # H_post
        + num_tokens * hidden_size * 2           # y
    )

    if fold_rms:
        fold_flops, fold_bytes = rms_fold_cost(num_tokens, hidden_size)
        flops += fold_flops
        bytes_moved += fold_bytes

    n = rotation_count(bytes_moved)
    xs = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    ws = make_pool(n, (ihc_n, HC * hidden_size), torch.float32)
    hc_scale = torch.randn((2,), dtype=torch.float32, device="xpu")
    hc_base = torch.randn((ihc_n,), dtype=torch.float32, device="xpu")

    rms_eps = 1e-5
    hc_eps = 1e-6
    magnitude = 2.0
    rms_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device="xpu")
        if fold_rms else None
    )
    post_rms_eps = 1e-5 if fold_rms else 0.0

    def run(i):
        j = i % n
        return deepklox.ihc_pre(
            xs[j], ws[j], hc_scale, hc_base, rms_eps, hc_eps, magnitude,
            rms_weight, post_rms_eps,
        )

    def run_ref(i):
        j = i % n
        return ihc_pre_reference(
            xs[j], ws[j], hc_scale, hc_base, rms_eps, hc_eps, magnitude,
            rms_weight, post_rms_eps,
        )

    avg_s = benchmark_op(run, warmup, iters, n)
    ref_s = benchmark_op(run_ref, warmup, ref_iters, n) if ref_iters > 0 else None

    return avg_s, ref_s, flops, bytes_moved


def run_ihc_post(num_tokens: int, hidden_size: int, warmup: int, iters: int, ref_iters: int):
    # FLOPs model: per-channel FMA (mul + add) over HC channels
    flops = num_tokens * HC * hidden_size * 2.0

    bytes_moved = (
        num_tokens * hidden_size * 2             # x
        + num_tokens * HC * hidden_size * 2      # residual
        + num_tokens * HC * 4                    # H_post
        + num_tokens * HC * hidden_size * 2      # out
    )

    n = rotation_count(bytes_moved)
    xs = make_pool(n, (num_tokens, hidden_size), torch.bfloat16)
    residuals = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    H_posts = make_pool(n, (num_tokens, HC), torch.float32, torch.rand)

    def run(i):
        j = i % n
        return deepklox.ihc_post(xs[j], residuals[j], H_posts[j])

    def run_ref(i):
        j = i % n
        return ihc_post_reference(xs[j], residuals[j], H_posts[j])

    avg_s = benchmark_op(run, warmup, iters, n)
    ref_s = benchmark_op(run_ref, warmup, ref_iters, n) if ref_iters > 0 else None

    return avg_s, ref_s, flops, bytes_moved


def run_ihc_head(num_tokens: int, hidden_size: int, warmup: int, iters: int, ref_iters: int):
    flops = 2.0 * num_tokens * HC * (HC * hidden_size)

    bytes_moved = (
        num_tokens * HC * hidden_size * 2
        + HC * HC * hidden_size * 4
        + 4
        + HC * 4
        + num_tokens * hidden_size * 2
    )

    n = rotation_count(bytes_moved)
    xs = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    ws = make_pool(n, (HC, HC * hidden_size), torch.float32)
    hc_scale = torch.randn((1,), dtype=torch.float32, device="xpu")
    hc_base = torch.randn((HC,), dtype=torch.float32, device="xpu")

    rms_eps = 1e-5
    hc_eps = 1e-6

    def run(i):
        j = i % n
        return deepklox.ihc_head(xs[j], ws[j], hc_scale, hc_base, rms_eps, hc_eps)

    def run_ref(i):
        j = i % n
        return ihc_head_reference(xs[j], ws[j], hc_scale, hc_base, rms_eps, hc_eps)

    avg_s = benchmark_op(run, warmup, iters, n)
    ref_s = benchmark_op(run_ref, warmup, ref_iters, n) if ref_iters > 0 else None

    return avg_s, ref_s, flops, bytes_moved


def run_ihc_fused_post_pre(
    num_tokens: int, hidden_size: int, warmup: int, iters: int, ref_iters: int,
    fold_rms: bool = False,
):
    ihc_n = 2 * HC

    flops_post = num_tokens * HC * hidden_size * 2.0
    flops_pre = 2.0 * num_tokens * ihc_n * (HC * hidden_size)
    flops = flops_post + flops_pre

    bytes_moved = (
        num_tokens * hidden_size * 2             # xa
        + num_tokens * HC * hidden_size * 2      # residual
        + num_tokens * HC * 4                    # H_post_in
        + ihc_n * HC * hidden_size * 4           # w
        + 2 * 4                                  # hc_scale
        + ihc_n * 4                              # hc_base
        + num_tokens * HC * hidden_size * 2      # y
        + num_tokens * HC * 4                    # H_post_out
        + num_tokens * hidden_size * 2           # z
    )

    if fold_rms:
        fold_flops, fold_bytes = rms_fold_cost(num_tokens, hidden_size)
        flops += fold_flops
        bytes_moved += fold_bytes

    n = rotation_count(bytes_moved)
    xas = make_pool(n, (num_tokens, hidden_size), torch.bfloat16)
    residuals = make_pool(n, (num_tokens, HC, hidden_size), torch.bfloat16)
    H_post_ins = make_pool(n, (num_tokens, HC), torch.float32, torch.rand)
    ws = make_pool(n, (ihc_n, HC * hidden_size), torch.float32)
    hc_scale = torch.randn((2,), dtype=torch.float32, device="xpu")
    hc_base = torch.randn((ihc_n,), dtype=torch.float32, device="xpu")

    rms_eps = 1e-5
    hc_eps = 1e-6
    magnitude = 2.0
    rms_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device="xpu")
        if fold_rms else None
    )
    post_rms_eps = 1e-5 if fold_rms else 0.0

    def run(i):
        j = i % n
        return deepklox.ihc_fused_post_pre(
            xas[j], residuals[j], H_post_ins[j], ws[j], hc_scale, hc_base,
            rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps,
        )

    def run_ref(i):
        j = i % n
        return ihc_fused_post_pre_reference(
            xas[j], residuals[j], H_post_ins[j], ws[j], hc_scale, hc_base,
            rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps,
        )

    avg_s = benchmark_op(run, warmup, iters, n)
    ref_s = benchmark_op(run_ref, warmup, ref_iters, n) if ref_iters > 0 else None

    return avg_s, ref_s, flops, bytes_moved


def compute_metrics(latency_us: float, flops: float, bytes_moved: float):
    latency_s = latency_us / 1e6
    tflops = flops / latency_s / 1e12
    bandwidth = bytes_moved / latency_s / 1e9
    intensity = flops / bytes_moved if bytes_moved else 0.0
    return latency_us, tflops, bandwidth, intensity


def collect_rows(op_name, run_op, bench_cases, warmup, iters, ref_iters):
    rows = []
    for num_tokens, hidden_size in bench_cases:
        avg_s, ref_s, flops, bytes_moved = run_op(
            num_tokens, hidden_size, warmup, iters, ref_iters
        )
        latency_us, tflops, bandwidth, intensity = compute_metrics(
            avg_s, flops, bytes_moved
        )
        rows.append(
            (num_tokens, hidden_size, latency_us, ref_s, tflops, bandwidth, intensity)
        )
        # Hand the finished case to the regression harness (no-op outside it).
        reporter.record(f"{op_name}/T{num_tokens}_H{hidden_size}", latency_us,
                        metric="device", bw_gbs=bandwidth)
    return rows


def print_md_table(op_name: str, rows):
    """Print benchmark results as a Markdown table."""
    print(f"\n## {op_name}\n")
    print("| num_tokens | hidden_size | Latency (us) | Torch (us) | Speedup | TFLOPS | BW (GB/s) | Arith. Intensity |")
    print("|------------|-------------|--------------|------------|---------|--------|-----------|------------------|")
    for num_tokens, hidden_size, latency_us, ref_us, tflops, bandwidth, intensity in rows:
        ref_str = "n/a" if ref_us is None else f"{ref_us:.3f}"
        speedup = "n/a" if ref_us is None else f"{ref_us / latency_us:.2f}x"
        print(
            f"| {num_tokens:>10d} | {hidden_size:>11d} "
            f"| {latency_us:>12.3f} | {ref_str:>10} | {speedup:>7} | {tflops:>6.3f} "
            f"| {bandwidth:>9.3f} | {intensity:>16.3f} |"
        )


def print_rms_fold_overhead(op_name: str, plain_rows, folded_rows):
    """Cost of folding the following RMSNorm into the kernel vs. leaving it out."""
    plain_by_shape = {(t, h): latency for t, h, latency, *_ in plain_rows}

    print(f"\n## {op_name} RMSNorm fold overhead\n")
    print("| num_tokens | hidden_size | No fold (us) | Folded (us) | Overhead |")
    print("|------------|-------------|--------------|-------------|----------|")
    for tokens, hidden, folded_us, *_ in folded_rows:
        plain_us = plain_by_shape[(tokens, hidden)]
        print(
            f"| {tokens:>10d} | {hidden:>11d} | {plain_us:>12.3f} "
            f"| {folded_us:>11.3f} | {folded_us / plain_us:>7.2f}x |"
        )


def print_fused_comparison(pre_rows, post_rows, fused_rows, label="ihc_fused_post_pre"):
    """Compare separate pre/post execution with the fused kernel."""
    pre_by_shape = {(tokens, hidden): latency for tokens, hidden, latency, *_ in pre_rows}
    post_by_shape = {(tokens, hidden): latency for tokens, hidden, latency, *_ in post_rows}

    print(f"\n## {label} comparison\n")
    print("| num_tokens | hidden_size | Pre (us) | Post (us) | Pre + Post (us) | Fused (us) | Fused Speedup |")
    print("|------------|-------------|----------|-----------|-----------------|------------|---------------|")
    for tokens, hidden, fused_us, *_ in fused_rows:
        shape = (tokens, hidden)
        separate_us = pre_by_shape[shape] + post_by_shape[shape]
        speedup = separate_us / fused_us
        print(
            f"| {tokens:>10d} | {hidden:>11d} | {pre_by_shape[shape]:>8.3f} "
            f"| {post_by_shape[shape]:>9.3f} | {separate_us:>15.3f} "
            f"| {fused_us:>10.3f} | {speedup:>13.2f}x |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark iHC kernels on XPU (deepklox)")
    parser.add_argument(
        "--op",
        choices=[
            "ihc_pre",
            "ihc_post",
            "ihc_head",
            "ihc_fused_post_pre",
            "ihc_pre_rmsnorm",
            "ihc_fused_post_pre_rmsnorm",
            "all",
        ],
        default="all",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=None,
        help="only run cases with these num_tokens (default: all)",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        default=None,
        help="only run cases with these hidden_size (default: all)",
    )
    parser.add_argument(
        "--rotate-mb",
        type=int,
        default=0,
        help="0 (default): cold L2 comes from bench_gpu_time's sweep; >0 additionally "
        "cycles distinct inputs spanning this much traffic",
    )
    parser.add_argument(
        "--ref-iters",
        type=int,
        default=20,
        help="iterations for the torch baseline, which is much slower; 0 skips it",
    )
    args = parser.parse_args()

    _ROTATE_BYTES = args.rotate_mb * 1024 * 1024

    bench_cases = [
        (t, h) for (t, h) in BENCH_CASES
        if (args.tokens is None or t in args.tokens)
        and (args.hidden is None or h in args.hidden)
    ]
    if not bench_cases:
        raise SystemExit(
            f"no BENCH_CASES match --tokens {args.tokens} --hidden {args.hidden}"
        )

    torch.manual_seed(0)
    torch.set_default_device("xpu")

    operations = {
        "ihc_pre": run_ihc_pre,
        "ihc_post": run_ihc_post,
        "ihc_head": run_ihc_head,
        "ihc_fused_post_pre": run_ihc_fused_post_pre,
        # Folded RMSNorm variants; passing rms_weight also disables the split-K path.
        "ihc_pre_rmsnorm": functools.partial(run_ihc_pre, fold_rms=True),
        "ihc_fused_post_pre_rmsnorm": functools.partial(
            run_ihc_fused_post_pre, fold_rms=True
        ),
    }
    results = {}
    for op_name, run_op in operations.items():
        if args.op in (op_name, "all"):
            rows = collect_rows(
                op_name, run_op, bench_cases, args.warmup, args.iters, args.ref_iters
            )
            results[op_name] = rows
            print_md_table(op_name, rows)

    if all(op_name in results for op_name in ("ihc_pre", "ihc_post", "ihc_fused_post_pre")):
        print_fused_comparison(
            results["ihc_pre"], results["ihc_post"], results["ihc_fused_post_pre"]
        )

    if all(
        op_name in results
        for op_name in ("ihc_pre_rmsnorm", "ihc_post", "ihc_fused_post_pre_rmsnorm")
    ):
        print_fused_comparison(
            results["ihc_pre_rmsnorm"],
            results["ihc_post"],
            results["ihc_fused_post_pre_rmsnorm"],
            label="ihc_fused_post_pre_rmsnorm",
        )

    if "ihc_pre" in results and "ihc_pre_rmsnorm" in results:
        print_rms_fold_overhead(
            "ihc_pre", results["ihc_pre"], results["ihc_pre_rmsnorm"]
        )

    if "ihc_fused_post_pre" in results and "ihc_fused_post_pre_rmsnorm" in results:
        print_rms_fold_overhead(
            "ihc_fused_post_pre",
            results["ihc_fused_post_pre"],
            results["ihc_fused_post_pre_rmsnorm"],
        )
