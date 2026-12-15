# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA benchmarks: deepklox SYCL vs Triton.

Covers stage 3 (``qsa_mqa_paged``, the indexer scoring pass) and stage 4
(``qsa_sparse_paged_attention``).  The Triton baseline is imported from an
external checkout, e.g.

    python benchmarks/benchmark_qsa.py \
        --triton-path ~/qwen3-next/qwen4exp-kernel-bench
"""

import argparse
import importlib.util
import math
import sys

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

HEAD_DIM = 256
PAGE_SIZE = 64
INDEXER_BUDGET = 2048
COMPRESS_RATIO = 4
QSA_OUTPUT_WIDTH = INDEXER_BUDGET + COMPRESS_RATIO - 1  # 2051

# The indexer projection is replicated, so these do not shard with TP.
INDEXER_N_HEADS = 4
INDEXER_HEAD_DIM = 128

CONTEXT_LENGTHS = (1500, 4096, 8192)

DECODE_BATCHES = (1, 8, 32, 128)
# TP=1 -> 24/2 and TP=2 -> 12/1 are both HEAD_GROUP_NUM 12; TP=4 is 6.
TP_SHARDS = {1: (24, 2), 2: (12, 1), 4: (6, 1)}


def load_triton_ops(path):
    if path is None:
        return {}
    sys.path.insert(0, path)
    try:
        spec = importlib.util.find_spec("kernels.qsa")
        if spec is None:
            return {}
        from kernels import qsa as triton_qsa

        return {
            "attn": getattr(triton_qsa, "qsa_sparse_paged_attention", None),
            "mqa": getattr(triton_qsa, "qsa_mqa_paged", None),
        }
    except Exception as exc:  # noqa: BLE001 - baseline is optional
        print(f"[warn] Triton baseline unavailable: {exc}")
        return {}


def make_inputs(num_reqs, ctx_len, num_heads, num_kv_heads, width, device, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pages_per_req = math.ceil(ctx_len / PAGE_SIZE)
    total_pages = num_reqs * pages_per_req

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )

    visible = min(ctx_len, width)
    indices = torch.full((num_reqs, width), -1, dtype=torch.int32)
    for row in range(num_reqs):
        indices[row, :visible] = torch.randperm(ctx_len, generator=gen)[
            :visible
        ].to(torch.int32)

    return {
        "q": rand(num_reqs, num_heads, HEAD_DIM),
        "k_cache": rand(total_pages, PAGE_SIZE, num_kv_heads, HEAD_DIM),
        "v_cache": rand(total_pages, PAGE_SIZE, num_kv_heads, HEAD_DIM),
        "logical_indices": indices.to(device),
        "block_table": torch.arange(total_pages, dtype=torch.int32)
        .view(num_reqs, pages_per_req)
        .to(device),
        "token_to_req": torch.arange(num_reqs, dtype=torch.int32).to(device),
        "visible": visible,
    }


def make_mqa_inputs(num_reqs, ctx_len, device, seed=0):
    """Inputs for stage 3, whose cache holds one pooled key per group."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    compressed_len = ctx_len // COMPRESS_RATIO
    pages_per_req = math.ceil(compressed_len / PAGE_SIZE)
    total_pages = num_reqs * pages_per_req

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(
            device=device, dtype=torch.bfloat16
        )

    return {
        "q": rand(num_reqs, INDEXER_N_HEADS, INDEXER_HEAD_DIM),
        "k_cache": rand(total_pages, PAGE_SIZE, 1, INDEXER_HEAD_DIM),
        "page_table": torch.randperm(total_pages, generator=gen)
        .to(torch.int32)
        .view(num_reqs, pages_per_req)
        .to(device),
        "token_to_req": torch.arange(num_reqs, dtype=torch.int32).to(device),
        "query_positions": torch.full(
            (num_reqs,), ctx_len - 1, dtype=torch.int32
        ).to(device),
        "sequence_lengths": torch.full((num_reqs,), ctx_len, dtype=torch.int32).to(
            device
        ),
        "visible_blocks": torch.full(
            (num_reqs,), compressed_len, dtype=torch.int32
        ).to(device),
        "visible": compressed_len,
    }


def benchmark_op(fn, args):
    """Mean microseconds per call (bench_gpu_time, cold L2 before each)."""
    ms = bench_gpu_time(fn, **bench_kwargs(args))
    return sum(ms) / len(ms) * 1e3




def run_case(data, triton_fn, num_heads, bench_args):
    out = torch.empty_like(data["q"])
    args = (
        data["q"],
        data["k_cache"],
        data["v_cache"],
        data["logical_indices"],
        data["block_table"],
        data["token_to_req"],
    )

    xpu_us = benchmark_op(
        lambda: deepklox.qsa_sparse_paged_attention(*args, out), bench_args
    )

    triton_us = None
    if triton_fn is not None:
        ref_out = torch.empty_like(data["q"])
        triton_us = benchmark_op(lambda: triton_fn(*args, ref_out), bench_args)
        deepklox.qsa_sparse_paged_attention(*args, out)
        triton_fn(*args, ref_out)
        torch.xpu.synchronize()
        max_diff = (out.float() - ref_out.float()).abs().max().item()
    else:
        max_diff = float("nan")

    rows = data["q"].shape[0]
    num_kv_heads = data["k_cache"].shape[2]
    visible = data["visible"]
    flops = 4.0 * rows * num_heads * HEAD_DIM * visible
    # Every selected token is read once as K and once as V, per KV head.
    kv_bytes = rows * num_kv_heads * visible * HEAD_DIM * 2 * 2

    return {
        "xpu_us": xpu_us,
        "triton_us": triton_us,
        "tflops": flops / (xpu_us * 1e-6) / 1e12,
        "gbps": kv_bytes / (xpu_us * 1e-6) / 1e9,
        "max_diff": max_diff,
    }


def run_mqa_case(data, triton_fn, bench_args):
    args = (
        data["q"],
        data["k_cache"],
        data["page_table"],
        data["token_to_req"],
        data["visible_blocks"],
    )
    # Upstream Triton still derives visible_blocks itself and returns it.
    triton_args = (
        data["q"],
        data["k_cache"],
        data["page_table"],
        data["token_to_req"],
        data["query_positions"],
        data["sequence_lengths"],
        COMPRESS_RATIO,
    )

    xpu_us = benchmark_op(lambda: deepklox.qsa_mqa_paged(*args), bench_args)

    triton_us = None
    max_diff = float("nan")
    if triton_fn is not None:
        triton_us = benchmark_op(lambda: triton_fn(*triton_args), bench_args)
        logits = deepklox.qsa_mqa_paged(*args)
        ref_logits, _ = triton_fn(*triton_args)
        torch.xpu.synchronize()
        # Masked columns are -inf in both, and inf - inf would be NaN.
        visible = data["visible"]
        max_diff = (
            (logits[:, :visible] - ref_logits[:, :visible]).abs().max().item()
        )

    rows = data["q"].shape[0]
    num_heads = data["q"].shape[1]
    head_dim = data["q"].shape[2]
    visible = data["visible"]
    flops = 2.0 * rows * num_heads * head_dim * visible
    # Each scored key is read once and reused across every query head.
    kv_bytes = rows * visible * head_dim * 2

    return {
        "xpu_us": xpu_us,
        "triton_us": triton_us,
        "tflops": flops / (xpu_us * 1e-6) / 1e12,
        "gbps": kv_bytes / (xpu_us * 1e-6) / 1e9,
        "max_diff": max_diff,
    }


def print_table(rows):
    header = (
        f"{'shape':<44} {'xpu us':>10} {'triton us':>10} {'speedup':>8} "
        f"{'TFLOPS':>8} {'GB/s':>8} {'maxdiff':>9}"
    )
    print(header)
    print("-" * len(header))
    for shape, r in rows:
        t = r["triton_us"]
        triton_str = f"{t:10.1f}" if t is not None else f"{'-':>10}"
        speed_str = f"{t / r['xpu_us']:7.2f}x" if t is not None else f"{'-':>8}"
        print(
            f"{shape:<44} {r['xpu_us']:10.1f} {triton_str} {speed_str} "
            f"{r['tflops']:8.2f} {r['gbps']:8.1f} {r['max_diff']:9.4f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--triton-path", default=None)
    add_bench_args(parser, warmup=5, iters=20)
    parser.add_argument("--tp", type=int, nargs="+", default=[4])
    parser.add_argument("--batches", type=int, nargs="+", default=list(DECODE_BATCHES))
    parser.add_argument(
        "--stage", choices=["mqa", "attn", "all"], default="all",
        help="mqa = indexer scoring, attn = sparse paged attention.",
    )
    parser.add_argument(
        "--ctx", type=int, nargs="+", default=[1500],
        help="KV cache allocation is 2*bs*ctx*kvh*256*2 B; 32768x128 is ~8.6 GB.",
    )
    args = parser.parse_args()

    device = torch.device("xpu")
    triton_ops = load_triton_ops(args.triton_path)

    if args.stage in ("mqa", "all"):
        rows = []
        for ctx_len in args.ctx:
            for batch in args.batches:
                data = make_mqa_inputs(batch, ctx_len, device)
                shape = (
                    f"bs={batch} ctx={ctx_len} "
                    f"h={INDEXER_N_HEADS}/1 d={INDEXER_HEAD_DIM} "
                    f"cols={data['visible']}"
                )
                case = (f"mqa/B{batch}_C{ctx_len}_H{INDEXER_N_HEADS}"
                        f"_D{INDEXER_HEAD_DIM}")
                try:
                    r = run_mqa_case(data, triton_ops.get("mqa"),
                                     args)
                    rows.append((shape, r))
                    reporter.record(case, r["xpu_us"], metric="e2e",
                                    tflops=r["tflops"], bw_gbs=r["gbps"])
                except RuntimeError as exc:
                    print(f"[skip] {shape}: {exc}")
                    reporter.record(case, None, metric="e2e",
                                    status=reporter.status_for(exc) or "SKIP", note=str(exc))
                del data
                torch.xpu.empty_cache()

        print("qsa_mqa_paged (stage 3: indexer scoring)")
        print(bench_mode_line(args))
        print_table(rows)

    if args.stage in ("attn", "all"):
        rows = []
        for tp in args.tp:
            num_heads, num_kv_heads = TP_SHARDS[tp]
            for ctx_len in args.ctx:
                for batch in args.batches:
                    data = make_inputs(
                        batch, ctx_len, num_heads, num_kv_heads,
                        QSA_OUTPUT_WIDTH, device,
                    )
                    shape = (
                        f"tp={tp} bs={batch} ctx={ctx_len} "
                        f"h={num_heads}/{num_kv_heads} topk={QSA_OUTPUT_WIDTH}"
                    )
                    case = (f"attn/TP{tp}_B{batch}_C{ctx_len}"
                            f"_H{num_heads}-{num_kv_heads}_W{QSA_OUTPUT_WIDTH}")
                    try:
                        r = run_case(data, triton_ops.get("attn"),
                                     num_heads, args)
                        rows.append((shape, r))
                        reporter.record(case, r["xpu_us"], metric="e2e",
                                        tflops=r["tflops"], bw_gbs=r["gbps"])
                    except RuntimeError as exc:
                        print(f"[skip] {shape}: {exc}")
                        reporter.record(case, None, metric="e2e",
                                        status=reporter.status_for(exc) or "SKIP", note=str(exc))
                    del data
                    torch.xpu.empty_cache()

        if args.stage == "all":
            print()
        print("qsa_sparse_paged_attention (stage 4)")
        print_table(rows)


if __name__ == "__main__":
    main()