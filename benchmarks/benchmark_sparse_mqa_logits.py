# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark sparse MQA logits (contiguous and paged fused cache) on XE3P.

Each preset is (num_requests, q_per_request, context_len, num_max_sparse_blocks):
query i of a request sees context_len + i KV tokens and S sampled blocks of it.

  python benchmarks/benchmark_sparse_mqa_logits.py contiguous
  python benchmarks/benchmark_sparse_mqa_logits.py paged --kernel fp4 --sbk 16
  python benchmarks/benchmark_sparse_mqa_logits.py paged --requests 128 --q-per-request 1 \
      --context-len 32768 --num-max-sparse-blocks 2048
"""

import argparse

import torch

try:
    from benchmarks import benchmark_mqa_logits
    from benchmarks.benchmark_mqa_logits import (
        benchmark_op,
        print_md_table,
        rotation_count,
    )
    from benchmarks.regression import reporter
except ModuleNotFoundError:
    import benchmark_mqa_logits
    from benchmark_mqa_logits import (
        benchmark_op,
        print_md_table,
        rotation_count,
    )
    from regression import reporter
from deepklox import (
    fp8_fp4_paged_sparse_mqa_logits,
    fp8_fp4_sparse_mqa_logits,
    get_paged_sparse_mqa_logits_metadata,
    get_sparse_mqa_logits_metadata,
)

NUM_HEADS = 32
HEAD_DIM = 128

# Prefill-like: few requests, many queries each.
CONTIGUOUS_PRESETS = [
    (1, 512, 32768, 2048),
    (4, 512, 32768, 2048),
    (2, 2048, 65536, 2048),
    (8, 1024, 16384, 1024),
]

# Decode-like: many requests, next_n queries each.
PAGED_PRESETS = [
    (32, 1, 32768, 2048),
    (128, 1, 32768, 2048),
    (256, 4, 32768, 2048),
    (1024, 2, 16384, 1024),
]


def _random_payload(shape, is_fp4, device):
    """Packed MXFP4 bytes, or finite e4m3 bytes (exponent field kept below 15)."""
    data = torch.randint(0, 256, shape, device=device, dtype=torch.uint8)
    if not is_fp4:
        data &= 0x77 | 0x80
    return data


def _random_scales(shape, device):
    """Packed UE8M0 x4 with exponents in [124, 130]."""
    e = torch.randint(124, 131, (*shape, 4), device=device, dtype=torch.int32)
    return e[..., 0] | (e[..., 1] << 8) | (e[..., 2] << 16) | (e[..., 3] << 24)


def _sampled_blocks(ctx, S, sbk, device):
    """Per row: a sorted random subset of min(S, num_blocks) blocks, padded with the last one."""
    rows = []
    for c in ctx:
        nb = -(-c // sbk)
        n = min(nb, S)
        blocks = torch.randperm(nb)[:n].sort().values if n < nb else torch.arange(nb)
        pad = blocks[-1:].expand(S - n) if n else torch.zeros(S, dtype=torch.long)
        rows.append(torch.cat([blocks, pad]))
    return torch.stack(rows).to(device=device, dtype=torch.int32)


def _queries(rows, is_fp4, device):
    elem_dim = HEAD_DIM // 2 if is_fp4 else HEAD_DIM
    dtype = torch.int8 if is_fp4 else torch.float8_e4m3fn
    q = _random_payload((rows, NUM_HEADS, elem_dim), is_fp4, device).view(dtype)
    return q, _random_scales((rows, NUM_HEADS), device)


def _flops_and_bytes(ctx, S, sbk, is_fp4):
    blocks = sum(min(S, -(-c // sbk)) for c in ctx)
    bytes_per_token = (HEAD_DIM // 2 if is_fp4 else HEAD_DIM) + 4
    flops = 2.0 * blocks * sbk * NUM_HEADS * HEAD_DIM
    # Gathered KV (every sparse block is read once per query) + bf16 logits written.
    gathered = blocks * sbk * (bytes_per_token + 2)
    return flops, gathered


def bench_contiguous(num_requests, q_per_request, context_len, S, is_fp4, sbk, args):
    device = "xpu"
    ctx, ks, ke = [], [], []
    base = 0
    for _ in range(num_requests):
        for i in range(q_per_request):
            ctx.append(context_len + i)
            ks.append(base)
            ke.append(base + context_len + i)
        base += -(-(context_len + q_per_request) // sbk) * sbk
    rows, num_kv = len(ctx), base
    elem_dim = HEAD_DIM // 2 if is_fp4 else HEAD_DIM
    dtype = torch.int8 if is_fp4 else torch.float8_e4m3fn
    # Distinct KV copies so repeated calls don't hit a warm L2.
    kvs = [(_random_payload((num_kv, elem_dim), is_fp4, device).view(dtype), _random_scales((num_kv,), device))
           for _ in range(rotation_count(num_kv * (elem_dim + 4)))]
    q = _queries(rows, is_fp4, device)
    weights = torch.randn(rows, NUM_HEADS, device=device).to(torch.bfloat16)
    ks_t = torch.tensor(ks, dtype=torch.int32, device=device)
    ke_t = torch.tensor(ke, dtype=torch.int32, device=device)
    indices = _sampled_blocks(ctx, S, sbk, device) + ks_t[:, None] // sbk
    metadata = get_sparse_mqa_logits_metadata(ks_t, ke_t, num_kv, indices, dtype, sbk, False)
    us = benchmark_op(lambda i: fp8_fp4_sparse_mqa_logits(q, kvs[i % len(kvs)], weights, metadata, S, sbk, False),
                      args.warmup, args.iters, len(kvs))
    return rows, us, _flops_and_bytes(ctx, S, sbk, is_fp4)


def bench_paged(num_requests, q_per_request, context_len, S, is_fp4, sbk, args):
    device = "xpu"
    page_kv = args.page_kv
    ctx = [context_len + i for _ in range(num_requests) for i in range(q_per_request)]
    rows = len(ctx)
    pages_per_req = -(-(context_len + q_per_request) // page_kv)
    num_pages = num_requests * pages_per_req
    elem_dim = HEAD_DIM // 2 if is_fp4 else HEAD_DIM
    page_stride = -(-page_kv * (elem_dim + 4) // 512) * 512
    caches = []
    for _ in range(rotation_count(num_pages * page_stride)):
        storage = _random_payload((num_pages, page_stride), is_fp4, device)
        storage[:, page_kv * elem_dim : page_kv * (elem_dim + 4)] = (
            _random_scales((num_pages, page_kv), device).view(torch.uint8))
        caches.append(storage.as_strided((num_pages, page_kv, 1, elem_dim + 4),
                                         (page_stride, elem_dim + 4, elem_dim + 4, 1)))
    # Random page placement, as a real allocator after some churn.
    perm = torch.randperm(num_pages, device=device, dtype=torch.int32).view(num_requests, pages_per_req)
    block_table = perm.repeat_interleave(q_per_request, dim=0).contiguous()
    q_fp, q_sf = _queries(rows, is_fp4, device)
    q = (q_fp.view(rows, 1, NUM_HEADS, elem_dim), q_sf.view(rows, 1, NUM_HEADS))
    weights = torch.randn(rows, NUM_HEADS, device=device).to(torch.bfloat16)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device=device)
    req_t = torch.arange(num_requests, dtype=torch.int32, device=device).repeat_interleave(q_per_request)
    indices = _sampled_blocks(ctx, S, sbk, device)
    dtype = torch.int8 if is_fp4 else torch.float8_e4m3fn
    metadata = get_paged_sparse_mqa_logits_metadata(ctx_t, block_table, req_t, page_kv, indices, dtype, sbk)
    us = benchmark_op(lambda i: fp8_fp4_paged_sparse_mqa_logits(q, caches[i % len(caches)], weights, metadata, S, sbk),
                      args.warmup, args.iters, len(caches))
    return rows, us, _flops_and_bytes(ctx, S, sbk, is_fp4)


def main():
    parser = argparse.ArgumentParser(description="Benchmark sparse MQA logits on XE3P.")
    parser.add_argument("mode", choices=["contiguous", "paged"])
    parser.add_argument("--kernel", nargs="+", choices=["fp4", "fp8"], default=["fp4", "fp8"])
    parser.add_argument("--sbk", nargs="+", type=int, choices=[8, 16], default=[16, 8])
    parser.add_argument("--page-kv", type=int, default=64, help="Tokens per cache page (paged).")
    parser.add_argument("--requests", type=int, default=None, help="Omit for presets.")
    parser.add_argument("--q-per-request", type=int, default=1)
    parser.add_argument("--context-len", type=int, default=32768)
    parser.add_argument("--num-max-sparse-blocks", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rotate-mb", type=int, default=256, help="Input rotation footprint (0 = off).")
    args = parser.parse_args()
    benchmark_mqa_logits._ROTATE_BYTES = args.rotate_mb * 1024 * 1024
    torch.manual_seed(args.seed)

    if args.requests is not None:
        presets = [(args.requests, args.q_per_request, args.context_len, args.num_max_sparse_blocks)]
    else:
        presets = CONTIGUOUS_PRESETS if args.mode == "contiguous" else PAGED_PRESETS
    run = bench_contiguous if args.mode == "contiguous" else bench_paged

    headers = ["kernel", "sbk", "requests", "q/req", "context", "S", "rows", "latency (us)", "TFLOPS",
               "gathered GB/s"]
    table = []
    for kernel in args.kernel:
        for sbk in args.sbk:
            for preset in presets:
                case = (f"{args.mode}/{kernel}/sbk{sbk}_R{preset[0]}_Q{preset[1]}"
                        f"_C{preset[2]}_S{preset[3]}"
                        + (f"_P{args.page_kv}" if args.mode == "paged" else ""))
                try:
                    rows, us, (flops, gathered) = run(*preset, kernel == "fp4", sbk, args)
                except torch.OutOfMemoryError as exc:
                    if not reporter.enabled():
                        raise
                    reporter.record(case, None, metric="device", status=reporter.status_for(exc) or "SKIP", note=str(exc))
                    table.append([kernel, str(sbk), *map(str, preset[:2]), str(preset[2]), str(preset[3]),
                                  "-", f"SKIP ({exc})", "-", "-"])
                    torch.xpu.empty_cache()
                    continue
                reporter.record(case, us, metric="device", tflops=flops / us * 1e-6,
                                bw_gbs=gathered / us * 1e-3)
                table.append([kernel, str(sbk), *map(str, preset[:2]), str(preset[2]), str(preset[3]), str(rows),
                              f"{us:.1f}", f"{flops / us * 1e-6:.1f}", f"{gathered / us * 1e-3:.0f}"])
                torch.xpu.empty_cache()
    title = f"sparse MQA logits ({args.mode}" + (f", page_kv={args.page_kv})" if args.mode == "paged" else ")")
    print_md_table(title, headers, table)


if __name__ == "__main__":
    main()
