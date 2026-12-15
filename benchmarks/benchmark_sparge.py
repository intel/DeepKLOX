# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparge attention end-to-end (route + block-sparse kernel) vs the dense kernel.

    python benchmarks/benchmark_sparge.py --backend sage_v3_hybrid \
        --heads 40 --seq 76800 --topk 1.0,0.5,0.2
    python benchmarks/benchmark_sparge.py --backend fa --causal --seq 32768

``topk`` is the fraction of K blocks kept (1.0 still runs the sparse walk over
every block). Times are end-to-end per call; the router share is printed
separately. ``eff`` TFLOPS is the dense 4*B*H*S^2*D (halved if causal) over the
end-to-end time; ``kernel`` TFLOPS is the FLOPs of the kept blocks over the
block-sparse kernel time alone.
"""

import argparse
from statistics import mean

import torch

from deepklox import sparge_interface as sp

try:
    from .utils import bench_gpu_time
except ImportError:
    from utils import bench_gpu_time


def _dense(backend, q, k, v, causal):
    if backend == "sage_v3_hybrid":
        from deepklox import sageattn_v3_hybrid

        return lambda: sageattn_v3_hybrid(q, k, v, sparsity=0.0)
    if backend == "sage_v3_pure":
        from deepklox import sageattn_v3

        return lambda: sageattn_v3(q, k, v, sparsity=0.0)
    # flash_attn_varlen_func always selects varlen, which XE3 prefill rejects.
    from deepklox import _C

    _, _, S, _ = q.shape
    # _C.fwd reads 4D tensors as [B, S, H, D]; the benchmark builds [B, H, S, D].
    qd, kd, vd = (t.transpose(1, 2).contiguous() for t in (q, k, v))

    def run():
        out, softmax_lse, _, _ = _C.fwd(
            qd, kd, vd,
            None, None,                      # k_new, v_new
            None, None,                      # qv, out
            None, None, None,                # cu_seqlens_q, cu_seqlens_k, cu_seqlens_k_new
            None, None,                      # seqused_q, seqused_k
            S, S,                            # max_seqlen_q, max_seqlen_k
            None, None, None,                # page_table, kv_batch_idx, leftpad_k
            None, None, None,                # rotary_cos, rotary_sin, seqlens_rotary
            None, None, None,                # q/k/v descale
            None,                            # softmax_scale
            None,                            # sinks
            causal,
            -1, -1, 0, 0.0, True,            # window L/R, chunk, softcap, rotary_interleaved
            None, 1, None, 0,                # scheduler_metadata, num_splits, pack_gqa, sm_margin
        )
        return out

    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=sp.BACKENDS, default="sage_v3_hybrid")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--seq", type=int, default=76800)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--k-block", type=int, default=sp.DEFAULT_K_BLOCK_SIZE)
    parser.add_argument("--topk", default="1.0,0.5,0.3,0.2")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    torch.manual_seed(0)
    shape = (args.batch, args.heads, args.seq, args.head_dim)
    q, k, v = (torch.randn(shape, dtype=torch.bfloat16, device="xpu") for _ in range(3))
    blk_q, _ = sp.block_shape(args.backend, args.head_dim, args.causal)

    dense_ms = mean(bench_gpu_time(_dense(args.backend, q, k, v, args.causal),
                                   dry_run_iters=3, repeat_iters=args.iters))
    flops = 4 * args.batch * args.heads * args.seq * args.seq * args.head_dim
    if args.causal:
        flops //= 2
    tflops = lambda f, ms: f / (ms * 1e-3) / 1e12  # noqa: E731
    print(f"{args.backend} B={args.batch} H={args.heads} S={args.seq} D={args.head_dim} "
          f"causal={args.causal} BLK_Q={blk_q} k_block={args.k_block}")
    print(f"dense: {dense_ms:.3f} ms ({tflops(flops, dense_ms):.1f} TFLOPS)")
    for topk in (float(t) for t in args.topk.split(",")):
        route = lambda: sp.sparge_route(  # noqa: E731
            q, k, q_block=blk_q, k_block=args.k_block, topk=topk, is_causal=args.causal)
        run = lambda: sp.sparge_attn(  # noqa: E731
            q, k, v, topk=topk, backend=args.backend, is_causal=args.causal,
            k_block_size=args.k_block)
        index, count = route()
        kernel = lambda: sp.block_sparse_attn(  # noqa: E731
            q, k, v, index, count, k_block_size=args.k_block, backend=args.backend,
            is_causal=args.causal, validate=False)
        route_ms = mean(bench_gpu_time(route, dry_run_iters=3, repeat_iters=args.iters))
        kernel_ms = mean(bench_gpu_time(kernel, dry_run_iters=3, repeat_iters=args.iters))
        total_ms = mean(bench_gpu_time(run, dry_run_iters=3, repeat_iters=args.iters))
        _, sparsity = sp.sparge_attn(q, k, v, topk=topk, backend=args.backend,
                                     is_causal=args.causal, k_block_size=args.k_block,
                                     return_sparsity=True)
        print(f"topk={topk:.2f} sparsity={sparsity:.3f}: {total_ms:.3f} ms "
              f"(router {route_ms:.3f} ms, kernel {kernel_ms:.3f} ms) "
              f"speedup {dense_ms / total_ms:.3f}x | eff {tflops(flops, total_ms):.1f} TFLOPS, "
              f"kernel {tflops(flops * (1.0 - sparsity), kernel_ms):.1f} TFLOPS")


if __name__ == "__main__":
    main()
