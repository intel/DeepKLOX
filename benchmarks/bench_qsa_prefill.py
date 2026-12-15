# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA stage-4 prefill benchmark with vLLM-shaped inputs.

Builds the index lists the way vLLM's ``qsa_expand_block_indices`` does for a
causal prefill: each row at position ``p`` selects the top ``block_topk``
visible compression groups (all of them while ``(p + 1) // ratio`` fits in the
budget), expanded to ``ratio`` tokens each, followed by the incomplete causal
tail.  Rows are score-ordered, not position-ordered, like upstream.

    ZE_AFFINITY_MASK=4 python benchmarks/bench_qsa_prefill.py --ctx 4096

--blocks calls qsa_sparse_paged_attention_blocks with the top-k blocks instead
of their token ids; --ctx C --query-len Q makes the rows the last Q positions
of a C-token context.
"""

import argparse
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

HEAD_DIM = 256
BLOCK_TOPK = 512
RATIO = 4
WIDTH = BLOCK_TOPK * RATIO + RATIO - 1  # 2051
CHECK_ATOL = 3e-2  # as tests/test_qsa.py


def select_blocks(ctx, rows, row0, gen, mode, device):
    """[rows, BLOCK_TOPK] int32 top-k block ids in score order for the query
    positions row0.., and the positions."""
    groups = ctx // RATIO
    pos = torch.arange(row0, row0 + rows, device=device)
    col = torch.arange(max(groups, 1), device=device)
    if mode == "random":
        scores = torch.rand(rows, groups, generator=gen, device=device)
    else:
        # Correlated selection: a per-request importance profile shared by all
        # rows, a recency bump, and per-row noise.
        imp = torch.randn(groups, generator=gen, device=device)
        noise = torch.randn(rows, groups, generator=gen, device=device)
        dist = (pos[:, None] // RATIO - col[None, :]).clamp(min=0).float()
        scores = 1.0 * imp[None, :] + 0.5 * noise + 2.0 * torch.exp(-dist / 64.0)
    visible = (pos + 1) // RATIO
    scores = scores.masked_fill(col[None, :] >= visible[:, None], -float("inf"))
    k = min(BLOCK_TOPK, groups)
    sel = torch.topk(scores, k, dim=-1, sorted=True).indices.to(torch.int32)
    if k < BLOCK_TOPK:
        sel = torch.cat(
            [sel, torch.zeros(rows, BLOCK_TOPK - k, dtype=torch.int32, device=device)],
            dim=1,
        )
    return sel, pos


def expand_blocks(sel, pos, ctx, device):
    """[rows, WIDTH] int32 logical token ids of the blocks sel at positions pos."""
    visible = (pos + 1) // RATIO
    complete = visible.clamp(max=BLOCK_TOPK)
    cols = torch.arange(WIDTH, device=device)
    expanded = complete[:, None] * RATIO
    is_exp = cols[None, :] < expanded
    rank = (cols // RATIO).clamp(max=BLOCK_TOPK - 1)
    tok_exp = sel[:, rank] * RATIO + (cols % RATIO)[None, :]
    tail_start = visible * RATIO
    tail_count = pos + 1 - tail_start
    toff = cols[None, :] - expanded
    is_tail = (~is_exp) & (toff < tail_count[:, None]) & (toff < RATIO - 1)
    tok = torch.where(is_exp, tok_exp, tail_start[:, None] + toff)
    valid = (is_exp | is_tail) & (tok >= 0) & (tok < ctx)
    return torch.where(valid, tok, -1).to(torch.int32)


def make_indices(ctx, rows, row0, gen, mode, device):
    """[rows, WIDTH] int32 logical token ids for query positions row0.."""
    sel, pos = select_blocks(ctx, rows, row0, gen, mode, device)
    return expand_blocks(sel, pos, ctx, device)


def make_inputs(args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    ctx, page = args.ctx, args.page_size
    num_reqs = args.num_reqs
    rows_per_req = args.query_len or ctx
    pages_per_req = math.ceil(ctx / page)
    total_pages = num_reqs * pages_per_req + 3

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=device).to(torch.bfloat16)

    rows = num_reqs * rows_per_req
    q = rand(rows, args.heads, HEAD_DIM)
    k_cache = rand(total_pages, page, args.kv_heads, HEAD_DIM)
    v_cache = rand(total_pages, page, args.kv_heads, HEAD_DIM)
    perm = torch.randperm(total_pages, generator=gen, device=device)[
        : num_reqs * pages_per_req
    ]
    block_table = perm.to(torch.int32).view(num_reqs, pages_per_req)
    blocks, positions = [], []
    for _ in range(num_reqs):
        sel, pos = select_blocks(
            ctx, rows_per_req, ctx - rows_per_req, gen, args.mode, device
        )
        blocks.append(sel)
        positions.append(pos)
    idx = torch.cat(
        [expand_blocks(sel, pos, ctx, device) for sel, pos in zip(blocks, positions)]
    )
    blocks = (
        torch.cat(blocks),
        torch.cat(positions),
        torch.full((num_reqs,), ctx, dtype=torch.int32, device=device),
        torch.arange(rows, dtype=torch.int64, device=device),
    )
    t2r = (
        torch.arange(num_reqs, dtype=torch.int32, device=device)
        .repeat_interleave(rows_per_req)
        .contiguous()
    )
    return q, k_cache, v_cache, idx, block_table, t2r, blocks


def reference(q, k_cache, v_cache, idx, block_table, t2r, rows):
    num_kv = k_cache.shape[2]
    page = k_cache.shape[1]
    group = q.shape[1] // num_kv
    flat_k = k_cache.reshape(-1, num_kv, HEAD_DIM)
    flat_v = v_cache.reshape(-1, num_kv, HEAD_DIM)
    out = torch.zeros(len(rows), q.shape[1], HEAD_DIM, device=q.device)
    for i, r in enumerate(rows.tolist()):
        tok = idx[r][idx[r] >= 0].long()
        if tok.numel() == 0:
            continue
        req = int(t2r[r])
        phys = block_table[req, tok // page].long() * page + tok % page
        keys = flat_k[phys].float()
        vals = flat_v[phys].float()
        qq = q[r].float().view(num_kv, group, HEAD_DIM)
        logits = torch.einsum("kgd,tkd->kgt", qq, keys) * HEAD_DIM**-0.5
        out[i] = torch.einsum(
            "kgt,tkd->kgd", torch.softmax(logits, -1), vals
        ).reshape(-1, HEAD_DIM)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--query-len", type=int, default=0, help="0 = whole prefill")
    p.add_argument("--num-reqs", type=int, default=1)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=1)
    p.add_argument("--page-size", type=int, default=832)
    p.add_argument("--mode", choices=("random", "corr"), default="random")
    p.add_argument("--blocks", action="store_true", help="the blocks entry point")
    add_bench_args(p, warmup=3, iters=10)
    p.add_argument("--check-rows", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()

    device = torch.device("xpu")
    q, k, v, idx, bt, t2r, blocks = make_inputs(args, device)
    out = torch.empty_like(q)

    def fn():
        if args.blocks:
            deepklox.qsa_sparse_paged_attention_blocks(
                q, k, v, *blocks[:3], blocks[3], RATIO, bt, t2r, out
            )
        else:
            deepklox.qsa_sparse_paged_attention(q, k, v, idx, bt, t2r, out)

    fn()
    torch.xpu.synchronize()
    rows = q.shape[0]
    pairs = int((idx >= 0).sum())
    check_ok = True
    if args.check_rows:
        g = torch.Generator().manual_seed(1)
        sel = torch.randperm(rows, generator=g)[: args.check_rows]
        sel = torch.cat([sel, torch.tensor([0, 1, 2, 3, rows - 1])]).unique()
        ref = reference(q, k, v, idx, bt, t2r, sel.to(device))
        err = (out[sel.to(device)].float() - ref).abs().max().item()
        print(f"check {len(sel)} rows: max_abs_err={err:.3e}")
        check_ok = err <= CHECK_ATOL

    times_ms = bench_gpu_time(fn, **bench_kwargs(args))
    ms = sum(times_ms) / len(times_ms)
    print(bench_mode_line(args))
    kv_gb = pairs * args.kv_heads * HEAD_DIM * 2 * 2 / 1e9
    flops = pairs * args.heads * HEAD_DIM * 4
    print(
        f"ctx={args.ctx} rows={rows} heads={args.heads}/{args.kv_heads} "
        f"page={args.page_size} mode={args.mode} pairs={pairs / 1e6:.2f}M: "
        f"{ms:.3f} ms  ({kv_gb / ms:.2f} TB/s sel-KV, "
        f"{flops / ms / 1e9:.1f} TFLOP/s)"
    )

    case = (
        f"prefill/C{args.ctx}_Q{args.query_len or args.ctx}_R{args.num_reqs}"
        f"_H{args.heads}-{args.kv_heads}_P{args.page_size}_{args.mode}"
    )
    reporter.record(
        case + ("_blocks" if args.blocks else ""),
        ms * 1e3, metric="e2e", status="OK" if check_ok else "CHECK_FAIL",
        tflops=flops / ms / 1e9, bw_gbs=kv_gb / ms * 1e3,
    )

    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
            fn()
            torch.xpu.synchronize()
        print(prof.key_averages().table(sort_by="self_xpu_time_total", row_limit=8))


if __name__ == "__main__":
    main()
