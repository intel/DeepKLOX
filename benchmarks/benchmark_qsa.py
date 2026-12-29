# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA benchmarks: stage 3 indexer scoring and stage 4 sparse paged attention.

Covers:
  - ``--stage mqa``    : ``qsa_mqa_paged`` (indexer scoring, optional Triton ref)
  - ``--stage attn``   : ``qsa_sparse_paged_attention`` (decode sweep, optional Triton ref)
  - ``--stage all``    : ``mqa`` + ``attn``
  - ``--stage sparse`` : causal top-k block-selected prefill / decode
                         (``bf16`` / ``fp8`` / ``fp8_kv``, token-id or ``--blocks``)

Examples:
    python benchmarks/benchmark_qsa.py --stage all --tp 2 --batches 1 32 --ctx 4096
    python benchmarks/benchmark_qsa.py --stage sparse --ctx 32768 102400 --heads 12 --page-size 1664 --dtype bf16 fp8 fp8_kv
    python benchmarks/benchmark_qsa.py --stage sparse --ctx 32768 102400 --num-reqs 10 --query-len 4 --heads 12 --page-size 1664 --dtype bf16 fp8_kv --timer graph
"""

import argparse
import importlib.util
import math
import statistics
import sys

import torch

import deepklox

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import add_bench_args, bench_gpu_time, bench_kwargs, bench_mode_line

HEAD_DIM = 256
PAGE_SIZE = 64
BLOCK_TOPK = 512
COMPRESS_RATIO = 4
INDEXER_BUDGET = BLOCK_TOPK * COMPRESS_RATIO  # 2048
QSA_OUTPUT_WIDTH = INDEXER_BUDGET + COMPRESS_RATIO - 1  # 2051
INDEX_CHUNK_ROWS = 2048
FP8_MAX = 448.0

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


def benchmark_op(fn, args, input_args=()):
    """Median microseconds per call (bench_gpu_time, cold L2 before each)."""
    ms = bench_gpu_time(fn, input_args=input_args, **bench_kwargs(args))
    return statistics.median(ms) * 1e3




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
        deepklox.qsa_sparse_paged_attention, bench_args, input_args=(*args, out)
    )

    triton_us = None
    if triton_fn is not None:
        ref_out = torch.empty_like(data["q"])
        triton_us = benchmark_op(triton_fn, bench_args, input_args=(*args, ref_out))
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

    xpu_us = benchmark_op(deepklox.qsa_mqa_paged, bench_args, input_args=args)

    triton_us = None
    max_diff = float("nan")
    if triton_fn is not None:
        triton_us = benchmark_op(triton_fn, bench_args, input_args=triton_args)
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


def _select_blocks_chunk(ctx, rows, row0, gen, mode, device, imp=None):
    """[rows, BLOCK_TOPK] int32 top-k block ids in score order for positions row0.."""
    groups = ctx // COMPRESS_RATIO
    pos = torch.arange(row0, row0 + rows, device=device)
    col = torch.arange(max(groups, 1), device=device)
    if mode == "random":
        scores = torch.rand(rows, groups, generator=gen, device=device)
    else:
        if imp is None:
            imp = torch.randn(groups, generator=gen, device=device)
        noise = torch.randn(rows, groups, generator=gen, device=device)
        dist = (pos[:, None] // COMPRESS_RATIO - col[None, :]).clamp(min=0).float()
        scores = 1.0 * imp[None, :] + 0.5 * noise + 2.0 * torch.exp(-dist / 64.0)
    visible = (pos + 1) // COMPRESS_RATIO
    scores = scores.masked_fill(col[None, :] >= visible[:, None], -float("inf"))
    k = min(BLOCK_TOPK, groups)
    sel = torch.topk(scores, k, dim=-1, sorted=True).indices.to(torch.int32)
    if k < BLOCK_TOPK:
        sel = torch.cat(
            [sel, torch.zeros(rows, BLOCK_TOPK - k, dtype=torch.int32, device=device)],
            dim=1,
        )
    return sel, pos


def _expand_blocks(sel, pos, ctx, device):
    """[rows, QSA_OUTPUT_WIDTH] int32 logical token ids for blocks sel at positions pos."""
    visible = (pos + 1) // COMPRESS_RATIO
    complete = visible.clamp(max=BLOCK_TOPK)
    cols = torch.arange(QSA_OUTPUT_WIDTH, device=device)
    expanded = complete[:, None] * COMPRESS_RATIO
    is_exp = cols[None, :] < expanded
    rank = (cols // COMPRESS_RATIO).clamp(max=BLOCK_TOPK - 1)
    tok_exp = sel[:, rank].long() * COMPRESS_RATIO + (cols % COMPRESS_RATIO)[None, :]
    tail_start = visible * COMPRESS_RATIO
    tail_count = pos + 1 - tail_start
    toff = cols[None, :] - expanded
    is_tail = (~is_exp) & (toff < tail_count[:, None]) & (toff < COMPRESS_RATIO - 1)
    tok = torch.where(is_exp, tok_exp, tail_start[:, None] + toff)
    valid = (is_exp | is_tail) & (tok >= 0) & (tok < ctx)
    return torch.where(valid, tok, -1).to(torch.int32)


def _quantize_fp8(tensor):
    amax = tensor.detach().float().abs().amax().item()
    scale = amax / FP8_MAX if amax > 0 else 1.0
    quantized = (
        (tensor.float() / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    )
    return quantized.contiguous(), scale


def _reference_sparse_rows(
    q, k_cache, v_cache, idx, block_table, t2r, rows, scales
):
    page = k_cache.shape[1]
    num_kv = k_cache.shape[2]
    head_dim = k_cache.shape[3]
    group = q.shape[1] // num_kv
    flat_k = k_cache.reshape(-1, num_kv, head_dim)
    flat_v = v_cache.reshape(-1, num_kv, head_dim)
    q_scale = scales.get("q_scale", 1.0)
    k_scale = scales.get("k_scale", 1.0)
    v_scale = scales.get("v_scale", 1.0)
    sm_scale = head_dim**-0.5
    out = torch.zeros(len(rows), q.shape[1], head_dim, device=q.device)
    for i, r in enumerate(rows.tolist()):
        tok = idx[r][idx[r] >= 0].long()
        if tok.numel() == 0:
            continue
        req = int(t2r[r])
        phys = block_table[req, tok // page].long() * page + tok % page
        keys = flat_k[phys].float() * k_scale
        vals = flat_v[phys].float() * v_scale
        qq = (q[r].float() * q_scale).view(num_kv, group, head_dim)
        logits = torch.einsum("kgd,tkd->kgt", qq, keys) * sm_scale
        out[i] = torch.einsum(
            "kgt,tkd->kgd", torch.softmax(logits, -1), vals
        ).reshape(-1, head_dim)
    return out


def _make_sparse_inputs(ctx, dtype_name, args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    page = args.page_size
    num_reqs = args.num_reqs
    rows_per_req = args.query_len or ctx
    if rows_per_req > ctx:
        raise ValueError(f"query_len ({rows_per_req}) must not exceed ctx ({ctx})")
    pages_per_req = math.ceil(ctx / page)
    total_pages = num_reqs * pages_per_req

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=device).to(torch.bfloat16)

    rows = num_reqs * rows_per_req
    q = rand(rows, args.heads, HEAD_DIM)
    k_cache = rand(total_pages, page, args.kv_heads, HEAD_DIM)
    v_cache = rand(total_pages, page, args.kv_heads, HEAD_DIM)
    block_table = (
        torch.randperm(total_pages, generator=gen, device=device)
        .to(torch.int32)
        .view(num_reqs, pages_per_req)
        .contiguous()
    )

    groups = ctx // COMPRESS_RATIO
    sel_chunks, pos_chunks, idx_chunks = [], [], []
    row0_req = ctx - rows_per_req
    for _ in range(num_reqs):
        imp = (
            torch.randn(groups, generator=gen, device=device)
            if args.mode == "corr"
            else None
        )
        for offset in range(0, rows_per_req, INDEX_CHUNK_ROWS):
            chunk_rows = min(INDEX_CHUNK_ROWS, rows_per_req - offset)
            sel, pos = _select_blocks_chunk(
                ctx, chunk_rows, row0_req + offset, gen, args.mode, device, imp=imp
            )
            sel_chunks.append(sel)
            pos_chunks.append(pos)
            idx_chunks.append(_expand_blocks(sel, pos, ctx, device))

    idx = torch.cat(idx_chunks)
    blocks = (
        torch.cat(sel_chunks),
        torch.cat(pos_chunks),
        torch.full((num_reqs,), ctx, dtype=torch.int32, device=device),
        torch.arange(rows, dtype=torch.int64, device=device),
    )
    t2r = (
        torch.arange(num_reqs, dtype=torch.int32, device=device)
        .repeat_interleave(rows_per_req)
        .contiguous()
    )

    scales = {}
    if dtype_name in ("fp8", "fp8_kv"):
        k_cache, scales["k_scale"] = _quantize_fp8(k_cache)
        v_cache, scales["v_scale"] = _quantize_fp8(v_cache)
    if dtype_name == "fp8":
        q, scales["q_scale"] = _quantize_fp8(q)

    return q, k_cache, v_cache, idx, block_table, t2r, blocks, scales


def _sparse_case_id(ctx, dtype_name, args):
    q_len = args.query_len or ctx
    prefix = "decode" if (q_len < ctx and args.num_reqs > 1) else "prefill"
    case = (
        f"{prefix}/C{ctx}_Q{q_len}_R{args.num_reqs}"
        f"_H{args.heads}-{args.kv_heads}_P{args.page_size}_{args.mode}"
    )
    if args.blocks:
        case += "_blocks"
    if dtype_name != "bf16" or len(args.dtype) > 1:
        case += f"_{dtype_name}"
    return case


@torch.inference_mode()
def run_sparse_stage(args, device):
    # Sparse decode allocates a large KV cache whose total size can exceed 5x L2
    # while touching only a small selected subset, which would disable input
    # rotation in pure graph mode. Use profiler+graph with an L2 sweep before
    # each replay when timing cold-L2 graphs.
    use_profiler_graph = args.timer == "graph" and not args.hot_l2
    metric = "device" if (args.timer == "profiler" or use_profiler_graph) else "e2e"
    print(bench_mode_line(args))
    for ctx in args.ctx:
        for dtype_name in args.dtype:
            case = _sparse_case_id(ctx, dtype_name, args)
            try:
                q, k, v, idx, bt, t2r, blocks, scales = _make_sparse_inputs(
                    ctx, dtype_name, args, device
                )
                out = torch.empty(q.shape, device=device, dtype=torch.bfloat16)
                if args.blocks:
                    fn = deepklox.qsa_sparse_paged_attention_blocks
                    input_args = (
                        q, k, v, *blocks[:3], blocks[3], COMPRESS_RATIO, bt, t2r, out
                    )
                else:
                    fn = deepklox.qsa_sparse_paged_attention
                    input_args = (q, k, v, idx, bt, t2r, out)

                fn(*input_args, **scales)
                torch.xpu.synchronize()

                rows = q.shape[0]
                check_ok = True
                max_abs = 0.0
                cosine = 1.0
                if args.check_rows > 0:
                    g = torch.Generator().manual_seed(1)
                    picked = torch.randperm(rows, generator=g)[: args.check_rows]
                    edges = torch.tensor(
                        [0, 1, 2, 3, rows // 2, rows - 1], dtype=torch.long
                    ).clamp(max=rows - 1)
                    sel = torch.cat([picked, edges]).unique().to(device)
                    ref = _reference_sparse_rows(q, k, v, idx, bt, t2r, sel, scales)
                    actual = out[sel].float()
                    max_abs = (actual - ref).abs().amax().item()
                    cosine = torch.nn.functional.cosine_similarity(
                        actual.flatten(), ref.flatten(), dim=0
                    ).item()
                    check_ok = (
                        math.isfinite(max_abs)
                        and torch.allclose(
                            actual, ref, rtol=args.rtol, atol=args.atol
                        )
                    )

                bkwargs = (
                    bench_kwargs(args, enable_profiler=True, use_xpu_graph=True)
                    if use_profiler_graph
                    else bench_kwargs(args)
                )
                times_ms = bench_gpu_time(
                    fn,
                    input_args=input_args,
                    input_kwargs=scales,
                    **bkwargs,
                )
                median_us = statistics.median(times_ms) * 1e3

                pairs = int((idx >= 0).sum().item())
                kv_elem = 1 if dtype_name in ("fp8", "fp8_kv") else 2
                kv_bytes = pairs * args.kv_heads * HEAD_DIM * 2 * kv_elem
                flops = pairs * args.heads * HEAD_DIM * 4
                tflops = flops / (median_us * 1e6)
                bw_gbs = kv_bytes / (median_us * 1e3)
                status = "OK" if check_ok else "CHECK_FAIL"
                print(
                    f"{case:<54} {median_us:10.2f} us  "
                    f"{tflops:7.2f} TFLOPS  {bw_gbs:7.1f} GB/s  "
                    f"abs={max_abs:.3e} cos={cosine:.6f} [{status}]"
                )
                reporter.record(
                    case,
                    median_us,
                    metric=metric,
                    status=status,
                    tflops=tflops,
                    bw_gbs=bw_gbs,
                )

                if args.profile:
                    from torch.profiler import ProfilerActivity, profile

                    with profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]
                    ) as prof:
                        fn(*input_args, **scales)
                        torch.xpu.synchronize()
                    print(
                        prof.key_averages().table(
                            sort_by="self_xpu_time_total", row_limit=8
                        )
                    )
            except RuntimeError as exc:
                status = reporter.status_for(exc)
                if status is None:
                    raise
                print(f"[{status}] {case}: {exc}")
                reporter.record(
                    case, None, metric=metric, status=status, note=str(exc)
                )
            torch.xpu.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--triton-path", default=None)
    add_bench_args(parser, warmup=5, iters=20)
    parser.add_argument("--tp", type=int, nargs="+", default=[4])
    parser.add_argument("--batches", type=int, nargs="+", default=list(DECODE_BATCHES))
    parser.add_argument(
        "--stage",
        choices=["mqa", "attn", "all", "sparse"],
        default="all",
        help="mqa = indexer scoring, attn = decode sweep, all = mqa+attn, "
        "sparse = causal top-k prefill/decode (bf16/fp8/fp8_kv, optional --blocks).",
    )
    parser.add_argument(
        "--ctx", type=int, nargs="+", default=[1500],
        help="KV cache allocation is 2*bs*ctx*kvh*256*2 B; 32768x128 is ~8.6 GB.",
    )
    parser.add_argument("--query-len", type=int, default=0, help="0 = whole prefill (ctx)")
    parser.add_argument("--num-reqs", type=int, default=1)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--kv-heads", type=int, default=1)
    parser.add_argument("--page-size", type=int, default=832)
    parser.add_argument("--mode", choices=("random", "corr"), default="random")
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp8", "fp8_kv"),
        nargs="+",
        default=["bf16"],
    )
    parser.add_argument(
        "--blocks", action="store_true", help="use qsa_sparse_paged_attention_blocks"
    )
    parser.add_argument("--check-rows", type=int, default=16)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--atol", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    if args.stage == "sparse" and args.blocks and "fp8" in args.dtype:
        parser.error(
            "--blocks does not support full fp8 "
            "(qsa_sparse_paged_attention_blocks has no q_scale); "
            "use --dtype bf16 or fp8_kv"
        )

    device = torch.device("xpu")
    if args.stage == "sparse":
        run_sparse_stage(args, device)
        return

    metric = "device" if args.timer == "profiler" else "e2e"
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
                    reporter.record(case, r["xpu_us"], metric=metric,
                                    tflops=r["tflops"], bw_gbs=r["gbps"])
                except RuntimeError as exc:
                    print(f"[skip] {shape}: {exc}")
                    reporter.record(case, None, metric=metric,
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
                        reporter.record(case, r["xpu_us"], metric=metric,
                                        tflops=r["tflops"], bw_gbs=r["gbps"])
                    except RuntimeError as exc:
                        print(f"[skip] {shape}: {exc}")
                        reporter.record(case, None, metric=metric,
                                        status=reporter.status_for(exc) or "SKIP", note=str(exc))
                    del data
                    torch.xpu.empty_cache()

        if args.stage == "all":
            print()
        print("qsa_sparse_paged_attention (stage 4)")
        print_table(rows)


if __name__ == "__main__":
    main()