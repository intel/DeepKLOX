# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Paged MHA decode (flash_attn_with_kvcache, one query token per sequence).

bf16 Q/K/V, or full FP8 (e4m3 Q/K/V with per-tensor descales, bf16 output).
Every sequence has the same KV length; its pages are scattered through the
cache in random order. Defaults to a Qwen3 30B-A3B tp1 shape (Hq 32, Hkv 4).

fp16q_fp8kv / bf16q_fp8kv / fp16q_mxfp8kv: 16-bit Q with an e4m3 KV cache
(per-tensor KV descales, or unit E8M0 block scales for mxfp8), fixed length,
BLHD Q/O, causal, --q-len query tokens per sequence (--kv-len is the total KV
length: cache plus the q-len new tokens). Pass a kernel-supported --page-size
(512 for these) and a --max-tokens large enough for batch * kv-len.

--rows "batch,q_len,kv_cache,hq,hkv/..." runs explicit mixed-precision cases (--kv-len is then
cache + q_len per row; --max-tokens still applies).

--dtype blhd_suite runs those three dtypes over a fixed grid of GQA group sizes
(1, 2, 3, 4, 8, 12), q-len 1/2/3/4/8 and a batch 1 x 32768 / batch 16 x 8192
KV, at page size 512, to cover the packed-BLHD row layouts (heads-first,
positions-first, plain BLHD fallback) and the split-KV and fused schedules.

The default build (DEEPKLOX_MHA_HEAD_DIMS=all, DEEPKLOX_MHA_PAGE_SIZES=all)
covers head_dim 128 and page size 64. A narrowed build that omits one makes the
case report UNSUPPORTED. Xe3p has no varlen decode yet, so its
harness entries are skipped there.

    python -P -m benchmarks.benchmark_flash_mha_decode --dtype fp8 --batch 1,32 --kv-len 4096,32768
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.kernel_bench_common import Case, add_args, need, run_all
except ModuleNotFoundError:
    from kernel_bench_common import Case, add_args, need, run_all

from deepklox import _C, flash_attn_with_kvcache
from deepklox.flash_attn_interface import _flash_attn_forward

FP8 = getattr(torch, "float8_e4m3fn", None)
MIXED_Q = {"fp16q_fp8kv": torch.float16, "bf16q_fp8kv": torch.bfloat16,
           "fp16q_mxfp8kv": torch.float16}
MX_KV = {"fp16q_mxfp8kv"}  # E8M0 block-scaled KV instead of a per-tensor descale
KV_SCALE = 0.01  # KV descale of the per-tensor mixed-precision cases
# (Hq, Hkv): GQA group 8, 4, 12 (multiples of the 4-row Q atom), 2 and 3 (not), 1 (MHA).
SUITE_HEADS = [(64, 8), (32, 8), (48, 4), (16, 8), (24, 8), (8, 8)]
SUITE_Q_LEN = [1, 2, 3, 4, 8]
SUITE_BATCH_KV = [(1, 32768), (16, 8192)]  # split-KV candidate, fused
SUITE_PAGE = 512


def ints(text):
    return [int(v) for v in text.split(",")]


def reference(q, k, v, p_dtype):
    """One sequence: q [Hq, D], k / v [L, Hkv, D] -> [Hq, D] in fp32. Softmax
    probabilities are rounded through p_dtype (FP8 kernels), if given."""
    group = q.shape[0] // k.shape[1]
    k = k.float().repeat_interleave(group, 1)
    v = v.float().repeat_interleave(group, 1)
    s = torch.einsum("hd,lhd->hl", q.float() * q.shape[-1] ** -0.5, k)
    p = torch.softmax(s, dim=-1)
    if p_dtype is not None:
        p = p.to(p_dtype).float()
    return torch.einsum("hl,lhd->hd", p, v)


def decode_case(args, dtype, batch, kv_len, hq, hkv):
    d, page, ns = args.head_dim, args.page_size, args.num_splits

    def build():
        need(_C, "fwd")
        dev = args.device
        if dtype == "fp8" and FP8 is None:
            raise NotImplementedError("torch has no float8_e4m3fn")
        torch.manual_seed(42)
        pages = (kv_len + page - 1) // page
        blocks = batch * pages
        base = torch.float16 if dtype == "fp8" else torch.bfloat16
        q = torch.randn(batch, hq, d, dtype=base, device=dev)
        kc = torch.randn(blocks, page, hkv, d, dtype=base, device=dev)
        vc = torch.randn_like(kc)
        if dtype == "bfloat16":
            q, kc, vc = q / 5, kc / 5, vc / 5
        table = torch.randperm(blocks, dtype=torch.int32, device=dev).view(batch, pages)
        out = torch.empty(batch, hq, d, dtype=torch.bfloat16, device=dev)
        # One query token per sequence, with cumulative lengths as the framework passes them.
        cu_q = torch.arange(batch + 1, dtype=torch.int32, device=dev)
        seqlens = torch.full((batch,), kv_len, dtype=torch.int32, device=dev)
        kw = {}
        if dtype == "fp8":
            scales = [(t.abs().amax() / 200).float() for t in (q, kc, vc)]
            q, kc, vc = (t / s for t, s in zip((q, kc, vc), scales))
            q, kc, vc = q.to(FP8), kc.to(FP8), vc.to(FP8)
            kw = dict(q_descale=scales[0], k_descale=scales[1], v_descale=scales[2])

        def fn():
            return flash_attn_with_kvcache(
                q, kc, vc, out=out, cache_seqlens=seqlens, page_table=table,
                cu_seqlens_q=cu_q, max_seqlen_q=1, max_seqlen_k=kv_len,
                softmax_scale=d**-0.5, num_splits=ns, **kw)[0]

        def check():
            tol = 1.5e-1 if dtype == "fp8" else 2e-2
            res = fn()
            for i in range(min(batch, args.check_seqs)):
                idx = table[i].long()
                kg = kc[idx].reshape(-1, hkv, d)[:kv_len].float()
                vg = vc[idx].reshape(-1, hkv, d)[:kv_len].float()
                qi = q[i].float()
                if dtype == "fp8":
                    kg, vg, qi = kg * scales[1], vg * scales[2], qi * scales[0]
                ref = reference(qi, kg, vg, FP8 if dtype == "fp8" else None)
                torch.testing.assert_close(res[i].float(), ref, atol=tol, rtol=tol)

        return fn, check

    item = 1 if dtype == "fp8" else 2
    nbytes = batch * kv_len * hkv * d * 2 * item + batch * hq * d * (item + 2)
    return f"{dtype}_B{batch}_L{kv_len}_Hq{hq}_Hkv{hkv}_D{d}_P{page}_S{ns}", build, nbytes


def randn_fp8(shape, dev, scale):
    """e4m3 values of randn / 5 / scale, generated in chunks to bound the fp16 temporary."""
    out = torch.empty(shape, dtype=FP8, device=dev)
    step = max(1, (1 << 28) // math.prod(shape[1:]))
    for i in range(0, shape[0], step):
        chunk = out[i:i + step]
        chunk.copy_((torch.randn(chunk.shape, dtype=torch.float16, device=dev) / 5 / scale).to(FP8))
    return out


def mixed_reference(q, k, v, p_dtype):
    """One sequence, causal, bottom-right aligned: q [Lq, Hq, D], k / v [L, Hkv, D] -> [Lq, Hq, D]
    in fp32. Softmax probabilities are rounded through p_dtype like the 16-bit MMA."""
    lq, hq, d = q.shape
    length, hkv = k.shape[:2]
    q = q.view(lq, hkv, hq // hkv, d) * d**-0.5
    s = torch.einsum("qkgd,lkd->kgql", q, k)
    rows = torch.arange(lq, device=q.device)[:, None]
    cols = torch.arange(length, device=q.device)[None, :]
    s = s.masked_fill(cols > rows + (length - lq), float("-inf"))
    p = torch.softmax(s, dim=-1)
    p = p.masked_fill(torch.isneginf(s).all(-1, keepdim=True), 0).to(p_dtype).float()  # no visible key: zero row
    return torch.einsum("kgql,lkd->qkgd", p, v).reshape(lq, hq, d)


def causal_reference(q, k, v, p_dtype, rows=256):
    """mixed_reference over `rows` query rows at a time, to bound the [Hq, rows, L] scores."""
    past = k.shape[0] - q.shape[0]  # KV rows before the first query token
    return torch.cat([
        mixed_reference(q[r:r + rows], k[:past + r + rows], v[:past + r + rows], p_dtype)
        for r in range(0, q.shape[0], rows)])


def mixed_decode_case(args, dtype, batch, q_len, kv_len, hq, hkv):
    d, page, ns = args.head_dim, args.page_size, args.num_splits
    qdt = MIXED_Q[dtype]

    def build():
        need(_C, "fwd")
        dev = args.device
        if FP8 is None:
            raise NotImplementedError("torch has no float8_e4m3fn")
        torch.manual_seed(42)
        pages = (kv_len + page - 1) // page
        blocks = batch * pages
        q = (torch.randn(batch, q_len, hq, d, dtype=torch.float32, device=dev) / 5).to(qdt)
        kv_scale = 1.0 if dtype in MX_KV else KV_SCALE
        kc = randn_fp8((blocks, page, hkv, d), dev, kv_scale)
        vc = randn_fp8((blocks, page, hkv, d), dev, kv_scale)
        table = torch.randperm(blocks, dtype=torch.int32, device=dev).view(batch, pages)
        out = torch.empty(batch, q_len, hq, d, dtype=torch.bfloat16, device=dev)
        if dtype in MX_KV:
            # Unit E8M0 scales (127): the dequantized KV equals the e4m3 values. The scale has the
            # rank of the cache; this is the oversized (head, d, pool rows) layout the tests use.
            rows = -(-blocks * page // 64) * 64
            descale = torch.full((1, hkv, d, rows), 127, dtype=torch.uint8, device=dev).view(
                torch.float8_e8m0fnu)
        else:
            descale = torch.tensor(KV_SCALE, dtype=torch.float32, device=dev)

        def fn():
            return _flash_attn_forward(
                q, kc, vc, out_=out, page_table=table,
                max_seqlen_q=q_len, max_seqlen_k=kv_len, causal=True,
                softmax_scale=d**-0.5, num_splits=ns,
                k_descale=descale, v_descale=descale)[0]

        def check():
            atol, rtol = (1e-3, 2e-2) if qdt == torch.bfloat16 else (3e-4, 2e-2)  # measured error, see tests
            res = fn()
            for i in range(min(batch, args.check_seqs)):
                idx = table[i].long()
                kg = kc[idx].reshape(-1, hkv, d)[:kv_len].float() * kv_scale
                vg = vc[idx].reshape(-1, hkv, d)[:kv_len].float() * kv_scale
                ref = mixed_reference(q[i].float(), kg, vg, qdt)
                torch.testing.assert_close(res[i].float(), ref, atol=atol, rtol=rtol)

        return fn, check

    nbytes = batch * kv_len * hkv * d * 2 + batch * q_len * hq * d * 4
    name = f"{dtype}_B{batch}_Q{q_len}_L{kv_len}_Hq{hq}_Hkv{hkv}_D{d}_P{page}_S{ns}"
    return name, build, nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dtype", choices=("bfloat16", "fp8", "both", "blhd_suite", *MIXED_Q),
                   default="bfloat16")
    p.add_argument("--batch", type=ints, default=[1, 32], help="decode sequences")
    p.add_argument("--q-len", type=ints, default=[1], help="query tokens per sequence (mixed-precision dtypes)")
    p.add_argument("--kv-len", type=ints, default=[4096, 32768], help="context length")
    p.add_argument("--rows", default="",
                   help="explicit mixed-precision cases batch,q_len,kv_cache,hq,hkv/... (kv = cache + q_len)")
    p.add_argument("--num-q-heads", type=int, default=32)
    p.add_argument("--num-kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--page-size", type=int, default=64)
    p.add_argument("--num-splits", type=int, default=0,
                   help="0 = kernel heuristic")
    p.add_argument("--max-tokens", type=int, default=1 << 20,
                   help="skip cases with batch * kv_len above this (KV cache size)")
    p.add_argument("--check-seqs", type=int, default=4, help="sequences checked per case")
    add_args(p, warmup=5, iters=20)
    args = p.parse_args()

    if args.dtype == "blhd_suite":
        args.page_size = SUITE_PAGE
        grid = [(dtype, b, length, hq, hkv, SUITE_Q_LEN)
                for dtype in MIXED_Q for hq, hkv in SUITE_HEADS for b, length in SUITE_BATCH_KV]
    elif args.rows:
        if args.dtype not in MIXED_Q:
            p.error("--rows needs a mixed-precision --dtype")
        parsed = [[int(v) for v in row.split(",")] for row in args.rows.split("/") if row.strip()]
        grid = [(args.dtype, b, cache + ql, hq, hkv, [ql]) for b, ql, cache, hq, hkv in parsed]
    else:
        dtypes = ("bfloat16", "fp8") if args.dtype == "both" else (args.dtype,)
        grid = [(dtype, b, length, args.num_q_heads, args.num_kv_heads, args.q_len)
                for dtype in dtypes for b in args.batch for length in args.kv_len]
    cases = []
    for dtype, b, length, hq, hkv, q_lens in grid:
        if b * length > args.max_tokens:
            continue
        if dtype in MIXED_Q:
            shapes = [mixed_decode_case(args, dtype, b, ql, length, hq, hkv) for ql in q_lens]
        else:
            shapes = [decode_case(args, dtype, b, length, hq, hkv)]
        for name, build, nbytes in shapes:
            cases.append(Case("mha_decode/" + name, lambda build=build, n=nbytes: (*build(), n),
                              needs_xe3p=True,
                              unsupported=("multiple of the kv tile size",)))
    run_all(cases, args)


if __name__ == "__main__":
    main()
