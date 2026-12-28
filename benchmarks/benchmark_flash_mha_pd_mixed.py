# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PD mixed MHA: decode and prefill requests of one paged batch in one flash_attn_varlen_func call.

--batch decode requests (one query token each) are followed by --prefill-batch prefill requests of
--prefill-q-len causal query tokens; block_table and the KV lengths are passed as seqused_k
(--kv-lens cu_seqlens_k passes them as cu_seqlens_k instead). --batch 0 leaves the prefill
requests alone. --kv-len is the KV length of every decode request, and of every prefill request
(its own tokens included) unless --prefill-kv-len sets theirs. The case is named
mha_decode/pd_<dtype>_b<requests>_q<prefill q-len>_kv<kv-len>_p<page>, or with --prefill-kv-len
mha_decode/pd_<dtype>_p<prefill requests>_d<decode requests>_q<prefill q-len>[_pkv<prefill kv-len>]
_dkv<kv-len>_p<page> (_pkv only when it differs from the q-len); --kv-lens cu_seqlens_k adds _cuk.

bf16 Q/K/V, or full FP8 (e4m3 Q/K/V with per-tensor descales, bf16 output). All decode requests
share one KV length, all prefill requests another, and the pages of every request are scattered
through the cache in random order.

    python -P -m benchmarks.benchmark_flash_mha_pd_mixed --dtype bfloat16 --prefill-batch 1 \
        --prefill-q-len 512 --kv-len 4096 --batch 1,32
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.benchmark_flash_mha_decode import FP8, causal_reference, ints, reference
    from benchmarks.kernel_bench_common import Case, add_args, need, run_all
except ModuleNotFoundError:
    from benchmark_flash_mha_decode import FP8, causal_reference, ints, reference
    from kernel_bench_common import Case, add_args, need, run_all

from deepklox import _C, flash_attn_varlen_func


def pd_mixed_case(args, dtype, batch, kv_len, hq, hkv):
    d, page = args.head_dim, args.page_size
    prefill_kv_len = args.prefill_kv_len or kv_len
    # The prefill requests follow the decode requests.
    q_lens = [1] * batch + [args.prefill_q_len] * args.prefill_batch
    kv_lens_per_seq = [kv_len] * batch + [prefill_kv_len] * args.prefill_batch
    max_kv_len = max(kv_lens_per_seq)
    seqs, tokens = len(q_lens), sum(q_lens)
    cu = [0, *itertools.accumulate(q_lens)]

    def build():
        need(_C, "fwd")
        dev = args.device
        if dtype == "fp8" and FP8 is None:
            raise NotImplementedError("torch has no float8_e4m3fn")
        torch.manual_seed(42)
        pages = (max_kv_len + page - 1) // page
        blocks = seqs * pages
        base = torch.float16 if dtype == "fp8" else torch.bfloat16
        q = torch.randn(tokens, hq, d, dtype=base, device=dev)
        kc = torch.randn(blocks, page, hkv, d, dtype=base, device=dev)
        vc = torch.randn_like(kc)
        if dtype == "bfloat16":
            q, kc, vc = q / 5, kc / 5, vc / 5
        table = torch.randperm(blocks, dtype=torch.int32, device=dev).view(seqs, pages)
        out = torch.empty(tokens, hq, d, dtype=torch.bfloat16, device=dev)
        # Packed query tokens with cumulative lengths, the varlen layout the framework passes.
        cu_q = torch.tensor(cu, dtype=torch.int32, device=dev)
        kv_lens = (dict(cu_seqlens_k=None,
                        seqused_k=torch.tensor(kv_lens_per_seq, dtype=torch.int32, device=dev))
                   if args.kv_lens == "seqused_k" else
                   dict(cu_seqlens_k=torch.tensor([0, *itertools.accumulate(kv_lens_per_seq)],
                                                  dtype=torch.int32, device=dev)))
        kw = {}
        if dtype == "fp8":
            scales = [(t.abs().amax() / 200).float() for t in (q, kc, vc)]
            q, kc, vc = (t / s for t, s in zip((q, kc, vc), scales))
            q, kc, vc = q.to(FP8), kc.to(FP8), vc.to(FP8)
            kw = dict(q_descale=scales[0], k_descale=scales[1], v_descale=scales[2])

        def fn():
            return flash_attn_varlen_func(
                q, kc, vc, cu_q, max_seqlen_q=max(q_lens), max_seqlen_k=max_kv_len,
                block_table=table, softmax_scale=d**-0.5, causal=True, out=out,
                fast_exp=bool(args.fast_exp and dtype == "fp8"),
                **kv_lens, **kw)

        def check():
            tol = 1.5e-1 if dtype == "fp8" else 2e-2
            res = fn()
            p_dtype = FP8 if dtype == "fp8" else None
            for i in [*range(min(batch, args.check_seqs)), *range(batch, seqs)]:
                idx = table[i].long()
                kg = kc[idx].reshape(-1, hkv, d)[:kv_lens_per_seq[i]].float()
                vg = vc[idx].reshape(-1, hkv, d)[:kv_lens_per_seq[i]].float()
                qi = q[cu[i]:cu[i + 1]].float()
                if dtype == "fp8":
                    kg, vg, qi = kg * scales[1], vg * scales[2], qi * scales[0]
                if i < batch:
                    ref = reference(qi[0], kg, vg, p_dtype)[None]
                else:
                    ref = causal_reference(qi, kg, vg, p_dtype or torch.float32)
                torch.testing.assert_close(res[cu[i]:cu[i + 1]].float(), ref, atol=tol, rtol=tol)

        return fn, check

    item = 1 if dtype == "fp8" else 2
    nbytes = sum(kv_lens_per_seq) * hkv * d * 2 * item + tokens * hq * d * (item + 2)
    suffix = "_cuk" if args.kv_lens == "cu_seqlens_k" else ""
    if args.prefill_kv_len is None:
        name = f"pd_{dtype}_b{seqs}_q{args.prefill_q_len}_kv{kv_len}_p{page}{suffix}"
    else:
        pkv = "" if prefill_kv_len == args.prefill_q_len else f"_pkv{prefill_kv_len}"
        name = (f"pd_{dtype}_p{args.prefill_batch}_d{batch}_q{args.prefill_q_len}{pkv}"
                f"_dkv{kv_len}_p{page}{suffix}")
    return name, build, nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dtype", choices=("bfloat16", "fp8", "both"), default="bfloat16")
    p.add_argument("--batch", type=ints, default=[1, 32], help="decode requests")
    p.add_argument("--kv-len", type=ints, default=[8192, 32768],
                   help="KV length of the decode requests (and of the prefill ones without --prefill-kv-len)")
    p.add_argument("--prefill-batch", type=int, default=1, help="prefill requests appended to every decode batch")
    p.add_argument("--prefill-q-len", type=int, default=8192,
                   help="causal query tokens of a prefill request (at most its KV length)")
    p.add_argument("--prefill-kv-len", type=int, default=None,
                   help="KV length of the prefill requests, their own tokens included (default: --kv-len)")
    p.add_argument("--kv-lens", choices=("seqused_k", "cu_seqlens_k"), default="seqused_k",
                   help="how the per-request KV lengths are passed")
    p.add_argument("--num-q-heads", type=int, default=32)
    p.add_argument("--num-kv-heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--page-size", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=1 << 20,
                   help="skip cases whose KV lengths sum above this (KV cache size)")
    p.add_argument("--fast-exp", action="store_true", help="fp8: Schraudolph 2^x softmax")
    p.add_argument("--check-seqs", type=int, default=4, help="decode requests checked per case")
    add_args(p, warmup=5, iters=20)
    args = p.parse_args()

    prefill_kv_lens = [args.prefill_kv_len] if args.prefill_kv_len is not None else args.kv_len
    if args.prefill_batch < 1 or min(prefill_kv_lens) < args.prefill_q_len:
        p.error("--prefill-batch must be positive and the prefill KV length (--prefill-kv-len, "
                "else --kv-len) at least --prefill-q-len")

    dtypes = ("bfloat16", "fp8") if args.dtype == "both" else (args.dtype,)
    cases = []
    for dtype in dtypes:
        for b in args.batch:
            for length in args.kv_len:
                if b * length + args.prefill_batch * (args.prefill_kv_len or length) > args.max_tokens:
                    continue
                name, build, nbytes = pd_mixed_case(
                    args, dtype, b, length, args.num_q_heads, args.num_kv_heads)
                cases.append(Case("mha_decode/" + name,
                                  lambda build=build, n=nbytes: (*build(), n),
                                  needs_xe3p=True,
                                  unsupported=("multiple of the kv tile size",)))
    run_all(cases, args)


if __name__ == "__main__":
    main()
