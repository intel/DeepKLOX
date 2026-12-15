# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the kpool (key-pooling) indexer kernels of deepklox/kpool_interface.py.

The GLM-5.3 indexer caches one FP8 K vector per pool of ``pool_size`` tokens.
Inputs and torch references follow tests/test_kpool.py.

  op               kernel
  fwht_quant       kpool_fwht_quant_fp8               rotate + quantize indexer q rows
  compress         kpool_compress_and_write_cache     pre-gathered pools -> cache
  compress_prefill kpool_compress_prefill_and_write_cache   flat prefill batch -> cache
  seed_tail        kpool_seed_tail_cache              prefill: trailing pool -> tail ring
  decode_update    kpool_decode_update_and_write_cache  one decode step: stash + completion
  expand           kpool_expand_pools_and_append_tail pool ids -> token ids

  python benchmarks/benchmark_kpool.py
  python benchmarks/benchmark_kpool.py --op compress_prefill --tokens 8192,32768 --pool-size 4,16
  python -m benchmarks.benchmark_kpool --op decode_update --batch 64,256 --next-n 1,4
"""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks import kernel_bench_common as kb
except ModuleNotFoundError:
    import kernel_bench_common as kb

HD = 128
BLOCK = 64  # cache entries (pools) per page


def _bf16(shape, gen):
    return torch.randn(shape, dtype=torch.float32, device="xpu", generator=gen).to(torch.bfloat16)


def _gen(seed=0):
    return torch.Generator(device="xpu").manual_seed(seed)


def _ape(pool, gen):
    return torch.randn((pool, HD), dtype=torch.float32, device="xpu", generator=gen)


def _slots(count, universe, gen):
    return torch.randperm(universe, device="xpu", generator=gen, dtype=torch.int64)[:count].contiguous()


def _cache(entries, fill=0):
    """Paged uint8 cache with room for ``entries`` pools, 2x for random placement."""
    blocks = max(64, -(-2 * entries // BLOCK))
    return torch.full((blocks, BLOCK, HD + 4), fill, dtype=torch.uint8, device="xpu")


def _hadamard128(x):
    n = x.shape[0]
    v = x.clone()
    stride = 1
    while stride < HD:
        v = v.view(n, HD // (2 * stride), 2, stride)
        a, b = v[:, :, 0, :].clone(), v[:, :, 1, :].clone()
        v[:, :, 0, :], v[:, :, 1, :] = a + b, a - b
        v = v.reshape(n, HD)
        stride *= 2
    return v * (1.0 / 128.0 ** 0.5)


def _quantize(v):
    absmax = v.abs().max(dim=1).values.clamp(min=1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(absmax / 448.0)))
    return (v / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), scale


def _compress_reference(slot_k, slot_score, ape):
    s = slot_score.float() + ape.unsqueeze(0)
    w = torch.softmax(s, dim=1)
    x = (slot_k.float() * w).sum(dim=1).to(torch.bfloat16).float()
    return _quantize(_hadamard128(x).to(torch.bfloat16).float())


def _read_pool(cache, loc):
    nb, bs, _ = cache.shape
    flat = cache.view(nb, -1)
    values = flat[:, : bs * HD].view(torch.float8_e4m3fn).view(nb, bs, HD)
    scales = flat[:, bs * HD:].view(torch.float32)
    return values[loc // bs, loc % bs], scales[loc // bs, loc % bs]


def _check_cache(cache, loc, want_q, want_s, what):
    got_q, got_s = _read_pool(cache, loc)
    torch.testing.assert_close(got_s, want_s, rtol=0, atol=0, msg=lambda m: f"{what} scale: {m}")
    # One FP8 code of slack: the softmax transcendental is not bit-defined.
    delta = (got_q.view(torch.uint8).short() - want_q.view(torch.uint8).short()).abs()
    assert int(delta.max()) <= 1, f"{what}: max FP8 code delta {int(delta.max())}"


def fwht_quant(rows):
    def build():
        from deepklox import kpool_fwht_quant_fp8 as op

        q = _bf16((rows, HD), _gen())
        fn = lambda: op(q)

        def check():
            q8, s = op(q)
            want_q, want_s = _quantize(_hadamard128(q.float()).to(torch.bfloat16).float())
            torch.testing.assert_close(s.flatten(), want_s, rtol=0, atol=0)
            torch.testing.assert_close(q8.float(), want_q.float(), rtol=0, atol=0)

        return fn, check, rows * HD * 2 + rows * HD + rows * 4

    return kb.Case(f"fwht_quant/R{rows}", build)


def compress(pools, pool):
    def build():
        from deepklox import kpool_compress_and_write_cache as op

        gen = _gen(1)
        cache = _cache(pools)
        k, score, ape = _bf16((pools, pool, HD), gen), _bf16((pools, pool, HD), gen), _ape(pool, gen)
        loc = _slots(pools, cache.shape[0] * BLOCK, gen)
        fn = lambda: op(cache, k, score, ape, loc, pool)

        def check():
            c = torch.zeros_like(cache)
            op(c, k, score, ape, loc, pool)
            _check_cache(c, loc, *_compress_reference(k, score, ape), "compress")

        return fn, check, pools * pool * HD * 4 + pools * (HD + 4)

    return kb.Case(f"compress/P{pool}/N{pools}", build)


def compress_prefill(tokens, pool):
    def build():
        from deepklox import (kpool_compress_and_write_cache as pooled,
                              kpool_compress_prefill_and_write_cache as op)

        gen = _gen(10)
        cache = _cache(tokens, fill=7)
        key, gate, ape = _bf16((tokens, HD), gen), _bf16((tokens, HD), gen), _ape(pool, gen)
        # The first token sits mid-pool, so the leading tokens complete a pool
        # that began before the batch: valid slot, must be dropped.
        pos = torch.arange(tokens, device="xpu")
        completes = (pos + pool // 2) % pool == pool - 1
        slots = _slots(tokens, cache.shape[0] * BLOCK, gen)
        slot_mapping = torch.where(completes, slots, -1)
        fn = lambda: op(cache, key, gate, ape, slot_mapping, pool)

        def check():
            got, want = torch.full_like(cache, 7), torch.full_like(cache, 7)
            op(got, key, gate, ape, slot_mapping, pool)
            idx = (pos - (pool - 1)).clamp_min(0)[:, None] + torch.arange(pool, device="xpu")[None, :]
            pooled(want, key[idx], gate[idx], ape, slot_mapping, pool,
                   write_mask=(slot_mapping >= 0) & (pos >= pool - 1))
            assert torch.equal(got, want), "differs from the host-gather path"

        return fn, check, tokens * HD * 4 + tokens // pool * (HD + 4)

    return kb.Case(f"compress_prefill/P{pool}/T{tokens}", build)


def seed_tail(requests, seq_len, pool):
    def build():
        from deepklox import kpool_seed_tail_cache as op

        gen = _gen(5)
        n = requests * seq_len
        tok = torch.arange(n, device="xpu")
        req = tok // seq_len
        tslot = (req * pool + (tok - req * seq_len) % pool).to(torch.int32)
        tail = torch.zeros((max(requests, 64), 2, pool, HD), dtype=torch.bfloat16, device="xpu")
        key, score = _bf16((n, HD), gen), _bf16((n, HD), gen)
        fn = lambda: op(tail, key, score, tslot, pool)

        def check():
            t = torch.zeros_like(tail)
            op(t, key, score, tslot, pool)
            want = torch.zeros_like(tail)
            last = (torch.arange(requests, device="xpu")[:, None] * seq_len + seq_len - pool
                    + torch.arange(pool, device="xpu")[None, :]).flatten()
            r, ph = last // seq_len, tslot[last].long() % pool
            want[r, 0, ph], want[r, 1, ph] = key[last], score[last]
            assert torch.equal(t, want), "tail ring differs (only each last pool may be written)"

        return fn, check, n * 4 + requests * pool * HD * 4

    return kb.Case(f"seed_tail/P{pool}/R{requests}_L{seq_len}", build)


def decode_update(batch, next_n, pool, frac):
    done = int(batch * frac)

    def build():
        from deepklox import kpool_decode_update_and_write_cache as op

        gen = _gen(7)
        cache = _cache(batch)
        tail0 = _bf16((batch, 2, pool, HD), gen)
        key, score = _bf16((batch, next_n, HD), gen), _bf16((batch, next_n, HD), gen)
        ape = _ape(pool, gen)
        # The last token of each completing request ends a pool; others sit mid-pool.
        start = torch.randint(0, 1 << 14, (batch,), device="xpu", generator=gen) * pool
        start = start + torch.where(torch.arange(batch, device="xpu") < done, pool - next_n, 0)
        pos = (start[:, None] + torch.arange(next_n, device="xpu")[None, :]).to(torch.int32)
        tail_slot = (torch.arange(batch, device="xpu", dtype=torch.int32)[:, None] * pool
                     + pos % pool).to(torch.int32)
        loc = _slots(batch, cache.shape[0] * BLOCK, gen).to(torch.int32)
        slot_mapping = torch.full((batch, next_n), -1, dtype=torch.int32, device="xpu")
        slot_mapping[:done, -1] = loc[:done]
        tail = tail0.clone()
        fn = lambda: op(cache, tail, tail_slot, key, score, ape, slot_mapping, pos, pool)

        def check():
            c, t = torch.zeros_like(cache), tail0.clone()
            op(c, t, tail_slot, key, score, ape, slot_mapping, pos, pool)
            ph = (pos % pool).long()
            r = torch.arange(batch, device="xpu")[:, None].expand_as(ph)
            want = tail0.clone()
            want[r, 0, ph], want[r, 1, ph] = key, score
            assert torch.equal(t, want), "tail ring stash differs"
            if done:
                # The completed pool is the ring after every stash, in slot order.
                _check_cache(c, loc[:done].long(),
                             *_compress_reference(want[:done, 0], want[:done, 1], ape), "pool")

        return fn, check, batch * next_n * HD * 4 + batch * pool * HD * 4 + done * (HD + 4)

    return kb.Case(f"decode_update/P{pool}/B{batch}_n{next_n}_c{int(frac * 100)}", build)


def expand(rows, pool):
    n_groups = 2048 // pool  # top-k 2048 tokens

    def build():
        from deepklox import kpool_expand_pools_and_append_tail as op

        gen = _gen(10)
        ids = torch.randint(0, 4096, (rows, n_groups), device="xpu", generator=gen, dtype=torch.int64)
        ids = torch.where(torch.rand((rows, n_groups), device="xpu", generator=gen) < 0.1,
                          torch.full_like(ids, -1), ids)
        seq_lens = torch.randint(1, 65536, (rows,), device="xpu", generator=gen, dtype=torch.int32)
        fn = lambda: op(ids, seq_lens, pool)

        def check():
            topk = n_groups * pool
            offs = torch.arange(pool, device="xpu", dtype=torch.int64)
            hist = (ids.unsqueeze(-1) * pool + offs).reshape(rows, topk)
            valid = (ids >= 0).unsqueeze(-1).expand(-1, -1, pool).reshape(rows, topk)
            hist = torch.where(valid, hist, torch.full_like(hist, -1)).to(torch.int32)
            tail_start = (seq_lens // pool) * pool
            off = torch.arange(pool - 1, device="xpu", dtype=torch.int32)
            tail = tail_start.unsqueeze(1) + off.unsqueeze(0)
            tail = torch.where(off.unsqueeze(0) < (seq_lens - tail_start).unsqueeze(1),
                               tail, torch.full_like(tail, -1))
            assert torch.equal(op(ids, seq_lens, pool), torch.cat([hist, tail], dim=1))

        return fn, check, rows * n_groups * 8 + rows * (n_groups * pool + pool - 1) * 4

    return kb.Case(f"expand/P{pool}/R{rows}", build)


# Served smoke set per op: GLM-5.3 indexer, pool 4 (16 as a second pool size).
DEFAULTS = {
    "fwht_quant": dict(rows=[64, 4096, 65536]),
    "compress": dict(pools=[64, 2048], pool_size=[4, 16]),
    "compress_prefill": dict(tokens=[8192], pool_size=[4, 16]),
    "seed_tail": dict(requests=[1, 8], seq_len=[4096], pool_size=[4]),
    "decode_update": dict(batch=[64, 256], next_n=[1], pool_size=[4]),
    "expand": dict(rows=[1, 128, 4096], pool_size=[4]),
}
OPS = list(DEFAULTS)


def build_cases(a):
    cases = []
    for op in OPS if a.op == "all" else [a.op]:
        g = {k: getattr(a, k) or v for k, v in DEFAULTS[op].items()}
        if op == "fwht_quant":
            cases += [fwht_quant(r) for r in g["rows"]]
        elif op == "compress":
            cases += [compress(n, p) for p in g["pool_size"] for n in g["pools"]]
        elif op == "compress_prefill":
            cases += [compress_prefill(t, p) for p in g["pool_size"] for t in g["tokens"]]
        elif op == "seed_tail":
            cases += [seed_tail(r, s, p) for p in g["pool_size"] for r in g["requests"]
                      for s in g["seq_len"]]
        elif op == "decode_update":
            cases += [decode_update(b, n, p, a.complete_frac) for p in g["pool_size"]
                      for b in g["batch"] for n in g["next_n"]]
        else:
            cases += [expand(r, p) for p in g["pool_size"] for r in g["rows"]]
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--op", choices=OPS + ["all"], default="all")
    p.add_argument("--rows", type=kb.int_list, help="fwht_quant q rows / expand rows")
    p.add_argument("--pools", type=kb.int_list, help="compress: pools per call")
    p.add_argument("--tokens", type=kb.int_list, help="compress_prefill: flat batch tokens")
    p.add_argument("--requests", type=kb.int_list, help="seed_tail: requests")
    p.add_argument("--seq-len", type=kb.int_list, help="seed_tail: tokens per request")
    p.add_argument("--batch", type=kb.int_list, help="decode_update: requests")
    p.add_argument("--next-n", type=kb.int_list, help="decode_update: tokens per request (MTP)")
    p.add_argument("--pool-size", type=kb.int_list, help="tokens per pool (4 or 16)")
    p.add_argument("--complete-frac", type=float, default=1.0,
                   help="decode_update: fraction of requests whose step completes a pool")
    kb.add_args(p)
    a = p.parse_args()
    kb.run_all(build_cases(a), a)  # CHECK_FAIL is a recorded status, not a crash


if __name__ == "__main__":
    sys.exit(main())
