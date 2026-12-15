# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the DSv4.1-Flash CSA2 Lightning Indexer scoring ops (MXFP4, few heads per card).

Uses representative deployment shapes (indexer TP-sharded to 4 heads/card,
index_dim 128, native MXFP4 Q/K with ue8m0 scales per 32 elements):

  prefill : fp8_fp4_mqa_logits, one call per request, causal end-aligned over the
            compressed KV pool (query i sees positions < (L - Q + 1 + i) // ratio)
  decode  : fp8_fp4_paged_mqa_logits over the whole compressed pool, Q tokens/step (MTP)
  cand    : fp8_fp4_paged_sparse_mqa_logits over 2048 x 8 sampled candidate tokens

Workload construction: a fixed case list, random MXFP4 payloads, causal
end-aligned windows, page 64, and 2048 x 8 candidates.

Note that prefill does not follow vLLM: each request is a separate
fp8_fp4_mqa_logits call on its own K (rows further split by --max-logits-mb),
so batch B costs ~B x the single-request time. vLLM instead packs several
requests into one call over concatenated K, using cu_seqlen_ks/ke to bound
each request.

Latency is the summed XPU kernel device time per
op call measured with the torch profiler (all kernels of the call: scale
repacks, output init, scoring). Calls are launched eagerly, rotating input
sets larger than L2 (cold cache); host launch overhead is not included.

Examples:
    python benchmarks/benchmark_dsa_indexer.py                      # all cases
    python benchmarks/benchmark_dsa_indexer.py --case decode_b8_q4_l128k_r1
    python benchmarks/benchmark_dsa_indexer.py --list
    python benchmarks/benchmark_dsa_indexer.py --mode prefill --batch 1 --q 2458 --seq-len 16384 --ratio 2
"""

import argparse
import sys
from dataclasses import dataclass

import torch

DEVICE = "xpu"
MODES = ("prefill", "decode", "cand")


@dataclass(frozen=True)
class Case:
    mode: str
    batch: int
    q: int
    seq_len: int
    ratio: int

    @property
    def pool(self) -> int:
        return -(-self.seq_len // self.ratio)

    @property
    def case_id(self) -> str:
        return f"{self.mode}_b{self.batch}_q{self.q}_l{self.seq_len // 1024}k_r{self.ratio}"


# Representative deployment shapes.
CASES = [
    Case("prefill", 1, 2458, 16384, 2),
    Case("prefill", 1, 19661, 131072, 2),
    Case("prefill", 8, 2458, 16384, 2),
    Case("prefill", 8, 19661, 131072, 2),
]
for _L in (16384, 131072):
    for _B, _Q in ((1, 1), (1, 4), (8, 1), (8, 4)):
        CASES.append(Case("decode", _B, _Q, _L, 2))
    for _B, _Q in ((1, 1), (1, 4), (8, 1), (8, 4)):
        CASES.append(Case("decode", _B, _Q, _L, 1))
        CASES.append(Case("cand", _B, _Q, _L, 1))
CASES_BY_ID = {c.case_id: c for c in CASES}


@dataclass
class Workload:
    make: callable  # builds one input set, returns the op call
    set_bytes: int  # bytes of one input set (sizes the cold rotation)
    bytes: float  # modelled logical bytes per call


def rand_u8(shape):
    return torch.randint(0, 256, shape, device=DEVICE, dtype=torch.uint8)


def rand_scales_i32(shape):
    e = torch.randint(124, 131, (*shape, 4), device=DEVICE, dtype=torch.int32)
    return e[..., 0] | (e[..., 1] << 8) | (e[..., 2] << 16) | (e[..., 3] << 24)


def make_fp4_cache(num_pages, page, dim):
    """Fused paged MXFP4 K cache [pages, page, 1, dim/2 + dim/32], 512 B page stride."""
    data_b, scale_b = dim // 2, dim // 32
    tok = data_b + scale_b
    stride = -(-page * tok // 512) * 512
    storage = rand_u8((num_pages, stride))
    storage[:, page * data_b : page * tok] = torch.randint(
        124, 131, (num_pages, page * scale_b), device=DEVICE, dtype=torch.uint8
    )
    return storage.as_strided((num_pages, page, 1, tok), (stride, tok, tok, 1))


def build(c: Case, args) -> Workload:
    from deepklox import (
        fp8_fp4_mqa_logits,
        fp8_fp4_paged_mqa_logits,
        fp8_fp4_paged_sparse_mqa_logits,
        get_paged_mqa_logits_metadata,
        get_paged_sparse_mqa_logits_metadata,
    )

    H, D, P = args.heads, args.dim, args.page_size
    B, Q, L, R, pool = c.batch, c.q, c.seq_len, c.ratio, c.pool
    q_tok = H * (D // 2 + D // 32 + 4)  # packed q + ue8m0 scales + fp32 weight
    k_tok = D // 2 + D // 32

    if c.mode == "prefill":
        # One call per request with independent K, rows chunked
        # by the logits budget (not vLLM's multi-request packing).
        T = B * Q
        pos = torch.arange(Q, device=DEVICE, dtype=torch.int32)
        ke = ((L - Q + 1 + pos) // R).clamp_(0, pool).to(torch.int32).repeat(B)
        ks = torch.zeros(T, dtype=torch.int32, device=DEVICE)
        max_rows = max(1, (args.max_logits_mb * 2**20 // 4) // pool)
        chunks = [
            (r * Q + s, r * Q + min(Q, s + max_rows))
            for r in range(B)
            for s in range(0, Q, max_rows)
        ]
        pairs = int(ke.sum())

        def make():
            q_fp, q_sc = rand_u8((T, H, D // 2)), rand_scales_i32((T, H))
            kv_fp, kv_sc = rand_u8((B, pool, D // 2)), rand_scales_i32((B, pool))
            w = torch.randn(T, H, device=DEVICE)

            def call():
                for a, b in chunks:
                    r = a // Q
                    fp8_fp4_mqa_logits(
                        (q_fp[a:b], q_sc[a:b]),
                        (kv_fp[r], kv_sc[r]),
                        w[a:b],
                        ks[a:b],
                        ke[a:b],
                        clean_logits=False,
                    )

            return call

        return Workload(
            make, T * q_tok + B * pool * k_tok, T * q_tok + B * pool * k_tok + pairs * 4
        )

    rows = B * Q
    pages = -(-pool // P)
    bt = (
        torch.randperm(B * pages, device=DEVICE, dtype=torch.int32)
        .view(B, pages)
        .contiguous()
    )
    cache_bytes = B * pages * (-(-P * k_tok // 512) * 512)

    if c.mode == "decode":
        ctx = torch.full((B,), pool, dtype=torch.int32, device=DEVICE)
        meta = get_paged_mqa_logits_metadata(ctx, P, args.num_sms, None)

        def make():
            cache = make_fp4_cache(B * pages, P, D)
            q = (rand_u8((B, Q, H, D // 2)), rand_u8((B, Q, H, D // 32)))
            w = torch.randn(rows, H, device=DEVICE)
            return lambda: fp8_fp4_paged_mqa_logits(q, cache, w, ctx, bt, meta, pool)

        return Workload(
            make,
            cache_bytes + rows * q_tok,
            rows * q_tok + B * pool * k_tok + rows * pool * 4,
        )

    # cand: sorted random candidate blocks per row, padded with the last block.
    nblk_req, sbk = args.cand_blocks, args.cand_block_size
    ctx_rows = torch.tensor(
        [pool - Q + 1 + i for _ in range(B) for i in range(Q)],
        dtype=torch.int32,
        device=DEVICE,
    )
    req = torch.arange(B, dtype=torch.int32, device=DEVICE).repeat_interleave(Q)
    bt_rows = bt.repeat_interleave(Q, dim=0).contiguous()
    nblk = -(-pool // sbk)
    n_s = min(nblk, nblk_req)
    sel = torch.stack(
        [torch.randperm(nblk, device=DEVICE)[:n_s].sort().values for _ in range(rows)]
    ).to(torch.int32)
    if n_s < nblk_req:
        sel = torch.cat([sel, sel[:, -1:].expand(rows, nblk_req - n_s)], dim=1)
    sel = sel.contiguous()
    cmeta = get_paged_sparse_mqa_logits_metadata(
        ctx_rows, bt_rows, req, P, sel, torch.int8, sbk
    )
    pairs = rows * min(nblk_req * sbk, pool)

    def make():
        cache = make_fp4_cache(B * pages, P, D)
        cq = (
            rand_u8((rows, 1, H, D // 2)).view(torch.int8),
            rand_scales_i32((rows, 1, H)),
        )
        w = torch.randn(rows, H, device=DEVICE).to(torch.bfloat16)
        return lambda: fp8_fp4_paged_sparse_mqa_logits(
            cq, cache, w, cmeta, nblk_req, sbk
        )

    return Workload(
        make,
        cache_bytes + rows * q_tok,
        rows * q_tok + pairs * k_tok + rows * nblk_req * sbk * 2,
    )


def set_count(args, set_bytes: int) -> int:
    """Input sets to rotate so the inputs exceed L2 on cold runs."""
    if args.cache == "warm":
        return 1
    return args.l2_cache_mib * 2**20 // max(1, set_bytes) + 1


def time_calls(args, fns) -> float:
    """Mean summed XPU kernel device time (us) per op call, via torch profiler.

    Calls are launched eagerly; host launch overhead is not included. All XPU
    kernels issued by an op call (scale repacks, output init, scoring) count.
    """
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    n = len(fns)
    for fn in fns:
        fn()
    for i in range(args.warmup):
        fns[i % n]()
    torch.xpu.synchronize()
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        for i in range(args.iters):
            fns[(args.warmup + i) % n]()
        torch.xpu.synchronize()
    total_us = sum(
        e.self_device_time_total
        for e in prof.key_averages()
        if e.device_type == DeviceType.XPU
    )
    if total_us <= 0.0:
        raise RuntimeError("XPU profiler returned no kernel time")
    return total_us / args.iters


def run_case(c: Case, args) -> tuple[float, float]:
    work = build(c, args)
    fns = [work.make() for _ in range(set_count(args, work.set_bytes))]
    torch.xpu.synchronize()
    us = time_calls(args, fns)
    return us, work.bytes / us / 1e3


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--case",
        nargs="+",
        choices=list(CASES_BY_ID),
        metavar="CASE_ID",
        help="run only these cases",
    )
    p.add_argument("--list", action="store_true", help="list case IDs and exit")
    p.add_argument(
        "--mode", choices=MODES, help="custom case (with --batch/--q/--seq-len/--ratio)"
    )
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--q", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=16384)
    p.add_argument("--ratio", type=int, default=2)
    p.add_argument("--heads", type=int, default=4, help="indexer heads per card")
    p.add_argument("--dim", type=int, default=128, help="indexer head dim")
    p.add_argument("--page-size", type=int, default=64)
    p.add_argument("--num-sms", type=int, default=16)
    p.add_argument(
        "--max-logits-mb", type=int, default=512, help="prefill logits chunk budget"
    )
    p.add_argument("--cand-blocks", type=int, default=2048)
    p.add_argument("--cand-block-size", type=int, default=8)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--cache", choices=("cold", "warm"), default="cold")
    p.add_argument("--l2-cache-mib", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    if args.list:
        for c in CASES:
            print(c.case_id)
        return 0
    if args.mode:
        cases = [Case(args.mode, args.batch, args.q, args.seq_len, args.ratio)]
    elif args.case:
        cases = [CASES_BY_ID[i] for i in args.case]
    else:
        cases = CASES

    import deepklox  # noqa: F401

    torch.manual_seed(args.seed)
    # Bring the GPU out of idle clocks so the first case is not penalized.
    x = torch.randn(4096, 4096, device=DEVICE, dtype=torch.bfloat16)
    for _ in range(200):
        x @ x
    torch.xpu.synchronize()
    del x
    print(
        f"Device: {torch.xpu.get_device_name()} | heads={args.heads} dim={args.dim} MXFP4 "
        f"| device time (torch profiler) cache={args.cache}"
    )
    print(
        f"{'case_id':<28} {'mode':>7} {'B':>3} {'Q':>6} {'L':>7} {'ratio':>5} {'pool':>7} "
        f"{'latency(us)':>12} {'eff(GB/s)':>10}",
        flush=True,
    )
    status = 0
    for c in cases:
        try:
            us, gbs = run_case(c, args)
            res = f"{us:12.2f} {gbs:10.2f}"
        except Exception as exc:  # noqa: BLE001  (report unsupported shapes, keep going)
            res = f"{'ERR':>12} {'-':>10}  {str(exc).strip().splitlines()[0][:120]}"
            status = 1
        finally:
            torch.xpu.empty_cache()
        print(
            f"{c.case_id:<28} {c.mode:>7} {c.batch:3d} {c.q:6d} {c.seq_len:7d} {c.ratio:5d} {c.pool:7d} {res}",
            flush=True,
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
