# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MoE auxiliary ops: softmax top-k routing, scatter + dynamic quant, dynamic quant, A-scale pack.

  softmax_topk    moe_softmax_topk            gating [T, E] fp32 -> top-k weights / ids
  scatter_quant   moe_scatter_dynamic_quant   token -> expert-sorted rows, smooth-scaled, quantized
  scale_quant     scale_dynamic_quant_forward smooth-scaled per-token quantization
  pack_a_scales   moe_pack_a_scales           grouped [T * topk] A scales -> moe_gemm's padded surface

Defaults are the served set: DeepSeek V3 / V4 (256 experts, top-8, hidden 7168)
and Qwen3 MoE (128 experts, top-8), decode batches 1..256.

    python -P -m benchmarks.benchmark_moe_aux --op softmax_topk --tokens 1,64,256
    python -P -m benchmarks.benchmark_moe_aux --op pack_a_scales --pack-scale mxfp8 --tokens 8,128,1024
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.kernel_bench_common import Case, add_args, need, run_all
except ModuleNotFoundError:
    from kernel_bench_common import Case, add_args, need, run_all

from deepklox import _C

FP8 = getattr(torch, "float8_e4m3fn", None)
SRC = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
QUANT_MAX = {torch.int8: 127.0, FP8: 448.0}


def dst_dtype(name):
    if name == "fp8":
        if FP8 is None:
            raise NotImplementedError("torch has no float8_e4m3fn")
        return FP8
    return torch.int8


def ints(text):
    return [int(v) for v in text.split(",")]


# ---------------------------------------------------------------- softmax_topk

def softmax_topk_case(args, tokens, experts, topk, func, renorm):
    from deepklox import moe_softmax_topk

    def build():
        need(_C, "moe_softmax_topk")
        torch.manual_seed(0)
        gating = torch.randn(tokens, experts, dtype=torch.float32, device=args.device)
        weights = torch.empty(tokens, topk, dtype=torch.float32, device=args.device)
        indices = torch.empty(tokens, topk, dtype=torch.int32, device=args.device)

        def fn():
            moe_softmax_topk(weights, indices, gating, func, renorm, None)

        def check():
            vals, idx = torch.topk(gating, topk, dim=-1)
            torch.testing.assert_close(weights, torch.softmax(vals, dim=-1), rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(indices, idx.to(torch.int32), rtol=0, atol=0)

        return fn, check

    nbytes = tokens * experts * 4 + tokens * topk * 8
    return f"softmax_topk/T{tokens}_E{experts}_k{topk}_f{func}_r{int(renorm)}", build, nbytes


# --------------------------------------------------------------- scale_quant

def ulp_index(q, dst):
    if dst == torch.int8:
        return q.int()
    bits = q.view(torch.uint8).int()
    mag = bits & 0x7F
    return torch.where(bits & 0x80 != 0, -mag, mag)


def quant_reference(x, smooth, dst):
    quant_max = QUANT_MAX[dst]
    smoothed = x.float() * smooth.float()
    amax = smoothed.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(amax == 0, amax, quant_max / torch.where(amax == 0, torch.ones_like(amax), amax))
    normalized = smoothed * inv
    q = torch.round(normalized).to(torch.int8) if dst == torch.int8 else normalized.to(dst)
    return q, (amax / quant_max).squeeze(-1).contiguous()


def scale_quant_case(args, tokens, hidden, src, dst_name):
    from deepklox import scale_dynamic_quant_forward

    def build():
        need(_C, "scale_dynamic_quant_forward")
        dst = dst_dtype(dst_name)
        torch.manual_seed(42)
        x = torch.randn(tokens, hidden, dtype=SRC[src], device=args.device)
        smooth = torch.rand(hidden, dtype=torch.float32, device=args.device) + 0.5
        out = torch.empty(tokens, hidden, dtype=dst, device=args.device)
        scale = torch.empty(tokens, dtype=torch.float32, device=args.device)

        def fn():
            scale_dynamic_quant_forward(x, smooth, out, scale)

        def check():
            ref_q, ref_s = quant_reference(x, smooth, dst)
            torch.testing.assert_close(scale, ref_s, atol=0.0, rtol=0.0)
            diff = (ulp_index(out, dst) - ulp_index(ref_q, dst)).abs()
            assert int(diff.max()) <= 1, "quantized value off by more than 1 ulp"
            rate = (diff != 0).float().mean().item()
            assert rate <= 1e-4, f"ulp mismatch rate {rate:.2e}"

        return fn, check

    nbytes = tokens * hidden * (SRC[src].itemsize + 1) + tokens * 4 + hidden * 4
    return f"scale_quant/T{tokens}_H{hidden}_{src}_{dst_name}", build, nbytes


# ------------------------------------------------------------- scatter_quant

def scatter_quant_case(args, tokens, hidden, experts, topk, src, dst_name, shared):
    from deepklox import moe_scatter_dynamic_quant

    def build():
        need(_C, "moe_scatter_dynamic_quant")
        dst = dst_dtype(dst_name)
        dev = args.device
        torch.manual_seed(42)
        total = experts + shared
        x = torch.randn(tokens, hidden, dtype=SRC[src], device=dev)
        smooth = torch.rand(total, hidden, dtype=torch.float32, device=dev) + 0.5
        routed = torch.rand(tokens, experts, device=dev).topk(topk, dim=-1).indices.to(torch.int32)
        if shared:
            extra = torch.arange(experts, total, dtype=torch.int32, device=dev).expand(tokens, shared)
            routed = torch.cat([routed, extra], dim=1).contiguous()
        k = routed.shape[1]
        weights = torch.rand(tokens, k, dtype=torch.float32, device=dev)
        rows = tokens * k
        offset = torch.empty_like(routed)
        count = torch.empty(total, dtype=torch.int32, device=dev)
        start = torch.empty_like(count)
        out = torch.empty(rows, hidden, dtype=dst, device=dev)
        scale = torch.empty(rows, dtype=torch.float32, device=dev)
        tok_off = torch.empty(rows, dtype=torch.int32, device=dev)
        slot = torch.empty(rows, dtype=torch.int32, device=dev)
        counter = torch.empty(1, dtype=torch.int32, device=dev)

        def fn():
            moe_scatter_dynamic_quant(routed, weights, offset, count, start, x, smooth, out, scale,
                                      tok_off, shared, slot, counter)

        def check():
            assert int(count.sum()) == rows, "expert token counts do not add up"
            counts, starts = count.tolist(), start.tolist()
            expert_ids = torch.empty(rows, dtype=torch.int64, device=dev)
            for e, (s, c) in enumerate(zip(starts, counts)):
                expert_ids[s:s + c] = e
            order = torch.argsort(expert_ids * tokens + tok_off.long())
            flat = routed.reshape(-1).long()
            exp_tok = torch.arange(tokens, device=dev).repeat_interleave(k)
            exp_order = torch.argsort(flat * tokens + exp_tok)
            assert torch.equal(expert_ids[order], flat[exp_order]), "expert ids differ"
            assert torch.equal(tok_off.long()[order], exp_tok[exp_order]), "token ids differ"
            ref = (x.float().repeat_interleave(k, 0) * smooth.float()[flat]
                   * weights.float().reshape(-1, 1))[exp_order]
            deq = out[order].float() * scale[order][:, None]
            peak = ref.abs().amax(dim=1, keepdim=True)
            tol = (torch.clamp(2.0 * peak / 127.0, min=1e-4) if dst == torch.int8
                   else torch.clamp(0.15 * peak, min=1e-4))
            assert bool(((deq - ref).abs() <= tol).all()), "dequantized rows out of tolerance"

        return fn, check

    nbytes = tokens * hidden * SRC[src].itemsize + tokens * (topk + shared) * hidden + experts * hidden * 4
    name = (f"scatter_quant/T{tokens}_H{hidden}_E{experts}_k{topk}_s{shared}_{src}_{dst_name}")
    return name, build, nbytes


# ------------------------------------------------------------- pack_a_scales

# A scales gemm2 reads, per row: (dtype, columns per scale or 0 for one per row).
PACK_SCALES = {"mxfp8": (torch.float8_e8m0fnu, 32), "per_token": (torch.float32, 0)}


def pack_a_scales_case(args, tokens, hidden, experts, topk, kind):
    from deepklox import moe_pack_a_scales
    from deepklox.moe_scales import pack_moe_scales_xe3, scale_a_max_elems

    def build():
        need(_C, "moe_pack_a_scales")
        dev = args.device
        dtype, group = PACK_SCALES[kind]
        rows = tokens * topk
        scale_k = hidden // group if group else 1
        torch.manual_seed(42)
        ids = torch.rand(tokens, experts, device=dev).topk(topk, dim=-1).indices.reshape(-1)
        counts = torch.bincount(ids, minlength=experts).int()
        shape = (rows, scale_k) if group else (rows,)
        if dtype == torch.float8_e8m0fnu:
            scale = torch.randint(120, 135, shape, dtype=torch.uint8, device=dev).view(dtype)
        else:
            scale = torch.rand(shape, device=dev)
        out = torch.empty(scale_a_max_elems(rows, experts, scale_k, dtype.itemsize), dtype=dtype,
                          device=dev)
        desc = torch.empty(2, experts + 1, dtype=torch.int32, device=dev)

        def fn():
            moe_pack_a_scales(scale, counts, out=out, expert_scale_desc=desc)

        def check():
            fn()
            b = torch.ones(experts, 1, scale_k, device=dev).to(dtype)
            # 64-wide groups: float32 128 x 128 is fp8_block, which pack_moe_scales_xe3 leaves unpadded
            ref, _ = pack_moe_scales_xe3(scale, b, counts, n=64, k=64 * scale_k,
                                         num_experts=experts, is_tensor=False, group_k=64,
                                         group_n=64)
            ref = ref.reshape(-1)
            got = out[: ref.numel()]
            assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8)), "padded surface"

        return fn, check

    itemsize = PACK_SCALES[kind][0].itemsize
    scale_k = hidden // PACK_SCALES[kind][1] if PACK_SCALES[kind][1] else 1
    nbytes = 2 * tokens * topk * scale_k * itemsize + experts * 4
    return f"pack_a_scales/T{tokens}_H{hidden}_E{experts}_k{topk}_{kind}", build, nbytes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--op", choices=("softmax_topk", "scatter_quant", "scale_quant", "pack_a_scales", "all"),
                   default="all")
    p.add_argument("--tokens", type=ints, default=[1, 64, 256], help="decode batch sizes")
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--hidden", type=ints, default=[7168])
    p.add_argument("--shared", type=int, default=0, help="shared experts (scatter_quant)")
    p.add_argument("--softmax-func", type=int, default=0, choices=(0, 1))
    p.add_argument("--no-renormalize", action="store_true",
                   help="renormalize=False (softmax_func 1 only)")
    p.add_argument("--src-dtype", choices=tuple(SRC), default="bfloat16")
    p.add_argument("--dst", choices=("fp8", "int8"), default="fp8")
    p.add_argument("--pack-scale", choices=tuple(PACK_SCALES), default="mxfp8",
                   help="A-scale recipe of pack_a_scales")
    add_args(p, warmup=5, iters=20)
    args = p.parse_args()

    ops = (("softmax_topk", "scatter_quant", "scale_quant", "pack_a_scales") if args.op == "all"
           else (args.op,))
    cases = []
    for op in ops:
        for t in args.tokens:
            if op == "softmax_topk":
                cases.append(softmax_topk_case(args, t, args.experts, args.topk, args.softmax_func,
                                               not args.no_renormalize))
            for h in args.hidden:
                if op == "scatter_quant":
                    cases.append(scatter_quant_case(args, t, h, args.experts, args.topk, args.src_dtype,
                                                    args.dst, args.shared))
                elif op == "scale_quant":
                    cases.append(scale_quant_case(args, t, h, args.src_dtype, args.dst))
                elif op == "pack_a_scales":
                    cases.append(pack_a_scales_case(args, t, h, args.experts, args.topk,
                                                    args.pack_scale))
    run_all([Case(name, lambda build=build, n=nbytes: (*build(), n)) for name, build, nbytes in cases], args)


if __name__ == "__main__":
    main()
