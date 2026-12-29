# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""gemm1 with gemm2's MX quant fused into the gate/up epilogue, against the unfused paths.

  fused     moe_gemm(activation="silu", out_scale=...)          quantized A + padded scales
  gate_up   moe_gemm(activation="silu")                           bf16 output, no quant
  unfused   moe_gemm(plain, bf16 [M, N]) + swiglu_dynamic_quant   e4m3 outputs only (mxfp8, w4a8)

vs_unfused / vs_gate_up: signed %, + = fused faster. tokens = rows of A (routed token slots).
routing even: rows split evenly over the experts; skewed: rows / topk tokens, each routed to
topk distinct experts drawn with weight 1 / (e + 1) (Zipf), so a few experts take most rows.

    python -P -m benchmarks.benchmark_moe_gate_up_quant --dtype mxfp8,mxfp4 --tokens 256,4096 \
        --experts 8,256 --routing even,skewed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.utils import add_bench_args, bench_gpu_time, bench_kwargs, quantiles
except ModuleNotFoundError:
    from utils import add_bench_args, bench_gpu_time, bench_kwargs, quantiles

from deepklox import moe_a_scale_desc, swiglu_dynamic_quant
from deepklox.moe_gemm_interface import moe_gemm
from deepklox.moe_scales import pack_moe_scales_xe3, scale_a_max_elems
from deepklox.moe_weights import (
    prepack_moe_weights_xe3,
)


def _e8m0(shape, device):
    return torch.full(shape, 1.0, device=device).to(torch.float8_e8m0fnu)


def routed_counts(routing, experts, tokens, topk, device):
    if routing == "even":
        counts = torch.full((experts,), tokens // experts, dtype=torch.int32)
        counts[: tokens % experts] += 1
    else:
        k = min(topk, experts)
        weight = 1.0 / torch.arange(1, experts + 1, dtype=torch.float64)
        g = torch.Generator().manual_seed(0)
        ids = torch.multinomial(
            weight.expand(max(1, tokens // k), experts), k, generator=g
        )
        counts = torch.bincount(ids.flatten(), minlength=experts).to(torch.int32)
    return counts.to(device)


# Each path takes its tensors as arguments so the graph timer can rotate them for cold L2.
def _fused(a, b, a_scale, b_scale, m_counts, out_scale, out_scale_desc):
    return moe_gemm(
        a,
        b,
        a_scale,
        b_scale,
        m_counts=m_counts,
        activation="silu",
        out_scale=out_scale,
        out_scale_desc=out_scale_desc,
    )


def _gate_up(a, b, a_scale, b_scale, m_counts):
    return moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts, activation="silu")


def _unfused(a, b, a_scale, b_scale, m_counts, smooth, expert_ids, q, s, desc):
    h = moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts)
    return swiglu_dynamic_quant(
        h,
        smooth,
        expert_ids,
        quant_tokens=q,
        per_token_scale=s,
        expert_scale_desc=desc,
        group_size=32,
    )


def build(dtype, counts, N, K, device):
    torch.manual_seed(0)
    experts, tokens = counts.numel(), int(counts.sum())
    half = N // 2
    if dtype == "mxfp4":
        a = torch.randint(0, 256, (tokens, K // 2), dtype=torch.uint8, device=device)
    else:
        a = (torch.randn(tokens, K, device=device) * 0.1).to(torch.float8_e4m3fn)
    if dtype == "mxfp8":
        w = (torch.randn(experts, N, K, device=device) * 0.1).to(torch.float8_e4m3fn)
        act = None
    else:
        w = torch.randint(
            0, 256, (experts, N, K // 2), dtype=torch.uint8, device=device
        )
        act = torch.float8_e4m3fn if dtype == "w4a8" else None
    a_s, b_s = _e8m0((tokens, K // 32), device), _e8m0((experts, N, K // 32), device)
    gu_scales = pack_moe_scales_xe3(
        a_s, b_s, counts, N, K, experts, is_tensor=False, gate_up=True
    )
    b_gu = prepack_moe_weights_xe3(w, activation_dtype=act, gate_up=True)
    out_scale = torch.empty(
        1,
        scale_a_max_elems(tokens, experts, half // 32, 1),
        dtype=torch.float8_e8m0fnu,
        device=device,
    )
    desc = moe_a_scale_desc(counts, tokens, half // 32, torch.float8_e8m0fnu)
    a_scale, b_scale = gu_scales
    gu = dict(a=a, b=b_gu, a_scale=a_scale, b_scale=b_scale, m_counts=counts)
    runs = {
        "fused": (_fused, dict(gu, out_scale=out_scale, out_scale_desc=desc)),
        "gate_up": (_gate_up, gu),
    }
    if dtype != "mxfp4":
        plain_a_scale, plain_b_scale = pack_moe_scales_xe3(
            a_s, b_s, counts, N, K, experts, is_tensor=False
        )
        expert_ids = torch.repeat_interleave(
            torch.arange(experts, dtype=torch.int32, device=device), counts.long()
        )
        runs["unfused"] = (
            _unfused,
            dict(
                a=a,
                b=prepack_moe_weights_xe3(w, activation_dtype=act),
                a_scale=plain_a_scale,
                b_scale=plain_b_scale,
                m_counts=counts,
                smooth=torch.ones(experts, half, dtype=torch.float32, device=device),
                expert_ids=expert_ids,
                q=torch.empty(tokens, half, dtype=torch.float8_e4m3fn, device=device),
                s=torch.empty_like(out_scale),
                desc=desc,
            ),
        )
    return runs


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dtype", default="mxfp8,mxfp4,w4a8")
    p.add_argument("--experts", default="8", help="expert counts, comma-separated")
    p.add_argument("--routing", default="even", help="even,skewed (see above)")
    p.add_argument(
        "--topk", type=int, default=8, help="experts per token, skewed routing"
    )
    p.add_argument("--tokens", default="64,512,4096,16384")
    p.add_argument(
        "--shapes",
        default="4096x4096,1536x7168",
        help="N x K of the gate/up GEMM (N = 2 * intermediate)",
    )
    p.add_argument("--paths", default="fused,gate_up,unfused", help="paths to time")
    p.add_argument("--device", default="xpu")
    add_bench_args(p)
    args = p.parse_args()
    # The timer's stream and cache flush use the current device.
    device = torch.device(args.device)
    if device.index is not None:
        torch.xpu.set_device(device)
    paths = args.paths.split(",")
    print(
        f"{'dtype':6} {'routing':7} {'E':>4} {'tokens':>6} {'max_m':>5} {'N':>5} {'K':>5} {'fused_us':>9} {'gate_up_us':>10} "
        f"{'unfused_us':>10} {'vs_gate_up':>10} {'vs_unfused':>10}"
    )
    for dtype in args.dtype.split(","):
        for shape in args.shapes.split(","):
            N, K = (int(v) for v in shape.split("x"))
            for experts, routing, tokens in (
                (int(e), r, int(t))
                for e in args.experts.split(",")
                for r in args.routing.split(",")
                for t in args.tokens.split(",")
            ):
                counts = routed_counts(routing, experts, tokens, args.topk, args.device)
                tokens, max_m = int(counts.sum()), int(counts.max())
                runs = build(dtype, counts, N, K, args.device)
                us = {
                    k: quantiles(
                        bench_gpu_time(f, input_kwargs=kw, **bench_kwargs(args))
                    )[0]
                    * 1e3
                    for k, (f, kw) in runs.items()
                    if k in paths
                }
                pct = {
                    k: f"{(us[k] / us['fused'] - 1) * 100:+.1f}%"
                    if k in us and "fused" in us
                    else "-"
                    for k in ("gate_up", "unfused")
                }
                print(
                    f"{dtype:6} {routing:7} {experts:>4} {tokens:>6} {max_m:>5} {N:>5} {K:>5} {us.get('fused', float('nan')):>9.1f} "
                    f"{us.get('gate_up', float('nan')):>10.1f} "
                    f"{us.get('unfused', float('nan')):>10.1f} {pct['gate_up']:>10} {pct['unfused']:>10}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
