#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SageAttention V1 (INT8 QK + MXFP8 PV) performance, fused and split.

V1 is the only engine that pairs an INT8 QK DPAS with a hardware-BDPAS MXFP8
PV, so its ceiling is set by the INT8 MMA rate rather than the E4M3 one. This
script reports three numbers per shape, all on the same cold-L2 timing path as
the rest of ``benchmarks/``:

  * ``e2e``    -- the public ``sageattn(..., precision="v1")`` call, i.e.
                  quantize + attend + output crop.
  * ``quant``  -- ``sageattn_quantize(fmt="int8_mxfp8")``, reported in GB/s
                  because it is bandwidth bound.
  * ``core``   -- ``sageattn_attention`` over the same operands, reported in
                  TOPS because it is compute bound.

A V2 MXFP8 e2e number is measured alongside as the reference the INT8 rewrite
is meant to beat. It is reported, never gated: the two engines use different
quantization formats, so only the attention half is comparable.

Usage (from the repo root, against the in-place build):

    ZE_AFFINITY_MASK=2 python benchmarks/bench_sageattn_v1_int8_tops.py --label gpu2
    ZE_AFFINITY_MASK=3 python benchmarks/bench_sageattn_v1_int8_tops.py --label gpu3

    # one shape only
    python benchmarks/bench_sageattn_v1_int8_tops.py --heads 40 \
        --seq-q 76800 --seq-kv 76800 --head-dim 128
"""

import argparse
import os
import sys

import torch

try:
    from benchmarks.utils import add_bench_args, bench_gpu_time, bench_kwargs
except ModuleNotFoundError:
    from utils import add_bench_args, bench_gpu_time, bench_kwargs

from deepklox import (
    sageattn,
    sageattn_attention,
    sageattn_format_info,
    sageattn_quantize,
)
from deepklox.sageattn_interface import _HAS_V1, _HAS_V2, _is_cri


# The reference peak shape the V3 benchmarks gate on, so the numbers here are
# directly comparable to the ones in bench_sageattn_v3_tops.py.
PEAK_SHAPE = dict(heads=40, seq_q=76800, seq_kv=76800, head_dim=128)

# The Wan 720p self-attention length used by the docs and the regression
# manifest; it is not a multiple of the 512-row Q tile, so it exercises the
# padded-Q crop path the fused entry pays for and the split does not.
WAN_SHAPE = dict(heads=40, seq_q=75600, seq_kv=75600, head_dim=128)

# Rectangular KV: the operand-reuse case the quant/attend split exists for.
RECT_SHAPE = dict(heads=40, seq_q=29696, seq_kv=30080, head_dim=128)

SHAPES = {"peak": PEAK_SHAPE, "wan": WAN_SHAPE, "rect": RECT_SHAPE}


def _check_env():
    if not torch.xpu.is_available():
        return "XPU not available"
    if not _is_cri():
        pp = torch.xpu.get_device_properties(0)
        return f"requires CRI (Xe3P); detected {pp.name}"
    if not _HAS_V1:
        return (
            "built without SageAttention V1; rebuild with "
            "DEEPKLOX_SAGEATTN_V1=1"
        )
    return None


def _mk(shape, layout, device):
    torch.manual_seed(0)
    h, d = shape["heads"], shape["head_dim"]
    sq, skv = shape["seq_q"], shape["seq_kv"]
    if layout == "NHD":
        qs, ks = (1, sq, h, d), (1, skv, h, d)
    else:
        qs, ks = (1, h, sq, d), (1, h, skv, d)
    return (
        torch.randn(qs, dtype=torch.bfloat16, device=device),
        torch.randn(ks, dtype=torch.bfloat16, device=device),
        torch.randn(ks, dtype=torch.bfloat16, device=device),
    )


def _mean_ms(fn, args, input_args=()):
    samples = bench_gpu_time(fn, input_args=input_args, **bench_kwargs(args))
    return sum(samples) / len(samples)


def attention_flops(shape):
    """4 * B * H * Sq * Skv * D, the convention every sageattn TOPS script uses."""
    return (
        4.0 * shape["heads"] * shape["seq_q"] * shape["seq_kv"]
        * shape["head_dim"]
    )


def quant_bytes_moved(shape, fmt):
    """Bytes the quantizer reads plus writes, over the PADDED output extent.

    Reads: BF16 Q + K + V, one element per (seq, head, dim). V1 defaults to
    ``smooth_k=True``, which costs one extra BF16 read of K for the mean pass
    (``compute_seq_mean_bias``) -- counted, because it is real traffic.
    Writes: INT8 Q/K payload padded to the V1 Q tile / 64-token block, MXFP8 V
    payload padded to 64 tokens, plus the per-64-token FP32 Q/K scales and the
    one-byte-per-32-element UE8M0 V scales.
    """
    info = sageattn_format_info(fmt)
    h, d = shape["heads"], shape["head_dim"]
    sq, skv = shape["seq_q"], shape["seq_kv"]
    # Q is padded to one kernel Q tile (512/256/128), K/V to 64 tokens.
    tile_q = 512 if d == 128 else 256 if d == 256 else 128
    psq = -(-sq // tile_q) * tile_q
    pskv = -(-skv // 64) * 64

    bits = {"e2m1": 4, "e4m3": 8, "int8": 8}
    read = 2 * (sq * h * d + skv * h * d + skv * h * d)
    read += 2 * (skv * h * d)  # smooth_k mean pass re-reads K

    write = (psq * h * d * bits[info["qk"]] + 7) // 8
    write += (pskv * h * d * bits[info["qk"]] + 7) // 8
    write += (pskv * h * d * bits[info["pv"]] + 7) // 8
    # block64 FP32 scales: one per 64 tokens per head.
    write += ((psq + 63) // 64) * h * 4
    write += ((pskv + 63) // 64) * h * 4
    # mx32 UE8M0 scales: one byte per 32 elements along the channel axis.
    write += (pskv * h * d // 32) * 1
    return read + write


def measure(shape, layout, args, device):
    q, k, v = _mk(shape, layout, device)
    tf = attention_flops(shape)

    def fused_v1(qq, kk, vv):
        return sageattn(qq, kk, vv, tensor_layout=layout, precision="v1")

    def fused_v2(qq, kk, vv):
        return sageattn(qq, kk, vv, tensor_layout=layout, precision="mxfp8")

    def quant_fn(qq, kk, vv):
        return sageattn_quantize(qq, kk, vv, fmt="int8_mxfp8",
                                 tensor_layout=layout)

    # Warm the allocator and the kernel's own workspace sizing first.
    operands = quant_fn(q, k, v)
    sageattn_attention(operands, tensor_layout=layout)

    def core_fn(q_data, q_scale, k_data, k_scale, v_data, v_scale):
        return sageattn_attention(
            operands._replace(
                q_data=q_data, q_scale=q_scale, k_data=k_data,
                k_scale=k_scale, v_data=v_data, v_scale=v_scale,
            ),
            tensor_layout=layout,
        )

    out = dict(
        e2e_v1_ms=_mean_ms(fused_v1, args, (q, k, v)),
        quant_ms=_mean_ms(quant_fn, args, (q, k, v)),
        core_ms=_mean_ms(core_fn, args, operands.buffers()),
    )
    if _HAS_V2:
        out["e2e_v2_ms"] = _mean_ms(fused_v2, args, (q, k, v))
    return out, tf


def report(label, shape, layout, r, tf):
    gb = quant_bytes_moved(shape, "int8_mxfp8") / 1e9
    quant_bw = gb / (r["quant_ms"] * 1e-3)
    e2e_tops = tf / (r["e2e_v1_ms"] * 1e-3) / 1e12
    core_tops = tf / (r["core_ms"] * 1e-3) / 1e12
    split_ms = r["quant_ms"] + r["core_ms"]

    print(f"\n=== {label}  V1 int8_mxfp8  layout={layout} ===")
    print(f"  shape      B1 H{shape['heads']} Sq{shape['seq_q']} "
          f"Skv{shape['seq_kv']} D{shape['head_dim']}")
    print(f"  e2e (v1)   {r['e2e_v1_ms']:8.3f} ms   {tf / 1e12:7.3f} TFLOP    "
          f"{e2e_tops:8.1f} TOPS")
    print(f"  quant      {r['quant_ms']:8.3f} ms   {gb:7.3f} GB moved   "
          f"{quant_bw:8.1f} GB/s")
    print(f"  core       {r['core_ms']:8.3f} ms   {tf / 1e12:7.3f} TFLOP    "
          f"{core_tops:8.1f} TOPS")
    print(f"  quant+core {split_ms:8.3f} ms   vs e2e {r['e2e_v1_ms']:.3f} ms   "
          f"delta {split_ms - r['e2e_v1_ms']:+.3f} ms "
          f"({100.0 * (split_ms - r['e2e_v1_ms']) / r['e2e_v1_ms']:+.1f}%)")
    print(f"  quant share of e2e: {100.0 * r['quant_ms'] / r['e2e_v1_ms']:.1f}%")
    if "e2e_v2_ms" in r:
        v2_tops = tf / (r["e2e_v2_ms"] * 1e-3) / 1e12
        print(f"  e2e (v2)   {r['e2e_v2_ms']:8.3f} ms   {tf / 1e12:7.3f} TFLOP    "
              f"{v2_tops:8.1f} TOPS   [mxfp8 reference]")
        print(f"  v1 vs v2 e2e: {100.0 * (r['e2e_v1_ms'] / r['e2e_v2_ms'] - 1):+.1f}%")

    return dict(
        label=label, layout=layout, **shape,
        e2e_v1_ms=r["e2e_v1_ms"], quant_ms=r["quant_ms"], core_ms=r["core_ms"],
        e2e_v1_tops=e2e_tops, quant_gbps=quant_bw, core_tops=core_tops,
        e2e_v2_ms=r.get("e2e_v2_ms"),
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--seq-q", type=int, default=None)
    ap.add_argument("--seq-kv", type=int, default=None)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--layout", default="HND", choices=["HND", "NHD"])
    ap.add_argument("--label", default=None,
                    help="name for this run, e.g. gpu2 (default: device index)")
    ap.add_argument("--shapes", default="peak,wan,rect",
                    help="comma list of peak,wan,rect (default: all three)")
    add_bench_args(ap)
    args = ap.parse_args()

    reason = _check_env()
    if reason:
        print(f"SKIP: {reason}", file=sys.stderr)
        return 1

    device = "xpu"
    index = torch.xpu.current_device()
    label = args.label or f"gpu{index}"
    props = torch.xpu.get_device_properties(index)
    print(f"device {index}: {props.name}  "
          f"(ZE_AFFINITY_MASK={os.environ.get('ZE_AFFINITY_MASK', '-')})")

    if args.heads is not None:
        todo = [dict(
            heads=args.heads,
            seq_q=args.seq_q or args.seq_kv,
            seq_kv=args.seq_kv or args.seq_q,
            head_dim=args.head_dim,
        )]
        label = f"{label}/custom"
    else:
        todo = [SHAPES[n.strip()] for n in args.shapes.split(",") if n.strip()]

    rows = []
    for i, shape in enumerate(todo):
        r, tf = measure(shape, args.layout, args, device)
        rows.append(report(f"{label}/{i}", shape, args.layout, r, tf))

    print(f"\n=== summary {label} V1 int8_mxfp8 layout={args.layout} ===")
    print(f"{'shape':16s} {'e2e ms':>9s} {'e2e TOPS':>9s} {'quant ms':>9s} "
          f"{'GB/s':>8s} {'core ms':>9s} {'core TOPS':>10s} {'v2 e2e TOPS':>12s}")
    for row in rows:
        shape = f"H{row['heads']}/{row['seq_q']}x{row['seq_kv']}/D{row['head_dim']}"
        v2 = ("-" if row["e2e_v2_ms"] is None
              else f"{4.0 * row['heads'] * row['seq_q'] * row['seq_kv'] * row['head_dim'] / (row['e2e_v2_ms'] * 1e-3) / 1e12:.1f}")
        print(f"{shape:16s} {row['e2e_v1_ms']:9.3f} {row['e2e_v1_tops']:9.1f} "
              f"{row['quant_ms']:9.3f} {row['quant_gbps']:8.1f} "
              f"{row['core_ms']:9.3f} {row['core_tops']:10.1f} {v2:>12s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
