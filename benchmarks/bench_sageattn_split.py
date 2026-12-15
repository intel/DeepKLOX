#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Quant / compute split benchmark: quantization in GB/s, attention in TOPS.

The split exposes two independently measurable halves, and they are bounded by
different things, so they are reported in different units:

  * **quant** is bandwidth-bound. It reads BF16 Q/K/V and writes the MX payload
    plus the UE8M0 scale grid, so the meaningful number is achieved GB/s
    against the bytes actually moved:

        bytes = bytes(Q) + bytes(K) + bytes(V) + payload + scales

    Reporting it in TOPS would hide exactly what the kernel is limited by.
  * **core** is compute-bound. It reads the quantized operands and runs the two
    GEMMs, so it is reported in TOPS against 4*B*H*Sq*Skv*D flops, the same
    convention ``bench_sageattn_v3_tops.py`` uses.

The same script also reports the fused entry point, so the split's overhead is
visible: ``fused`` should be close to ``quant + core`` once the two halves stop
overlapping, and any surplus is launch/allocator cost the split introduced.

Run it per device, one process each, on free cards:

    ZE_AFFINITY_MASK=2 python benchmarks/bench_sageattn_split.py --label gpu2
    ZE_AFFINITY_MASK=3 python benchmarks/bench_sageattn_split.py --label gpu3

Usage:
    python benchmarks/bench_sageattn_split.py [--fmt mxfp4] [--iters 30]

``--fmt`` names are ``<qk payload>`` or ``<qk payload>_<pv payload>``, and every
one of them implies MX scales: a shared UE8M0 exponent per 32-element group
along the channel axis (the OCP Microscaling block size, not a head-dim or
sequence-tile size). So ``mxfp4`` is E2M1 QK and PV, ``mxfp8`` is E4M3 QK and
PV, and ``mxfp4_mxfp8`` is the mixed E2M1 QK / E4M3 PV pair. The ``mx`` prefix
already states the group-32 scheme, so a ``_mx32`` suffix would be redundant.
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
    sageattn_v3,
    sageattn_v3_hybrid,
)
from deepklox.sageattn_interface import (
    _HAS_V2,
    _HAS_V3_HYBRID,
    _HAS_V3_PURE,
    _is_cri,
)


# The reference peak shape the V3 benchmarks gate on: B1/H40/S76800/D128. Kept
# in sync with bench_sageattn_v3_tops.py so the core number here is comparable
# to the number that benchmark reports.
PEAK_SHAPE = dict(heads=40, seq_q=76800, seq_kv=76800, head_dim=128)

# A second shape with a rectangular KV, which is the case the split exists for:
# one quantized K/V is attended by more query rows than it has itself, so the
# operand reuse the split enables is actually exercised.
RECT_SHAPE = dict(heads=40, seq_q=29696, seq_kv=30080, head_dim=128)

SPLITTABLE_FUSED = {
    "mxfp4": lambda q, k, v, layout: sageattn_v3(
        q, k, v, tensor_layout=layout, bf16_scores=False
    ),
    "mxfp4_mxfp8": lambda q, k, v, layout: sageattn_v3_hybrid(
        q, k, v, tensor_layout=layout
    ),
    # V2 MXFP8 has a per-tensor quantizer too, so its split is measurable as
    # well. It is the only format that also accepts GQA and fp16.
    "mxfp8": lambda q, k, v, layout: sageattn(
        q, k, v, tensor_layout=layout, precision="mxfp8"
    ),
}


def _check_env(fmt):
    if not torch.xpu.is_available():
        return "XPU not available"
    if not _is_cri():
        pp = torch.xpu.get_device_properties(0)
        return f"requires CRI (Xe3P); detected {pp.name}"
    if fmt not in SPLITTABLE_FUSED:
        return (
            f"fmt={fmt!r} has no separate quantizer yet; the splittable formats "
            f"are {', '.join(SPLITTABLE_FUSED)}"
        )
    if fmt == "mxfp4" and not _HAS_V3_PURE:
        return "built without SageAttention V3 pure (DEEPKLOX_SAGEATTN_V3=1)"
    if fmt == "mxfp4_mxfp8" and not _HAS_V3_HYBRID:
        return "built without SageAttention V3 Hybrid (DEEPKLOX_SAGEATTN_V3_HYBRID=1)"
    if fmt == "mxfp8" and not _HAS_V2:
        return "built without SageAttention V2 (DEEPKLOX_SAGEATTN_V2=1)"
    return None


# ---------------------------------------------------------------------------
# Traffic and work models
# ---------------------------------------------------------------------------


def quant_bytes_moved(shape, fmt):
    """Bytes the quantizer reads plus writes, for the achieved-GB/s figure.

    Read: the caller's BF16 Q and K, plus V -- **twice** for ``mxfp8``, whose
    split defaults to ``smooth_v=True``. Smoothing subtracts the per-channel
    sequence mean from V before quantizing, and the reference implementation
    computes that mean in a separate ``seq_mean_batch`` pass, so V's BF16 bytes
    cross the bus once for the mean and once for the quantization. Counting it
    once understated ``mxfp8`` traffic by a full V read and inflated the
    reported GB/s, which is the one number this benchmark exists to report.

    Write: the packed payload plus its scale grid, both over the *padded*
    extent, because that is what the quantizer emits, plus the per-channel mean
    buffer ``mxfp8`` produces.
    """
    info = sageattn_format_info(fmt)
    align = info["alignment"]
    h, d = shape["heads"], shape["head_dim"]
    sq, skv = shape["seq_q"], shape["seq_kv"]
    psq = -(-sq // align) * align
    pskv = -(-skv // align) * align

    bits = {"e2m1": 4, "e4m3": 8, "int8": 8}
    scale_bytes = {"mx32": 1, "block64": 4, "channel": 4, "none": 0}
    group = {"mx32": 32, "block64": 64}

    # `sageattn_quantize` resolves smooth_v to True for the V2 MXFP8 format and
    # to False for both MXFP4 ones, matching each engine's fused numerics.
    smooth_v = fmt == "mxfp8"

    # Reads: BF16 in, one element per (seq, head, dim) as the caller supplied
    # it. V is read twice under smoothing -- once by the mean pass, once by the
    # quantizer.
    v_reads = 2 if smooth_v else 1
    read = 2 * (sq * h * d + skv * h * d * (1 + v_reads))

    # Writes: Q and K payloads at the QK width, V at the PV width.
    write = (psq * h * d * bits[info["qk"]] + 7) // 8
    write += (pskv * h * d * bits[info["qk"]] + 7) // 8
    write += (pskv * h * d * bits[info["pv"]] + 7) // 8

    # Writes: scale grids. The two schemes count different things:
    #   mx32    -- one UE8M0 byte per 32 *elements along the channel axis*, so
    #              padded_seq * h * d / 32 per operand. Counting only one byte
    #              per 32 sequence rows dropped the head_dim factor and
    #              undercounted every MX scale write by D.
    #   block64 -- one scale per 64-token block per head (Q/K), so the token
    #              block rule applies and there is no d factor.
    #   channel -- one scale per (head, channel) for V.
    qk_bytes = scale_bytes[info["qk_scale"]]
    if info["qk_scale"] == "mx32":
        write += (psq * h * d // group["mx32"]) * qk_bytes
        write += (pskv * h * d // group["mx32"]) * qk_bytes
    elif info["qk_scale"] == "block64":
        write += ((psq + group["block64"] - 1) // group["block64"]) * h * qk_bytes
        write += ((pskv + group["block64"] - 1) // group["block64"]) * h * qk_bytes
    if info["pv_scale"] == "mx32":
        write += (pskv * h * d // group["mx32"]) * scale_bytes["mx32"]
    elif info["pv_scale"] == "channel":
        write += h * d * scale_bytes["channel"]

    # Writes: the per-channel V mean the smoothing pass produces, which the
    # epilogue reads back to add in. Same shape and dtype as V's channel scales.
    if smooth_v:
        write += h * d * scale_bytes.get(info["pv_scale"], 0)

    return read + write


def attention_flops(shape):
    """4 * B * H * Sq * Skv * D, the convention the V3 benchmarks use."""
    return 4.0 * shape["heads"] * shape["seq_q"] * shape["seq_kv"] * shape["head_dim"]


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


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
    """Mean per-call GPU time in ms, through ``bench_gpu_time``.

    ``bench_gpu_time`` returns one sample per timed iteration rather than a
    single mean, so the reduction lives here. ``input_args`` holds the device
    tensors ``fn`` is called with: the event timer flushes L2 itself and does
    not need them, but the graph timer only gets a cold cache by rotating them,
    so they are passed whenever ``fn`` takes the operands directly.
    """
    samples = bench_gpu_time(
        fn,
        input_args=input_args,
        **bench_kwargs(args),
    )
    return sum(samples) / len(samples)


def _kernel_breakdown(fn, device):
    """Per-call device time (microseconds) per kernel, keyed by kernel name.

    Attributes the wall clock to the kernels that produced it. Uses the
    profiler and reads ``self_device_time_total`` across the recorded calls,
    which is what ``device_calls`` used to do in this file before the benchmark
    utilities moved to the FlashInfer-shaped API. The unit is microseconds per
    call, which is the contract ``_fmt_kernels`` converts to milliseconds.
    """
    from torch.profiler import ProfilerActivity, profile

    calls = 3
    for _ in range(calls):
        fn()
    torch.xpu.synchronize(device)

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        for _ in range(calls):
            fn()
        torch.xpu.synchronize(device)

    out = {}
    for e in prof.key_averages():
        name = getattr(e, "key", getattr(e, "name", ""))
        us = e.self_device_time_total
        if us:
            # key_averages() has already summed over the recorded calls.
            out.setdefault(name, []).append(us / calls)
    return out


def measure(shape, fmt, layout, args, device):
    q, k, v = _mk(shape, layout, device)

    # Warm the allocator and the kernel's own workspace sizing before any
    # timing, so the first measured call is not the one that pays for them.
    operands = sageattn_quantize(q, k, v, fmt=fmt, tensor_layout=layout)
    sageattn_attention(operands, tensor_layout=layout)

    # These take their tensors as ARGUMENTS, not as closure captures, because
    # bench_gpu_time calls `fn(*input_args)` and the graph timer swaps those
    # arguments for freshly cloned copies to get a cold cache. A closure would
    # ignore the rotation and quietly time a hot L2.
    def quant_fn(q, k, v):
        return sageattn_quantize(q, k, v, fmt=fmt, tensor_layout=layout)

    def fused_fn(q, k, v):
        return SPLITTABLE_FUSED[fmt](q, k, v, layout)

    # The core half is rotated through its six buffers rather than through the
    # `sageattn_quantized` itself: that is a NamedTuple, and rotation deep-copies
    # tuples into PLAIN tuples, which would strip the class and the metadata
    # `sageattn_attention` needs. The buffers go back on the same set here.
    def core_fn(q_data, q_scale, k_data, k_scale, v_data, v_scale):
        return sageattn_attention(
            operands._replace(
                q_data=q_data, q_scale=q_scale, k_data=k_data,
                k_scale=k_scale, v_data=v_data, v_scale=v_scale,
            ),
            tensor_layout=layout,
        )

    return dict(
        quant_ms=_mean_ms(quant_fn, args, (q, k, v)),
        core_ms=_mean_ms(core_fn, args, operands.buffers()),
        fused_ms=_mean_ms(fused_fn, args, (q, k, v)),
        quant_kernels=_kernel_breakdown(lambda: quant_fn(q, k, v), device),
        core_kernels=_kernel_breakdown(lambda: core_fn(*operands.buffers()),
                                       device),
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _short_kernel(name):
    """Cutlass kernel names are full template expansions; keep the leaf."""
    leaf = name.split("<", 1)[0]
    leaf = leaf.replace("deepklox::sageattn::pure::", "")
    leaf = leaf.replace("deepklox::sageattn::hybrid::", "")
    leaf = leaf.replace("cutlass::fmha::kernel::", "")
    leaf = leaf.replace("deepklox::mha::kernel::", "")
    return leaf.split("::")[-1]


def _fmt_kernels(names):
    parts = []
    for name, samples in sorted(names.items(), key=lambda kv: -sum(kv[1])):
        total = sum(samples) / len(samples) / 1000.0  # ms
        parts.append(f"{_short_kernel(name)}={total:.3f}ms")
    return "; ".join(parts) if parts else "-"


def report(label, shape, fmt, layout, r):
    gb = quant_bytes_moved(shape, fmt) / 1e9
    quant_bw = gb / (r["quant_ms"] * 1e-3)
    tf = attention_flops(shape)
    core_tops = tf / (r["core_ms"] * 1e-3) / 1e12
    fused_tops = tf / (r["fused_ms"] * 1e-3) / 1e12

    print(f"\n=== {label}  fmt={fmt}  layout={layout} ===")
    print(
        f"  shape      B1 H{shape['heads']} Sq{shape['seq_q']} "
        f"Skv{shape['seq_kv']} D{shape['head_dim']}"
    )
    print(f"  quant      {r['quant_ms']:8.3f} ms   {gb:7.3f} GB moved   "
          f"{quant_bw:8.1f} GB/s")
    print(f"  core       {r['core_ms']:8.3f} ms   {tf / 1e12:7.3f} TFLOP    "
          f"{core_tops:8.1f} TOPS")
    print(f"  fused      {r['fused_ms']:8.3f} ms   {tf / 1e12:7.3f} TFLOP    "
          f"{fused_tops:8.1f} TOPS")
    split_ms = r["quant_ms"] + r["core_ms"]
    print(f"  quant+core {split_ms:8.3f} ms   vs fused {r['fused_ms']:.3f} ms   "
          f"delta {split_ms - r['fused_ms']:+.3f} ms "
          f"({100.0 * (split_ms - r['fused_ms']) / r['fused_ms']:+.1f}%)")
    print(f"  quant share of fused: {100.0 * r['quant_ms'] / r['fused_ms']:.1f}%")
    print(f"  quant kernels: {_fmt_kernels(r['quant_kernels'])}")
    print(f"  core  kernels: {_fmt_kernels(r['core_kernels'])}")

    return dict(
        label=label,
        fmt=fmt,
        layout=layout,
        heads=shape["heads"],
        seq_q=shape["seq_q"],
        seq_kv=shape["seq_kv"],
        head_dim=shape["head_dim"],
        quant_ms=r["quant_ms"],
        core_ms=r["core_ms"],
        fused_ms=r["fused_ms"],
        quant_gbps=quant_bw,
        core_tops=core_tops,
        fused_tops=fused_tops,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmt", default="mxfp4",
                    help="quantization format (default: mxfp4)")
    ap.add_argument("--layout", default="NHD", choices=["HND", "NHD"])
    ap.add_argument("--label", default=None,
                    help="name for this run, e.g. gpu2 (default: device index)")
    ap.add_argument("--shapes", default="peak,rect",
                    help="comma list of peak,rect (default: both)")
    # --warmup / --iters / --l2-flush / --timer / --hot-l2, so this script is
    # measured the same way as the rest of benchmarks/ instead of carrying its
    # own private iteration flags.
    add_bench_args(ap)
    args = ap.parse_args()

    reason = _check_env(args.fmt)
    if reason:
        print(f"SKIP: {reason}", file=sys.stderr)
        return 1

    device = "xpu"
    index = torch.xpu.current_device()
    label = args.label or f"gpu{index}"
    props = torch.xpu.get_device_properties(index)
    print(f"device {index}: {props.name}  (ZE_AFFINITY_MASK={os.environ.get('ZE_AFFINITY_MASK','-')})")

    shapes = {
        "peak": PEAK_SHAPE,
        "rect": RECT_SHAPE,
    }
    rows = []
    for name in [s.strip() for s in args.shapes.split(",") if s.strip()]:
        r = measure(shapes[name], args.fmt, args.layout, args, device)
        rows.append(report(f"{label}/{name}", shapes[name], args.fmt,
                           args.layout, r))

    # A compact table across shapes makes the device-to-device comparison easy.
    print(f"\n=== summary {label} fmt={args.fmt} layout={args.layout} ===")
    print(f"{'shape':10s} {'quant ms':>9s} {'GB/s':>8s} {'core ms':>9s} "
          f"{'TOPS':>8s} {'fused ms':>9s} {'fused TOPS':>11s}")
    for row in rows:
        shape = f"H{row['heads']}/{row['seq_q']}x{row['seq_kv']}"
        print(f"{shape:10s} {row['quant_ms']:9.3f} {row['quant_gbps']:8.1f} "
              f"{row['core_ms']:9.3f} {row['core_tops']:8.1f} "
              f"{row['fused_ms']:9.3f} {row['fused_tops']:11.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
