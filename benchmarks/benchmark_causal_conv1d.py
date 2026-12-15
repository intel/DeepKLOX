# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the standalone causal conv1d (Xe3P/CRI).

Shapes and workloads follow vllm-xpu-kernels' KDA short-conv benchmark:
q/k/v projections of ``hidden`` channels each, one shared ``[slots, W - 1,
3 * hidden]`` conv-state pool, random slots and random ``has_initial_state``.

Time is the mean over --iters calls of each call's device time through
``benchmarks.utils.bench_gpu_time`` (``--timer profiler`` by default: the span
of the kernels it launches, so host launch overhead is excluded), each call
after a cold-L2 sweep (``--l2-flush``). With ``--l2-flush clean``, ``wb us`` is
what a call left dirty in L2 (the median over untimed calls after the timed
ones); "-" with the dirty sweep. Rules: ``docs/benchmarking.md``.
Bandwidth uses the algorithmic byte model: inputs + outputs + state read and
write for every sequence + bf16 weights.

Examples:
  python benchmarks/benchmark_causal_conv1d.py
  python benchmarks/benchmark_causal_conv1d.py --model kimi_tp4 --workload prefill_b4_2k
  python benchmarks/benchmark_causal_conv1d.py --op update --iters 200
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
from deepklox import (
    causal_conv1d_prepare_weight,
    causal_conv1d_varlen,
    causal_conv1d_varlen_update,
    kda_causal_conv1d,
)

DEVICE = "xpu"

# name -> (hidden per q/k/v, width, segments). segments=3: KDA q/k/v;
# segments=1: one fused [T, hidden] input.
MODEL_SHAPES = {
    "kimi_tp1": (4096, 4, 3),
    "kimi_tp2": (2048, 4, 3),
    "kimi_tp4": (1024, 4, 3),
    "kimi_tp8": (512, 4, 3),
    "qwen_gdn_tp4": (2560, 4, 1),
    # GDN q|k|v channels, nk=8 nv=24 head dim 128: D = 2*8*128 + 24*128.
    "gdn_d5120": (5120, 4, 1),
}

# name -> (kind, batch, tokens per prefill, decode fraction)
WORKLOADS = {
    "decode_b1": ("decode", 1, 1, 1.0),
    "decode_b8": ("decode", 8, 1, 1.0),
    "decode_b32": ("decode", 32, 1, 1.0),
    "decode_b128": ("decode", 128, 1, 1.0),
    "decode_b256": ("decode", 256, 1, 1.0),
    "decode_b40": ("decode", 40, 1, 1.0),
    "prefill_b1_1k": ("prefill", 1, 1024, 0.0),
    "prefill_b1_4k": ("prefill", 1, 4096, 0.0),
    "prefill_b1_8k": ("prefill", 1, 8192, 0.0),
    "prefill_b1_32k": ("prefill", 1, 32768, 0.0),
    "prefill_b4_2k": ("prefill", 4, 2048, 0.0),
    "prefill_b8_1k": ("prefill", 8, 1024, 0.0),
    "prefill_b16_512": ("prefill", 16, 512, 0.0),
    "prefill_b32_256": ("prefill", 32, 256, 0.0),
    "mix_b32_1k_d050": ("mix", 32, 1024, 0.50),
    "mix_b64_512_d075": ("mix", 64, 512, 0.75),
    "mix_b16_2k_d025": ("mix", 16, 2048, 0.25),
}


def make_case(hidden, width, segments, kind, batch, seq, dfrac, seed=0):
    rng = random.Random(seed)
    num_decodes = batch if kind == "decode" else int(round(batch * dfrac))
    num_prefills = batch - num_decodes
    lengths = [1] * num_decodes + [seq] * num_prefills
    T = sum(lengths)
    dim = hidden * segments
    nslots = max(256, 2 * batch)

    x = torch.randn(T, dim, device=DEVICE, dtype=torch.bfloat16) * 0.5
    xs = [s.contiguous() for s in x.split(hidden, dim=1)] if segments == 3 else [x]
    ws = [torch.randn(hidden, width, device=DEVICE) * 0.4 for _ in range(segments)]
    wt = causal_conv1d_prepare_weight(ws)
    state = torch.randn(nslots, width - 1, dim, device=DEVICE, dtype=torch.bfloat16)
    slots = torch.tensor(rng.sample(range(nslots), batch), dtype=torch.int32, device=DEVICE)
    has_init = torch.tensor([rng.random() > 0.5 for _ in range(batch)], device=DEVICE)
    off = [0]
    for n in lengths:
        off.append(off[-1] + n)
    qsl = torch.tensor(off, dtype=torch.int32, device=DEVICE)
    outs = [torch.empty_like(t) for t in xs]
    return dict(
        xs=xs, ws=ws, wt=wt, state=state, slots=slots, has_init=has_init, qsl=qsl,
        outs=outs, T=T, dim=dim, batch=batch, width=width,
        num_decodes=num_decodes, num_prefills=num_prefills,
    )


def model_bytes(c):
    bpe = 2
    io = 2 * c["T"] * c["dim"] * bpe
    state = 2 * c["batch"] * c["dim"] * (c["width"] - 1) * bpe
    weights = c["dim"] * c["width"] * bpe
    return io + state + weights


def device_us(fn, args):
    """(mean device us per call, median write-back us per call or None)."""
    times_ms = bench_gpu_time(fn, **bench_kwargs(args))
    writeback = writeback_calls(fn, args, iters=args.iters)
    return sum(times_ms) / len(times_ms) * 1e3, writeback_median(writeback)


def runners(c, op):
    xs, outs = c["xs"], c["outs"]
    if op == "fwd":
        if len(xs) == 3:
            q, k, v = xs
            return lambda: kda_causal_conv1d(
                q, k, v, c["state"], *c["ws"],
                c["num_prefills"], c["num_decodes"], 0,
                c["has_init"], c["qsl"], None, c["slots"],
                None, None, None, None, c["T"],
                conv_weight_tap_major=c["wt"],
            )
        return lambda: causal_conv1d_varlen(
            xs, c["wt"], c["qsl"], conv_states=c["state"], cache_indices=c["slots"],
            has_initial_state=c["has_init"], num_tokens=c["T"], out=outs,
        )
    return lambda: causal_conv1d_varlen_update(
        xs, c["state"], c["wt"], conv_state_indices=c["slots"], out=outs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="*", default=list(MODEL_SHAPES), choices=list(MODEL_SHAPES))
    p.add_argument("--workload", nargs="*", default=list(WORKLOADS), choices=list(WORKLOADS))
    p.add_argument("--op", choices=["fwd", "update", "both"], default="both",
                   help="fwd: varlen (KDA wrapper for 3 segments); update: decode workloads only")
    add_bench_args(p, warmup=10, iters=100)
    p.set_defaults(timer="profiler")
    args = p.parse_args()

    print(f"device: {torch.xpu.get_device_name()}")
    print(bench_mode_line(args))
    hdr = f"{'model':<14}{'workload':<19}{'op':<8}{'T':>7}{'us':>10}{'wb us':>9}{'GB/s':>9}{'MB':>9}"
    print(hdr)
    print("-" * len(hdr))
    for m in args.model:
        hidden, width, segments = MODEL_SHAPES[m]
        for wname in args.workload:
            kind, batch, seq, dfrac = WORKLOADS[wname]
            ops = ["fwd", "update"] if args.op == "both" else [args.op]
            for op in ops:
                if op == "update" and kind != "decode":
                    continue
                c = make_case(hidden, width, segments, kind, batch, seq, dfrac)
                us, wb = device_us(runners(c, op), args)
                b = model_bytes(c)
                reporter.record(f"{m}/{wname}/{op}", us, metric="device", bw_gbs=b / us / 1e3)
                print(f"{m:<14}{wname:<19}{op:<8}{c['T']:>7}{us:>10.2f}{writeback_cell(wb, '>9.2f')}"
                      f"{b / us / 1e3:>9.1f}{b / 1e6:>9.2f}")
                del c
    torch.xpu.synchronize()


if __name__ == "__main__":
    main()
