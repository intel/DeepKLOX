# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark chunk_gated_delta_rule_with_conv against the two calls it replaces.

Each row times, on the same inputs:
  two_ops         causal_conv1d_fn, then chunk_gated_delta_rule
  separate_kernel chunk_gated_delta_rule_with_conv(conv_placement="separate_kernel")
  chunk_kernels   chunk_gated_delta_rule_with_conv(conv_placement="chunk_kernels")
  chunk_kernels_fp32_v   the same with round_v=False

The latency is the median E2E round trip: a synchronize before t0, the call,
then a synchronize before t2, with no event or profiler in the region. Before
each call, outside the region, a cold-L2 sweep (``--l2-flush``, see
``docs/benchmarking.md``) leaves its data cold. Host
issue is t1 - t0, with t1 taken as the call returns. With ``--l2-flush clean``,
`<arm>_writeback_us` is the write-back of what the call left dirty in L2, which
the kernels after it pay in a model (``benchmarks/utils.py`` ``writeback_calls``:
the median over untimed calls after the timed ones); empty with the dirty sweep.
The arms of a row run interleaved, so drift hits them alike. `placement` is
where chunk_kernels runs the conv for that row on this device.

Examples:
  python benchmarks/benchmark_gdn_prefill_conv.py --csv out.csv
  python benchmarks/benchmark_gdn_prefill_conv.py --num-v-heads 32 \
      --lengths 2048 --lengths 512,512,512,512 --iters 200
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from deepklox.gdn_interface import (
    causal_conv1d_fn,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_with_conv,
    prepack_causal_conv1d_weight,
)

try:
    from benchmarks.utils import flush_l2_cache, writeback_calls, writeback_median
except ModuleNotFoundError:
    from utils import flush_l2_cache, writeback_calls, writeback_median

# Qwen3.5 GDN layers: 16 k-heads, head dims 128, and the v-head counts of the
# TP1 models (32 and 48) and of a kv_ratio-8 layer (128).
NUM_K_HEADS = 16
HEAD_DIM = 128
NUM_V_HEADS = (32, 48, 128)
LENGTHS = (
    (512,), (2048,), (8192,),
    (512,) * 4, (2048,) * 4,
    (128,) * 16, (512,) * 16,
    (256,) * 32,
)
ARMS = ("two_ops", "separate_kernel", "chunk_kernels", "chunk_kernels_fp32_v")


def make_inputs(lengths, nk, nv, dk, dv, width):
    dev = "xpu"
    total = sum(lengths)
    dim = 2 * nk * dk + nv * dv
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device=dev) * 0.3
    mixed_ba = torch.randn(total, 2 * nv, dtype=torch.bfloat16, device=dev)
    qsl = torch.tensor(starts, dtype=torch.int32, device=dev)
    return {
        "x": torch.randn(total, dim, dtype=torch.bfloat16, device=dev).transpose(0, 1),
        "weight": weight,
        "weight_tap_major": prepack_causal_conv1d_weight(weight),
        "bias": torch.randn(dim, dtype=torch.bfloat16, device=dev) * 0.1,
        "conv_states": torch.randn(
            len(lengths), width - 1, dim, dtype=torch.bfloat16, device=dev
        ).transpose(1, 2),
        "query_start_loc": qsl,
        "query_start_loc_cpu": qsl.cpu(),
        "mixed_ba": mixed_ba,
        # The two-op path takes the gates token-major, split outside the region.
        "b": mixed_ba[:, :nv].float().contiguous(),
        "a": mixed_ba[:, nv:].float().contiguous() * 0.1,
        "A_log": torch.randn(nv, device=dev) * 0.2 - 1.5,
        "dt_bias": torch.randn(nv, device=dev) * 0.2,
        "initial_state": torch.randn(len(lengths), nv, dv, dk, device=dev) * 0.1,
        "has_initial_state": torch.ones(len(lengths), dtype=torch.bool, device=dev),
        "cu_seqlens": qsl.long(),
    }


def make_call(arm, p, nk, nv, dk, dv):
    if arm == "two_ops":
        def call():
            q, k, v = causal_conv1d_fn(
                p["x"], p["weight"], p["bias"], "silu", p["conv_states"], None,
                p["has_initial_state"], p["query_start_loc"], apply_qkv_split=True,
                num_q_heads=nk, num_k_heads=nk, num_v_heads=nv,
                head_q_dim=dk, head_k_dim=dk, head_v_dim=dv,
                query_start_loc_cpu=p["query_start_loc_cpu"],
                weight_tap_major=p["weight_tap_major"],
            )
            chunk_gated_delta_rule(
                q, k, v, g=p["a"], beta=p["b"], initial_state=p["initial_state"],
                output_final_state=True, cu_seqlens=p["cu_seqlens"],
                use_qk_l2norm_in_kernel=True, use_fused_gdn_gating=True,
                A_log=p["A_log"], dt_bias=p["dt_bias"],
                cu_seqlens_cpu=p["query_start_loc_cpu"],
            )
        return call
    placement = "separate_kernel" if arm == "separate_kernel" else "chunk_kernels"
    round_v = arm != "chunk_kernels_fp32_v"

    def call():
        chunk_gated_delta_rule_with_conv(
            p["x"], p["weight"], p["mixed_ba"], p["A_log"], p["dt_bias"],
            p["conv_states"], p["query_start_loc"], nk, nv, dk, dv, bias=p["bias"],
            has_initial_state=p["has_initial_state"], initial_state=p["initial_state"],
            conv_placement=placement, round_v=round_v,
            query_start_loc_cpu=p["query_start_loc_cpu"],
            weight_tap_major=p["weight_tap_major"],
        )
    return call


def conv_placement_of(call):
    """Where ``call`` ran the conv, from the kernel names one profiled run
    launches: launch 2 names the in-kernel v conv as a template argument. A
    separate conv followed by the single launch or the recurrent kernel
    instead of the chunk kernels is reported as "separate_kernel+single" or
    "separate_kernel+recurrent"."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        call()
        torch.xpu.synchronize()
    names = {e.name for e in prof.events()}

    def ran(*kernels):
        return any(k in n for n in names for k in kernels)

    if ran("detail::ConvVSource<"):
        return "chunk_kernels"
    if ran("SingleLaunchConvPrefillKernel"):
        return "single_launch_conv"
    if not ran(
        "ChunkConvQKVTiledKernel", "CausalConv1dFwdKernel", "CausalConv1dFwdSingleToken"
    ):
        return "unknown"
    if ran("SingleLaunchPrefillKernel"):
        return "separate_kernel+single"
    if ran(
        "RecurrentGdnKernel", "RecurrentGdnMtpChunkKernel", "MtpRowMajorKernel"
    ):
        return "separate_kernel+recurrent"
    return "separate_kernel"


def measure(calls, args):
    """Median E2E, host-issue and write-back microseconds per arm, the arms
    interleaved (write-back None unless --l2-flush clean)."""
    warmup, iters, l2_flush_mode = args.warmup, args.iters, args.l2_flush
    for call in calls.values():
        for _ in range(warmup):
            call()
    torch.xpu.synchronize()
    e2e = {arm: [] for arm in calls}
    host = {arm: [] for arm in calls}
    for _ in range(iters):
        for arm, call in calls.items():
            flush_l2_cache(l2_flush_mode)
            torch.xpu.synchronize()
            t0 = time.perf_counter_ns()
            call()
            t1 = time.perf_counter_ns()
            torch.xpu.synchronize()
            t2 = time.perf_counter_ns()
            e2e[arm].append((t2 - t0) / 1e3)
            host[arm].append((t1 - t0) / 1e3)
    writeback = {arm: writeback_calls(call, args, iters=iters) for arm, call in calls.items()}
    return ({arm: statistics.median(v) for arm, v in e2e.items()},
            {arm: statistics.median(v) for arm, v in host.items()},
            {arm: writeback_median(v) for arm, v in writeback.items()})


def parse_lengths(text):
    return tuple(int(n) for n in text.split(","))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--num-v-heads", type=int, action="append",
                    help="v-head count; repeatable (default: 32, 48, 128)")
    ap.add_argument("--lengths", type=parse_lengths, action="append",
                    help="comma-separated sequence lengths of one batch; repeatable")
    ap.add_argument("--conv-width", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument(
        "--l2-flush",
        choices=("dirty", "clean"),
        default="dirty",
        help="cold-L2 sweep before each call: dirty (store) or clean (load)"
    )
    ap.add_argument("--csv", type=Path, help="write the rows here too")
    args = ap.parse_args()

    nk, dk, dv = NUM_K_HEADS, HEAD_DIM, HEAD_DIM
    rows = []
    for nv in args.num_v_heads or NUM_V_HEADS:
        for lengths in args.lengths or LENGTHS:
            torch.manual_seed(0)
            p = make_inputs(lengths, nk, nv, dk, dv, args.conv_width)
            calls = {arm: make_call(arm, p, nk, nv, dk, dv) for arm in ARMS}
            placement = conv_placement_of(calls["chunk_kernels"])
            e2e, host, writeback = measure(calls, args)
            row = {"num_v_heads": nv, "batch": len(lengths), "lengths": "x".join(
                       str(n) for n in sorted(set(lengths))), "tokens": sum(lengths),
                   "placement": placement, "l2_flush": args.l2_flush}
            for arm in ARMS:
                row[f"{arm}_e2e_us"] = round(e2e[arm], 2)
                row[f"{arm}_host_us"] = round(host[arm], 2)
                wb = writeback[arm]
                row[f"{arm}_writeback_us"] = None if wb is None else round(wb, 2)
            for arm in ARMS[1:]:
                row[f"{arm}_speedup"] = round(e2e["two_ops"] / e2e[arm], 4)
            row["fp32_v_vs_bf16_v"] = round(
                e2e["chunk_kernels"] / e2e["chunk_kernels_fp32_v"], 4)
            rows.append(row)
            print(", ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            del p, calls

    if args.csv and rows:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
