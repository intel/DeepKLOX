# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark fused ``kda_prefill_with_conv`` against conv1d + ``kda_prefill``.

Both paths take inputs shaped like vLLM's call (qkv and bf16 beta as
strided slices of one projection, cached v conv weight) and write into a
preallocated ``out``:

- base:  ``causal_conv1d_varlen`` on the strided q/k/v slices, then
         ``kda_prefill`` (FlashKDA backend selected by --base-backend).
- fused: ``kda_prefill_with_conv`` (q/k conv fused into FlashKDA K1).

Timers: ``kernel`` is the mean per-call device busy time, the summed
duration of the call's kernels from ``torch.profiler`` (host gaps between
them excluded); ``wall`` is the median per-call event time
(``bench_gpu_time`` in ``benchmarks/utils.py``). Both run each call with a
cold L2. Prefills too short to fuse run the same unfused conv +
``kda_prefill`` inside the fused op as the base does.
Outputs and states are first checked bit-exact against the conv followed
by ``kda_prefill`` with the FlashKDA backend, whatever --base-backend is; a
mismatch makes the run exit non-zero.

Example:
    python benchmarks/benchmark_kda_prefill_with_conv.py --heads 32
    python benchmarks/benchmark_kda_prefill_with_conv.py --cases 1x128,4x1024
"""

import argparse
import os
import statistics

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

import deepklox as dk
from deepklox import kda_prefill
from deepklox.causal_conv1d_interface import causal_conv1d_varlen

try:
    from benchmarks.utils import bench_gpu_time, flush_l2_cache
except ImportError:
    from utils import bench_gpu_time, flush_l2_cache

D, W = 128, 4
DEFAULT_CASES = ("1x128,1x512,1x2048,1x8192,4x1024,16x512,32x256,8x4096")


def _kernels(fn, calls: int, flush: bool = False):
    with profile(activities=[ProfilerActivity.CPU,
                             ProfilerActivity.XPU]) as prof:
        for _ in range(calls):
            if flush:
                flush_l2_cache()
            fn()
        torch.xpu.synchronize()
    return [e for e in prof.events() if e.device_type != DeviceType.CPU]


def device_busy_us(fn, warmup: int, iters: int) -> float:
    """Mean per-call summed kernel duration (us), each call after an L2
    sweep; the sweep's own kernels are left out."""
    for _ in range(warmup):
        flush_l2_cache()
        fn()
    sweep = {e.name for e in _kernels(lambda: None, 2, flush=True)}
    if sweep & {e.name for e in _kernels(fn, 1)}:
        raise RuntimeError("the call launches the L2 sweep kernel")
    return sum(e.time_range.end - e.time_range.start
               for e in _kernels(fn, iters, flush=True)
               if e.name not in sweep) / iters


def make_case(B: int, T: int, H: int, beta_dtype: torch.dtype):
    """Inputs shaped like vLLM's call: qkv and (bf16) beta are strided
    slices of one wider projection, g comes from its own (contiguous) gate
    projection, and the v conv weight is cached."""
    dev, hd, N = "xpu", H * D, B * T
    cu = torch.arange(0, N + 1, T, device=dev, dtype=torch.int32)
    ws = [torch.randn(hd, W, device=dev, dtype=torch.bfloat16) * 0.3
          for _ in range(3)]
    width = 3 * hd + H
    proj = torch.randn(N, (width + 7) // 8 * 8, device=dev,
                       dtype=torch.bfloat16)
    if beta_dtype == torch.bfloat16:
        beta = proj[:, 3 * hd:3 * hd + H]
    else:
        beta = torch.randn(N, H, device=dev, dtype=beta_dtype)
    wt = dk.causal_conv1d_prepare_weight(ws)
    return dict(
        N=N, H=H, hd=hd, cu=cu,
        qkv=proj[:, :3 * hd],
        wt=wt,
        v_wt=wt[:, 2 * hd:3 * hd].contiguous(),
        conv=torch.randn(B, W - 1, 3 * hd, device=dev, dtype=torch.bfloat16),
        hi=torch.ones(B, device=dev, dtype=torch.bool),
        idx=torch.arange(B, device=dev, dtype=torch.int32),
        g=torch.randn(N, H, D, device=dev, dtype=torch.bfloat16),
        beta=beta,
        A=torch.randn(H, device=dev),
        dt=torch.randn(H, D, device=dev),
        S=torch.randn(B, H, D, D, device=dev) * 0.1,
        out=torch.empty(N, H, D, device=dev, dtype=torch.bfloat16),
    )


def run_base(c, conv, S):
    N, H, hd = c["N"], c["H"], c["hd"]
    xs = [c["qkv"][:, i * hd:(i + 1) * hd] for i in range(3)]
    q, k, v = causal_conv1d_varlen(
        xs, c["wt"], c["cu"], conv_states=conv, cache_indices=c["idx"],
        has_initial_state=c["hi"], activation="silu")
    # The unfused kda_prefill needs a contiguous beta (a copy for bf16).
    kda_prefill(q.view(N, H, D), k.view(N, H, D), v.view(N, H, D), c["g"],
                c["beta"].contiguous(), c["cu"], c["A"], c["dt"], lower_bound=-5.0,
                initial_state=S, state_indices=c["idx"], out=c["out"])
    return c["out"]


def run_fused(c, conv, S):
    return dk.kda_prefill_with_conv(
        c["qkv"], c["g"], c["beta"], c["cu"], c["A"], c["dt"], c["wt"], conv,
        c["hi"], S, c["idx"], lower_bound=-5.0,
        v_conv_weight_tap_major=c["v_wt"], out=c["out"])


def check(c):
    # The fused op runs FlashKDA; only the separate conv + FlashKDA
    # kda_prefill is a bit-exact reference, whichever base backend is timed.
    os.environ["DEEPKLOX_KDA_PREFILL_BACKEND"] = "flashkda"
    conv_b, S_b = c["conv"].clone(), c["S"].clone()
    o_b = run_base(c, conv_b, S_b).clone()
    conv_f, S_f = c["conv"].clone(), c["S"].clone()
    o_f = run_fused(c, conv_f, S_f)
    exact = (torch.equal(o_b, o_f) and torch.equal(S_b, S_f)
             and torch.equal(conv_b, conv_f))
    return exact, (o_b.float() - o_f.float()).abs().max().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", default=DEFAULT_CASES,
                    help="comma-separated BxT (batch x tokens per sequence)")
    ap.add_argument("--heads", type=int, nargs="+", default=[32])
    ap.add_argument("--beta-dtype", choices=("float32", "bfloat16"),
                    default="bfloat16",
                    help="bfloat16 (vLLM) slices beta from the projection")
    ap.add_argument("--base-backend", default="flashkda",
                    choices=("default", "flashkda", "flashkda_fused",
                             "flashkda_decomp"),
                    help="DEEPKLOX_KDA_PREFILL_BACKEND for kda_prefill")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    beta_dtype = getattr(torch, args.beta_dtype)
    saved = os.environ.get("DEEPKLOX_KDA_PREFILL_BACKEND")
    mismatches = []

    print(f"base backend: {args.base_backend}, beta: {args.beta_dtype}, "
          f"iters: {args.iters}")
    print("| B | T | H | exact | base kernel (us) | "
          "fused kernel (us) | kernel speedup | base wall (us) | "
          "fused wall (us) | wall speedup |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    try:
        for H in args.heads:
            for case in args.cases.split(","):
                B, T = (int(x) for x in case.split("x"))
                c = make_case(B, T, H, beta_dtype)
                exact, err = check(c)
                # State tensors are updated in place every call; timing
                # only, so reuse one copy per path.
                conv, S = c["conv"].clone(), c["S"].clone()
                res = {}
                for name, fn, backend in (
                        ("base", run_base, args.base_backend),
                        ("fused", run_fused, "flashkda")):
                    os.environ["DEEPKLOX_KDA_PREFILL_BACKEND"] = backend
                    run = lambda fn=fn: fn(c, conv, S)  # noqa: E731
                    kw = {"dry_run_iters": args.warmup,
                          "repeat_iters": args.iters}
                    kernel = device_busy_us(run, args.warmup, args.iters)
                    wall = bench_gpu_time(run, **kw)
                    res[name] = (kernel, 1e3 * statistics.median(wall))
                (bk, bw), (fk, fw) = res["base"], res["fused"]
                ok = "yes" if exact else f"no ({err:.2e})"
                if not exact:
                    mismatches.append(f"B={B} T={T} H={H}")
                print(f"| {B} | {T} | {H} | {ok} | {bk:.1f} | {fk:.1f} | "
                      f"{bk / fk:.3f}x | {bw:.1f} | {fw:.1f} | "
                      f"{bw / fw:.3f}x |", flush=True)
    finally:
        if saved is None:
            os.environ.pop("DEEPKLOX_KDA_PREFILL_BACKEND", None)
        else:
            os.environ["DEEPKLOX_KDA_PREFILL_BACKEND"] = saved
    if mismatches:
        raise SystemExit("fused result is not bit-exact for: " +
                         ", ".join(mismatches))


if __name__ == "__main__":
    main()
