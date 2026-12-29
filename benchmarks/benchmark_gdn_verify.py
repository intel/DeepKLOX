# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark gated_delta_rule_verify against gated_delta_rule_mtp on XPU.

The mtp and verify arms run one speculative-decode verify step with the same
result: every accepted prefix of the step can be resumed from. The decode arm
(gated_delta_rule_decode, one token of each sequence) is the plain T=1 step for
reference; it is timed only, once per (V, B) in the case of the first
``--widths`` entry, and not part of the check (its rows have width 1).

  arm     call
  mtp     gated_delta_rule_mtp: reads the sequence's state and writes a
          checkpoint after every token (``ssm_state_indices [B, width]``).
  decode  gated_delta_rule_decode: advances each sequence by one token.
  verify  gated_delta_rule_verify: replays ``width - 1`` entries of the
          previous step's log (every draft accepted, the most log reading it
          does), writes the state after token 0 and logs tokens 1 onward.

Shapes: B sequences x width tokens, H q/k heads, HV v heads, K = 128 and
V in {64, 128, 256}; bfloat16 activations, float32 or bfloat16 state
(--state-dtype), q/k L2 norm in the kernel, raw a/b with A_log = dt_bias = 0
(gate_inputs of benchmark_op_gdn.py, a scaled by 0.1 as in its MTP case).

Timing, as in the other GDN benchmarks: ``benchmarks.utils.bench_gpu_time``
(``--timer profiler`` by default: the device span of the call's kernels),
``--iters`` calls per arm and pass after ``--warmup`` untimed ones (0: about
25 ms), each after the ``--l2-flush`` cold-L2 sweep (docs/benchmarking.md):
dirty (default, a store; L2 full of dirty lines) or clean (a load). With clean,
writeback_us is the write-back of what the call left dirty in L2, which the
kernels after it pay in a model (``benchmarks.utils.writeback_calls``: the
median over untimed calls after the timed ones; empty, "-" in the tables, with
dirty). Rows compare with ``benchmark_op_gdn.py`` rows of the same shape and
cache step.

The two sweeps bracket the cache state of a real decode step, where the
preceding kernels leave part of L2 dirty. MTP writes a state checkpoint per
token and verify writes the state once, so the ratio can move with the sweep.

``--passes`` repeats the sweep. Each case times its arms back to back; odd
passes reverse both the arm order and the case order, so clock drift and other
work on the device reach the arms alike. A row has the median and p20/p80 over
every timed call of every pass, and the lowest and highest per-pass median
(pass_lo / pass_hi).

Correctness, before a case is timed (unless ``--no-check``): from one state, a
verify step with nothing to replay against MTP, then a second step that replays
all ``width - 1`` entries against MTP resumed from its last checkpoint. Outputs
and the committed state must be finite and agree with MTP within ``--tol``
(err_ratio, RMS of the difference over RMS of MTP's). The check compares one
sequence at a time, so its temporaries are a few copies of one sequence's state.

Usage:
  python benchmarks/benchmark_gdn_verify.py
  python benchmarks/benchmark_gdn_verify.py --V 128 --widths 4 --batch-sizes 20
  python benchmarks/benchmark_gdn_verify.py --passes 3 --csv gdn_verify_xpu.csv
  python benchmarks/benchmark_gdn_verify.py --l2-flush clean
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from functools import partial
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.gdn_bench_common import verify_slots
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        l2_state,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
except ModuleNotFoundError:
    from gdn_bench_common import verify_slots
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        l2_state,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
from deepklox.gdn_interface import (
    gated_delta_rule_decode,
    gated_delta_rule_mtp,
    gated_delta_rule_verify,
)

K = 128
QUANTILES = [0.5, 0.2, 0.8]
ARMS = ("mtp", "verify", "decode")
CSV_FIELDS = [
    "timer",
    "l2_flush",
    "H",
    "HV",
    "K",
    "V",
    "width",
    "batch_size",
    "arm",
    "check",
    "median_us",
    "p20_us",
    "p80_us",
    "writeback_us",
    "pass_lo_us",
    "pass_hi_us",
    "calls",
]


def _int_list(s):
    return [int(x) for x in s.split(",") if x]


def err_ratio(ref, out):
    ref, out = ref.float(), out.float()
    return (
        (ref - out).pow(2).mean().sqrt() / (ref.pow(2).mean().sqrt() + 1e-12)
    ).item()


class Case:
    """Inputs, pools and the two bound calls of one (V, width, B) case."""

    def __init__(self, args, V, width, B):
        dev, H, HV = args.device, args.H, args.HV
        self.V, self.width, self.B = V, width, B
        torch.manual_seed(1)
        bf = torch.bfloat16
        self.q = torch.randn(B, width, H, K, dtype=bf, device=dev)
        self.k = torch.randn(B, width, H, K, dtype=bf, device=dev)
        self.v = torch.randn(B, width, HV, V, dtype=bf, device=dev)
        self.a = (torch.randn(B, width, HV, device=dev) * 0.1).to(bf)
        self.b = torch.rand(B, width, HV, device=dev).to(bf)
        self.A_log = torch.zeros(HV, device=dev)
        self.dt_bias = torch.zeros(HV, device=dev)
        sdt = torch.bfloat16 if args.state_dtype == "bf16" else torch.float32
        h0 = (torch.randn(B, HV, V, K, device=dev) * 0.01).to(sdt)
        i32 = partial(torch.arange, dtype=torch.int32, device=dev)
        # MTP: per sequence a read slot and `width` checkpoint slots.
        stride = width + 1
        self.mtp_pool = torch.empty(B * stride, HV, V, K, dtype=sdt, device=dev)
        self.read = i32(B) * stride
        self.ckpt = (self.read[:, None] + 1 + i32(width)).contiguous()
        self.mtp_pool[self.read.long()] = h0
        self.mtp_out = torch.empty_like(self.v)
        # Verify: one state per sequence and width - 1 log entries.
        self.ver_pool = h0
        self.slots, self.log, self.log_slots, self.replay = verify_slots(
            B, width, HV, V, dev
        )
        self.ver_out = torch.empty_like(self.v)
        gates = dict(A_log=self.A_log, a=self.a, dt_bias=self.dt_bias, b=self.b)
        # decode: one token of the sequence (T=1), state updated in place.
        self.dec_out = torch.empty(B, 1, HV, V, dtype=bf, device=dev)
        self.dec_state = h0.clone()
        self.calls = {
            "decode": partial(
                gated_delta_rule_decode,
                self.q[:, :1].contiguous(),
                self.k[:, :1].contiguous(),
                self.v[:, :1].contiguous(),
                self.dec_state,
                self.A_log,
                self.a[:, :1].contiguous(),
                self.dt_bias,
                self.b[:, :1].contiguous(),
                output=self.dec_out,
                use_qk_l2norm=True,
            ),
            "mtp": partial(
                gated_delta_rule_mtp,
                self.q,
                self.k,
                self.v,
                initial_state=self.mtp_pool,
                initial_state_indices=self.read,
                output=self.mtp_out,
                ssm_state_indices=self.ckpt,
                disable_state_update=True,
                use_qk_l2norm=True,
                **gates,
            ),
            "verify": partial(
                gated_delta_rule_verify,
                self.q,
                self.k,
                self.v,
                state=self.ver_pool,
                state_slots=self.slots,
                output=self.ver_out,
                verify_state=self.log,
                log_slots=self.log_slots,
                num_replay=self.replay,
                use_qk_l2norm=True,
                **gates,
            ),
        }

    def steady(self):
        """One verify call with nothing to replay fills the log; every later call
        replays the whole previous step."""
        if self.replay is not None:
            self.replay.zero_()
            self.calls["verify"]()
            self.replay.fill_(self.width - 1)

    def check(self):
        """Two steps of each arm from one state; the worst err_ratio of verify
        against MTP (inf if verify is not finite)."""
        worst = 0.0
        for step in range(2):
            if step == 1:
                # Every draft accepted: verify replays all width - 1 entries, MTP
                # resumes from the state after the last token.
                if self.replay is not None:
                    self.replay.fill_(self.width - 1)
                self.mtp_pool[self.read.long()] = self.mtp_pool[self.ckpt[:, -1].long()]
            self.calls["mtp"]()
            self.calls["verify"]()
            torch.xpu.synchronize()
            committed = self.ckpt[:, 0].tolist()
            for s in range(self.B):
                pairs = (
                    (self.mtp_out[s], self.ver_out[s]),
                    (self.mtp_pool[committed[s]], self.ver_pool[s]),
                )
                for ref, got in pairs:
                    err = err_ratio(ref, got)
                    if math.isnan(err) or not torch.isfinite(got).all():
                        err = float("inf")
                    worst = max(worst, err)
        return worst


def quantiles(xs):
    q = torch.quantile(
        torch.tensor(xs, dtype=torch.float64),
        torch.tensor(QUANTILES, dtype=torch.float64),
    )
    return q.tolist()


def time_calls(args, fn):
    """Per-call times (us) of one arm in one pass, each after the ``--l2-flush``
    sweep, and the write-back (us) of untimed calls after them ([] unless clean)."""
    # fn closes over its tensors, so select the device for the sweep and estimate
    with torch.xpu.device(args.device):
        times_ms = bench_gpu_time(fn, **bench_kwargs(args))
    times_us = [t * 1e3 for t in times_ms]
    return times_us, writeback_calls(fn, args, args.device, args.iters)


def run_pass(args, key, results, pass_index):
    V, width, B = key
    case = Case(args, V, width, B)
    rec = results.setdefault(key, {"check": "-", "err": None, "arms": {}})
    if args.check and rec["check"] == "-":
        rec["err"] = case.check()
        rec["check"] = "PASS" if rec["err"] <= args.tol else "FAIL"
    case.steady()
    # Decode does not depend on width: time it in the first width's case only.
    arms = ARMS if width == args.widths[0] else ("mtp", "verify")
    for name in arms if pass_index % 2 == 0 else arms[::-1]:
        times_us, writeback_us = time_calls(args, case.calls[name])
        arm = rec["arms"].setdefault(
            name, {"times": [], "writeback": [], "pass_medians": []}
        )
        arm["times"].extend(times_us)
        arm["writeback"].extend(writeback_us)
        arm["pass_medians"].append(statistics.median(times_us))
    del case


def summarize(args, results):
    rows = []
    for (V, width, B), rec in sorted(results.items()):
        for name, arm in rec["arms"].items():
            med, p20, p80 = quantiles(arm["times"])
            decode = name == "decode"
            rows.append(
                dict(
                    timer=args.timer,
                    l2_flush=l2_state(args),
                    H=args.H,
                    HV=args.HV,
                    K=K,
                    V=V,
                    width=1 if decode else width,
                    batch_size=B,
                    arm=name,
                    check="-" if decode else rec["check"],
                    median_us=med,
                    p20_us=p20,
                    p80_us=p80,
                    writeback_us=writeback_median(arm["writeback"]),
                    pass_lo_us=min(arm["pass_medians"]),
                    pass_hi_us=max(arm["pass_medians"]),
                    calls=len(arm["times"]),
                )
            )
    return rows


def print_tables(args, rows):
    by = {(r["V"], r["width"], r["batch_size"], r["arm"]): r for r in rows}
    Vs = sorted({r["V"] for r in rows})
    widths = sorted({r["width"] for r in rows if r["arm"] != "decode"})
    Bs = sorted({r["batch_size"] for r in rows})
    for V in Vs:
        print(
            f"\n## {args.timer} us ({l2_state(args)}), median, mtp -> verify (speedup), "
            f"H{args.H} HV{args.HV} K{K} V{V}\n"
        )
        print("| width | " + " | ".join(f"B={B}" for B in Bs) + " |")
        print("|---:|" + "---:|" * len(Bs))
        for w in widths:
            cells = []
            for B in Bs:
                m, v = by.get((V, w, B, "mtp")), by.get((V, w, B, "verify"))
                if m is None or v is None:
                    cells.append("-")
                    continue
                mm, vm = m["median_us"], v["median_us"]
                cells.append(f"{mm:.1f} -> {vm:.1f} ({mm / vm:.2f}x)")
            print(f"| {w} | " + " | ".join(cells) + " |")
        cells = [by.get((V, 1, B, "decode")) for B in Bs]
        cells = [f"{d['median_us']:.1f}" if d else "-" for d in cells]
        print("| decode | " + " | ".join(cells) + " |")
    print("\n## every row: median [p20-p80] (pass_lo-pass_hi) us, write-back us\n")
    print(f"| V | width | B | check | arm | {args.timer} | write-back us | calls |")
    print("|---:|---:|---:|---|---|---|---:|---:|")
    for r in rows:
        print(
            f"| {r['V']} | {r['width']} | {r['batch_size']} | {r['check']} | {r['arm']} "
            f"| {r['median_us']:.1f} [{r['p20_us']:.1f}-{r['p80_us']:.1f}] "
            f"({r['pass_lo_us']:.1f}-{r['pass_hi_us']:.1f}) "
            f"| {writeback_cell(r['writeback_us'], '.1f')} | {r['calls']} |"
        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--device", default="xpu")
    p.add_argument("--H", type=int, default=8, help="q/k heads")
    p.add_argument("--HV", type=int, default=24, help="v heads")
    p.add_argument(
        "--V", type=_int_list, default=[64, 128, 256], help="head_v_dim list"
    )
    p.add_argument(
        "--widths",
        type=_int_list,
        default=list(range(1, 9)),
        help="tokens per sequence (1 committed + width - 1 drafts)",
    )
    p.add_argument("--batch-sizes", type=_int_list, default=[1, 4, 8, 16, 20])
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--state-dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--no-check", dest="check", action="store_false")
    p.add_argument(
        "--tol", type=float, default=5e-3, help="err_ratio bound of the check"
    )
    p.add_argument("--csv", default=None, help="write one row per case and arm")
    add_bench_args(p, warmup=0, iters=20)
    p.set_defaults(timer="profiler")
    args = p.parse_args()
    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")
    print(bench_mode_line(args))

    keys = [(V, w, B) for V in args.V for w in args.widths for B in args.batch_sizes]
    results = {}
    for n in range(args.passes):
        for key in keys if n % 2 == 0 else keys[::-1]:
            run_pass(args, key, results, n)
    rows = summarize(args, results)
    print_tables(args, rows)
    if args.check and results:
        worst = max(results.items(), key=lambda kv: kv[1]["err"])
        print(
            f"\ncheck: worst err_ratio {worst[1]['err']:.3e} at (V, width, B) {worst[0]}"
        )
    failed = [k for k, rec in results.items() if rec["check"] == "FAIL"]
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    if failed:
        raise SystemExit(f"{len(failed)} case(s) failed the check")


if __name__ == "__main__":
    main()
