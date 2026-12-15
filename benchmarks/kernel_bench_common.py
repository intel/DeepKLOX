# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared case runner of the single-op benchmarks (norm, activation, kpool,
moe aux, megamoe, mha decode).

A case is a name plus a ``build()`` returning ``(fn, check, io_bytes)``. ``fn``
is the timed call on pre-built inputs. ``check`` (or None) runs the op once on
its own copy of the inputs and asserts against the torch reference, so in-place
ops do not disturb the timed buffers. Timing is ``benchmarks.utils.bench_gpu_time``
with ``--timer profiler`` by default: the device-side span of the kernels of each
call, after a cold-L2 sweep (``--l2-flush``), ``--warmup`` untimed calls first,
median / p20 / p80 of ``--iters`` calls. Rules: ``docs/benchmarking.md``.
"""

import os
from dataclasses import dataclass
from typing import Callable

# Silence libkineto INFO spam; must be set before importing torch.
os.environ.setdefault("KINETO_LOG_LEVEL", "6")

import torch

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        quantiles
    )
except ModuleNotFoundError:
    from regression import reporter
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        quantiles
    )


@dataclass
class Case:
    name: str  # stable and unique within the entry
    build: Callable  # () -> (fn, check | None, io_bytes)
    needs_xe3p: bool = False
    unsupported: tuple = ()  # extra error texts that mean "cannot run this shape"


def add_args(parser, warmup=10, iters=30):
    add_bench_args(parser, warmup=warmup, iters=iters)
    parser.set_defaults(timer="profiler")
    parser.add_argument("--no-check", action="store_true", help="skip the reference check")
    parser.add_argument("--device", default="xpu")


def need(module, *names):
    """NotImplementedError (-> UNSUPPORTED) if the build lacks an op."""
    missing = [n for n in names if not hasattr(module, n)]
    if missing:
        raise NotImplementedError(f"{missing} not in this build (kernel group disabled)")


def int_list(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def is_xe3p():
    from deepklox import _C

    return bool(_C.is_xe3p(torch.xpu.current_device()))


def _classify(exc, case):
    """Status for an exception the kernel interface raises on purpose, else None."""
    msg = str(exc)
    if (isinstance(exc, NotImplementedError)
            or (isinstance(exc, AttributeError) and "_C" in msg)
            or "was not built" in msg
            or any(m in msg.lower() for m in case.unsupported)):
        return "UNSUPPORTED"
    return reporter.status_for(exc)


def _time(fn, args):
    # fn closes over its tensors, so select the device for the sweep and estimate
    with torch.xpu.device(args.device):
        times_ms = bench_gpu_time(fn, **bench_kwargs(args))
    return tuple(ms * 1e3 for ms in quantiles(times_ms))


def run_case(case, args):
    row = dict(case=case.name, status="OK", med=None, p20=None, p80=None, bw=None, note="")
    try:
        if case.needs_xe3p and not is_xe3p():
            row.update(status="UNSUPPORTED", note="needs Xe3P")
            return row
        fn, check, nbytes = case.build()
        fn()
        torch.xpu.synchronize()
        if check is not None and not args.no_check:
            try:
                check()
            except AssertionError as exc:
                row.update(status="CHECK_FAIL", note=str(exc).strip().splitlines()[0][:160])
        row["med"], row["p20"], row["p80"] = _time(fn, args)
        if nbytes:
            row["bw"] = nbytes / row["med"] / 1e3  # B/us -> GB/s
    except Exception as exc:  # noqa: BLE001 - only declared failures are swallowed
        status = _classify(exc, case)
        if status is None:
            raise
        row.update(status=status, note=str(exc).strip().splitlines()[0][:160])
        torch.xpu.empty_cache()
    return row


def report(row):
    reporter.record(row["case"], row["med"], metric="device", status=row["status"],
                    p20_us=row["p20"], p80_us=row["p80"], bw_gbs=row["bw"],
                    note=row["note"] or None)
    if row["med"] is None:
        body = f"{row['status']}: {row['note']}"
    else:
        bw = f"{row['bw']:8.1f}" if row["bw"] else "       -"
        body = (f"{row['med']:10.2f} us  (p20 {row['p20']:.2f}, p80 {row['p80']:.2f})  "
                f"{bw} GB/s  {row['status']}")
        if row["note"]:
            body += f"  {row['note']}"
    print(f"{row['case']:<64} {body}", flush=True)


def run_all(cases, args):
    if not torch.xpu.is_available():
        raise SystemExit("an XPU device is required")
    print(bench_mode_line(args), flush=True)
    counts = {}
    for case in cases:
        row = run_case(case, args)
        report(row)
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


def dequant_check(q, scale, ref_smoothed, ref_scale, what):
    """Per-token scale and dequantized values against the fp32 reference.

    One quantization step is the expected difference: INT8 has a uniform
    absolute step, FP8 E4M3 a relative one of 2**-4 down to its subnormals.
    """
    torch.testing.assert_close(scale.flatten(), ref_scale, rtol=2e-2, atol=1e-6,
                               msg=lambda m: f"{what} scale: {m}")
    dq = q.float() * scale.flatten()[:, None]
    top = float(scale.max())
    if q.dtype == torch.int8:
        rtol, atol = 0.0, top * 0.6
    else:
        rtol, atol = 2.0 ** -4, top * 2.0 ** -10
    # The reference norm rounds to bf16 first; allow a few percent of the row max.
    atol += float(ref_smoothed.abs().max()) * 2e-2
    torch.testing.assert_close(dq, ref_smoothed, rtol=rtol, atol=atol,
                               msg=lambda m: f"{what} values: {m}")


def cosine_check(actual, expected, what, threshold=0.99):
    """Per-row cosine similarity of [rows, ...] tensors, both-zero rows = 1."""
    a = actual.reshape(actual.shape[0], -1)
    e = expected.reshape(expected.shape[0], -1)
    assert a.shape == e.shape, f"{what}: shape {tuple(a.shape)} != {tuple(e.shape)}"
    worst = 1.0
    for i in range(0, a.shape[0], 512):
        x, y = a[i:i + 512].float(), e[i:i + 512].float()
        assert torch.isfinite(x).all().item(), f"{what}: non-finite output"
        # Rescale by the row max before the norms so squares cannot overflow.
        x = x / x.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        y = y / y.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        nx, ny = x.norm(dim=-1), y.norm(dim=-1)
        cos = (x * y).sum(-1) / (nx * ny).clamp_min(1e-30)
        cos = torch.where((nx == 0) & (ny == 0), torch.ones_like(cos), cos)
        worst = min(worst, float(cos.min()))
    assert worst > threshold, f"{what}: min cosine {worst:.5f} <= {threshold}"
