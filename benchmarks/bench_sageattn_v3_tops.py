#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""DeepKloX sageattn_v3 (pure-MXFP4) peak benchmark runner (CRI / XE3P).

Measures the pure-MXFP4 forward pass at the reference peak config
(B1/H40/S76800/D128, E2M1 QK + E2M1 PV, 512-GRF, 256-row tiles) with two
numbers:

  * end-to-end: the public ``sageattn_v3`` call (device quantization of
    Q/K/V and FMHA/output finalization) -- recorded, not gated;
  * FMHA-only: the sum of the pure FMHA kernel's device time over three
    profiled calls (torch.profiler, kernels matching PureXeFMHAFwdKernel /
    TqkXeFMHAFwdKernel / sage_v3_online_p) -- which excludes quantization by
    default. Compare builds that move work between the FMHA and the
    quantizer kernels by the end-to-end number or by FMHA + quantization.

FMHA-only gates use the default or per-shape thresholds below and can be
overridden with --gate-tops. Profiling runs the public API, including
quantization before attention.

Always run on a FREE device with:
    ZE_FLAT_DEVICE_HIERARCHY=FLAT
    ONEAPI_DEVICE_SELECTOR=level_zero:gpu
    ZE_AFFINITY_MASK=<index>
(a contended device skews DeepKloX low).

Usage (from the repo root, against the in-place build):
    python benchmarks/bench_sageattn_v3_tops.py \
        --heads 40 --seq-length 76800 --tensor-layout nhd
    python benchmarks/bench_sageattn_v3_tops.py \
        --heads 40 --seq-length 75600 --kv-seq-length 9450 --tensor-layout nhd
"""

import argparse
import os

import torch

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time, bench_kwargs, supported_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time, bench_kwargs, supported_kwargs
from deepklox import sageattn_v3
from deepklox.sageattn_interface import _HAS_V3_PURE, _is_cri


# Default FMHA-only gate; --gate-tops overrides it.
# End-to-end time (quantization, attention and crop) is recorded separately.
GATE_TOPS = 565.0

# Per-shape gate overrides, keyed by (heads, seq_q, seq_kv, head_dim). The
# S=75600 equal-length H40 remainder path gates tighter than the default.
# BSA rectangular shapes use a conservative floor until we have a larger
# clean-device sample set for per-shape tuning.
BSA_RECTANGULAR_GATE_TOPS = 600.0

GATE_TOPS_BY_SHAPE = {
    (40, 75600, 75600, 128): 595.0,
}

BSA_RECTANGULAR_SWEEP = (
    (75600, 75600, "720p baseline"),
    (29696, 30080, "720p 5s case1"),
    (59520, 60160, "720p 5s case2"),
    (117120, 117824, "720p 10s case1"),
    (234240, 235712, "720p 10s case2"),
    (174720, 175552, "720p 15s case1"),
    (349440, 351168, "720p 15s case2"),
    (232320, 233280, "720p 20s case1"),
    (464640, 466560, "720p 20s case2"),
    (289920, 290944, "720p 25s case1"),
    (579840, 581952, "720p 25s case2"),
    (347520, 348672, "720p 30s case1"),
    (695040, 697408, "720p 30s case2"),
)

GATE_TOPS_BY_SHAPE.update(
    {
        (40, seq_q, seq_kv, 128): BSA_RECTANGULAR_GATE_TOPS
        for seq_q, seq_kv, _ in BSA_RECTANGULAR_SWEEP
        if seq_q != seq_kv
    }
)

_FMHA_NAME_MARKERS = ("PureXeFMHAFwdKernel", "TqkXeFMHAFwdKernel")
_QUANT_QK_MARKERS = (
    "QuantizeMxKernel",
    "QuantizeMxQkCoop",
    "QuantizeMxPairKernel",
    "QuantizeQkRowsKernel",
)
_QUANT_V_MARKERS = (
    "QuantizePrepackedVKernel",
    "QuantizeMxCoopVKernel",
    "QuantizeVtKernel",
)


def _check_env():
    """Return None if runnable, else the reason."""
    if not torch.xpu.is_available():
        return "XPU not available"
    if not _is_cri():
        pp = torch.xpu.get_device_properties(0)
        return f"sageattn_v3 requires an Intel CRI (Xe3P) device; detected: {pp.name}"
    if not _HAS_V3_PURE:
        return (
            "sageattn_v3 not built. Rebuild with:\n"
            "  DEEPKLOX_ENABLED_KERNELS=sageattn "
            "(pure-MXFP4 is on by default on CRI)"
        )
    return None


def _case(heads, seq_q, seq_kv, head_dim, layout):
    return f"B1_H{heads}_Sq{seq_q}_Skv{seq_kv}_D{head_dim}_{layout}_bf16"


def _record(case, kind, ms, status="OK", **extra):
    """Hand one finished measurement to the regression harness (no-op outside it)."""
    reporter.record(
        f"{case}/{kind}",
        None if ms is None else ms * 1000.0,
        metric="e2e" if kind == "e2e" else "device",
        status=status,
        **extra,
    )


def _profile_pure_ms(callable_, device, iterations=3):
    """Median per-call device time of pure FMHA and quantization kernels, ms,
    through bench_gpu_time's profiler timer with a ``kernel_names`` filter: per
    call, the span of the matching kernels after a dirty L2 sweep."""

    def span_ms(markers):
        try:
            ms = bench_gpu_time(
                callable_,
                **bench_kwargs(
                    argparse.Namespace(warmup=1, iters=iterations),
                    enable_profiler=True,
                    use_xpu_graph=False,
                    kernel_names=list(markers)
                )
            )
        except RuntimeError as e:
            if "no XPU kernel" not in str(e):
                raise
            if markers is _FMHA_NAME_MARKERS:
                raise SystemExit(
                "profiler saw no pure-FMHA kernel events -- check kernel "
                "name markers " + str(_FMHA_NAME_MARKERS)
            ) from e
            return [0.0]
        return sorted(ms)

    fmha = span_ms(_FMHA_NAME_MARKERS)
    qk_quant = span_ms(_QUANT_QK_MARKERS)
    v_quant = span_ms(_QUANT_V_MARKERS)
    mid = len(fmha) // 2
    return fmha[mid], fmha[0], qk_quant[len(qk_quant) // 2], v_quant[len(v_quant) // 2]


def _run_shape_impl(
    heads,
    seq_q,
    seq_kv,
    head_dim,
    layout,
    device,
    iterations,
    warmup_iterations,
    gate_tops,
    default_gate,
    hmt=True,
    bf16_scores=False,
    label=None,
):
    batch = 1
    total_flops = 4 * batch * heads * seq_q * seq_kv * head_dim
    q_shape = (
        (batch, heads, seq_q, head_dim)
        if layout == "HND"
        else (batch, seq_q, heads, head_dim)
    )
    kv_shape = (
        (batch, heads, seq_kv, head_dim)
        if layout == "HND"
        else (batch, seq_kv, heads, head_dim)
    )
    q = torch.randn(*q_shape, dtype=torch.bfloat16, device=device)
    k = torch.randn(*kv_shape, dtype=torch.bfloat16, device=device)
    v = torch.randn(*kv_shape, dtype=torch.bfloat16, device=device)

    def call():
        # `bf16_scores` only exists on wheels built from this PR onwards; the
        # microbench A/B harness also runs these scripts against a main
        # baseline, where passing it raises TypeError and drops the entry from
        # the comparison entirely. Dropping the kwarg there reproduces what the
        # baseline ran (the flag defaults to off).
        return sageattn_v3(q, k, v, tensor_layout=layout, hmt=hmt,
                           **supported_kwargs(sageattn_v3,
                                              bf16_scores=bf16_scores))

    e2e_ms_all = bench_gpu_time(
        call,
        **bench_kwargs(argparse.Namespace(warmup=warmup_iterations, iters=iterations))
    )
    e2e_ms = sum(e2e_ms_all) / len(e2e_ms_all)
    e2e_tops = total_flops / (e2e_ms / 1000.0) / 1e12

    kernel_ms, kernel_best_ms, qk_quant_ms, v_quant_ms = _profile_pure_ms(call, device)
    quant_ms = qk_quant_ms + v_quant_ms
    kernel_tops = total_flops / (kernel_ms / 1000.0) / 1e12
    case = _case(heads, seq_q, seq_kv, head_dim, layout)
    _record(case, "e2e", e2e_ms, tops=e2e_tops)
    _record(case, "fmha", kernel_ms, tops=kernel_tops)

    prefix = f"{label}: " if label else ""
    print(
        f"{prefix}B={batch} H={heads} Sq={seq_q} Skv={seq_kv} D={head_dim} "
        f"layout={layout} hmt={hmt} "
        f"bf16_scores={int(bool(bf16_scores))}  |  "
        f"end-to-end {e2e_ms:.2f} ms ({e2e_tops:.3f} TOPS)"
    )
    print(
        f"{prefix}FMHA-only median {kernel_ms:.4f} ms ({kernel_tops:.3f} TOPS), "
        f"best {kernel_best_ms:.4f} ms  |  "
        f"Quant median {quant_ms:.4f} ms (QK={qk_quant_ms:.4f} ms, V={v_quant_ms:.4f} ms)  |  "
        f"FMHA + quant {kernel_ms + quant_ms:.4f} ms"
    )

    shape_gate = (
        gate_tops
        if gate_tops is not None
        else GATE_TOPS_BY_SHAPE.get(
            (heads, seq_q, seq_kv, head_dim), GATE_TOPS if default_gate else None
        )
    )
    if shape_gate is None:
        print(
            f"{prefix}Gate: no recorded reference for this shape -> RECORDED (ungated)"
        )
        return True
    if shape_gate <= 0:
        print(f"{prefix}Gate disabled (--gate-tops 0); measurement recorded only.")
        return True

    gate_ok = kernel_tops > shape_gate
    print(
        f"{prefix}Gate: FMHA-only > {shape_gate:.0f} TOPS -> "
        f"{'PASS' if gate_ok else 'FAIL (see docs/sageattn_v3.md)'}"
    )
    return gate_ok


def _run_shape(heads, seq_q, seq_kv, head_dim, layout, *args, **kwargs):
    try:
        return _run_shape_impl(heads, seq_q, seq_kv, head_dim, layout, *args, **kwargs)
    except torch.OutOfMemoryError:
        if not reporter.enabled():
            raise
        for kind in ("e2e", "fmha"):
            _record(_case(heads, seq_q, seq_kv, head_dim, layout), kind, None, "OOM")
        torch.xpu.empty_cache()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--seq-length", type=int, default=76800)
    parser.add_argument(
        "--kv-seq-length",
        type=int,
        default=None,
        help="K/V sequence length (default: --seq-length)",
    )
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--use-hmt",
        "--hmt",
        dest="hmt",
        action="store_true",
        default=False,
        help="enable Q/K Hadamard rotation (D=128, default: False)",
    )
    parser.add_argument(
        "--no-hmt",
        dest="hmt",
        action="store_false",
        help="disable Q/K Hadamard rotation",
    )
    parser.add_argument(
        "--bf16-scores",
        dest="bf16_scores",
        action="store_true",
        default=False,
        help="pass bf16_scores=True (BF16 QK accumulation)",
    )
    parser.add_argument(
        "--no-bf16-scores",
        dest="bf16_scores",
        action="store_false",
        help="pass bf16_scores=False (FP32 QK accumulation, the default)",
    )
    parser.add_argument(
        "--bsa-shape-sweep",
        action="store_true",
        help="Run all BSA rectangular shapes: B1/H40/D128 Sq/Skv",
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument(
        "--gate-tops",
        type=float,
        default=None,
        help="FMHA-only TOPS gate (default: per-shape table, else "
        f"{GATE_TOPS}; 0 disables the gate)",
    )
    parser.add_argument(
        "--tensor-layout",
        choices=("hnd", "nhd"),
        default="nhd",
        help="HND = [B,H,S,D] (native); NHD = [B,S,H,D] (zero-copy strided read)",
    )
    args = parser.parse_args()

    if args.head_dim != 128:
        raise SystemExit("--head-dim must be 128 (the pure kernel is fixed at D=128)")
    if args.iterations <= 0 or args.warmup_iterations < 0:
        raise SystemExit("require --iterations > 0 and --warmup-iterations >= 0")
    seq_q = args.seq_length
    seq_kv = args.kv_seq_length if args.kv_seq_length is not None else args.seq_length
    if not args.bsa_shape_sweep and (seq_q <= 0 or seq_kv <= 0):
        raise SystemExit("sequence lengths must be positive")

    layout = args.tensor_layout.upper()
    reason = _check_env()
    if reason is not None:
        if reporter.enabled():
            shapes = (
                [(40, q_, kv_) for q_, kv_, _ in BSA_RECTANGULAR_SWEEP]
                if args.bsa_shape_sweep
                else [(args.heads, seq_q, seq_kv)]
            )
            for h_, q_, kv_ in shapes:
                for kind in ("e2e", "fmha"):
                    _record(
                        _case(h_, q_, kv_, args.head_dim, layout),
                        kind,
                        None,
                        "UNSUPPORTED",
                        note=reason.splitlines()[0],
                    )
            print(reason)
            return
        raise SystemExit(reason)

    device = torch.device("xpu:0")
    props = torch.xpu.get_device_properties(0)
    print(f"Device: {props.name}")
    print(f"CRI:    {_is_cri()}")
    print(
        "Env:    ZE_FLAT_DEVICE_HIERARCHY={s}, ONEAPI_DEVICE_SELECTOR={t}, "
        "ZE_AFFINITY_MASK={u}".format(
            s=os.environ.get("ZE_FLAT_DEVICE_HIERARCHY", "<unset>"),
            t=os.environ.get("ONEAPI_DEVICE_SELECTOR", "<unset>"),
            u=os.environ.get("ZE_AFFINITY_MASK", "<unset>"),
        )
    )

    if args.bsa_shape_sweep:
        all_ok = True
        print("SAV3 BSA rectangular sweep: B=1 H=40 D=128")
        for shape_seq_q, shape_seq_kv, label in BSA_RECTANGULAR_SWEEP:
            ok = _run_shape(
                40,
                shape_seq_q,
                shape_seq_kv,
                128,
                layout,
                device,
                args.iterations,
                args.warmup_iterations,
                args.gate_tops,
                default_gate=False,
                hmt=args.hmt,
                bf16_scores=args.bf16_scores,
                label=label,
            )
            all_ok = all_ok and ok
            torch.xpu.empty_cache()
        if not all_ok and not reporter.enabled():
            raise SystemExit(1)
        return

    gate_ok = _run_shape(
        args.heads,
        seq_q,
        seq_kv,
        args.head_dim,
        layout,
        device,
        args.iterations,
        args.warmup_iterations,
        args.gate_tops,
        default_gate=(seq_q == seq_kv),
        hmt=args.hmt,
        bf16_scores=args.bf16_scores,
    )
    if not gate_ok and not reporter.enabled():  # the harness compares, not gates
        raise SystemExit(1)


if __name__ == "__main__":
    main()
