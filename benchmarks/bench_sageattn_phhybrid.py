#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""End-to-end Python API benchmark for SageAttention phhybrid on CRI."""

import argparse
import json
import math
import os
import random
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Run as a script: project root first, as before. Under `python -m` (the
# harness) leave sys.path alone so the build under test is imported.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import flush_l2_cache, settle_device, supported_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import flush_l2_cache, settle_device, supported_kwargs
from deepklox import sageattn_phhybrid
from deepklox.phhybrid_interface import (
    _HAS_PHYBRID,
    _HAS_V3_PURE,
    _HAS_V3_HYBRID,
    _is_cri,
)


def _measure(calls, device, warmup, iterations, seed):
    """One cold sample per arm per round, the arms interleaved so drift hits them
    alike; device settling and dry runs happen once for the set."""
    rng = random.Random(seed)
    fns = dict(calls)
    order = list(fns)

    def flush():
        flush_l2_cache("dirty", device)

    settle_device(fns[order[0]], flush)
    for _ in range(warmup):
        for name in order:
            flush()
            fns[name]()
    torch.xpu.synchronize()

    events = {name: [] for name in order}
    for _ in range(iterations):
        rng.shuffle(order)
        for name in order:
            flush()
            start = torch.xpu.Event(enable_timing=True)
            end = torch.xpu.Event(enable_timing=True)
            start.record()
            fns[name]()
            end.record()
            events[name].append((start, end))
    torch.xpu.synchronize()
    return {
        name: [start.elapsed_time(end) for start, end in pairs]
        for name, pairs in events.items()
    }


def _hnd(tensor, layout):
    return tensor if layout == "HND" else tensor.permute(0, 2, 1, 3)


def _accuracy(q, k, v, outputs, layout, selected, rows, chunk, fallback_pairs=()):
    """Independent CPU FP32 softmax, one head and bounded query chunks at a time."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    q, k, v = [_hnd(t, layout).cpu().float() for t in (q, k, v)]
    sequence = q.shape[2]
    query_rows = torch.linspace(0, sequence - 1, min(rows, sequence)).long()
    references = []
    for head in range(q.shape[1]):
        pieces = []
        for indices in query_rows.split(chunk):
            scores = q[0, head, indices] @ k[0, head].T * q.shape[-1] ** -0.5
            pieces.append(scores.softmax(dim=-1) @ v[0, head])
        references.append(torch.cat(pieces))
    reference = torch.stack(references)
    ordinary = [h for h in range(q.shape[1]) if h not in selected]
    cpu_outputs = {name: _hnd(out, layout).cpu() for name, out in outputs.items()}
    result = {
        "reference": "independent CPU FP32 matmul/softmax/matmul",
        "query_rows": query_rows.tolist(),
        "full_query_rows": len(query_rows) == sequence,
        "query_chunk": chunk,
        "backends": {},
    }
    for name, output in cpu_outputs.items():
        finite = bool(output.isfinite().all())
        if not finite:
            raise RuntimeError(f"{name} produced non-finite output")
        sampled = output[0, :, query_rows].float()
        groups = {}
        for group, heads in (
            ("all", list(range(q.shape[1]))),
            ("selected", selected),
            ("ordinary", ordinary),
        ):
            if not heads:
                groups[group] = None
                continue
            actual, expected = sampled[heads].flatten(1), reference[heads].flatten(1)
            per_head_l2 = (actual - expected).norm(dim=1) / expected.norm(
                dim=1
            ).clamp_min(1e-12)
            groups[group] = {
                "relative_l2": float(
                    (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                ),
                "cosine": float(
                    F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
                ),
                "max_head_relative_l2": float(per_head_l2.max()),
                "min_head_cosine": float(
                    F.cosine_similarity(actual, expected, dim=1).min()
                ),
            }
        result["backends"][name] = {"finite": finite, **groups}
    unchanged_pairs = {}
    for bf16_name, mxfp8_name in fallback_pairs:
        unchanged = torch.equal(
            cpu_outputs[bf16_name][:, ordinary], cpu_outputs[mxfp8_name][:, ordinary]
        )
        unchanged_pairs[f"{bf16_name}/{mxfp8_name}"] = unchanged
        if not unchanged:
            raise RuntimeError("changing fallback altered ordinary heads")
    if unchanged_pairs:
        result["ordinary_heads_bitwise_equal"] = (
            next(iter(unchanged_pairs.values()))
            if len(unchanged_pairs) == 1
            else unchanged_pairs
        )
    return result


def _profile_breakdown(
    fn,
    device,
    heads,
    outlier_heads,
    seq_q,
    seq_kv,
    head_dim,
    main_head_method="fp8",
    outlier_mode="K",
    iterations=3,
):
    """Per-phase attribution of one phhybrid call: the XPU kernels it launches,
    summed into four exclusive buckets by name (ms, median of ``iterations``
    profiled calls, each after the shared dirty L2 sweep). Not the latency: that
    is measured separately in ``_measure``."""
    from torch.profiler import ProfilerActivity, profile

    part_samples, quant_samples, main_samples, outlier_samples = [], [], [], []
    for _ in range(iterations):
        flush_l2_cache("dirty", device)
        torch.xpu.synchronize(device)
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            fn()
            torch.xpu.synchronize(device)
        part_us = quant_us = main_us = outlier_us = 0.0
        for evt in prof.events():
            us = evt.self_device_time_total
            if us <= 0:
                continue
            name = evt.name
            if "HeadAmax" in name or "Memcpy" in name:
                part_us += us
            elif (
                "phhybrid_quant::QuantMain" in name
                or "QuantizeMx" in name
                or "QuantizePrepackedV" in name
            ):
                quant_us += us
            elif (
                "PureXeFMHAFwdKernel" in name
                or "HybridXeFMHAFwdKernel" in name
                or "CropOutputKernel" in name
                or ("PhhybridFMHAFwdKernel" in name and "float_e4m3_t" in name)
            ):
                main_us += us
            elif "PhhybridFMHAFwdKernel" in name:
                outlier_us += us
        part_samples.append(part_us / 1000.0)
        quant_samples.append(quant_us / 1000.0)
        main_samples.append(main_us / 1000.0)
        outlier_samples.append(outlier_us / 1000.0)

    part_ms = statistics.median(part_samples)
    quant_ms = statistics.median(quant_samples)
    main_ms = statistics.median(main_samples)
    outlier_ms = statistics.median(outlier_samples)
    total_ms = part_ms + quant_ms + main_ms + outlier_ms

    main_heads = heads - outlier_heads
    flops_per_head = 4.0 * seq_q * seq_kv * head_dim
    main_tops = (
        (main_heads * flops_per_head / (main_ms / 1000.0) / 1e12)
        if main_ms > 0
        else 0.0
    )
    outlier_tops = (
        (outlier_heads * flops_per_head / (outlier_ms / 1000.0) / 1e12)
        if outlier_ms > 0 and outlier_heads > 0
        else 0.0
    )
    selector_rows = seq_kv if outlier_mode == "K" else seq_q + seq_kv
    selector_bytes = heads * selector_rows * head_dim * 2.0
    # Total DRAM read + write traffic of main-head quantization:
    # - BF16 input read: 2.0 B/elem for Q, K, V
    # - Quantized output write:
    #   * fp8: 1.0 B/elem for Q, K, V (total 3.0 B/elem)
    #   * v3_pure: 0.5 B/elem E2M1 payload + 1/32 B/elem UE8M0 scale for Q, K, V
    #   * v3_hybrid: 0.5 B/elem E2M1 + 1/32 B scale for Q, K; 1.0 B/elem E4M3 + 1/32 B scale for V
    q_elems = main_heads * seq_q * head_dim
    kv_elems = main_heads * seq_kv * head_dim
    if main_head_method == "fp8":
        qkv_main_bytes = (q_elems + 2 * kv_elems) * 3.0
    elif main_head_method == "v3_pure":
        qkv_main_bytes = (q_elems + 2 * kv_elems) * (2.0 + 0.5 + 1.0 / 32.0)
    else:
        qkv_main_bytes = (q_elems + kv_elems) * (2.0 + 0.5 + 1.0 / 32.0) + kv_elems * (
            2.0 + 1.0 + 1.0 / 32.0
        )
    part_gbps = (selector_bytes / (part_ms / 1000.0) / 1e9) if part_ms > 0 else 0.0
    quant_gbps = (qkv_main_bytes / (quant_ms / 1000.0) / 1e9) if quant_ms > 0 else 0.0

    print(
        f"  breakdown (XPU profiler median over {iterations} calls, "
        f"H_main={main_heads}, K={outlier_heads}):\n"
        f"    1. Partition ({outlier_mode}-amax) : {part_ms:7.3f} ms ({part_gbps:6.1f} GB/s)\n"
        f"    2. Main Quantization  : {quant_ms:7.3f} ms ({quant_gbps:6.1f} GB/s R+W)\n"
        f"    3. Main FMHA ({main_heads:2d}H)    : {main_ms:7.3f} ms ({main_tops:6.1f} TOPS)\n"
        f"    4. Outlier FMHA ({outlier_heads:2d}H) : {outlier_ms:7.3f} ms ({outlier_tops:6.1f} TOPS)\n"
        f"    Phase Sum             : {total_ms:7.3f} ms"
    )


def _record(case, ms, status="OK", **extra):
    """Hand one finished case to the regression harness (no-op outside it)."""
    reporter.record(
        case, None if ms is None else ms * 1000.0, metric="e2e", status=status, **extra
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", type=int, default=40)
    parser.add_argument("--seq-length", type=int, default=75600)
    parser.add_argument(
        "--kv-seq-length",
        type=int,
        default=None,
        help="K/V sequence length (default: --seq-length)",
    )
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--outlier-heads", type=int, default=1)
    parser.add_argument("--outlier-mode", choices=("K", "Q", "QK"), default="K")
    parser.add_argument("--tensor-layout", choices=("HND", "NHD"), default="HND")
    parser.add_argument(
        "--main-head-method",
        choices=("fp8", "v3_pure", "v3_hybrid"),
        default="fp8",
    )
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--channel-outlier-gain",
        type=float,
        default=1.0,
        help="multiply Q/K channels [0,37,91] before selected heads are amplified",
    )
    parser.add_argument(
        "--use-hmt",
        "--hmt",
        dest="hmt",
        action="store_true",
        default=None,
        help="enable Q/K Hadamard rotation (default: True for fp8 and v3_pure, False for v3_hybrid)",
    )
    parser.add_argument(
        "--no-hmt",
        dest="hmt",
        action="store_false",
        help="disable Q/K Hadamard rotation",
    )
    parser.add_argument(
        "--fp8-scale-mode", choices=("per_head", "per_tensor"), default="per_head"
    )
    parser.add_argument(
        "--dynamic-ratio",
        type=float,
        default=0.0,
        help="dynamic-threshold outlier ratio passed to sageattn_phhybrid; "
        "0 (the default) keeps a fixed outlier_heads count",
    )
    parser.add_argument(
        "--dynamic-kmin", type=int, default=2,
        help="floor for the dynamic selected-head count",
    )
    parser.add_argument(
        "--dynamic-kmax", type=int, default=8,
        help="cap for the dynamic selected-head count",
    )
    parser.add_argument(
        "--compare-hmt",
        action="store_true",
        help="benchmark both HMT disabled and enabled for fp8, v3_pure, or v3_hybrid",
    )
    parser.add_argument("--compare-sdpa", action="store_true")
    parser.add_argument("--fallback-backend", choices=("bf16", "mxfp8"), default="bf16")
    parser.add_argument("--compare-fallbacks", action="store_true")
    parser.add_argument(
        "--fallback-qk-rotation", choices=("rh128", "none"), default="rh128"
    )
    parser.add_argument("--fallback-rotation-seed", type=int, default=42)
    parser.add_argument(
        "--fallback-smooth-v", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--outlier-indices",
        type=int,
        nargs="+",
        help="synthetic selector-amplitude heads",
    )
    parser.add_argument("--outlier-amplitude", type=float, default=8.0)
    parser.add_argument(
        "--repeats", type=int, default=1, help="randomized backend order per repeat"
    )
    parser.add_argument("--check-accuracy", action="store_true")
    parser.add_argument(
        "--reference-rows",
        type=int,
        default=128,
        help="evenly spaced Q rows, all K/V rows",
    )
    parser.add_argument("--reference-chunk", type=int, default=32)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="report per-phase XPU kernel breakdown (partition, quant, main FMHA, outlier FMHA)",
    )
    args = parser.parse_args()

    seq_q = args.seq_length
    seq_kv = args.kv_seq_length if args.kv_seq_length is not None else seq_q
    if not 1 <= args.heads <= 128 or seq_q <= 0 or seq_kv <= 0 or args.head_dim != 128:
        raise SystemExit(
            "require 1<=heads<=128, seq-length > 0, kv-seq-length > 0, and head-dim=128"
        )
    if not 0 <= args.outlier_heads < args.heads:
        raise SystemExit("outlier-heads must be in [0, heads)")
    if args.warmup_iterations < 0 or args.iterations <= 0:
        raise SystemExit("require warmup-iterations >= 0 and iterations > 0")
    if args.repeats <= 0 or args.reference_rows <= 0 or args.reference_chunk <= 0:
        raise SystemExit("repeats, reference-rows and reference-chunk must be positive")
    if not math.isfinite(args.outlier_amplitude) or args.outlier_amplitude <= 0:
        raise SystemExit("outlier-amplitude must be finite and positive")
    uses_mxfp8 = args.compare_fallbacks or args.fallback_backend == "mxfp8"
    if uses_mxfp8 and seq_q != seq_kv:
        raise SystemExit(
            "MXFP8 fallback supports self-attention only (Sq must equal Skv); "
            "use BF16 for rectangular attention"
        )
    if uses_mxfp8 and args.breakdown:
        raise SystemExit(
            "--breakdown supports BF16 fallback only; use end-to-end timings for MXFP8"
        )
    if args.dynamic_ratio > 0:
        raise SystemExit(
            "--dynamic-ratio must be 0 for fixed-K comparisons"
        )
    selected = args.outlier_indices
    if selected is None:
        selected = list(range(args.heads - args.outlier_heads, args.heads))
    if (
        len(selected) != args.outlier_heads
        or len(set(selected)) != len(selected)
        or any(h < 0 or h >= args.heads for h in selected)
    ):
        raise SystemExit(
            "outlier-indices must contain K distinct head indices in [0,H)"
        )
    if not math.isfinite(args.channel_outlier_gain) or args.channel_outlier_gain <= 0:
        raise SystemExit("--channel-outlier-gain must be finite and positive")
    scale_mode = args.fp8_scale_mode
    if scale_mode not in ("per_head", "per_tensor"):
        raise SystemExit("--fp8-scale-mode must be per_head or per_tensor")
    # Record whether the user actually chose an HMT setting before resolving the
    # default: once `args.hmt` is a bool, `args.hmt is not None` is always true
    # and --compare-hmt would reject every invocation, including one with no
    # --hmt/--no-hmt at all.
    explicit_hmt = args.hmt is not None
    if args.hmt is None:
        args.hmt = args.main_head_method in ("fp8", "v3_pure")
    if args.compare_hmt and explicit_hmt:
        raise SystemExit(
            "--compare-hmt toggles --hmt per call; drop --hmt/--no-hmt"
        )
    if args.hmt and args.head_dim != 128:
        args.hmt = False
    layout = args.tensor_layout
    seq_case = f"S{seq_q}" if seq_q == seq_kv else f"Sq{seq_q}_Skv{seq_kv}"
    case = (
        f"B1_H{args.heads}_{seq_case}_D{args.head_dim}_K{args.outlier_heads}"
        f"_{layout}_{args.main_head_method}"
    )
    backends = ("bf16", "mxfp8") if args.compare_fallbacks else (args.fallback_backend,)
    hmt_values = (False, True) if args.compare_hmt else (args.hmt,)
    record_cases = {
        (backend, hmt): f"{case}_{backend}"
        + (("/hmt_on" if hmt else "/hmt_off") if args.compare_hmt else "")
        for hmt in hmt_values
        for backend in backends
    }
    sdpa_case = f"{case}_{args.fallback_backend}/sdpa"
    reason = None
    if not torch.xpu.is_available() or not _HAS_PHYBRID or not _is_cri():
        reason = "benchmark requires a CRI build with phhybrid enabled"
    elif args.main_head_method == "v3_pure" and not _HAS_V3_PURE:
        reason = "v3_pure requires an extension built with DEEPKLOX_SAGEATTN_V3=1"
    elif args.main_head_method == "v3_hybrid" and not _HAS_V3_HYBRID:
        reason = (
            "v3_hybrid requires an extension built with DEEPKLOX_SAGEATTN_V3_HYBRID=1"
        )
    if reason is not None:
        if reporter.enabled():
            for record_case in record_cases.values():
                _record(record_case, None, "UNSUPPORTED", note=reason)
            if args.compare_sdpa:
                _record(sdpa_case, None, "UNSUPPORTED", note=reason)
            print(reason)
            return
        raise SystemExit(reason)

    device = torch.device("xpu:0")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    q_shape = (1, args.heads, seq_q, args.head_dim)
    kv_shape = (1, args.heads, seq_kv, args.head_dim)
    q = torch.randn(q_shape, dtype=torch.bfloat16, generator=generator)
    k = torch.randn(kv_shape, dtype=torch.bfloat16, generator=generator)
    v = torch.randn(kv_shape, dtype=torch.bfloat16, generator=generator)
    q[..., [0, 37, 91]] *= args.channel_outlier_gain
    k[..., [0, 37, 91]] *= args.channel_outlier_gain
    for head in selected:
        if args.outlier_mode in ("Q", "QK"):
            q[:, head] *= args.outlier_amplitude
        if args.outlier_mode in ("K", "QK"):
            k[:, head] *= args.outlier_amplitude
    q_amax = q.float().abs().amax(dim=(0, 2, 3))
    k_amax = k.float().abs().amax(dim=(0, 2, 3))
    selector = {"K": k_amax, "Q": q_amax, "QK": torch.maximum(q_amax, k_amax)}[
        args.outlier_mode
    ]
    actual_selected = selector.topk(args.outlier_heads).indices.tolist()
    if set(actual_selected) != set(selected):
        raise SystemExit(
            f"synthetic amplitude did not select requested heads: {actual_selected}"
        )
    q, k, v = (
        (t if layout == "HND" else t.transpose(1, 2).contiguous()).to(device)
        for t in (q, k, v)
    )

    total_flops = 4 * args.heads * seq_q * seq_kv * args.head_dim
    props = torch.xpu.get_device_properties(device)
    seq_desc = f"S={seq_q}" if seq_q == seq_kv else f"Sq={seq_q} Skv={seq_kv}"
    print(
        f"device={props.name} B=1 H={args.heads} {seq_desc} "
        f"D={args.head_dim} K={args.outlier_heads} layout={layout} "
        f"BF16 main_head_method={args.main_head_method} fp8_scale_mode={scale_mode} "
        f"hmt={'disabled/enabled' if args.compare_hmt else args.hmt} "
        f"seed={args.seed} channel_outlier_gain={args.channel_outlier_gain:g}"
    )
    print(
        f"warmup={args.warmup_iterations} iterations={args.iterations} "
        f"attention_flops={total_flops / 1e12:.3f} TF"
    )
    if args.compare_hmt:
        print("HMT timing: randomized interleaved off/on calls each iteration")

    def call(backend, hmt):
        # The three `dynamic_*` knobs only exist on wheels built from this PR
        # onwards; the microbench A/B harness also runs these scripts against a
        # main baseline, where passing them raises TypeError and drops the whole
        # phhybrid entry from the comparison. Dropping them there reproduces
        # what the baseline ran (dynamic_ratio=0 keeps the fixed-K behaviour the
        # baseline only had).
        return sageattn_phhybrid(
            q,
            k,
            v,
            tensor_layout=layout,
            outlier_heads=args.outlier_heads,
            main_head_method=args.main_head_method,
            fp8_scale_mode=scale_mode,
            hmt=hmt,
            outlier_mode=args.outlier_mode,
            fallback_backend=backend,
            fallback_qk_rotation=args.fallback_qk_rotation,
            fallback_rotation_seed=args.fallback_rotation_seed,
            fallback_smooth_v=args.fallback_smooth_v,
            **supported_kwargs(
                sageattn_phhybrid,
                dynamic_ratio=args.dynamic_ratio,
                dynamic_kmin=args.dynamic_kmin,
                dynamic_kmax=args.dynamic_kmax,
            ),
        )

    calls = []
    call_names = {}
    record_names = {}
    for hmt in hmt_values:
        for backend in backends:
            name = (
                f"{backend} HMT={'enabled' if hmt else 'disabled'}"
                if args.compare_hmt
                else backend
            )
            call_names[backend, hmt] = name
            record_names[name] = record_cases[backend, hmt]
            calls.append((name, lambda backend=backend, hmt=hmt: call(backend, hmt)))
    fallback_pairs = (
        [(call_names["bf16", hmt], call_names["mxfp8", hmt]) for hmt in hmt_values]
        if args.compare_fallbacks
        else []
    )
    if args.compare_sdpa:
        record_names["XPU SDPA"] = sdpa_case
        q_sdpa, k_sdpa, v_sdpa = q, k, v
        if layout == "NHD":
            q_sdpa = q.permute(0, 2, 1, 3).contiguous()
            k_sdpa = k.permute(0, 2, 1, 3).contiguous()
            v_sdpa = v.permute(0, 2, 1, 3).contiguous()
        calls.append(
            (
                "XPU SDPA",
                lambda: F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa).permute(
                    0, 2, 1, 3
                )
                if layout == "NHD"
                else F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa),
            )
        )

    print(
        f"synthetic Gaussian BF16 seed={args.seed} selected={selected} "
        f"outlier_mode={args.outlier_mode} amplitude={args.outlier_amplitude}"
    )
    print(
        "timing=XPU events around Python call, cold cache; includes partition/head-map/quantize/smoothing/attention/mapped-output; excludes L2 clean and oracle, not synchronized host wall time"
    )
    report = {
        "options": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "device": props.name,
        "torch": torch.__version__,
        "device_selection": {
            key: os.environ.get(key)
            for key in (
                "ZE_AFFINITY_MASK",
                "ZE_ENABLE_PCI_ID_DEVICE_ORDER",
                "ONEAPI_DEVICE_SELECTOR",
            )
        },
        "selected_heads": selected,
        "effective_hmt": args.hmt,
        "effective_fp8_scale_mode": scale_mode,
        "timing": "XPU events around Python call; cold cache; excludes L2 clean; not host wall time",
        "repeat_order": [],
        "latency": {},
    }
    for name, _ in calls:
        report["latency"][name] = {"samples_ms": [], "repeat_medians_ms": []}
    rng = random.Random(args.seed)
    for _ in range(args.repeats):
        order = list(calls)
        rng.shuffle(order)
        report["repeat_order"].append([name for name, _ in order])
        samples_by_name = _measure(
            order,
            device,
            args.warmup_iterations,
            args.iterations,
            rng.randrange(2**32),
        )
        for name, samples in samples_by_name.items():
            report["latency"][name]["samples_ms"].extend(samples)
            report["latency"][name]["repeat_medians_ms"].append(statistics.median(samples))
    for name, result in report["latency"].items():
        medians = result["repeat_medians_ms"]
        result.update(
            median_ms=statistics.median(medians),
            repeat_min_ms=min(medians),
            repeat_max_ms=max(medians),
            sample_min_ms=min(result["samples_ms"]),
            sample_max_ms=max(result["samples_ms"]),
            p90_ms=sorted(result["samples_ms"])[
                math.ceil(0.9 * len(result["samples_ms"])) - 1
            ],
            effective_tops=total_flops / (statistics.median(medians) / 1000.0) / 1e12,
        )
        _record(
            record_names[name],
            result["median_ms"],
            p90_us=result["p90_ms"] * 1000.0,
            tops=result["effective_tops"],
        )
        print(
            f"{name}: median={result['median_ms']:.4f} ms "
            f"repeat_range=[{min(medians):.4f}, {max(medians):.4f}] ms "
            f"p90={result['p90_ms']:.4f} ms effective={result['effective_tops']:.1f} TOPS"
        )
    if args.compare_fallbacks:
        ratios = {}
        for bf16_name, mxfp8_name in fallback_pairs:
            ratio = (
                report["latency"][bf16_name]["median_ms"]
                / report["latency"][mxfp8_name]["median_ms"]
            )
            ratios[bf16_name] = ratio
            print(f"{bf16_name}/MXFP8={ratio:.4f}x (>1 means MXFP8 faster)")
        report["bf16_over_mxfp8"] = ratios if args.compare_hmt else ratios["bf16"]
    if args.check_accuracy:
        outputs = {name: fn() for name, fn in calls}
        torch.xpu.synchronize(device)
        report["accuracy"] = _accuracy(
            q,
            k,
            v,
            outputs,
            layout,
            selected,
            args.reference_rows,
            args.reference_chunk,
            fallback_pairs,
        )
        print("accuracy=" + json.dumps(report["accuracy"]))
    for name, fn in calls:
        if args.breakdown and name != "XPU SDPA":
            _profile_breakdown(
                fn,
                device,
                args.heads,
                args.outlier_heads,
                seq_q,
                seq_kv,
                args.head_dim,
                args.main_head_method,
                args.outlier_mode,
            )

    if args.compare_hmt:
        for backend in backends:
            disabled_ms = report["latency"][call_names[backend, False]]["median_ms"]
            enabled_ms = report["latency"][call_names[backend, True]]["median_ms"]
            overhead = (enabled_ms / disabled_ms - 1.0) * 100.0
            print(
                f"{backend} HMT comparison: disabled={disabled_ms:.2f} ms "
                f"enabled={enabled_ms:.2f} ms overhead={overhead:+.2f}%"
            )
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
