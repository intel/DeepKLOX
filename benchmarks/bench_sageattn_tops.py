# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""
SageAttention — TOPS benchmark.

Measures achieved Tera Operations Per Second (TOPS) across a range of
common inference configurations on Intel GPUs.

Operation counting:
  QK^T GEMM : 2 × B × Hq × Sq × Skv × D   (INT8 DPAS)
  Softmax   : negligible (memory-bound epilogue)
  PV  GEMM  : 2 × B × Hq × Sq × Skv × D   (FP16 DPAS)
  ─────────────────────────────────────────────────
  Total     : 4 × B × Hq × Sq × Skv × D   FLOPs

Usage:
    # Default benchmark (all configs)
    python benchmarks/bench_sageattn_tops.py

    # Specific configs
    python benchmarks/bench_sageattn_tops.py --batch 1 --heads 16 1 --seqlen 8192 8192 --dim 128

    # Compare with reference FP16 attention
    python benchmarks/bench_sageattn_tops.py --ref

    # Output CSV
    python benchmarks/bench_sageattn_tops.py --csv results.csv
"""

import argparse
import sys

import torch

# Add project root to sys.path so that tests/ (e.g. _ref_dense) can be imported
# when running this script as `python benchmarks/bench_sageattn_tops.py`. Under
# `python -m` (the harness) leave sys.path alone so the build under test is imported.
import os
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from benchmarks.regression import reporter
    from benchmarks.utils import bench_gpu_time, bench_kwargs
except ModuleNotFoundError:
    from regression import reporter
    from utils import bench_gpu_time, bench_kwargs

ARK = False
if ARK:
    from auto_round_kernel import sageattn
else:
    from deepklox import sageattn
    from deepklox.sageattn_interface import _HAS_V2


# ---------------------------------------------------------------------------
# Reference FP16 attention (baseline for speed comparison)
# ---------------------------------------------------------------------------

def _ref_dense(*args, **kwargs):
    from tests.test_sageattn import _ref_dense as ref  # pulls in pytest; --ref only

    return ref(*args, **kwargs)


# ---------------------------------------------------------------------------
# TOPS computation
# ---------------------------------------------------------------------------

def compute_tops(config, elapsed_ms, is_causal=False):
    """Compute achieved TOPS from the effective attention work and kernel time."""
    B, Hq, Hkv, Sq, Skv, D = config
    if is_causal:
        # Bottom-right causal (standard LLM inference): Q_i attends to K_j where
        # j <= i + (Skv - Sq).  Row i has max(0, min(Skv, i + Skv - Sq + 1))
        # valid keys.
        if Sq <= Skv:
            # Σ_{i=0}^{Sq-1} (i + Skv - Sq + 1) = Sq*(2*Skv - Sq + 1)//2
            valid_pairs = Sq * (2 * Skv - Sq + 1) // 2
        else:
            # First (Sq - Skv) rows: 0 valid keys (Q positions before KV start).
            # Remaining Skv rows: 1, 2, ..., Skv valid keys.
            valid_pairs = Skv * (Skv + 1) // 2
    else:
        valid_pairs = Sq * Skv
    total_ops = 4.0 * B * Hq * valid_pairs * D  # FLOPs
    return total_ops / (elapsed_ms * 1e-3) / 1e12


# ---------------------------------------------------------------------------
# Benchmarking helpers
# ---------------------------------------------------------------------------

def benchmark_kernel(fn, q, k, v, warmup_iters=5, bench_iters=10):
    """Mean ms per call (bench_gpu_time, cold L2 before each call)."""
    args = argparse.Namespace(warmup=warmup_iters, iters=bench_iters)
    ms = bench_gpu_time(
        fn, **bench_kwargs(args, input_args=(q, k, v)))
    return sum(ms) / len(ms)


def supported():
    """Whether the path sageattn() now takes by default (V2) was built.

    "auto" resolves to MXFP8 on CRI and FP8 elsewhere, and both are V2. The
    deprecated V1 family is never the default any more, so it is not a
    fallback here either.
    """
    return _HAS_V2


def case_name(B, Hq, Hkv, Sq, Skv, D, causal):
    return f"B{B}_Hq{Hq}_Hkv{Hkv}_Sq{Sq}_Skv{Skv}_D{D}_{'causal' if causal else 'full'}_fp16"


def record(cfg, ms, status="OK", **extra):
    """Hand one finished case to the regression harness (no-op outside it)."""
    B, Hq, Hkv, Sq, Skv, D, causal = cfg
    reporter.record(case_name(*cfg), None if ms is None else ms * 1000.0,
                    metric="e2e", status=status, **extra)


# ---------------------------------------------------------------------------
# Default benchmark configs (realistic inference workloads)
# ---------------------------------------------------------------------------

DEFAULT_CONFIGS = [
    # (B, Hq, Hkv, Sq, Skv, D, causal, label)
    # ── Small / local ──
    (1, 16,  1,   1024,  1024,  64,  False, "S=1k,     D=64,  MQA"),
    (1, 16,  1,   1024,  1024,  64,  True,  "S=1k,     D=64,  MQA, causal"),
    (1, 16,  1,   2048,  2048,  64,  False, "S=2k,     D=64,  MQA"),
    # ── Medium ──
    (1, 16,  1,   4096,  4096,  64,  False, "S=4k,     D=64,  MQA"),
    (1, 16,  1,   4096,  4096,  64,  True,  "S=4k,     D=64,  MQA, causal"),
    (1, 32,  32,  4096,  8192,  128, False, "S=4k/8k,  D=128, MHA"),
    (1, 96,  8,   4096,  8192,  128, False, "S=4k/8k,  D=128, GQA 12:1"),
    (1, 96,  8,   4096,  16384, 128, False, "S=4k/16k, D=128, GQA 12:1"),
    (1, 96,  8,   4096,  32768, 128, False, "S=4k/32k, D=128, GQA 12:1"),
    # ── Long context ──
    (1, 16,  1,   8192,  8192,  64,  False, "S=8k,     D=64,  MQA"),
    (1, 16,  1,   16384, 16384, 64,  False, "S=16k,    D=64,  MQA"),
    (1, 32,  1,   8192,  8192,  128, False, "S=8k,     D=128, MQA"),
    (1, 32,  1,   16384, 16384, 128, False, "S=16k,    D=128, MQA"),
    # ── GQA variations (LLaMA-3 style) ──
    (1, 8,   8,   8192,  8192,  128, False, "S=8k,     D=128, MHA (Hq=Hkv=8)"),
    (1, 8,   4,   8192,  8192,  128, False, "S=8k,     D=128, GQA 2:1"),
    (1, 8,   2,   8192,  8192,  128, False, "S=8k,     D=128, GQA 4:1"),
]


# ---------------------------------------------------------------------------
# Main benchmark driver
# ---------------------------------------------------------------------------

def run_benchmark(configs, run_ref=False, csv_path=None):
    """Run TOPS benchmark across all configs and print results."""
    if not torch.xpu.is_available():
        print("Error: XPU not available.")
        sys.exit(1)

    print(f"Device: {torch.xpu.get_device_name()}")
    print(f"Driver: {torch.xpu.get_device_properties(0)}")
    print()

    # Table header
    hdr = (
        f"{'Config':<30} {'B':<2} {'Hq':<4} {'Hkv':<4} "
        f"{'Sq':<6} {'Skv':<6} {'D':<4} {'Causal':<7} "
        f"{'Sage(ms)':<10} {'Sage(TOPS)':<12}"
    )
    if run_ref:
        hdr += f"{'CosSim':<10}"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for cfg in configs:
        B, Hq, Hkv, Sq, Skv, D, causal, label = cfg
        if Sq < 256 or Skv < 256:
            # Skip if below minimum tile size
            if (Sq < 256 and D >= 128) or (Sq < 128 and D < 128):
                record((B, Hq, Hkv, Sq, Skv, D, causal), None, "SKIP")
                continue
        if not supported() and reporter.enabled():
            record((B, Hq, Hkv, Sq, Skv, D, causal), None, "UNSUPPORTED")
            continue

        q = torch.randn(B, Hq, Sq, D, dtype=torch.float16, device="xpu")
        k = torch.randn(B, Hkv, Skv, D, dtype=torch.float16, device="xpu")
        v = torch.randn(B, Hkv, Skv, D, dtype=torch.float16, device="xpu")

        # ── SageAttention ──
        sage_ms = benchmark_kernel(
            lambda qq, kk, vv: sageattn(qq, kk, vv, smooth_k=False, is_causal=causal),
            q, k, v,
        )
        sage_tops = compute_tops((B, Hq, Hkv, Sq, Skv, D), sage_ms, causal)

        # ── Correctness check (run FP16 reference once via _ref_dense) ──
        cos_sim = None
        if run_ref:
            q_nhd = q.permute(0, 2, 1, 3).contiguous()
            k_nhd = k.permute(0, 2, 1, 3).contiguous()
            v_nhd = v.permute(0, 2, 1, 3).contiguous()
            out_ref = _ref_dense(q_nhd, k_nhd, v_nhd, causal=causal).permute(0, 2, 1, 3).contiguous()
            out_sage = sageattn(q, k, v, smooth_k=False, is_causal=causal)
            cos_sim = torch.nn.functional.cosine_similarity(
                out_sage.flatten().unsqueeze(0).float(),
                out_ref.flatten().unsqueeze(0).float()
            ).item()

        line = (
            f"{label:<30} {B:<2} {Hq:<4} {Hkv:<4} "
            f"{Sq:<6} {Skv:<6} {D:<4} {str(causal):<7} "
            f"{sage_ms:<10.3f} {sage_tops:<12.2f}"
        )
        if run_ref:
            line += f"{cos_sim:<10.5f}" if cos_sim is not None else f"{'N/A':<10}"
        print(line)
        record((B, Hq, Hkv, Sq, Skv, D, causal), sage_ms,
               "CHECK_FAIL" if cos_sim is not None and cos_sim < 0.99 else "OK",
               tops=sage_tops, cos_sim=cos_sim)

        rows.append({
            "label": label,
            "B": B, "Hq": Hq, "Hkv": Hkv,
            "Sq": Sq, "Skv": Skv, "D": D,
            "causal": causal,
            "sage_ms": sage_ms,
            "sage_tops": sage_tops,
            "cos_sim": cos_sim if run_ref else None,
        })

    # ── Summary ──
    print()
    sage_tops_values = [r["sage_tops"] for r in rows if r["sage_tops"] > 0]
    if sage_tops_values:
        print(f"Peak Sage TOPS : {max(sage_tops_values):.2f}")
        print(f"Avg  Sage TOPS : {sum(sage_tops_values) / len(sage_tops_values):.2f}")
    if run_ref:
        cos_sim_values = [r["cos_sim"] for r in rows if r["cos_sim"] is not None]
        if cos_sim_values:
            print(f"Min CosSim   : {min(cos_sim_values):.6f}")
            print(f"Avg CosSim   : {sum(cos_sim_values) / len(cos_sim_values):.6f}")

    # ── CSV output ──
    if csv_path:
        import csv
        fieldnames = [
            "label", "B", "Hq", "Hkv", "Sq", "Skv", "D", "causal",
            "sage_ms", "sage_tops", "cos_sim",
        ]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if v is None else v) for k, v in r.items()})
        print(f"\nResults saved to {csv_path}")

    return rows


# ---------------------------------------------------------------------------
# Scan mode: sweep over Sq to find peak TOPS
# ---------------------------------------------------------------------------

def scan_peak_tops():
    """Sweep over sequence lengths to identify the peak TOPS configuration."""
    print("=" * 70)
    print("Peak TOPS scan — sweeping Sq=Skv for D=128, Hq=32, Hkv=1")
    print("=" * 70)
    print()

    B, Hq, Hkv, D = 1, 32, 1, 128
    causal = False
    print(f"{'Sq':<8} {'Sage(ms)':<10} {'Sage(TOPS)':<12}")
    print("-" * 30)

    best_tops = 0.0
    best_sq = 0
    for log_sq in range(8, 16):  # 256 → 32768
        Sq = 1 << log_sq
        Skv = Sq
        q = torch.randn(B, Hq, Sq, D, dtype=torch.float16, device="xpu")
        k = torch.randn(B, Hkv, Skv, D, dtype=torch.float16, device="xpu")
        v = torch.randn(B, Hkv, Skv, D, dtype=torch.float16, device="xpu")

        ms = benchmark_kernel(
            lambda qq, kk, vv: sageattn(qq, kk, vv, smooth_k=False, is_causal=causal),
            q, k, v,
        )
        tops = compute_tops((B, Hq, Hkv, Sq, Skv, D), ms, causal)
        record((B, Hq, Hkv, Sq, Skv, D, causal), ms, tops=tops)
        print(f"{Sq:<8} {ms:<10.3f} {tops:<12.2f}")
        if tops > best_tops:
            best_tops = tops
            best_sq = Sq

    print(f"\nPeak TOPS: {best_tops:.2f} at Sq={best_sq}")
    return best_tops, best_sq


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SageAttention V1 TOPS benchmark")
    parser.add_argument("--ref", action="store_true", help="Verify correctness via cosine similarity against FP16 reference")
    parser.add_argument("--csv", type=str, default=None, help="Export results to CSV")
    parser.add_argument("--scan", action="store_true", help="Sweep Sq to find peak TOPS")
    parser.add_argument("--batch", type=int, nargs="?", default=None)
    parser.add_argument("--heads", type=int, nargs=2, metavar=("HQ", "HKV"), default=None)
    parser.add_argument("--seqlen", type=int, nargs=2, metavar=("SQ", "SKV"), default=None)
    parser.add_argument("--dim", type=int, choices=[64, 128], default=None)
    parser.add_argument("--causal", action="store_true", default=None)
    args = parser.parse_args()

    # Single config mode
    if args.batch is not None or args.heads is not None or args.seqlen is not None:
        B = args.batch or 1
        Hq, Hkv = args.heads or (16, 1)
        Sq, Skv = args.seqlen or (4096, 4096)
        D = args.dim or 128
        causal = args.causal if args.causal is not None else False
        label = f"S={Sq}/{Skv} D={D} GQA {Hq}:{Hkv}"
        configs = [(B, Hq, Hkv, Sq, Skv, D, causal, label)]
        run_benchmark(configs, run_ref=args.ref, csv_path=args.csv)
    elif args.scan:
        scan_peak_tops()
    else:
        run_benchmark(DEFAULT_CONFIGS, run_ref=args.ref, csv_path=args.csv)
