#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Detailed breakdown profiler for SageAttention V3 Pure and PHHybrid (v3_pure).

Measures exact kernel self-times on Intel XPU using torch.profiler to determine
the breakdown and proportions of Quantization vs Core FMHA kernel across layouts
and sequence lengths.
"""

import argparse
import sys
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepklox import sageattn_phhybrid, sageattn_v3

device = torch.device("xpu:0")


def profile_case(func, warmup=3, iters=5):
    # Warmup
    for _ in range(warmup):
        func()
    torch.xpu.synchronize(device)

    # Multi-iteration profiling for stable averages
    t_core = 0.0
    t_quant_qk = 0.0
    t_quant_v = 0.0
    t_outlier = 0.0
    t_amax = 0.0
    t_crop = 0.0
    t_other = 0.0

    for _ in range(iters):
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            func()
            torch.xpu.synchronize(device)

        events = prof.key_averages()
        for e in events:
            us = e.self_device_time_total
            name = getattr(e, "key", getattr(e, "name", ""))
            if "PureXeFMHAFwdKernel" in name or "sage_v3_online_p" in name:
                t_core += us
            elif "QuantizeMxKernel" in name:
                t_quant_qk += us
            elif "QuantizePrepackedVKernel" in name:
                t_quant_v += us
            elif "XeFMHAFwdKernel" in name:
                t_outlier += us
            elif "HeadAmax" in name or "Memcpy D2M" in name or "Memcpy M2D" in name:
                t_amax += us
            elif "CropOutputKernel" in name:
                t_crop += us
            else:
                t_other += us

    scale = 1.0 / (iters * 1000.0)  # convert total us to avg ms
    core_ms = t_core * scale
    qk_ms = t_quant_qk * scale
    v_ms = t_quant_v * scale
    quant_ms = qk_ms + v_ms
    outlier_ms = t_outlier * scale
    amax_ms = t_amax * scale
    crop_ms = t_crop * scale
    other_ms = t_other * scale
    total_ms = core_ms + quant_ms + outlier_ms + amax_ms + crop_ms + other_ms

    return {
        "total_ms": total_ms,
        "core_ms": core_ms,
        "core_pct": core_ms / total_ms * 100.0 if total_ms > 0 else 0.0,
        "quant_ms": quant_ms,
        "quant_pct": quant_ms / total_ms * 100.0 if total_ms > 0 else 0.0,
        "qk_ms": qk_ms,
        "v_ms": v_ms,
        "outlier_ms": outlier_ms,
        "outlier_pct": outlier_ms / total_ms * 100.0 if total_ms > 0 else 0.0,
        "amax_ms": amax_ms,
        "amax_pct": amax_ms / total_ms * 100.0 if total_ms > 0 else 0.0,
        "crop_ms": crop_ms,
        "crop_pct": crop_ms / total_ms * 100.0 if total_ms > 0 else 0.0,
        "quant_to_core_ratio": quant_ms / core_ms if core_ms > 0 else 0.0,
    }


def run_benchmark():
    B = 1
    H = 40
    D = 128
    K = 1

    print("=" * 105)
    print(" " * 25 + "SageAttention V3 Pure & PHHybrid Kernel Breakdown")
    print("=" * 105)

    seq_lengths = [8192, 16384, 32768, 65536, 75648]

    # --- 1. Standalone V3 Pure ---
    print("\n[1] Standalone SageAttention V3 Pure (All 40 heads via pure-MXFP4 FMHA)")
    header = (
        f"{'SeqLen':>7} | {'Layout':>6} | {'Total(ms)':>9} | "
        f"{'Core FMHA':>15} | {'Quant(Q+K+V)':>17} | {'(QK/V ms)':>13} | "
        f"{'Crop(FP32->BF16)':>18} | {'Quant/Core':>10}"
    )
    print(header)
    print("-" * len(header))

    for S in seq_lengths:
        for layout in ["NHD", "HND"]:
            shape = (B, S, H, D) if layout == "NHD" else (B, H, S, D)
            q = torch.randn(shape, dtype=torch.bfloat16, device=device)
            k = torch.randn_like(q)
            v = torch.randn_like(q)

            res = profile_case(lambda: sageattn_v3(q, k, v, tensor_layout=layout))
            core_str = f"{res['core_ms']:6.2f}ms ({res['core_pct']:4.1f}%)"
            quant_str = f"{res['quant_ms']:6.2f}ms ({res['quant_pct']:4.1f}%)"
            qkv_split = f"{res['qk_ms']:.2f}/{res['v_ms']:.2f}"
            crop_str = f"{res['crop_ms']:6.2f}ms ({res['crop_pct']:4.1f}%)" if layout == "HND" else "N/A (direct)"
            ratio_str = f"{res['quant_to_core_ratio']*100:5.1f}%"

            print(
                f"{S:>7} | {layout:>6} | {res['total_ms']:9.2f} | "
                f"{core_str:>15} | {quant_str:>17} | {qkv_split:>13} | "
                f"{crop_str:>18} | {ratio_str:>10}"
            )

    # --- 2. PHHybrid with main_head_method="v3_pure" ---
    print("\n[2] PHHybrid with main_head_method='v3_pure' (39 Main heads MXFP4 + 1 Outlier head BF16)")
    header2 = (
        f"{'SeqLen':>7} | {'Layout':>6} | {'Total(ms)':>9} | "
        f"{'Core FMHA':>15} | {'Quant(Q+K+V)':>17} | {'Outlier(BF16)':>16} | "
        f"{'Amax/Part':>14} | {'Crop':>11} | {'Quant/Core':>10}"
    )
    print(header2)
    print("-" * len(header2))

    for S in seq_lengths:
        for layout in ["NHD", "HND"]:
            shape = (B, S, H, D) if layout == "NHD" else (B, H, S, D)
            q = torch.randn(shape, dtype=torch.bfloat16, device=device)
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            if layout == "NHD":
                k[:, :, -K:] *= 8
            else:
                k[:, -K:] *= 8

            res = profile_case(
                lambda: sageattn_phhybrid(
                    q, k, v, tensor_layout=layout, outlier_heads=K, main_head_method="v3_pure"
                )
            )
            core_str = f"{res['core_ms']:6.2f}ms ({res['core_pct']:4.1f}%)"
            quant_str = f"{res['quant_ms']:6.2f}ms ({res['quant_pct']:4.1f}%)"
            outlier_str = f"{res['outlier_ms']:6.2f}ms ({res['outlier_pct']:4.1f}%)"
            amax_str = f"{res['amax_ms']:6.2f}ms ({res['amax_pct']:4.1f}%)"
            crop_str = f"{res['crop_ms']:5.2f}ms ({res['crop_pct']:3.1f}%)" if layout == "HND" else "N/A"
            ratio_str = f"{res['quant_to_core_ratio']*100:5.1f}%"

            print(
                f"{S:>7} | {layout:>6} | {res['total_ms']:9.2f} | "
                f"{core_str:>15} | {quant_str:>17} | {outlier_str:>16} | "
                f"{amax_str:>14} | {crop_str:>11} | {ratio_str:>10}"
            )


if __name__ == "__main__":
    run_benchmark()
