# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# SageAttention V2 MXFP8 at the Wan 2.2 720p shape (B1/H40/S75600/D128, NHD, BF16, non-causal).
# usage: python benchmarks/benchmark_sageattn_v2_mxfp8_wan.py [iters] [gap_s]
import json
import statistics
import sys
import time

import torch

from benchmarks.utils import get_flush_buffer, flush_l2
from deepklox import sageattn


iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20
gap = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0

torch.manual_seed(2026)
B, S, H, D = 1, 75600, 40, 128
q, k, v = (
    torch.randn((B, S, H, D), dtype=torch.bfloat16, device="xpu") for _ in range(3)
)


def call():
    return sageattn(
        q, k, v, tensor_layout="NHD", precision="mxfp8", smooth_k=False, is_causal=False
    )


_FLUSH_BUF = get_flush_buffer()

for _ in range(3):
    call()
torch.xpu.synchronize()

ms = []
for _ in range(iters):
    # Idle gap between calls keeps the card out of thermal/power throttling.
    if gap:
        time.sleep(gap)
    flush_l2(_FLUSH_BUF, "clean")
    torch.xpu.synchronize()
    s, e = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
    s.record()
    call()
    e.record()
    torch.xpu.synchronize()
    ms.append(s.elapsed_time(e))

med = statistics.median(ms)
flops = 4 * B * H * S * S * D
print(
    json.dumps(
        {
            "median_ms": round(med, 2),
            "min_ms": round(min(ms), 2),
            "tflops": round(flops / med / 1e9, 1),
            "iters": iters,
            "gap_s": gap,
        }
    )
)
