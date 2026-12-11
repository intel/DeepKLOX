# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Activation: fused SwiGLU + smooth scale + dynamic quantization."""

from ..entry import Entry

_TOKENS = "1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384"

ENTRIES = [
    Entry(
        name="activation.swiglu_dynamic_quant",
        group="activation",
        module="benchmarks.benchmark_activation",
        tiers={
            # moe 8192 x 2048, moe 64 x 2048, shared 128 x 4096 (3 cases).
            "smoke": [[]],
            "full": [["--op", op, "--rows", _TOKENS, "--hidden", h]
                     for op in ("moe", "shared") for h in ("768", "1536", "2048", "4096")]
            + [["--op", op, "--rows", _TOKENS, "--hidden", "2048", "--out-dtype", "int8"]
               for op in ("moe", "shared")],
        },
    ),
]
