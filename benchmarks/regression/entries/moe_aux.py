# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MoE auxiliary ops (routing, scatter / dynamic quant) and MegaMOE decode."""

from ..entry import Entry

_AUX = "benchmarks.benchmark_moe_aux"
_MEGA = "benchmarks.benchmark_megamoe_regression"
# Decode batches; DeepSeek V3 / V4 routing (256 experts, top-8), hidden 7168.
_BATCH = "1,16,64,256"

ENTRIES = [
    Entry(
        name="moe.megamoe_muse",
        group="moe",
        module="benchmarks.benchmark_megamoe_muse_spark",
        tiers={
            "smoke": [["--expert-tp", "4", "--tokens", "1,8,9,16"]],
            "full": [
                ["--expert-tp", tp, "--tokens", "1,2,3,4,7,8,9,12,15,16"]
                for tp in ("1", "2", "4", "8")
            ],
        },
        timeout_s=2400,
    ),
    Entry(
        name="moe.softmax_topk",
        group="moe",
        module=_AUX,
        tiers={
            "smoke": [["--op", "softmax_topk", "--tokens", "1,64,256"]],
            "full": [
                [
                    "--op",
                    "softmax_topk",
                    "--tokens",
                    f"{_BATCH},1024,4096",
                    "--experts",
                    e,
                    "--topk",
                    k,
                ]
                for e, k in (("256", "8"), ("128", "8"), ("64", "6"))
            ],
        },
    ),
    Entry(
        name="moe.scatter_quant",
        group="moe",
        module=_AUX,
        tiers={
            "smoke": [["--op", "scatter_quant", "--tokens", "1,64,256"]],
            "full": [
                [
                    "--op",
                    "scatter_quant",
                    "--tokens",
                    f"{_BATCH},1024,4096",
                    "--hidden",
                    h,
                    "--dst",
                    dst,
                ]
                for h in ("7168", "4096")
                for dst in ("fp8", "int8")
            ],
        },
    ),
    Entry(
        name="moe.scale_quant",
        group="moe",
        module=_AUX,
        tiers={
            "smoke": [["--op", "scale_quant", "--tokens", "1,64,256"]],
            "full": [
                [
                    "--op",
                    "scale_quant",
                    "--tokens",
                    f"{_BATCH},1024,4096",
                    "--hidden",
                    "1536,2048,4096,7168",
                    "--dst",
                    dst,
                ]
                for dst in ("fp8", "int8")
            ],
        },
    ),
    Entry(
        name="moe.megamoe",
        group="moe",
        module=_MEGA,
        tiers={
            # Qwen3.8-Next tp2 router + shared expert; Qwen3 30B-A3B given ids; the HY4 block
            # (TP8, and the PP8 rank) over the decode batch sizes.
            "smoke": [
                ["--mode", "router", "--tokens", "1,8"],
                ["--mode", "ids", "--tokens", "1,8"],
                ["--mode", "hy4", "--tokens", "1,4,9,16"],
            ],
            "full": [
                ["--mode", "router", "--tokens", "1,2,4,8"],
                ["--mode", "router", "--tokens", "1,2,4,8", "--shared-inter", "0"],
                ["--mode", "ids", "--tokens", "1,2,4,8"],
                [
                    "--mode",
                    "ids",
                    "--tokens",
                    "1,2,4,8",
                    "--hidden",
                    "4096",
                    "--inter",
                    "1536",
                    "--experts",
                    "128",
                ],
                ["--mode", "hy4", "--tokens", ",".join(str(m) for m in range(1, 17))],
                ["--mode", "hy4", "--tokens", "1,2,4,8,12,16", "--inter", "2048"],
            ],
        },
        timeout_s=2400,
    ),
]
