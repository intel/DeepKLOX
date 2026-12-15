# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""KDA: prefill, decode and MTP (speculative verify)."""

from ..entry import Entry

_MODULE = "benchmarks.benchmark_kda"
_MODELS = ("glm5.3-flash", "kimi-linear")
_TPS = ("1", "2", "4", "8")
# GLM-5.3-Flash at TP4 (16 heads per rank), the served shape.
_GLM = ["--case-set", "glm5.3-flash", "--tp", "4"]

ENTRIES = [
    Entry(
        name="kda.prefill",
        group="kda",
        module=_MODULE,
        tiers={
            "smoke": [
                # Small shapes, checked against the torch reference.
                ["--case-set", "smoke", "--mode", "prefill", "--check"],
                [*_GLM, "--mode", "prefill", "--seqlen", "4096", "--batch", "1"],
                [*_GLM, "--mode", "prefill", "--seqlen", "1024", "--batch", "4"],
            ],
            # Model grids per TP, then the applications / FlashKDA shape lists.
            "full": [["--case-set", m, "--mode", "prefill", "--tp", tp]
                     for m in _MODELS for tp in _TPS]
                    + [["--case-set", "applications", "--mode", "prefill"],
                       ["--case-set", "flashkda", "--mode", "prefill"]],
        },
        timeout_s=3600,
    ),
    Entry(
        name="kda.decode",
        group="kda",
        module=_MODULE,
        tiers={
            "smoke": [
                ["--case-set", "smoke", "--mode", "decode", "--check"],
                [*_GLM, "--mode", "decode", "--batch", "32", "128"],
            ],
            "full": [["--case-set", m, "--mode", "decode"] for m in _MODELS],
        },
        timeout_s=3600,
    ),
    Entry(
        name="kda.mtp",
        group="kda",
        module=_MODULE,
        tiers={
            "smoke": [
                ["--case-set", "smoke", "--mode", "mtp", "--check"],
                [*_GLM, "--mode", "mtp", "--num-spec", "3", "--batch", "32"],
            ],
            "full": [["--case-set", m, "--mode", "mtp", "--num-spec", n]
                     for m in _MODELS for n in ("3", "4")],
        },
        timeout_s=3600,
    ),
]
