# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BF16 conv3d for video-VAE decoders: channels-last (conv3d_cl) and channels-first (conv3d_cf)."""

from ..entry import Entry

_MODULE = "benchmarks.benchmark_conv3d"

ENTRIES = [
    Entry(
        name=f"conv3d.{layout}",
        group="conv3d",
        module=_MODULE,
        tiers={
            "smoke": [["--layout", layout, "--shapes", "c192_360p", "c384_90p"]],
            "full": [["--layout", layout]],
        },
    )
    for layout in ("cl", "cf")
]
