# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GDN: conv1d front-end, gated delta rule, and the composed layer."""

from ..entry import Entry

_MODULE = "benchmarks.benchmark_op_gdn"
# Qwen3.5 35B/9B TP1 heads: Hk=16, Hv=32, K=V=128, conv width 4.
_SHAPE = ["--H", "16", "--HV", "32", "--K", "128", "--V", "128", "--d-conv", "4"]
# The --sweep grid; reference checks only up to 8K tokens to bound their cost.
_SWEEP = ["--sweep", "--check-max-tokens", "8192"]

ENTRIES = [
    Entry(
        name="gdn.prefill",
        group="gdn",
        module=_MODULE,
        tiers={
            "smoke": [
                ["--scenario", "prefill", *_SHAPE, "--prefill-T", "4096"],
                [
                    "--scenario",
                    "prefill",
                    *_SHAPE,
                    "--prefill-T",
                    "4096",
                    "--prefill-num-seqs",
                    "4",
                ],
            ],
            # One process per Hv keeps each under a task-manager slice.
            "full": [
                ["--scenario", "prefill", *_SWEEP, "--num-v-heads", hv]
                for hv in ("32", "48", "128")
            ],
        },
        timeout_s=3600,
    ),
    Entry(
        name="gdn.decode",
        group="gdn",
        module=_MODULE,
        tiers={
            "smoke": [
                [
                    "--scenario",
                    "decode",
                    *_SHAPE,
                    "--decode-num-seqs",
                    "64",
                    "--decode-tokens",
                    "1",
                ]
            ],
            "full": [["--scenario", "decode", *_SWEEP]],
        },
        timeout_s=3600,
    ),
    Entry(
        name="gdn.mtp",
        group="gdn",
        module=_MODULE,
        tiers={
            "smoke": [
                [
                    "--scenario",
                    "decode",
                    *_SHAPE,
                    "--decode-num-seqs",
                    "16",
                    "--decode-tokens",
                    "4",
                ]
            ],
            # The sweep has no MTP grid: batch x draft tokens at the served heads.
            "full": [
                [
                    "--scenario",
                    "decode",
                    *_SHAPE,
                    "--decode-num-seqs",
                    b,
                    "--decode-tokens",
                    t,
                ]
                for b in ("1", "16", "64")
                for t in ("2", "4")
            ],
        },
    ),
    Entry(
        name="gdn.verify",
        group="gdn",
        module=_MODULE,
        tiers={
            "smoke": [
                [
                    "--scenario",
                    "decode",
                    *_SHAPE,
                    "--ops",
                    "verify",
                    "--decode-num-seqs",
                    "16",
                    "--decode-tokens",
                    "4",
                ]
            ],
            # gated_delta_rule_verify at the MTP entry's batches and draft tokens.
            "full": [
                [
                    "--scenario",
                    "decode",
                    *_SHAPE,
                    "--ops",
                    "verify",
                    "--decode-num-seqs",
                    b,
                    "--decode-tokens",
                    t,
                ]
                for b in ("1", "16", "64")
                for t in ("2", "4")
            ],
        },
    ),
]
