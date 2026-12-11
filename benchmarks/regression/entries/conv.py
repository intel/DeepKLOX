# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Causal conv1d: varlen forward, decode update, and the SiLU cc1d phases."""

from ..entry import Entry

_VARLEN = "benchmarks.benchmark_causal_conv1d"
_SILU = "benchmarks.benchmark_conv1d_silu_cc1d"
_MODELS = ("kimi_tp1", "kimi_tp2", "kimi_tp4", "kimi_tp8", "qwen_gdn_tp4", "gdn_d5120")
# Kernel device time from the profiler for the conv-only phases.
_PROF = ["--timer", "profiler"]

ENTRIES = [
    Entry(
        name="causal_conv1d.fwd",
        group="causal_conv1d",
        module=_VARLEN,
        tiers={
            "smoke": [
                ["--model", "kimi_tp4", "--workload", "prefill_b4_2k", "mix_b32_1k_d050",
                 "--op", "fwd", "--iters", "50"],
                ["--model", "gdn_d5120", "--workload", "prefill_b1_8k", "--op", "fwd",
                 "--iters", "50"],
            ],
            "full": [["--model", m, "--op", "fwd"] for m in _MODELS],
        },
        timeout_s=3600,
    ),
    Entry(
        name="causal_conv1d.update",
        group="causal_conv1d",
        module=_VARLEN,
        tiers={
            "smoke": [["--model", "kimi_tp4", "gdn_d5120", "--workload", "decode_b32",
                       "decode_b128", "--op", "update", "--iters", "50"]],
            "full": [["--op", "update"]],
        },
    ),
    Entry(
        name="causal_conv1d.silu_prefill",
        group="causal_conv1d",
        module=_SILU,
        tiers={
            # cc1d with and without the state write-back; torch_ref is a baseline.
            "smoke": [["--phase", "prefill", "--Ts", "32768", *_PROF,
                       "--prefill-providers", "cc1d", "cc1d_state"]],
            "full": [["--phase", "prefill", "--Ts", "512", "1024", "2048", "4096", "8192",
                      "16384", "32768", *_PROF, "--prefill-providers", "cc1d", "cc1d_state"]],
        },
    ),
    Entry(
        name="causal_conv1d.silu_decode",
        group="causal_conv1d",
        module=_SILU,
        tiers={
            "smoke": [["--phase", "decode", "--batches", "40", *_PROF]],
            "full": [["--phase", "decode", "--batches", "1", "8", "32", "40", "128", "256",
                      *_PROF, "--state-dtype", dt] for dt in ("fp32", "bf16")],
        },
    ),
    Entry(
        name="causal_conv1d.silu_kda",
        group="causal_conv1d",
        module=_SILU,
        tiers={
            "smoke": [["--phase", "kda", "--T", "8192"]],
            "full": [["--phase", "kda", "--T", t, "--tp", tp, "--kda-proj", "fused"]
                     for t in ("4096", "32768") for tp in ("1", "4", "8")]
                    + [["--phase", "kda", "--T", "32768", "--kda-proj", "split"]],
        },
    ),
    Entry(
        name="causal_conv1d.silu_gdn",
        group="causal_conv1d",
        module=_SILU,
        tiers={
            "smoke": [["--phase", "gdn", "--T", "8192"]],
            "full": [["--phase", "gdn", "--T", t, "--gdn-proj", p]
                     for t in ("4096", "32768") for p in ("qkvz", "qkv")],
        },
    ),
]
