# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA (Qwen sparse attention): indexer scoring, sparse paged attention, prepare, prefill."""

from ..entry import Entry

BLOCKS_ARGS = ["--blocks", "--heads", "12", "--mode", "corr"]
# (context, query rows): a whole prefill, and the last rows of a longer context.
BLOCK_SHAPES = [("1100", "1100"), ("2048", "2048"), ("4100", "1100"), ("16384", "4096")]

ENTRIES = [
    Entry(
        name="qsa.decode",
        group="qsa",
        module="benchmarks.benchmark_qsa",
        tiers={
            # TP2 (12/1 heads): stage 3 indexer scoring + stage 4 attention; 4 cases.
            "smoke": [["--stage", "all", "--tp", "2", "--batches", "1", "32",
                       "--ctx", "4096"]],
            # One process per context length bounds the CPU-side input generation.
            "full": [["--stage", "all", "--tp", "1", "2", "4", "--batches", "1", "8", "32",
                      "128", "--ctx", ctx] for ctx in ("1500", "4096", "8192")],
        },
        timeout_s=3600,
    ),
    Entry(
        name="qsa.prepare",
        group="qsa",
        module="benchmarks.benchmark_qsa_prepare",
        tiers={
            # Qwen3.8 TP2 decode (B10, q4, 32K context) and 32K mrope prefill; 1 case each.
            "smoke": [["--case", "qwen38_tp2_decode_b10_q4_ctx32k"],
                      ["--case", "qwen38_tp2_prefill_32k"]],
            "full": [["--case", "all"]],
        },
    ),
    Entry(
        name="qsa.prefill",
        group="qsa",
        module="benchmarks.bench_qsa_prefill",
        tiers={
            # Qwen3.8 TP4 heads (6/1), whole 4K prefill, page 832; 1 case.
            "smoke": [["--ctx", "4096"]],
            "full": [["--ctx", ctx, "--mode", mode]
                     for ctx in ("1024", "4096", "8192", "16384", "32768")
                     for mode in ("random", "corr")]
                    + [["--ctx", "8192", "--heads", h] for h in ("3", "12")],
        },
        timeout_s=3600,
    ),
    Entry(
        name="qsa.prefill_blocks",
        group="qsa",
        module="benchmarks.bench_qsa_prefill",
        tiers={
            # TP2 heads (12/1), correlated selections, blocks entry point: 1100
            # rows from position 0 (every row selects all its blocks) and 1100
            # rows behind 3000 tokens of context (every row selects 512).
            "smoke": [
                [*BLOCKS_ARGS, "--ctx", "1100"],
                [*BLOCKS_ARGS, "--ctx", "4100", "--query-len", "1100"],
            ],
            "full": [
                ["--blocks", "--heads", h, "--mode", m, "--ctx", c, "--query-len", q]
                for h in ("3", "6", "12")
                for m in ("random", "corr")
                for c, q in BLOCK_SHAPES
            ],
        },
        timeout_s=3600,
    ),
]
