# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA (Qwen sparse attention): indexer scoring, sparse paged attention, prepare, prefill."""

from ..entry import Entry

SPARSE_ARGS = ["--stage", "sparse"]
BLOCKS_ARGS = [*SPARSE_ARGS, "--blocks", "--heads", "12", "--mode", "corr"]
# (context, query rows): a whole prefill, and the last rows of a longer context.
BLOCK_SHAPES = [("1100", "1100"), ("2048", "2048"), ("4100", "1100"), ("16384", "4096")]
TP2_SERVING_ARGS = [*SPARSE_ARGS, "--heads", "12", "--page-size", "1664"]

ENTRIES = [
    Entry(
        name="qsa.decode",
        group="qsa",
        module="benchmarks.benchmark_qsa",
        tiers={
            # TP2 (12/1 heads): stage 3 indexer scoring + stage 4 attention; 4 cases.
            # Use XPUGraph replay (with cold-L2 input rotation) to avoid host launch jitter.
            "smoke": [["--stage", "all", "--tp", "2", "--batches", "1", "32",
                       "--ctx", "4096", "--timer", "graph"]],
            # One process per context length bounds the CPU-side input generation.
            "full": [["--stage", "all", "--tp", "1", "2", "4", "--batches", "1", "8", "32",
                      "128", "--ctx", ctx, "--timer", "graph"]
                     for ctx in ("1500", "4096", "8192")],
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
        module="benchmarks.benchmark_qsa",
        tiers={
            # Qwen3.8 TP4 heads (6/1), whole 4K prefill, page 832; 1 case.
            "smoke": [[*SPARSE_ARGS, "--ctx", "4096"]],
            "full": [[*SPARSE_ARGS, "--ctx", ctx, "--mode", mode]
                     for ctx in ("1024", "4096", "8192", "16384", "32768")
                     for mode in ("random", "corr")]
                    + [[*SPARSE_ARGS, "--ctx", "8192", "--heads", h] for h in ("3", "12")],
        },
        timeout_s=3600,
    ),
    Entry(
        name="qsa.prefill_blocks",
        group="qsa",
        module="benchmarks.benchmark_qsa",
        tiers={
            # TP2 heads (12/1), correlated selections, blocks entry point: 1100
            # rows from position 0 (every row selects all its blocks) and 1100
            # rows behind 3000 tokens of context (every row selects 512).
            "smoke": [
                [*BLOCKS_ARGS, "--ctx", "1100"],
                [*BLOCKS_ARGS, "--ctx", "4100", "--query-len", "1100"],
            ],
            "full": [
                [*SPARSE_ARGS, "--blocks", "--heads", h, "--mode", m, "--ctx", c, "--query-len", q]
                for h in ("3", "6", "12")
                for m in ("random", "corr")
                for c, q in BLOCK_SHAPES
            ],
        },
        timeout_s=3600,
    ),
    Entry(
        name="qsa.sparse_attn_prefill",
        group="qsa",
        module="benchmarks.benchmark_qsa",
        tiers={
            # Qwen3.8 TP2 (12/1 heads, D=256, page=1664): 32K & 100K prefill in bf16/fp8/fp8_kv.
            "smoke": [[*TP2_SERVING_ARGS, "--ctx", "32768", "102400",
                       "--dtype", "bf16", "fp8", "fp8_kv"]],
            "full": [[*SPARSE_ARGS, "--heads", h, "--page-size", "1664",
                      "--ctx", "32768", "102400", "--dtype", "bf16", "fp8", "fp8_kv"]
                     for h in ("6", "12")],
        },
        timeout_s=3600,
    ),
    Entry(
        name="qsa.sparse_attn_decode",
        group="qsa",
        module="benchmarks.benchmark_qsa",
        tiers={
            # Qwen3.8 TP2 (12/1 heads, D=256, page=1664, B=10, q_len=4): 32K & 100K decode.
            "smoke": [[*TP2_SERVING_ARGS, "--num-reqs", "10", "--query-len", "4",
                       "--ctx", "32768", "102400", "--dtype", "bf16", "fp8_kv",
                       "--timer", "graph"]],
            "full": [[*SPARSE_ARGS, "--heads", h, "--page-size", "1664",
                      "--num-reqs", "10", "--query-len", "4",
                      "--ctx", "32768", "102400", "--dtype", "bf16", "fp8_kv", "fp8",
                      "--timer", "graph"]
                     for h in ("6", "12")],
        },
        timeout_s=3600,
    ),
]
