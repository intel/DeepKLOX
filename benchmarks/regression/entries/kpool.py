# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""kpool: GLM-5.3 indexer key-pooling kernels."""

from ..entry import Entry

_MODULE = "benchmarks.benchmark_kpool"
_N = "1,4,16,64,256,1024,4096,16384"


def _entry(op, smoke, full):
    return Entry(
        name=f"kpool.{op}",
        group="kpool",
        module=_MODULE,
        tiers={"smoke": [["--op", op, *a] for a in smoke],
               "full": [["--op", op, *a] for a in full]},
    )


_POOLS = ("4", "16")

ENTRIES = [
    _entry("fwht_quant", [[]], [["--rows", "1,16,64,256,1024,4096,16384,65536,262144"]]),
    # Pool 4 and 16, 64 and 2048 pools (4 cases).
    _entry("compress", [[]], [["--pools", _N, "--pool-size", p] for p in _POOLS]),
    # Pool 4 and 16, 8192 tokens (2 cases).
    _entry("compress_prefill", [[]],
           [["--tokens", "512,2048,8192,32768,65536", "--pool-size", p] for p in _POOLS]),
    # 1 and 8 requests of 4096 tokens, pool 4 (2 cases).
    _entry("seed_tail", [[]],
           [["--requests", "1,4,16,64", "--seq-len", "1024,8192", "--pool-size", p] for p in _POOLS]),
    # Batch 64 and 256, pool 4, every request completes a pool (2 cases).
    _entry("decode_update", [[]],
           [["--batch", "1,8,32,64,128,256,512,1024", "--next-n", "1,2,4", "--pool-size", p,
             "--complete-frac", f] for p in _POOLS for f in ("1.0", "0.25")]),
    _entry("expand", [[]], [["--rows", "1,8,64,512,4096,16384", "--pool-size", p] for p in _POOLS]),
]
