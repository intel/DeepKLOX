# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Paged MHA decode: flash_attn_with_kvcache, bf16 and full FP8."""

from ..entry import Entry

_MODULE = "benchmarks.benchmark_flash_mha_decode"
# (Hq, Hkv) per rank: Qwen3 30B-A3B tp1 / Hy3 tp2, Hy3 tp4, Hy3 tp1. head_dim 128.
_HEADS = (("32", "4"), ("16", "2"), ("64", "8"))
# Xe3P paged KV needs the KV tile size (bf16 128, fp8 256) times a power of two.
_PAGE = ["--page-size", "256"]
_SMOKE_WARMUP = ["--warmup", "25"]


def _full(dtype):
    return [["--dtype", dtype, "--batch", "1,4,16,64,256", "--kv-len", "4096,8192,16384,32768",
             "--num-q-heads", hq, "--num-kv-heads", hkv, *_PAGE] for hq, hkv in _HEADS]


ENTRIES = [
    Entry(
        name="mha_decode.bf16",
        group="mha_decode",
        module=_MODULE,
        tiers={
            "smoke": [["--dtype", "bfloat16", "--batch", "1,32", "--kv-len", "4096,32768", *_PAGE,
                       *_SMOKE_WARMUP]],
            "full": _full("bfloat16"),
        },
        timeout_s=1800,
    ),
    Entry(
        name="mha_decode.fp8",
        group="mha_decode",
        module=_MODULE,
        tiers={
            "smoke": [["--dtype", "fp8", "--batch", "1,32", "--kv-len", "4096,32768", *_PAGE,
                       *_SMOKE_WARMUP]],
            "full": _full("fp8"),
        },
        timeout_s=1800,
    ),
]
