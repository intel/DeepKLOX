# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Norm: fused RMS / layer norm, RoPE and quantization kernels."""

from ..entry import Entry

_MODULE = "benchmarks.benchmark_norm"
_TOKENS = "1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384"
_WAN_TOKENS = "1,128,1024,7176,9450,16384"  # 7176 = 57408 / 8 SP ranks


def _entry(op, smoke, full, **kw):
    return Entry(
        name=f"norm.{op}",
        group="norm",
        module=_MODULE,
        tiers={"smoke": [["--op", op, *a] for a in smoke],
               "full": [["--op", op, *a] for a in full]},
        **kw,
    )


ENTRIES = [
    # Defaults: tokens 1,128,4096 at DeepSeek V3 hidden 7168 (3 cases).
    _entry("add_rms_norm_quant", [[]],
           [["--tokens", _TOKENS, "--hidden", h] for h in ("2048", "4096", "5120", "6144", "7168", "8192")]
           + [["--tokens", _TOKENS, "--hidden", "7168", "--out-dtype", "int8"]]),
    # Wan 5120: tokens 1 and 7176 (2 cases). Xe3P only.
    _entry("layer_norm_quant", [[]],
           [["--tokens", _WAN_TOKENS, "--hidden", h] for h in ("2048", "3072", "5120", "8192")]
           + [["--tokens", _WAN_TOKENS, "--hidden", "5120", "--dtype", d] for d in ("fp16", "fp32")]),
    # Wan 40 heads, tokens 7176, bf16 / mxfp4 / fp8_mixed (3 cases). Xe3P only.
    _entry("rope_quant", [["--precision", "bf16,mxfp4,fp8_mixed"]],
           [["--tokens", _WAN_TOKENS, "--heads", h, "--precision", "bf16,mxfp4,fp8_mixed"]
            for h in ("16", "24", "40", "64")]),
    # Qwen3 64 q / 4 kv heads, tokens 1,128,4096 (3 cases).
    _entry("head_rms_norm", [[]],
           [["--tokens", _TOKENS, "--q-heads", q, "--kv-heads", kv]
            for q, kv in (("32", "4"), ("64", "4"), ("96", "8"))]),
    # 128 heads x 96 (3 cases) and 64 heads x 8 (1 case).
    _entry("head_rms_norm_quant",
           [["--head-num", "128", "--head-dim", "96"],
            ["--head-num", "64", "--head-dim", "8", "--tokens", "128"]],
           [["--tokens", _TOKENS, "--head-num", n, "--head-dim", d, "--out-dtype", o]
            for n, d, o in (("128", "96", "fp8"), ("128", "96", "int8"),
                            ("64", "8", "fp8"), ("256", "8", "fp8"))]),
    _entry("qk_rms_norm", [[]],
           [["--tokens", _TOKENS, "--q-heads", q, "--kv-heads", kv]
            for q, kv in (("32", "4"), ("64", "4"))]),
    # 4 hyper-connection groups x 4096, full per-group weights (3 cases).
    _entry("grouped_rmsnorm", [[]],
           [["--tokens", _TOKENS, "--hidden", h, *w]
            for h in ("4096", "7168") for w in ([], ["--shared-weight"])]),
]
