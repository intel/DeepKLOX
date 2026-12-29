# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Hyper-connection family: hc / ple, mhc and ihc."""

from ..entry import Entry

_HC = "benchmarks.benchmark_hc"
_UP = "benchmarks.benchmark_hc_up_gate_mix"
_PLE = "benchmarks.benchmark_hc_ple_mqa"
_MHC = "benchmarks.benchmark_mhc"
_IHC = "benchmarks.benchmark_ihc"
_HC_DOWN = "benchmarks.benchmark_hc_combine_down"

def _s(xs):
    return [str(x) for x in xs]


# BENCH_CASES token counts of benchmark_mhc.py, and the extra small-batch
# counts of benchmark_mhc_pre_stage1.sh (hidden 4096).
_MHC_TOKENS = _s([1, 2, 4, 8, 16, 32, 128, 256, 875, 1024, 2048, 3500, 4096,
                  8192, 16384])
_MHC_TOKENS_4096 = _s(sorted({1, 2, 4, 8, 16, 32, 64, 96, 127, 128, 256, 875,
                              1024, 2048, 3500, 4096, 8192, 16384}))
_MHC_HIDDEN = ("4096", "5120", "7168")
_MHC_SMOKE = ["--num-tokens", "1", "128", "4096", "--hidden-size", "4096"]
# Flag sets of mhc_pre / mhc_fused_post_pre.
_MHC_VARIANTS = ([], ["--fuse-norm"], ["--delayed"], ["--delayed", "--fuse-norm"])


def _mhc_sweep(op, variants=((),), extra=()):
    inv = []
    for h in _MHC_HIDDEN:
        toks = _MHC_TOKENS_4096 if h == "4096" else _MHC_TOKENS
        for v in variants:
            inv.append(["--op", op, *extra, *v, "--num-tokens", *toks,
                        "--hidden-size", h])
    return inv


_IHC_TOKENS = ("1", "128", "4096")
_IHC_NO_REF = ["--ref-iters", "0"]


def _ihc_smoke(*ops):
    return [["--op", op, "--tokens", *_IHC_TOKENS, "--hidden", "6144", *_IHC_NO_REF]
            for op in ops]


def _ihc_full(*ops):
    return [["--op", op, "--hidden", h, *_IHC_NO_REF]
            for op in ops for h in ("4096", "6144")]


ENTRIES = [
    # Device kernel time per op at the Qwen3.8-Flash-Next TP4 HC width.
    Entry(
        name="hc.ops_device",
        group="hc",
        module=_HC,
        tiers={
            "smoke": [["--tokens", "4096", "1"]],
            "full": [["--tokens", *_s([1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
                                       1024, 2048, 4096, 8192, 16384])]],
        },
    ),
    # Both hc_up_gate_mix instances (Qwen3.8-Flash-Next and Qwen4 shapes).
    Entry(
        name="hc.up_gate_mix",
        group="hc",
        module=_UP,
        tiers={
            "smoke": [["--tokens", "1", "4096", "32768"]],
            "full": [["--tokens", *_s([1, 16, 128, 512, 1000, 2048, 4096, 8192,
                                       16384, 32768, 65536])]],
        },
    ),
    # Prefill HC combine + rstd + per-stream down GEMM at Qwen4 and Qwen3.8 shapes.
    Entry(
        name="hc.combine_down",
        group="hc",
        module=_HC_DOWN,
        tiers={
            "smoke": [
                ["--tokens", "4096"],
                ["--tokens", "4096", "--hidden", "2560", "--cols", "336"],
            ],
            "full": [
                ["--tokens", *_s([128, 1024, 4096, 8192, 16384])],
                ["--tokens", *_s([1024, 8192]), "--block-output2"],
                ["--tokens", *_s([128, 1024, 4096, 8192, 16384]),
                 "--hidden", "2560", "--cols", "336"],
                ["--tokens", *_s([1024, 8192, 16384]),
                 "--hidden", "2560", "--cols", "336", "--block-output2"],
            ],
        },
    ),
    Entry(
        name="ple.gate",
        group="ple",
        module=_PLE,
        tiers={
            "smoke": [["--ops", "ple_gate", "--tokens", "1", "32"]],
            "full": [["--ops", "ple_gate", "--tokens",
                      *_s([1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 4096])]],
        },
    ),
    Entry(
        name="mhc.pre",
        group="mhc",
        module=_MHC,
        tiers={
            "smoke": [["--op", "mhc_pre", *_MHC_SMOKE],
                      ["--op", "mhc_pre", "--delayed", "--fuse-norm", *_MHC_SMOKE]],
            "full": _mhc_sweep("mhc_pre", _MHC_VARIANTS),
        },
    ),
    Entry(
        name="mhc.pre_gemm",
        group="mhc",
        module=_MHC,
        tiers={
            "smoke": [["--op", "mhc_pre_gemm", "--n-splits", "8", *_MHC_SMOKE]],
            "full": [inv for algo in ("bf16x2", "tf32") for s in ("8", "16")
                     for inv in _mhc_sweep("mhc_pre_gemm",
                                           extra=["--algo", algo, "--n-splits", s])],
        },
    ),
    Entry(
        name="mhc.post",
        group="mhc",
        module=_MHC,
        tiers={
            "smoke": [["--op", "mhc_post", *_MHC_SMOKE]],
            "full": _mhc_sweep("mhc_post"),
        },
    ),
    Entry(
        name="mhc.hc_head",
        group="mhc",
        module=_MHC,
        tiers={
            "smoke": [["--op", "hc_head_fused", *_MHC_SMOKE]],
            "full": _mhc_sweep("hc_head_fused"),
        },
    ),
    # Folds benchmark_mhc_pre_stage1.sh (fused_post_pre, hidden 4096, its token
    # list, +/- --delayed, +/- --fuse-norm); the harness's device sum equals
    # the script's total_ns.
    Entry(
        name="mhc.fused_post_pre",
        group="mhc",
        module=_MHC,
        tiers={
            "smoke": [["--op", "mhc_fused_post_pre", *_MHC_SMOKE],
                      ["--op", "mhc_fused_post_pre", "--delayed", "--fuse-norm",
                       *_MHC_SMOKE]],
            "full": _mhc_sweep("mhc_fused_post_pre", _MHC_VARIANTS),
        },
    ),
    Entry(
        name="ihc.pre",
        group="ihc",
        module=_IHC,
        tiers={
            "smoke": _ihc_smoke("ihc_pre", "ihc_pre_rmsnorm"),
            "full": _ihc_full("ihc_pre", "ihc_pre_rmsnorm"),
        },
    ),
    Entry(
        name="ihc.post",
        group="ihc",
        module=_IHC,
        tiers={
            "smoke": _ihc_smoke("ihc_post"),
            "full": _ihc_full("ihc_post"),
        },
    ),
    Entry(
        name="ihc.head",
        group="ihc",
        module=_IHC,
        tiers={
            "smoke": _ihc_smoke("ihc_head"),
            "full": _ihc_full("ihc_head"),
        },
    ),
    Entry(
        name="ihc.fused_post_pre",
        group="ihc",
        module=_IHC,
        tiers={
            "smoke": _ihc_smoke("ihc_fused_post_pre", "ihc_fused_post_pre_rmsnorm"),
            "full": _ihc_full("ihc_fused_post_pre", "ihc_fused_post_pre_rmsnorm"),
        },
    ),
]
