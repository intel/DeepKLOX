# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Measure MegaMOE decode with expert bias and GPT-OSS SwiGLU.

Compare the base kernel, expert bias with standard SwiGLU, and expert bias
with GPT-OSS SwiGLU on identical inputs. GPT-OSS 20b and 120b use 32 and
128 experts respectively, hidden and intermediate sizes of 2880, and top-k 4.
Weights are synthetic MXFP4 with e8m0 scales and the default timer is the profiler.

    python -P -m benchmarks.benchmark_megamoe_gptoss_bias --experts 32,128 --tokens 1,4,8,16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

try:
    from benchmarks.kernel_bench_common import Case, add_args, need, run_all
except ModuleNotFoundError:
    from kernel_bench_common import Case, add_args, need, run_all

from deepklox import _C

H = INTERMEDIATE = 2880  # GPT-OSS 20b / 120b: hidden = intermediate
K = 4  # top-k
LIMIT = 7.0  # GPT-OSS's gate/up SwiGLU clamp
_CACHE = {}  # last weight set per expert count


def weights(dev, e):
    key = (dev, e)
    if _CACHE.get("key") != key:
        from deepklox import prepack_moe_weights_xe3

        _CACHE.clear()
        gen = torch.Generator(device=dev).manual_seed(1234)

        def r(shape, lo, hi):
            return torch.randint(
                lo, hi, shape, dtype=torch.uint8, device=dev, generator=gen
            )

        w13, s13 = (
            r((e, 2 * INTERMEDIATE, H // 2), 0, 256),
            r((e, 2 * INTERMEDIATE, H // 32), 118, 126),
        )
        w2, s2 = (
            r((e, H, INTERMEDIATE // 2), 0, 256),
            r((e, H, INTERMEDIATE // 32), 120, 128),
        )
        _CACHE.update(
            key=key,
            packed=(prepack_moe_weights_xe3(w13), prepack_moe_weights_xe3(w2)),
            s13=s13,
            s2=s2,
        )
    return _CACHE["packed"], _CACHE["s13"], _CACHE["s2"]


def gptoss_case(args, e, m, mode):
    def build():
        import deepklox

        need(_C, "megamoe_decode")
        dev = args.device
        (p13, p2), s13, s2 = weights(dev, e)
        gen = torch.Generator(device=dev).manual_seed(1000 + m)
        x = (torch.randn(m, H, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
        ids = torch.stack(
            [torch.randperm(e, device=dev, generator=gen)[:K] for _ in range(m)]
        ).int()
        wts = torch.rand(m, K, device=dev, generator=gen)
        ws = deepklox.megamoe_workspace(dev, H)
        out = torch.empty_like(x)
        kw = dict(
            topk_ids=ids,
            topk_weights=wts,
            swiglu_limit=LIMIT,
            out=out,
        )
        if mode != "base":
            kw["bias13"] = (
                torch.randn(e, 2 * INTERMEDIATE, device=dev, generator=gen) * 0.1
            ).float()
            kw["bias2"] = (torch.randn(e, H, device=dev, generator=gen) * 0.1).float()
            kw["is_per_expert"] = mode == "gptoss"

        def fn():
            deepklox.megamoe_decode(x, p13, s13, p2, s2, ws, **kw)

        active = ids.unique().numel()
        nbytes = active * (
            2 * INTERMEDIATE * (H // 2 + H // 32)
            + H * (INTERMEDIATE // 2 + INTERMEDIATE // 32)
        )
        return fn, None, nbytes

    return f"megamoe_gptoss_bias/{mode}_M{m}_E{e}_H{H}_I{INTERMEDIATE}_k{K}", build


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--experts", default="32,128", help="E values, e.g. 32,128")
    p.add_argument("--tokens", default="1,4,8,16", help="M values, each <= 16")
    add_args(p, warmup=10, iters=30)
    args = p.parse_args()
    cases = []
    for e in (int(v) for v in args.experts.split(",")):
        for m in (int(v) for v in args.tokens.split(",")):
            for mode in ("base", "biased", "gptoss"):
                name, build = gptoss_case(args, e, m, mode)
                cases.append(Case(name, build))
    run_all(cases, args)


if __name__ == "__main__":
    main()
