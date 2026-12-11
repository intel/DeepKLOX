# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Muse Spark Open expert decode, using checkpoint MXFP4 weights.

H=4096, I=4096, E=256 and top-8 are checkpoint dimensions. ``--expert-tp``
scopes the local I; ``--tokens`` is the runtime decode batch, not request
length. Random/hot routing exercises different expert reuse and group tails.
The default measures the per-pair MegaMOE op. ``--backend megamoe`` includes
SGLang's production post-expert finalize; ``--backend sglang`` measures the
production grouped-GEMM wrapper with that same finalize. Neither includes
router/projections or expert-TP/EP communication.
Pair bandwidth counts each distinct expert's packed weights and scales once,
plus BF16 input/output; repeated reads and scratch traffic are excluded.

    python -m benchmarks.benchmark_megamoe_muse_spark --expert-tp 4 --tokens 1,8,16
"""

import argparse
import inspect

import torch

import deepklox
from benchmarks.kernel_bench_common import Case, add_args, int_list, run_all
from benchmarks.megamoe_muse_reference import (
    BLOCK,
    MUSE_E,
    MUSE_HE,
    MUSE_I,
    MUSE_POST_NORM_EPS,
    MUSE_TOPK,
    PAIR_TOL,
    check_pair_rows,
    expert_pair_rows,
    finalize,
    inputs,
    layer,
    pair_index,
    rel,
)

_CACHE = {}


def muse_case(args, tp, m, routing):
    h, i, e, topk = MUSE_HE, MUSE_I // tp, MUSE_E, MUSE_TOPK

    def build():
        if (
            args.backend != "sglang"
            and "pair_out" not in inspect.signature(deepklox.megamoe_decode).parameters
        ):
            raise NotImplementedError("this build has no MegaMOE pair output")
        key = (args.device, tp)
        if _CACHE.get("key") != key:
            _CACHE.clear()
            cpu = layer(e, h, i, seed=2026)
            gpu = {n: cpu[n].to(args.device) for n in ("w13", "w2", "gain")}
            for n in ("s13", "s2"):
                gpu[n] = (
                    cpu[n].transpose(1, 2).contiguous().transpose(1, 2).to(args.device)
                )
            _CACHE.update(key=key, cpu=cpu, gpu=gpu)
        cpu, gpu = _CACHE["cpu"], _CACHE["gpu"]
        cpu["gen"].manual_seed(args.routing_seed + 31 * m + tp)
        x, w, ids = inputs(m, e, h, topk, cpu, routing)
        xd, wd, idd = (t.to(args.device) for t in (x, w, ids))
        ws = deepklox.megamoe_workspace(args.device, h, pair_topk=topk)
        pairs = torch.empty(m, topk, h, device=args.device, dtype=torch.bfloat16)
        output = torch.empty(m, h, device=args.device, dtype=torch.bfloat16)
        if args.backend != "pair":
            from sglang.srt.xpu_muse_spark.fused_ops import (
                XpuFusedPostExpertNormWeightedSum,
            )
            from sglang.srt.xpu_muse_spark.mxfp4_w4a4_moe import (
                cutlass_moe_mxfp4_w4a4_xpu,
            )

            finish = XpuFusedPostExpertNormWeightedSum(
                topk, h, eps=MUSE_POST_NORM_EPS, weight_first=True
            ).forward
            idx = pair_index(ids).to(args.device)

        def fn():
            nonlocal output
            if args.backend == "sglang":
                output = cutlass_moe_mxfp4_w4a4_xpu(
                    hidden_states=xd,
                    w13_weight=gpu["w13"],
                    w13_weight_scale=gpu["s13"],
                    w2_weight=gpu["w2"],
                    w2_weight_scale=gpu["s2"],
                    topk_weights=wd,
                    topk_ids=idd,
                    routed_scaling_factor=None,
                    finalize_op=finish,
                    finalize_norm_weight=gpu["gain"],
                )
                return
            deepklox.megamoe_decode(
                xd,
                gpu["w13"],
                gpu["s13"],
                gpu["w2"],
                gpu["s2"],
                ws,
                topk_ids=idd,
                topk_weights=wd,
                pair_out=pairs,
            )
            if args.backend == "megamoe":
                finish(
                    gemm2_output=pairs.view(-1, h),
                    expert_weights=wd,
                    expanded_idx_to_permuted_idx=idx,
                    rms_norm_weight=gpu["gain"],
                    output=output,
                )

        def check():
            ref = expert_pair_rows(x, ids, cpu["w13"], cpu["s13"], cpu["w2"], cpu["s2"])
            if args.backend == "pair":
                check_pair_rows(pairs.cpu(), ref, ids)
            else:
                ref = finalize(ref.view(-1, h), w, pair_index(ids), cpu["gain"])
                error = rel(output.cpu(), ref)
                assert error < PAIR_TOL, (
                    f"post-expert output relative error {error:.3e}"
                )

        # Compulsory expert weight/scale reads, BF16 input and pair output.
        active_experts = ids[ids >= 0].unique().numel()
        nbytes = active_experts * 3 * h * i * (BLOCK + 2) // (2 * BLOCK)
        nbytes += 2 * m * h + 2 * m * topk * h
        return fn, check, nbytes if args.backend == "pair" else 0

    return Case(
        f"muse_{args.backend}/tp{tp}_M{m}_H{h}_I{i}_E{e}_k{topk}_{routing}",
        build,
        needs_xe3p=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    parser.add_argument("--tokens", default="1,4,8,9,16")
    parser.add_argument("--expert-tp", default="4")
    parser.add_argument("--routing", choices=("random", "hot", "both"), default="both")
    parser.add_argument("--routing-seed", type=int, default=2026)
    parser.add_argument(
        "--backend", choices=("pair", "megamoe", "sglang"), default="pair"
    )
    args = parser.parse_args()
    tokens, tps = int_list(args.tokens), int_list(args.expert_tp)
    if not tokens or any(m < 1 or m > 16 for m in tokens):
        parser.error("--tokens must be in 1..16")
    if not tps or any(tp not in (1, 2, 4, 8) for tp in tps):
        parser.error("--expert-tp must be 1,2,4,8")
    routing = ("random", "hot") if args.routing == "both" else (args.routing,)
    run_all(
        [muse_case(args, tp, m, r) for tp in tps for r in routing for m in tokens],
        args,
    )


if __name__ == "__main__":
    main()
