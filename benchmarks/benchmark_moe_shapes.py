# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Time deepklox.moe_gemm on the MoE layer shapes of served models.

The rows are benchmarks/moe_model_shapes.py's (the shapes of vLLM-xpu-kernels'
benchmark/benchmark_moe.py). Each row is timed by the MoE kernels' device span (torch.profiler)
after a clean L2 sweep, median of --iters; --check compares one launch with the
reference first. -o writes {"meta", "records"}, one record per row with key,
recipe, tokens, rows, n, k, num_experts and lat_us, for an A/B of two builds:

    python benchmarks/benchmark_moe_shapes.py --tier decode -o base.json
"""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import moe_model_shapes as shapes  # noqa: E402
from utils import add_bench_args, bench_gpu_time, bench_kwargs  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_moe_gemm", _HERE / "benchmark_moe_gemm.py"
)
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--recipes",
        nargs="+",
        choices=sorted(shapes.RECIPE_DTYPES),
        help="default: all",
    )
    p.add_argument("--tier", choices=sorted(shapes.TIERS), default="all")
    p.add_argument("--proj", nargs="+", choices=("w13", "w2"), help="default: both")
    p.add_argument(
        "--regime",
        nargs="+",
        choices=("decode", "prefill", "mixed"),
        help="default: all",
    )
    p.add_argument(
        "--only-keys",
        nargs="+",
        metavar="KEY",
        help="rows by key or by a file of keys (the filters above still apply)",
    )
    p.add_argument(
        "--test-rows",
        choices=("full", "ci"),
        help="only the rows the test runs at this scope",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="compare each row with the reference before timing",
    )
    p.add_argument(
        "--list", action="store_true", help="print the selected keys and exit"
    )
    p.add_argument("-o", "--output", help="JSON file of the records")
    add_bench_args(p, warmup=10, iters=50)
    p.set_defaults(l2_flush="clean", timer="profiler")
    return p.parse_args()


def select(args):
    rows = shapes.rows(args.recipes, args.tier, args.proj, args.regime)
    keep = None  # None: no filter; an empty set (disjoint filters, an empty file) keeps no row
    if args.only_keys:
        keep = set()
        for value in args.only_keys:  # a key, or a file of keys, one per line
            path = Path(value)
            keep |= set(path.read_text().split()) if path.is_file() else {value}
    if args.test_rows:
        test = set(shapes.CI_KEYS if args.test_rows == "ci" else shapes.TEST_KEYS)
        keep = test if keep is None else keep & test
    if keep is not None:
        rows = [row for row in rows if row.key in keep]
    return rows


def run_row(row, args, torch, deepklox, pack_scales, prepack_weights):
    """lat_us of one row (median of the timed calls)."""
    case = bm.make_case(
        {
            "dtype": row.dtype,
            "bm_name": row.name,
            "m": row.workload.tokens,
            "n": row.n,
            "k": row.k,
            "m_per_expert": row.counts(),
            "verify": "device" if args.check else "none",
        }
    )
    if case.skip:
        raise ValueError(case.skip)
    torch.xpu.synchronize()
    torch.xpu.empty_cache()  # drop the previous row's buffers before this one allocates
    torch.manual_seed(0)
    a, weights, scales, out, reference = bm.prepare_case(
        case, torch, pack_scales, prepack_weights, args.check
    )
    runner = bm.MoeGemmRunner(
        torch, deepklox, case, a, weights, scales, out, num_tokens=row.workload.tokens
    )
    if reference is not None:
        bm.check_against_reference(runner, out, reference, torch)
    names = {"kernel_names": bm.MOE_KERNEL_NAMES} if args.timer == "profiler" else {}
    times_ms = bench_gpu_time(runner.call(), **bench_kwargs(args, **names))
    return statistics.median(times_ms) * 1e3


def main():
    args = parse_args()
    rows = select(args)
    if args.list:
        print("\n".join(row.key for row in rows))
        return 0
    import torch
    import deepklox
    from deepklox.moe_scales import pack_moe_scales_xe3 as pack_scales
    from deepklox.moe_weights import prepack_moe_weights_xe3 as prepack_weights

    if not (torch.xpu.is_available() and deepklox._C.is_xe3p()):
        raise SystemExit("deepklox.moe_gemm runs on CRI (Xe3P) only")
    records, failed = [], 0
    print(f"{len(rows)} rows")
    for i, row in enumerate(rows):
        rec = {
            "key": row.key,
            "name": row.name,
            "recipe": row.recipe,
            "dtype": row.dtype,
            "proj": row.proj,
            "n": row.n,
            "k": row.k,
            "num_experts": row.experts,
            "topk": row.topk,
            "tp": row.tp,
            "ep": row.ep,
            "workload": row.workload.label,
            "regime": row.workload.regime,
            "tokens": row.workload.tokens,
            "rows": row.rows,
        }
        try:
            rec["lat_us"] = run_row(
                row, args, torch, deepklox, pack_scales, prepack_weights
            )
            rec["tflops"] = 2.0 * row.rows * row.n * row.k / (rec["lat_us"] * 1e6)
            print(
                f"[{i + 1}/{len(rows)}] {row.name}  {rec['lat_us']:.2f} us", flush=True
            )
        except Exception as exc:  # one failing row must not drop the rest
            failed += 1
            rec["lat_us"], rec["error"] = None, f"{type(exc).__name__}: {exc}"[:500]
            print(
                f"[{i + 1}/{len(rows)}] {row.name}  FAILED {rec['error']}", flush=True
            )
        records.append(rec)
    if args.output:
        meta = {
            "deepklox": deepklox.__file__,
            "warmup": args.warmup,
            "iters": args.iters,
            "timer": args.timer,
            "l2": "hot" if args.hot_l2 else args.l2_flush,
            "check": args.check,
        }
        Path(args.output).write_text(
            json.dumps({"meta": meta, "records": records}, indent=1)
        )
    print(f"{len(records) - failed} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
