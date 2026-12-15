# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark swiglu_dynamic_quant (fused SwiGLU + smooth scale + per-token quant).

Inputs and the torch reference follow tests/test_swiglu_dynamic_quant.py.
``shared`` has one smooth vector, ``moe`` one per expert (the MoE dispatch
buffer, rows already in scatter order). Hidden sizes are expert intermediate
widths: DeepSeek V3 2048, Qwen3-235B 1536, Qwen3-30B 768, dense FFN 4096+.

  python benchmarks/benchmark_activation.py
  python benchmarks/benchmark_activation.py --op moe --rows 1,64,4096 --hidden 2048
  python -m benchmarks.benchmark_activation --op shared --out-dtype int8
"""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

try:
    from benchmarks import kernel_bench_common as kb
except ModuleNotFoundError:
    import kernel_bench_common as kb

QUANT_MAX = {torch.float8_e4m3fn: 448.0, torch.int8: 127.0}
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16,
          "fp8": torch.float8_e4m3fn, "int8": torch.int8}

# Served set: (op, rows, hidden). Rows are tokens x top-k routed to the rank.
DEFAULT = [("moe", 8192, 2048), ("moe", 64, 2048), ("shared", 128, 4096)]


def reference(tokens, smooth_rows, quant_max):
    gate, up = tokens.float().chunk(2, dim=-1)
    smoothed = F.silu(gate) * up * smooth_rows
    scale = smoothed.abs().amax(dim=-1) / quant_max
    return smoothed, torch.where(scale == 0, torch.ones_like(scale), scale)


def make_case(op, in_dtype, out_dtype, rows, hidden, num_experts):
    name = (f"swiglu/{op}/{_n(in_dtype)}-{_n(out_dtype)}/R{rows}_H{hidden}"
            + (f"_E{num_experts}" if op == "moe" else ""))

    def build():
        from deepklox import swiglu_dynamic_quant

        torch.manual_seed(0)
        tokens = torch.randn(rows, 2 * hidden, dtype=in_dtype, device="xpu")
        if op == "moe":
            smooth = torch.rand(num_experts, hidden, dtype=torch.float32, device="xpu") + 0.5
            ids = torch.randint(0, num_experts, (rows,), dtype=torch.int32, device="xpu")
        else:
            smooth = torch.rand(hidden, dtype=torch.float32, device="xpu") + 0.5
            ids = None
        q = torch.empty(rows, hidden, dtype=out_dtype, device="xpu")
        s = torch.empty(rows, dtype=torch.float32, device="xpu")

        def fn():
            swiglu_dynamic_quant(tokens, smooth, ids, quant_tokens=q, per_token_scale=s)

        def check():
            qq, ss = swiglu_dynamic_quant(tokens, smooth, ids, out_dtype=out_dtype)
            rows_smooth = smooth[ids.long()] if ids is not None else smooth
            ref, ref_s = reference(tokens, rows_smooth, QUANT_MAX[out_dtype])
            kb.dequant_check(qq, ss, ref, ref_s, "swiglu")

        nbytes = tokens.numel() * tokens.element_size() + q.numel() * q.element_size() + rows * 4
        return fn, check, nbytes

    return kb.Case(name, build)


def _n(dtype):
    return next(k for k, v in DTYPES.items() if v == dtype)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--op", choices=["shared", "moe", "all"], default="all")
    p.add_argument("--rows", type=kb.int_list, help="comma list; with --hidden replaces the default set")
    p.add_argument("--hidden", type=kb.int_list, help="comma list of intermediate sizes")
    p.add_argument("--in-dtype", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--out-dtype", choices=["fp8", "int8"], default="fp8")
    p.add_argument("--num-experts", type=int, default=256, help="smooth-scale rows of the moe op")
    kb.add_args(p)
    a = p.parse_args()

    ops = ["shared", "moe"] if a.op == "all" else [a.op]
    if a.rows or a.hidden:
        grid = [(op, r, h) for op in ops for r in (a.rows or [4096]) for h in (a.hidden or [2048])]
    else:
        grid = [c for c in DEFAULT if c[0] in ops]
    cases = [make_case(op, DTYPES[a.in_dtype], DTYPES[a.out_dtype], r, h, a.num_experts)
             for op, r, h in grid]
    kb.run_all(cases, a)  # CHECK_FAIL is a recorded status, not a crash


if __name__ == "__main__":
    sys.exit(main())
