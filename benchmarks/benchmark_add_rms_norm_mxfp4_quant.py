# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark fused residual add + RMSNorm + MXFP4 quant.

Compares deepklox.add_rms_norm_mxfp4_quant with vLLM's unfused XPU path:
vllm_xpu_kernels fused_add_rms_norm then per_token_group_quant_mxfp4 (E8M0
scales), when vllm_xpu_kernels is installed. Times are per-call device kernel
time with a cold L2 (median of benchmarks.utils.device_time_quantiles).

    python benchmarks/benchmark_add_rms_norm_mxfp4_quant.py --hidden 6144
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import deepklox  # noqa: E402
from benchmarks.utils import device_time_quantiles  # noqa: E402

try:
    import vllm_xpu_kernels._C  # noqa: F401

    HAS_VXK = hasattr(torch.ops._C, "per_token_group_quant_mxfp4")
except ImportError:
    HAS_VXK = False


def unfused(x, residual, weight, eps, return_normed):
    torch.ops._C.fused_add_rms_norm(x, residual, weight, eps)
    m, k = x.shape
    q = torch.empty(m, k // 2, dtype=torch.uint8, device=x.device)
    s = torch.empty(m, k // 32, dtype=torch.float8_e8m0fnu, device=x.device)
    torch.ops._C.per_token_group_quant_mxfp4(x, q, s, 32, 1e-10)
    return q, s, x if return_normed else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden", type=int, default=6144)
    parser.add_argument("--tokens", type=int, nargs="+",
                        default=[1, 4, 16, 64, 256, 1024, 4096, 8192])
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--eps", type=float, default=1e-5)
    args = parser.parse_args()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    k = args.hidden

    print(f"{'M':>6} {'normed':>6} {'fused_us':>9}"
          + (f" {'unfused_us':>10} {'speedup':>8}" if HAS_VXK else ""))
    for m in args.tokens:
        for return_normed in (False, True):
            x = torch.randn(m, k, dtype=dtype, device="xpu")
            residual = torch.randn(m, k, dtype=dtype, device="xpu")
            weight = torch.rand(k, dtype=dtype, device="xpu") + 0.5

            def fused():
                deepklox.add_rms_norm_mxfp4_quant(
                    x, residual, weight, args.eps, return_normed)

            t_fused = device_time_quantiles(fused)[0] * 1e3
            line = f"{m:>6} {str(return_normed):>6} {t_fused:>9.2f}"
            if HAS_VXK:
                x2 = x.clone()
                r2 = residual.clone()
                t_unfused = device_time_quantiles(
                    lambda: unfused(x2, r2, weight, args.eps, return_normed)
                )[0] * 1e3
                line += f" {t_unfused:>10.2f} {t_unfused / t_fused:>7.2f}x"
            print(line, flush=True)


if __name__ == "__main__":
    main()
