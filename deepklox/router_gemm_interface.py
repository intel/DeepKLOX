# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MoE router GEMM, BF16x2 variant.

Emulates an FP32-precision GEMM with two BF16 DPAS passes:

  result = A @ B_high + (A @ B_low) * scale

where B_high, B_low are BF16 decompositions of an FP32 weight matrix B,
which the kernel expects in transposed [K, N] layout:
  B_high = bf16(B)
  B_low  = bf16((B - fp32(B_high)) / scale)
"""

import torch

from . import _C


def split_fp32_to_bf16x2(
    weight: torch.Tensor, scale: float = 1.0 / 256.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an [N, K] FP32 weight into the [K, N] BF16 pair that
    :func:`router_gemm_bf16x2` expects, so it matches ``F.linear(A, W)``.

    Args:
        weight: [N, K] FP32 weight tensor (nn.Linear layout: out x in)
        scale: The scale factor to pass to :func:`router_gemm_bf16x2`

    Returns:
        (w_high, w_low): both [K, N] BF16, contiguous
    """
    if weight.dtype != torch.float32:
        raise ValueError(f"weight must be FP32 (got {weight.dtype})")
    if scale == 0.0:
        raise ValueError("scale must be non-zero")
    w_high = weight.to(torch.bfloat16)
    w_low = ((weight - w_high.float()) / scale).to(torch.bfloat16)
    return w_high.t().contiguous(), w_low.t().contiguous()


def router_gemm_bf16x2(
    a: torch.Tensor,
    b_high: torch.Tensor,
    b_low: torch.Tensor,
    scale: float = 1.0 / 256.0,
) -> torch.Tensor:
    """FP32-precision GEMM emulated with a BF16 high/low weight split.

    Computes ``Y = A @ (B_high + B_low * scale)``. To match ``F.linear(A, W)``
    for an [N, K] FP32 weight ``W``, split it as::

        w_high = W.to(torch.bfloat16)
        w_low = ((W - w_high.float()) / scale).to(torch.bfloat16)

    and pass ``w_high.t().contiguous()`` / ``w_low.t().contiguous()``.

    Args:
        a: [M, K] BF16 activation tensor
        b_high: [K, N] BF16 (high bits of the FP32 weight, transposed)
        b_low: [K, N] BF16 (low bits, normalized by scale)
        scale: The scale factor used during weight splitting

    Returns:
        [M, N] FP32 output tensor
    """
    return _C.router_gemm_bf16x2(a, b_high, b_low, scale)
