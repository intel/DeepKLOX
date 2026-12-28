# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import torch


def gated_mla_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    atten_out: torch.Tensor,
) -> torch.Tensor:
    """Fused gated MLA output projection GEMM.

    Computes ``y = atten_out * sigmoid(x @ weight.T)`` where the sigmoid gate and
    the elementwise multiply are fused into the GEMM epilogue.
    This inference-only operator has no backward implementation. Its output
    carries no gradient history, even when an input requires gradients.

    Args:
        x: ``[M, K]`` bfloat16 tensor (attention hidden states).
        weight: ``[N, K]`` bfloat16 gate projection weight (used as ``weight.T``).
            Rows must be contiguous, but the row pitch may be padded --
        atten_out: ``[M, N]`` bfloat16 attention output to be gated.

    Returns:
        ``[M, N]`` bfloat16 tensor ``atten_out * sigmoid(x @ weight.T)``.
    """
    if x.dim() != 2:
        raise ValueError(f"x must be 2D [M, K], got {x.dim()}D")
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D [N, K], got {weight.dim()}D")
    if atten_out.dim() != 2:
        raise ValueError(f"atten_out must be 2D [M, N], got {atten_out.dim()}D")

    return torch.ops.deepklox.gated_mla_gemm(x, weight, atten_out)
