# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Optional

import torch



def hc_silu(inputs: torch.Tensor, hc_count: int) -> torch.Tensor:
    return torch.ops.deepklox.hc_silu(inputs, hc_count)


def hc_gate_mix(
    inputs: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    return torch.ops.deepklox.hc_gate_mix(inputs, gate, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    hc_count: int,
) -> torch.Tensor:
    return torch.ops.deepklox.hc_combine(residual, block_output, injection, hc_count)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    weight: torch.Tensor,
    epsilon: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.deepklox.hc_combine_norm(
        residual,
        block_output,
        injection,
        weight,
        epsilon,
        hc_count,
    )


def hc_up_gate_mix(
    lora: torch.Tensor,
    up_weight: torch.Tensor,
    combined: torch.Tensor,
    rstd: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    """``mean_s(combined_s * rstd_s * (1 + w_s) * sigmoid(lora @ Wu_s^T))``.

    All inputs must be contiguous on the same Xe3P XPU device: ``lora``
    (``[tokens, rank]``), ``up_weight`` (``[hc_count * hidden, rank]``),
    ``combined`` (``[tokens, hc_count * hidden]``) and ``norm_weight``
    (``hc_count * hidden`` elements) are bfloat16; ``rstd``
    (``[tokens, hc_count]``) is float32. ``lora``, ``up_weight`` and
    ``combined`` must start on a 64-byte boundary. Supported shapes:
    ``(hidden, hc_count, rank)`` in ``{(2560, 4, 320), (2048, 4, 256)}``.
    Returns the bfloat16 ``[tokens, hidden]`` block input.
    """
    return torch.ops.deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, hc_count)


def hc_combine_down(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    weight_t: torch.Tensor,
    epsilon: float,
    hc_count: int,
    block_output2: Optional[torch.Tensor] = None,
    k_split: int = 0,
    row_groups: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefill HC combine + per-(token, stream) rstd + per-stream down GEMM.

    Returns ``(combined, rstd, partials)``: combined [rows, hc * hidden] bf16,
    rstd [rows, hc] fp32 and partials [hc, rows, cols] bf16 with
    ``partials[s] = combined[:, s * hidden:(s + 1) * hidden] @ weight_t[same rows]``.
    weight_t is [hc * hidden, cols] (N-contiguous), cols in {256, 272, 320, 336}.
    With ``block_output2`` the block output is ``bf16(block_output +
    block_output2)``. ``k_split``: sub-groups splitting each stream's hidden
    range, ``row_groups``: 16-token groups per work-group (0 = auto for either;
    ``k_split * row_groups <= 32``).
    """
    return torch.ops.deepklox.hc_combine_down(
        residual,
        block_output,
        injection,
        weight_t,
        epsilon,
        hc_count,
        block_output2,
        k_split,
        row_groups,
    )
