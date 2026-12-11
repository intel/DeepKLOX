# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused activation + quantization kernels."""

from typing import Optional, Tuple

import torch

from . import _C


def swiglu_dynamic_quant(
    tokens: torch.Tensor,
    smooth_scale: torch.Tensor,
    expert_ids: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
    quant_tokens: Optional[torch.Tensor] = None,
    per_token_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SwiGLU + smooth scale + per-token dynamic quantization.

    For every row ``r``::

        s[k]               = silu(gate[k]) * up[k] * smooth[k]
        per_token_scale[r] = max_k |s[k]| / quant_max
        quant_tokens[r][k] = quant(s[k] / per_token_scale[r])

    ``quant_max`` is 127 for ``torch.int8`` and 448 for ``torch.float8_e4m3fn``.
    The SwiGLU and the abs-max reduction are done in FP32, and the source row is
    read exactly once (the intermediate is staged in registers).

    Passing ``expert_ids`` switches on the MoE variant, where each row picks its
    own smooth vector. Both variants share one kernel.

    Args:
        tokens: [num_rows, 2 * hidden_size] BF16/FP16, laid out as
            ``[gate | up]`` along the last dimension. For MoE this is the
            dispatch buffer, already in scatter order.
        smooth_scale: FP32 smooth scale. [hidden_size] when ``expert_ids`` is
            omitted, [num_experts, hidden_size] when it is given.
        expert_ids: Optional [num_rows] INT32 expert id per row. Rows whose id
            is outside ``[0, num_experts)`` are left untouched, so the caller
            must pre-fill the outputs if padding rows are read back.
        out_dtype: ``torch.float8_e4m3fn`` (default) or ``torch.int8``. Ignored
            when ``quant_tokens`` is supplied.
        quant_tokens: Optional pre-allocated [num_rows, hidden_size] output.
        per_token_scale: Optional pre-allocated [num_rows] FP32 output.

    Returns:
        ``(quant_tokens, per_token_scale)``.
    """
    num_rows, hidden_size2 = tokens.shape
    if hidden_size2 % 2 != 0:
        raise ValueError(
            f"tokens last dimension must be 2 * hidden_size, got {hidden_size2}"
        )
    hidden_size = hidden_size2 // 2

    if quant_tokens is None:
        quant_tokens = torch.empty(
            (num_rows, hidden_size), dtype=out_dtype, device=tokens.device
        )
    if per_token_scale is None:
        per_token_scale = torch.empty(
            (num_rows,), dtype=torch.float32, device=tokens.device
        )

    _C.swiglu_dynamic_quant(
        tokens,
        smooth_scale,
        expert_ids,
        quant_tokens,
        per_token_scale,
    )
    return quant_tokens, per_token_scale
