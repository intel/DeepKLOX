# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused activation + quantization kernels."""

from typing import Optional, Tuple

import torch

from . import _C
from .moe_scales import scale_a_max_elems


def swiglu_dynamic_quant(
    tokens: torch.Tensor,
    smooth_scale: torch.Tensor,
    expert_ids: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
    quant_tokens: Optional[torch.Tensor] = None,
    per_token_scale: Optional[torch.Tensor] = None,
    expert_scale_desc: Optional[torch.Tensor] = None,
    group_size: int = 0,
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
        per_token_scale: Optional pre-allocated [num_rows] FP32 output; with
            ``expert_scale_desc``, a contiguous FP32 buffer of at least
            ``moe_scales.scale_a_max_elems(num_rows, num_experts, 1, 4)``.
        expert_scale_desc: Optional int32 [2, num_experts + 1] from
            ``moe_a_scale_desc(m_counts, num_rows, 1, torch.float32)`` (or
            moe_permute's, when it was built for an FP32 per-token scale).
            Needs ``expert_ids``; row r must be row ``r - desc[0][e]`` of
            expert ``e = expert_ids[r]`` (moe_permute's grouped order).
            per_token_scale is then written as moe_gemm's padded A-scale
            surface (INT4 x INT8 with ``out_dtype=torch.int8``), padding
            zeroed, and returned [1, N] for moe_gemm as its a_scale.
        group_size: 0 for the per-token scale above, or 32 for MXFP8: e4m3
            values and one float8_e8m0fnu scale per 32 columns, the power of
            two at or above ``max(amax / 448, 2**-9 / 448)``. per_token_scale is
            then [num_rows, hidden_size // 32], or with ``expert_scale_desc``
            (``moe_a_scale_desc(m_counts, num_rows, hidden_size // 32,
            torch.float8_e8m0fnu)``) moe_gemm's mxfp8 padded A-scale surface.
            Needs hidden_size a multiple of 32 and ``out_dtype`` fp8 e4m3.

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
        scale_k = hidden_size // group_size if group_size else 1
        dtype = torch.float8_e8m0fnu if group_size else torch.float32
        if expert_scale_desc is not None:
            n = scale_a_max_elems(
                num_rows, expert_scale_desc.shape[-1] - 1, scale_k, dtype.itemsize
            )
            shape = (1, n)
        else:
            shape = (num_rows, scale_k) if group_size else (num_rows,)
        per_token_scale = torch.empty(shape, dtype=dtype, device=tokens.device)

    _C.swiglu_dynamic_quant(
        tokens,
        smooth_scale,
        expert_ids,
        quant_tokens,
        per_token_scale,
        expert_scale_desc,
        group_size,
    )
    return quant_tokens, per_token_scale
