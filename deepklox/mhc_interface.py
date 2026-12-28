# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional, Tuple

import torch



def mhc_pre(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    fn_split: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.deepklox.mhc_pre(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        fn_split,
    )


def mhc_pre_delayed(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the mHC pre block for DeepSeek V4.1 delayed mHC.

    Returns ``(post_mix, comb_mix, layer_input, next_pre_mix)``. The stream
    collapse uses the FP32 ``pre_mix`` of shape ``[num_tokens, hc_mult]``
    carried from the previous sublayer, or selects residual stream 0 when
    ``pre_mix`` is None (model entry). ``next_pre_mix`` is this block's own
    pre-mix; ``post_mix`` and ``comb_mix`` match :func:`mhc_pre`.
    """
    return torch.ops.deepklox.mhc_pre_delayed(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        norm_weight,
        norm_eps,
    )


def mhc_pre_gemm(
    residual: torch.Tensor,
    fn: torch.Tensor,
    n_splits: int = 8,
    c: Optional[torch.Tensor] = None,
    sqrsum: Optional[torch.Tensor] = None,
    algo: str = "bf16x2",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run the standalone Split-K GEMM + sqrsum stage of ``mhc_pre``.

    The returned tensors contain per-split partial results. Split reduction and
    the remaining MHC pre-processing stages are intentionally not executed.
    ``algo`` selects the tuned ``"bf16x2"`` implementation or the
    main-branch-aligned ``"tf32"`` baseline. Passing preallocated ``c`` and
    ``sqrsum`` avoids output allocation in benchmarks.
    """
    return torch.ops.deepklox.mhc_pre_gemm(residual, fn, n_splits, c, sqrsum, algo)


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.deepklox.mhc_post(x, residual, post_mix, comb_mix)


def hc_head_fused(
    hs_flat: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> None:
    torch.ops.deepklox.hc_head_fused(hs_flat, fn, hc_scale, hc_base, out, rms_eps, hc_eps)


def mhc_prepare_fn(fn: torch.Tensor) -> torch.Tensor:
    """Split the fp32 mHC ``fn`` weight into the BF16 hi/lo operand.

    Pass the result as ``fn_split`` to ``mhc_pre`` / ``mhc_fused_post_pre`` to
    skip the per-call split. Recompute it after any update to ``fn``.
    """
    return torch.ops.deepklox.mhc_prepare_fn(fn)


def mhc_fused_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    fn_split: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.deepklox.mhc_fused_post_pre(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight,
        norm_eps,
        fn_split,
    )


def mhc_fused_post_pre_delayed(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run mHC post followed by the next delayed mHC pre.

    Returns ``(residual, post_mix, comb_mix, layer_input, next_pre_mix)``;
    ``pre_mix`` follows :func:`mhc_pre_delayed`. Only implemented on Xe3P;
    raises ``NotImplementedError`` on other devices.
    """
    return torch.ops.deepklox.mhc_fused_post_pre_delayed(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix,
        norm_weight,
        norm_eps,
    )
