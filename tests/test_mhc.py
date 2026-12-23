# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import functools
from typing import Optional

import torch
import pytest

from deepklox import _C
from deepklox import (
    hc_head_fused,
    mhc_fused_post_pre,
    mhc_fused_post_pre_delayed,
    mhc_post,
    mhc_pre,
    mhc_prepare_fn,
    mhc_pre_delayed,
    mhc_pre_gemm,
)

from .utils import get_scope_params

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not _C.is_xe3p(),
    reason="mHC kernels require an Xe3P (CRI) device",
)


FULL_SCOPE_PARAMS = {
    "test_mhc_pre": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (33, 4096), (256, 4096), (1024, 4096), (2048, 4096),
            (1, 5120), (8, 5120), (33, 5120), (256, 5120), (1024, 5120), (2048, 5120),
            (1, 7168), (33, 7168), (256, 7168), (1024, 7168), (2048, 7168),
            (1300, 4096), (700, 7168),
            # Small -> DPAS switch at 24 tokens (without fn_split).
            (16, 4096), (23, 4096), (24, 4096),
        ],
    },
    "test_mhc_pre_gemm": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (33, 4096), (256, 4096), (1024, 4096), (2048, 4096),
            (1, 5120), (8, 5120), (33, 5120), (256, 5120), (1024, 5120), (2048, 5120),
            (1, 7168), (33, 7168), (256, 7168), (1024, 7168), (2048, 7168),
        ],
    },
    "test_mhc_post": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (33, 4096), (256, 4096), (1024, 4096),
            (1, 5120), (8, 5120), (33, 5120), (256, 5120), (1024, 5120),
            (1, 7168), (33, 7168), (256, 7168), (1024, 7168),
        ],
    },
    "test_hc_head_fused": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (33, 4096), (256, 4096), (1024, 4096),
            (1, 5120), (8, 5120), (33, 5120), (256, 5120), (1024, 5120),
            (1, 7168), (33, 7168), (256, 7168), (1024, 7168),
        ],
    },
    "test_mhc_fused_post_pre": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (33, 4096), (256, 4096), (1024, 4096), (2048, 4096),
            (1, 5120), (8, 5120), (33, 5120), (256, 5120), (1024, 5120), (2048, 5120),
            (1, 7168), (33, 7168), (256, 7168), (1024, 7168), (2048, 7168),
            (1300, 4096), (700, 7168), (960, 4096), (480, 7168),
            # SIMD16 Stage2 up to 256-token chunks, SIMD32 above.
            (256, 4096), (257, 4096),
        ],
    },
    "test_mhc_pre_fused_norm_matches_unfused": {
        "num_tokens,hidden_size": [
            (1, 4096), (2, 4096), (8, 4096), (12, 4096), (33, 4096),
            (256, 4096), (1024, 4096), (2048, 4096),
            (1, 5120), (2, 5120), (8, 5120), (12, 5120), (33, 5120),
            (256, 5120), (1024, 5120), (2048, 5120),
            (1, 7168), (8, 7168), (12, 7168), (33, 7168),
            (256, 7168), (1024, 7168), (2048, 7168),
            (1300, 4096), (700, 7168),
        ],
    },
    "test_mhc_fused_post_pre_norm_matches_unfused": {
        "num_tokens,hidden_size": [
            (1, 4096), (2, 4096), (8, 4096), (12, 4096), (33, 4096),
            (256, 4096), (1024, 4096), (2048, 4096),
            (1, 5120), (2, 5120), (8, 5120), (12, 5120), (33, 5120),
            (256, 5120), (1024, 5120), (2048, 5120),
            (1, 7168), (8, 7168), (12, 7168), (33, 7168),
            (256, 7168), (1024, 7168), (2048, 7168),
            (1300, 4096), (700, 7168), (960, 4096), (480, 7168),
        ],
    },
    "test_mhc_pre_delayed": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (12, 4096), (33, 4096), (256, 4096), (2048, 4096),
            (21, 4096), (22, 4096), (21, 7168), (22, 7168),
            (1, 5120), (8, 5120), (12, 5120), (33, 5120), (256, 5120), (2048, 5120),
            (1, 7168), (12, 7168), (33, 7168), (256, 7168), (2048, 7168),
        ],
    },
    "test_mhc_fused_post_pre_delayed": {
        "num_tokens,hidden_size": [
            (1, 4096), (8, 4096), (12, 4096), (33, 4096), (256, 4096), (2048, 4096),
            (1, 5120), (8, 5120), (12, 5120), (33, 5120), (256, 5120), (2048, 5120),
            (1, 7168), (12, 7168), (33, 7168), (256, 7168), (2048, 7168),
        ],
    },
}

CI_NUM_TOKENS_HIDDEN_SIZE_CASES = [(1, 4096)]

CI_SCOPE_PARAMS = {
    "test_mhc_pre": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_mhc_pre_gemm": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_mhc_post": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_hc_head_fused": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_mhc_fused_post_pre": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_mhc_pre_fused_norm_matches_unfused": {
        "num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES
    },
    "test_mhc_fused_post_pre_norm_matches_unfused": {
        "num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES
    },
    "test_mhc_pre_delayed": {
        "num_tokens,hidden_size": [(1, 5120)]
    },
    "test_mhc_fused_post_pre_delayed": {
        "num_tokens,hidden_size": [(1, 5120)]
    },
}

MHC_PRE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_pre")
MHC_PRE_GEMM_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_pre_gemm"
)
MHC_POST_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_post")
HC_HEAD_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_hc_head_fused")
FUSED_POST_PRE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_fused_post_pre")
MHC_PRE_FUSED_NORM_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_pre_fused_norm_matches_unfused"
)
FUSED_POST_PRE_NORM_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_mhc_fused_post_pre_norm_matches_unfused",
)
MHC_PRE_DELAYED_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_pre_delayed"
)
FUSED_POST_PRE_DELAYED_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_mhc_fused_post_pre_delayed"
)

HC = 4
FUSED_POST_PRE_FP32_THRESHOLD = 24
# mhc_pre switches from the small path to DPAS at MhcPrePolicy::
# pre_small_max_tokens (24 without fn_split, 5 with) and mhc_pre_delayed at
# MhcPrePolicy::delayed_small_max_tokens (22).
PRE_SMALL_MAX_TOKENS = 24
PRE_DELAYED_SMALL_MAX_TOKENS = 22
NORM_EPS = 1e-6


def rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float):
    """Reference RMSNorm over the bf16-rounded Stage2 output."""
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.to(torch.float32)).to(torch.bfloat16)


def make_norm_weight(hidden_size: int, device: str, fuse_norm: bool):
    if not fuse_norm:
        return None
    return (
        1.0 + 0.1 * torch.randn((hidden_size,), dtype=torch.float32, device=device)
    ).to(torch.bfloat16)


def mhc_pre_reference(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    layer_input_residual: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = NORM_EPS,
    return_pre_mix: bool = False,
):
    sinkhorn_repeat = int(sinkhorn_repeat)
    hidden_size = residual.shape[-1]
    hc3 = HC * 2 + HC * HC

    x = residual.view(-1, HC, hidden_size)
    num_tokens = x.shape[0]
    x2d = x.view(num_tokens, HC * hidden_size).to(torch.float32)

    mixes = torch.matmul(x2d, fn.t())
    sqrsum = x2d.square().sum(dim=-1, keepdim=True)
    mixes = mixes * torch.rsqrt(sqrsum / (HC * hidden_size) + rms_eps)

    pre_logits = mixes[:, :HC] * hc_scale[0] + hc_base[:HC]
    pre_mix = torch.sigmoid(pre_logits) + hc_pre_eps

    post_logits = mixes[:, HC:2 * HC] * hc_scale[1] + hc_base[HC:2 * HC]
    post_mix = torch.sigmoid(post_logits) * hc_post_mult_value

    comb_logits = (
        mixes[:, 2 * HC:].view(num_tokens, HC, HC) * hc_scale[2]
        + hc_base[2 * HC:hc3].view(1, HC, HC)
    )
    comb_mix = torch.softmax(comb_logits, dim=-1) + hc_sinkhorn_eps
    comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_mix = comb_mix / (comb_mix.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_mix = comb_mix / (comb_mix.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    layer_input_x = (
        x if layer_input_residual is None else layer_input_residual.view_as(x)
    )
    layer_input = torch.sum(
        pre_mix.unsqueeze(-1) * layer_input_x.to(torch.float32), dim=1
    ).to(torch.bfloat16)

    if norm_weight is not None:
        layer_input = rmsnorm_bf16(layer_input, norm_weight, norm_eps)

    if return_pre_mix:
        return post_mix.view(num_tokens, HC, 1), comb_mix, layer_input, pre_mix
    return post_mix.view(num_tokens, HC, 1), comb_mix, layer_input


def mhc_delayed_collapse_reference(
    residual: torch.Tensor,
    pre_mix: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = NORM_EPS,
):
    """Delayed-mHC layer input: collapse with the carried pre_mix.

    Without a carried pre_mix (model entry) residual stream 0 is selected.
    """
    x = residual.to(torch.float32)
    if pre_mix is None:
        layer_input = x[:, 0].to(torch.bfloat16)
    else:
        layer_input = torch.sum(pre_mix.unsqueeze(-1) * x, dim=1).to(torch.bfloat16)
    if norm_weight is not None:
        layer_input = rmsnorm_bf16(layer_input, norm_weight, norm_eps)
    return layer_input


def make_carried_pre_mix(num_tokens: int, device: str, carried: bool):
    if not carried:
        return None
    return torch.sigmoid(
        torch.randn((num_tokens, HC), dtype=torch.float32, device=device)
    ) + 1e-3


def mhc_post_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
):
    mixed_residual = torch.einsum(
        "...ij,...ih->...jh",
        comb_res_mix.to(torch.float32),
        residual.to(torch.float32),
    )
    post_term = post_layer_mix.to(torch.float32) * x.unsqueeze(-2).to(torch.float32)
    return (mixed_residual + post_term).to(torch.bfloat16)


def hc_head_fused_reference(
    hs_flat: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
):
    num_tokens = hs_flat.shape[0]
    hidden_size = hs_flat.shape[-1]
    x = hs_flat.view(num_tokens, HC * hidden_size).to(torch.float32)
    mixes = torch.matmul(x, fn.t())
    sqrsum = x.square().sum(dim=-1, keepdim=True)
    rsqrt = torch.rsqrt(sqrsum / (HC * hidden_size) + rms_eps)
    pre_mix = torch.sigmoid(mixes * rsqrt * hc_scale[0] + hc_base) + hc_eps
    return torch.sum(
        pre_mix.unsqueeze(-1) * hs_flat.to(torch.float32), dim=1).to(torch.bfloat16)


def mhc_fused_post_pre_reference(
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
    norm_eps: float = NORM_EPS,
    fp32_threshold: int = FUSED_POST_PRE_FP32_THRESHOLD,
):
    """Reference the fused kernel's FP32 Post-to-Stage1 dataflow."""
    post_residual_fp32 = torch.einsum(
        "...ij,...ih->...jh",
        comb_res_mix.to(torch.float32),
        residual.to(torch.float32),
    )
    post_residual_fp32 += (
        post_layer_mix.to(torch.float32) * x.unsqueeze(-2).to(torch.float32)
    )
    residual_cur = post_residual_fp32.to(torch.bfloat16)
    stage1_residual = (
        post_residual_fp32
        if x.shape[0] < fp32_threshold
        else residual_cur
    )
    post_mix_cur, comb_mix_cur, layer_input_cur = mhc_pre_reference(
        stage1_residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        layer_input_residual=residual_cur,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
    )
    return residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur


@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("num_tokens,hidden_size", MHC_PRE_SCOPE_PARAMS["num_tokens,hidden_size"])
def test_mhc_pre(num_tokens: int, hidden_size: int, fuse_norm: bool):
    torch.manual_seed(0)
    device = "xpu"
    hc3 = HC * 2 + HC * HC

    residual = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = make_norm_weight(hidden_size, device, fuse_norm)

    rms_eps = 1e-6
    hc_pre_eps = 1e-3
    hc_sinkhorn_eps = 1e-3
    hc_post_mult_value = 1.0
    sinkhorn_repeat = 20

    post_mix, comb_mix, layer_input = mhc_pre(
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
        NORM_EPS,
    )

    ref_post_mix, ref_comb_mix, ref_layer_input = mhc_pre_reference(
        residual.cpu(),
        fn.cpu(),
        hc_scale.cpu(),
        hc_base.cpu(),
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        norm_weight=None if norm_weight is None else norm_weight.cpu(),
        norm_eps=NORM_EPS,
    )

    if num_tokens < 128:
        torch.testing.assert_close(post_mix.cpu(), ref_post_mix, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(comb_mix.cpu(), ref_comb_mix, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(layer_input.cpu(), ref_layer_input, atol=1e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(post_mix.cpu(), ref_post_mix, atol=6e-2, rtol=6e-2)
        torch.testing.assert_close(comb_mix.cpu(), ref_comb_mix, atol=6e-2, rtol=6e-2)
        cos_sim = torch.cosine_similarity(layer_input.cpu().flatten(), ref_layer_input.flatten(), dim=0)
        assert cos_sim > 0.99, f"Cosine similarity too low: {cos_sim.item()}"


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    MHC_PRE_FUSED_NORM_SCOPE_PARAMS["num_tokens,hidden_size"],
)
def test_mhc_pre_fused_norm_matches_unfused(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    device = "xpu"
    hc3 = HC * 2 + HC * HC
    residual = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = make_norm_weight(hidden_size, device, True)
    common = (
        residual, fn, hc_scale, hc_base, 1e-6, 1e-3, 1e-3, 1.0, 20
    )

    fused_post, fused_comb, fused_layer = mhc_pre(
        *common, norm_weight, NORM_EPS
    )
    plain_post, plain_comb, plain_layer = mhc_pre(*common, None, NORM_EPS)

    torch.testing.assert_close(fused_post, plain_post, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fused_comb, plain_comb, atol=0.0, rtol=0.0)
    expected = rmsnorm_bf16(plain_layer, norm_weight, NORM_EPS)
    torch.testing.assert_close(fused_layer, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    MHC_PRE_GEMM_SCOPE_PARAMS["num_tokens,hidden_size"],
)
def test_mhc_pre_gemm(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    device = "xpu"
    n_splits = 16
    k = HC * hidden_size
    hc3 = HC * 2 + HC * HC

    residual = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    fn = torch.randn((hc3, k), dtype=torch.float32, device=device)

    # Both algorithms approximate the same operation: BF16 A times FP32 B,
    # accumulated in FP32. Keep the reference independent of each algorithm's
    # internal B representation so their numerical accuracy is comparable.
    x = residual.cpu().view(num_tokens, k).float()
    reference_b = fn.cpu()
    k_tiles = (k + 31) // 32
    k_tiles_per_split, k_remainder = divmod(k_tiles, n_splits)
    ref_c_splits = []
    ref_sqrsum_splits = []
    for split_id in range(n_splits):
        tile_begin = (
            split_id * (k_tiles_per_split + 1)
            if split_id < k_remainder
            else k_remainder * (k_tiles_per_split + 1)
            + (split_id - k_remainder) * k_tiles_per_split
        )
        tile_end = tile_begin + k_tiles_per_split + (split_id < k_remainder)
        k_begin = tile_begin * 32
        k_end = min(tile_end * 32, k)
        ref_c_splits.append(
            x[:, k_begin:k_end] @ reference_b[:, k_begin:k_end].t()
        )
        ref_sqrsum_splits.append(x[:, k_begin:k_end].square().sum(dim=1))

    ref_c = torch.stack(ref_c_splits)
    ref_sqrsum = torch.stack(ref_sqrsum_splits)
    accuracy = {}
    for algo in ("bf16x2", "tf32"):
        c, sqrsum = mhc_pre_gemm(residual, fn, n_splits, algo=algo)
        actual_c = c[:, :num_tokens].cpu()
        actual_sqrsum = sqrsum[:, :num_tokens].cpu()

        c_cosine_similarity = torch.cosine_similarity(
            actual_c.flatten(), ref_c.flatten(), dim=0
        )
        sqrsum_cosine_similarity = torch.cosine_similarity(
            actual_sqrsum.flatten(), ref_sqrsum.flatten(), dim=0
        )
        assert c_cosine_similarity > 0.99, (
            f"{algo} GEMM cosine similarity too low: "
            f"{c_cosine_similarity.item():.6f}"
        )
        assert sqrsum_cosine_similarity > 0.99, (
            f"{algo} sqrsum cosine similarity too low: "
            f"{sqrsum_cosine_similarity.item():.6f}"
        )

        error = actual_c - ref_c
        accuracy[algo] = {
            "relative_l2": torch.linalg.vector_norm(error)
            / torch.linalg.vector_norm(ref_c),
            "max_abs": error.abs().max(),
            "cosine_similarity": c_cosine_similarity,
        }
        print(
            f"M={num_tokens}, K={k}, algo={algo}: "
            f"cosine_similarity={c_cosine_similarity.item():.8f}, "
            f"relative_l2={accuracy[algo]['relative_l2'].item():.6e}, "
            f"max_abs={accuracy[algo]['max_abs'].item():.6e}, "
            f"sqrsum_cosine_similarity={sqrsum_cosine_similarity.item():.8f}"
        )

    winner = min(
        accuracy,
        key=lambda algo: accuracy[algo]["relative_l2"].item(),
    )
    print(f"M={num_tokens}, K={k}: more accurate algorithm={winner}")


@pytest.mark.parametrize("num_tokens,hidden_size", MHC_POST_SCOPE_PARAMS["num_tokens,hidden_size"])
def test_mhc_post(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    device = "xpu"

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    post_mix = torch.randn((num_tokens, HC, 1), dtype=torch.float32, device=device)
    comb_mix = torch.randn((num_tokens, HC, HC), dtype=torch.float32, device=device)

    out = mhc_post(x, residual, post_mix, comb_mix)
    ref = mhc_post_reference(x, residual, post_mix, comb_mix)

    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens,hidden_size", HC_HEAD_SCOPE_PARAMS["num_tokens,hidden_size"])
def test_hc_head_fused(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    device = "xpu"

    hs_flat = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    fn = torch.randn((HC, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((1,), dtype=torch.float32, device=device)
    hc_base = torch.randn((HC,), dtype=torch.float32, device=device)
    out = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)

    rms_eps = 1e-6
    hc_eps = 1e-6

    hc_head_fused(hs_flat, fn, hc_scale, hc_base, out, rms_eps, hc_eps)
    ref = hc_head_fused_reference(hs_flat.cpu(), fn.cpu(), hc_scale.cpu(), hc_base.cpu(), rms_eps, hc_eps)

    torch.testing.assert_close(out.cpu(), ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize("num_tokens,hidden_size", FUSED_POST_PRE_SCOPE_PARAMS["num_tokens,hidden_size"])
def test_mhc_fused_post_pre(num_tokens: int, hidden_size: int, fuse_norm: bool):
    torch.manual_seed(0)
    device = "xpu"
    hc3 = HC * 2 + HC * HC

    # Inputs for the post stage (from previous layer's mhc_pre)
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    post_layer_mix = torch.randn((num_tokens, HC, 1), dtype=torch.float32, device=device)
    comb_res_mix = torch.randn((num_tokens, HC, HC), dtype=torch.float32, device=device)

    # Weights for the pre stage (current layer)
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = make_norm_weight(hidden_size, device, fuse_norm)

    rms_eps = 1e-6
    hc_pre_eps = 1e-3
    hc_sinkhorn_eps = 1e-3
    hc_post_mult_value = 1.0
    sinkhorn_repeat = 20

    residual_cur, post_mix_cur, comb_mix_cur, layer_input_cur = (
        mhc_fused_post_pre(
            x, residual, post_layer_mix, comb_res_mix,
            fn, hc_scale, hc_base,
            rms_eps, hc_pre_eps, hc_sinkhorn_eps,
            hc_post_mult_value, sinkhorn_repeat,
            norm_weight, NORM_EPS,
        )
    )

    ref_residual, ref_post_mix, ref_comb_mix, ref_layer_input = (
        mhc_fused_post_pre_reference(
            x.cpu(), residual.cpu(), post_layer_mix.cpu(), comb_res_mix.cpu(),
            fn.cpu(), hc_scale.cpu(), hc_base.cpu(),
            rms_eps, hc_pre_eps, hc_sinkhorn_eps,
            hc_post_mult_value, sinkhorn_repeat,
            None if norm_weight is None else norm_weight.cpu(), NORM_EPS,
            FUSED_POST_PRE_FP32_THRESHOLD,
        )
    )

    torch.testing.assert_close(residual_cur.cpu(), ref_residual, atol=1e-2, rtol=1e-2)
    if num_tokens < 128:
        torch.testing.assert_close(post_mix_cur.cpu(), ref_post_mix, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(comb_mix_cur.cpu(), ref_comb_mix, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(layer_input_cur.cpu(), ref_layer_input, atol=2e-2, rtol=2e-2)
    else:
        torch.testing.assert_close(post_mix_cur.cpu(), ref_post_mix, atol=6e-2, rtol=6e-2)
        torch.testing.assert_close(comb_mix_cur.cpu(), ref_comb_mix, atol=6e-2, rtol=6e-2)
        cos_sim = torch.cosine_similarity(layer_input_cur.cpu().flatten(), ref_layer_input.flatten(), dim=0)
        assert cos_sim > 0.99, f"Cosine similarity too low: {cos_sim.item()}"


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    FUSED_POST_PRE_NORM_SCOPE_PARAMS["num_tokens,hidden_size"],
)
def test_mhc_fused_post_pre_norm_matches_unfused(
    num_tokens: int, hidden_size: int
):
    torch.manual_seed(0)
    device = "xpu"
    hc3 = HC * 2 + HC * HC
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    post_layer_mix = torch.randn(
        (num_tokens, HC, 1), dtype=torch.float32, device=device
    )
    comb_res_mix = torch.randn(
        (num_tokens, HC, HC), dtype=torch.float32, device=device
    )
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = make_norm_weight(hidden_size, device, True)
    common = (
        x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
        1e-6, 1e-3, 1e-3, 1.0, 20,
    )

    _, fused_post, fused_comb, fused_layer = mhc_fused_post_pre(
        *common, norm_weight, NORM_EPS
    )
    _, plain_post, plain_comb, plain_layer = mhc_fused_post_pre(
        *common, None, NORM_EPS
    )

    torch.testing.assert_close(fused_post, plain_post, atol=0.0, rtol=0.0)
    torch.testing.assert_close(fused_comb, plain_comb, atol=0.0, rtol=0.0)
    expected = rmsnorm_bf16(plain_layer, norm_weight, NORM_EPS)
    torch.testing.assert_close(fused_layer, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize(
    "num_tokens,hidden_size", MHC_PRE_DELAYED_SCOPE_PARAMS["num_tokens,hidden_size"]
)
def test_mhc_pre_delayed(
    num_tokens: int, hidden_size: int, fuse_norm: bool, carried: bool
):
    torch.manual_seed(0)
    device = "xpu"
    hc3 = HC * 2 + HC * HC

    residual = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = make_norm_weight(hidden_size, device, fuse_norm)
    pre_mix_in = make_carried_pre_mix(num_tokens, device, carried)
    common = (residual, fn, hc_scale, hc_base, 1e-6, 1e-3, 1e-3, 1.0, 20)

    post_mix, comb_mix, layer_input, next_pre_mix = mhc_pre_delayed(
        *common, pre_mix_in, norm_weight, NORM_EPS
    )
    plain_post, plain_comb, _ = mhc_pre(*common, norm_weight, NORM_EPS)

    assert next_pre_mix.shape == (num_tokens, HC)
    assert next_pre_mix.dtype == torch.float32
    # post/comb do not depend on the delayed collapse. mhc_pre leaves its
    # small path at PRE_SMALL_MAX_TOKENS and the delayed op at
    # PRE_DELAYED_SMALL_MAX_TOKENS; when both take the same path, delayed
    # keeps the standard split-K order up to ulp-level differences.
    same_path = (num_tokens < PRE_SMALL_MAX_TOKENS) == (
        num_tokens < PRE_DELAYED_SMALL_MAX_TOKENS
    )
    if same_path:
        torch.testing.assert_close(post_mix, plain_post, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(comb_mix, plain_comb, atol=1e-6, rtol=1e-4)

    ref_post_mix, ref_comb_mix, _, ref_pre_mix = mhc_pre_reference(
        residual.cpu(), fn.cpu(), hc_scale.cpu(), hc_base.cpu(),
        1e-6, 1e-3, 1e-3, 1.0, 20, return_pre_mix=True,
    )
    tol = 1e-4 if num_tokens < 128 else 6e-2
    # The split-K DPAS path (BF16x2 fn) reaches ~1.5e-4 against the FP32
    # reference across seeds, the same as mhc_pre's DPAS path at T >= 24.
    mix_tol = (
        1e-4 if num_tokens < PRE_DELAYED_SMALL_MAX_TOKENS else max(tol, 2e-4)
    )
    torch.testing.assert_close(
        post_mix.cpu(), ref_post_mix, atol=mix_tol, rtol=mix_tol
    )
    torch.testing.assert_close(
        comb_mix.cpu(), ref_comb_mix, atol=mix_tol, rtol=mix_tol
    )
    torch.testing.assert_close(next_pre_mix.cpu(), ref_pre_mix, atol=tol, rtol=tol)

    ref_layer_input = mhc_delayed_collapse_reference(
        residual.cpu(),
        None if pre_mix_in is None else pre_mix_in.cpu(),
        None if norm_weight is None else norm_weight.cpu(),
    )
    if not carried and not fuse_norm:
        torch.testing.assert_close(
            layer_input.cpu(), ref_layer_input, atol=0.0, rtol=0.0
        )
    else:
        torch.testing.assert_close(
            layer_input.cpu(), ref_layer_input, atol=1e-2, rtol=1e-2
        )


@functools.lru_cache(maxsize=None)
def fused_post_pre_delayed_supported() -> bool:
    """Probe the op so the check matches the C++ arch dispatch (Xe3P only)."""
    device = "xpu"
    num_tokens, hidden_size = 1, 4096
    hc3 = HC * 2 + HC * HC
    try:
        mhc_fused_post_pre_delayed(
            torch.zeros((num_tokens, hidden_size), dtype=torch.bfloat16, device=device),
            torch.zeros((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device),
            torch.zeros((num_tokens, HC, 1), dtype=torch.float32, device=device),
            torch.zeros((num_tokens, HC, HC), dtype=torch.float32, device=device),
            torch.zeros((hc3, HC * hidden_size), dtype=torch.float32, device=device),
            torch.ones((3,), dtype=torch.float32, device=device),
            torch.zeros((hc3,), dtype=torch.float32, device=device),
            1e-6, 1e-3, 1e-3, 1.0, 20,
        )
    except NotImplementedError:
        return False
    return True


@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("fuse_norm", [False, True])
@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    FUSED_POST_PRE_DELAYED_SCOPE_PARAMS["num_tokens,hidden_size"],
)
def test_mhc_fused_post_pre_delayed(
    num_tokens: int, hidden_size: int, fuse_norm: bool, carried: bool
):
    if not fused_post_pre_delayed_supported():
        pytest.skip("mhc_fused_post_pre_delayed is only implemented on Xe3P")
    torch.manual_seed(0)
    device = "xpu"
    hc3 = HC * 2 + HC * HC

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    post_layer_mix = torch.randn(
        (num_tokens, HC, 1), dtype=torch.float32, device=device
    )
    comb_res_mix = torch.randn(
        (num_tokens, HC, HC), dtype=torch.float32, device=device
    )
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = make_norm_weight(hidden_size, device, fuse_norm)
    pre_mix_in = make_carried_pre_mix(num_tokens, device, carried)
    common = (
        x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
        1e-6, 1e-3, 1e-3, 1.0, 20,
    )

    residual_cur, post_mix, comb_mix, layer_input, next_pre_mix = (
        mhc_fused_post_pre_delayed(
            *common, pre_mix_in, norm_weight, NORM_EPS
        )
    )
    plain_residual, plain_post, plain_comb, _ = mhc_fused_post_pre(
        *common, norm_weight, NORM_EPS
    )

    assert next_pre_mix.shape == (num_tokens, HC)
    assert next_pre_mix.dtype == torch.float32
    torch.testing.assert_close(residual_cur, plain_residual, atol=0.0, rtol=0.0)
    # The non-delayed op may use a different split-K reduction order, so the
    # mixes match to fp32 rounding rather than bitwise.
    torch.testing.assert_close(post_mix, plain_post, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(comb_mix, plain_comb, atol=1e-6, rtol=1e-4)

    post_residual_fp32 = torch.einsum(
        "...ij,...ih->...jh",
        comb_res_mix.cpu(),
        residual.cpu().to(torch.float32),
    ) + post_layer_mix.cpu() * x.cpu().unsqueeze(-2).to(torch.float32)
    stage1_residual = (
        post_residual_fp32
        if num_tokens < FUSED_POST_PRE_FP32_THRESHOLD
        else post_residual_fp32.to(torch.bfloat16)
    )
    _, _, _, ref_pre_mix = mhc_pre_reference(
        stage1_residual, fn.cpu(), hc_scale.cpu(), hc_base.cpu(),
        1e-6, 1e-3, 1e-3, 1.0, 20, return_pre_mix=True,
    )
    tol = 5e-3 if num_tokens < 128 else 6e-2
    torch.testing.assert_close(next_pre_mix.cpu(), ref_pre_mix, atol=tol, rtol=tol)

    # The kernel collapses the bf16 residual it returns.
    ref_layer_input = mhc_delayed_collapse_reference(
        residual_cur.cpu(),
        None if pre_mix_in is None else pre_mix_in.cpu(),
        None if norm_weight is None else norm_weight.cpu(),
    )
    if not carried and not fuse_norm:
        torch.testing.assert_close(
            layer_input.cpu(), ref_layer_input, atol=0.0, rtol=0.0
        )
    else:
        torch.testing.assert_close(
            layer_input.cpu(), ref_layer_input, atol=1e-2, rtol=1e-2
        )


def test_mhc_delayed_argument_checks():
    device = "xpu"
    num_tokens, hidden_size = 4, 4096
    hc3 = HC * 2 + HC * HC
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn(
        (num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device
    )
    post_layer_mix = torch.rand((num_tokens, HC, 1), device=device)
    comb_res_mix = torch.rand((num_tokens, HC, HC), device=device)
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    pre_args = (residual, fn, hc_scale, hc_base, 1e-6, 1e-3, 1e-3, 1.0, 20)
    fused_args = (
        x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base,
        1e-6, 1e-3, 1e-3, 1.0, 20,
    )
    pre_mix = torch.rand((num_tokens, HC), dtype=torch.float32, device=device)

    assert len(mhc_pre(*pre_args)) == 3
    assert len(mhc_fused_post_pre(*fused_args)) == 4
    assert len(mhc_pre_delayed(*pre_args)) == 4
    if fused_post_pre_delayed_supported():
        assert len(mhc_fused_post_pre_delayed(*fused_args)) == 5
    else:
        with pytest.raises(NotImplementedError):
            mhc_fused_post_pre_delayed(*fused_args)

    for bad in (
        pre_mix.to(torch.bfloat16),
        pre_mix[:, :2].contiguous(),
        pre_mix[:-1].contiguous(),
    ):
        with pytest.raises(RuntimeError):
            mhc_pre_delayed(*pre_args, pre_mix=bad)
        with pytest.raises(RuntimeError):
            mhc_fused_post_pre_delayed(*fused_args, pre_mix=bad)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 128])
def test_mhc_fused_post_pre_graph_replay(num_tokens: int):
    # The kernels are stateless, so two graphs captured on a shared stream
    # must each replay bit-exactly against eager execution, with inputs and fn
    # updated in place between replays.
    device = "xpu"
    hidden_size = 4096
    hc3 = HC * 2 + HC * HC
    eps = (1e-6, 1e-3, 1e-3, 1.0, 20)

    def make_inputs(seed):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def rand(*shape, dtype=torch.float32):
            return torch.randn(shape, generator=g).to(device=device, dtype=dtype)

        return [
            rand(num_tokens, hidden_size, dtype=torch.bfloat16),
            rand(num_tokens, HC, hidden_size, dtype=torch.bfloat16),
            rand(num_tokens, HC, 1),
            rand(num_tokens, HC, HC),
            rand(hc3, HC * hidden_size),
            rand(3),
            rand(hc3),
            rand(hidden_size, dtype=torch.bfloat16),
        ]

    def run(inp):
        x, residual, post, comb, fn, scale, base, norm_weight = inp
        return mhc_fused_post_pre(
            x, residual, post, comb, fn, scale, base, *eps, norm_weight, NORM_EPS
        )

    check_graph_replay(make_inputs, run, act_idx=0, fn_idx=4)


def check_graph_replay(make_inputs, run, act_idx, fn_idx, extra_idx=()):
    inputs = [make_inputs(1), make_inputs(2)]
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        for inp in inputs:
            run(inp)
    torch.xpu.current_stream().wait_stream(side)

    graphs, outputs = [], []
    for inp in inputs:
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, stream=side):
            outputs.append(run(inp))
        graphs.append(graph)

    for step in range(3):
        for i in (1, 0):
            graphs[i].replay()
        torch.xpu.synchronize()
        for inp, out in zip(inputs, outputs):
            expected = run(inp)
            for got, ref in zip(out, expected):
                torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
        with torch.no_grad():
            for inp in inputs:
                inp[act_idx].mul_(0.5).add_(0.125)
                inp[fn_idx].mul_(-0.75).add_(0.01 * (step + 1))
                for idx in extra_idx:
                    if inp[idx] is not None:
                        inp[idx].mul_(0.5).add_(0.0625 * (step + 1))


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("fuse_norm", [False, True])
# Small -> DPAS switch: 22 tokens for mhc_pre_delayed, 24 for the fused op.
@pytest.mark.parametrize(
    "fused,num_tokens", [(False, 21), (False, 22), (True, 23), (True, 24)]
)
def test_mhc_delayed_graph_replay(
    num_tokens: int, fused: bool, fuse_norm: bool, carried: bool
):
    device = "xpu"
    hidden_size = 4096
    hc3 = HC * 2 + HC * HC
    eps = (1e-6, 1e-3, 1e-3, 1.0, 20)

    def make_inputs(seed):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def rand(*shape, dtype=torch.float32):
            return torch.randn(shape, generator=g).to(device=device, dtype=dtype)

        return [
            rand(num_tokens, HC, hidden_size, dtype=torch.bfloat16),
            rand(hc3, HC * hidden_size),
            rand(3),
            rand(hc3),
            rand(hidden_size, dtype=torch.bfloat16) if fuse_norm else None,
            rand(num_tokens, HC).softmax(-1) if carried else None,
            rand(num_tokens, hidden_size, dtype=torch.bfloat16),
            rand(num_tokens, HC, 1),
            rand(num_tokens, HC, HC),
        ]

    def run(inp):
        residual, fn, scale, base, norm_weight, pre_mix, x, post, comb = inp
        if fused:
            args = (x, residual, post, comb, fn, scale, base, *eps)
            return mhc_fused_post_pre_delayed(*args, pre_mix, norm_weight, NORM_EPS)
        return mhc_pre_delayed(
            residual, fn, scale, base, *eps, pre_mix, norm_weight, NORM_EPS
        )

    check_graph_replay(
        make_inputs, run, act_idx=0, fn_idx=1, extra_idx=(5, 6) if fused else (5,)
    )


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("num_tokens", [128, 129, 256, 257])
def test_mhc_pre_graph_replay(num_tokens: int):
    # Covers the norm-fused Stage2 width switch (512 threads for T <= 128,
    # 256 for T <= 256, 128 above).
    device = "xpu"
    hidden_size = 4096
    hc3 = HC * 2 + HC * HC
    eps = (1e-6, 1e-3, 1e-3, 1.0, 20)

    def make_inputs(seed):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def rand(*shape, dtype=torch.float32):
            return torch.randn(shape, generator=g).to(device=device, dtype=dtype)

        return [
            rand(num_tokens, HC, hidden_size, dtype=torch.bfloat16),
            rand(hc3, HC * hidden_size),
            rand(3),
            rand(hc3),
            rand(hidden_size, dtype=torch.bfloat16),
        ]

    def run(inp):
        residual, fn, scale, base, norm_weight = inp
        return mhc_pre(residual, fn, scale, base, *eps, norm_weight, NORM_EPS)

    check_graph_replay(make_inputs, run, act_idx=0, fn_idx=1)


@pytest.mark.parametrize("num_tokens", [1, 4, 5, 8, 15, 16, 18, 32, 1024, 4096])
def test_mhc_fn_split_matches_internal_split(num_tokens: int):
    # A precomputed fn_split must not change mhc_fused_post_pre: its
    # small -> DPAS cutoff (and so the FP32 vs BF16 Stage 1 input) does not
    # depend on fn_split, so outputs are bitwise identical at every T. For
    # mhc_pre, fn_split moves the cutoff from 24 to 5, so T = 5..23 take the
    # DPAS path instead of the small path; both read the same BF16 residual
    # and are checked against the independent reference at test_mhc_pre's
    # decode tolerances.
    torch.manual_seed(0)
    device = "xpu"
    hidden_size = 4096
    hc3 = HC * 2 + HC * HC
    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    post = torch.randn((num_tokens, HC, 1), dtype=torch.float32, device=device)
    comb = torch.randn((num_tokens, HC, HC), dtype=torch.float32, device=device)
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    norm_weight = torch.randn((hidden_size,), dtype=torch.bfloat16, device=device)
    eps = (1e-6, 1e-3, 1e-3, 1.0, 20)
    fn_split = mhc_prepare_fn(fn)
    assert fn_split.shape == (2, hc3, HC * hidden_size)

    def assert_equal(got, ref):
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

    ref = mhc_pre(residual, fn, hc_scale, hc_base, *eps, norm_weight, NORM_EPS)
    got = mhc_pre(residual, fn, hc_scale, hc_base, *eps, norm_weight, NORM_EPS,
                  fn_split=fn_split)
    if (num_tokens < 5) == (num_tokens < 24):
        assert_equal(got, ref)
    elif num_tokens < 128:
        ref_post, ref_comb, ref_layer = mhc_pre_reference(
            residual.cpu(), fn.cpu(), hc_scale.cpu(), hc_base.cpu(), *eps,
            norm_weight=norm_weight.cpu(), norm_eps=NORM_EPS,
        )
        for name, a, b, tol in (
            ("post_mix", got[0], ref_post, 1e-4),
            ("comb_mix", got[1], ref_comb, 1e-4),
            ("layer_input", got[2], ref_layer, 1e-2),
        ):
            err = (a.cpu().float() - b.float()).abs().max().item()
            print(f"T={num_tokens} mhc_pre fn_split {name} max abs err {err:.3e}")
            torch.testing.assert_close(a.cpu(), b, atol=tol, rtol=tol)

    args = (x, residual, post, comb, fn, hc_scale, hc_base, *eps, norm_weight, NORM_EPS)
    assert_equal(mhc_fused_post_pre(*args, fn_split=fn_split),
                 mhc_fused_post_pre(*args))


@pytest.mark.parametrize("use_fn_split", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 16, 20])
def test_mhc_fused_post_pre_fp32_stage1_cancellation(
    num_tokens: int, use_fn_split: bool
):
    # Below the fused cutoff, Stage 1 must read the FP32 post residual. Make
    # it 256 + f (f in [0, 2), lost by BF16 rounding) and pair fn columns as
    # (w, -w), so each mix is sum(w * (f_a - f_b)): the 256s cancel and
    # BF16-rounded input would give a different result.
    torch.manual_seed(0)
    device = "xpu"
    hidden_size = 4096
    hc3 = HC * 2 + HC * HC
    x = (2 * torch.rand((num_tokens, hidden_size), device=device)).to(
        torch.bfloat16)
    residual = torch.full(
        (num_tokens, HC, hidden_size), 256.0, dtype=torch.bfloat16,
        device=device)
    post = torch.ones((num_tokens, HC, 1), dtype=torch.float32, device=device)
    comb = torch.eye(HC, device=device).expand(num_tokens, HC, HC).contiguous()
    w = torch.randn((hc3, HC * hidden_size // 2), device=device)
    fn = torch.stack((w, -w), dim=-1).reshape(hc3, HC * hidden_size)
    hc_scale = torch.full((3,), 8.0, device=device)
    hc_base = torch.zeros((hc3,), device=device)
    eps = (1e-6, 1e-3, 1e-3, 1.0, 20)
    args = (x, residual, post, comb, fn, hc_scale, hc_base, *eps, None,
            NORM_EPS)
    kwargs = {"fn_split": mhc_prepare_fn(fn)} if use_fn_split else {}
    got = mhc_fused_post_pre(*args, **kwargs)

    cpu_args = [t.cpu() if torch.is_tensor(t) else t for t in args]
    ref = mhc_fused_post_pre_reference(*cpu_args)
    bf16_ref = mhc_fused_post_pre_reference(*cpu_args, fp32_threshold=0)
    assert (bf16_ref[1] - ref[1]).abs().max() > 0.05
    for i, tol in ((1, 5e-3), (2, 5e-3), (3, 2e-2)):
        torch.testing.assert_close(got[i].cpu(), ref[i], atol=tol, rtol=tol)


def test_mhc_fn_split_shape_check():
    device = "xpu"
    hidden_size = 4096
    hc3 = HC * 2 + HC * HC
    residual = torch.randn((1024, HC, hidden_size), dtype=torch.bfloat16, device=device)
    fn = torch.randn((hc3, HC * hidden_size), dtype=torch.float32, device=device)
    hc_scale = torch.randn((3,), dtype=torch.float32, device=device)
    hc_base = torch.randn((hc3,), dtype=torch.float32, device=device)
    bad = mhc_prepare_fn(fn)[:1]
    with pytest.raises(RuntimeError):
        mhc_pre(residual, fn, hc_scale, hc_base, 1e-6, 1e-3, 1e-3, 1.0, 20,
                None, NORM_EPS, fn_split=bad)


def test_hc_head_rejects_expanded_metadata():
    hidden = 128
    inputs = torch.empty(1, 4, hidden, dtype=torch.bfloat16, device="xpu")
    weight = torch.empty(4, 4 * hidden, dtype=torch.float32, device="xpu")
    scale = torch.ones(1, dtype=torch.float32, device="xpu")
    base = torch.ones(1, dtype=torch.float32, device="xpu").expand(4)
    output = torch.empty(1, hidden, dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError, match="hc_scale and hc_base must be contiguous"):
        hc_head_fused(inputs, weight, scale, base, output, 1e-6, 1e-6)


@pytest.mark.parametrize("argument", ["x", "residual", "post_mix", "comb_mix"])
def test_mhc_post_rejects_mixed_devices(argument):
    inputs = {
        "x": torch.empty(1, 128, dtype=torch.bfloat16, device="xpu"),
        "residual": torch.empty(1, 4, 128, dtype=torch.bfloat16, device="xpu"),
        "post_mix": torch.empty(1, 4, dtype=torch.float32, device="xpu"),
        "comb_mix": torch.empty(1, 4, 4, dtype=torch.float32, device="xpu"),
    }
    inputs[argument] = torch.empty_like(inputs[argument], device="cpu")
    with pytest.raises(RuntimeError, match="all tensors must be on the same XPU device"):
        mhc_post(**inputs)


def test_mhc_post_rejects_input_size_overflow():
    x = torch.empty(1, 128, dtype=torch.bfloat16, device="xpu")
    residual = torch.empty(1, dtype=torch.bfloat16, device="xpu").expand(2**22, 4, 128)
    post_mix = torch.empty(1, 4, dtype=torch.float32, device="xpu")
    comb_mix = torch.empty(1, 4, 4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="input size must fit int32"):
        mhc_post(x, residual, post_mix, comb_mix)


@pytest.mark.parametrize("op", ["pre", "pre_delayed", "fused_post_pre", "fused_post_pre_delayed", "fn_split"])
def test_mhc_rejects_cpu_optional_weights(op):
    hidden = 128
    hc3 = HC * 2 + HC * HC
    x = torch.empty(1, hidden, dtype=torch.bfloat16, device="xpu")
    residual = torch.empty(1, HC, hidden, dtype=torch.bfloat16, device="xpu")
    post_mix = torch.empty(1, HC, dtype=torch.float32, device="xpu")
    comb_mix = torch.empty(1, HC, HC, dtype=torch.float32, device="xpu")
    fn = torch.empty(hc3, HC * hidden, dtype=torch.float32, device="xpu")
    scale = torch.ones(3, dtype=torch.float32, device="xpu")
    base = torch.ones(hc3, dtype=torch.float32, device="xpu")
    norm_weight = torch.ones(hidden, dtype=torch.bfloat16)
    args = (1e-6, 1e-3, 1e-3, 1.0, 20)
    message = "norm_weight must be on the same XPU device as input"
    with pytest.raises(RuntimeError, match=message if op != "fn_split" else
                       "fn_split must be on the same XPU device as fn"):
        if op == "pre":
            mhc_pre(residual, fn, scale, base, *args, norm_weight, NORM_EPS)
        elif op == "pre_delayed":
            mhc_pre_delayed(residual, fn, scale, base, *args, None, norm_weight, NORM_EPS)
        elif op == "fused_post_pre":
            mhc_fused_post_pre(x, residual, post_mix, comb_mix, fn, scale, base, *args,
                               norm_weight, NORM_EPS)
        elif op == "fused_post_pre_delayed":
            mhc_fused_post_pre_delayed(x, residual, post_mix, comb_mix, fn, scale, base,
                                       *args, None, norm_weight, NORM_EPS)
        else:
            fn_split = torch.empty(2, hc3, HC * hidden, dtype=torch.bfloat16)
            mhc_pre(residual, fn, scale, base, *args, None, NORM_EPS, fn_split=fn_split)
