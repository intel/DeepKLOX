# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch
import pytest

from deepklox import ihc_pre, ihc_post, ihc_head, ihc_fused_post_pre

from .utils import get_scope_params


FULL_SCOPE_PARAMS = {
    # hidden_size 6144 is the real config of Hy4-preview / Hy4-preview-FP8 (hc_mult=4);
    # 4096 is an extra small-shape coverage point.
    # 2/16/32 tokens land on split factors between 1 and the maximum, where the
    # K and H slices do not divide evenly.
    # 4104 is the smallest legal hidden_size whose last split-K slice holds a
    # single vector; 12288 is the smallest that makes the folded RMSNorm take
    # more than one chunk round.
    "test_ihc_pre": {
        "num_tokens,hidden_size": [
            (1, 4096), (33, 4096), (256, 4096), (1024, 4096), (2048, 4096),
            (1, 6144), (2, 6144), (16, 6144), (32, 6144), (33, 6144),
            (256, 6144), (1024, 6144), (2048, 6144),
            (1, 4104), (32, 4104), (33, 4104),
            (1, 12288), (32, 12288), (33, 12288),
        ],
    },
    "test_ihc_post": {
        "num_tokens,hidden_size": [
            (1, 4096), (33, 4096), (256, 4096), (1024, 4096),
            (1, 6144), (33, 6144), (256, 6144), (1024, 6144),
        ],
    },
    "test_ihc_head": {
        "num_tokens,hidden_size": [
            (1, 4096), (33, 4096), (256, 4096), (1024, 4096),
            (1, 6144), (2, 6144), (16, 6144), (32, 6144), (33, 6144),
            (256, 6144), (1024, 6144),
            (1, 4104), (33, 4104), (1, 12288), (33, 12288),
        ],
    },
    "test_ihc_fused_post_pre": {
        "num_tokens,hidden_size": [
            (1, 4096), (33, 4096), (256, 4096), (1024, 4096), (2048, 4096),
            (1, 6144), (2, 6144), (16, 6144), (32, 6144), (33, 6144),
            (256, 6144), (1024, 6144), (2048, 6144),
            (1, 4104), (32, 4104), (33, 4104),
            (1, 12288), (32, 12288), (33, 12288),
        ],
    },
}

CI_NUM_TOKENS_HIDDEN_SIZE_CASES = [(1, 4096)]

CI_SCOPE_PARAMS = {
    "test_ihc_pre": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_ihc_post": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_ihc_head": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
    "test_ihc_fused_post_pre": {"num_tokens,hidden_size": CI_NUM_TOKENS_HIDDEN_SIZE_CASES},
}

IHC_PRE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_ihc_pre")
IHC_POST_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_ihc_post")
IHC_HEAD_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_ihc_head")
IHC_FUSED_POST_PRE_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, "test_ihc_fused_post_pre")

HC = 4


def ihc_pre_reference(
    x: torch.Tensor,
    w: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    rms_weight: torch.Tensor = None,
    post_rms_eps: float = 0.0,
):
    hidden_size = x.shape[-1]
    x_flat = x.reshape(-1, HC * hidden_size).to(torch.float32)
    r = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = torch.matmul(x_flat, w.t()) * r

    H_pre = torch.sigmoid(hc_scale[0] * mixes[:, :HC] + hc_base[:HC]) + hc_eps
    H_post = (
        magnitude * torch.sigmoid(hc_scale[1] * mixes[:, HC:] + hc_base[HC:]) + hc_eps
    )

    y = torch.sum(H_pre.unsqueeze(-1) * x.to(torch.float32), dim=1).to(torch.bfloat16)
    if rms_weight is not None:
        yf = y.to(torch.float32)
        y = (
            yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + post_rms_eps)
            * rms_weight.to(torch.float32)
        ).to(torch.bfloat16)
    return y, H_post


def ihc_post_reference(x: torch.Tensor, residual: torch.Tensor, H_post: torch.Tensor):
    y = H_post.unsqueeze(-1) * x.to(torch.float32).unsqueeze(-2) + residual.to(torch.float32)
    return y.to(torch.bfloat16)


def ihc_head_reference(
    x: torch.Tensor,
    w: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
):
    hidden_size = x.shape[-1]
    x_flat = x.reshape(-1, HC * hidden_size).to(torch.float32)
    r = torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + rms_eps)
    mixes = torch.matmul(x_flat, w.t()) * r
    H_pre = torch.sigmoid(hc_scale * mixes + hc_base) + hc_eps
    return torch.sum(H_pre.unsqueeze(-1) * x.to(torch.float32), dim=1).to(torch.bfloat16)


def ihc_fused_post_pre_reference(
    xa, residual, H_post_in, w, hc_scale, hc_base,
    rms_eps, hc_eps, magnitude, rms_weight=None, post_rms_eps=0.0,
):
    y = ihc_post_reference(xa, residual, H_post_in)
    z, H_post_out = ihc_pre_reference(
        y, w, hc_scale, hc_base, rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps)
    return y, z, H_post_out


@pytest.mark.parametrize("num_tokens,hidden_size", IHC_PRE_SCOPE_PARAMS["num_tokens,hidden_size"])
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_ihc_pre(num_tokens: int, hidden_size: int, fuse_norm: bool):
    torch.manual_seed(0)
    device = "xpu"

    x = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    w = torch.randn((2 * HC, HC * hidden_size), dtype=torch.float32, device=device) * 6e-3
    hc_scale = torch.randn((2,), dtype=torch.float32, device=device)
    hc_base = torch.randn((2 * HC,), dtype=torch.float32, device=device)
    rms_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device=device)
        if fuse_norm
        else None
    )

    rms_eps = 1e-5
    hc_eps = 1e-6
    magnitude = 2.0
    post_rms_eps = 1e-5

    y, H_post = ihc_pre(
        x, w, hc_scale, hc_base, rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps)
    ref_y, ref_H_post = ihc_pre_reference(
        x.cpu(), w.cpu(), hc_scale.cpu(), hc_base.cpu(),
        rms_eps, hc_eps, magnitude,
        None if rms_weight is None else rms_weight.cpu(), post_rms_eps)

    torch.testing.assert_close(y.cpu(), ref_y, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(H_post.cpu(), ref_H_post, atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("num_tokens,hidden_size", IHC_POST_SCOPE_PARAMS["num_tokens,hidden_size"])
def test_ihc_post(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    device = "xpu"

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    H_post = torch.rand((num_tokens, HC), dtype=torch.float32, device=device)

    out = ihc_post(x, residual, H_post)
    ref = ihc_post_reference(x.cpu(), residual.cpu(), H_post.cpu())

    torch.testing.assert_close(out.cpu(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens,hidden_size", IHC_HEAD_SCOPE_PARAMS["num_tokens,hidden_size"])
def test_ihc_head(num_tokens: int, hidden_size: int):
    torch.manual_seed(0)
    device = "xpu"

    x = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    w = torch.randn((HC, HC * hidden_size), dtype=torch.float32, device=device) * 6e-3
    hc_scale = torch.randn((1,), dtype=torch.float32, device=device)
    hc_base = torch.randn((HC,), dtype=torch.float32, device=device)

    rms_eps = 1e-5
    hc_eps = 1e-6

    out = ihc_head(x, w, hc_scale, hc_base, rms_eps, hc_eps)
    ref = ihc_head_reference(x.cpu(), w.cpu(), hc_scale.cpu(), hc_base.cpu(), rms_eps, hc_eps)

    torch.testing.assert_close(out.cpu(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens,hidden_size", IHC_FUSED_POST_PRE_SCOPE_PARAMS["num_tokens,hidden_size"])
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_ihc_fused_post_pre(num_tokens: int, hidden_size: int, fuse_norm: bool):
    torch.manual_seed(0)
    device = "xpu"

    xa = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    residual = torch.randn((num_tokens, HC, hidden_size), dtype=torch.bfloat16, device=device)
    H_post_in = torch.rand((num_tokens, HC), dtype=torch.float32, device=device)
    w = torch.randn((2 * HC, HC * hidden_size), dtype=torch.float32, device=device) * 6e-3
    hc_scale = torch.randn((2,), dtype=torch.float32, device=device)
    hc_base = torch.randn((2 * HC,), dtype=torch.float32, device=device)
    rms_weight = (
        torch.randn((hidden_size,), dtype=torch.bfloat16, device=device)
        if fuse_norm
        else None
    )

    rms_eps = 1e-5
    hc_eps = 1e-6
    magnitude = 2.0
    post_rms_eps = 1e-5

    y, z, H_post_out = ihc_fused_post_pre(
        xa, residual, H_post_in, w, hc_scale, hc_base,
        rms_eps, hc_eps, magnitude, rms_weight, post_rms_eps)
    ref_y, ref_z, ref_H_post = ihc_fused_post_pre_reference(
        xa.cpu(), residual.cpu(), H_post_in.cpu(), w.cpu(), hc_scale.cpu(), hc_base.cpu(),
        rms_eps, hc_eps, magnitude,
        None if rms_weight is None else rms_weight.cpu(), post_rms_eps)

    torch.testing.assert_close(y.cpu(), ref_y, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(z.cpu(), ref_z, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(H_post_out.cpu(), ref_H_post, atol=2e-4, rtol=1e-3)


def test_ihc_head_rejects_cpu_metadata():
    inputs = torch.empty(1, 4, 128, dtype=torch.bfloat16, device="xpu")
    weight = torch.empty(4, 512, dtype=torch.float32, device="xpu")
    scale = torch.ones(1, dtype=torch.float32)
    base = torch.ones(4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="same XPU device"):
        ihc_head(inputs, weight, scale, base, 1e-6, 1e-6)


def test_ihc_head_rejects_expanded_metadata():
    hidden = 128
    inputs = torch.empty(1, 4, hidden, dtype=torch.bfloat16, device="xpu")
    weight = torch.empty(4, 4 * hidden, dtype=torch.float32, device="xpu")
    scale = torch.ones(1, dtype=torch.float32, device="xpu")
    base = torch.ones(1, dtype=torch.float32, device="xpu").expand(4)
    with pytest.raises(RuntimeError, match="hc_scale and hc_base must be contiguous"):
        ihc_head(inputs, weight, scale, base, 1e-6, 1e-6)


@pytest.mark.parametrize("argument", ["x", "residual", "H_post"])
def test_ihc_post_rejects_mixed_devices(argument):
    inputs = {
        "x": torch.empty(1, 128, dtype=torch.bfloat16, device="xpu"),
        "residual": torch.empty(1, 4, 128, dtype=torch.bfloat16, device="xpu"),
        "H_post": torch.empty(1, 4, dtype=torch.float32, device="xpu"),
    }
    inputs[argument] = torch.empty_like(inputs[argument], device="cpu")
    with pytest.raises(RuntimeError, match="all tensors must be on the same XPU device"):
        ihc_post(**inputs)


@pytest.mark.parametrize("invalid,message", [
    ("rank", "at least two dimensions and positive hidden size"),
    ("hidden_zero", "at least two dimensions and positive hidden size"),
    ("hc_mult", "hc_mult=4 and flattened hidden size must fit int32"),
    ("hidden_limit", "hc_mult=4 and flattened hidden size must fit int32"),
    ("input_limit", "input size must fit int32"),
    ("weight_limit", "tensor size must fit int32"),
])
def test_ihc_head_rejects_invalid_dimensions(invalid, message):
    shape = {"rank": (128,), "hidden_zero": (0, 4, 0), "hc_mult": (0, 3, 128),
             "hidden_limit": (0, 4, 2**29)}
    inputs = torch.empty(shape.get(invalid, (1, 4, 128)), dtype=torch.bfloat16, device="xpu")
    weight = torch.empty(4, 512, dtype=torch.float32, device="xpu")
    if invalid == "input_limit":
        inputs = torch.empty(1, dtype=torch.bfloat16, device="xpu").expand(2**22, 4, 128)
    elif invalid == "weight_limit":
        weight = torch.empty(1, dtype=torch.float32, device="xpu").expand(2**22, 512)
    scale = torch.ones(1, dtype=torch.float32, device="xpu")
    base = torch.ones(4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match=message):
        ihc_head(inputs, weight, scale, base, 1e-6, 1e-6)


def test_ihc_head_rejects_cpu_input():
    inputs = torch.empty(1, 4, 128, dtype=torch.bfloat16)
    weight = torch.empty(4, 512, dtype=torch.float32, device="xpu")
    scale = torch.ones(1, dtype=torch.float32, device="xpu")
    base = torch.ones(4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="input must be on XPU"):
        ihc_head(inputs, weight, scale, base, 1e-6, 1e-6)


def test_ihc_post_rejects_input_size_overflow():
    x = torch.empty(1, 128, dtype=torch.bfloat16, device="xpu")
    residual = torch.empty(1, dtype=torch.bfloat16, device="xpu").expand(2**22, 4, 128)
    H_post = torch.empty(1, 4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="input size must fit int32"):
        ihc_post(x, residual, H_post)


@pytest.mark.parametrize("op", ["pre", "fused_post_pre"])
def test_ihc_rejects_cpu_rms_weight(op):
    residual = torch.empty(1, 4, 128, dtype=torch.bfloat16, device="xpu")
    weight = torch.empty(8, 512, dtype=torch.float32, device="xpu")
    scale = torch.ones(2, dtype=torch.float32, device="xpu")
    base = torch.ones(8, dtype=torch.float32, device="xpu")
    rms_weight = torch.ones(128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="rms_weight must be on the same XPU device as input"):
        if op == "pre":
            ihc_pre(residual, weight, scale, base, 1e-6, 1e-6, 1.0, rms_weight, 1e-6)
        else:
            ihc_fused_post_pre(
                torch.empty(1, 128, dtype=torch.bfloat16, device="xpu"),
                residual,
                torch.empty(1, 4, dtype=torch.float32, device="xpu"),
                weight, scale, base, 1e-6, 1e-6, 1.0, rms_weight, 1e-6,
            )
