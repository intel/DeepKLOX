# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness tests for the channels-last BF16 conv3d (Xe3P/CRI).

Reference: fp32 F.conv3d / F.conv2d on the bf16 inputs and weights, compared with the bound derived in
conv3d_test_utils (one bf16 rounding plus fp32 summation order). Run:
    pytest -q tests/test_conv3d_cl.py
"""

import pytest
import torch

import deepklox
from deepklox import conv3d_cl, conv3d_cl_prepare_weight, conv3d_cl_supported

from .conv3d_test_utils import assert_conv_close, injected_bugs
from .utils import get_scope_params

DEVICE = "xpu"

# (Cin, Cout, D, H, W, kd), output sizes: odd spatial sizes, rows of whole and partial sub-group tiles, a one-row
# output, every column block (96 x 1/2/4, 64 x 1/2/4, masked 64 tail, two column blocks, 16 for Cout <= 16), Cout below
# the packed weight width, both temporal kernel sizes.
CI_SHAPES = [
    (32, 96, 2, 7, 13, 3),
    (64, 192, 1, 9, 35, 3),
    (32, 384, 2, 5, 17, 3),
    (64, 768, 1, 4, 9, 3),
    (32, 64, 3, 6, 11, 3),
    (96, 128, 1, 8, 8, 3),
    (32, 256, 2, 3, 40, 3),
    (32, 40, 2, 5, 7, 3),
    (64, 96, 3, 9, 21, 1),
    (32, 192, 2, 7, 5, 1),
    (32, 384, 1, 3, 80, 3),
    (32, 96, 1, 1, 70, 3),
    (96, 3, 2, 6, 130, 3),
    (32, 16, 1, 5, 64, 1),
    (64, 8, 2, 4, 9, 3),
    (32, 20, 1, 3, 33, 3),
]
# Wan2.2 VAE decoder shapes at 720p (one latent-frame chunk).
FULL_SHAPES = CI_SHAPES + [
    (96, 96, 4, 720, 1280, 3),
    (192, 192, 4, 360, 640, 3),
    (384, 384, 2, 180, 320, 3),
    (384, 384, 4, 90, 160, 3),
    (192, 96, 4, 720, 1280, 1),
    (96, 3, 4, 720, 1280, 3),
]
SHAPES = get_scope_params({"default": FULL_SHAPES}, {"default": CI_SHAPES})


def _require_xe3p():
    if not torch.xpu.is_available() or not hasattr(deepklox._C, "conv3d_cl_fwd"):
        pytest.skip("needs an XPU and a deepklox build with the conv3d kernel group")
    if not deepklox._C.is_xe3p():
        pytest.skip("conv3d_cl is supported on CRI (Xe3P) only")


def _inputs(cin, cout, d, h, w, kd, batch=1, seed=0, padding=0):
    """Input for an output of [d, h, w] with spatial padding ``padding``."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    hin, win = h + 2 - 2 * padding, w + 2 - 2 * padding
    x = torch.randn(batch, cin, d + kd - 1, hin, win, generator=g).to(
        DEVICE, torch.bfloat16
    )
    wt = (
        torch.randn(cout, cin, kd, 3, 3, generator=g) * (1.0 / (cin * kd * 9) ** 0.5)
    ).to(DEVICE, torch.bfloat16)
    b = torch.randn(cout, generator=g).to(DEVICE, torch.bfloat16)
    return x.contiguous(memory_format=torch.channels_last_3d), wt, b


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("padding", [0, 1])
def test_conv3d_cl(shape, with_bias, padding):
    _require_xe3p()
    cin, cout, d, h, w, kd = shape
    x, wt, b = _inputs(cin, cout, d, h, w, kd, padding=padding)
    bias = b if with_bias else None
    assert conv3d_cl_supported(x, wt, padding)
    y = conv3d_cl(
        x, conv3d_cl_prepare_weight(wt), bias, kd=kd, padding=padding, cout=cout
    )
    assert y.is_contiguous(memory_format=torch.channels_last_3d)
    assert_conv_close(y, x, wt, bias, padding=padding)


@pytest.mark.parametrize("padding", [0, 1])
def test_conv2d_batch(padding):
    _require_xe3p()
    x5, wt5, b = _inputs(64, 96, 1, 9, 20, 1, batch=3, padding=padding)
    x = x5[:, :, 0].contiguous(memory_format=torch.channels_last)
    wt = wt5[:, :, 0]
    assert conv3d_cl_supported(x, wt, padding)
    y = conv3d_cl(x, conv3d_cl_prepare_weight(wt), b, kd=1, padding=padding)
    assert y.is_contiguous(memory_format=torch.channels_last)
    assert_conv_close(y, x, wt, b, padding=padding)


def test_conv3d_batch_kd1():
    _require_xe3p()
    x, wt, b = _inputs(32, 64, 2, 6, 10, 1, batch=2, padding=1)
    y = conv3d_cl(x, conv3d_cl_prepare_weight(wt), b, kd=1, padding=1)
    assert_conv_close(y, x, wt, b, padding=1)


def test_rejected_inputs():
    _require_xe3p()
    x, wt, b = _inputs(48, 96, 2, 5, 5, 3)  # Cin not a multiple of 32
    assert not conv3d_cl_supported(x, wt)
    with pytest.raises(RuntimeError):
        conv3d_cl(x, conv3d_cl_prepare_weight(wt), b, kd=3)
    x, wt, b = _inputs(32, 96, 2, 5, 5, 3)
    assert not conv3d_cl_supported(x.contiguous(), wt)  # channels-first
    with pytest.raises(RuntimeError):
        conv3d_cl(x.contiguous(), conv3d_cl_prepare_weight(wt), b, kd=3)
    x2, wt2, _ = _inputs(
        32, 96, 2, 5, 5, 3, batch=2
    )  # batch > 1 with a temporal kernel
    assert not conv3d_cl_supported(x2, wt2)
    assert not conv3d_cl_supported(x, wt, 2)  # padding 2
    with pytest.raises(RuntimeError):
        conv3d_cl(x, conv3d_cl_prepare_weight(wt), b, kd=3, padding=2)
    assert not conv3d_cl_supported(x, wt.float())  # fp32 weights
    assert not conv3d_cl_supported(x, wt.cpu())  # weights on another device


def test_rejected_layouts_and_outputs():
    """Inputs and outputs that are folded into frames are checked before folding; out must not alias x."""
    _require_xe3p()
    x5, wt5, b = _inputs(32, 64, 1, 6, 10, 1, batch=2, padding=1)
    wp = conv3d_cl_prepare_weight(wt5)
    with pytest.raises(ValueError):  # batched kd = 1 input, channels-first
        conv3d_cl(x5.contiguous(), wp, b, kd=1, padding=1)
    x4 = x5[:, :, 0].contiguous(memory_format=torch.channels_last)
    with pytest.raises(ValueError):  # 2-D input, channels-first
        conv3d_cl(x4.contiguous(), wp, b, kd=1, padding=1)
    with pytest.raises(ValueError):  # channels-first out
        conv3d_cl(x4, wp, b, kd=1, padding=1, out=torch.empty_like(x4.contiguous()))
    with pytest.raises(ValueError):  # wrong out shape with enough storage
        conv3d_cl(x4, wp, b, kd=1, padding=1, out=torch.empty_like(x4)[:1])
    x, wt, b = _inputs(32, 32, 2, 6, 10, 1, padding=1)
    with pytest.raises(RuntimeError):  # in place: other work-groups still read x
        conv3d_cl(x, conv3d_cl_prepare_weight(wt), b, kd=1, padding=1, out=x)


def test_surface_limits():
    """Packed weight rows of 2^24 bytes or more (Cout >= 2^23) exceed a block-2D surface pitch."""
    _require_xe3p()
    cout = 1 << 23
    x, _, _ = _inputs(32, 8, 1, 1, 1, 1, padding=1)
    wt = torch.empty(1, device=DEVICE, dtype=torch.bfloat16).expand(cout, 32, 1, 3, 3)
    assert not conv3d_cl_supported(x, wt, 1)
    assert conv3d_cl_supported(x, wt[: cout - 8], 1)
    if torch.xpu.get_device_properties(x.device).total_memory < (16 << 30):
        pytest.skip("needs 16 GiB for a 2^23-wide packed weight")
    wp = torch.empty(9 * 32, cout, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="2\\^23"):
        conv3d_cl(x, wp, None, kd=1, padding=1)


def test_tolerance_catches_bugs():
    """The bound of conv3d_test_utils passes the kernel and rejects typical bugs on the same inputs."""
    _require_xe3p()
    x, wt, b = _inputs(96, 96, 2, 6, 20, 3, padding=1)
    y = conv3d_cl(x, conv3d_cl_prepare_weight(wt), b, kd=3, padding=1)
    assert_conv_close(y, x, wt, b, padding=1)
    for bug, out in injected_bugs(x, wt, b, 1).items():
        with pytest.raises(AssertionError):
            assert_conv_close(out, x, wt, b, padding=1)
        print(bug, "rejected")


def _cl3(*shape, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(*shape, generator=g)
        .to(DEVICE, torch.bfloat16)
        .contiguous(memory_format=torch.channels_last_3d)
    )


@pytest.mark.parametrize("cin,cout,w", [(96, 96, 70), (64, 192, 33), (96, 3, 64)])
@pytest.mark.parametrize("zero_frames,tp", [(2, 0), (1, 1), (0, 2), (0, 0)])
def test_frame_sources(cin, cout, w, zero_frames, tp):
    """[zeros | x_prev | x] read in place equals the conv of the concatenated input, bit for bit."""
    _require_xe3p()
    x, xp = (
        _cl3(1, cin, 3, 5, w, seed=1),
        _cl3(1, cin, tp, 5, w, seed=2) if tp else None,
    )
    wt = (
        torch.randn(cout, cin, 3, 3, 3, generator=torch.Generator().manual_seed(3))
        / (cin * 27) ** 0.5
    ).to(DEVICE, torch.bfloat16)
    b = torch.randn(cout, device=DEVICE, dtype=torch.bfloat16)
    parts = (
        [torch.zeros_like(x[:, :, :1]).expand(-1, -1, zero_frames, -1, -1)]
        if zero_frames
        else []
    )
    parts += [xp] if tp else []
    full = torch.cat(parts + [x], dim=2).contiguous(
        memory_format=torch.channels_last_3d
    )
    wp = conv3d_cl_prepare_weight(wt)
    y = conv3d_cl(
        x, wp, b, kd=3, padding=1, cout=cout, x_prev=xp, zero_frames=zero_frames
    )
    assert torch.equal(y, conv3d_cl(full, wp, b, kd=3, padding=1, cout=cout))
    assert_conv_close(y, full, wt, b, padding=1)


@pytest.mark.parametrize(
    "cin,cout,w,kd",
    [
        (96, 96, 64, 3),
        (32, 384, 80, 3),
        (64, 96, 37, 3),
        (96, 3, 64, 3),
        (32, 40, 20, 1),
    ],
)
def test_residual_and_fp32_bias(cin, cout, w, kd):
    """out = conv + bias + residual with one rounding (block-2D residual loads for full tiles, scalar for tails)."""
    _require_xe3p()
    x = _cl3(1, cin, 2 + kd - 1, 6, w, seed=4)
    wt = (
        torch.randn(cout, cin, kd, 3, 3, generator=torch.Generator().manual_seed(5))
        / (cin * kd * 9) ** 0.5
    ).to(DEVICE, torch.bfloat16)
    b = torch.randn(cout, device=DEVICE, dtype=torch.float32)
    r = _cl3(1, cout, 2, 6, w, seed=6)
    y = conv3d_cl(
        x, conv3d_cl_prepare_weight(wt), b, kd=kd, padding=1, cout=cout, residual=r
    )
    assert_conv_close(y, x, wt, b, residual=r, padding=1)
