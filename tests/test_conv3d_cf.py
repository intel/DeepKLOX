# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness tests for the channels-first BF16 conv3d (Xe3P/CRI).

The kernel sums in oneDNN's channels-first order (16-channel block, then kd, kh, kw), so on the Wan2.2 VAE decoder
shapes (full scope) its output is compared bit for bit with F.conv3d / F.conv2d on channels-first tensors. Small
shapes (CI scope) are compared with an fp32 reference and the bound derived in conv3d_test_utils, since oneDNN may pick
another algorithm for them. Run:
    pytest -q tests/test_conv3d_cf.py
"""

import pytest
import torch
import torch.nn.functional as F

import deepklox
from deepklox import conv3d_cf, conv3d_cf_prepare_weight, conv3d_cf_supported

from .conv3d_test_utils import assert_conv_close, injected_bugs
from .utils import get_scope_params

DEVICE = "xpu"

# (Cin, Cout, T, Hin, Win, padding, kd): partial pixel tiles, Cout tails (96-wide and 32-wide tiles), Cin = 16,
# padding 0 (rows not 64-byte aligned), both temporal kernel sizes.
CI_SHAPES = [
    (32, 96, 3, 5, 64, 1, 3),
    (16, 96, 4, 3, 128, 1, 3),
    (32, 40, 3, 4, 34, 0, 3),
    (48, 192, 3, 6, 68, 0, 3),
    (32, 3, 3, 4, 64, 1, 3),
    (64, 200, 3, 3, 96, 1, 3),
    (32, 64, 1, 5, 160, 1, 1),
]
# Wan2.2 VAE decoder shapes at 720p (bit-identical to oneDNN channels-first).
WAN_SHAPES = [
    (96, 96, 6, 720, 1280, 1, 3),
    (96, 96, 6, 722, 1282, 0, 3),
    (192, 192, 6, 360, 640, 1, 3),
    (384, 384, 4, 180, 320, 1, 3),
    (384, 384, 3, 90, 160, 1, 3),
    (384, 384, 3, 92, 162, 0, 3),
    (192, 384, 4, 180, 320, 1, 3),
    (96, 3, 6, 720, 1280, 1, 3),
    (16, 384, 3, 90, 160, 1, 3),
]
SHAPES = get_scope_params({"default": CI_SHAPES + WAN_SHAPES}, {"default": CI_SHAPES})


def _require_xe3p():
    if not torch.xpu.is_available() or not hasattr(deepklox._C, "conv3d_cf_fwd"):
        pytest.skip("needs an XPU and a deepklox build with the conv3d kernel group")
    if not deepklox._C.is_xe3p():
        pytest.skip("conv3d_cf is supported on CRI (Xe3P) only")


def _rand(*shape, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(*shape, generator=g).to(DEVICE, torch.bfloat16)


def _weight(cout, cin, kd, seed=1, dims=5):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shape = (cout, cin, kd, 3, 3) if dims == 5 else (cout, cin, 3, 3)
    return (torch.randn(*shape, generator=g) / (cin * kd * 9) ** 0.5).to(
        DEVICE, torch.bfloat16
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_conv3d_cf(shape):
    _require_xe3p()
    cin, cout, t, hin, win, p, kd = shape
    x, w, b = (
        _rand(1, cin, t, hin, win, seed=0),
        _weight(cout, cin, kd),
        _rand(cout, seed=2),
    )
    assert conv3d_cf_supported(x, w, p)
    y = conv3d_cf(x, conv3d_cf_prepare_weight(w), b, kd=kd, padding=p)
    ref = F.conv3d(x, w, b, padding=(0, p, p))
    assert y.shape == ref.shape and y.is_contiguous()
    if shape in WAN_SHAPES:
        assert torch.equal(y, ref)
    else:
        assert_conv_close(y, x, w, b, padding=p)


def test_padding0_both_parities():
    """Padding 0 with the input base at either 4-byte parity (the two tap-shift variants)."""
    _require_xe3p()
    cin, cout, t, hin, win = 32, 64, 3, 6, 68
    w, b = _weight(cout, cin, 3), _rand(cout, seed=13)
    wp = conv3d_cf_prepare_weight(w)
    n = cin * t * hin * win
    buf = _rand(n + 1, seed=14)
    for off in (0, 1):
        x = buf.as_strided(
            (1, cin, t, hin, win), (n, t * hin * win, hin * win, win, 1), off
        )
        assert conv3d_cf_supported(x, w, 0)
        y = conv3d_cf(x, wp, b, kd=3, padding=0)
        assert_conv_close(y, x, w, b, padding=0)


@pytest.mark.parametrize("zero_frames,tp", [(2, 0), (1, 1), (0, 2)])
def test_frame_sources(zero_frames, tp):
    """[zeros | x_prev | x] read in place equals the conv of the concatenated input, bit for bit."""
    _require_xe3p()
    x, w, b = _rand(1, 96, 3, 5, 64, seed=3), _weight(96, 96, 3), _rand(96, seed=4)
    xp = _rand(1, 96, tp, 5, 64, seed=5) if tp else None
    parts = (
        [torch.zeros_like(x[:, :, :1]).expand(-1, -1, zero_frames, -1, -1)]
        if zero_frames
        else []
    )
    full = torch.cat(parts + ([xp] if tp else []) + [x], dim=2).contiguous()
    wp = conv3d_cf_prepare_weight(w)
    assert conv3d_cf_supported(x, w, 1, x_prev=xp, zero_frames=zero_frames)
    y = conv3d_cf(x, wp, b, kd=3, padding=1, x_prev=xp, zero_frames=zero_frames)
    assert torch.equal(y, conv3d_cf(full, wp, b, kd=3, padding=1))


@pytest.mark.parametrize("n,cin,cout,h,w", [(3, 32, 64, 9, 64), (4, 192, 96, 24, 128)])
def test_conv2d_batch(n, cin, cout, h, w):
    """A [N, C, H, W] batch runs as frames with kd == 1."""
    _require_xe3p()
    x, wt, b = (
        _rand(n, cin, h, w, seed=6),
        _weight(cout, cin, 1, dims=4),
        _rand(cout, seed=7),
    )
    assert conv3d_cf_supported(x, wt, 1)
    y = conv3d_cf(x, conv3d_cf_prepare_weight(wt), b, kd=1, padding=1)
    assert y.is_contiguous()
    assert_conv_close(y, x, wt, b, padding=1)


def test_rejected_inputs():
    _require_xe3p()
    w = _weight(96, 40, 3)
    x = _rand(1, 40, 3, 5, 64, seed=8)  # Cin not a multiple of 16
    assert not conv3d_cf_supported(x, w, 1)
    w = _weight(96, 32, 3)
    x = _rand(1, 32, 3, 5, 64, seed=9)
    assert not conv3d_cf_supported(x, w, 2)  # padding 2
    assert not conv3d_cf_supported(
        x.contiguous(memory_format=torch.channels_last_3d), w, 1
    )  # not channels-first
    assert not conv3d_cf_supported(
        _rand(1, 32, 3, 5, 66, seed=10), w, 1
    )  # padding 1 rows not 64-byte aligned
    assert not conv3d_cf_supported(
        _rand(1, 32, 3, 5, 65, seed=11), w, 0
    )  # padding 0 with odd W
    with pytest.raises(RuntimeError):
        conv3d_cf(
            _rand(1, 32, 3, 5, 66, seed=12),
            conv3d_cf_prepare_weight(w),
            None,
            kd=3,
            padding=1,
        )
    assert not conv3d_cf_supported(x, w.float(), 1)  # fp32 weights
    assert not conv3d_cf_supported(x, w.cpu(), 1)  # weights on another device
    with pytest.raises(ValueError):  # wrong out shape with enough storage
        conv3d_cf(
            x,
            conv3d_cf_prepare_weight(w),
            None,
            kd=3,
            padding=1,
            out=_rand(2, 32, 1, 5, 64, seed=15),
        )
    x1 = _rand(1, 32, 2, 5, 64, seed=16)
    with pytest.raises(RuntimeError):  # in place: other work-groups still read x
        conv3d_cf(
            x1,
            conv3d_cf_prepare_weight(_weight(32, 32, 1)),
            None,
            kd=1,
            padding=1,
            out=x1,
        )


def test_surface_limits():
    """A packed weight row of 2^24 bytes or more (kd*9*Cin >= 2^23) exceeds a block-2D surface pitch."""
    _require_xe3p()
    cin = 310704  # 3 * 9 * cin = 8389008 >= 2^23
    x = _rand(1, cin, 3, 1, 32, seed=17)
    w = torch.empty(1, device=DEVICE, dtype=torch.bfloat16).expand(1, cin, 3, 3, 3)
    assert not conv3d_cf_supported(x, w, 1)
    assert conv3d_cf_supported(x[:, : cin - 16], w[:, : cin - 16], 1)
    wp = torch.empty(1, cin * 27, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="2\\^23"):
        conv3d_cf(x, wp, None, kd=3, padding=1)


def test_tolerance_catches_bugs():
    """The bound of conv3d_test_utils passes the kernel and rejects typical bugs on the same inputs."""
    _require_xe3p()
    x, w, b = _rand(1, 96, 4, 6, 64, seed=18), _weight(96, 96, 3), _rand(96, seed=19)
    y = conv3d_cf(x, conv3d_cf_prepare_weight(w), b, kd=3, padding=1)
    assert_conv_close(y, x, w, b, padding=1)
    for bug, out in injected_bugs(x, w, b, 1).items():
        with pytest.raises(AssertionError):
            assert_conv_close(out, x, w, b, padding=1)
        print(bug, "rejected")
