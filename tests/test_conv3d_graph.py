# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""conv3d_cl / conv3d_cf under XPU graph capture.

Each case (one per kernel variant the launch picks from the shapes: column tile, frame sources, residual, 2-D batch,
padding-0 tap parity) is captured once. Before each replay its inputs, cached frames, bias and residual are rewritten
in place; the replay must match an eager run on the same tensors bit for bit and the fp32 reference within the bound
of conv3d_test_utils.
"""

# ruff: noqa: E731 (one-line case builders)
import pytest
import torch

import deepklox
from deepklox import (
    conv3d_cf,
    conv3d_cf_prepare_weight,
    conv3d_cl,
    conv3d_cl_prepare_weight,
)

from .conv3d_test_utils import assert_conv_close

DEVICE = "xpu"

pytestmark = pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)


def _rand(*shape, seed, fmt=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = torch.randn(*shape, generator=g).to(DEVICE, torch.bfloat16)
    return t if fmt is None else t.contiguous(memory_format=fmt)


def _weight(cout, cin, kd, seed, dims=5):
    g = torch.Generator(device="cpu").manual_seed(seed)
    shape = (cout, cin, kd, 3, 3) if dims == 5 else (cout, cin, 3, 3)
    return (torch.randn(*shape, generator=g) / (cin * kd * 9) ** 0.5).to(
        DEVICE, torch.bfloat16
    )


def _full(x, x_prev, zero_frames, fmt=None):
    """The concatenated temporal input [zeros | x_prev | x]."""
    parts = [torch.zeros_like(x[:, :, :1]).expand(-1, -1, zero_frames, -1, -1)]
    parts += [x_prev] if x_prev is not None else []
    full = torch.cat(parts + [x], dim=2)
    return full.contiguous() if fmt is None else full.contiguous(memory_format=fmt)


CL3 = torch.channels_last_3d


def _cl_frames_residual():
    x, xp = (
        _rand(1, 96, 3, 5, 40, seed=0, fmt=CL3),
        _rand(1, 96, 1, 5, 40, seed=1, fmt=CL3),
    )
    w, b, r = (
        _weight(96, 96, 3, seed=2),
        _rand(96, seed=3),
        _rand(1, 96, 3, 5, 40, seed=4, fmt=CL3),
    )
    wp = conv3d_cl_prepare_weight(w)
    run = lambda: conv3d_cl(
        x, wp, b, kd=3, padding=1, x_prev=xp, zero_frames=1, residual=r
    )
    ref = lambda: dict(x=_full(x, xp, 1, CL3), w=w, bias=b, residual=r, padding=1)
    return run, [x, xp, b, r], ref


def _cl_2d_batch():
    x = _rand(3, 64, 9, 20, seed=5, fmt=torch.channels_last)
    w, b = _weight(192, 64, 1, seed=6, dims=4), _rand(192, seed=7)
    wp = conv3d_cl_prepare_weight(w)
    run = lambda: conv3d_cl(x, wp, b, kd=1, padding=0)
    ref = lambda: dict(x=x, w=w, bias=b, padding=0)
    return run, [x, b], ref


def _cl_narrow_fp32_bias():
    x = _rand(1, 32, 4, 6, 33, seed=8, fmt=CL3)
    w, b = _weight(8, 32, 3, seed=9), torch.randn(8, device=DEVICE)
    wp = conv3d_cl_prepare_weight(w)
    run = lambda: conv3d_cl(x, wp, b, kd=3, padding=1, cout=8)
    ref = lambda: dict(x=x, w=w, bias=b, padding=1)
    return run, [x, b], ref


def _cf_frames():
    x, xp = _rand(1, 96, 3, 5, 64, seed=10), _rand(1, 96, 1, 5, 64, seed=11)
    w, b = _weight(96, 96, 3, seed=12), _rand(96, seed=13)
    wp = conv3d_cf_prepare_weight(w)
    run = lambda: conv3d_cf(x, wp, b, kd=3, padding=1, x_prev=xp, zero_frames=1)
    ref = lambda: dict(x=_full(x, xp, 1), w=w, bias=b, padding=1)
    return run, [x, xp, b], ref


def _cf_padding0(offset):
    def case():
        cin, t, hin, win = 32, 3, 6, 68
        n = cin * t * hin * win
        buf = _rand(n + 1, seed=14)
        x = buf.as_strided(
            (1, cin, t, hin, win), (n, t * hin * win, hin * win, win, 1), offset
        )
        w, b = _weight(64, cin, 3, seed=15), _rand(64, seed=16)
        wp = conv3d_cf_prepare_weight(w)
        run = lambda: conv3d_cf(x, wp, b, kd=3, padding=0)
        ref = lambda: dict(x=x, w=w, bias=b, padding=0)
        return run, [x, b], ref

    return case


def _cf_narrow_2d_batch():
    x = _rand(4, 96, 9, 64, seed=17)
    w, b = _weight(3, 96, 1, seed=18, dims=4), _rand(3, seed=19)
    wp = conv3d_cf_prepare_weight(w)
    run = lambda: conv3d_cf(x, wp, b, kd=1, padding=1)
    ref = lambda: dict(x=x, w=w, bias=b, padding=1)
    return run, [x, b], ref


CASES = {
    "cl_frames_residual": ("conv3d_cl_fwd", _cl_frames_residual),
    "cl_2d_batch": ("conv3d_cl_fwd", _cl_2d_batch),
    "cl_narrow_fp32_bias": ("conv3d_cl_fwd", _cl_narrow_fp32_bias),
    "cf_frames": ("conv3d_cf_fwd", _cf_frames),
    "cf_padding0_parity0": ("conv3d_cf_fwd", _cf_padding0(0)),
    "cf_padding0_parity1": ("conv3d_cf_fwd", _cf_padding0(1)),
    "cf_narrow_2d_batch": ("conv3d_cf_fwd", _cf_narrow_2d_batch),
}


@pytest.mark.parametrize("case", list(CASES))
def test_conv3d_graph_replay(case):
    op, make = CASES[case]
    if not torch.xpu.is_available() or not hasattr(deepklox._C, op):
        pytest.skip("needs an XPU and a deepklox build with the conv3d kernel group")
    if not deepklox._C.is_xe3p():
        pytest.skip("conv3d is supported on CRI (Xe3P) only")
    torch.manual_seed(0)
    run, inputs, ref = make()

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for step in range(3):
        # The captured kernels (and the bias copy to fp32) must read the inputs at replay time.
        factor = 0.5 if step % 2 else -0.75
        for t in inputs:
            t.copy_((t.float() * factor).to(t.dtype))
        graph.replay()
        torch.xpu.synchronize()
        assert torch.equal(static_out, run())
        assert_conv_close(static_out, **ref())
