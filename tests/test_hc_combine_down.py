# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

import deepklox

from .utils import get_test_scope

pytestmark = [
    pytest.mark.skipif(
        not torch.xpu.is_available() or not deepklox._C.is_xe3p(),
        reason="requires an Xe3P (CRI) device",
    ),
    pytest.mark.skipif(
        not hasattr(deepklox._C, "hc_combine_down"),
        reason="requires DEEPKLOX_ENABLED_KERNELS including hc",
    ),
]

DEVICE = "xpu"
EPSILON = 1e-6
ROWS = [1, 17, 130, 257] if get_test_scope() == "ci" else [1, 17, 130, 257, 1000, 4097]


def reference(residual, block_output, injection, weight_t, hc, block_output2=None):
    """bf16 block output sum, fp32 combine rounded to bf16, rstd from the rounded values, and fp32
    per-stream products of the rounded combine (rounded to bf16 at the end)."""
    rows, width = residual.shape
    hidden = width // hc
    r = residual.float().view(rows, hc, hidden)
    if injection is None:
        gate = torch.ones(rows, hc, device=residual.device)
    else:
        gate = 2.0 * torch.sigmoid(injection.float() / hc)
    b = block_output.float()
    if block_output2 is not None:
        b = (b + block_output2.float()).to(torch.bfloat16).float()
    combined = torch.addcmul(r, b[:, None, :], gate[:, :, None])
    combined = combined.to(torch.bfloat16)
    cf = combined.float()
    rstd = torch.rsqrt(cf.square().mean(-1) + EPSILON)
    w = weight_t.float().view(hc, hidden, -1)
    partials = torch.einsum("rsk,skn->srn", cf, w)
    return combined.view(rows, width), rstd, partials


def make(rows, hidden, hc, cols, with_injection, seed=0, with_b2=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    residual = torch.randn(rows, hc * hidden, generator=g).to(DEVICE, torch.bfloat16)
    block_output = torch.randn(rows, hidden, generator=g).to(DEVICE, torch.bfloat16)
    injection = (
        torch.randn(rows, hc, generator=g).to(DEVICE, torch.bfloat16)
        if with_injection
        else None
    )
    weight_t = (torch.randn(hc * hidden, cols, generator=g) * 0.02).to(
        DEVICE, torch.bfloat16
    )
    block_output2 = (
        torch.randn(rows, hidden, generator=g).to(DEVICE, torch.bfloat16)
        if with_b2
        else None
    )
    return residual, block_output, injection, weight_t, block_output2


def check(rows, hidden, hc, cols, with_injection, with_b2, k_split, row_groups):
    residual, block_output, injection, weight_t, block_output2 = make(
        rows, hidden, hc, cols, with_injection, with_b2=with_b2
    )
    combined, rstd, partials = deepklox.hc_combine_down(
        residual,
        block_output,
        injection,
        weight_t,
        EPSILON,
        hc,
        block_output2,
        k_split,
        row_groups,
    )
    ref_c, ref_rstd, ref_p = reference(
        residual, block_output, injection, weight_t, hc, block_output2
    )
    assert combined.shape == residual.shape and combined.dtype == torch.bfloat16
    assert rstd.shape == (rows, hc) and rstd.dtype == torch.float32
    assert partials.shape == (hc, rows, cols) and partials.dtype == torch.bfloat16
    # The fused multiply-add and the gate's exp can land on the neighbouring
    # bf16 value: allow one bf16 ulp in combined.
    torch.testing.assert_close(combined.float(), ref_c.float(), atol=1e-6, rtol=2**-7)
    torch.testing.assert_close(rstd, ref_rstd, atol=0, rtol=1e-3)
    # rstd of the kernel's own combined (a 1-ulp combined flip moves rstd by
    # ~1 / hidden ulp): the reduction itself must be fp32-exact.
    own = combined.float().view(rows, hc, -1)
    own_rstd = torch.rsqrt(own.square().mean(-1) + EPSILON)
    torch.testing.assert_close(rstd, own_rstd, atol=0, rtol=1e-5)
    # Partials: fp32 accumulation, one bf16 rounding.
    scale = ref_p.abs().amax().item()
    torch.testing.assert_close(partials.float(), ref_p, atol=scale * 2**-8, rtol=2**-7)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("hidden,hc", [(2560, 4), (2048, 4), (512, 2), (96, 3)])
@pytest.mark.parametrize("cols", [272, 256, 336, 320])
@pytest.mark.parametrize("with_injection", [True, False])
@pytest.mark.parametrize("with_b2", [True, False])
def test_hc_combine_down_matches_reference(
    rows, hidden, hc, cols, with_injection, with_b2
):
    check(rows, hidden, hc, cols, with_injection, with_b2, 0, 0)


# Work-group shapes (K slices x row groups), incl. uneven K slices (96 = 3 chunks).
@pytest.mark.parametrize("rows", [1, 130, 4097])
@pytest.mark.parametrize(
    "hidden,hc,cols", [(2048, 4, 272), (2560, 4, 336), (96, 3, 272), (96, 3, 336)]
)
@pytest.mark.parametrize("shape", [(4, 4), (4, 3), (2, 8), (1, 8), (8, 4), (3, 2)])
def test_hc_combine_down_work_group_shapes(rows, hidden, hc, cols, shape):
    check(rows, hidden, hc, cols, True, True, *shape)


def test_hc_combine_down_rejects_bad_inputs():
    residual, block_output, injection, weight_t, _ = make(16, 2048, 4, 272, True)
    with pytest.raises(RuntimeError):
        deepklox.hc_combine_down(
            residual,
            block_output,
            injection,
            weight_t[:, :260].contiguous(),
            EPSILON,
            4,
        )
    with pytest.raises(RuntimeError):
        deepklox.hc_combine_down(
            residual, block_output, injection, weight_t, EPSILON, 4, None, 8, 8
        )
    with pytest.raises(RuntimeError):
        deepklox.hc_combine_down(
            residual,
            block_output,
            injection,
            weight_t,
            EPSILON,
            4,
            block_output[:8].contiguous(),
        )


@pytest.mark.parametrize("hidden,cols", [(2048, 272), (2560, 336)])
def test_hc_combine_down_no_injection_is_exact(hidden, cols):
    residual, block_output, _, weight_t, _ = make(300, hidden, 4, cols, False, seed=1)
    combined, _, _ = deepklox.hc_combine_down(
        residual, block_output, None, weight_t, EPSILON, 4
    )
    expected = (
        residual.float().view(300, 4, hidden) + block_output.float()[:, None, :]
    ).to(torch.bfloat16)
    assert torch.equal(combined.view(300, 4, hidden), expected)


@pytest.mark.parametrize("hidden,cols", [(2048, 272), (2560, 336)])
def test_hc_combine_down_empty(hidden, cols):
    residual, block_output, injection, weight_t, _ = make(0, hidden, 4, cols, True)
    combined, rstd, partials = deepklox.hc_combine_down(
        residual, block_output, injection, weight_t, EPSILON, 4
    )
    assert combined.shape == (0, 4 * hidden) and rstd.shape == (0, 4)
    assert partials.shape == (4, 0, cols)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize(
    "hidden,cols", [(2048, 272), (2048, 256), (2560, 336), (2560, 320)]
)
@pytest.mark.parametrize("with_injection", [True, False])
@pytest.mark.parametrize("with_b2", [True, False])
@pytest.mark.parametrize("k_split,row_groups", [(0, 0), (2, 8)])
def test_hc_combine_down_xpu_graph(
    hidden, cols, with_injection, with_b2, k_split, row_groups
):
    """Capture once, rewrite the inputs in place, replay, and match eager exactly."""
    rows, hc = 257, 4
    inputs = make(rows, hidden, hc, cols, with_injection, seed=101, with_b2=with_b2)
    residual, block_output, injection, weight_t, block_output2 = inputs

    def run():
        return deepklox.hc_combine_down(
            residual,
            block_output,
            injection,
            weight_t,
            EPSILON,
            hc,
            block_output2,
            k_split,
            row_groups,
        )

    # Warm up before capture.
    run()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        captured = run()

    fresh = make(rows, hidden, hc, cols, with_injection, seed=202, with_b2=with_b2)
    for dst, src in zip(inputs, fresh):
        if dst is not None:
            dst.copy_(src)
    graph.replay()
    eager = run()
    for got, want in zip(captured, eager):
        torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "case",
    [
        "hidden_not_32",
        "cols",
        "cols_304",
        "cols_352",
        "dtype",
        "noncontiguous",
        "block_output_shape",
        "injection_shape",
    ],
)
def test_hc_combine_down_rejects(case):
    hc, hidden, cols = 4, 2048, 272
    residual, block_output, injection, weight_t, _ = make(8, hidden, hc, cols, True)
    if case == "hidden_not_32":
        residual, block_output, injection, weight_t, _ = make(8, 48, hc, cols, True)
    elif case == "cols":
        weight_t = weight_t[:, :240].contiguous()
    elif case == "cols_304":
        _, _, _, weight_t, _ = make(8, hidden, hc, 304, True)
    elif case == "cols_352":
        _, _, _, weight_t, _ = make(8, hidden, hc, 352, True)
    elif case == "dtype":
        residual = residual.half()
    elif case == "noncontiguous":
        residual = residual.t().contiguous().t()
    elif case == "block_output_shape":
        block_output = block_output[:, :1024].contiguous()
    elif case == "injection_shape":
        injection = injection[:, :2].contiguous()
    with pytest.raises(RuntimeError):
        deepklox.hc_combine_down(
            residual, block_output, injection, weight_t, EPSILON, hc
        )


def offset_view(t, offset):
    """Contiguous copy of t starting `offset` elements into a larger allocation."""
    buf = torch.empty(t.numel() + 64, dtype=t.dtype, device=t.device)
    view = buf[offset : offset + t.numel()].view(t.shape)
    view.copy_(t)
    return view


@pytest.mark.parametrize("cols", [272, 336])
@pytest.mark.parametrize(
    "name", ["residual", "block_output", "weight_t", "block_output2"]
)
@pytest.mark.parametrize("offset", [1, 2])
def test_hc_combine_down_offset_views(cols, name, offset):
    hc, hidden, rows = 2, 512, 130
    residual, block_output, injection, weight_t, block_output2 = make(
        rows, hidden, hc, cols, True, with_b2=True
    )
    args = {
        "residual": residual,
        "block_output": block_output,
        "weight_t": weight_t,
        "block_output2": block_output2,
    }
    args[name] = offset_view(args[name], offset)

    def run():
        return deepklox.hc_combine_down(
            args["residual"],
            args["block_output"],
            injection,
            args["weight_t"],
            EPSILON,
            hc,
            args["block_output2"],
        )

    if offset % 2:
        # Not 4-byte aligned: rejected.
        with pytest.raises(RuntimeError):
            run()
        return
    combined, rstd, partials = run()
    ref_c, ref_rstd, ref_p = reference(
        residual, block_output, injection, weight_t, hc, block_output2
    )
    torch.testing.assert_close(combined.float(), ref_c.float(), atol=1e-6, rtol=2**-7)
    torch.testing.assert_close(rstd, ref_rstd, atol=0, rtol=1e-3)
    scale = ref_p.abs().amax().item()
    torch.testing.assert_close(partials.float(), ref_p, atol=scale * 2**-8, rtol=2**-7)


def test_hc_combine_down_rejects_rows_over_height_limit():
    rows, hidden = (1 << 24) + 1, 32
    residual = torch.empty(rows, hidden, device=DEVICE, dtype=torch.bfloat16)
    block_output = torch.empty(rows, hidden, device=DEVICE, dtype=torch.bfloat16)
    weight_t = torch.empty(hidden, 256, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="height limit"):
        deepklox.hc_combine_down(residual, block_output, None, weight_t, EPSILON, 1)
