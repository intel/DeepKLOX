# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

import deepklox

from .utils import get_scope_params, get_test_scope


pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU"),
    pytest.mark.skipif(
        not hasattr(deepklox._C, "hc_up_gate_mix"),
        reason="requires DEEPKLOX_ENABLED_KERNELS including hc",
    ),
]

DEVICE = "xpu"
HC = 4
U16 = 2.0**-8
U32 = 2.0**-24
# Native exp/recip in the sigmoid epilogue.
NATIVE_SIGMOID_ERR = 2.0**-10

# (hidden, rank): Qwen3.8-Flash-Next and Qwen4-35B-A3B.
SHAPES = [(2560, 320), (2048, 256)]

ROWS = get_scope_params(
    {"default": [1, 127, 255, 256, 257, 1000, 4096 + 17]},
    {"default": [1, 255, 256, 257]},
)
# Rows whose last 256-row tile starts at element 2^31 or later of combined.
LARGE_OFFSET_ROWS = {(2560, 320): 209_921, (2048, 256): 262_145}


def requires_xe3p():
    if not deepklox._C.is_xe3p():
        pytest.skip("hc_up_gate_mix runs on Xe3P only")


def make_inputs(rows: int, hidden: int, rank: int, seed: int | None = None):
    torch.manual_seed(rows if seed is None else seed)
    lora = torch.randn(rows, rank, device=DEVICE, dtype=torch.bfloat16)
    up_weight = (0.02 * torch.randn(HC * hidden, rank, device=DEVICE)).to(
        torch.bfloat16
    )
    combined = torch.randn(rows, HC * hidden, device=DEVICE, dtype=torch.bfloat16)
    rstd = torch.rand(rows, HC, device=DEVICE, dtype=torch.float32) + 0.5
    norm_weight = (0.1 * torch.randn(HC * hidden, device=DEVICE)).to(torch.bfloat16)
    return lora, up_weight, combined, rstd, norm_weight


def hc_up_gate_mix_reference(lora, up_weight, combined, rstd, norm_weight):
    """Return (ref, bound) in float64 derived from the fp32/bf16 dtype path.

    Each stream computes an fp32 rank-K dot product, passes it through native
    exp/recip sigmoid, multiplies by combined * rstd * (1 + w) in fp32,
    averages across hc_count streams, and rounds once to bf16.
    """
    rows, width = combined.shape
    hidden = width // HC
    rank = lora.shape[1]

    lora_d = lora.double()
    w_d = up_weight.double()
    acc = (lora_d @ w_d.t()).view(rows, HC, hidden)
    acc_mag = (lora_d.abs() @ w_d.abs().t()).view(rows, HC, hidden)
    gate = torch.sigmoid(acc)

    streams = combined.double().view(rows, HC, hidden)
    scale = rstd.double()[:, :, None] * (1.0 + norm_weight.double().view(HC, hidden))
    terms = streams * scale * gate
    ref = terms.mean(1)

    g_k = rank * U32 / (1.0 - rank * U32)
    d_gate = 0.25 * g_k * acc_mag + NATIVE_SIGMOID_ERR
    term_err = (streams * scale).abs() * (d_gate + 4.0 * U32) + HC * U32 * terms.abs()
    bound = U16 * ref.abs() + (1.0 + U16) * term_err.mean(1) + 2.0**-126
    return ref, bound


def assert_hc_up_gate_mix_close(out, lora, up_weight, combined, rstd, norm_weight):
    """Assert elementwise |out - ref| <= bound; returns max ratio."""
    ref, bound = hc_up_gate_mix_reference(lora, up_weight, combined, rstd, norm_weight)
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    ratio = (out.double() - ref).abs() / bound
    worst = ratio.max().item()
    assert worst <= 1.0, f"max |out - ref| / bound = {worst:.3f}"
    return worst


@pytest.mark.parametrize("hidden, rank", SHAPES)
@pytest.mark.parametrize("rows", ROWS)
def test_hc_up_gate_mix(rows, hidden, rank):
    requires_xe3p()
    inputs = make_inputs(rows, hidden, rank)
    out = deepklox.hc_up_gate_mix(*inputs, HC)
    assert_hc_up_gate_mix_close(out, *inputs)


@pytest.mark.skipif(get_test_scope() == "ci", reason="allocates about 5.5 GB per shape")
@pytest.mark.parametrize("hidden, rank", SHAPES)
def test_hc_up_gate_mix_offsets_past_int32(hidden, rank):
    """Row tiles that start past element 2^31 of combined, checked on the
    first tile and every row from one tile before that element on."""
    requires_xe3p()
    rows = LARGE_OFFSET_ROWS[(hidden, rank)]
    lora, up_weight, combined, rstd, norm_weight = make_inputs(rows, hidden, rank)
    out = deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, HC)
    first_tile = torch.arange(256, device=DEVICE)
    past_boundary = torch.arange(2**31 // (HC * hidden) - 256, rows, device=DEVICE)
    sample = torch.cat([first_tile, past_boundary])
    assert_hc_up_gate_mix_close(
        out[sample],
        lora[sample],
        up_weight,
        combined[sample],
        rstd[sample],
        norm_weight,
    )


@pytest.mark.parametrize("hidden, rank", SHAPES)
def test_hc_up_gate_mix_empty(hidden, rank):
    requires_xe3p()
    out = deepklox.hc_up_gate_mix(*make_inputs(0, hidden, rank), HC)
    assert out.shape == (0, hidden) and out.dtype == torch.bfloat16


@pytest.mark.parametrize("hidden, rank", SHAPES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_hc_up_gate_mix_max_bf16_no_overflow(hidden, rank, sign):
    """Extreme finite BF16 streams stay finite without early fp32 overflow."""
    requires_xe3p()
    rows = 4
    bf16_max = torch.finfo(torch.bfloat16).max
    lora = torch.zeros(rows, rank, device=DEVICE, dtype=torch.bfloat16)
    up_weight = torch.zeros(HC * hidden, rank, device=DEVICE, dtype=torch.bfloat16)
    norm_weight = torch.zeros(HC * hidden, device=DEVICE, dtype=torch.bfloat16)

    # All streams at max finite BF16 with rstd=1: summing before 1/HC overflows.
    combined = torch.full(
        (rows, HC * hidden), sign * bf16_max, device=DEVICE, dtype=torch.bfloat16
    )
    rstd = torch.ones(rows, HC, device=DEVICE, dtype=torch.float32)
    out = deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, HC)
    assert torch.isfinite(out).all()
    assert_hc_up_gate_mix_close(out, lora, up_weight, combined, rstd, norm_weight)

    # Single stream at max finite BF16 with rstd=8 and gate=0.5: applying gate
    # after combined * (rstd * scale) overflows bf16_max * 2 before halving.
    combined.zero_()
    combined[:, :hidden] = sign * bf16_max
    rstd.fill_(8.0)
    out = deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, HC)
    assert torch.isfinite(out).all()
    assert_hc_up_gate_mix_close(out, lora, up_weight, combined, rstd, norm_weight)


@pytest.mark.parametrize("hidden, rank", SHAPES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_hc_up_gate_mix_small_values_no_underflow(hidden, rank, sign):
    """Small rstd/combined/gate inputs avoid premature underflow to zero."""
    requires_xe3p()
    rows = 4
    bf16_max = torch.finfo(torch.bfloat16).max
    bf16_tiny = torch.finfo(torch.bfloat16).tiny
    rel_tol = U16 + NATIVE_SIGMOID_ERR
    norm_weight = torch.zeros(HC * hidden, device=DEVICE, dtype=torch.bfloat16)

    # Tiny rstd with small gate and large combined: folding gate into
    # (rstd * scale) underflows below fp32 min before multiplying combined.
    lora = torch.zeros(rows, rank, device=DEVICE, dtype=torch.bfloat16)
    up_weight = torch.zeros(HC * hidden, rank, device=DEVICE, dtype=torch.bfloat16)
    lora[:, 0] = 1.0
    up_weight[:, 0] = -25.0
    combined = torch.zeros(rows, HC * hidden, device=DEVICE, dtype=torch.bfloat16)
    combined[:, :hidden] = sign * (2.0**120)
    rstd = torch.full((rows, HC), 2.0**-120, device=DEVICE, dtype=torch.float32)
    out = deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, HC)
    ref, _ = hc_up_gate_mix_reference(lora, up_weight, combined, rstd, norm_weight)
    torch.testing.assert_close(out.double(), ref, rtol=rel_tol, atol=0.0)

    # Smallest normal combined and rstd boundary cases with gate=0.5.
    lora.zero_()
    up_weight.zero_()
    for comb_val, rstd_val in (
        (bf16_tiny, 8.0),
        (16.0, 2.0**-126),
        (bf16_max, 2.0**-126),
    ):
        combined.zero_()
        combined[:, :hidden] = sign * comb_val
        rstd.fill_(rstd_val)
        out = deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, HC)
        ref, _ = hc_up_gate_mix_reference(lora, up_weight, combined, rstd, norm_weight)
        torch.testing.assert_close(out.double(), ref, rtol=rel_tol, atol=0.0)


@pytest.mark.parametrize("hidden, rank", SHAPES)
def test_hc_up_gate_mix_tolerance_catches_bugs(hidden, rank):
    """The formula bound passes the kernel and rejects typical kernel bugs."""
    requires_xe3p()
    inputs = make_inputs(257, hidden, rank, seed=42)
    lora, up_weight, combined, rstd, norm_weight = inputs
    out = deepklox.hc_up_gate_mix(*inputs, HC)
    assert_hc_up_gate_mix_close(out, *inputs)

    ref, _ = hc_up_gate_mix_reference(*inputs)
    rows = combined.shape[0]
    gate = torch.sigmoid(lora.double() @ up_weight.double().t()).view(rows, HC, hidden)
    streams = combined.double().view(rows, HC, hidden)
    scale = rstd.double()[:, :, None] * (1.0 + norm_weight.double().view(HC, hidden))

    # 1. Dropped stream (stream 3 omitted from the mean).
    dropped_stream = (streams[:, :3] * scale[:, :3] * gate[:, :3]).sum(1) / HC
    # 2. Missing norm weight (using 1.0 instead of 1 + w).
    no_norm = (streams * rstd.double()[:, :, None] * gate).mean(1)
    # 3. Unwritten tail row (last row zeroed).
    tail_bug = ref.clone()
    tail_bug[-1] = 0.0
    # 4. BF16 intermediate rounding on every per-stream product.
    bf16_mid = (streams * scale * gate).to(torch.bfloat16).double().mean(1)

    for name, bad in (
        ("dropped_stream", dropped_stream),
        ("no_norm", no_norm),
        ("tail_bug", tail_bug),
        ("bf16_mid", bf16_mid),
    ):
        with pytest.raises(AssertionError, match="max \\|out - ref\\| / bound"):
            assert_hc_up_gate_mix_close(bad.to(torch.bfloat16), *inputs)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("hidden, rank", SHAPES)
def test_hc_up_gate_mix_xpu_graph(hidden, rank):
    """Capture once, rewrite inputs in place, replay, and match eager bit-for-bit."""
    requires_xe3p()
    rows = 257
    inputs = make_inputs(rows, hidden, rank, seed=101)
    lora, up_weight, combined, rstd, norm_weight = inputs

    # Warm up before capture.
    deepklox.hc_up_gate_mix(*inputs, HC)
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        captured_out = deepklox.hc_up_gate_mix(
            lora, up_weight, combined, rstd, norm_weight, HC
        )

    fresh = make_inputs(rows, hidden, rank, seed=202)
    for dst, src in zip(inputs, fresh):
        dst.copy_(src)
    graph.replay()
    eager = deepklox.hc_up_gate_mix(*inputs, HC)
    torch.testing.assert_close(captured_out, eager, atol=0.0, rtol=0.0)


def test_hc_up_gate_mix_rejected_inputs():
    """Every host precondition is enforced through the public wrapper."""
    requires_xe3p()
    lora, up_weight, combined, rstd, norm_weight = make_inputs(8, 2560, 320, seed=7)

    # Unsupported shape (rank mismatch).
    with pytest.raises(RuntimeError, match="supports hidden 2560"):
        deepklox.hc_up_gate_mix(
            lora[:, :256].contiguous(),
            up_weight[:, :256].contiguous(),
            combined,
            rstd,
            norm_weight,
            HC,
        )

    # Unsupported hc_count (width not divisible / hc_count != 4).
    with pytest.raises(RuntimeError, match="divisible by hc_count"):
        deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, norm_weight, 3)

    # Mismatched row / column / numel dimensions.
    with pytest.raises(RuntimeError, match="lora must be"):
        deepklox.hc_up_gate_mix(
            lora[:4].contiguous(), up_weight, combined, rstd, norm_weight, HC
        )
    with pytest.raises(RuntimeError, match="up_weight must be"):
        deepklox.hc_up_gate_mix(
            lora, up_weight[:128].contiguous(), combined, rstd, norm_weight, HC
        )
    with pytest.raises(RuntimeError, match="rstd must be"):
        deepklox.hc_up_gate_mix(
            lora, up_weight, combined, rstd[:4].contiguous(), norm_weight, HC
        )
    with pytest.raises(RuntimeError, match="norm_weight must have"):
        deepklox.hc_up_gate_mix(
            lora, up_weight, combined, rstd, norm_weight[:128].contiguous(), HC
        )

    # Wrong rank (dim != 2).
    with pytest.raises(RuntimeError, match="must be 2D"):
        deepklox.hc_up_gate_mix(
            lora.unsqueeze(0), up_weight, combined, rstd, norm_weight, HC
        )

    # Wrong dtypes.
    with pytest.raises(RuntimeError):
        deepklox.hc_up_gate_mix(
            lora.float(), up_weight, combined, rstd, norm_weight, HC
        )
    with pytest.raises(RuntimeError):
        deepklox.hc_up_gate_mix(lora, up_weight.half(), combined, rstd, norm_weight, HC)
    with pytest.raises(RuntimeError, match="rstd must be float32"):
        deepklox.hc_up_gate_mix(
            lora, up_weight, combined, rstd.to(torch.bfloat16), norm_weight, HC
        )

    # Wrong device (CPU, and another XPU if present).
    with pytest.raises(RuntimeError):
        deepklox.hc_up_gate_mix(lora.cpu(), up_weight, combined, rstd, norm_weight, HC)
    with pytest.raises(RuntimeError):
        deepklox.hc_up_gate_mix(lora, up_weight, combined.cpu(), rstd, norm_weight, HC)
    with pytest.raises(RuntimeError, match="same XPU device"):
        deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd.cpu(), norm_weight, HC)
    if torch.xpu.device_count() >= 2:
        other = torch.device(
            "xpu", (combined.device.index + 1) % torch.xpu.device_count()
        )
        with pytest.raises(RuntimeError):
            deepklox.hc_up_gate_mix(
                lora.to(other), up_weight, combined, rstd, norm_weight, HC
            )
        with pytest.raises(RuntimeError, match="same XPU device"):
            deepklox.hc_up_gate_mix(
                lora, up_weight, combined, rstd.to(other), norm_weight, HC
            )

    # Non-contiguous inputs (including N-contiguous up_weight).
    with pytest.raises(RuntimeError, match="must be contiguous"):
        deepklox.hc_up_gate_mix(
            lora[::2], up_weight, combined[::2], rstd[::2], norm_weight, HC
        )
    with pytest.raises(RuntimeError, match="must be contiguous"):
        deepklox.hc_up_gate_mix(
            lora, up_weight.t().contiguous().t(), combined, rstd, norm_weight, HC
        )
    strided_norm = torch.empty(
        norm_weight.numel() * 2, device=DEVICE, dtype=torch.bfloat16
    )[::2]
    with pytest.raises(RuntimeError, match="must be contiguous"):
        deepklox.hc_up_gate_mix(lora, up_weight, combined, rstd, strided_norm, HC)

    # Misaligned base pointers (offset by 1 bf16 element = 2 bytes, breaking 64B alignment).
    def misaligned(t: torch.Tensor) -> torch.Tensor:
        buf = torch.empty(t.numel() + 1, device=DEVICE, dtype=t.dtype)
        view = buf[1:].view_as(t)
        view.copy_(t)
        assert view.data_ptr() % 64 != 0
        return view

    with pytest.raises(RuntimeError, match="64-byte aligned"):
        deepklox.hc_up_gate_mix(
            misaligned(lora), up_weight, combined, rstd, norm_weight, HC
        )
    with pytest.raises(RuntimeError, match="64-byte aligned"):
        deepklox.hc_up_gate_mix(
            lora, misaligned(up_weight), combined, rstd, norm_weight, HC
        )
    with pytest.raises(RuntimeError, match="64-byte aligned"):
        deepklox.hc_up_gate_mix(
            lora, up_weight, misaligned(combined), rstd, norm_weight, HC
        )
