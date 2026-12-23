# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare MegaMOE expert bias and GPT-OSS SwiGLU against dequantized FP64 matmuls."""

import pytest
import torch

import deepklox
from deepklox import _C

from .mha_test_utils import is_xe3
from .test_megamoe import TOL, dequant, mxfp4_qdq, rel, silu_mul, weights

pytestmark = pytest.mark.skipif(
    not (is_xe3() and hasattr(_C, "megamoe_decode")),
    reason="megamoe_decode requires a CRI build with the moe kernel group",
)

DEV = "xpu"
# GPT-OSS 20b checkpoint dimensions and activation clamp.
H, I, E, K, LIMIT = 2880, 2880, 32, 4, 7.0  # noqa: E741 (I: intermediate size)


def _inputs(m, seed, experts=E):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    w13, s13, w2, s2 = weights(experts, H, I, gen)
    x = (torch.randn(m, H, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(experts, device=DEV, generator=gen)[:K] for _ in range(m)]
    ).int()
    wts = torch.rand(m, K, device=DEV, generator=gen)
    bias13 = (torch.randn(experts, 2 * I, device=DEV, generator=gen) * 0.1).float()
    bias2 = (torch.randn(experts, H, device=DEV, generator=gen) * 0.1).float()
    return gen, w13, s13, w2, s2, x, ids, wts, bias13, bias2


def reference_biased(
    x, ids, wts, w13, s13, w2, s2, bias13, bias2, limit=None, is_per_expert=False
):
    """``tests.test_megamoe.reference``, with bias13 / bias2 added in fp64 to each expert's fp32
    GEMM1 / GEMM2 output before the kernel's own one-time bf16 rounding (the activation for GEMM1,
    the final weighted sum for GEMM2)."""

    def cpu(v):
        return v.double().cpu()

    xq = cpu(mxfp4_qdq(x))
    y = torch.zeros(x.shape, dtype=torch.float64)
    sum_abs = torch.zeros_like(y)
    i = w13.shape[1] // 2
    for t in range(x.shape[0]):
        for e, wk in zip(ids[t].tolist(), wts[t].tolist()):
            if e < 0:
                continue
            gu = cpu(dequant(w13[e], s13[e])) @ xq[t] + cpu(bias13[e])
            if is_per_expert:
                gate, up = gu.bfloat16().float().split(i)
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
                activated = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).bfloat16()
            else:
                activated = silu_mul(gu[:i], gu[i:], limit)
            act = cpu(mxfp4_qdq(activated))
            down = cpu(dequant(w2[e], s2[e]))
            bias = cpu(bias2[e])
            o = down @ act + bias
            y[t] += wk * o
            sum_abs[t] += abs(wk) * (down.abs() @ act.abs() + bias.abs())
    # For matching FP4 codes, bound FP32 GEMM2 and mixture rounding, then BF16
    # output rounding. Allow up to one mixture partial per 32 columns per route.
    n = 2 * i + ids.shape[1] * (i // 32) + 2
    u = torch.finfo(torch.float32).eps / 2
    fp32_error = n * u / (1 - n * u) * sum_abs
    bound = fp32_error + torch.finfo(torch.bfloat16).eps / 2 * (y.abs() + fp32_error)
    return y, bound


def _assert_biased_close(out, ref, bound):
    actual = out.cpu().double()
    err = rel(actual, ref.bfloat16())
    assert err < TOL, err
    abs_err = (actual - ref).abs()
    assert torch.all(abs_err <= bound), (
        f"max absolute error: {abs_err.max().item():.6g}, "
        f"max excess over elementwise bound: {(abs_err - bound).max().item():.6g}"
    )


@pytest.mark.parametrize(
    ("m", "is_per_expert", "experts"),
    [
        (1, False, 32),
        (4, False, 32),
        (8, False, 32),
        (16, False, 32),
        (1, True, 32),
        (2, True, 32),
        (16, True, 32),
        (4, True, 128),
    ],
)
def test_megamoe_gptoss_bias_correctness(m, is_per_expert, experts):
    """Check both kernel capacities and a token with only remote expert picks."""
    _, w13, s13, w2, s2, x, ids, wts, bias13, bias2 = _inputs(m, 10_000 + m, experts)
    if is_per_expert and m == 2:
        ids[0, :] = -1
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, H)
    out = deepklox.megamoe_decode(
        x,
        p13,
        s13,
        p2,
        s2,
        ws,
        topk_ids=ids,
        topk_weights=wts,
        swiglu_limit=None if is_per_expert else LIMIT,
        bias13=bias13,
        bias2=bias2,
        is_per_expert=is_per_expert,
    )
    ref, bound = reference_biased(
        x, ids, wts, w13, s13, w2, s2, bias13, bias2, LIMIT, is_per_expert
    )
    _assert_biased_close(out, ref, bound)
    if is_per_expert and m == 2:
        assert torch.count_nonzero(out[0]) == 0


def test_megamoe_gptoss_graph_replay_reads_bias():
    e, h, i = 4, 256, 256
    gen = torch.Generator(device=DEV).manual_seed(1234)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    p13 = deepklox.prepack_moe_weights_xe3(w13)
    p2 = deepklox.prepack_moe_weights_xe3(w2)
    x = torch.randn(2, h, device=DEV, dtype=torch.bfloat16, generator=gen)
    ids = torch.tensor([[0, 2], [1, 2]], device=DEV, dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, device=DEV)
    bias13 = torch.zeros((e, 2 * i), device=DEV)
    bias2 = torch.zeros((e, h), device=DEV)
    ws = deepklox.megamoe_workspace(DEV, h)
    out = torch.empty_like(x)

    def decode():
        deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            out=out,
            topk_ids=ids,
            topk_weights=wts,
            bias13=bias13,
            bias2=bias2,
            is_per_expert=True,
        )

    decode()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        decode()
    for shift in (0.25, -0.5):
        bias13.fill_(shift)
        bias2.fill_(-shift)
        graph.replay()
        ref, bound = reference_biased(
            x, ids, wts, w13, s13, w2, s2, bias13, bias2, LIMIT, True
        )
        _assert_biased_close(out, ref, bound)

        if shift == 0.25:
            localized_error = ref.bfloat16()
            localized_error[0, 0] += 2 * bound[0, 0]
            assert rel(localized_error, ref.bfloat16()) < TOL
            assert ((localized_error.double() - ref).abs() > bound).any()
            for b13, b2 in (
                (torch.zeros_like(bias13), bias2),
                (bias13, torch.zeros_like(bias2)),
            ):
                unbiased, _ = reference_biased(
                    x, ids, wts, w13, s13, w2, s2, b13, b2, LIMIT, True
                )
                assert ((unbiased.bfloat16().double() - ref).abs() > bound).any()


def test_megamoe_gptoss_bias2_once_per_route():
    m, e, h, i = 16, 4, 256, 256
    w13 = torch.zeros((e, 2 * i, h // 2), device=DEV, dtype=torch.uint8)
    w2 = torch.zeros((e, h, i // 2), device=DEV, dtype=torch.uint8)
    s13 = torch.full((e, 2 * i, h // 32), 127, device=DEV, dtype=torch.uint8)
    s2 = torch.full((e, h, i // 32), 127, device=DEV, dtype=torch.uint8)
    x = torch.zeros((m, h), device=DEV, dtype=torch.bfloat16)
    ids = torch.arange(e, device=DEV, dtype=torch.int32).repeat(m, 1)
    wts = torch.tensor([0.5, 0.25, 0.125, 0.125], device=DEV).repeat(m, 1)
    wts[1::2] = wts[1::2].flip(-1)
    bias13 = torch.ones((e, 2 * i), device=DEV)
    bias2 = 8 * ids[0, :, None] + torch.arange(h, device=DEV) % 8
    bias2 = bias2.float()

    out = deepklox.megamoe_decode(
        x,
        deepklox.prepack_moe_weights_xe3(w13),
        s13,
        deepklox.prepack_moe_weights_xe3(w2),
        s2,
        deepklox.megamoe_workspace(DEV, h),
        topk_ids=ids,
        topk_weights=wts,
        bias13=bias13,
        bias2=bias2,
        is_per_expert=True,
    )
    # The weighted sums are exactly representable in BF16.
    expected = (wts.cpu()[:, :, None] * bias2.cpu()).sum(dim=1)
    torch.testing.assert_close(out.cpu().float(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("m", [1, 8])
def test_megamoe_gptoss_bias_changes_the_output(m):
    """The bias actually binds: dropping it (same inputs, same seed) gives a different result,
    or this test would pass even with a no-op bias add."""
    _, w13, s13, w2, s2, x, ids, wts, bias13, bias2 = _inputs(m, 20_000 + m)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, H)

    def call(b13, b2):
        return deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            swiglu_limit=LIMIT,
            bias13=b13,
            bias2=b2,
        )

    biased = call(bias13, bias2)
    unbiased = call(None, None)
    assert rel(biased, unbiased) > TOL


@pytest.mark.parametrize("m", [1, 4])
def test_megamoe_gptoss_bias_none_matches_baseline(m):
    """bias13 = bias2 = None (the default) matches a call that omits them, to the fp32-atomics
    run-dependent bit noise `tests.test_megamoe`'s own swiglu_limit test allows (1e-3): no
    behavior change for existing callers."""
    _, w13, s13, w2, s2, x, ids, wts, _, _ = _inputs(m, 30_000 + m)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, H)
    kw = dict(
        x=x,
        w13=p13,
        w13_scale=s13,
        w2=p2,
        w2_scale=s2,
        workspace=ws,
        topk_ids=ids,
        topk_weights=wts,
        swiglu_limit=LIMIT,
    )
    baseline = deepklox.megamoe_decode(**kw)
    explicit_none = deepklox.megamoe_decode(**kw, bias13=None, bias2=None)
    assert rel(baseline, explicit_none) < 1e-3


@pytest.mark.parametrize("m", [1, 2])
def test_megamoe_gptoss_bias_one_sided_rejected(m):
    """bias13 without bias2 (or the reverse) is rejected rather than silently zero-filling the
    other GEMM."""
    _, w13, s13, w2, s2, x, ids, wts, bias13, bias2 = _inputs(m, 40_000 + m)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, H)
    with pytest.raises(RuntimeError, match="is_per_expert requires bias13 and bias2"):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts, is_per_expert=True
        )
    with pytest.raises(RuntimeError, match="bias13 and bias2 must be given together"):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts, bias13=bias13
        )
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x, p13, s13, p2, s2, ws, topk_ids=ids, topk_weights=wts, bias2=bias2
        )


@pytest.fixture
def biased_decode_kwargs():
    e, h, i = 4, 128, 256
    gen = torch.Generator(device=DEV).manual_seed(1234)
    w13, s13, w2, s2 = weights(e, h, i, gen)
    return dict(
        x=torch.zeros((1, h), device=DEV, dtype=torch.bfloat16),
        w13=deepklox.prepack_moe_weights_xe3(w13),
        w13_scale=s13,
        w2=deepklox.prepack_moe_weights_xe3(w2),
        w2_scale=s2,
        workspace=deepklox.megamoe_workspace(DEV, h),
        topk_ids=torch.tensor([[0, 1]], device=DEV, dtype=torch.int32),
        topk_weights=torch.full((1, 2), 0.5, device=DEV),
        bias13=torch.zeros((e, 2 * i), device=DEV),
        bias2=torch.zeros((e, h), device=DEV),
    )


@pytest.mark.parametrize(
    "weight_dtype",
    [torch.bfloat16, torch.float16, torch.float8_e4m3fn],
    ids=["bf16", "fp16", "mxfp8"],
)
def test_megamoe_bias_rejects_weight_dtype(biased_decode_kwargs, weight_dtype):
    kw = biased_decode_kwargs
    e, h = kw["bias2"].shape
    i = kw["bias13"].size(1) // 2
    kw["w13"] = torch.empty((e, h, 2 * i), device=DEV, dtype=weight_dtype)
    kw["w2"] = torch.empty((e, i, h), device=DEV, dtype=weight_dtype)
    if weight_dtype == torch.float16:
        kw["x"] = kw["x"].half()
    with pytest.raises(RuntimeError, match="bias13 / bias2 take MXFP4 routed experts"):
        deepklox.megamoe_decode(**kw)


def test_megamoe_bias_rejects_prequantized_x(biased_decode_kwargs):
    kw = biased_decode_kwargs
    m, h = kw["x"].shape
    kw["x"] = torch.zeros((m, h // 2), device=DEV, dtype=torch.uint8)
    kw["x_scale"] = torch.full((m, h // 32), 127, device=DEV, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="bias13 / bias2 take MXFP4 routed experts"):
        deepklox.megamoe_decode(**kw)


@pytest.mark.parametrize("bias_name", ["bias13", "bias2"])
@pytest.mark.parametrize("invalid", ["dtype", "expert_count", "width", "noncontiguous"])
def test_megamoe_bias_rejects_invalid_bias(biased_decode_kwargs, bias_name, invalid):
    kw = biased_decode_kwargs
    bias = kw[bias_name]
    if invalid == "dtype":
        bias = bias.bfloat16()
    elif invalid == "expert_count":
        bias = bias[:-1]
    elif invalid == "width":
        bias = bias[:, :-1].contiguous()
    else:
        e, n = bias.shape
        bias = torch.zeros((n, e), device=DEV).t()
    kw[bias_name] = bias
    with pytest.raises(RuntimeError, match=f"{bias_name} must be contiguous fp32"):
        deepklox.megamoe_decode(**kw)


def test_megamoe_gptoss_bias_rejects_shared_expert():
    """A dense shared expert is outside the bias path."""
    m = 2
    _, w13, s13, w2, s2, x, ids, wts, bias13, bias2 = _inputs(m, 50_000)
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, H, 256)
    gen = torch.Generator(device=DEV).manual_seed(50_001)
    gate_up = (torch.randn(2 * 256, H, device=DEV, generator=gen) * 0.02).to(
        torch.bfloat16
    )
    down = (torch.randn(H, 256, device=DEV, generator=gen) * 0.05).to(torch.bfloat16)
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            topk_ids=ids,
            topk_weights=wts,
            shared_gate_up=gate_up,
            shared_down=down,
            bias13=bias13,
            bias2=bias2,
        )


def test_megamoe_gptoss_bias_rejects_router_bias():
    """bias13 / bias2 combined with the sigmoid (router_bias) router is rejected: BiasedRouted
    only supports caller-given topk_ids / topk_weights."""
    m = 2
    gen = torch.Generator(device=DEV).manual_seed(60_000)
    e, h, i = 256, 1024, 256
    w13, s13, w2, s2 = weights(e, h, i, gen)
    x = (torch.randn(m, h, device=DEV, generator=gen) * 0.5).to(torch.bfloat16)
    router = (torch.randn(e, h, device=DEV, generator=gen) * 0.04).to(torch.bfloat16)
    bias = 3.7 + torch.rand(e, device=DEV, generator=gen) * 0.3
    bias13 = (torch.randn(e, 2 * i, device=DEV, generator=gen) * 0.1).float()
    bias2 = (torch.randn(e, h, device=DEV, generator=gen) * 0.1).float()
    p13, p2 = (
        deepklox.prepack_moe_weights_xe3(w13),
        deepklox.prepack_moe_weights_xe3(w2),
    )
    ws = deepklox.megamoe_workspace(DEV, h)
    with pytest.raises(RuntimeError):
        deepklox.megamoe_decode(
            x,
            p13,
            s13,
            p2,
            s2,
            ws,
            router_weight=router,
            router_bias=bias,
            bias13=bias13,
            bias2=bias2,
        )
