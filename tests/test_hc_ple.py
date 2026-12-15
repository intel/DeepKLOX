# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import math

import pytest
import torch

import deepklox
from deepklox import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    ple_gate,
)

from .utils import get_test_scope


pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
requires_norm = pytest.mark.skipif(
    not hasattr(deepklox._C, "grouped_gemma_rmsnorm"),
    reason="requires DEEPKLOX_ENABLED_KERNELS including norm",
)
requires_hc = pytest.mark.skipif(
    not hasattr(deepklox._C, "hc_combine_norm"),
    reason="requires DEEPKLOX_ENABLED_KERNELS including hc",
)
requires_ple = pytest.mark.skipif(
    not hasattr(deepklox._C, "ple_gate"),
    reason="requires DEEPKLOX_ENABLED_KERNELS including ple",
)


DEVICE = "xpu"
HC = 4
EPSILON = 1e-6
# 64 tokens already produce 256 HC rows, enough to exercise the prefill
# configuration while keeping the CI workload small.
PREFILL_TOKENS = 64 if get_test_scope() == "ci" else 1024
# The kernels fuse the injection multiply-add in fp32, so a combined value
# can round to the bf16 neighbour of the reference's separate multiply and
# add: allow one bf16 ulp.
COMBINE_TOLERANCE = dict(atol=4e-3, rtol=2**-7)


def grouped_norm_reference(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    groups: int,
    epsilon: float = EPSILON,
) -> torch.Tensor:
    grouped = inputs.float().unflatten(-1, (groups, inputs.shape[-1] // groups))
    variance = grouped.square().mean(dim=-1, keepdim=True)
    normalized = grouped * torch.rsqrt(variance + epsilon)
    if weight.numel() == grouped.shape[-1]:
        weight = weight.repeat(groups)
    return (normalized.flatten(-2) * (1.0 + weight.float())).to(inputs.dtype)


def random_bf16(*shape: int, offset: int = 0) -> torch.Tensor:
    """Contiguous random bf16 tensor whose data starts `offset` elements
    into its storage, so odd offsets misalign it."""
    storage = torch.randn(
        math.prod(shape) + offset, device=DEVICE, dtype=torch.bfloat16
    )
    return storage[offset:].view(*shape)


def check_hc_ops(
    tokens: int, hidden_size: int, offset: int = 0, hc_count: int = HC
) -> None:
    torch.manual_seed(20260922 + tokens)
    width = hc_count * hidden_size
    residual = random_bf16(tokens, width, offset=offset)
    weight = random_bf16(width, offset=offset)
    shared_weight = random_bf16(hidden_size, offset=offset)
    block_output = random_bf16(tokens, hidden_size, offset=offset)
    injection = random_bf16(tokens, hc_count, offset=offset)
    gate = random_bf16(tokens, width, offset=offset)

    for norm_weight in (weight, shared_weight):
        actual_norm = grouped_gemma_rmsnorm(residual, norm_weight, EPSILON, hc_count)
        expected_norm = grouped_norm_reference(residual, norm_weight, hc_count)
        torch.testing.assert_close(actual_norm, expected_norm)

    lora = random_bf16(tokens, 320, offset=offset)
    torch.testing.assert_close(
        hc_silu(lora, hc_count),
        torch.nn.functional.silu(lora.float() / hc_count).to(lora.dtype),
    )

    actual_mix = hc_gate_mix(residual, gate, hc_count)
    expected_mix = (
        torch.sigmoid(gate.float().unflatten(-1, (hc_count, hidden_size)))
        * residual.float().unflatten(-1, (hc_count, hidden_size))
    ).mean(dim=-2)
    torch.testing.assert_close(actual_mix, expected_mix.to(torch.bfloat16))

    injection_weight = 2.0 * torch.sigmoid(injection.float() / hc_count)
    expected_combined = (
        (
            residual.float().unflatten(-1, (hc_count, hidden_size))
            + block_output.float().unsqueeze(1) * injection_weight.unsqueeze(-1)
        )
        .flatten(-2)
        .to(torch.bfloat16)
    )
    actual_combined = hc_combine(residual, block_output, injection, hc_count)
    torch.testing.assert_close(actual_combined, expected_combined, **COMBINE_TOLERANCE)

    fused_combined, fused_norm = hc_combine_norm(
        residual,
        block_output,
        injection,
        weight,
        EPSILON,
        hc_count,
    )
    torch.testing.assert_close(fused_combined, expected_combined, **COMBINE_TOLERANCE)
    torch.testing.assert_close(
        fused_norm,
        grouped_norm_reference(fused_combined, weight, hc_count),
    )

    unit_combined, unit_norm = hc_combine_norm(
        residual,
        block_output,
        None,
        weight,
        EPSILON,
        hc_count,
    )
    expected_unit = (
        residual.unflatten(-1, (hc_count, hidden_size)) + block_output.unsqueeze(1)
    ).flatten(-2)
    assert torch.equal(unit_combined, expected_unit)
    assert torch.equal(
        hc_combine(residual, block_output, None, hc_count), expected_unit
    )
    torch.testing.assert_close(
        unit_norm, grouped_norm_reference(expected_unit, weight, hc_count)
    )

    shared_combined, shared_norm = hc_combine_norm(
        residual,
        block_output,
        injection,
        shared_weight,
        EPSILON,
        hc_count,
    )
    torch.testing.assert_close(shared_combined, expected_combined, **COMBINE_TOLERANCE)
    torch.testing.assert_close(
        shared_norm,
        grouped_norm_reference(shared_combined, shared_weight, hc_count),
    )


# 1 and 17 tokens take the decode (many sub-groups per row) configuration;
# PREFILL_TOKENS takes the prefill configuration.
@pytest.mark.parametrize("tokens", [1, 17, PREFILL_TOKENS])
@requires_norm
@requires_hc
def test_hc_ops(tokens):
    check_hc_ops(tokens, 2560)


# 2000 values per row take the bounds-checked vector paths (both row-norm
# configurations); 1284 values (not a multiple of 8), 7000 values (larger
# than the row-norm register tile) and misaligned tensors take the scalar
# fallbacks.
@pytest.mark.parametrize(
    "tokens, hidden_size, offset",
    [
        (5, 2000, 0),
        (PREFILL_TOKENS, 2000, 0),
        (5, 1284, 0),
        (5, 7000, 0),
        (5, 2560, 1),
    ],
)
@requires_norm
@requires_hc
def test_hc_ops_fallbacks(tokens, hidden_size, offset):
    check_hc_ops(tokens, hidden_size, offset)


@pytest.mark.parametrize("hc_count", [1, 2, 3, 5])
@requires_norm
@requires_hc
def test_hc_ops_other_stream_counts(hc_count):
    # An odd width also exercises scalar tails and the non-HC=4 mix/combine paths.
    check_hc_ops(3, 259, hc_count=hc_count)


@requires_hc
def test_hc_ops_without_grouped_norm():
    """The HC group must work without the standalone norm group being built."""
    residual = torch.ones(2, HC * 32, device=DEVICE, dtype=torch.bfloat16)
    block_output = torch.ones(2, 32, device=DEVICE, dtype=torch.bfloat16)
    gate = torch.zeros_like(residual)
    weight = torch.zeros(HC * 32, device=DEVICE, dtype=torch.bfloat16)
    assert torch.equal(hc_silu(gate, HC), gate)
    assert torch.equal(hc_gate_mix(residual, gate, HC), block_output * 0.5)
    expected = residual * 2
    assert torch.equal(hc_combine(residual, block_output, None, HC), expected)
    combined, normalized = hc_combine_norm(
        residual, block_output, None, weight, EPSILON, HC
    )
    assert torch.equal(combined, expected)
    torch.testing.assert_close(normalized, grouped_norm_reference(expected, weight, HC))


@pytest.mark.parametrize(
    "values, offset", [(65528, 0), (65536, 0), (65537, 0), (65536, 1)]
)
@requires_hc
def test_hc_silu_vector_boundary(values, offset):
    torch.manual_seed(20261012)
    inputs = random_bf16(values, offset=offset)
    torch.testing.assert_close(
        hc_silu(inputs, HC),
        torch.nn.functional.silu(inputs.float() / HC).to(inputs.dtype),
    )


@pytest.mark.parametrize("epsilon", [1e-6, 1e-2])
@pytest.mark.parametrize("shared_weight", [False, True])
@requires_norm
def test_grouped_gemma_rmsnorm_small_values(epsilon, shared_weight):
    inputs = torch.tensor(
        [[0.0, 0.0, 1e-4, -1e-4, 2e-4, -2e-4]],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    weight = torch.tensor(
        [-1.0, 0.5] if shared_weight else [-1.0, 0.5, 1.0, -0.5, 0.0, 2.0],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    actual = grouped_gemma_rmsnorm(inputs, weight, epsilon, 3)
    torch.testing.assert_close(
        actual, grouped_norm_reference(inputs, weight, 3, epsilon)
    )
    assert torch.isfinite(actual).all()
    assert torch.equal(actual[:, :2], torch.zeros_like(actual[:, :2]))


@pytest.mark.parametrize("with_injection", [False, True])
@requires_norm
@requires_hc
@requires_ple
def test_ops_empty_tokens(with_injection):
    hidden_size = 32
    residual = random_bf16(0, HC * hidden_size)
    block_output = random_bf16(0, hidden_size)
    injection = random_bf16(0, HC) if with_injection else None
    weight = random_bf16(HC * hidden_size)
    outputs = [
        grouped_gemma_rmsnorm(residual, weight, EPSILON, HC),
        hc_silu(residual, HC),
        hc_gate_mix(residual, residual, HC),
        hc_combine(residual, block_output, injection, HC),
        *hc_combine_norm(residual, block_output, injection, weight, EPSILON, HC),
        *ple_gate(residual, block_output, residual, weight, weight, weight, EPSILON),
    ]
    for index, output in enumerate(outputs):
        assert output.shape == ((0, hidden_size) if index == 2 else residual.shape)
        assert output.dtype == residual.dtype
        assert output.device == residual.device


# 67 tokens x 5 groups = 335 rows: the prefill configuration packs 4 rows per
# work-group, so the last work-group has inactive rows.
@requires_norm
def test_grouped_gemma_rmsnorm_partial_work_group():
    torch.manual_seed(20260925)
    groups, group_dim = 5, 512
    inputs = random_bf16(67, groups * group_dim)
    for weight in (random_bf16(group_dim), random_bf16(groups * group_dim)):
        torch.testing.assert_close(
            grouped_gemma_rmsnorm(inputs, weight, EPSILON, groups),
            grouped_norm_reference(inputs, weight, groups),
        )


@pytest.mark.parametrize(
    "tokens, hidden_size, hc_count, layout",
    [
        pytest.param(3, 2560, HC, "packed", id="packed"),
        pytest.param(1, 259, 2, "contiguous", id="decode-scalar-tail"),
        pytest.param(17, 259, 3, "padded", id="independent-row-strides"),
    ],
)
@requires_ple
def test_ple_gate(tokens, hidden_size, hc_count, layout):
    torch.manual_seed(20260923)
    width = hc_count * hidden_size
    if layout == "packed":
        key_value = random_bf16(tokens, width + hidden_size)
        key = key_value[:, :width]
        value = key_value[:, width:]
    elif layout == "padded":
        key = random_bf16(tokens, width + 7)[:, 1 : width + 1]
        value = random_bf16(tokens, hidden_size + 11)[:, 3 : hidden_size + 3]
        assert key.stride(0) != value.stride(0)
    else:
        key = random_bf16(tokens, width)
        value = random_bf16(tokens, hidden_size)
    hidden = random_bf16(tokens, width)
    norm_key = random_bf16(width)
    norm_query = torch.randn_like(norm_key)
    norm_conv = torch.randn_like(norm_key)

    actual_gated, actual_normed = ple_gate(
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        EPSILON,
    )
    normalized_key = grouped_norm_reference(key, norm_key, hc_count).unflatten(
        -1, (hc_count, hidden_size)
    )
    normalized_query = grouped_norm_reference(hidden, norm_query, hc_count).unflatten(
        -1, (hc_count, hidden_size)
    )
    dot = (normalized_key * normalized_query).sum(dim=-1, keepdim=True)
    dot = (dot / math.sqrt(hidden_size)).to(torch.bfloat16)
    gate = torch.sigmoid(dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).to(
        torch.bfloat16
    )
    expected_gated = (gate * value.unsqueeze(1)).flatten(-2)
    expected_normed = grouped_norm_reference(expected_gated, norm_conv, hc_count)
    assert torch.equal(actual_gated, expected_gated)
    torch.testing.assert_close(actual_normed, expected_normed, atol=1e-2, rtol=1e-2)


@requires_ple
def test_ple_gate_signed_and_zero_correlations():
    # Exact inputs isolate the signed square root and zero-dot sigmoid(0)=0.5.
    hidden_size, hc_count = 256, 3
    key = torch.ones(1, hc_count, hidden_size, device=DEVICE, dtype=torch.bfloat16)
    key[:, 1].neg_()
    key[:, 2].zero_()
    key = key.flatten(1)
    hidden = torch.ones_like(key)
    value = torch.ones(1, hidden_size, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.zeros(key.shape[1], device=DEVICE, dtype=torch.bfloat16)
    gated, normalized = ple_gate(key, value, hidden, weight, weight, weight, EPSILON)
    scaled_dot = torch.tensor(
        [math.sqrt(hidden_size), -math.sqrt(hidden_size), 0.0],
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    expected_gate = torch.sigmoid(
        scaled_dot.sign() * scaled_dot.abs().clamp_min(1e-6).sqrt()
    )
    expected = expected_gate[:, None].expand(hc_count, hidden_size).reshape_as(key)
    assert torch.equal(gated, expected)
    torch.testing.assert_close(
        normalized, grouped_norm_reference(expected, weight, hc_count)
    )


@pytest.mark.parametrize("operand", ["norm_key", "norm_query", "norm_conv"])
@requires_ple
def test_ple_gate_rejects_strided_norm_weights(operand):
    hidden_size = 32
    hidden = torch.ones(2, HC * hidden_size, device=DEVICE, dtype=torch.bfloat16)
    value = torch.ones(2, hidden_size, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.zeros(HC * hidden_size, device=DEVICE, dtype=torch.bfloat16)
    storage = torch.empty(2 * weight.numel(), device=DEVICE, dtype=torch.bfloat16)
    storage[::2] = 0
    storage[1::2] = 3
    weights = dict(norm_key=weight, norm_query=weight, norm_conv=weight)
    weights[operand] = storage[::2]
    assert not weights[operand].is_contiguous()
    with pytest.raises(RuntimeError, match="PLE norm weights must be contiguous"):
        ple_gate(hidden, value, hidden, epsilon=EPSILON, **weights)


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="requires two XPU devices")
@pytest.mark.parametrize(
    "operation, operand",
    [
        pytest.param("grouped_gemma_rmsnorm", "weight", marks=requires_norm),
        pytest.param("hc_gate_mix", "gate", marks=requires_hc),
        pytest.param("hc_combine", "block_output", marks=requires_hc),
        pytest.param("hc_combine", "injection", marks=requires_hc),
        pytest.param("hc_combine_norm", "block_output", marks=requires_hc),
        pytest.param("hc_combine_norm", "injection", marks=requires_hc),
        pytest.param("hc_combine_norm", "weight", marks=requires_hc),
        pytest.param("ple_gate", "key", marks=requires_ple),
        pytest.param("ple_gate", "value", marks=requires_ple),
        pytest.param("ple_gate", "norm_key", marks=requires_ple),
        pytest.param("ple_gate", "norm_query", marks=requires_ple),
        pytest.param("ple_gate", "norm_conv", marks=requires_ple),
    ],
)
def test_hc_ple_rejects_other_xpu_device(operation, operand):
    residual = torch.ones(2, HC * 32, device=DEVICE, dtype=torch.bfloat16)
    block_output = torch.ones(2, 32, device=DEVICE, dtype=torch.bfloat16)
    injection = torch.zeros(2, HC, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.zeros(HC * 32, device=DEVICE, dtype=torch.bfloat16)
    arguments = {
        "grouped_gemma_rmsnorm": dict(
            inputs=residual, weight=weight, epsilon=EPSILON, num_groups=HC
        ),
        "hc_gate_mix": dict(
            inputs=residual, gate=torch.zeros_like(residual), hc_count=HC
        ),
        "hc_combine": dict(
            residual=residual,
            block_output=block_output,
            injection=injection,
            hc_count=HC,
        ),
        "hc_combine_norm": dict(
            residual=residual,
            block_output=block_output,
            injection=injection,
            weight=weight,
            epsilon=EPSILON,
            hc_count=HC,
        ),
        "ple_gate": dict(
            key=residual,
            value=block_output,
            hidden=residual,
            norm_key=weight,
            norm_query=weight,
            norm_conv=weight,
            epsilon=EPSILON,
        ),
    }[operation]
    other_device = torch.device(
        "xpu", (residual.device.index + 1) % torch.xpu.device_count()
    )
    arguments[operand] = arguments[operand].to(other_device)
    with pytest.raises(RuntimeError, match=f"{operand} must be on the same XPU device"):
        getattr(deepklox, operation)(**arguments)
