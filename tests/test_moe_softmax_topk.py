# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

from deepklox import _C, moe_softmax_topk

from .utils import get_scope_params, get_test_scope


def _available():
    return torch.xpu.is_available() and hasattr(_C, "moe_softmax_topk")


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="moe_softmax_topk requires a CRI build with its kernel group enabled",
)

FULL_SCOPE_PARAMS = {
    "test_matches_reference": {
        "num_experts,topk": [(32, 1), (64, 2), (128, 4), (256, 6), (256, 8), (48, 3)],
        "softmax_func,renormalize": [(0, True), (1, False)],
    },
}

# CI keeps the two topk extremes (single round vs. the deepest chunk rescan)
# crossed with both supported softmax modes.
CI_SCOPE_PARAMS = {
    "test_matches_reference": {"num_experts,topk": [(256, 8)]},
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _run(gating_output, topk, softmax_func, renormalize):
    shape = (*gating_output.shape[:-1], topk)
    weights = torch.empty(shape, dtype=torch.float32, device="xpu")
    indices = torch.empty(shape, dtype=torch.int32, device="xpu")
    result = moe_softmax_topk(
        weights,
        indices,
        gating_output,
        softmax_func,
        renormalize,
        None,
    )
    torch.xpu.synchronize()
    return result, weights, indices


def _reference(gating_output, topk):
    values, indices = torch.topk(gating_output, topk, dim=-1)
    return torch.softmax(values, dim=-1), indices.to(torch.int32)


@pytest.mark.parametrize(
    "num_experts,topk", SCOPE_PARAMS["test_matches_reference"]["num_experts,topk"]
)
@pytest.mark.parametrize(
    "softmax_func,renormalize",
    SCOPE_PARAMS["test_matches_reference"]["softmax_func,renormalize"],
)
def test_matches_reference(num_experts, topk, softmax_func, renormalize):
    torch.manual_seed(0)
    gating_output = torch.randn(17, num_experts, dtype=torch.float32, device="xpu")
    expected_weights, expected_indices = _reference(gating_output, topk)

    result, weights, indices = _run(
        gating_output, topk, softmax_func, renormalize
    )

    assert result is None
    torch.testing.assert_close(weights, expected_weights, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(weights.shape[0], device="xpu"),
        rtol=2e-5,
        atol=2e-6,
    )


def test_ties_choose_lowest_expert_indices():
    gating_output = torch.zeros(3, 32, dtype=torch.float32, device="xpu")

    _, weights, indices = _run(gating_output, 8, 1, False)

    expected_indices = torch.arange(8, dtype=torch.int32, device="xpu").expand(3, 8)
    expected_weights = torch.full((3, 8), 1.0 / 8, device="xpu")
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


def test_empty_tokens_is_a_noop():
    gating_output = torch.empty(0, 32, dtype=torch.float32, device="xpu")

    result, weights, indices = _run(gating_output, 4, 1, False)

    assert result is None
    assert weights.shape == (0, 4)
    assert indices.shape == (0, 4)


def test_topk_equal_num_experts_preserves_uniform_source_behavior():
    gating_output = torch.randn(2, 32, dtype=torch.float32, device="xpu")

    _, weights, indices = _run(gating_output, 32, 1, False)

    expected_indices = torch.arange(32, dtype=torch.int32, device="xpu").expand(2, 32)
    expected_weights = torch.full((2, 32), 1.0 / 32, device="xpu")
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)


def test_rejects_unsupported_modes_and_inputs():
    gating_output = torch.randn(2, 32, dtype=torch.float32, device="xpu")
    weights = torch.empty(2, 4, dtype=torch.float32, device="xpu")
    indices = torch.empty(2, 4, dtype=torch.int32, device="xpu")

    with pytest.raises(RuntimeError, match="renormalize=false"):
        moe_softmax_topk(weights, indices, gating_output, 0, False, None)

    with pytest.raises(RuntimeError, match="bias not supported"):
        moe_softmax_topk(
            weights,
            indices,
            gating_output,
            1,
            False,
            torch.zeros(32, dtype=torch.float32, device="xpu"),
        )


# Dropped before collection so CI never spawns a process for these cases.
if get_test_scope() == "ci":
    del test_ties_choose_lowest_expert_indices
    del test_empty_tokens_is_a_noop
    del test_topk_equal_num_experts_preserves_uniform_source_behavior
    del test_rejects_unsupported_modes_and_inputs


@pytest.mark.parametrize(
    "tokens,experts,output_tokens,topk",
    [(2, 0, 2, 1), (2, 32, 1, 4), (2, 32, 2, 0), (2, 32, 2, 33)],
)
def test_rejects_invalid_output_capacity(tokens, experts, output_tokens, topk):
    gating = torch.empty(tokens, experts, dtype=torch.float32, device="xpu")
    weights = torch.empty(output_tokens, topk, dtype=torch.float32, device="xpu")
    indices = torch.empty(output_tokens, topk, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="num_experts|output shapes|topk must"):
        moe_softmax_topk(weights, indices, gating, 0, True, None)


def test_rejects_strided_output():
    gating = torch.empty(2, 32, dtype=torch.float32, device="xpu")
    weights = torch.empty(2, 8, dtype=torch.float32, device="xpu")[:, ::2]
    indices = torch.empty(2, 4, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="contiguous"):
        moe_softmax_topk(weights, indices, gating, 0, True, None)


def test_rejects_softmax_func_outside_int_range():
    gating = torch.empty(2, 32, dtype=torch.float32, device="xpu")
    weights = torch.empty(2, 4, dtype=torch.float32, device="xpu")
    indices = torch.empty(2, 4, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="softmax_func is out of range"):
        moe_softmax_topk(weights, indices, gating, 2**32 + 1, False, None)


def test_rejects_cpu_output():
    gating = torch.empty(2, 32, dtype=torch.float32, device="xpu")
    weights = torch.empty(2, 4, dtype=torch.float32)
    indices = torch.empty(2, 4, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="same XPU device"):
        moe_softmax_topk(weights, indices, gating, 0, True, None)


@pytest.mark.parametrize("invalid,message", [
    ("cpu_gating", "gating_output must be on XPU"),
    ("rank", "gating_output and top-k outputs must be 2D"),
    ("weight_dtype", "topk_weights must be float32"),
])
def test_rejects_invalid_inputs(invalid, message):
    gating = torch.empty(2, 32, dtype=torch.float32, device="xpu")
    weights = torch.empty(2, 4, dtype=torch.float32, device="xpu")
    indices = torch.empty(2, 4, dtype=torch.int32, device="xpu")
    if invalid == "cpu_gating":
        gating = gating.cpu()
    elif invalid == "rank":
        gating = gating.unsqueeze(0)
    else:
        weights = weights.bfloat16()
    with pytest.raises(RuntimeError, match=message):
        moe_softmax_topk(weights, indices, gating, 0, True, None)
