# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

from deepklox import _C, moe_scatter_dynamic_quant

from .utils import get_scope_params, get_test_scope


def _available():
    return torch.xpu.is_available() and hasattr(
        _C, "moe_scatter_dynamic_quant"
    )


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="moe_scatter_dynamic_quant requires XPU and its kernel group",
)

_FLOAT8_DTYPE = getattr(torch, "float8_e4m3fn", None)
DTYPE_COMBOS = [
    (torch.bfloat16, torch.int8),
    (torch.float16, torch.int8),
]
if _FLOAT8_DTYPE is not None:
    DTYPE_COMBOS.extend(
        [
            (torch.bfloat16, _FLOAT8_DTYPE),
            (torch.float16, _FLOAT8_DTYPE),
        ]
    )

CI_DST_DTYPE = _FLOAT8_DTYPE if _FLOAT8_DTYPE is not None else torch.int8
CI_DTYPE_COMBOS = [(torch.bfloat16, CI_DST_DTYPE)]

FULL_SCOPE_PARAMS = {
    "test_matches_reference_across_dispatch_paths": {
        "src_dtype,dst_dtype": DTYPE_COMBOS,
        "num_tokens,hidden_size,num_experts,topk": [
            (32, 128, 8, 2),
            (1024, 129, 8, 5),
        ],
    },
    "test_shared_and_empty_experts": {"src_dtype,dst_dtype": DTYPE_COMBOS},
}

# CI keeps both dispatch paths (aligned small batch vs. unaligned hidden size)
# and only the bf16 -> fp8 pair; the rest stays in the full scope. The token
# count of the unaligned path is trimmed because the full (1024, 129, 8, 5)
# shape is too slow for CI.
CI_SCOPE_PARAMS = {
    "test_matches_reference_across_dispatch_paths": {
        "src_dtype,dst_dtype": CI_DTYPE_COMBOS,
        "num_tokens,hidden_size,num_experts,topk": [
            (32, 128, 8, 2),
        ],
    },
    "test_shared_and_empty_experts": {
        "src_dtype,dst_dtype": CI_DTYPE_COMBOS,
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _run(
    hidden_states,
    experts_smooth_scale,
    selected_experts,
    moe_weights,
    dst_dtype,
    shared_experts_num=0,
    dispatch_tokens=None,
):
    num_tokens, topk = selected_experts.shape
    if dispatch_tokens is None:
        dispatch_tokens = num_tokens * topk
    num_experts = experts_smooth_scale.shape[0]
    hidden_size = hidden_states.shape[1]
    device = hidden_states.device

    token_to_scatter_offset = torch.empty_like(selected_experts)
    experts_token_count = torch.empty(
        num_experts, dtype=torch.int32, device=device
    )
    experts_token_start = torch.empty_like(experts_token_count)
    scatter_tokens = torch.empty(
        dispatch_tokens, hidden_size, dtype=dst_dtype, device=device
    )
    scatter_per_token_scale = torch.empty(
        dispatch_tokens, dtype=torch.float32, device=device
    )
    scatter_tokens_offset = torch.empty(
        dispatch_tokens, dtype=torch.int32, device=device
    )

    result = moe_scatter_dynamic_quant(
        selected_experts,
        moe_weights,
        token_to_scatter_offset,
        experts_token_count,
        experts_token_start,
        hidden_states,
        experts_smooth_scale,
        scatter_tokens,
        scatter_per_token_scale,
        scatter_tokens_offset,
        shared_experts_num,
    )
    torch.xpu.synchronize()
    return result, (
        token_to_scatter_offset,
        experts_token_count,
        experts_token_start,
        scatter_tokens,
        scatter_per_token_scale,
        scatter_tokens_offset,
    )


def _expected_rows(
    hidden_states,
    experts_smooth_scale,
    selected_experts,
    moe_weights,
):
    num_tokens, topk = selected_experts.shape
    flat_experts = selected_experts.reshape(-1).long()
    return (
        hidden_states.float().repeat_interleave(topk, dim=0)
        * experts_smooth_scale.float()[flat_experts]
        * moe_weights.float().reshape(-1, 1)
    )


def _canonicalize(outputs, num_tokens):
    (
        _,
        experts_token_count,
        experts_token_start,
        scatter_tokens,
        scatter_per_token_scale,
        scatter_tokens_offset,
    ) = outputs
    expert_ids = torch.empty(
        scatter_tokens.shape[0], dtype=torch.int64, device=scatter_tokens.device
    )
    for expert_idx in range(experts_token_count.numel()):
        start = int(experts_token_start[expert_idx].item())
        count = int(experts_token_count[expert_idx].item())
        expert_ids[start : start + count] = expert_idx
    order = torch.argsort(
        expert_ids * num_tokens + scatter_tokens_offset.long()
    )
    return (
        expert_ids[order],
        scatter_tokens_offset[order],
        scatter_tokens[order],
        scatter_per_token_scale[order],
    )


def _assert_quantized_matches(
    hidden_states,
    experts_smooth_scale,
    selected_experts,
    moe_weights,
    outputs,
    dst_dtype,
):
    num_tokens, topk = selected_experts.shape
    expert_ids, token_ids, quantized, scales = _canonicalize(
        outputs, num_tokens
    )
    expected_experts = selected_experts.reshape(-1).long()
    expected_tokens = (
        torch.arange(num_tokens, device=hidden_states.device)
        .repeat_interleave(topk)
        .long()
    )
    expected_rows = _expected_rows(
        hidden_states,
        experts_smooth_scale,
        selected_experts,
        moe_weights,
    )
    expected_order = torch.argsort(
        expected_experts * num_tokens + expected_tokens
    )

    torch.testing.assert_close(expert_ids, expected_experts[expected_order])
    torch.testing.assert_close(token_ids.long(), expected_tokens[expected_order])
    dequantized = quantized.float() * scales[:, None]
    reference = expected_rows[expected_order]
    max_value = reference.abs().amax(dim=1, keepdim=True)
    if dst_dtype == torch.int8:
        tolerance = torch.clamp(2.0 * max_value / 127.0, min=1e-4)
    else:
        tolerance = torch.clamp(0.15 * max_value, min=1e-4)
    assert torch.all((dequantized - reference).abs() <= tolerance)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    SCOPE_PARAMS["test_matches_reference_across_dispatch_paths"][
        "src_dtype,dst_dtype"
    ],
)
@pytest.mark.parametrize(
    "num_tokens,hidden_size,num_experts,topk",
    SCOPE_PARAMS["test_matches_reference_across_dispatch_paths"][
        "num_tokens,hidden_size,num_experts,topk"
    ],
)
def test_matches_reference_across_dispatch_paths(
    src_dtype,
    dst_dtype,
    num_tokens,
    hidden_size,
    num_experts,
    topk,
):
    torch.manual_seed(42)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=src_dtype, device="xpu"
    )
    experts_smooth_scale = (
        torch.rand(
            num_experts, hidden_size, dtype=torch.float32, device="xpu"
        )
        + 0.5
    )
    selected_experts = torch.rand(
        num_tokens, num_experts, device="xpu"
    ).topk(topk, dim=-1).indices.to(torch.int32)
    moe_weights = torch.rand(
        num_tokens, topk, dtype=torch.float32, device="xpu"
    )

    result, outputs = _run(
        hidden_states,
        experts_smooth_scale,
        selected_experts,
        moe_weights,
        dst_dtype,
    )

    assert result is None
    assert outputs[1].sum().item() == num_tokens * topk
    _assert_quantized_matches(
        hidden_states,
        experts_smooth_scale,
        selected_experts,
        moe_weights,
        outputs,
        dst_dtype,
    )


@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    SCOPE_PARAMS["test_shared_and_empty_experts"]["src_dtype,dst_dtype"],
)
def test_shared_and_empty_experts(src_dtype, dst_dtype):
    num_tokens = 16
    hidden_size = 256
    routed_experts = 4
    shared_experts = 2
    torch.manual_seed(7)
    hidden_states = torch.randn(
        num_tokens, hidden_size, dtype=src_dtype, device="xpu"
    )
    experts_smooth_scale = torch.rand(
        routed_experts + shared_experts,
        hidden_size,
        dtype=torch.float32,
        device="xpu",
    )
    routed = torch.tensor(
        [[0], [0], [2], [2]] * 4, dtype=torch.int32, device="xpu"
    )
    shared = torch.arange(
        routed_experts,
        routed_experts + shared_experts,
        dtype=torch.int32,
        device="xpu",
    ).expand(num_tokens, shared_experts)
    selected_experts = torch.cat([routed, shared], dim=1).contiguous()
    moe_weights = torch.rand(
        num_tokens, 1 + shared_experts, dtype=torch.float32, device="xpu"
    )

    _, outputs = _run(
        hidden_states,
        experts_smooth_scale,
        selected_experts,
        moe_weights,
        dst_dtype,
        shared_experts,
    )

    assert outputs[1].tolist() == [8, 0, 8, 0, 16, 16]
    _assert_quantized_matches(
        hidden_states,
        experts_smooth_scale,
        selected_experts,
        moe_weights,
        outputs,
        dst_dtype,
    )


def test_empty_tokens_zeroes_routing_outputs():
    hidden_states = torch.empty(0, 128, dtype=torch.bfloat16, device="xpu")
    experts_smooth_scale = torch.ones(
        4, 128, dtype=torch.float32, device="xpu"
    )
    selected_experts = torch.empty(0, 2, dtype=torch.int32, device="xpu")
    moe_weights = torch.empty(0, 2, dtype=torch.float32, device="xpu")
    _, outputs = _run(
        hidden_states,
        experts_smooth_scale,
        selected_experts,
        moe_weights,
        torch.int8,
    )
    assert outputs[1].tolist() == [0, 0, 0, 0]
    assert outputs[2].tolist() == [0, 0, 0, 0]


def test_rejects_non_contiguous_hidden_states():
    hidden_states = torch.randn(
        4, 256, dtype=torch.bfloat16, device="xpu"
    )[:, ::2]
    experts_smooth_scale = torch.ones(
        2, 128, dtype=torch.float32, device="xpu"
    )
    selected_experts = torch.zeros(4, 1, dtype=torch.int32, device="xpu")
    moe_weights = torch.ones(4, 1, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="hidden_states must be contiguous"):
        _run(
            hidden_states,
            experts_smooth_scale,
            selected_experts,
            moe_weights,
            torch.int8,
        )


# Dropped before collection so CI never spawns a process for these cases.
if get_test_scope() == "ci":
    del test_empty_tokens_zeroes_routing_outputs
    del test_rejects_non_contiguous_hidden_states


def test_rejects_oversized_empty_routing_dimension():
    selected = torch.empty(0, 2**31, dtype=torch.int32, device="xpu")
    weights = torch.empty_like(selected, dtype=torch.float32)
    offsets = torch.empty_like(selected)
    counts = torch.empty(1, dtype=torch.int32, device="xpu")
    starts = torch.empty_like(counts)
    hidden = torch.empty(0, 128, dtype=torch.bfloat16, device="xpu")
    smooth = torch.empty(1, 128, dtype=torch.float32, device="xpu")
    output = torch.empty(0, 128, dtype=torch.int8, device="xpu")
    output_scales = torch.empty(0, dtype=torch.float32, device="xpu")
    output_offsets = torch.empty(0, dtype=torch.int32, device="xpu")
    scratch = torch.empty(0, dtype=torch.int32, device="xpu")
    counter = torch.empty(1, dtype=torch.int32, device="xpu")
    with pytest.raises(RuntimeError, match="routing dimensions.*fit int32"):
        _C.moe_scatter_dynamic_quant(
            selected,
            weights,
            offsets,
            counts,
            starts,
            hidden,
            smooth,
            output,
            output_scales,
            output_offsets,
            scratch,
            counter,
            0,
        )
