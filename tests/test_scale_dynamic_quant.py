# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch

from deepklox import _C, scale_dynamic_quant_forward

from .utils import get_scope_params, get_test_scope


def _available():
    return (
        torch.xpu.is_available()
        and hasattr(_C, "scale_dynamic_quant_forward")
    )


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="scale_dynamic_quant requires a CRI build with its kernel group enabled",
)

_FLOAT8_DTYPE = getattr(torch, "float8_e4m3fn", None)
_QUANT_MAX = {torch.int8: 127.0}
if _FLOAT8_DTYPE is not None:
    _QUANT_MAX[_FLOAT8_DTYPE] = 448.0

DTYPE_COMBOS = [
    (torch.bfloat16, torch.int8),
    (torch.float16, torch.int8),
    (torch.float32, torch.int8),
]
if _FLOAT8_DTYPE is not None:
    DTYPE_COMBOS.extend(
        [
            (torch.bfloat16, _FLOAT8_DTYPE),
            (torch.float16, _FLOAT8_DTYPE),
            (torch.float32, _FLOAT8_DTYPE),
        ]
    )

CI_DST_DTYPE = _FLOAT8_DTYPE if _FLOAT8_DTYPE is not None else torch.int8
CI_DTYPE_COMBOS = [(torch.bfloat16, CI_DST_DTYPE)]

FULL_SCOPE_PARAMS = {
    "test_matches_reference": {
        "hidden_size": [64, 256, 1024, 1536, 2048, 4096, 7168],
        "src_dtype,dst_dtype": DTYPE_COMBOS,
    },
    "test_zero_row": {"src_dtype,dst_dtype": DTYPE_COMBOS},
    "test_rejects_invalid_hidden_size": {"hidden_size": [63, 100, 1000]},
}

# CI keeps one hidden size per code path (single 64-element tile vs. the widest
# multi-tile row) and only the bf16 -> fp8 pair; the rest stays in the full
# scope.
CI_SCOPE_PARAMS = {
    "test_matches_reference": {
        "hidden_size": [1024],
        "src_dtype,dst_dtype": CI_DTYPE_COMBOS,
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}

MAX_COS_SIM_ERROR = 1e-6
MAX_MEAN_REL_DIFF = 1e-5
MAX_ULP_MISMATCH_RATE = 1e-4


def _reference(hidden_states, smooth_scale, dst_dtype):
    quant_max = _QUANT_MAX[dst_dtype]
    hidden_size = hidden_states.shape[-1]
    smoothed = hidden_states.float().reshape(-1, hidden_size) * smooth_scale.float()
    amax = smoothed.abs().amax(dim=-1, keepdim=True)
    per_token_scale = (amax / quant_max).squeeze(-1)
    inv_scale = torch.where(
        amax == 0,
        amax,
        quant_max / torch.where(amax == 0, torch.ones_like(amax), amax),
    )
    normalized = smoothed * inv_scale
    if dst_dtype == torch.int8:
        quantized = torch.round(normalized).to(torch.int8)
    else:
        quantized = normalized.to(dst_dtype)
    return quantized.reshape(hidden_states.shape), per_token_scale.contiguous()


def _run(hidden_states, smooth_scale, dst_dtype):
    hidden_size = hidden_states.shape[-1]
    num_tokens = hidden_states.numel() // hidden_size
    quant_tokens = torch.empty_like(hidden_states, dtype=dst_dtype)
    per_token_scale = torch.empty(
        num_tokens,
        dtype=torch.float32,
        device=hidden_states.device,
    )
    result = scale_dynamic_quant_forward(
        hidden_states,
        smooth_scale,
        quant_tokens,
        per_token_scale,
    )
    torch.xpu.synchronize()
    return result, quant_tokens, per_token_scale


def _inputs(num_tokens, hidden_size, src_dtype=torch.bfloat16, seed=42):
    torch.manual_seed(seed)
    hidden_states = torch.randn(
        num_tokens,
        hidden_size,
        dtype=src_dtype,
        device="xpu",
    )
    smooth_scale = (
        torch.rand(hidden_size, dtype=torch.float32, device="xpu") + 0.5
    )
    return hidden_states, smooth_scale


def _ulp_index(quantized, dst_dtype):
    if dst_dtype == torch.int8:
        return quantized.int()
    bits = quantized.view(torch.uint8).int()
    magnitude = bits & 0x7F
    return torch.where(bits & 0x80 != 0, -magnitude, magnitude)


def _assert_matches(got_q, got_scale, ref_q, ref_scale, dst_dtype):
    torch.testing.assert_close(got_scale, ref_scale, atol=0.0, rtol=0.0)
    diff = (_ulp_index(got_q, dst_dtype) - _ulp_index(ref_q, dst_dtype)).abs()
    got = (got_q.float().reshape(got_scale.numel(), -1) * got_scale[:, None]).double()
    ref = (ref_q.float().reshape(ref_scale.numel(), -1) * ref_scale[:, None]).double()
    denominator = got.norm() * ref.norm()
    cosine = 1.0 if denominator == 0 else (got.flatten() @ ref.flatten() / denominator).item()
    absolute = (got - ref).abs()
    relative = absolute / torch.where(ref == 0, torch.ones_like(ref), ref.abs())
    assert 1.0 - cosine <= MAX_COS_SIM_ERROR
    assert relative.mean().item() <= MAX_MEAN_REL_DIFF
    assert int(diff.max().item()) <= 1
    assert (diff != 0).float().mean().item() <= MAX_ULP_MISMATCH_RATE


@pytest.mark.parametrize(
    "hidden_size", SCOPE_PARAMS["test_matches_reference"]["hidden_size"]
)
@pytest.mark.parametrize(
    "src_dtype,dst_dtype",
    SCOPE_PARAMS["test_matches_reference"]["src_dtype,dst_dtype"],
)
def test_matches_reference(hidden_size, src_dtype, dst_dtype):
    hidden_states, smooth_scale = _inputs(17, hidden_size, src_dtype)
    ref_q, ref_scale = _reference(hidden_states, smooth_scale, dst_dtype)
    result, got_q, got_scale = _run(hidden_states, smooth_scale, dst_dtype)
    assert result is None
    _assert_matches(got_q, got_scale, ref_q, ref_scale, dst_dtype)


@pytest.mark.parametrize(
    "src_dtype,dst_dtype", SCOPE_PARAMS["test_zero_row"]["src_dtype,dst_dtype"]
)
def test_zero_row(src_dtype, dst_dtype):
    hidden_states, smooth_scale = _inputs(4, 512, src_dtype)
    hidden_states[2] = 0
    _, quant_tokens, per_token_scale = _run(
        hidden_states,
        smooth_scale,
        dst_dtype,
    )
    assert per_token_scale[2].item() == 0.0
    assert int(quant_tokens[2].view(torch.uint8).sum().item()) == 0


def test_empty_tokens_is_a_noop():
    hidden_states = torch.empty(0, 1024, dtype=torch.bfloat16, device="xpu")
    smooth_scale = torch.ones(1024, dtype=torch.float32, device="xpu")
    result, quant_tokens, per_token_scale = _run(
        hidden_states,
        smooth_scale,
        torch.int8,
    )
    assert result is None
    assert quant_tokens.shape == hidden_states.shape
    assert per_token_scale.shape == (0,)


def test_three_dimensional_input():
    hidden_states = torch.randn(3, 5, 1024, dtype=torch.bfloat16, device="xpu")
    smooth_scale = torch.rand(1024, dtype=torch.float32, device="xpu") + 0.5
    ref_q, ref_scale = _reference(hidden_states, smooth_scale, torch.int8)
    _, got_q, got_scale = _run(hidden_states, smooth_scale, torch.int8)
    assert got_q.shape == hidden_states.shape
    _assert_matches(got_q, got_scale, ref_q, ref_scale, torch.int8)


def test_repeated_launches_are_deterministic():
    hidden_states, smooth_scale = _inputs(896, 1024)
    _, first, first_scale = _run(hidden_states, smooth_scale, torch.int8)
    first = first.clone()
    first_scale = first_scale.clone()
    for _ in range(4):
        _, again, again_scale = _run(hidden_states, smooth_scale, torch.int8)
        assert torch.equal(again, first)
        assert torch.equal(again_scale, first_scale)


@pytest.mark.parametrize(
    "hidden_size",
    SCOPE_PARAMS["test_rejects_invalid_hidden_size"]["hidden_size"],
)
def test_rejects_invalid_hidden_size(hidden_size):
    hidden_states, smooth_scale = _inputs(4, hidden_size)
    with pytest.raises(RuntimeError, match="multiple of 64"):
        _run(hidden_states, smooth_scale, torch.int8)


def test_rejects_non_contiguous_input():
    hidden_states = torch.randn(
        4,
        2048,
        dtype=torch.bfloat16,
        device="xpu",
    )[:, ::2]
    smooth_scale = torch.ones(1024, dtype=torch.float32, device="xpu")
    quant_tokens = torch.empty(4, 1024, dtype=torch.int8, device="xpu")
    per_token_scale = torch.empty(4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="contiguous"):
        scale_dynamic_quant_forward(
            hidden_states,
            smooth_scale,
            quant_tokens,
            per_token_scale,
        )


def test_rejects_smooth_scale_length_mismatch():
    hidden_states, _ = _inputs(4, 1024)
    smooth_scale = torch.ones(512, dtype=torch.float32, device="xpu")
    quant_tokens = torch.empty(4, 1024, dtype=torch.int8, device="xpu")
    per_token_scale = torch.empty(4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="smooth_scale numel mismatch"):
        scale_dynamic_quant_forward(
            hidden_states,
            smooth_scale,
            quant_tokens,
            per_token_scale,
        )


# Dropped before collection so CI never spawns a process for these cases.
if get_test_scope() == "ci":
    del test_zero_row
    del test_empty_tokens_is_a_noop
    del test_rejects_invalid_hidden_size
    del test_rejects_non_contiguous_input
    del test_rejects_smooth_scale_length_mismatch


def test_rejects_zero_hidden_size():
    hidden = torch.empty(1, 0, dtype=torch.bfloat16, device="xpu")
    smooth = torch.empty(0, dtype=torch.float32, device="xpu")
    output = torch.empty_like(hidden, dtype=torch.int8)
    scales = torch.empty(1, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="positive multiple of 64"):
        scale_dynamic_quant_forward(hidden, smooth, output, scales)


def test_rejects_cpu_scale():
    hidden, _ = _inputs(4, 1024)
    smooth = torch.ones(1024, dtype=torch.float32)
    output = torch.empty_like(hidden, dtype=torch.int8)
    scales = torch.empty(4, dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="same XPU device"):
        scale_dynamic_quant_forward(hidden, smooth, output, scales)


def test_rejects_non_contiguous_output_scale():
    hidden, smooth = _inputs(4, 1024)
    output = torch.empty_like(hidden, dtype=torch.int8)
    scales = torch.empty(8, dtype=torch.float32, device="xpu")[::2]
    with pytest.raises(RuntimeError, match="per_token_scale must be contiguous"):
        scale_dynamic_quant_forward(hidden, smooth, output, scales)
