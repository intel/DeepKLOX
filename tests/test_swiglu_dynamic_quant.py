# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Correctness test for the fused SwiGLU + smooth scale + dynamic quant op.

For every row ``r``::

    s[k]               = silu(gate[k]) * up[k] * smooth[k]
    per_token_scale[r] = max_k |s[k]| / quant_max
    quant_tokens[r][k] = quant(s[k] / per_token_scale[r])

Without ``expert_ids`` all rows share one smooth vector; with ``expert_ids``
each row picks its own. The result is compared against an FP32 PyTorch
reference after dequantization.

Run:
    pytest -q tests/test_swiglu_dynamic_quant.py
"""

import pytest
import torch
import torch.nn.functional as F

from deepklox import _C, swiglu_dynamic_quant

from .utils import get_scope_params, get_test_scope


def _available():
    return torch.xpu.is_available() and hasattr(_C, "swiglu_dynamic_quant")


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="swiglu_dynamic_quant requires a build with the activation kernel group enabled",
)

DEVICE = "xpu"
NUM_EXPERTS = 8

QUANT_MAX = {
    torch.float8_e4m3fn: 448.0,
    torch.int8: 127.0,
}

# The vectorized path needs hidden_size divisible by 8; 1000 exercises the
# scalar grid-stride fallback.
SHAPES = [(37, 4096), (128, 2048), (5, 1000)]

IN_DTYPES = [torch.bfloat16, torch.float16]
OUT_DTYPES = [torch.float8_e4m3fn, torch.int8]

FULL_SCOPE_PARAMS = {
    "test_shared_smooth_scale": {
        "in_dtype": IN_DTYPES,
        "out_dtype": OUT_DTYPES,
        "num_rows,hidden_size": SHAPES,
    },
    "test_per_expert_smooth_scale": {
        "in_dtype": IN_DTYPES,
        "out_dtype": OUT_DTYPES,
        "num_rows,hidden_size": SHAPES,
    },
}

# CI keeps one shape per code path (the vectorized 4096 row vs. the scalar
# grid-stride fallback at 1000) and only bf16 inputs. The shared-smooth test
# covers fp8 while the per-expert test covers int8, so both quantized outputs
# stay exercised; the rest stays in the full scope.
CI_SCOPE_PARAMS = {
    "test_shared_smooth_scale": {
        "in_dtype": [torch.bfloat16],
        "out_dtype": [torch.float8_e4m3fn],
        "num_rows,hidden_size": [(37, 4096)],
    },
    "test_per_expert_smooth_scale": {
        "in_dtype": [torch.bfloat16],
        "out_dtype": [torch.int8],
        "num_rows,hidden_size": [(37, 4096)],
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _reference(tokens, smooth_rows, quant_max):
    gate, up = tokens.float().chunk(2, dim=-1)
    smoothed = F.silu(gate) * up * smooth_rows
    scale = smoothed.abs().amax(dim=-1) / quant_max
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    return smoothed, scale


def _assert_matches_reference(quant_tokens, per_token_scale, ref_smoothed, ref_scale):
    torch.testing.assert_close(per_token_scale, ref_scale, rtol=1e-5, atol=1e-6)

    # One quantization step is the only expected difference. INT8 has a
    # uniform absolute step of 0.5 in the scaled domain; FP8 E4M3 keeps 3
    # mantissa bits, so its error is relative (2**-4) down to the subnormal
    # range (smallest subnormal is 2**-9).
    dequant = quant_tokens.float() * per_token_scale[:, None]
    max_scale = float(per_token_scale.max())
    if quant_tokens.dtype == torch.int8:
        rtol, atol = 0.0, max_scale * 0.501
    else:
        rtol, atol = 2.0**-4, max_scale * 2.0**-10
    torch.testing.assert_close(dequant, ref_smoothed, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "in_dtype", SCOPE_PARAMS["test_shared_smooth_scale"]["in_dtype"]
)
@pytest.mark.parametrize(
    "out_dtype", SCOPE_PARAMS["test_shared_smooth_scale"]["out_dtype"]
)
@pytest.mark.parametrize(
    "num_rows,hidden_size",
    SCOPE_PARAMS["test_shared_smooth_scale"]["num_rows,hidden_size"],
)
def test_shared_smooth_scale(in_dtype, out_dtype, num_rows, hidden_size):
    torch.manual_seed(0)

    tokens = torch.randn(num_rows, 2 * hidden_size, dtype=in_dtype, device=DEVICE)
    smooth_scale = (
        torch.rand(hidden_size, dtype=torch.float32, device=DEVICE) + 0.5
    )

    quant_tokens, per_token_scale = swiglu_dynamic_quant(
        tokens, smooth_scale, out_dtype=out_dtype
    )

    assert quant_tokens.shape == (num_rows, hidden_size)
    assert quant_tokens.dtype == out_dtype
    assert per_token_scale.shape == (num_rows,)

    ref_smoothed, ref_scale = _reference(tokens, smooth_scale, QUANT_MAX[out_dtype])
    _assert_matches_reference(quant_tokens, per_token_scale, ref_smoothed, ref_scale)


@pytest.mark.parametrize(
    "in_dtype", SCOPE_PARAMS["test_per_expert_smooth_scale"]["in_dtype"]
)
@pytest.mark.parametrize(
    "out_dtype", SCOPE_PARAMS["test_per_expert_smooth_scale"]["out_dtype"]
)
@pytest.mark.parametrize(
    "num_rows,hidden_size",
    SCOPE_PARAMS["test_per_expert_smooth_scale"]["num_rows,hidden_size"],
)
def test_per_expert_smooth_scale(in_dtype, out_dtype, num_rows, hidden_size):
    torch.manual_seed(0)

    tokens = torch.randn(num_rows, 2 * hidden_size, dtype=in_dtype, device=DEVICE)
    smooth_scale = (
        torch.rand(NUM_EXPERTS, hidden_size, dtype=torch.float32, device=DEVICE) + 0.5
    )
    expert_ids = torch.randint(
        0, NUM_EXPERTS, (num_rows,), dtype=torch.int32, device=DEVICE
    )

    quant_tokens, per_token_scale = swiglu_dynamic_quant(
        tokens, smooth_scale, expert_ids, out_dtype=out_dtype
    )

    assert quant_tokens.shape == (num_rows, hidden_size)
    assert quant_tokens.dtype == out_dtype
    assert per_token_scale.shape == (num_rows,)

    ref_smoothed, ref_scale = _reference(
        tokens, smooth_scale[expert_ids.long()], QUANT_MAX[out_dtype]
    )
    _assert_matches_reference(quant_tokens, per_token_scale, ref_smoothed, ref_scale)


def test_expert_ids_match_broadcast_smooth_scale():
    """All ids pointing at the same expert must match the shared-vector mode."""
    torch.manual_seed(0)
    num_rows, hidden_size = 64, 1024

    tokens = torch.randn(
        num_rows, 2 * hidden_size, dtype=torch.bfloat16, device=DEVICE
    )
    smooth_scale = torch.rand(hidden_size, dtype=torch.float32, device=DEVICE) + 0.5

    shared_q, shared_scale = swiglu_dynamic_quant(tokens, smooth_scale)
    moe_q, moe_scale = swiglu_dynamic_quant(
        tokens,
        smooth_scale.expand(NUM_EXPERTS, hidden_size).contiguous(),
        torch.full((num_rows,), 3, dtype=torch.int32, device=DEVICE),
    )

    torch.testing.assert_close(moe_scale, shared_scale, rtol=0, atol=0)
    torch.testing.assert_close(moe_q.float(), shared_q.float(), rtol=0, atol=0)


def test_out_of_range_expert_ids_are_skipped():
    hidden_size = 512
    tokens = torch.randn(4, 2 * hidden_size, dtype=torch.bfloat16, device=DEVICE)
    smooth_scale = torch.ones(2, hidden_size, dtype=torch.float32, device=DEVICE)
    expert_ids = torch.tensor([-1, 0, 1, 99], dtype=torch.int32, device=DEVICE)

    quant_tokens = torch.zeros(
        4, hidden_size, dtype=torch.float8_e4m3fn, device=DEVICE
    )
    per_token_scale = torch.zeros(4, dtype=torch.float32, device=DEVICE)

    swiglu_dynamic_quant(
        tokens,
        smooth_scale,
        expert_ids,
        quant_tokens=quant_tokens,
        per_token_scale=per_token_scale,
    )

    # Rows 0 and 3 have no owning expert and must be left as the caller wrote them.
    assert per_token_scale[0] == 0
    assert per_token_scale[3] == 0
    assert per_token_scale[1] > 0
    assert per_token_scale[2] > 0


def test_shape_checks():
    hidden_size = 256
    tokens = torch.randn(4, 2 * hidden_size, dtype=torch.bfloat16, device=DEVICE)

    # 2-D smooth_scale without expert_ids
    with pytest.raises(RuntimeError, match="smooth_scale must be"):
        swiglu_dynamic_quant(
            tokens, torch.ones(2, hidden_size, dtype=torch.float32, device=DEVICE)
        )

    # 1-D smooth_scale with expert_ids
    with pytest.raises(RuntimeError, match="smooth_scale must be"):
        swiglu_dynamic_quant(
            tokens,
            torch.ones(hidden_size, dtype=torch.float32, device=DEVICE),
            torch.zeros(4, dtype=torch.int32, device=DEVICE),
        )

# Dropped before collection so CI never spawns a process for these cases.
if get_test_scope() == "ci":
    del test_expert_ids_match_broadcast_smooth_scale
    del test_out_of_range_expert_ids_are_skipped
    del test_shape_checks


def _mx_reference(tokens, smooth_rows):
    """(fp32 SwiGLU rows, int e8m0 exponent [rows, hidden / 32])."""
    gate, up = tokens.float().chunk(2, dim=-1)
    smoothed = F.silu(gate) * up * smooth_rows
    amax = smoothed.abs().unflatten(-1, (-1, 32)).amax(dim=-1)
    scale = torch.clamp(amax / 448.0, min=2.0**-9 / 448.0)
    mantissa, exponent = torch.frexp(scale)
    return smoothed, (exponent + 126 + (mantissa != 0.5).int()).int()


@pytest.mark.parametrize("num_rows,hidden_size", [(37, 4096), (19, 2048), (3, 96)])
@pytest.mark.parametrize("per_expert", [False, True])
@pytest.mark.parametrize("in_dtype", IN_DTYPES)
def test_mxfp8_output(num_rows, hidden_size, per_expert, in_dtype):
    """group_size=32: one e8m0 scale per 32 columns, the power of two at or
    above amax / 448, and the values e4m3 of the row divided by it."""
    torch.manual_seed(0)
    tokens = torch.randn(num_rows, 2 * hidden_size, dtype=in_dtype, device=DEVICE)
    if per_expert:
        smooth = torch.rand(NUM_EXPERTS, hidden_size, device=DEVICE) + 0.5
        ids = torch.randint(
            0, NUM_EXPERTS, (num_rows,), dtype=torch.int32, device=DEVICE
        )
        smooth_rows = smooth[ids.long()]
    else:
        smooth, ids = torch.rand(hidden_size, device=DEVICE) + 0.5, None
        smooth_rows = smooth
    tokens[0, :32] = 0  # an all-zero group gets the floor scale

    q, s = swiglu_dynamic_quant(tokens, smooth, ids, group_size=32)
    assert q.dtype == torch.float8_e4m3fn and q.shape == (num_rows, hidden_size)
    assert s.dtype == torch.float8_e8m0fnu and s.shape == (num_rows, hidden_size // 32)

    ref_smoothed, ref_exp = _mx_reference(tokens, smooth_rows)
    got_exp = s.view(torch.uint8).int()
    # The kernel's native exp can move an amax across a power of two.
    assert int((got_exp - ref_exp).abs().max()) <= 1
    assert float((got_exp != ref_exp).float().mean()) < 1e-3
    assert int(got_exp[0, 0]) == 127 - 17  # 2**-9 / 448 rounds up to 2**-17

    scale = torch.exp2(got_exp.float() - 127).repeat_interleave(32, dim=-1)
    expected = (ref_smoothed / scale).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(q.float(), expected, rtol=2.0**-3, atol=2.0**-9)
    assert float(q.float().abs().max()) <= 448.0


def test_mxfp8_rejects():
    tokens = torch.randn(4, 2 * 1000, dtype=torch.bfloat16, device=DEVICE)
    smooth = torch.ones(1000, device=DEVICE)
    with pytest.raises(RuntimeError, match="group_size must be 0"):
        swiglu_dynamic_quant(tokens, smooth, group_size=16)
    with pytest.raises(RuntimeError, match="multiple of 32"):
        swiglu_dynamic_quant(tokens, smooth, group_size=32)
    tokens, smooth = tokens[:, :1024].contiguous(), smooth[:512].contiguous()
    with pytest.raises(RuntimeError, match="needs quant_tokens float8_e4m3fn"):
        swiglu_dynamic_quant(tokens, smooth, out_dtype=torch.int8, group_size=32)
    with pytest.raises(RuntimeError, match="needs per_token_scale float8_e8m0fnu"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            per_token_scale=torch.empty(4, 16, device=DEVICE),
            group_size=32,
        )
    with pytest.raises(RuntimeError, match=r"\[num_rows, hidden_size / 32\]"):
        swiglu_dynamic_quant(
            tokens,
            smooth,
            per_token_scale=torch.empty(
                4, 8, dtype=torch.float8_e8m0fnu, device=DEVICE
            ),
            group_size=32,
        )
    wide = torch.randn(4, 2 * 8224, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError, match="no work-group size"):
        swiglu_dynamic_quant(wide, torch.ones(8224, device=DEVICE), group_size=32)


def test_rejects_cpu_smooth_scale():
    tokens = torch.ones(2, 256, dtype=torch.bfloat16, device=DEVICE)
    smooth = torch.ones(128, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="same XPU device"):
        swiglu_dynamic_quant(tokens, smooth)


@pytest.mark.parametrize("argument", ["tokens", "quant_tokens", "per_token_scale"])
def test_rejects_invalid_native_ranks(argument):
    inputs = {
        "tokens": torch.ones(2, 256, dtype=torch.bfloat16, device=DEVICE),
        "smooth_scale": torch.ones(128, dtype=torch.float32, device=DEVICE),
        "expert_ids": None,
        "quant_tokens": torch.empty(2, 128, dtype=torch.int8, device=DEVICE),
        "per_token_scale": torch.empty(2, dtype=torch.float32, device=DEVICE),
    }
    tensor = inputs[argument]
    inputs[argument] = tensor.unsqueeze(0) if argument == "per_token_scale" else tensor.flatten()
    with pytest.raises(RuntimeError, match="tokens and quant_tokens must be 2D and per_token_scale must be 1D"):
        _C.swiglu_dynamic_quant(**inputs)


def test_rejects_nonvector_expert_ids():
    tokens = torch.ones(2, 256, dtype=torch.bfloat16, device=DEVICE)
    smooth = torch.ones(2, 128, dtype=torch.float32, device=DEVICE)
    ids = torch.zeros(2, 1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="expert_ids must be 1D"):
        swiglu_dynamic_quant(tokens, smooth, ids)


def test_rejects_row_count_overflow_without_large_allocation():
    tokens = torch.empty(2**31, 0, dtype=torch.bfloat16, device=DEVICE)
    smooth = torch.empty(0, dtype=torch.float32, device=DEVICE)
    quantized = torch.empty(0, 0, dtype=torch.int8, device=DEVICE)
    scales = torch.empty(0, dtype=torch.float32, device=DEVICE)
    with pytest.raises(RuntimeError, match="num_rows must fit int32"):
        _C.swiglu_dynamic_quant(tokens, smooth, None, quantized, scales)


@pytest.mark.parametrize("invalid,message", [
    ("cpu_tokens", "tokens must be on XPU"),
    ("cpu_expert_ids", "expert_ids must be on the same XPU device as tokens"),
    ("no_experts", "num_experts must be positive and fit int32"),
])
def test_rejects_invalid_native_inputs(invalid, message):
    tokens = torch.ones(2, 256, dtype=torch.bfloat16, device=DEVICE)
    smooth = torch.ones(2, 128, dtype=torch.float32, device=DEVICE)
    ids = torch.zeros(2, dtype=torch.int32, device=DEVICE)
    quantized = torch.empty(2, 128, dtype=torch.int8, device=DEVICE)
    scales = torch.empty(2, dtype=torch.float32, device=DEVICE)
    if invalid == "cpu_tokens":
        tokens = tokens.cpu()
    elif invalid == "cpu_expert_ids":
        ids = ids.cpu()
    else:
        smooth = smooth[:0]
    with pytest.raises(RuntimeError, match=message):
        _C.swiglu_dynamic_quant(tokens, smooth, ids, quantized, scales)
