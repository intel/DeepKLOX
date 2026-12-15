# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Test FP32/BF16/FP16 gated add + LayerNorm + MXFP8 against Torch.

The in-place residual and other-input immutability are bit-exact. Output shape/dtype/stride
and scale bytes are checked separately from numerical payload accuracy.
Isolated quantization tests require byte-exact payloads, including signed zero.
End-to-end quantized outputs require per-token cosine similarity >0.99.
"""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

import deepklox

from .utils import get_test_scope

pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU"),
    pytest.mark.skipif(
        not hasattr(deepklox._C, "fused_add_layer_norm_quant"),
        reason="requires Xe3P and DEEPKLOX_ENABLED_KERNELS including norm",
    ),
]

EPSILON = 1e-6
COSINE_THRESHOLD = 0.99


@dataclass(frozen=True)
class Case:
    name: str
    tokens: int
    head_dim: int
    dtype: torch.dtype = torch.bfloat16
    row_gate: bool = False
    mode: str = "random"
    eps: float = EPSILON
    stream: bool = False


# Add or remove individual cases here. head_dim is the flattened LayerNorm
# width (e.g. 40 heads * 128 = 5120), not one attention head's width.
CASES = (
    Case("single_token", 1, 5120),
    Case("three_tokens", 3, 5120),
    Case("seventeen_tokens", 17, 5120),
    Case("thirty_three_tokens", 33, 5120),
    Case("wan_head_dim_5120", 65, 5120),
    Case("fp32", 65, 5120, dtype=torch.float32),
    Case("fp16", 65, 5120, dtype=torch.float16),
    Case("per_row_gate", 19, 5120, row_gate=True),
    Case("fp32_per_row_gate", 19, 5120, dtype=torch.float32, row_gate=True),
    Case("fp16_per_row_gate", 19, 5120, dtype=torch.float16, row_gate=True),
    Case("custom_eps", 7, 5120, eps=1e-5),
    Case("constant", 5, 5120, mode="constant"),
    Case("near_constant", 5, 5120, mode="near_constant"),
    Case("zero", 5, 5120, mode="zero"),
    Case("fp32_zero", 5, 5120, dtype=torch.float32, mode="zero"),
    Case("fp16_zero", 5, 5120, dtype=torch.float16, mode="zero"),
    Case("cancellation", 5, 5120, mode="cancellation"),
    Case("quant_only", 5, 5120, mode="quant_only"),
    Case("non_default_stream", 3, 5120, stream=True),
)

FULL_CASES = (
    Case("run_ring_sp8_bf16", 7176, 2048, dtype=torch.bfloat16),
    Case("run_ring_sp8_bf16", 7176, 3072, dtype=torch.bfloat16),
    Case("run_ring_sp8_bf16", 7176, 8192, dtype=torch.bfloat16),
    Case("run_ring_sp8_bf16", 7176, 5120, dtype=torch.bfloat16),
    Case("run_ring_sp8_fp32", 7176, 5120, dtype=torch.float32),
    Case("run_ring_sp8_fp16", 7176, 5120, dtype=torch.float16),
    Case("wan_9450_bf16", 9450, 5120, dtype=torch.bfloat16),
    Case("wan_9450_fp32", 9450, 5120, dtype=torch.float32),
    Case("wan_9450_fp16", 9450, 5120, dtype=torch.float16),
    Case("run_ring_global", 57408, 5120),
)


@pytest.fixture
def kernel():
    return deepklox.fused_add_layer_norm_quant


def quantize_reference(x):
    """Pure Torch equivalent of the finite BF16 group-32 XPU MXFP8 path.

    Reviewed against per_token_group_quant_mxfp8_kernel in fp8_quant.cpp,
    mx_quant_utils.h (mxfp8_scale/pack8), quant_utils.h (scale floor), and
    mxfp4_quant.h (pow2_ceil_scale). This models the Xe3 ASM path, including
    its intermediate FP16 conversion, not the unrelated CUDA scale layout.
    NaN/Inf are outside the model adapter's finite-input contract.
    """
    if x.dtype != torch.bfloat16 or x.ndim != 2:
        raise ValueError("expected finite BF16 [M,K]")
    m, k = x.shape
    if m == 0 or k == 0 or k % 32:
        raise ValueError("expected nonempty [M,K], K divisible by 32")
    if not torch.isfinite(x).all().item():
        raise ValueError("MXFP8 reference requires finite input")
    groups = x.contiguous().float().reshape(m, k // 32, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-10)
    # Native floor is on scale, not absmax: zero groups yield 2**-17,
    # whose E8M0 byte is 110 (NOT 0 or 127).
    unrounded = (amax / 448.0).clamp_min(1.0 / (448.0 * 512.0))
    bits = unrounded.contiguous().view(torch.int32)
    # Match IEEE754 ceil-to-pow2 exactly; log2/ceil can lose boundary bits.
    exponent = (bits >> 23) + ((bits & 0x007FFFFF) != 0).to(torch.int32)
    # For finite BF16 and this floor, exponents are normal and <=253:
    # the native tiny/overflow fallback is unreachable.
    inv_scale = ((254 - exponent) << 23).contiguous().view(torch.float32)
    scaled = (groups * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    # EXACT_IN_FP16=true: FP32 -> FP16 -> E4M3 RNE.
    q = scaled.to(torch.float16).to(torch.float8_e4m3fn).reshape(m, k)
    # Torch XPU conversion can erase -0; native fcvt preserves its sign.
    # Positive scaling/clamping cannot change a finite source's sign.
    sign = ((x.contiguous().view(torch.int16) >> 8) & 0x80).to(torch.uint8)
    q = ((q.view(torch.uint8) & 0x7F) | sign).view(torch.float8_e4m3fn)
    # Reinterpret the exponent byte; numerically casting it would be wrong.
    scale = exponent.to(torch.uint8).view(torch.float8_e8m0fnu)
    return q, scale


def check_reference():
    """Independent known encodings, ties, floor and scale-boundary checks."""
    values = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 1.0625, 1.1875, 448.0, -448.0],
        device="xpu", dtype=torch.bfloat16).repeat(4).reshape(1, 32)
    q, scale = quantize_reference(values)
    expected = torch.tensor([0, 128, 56, 184, 56, 58, 126, 254],
                            device="xpu", dtype=torch.uint8).repeat(4)
    assert torch.equal(q.view(torch.uint8).flatten(), expected)
    assert scale.view(torch.uint8).item() == 127
    # Each row has one group; 3.5/448=2**-7 exactly, next BF16 rounds up.
    amax = torch.tensor([0.0, 1e-8, 3.484375, 3.5, 3.515625, 448.0],
                        device="xpu", dtype=torch.bfloat16)
    _, scale = quantize_reference(amax[:, None].expand(-1, 32))
    expected = torch.tensor([110, 110, 120, 120, 121, 127],
                            device="xpu", dtype=torch.uint8).reshape(-1, 1)
    assert torch.equal(scale.view(torch.uint8), expected)
    print("Pure Torch reference encoding/boundary self-checks passed.")


def reference(x, y, gate, weight, bias, eps=EPSILON):
    # Preserve the model's multiply/add roundings in the input dtype.
    residual = x.clone()
    residual.add_(y * gate.squeeze())
    norm = F.layer_norm(residual, (x.shape[1],), weight, bias, eps)
    # The MXFP8 projection expects the LayerNorm result as BF16.
    q, scale = quantize_reference(norm.to(torch.bfloat16))
    return q, scale, residual


def make_inputs(rows, width, row_gate=False, dtype=torch.bfloat16):
    def rand(*shape):
        return torch.randn(shape, device="xpu", dtype=dtype)

    gate = rand(rows, 1, width) if row_gate else rand(1, 1, width)
    return (rand(rows, width), rand(rows, width), gate,
            (rand(width) * 0.2 + 1).contiguous(), rand(width) * 0.1)


def exact(name, actual, expected):
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    assert actual.device == expected.device, name
    assert torch.equal(actual.contiguous().view(torch.uint8),
                       expected.contiguous().view(torch.uint8)), name


def check(name, got, ref):
    q, scale, residual = got
    qr, sr, rr = ref
    for a, b in zip(got, ref):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.device == b.device and a.is_contiguous()
        assert a.stride() == b.stride()
    assert q.dtype == torch.float8_e4m3fn
    assert scale.dtype == torch.float8_e8m0fnu
    exact(name + " residual", residual, rr)
    scale_diff = (scale.view(torch.uint8).int() - sr.view(torch.uint8).int()).abs()
    # A different FP32 LayerNorm reduction order can move a maximum across a
    # power-of-two boundary; the reference quantizer itself stays bit-exact.
    assert scale_diff.max().item() <= 1 and scale_diff.count_nonzero().item() <= max(
        0, scale.numel() // 1_000_000
    ), f"{name} scale exponent differs beyond the LayerNorm boundary tolerance"
    min_cos, min_token = 1.0, 0
    passed = True
    # Bounded validation memory, including for the full 57,408-token case.
    for start in range(0, q.shape[0], 256):
        a = q[start:start + 256].float().reshape(-1, q.shape[1] // 32, 32)
        b = qr[start:start + 256].float().reshape_as(a)
        a = (a * scale[start:start + 256].float().unsqueeze(-1)).flatten(1)
        b = (b * sr[start:start + 256].float().unsqueeze(-1)).flatten(1)
        # Match lightx2v_norm_rope: CPU FP64, rescale before taking norms,
        # both-zero=1, one-zero=0, and non-finite rows fail.
        a, b = a.cpu().double(), b.cpu().double()
        finite = torch.isfinite(a).all(-1) & torch.isfinite(b).all(-1)
        a_max = a.abs().amax(-1, keepdim=True)
        b_max = b.abs().amax(-1, keepdim=True)
        a_zero, b_zero = a_max == 0, b_max == 0
        a = a / torch.where(a_zero, 1.0, a_max)
        b = b / torch.where(b_zero, 1.0, b_max)
        a = a / torch.where(a_zero, 1.0, a.norm(dim=-1, keepdim=True))
        b = b / torch.where(b_zero, 1.0, b.norm(dim=-1, keepdim=True))
        cosine = (a * b).sum(-1).clamp(-1.0, 1.0)
        cosine = torch.where((a_zero & b_zero).squeeze(-1), 1.0, cosine)
        cosine = torch.where(finite, cosine, float("nan"))
        passed &= bool(torch.all(cosine > COSINE_THRESHOLD))
        value, token = cosine.min(dim=0)
        if not torch.isfinite(value) or value.item() < min_cos:
            min_cos, min_token = value.item(), start + token.item()
    #print(f"{name}: cos_sim min={min_cos:.8f}, token={min_token}")
    assert passed, (
        f"{name} cosine similarity at token {min_token} is "
        f"{min_cos:.8f}, expected > {COSINE_THRESHOLD}"
    )


def run_case(kernel, rows, width, row_gate=False, mode="random", eps=EPSILON,
             dtype=torch.bfloat16):
    inputs = make_inputs(rows, width, row_gate, dtype)
    x, y, gate, weight, bias = inputs
    if mode == "constant":
        x.fill_(16)
        y.zero_()
    elif mode == "near_constant":
        x.fill_(64)
        x[:, ::17] = 64.5
        y.zero_()
    elif mode == "zero":
        x.zero_()
        y.zero_()
        bias.zero_()
    elif mode == "cancellation":
        y.copy_(-x)
        gate.fill_(1)
    elif mode == "quant_only":
        # With gamma=0, LayerNorm output is exactly bias: tests native quant
        # scale boundaries, signs, subnormals and nonuniform scale addressing.
        weight.zero_()
        base = torch.tensor([0., -0., 1e-8, -1e-8, 0.001, -0.001,
                             1., -1., 1.0625, -1.1875, 3.5, 3.515625,
                             224., -448., 448., 0.], device="xpu")
        pattern = base.repeat((width + 15) // 16)[:width]
        powers = torch.arange(width // 32, device="xpu") % 13 - 6
        pattern *= torch.exp2(powers.float()).repeat_interleave(32)
        bias.copy_(pattern.to(torch.bfloat16))
    snapshots = tuple(t.clone() for t in inputs)
    expected = reference(*inputs, eps)
    actual = kernel(*inputs, eps)
    name = f"{mode} token={rows} head_dim={width} dtype={dtype} row_gate={row_gate} eps={eps}"
    assert actual[2].data_ptr() == x.data_ptr(), f"{name} x must be updated in place"
    exact(f"{name} in-place x", x, expected[2])
    check(name, actual, expected)
    for i, (t, before) in enumerate(zip(inputs[1:], snapshots[1:]), start=1):
        exact(f"{name} input {i}", t, before)


def check_invalid(kernel):
    inputs = make_inputs(2, 5120)
    bad = list(inputs)
    bad[2] = torch.ones((2, 1), device="xpu", dtype=torch.bfloat16)
    invalid = [(*bad, EPSILON), (*inputs, 0.0)]
    bad = list(inputs)
    bad[0] = bad[0].float()
    invalid.append((*bad, EPSILON))
    bad = list(inputs)
    bad[1] = bad[1][:1]
    invalid.append((*bad, EPSILON))
    bad = list(inputs)
    bad[0] = bad[0][:, :4096].contiguous()
    invalid.append((*bad, EPSILON))
    for index in (1, 2):
        for dtype in (torch.float32, torch.float16):
            bad = list(inputs)
            bad[index] = bad[index].to(dtype)
            invalid.append((*bad, EPSILON))
    for args in invalid:
        with pytest.raises(RuntimeError):
            kernel(*args)


def run_test_case(kernel, case):
    torch.manual_seed(20261022)
    if case.stream:
        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            run_case(kernel, case.tokens, case.head_dim, case.row_gate,
                     case.mode, case.eps, case.dtype)
        stream.synchronize()
    else:
        run_case(kernel, case.tokens, case.head_dim, case.row_gate,
                 case.mode, case.eps, case.dtype)


@torch.inference_mode()
def test_quantize_reference():
    check_reference()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@torch.inference_mode()
def test_fused_add_layer_norm_quant(kernel, case):
    run_test_case(kernel, case)


@pytest.mark.skipif(get_test_scope() == "ci", reason="Skipped in CI to save time")
@pytest.mark.parametrize("case", FULL_CASES, ids=lambda case: case.name)
@torch.inference_mode()
def test_fused_add_layer_norm_quant_full(kernel, case):
    run_test_case(kernel, case)


@torch.inference_mode()
def test_invalid_inputs(kernel):
    torch.manual_seed(20261022)
    check_invalid(kernel)
