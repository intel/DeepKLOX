# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Wan tests: decoded prepared MXFP4 and FP8-mixed outputs.

The pure PyTorch MXFP4 oracle includes the kernel's physical output layouts.
V is permuted before scale grouping according to the attention score mode.
It is intentionally incompatible with the old token-major Wan MXFP4 output.
BF16 norm/RoPE rounding remains unchanged. FP8 mixed uses
FP4 Q/K and sequence-grouped FP8 V.
Output numerical acceptance uses per-token cosine similarity > 0.99. Quantized
outputs are compared to decoded reference-quantized outputs, not the original
BF16 values: this measures reference-kernel agreement, not inherent FP4 loss.
Physical shape/dtype/device/API checks remain independent of numerical checks.
Untransformed MXFP4 V payloads and scales are also checked bit-exactly.
Input immutability and reference encoding/layout self-checks are bit-exact;
they must not use the relaxed output numerical acceptance criterion.
"""

from __future__ import annotations

import math
import os
import signal
import struct
import subprocess
import sys
from dataclasses import dataclass

import pytest
import torch

import deepklox

from .utils import get_test_scope

pytestmark = [
    pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU"),
    pytest.mark.skipif(
        not hasattr(deepklox._C, "fused_norm_rope_quant"),
        reason="requires Xe3P and DEEPKLOX_ENABLED_KERNELS including norm",
    ),
]

DEVICE = torch.device("xpu")
HEAD_DIM = 128
GROUP_SIZE = 32
EPSILON = 1e-6
COSINE_THRESHOLD = 0.99


@dataclass(frozen=True)
class Case:
    name: str
    tokens: int
    heads: int
    precision: str
    use_positions: bool = False
    model_cache_shape: bool = False


CASES = (
    Case("wan_bf16", 24, 40, "bf16"),
    Case("wan_bf16_single_token", 1, 2, "bf16"),
    Case("wan_bf16_odd_positions", 5, 6, "bf16", True),
    Case("wan_fp8_mixed_positions", 31, 40, "fp8_mixed", True),
    Case("wan_fp8_mixed_model_cache", 31, 40, "fp8_mixed", True, True),
    Case("wan_fp8_mixed_single_token", 1, 2, "fp8_mixed"),
    Case("wan_fp8_mixed_padding", 65, 6, "fp8_mixed", True),
    Case("wan_mxfp4", 64, 40, "mxfp4"),
    Case("wan_mxfp8_single_token", 1, 2, "mxfp8"),
    Case("wan_mxfp8_padding_positions", 65, 6, "mxfp8", True, True),
)

FULL_CASES = (
    # run_ring.sh: effective 57,408-token grid, sharded over eight SP ranks.
    # Ring transport precision is outside this kernel.
    Case("run_ring_sp8", 57408 // 8, 40, "bf16"),
    Case("run_ring_sp8", 57408 // 8, 40, "fp8_mixed"),
    Case("run_ring_sp8", 57408 // 8, 40, "mxfp4"),
    Case("run_ring_sp8", 57408 // 8, 40, "mxfp8"),

    Case("wan_mxfp4", 9450, 16, "bf16"),
    Case("wan_mxfp4", 9450, 24, "bf16"),
    Case("wan_mxfp4", 9450, 64, "bf16"),
    Case("wan_mxfp4", 9450, 40, "bf16"),
    Case("wan_mxfp4", 9450, 40, "fp8_mixed"),
    Case("wan_mxfp4", 9450, 40, "mxfp4"),

)


@pytest.fixture
def kernel():
    return deepklox.fused_norm_rope_quant


@pytest.fixture(params=("0", "1"), ids=("fp32_scores", "bf16_scores"), autouse=True)
def score_mode(request, monkeypatch):
    monkeypatch.setenv("DEEPKLOX_SAGE_V3_BF16_SCORES", request.param)


def reference_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    tokens, heads, _ = x.shape
    flat = x.reshape(tokens, -1)
    normalized = (
        flat.float()
        * torch.rsqrt(flat.float().square().mean(-1, keepdim=True) + EPSILON)
    ).to(torch.bfloat16)
    weighted = (normalized * weight).reshape(tokens, heads, HEAD_DIM)
    pairs = weighted.float().reshape(tokens, heads, HEAD_DIM // 2, 2)
    first, second = pairs.unbind(-1)
    cosine = cos[:, None, :]
    sine = sin[:, None, :]
    return torch.stack(
        (first * cosine - second * sine, first * sine + second * cosine),
        dim=-1,
    ).flatten(-2).to(torch.bfloat16)


def check_cosine(
    name: str,
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    """Compare logical token rows, with both-zero=1 and one-zero=0.

    CPU float64 reconstruction/normalization avoids FP32 overflow/underflow
    and does not require device FP64 support. Rescale before taking norms;
    do not use an epsilon that would erase tiny, nonzero rows.
    """
    assert actual.shape == expected.shape, name
    assert actual.ndim >= 2 and actual.shape[0] > 0, name
    chunks = []
    for got, ref in zip(actual.split(256), expected.split(256)):
        got = got.detach().to(device="cpu", dtype=torch.float64).flatten(1)
        ref = ref.detach().to(device="cpu", dtype=torch.float64).flatten(1)
        finite = torch.isfinite(got).all(-1) & torch.isfinite(ref).all(-1)
        got_max = got.abs().amax(-1, keepdim=True)
        ref_max = ref.abs().amax(-1, keepdim=True)
        got_zero, ref_zero = got_max == 0, ref_max == 0
        got = got / torch.where(got_zero, 1.0, got_max)
        ref = ref / torch.where(ref_zero, 1.0, ref_max)
        got = got / torch.where(got_zero, 1.0, got.norm(dim=-1, keepdim=True))
        ref = ref / torch.where(ref_zero, 1.0, ref.norm(dim=-1, keepdim=True))
        similarity = (got * ref).sum(-1).clamp(-1.0, 1.0)
        similarity = torch.where((got_zero & ref_zero).squeeze(-1), 1.0, similarity)
        chunks.append(torch.where(finite, similarity, float("nan")))
    similarities = torch.cat(chunks)
    minimum, token = similarities.min(dim=0)
    #print(
    #    f"{name}: cos_sim min={minimum.item():.8f}, "
    #    f"mean={similarities.mean().item():.8f}, token={token.item()}"
    #)
    assert torch.all(similarities > COSINE_THRESHOLD).item(), (
        f"{name} cosine similarity at token {token.item()} is "
        f"{minimum.item():.8f}, expected > {COSINE_THRESHOLD}"
    )


def _bf16_components(bits: torch.Tensor):
    """Integer normalization matching the native BF16 scalar fallback."""
    magnitude = bits & 0x7FFF
    source_exponent = magnitude >> 7
    mantissa = magnitude & 0x7F
    leading = torch.zeros_like(mantissa)
    for bit in range(1, 7):
        leading = torch.where(mantissa >= (1 << bit), bit, leading)
    exponent = torch.where(source_exponent == 0, leading - 133, source_exponent - 127)
    mantissa = torch.where(
        source_exponent == 0, (mantissa << (7 - leading)) & 0x7F, mantissa
    )
    return magnitude, exponent, mantissa


def reference_mxfp4_groups(groups: torch.Tensor):
    """Return E2M1 nibbles and UE8M0 bytes for [..., 32] finite BF16 groups.

    Uses integer exponent selection and round-to-nearest-even encoding.
    No log2 approximation, epsilon floor, float scaling, or tolerance-based
    acceptance is used.
    """
    if groups.dtype != torch.bfloat16 or groups.shape[-1] != GROUP_SIZE:
        raise ValueError("expected BF16 groups with last dimension 32")
    bits = groups.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if torch.any((bits & 0x7F80) == 0x7F80):
        raise ValueError("strict reference supports finite BF16; NaN/Inf are undefined here")
    amax_bits = (bits & 0x7FFF).amax(dim=-1)
    _, amax_exponent, amax_mantissa = _bf16_components(amax_bits)
    scale_exponent = (amax_exponent - 2 + (amax_mantissa > 64).int()).clamp(-127, 127)
    scale_exponent = torch.where(amax_bits == 0, 0, scale_exponent)
    scales = (scale_exponent + 127).to(torch.uint8)

    magnitude, exponent, mantissa = _bf16_components(bits)
    exponent = exponent - scale_exponent.unsqueeze(-1)
    code = ((exponent + 1) << 1) | (mantissa >> 6)
    remainder = mantissa & 0x3F
    normal = code + ((remainder > 32) | ((remainder == 32) & ((code & 1) != 0))).int()
    # Clamp before shifting: native round_shift_right_rne returns zero for >=32.
    shift = (6 - exponent).clamp(1, 31)
    significand = 128 + mantissa
    truncated = significand >> shift
    remainder = significand & ((1 << shift) - 1)
    halfway = 1 << (shift - 1)
    subnormal = truncated + (
        (remainder > halfway) | ((remainder == halfway) & ((truncated & 1) != 0))
    ).int()
    subnormal = torch.where(6 - exponent >= 32, 0, subnormal)
    codes = torch.where(exponent >= 0, normal, subnormal)
    codes = torch.where(magnitude == 0, 0, codes) | ((bits >> 12) & 8)
    return codes.to(torch.uint8), scales


def _v_key_slots(device):
    keys = torch.arange(64, device=device, dtype=torch.int64)
    if os.environ.get("DEEPKLOX_SAGE_V3_BF16_SCORES") == "1":
        return 8 * ((keys & 15) >> 1) + 2 * (keys >> 4) + (keys & 1)
    return torch.where(keys < 32, 2 * keys, 2 * (keys - 32) + 1)


def _v_logical_rows(values):
    heads, sequence, dim = values.shape
    return (
        values.reshape(heads, -1, 64, dim)
        .index_select(2, _v_key_slots(values.device))
        .reshape(heads, sequence, dim)
    )


def _prepack_v_codes(codes: torch.Tensor) -> torch.Tensor:
    """[H, padded_S, 128] E2M1 codes -> BDPAS tile/copy-fragment bytes."""
    heads, sequence, _ = codes.shape
    chunk = torch.arange(256, device=codes.device, dtype=torch.int64)[:, None]
    byte = torch.arange(16, device=codes.device, dtype=torch.int64)[None, :]
    q = chunk & 7
    bb = (chunk >> 3) & 15
    nbase = (
        2 * ((q >> 2) & 1) + 16 * (q & 1) + 64 * ((q >> 1) & 1)
        + 32 * (chunk >> 7) + 4 * (bb & 3)
    )
    i = 2 * (byte & 3) + 8 * (byte >> 3)
    k = 8 * (bb >> 2) + (i & 7) + 32 * (i >> 3)
    n = nbase + ((byte >> 2) & 1)
    tile = codes.reshape(heads, sequence // 64, 64 * HEAD_DIM)
    low = tile[..., (k * HEAD_DIM + n).flatten()]
    high = tile[..., ((k + 1) * HEAD_DIM + n).flatten()]
    return (low | (high << 4)).contiguous().flatten()


def shape_prepared_outputs(payloads, scales, heads, padded, *, mixed=False, all_fp8=False):
    """Attach physical dimensions without changing reference storage bytes."""
    qk_bytes = HEAD_DIM if all_fp8 else HEAD_DIM // 2
    v_shape = ((heads, padded, HEAD_DIM) if mixed else
               (heads, padded // 64, 64 * HEAD_DIM // 2))
    return (
        payloads[0].reshape(heads, padded, qk_bytes),
        payloads[1].reshape(heads, padded, qk_bytes),
        payloads[2].reshape(v_shape),
        scales[0].reshape(heads, HEAD_DIM // GROUP_SIZE, padded),
        scales[1].reshape(heads, HEAD_DIM // GROUP_SIZE, padded),
        scales[2].reshape(heads, padded // GROUP_SIZE, HEAD_DIM),
    )


def reference_attn_mxfp4_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    valid_kv_len: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Pure PyTorch oracle for the kernel's six shaped MXFP4 uint8 outputs.

    Q/K payload: [H, padded_S, D/2]; Q/K scale: [H, D/32, padded_S].
    V payload: BDPAS prepacked; V scale: [H, padded_S/32, D].
    V scales group physical slots after score-mode-dependent token permutation.
    HND/NHD describes source strides only, not these destination layouts.
    """
    layout = tensor_layout.upper()
    if layout not in ("HND", "NHD"):
        raise ValueError("tensor_layout must be HND or NHD")
    for x in (q, k, v):
        if x.dtype != torch.bfloat16 or x.ndim != 4 or x.shape != q.shape:
            raise ValueError("Q/K/V must have matching rank-4 BF16 shapes")
        if x.device != q.device or x.stride(-1) != 1:
            raise ValueError("Q/K/V need the same device and contiguous head dimension")
    hnd = tuple(x if layout == "HND" else x.permute(0, 2, 1, 3) for x in (q, k, v))
    batch, heads, sequence, dim = hnd[0].shape
    if batch != 1 or heads <= 0 or sequence <= 0 or dim != HEAD_DIM:
        raise ValueError("requires B=1, H>0, S>0, D=128")
    valid = sequence if valid_kv_len is None else valid_kv_len
    if not isinstance(valid, int) or not 0 <= valid <= sequence:
        raise ValueError("valid_kv_len must be an integer in [0, sequence]")
    padded = (sequence + 63) // 64 * 64
    payloads, scales = [], []
    for operand, x in enumerate(hnd):
        source = torch.zeros((heads, padded, dim), dtype=x.dtype, device=x.device)
        length = sequence if operand == 0 else valid
        source[:, :length] = x[0, :, :length]
        if operand < 2:
            codes, scale = reference_mxfp4_groups(source.reshape(heads, padded, 4, 32))
            codes = codes.reshape(heads, padded, dim)
            payload = (codes[..., 0::2] | (codes[..., 1::2] << 4)).flatten()
            scale = scale.permute(0, 2, 1).contiguous().flatten()
        else:
            source = source.reshape(heads, -1, 64, dim).index_select(
                2, _v_key_slots(source.device).argsort()
            ).reshape(heads, padded, dim)
            groups = source.transpose(1, 2).contiguous().reshape(heads, dim, padded // 32, 32)
            codes, scale = reference_mxfp4_groups(groups)
            codes = codes.reshape(heads, dim, padded).transpose(1, 2).contiguous()
            payload = _prepack_v_codes(codes)
            scale = scale.permute(0, 2, 1).contiguous().flatten()
        payloads.append(payload)
        scales.append(scale)
    return shape_prepared_outputs(payloads, scales, heads, padded)


def reference_attn_fp8_mixed_prepare(q, k, v, tensor_layout="HND", *, all_fp8=False):
    """Mixed output grids; V quantizes 32 sequence positions per column."""
    layout = tensor_layout.upper()
    if layout not in ("HND", "NHD"):
        raise ValueError("tensor_layout must be HND or NHD")
    hnd = tuple(
        x if layout == "HND" else x.permute(0, 2, 1, 3) for x in (q, k, v)
    )
    batch, heads, sequence, dim = hnd[0].shape
    if batch != 1 or heads <= 0 or sequence <= 0 or dim != HEAD_DIM:
        raise ValueError("requires B=1, H>0, S>0, D=128")
    padded = (sequence + 63) // 64 * 64
    payloads, scales = [], []
    for operand, x in enumerate(hnd):
        if x.dtype != torch.bfloat16 or x.shape != hnd[0].shape:
            raise ValueError("Q/K/V must have matching BF16 shapes")
        source = torch.zeros((heads, padded, dim), dtype=x.dtype, device=x.device)
        source[:, :sequence] = x[0]
        if operand < 2 and all_fp8:
            groups = source.reshape(heads, padded, 4, 32)
            amax = groups.float().abs().amax(dim=-1)
            unrounded = torch.where(amax > 0, amax / 448.0, 1.0)
            bits = unrounded.contiguous().view(torch.int32)
            exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
            inverse = torch.exp2(127 - exponent.float()).to(torch.bfloat16)
            scaled = (groups * inverse.unsqueeze(-1)).to(torch.bfloat16)
            codes = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
            sign = ((scaled.view(torch.int16).int() >> 8) & 128).to(torch.uint8)
            payload = ((codes & 127) | sign).contiguous().flatten()
            scale = exponent.to(torch.uint8).permute(0, 2, 1).contiguous().flatten()
        elif operand < 2:
            codes, scale = reference_mxfp4_groups(source.reshape(heads, padded, 4, 32))
            codes = codes.reshape(heads, padded, dim)
            payload = (codes[..., 0::2] | (codes[..., 1::2] << 4)).flatten()
            scale = scale.permute(0, 2, 1).contiguous().flatten()
        else:
            groups = source.reshape(heads, padded // 32, 32, dim)
            amax = groups.float().abs().amax(dim=2)
            unrounded = torch.where(amax > 0, amax / 448.0, 1.0)
            bits = unrounded.contiguous().view(torch.int32)
            exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
            scale = exponent.to(torch.uint8)
            inverse = torch.exp2(127 - exponent.float()).to(torch.bfloat16)
            scaled = (groups * inverse.unsqueeze(2)).to(torch.bfloat16)
            payload = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
            # Torch's XPU cast can lose -0; the native BF16 fcvt preserves it.
            sign = ((scaled.view(torch.int16).int() >> 8) & 128).to(torch.uint8)
            payload = ((payload & 127) | sign).contiguous().flatten()
            scale = scale.contiguous().flatten()
        payloads.append(payload)
        scales.append(scale)
    return shape_prepared_outputs(
        payloads, scales, heads, padded, mixed=True, all_fp8=all_fp8
    )


def decode_prepared_fp8_v(data, scales, heads):
    padded = data.numel() // (heads * HEAD_DIM)
    assert data.ndim == scales.ndim == 3 and padded % 64 == 0
    values = data.cpu().view(torch.float8_e4m3fn).float().double()
    values = values.reshape(heads, padded, HEAD_DIM)
    scale = _decode_scale(scales).reshape(heads, padded // 32, HEAD_DIM)
    return (values * scale.repeat_interleave(32, dim=1)).permute(1, 0, 2)


def reference_mxfp8_mean(value, valid):
    """Match the native split sums and eight-slice FP32 reduction order."""
    _, heads, sequence, dim = value.shape
    if valid == 0:
        return torch.zeros((1, heads, dim), device=value.device)
    chunk = 64 if sequence <= 512 else 192 if sequence <= 14352 else 384
    splits = (valid + chunk - 1) // chunk
    source = torch.zeros((heads, splits * chunk, dim), dtype=torch.float32)
    source[:, :valid] = value[0, :, :valid].float().cpu()
    source = source.reshape(heads, splits, chunk, dim)
    even = torch.zeros((heads, splits, dim))
    odd = torch.zeros_like(even)
    for token in range(0, chunk, 2):
        even = even + source[:, :, token]
        if token + 1 < chunk:
            odd = odd + source[:, :, token + 1]
    partial = even + odd
    slices = []
    for lane in range(8):
        total = torch.zeros((heads, dim))
        for split in range(lane, splits, 8):
            total = total + partial[:, split]
        slices.append(total)
    for stride in (1, 2, 4):
        slices = [slices[index] + slices[index ^ stride] for index in range(8)]
    inverse = torch.tensor(1.0 / valid, dtype=torch.float32)
    return (slices[0] * inverse).unsqueeze(0).to(value.device)


def reference_attn_fp8_prepare(
    q, k, v, tensor_layout="HND", *, smooth_v=False, qk_rotation=None,
    rotation_seed=42, valid_kv_len=None,
):
    """MXFP8 with FP32 RNE, scale floor, optional RH128 and V smoothing."""
    hnd = tuple(x if tensor_layout == "HND" else x.permute(0, 2, 1, 3)
                for x in (q, k, v))
    _, heads, sequence, dim = hnd[0].shape
    valid = sequence if valid_kv_len is None else valid_kv_len
    padded = (sequence + 63) // 64 * 64
    mean = (reference_mxfp8_mean(hnd[2], valid) if smooth_v else
            torch.zeros((1, heads, dim), device=q.device))
    rotate = qk_rotation in ("auto", "rh128")
    if rotate:
        generator = torch.Generator(device="cpu").manual_seed(rotation_seed)
        signs = (torch.randint(0, 2, (dim,), generator=generator) * 2 - 1).to(q.device)
    payloads, scales = [], []
    for operand, tensor in enumerate(hnd):
        values = tensor[0].float()
        length = sequence if operand == 0 else valid
        if operand < 2 and rotate:
            values = values * signs
            for stride in (1, 2, 4, 8, 16, 32, 64):
                pairs = values.reshape(heads, sequence, -1, 2 * stride)
                lower, upper = pairs[..., :stride], pairs[..., stride:]
                values = torch.cat((lower + upper, lower - upper), -1).reshape(
                    heads, sequence, dim)
            values = (values * 0.08838834764831845).bfloat16().float()
        if operand == 2 and smooth_v:
            values = values - mean[0, :, None, :]
        source = torch.zeros((heads, padded, dim), device=q.device)
        source[:, :length] = values[:, :length]
        groups = (source.reshape(heads, padded, 4, 32) if operand < 2 else
                  source.reshape(heads, padded // 32, 32, dim))
        axis = -1 if operand < 2 else 2
        mantissa, exponent = torch.frexp((groups.abs().amax(axis) / 448).clamp_min(1e-30))
        exponent = exponent - (mantissa == 0.5).to(exponent.dtype)
        scaled = (groups * (1.0 / torch.exp2(exponent)).unsqueeze(axis)).clamp(-448, 448)
        code = scaled.to(torch.float8_e4m3fn).view(torch.uint8)
        sign = ((scaled.contiguous().view(torch.int32) >> 24) & 128).to(torch.uint8)
        payloads.append(((code & 127) | sign).flatten())
        scale = (exponent + 127).to(torch.uint8)
        if operand < 2:
            scale = scale.permute(0, 2, 1).contiguous()
            scale[:, :, length:] = 127
        else:
            scale[:, (valid + 31) // 32:] = 127
        scales.append(scale.flatten())
    outputs = shape_prepared_outputs(payloads, scales, heads, padded, mixed=True, all_fp8=True)
    if smooth_v:
        outputs = (*outputs, mean)
    return outputs


def decode_prepared_fp8_qk(data, scales, heads):
    padded = data.numel() // (heads * HEAD_DIM)
    assert data.ndim == scales.ndim == 3 and padded % 64 == 0
    values = data.cpu().view(torch.float8_e4m3fn).float().double()
    values = values.reshape(heads, padded, HEAD_DIM)
    scale = _decode_scale(scales).reshape(heads, 4, padded).permute(0, 2, 1)
    return (values * scale.repeat_interleave(32, dim=2)).permute(1, 0, 2)


def check_prepared_fp8_mixed(actual, expected, heads, *, all_fp8=False):
    assert len(actual) == len(expected) == 6
    for name, got, ref in zip(
        ("q", "k", "v", "q_scale", "k_scale", "v_scale"), actual, expected
    ):
        assert got.shape == ref.shape and got.ndim == 3, name
        assert got.dtype == ref.dtype == torch.uint8, name
        assert got.device == ref.device and got.is_contiguous(), name
    for operand, name in enumerate(("q", "k", "v")):
        decode = (decode_prepared_fp8_v if operand == 2 else
              decode_prepared_fp8_qk if all_fp8 else decode_prepared_mxfp4)
        check_cosine(
            f"prepared mixed {name}",
            decode(actual[operand], actual[operand + 3], heads),
            decode(expected[operand], expected[operand + 3], heads),
        )


def _unpack_v_codes(data: torch.Tensor, heads: int) -> torch.Tensor:
    """Invert BDPAS 64x128 tiles into physical [H, padded_S, D] codes."""
    data = data.cpu()
    assert heads > 0 and data.numel() % (heads * 4096) == 0
    tiles = data.reshape(heads, -1, 4096)
    chunk = torch.arange(256, dtype=torch.int64)[:, None]
    byte = torch.arange(16, dtype=torch.int64)[None, :]
    q = chunk & 7
    bb = (chunk >> 3) & 15
    nbase = (
        2 * ((q >> 2) & 1) + 16 * (q & 1) + 64 * ((q >> 1) & 1)
        + 32 * (chunk >> 7) + 4 * (bb & 3)
    )
    i = 2 * (byte & 3) + 8 * (byte >> 3)
    k = 8 * (bb >> 2) + (i & 7) + 32 * (i >> 3)
    n = nbase + ((byte >> 2) & 1)
    codes = torch.empty((*tiles.shape[:2], 64 * HEAD_DIM), dtype=torch.uint8)
    codes[..., (k * HEAD_DIM + n).flatten()] = tiles & 0x0F
    codes[..., ((k + 1) * HEAD_DIM + n).flatten()] = tiles >> 4
    return codes.reshape(heads, -1, HEAD_DIM)


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    codes = codes.cpu().to(torch.int64)
    magnitudes = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64
    )
    values = magnitudes[codes & 0x07]
    return torch.where((codes & 0x08) != 0, -values, values)


def _decode_scale(scales: torch.Tensor) -> torch.Tensor:
    scales = scales.cpu()
    values = torch.pow(2.0, scales.to(torch.float64) - 127)
    # UE8M0 reserves 255 for NaN; it must not silently decode as 2**128.
    return torch.where(scales == 255, float("nan"), values)


def _pack_mxfp4_codes(codes: torch.Tensor) -> torch.Tensor:
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def decode_prepared_mxfp4(data, scales, heads: int, is_v: bool = False):
    """Decode physical buffers into [padded_S, H, D] logical token rows."""
    # Flat buffers remain accepted by the independent encoding/layout self-test.
    assert heads > 0 and data.ndim in (1, 3) and scales.ndim in (1, 3)
    assert data.numel() % (heads * HEAD_DIM // 2) == 0
    padded = data.numel() // (heads * HEAD_DIM // 2)
    assert padded > 0 and padded % 64 == 0
    assert scales.numel() == heads * padded * (HEAD_DIM // GROUP_SIZE)
    if is_v:
        codes = _unpack_v_codes(data, heads)
        scale = _decode_scale(scales).reshape(heads, padded // GROUP_SIZE, HEAD_DIM)
        values = _decode_e2m1(codes) * scale.repeat_interleave(GROUP_SIZE, dim=1)
        values = _v_logical_rows(values)
    else:
        scale = scales.reshape(heads, HEAD_DIM // GROUP_SIZE, padded)
        scale = scale.permute(0, 2, 1).reshape(heads * padded, -1)
        values = decode_mxfp4(
            data.reshape(heads * padded, HEAD_DIM // 2), scale, HEAD_DIM
        ).reshape(heads, padded, HEAD_DIM)
    return values.permute(1, 0, 2)


def check_exact(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Check unchanged storage bits, including signed zero and NaN payloads."""
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    assert actual.device == expected.device, name
    got = actual.contiguous().reshape(-1).view(torch.uint8)
    ref = expected.contiguous().reshape(-1).view(torch.uint8)
    assert torch.equal(got, ref), f"{name}: tensor bits differ"


def check_prepared_mxfp4_exact(actual, expected) -> None:
    """Exact reference layout self-check, NOT kernel accuracy acceptance."""
    assert len(actual) == len(expected) == 6
    for name, got, ref in zip(
        ("q", "k", "v", "q_scale", "k_scale", "v_scale"), actual, expected
    ):
        assert got.dtype == ref.dtype == torch.uint8, name
        assert got.ndim == ref.ndim == 3, name
        assert got.is_contiguous() and ref.is_contiguous(), name
        check_exact(f"reference prepared {name}", got, ref)


def check_prepared_mxfp4(actual, expected, heads: int) -> None:
    """Validate physical structure, then compare decoded logical token rows."""
    assert len(actual) == len(expected) == 6
    for name, got, ref in zip(
        ("q", "k", "v", "q_scale", "k_scale", "v_scale"), actual, expected
    ):
        assert got.dtype == ref.dtype == torch.uint8, name
        assert got.shape == ref.shape, (
            f"{name}: expected prepared shape {tuple(ref.shape)}, "
            f"got {tuple(got.shape)}; token-major Wan output is not this layout"
        )
        assert got.is_contiguous() and got.device == ref.device, name
        assert got.ndim == ref.ndim == 3, name
    check_exact("prepared V payload", actual[2], expected[2])
    check_exact("prepared V scales", actual[5], expected[5])
    for operand, name in enumerate(("q", "k", "v")):
        got = decode_prepared_mxfp4(
            actual[operand], actual[operand + 3], heads, is_v=operand == 2
        )
        ref = decode_prepared_mxfp4(
            expected[operand], expected[operand + 3], heads, is_v=operand == 2
        )
        check_cosine(f"prepared {name}", got, ref)


def legacy_expected_scale_bytes(x: torch.Tensor, maximum: float) -> torch.Tensor:
    groups = x.float().reshape(x.shape[0], -1, GROUP_SIZE)
    floor = 1.0 / (maximum * 512.0) if maximum == 448.0 else 1e-12
    scale = (groups.abs().amax(-1) / maximum).clamp_min(floor)
    exponent = torch.ceil(torch.log2(scale)).to(torch.int32)
    return (exponent + 127).clamp(0, 255).to(torch.uint8)


def decode_mxfp8(data: torch.Tensor, scales: torch.Tensor, width: int) -> torch.Tensor:
    values = data.cpu().view(torch.float8_e4m3fn).to(torch.float64)
    scale = _decode_scale(scales)
    return (values.reshape(values.shape[0], -1, GROUP_SIZE) * scale[..., None]).reshape(
        values.shape[0], width
    )


def decode_mxfp4(data: torch.Tensor, scales: torch.Tensor, width: int) -> torch.Tensor:
    data = data.cpu()
    low = data & 0x0F
    high = data >> 4
    codes = torch.stack((low, high), dim=-1).flatten(-2)
    values = _decode_e2m1(codes)
    scale = _decode_scale(scales)
    return (values.reshape(values.shape[0], -1, GROUP_SIZE) * scale[..., None]).reshape(
        values.shape[0], width
    )


def check_legacy_fp8_mixed_quantized(
    name: str,
    reference: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    is_mxfp8: bool,
) -> None:
    """Measure reference-quantized agreement, not loss relative to raw BF16."""
    flat = reference.reshape(reference.shape[0], -1)
    if is_mxfp8:
        expected_scales = legacy_expected_scale_bytes(flat, 448.0)
        scale = torch.pow(2.0, expected_scales.to(torch.int32) - 127)
        groups = flat.float().reshape(flat.shape[0], -1, GROUP_SIZE)
        expected_data = (groups / scale[..., None]).clamp(-448.0, 448.0)
        expected_data = expected_data.to(torch.float8_e4m3fn).view(torch.uint8)
        expected_data = expected_data.reshape(flat.shape)
        decoded = decode_mxfp8(data, scales, flat.shape[1])
        expected = decode_mxfp8(expected_data, expected_scales, flat.shape[1])
    else:
        codes, expected_scales = reference_mxfp4_groups(
            flat.reshape(flat.shape[0], -1, GROUP_SIZE)
        )
        expected_data = _pack_mxfp4_codes(codes).reshape(flat.shape[0], -1)
        decoded = decode_mxfp4(data, scales, flat.shape[1])
        expected = decode_mxfp4(expected_data, expected_scales, flat.shape[1])
    check_cosine(f"legacy {name}", decoded, expected)


def run_case(kernel, case: Case) -> None:
    torch.manual_seed(5451 + case.tokens + case.heads)
    shape = (case.tokens, case.heads, HEAD_DIM)
    qkv = torch.randn(
        (case.tokens, 3, case.heads, HEAD_DIM),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    q, k, v = qkv.unbind(1)
    width = case.heads * HEAD_DIM
    q_weight = torch.randn(width, dtype=torch.bfloat16, device=DEVICE) * 0.1 + 1
    k_weight = torch.randn(width, dtype=torch.bfloat16, device=DEVICE) * 0.1 + 1
    rope_tokens = case.tokens * 2 if case.use_positions else case.tokens
    angles = torch.randn(rope_tokens, HEAD_DIM // 2, device=DEVICE)
    cos_sin_cache = (
        torch.cat((angles.cos(), angles.sin()), dim=-1).float().contiguous()
    )
    positions = None
    cos, sin = cos_sin_cache.chunk(2, dim=-1)
    if case.use_positions:
        positions = torch.arange(
            case.tokens - 1, -1, -1, dtype=torch.int64, device=DEVICE
        ) * 2
        selected_cos_sin = cos_sin_cache.index_select(0, positions)
        cos, sin = selected_cos_sin.chunk(2, dim=-1)

    expected_q = reference_norm_rope(q, q_weight, cos, sin)
    expected_k = reference_norm_rope(k, k_weight, cos, sin)
    expected_v = v.clone()
    qkv_input = qkv.clone()
    outputs = kernel(
        qkv,
        q_weight,
        k_weight,
        cos_sin_cache.unsqueeze(1).contiguous()
        if case.model_cache_shape else cos_sin_cache,
        EPSILON,
        positions,
        case.precision,
    )
    torch.xpu.synchronize()
    check_exact("input unchanged", qkv, qkv_input)
    assert len(outputs) == 6
    actual_q, actual_k, actual_v, q_scale, k_scale, v_scale = outputs
    assert all(tensor.device == qkv.device for tensor in outputs)
    if case.precision == "bf16":
        assert all(tensor.shape == shape and tensor.dtype == torch.bfloat16
                   for tensor in outputs[:3])
        check_cosine("q", actual_q, expected_q)
        check_cosine("k", actual_k, expected_k)
        check_cosine("v", actual_v, expected_v)
        assert all(scale.dtype == torch.uint8 and scale.numel() == 0
                   for scale in (q_scale, k_scale, v_scale))
    elif case.precision == "mxfp4":
        expected = reference_attn_mxfp4_prepare(
            expected_q.unsqueeze(0), expected_k.unsqueeze(0), expected_v.unsqueeze(0),
            tensor_layout="NHD",
        )
        check_prepared_mxfp4(outputs, expected, case.heads)
    else:
        assert case.precision in ("fp8_mixed", "mxfp8")
        prepare = (reference_attn_fp8_prepare if case.precision == "mxfp8"
                   else reference_attn_fp8_mixed_prepare)
        expected = prepare(
            expected_q.unsqueeze(0), expected_k.unsqueeze(0), expected_v.unsqueeze(0),
            tensor_layout="NHD",
        )
        check_prepared_fp8_mixed(
            outputs, expected, case.heads, all_fp8=case.precision == "mxfp8"
        )
    print(
        f"SUCCESS {case.name}: tokens={case.tokens}, heads={case.heads}, "
        f"precision={case.precision}"
    )


def check_unsupported_precision(kernel) -> None:
    case = Case("invalid", 1, 2, "unsupported")
    inputs = make_inputs(case)
    with pytest.raises(RuntimeError, match="Unsupported ring_precision 'unsupported'"):
        kernel(*inputs, EPSILON, None, case.precision)


def make_inputs(case: Case):
    qkv = torch.randn(
        (case.tokens, 3, case.heads, HEAD_DIM),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    width = case.heads * HEAD_DIM
    q_weight = torch.ones(width, dtype=torch.bfloat16, device=DEVICE)
    k_weight = torch.ones(width, dtype=torch.bfloat16, device=DEVICE)
    angles = torch.randn(case.tokens, HEAD_DIM // 2, device=DEVICE)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).float().contiguous()
    return qkv, q_weight, k_weight, cos_sin


def check_reference_self() -> None:
    """Exact scalar encoding, finite BF16 coverage, decoding and layout checks."""
    def scalar_group(words):
        floats = [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words]
        maximum = max(abs(x) for x in floats)
        if maximum == 0:
            exponent = 0
        else:
            fraction, power = math.frexp(maximum)
            exponent = max(-127, min(127, power - 3 + int(fraction > 0.75)))
        levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        codes = []
        for word, value in zip(words, floats):
            scaled = math.ldexp(abs(value), -exponent)
            code = min(range(8), key=lambda i: (abs(levels[i] - scaled), i & 1))
            codes.append(code | ((word >> 12) & 8))
        return codes, exponent + 127

    # Every finite BF16 bit pattern, both signs. Consecutive magnitudes share
    # groups; zero/subnormal/exponent transitions and max finite are included.
    words = torch.cat((torch.arange(0x7F80), torch.arange(0x8000, 0xFF80)))
    patterns = words.to(torch.int16).view(torch.bfloat16).reshape(-1, 32)
    ties = torch.tensor(
        [0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25,
         1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0] * 2,
        dtype=torch.bfloat16,
    )
    # Force scale=1 for midpoint tests, plus all-zero groups and amax=6/next BF16.
    ties[-1] = 6
    extra = torch.stack((ties, torch.zeros_like(ties), -torch.zeros_like(ties)))
    edge = torch.zeros((2, 32), dtype=torch.bfloat16)
    edge[:, -1] = torch.tensor([0x40C0, 0x40C1], dtype=torch.int16).view(torch.bfloat16)
    generator = torch.Generator().manual_seed(901)
    # Mixed exponents exercise underflow relative to a much larger group amax.
    random_words = torch.randint(0, words.numel(), (512, 32), generator=generator)
    random_groups = words[random_words].to(torch.int16).view(torch.bfloat16)
    patterns = torch.cat((patterns, extra, edge, random_groups))
    got_codes, got_scales = reference_mxfp4_groups(patterns)
    expected = [scalar_group(row) for row in (patterns.view(torch.int16).int() & 0xFFFF).tolist()]
    assert got_codes.shape == patterns.shape and got_codes.dtype == torch.uint8
    assert got_scales.shape == patterns.shape[:-1] and got_scales.dtype == torch.uint8
    expected_codes = torch.tensor([row for row, _ in expected], dtype=torch.uint8)
    expected_scales = torch.tensor(
        [scale for _, scale in expected], dtype=torch.uint8,
    )
    check_exact("reference E2M1 codes", got_codes, expected_codes)
    check_exact("reference UE8M0 scales", got_scales, expected_scales)
    packed_codes = _pack_mxfp4_codes(got_codes)
    check_exact(
        "reference nibble packing", packed_codes,
        expected_codes[:, 0::2] | (expected_codes[:, 1::2] << 4),
    )
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    expected_values = torch.tensor(
        [[math.ldexp(-levels[code & 7] if code & 8 else levels[code & 7], scale - 127)
          for code in row] for row, scale in expected],
        dtype=torch.float64,
    )
    torch.testing.assert_close(
        decode_mxfp4(packed_codes, got_scales[:, None], GROUP_SIZE),
        expected_values, rtol=0, atol=0,
    )

    # Independently enumerate the native group/dn/j writer (not the byte-index
    # expression used by _prepack_v_codes), checking all 4096 bytes in a tile.
    if os.environ.get("DEEPKLOX_SAGE_V3_BF16_SCORES") == "1":
        key_order = [
            offset + block + pair
            for offset in range(0, 16, 2)
            for block in (0, 16, 32, 48)
            for pair in (0, 1)
        ]
    else:
        key_order = [key for pair in zip(range(32), range(32, 64)) for key in pair]
    check_exact(
        "V score-mode key order",
        _v_key_slots("cpu").argsort(),
        torch.tensor(key_order, dtype=torch.int64),
    )
    codes = torch.randint(0, 16, (2, 128, 128), generator=generator, dtype=torch.uint8)
    expected_v = torch.empty((2, 2, 4096), dtype=torch.uint8)
    seen = set()
    for chunk in range(256):
        q, bb = chunk & 7, (chunk >> 3) & 15
        nbase = 2 * ((q >> 2) & 1) + 16 * (q & 1) + 64 * ((q >> 1) & 1) + 32 * (chunk >> 7) + 4 * (bb & 3)
        for group in range(2):
            for dn in range(2):
                for j in range(4):
                    k = 8 * (bb >> 2) + 2 * j + 32 * group
                    n = nbase + dn
                    seen.update(((k, n), (k + 1, n)))
                    for tile in range(2):
                        expected_v[:, tile, chunk * 16 + group * 8 + dn * 4 + j] = (
                            codes[:, tile * 64 + k, n]
                            | (codes[:, tile * 64 + k + 1, n] << 4)
                        )
    assert len(seen) == 8192, "V layout must cover each tile element exactly once"
    packed_v = _prepack_v_codes(codes)
    assert packed_v.shape == expected_v.flatten().shape
    assert packed_v.dtype == expected_v.dtype == torch.uint8
    check_exact("V layout independent writer", packed_v, expected_v.flatten())
    check_exact("V layout inverse codes", _unpack_v_codes(packed_v, 2), codes)
    unit_scales = torch.full((2 * 128 * 4,), 127, dtype=torch.uint8)
    decoded_v = decode_prepared_mxfp4(packed_v, unit_scales, 2, is_v=True)
    torch.testing.assert_close(
        decoded_v,
        decode_prepared_mxfp4(expected_v.flatten(), unit_scales, 2, is_v=True),
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        decoded_v, _v_logical_rows(_decode_e2m1(codes)).permute(1, 0, 2), rtol=0, atol=0,
    )

    for sequence in (1, 31, 32, 63, 64, 65, 129):
        q = torch.randn((1, 3, sequence, 128), generator=generator).bfloat16()
        k = torch.randn(q.shape, generator=generator).bfloat16()
        v = torch.randn(q.shape, generator=generator).bfloat16()
        for valid in sorted({0, 1, sequence - 1, sequence}):
            hnd = reference_attn_mxfp4_prepare(q, k, v, "HND", valid)
            nhd = reference_attn_mxfp4_prepare(
                *(x.permute(0, 2, 1, 3) for x in (q, k, v)), "NHD", valid
            )
            check_prepared_mxfp4_exact(hnd, nhd)
            padded = (sequence + 63) // 64 * 64
            assert [x.numel() for x in hnd] == [3 * padded * 64] * 3 + [3 * padded * 4] * 3
            for operand, (name, length) in enumerate(
                (("q", sequence), ("k", valid), ("v", valid))
            ):
                if length < padded:
                    if operand < 2:
                        tail_codes = hnd[operand].reshape(3, padded, 64)[
                            :, length:
                        ]
                        tail_scales = hnd[operand + 3].reshape(3, 4, padded)[
                            :, :, length:
                        ]
                    else:
                        tail_codes = _v_logical_rows(_unpack_v_codes(hnd[operand], 3))[
                            :, length:
                        ]
                        valid_slots = torch.zeros(padded, dtype=torch.bool)
                        keys = torch.arange(length)
                        valid_slots[
                            (keys // 64) * 64 + _v_key_slots("cpu")[keys % 64]
                        ] = True
                        empty_groups = ~valid_slots.reshape(-1, GROUP_SIZE).any(dim=1)
                        tail_scales = hnd[5].reshape(
                            3,
                            padded // GROUP_SIZE,
                            HEAD_DIM,
                        )[:, empty_groups]
                    check_exact(
                        f"{name} pad codes", tail_codes,
                        torch.zeros_like(tail_codes),
                    )
                    check_exact(
                        f"{name} pad scales", tail_scales,
                        torch.full_like(tail_scales, 127),
                    )
                    tail = decode_prepared_mxfp4(
                        hnd[operand], hnd[operand + 3], heads=3, is_v=operand == 2
                    )[length:]
                    torch.testing.assert_close(
                        tail, torch.zeros_like(tail), rtol=0, atol=0,
                    )
    print(
        "Reference self-check SUCCESS: exact codes/scales/RNE, "
        "padding, HND/NHD, V layout"
    )


@torch.inference_mode()
def test_reference_self():
    check_reference_self()


@pytest.mark.parametrize(
    "case", CASES,
    ids=lambda case: f"{case.name}-{case.precision}-{case.tokens}-{case.heads}",
)
@torch.inference_mode()
def test_fused_norm_rope_quant(kernel, case):
    run_case(kernel, case)


@pytest.mark.parametrize("heads", (6, 40))
@pytest.mark.parametrize("tokens,valid,smooth_v,qk_rotation", [
    (65, valid, smooth_v, rotation)
    for valid in (0, 31, 65)
    for smooth_v, rotation in (
        (False, None), (False, False), (False, "auto"),
        (True, None), (True, "rh128"), (True, "auto"),
    )
] + [
    (tokens, valid, True, "auto")
    for tokens in (512, 513, 14352, 14353)
    for valid in (0, 31, tokens - 17, tokens)
])
@torch.inference_mode()
def test_mxfp8_options(kernel, heads, tokens, valid, smooth_v, qk_rotation):
    torch.manual_seed(5451 + heads)
    qkv = torch.ones((tokens, 3, heads, HEAD_DIM), device=DEVICE, dtype=torch.bfloat16)
    qkv[:, 2] = torch.randn_like(qkv[:, 2]) + 4
    original = qkv.clone()
    weights = torch.randn(heads * HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    weights[:32] = 2.0**-120
    weights[32:64] = 0
    cache = torch.cat((torch.ones(tokens, 64, device=DEVICE),
                       torch.zeros(tokens, 64, device=DEVICE)), -1)
    options = dict(smooth_v=smooth_v, qk_rotation=qk_rotation, rotation_seed=7,
                   valid_kv_len=valid)
    actual = kernel(qkv, weights, weights, cache, EPSILON, None, "mxfp8", **options)
    query = weights.view(1, 1, heads, HEAD_DIM).expand(1, tokens, -1, -1)
    expected = reference_attn_fp8_prepare(query, query, qkv[:, 2].unsqueeze(0),
                                          "NHD", **options)
    assert len(actual) == len(expected)
    for got, ref in zip(actual, expected):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        check_exact("MXFP8 options", got, ref)
    check_exact("input unchanged", qkv, original)


@pytest.mark.parametrize("tokens", (1, 31, 32, 63, 64, 65, 129))
@pytest.mark.parametrize("heads", (3, 6, 16, 24, 32, 40, 64))
@torch.inference_mode()
def test_mxfp4_partial_tiles(kernel, tokens, heads):
    run_case(kernel, Case("mxfp4_partial_tiles", tokens, heads, "mxfp4", True))


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"),
    reason="torch.xpu graph capture unavailable",
)
@pytest.mark.parametrize("heads", (40, 6))
@pytest.mark.parametrize("tokens,precision,options", (
    (65, "mxfp4", {}), (65, "mxfp8", {}),
    (65, "mxfp8", dict(smooth_v=True, qk_rotation="auto", valid_kv_len=31)),
    (513, "mxfp8", dict(smooth_v=True, qk_rotation="auto", valid_kv_len=193)),
    (14353, "mxfp8", dict(smooth_v=True, qk_rotation="auto", valid_kv_len=14336)),
))
@torch.inference_mode()
def test_fused_norm_rope_quant_graph(kernel, heads, tokens, precision, options):
    torch.manual_seed(5451 + heads)
    case = Case("quant_graph", tokens, heads, precision)
    inputs = make_inputs(case)
    for _ in range(3):
        kernel(*inputs, EPSILON, None, case.precision, **options)
    torch.xpu.synchronize()

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        outputs = kernel(*inputs, EPSILON, None, case.precision, **options)

    for _ in range(2):
        fresh = make_inputs(case)
        fresh[1].normal_(mean=1.0, std=0.1)
        fresh[2].normal_(mean=1.0, std=0.1)
        for destination, source in zip(inputs, fresh):
            destination.copy_(source)
        torch.xpu.synchronize()
        graph.replay()
        torch.xpu.synchronize()

        q, k, v = inputs[0].unbind(1)
        cos, sin = inputs[3].chunk(2, dim=-1)
        prepare = (reference_attn_fp8_prepare if precision == "mxfp8"
                   else reference_attn_mxfp4_prepare)
        expected = prepare(
            reference_norm_rope(q, inputs[1], cos, sin).unsqueeze(0),
            reference_norm_rope(k, inputs[2], cos, sin).unsqueeze(0),
            v.unsqueeze(0),
            tensor_layout="NHD",
            **options,
        )
        if precision == "mxfp8":
            check_prepared_fp8_mixed(outputs[:6], expected[:6], heads, all_fp8=True)
            if len(expected) == 7:
                check_exact("graph V mean", outputs[6], expected[6])
        else:
            check_prepared_mxfp4(outputs, expected, heads)


@pytest.mark.skipif(get_test_scope() == "ci", reason="Skipped in CI to save time")
@pytest.mark.parametrize(
    "case", FULL_CASES,
    ids=lambda case: f"{case.name}-{case.precision}-{case.tokens}-{case.heads}",
)
@torch.inference_mode()
def test_fused_norm_rope_quant_full(kernel, case):
    run_case(kernel, case)


@torch.inference_mode()
def test_unsupported_precision(kernel):
    check_unsupported_precision(kernel)


@pytest.mark.parametrize("precision,weight_index", [
    (precision, index)
    for precision in ("bf16", "mxfp4", "fp8_mixed", "mxfp8")
    for index in (1, 2)
] + [("mxfp8", 0)])
@torch.inference_mode()
def test_tensor_alignment(kernel, precision, weight_index):
    inputs = list(make_inputs(Case("weight_alignment", 5, 6, precision)))
    weight = torch.ones(inputs[weight_index].numel() + 1,
                        dtype=torch.bfloat16, device=DEVICE)[1:].view_as(
                            inputs[weight_index])
    assert weight.is_contiguous() and weight.data_ptr() % 32 != 0
    if precision != "mxfp8":
        expected = kernel(*inputs, EPSILON, None, precision)
    inputs[weight_index] = weight
    if precision == "mxfp8":
        with pytest.raises(RuntimeError, match="must be 32-byte aligned"):
            kernel(*inputs, EPSILON, None, precision)
    else:
        actual = kernel(*inputs, EPSILON, None, precision)
        for got, ref in zip(actual, expected):
            check_exact("offset weight", got, ref)


@pytest.mark.parametrize("precision", ("bf16", "mxfp4", "fp8_mixed", "mxfp8"))
@pytest.mark.parametrize("tokens", (0, 1, 63, 64, 65))
@torch.inference_mode()
def test_output_shapes(kernel, precision, tokens):
    heads = 6
    inputs = make_inputs(Case("shapes", tokens, heads, precision))
    output = kernel(*inputs, EPSILON, None, precision)
    padded = (tokens + 63) // 64 * 64
    if precision == "bf16":
        shapes = [(tokens, heads, HEAD_DIM)] * 3 + [(0,)] * 3
    else:
        v_shape = ((heads, padded, HEAD_DIM) if precision in ("fp8_mixed", "mxfp8") else
                   (heads, padded // 64, 4096))
        shapes = [(heads, padded, HEAD_DIM if precision == "mxfp8" else 64)] * 2 + [v_shape] + [
            (heads, 4, padded), (heads, 4, padded),
            (heads, padded // 32, HEAD_DIM),
        ]
    assert len(output) == len(shapes)
    for tensor, shape in zip(output, shapes):
        assert tuple(tensor.shape) == shape
        assert tensor.is_contiguous() and tensor.device == inputs[0].device


@pytest.mark.parametrize("precision", ("bf16", "mxfp4", "fp8_mixed", "mxfp8"))
@pytest.mark.parametrize("model_cache_shape", (False, True))
@pytest.mark.parametrize("heads", (6, 40, 64))
@torch.inference_mode()
def test_position_boundaries(kernel, precision, model_cache_shape, heads):
    # Includes the last legal row, zero, duplicates and an odd final token.
    qkv, qw, kw, _ = make_inputs(Case("positions", 5, heads, precision))
    cache = torch.randn((7, HEAD_DIM), device=DEVICE)
    positions = torch.tensor([6, 0, 3, 6, 0], device=DEVICE, dtype=torch.int64)
    selected = cache.index_select(0, positions)
    expected = kernel(qkv, qw, kw, selected, EPSILON, None, precision)
    if model_cache_shape:
        cache = cache.unsqueeze(1)
    actual = kernel(qkv, qw, kw, cache, EPSILON, positions, precision)
    for got, ref in zip(actual, expected):
        check_exact("position lookup", got, ref)


@pytest.mark.parametrize("precision", ("bf16", "mxfp4", "fp8_mixed", "mxfp8"))
@torch.inference_mode()
def test_empty_positions(kernel, precision):
    inputs = make_inputs(Case("empty_positions", 0, 6, precision))
    positions = torch.empty(0, device=DEVICE, dtype=torch.int64)
    output = kernel(*inputs, EPSILON, positions, precision)
    assert len(output) == 6
    assert all(t.numel() == 0 for t in output)


@pytest.mark.parametrize("precision", ("bf16", "mxfp4", "fp8_mixed"))
@torch.inference_mode()
def test_short_position_cache_without_positions(kernel, precision):
    qkv, qw, kw, cache = make_inputs(Case("short_cache", 5, 6, precision))
    with pytest.raises(RuntimeError):
        kernel(qkv, qw, kw, cache[:4].contiguous(), EPSILON, None, precision)


@pytest.mark.skipif(
    os.getenv("DEEPKLOX_TEST_DEBUG_POSITION_CHECKS") != "1",
    reason="requires a build without NDEBUG; set DEEPKLOX_TEST_DEBUG_POSITION_CHECKS=1",
)
@pytest.mark.parametrize("precision", ("bf16", "mxfp4", "fp8_mixed"))
@pytest.mark.parametrize("model_cache_shape", (False, True))
@pytest.mark.parametrize("bad_position", (-1, 7, 2**63 - 1))
@pytest.mark.parametrize("heads", (6, 40, 64))
@torch.inference_mode()
def test_debug_position_range(kernel, precision, model_cache_shape, bad_position, heads):
    qkv, qw, kw, _ = make_inputs(Case("bad_positions", 5, heads, precision))
    cache = torch.randn((7, HEAD_DIM), device=DEVICE)
    if model_cache_shape:
        cache = cache.unsqueeze(1)
    positions = torch.tensor([0, 6, 3, 0, bad_position], device=DEVICE,
                             dtype=torch.int64)
    with pytest.raises(RuntimeError, match="positions must be in"):
        kernel(qkv, qw, kw, cache, EPSILON, positions, precision)


@pytest.mark.skipif(
    os.getenv("DEEPKLOX_TEST_DEBUG_POSITION_CHECKS") != "1",
    reason="requires a build without NDEBUG; set DEEPKLOX_TEST_DEBUG_POSITION_CHECKS=1",
)
@pytest.mark.parametrize("precision", ("bf16", "mxfp4", "fp8_mixed"))
@torch.inference_mode()
def test_debug_empty_position_cache(kernel, precision):
    qkv, qw, kw, _ = make_inputs(Case("empty_cache", 1, 6, precision))
    cache = torch.empty((0, HEAD_DIM), device=DEVICE)
    positions = torch.zeros(1, device=DEVICE, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="positions must be in"):
        kernel(qkv, qw, kw, cache, EPSILON, positions, precision)


@pytest.mark.parametrize("start,count", [(-1, 1), (0, -1), (5, 1)])
def test_head_rms_norm_rejects_invalid_head_selection(start, count):
    inputs = torch.ones(1, 4, 128, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.ones(128, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError, match="norm_head_start|norm_head_num"):
        deepklox.head_rms_norm_forward(inputs, weight, start, count, 1e-6)


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="requires two XPU devices")
def test_head_rms_norm_rejects_mixed_devices():
    inputs = torch.ones(1, 4, 128, dtype=torch.bfloat16, device="xpu:0")
    weight = torch.ones(128, dtype=torch.bfloat16, device="xpu:1")
    with pytest.raises(RuntimeError, match="gamma must be on the same XPU device as X"):
        deepklox.head_rms_norm_forward(inputs, weight, 0, 4, 1e-6)


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="requires two XPU devices")
def test_head_rms_norm_dynamic_quant_rejects_mixed_devices():
    inputs = torch.ones(1, 32, 128, dtype=torch.bfloat16, device="xpu:0")
    weight = torch.ones(128, dtype=torch.float32, device="xpu:1")
    scale = torch.ones(32 * 128, dtype=torch.float32, device="xpu:0")
    with pytest.raises(RuntimeError, match="all tensors must be on the same XPU device"):
        deepklox.head_rms_norm_dynamic_quant_forward(inputs, weight, scale, 1e-6, torch.int8)


@pytest.mark.parametrize("apply_norm", [False, True])
@pytest.mark.parametrize("invalid,message", [
    ("device", "all tensors must be on the same XPU device"),
    ("slot_dtype", "slot_mapping must be contiguous int64"),
    ("position_length", "position_ids must be contiguous int64"),
    ("kv_length", "kv must contain every inserted token"),
    ("block", "k_cache must hold contiguous 528-byte"),
    ("cache_stride", "k_cache must hold contiguous 528-byte"),
    ("page_offset", "packed page byte offsets must fit uint32"),
    ("cache", "k_cache must hold contiguous 528-byte"),
    ("cache_storage", "k_cache must hold contiguous 528-byte"),
    ("cache_storage_offset", "k_cache must hold contiguous 528-byte"),
    ("page_overlap", "k_cache page is too small"),
    ("alignment", "Q/KV must be 4-byte aligned"),
    ("rope_stride", "cos_sin_cache must be contiguous"),
    ("launch", "padded query launch must fit uint32"),
])
def test_v41_insert_rejects_invalid_metadata(monkeypatch, apply_norm, invalid, message):
    monkeypatch.setenv("DEEPKLOX_VALIDATE_METADATA", "1")
    query = torch.ones(1, 1, 512, dtype=torch.bfloat16, device=DEVICE)
    kv = torch.ones(1, 512, dtype=torch.bfloat16, device=DEVICE)
    cache = torch.zeros(1, 64 * 528, dtype=torch.uint8, device=DEVICE)
    slots = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    positions = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    rope = torch.ones(2, 64, dtype=torch.float32, device=DEVICE)
    block_size = 64
    q_head_padded = 1
    if invalid == "device":
        positions = positions.cpu()
    elif invalid == "slot_dtype":
        slots = slots.int()
    elif invalid == "page_offset":
        block_size = 2**23
        cache = torch.empty(0, block_size * 528, dtype=torch.uint8, device=DEVICE)
    elif invalid == "page_overlap":
        cache = torch.empty(64 + 64 * 528, dtype=torch.uint8, device=DEVICE).as_strided(
            (2, 64 * 528), (64, 1)
        )
    elif invalid == "alignment":
        query = torch.ones(513, dtype=torch.bfloat16, device=DEVICE)[1:].view(1, 1, 512)
    elif invalid == "rope_stride":
        rope = torch.ones(2, 128, dtype=torch.float32, device=DEVICE)[:, ::2]
    elif invalid == "launch":
        q_head_padded = 2**32
    elif invalid == "block":
        block_size = 0
    elif invalid == "cache":
        cache = torch.empty(1, 64, dtype=torch.uint8, device=DEVICE)
    elif invalid in ("cache_storage", "cache_storage_offset"):
        storage_bytes = 64 if invalid == "cache_storage" else 64 * 528 + 64
        cache = torch.empty(storage_bytes, dtype=torch.uint8, device=DEVICE)[-64:]
        cache = cache.as_strided((1, 64), (64 * 528, 1))
        slots.fill_(-1)
    elif invalid == "cache_stride":
        cache = torch.empty(1, 64 * 528 * 2, dtype=torch.uint8, device=DEVICE)[:, ::2]
    elif invalid == "position_length":
        positions = positions[:0]
    elif invalid == "kv_length":
        kv = kv[:0]
    with pytest.raises(RuntimeError, match=message):
        deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            query,
            kv,
            cache,
            slots,
            positions,
            rope,
            q_head_padded,
            1e-6,
            block_size,
            apply_norm,
            True,
            True,
            False,
        )


@pytest.mark.parametrize("apply_norm", [False, True])
@pytest.mark.parametrize("padded_pages", [False, True])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_v41_insert_accepts_valid_metadata_with_diagnostics(
    monkeypatch, apply_norm, padded_pages, diagnostics
):
    if diagnostics:
        monkeypatch.setenv("DEEPKLOX_VALIDATE_METADATA", "1")
    else:
        monkeypatch.delenv("DEEPKLOX_VALIDATE_METADATA", raising=False)
    generator = torch.Generator().manual_seed(41)
    query_cpu = (torch.randint(0, 2, (3, 2, 512), generator=generator).float() * 4 - 2).bfloat16()
    kv_cpu = (torch.randint(-8, 9, (3, 512), generator=generator).float() / 8).bfloat16()
    rope_cpu = torch.cat((torch.tensor([[1.], [0.], [-1.]]).expand(3, 32),
                          torch.tensor([[0.], [1.], [0.]]).expand(3, 32)), dim=-1)
    query = query_cpu.to(DEVICE)
    kv = kv_cpu.to(DEVICE)
    cache_storage = torch.full((2, 64 * 528 + (64 if padded_pages else 0)), 77,
                               dtype=torch.uint8, device=DEVICE)
    cache = cache_storage[:, :64 * 528]
    slots = torch.tensor([0, 65, -1], dtype=torch.int64, device=DEVICE)
    positions = torch.tensor([2, 0, 1], dtype=torch.int64, device=DEVICE)
    rope = rope_cpu.to(DEVICE)
    output = deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        query,
        kv,
        cache,
        slots,
        positions,
        rope,
        3,
        1e-6,
        64,
        apply_norm,
        True,
        True,
        False,
    )
    selected_rope = rope_cpu[[2, 0, 1]]

    def rotate(values):
        pairs = values[..., 448:].reshape(*values.shape[:-1], 32, 2)
        cosine = selected_rope[:, :32]
        sine = selected_rope[:, 32:]
        if values.ndim == 3:
            cosine, sine = cosine[:, None], sine[:, None]
        rotated = torch.stack((pairs[..., 0] * cosine - pairs[..., 1] * sine,
                               pairs[..., 0] * sine + pairs[..., 1] * cosine), dim=-1)
        return torch.cat((values[..., :448], rotated.flatten(-2)), dim=-1).bfloat16()

    normalized_query = query_cpu.float()
    if apply_norm:
        normalized_query *= torch.rsqrt(normalized_query.square().mean(-1, keepdim=True) + 1e-6)
    expected_query = torch.zeros(3, 3, 512, dtype=torch.bfloat16)
    expected_query[:, :2] = rotate(normalized_query)
    torch.testing.assert_close(output.cpu(), expected_query, rtol=0, atol=0)

    rotated_kv = rotate(kv_cpu.float()).float().reshape(3, 16, 32)
    exponents = torch.ceil(torch.log2(rotated_kv.abs().amax(-1).clamp_min(1e-4) / 448))
    payload = (rotated_kv / torch.exp2(exponents)[..., None]).half().to(torch.float8_e4m3fn)
    payload_bytes = payload.view(torch.uint8).reshape(3, 512)
    scale_bytes = (exponents + 127).to(torch.uint8)
    expected_cache = torch.full(cache_storage.shape, 77, dtype=torch.uint8)
    for token, (page, offset) in enumerate(((0, 0), (1, 1))):
        start = offset * 528
        expected_cache[page, start:start + 512] = payload_bytes[token]
        expected_cache[page, start + 512:start + 528] = scale_bytes[token]
    torch.testing.assert_close(cache_storage.cpu(), expected_cache, rtol=0, atol=0)


@pytest.mark.parametrize("apply_norm", [False, True])
@pytest.mark.parametrize("invalid", ["position", "slot"])
def test_v41_insert_diagnostics_reject_invalid_values_in_subprocess(apply_norm, invalid):
    # Invalid indices still land inside the backing allocations, since the kernel has no bounds guard.
    script = """
import sys
import torch
import deepklox
query = torch.ones(1, 1, 512, dtype=torch.bfloat16, device="xpu")
kv = torch.ones(1, 512, dtype=torch.bfloat16, device="xpu")
cache = torch.zeros(2, 64 * 528, dtype=torch.uint8, device="xpu")[:1]
slots = torch.tensor([64 if sys.argv[1] == "slot" else 0], dtype=torch.int64, device="xpu")
positions = torch.tensor([2 if sys.argv[1] == "position" else 0], dtype=torch.int64, device="xpu")
rope = torch.ones(3, 64, dtype=torch.float32, device="xpu")[:2]
deepklox.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    query, kv, cache, slots, positions, rope, 1, 1e-6, 64,
    sys.argv[2] == "True", True, True, False,
)
torch.xpu.synchronize()
"""
    env = dict(os.environ, DEEPKLOX_VALIDATE_METADATA="1")
    # Run from the loaded package's root so the child cannot import an unbuilt source tree.
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(deepklox.__file__)))
    result = subprocess.run([sys.executable, "-c", script, invalid, str(apply_norm)],
                            env=env, cwd=package_root, capture_output=True, text=True,
                            timeout=120)
    message = ("position_ids must be in the RoPE cache range" if invalid == "position"
               else "slot_mapping must contain -1 or a valid cache slot")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert message in output or (
        result.returncode == -signal.SIGABRT
        and "TensorCompareKernels.cpp" in output
        and "Assertion `input_[0] != 0` failed" in output
    ), output
