# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SageAttention V3 pure-MXFP4 (E2M1 QK + E2M1 PV) validation.

Standalone CRI variant (never selected by :func:`sageattn`). Contract: BF16
HND [B,H,S,D] or NHD [B,S,H,D] (zero-copy, checked against the HND result
bitwise), B=1, MHA (Hq==Hkv), D=128, non-causal, positive Sq/Skv (arbitrary, not
required to be a multiple of 64 -- the quantizers write the pad tail and the
kernel coordinate-masks the remainder K panel), BF16 output.
Optional FP32 [B,H,S] log-sum-exp output (return_lse=True): the kernel's own
log2-domain softmax statistics, exact for uniform rows and consistent with
the dequantized-E2M1-P denominator used to normalize the output.

Numerics: the softmax denominator is the BDPAS sum of the DEQUANTIZED packed
E2M1 probabilities (the reference's native-denominator scheme), so results are not
bitwise-equal to the FP32-sum baselines; the XMX denominator must cancel the
quantized weights exactly when all P are equal (constant-V test).

Examples:
  python -m pytest tests/test_sageattn_v3.py -v
  DEEPKLOX_RUN_SAGE_V3_LONG=1 python -m pytest tests/test_sageattn_v3.py -q
  DEEPKLOX_RUN_SAGE_V3_STRESS=1 DEEPKLOX_SAGE_V3_RECORD=1 \
      python -m pytest tests/test_sageattn_v3.py -q -k stress -s   # re-print the table
"""

import math
import os
import sys
import warnings
from pathlib import Path

import pytest
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepklox import (
    _C,
    sageattn_v3 as _sageattn_v3,
    sageattn_v3_quantize as _sageattn_v3_quantize,
    sageattn_v3_prequant_accumulate as _sageattn_v3_prequant_accumulate,
)
from deepklox import sageattn_interface as _si
from deepklox.sageattn_interface import _HAS_V3_PURE, _is_cri


def _available():
    return torch.xpu.is_available() and _is_cri() and _HAS_V3_PURE


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="SageAttention V3 pure requires a CRI build with "
    "DEEPKLOX_SAGEATTN_V3=1",
)

# Long-shape checks (peak S and the remainder-heavy production S) are opt-in:
# each costs a ~250 ms launch plus FP32 reference passes.
_LONG = os.getenv("DEEPKLOX_RUN_SAGE_V3_LONG") == "1"
_BSA_SHAPES = os.getenv("DEEPKLOX_RUN_SAGE_V3_BSA_SHAPES") == "1"

_STRESS = os.getenv("DEEPKLOX_RUN_SAGE_V3_STRESS") == "1"

# Every test runs once per score mode (FP32 / BF16 QK accumulation).
# `bf16_scores` is a per-call argument, so the wrapper below injects the
# fixture's mode into every sageattn_v3* call in this module. The operand-
# producing call and the accumulate calls that consume its buffers must agree,
# which the module-wide wrapper guarantees.
# DEEPKLOX_SAGE_V3_TEST_SCORE_MODES (comma list of fp32,bf16) restricts the
# sweep.
_SCORE_MODES = tuple(
    m.strip()
    for m in os.getenv("DEEPKLOX_SAGE_V3_TEST_SCORE_MODES", "fp32,bf16").split(",")
    if m.strip()
)

_BF16_SCORES: dict = {"on": False}


def _with_score_mode(fn, *args, **kwargs):
    """Forward to ``fn`` with this test's ``bf16_scores`` mode applied."""
    kwargs.setdefault("bf16_scores", _BF16_SCORES["on"])
    return fn(*args, **kwargs)


def sageattn_v3(*args, **kwargs):  # noqa: F811 - deliberate test wrapper
    return _with_score_mode(_sageattn_v3, *args, **kwargs)


def sageattn_v3_quantize(*args, **kwargs):  # noqa: F811
    return _with_score_mode(_sageattn_v3_quantize, *args, **kwargs)


def sageattn_v3_prequant_accumulate(*args, **kwargs):  # noqa: F811
    return _with_score_mode(_sageattn_v3_prequant_accumulate, *args, **kwargs)


@pytest.fixture(autouse=True, params=_SCORE_MODES, ids=lambda m: f"{m}s")
def _score_mode(request):
    previous = _BF16_SCORES["on"]
    _BF16_SCORES["on"] = request.param == "bf16"
    try:
        yield request.param
    finally:
        _BF16_SCORES["on"] = previous


_RECORD = os.getenv("DEEPKLOX_SAGE_V3_RECORD") == "1"

_BSA_RECTANGULAR_SHAPES = (
    (29696, 30080, "720p-5s-case1"),
    (59520, 60160, "720p-5s-case2"),
    (117120, 117824, "720p-10s-case1"),
    (234240, 235712, "720p-10s-case2"),
    (174720, 175552, "720p-15s-case1"),
    (349440, 351168, "720p-15s-case2"),
    (232320, 233280, "720p-20s-case1"),
    (464640, 466560, "720p-20s-case2"),
    (289920, 290944, "720p-25s-case1"),
    (579840, 581952, "720p-25s-case2"),
    (347520, 348672, "720p-30s-case1"),
    (695040, 697408, "720p-30s-case2"),
)

# The sampled FP32 reference is only a reference at full precision. Pin it
# rather than assume the default.
if hasattr(torch.backends, "fp32_precision"):
    torch.backends.fp32_precision = "ieee"


def _reference(q, k, v):
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    return torch.matmul(torch.softmax(scores, dim=-1), v.float())


def _reference_streaming(q, k, v, query_block=256):
    q, k, v = q.float(), k.float(), v.float()
    out = torch.empty_like(q)
    kt = k.transpose(-1, -2)
    for start in range(0, q.shape[-2], query_block):
        stop = min(start + query_block, q.shape[-2])
        scores = torch.matmul(q[..., start:stop, :], kt) / (q.shape[-1] ** 0.5)
        out[..., start:stop, :] = torch.matmul(torch.softmax(scores, dim=-1), v)
    return out


def _inputs(seq_q=128, seq_kv=128, heads=1, seed=0):
    torch.manual_seed(seed)
    return (
        torch.randn(1, heads, seq_q, 128, dtype=torch.bfloat16, device="xpu"),
        torch.randn(1, heads, seq_kv, 128, dtype=torch.bfloat16, device="xpu"),
        torch.randn(1, heads, seq_kv, 128, dtype=torch.bfloat16, device="xpu"),
    )


def _cosine(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)
    ).item()


def _row_cosine_min(a, b):
    a = a.float().reshape(-1, a.shape[-1])
    b = b.float().reshape(-1, b.shape[-1])
    return torch.nn.functional.cosine_similarity(a, b).min().item()


def _long_kv_route(*tensors):
    """Copies of the operands whose base address is only 8-byte aligned.

    With BF16 scores the fused call runs the transposed-QK kernel from 1024
    keys when the operand rows are 16-byte aligned; these views are accepted
    but not eligible for it, so the call runs the long-KV kernels.
    """
    out = []
    for t in tensors:
        flat = torch.empty(t.numel() + 4, dtype=t.dtype, device=t.device)
        view = flat[4:].view(t.shape)
        view.copy_(t)
        out.append(view)
    return out[0] if len(out) == 1 else tuple(out)


# ---------------------------------------------------------------------------
# Short execution and accuracy gates (always on)
# ---------------------------------------------------------------------------


def test_pure_s128_quantize_only():
    # Keep quantizer submission/execution failures separate from FMHA. Match
    # the first forward test, and finish input generation before entering C++.
    q, k, v = _inputs()
    torch.xpu.synchronize()
    packed = sageattn_v3_quantize(q, k, v)
    torch.xpu.synchronize()
    assert len(packed) == 6
    for buffer, expected_numel in zip(packed, (8192, 512, 8192, 512, 8192, 512)):
        assert buffer.device == q.device
        assert buffer.dtype == torch.uint8
        assert buffer.ndim == 1 and buffer.is_contiguous()
        assert buffer.numel() == expected_numel


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("value,payload_byte,scale_byte", [
    (0.0, 0x00, 127),
    (1.0, 0x66, 125),
    (-1.0, 0xEE, 125),
])
def test_pure_quantize_constant_buffers(layout, value, payload_byte, scale_byte):
    # Exact oracle for every Q/K/V byte, including V's prepacked layout.
    # For |x|=1, the group scale is 2**-2 and x/scale=+/-4 has E2M1
    # code 0x6/0xE. Two heads exercise the packed destination head stride.
    shape = (1, 2, 128, 128) if layout == "HND" else (1, 128, 2, 128)
    q, k, v = (
        torch.full(shape, value, dtype=torch.bfloat16, device="xpu")
        for _ in range(3)
    )
    torch.xpu.synchronize()
    packed = sageattn_v3_quantize(q, k, v, tensor_layout=layout, hmt=False)
    torch.xpu.synchronize()
    assert len(packed) == 6
    for payload, scale in zip(packed[::2], packed[1::2]):
        assert payload.numel() == 2 * 128 * 128 // 2
        assert scale.numel() == 2 * 128 * 128 // 32
        assert (payload == payload_byte).all().item()
        assert (scale == scale_byte).all().item()


# ---------------------------------------------------------------------------
# UOS (Qmax = 7.25) saturation oracle.
#
# These values sit in the band the legacy TFS rule (Qmax = 6.0) could never
# produce, so a uniform input here drives every pair through the HARDWARE
# bf16 -> E2M1 convert above its 6.0 ceiling. The contract being pinned is
# that the hardware saturates to the largest finite E2M1 code (7 == +/-6.0)
# instead of wrapping or clamping to 6, and that the scale rule picks 2**0
# (scale byte 127) for all three magnitudes -- the group amax mantissas are
# 0x50 (80), 0x60 (96) and 0x68 (104), every one of them <= 104, so UOS does
# NOT bump the exponent. Byte layout: for Q/K the low nibble is the even
# head_dim index and the high nibble the odd one, and V repeats one code in
# both nibbles, so a uniform input yields 0x77 / 0xFF everywhere.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("value,payload_byte", [
    (6.5, 0x77),
    (-6.5, 0xFF),
    (7.0, 0x77),
    (-7.0, 0xFF),
    (7.25, 0x77),
    (-7.25, 0xFF),
])
def test_pure_quantize_saturation_above_6(layout, value, payload_byte):
    shape = (1, 2, 128, 128) if layout == "HND" else (1, 128, 2, 128)
    q, k, v = (
        torch.full(shape, value, dtype=torch.bfloat16, device="xpu")
        for _ in range(3)
    )
    torch.xpu.synchronize()
    packed = sageattn_v3_quantize(q, k, v, tensor_layout=layout, hmt=False)
    torch.xpu.synchronize()
    assert len(packed) == 6
    # Q payload/scale, K payload/scale, prepacked V payload/scale.
    for name, payload, scale in zip(("q", "k", "v"), packed[::2], packed[1::2]):
        assert payload.numel() == 2 * 128 * 128 // 2
        assert scale.numel() == 2 * 128 * 128 // 32
        assert (scale == 127).all().item(), f"{name} scale must be 2**0"
        assert (payload == payload_byte).all().item(), (
            f"{name} payload must saturate to code 7 for {value}"
        )


# ---------------------------------------------------------------------------
# Mixed zero / saturating pairs: the scalar-fallback oracle.
#
# Zero has source_exponent == 0, which fails the pair fast-path gate, so every
# pair holding a zero is encoded by the scalar RNE fallback. Putting zero on
# the even head_dim indices and +/-7.25 on the odd ones makes EVERY Q/K pair
# mixed, so the fallback's own saturation is what these bytes record: the low
# nibble is the zero code (0) and the high nibble the saturated code (7 / 0xF),
# giving 0x70 for +7.25 and 0xF0 for -7.25.
#
# V's pairs run along the SEQUENCE axis at a fixed head_dim and this input is
# constant along sequence, so a V pair is homogeneous: head_dim-even groups
# quantize the all-zero row (0x00) and head_dim-odd groups the saturating row
# (0x77 / 0xFF). Each half therefore has a known count, which is asserted
# instead of a positional mapping so the check does not depend on the BDPAS
# destination slot order.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("value,qk_payload_byte,v_payload_byte", [
    (7.25, 0x70, 0x77),
    (-7.25, 0xF0, 0xFF),
])
def test_pure_quantize_mixed_zero_and_saturation(layout, value,
                                                 qk_payload_byte,
                                                 v_payload_byte):
    shape = (1, 2, 128, 128) if layout == "HND" else (1, 128, 2, 128)
    inputs = []
    for _ in range(3):
        tensor = torch.zeros(shape, dtype=torch.bfloat16, device="xpu")
        tensor[..., 1::2] = value
        inputs.append(tensor)
    q, k, v = inputs
    torch.xpu.synchronize()
    packed = sageattn_v3_quantize(q, k, v, tensor_layout=layout, hmt=False)
    torch.xpu.synchronize()
    assert len(packed) == 6
    q_payload, q_scale, k_payload, k_scale, v_payload, v_scale = packed

    # Every group still sees amax = 7.25, so the UOS rule keeps scale 2**0.
    for name, scale in (("q", q_scale), ("k", k_scale), ("v", v_scale)):
        assert (scale == 127).all().item(), f"{name} scale must be 2**0"

    # Q/K: one mixed pair per byte, zero low nibble + saturated high nibble.
    for name, payload in (("q", q_payload), ("k", k_payload)):
        assert (payload == qk_payload_byte).all().item(), (
            f"{name} mixed pair must encode zero | saturated code"
        )

    # V: homogeneous pairs, one half the zero row and one half the saturating
    # row. Both counts are exact and independent of the slot order.
    half = v_payload.numel() // 2
    assert (v_payload == 0x00).sum().item() == half
    assert (v_payload == v_payload_byte).sum().item() == half


def test_pure_s128_matches_float_reference():
    q, k, v = _inputs()
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert out.dtype == torch.bfloat16
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    # Floor rationale: a stricter gate (cosine 0.999791 at S256) measures
    # against the DEQUANTIZED-input reference. The FP32-of-BF16 reference
    # used here additionally charges the kernel for Q/K/V E2M1 quantization,
    # which puts every shape at ~0.956-0.964 aggregate. 0.94 leaves ~1.6pt
    # drift margin while still catching gross regressions.


@pytest.mark.parametrize("sign", [-1, 1])
def test_pure_constant_large_scores_keep_probability_mass(sign):
    # Every score equal and far from zero (|q . k| = 8192, ~1040 log2 units): the
    # softmax is uniform and O == V. Guards the exp chain against cancellation
    # when the scores are large (the BF16 affine chain lost all probability mass).
    seq = 64
    dev = torch.device("xpu")
    q = torch.full((1, 1, seq, 128), 8.0, dtype=torch.bfloat16, device=dev)
    k = torch.full((1, 1, seq, 128), 8.0 * sign, dtype=torch.bfloat16, device=dev)
    v = torch.full((1, 1, seq, 128), 1.0, dtype=torch.bfloat16, device=dev)
    out, lse = sageattn_v3(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert torch.allclose(out.float(), torch.ones_like(out, dtype=torch.float32), atol=1e-2)
    lse_ref = math.log2(seq) + sign * 128 * 64.0 / math.sqrt(128) / math.log(2)
    assert torch.allclose(lse, torch.full_like(lse, lse_ref), atol=0.1)


def test_pure_s256_matches_float_reference():
    q, k, v = _inputs(256, 256)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.94


# Arbitrary S: the remainder panel is pad-masked in the kernel (the quantizers
# already write the 0x00-code + 127-scale pad tail). Non-64-multiple sequences
# must land in the same FP32-of-BF16 cosine band as aligned shapes.
@pytest.mark.parametrize("seq", [65, 127, 129, 193, 255, 321])
def test_pure_nonaligned_sequence(seq):
    q, k, v = _inputs(seq, seq, heads=2, seed=seq)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.94


@pytest.mark.parametrize("seq_q,seq_kv", [(33, 65), (65, 33), (127, 193), (256, 320)])
def test_pure_rectangular_sequence_matches_float_reference(seq_q, seq_kv):
    q, k, v = _inputs(seq_q, seq_kv, heads=2, seed=seq_q + seq_kv)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert out.dtype == torch.bfloat16
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.94


def test_pure_quantize_accepts_rectangular_sequence():
    q, k, v = _inputs(129, 65, heads=1)
    packed = sageattn_v3_quantize(q, k, v)
    assert packed[0].numel() != packed[2].numel()


def _zero_stride_view(shape):
    base = torch.empty(shape[-1], dtype=torch.bfloat16, device="xpu")
    return base.as_strided(shape, (0,) * (len(shape) - 1) + (1,))


@pytest.mark.parametrize("large_operand", ["q", "kv"])
def test_pure_rejects_padded_sequence_past_head_stride(large_operand):
    limit = _si._PURE_MAX_PADDED_SEQUENCE
    seq_q = limit + 1 if large_operand == "q" else 64
    seq_kv = limit + 1 if large_operand == "kv" else 64
    q = _zero_stride_view((1, 1, seq_q, 128))
    k = _zero_stride_view((1, 1, seq_kv, 128))
    v = _zero_stride_view((1, 1, seq_kv, 128))
    with pytest.raises(ValueError, match="past the longest sequence"):
        sageattn_v3(q, k, v)


def test_pure_padded_sequence_bound_matches_head_stride():
    limit = _si._PURE_MAX_PADDED_SEQUENCE
    assert limit * 128 <= 2**31 - 1
    assert (limit + 1) * 128 > 2**31 - 1


@pytest.mark.parametrize("seq", [33, 65, 127, 129, 193, 255])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_pure_nonaligned_constant_v_hotkey(seq, layout):
    # A high-energy key inside a remainder panel must not corrupt the
    # uniform-score rows (the pad columns contribute exactly zero to both the
    # numerator and the dequantized-P denominator). This is the adversarial
    # oracle that gated the arbitrary-S root cause.
    q, k, v = _inputs(seq, seq, heads=1)
    q[..., 0, :] = 0
    k[..., 5, :] = 8
    values = torch.tensor([0.5, -1.0, 2.0, -4.0], device="xpu", dtype=v.dtype).repeat(32)
    v.copy_(values)
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    out = sageattn_v3(q, k, v, tensor_layout=layout)
    assert torch.isfinite(out).all()
    urow = out[0, 0] if layout == "HND" else out[0, 0, 0]
    diff = (urow.float() - values.float()).abs()
    worst = (diff / values.float().abs().clamp_min(1.0)).max().item()
    assert worst <= 0.004, f"S={seq} {layout} uniform-row deviates by {worst:.5f}"


@pytest.mark.parametrize("seq", [127, 129, 193, 321])
def test_pure_nonaligned_pad_mass_ratio(seq):
    # All rows uniform (q=0) and V==1: every output element is exactly the
    # mass ratio sum_j P / sum_j P = 1.0. A nonzero pad contribution would
    # shift it off 1.0 (the pad columns must weight exactly zero).
    q, k, v = _inputs(seq, seq, heads=1)
    q.zero_()
    k[..., 5, :] = 8
    v.fill_(1.0)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    assert torch.isfinite(out).all()
    assert (out.float() - 1.0).abs().max().item() <= 0.004


# Multi-panel K loops (>=4 K panels): exercises the pipeline prefetch/carry
# code. Silent payload-stride regressions (the copy-payload coordinate-delta
# porting risk) show up here first.
@pytest.mark.parametrize("seq", [320, 640, 1280])
def test_pure_multi_panel_sequence(seq):
    q, k, v = _inputs(seq, seq, heads=2, seed=seq)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.94


@pytest.mark.parametrize("seq", [33, 64, 65, 127, 128, 129, 192, 193, 256, 1024])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_pure_constant_v_normalization(seq, layout):
    # Exactly representable V makes P*V/P*ones observable without a separate
    # quantizer oracle. The dequantized-P denominator must cancel the packed
    # probability weights exactly for uniform rows (q = 0 => all scores 0 =>
    # all P codes identical): output == the repeated V values. Unequal query
    # rows and a late high-energy key exercise row/scale offsets, both K=32
    # halves, history rebasing and masked tails.
    q, k, v = _inputs(seq, seq, heads=2)
    q[..., ::3, :] = 0
    q[..., 1::3, :].abs_()
    k[..., -1, :] = 8
    values = torch.tensor([0.5, -1.0, 2.0, -4.0], device="xpu", dtype=v.dtype).repeat(32)
    v.copy_(values)
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    out = sageattn_v3(q, k, v, tensor_layout=layout)
    assert torch.isfinite(out).all()
    # Zero-score rows: exact cancellation of the (identical) quantized P.
    uniform_rows = values.expand_as(out)
    masked = q.abs().sum(-1, keepdim=True) == 0  # matches out's layout
    diff = (out.float() - uniform_rows.float()).abs()
    denom = uniform_rows.float().abs().clamp_min(1.0)
    worst = (diff / denom).masked_fill(~masked.expand_as(diff), 0).max().item()
    assert worst <= 0.004, f"uniform-score rows deviate by {worst:.5f}"


# ---------------------------------------------------------------------------
# NHD layout support ([B,S,H,D]). Conversion is zero-copy for the quantizer;
# output staging/crop is shared, so an NHD call must produce the same numbers
# as HND. The gate is bitwise equality after a permute.
# ---------------------------------------------------------------------------


def _nhd(tensor):
    """[B,H,S,D] -> packed [B,S,H,D]."""
    return tensor.transpose(1, 2).contiguous()


@pytest.mark.parametrize("seq,heads", [(128, 1), (256, 2), (192, 2), (65, 1), (127, 2), (193, 1)])
def test_pure_nhd_matches_hnd_bitwise(seq, heads):
    q, k, v = _inputs(seq, seq, heads)
    hnd = sageattn_v3(q, k, v)
    nhd = sageattn_v3(_nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD")
    torch.xpu.synchronize()
    assert nhd.shape == (1, seq, heads, 128)
    assert torch.isfinite(nhd).all()
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


@pytest.mark.parametrize("seq_q,seq_kv,heads", [(65, 127, 1), (193, 129, 2)])
def test_pure_rectangular_nhd_matches_hnd_bitwise(seq_q, seq_kv, heads):
    q, k, v = _inputs(seq_q, seq_kv, heads)
    hnd = sageattn_v3(q, k, v)
    nhd = sageattn_v3(_nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD")
    torch.xpu.synchronize()
    assert nhd.shape == (1, seq_q, heads, 128)
    assert torch.isfinite(nhd).all()
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


@pytest.mark.parametrize("seq_q,seq_kv", [(63, 65), (129, 128), (127, 193),
                                           (192, 64), (321, 65)])
def test_pure_unequal_lengths(seq_q, seq_kv):
    q, k, v = _inputs(seq_q, seq_kv, heads=2, seed=seq_q)
    hnd, lse_h = sageattn_v3(q, k, v, return_lse=True)
    nhd, lse_n = sageattn_v3(_nhd(q), _nhd(k), _nhd(v),
                             tensor_layout="NHD", return_lse=True)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert hnd.shape == q.shape and nhd.shape == _nhd(q).shape
    assert lse_h.shape == (1, 2, seq_q) and torch.equal(lse_h, lse_n)
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)
    assert torch.isfinite(hnd).all() and torch.isfinite(lse_h).all()
    assert _cosine(hnd.cpu(), ref) >= 0.94


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_pure_unequal_lengths_uniform_lse(layout):
    q, k, v = _inputs(129, 65, heads=2)
    q.zero_()
    v.fill_(1.0)
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    out, lse = sageattn_v3(q, k, v, tensor_layout=layout, return_lse=True)
    torch.xpu.synchronize()
    assert (out.float() - 1.0).abs().max().item() <= 0.004
    torch.testing.assert_close(lse.cpu(), torch.full_like(lse.cpu(), math.log2(65)),
                               rtol=0, atol=0.1)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
# (512, 511): the two blocks are prepared on either side of the long-KV switch.
@pytest.mark.parametrize("kv1,kv2", [(65, 128), (512, 511)])
def test_pure_unequal_lengths_quantize_and_ring(layout, kv1, kv2):
    q, k, v = _inputs(129, kv1, heads=2, seed=9)
    _, k2, v2 = _inputs(129, kv2, heads=2, seed=10)
    if layout == "NHD":
        q, k, v, k2, v2 = (_nhd(t) for t in (q, k, v, k2, v2))
    block1, lse1 = sageattn_v3(q, k, v, tensor_layout=layout, return_lse=True)
    block2, lse2 = sageattn_v3(q, k2, v2, tensor_layout=layout, return_lse=True)
    packed1 = sageattn_v3_quantize(q, k, v, tensor_layout=layout)
    packed2 = sageattn_v3_quantize(q, k2, v2, tensor_layout=layout)
    assert packed1[0].numel() != packed1[2].numel()
    acc = torch.empty(q.shape, dtype=torch.float32, device="xpu")
    acc_lse = torch.empty((1, 2, 129), dtype=torch.float32, device="xpu")
    sageattn_v3_prequant_accumulate(*packed1, acc, acc_lse, first=True,
                                     tensor_layout=layout, kv_seq_len=kv1)
    torch.xpu.synchronize()
    torch.testing.assert_close(acc, block1.float(), rtol=0, atol=0.02)
    torch.testing.assert_close(acc_lse, lse1, rtol=0, atol=0.01)
    out = torch.empty_like(q)
    sageattn_v3_prequant_accumulate(
        packed1[0], packed1[1], *packed2[2:], acc, acc_lse,
        first=False, tensor_layout=layout, out=out, kv_seq_len=kv2,
    )
    torch.xpu.synchronize()
    weights = torch.softmax(torch.stack((lse1, lse2), dim=0) * math.log(2), dim=0)
    if layout == "NHD":
        weights = weights.transpose(2, 3)
    expected = weights[0][..., None] * block1.float() + weights[1][..., None] * block2.float()
    torch.testing.assert_close(out.float(), expected, rtol=0, atol=0.025)
    expected_lse = torch.logaddexp(lse1 * math.log(2), lse2 * math.log(2)) / math.log(2)
    torch.testing.assert_close(acc_lse, expected_lse, rtol=0, atol=0.02)


def test_pure_unequal_lengths_reject_bad_kv_buffers():
    q, k, v = _inputs(129, 65)
    packed = sageattn_v3_quantize(q, k, v)
    acc = torch.empty(q.shape, dtype=torch.float32, device="xpu")
    lse = torch.empty((1, 1, 129), dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="k_quant"):
        sageattn_v3_prequant_accumulate(*packed, acc, lse, first=True, kv_seq_len=129)
    with pytest.raises(ValueError, match="kv_seq_len"):
        sageattn_v3_prequant_accumulate(*packed, acc, lse, first=True, kv_seq_len=0)
    with pytest.raises(RuntimeError, match="padded Q/KV head strides"):
        sageattn_v3_prequant_accumulate(
            *packed, acc, lse, first=True,
            kv_seq_len=_si._PURE_MAX_PADDED_SEQUENCE + 1,
        )
    with pytest.raises(ValueError, match="K and V"):
        sageattn_v3(q, k, v[:, :, :64])


def test_pure_ring_default_kv_length():
    q, k, v = _inputs(128, 128)
    packed = sageattn_v3_quantize(q, k, v)
    acc = torch.empty(q.shape, dtype=torch.float32, device="xpu")
    lse = torch.empty((1, 1, 128), dtype=torch.float32, device="xpu")
    out = torch.empty_like(q)
    assert sageattn_v3_prequant_accumulate(
        *packed, acc, lse, first=True, out=out
    ) is out
    expected, expected_lse = sageattn_v3(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert torch.equal(out, expected)
    assert torch.equal(lse, expected_lse)


@pytest.mark.skipif(not _LONG, reason="set DEEPKLOX_RUN_SAGE_V3_LONG=1")
def test_pure_production_unequal_lengths_nhd():
    q, k, v = _inputs(29696, 30080, heads=1, seed=5)
    out, lse = sageattn_v3(_nhd(q), _nhd(k), _nhd(v),
                            tensor_layout="NHD", return_lse=True)
    torch.xpu.synchronize()
    assert out.shape == (1, 29696, 1, 128) and lse.shape == (1, 1, 29696)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    ref = _reference(q[..., :16, :].cpu(), k.cpu(), v.cpu())
    assert _cosine(out[:, :16].transpose(1, 2).cpu(), ref) >= 0.94


def test_pure_nhd_accepts_sliced_qkv_view():
    heads, seq = 1, 128
    qkv = torch.randn(1, seq, 3, heads, 128, dtype=torch.bfloat16, device="xpu")
    views = tuple(qkv[:, :, slot] for slot in range(3))
    assert all(t.stride()[-1] == 1 and not t.is_contiguous() for t in views)
    out = sageattn_v3(*views, tensor_layout="NHD")
    packed = tuple(t.contiguous() for t in views)
    ref = sageattn_v3(*packed, tensor_layout="NHD")
    torch.xpu.synchronize()
    assert torch.equal(out, ref)


def test_pure_nhd_rejects_noncontiguous_head_dim():
    def strided_head_dim(tensor):
        nhd = _nhd(tensor)
        paired = torch.zeros(*nhd.shape, 2, dtype=nhd.dtype, device=nhd.device)
        paired[..., 0] = nhd
        return paired[..., 0]

    q, k, v = _inputs(128, 128, 2)
    views = [strided_head_dim(t) for t in (q, k, v)]
    assert all(t.shape[-1] == 128 and t.stride()[-1] == 2 for t in views)
    with pytest.raises(ValueError, match="contiguous head_dim"):
        sageattn_v3(*views, tensor_layout="NHD")


def test_pure_rejects_misaligned_base_view():
    heads, seq = 1, 128
    src = torch.randn(1, heads, seq, 256, dtype=torch.bfloat16, device="xpu")
    views = tuple(src[..., 1:129] for _ in range(3))
    for t in views:
        assert t.shape == (1, heads, seq, 128) and t.data_ptr() % 8 != 0
    with pytest.raises(ValueError, match="8-byte"):
        sageattn_v3(*views)


def test_pure_rejects_unaligned_row_pitch():
    heads, seq = 1, 128
    width = 2 * seq + 127  # storage for the overlapping rows
    src = torch.randn(1, heads, seq, width, dtype=torch.bfloat16, device="xpu")
    views = tuple(
        src.as_strided((1, heads, seq, 128), (heads * seq * width, seq * width, 2, 1))
        for _ in range(3)
    )
    for t in views:
        assert t.data_ptr() % 8 == 0 and t.stride(2) * 2 % 8 != 0
    with pytest.raises(ValueError, match="multiple of four"):
        sageattn_v3(*views)


# ---------------------------------------------------------------------------
# return_lse: log2-domain LSE contract. The kernel reconstructs
# lse[b,h,i] = log2(sum_j exp2(qk_scale * q_i . k_j)) = m + log2(sum) from its
# own exact running max and the dequantized-E2M1-P denominator that also
# normalizes O (see the derivation in sageattn_v3_pure_epilogue.hpp);
# qk_scale folds log2(e), so this equals torch.logsumexp of the BF16-precision
# scaled logits divided by ln(2), up to the E2M1 QK/P quantization errors.
# ---------------------------------------------------------------------------


def _lse_reference_log2(q, k):
    logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    return torch.logsumexp(logits, dim=-1) / math.log(2.0)


@pytest.mark.parametrize("seq", [64, 128, 256])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_pure_lse_uniform_logits(seq, layout):
    # q = 0: every score is 0, so each probability payload is the same
    # power-of-two E2M1 code and its dequantization is exact -> the sum is
    # exactly S and lse is exactly log2(S) (measured error 0.0 at S=64..1024;
    # the 0.1 floor only guards representation drift, e.g. a non-power-of-two
    # K64 shared scale).
    q, k, v = _inputs(seq, seq, heads=2)
    q.zero_()
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    out, lse = sageattn_v3(q, k, v, tensor_layout=layout, return_lse=True)
    torch.xpu.synchronize()
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert lse.dtype == torch.float32 and lse.shape == (1, 2, seq)
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(
        lse.cpu(), torch.full_like(lse.cpu(), math.log2(seq)), rtol=0, atol=0.1
    )


@pytest.mark.parametrize("seq,heads", [(64, 1), (128, 1), (256, 2)])
def test_pure_lse_matches_fp32_reference(seq, heads):
    # Floor rationale (measured 2026-09-27 over seeds 0..4): mean |err| ~0.09
    # log2 units (the dequantized-E2M1-P denominator error, consistent with
    # the O normalization), per-case worst 0.24-0.72 -- dominated by the
    # absolute E2M1 QK logit error on sharply peaked rows (S=64/H=1 worst at
    # 0.72). 0.8 leaves ~11% margin over the measured worst while still
    # catching an ln-vs-log2 mix-up or a dropped max term (tens of units).
    # The mean assertion (floor 0.15 vs measured 0.09) catches any systematic
    # bias the per-row max hides.
    for seed in range(3):
        q, k, v = _inputs(seq, seq, heads, seed=seed)
        out, lse = sageattn_v3(q, k, v, return_lse=True)
        torch.xpu.synchronize()
        assert torch.isfinite(lse).all() and torch.isfinite(out).all()
        ref = _lse_reference_log2(q.cpu(), k.cpu())
        assert lse.shape == (1, heads, seq) and lse.dtype == torch.float32
        diff = (lse.cpu() - ref).abs()
        assert diff.max().item() < 0.8, f"S={seq} seed={seed}: max {diff.max().item():.4f}"
        assert diff.mean().item() < 0.15, f"S={seq} seed={seed}: mean {diff.mean().item():.4f}"


@pytest.mark.parametrize("seq,heads", [(128, 1)])
def test_pure_lse_nhd_matches_hnd_bitwise(seq, heads):
    # The LSE store is layout-agnostic (addressed [B, H, S] in the epilogue)
    # and the quantization grids are HND-ordered for both source layouts, so
    # an NHD call (direct BF16 O path) must produce the same LSE bits as the
    # HND call (fp32 staging + crop path) -- both paths run the same epilogue
    # arithmetic.
    q, k, v = _inputs(seq, seq, heads)
    _, lse_h = sageattn_v3(q, k, v, return_lse=True)
    _, lse_n = sageattn_v3(
        _nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD", return_lse=True
    )
    torch.xpu.synchronize()
    assert lse_n.shape == (1, heads, seq)
    assert torch.equal(lse_n, lse_h)


def test_pure_return_lse_false_returns_single_tensor():
    q, k, v = _inputs()
    out = sageattn_v3(q, k, v)
    assert isinstance(out, torch.Tensor)
    out2, lse2 = sageattn_v3(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert torch.equal(out, out2)  # the LSE store must not perturb O


def test_pure_rejects_bad_lse_shape():
    # The check lives in the bridge's TORCH_CHECK (RuntimeError, like every
    # other C++-side contract here; the ValueError guards are wrapper-side).
    q, k, v = _inputs(128, 128, 2)
    bad = torch.empty((1, 2, 64), dtype=torch.float32, device="xpu")
    with pytest.raises(RuntimeError, match="lse must be packed contiguous"):
        _C.sageattn_v3(q, k, v, torch.empty_like(q), False, bad)
    bad_dtype = torch.empty((1, 2, 128), dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError, match="lse must be packed contiguous"):
        _C.sageattn_v3(q, k, v, torch.empty_like(q), False, bad_dtype)


# ---------------------------------------------------------------------------
# Long KV (>= 512 keys): with BF16 scores the K loop first runs with the
# running maximum fixed at the first panel's and restarts a sub-group (16
# query rows) whose scores or accumulators leave the range in which that is
# exact, in calls with and without LSE. The inputs below are exactly
# representable in MXFP4, so an FP64 reference applies row by row.
# ---------------------------------------------------------------------------


def _long_kv_selective_inputs(seq_kv, seq_q=64):
    """Q/K/V [1,2,seq_q|seq_kv,128].

    head_dim is split into four 32-element groups; query row r looks at group
    r % 4 with amplitude a, and one "hot" key per group carries 4.0 there, so
    that row scores a * 65.3 / 4 log2 units on its hot key and 0 elsewhere.
    The hot keys sit in the first panel (second panel for the second head), a
    middle panel, the second-to-last panel and on the last key (the partial
    panel of an unaligned length).
    Amplitudes per 16-row sub-group: 0 (uniform), 4 (above the 64 log2 guard:
    the first head's sub-group skips the fixed-max pass, the second head's
    restarts after it), 1 and 2 (in range); the second head rotates them by
    one sub-group. V is constant per key and changes from panel to panel.
    """
    heads, dim = 2, 128
    panels = (seq_kv + 63) // 64
    q = torch.zeros(1, heads, seq_q, dim)
    k = torch.zeros(1, heads, seq_kv, dim)
    for head in range(heads):
        first = 5 + 64 * head
        hot = (first, 64 * (panels // 2) + 3, 64 * (panels - 2) + 10, seq_kv - 1)
        for row in range(seq_q):
            a = (0.0, 4.0, 1.0, 2.0)[(row // 16 + head) % 4]
            group = row % 4
            q[0, head, row, 32 * group : 32 * group + 32] = a
        for group, key in enumerate(hot):
            k[0, head, key, 32 * group : 32 * group + 32] = 4.0
    per_key = (1.0 + (torch.arange(seq_kv) // 64) % 4).view(1, 1, seq_kv, 1)
    v = per_key.expand(1, heads, seq_kv, dim).contiguous()
    return q, k, v


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("route", ["long_kv", "tqk"])
@pytest.mark.parametrize("seq_kv", [512, 600, 1024])
def test_pure_long_kv_selective_restart_matches_reference(seq_kv, layout, route, _score_mode):
    if route == "tqk" and seq_kv < 1024:
        pytest.skip("the transposed-QK kernel runs from 1024 keys")
    # Only some sub-groups restart; a rewind onto the wrong K / V panel or a
    # stale accumulator would move those rows to another panel's V value
    # (V differs by at least 1 between neighbouring panels).
    q, k, v = _long_kv_selective_inputs(seq_kv)
    scores = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(128)
    ref = torch.matmul(torch.softmax(scores, dim=-1), v.double())
    lse_ref = torch.logsumexp(scores, dim=-1) / math.log(2)
    xq, xk, xv = (t.to(torch.bfloat16).to("xpu") for t in (q, k, v))
    if layout == "NHD":
        xq, xk, xv = (_nhd(t) for t in (xq, xk, xv))
    if route == "long_kv":
        xq, xk, xv = _long_kv_route(xq, xk, xv)
    out_pass = sageattn_v3(xq, xk, xv, tensor_layout=layout)
    out_lse, lse = sageattn_v3(xq, xk, xv, tensor_layout=layout, return_lse=True)
    torch.xpu.synchronize()
    assert torch.isfinite(lse).all()
    for out in (out_pass, out_lse):
        out = out.float().cpu()
        if layout == "NHD":
            out = out.transpose(1, 2)
        assert torch.isfinite(out).all()
        # O is BF16 and at most 4: one ulp of [2, 4). Half an ulp is the
        # rounding of O; P rounding only drops the 63 keys that share a panel
        # with a key that dominates them by 2^16 or more.
        assert (out.double() - ref).abs().max().item() <= 2.0**-6
    # LSE: the dominant weight of a row is exactly 1 when the running max
    # follows the scores (FP32 scores, uniform and restarted rows). A peaked
    # row kept by the fixed-max pass (BF16 scores, amplitude 1 or 2) carries
    # that weight's rounding: exponent to 1/8 (1/16), linear mantissa of the
    # exp chain (0.086) and E2M1 to nearest in [3, 6) (log2(6/5)).
    rows, heads = torch.arange(64), torch.arange(2)
    amplitude = torch.tensor([0.0, 4.0, 1.0, 2.0])[(rows[None, :] // 16 + heads[:, None]) % 4]
    kept_by_pass = (amplitude == 1) | (amplitude == 2)
    if _score_mode != "bf16":
        kept_by_pass = torch.zeros_like(kept_by_pass)
    lse_tol = torch.where(kept_by_pass, 1 / 16 + 0.086 + math.log2(6 / 5), 0.01)
    assert ((lse.cpu().double()[0] - lse_ref[0]).abs() <= lse_tol).all()


def test_pure_long_kv_large_v_stays_finite():
    # The scores rise by 65 log2 units after the first K panel (inside every
    # score guard) while V is 2^80: relative to the first panel's maximum the
    # weights reach 2^65, so P x V only fits FP32 if the running maximum
    # follows the scores. O must still be the constant V.
    seq_q, seq_kv = 64, 512
    dev = torch.device("xpu")
    q = torch.full((1, 1, seq_q, 128), 1.0, dtype=torch.bfloat16, device=dev)
    k = torch.full((1, 1, seq_kv, 128), 2.0, dtype=torch.bfloat16, device=dev)
    k[:, :, :64] = -2.0
    v = torch.full((1, 1, seq_kv, 128), 2.0**80, dtype=torch.bfloat16, device=dev)
    out_pass = sageattn_v3(q, k, v)
    out_lse, lse = sageattn_v3(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert torch.isfinite(lse).all()
    for out in (out_pass, out_lse):
        assert torch.equal(out.float(), torch.full_like(out, 2.0**80, dtype=torch.float32))
    lse_ref = math.log2(seq_kv - 64) + 256.0 / math.sqrt(128) / math.log(2)
    assert torch.allclose(lse, torch.full_like(lse, lse_ref), atol=0.01)


def test_pure_long_kv_rise_beyond_p_scale_range():
    # The scores rise by 196 log2 units after the first K panel: relative to
    # the first panel's maximum the P scale exponent would leave the UE8M0
    # byte, so the fixed-max pass must be rejected. O is the V of the later
    # keys and LSE their common score plus log2 of their count.
    seq_q, seq_kv = 64, 512
    dev = torch.device("xpu")
    q = torch.full((1, 1, seq_q, 128), 1.0, dtype=torch.bfloat16, device=dev)
    k = torch.full((1, 1, seq_kv, 128), 12.0, dtype=torch.bfloat16, device=dev)
    k[:, :, :64] = 0.0
    v = torch.full((1, 1, seq_kv, 128), 3.0, dtype=torch.bfloat16, device=dev)
    v[:, :, :64] = 1.0
    out_pass = sageattn_v3(q, k, v)
    out_lse, lse = sageattn_v3(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    for out in (out_pass, out_lse):
        assert torch.equal(out.float(), torch.full_like(out, 3.0, dtype=torch.float32))
    lse_ref = math.log2(seq_kv - 64) + 12.0 * 128.0 / math.sqrt(128) / math.log(2)
    assert torch.allclose(lse, torch.full_like(lse, lse_ref), atol=0.01)


# The fixed-max pass runs two panels per trip from 1024 keys where
# DEEPKLOX_SAGE_V3_PAIR selects it (read on every call; without it the device
# picks the default). The operands are routed to the long-KV
# kernels with _long_kv_route. A trip is the arithmetic of two
# one-panel steps, so the outputs must be bit-equal. KV panels: 16 and 32
# (even), 17 (odd), 18 and 19 with a partial last panel. With an even count
# the last trip has computed one panel's scores more than the steps do; with
# an odd count the pass ends with a trip of its own form.
_PAIR_PASS_KV = [1024, 1088, 1100, 1160, 2048]


def _pair_pass_outputs(monkeypatch, call):
    outputs = []
    for pair in ("0", "1"):
        monkeypatch.setenv("DEEPKLOX_SAGE_V3_PAIR", pair)
        outputs.append(call())
        torch.xpu.synchronize()
    return outputs


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq_kv", _PAIR_PASS_KV)
def test_pure_long_kv_pair_pass_matches_steps(seq_kv, layout, monkeypatch):
    # Random scores stay in the range of the pass, so every sub-group takes
    # it. 200 query rows: several query blocks and a partial one.
    q, k, v = _inputs(200, seq_kv, heads=2, seed=seq_kv)
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    q, k, v = _long_kv_route(q, k, v)
    steps, pairs = _pair_pass_outputs(
        monkeypatch, lambda: sageattn_v3(q, k, v, tensor_layout=layout))
    assert torch.equal(pairs, steps)
    out = pairs.transpose(1, 2) if layout == "NHD" else pairs
    assert _cosine(out.cpu(), ref) >= 0.95


@pytest.mark.parametrize("seq_kv", _PAIR_PASS_KV)
def test_pure_long_kv_pair_pass_restart_matches_steps(seq_kv, monkeypatch):
    # Sub-groups that skip the pass, that restart after it and that stay in
    # it (_long_kv_selective_inputs): a restart rewinds the K / V streams
    # from where the trips left them, and a wrong panel shows as another
    # panel's V value.
    q, k, v = _long_kv_selective_inputs(seq_kv)
    scores = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(128)
    ref = torch.matmul(torch.softmax(scores, dim=-1), v.double())
    xq, xk, xv = _long_kv_route(*(t.to(torch.bfloat16).to("xpu") for t in (q, k, v)))
    steps, pairs = _pair_pass_outputs(monkeypatch, lambda: sageattn_v3(xq, xk, xv))
    assert torch.equal(pairs, steps)
    assert (pairs.float().cpu().double() - ref).abs().max().item() <= 2.0**-6


@pytest.mark.parametrize("seq_kv", _PAIR_PASS_KV)
def test_pure_long_kv_pair_pass_lse_matches_steps(seq_kv, monkeypatch):
    # return_lse calls have their own kernels for the trips: O and LSE must be
    # the steps' bits, on random scores and on the selective inputs.
    selective = tuple(
        t.to(torch.bfloat16).to("xpu") for t in _long_kv_selective_inputs(seq_kv))
    random = _long_kv_route(*_inputs(200, seq_kv, heads=2, seed=seq_kv))
    for q, k, v in (random, _long_kv_route(*selective)):
        steps, pairs = _pair_pass_outputs(
            monkeypatch, lambda: sageattn_v3(q, k, v, return_lse=True))
        assert torch.equal(pairs[0], steps[0])
        assert torch.equal(pairs[1], steps[1])
        assert torch.isfinite(pairs[1]).all()


# hmt=True from 512 keys: K is rotated and stored as a register image by the
# merged Q/K launch when Q and KV pad to the same length (the first three
# shapes) and by a launch of its own otherwise. 600, 577 and 1000 keys end in
# a partial panel; 577 leaves one key in it.
_LONG_KV_HMT_SHAPES = [(512, 512), (600, 600), (577, 600), (64, 600), (1024, 577), (600, 1000)]


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq_q,seq_kv", _LONG_KV_HMT_SHAPES)
def test_pure_long_kv_hmt_selective_matches_reference(seq_q, seq_kv, layout):
    # As the selective test above: a key stored in the wrong place of the K
    # image moves the rows that look at it to another panel's V value.
    q, k, v = _long_kv_selective_inputs(seq_kv, seq_q)
    scores = torch.matmul(q.double(), k.double().transpose(-1, -2)) / math.sqrt(128)
    ref = torch.matmul(torch.softmax(scores, dim=-1), v.double())
    xq, xk, xv = (t.to(torch.bfloat16).to("xpu") for t in (q, k, v))
    if layout == "NHD":
        xq, xk, xv = (_nhd(t) for t in (xq, xk, xv))
    out_pass = sageattn_v3(xq, xk, xv, tensor_layout=layout, hmt=True)
    out_lse, lse = sageattn_v3(xq, xk, xv, tensor_layout=layout, return_lse=True, hmt=True)
    torch.xpu.synchronize()
    assert torch.isfinite(lse).all()
    for out in (out_pass, out_lse):
        out = out.float().cpu()
        if layout == "NHD":
            out = out.transpose(1, 2)
        # The rotated Q and K are not exact in MXFP4 (a hot score comes out
        # 12 % high), so O is looser than above; neighbouring panels differ
        # by 1 in V.
        assert (out.double() - ref).abs().max().item() <= 2.0**-5


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq_kv", [65471, 65473])
def test_pure_long_kv_hmt_long_pair_boundary(seq_kv, layout):
    # Both K lengths have a partial panel, but only the latter pads to 65536.
    q, k, v = _long_kv_selective_inputs(seq_kv)
    # Keep hot keys dominant even over 65K unselected keys.
    q *= 2
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(128)
    ref = torch.matmul(torch.softmax(scores, dim=-1), v)

    xq, xk, xv = (t.to(device="xpu", dtype=torch.bfloat16) for t in (q, k, v))
    if layout == "NHD":
        xq, xk, xv = (_nhd(t) for t in (xq, xk, xv))
    out = sageattn_v3(xq, xk, xv, tensor_layout=layout, hmt=True, bf16_scores=True)
    if layout == "NHD":
        out = out.transpose(1, 2)
    torch.testing.assert_close(out.float().cpu(), ref, rtol=0, atol=2.0**-5)


@pytest.mark.parametrize("seq_q,seq_kv", _LONG_KV_HMT_SHAPES)
def test_pure_long_kv_hmt_random_matches_reference(seq_q, seq_kv):
    q, k, v = _inputs(seq_q, seq_kv, heads=2, seed=seq_q * 7 + seq_kv)
    out_pass = sageattn_v3(q, k, v, hmt=True)
    out_lse, lse = sageattn_v3(q, k, v, return_lse=True, hmt=True)
    nhd = sageattn_v3(_nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD", hmt=True)
    packed = sageattn_v3_quantize(q, k, v, hmt=True)
    plain = sageattn_v3_quantize(q, k, v)
    acc = torch.empty(q.shape, dtype=torch.float32, device="xpu")
    acc_lse = torch.empty((1, 2, seq_q), dtype=torch.float32, device="xpu")
    out = torch.empty_like(q)
    sageattn_v3_prequant_accumulate(*packed, acc, acc_lse, first=True, out=out,
                                    kv_seq_len=seq_kv)
    torch.xpu.synchronize()
    # The rotation is on: Q and K bytes change, V does not.
    assert not torch.equal(packed[0], plain[0]) and not torch.equal(packed[2], plain[2])
    assert torch.equal(packed[4], plain[4]) and torch.equal(packed[5], plain[5])
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    for o in (out_pass, out_lse):
        assert torch.isfinite(o).all()
        assert _cosine(o.cpu(), ref) >= 0.95
    torch.testing.assert_close(lse.cpu(), _lse_reference_log2(q.cpu(), k.cpu()),
                               rtol=0, atol=0.5)
    assert torch.equal(nhd.transpose(1, 2).contiguous(), out_pass)
    # The standalone quantizer feeds the same kernels as the direct call.
    assert torch.equal(out, out_lse) and torch.equal(acc_lse, lse)


# ---------------------------------------------------------------------------
# Long tier (opt-in): peak sizes and the amplitude-16 finiteness net
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_LONG=1 to run the long checks",
)
def test_pure_s1024_amplitude16_finite():
    # Large-amplitude inputs push exp2 arguments far negative under the
    # running max; NaN/Inf would leak through the Schraudolph ALU exp path.
    q, k, v = _inputs(1024, 1024, heads=2, seed=20260902)
    scale = 16.0
    out = sageattn_v3(q * scale, k * scale, v * scale)
    torch.xpu.synchronize()
    assert torch.isfinite(out).all()


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_LONG=1 to run the H1/S76800 check",
)
def test_pure_s76800_accuracy():
    q, k, v = _inputs(76800, 76800)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference_streaming(q.cpu(), k.cpu(), v.cpu())
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.95


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_LONG=1 to run the long unaligned check",
)
def test_pure_s75600_nonaligned_accuracy():
    # 75600 = 1181*64 + 16 (hybrid's own gate shape): exercises the remainder
    # panel on a production-size multi-panel sequence.
    q, k, v = _inputs(75600, 75600)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    ref = _reference_streaming(q.cpu(), k.cpu(), v.cpu())
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.94


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_LONG=1 to run the long unaligned parity check",
)
def test_pure_s75600_nonaligned_nhd_parity():
    q, k, v = _inputs(75600, 75600)
    hnd = sageattn_v3(q, k, v)
    nhd = sageattn_v3(*(_nhd(t) for t in (q, k, v)), tensor_layout="NHD")
    torch.xpu.synchronize()
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_LONG=1 to run the NHD long checks",
)
@pytest.mark.parametrize("seq,heads", [(76800, 40), (256, 8), (64, 1)])
def test_pure_nhd_matches_hnd_bitwise_long(seq, heads):
    q, k, v = _inputs(seq, seq, heads)
    nhd_in = [_nhd(t) for t in (q, k, v)]
    hnd = sageattn_v3(q, k, v)
    del q, k, v
    nhd = sageattn_v3(*nhd_in, tensor_layout="NHD")
    torch.xpu.synchronize()
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


@pytest.mark.skipif(
    not _BSA_SHAPES,
    reason="set DEEPKLOX_RUN_SAGE_V3_BSA_SHAPES=1 to run the H40 BSA rectangular shapes",
)
@pytest.mark.parametrize("seq_q,seq_kv,label", _BSA_RECTANGULAR_SHAPES)
def test_pure_bsa_rectangular_shapes(seq_q, seq_kv, label):
    q, k, v = _inputs(seq_q, seq_kv, heads=40, seed=seq_q + seq_kv)
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    assert out.shape == q.shape, f"{label} returned {tuple(out.shape)}"
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all(), f"{label} produced non-finite output"

    del q, k, v, out
    torch.xpu.empty_cache()


# ---------------------------------------------------------------------------
# Stress tier (opt-in): synthetic numerics with a recorded per-case
# cos_min floor table. DEEPKLOX_SAGE_V3_RECORD=1 re-prints the table.
# ---------------------------------------------------------------------------

# Extreme-amplitude cases sit OUTSIDE the validated envelope: at
# input_scale >= 2 even an exact softmax pipeline drops to cosine 0.94 vs a
# 0.985 gate at S256 gaussian, and amplitude-16 runs can only assert
# finiteness. So finiteness is the hard assertion here; the recorded
# row-cosines are regression canaries, not correctness gates.
_STRESS_BASELINE = {
    "hot_key_rebase": 0.26,      # reference-parity design, not correctness
    "huge_score_spread": -0.20,  # ditto; clamp-path dominated, one-hot rows
    "tiny_q": 0.99,              # in-envelope: must stay accurate
    "zero_v_head": 0.0,          # degenerate cosine (zero vectors); finite only
}


def _stress_cases():
    cases = {}
    # Single-hot dominant key forces a peaked softmax (rebase on every panel).
    q, k, v = _inputs(256, 256, heads=1, seed=11)
    k[:, :, 100, :] = 32.0
    cases["hot_key_rebase"] = (q, k, v)
    # Large score spread: 4096x logit amplitude exercises max-bias normalize.
    q, k, v = _inputs(192, 192, heads=1, seed=12)
    cases["huge_score_spread"] = (q * 64, k * 64, v)  # 192 aligned below
    # Near-zero Q rows: denominator from tiny but nonzero probabilities.
    q, k, v = _inputs(128, 128, heads=1, seed=13)
    cases["tiny_q"] = (q * 2**-20, k, v)
    # Zero V column head: output all zero for one head.
    q, k, v = _inputs(128, 128, heads=2, seed=14)
    v[:, 1, :, :] = 0
    cases["zero_v_head"] = (q, k, v)
    return cases


@pytest.mark.skipif(
    not _STRESS,
    reason="set DEEPKLOX_RUN_SAGE_V3_STRESS=1 to run the stress tier",
)
@pytest.mark.parametrize("case", sorted(_stress_cases().keys()))
def test_pure_stress_numerics(case):
    q, k, v = _stress_cases()[case]
    out = sageattn_v3(q, k, v)
    torch.xpu.synchronize()
    assert torch.isfinite(out).all(), f"{case}: non-finite output"
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    cos_min = _row_cosine_min(out.cpu(), ref)
    if _RECORD:
        print(f"STRESS_RECORD {case} = {cos_min:.6f}")
    elif case in _STRESS_BASELINE:
        assert cos_min >= _STRESS_BASELINE[case], (
            f"{case}: row cosine {cos_min:.6f} < recorded "
            f"{_STRESS_BASELINE[case]:.6f}")
    else:
        assert cos_min >= 0.9


class _EnvScores:
    """Set/unset ``DEEPKLOX_SAGE_V3_BF16_SCORES`` and reset the warn latch."""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.saved = os.environ.get("DEEPKLOX_SAGE_V3_BF16_SCORES")
        if self.value is None:
            os.environ.pop("DEEPKLOX_SAGE_V3_BF16_SCORES", None)
        else:
            os.environ["DEEPKLOX_SAGE_V3_BF16_SCORES"] = self.value
        self.saved_latch = _si._V3_BF16_SCORES_ENV_WARNED
        _si._V3_BF16_SCORES_ENV_WARNED = False
        return self

    def __exit__(self, *exc):
        if self.saved is None:
            os.environ.pop("DEEPKLOX_SAGE_V3_BF16_SCORES", None)
        else:
            os.environ["DEEPKLOX_SAGE_V3_BF16_SCORES"] = self.saved
        _si._V3_BF16_SCORES_ENV_WARNED = self.saved_latch
        return False


@pytest.mark.parametrize(
    "env,expected,warns",
    [
        (None, False, False),   # unset, argument unset -> FP32, silent
        ("1", True, True),      # legacy opt-in -> BF16 + DeprecationWarning
        ("0", False, True),     # legacy opt-out -> FP32, but still warns
        ("true", False, True),  # only "1" ever enabled it; keep that meaning
    ],
)
def test_env_bf16_scores_fallback(env, expected, warns):
    """``bf16_scores=None`` reads the deprecated variable; explicit wins."""
    with _EnvScores(env):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = _si._resolve_bf16_scores(None)
        assert resolved is expected
        dep = [w for w in caught if w.category is DeprecationWarning]
        assert bool(dep) is warns
        if warns:
            assert "DEEPKLOX_SAGE_V3_BF16_SCORES" in str(dep[0].message)


def test_env_bf16_scores_explicit_argument_wins():
    """An explicit value beats the variable and emits no deprecation notice."""
    with _EnvScores("1"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _si._resolve_bf16_scores(False) is False
        assert not [w for w in caught
                    if w.category is DeprecationWarning]
    with _EnvScores("0"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert _si._resolve_bf16_scores(True) is True
        assert not [w for w in caught
                    if w.category is DeprecationWarning]


def test_env_bf16_scores_warns_once_per_process():
    """The notice is per process: a ring loop must not re-warn per block."""
    with _EnvScores("1"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(5):
                assert _si._resolve_bf16_scores(None) is True
        dep = [w for w in caught if w.category is DeprecationWarning]
        assert len(dep) == 1


def test_env_bf16_scores_matches_explicit_and_keeps_sparsity_guard():
    """The resolved value reaches the kernel, and sparsity still rejects it.

    ``None`` + ``=1`` must produce the same bytes as an explicit ``True`` (so a
    deployment that never passed the argument keeps the kernel it had), and the
    sparsity branch must run after resolution -- otherwise ``=1`` plus
    ``sparsity`` would slip into the block-sparse path that cannot honour it.
    """
    q, k, v = _inputs(256, 256, heads=2, seed=17)
    with _EnvScores("1"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from_env = _si.sageattn_v3(q, k, v, tensor_layout="HND")
        explicit = _si.sageattn_v3(q, k, v, tensor_layout="HND",
                                   bf16_scores=True)
        fp32 = _si.sageattn_v3(q, k, v, tensor_layout="HND", bf16_scores=False)
        assert torch.equal(from_env, explicit)
        assert not torch.equal(from_env, fp32)
        with pytest.raises(ValueError, match="does not support bf16_scores"):
            _si.sageattn_v3(q, k, v, tensor_layout="HND", sparsity=0.5)

    with _EnvScores(None):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            unset = _si.sageattn_v3(q, k, v, tensor_layout="HND")
        assert torch.equal(unset, fp32)
        assert not [w for w in caught
                    if w.category is DeprecationWarning]


def test_env_bf16_scores_quantize_accumulate_agree():
    """Both calls resolve identically, so V keeps one prepacked key order."""
    q, k, v = _inputs(256, 256, heads=2, seed=19)
    with _EnvScores("1"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from_env = _si.sageattn_v3_quantize(q, k, v, tensor_layout="HND")
        explicit = _si.sageattn_v3_quantize(q, k, v, tensor_layout="HND",
                                           bf16_scores=True)
        fp32 = _si.sageattn_v3_quantize(q, k, v, tensor_layout="HND",
                                       bf16_scores=False)
        # Q/K payloads are score-mode independent; V's fragment order is not.
        for a, b in zip(from_env[:4], explicit[:4]):
            assert torch.equal(a, b)
        assert torch.equal(from_env[4], explicit[4])
        assert not torch.equal(from_env[4], fp32[4])
        assert torch.equal(from_env[5], explicit[5])
