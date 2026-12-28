# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SageAttention V3 Hybrid (MXFP4 Q/K + MXFP8 E4M3 P/V) validation.

Standalone CRI variant (never selected by :func:`sageattn`). Contract: BF16 HND
[B,H,S,D] or NHD [B,S,H,D] (zero-copy, checked against the HND result bitwise),
B=1, MHA (Hq==Hkv), D in {128, 256}, non-causal, positive independent Sq/Skv (64-token alignment is NOT
required -- arbitrary S is padded in the quantizer and cropped back), BF16
output.

Examples:
  python -m pytest tests/test_sageattn_v3_hybrid.py -v
  python tests/test_sageattn_v3_hybrid.py --accuracy-long
  python tests/test_sageattn_v3_hybrid.py --perf        # end-to-end (QKV) throughput
  python tests/test_sageattn_v3_hybrid.py --perf-kernel # FMHA-only throughput
  python -m pytest tests/test_sageattn_v3_hybrid.py -q -k stress  # synthetic numerics
  DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1 python -m pytest tests/test_sageattn_v3_hybrid.py -q -k stress
  DEEPKLOX_RUN_SAGE_V3_HYBRID_STRESS=1 DEEPKLOX_SAGE_V3_HYBRID_RECORD=1 python -m pytest tests/test_sageattn_v3_hybrid.py -q -k stress  # re-record the baseline table
  DEEPKLOX_SAGE_V3_HYBRID_RECORD=1 python -m pytest ... -q -k stress -s  # re-print the baseline table
"""

import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

import pytest
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepklox import sageattn_v3_hybrid
from deepklox import sageattn_interface as _si
from deepklox.sageattn_interface import _HAS_V3_HYBRID, _is_cri


def _available():
    return torch.xpu.is_available() and _is_cri() and _HAS_V3_HYBRID


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="SageAttention V3 Hybrid requires a CRI build with "
    "DEEPKLOX_SAGEATTN_V3_HYBRID=1",
)

# Long-shape checks (peak S and the captured production S) are opt-in: each one
# costs a ~250 ms launch plus FP32 reference passes.
_LONG = os.getenv("DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG") == "1"

_STRESS = os.getenv("DEEPKLOX_RUN_SAGE_V3_HYBRID_STRESS") == "1"

# The sampled FP32 reference is only a reference at full precision. This build
# already runs TF32 off, but pin it rather than assume it. The switch exists on
# newer torch only, so pin it just where it is actually available.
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


def _inputs(seq_q=128, seq_kv=128, heads=1, head_dim=128):
    torch.manual_seed(0)
    return (
        torch.randn(1, heads, seq_q, head_dim, dtype=torch.bfloat16, device="xpu"),
        torch.randn(1, heads, seq_kv, head_dim, dtype=torch.bfloat16, device="xpu"),
        torch.randn(1, heads, seq_kv, head_dim, dtype=torch.bfloat16, device="xpu"),
    )


def _cosine(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)
    ).item()


def test_hybrid_s128_matches_float_reference():
    q, k, v = _inputs()
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert out.dtype == torch.bfloat16
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.90


# Arbitrary (non-64-multiple) sequence length: exercises the internal pad +
# crop path. The kernel pads storage to 64 and masks the padded tail, so the
# reference must be taken over the logical length only.
def test_hybrid_nonaligned_s_127():
    q, k, v = _inputs(127, 127)
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert out.shape == q.shape
    assert out.shape[-2] == 127
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.90


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1 to run the H1/S76800 check",
)
def test_hybrid_s76800_accuracy():
    q, k, v = _inputs(76800, 76800)
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()
    ref = _reference_streaming(q.cpu(), k.cpu(), v.cpu())
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.95


# ---------------------------------------------------------------------------
# NHD layout support ([B,S,H,D]). The conversion is zero-copy: the MX quantizer
# reads the NHD pitches and the crop epilogue stores NHD, while the MX code and
# scale grids stay HND-ordered. An NHD call therefore has to produce the *same*
# numbers as the HND call, so the gate is bitwise equality after a permute
# rather than a cosine threshold.
# ---------------------------------------------------------------------------


def _nhd(tensor):
    """[B,H,S,D] -> packed [B,S,H,D]."""
    return tensor.transpose(1, 2).contiguous()


@pytest.mark.parametrize("seq,heads", [(128, 1)])
def test_hybrid_nhd_matches_hnd_bitwise(seq, heads):
    q, k, v = _inputs(seq, seq, heads)
    hnd = sageattn_v3_hybrid(q, k, v)
    nhd = sageattn_v3_hybrid(_nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD")
    torch.xpu.synchronize()
    assert nhd.shape == (1, seq, heads, 128)
    assert torch.isfinite(nhd).all()
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


def test_hybrid_nhd_accepts_sliced_qkv_view():
    # A fused QKV projection yields views whose sequence/head pitches are not
    # canonical; only head_dim has to be contiguous, so these must work without
    # a caller-side .contiguous().
    heads, seq = 1, 128
    qkv = torch.randn(1, seq, 3, heads, 128, dtype=torch.bfloat16, device="xpu")
    views = tuple(qkv[:, :, slot] for slot in range(3))
    assert all(t.stride()[-1] == 1 and not t.is_contiguous() for t in views)
    out = sageattn_v3_hybrid(*views, tensor_layout="NHD")
    packed = tuple(t.contiguous() for t in views)
    ref = sageattn_v3_hybrid(*packed, tensor_layout="NHD")
    torch.xpu.synchronize()
    assert torch.equal(out, ref)


def test_hybrid_nhd_rejects_noncontiguous_head_dim():
    # Same [B,S,H,128] shape, but the head_dim elements are 2 apart.
    def strided_head_dim(tensor):
        nhd = _nhd(tensor)
        paired = torch.zeros(*nhd.shape, 2, dtype=nhd.dtype, device=nhd.device)
        paired[..., 0] = nhd
        return paired[..., 0]

    q, k, v = _inputs(128, 128, 2)
    views = [strided_head_dim(t) for t in (q, k, v)]
    assert all(t.shape[-1] == 128 and t.stride()[-1] == 2 for t in views)
    with pytest.raises(ValueError, match="contiguous head_dim"):
        sageattn_v3_hybrid(*views, tensor_layout="NHD")

def test_hybrid_rejects_misaligned_base_view():
    # A head_dim slice starting at an odd element shifts every row start to a
    # 2-byte offset. The quantizer's 64-bit loads need 8-byte alignment, so
    # the call must fail validation instead of misaligned device loads.
    heads, seq = 1, 128
    src = torch.randn(1, heads, seq, 256, dtype=torch.bfloat16, device="xpu")
    views = tuple(src[..., 1:129] for _ in range(3))
    for t in views:
        assert t.shape == (1, heads, seq, 128) and t.data_ptr() % 8 != 0
    with pytest.raises(ValueError, match="8-byte"):
        sageattn_v3_hybrid(*views)


def test_hybrid_rejects_unaligned_row_pitch():
    # Rows starting two elements apart land on 4-byte boundaries: legal for
    # torch, too tight for the quantizer's 64-bit loads.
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
        sageattn_v3_hybrid(*views)


def _zero_stride_view(shape):
    """Fabricate a *shape* without materialising its elements.

    Both offset guards read shape and stride only, so a zero-stride view
    exercises them without allocating a multi-GB tensor. ``as_strided`` still
    bounds-checks against the storage, so the base must cover the single real
    row: ``shape[-1]`` elements.
    """
    base = torch.empty(shape[-1], dtype=torch.bfloat16, device="xpu")
    return base.as_strided(shape, (0,) * (len(shape) - 1) + (1,))


@pytest.mark.parametrize("head_dim", sorted(_si._HYBRID_MAX_PADDED_SEQUENCE_BY_D))
def test_hybrid_rejects_padded_sequence_past_head_stride(head_dim):
    # Element offsets are 64-bit, so the surviving width limit is the FMHA
    # head stride, padded_S * D, which is still a 32-bit layout stride: that
    # caps padded_S at (2**31 - 1) // D. The bound is on the *padded* length,
    # so it bites one 64-row tile early for an unaligned S.
    limit = _si._HYBRID_MAX_PADDED_SEQUENCE_BY_D[head_dim]
    view = _zero_stride_view((1, 1, limit + 1, head_dim))
    with pytest.raises(ValueError, match="past the longest sequence"):
        sageattn_v3_hybrid(view, view, view)


@pytest.mark.parametrize("head_dim", sorted(_si._HYBRID_MAX_PADDED_SEQUENCE_BY_D))
def test_hybrid_padded_sequence_bound_matches_head_stride(head_dim):
    # Pin each per-dim constant against its rationale so it cannot drift if
    # kHeadDim or the stride width ever change.
    limit = _si._HYBRID_MAX_PADDED_SEQUENCE_BY_D[head_dim]
    assert limit * head_dim <= 2**31 - 1
    assert (limit + 1) * head_dim > 2**31 - 1


# SHA-256 over the raw bytes of the outputs, recorded on the pre-config-
# refactor build (2026-09-21; digests confirmed
# reproducible across two runs). The head-dim config refactor instantiates
# byte-identical types for D=128, so aligned digests remain unchanged.
# The two unaligned digests were updated for the per-column KV tail-mask
# correction (2026-10-15); FP32-reference cosine is >0.986 for both.
_GOLDEN_D128 = {
    "unaligned_hnd": "f46527a24d6f4a8b2e55966bb149c0d47735956c658585442a2b4479cbff79c0",
    "aligned_hnd": "bc2db626b3677b31c6f0941cf0f3ee8a31a2974a4e417816f5431d3651c9bf3c",
    "aligned_hnd_lse": "e1008e4505020c95e2c1d24eb5f1514eaaf4a9929468b35fd0aa148634221d24",
    "aligned_hnd_lse_lse": "fad611cc698e2965774a4eb67cf98316dd5aed8ece0fa2ba5e92bfa8f4d7b82f",
    "unaligned_nhd": "b511703bb717e5e7f3edb62cc1d2d870745f351c27d74a612e9ab7ba76dcb5d7",
    "spike_hnd": "d2c6e829ab3eae26acaf4faa6d5e509f572463d378900ea2963e9f925ab1cf3b",
}

_GOLDEN_D128_HMT_ON = {
    "unaligned_hnd": "ee9116dc9b25b019d1e9cd9744ec56064b3a712495f211aff850bb0375c8346e",
    "aligned_hnd": "5d9d6adbb1ab02be6099be7f03543137f5cd8487f8bd0d0d88efda30f82a52df",
    "aligned_hnd_lse": "1d88f10fa14d2c9bf2035c9cb23cdce58b76b02a5bc8e848c063668a4b4c9100",
    "aligned_hnd_lse_lse": "284bc601238a544e32e898def719e87a4fc6c71d9a99eaa6389d2dcd19e0fb7b",
    "unaligned_nhd": "86180a40e57681a6399648679b3c561dc974113edd146b97ab292cc1728a94aa",
    "spike_hnd": "e64608affc84574148bec9d711fbeafe3a0d4d76a9b99e65fdb7ef38ae4a1daf",
}


def _digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(
            bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        )
    return h.hexdigest()


def _golden_inputs(seed, shape, spike=False):
    torch.manual_seed(seed)
    t = torch.randn(*shape, dtype=torch.bfloat16, device="xpu")
    if spike:
        t[..., 100:104] *= 8.0
    return t


def test_hybrid_d128_golden_bit_stability():
    for hmt_kwargs, golden in (({}, _GOLDEN_D128), ({"hmt": True}, _GOLDEN_D128_HMT_ON)):
        q, k, v = (_golden_inputs(11 + i, (1, 2, 200, 128)) for i in range(3))
        assert _digest(sageattn_v3_hybrid(q, k, v, **hmt_kwargs)) == golden["unaligned_hnd"]

        q, k, v = (_golden_inputs(21 + i, (1, 2, 256, 128)) for i in range(3))
        assert _digest(sageattn_v3_hybrid(q, k, v, **hmt_kwargs)) == golden["aligned_hnd"]

        q, k, v = (_golden_inputs(31 + i, (1, 3, 256, 128)) for i in range(3))
        out, lse = sageattn_v3_hybrid(q, k, v, return_lse=True, **hmt_kwargs)
        assert _digest(out) == golden["aligned_hnd_lse"]
        assert _digest(lse) == golden["aligned_hnd_lse_lse"]

        q, k, v = (_golden_inputs(41 + i, (1, 200, 2, 128)) for i in range(3))
        assert (
            _digest(sageattn_v3_hybrid(q, k, v, tensor_layout="nhd", **hmt_kwargs))
            == golden["unaligned_nhd"]
        )

        q, k = (_golden_inputs(51 + i, (1, 2, 320, 128), spike=True) for i in range(2))
        v = _golden_inputs(53, (1, 2, 320, 128))
        assert _digest(sageattn_v3_hybrid(q, k, v, **hmt_kwargs)) == golden["spike_hnd"]
    torch.xpu.synchronize()


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1 to run the issue #5 ID 7 "
    "large-span check (three H32/S614400 passes)",
)
def test_hybrid_large_span_head_split_is_bit_exact():
    # Issue #5 ID 7: H*S*D = 2,516,582,400 elements, past the old 2**31
    # element-offset guard, so this is the shape the 64-bit widening exists
    # for. MHA heads are independent, so a half-heads run must reproduce
    # those heads bit-exactly. The two halves are addressed from base
    # pointers 2**31 elements apart, which is what makes this a check of the
    # 64-bit rebase rather than of the arithmetic: a cramped offset would
    # corrupt the upper half, not both halves equally.
    heads, seq = 32, 614400
    q, k, v = _inputs(seq, seq, heads)
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()

    half = heads // 2
    lo = sageattn_v3_hybrid(q[:, :half], k[:, :half], v[:, :half])
    hi = sageattn_v3_hybrid(q[:, half:], k[:, half:], v[:, half:])
    torch.xpu.synchronize()

    assert torch.equal(out[:, :half], lo)
    assert torch.equal(out[:, half:], hi)


# ---------------------------------------------------------------------------
# head_dim=256 (issue #5 IDs 13-24). The D=256 config is split-output: each
# work group sweeps BOTH QK d-tiles for a row-complete softmax (DTiles=2) and
# stores one 128-wide V half (ShapeOut N=128, grid.x=2). These tests pin that
# contract; the D=128 paths above must stay exactly as they were.


@pytest.mark.parametrize("seq", [128, 127])
def test_hybrid_d256_matches_float_reference(seq):
    q, k, v = _inputs(seq, seq, 2, head_dim=256)
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    assert _cosine(out.cpu(), ref) >= 0.90


def test_hybrid_d256_uses_full_head_dim():
    # QK-truncation canary. Zero the first 128 channels so ALL score energy
    # lives in the second d-tile: a kernel stuck at DTiles=1 would see
    # all-zero logits, softmax to uniform, and return mean(V) -- which
    # correlates with the reference far worse than the true output does.
    q, k, v = _inputs(128, 128, 1, head_dim=256)
    q[..., :128] = 0.0
    k[..., :128] = 0.0
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()
    ref = _reference(q.cpu(), k.cpu(), v.cpu())
    collapsed = v.mean(dim=2).expand_as(v).cpu()  # the DTiles=1 signature
    assert _cosine(out.cpu(), ref) >= 0.90
    assert _cosine(out.cpu(), ref) > _cosine(collapsed, ref) + 0.05


def test_hybrid_d256_nhd_matches_hnd_bitwise():
    q, k, v = _inputs(200, 200, 3, head_dim=256)
    hnd = sageattn_v3_hybrid(q, k, v)
    nhd = sageattn_v3_hybrid(_nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD")
    torch.xpu.synchronize()
    assert nhd.shape == (1, 200, 3, 256)
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


def test_hybrid_d256_lse_matches_fp32_reference():
    q, k, v = _inputs(128, 128, 2, head_dim=256)
    out, lse = sageattn_v3_hybrid(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert out.shape == q.shape and lse.shape == (1, 2, 128)
    assert torch.isfinite(lse).all()
    diff = (lse.cpu() - _lse_reference_log2(q.cpu(), k.cpu(), v.cpu())).abs()
    assert diff.max().item() < 0.5, f"D=256 max LSE diff {diff.max().item():.4f}"


def test_hybrid_d256_rejects_misaligned_base_view():
    # Mirror the D=128 case at the new head dim: a width-256 view starting one
    # element into storage has a 2-byte base offset, so it must fail
    # row-start alignment rather than the head_dim whitelist.
    src = torch.randn(1, 2, 64, 512, dtype=torch.bfloat16, device="xpu")
    views = tuple(src[..., 1:257] for _ in range(3))
    for t in views:
        assert t.shape == (1, 2, 64, 256) and t.data_ptr() % 8 != 0
    with pytest.raises(ValueError, match="8-byte"):
        sageattn_v3_hybrid(*views)


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1 to run the issue #5 ID 19 "
    "large-span check at D=256 (three H32/S614400 passes, ~100 GB peak)",
)
def test_hybrid_d256_large_span_head_split_is_bit_exact():
    # Issue #5 ID 19 shape at D=256: H*S*D = 5.03e9 elements -- the upper
    # half-heads tensor starts 2.5e9 elements (past 2**31) into storage, and
    # every head stride is padded_S * 256. Half-head runs must reproduce the
    # full run bit-exactly (see the D=128 twin above for what each phase
    # catches); the 2**31 rebase is the point.
    heads, seq = 32, 614400
    q, k, v = _inputs(seq, seq, heads, head_dim=256)
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()

    half = heads // 2
    lo = sageattn_v3_hybrid(q[:, :half], k[:, :half], v[:, :half])
    hi = sageattn_v3_hybrid(q[:, half:], k[:, half:], v[:, half:])
    torch.xpu.synchronize()

    assert torch.equal(out[:, :half], lo)
    assert torch.equal(out[:, half:], hi)


@pytest.mark.skipif(
    not _LONG,
    reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1 to run the NHD checks "
    "(peak and the shapes the CI run trims)",
)
@pytest.mark.parametrize("seq,heads", [(76800, 40), (256, 8), (127, 1)])
def test_hybrid_nhd_matches_hnd_bitwise_long(seq, heads):
    q, k, v = _inputs(seq, seq, heads)
    nhd_in = [_nhd(t) for t in (q, k, v)]
    hnd = sageattn_v3_hybrid(q, k, v)
    del q, k, v
    nhd = sageattn_v3_hybrid(*nhd_in, tensor_layout="NHD")
    torch.xpu.synchronize()
    assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd)


# ---------------------------------------------------------------------------
# Synthetic numerics stress.
#
# These cases stand in for the distribution shapes measured in captured
# production Wan2.2 Q/K/V dumps -- high-energy Q/K heads, dense block-scale
# amplification, near-one-hot logits and padded-tail boundaries -- without
# shipping 528 MiB of captures with the tests. The kernel's softmax scale is
# fixed at 1/sqrt(head_dim), so "high energy" comes from input magnitude only.
#
# Finiteness is a hard gate everywhere: the captures used to push ~2.3M NaNs per
# head through the old absolute panel-scale path, and a single non-finite value
# is a regression however good the cosine looks. Accuracy is measured on sampled
# query rows against a device FP32 reference, globally and per (head, row), so a
# lone corrupted row cannot hide inside a whole-tensor cosine.
# ---------------------------------------------------------------------------

_STRESS_SEED = 20260902  # fixed: changing it invalidates _STRESS_BASELINE

# Order is part of the contract: each family seeds off its index, so reordering
# this tuple re-derives every synthetic input (and invalidates the baseline).
_STRESS_FAMILIES = (
    "randn",  # unit Gaussian control
    "amp_qk8",  # amplitude 8/16 on Q and K -- the documented NaN trigger
    "amp_qk16",
    "amp_q8",  # Q-only and K-only scaling give identical NaN counts in the
    "amp_k8",  # captures, which localizes the bug to the QK product
    "hot_channels",
    "late_max",
    "early_max",
    "zero_groups",
    "dense_sub32",
    "asym_v",
)

_STRESS_MID = (1024, 1)

# Sub-tile, exact-tile, tile+1 and mask-tail-1 shapes: these exercise the pad +
# crop path rather than the numerics, so they stay at H=1 and keep only
# finiteness plus their recorded floors.
_STRESS_TINY_SHAPES = (1, 63, 64, 65, 129)
_STRESS_TINY_FAMILIES = ("late_max", "zero_groups", "dense_sub32")
_STRESS_TINY_SEQ = 65

# Five cases at the unaligned peak shape, one at the captured production shape;
# both pad 48 positions (75600 -> 75648, 18000 -> 18048). H=40 is the capture
# head count, and it is also where head-localized amplification is visible.
_STRESS_LONG = (
    (75600, 40, "randn"),
    (75600, 40, "hot_channels"),
    (75600, 40, "late_max"),
    (75600, 40, "zero_groups"),
    (75600, 40, "amp_qk16"),
    (18000, 40, "dense_sub32"),
)
_STRESS_LONG_REASON = (
    "set DEEPKLOX_RUN_SAGE_V3_HYBRID_LONG=1 to run the H40 peak/production "
    "numerics checks"
)

# Recorded with DEEPKLOX_SAGE_V3_HYBRID_RECORD=1 as (cos, cos_min, mae) per case;
# _check_stress_floors turns each row into a floor with margin. HND and NHD are
# bit-identical, so one table covers both layouts, and rebaselining is a
# paste-the-table change rather than a code change.
#
# The floors are regression guards, not accuracy claims. For the high-energy
# families the reference is a near-tied argmax over K (logits in the hundreds),
# and MXFP4 E2M1 Q/K cannot resolve that tie, so whole rows legitimately land on
# a different V row -- hence hot_channels sitting near 0.50 while randn,
# zero_groups and the dominant-row families stay near 0.99. The families whose
# answer is unambiguous are additionally gated on the exact peak in
# _check_dominant_row, which is where the online-max rescale contract is pinned.
_STRESS_BASELINE = {
    "randn-S1024H1": (0.985049, 0.974766, 0.00693835),
    "amp_qk8-S1024H1": (0.793339, -0.143263, 0.295414),
    "amp_qk16-S1024H1": (0.763499, -0.168943, 0.276033),
    "amp_q8-S1024H1": (0.928553, 0.525262, 0.19279),
    "amp_k8-S1024H1": (0.921036, 0.586957, 0.201619),
    "hot_channels-S1024H1": (0.510152, -0.173273, 0.568862),
    "late_max-S1024H1": (0.974648, 0.890935, 0.0252043),
    "early_max-S1024H1": (0.994391, 0.975621, 0.0138255),
    "zero_groups-S1024H1": (0.983663, 0.976753, 0.00596466),
    "dense_sub32-S1024H1": (0.811458, -0.054107, 0.292374),
    "asym_v-S1024H1": (0.623443, -0.080076, 0.0588804),
    "randn-S1H1": (0.999699, 0.999699, 0.721664),
    "randn-S63H1": (0.989693, 0.981522, 0.0229338),
    "randn-S64H1": (0.984944, 0.960572, 0.0255625),
    "randn-S65H1": (0.989201, 0.978635, 0.0232674),
    "randn-S129H1": (0.987379, 0.976410, 0.017927),
    "late_max-S65H1": (0.992604, 0.974061, 0.0425469),
    "zero_groups-S65H1": (0.987664, 0.973714, 0.0190409),
    "dense_sub32-S65H1": (0.914431, -0.014925, 0.161996),
    "randn-S75600H40": (0.985162, 0.971570, 0.000815696),
    "hot_channels-S75600H40": (0.499770, -0.205523, 0.0438788),
    "late_max-S75600H40": (0.984612, 0.928196, 0.0011051),
    "zero_groups-S75600H40": (0.986354, 0.971258, 0.000660411),
    "amp_qk16-S75600H40": (0.668109, -0.217253, 0.397758),
    "dense_sub32-S18000H40": (0.788335, -0.110508, 0.33087),
}

_STRESS_RECORD = os.getenv("DEEPKLOX_SAGE_V3_HYBRID_RECORD") == "1"
_STRESS_COS_MARGIN = 0.002
_STRESS_MAE_FACTOR = 1.25


def _stress_expectation(family, seq, heads):
    """Where the single unambiguous peak sits, for the dominant-row families.

    ``late_max`` hides the peak in the last K row so the running maximum has to
    rebase on the final panel (and so a padded-tail leak changes the answer),
    while ``early_max`` hides it in K row 0 so the maximum never moves.
    """
    if family not in ("late_max", "early_max"):
        return None
    return {
        "head": 0 if heads == 1 else 5,
        "query_row": seq // 2,  # always inside _sampled_rows()
        "key_row": 0 if family == "early_max" else seq - 1,
    }


def _stress_inputs(family, seq, heads):
    """Synthetic Q/K/V for one stress family, deterministic in (family, shape)."""
    if family not in _STRESS_FAMILIES:
        raise ValueError(f"unknown stress family {family!r}")
    gen = torch.Generator(device="xpu").manual_seed(
        _STRESS_SEED + _STRESS_FAMILIES.index(family)
    )

    def draw():
        shape = (1, heads, seq, 128)
        return torch.randn(shape, dtype=torch.float32, device="xpu", generator=gen).to(
            torch.bfloat16
        )

    q, k, v = draw(), draw(), draw()

    if family == "amp_qk8":
        q, k = q * 8.0, k * 8.0
    elif family == "amp_qk16":
        q, k = q * 16.0, k * 16.0
    elif family == "amp_q8":
        q = q * 8.0
    elif family == "amp_k8":
        k = k * 8.0
    elif family == "asym_v":
        # Q/K high energy while V keeps the captures' sub-10 absolute maximum.
        q, k, v = q * 8.0, k * 8.0, v * 0.125
    elif family == "hot_channels":
        # The failing heads concentrate energy in adjacent channels (52/53 with
        # 48/49 secondary) across many tokens -- a head-wide range shift, not a
        # few spikes. V is left alone, as in the captures.
        column_gen = torch.Generator(device="xpu").manual_seed(_STRESS_SEED + 1)
        hot_heads = (0,) if heads < 4 else (heads - 10, heads - 7, heads - 4)
        for head in hot_heads:
            for dim in (52, 53, 48, 49):
                hot = torch.randn(
                    seq, dtype=torch.float32, device="xpu", generator=column_gen
                )
                column = (hot * 48.0).to(torch.bfloat16)
                q[0, head, :, dim] = column
                k[0, head, :, dim] = column
    elif family in ("late_max", "early_max"):
        # One aligned high-magnitude channel pair makes a row effectively
        # one-hot (max softmax probability ~1.0, as sampled in the captures).
        # The K index of the spike decides whether the online running max has to
        # rebase on the last K panel (late_max) or never at all (early_max).
        spike = torch.zeros(128, dtype=torch.bfloat16, device="xpu")
        spike[52] = 60.0
        spike[53] = 60.0
        peak = _stress_expectation(family, seq, heads)
        head, query_row, key_row = peak["head"], peak["query_row"], peak["key_row"]
        q[0, head, query_row] = spike
        k[0, head, key_row] = spike
        # A half-weight neighbour keeps the second-best candidate non-trivial
        # without ever beating the peak (its logit is exactly half).
        neighbour = 1 if key_row == 0 else key_row - 1
        if neighbour != key_row:
            k[0, head, neighbour] = spike * 0.5
    elif family == "zero_groups":
        # Whole zero rows make every 32-wide group amax == 0, which is the
        # branch the quantizer guards (amax_bits != 0, amax > 0 ? ... : 1.0f).
        q[:, :, :4, :] = 0
        k[:, :, :2, :] = 0
        v[:, :, :, ::16] = 0
        q[:, :, :, ::32] = 0
        q[:, :, 8:16, :] = q[:, :, 8:16, :] * 1e-3
    elif family == "dense_sub32":
        # Dump 04 head 36 fails without any value above 32, so keep the whole
        # tensor under that threshold and make the group maxima dense instead.
        q, k = q * (20.0 / q.abs().max()), k * (20.0 / k.abs().max())
        for dim in (0, 8, 37, 44, 45):
            q[:, :, :, dim] = q[:, :, :, dim] + 8.0
            k[:, :, :, dim] = k[:, :, :, dim] - 8.0
        assert float(q.abs().max()) < 32.0 and float(k.abs().max()) < 32.0
    return q, k, v


def _sampled_rows(seq):
    """Query rows the accuracy reference is computed on (24 at the long shapes).

    The seq-65 .. seq-1 band sits in the last partial 64-row tile, right where
    the padded tail begins, and seq-1 is the last logically valid row -- so a
    masking or crop error shows up there immediately. The rest spreads over the
    sequence plus a fixed pseudo-random tail.
    """
    spread = [0, 1, 2, seq // 4, seq // 2, (3 * seq) // 4, seq - 2048]
    pad_band = [seq - offset for offset in (65, 64, 63, 49, 48, 47, 2, 1)]
    gen = torch.Generator(device="xpu").manual_seed(1234)
    random_rows = torch.randint(0, seq, (9,), generator=gen, device="xpu").tolist()
    rows = spread + pad_band + random_rows
    return sorted({row for row in rows if 0 <= row < seq})


def _sampled_reference(q, k, v, rows, want_probs=False):
    """FP32 attention over the sampled query rows only.

    The full score matrix is 75600**2 per head at the peak shape, so the
    reference multiplies only the sampled rows against every K row. That runs on
    device in ~0.1 s at H40/S76800 where a CPU walk over the same shape takes
    minutes, and test_hybrid_sampled_reference_matches_cpu_reference pins it to
    the CPU FP32 reference.
    """
    index = torch.as_tensor(rows, dtype=torch.long, device=q.device)
    scale = 1.0 / math.sqrt(q.shape[-1])
    query = q.index_select(2, index).float()
    logits = torch.einsum("bhrd,bhsd->bhrs", query, k.float())
    probs = torch.softmax(logits * scale, dim=-1)
    out = torch.einsum("bhrs,bhsd->bhrd", probs, v.float())
    return (out, probs) if want_probs else out


def _stress_metrics(ref, got):
    cos = torch.nn.functional.cosine_similarity(
        ref.flatten().unsqueeze(0), got.flatten().unsqueeze(0)
    ).item()
    return {
        "cos": cos,
        "cos_min": torch.nn.functional.cosine_similarity(ref, got, dim=-1).min().item(),
        "mae": (ref - got).abs().mean().item(),
        "max_abs": (ref - got).abs().max().item(),
    }


def _check_stress_floors(case, metrics):
    """Compare one case against the recorded baseline, margins included."""
    if _STRESS_RECORD:
        return
    if case not in _STRESS_BASELINE:
        raise AssertionError(
            f"no baseline recorded for {case}; run with "
            "DEEPKLOX_SAGE_V3_HYBRID_RECORD=1 and paste the printed table into "
            "_STRESS_BASELINE"
        )
    cos, cos_min, mae = _STRESS_BASELINE[case]
    assert metrics["cos"] >= cos - _STRESS_COS_MARGIN, (
        f"{case}: cosine {metrics['cos']:.6f} < floor {cos - _STRESS_COS_MARGIN:.6f}"
    )
    assert metrics["cos_min"] >= cos_min - _STRESS_COS_MARGIN, (
        f"{case}: worst-row cosine {metrics['cos_min']:.6f} < "
        f"floor {cos_min - _STRESS_COS_MARGIN:.6f}"
    )
    assert metrics["mae"] <= mae * _STRESS_MAE_FACTOR, (
        f"{case}: MAE {metrics['mae']:.6g} > ceiling {mae * _STRESS_MAE_FACTOR:.6g}"
    )


def _check_dominant_row(case, ref, got, probs, rows, peak):
    """The peak row must attend to the same K row the reference picked.

    Unlike the cosine floors this is exact: the constructed peak beats its
    neighbour by 2x and beats the background by ~50 sigma, so MXFP4 cannot
    shuffle it. A running-max or rescale fault lands the output on an earlier
    panel instead, and a padded-tail leak lands it outside the logical length.
    """
    head, pos = peak["head"], rows.index(peak["query_row"])
    winner = int(probs[0, head, pos].argmax())
    assert winner == peak["key_row"], (
        f"{case}: reference peak is K row {winner}, expected {peak['key_row']} "
        "-- the synthetic input no longer builds the case it claims to"
    )
    cos = torch.nn.functional.cosine_similarity(
        ref[0, head, pos], got[0, head, pos], dim=-1
    ).item()
    assert cos >= 0.99, (
        f"{case}: query row {peak['query_row']} missed its peak (cos={cos:.6f}), "
        f"kernel disagreed with the reference argmax at K row {peak['key_row']}"
    )


def _run_stress(family, seq, heads):
    """One stress case: kernel, sampled reference, finiteness and accuracy gate."""
    case = f"{family}-S{seq}H{heads}"
    q, k, v = _stress_inputs(family, seq, heads)
    out = sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize()

    rows = _sampled_rows(seq)
    index = torch.as_tensor(rows, dtype=torch.long, device=q.device)
    peak = _stress_expectation(family, seq, heads)
    if peak is None:
        ref, probs = _sampled_reference(q, k, v, rows), None
    else:
        ref, probs = _sampled_reference(q, k, v, rows, want_probs=True)
    got = out.index_select(2, index).float()
    metrics = _stress_metrics(ref, got)
    heads_bad = (~torch.isfinite(out)).flatten(2).any(dim=2)[0]
    bad_heads = heads_bad.nonzero().flatten().tolist()
    print(
        f"STRESS {case} rows={len(rows)} nan={int(torch.isnan(out).sum())} "
        f"inf={int(torch.isinf(out).sum())} bad_heads={bad_heads} "
        f"cos={metrics['cos']:.6f} cos_min={metrics['cos_min']:.6f} "
        f"mae={metrics['mae']:.6g} max_abs={metrics['max_abs']:.4g}",
        flush=True,
    )

    assert out.shape == q.shape and out.dtype == torch.bfloat16
    assert not bad_heads, f"{case}: non-finite output in heads {bad_heads}"
    if peak is not None:
        _check_dominant_row(case, ref, got, probs, rows, peak)
    _check_stress_floors(case, metrics)

    # Each case releases its own tensors: the H40/S75600 set otherwise keeps
    # ~6 GiB of FP32 reference copies alive across the whole suite.
    del q, k, v, out, ref, probs, metrics
    torch.xpu.empty_cache()


def test_hybrid_sampled_reference_matches_cpu_reference():
    # The fast device reference has to agree with the CPU FP32 reference, or
    # every sampled-row floor below is measuring the wrong thing.
    q, k, v = _stress_inputs("randn", 1024, 2)
    rows = _sampled_rows(1024)
    device_ref = _sampled_reference(q, k, v, rows).cpu()
    cpu_ref = _reference(q.cpu(), k.cpu(), v.cpu())
    rows_cpu = rows.cpu() if torch.is_tensor(rows) else rows
    cpu_ref = cpu_ref.index_select(2, torch.as_tensor(rows_cpu, dtype=torch.long))
    relative = (
        (device_ref - cpu_ref).abs().max() / cpu_ref.abs().max().clamp_min(1e-9)
    ).item()
    assert relative <= 1e-3, (
        f"device FP32 reference drifted from CPU FP32: rel={relative:.3g}"
    )

@pytest.mark.skipif(not _STRESS, reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_STRESS=1 to run stress tests")
@pytest.mark.parametrize("family", _STRESS_FAMILIES)
def test_hybrid_stress_mid(family):
    _run_stress(family, *_STRESS_MID)

@pytest.mark.skipif(not _STRESS, reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_STRESS=1 to run stress tests")
@pytest.mark.parametrize("seq", _STRESS_TINY_SHAPES)
def test_hybrid_stress_pad_corners(seq):
    _run_stress("randn", seq, 1)

@pytest.mark.skipif(not _STRESS, reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_STRESS=1 to run stress tests")
@pytest.mark.parametrize("family", _STRESS_TINY_FAMILIES)
def test_hybrid_stress_pad_corner_families(family):
    _run_stress(family, _STRESS_TINY_SEQ, 1)

@pytest.mark.skipif(not _STRESS, reason="set DEEPKLOX_RUN_SAGE_V3_HYBRID_STRESS=1 to run stress tests")
@pytest.mark.skipif(not _LONG, reason=_STRESS_LONG_REASON)
@pytest.mark.parametrize("seq,heads,family", _STRESS_LONG)
def test_hybrid_stress_long(seq, heads, family):
    _run_stress(family, seq, heads)


# --- return_lse: log2-domain LSE contract and ring-attention merge math ---

def _lse_reference_log2(q, k, v):
    # log2(sum_j exp2(scale * q_i . k_j)); torch.logsumexp works in the
    # natural-log domain, so convert once at the end.
    logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    return torch.logsumexp(logits, dim=-1) / math.log(2.0)


def _lse_matches_fp32_reference(seq, heads):
    q, k, v = _inputs(seq, seq, heads=heads)
    out, lse = sageattn_v3_hybrid(q, k, v, return_lse=True)
    torch.xpu.synchronize()
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert lse.dtype == torch.float32
    assert lse.shape == (1, heads, seq)
    assert torch.isfinite(lse).all()
    ref = _lse_reference_log2(q.cpu(), k.cpu(), v.cpu())
    diff = (lse.cpu() - ref).abs()
    # MXFP4 quantization perturbs the logits, so this is a magnitude/domain
    # check (a ln-vs-log2 mix-up or a missing 1/sqrt(D) scale is ~30% or more
    # off), not a tight accuracy check.
    assert diff.max().item() < 0.5, f"S={seq}: max LSE diff {diff.max().item():.4f}"


@pytest.mark.parametrize(("seq", "heads"), [(127, 1), (256, 2)])
def test_hybrid_lse_matches_fp32_reference(seq, heads):
    _lse_matches_fp32_reference(seq, heads)


@pytest.mark.parametrize(("seq", "heads"), [(128, 1)])
def test_hybrid_lse_nhd_matches_hnd_bitwise(seq, heads):
    # The LSE store is layout-agnostic (addressed [B, H, S] in the
    # epilogue) and the MX code/scale grids are HND-ordered for both
    # source layouts, so an NHD call must pass the [1, H, S] validation
    # and produce the same LSE bits as the HND call.
    q, k, v = _inputs(seq, seq, heads=heads)
    out_h, lse_h = sageattn_v3_hybrid(q, k, v, return_lse=True)
    out_n, lse_n = sageattn_v3_hybrid(
        _nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD", return_lse=True)
    torch.xpu.synchronize()
    assert lse_n.shape == (1, heads, seq)
    assert torch.equal(lse_n, lse_h)
    assert torch.equal(out_n.transpose(1, 2).contiguous(), out_h)


def test_hybrid_return_lse_false_returns_single_tensor():
    q, k, v = _inputs()
    out = sageattn_v3_hybrid(q, k, v)
    assert isinstance(out, torch.Tensor)
    out2, lse2 = sageattn_v3_hybrid(q, k, v, return_lse=True)
    torch.testing.assert_close(out.cpu(), out2.cpu())


def _ring_merge(lse_a, lse_b, o_a, o_b):
    """Ring-attention merge in the kernel's log2 domain: O = (2^la Oa + 2^lb Ob)
    / (2^la + 2^lb), lse = m + log2(2^(la-m) + 2^(lb-m)), m = max(la, lb)."""
    m = torch.maximum(lse_a, lse_b)
    e_a = torch.exp2(lse_a - m)
    e_b = torch.exp2(lse_b - m)
    o_merged = (e_a.unsqueeze(-1) * o_a.float()
                + e_b.unsqueeze(-1) * o_b.float()) / (e_a + e_b).unsqueeze(-1)
    lse_merged = m + torch.log2(e_a + e_b)
    return o_merged, lse_merged

@pytest.mark.skipif(True, reason="FIXME: yiliu: disable it for saving CI time.")
@pytest.mark.parametrize(("chunk", "heads"), [(4096, 8)]
                         + ([(37800, 40)] if _LONG else []))
def test_hybrid_lse_ring_merge_consistency(chunk, heads):
    # Three square calls emulate one ring step: the full problem has
    # 2*chunk queries over K = [K_a; K_b]; chunk A answers the first
    # `chunk` queries against K_a, chunk B the same queries against K_b.
    # Merging A and B with the LSE rescale must reproduce the first
    # `chunk` rows of the full run (the kernel's own quantization is the
    # only error source here).
    torch.manual_seed(1)
    dev = "xpu"
    q = torch.randn(1, heads, 2 * chunk, 128, dtype=torch.bfloat16, device=dev)
    k_a = torch.randn(1, heads, chunk, 128, dtype=torch.bfloat16, device=dev)
    v_a = torch.randn(1, heads, chunk, 128, dtype=torch.bfloat16, device=dev)
    k_b = torch.randn(1, heads, chunk, 128, dtype=torch.bfloat16, device=dev)
    v_b = torch.randn(1, heads, chunk, 128, dtype=torch.bfloat16, device=dev)

    out_a, lse_a = sageattn_v3_hybrid(q[..., :chunk, :], k_a, v_a, return_lse=True)
    out_b, lse_b = sageattn_v3_hybrid(q[..., :chunk, :], k_b, v_b, return_lse=True)
    out_full, lse_full = sageattn_v3_hybrid(
        q, torch.cat([k_a, k_b], dim=2), torch.cat([v_a, v_b], dim=2),
        return_lse=True)
    torch.xpu.synchronize()

    o_merged, lse_merged = _ring_merge(lse_a, lse_b, out_a, out_b)
    o_ref = out_full[..., :chunk, :].float()
    lse_ref = lse_full[:, :, :chunk]
    o_diff = (o_merged - o_ref).abs()
    lse_diff = (lse_merged - lse_ref).abs()
    assert o_diff.max().item() < 0.05, (
        f"chunk={chunk}: max O merge diff {o_diff.max().item():.5f}")
    assert _cosine(out_full[..., :chunk, :].cpu(), o_merged.cpu()) >= 0.999
    assert lse_diff.max().item() < 0.25, (
        f"chunk={chunk}: max LSE merge diff {lse_diff.max().item():.5f}")


def _peak_tops(ms):
    # 4 * H * Sq * Skv * D (two passes / QK and PV are counted together).
    H, S, D = 40, 76800, 128
    return 4.0 * H * S * S * D / (ms * 1e-3) / 1e12


def run_qkv_perf():
    """End-to-end (QKV quant + FMHA + BF16 crop) via the public call."""
    import time

    q, k, v = _inputs(76800, 76800, heads=40)
    for _ in range(2):
        sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize(q.device)
    t0 = time.perf_counter()
    for _ in range(20):
        sageattn_v3_hybrid(q, k, v)
    torch.xpu.synchronize(q.device)
    ms = (time.perf_counter() - t0) / 20 * 1000.0
    tops = _peak_tops(ms)
    print(f"end-to-end (QKV+crop): {tops:.3f} TOPS, {ms:.4f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy-long", action="store_true")
    parser.add_argument("--perf", action="store_true")
    args = parser.parse_args()
    if not _available():
        raise SystemExit(
            "SageAttention V3 Hybrid is unavailable; rebuild with "
            "DEEPKLOX_SAGEATTN_V3_HYBRID=1 first"
        )
    if args.perf:
        run_qkv_perf()
    elif args.accuracy_long:
        q, k, v = _inputs(76800, 76800)
        out = sageattn_v3_hybrid(q, k, v)
        torch.xpu.synchronize()
        ref = _reference_streaming(q.cpu(), k.cpu(), v.cpu())
        print(f"H1/S76800 cosine={_cosine(out.cpu(), ref):.6f}")
    else:
        raise SystemExit("select --accuracy-long or --perf")


if __name__ == "__main__":
    main()


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_q,seq_kv", [(33, 65), (65, 33), (65, 127), (127, 65), (256, 320)])
def test_hybrid_rectangular_reference_and_layout(seq_q, seq_kv, head_dim):
    q, k, v = _inputs(seq_q, seq_kv, heads=2, head_dim=head_dim)
    hnd, lh = sageattn_v3_hybrid(q, k, v, return_lse=True)
    nhd, ln = sageattn_v3_hybrid(
        *(t.transpose(1, 2).contiguous() for t in (q, k, v)),
        tensor_layout="NHD", return_lse=True)
    assert hnd.shape == q.shape and lh.shape == (1, 2, seq_q)
    assert torch.equal(hnd, nhd.transpose(1, 2))
    assert torch.equal(lh, ln)
    assert torch.isfinite(hnd).all() and torch.isfinite(lh).all()
    assert _cosine(hnd.cpu(), _reference(q.cpu(), k.cpu(), v.cpu())) >= 0.90


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_q,seq_kv,valid", [(33, 65, 64), (33, 65, 65), (129, 65, 33)])
def test_hybrid_rectangular_valid_kv_len(seq_q, seq_kv, valid, head_dim):
    q, k, v = _inputs(seq_q, seq_kv, heads=2, head_dim=head_dim)
    q.zero_()
    v.fill_(1)
    # Masked rows cannot influence V block scales or the softmax denominator.
    k[..., valid:, :] = float("nan")
    v[..., valid:, :] = float("nan")
    out, lse = sageattn_v3_hybrid(q, k, v, valid_kv_len=valid, return_lse=True)
    # E4M3 P rounding introduces up to a few percent of numerator error.
    torch.testing.assert_close(out.float(), torch.ones_like(out.float()), rtol=0, atol=0.04)
    torch.testing.assert_close(lse, torch.full_like(lse, math.log2(valid)), rtol=0, atol=0.10)
    with pytest.raises(ValueError, match="valid_kv_len"):
        sageattn_v3_hybrid(q, k, v, valid_kv_len=seq_kv + 1)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_q,seq_kv", [(129, 65), (65, 129)])
def test_hybrid_rectangular_ring(layout, head_dim, seq_q, seq_kv):
    q, k, v = _inputs(seq_q, seq_kv, heads=2, head_dim=head_dim)
    if layout == "NHD":
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
    expected, expected_lse = sageattn_v3_hybrid(q, k, v, tensor_layout=layout, return_lse=True)
    packed = _si.sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout)
    acc = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty((1, 2, seq_q), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    _si.sageattn_v3_hybrid_prequant_accumulate(
        *packed, acc, lse, True, tensor_layout=layout, kv_seq_len=seq_kv)
    # A second identical block preserves O and adds log2(2) to LSE.
    _si.sageattn_v3_hybrid_prequant_accumulate(
        *packed, acc, lse, False, tensor_layout=layout, out=out, kv_seq_len=seq_kv)
    torch.testing.assert_close(out, expected, rtol=0, atol=0.004)
    torch.testing.assert_close(lse, expected_lse + 1, rtol=0, atol=1e-5)
    with pytest.raises(RuntimeError, match="bytes"):
        _si.sageattn_v3_hybrid_prequant_accumulate(
            *packed, acc, lse, True, tensor_layout=layout)


@pytest.mark.parametrize("seq_q,seq_kv", [(29696, 30080), (30080, 29696)])
def test_hybrid_rectangular_production_example(seq_q, seq_kv):
    q, k, v = _inputs(seq_q, seq_kv, heads=2)
    out, lse = sageattn_v3_hybrid(q, k, v, return_lse=True)
    rows = torch.linspace(0, seq_q - 1, 16, device=q.device).long()
    ref = _reference(q[:, :, rows], k, v)
    assert out.shape == q.shape and lse.shape == (1, 2, seq_q)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert _cosine(out[:, :, rows], ref) >= 0.90


@pytest.mark.parametrize("head_dim", [128, 256])
def test_hybrid_rectangular_rejects_oversized_kv(head_dim):
    limit = _si._HYBRID_MAX_PADDED_SEQUENCE_BY_D[head_dim]
    q = _zero_stride_view((1, 1, 64, head_dim))
    kv = _zero_stride_view((1, 1, limit + 1, head_dim))
    with pytest.raises(ValueError, match="Skv=.*past the longest sequence"):
        sageattn_v3_hybrid(q, kv, kv)
    with pytest.raises(RuntimeError, match="longest sequence"):
        torch.ops.deepklox.sageattn_v3_hybrid(
            q, kv, kv, torch.empty_like(q), False,
            torch.empty(0, device=q.device), -1)
